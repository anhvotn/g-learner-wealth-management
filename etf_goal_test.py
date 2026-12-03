"""G-Learner on real ETF data: rolling 7.5-year savings plans, estimates from past data only.

Fixed before the first run:
  - assets: cash (US overnight rate) and six ETFs: SPY (US equity), FEZ (euro area equity),
    EWJ (Japan equity), IEF (7-10 year Treasuries), TLT (20+ year Treasuries), GLD (gold)
  - plans: 30 quarters (7.5 years), $1,000 to start, the paper's goal path (benchmark growing at
    50% a year) and Table 1 parameters; one plan starting every quarter from 2010 Q1 to 2019 Q1
    (37 plans, overlapping)
  - every quarter the plan is re-solved for the remaining quarters with fresh estimates:
    covariance from the past 3 years of daily returns, and expected returns either
      "history": each ETF's average excess return over the past 5 years, or
      "no view": the same Sharpe ratio (0.3) for every ETF, times its estimated volatility
  - comparisons, each with exactly the money the G-Learner put in, quarter by quarter:
      60/40 SPY/IEF rebalanced quarterly, and the six ETFs in equal weights rebalanced quarterly;
    plus a level plan: the same total money paid in equal quarterly amounts, 60/40
  - scored on: final value against the goal, money paid in, value per dollar paid in, and the
    Sharpe ratio of quarterly returns net of new money

    python etf_goal_test.py --data ../rl-replication/data
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from glearner import Params, solve

ETFS = ["SPY", "FEZ", "EWJ", "IEF", "TLT", "GLD"]
T, DT = 30, 0.25
SHARPE_NO_VIEW = 0.3


def read_fred(path):
    df = pd.read_csv(path)
    return pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(df.iloc[:, 0])).dropna()


def load(data):
    px = pd.read_csv(os.path.join(data, "adjclose.csv"), parse_dates=["date"], index_col="date")[ETFS].dropna()
    cash = read_fred(os.path.join(data, "DFF.csv")).reindex(px.index, method="ffill") / 100
    daily = px.pct_change().dropna()
    q_end = px.resample("QE").last().index
    q_end = [d for d in q_end if d <= px.index[-1] - pd.Timedelta(days=20)]       # complete quarters only
    qpx = px.reindex(px.index[px.index.searchsorted(q_end, side="right") - 1])
    q_ret = qpx.pct_change().dropna()
    q_cash = cash.reindex(q_ret.index).fillna(0) * DT                              # cash return for the quarter ahead
    q_cash = cash.resample("QE").mean().reindex(q_ret.index, method="ffill") * DT
    return daily, q_ret, q_cash, cash


def estimates(daily, cash, when, mode):
    hist3 = daily[(daily.index > when - pd.DateOffset(years=3)) & (daily.index <= when)]
    cov = hist3.cov().to_numpy() * 63                                                # quarterly
    vol_q = np.sqrt(np.diag(cov))
    rf_q = float(cash[:when].iloc[-1]) * DT
    if mode == "history":
        hist5 = daily[(daily.index > when - pd.DateOffset(years=5)) & (daily.index <= when)]
        ex = hist5.mean().to_numpy() * 63 - float(cash[when - pd.DateOffset(years=5):when].mean()) * DT
    else:
        ex = SHARPE_NO_VIEW * np.sqrt(DT) * vol_q                                    # same Sharpe for all
    return rf_q, ex, cov


def run_plan(start_i, q_ret, q_cash, daily, cash, mode, p):
    dates = q_ret.index
    B = 1000 * np.exp(0.5 * DT * np.arange(1, T + 1))
    n = len(ETFS) + 1
    x = np.full(n, 1000 / n)
    contrib, rets, values = [], [], [x.sum()]
    for k in range(T):
        when = dates[start_i + k - 1] if start_i + k - 1 >= 0 else dates[0]
        rf_q, ex, cov = estimates(daily, cash, when, mode)
        remaining = T - k
        rbar = np.tile(np.concatenate([[rf_q], rf_q + ex]), (remaining, 1))
        pol = solve(rbar, cov, B[k:], p)
        u = pol.mean_action(0, x)
        realised = np.concatenate([[q_cash.iloc[start_i + k]], q_ret.iloc[start_i + k].to_numpy()])
        before = x.sum() + u.sum()
        x = (x + u) * (1 + realised)
        contrib.append(u.sum())
        rets.append(x.sum() / before - 1)
        values.append(x.sum())
    return np.array(contrib), np.array(rets), np.array(values), B[-1]


def fixed_mix(start_i, q_ret, q_cash, contrib, weights):
    """Invest the given contributions each quarter in a fixed mix, rebalanced quarterly."""
    v, rets = 1000.0, []
    for k in range(T):
        r = q_ret.iloc[start_i + k].to_numpy()
        before = v + contrib[k]
        v = before * (1 + weights @ r)
        rets.append(v / before - 1)
    return v, np.array(rets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../rl-replication/data")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    daily, q_ret, q_cash, cash = load(a.data)
    p = Params(lam=0.001, eta=1.01, rho=0.4, omega=0.15, gamma=0.95, beta=1000.0)
    starts = [i for i, d in enumerate(q_ret.index) if pd.Timestamp("2009-12-31") <= d <= pd.Timestamp("2018-12-31")]
    starts = [i + 1 for i in starts if i + 1 + T <= len(q_ret)]        # plan starts the quarter after
    w6040 = np.array([0.6, 0, 0, 0.4, 0, 0])
    w_eq = np.full(6, 1 / 6)
    sh = lambda r: float(np.mean(r) / np.std(r) * 2) if np.std(r) > 0 else 0.0
    rows, results = [], {}
    for mode in ("no view", "history"):
        per = []
        for s in starts:
            c, r, v, goal = run_plan(s, q_ret, q_cash, daily, cash, mode, p)
            v6040, r6040 = fixed_mix(s, q_ret, q_cash, c, w6040)
            veq, req = fixed_mix(s, q_ret, q_cash, c, w_eq)
            level = np.full(T, c.sum() / T)
            vlev, rlev = fixed_mix(s, q_ret, q_cash, level, w6040)
            per.append({"start": str(q_ret.index[s - 1].date()), "goal": goal, "paid_in": 1000 + c.sum(),
                        "g_final": v[-1], "6040_final": v6040, "eq_final": veq, "level_final": vlev,
                        "g_sharpe": sh(r), "6040_sharpe": sh(r6040), "eq_sharpe": sh(req), "level_sharpe": sh(rlev)})
        df = pd.DataFrame(per)
        df.to_csv(os.path.join(a.out, f"plans_{mode.replace(' ', '_')}.csv"), index=False)
        summ = {}
        for k, name in [("g", "G-Learner"), ("6040", "60/40, same money"), ("eq", "equal weight, same money"),
                        ("level", "60/40, same total in level amounts")]:
            summ[name] = {"final_as_%_of_goal": round(float((df[f"{k}_final"] / df["goal"]).mean() * 100), 1),
                          "reached_90%_of_goal_%": round(float(((df[f"{k}_final"] / df["goal"]) >= 0.9).mean() * 100), 0),
                          "value_per_dollar_paid_in": round(float((df[f"{k}_final"] / df["paid_in"]).mean()), 3),
                          "sharpe_net_of_new_money": round(float(df[f"{k}_sharpe"].mean()), 2)}
        summ["money paid in, mean"] = round(float(df["paid_in"].mean()), 0)
        summ["G-Learner beats 60/40 (same money), share of plans %"] = round(float((df["g_final"] > df["6040_final"]).mean() * 100), 0)
        summ["G-Learner beats equal weight (same money), share of plans %"] = round(float((df["g_final"] > df["eq_final"]).mean() * 100), 0)
        results[mode] = summ
        print(f"\nExpected returns: {mode} ({len(df)} plans, starts {df['start'].iloc[0]} .. {df['start'].iloc[-1]})")
        print(pd.DataFrame({k: v for k, v in summ.items() if isinstance(v, dict)}).T.to_string())
        for k, v in summ.items():
            if not isinstance(v, dict):
                print(f"  {k}: {v}")
    with open(os.path.join(a.out, "etf_goal_summary.json"), "w") as fh:
        json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
