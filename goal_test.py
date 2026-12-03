"""Does the G-Learner reach a savings goal more often than a level savings plan with the same money?

Fixed before the first run:
  - assets: cash and a 60/40 fund (SPY/IEF, rebalanced quarterly). The allocation inside the
    fund is fixed; the G-Learner decides each quarter how much to pay in and how much to hold in
    cash instead of the fund (reducing risk). Negative payments (taking money out) are allowed and
    count against the money paid in.
  - horizon 30 quarters, $1,000 to start
  - goal: the median final value of a level plan paying $500 a quarter into the fund, under the
    simulation model; the G-Learner's target path is that plan's expected path (rho = 0)
  - G-Learner: gamma 0.995 (about the cash rate), omega 0.01, beta 1000, weak prior;
    goal penalty lambda in {1e-4, 3e-4, 1e-3, 3e-3, 1e-2}, which makes it pay in more or less
  - level plans: $100 to $1,500 a quarter in steps of $50, for comparison at equal money
  - simulation: cash 2% a year; fund excess return 4% a year, volatility 10% a year, normal,
    independent quarters; 5,000 scenarios; the agent knows this model (so do the level plans'
    designers)
  - pass rule: at equal money paid in (level plans interpolated), the G-Learner reaches the goal
    at least 2 percentage points more often for at least 3 of the 5 lambda values, in simulation
  - also reported: average shortfall when the goal is missed, and the same plans on history
    (37 plans starting 2010-2019, the agent re-planning each quarter with estimates from the
    past only: Sharpe 0.3 for the fund, volatility from the past 3 years)

    python goal_test.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from glearner import Params, solve

T, DT, X0, LEVEL_REF = 30, 0.25, 1000.0, 500.0
RF, EX, VOL = 0.02, 0.04, 0.10
LAMBDAS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
LEVELS = np.arange(100, 1501, 50)
N_SIM = 5000


def level_paths(contrib, r_fund):
    """Final values of a level plan for return paths r_fund (S, T)."""
    v = np.full(r_fund.shape[0], X0)
    for t in range(T):
        v = (v + contrib) * (1 + r_fund[:, t])
    return v


def expected_level_path(contrib, mu_q):
    v, path = X0, []
    for _ in range(T):
        v = (v + contrib) * (1 + mu_q)
        path.append(v)
    return np.array(path)


def run_glearner(pol, r_cash, r_fund):
    """Simulate the (deterministic-mean) policy on many paths; returns final value and money paid in."""
    S = r_fund.shape[0]
    x = np.tile([0.0, X0], (S, 1))                          # start fully in the fund, like the level plan
    paid = np.full(S, X0)
    for t in range(T):
        u = pol.u0[t][None, :] + x @ pol.v[t].T
        paid += u.sum(1)
        x = (x + u) * (1 + np.column_stack([np.full(S, r_cash[t]) if np.ndim(r_cash) == 1 else r_cash[:, t], r_fund[:, t]]))
    return x.sum(1), paid


def summary(final, paid, goal):
    hit = final >= goal
    short = np.where(hit, 0, (goal - final) / goal)
    return {"reach_goal_%": float(hit.mean() * 100), "paid_in": float(paid.mean()),
            "avg_shortfall_when_missed_%": float(short[~hit].mean() * 100) if (~hit).any() else 0.0}


def simulation():
    rng = np.random.default_rng(0)
    mu_q, rf_q, vol_q = (RF + EX) * DT, RF * DT, VOL * np.sqrt(DT)
    r_fund = rng.normal(mu_q, vol_q, (N_SIM, T))
    r_cash = np.full(T, rf_q)
    goal = float(np.median(level_paths(LEVEL_REF, r_fund)))
    B = expected_level_path(LEVEL_REF, mu_q)
    level = {c: summary(level_paths(c, r_fund), np.full(N_SIM, X0 + c * T), goal) for c in LEVELS}
    rows = []
    for lam in LAMBDAS:
        p = Params(lam=lam, eta=1.0, rho=0.0, omega=0.01, gamma=0.995, beta=1000.0)
        pol = solve(np.tile([rf_q, mu_q], (T, 1)), np.array([[vol_q ** 2]]), B, p)
        final, paid = run_glearner(pol, r_cash, r_fund)
        g = summary(final, paid, goal)
        lv_paid = np.array([level[c]["paid_in"] for c in LEVELS])
        lv_hit = np.array([level[c]["reach_goal_%"] for c in LEVELS])
        lv_short = np.array([level[c]["avg_shortfall_when_missed_%"] for c in LEVELS])
        inside = lv_paid.min() <= g["paid_in"] <= lv_paid.max()
        rows.append({"lambda": lam, "paid_in": round(g["paid_in"]), "G_reach_goal_%": round(g["reach_goal_%"], 1),
                     "level_reach_goal_%_same_money": round(float(np.interp(g["paid_in"], lv_paid, lv_hit)), 1) if inside else None,
                     "G_shortfall_when_missed_%": round(g["avg_shortfall_when_missed_%"], 1),
                     "level_shortfall_same_money_%": round(float(np.interp(g["paid_in"], lv_paid, lv_short)), 1) if inside else None,
                     "paid_in_first_2_years_%": None})
    return goal, B, rows, level


def history(goal_scale_B, data="../../futures-trading-agent/rl-replication/data"):
    px = pd.read_csv(os.path.join(data, "adjclose.csv"), parse_dates=["date"], index_col="date")[["SPY", "IEF"]].dropna()
    cash = pd.read_csv(os.path.join(data, "DFF.csv"))
    cash = pd.Series(pd.to_numeric(cash.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(cash.iloc[:, 0])).dropna()
    cash = cash.reindex(px.index, method="ffill") / 100
    daily = px.pct_change().dropna() @ np.array([0.6, 0.4])                         # fund, daily rebalanced proxy
    q = px.resample("QE").last()
    q = q[q.index <= px.index[-1] - pd.Timedelta(days=20)]
    q_fund = (q.pct_change().dropna() @ np.array([0.6, 0.4]))                       # rebalanced each quarter
    q_cash = (cash.resample("QE").mean() * DT).reindex(q_fund.index)
    starts = [i + 1 for i, d in enumerate(q_fund.index) if pd.Timestamp("2009-12-31") <= d <= pd.Timestamp("2018-12-31") and i + 1 + T <= len(q_fund)]
    goal, B = goal_scale_B
    out = []
    for lam in LAMBDAS:
        p = Params(lam=lam, eta=1.0, rho=0.0, omega=0.01, gamma=0.995, beta=1000.0)
        finals, paids = [], []
        for s in starts:
            x, paid = np.array([0.0, X0]), X0
            for k in range(T):
                when = q_fund.index[s + k - 1]
                hist = daily[(daily.index > when - pd.DateOffset(years=3)) & (daily.index <= when)]
                vol_q = float(hist.std() * np.sqrt(63))
                rf_q = float(cash[:when].iloc[-1]) * DT
                mu_q = rf_q + 0.3 * vol_q
                pol = solve(np.tile([rf_q, mu_q], (T - k, 1)), np.array([[vol_q ** 2]]), B[k:], p)
                u = pol.mean_action(0, x)
                paid += u.sum()
                x = (x + u) * (1 + np.array([q_cash.iloc[s + k], q_fund.iloc[s + k]]))
            finals.append(x.sum()); paids.append(paid)
        finals, paids = np.array(finals), np.array(paids)
        lv_final = []
        for s in starts:                                                            # level plan with the same mean money
            c = (paids.mean() - X0) / T
            v = X0
            for k in range(T):
                v = (v + c) * (1 + q_fund.iloc[s + k])
            lv_final.append(v)
        lv_final = np.array(lv_final)
        out.append({"lambda": lam, "plans": len(starts), "paid_in": round(float(paids.mean())),
                    "G_reach_goal_%": round(float((finals >= goal).mean() * 100), 1),
                    "level_reach_goal_%_same_money": round(float((lv_final >= goal).mean() * 100), 1),
                    "G_final_mean": round(float(finals.mean())), "level_final_mean": round(float(lv_final.mean()))})
    return out


def main():
    os.makedirs("outputs", exist_ok=True)
    goal, B, sim_rows, level = simulation()
    sim = pd.DataFrame(sim_rows).drop(columns=["paid_in_first_2_years_%"])
    print(f"Goal: {goal:,.0f} (median of a level plan paying {LEVEL_REF:.0f} a quarter; money paid in {X0 + LEVEL_REF * T:,.0f})\n")
    print("Simulation, 5,000 scenarios:")
    print(sim.to_string(index=False))
    diff = [r["G_reach_goal_%"] - r["level_reach_goal_%_same_money"] for r in sim_rows if r["level_reach_goal_%_same_money"] is not None]
    passed = sum(d >= 2 for d in diff) >= 3
    print(f"\nDifference in reaching the goal at equal money (percentage points): {[round(d, 1) for d in diff]}")
    print("PASS" if passed else "FAIL", "- rule: at least +2 points for at least 3 of the 5 lambda values")
    hist = pd.DataFrame(history((goal, B)))
    print("\nHistory, 37 overlapping plans starting 2010-2019 (re-planned each quarter, past data only):")
    print(hist.to_string(index=False))
    with open("outputs/goal_test.json", "w") as fh:
        json.dump({"goal": goal, "simulation": sim_rows, "difference_points": diff, "pass": passed,
                   "history": hist.to_dict("records")}, fh, indent=2, default=float)


if __name__ == "__main__":
    main()
