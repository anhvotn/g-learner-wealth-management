"""Index tracking: can the G-Learner track the S&P 500 more cheaply than simple rebalancing rules?

Fixed before the first run:
  - benchmark SPY; tracking basket of five sector ETFs: XLK, XLF, XLV, XLY, XLI (fully invested)
  - target weights: minimum tracking variance against SPY over the past 252 days, weights summing
    to 1, recomputed on the first trading day of each month; the same targets for every method
  - G-Learner: state = gap between current and target weights; action = trade (summing to 0);
    reward = -lambda (gap after trade)' Sigma (gap after trade) - omega * trade'trade, Sigma the
    sectors' daily covariance (past 252 days), lambda = 1; the policy comes from the G-learning
    backward recursion run to its steady state (gamma 0.999, beta 1e6, weak Gaussian prior);
    its mean is used; omega in {1e-4, 1e-3, 1e-2, 1e-1, 1}
  - simple rules: trade fully to target monthly; quarterly; and whenever a weight is more than
    b away from target, b in {0.5%, 1%, 2%, 3%, 5%}
  - costs charged to every method: 3 basis points per unit traded (spread and commission)
  - scored 2000-01 to the end of the data, daily, trades at the close, returns from the next day.
    Main measure: tracking error against the target portfolio (the target weights held exactly,
    rebalanced daily at no cost), annualised volatility of (basket after costs - target), which
    is the part rebalancing controls; also reported: tracking error against SPY (most of which
    comes from the sectors the basket does not hold) and annual cost in basis points
  - pass rule: at equal annual cost, the G-Learner's tracking error is at least 5% below the
    best simple rule's (lower envelope of the simple rules, interpolated), for a majority of the
    omega values that fall inside the simple rules' cost range, with at least two inside

    python tracking_test.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

BASKET = ["XLK", "XLF", "XLV", "XLY", "XLI"]
COST = 3e-4
OMEGAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
BANDS = [0.005, 0.01, 0.02, 0.03, 0.05]


def lq_glearning_gain(Rdd, Rzd, Rzz, A, Bz, gamma=0.999, beta=1e6, prior_var=1e4, steps=3000):
    """G-learning backward recursion for reward d'Rdd d + z'Rzd d + z'Rzz z and dynamics
    d' = A d + Bz z (+ zero-mean noise). Returns the steady-state mean policy z = -K d."""
    n, m = Rdd.shape[0], Rzz.shape[0]
    Fdd = np.zeros((n, n))
    Sp_inv = np.eye(m) / prior_var
    K_prev = None
    for _ in range(steps):
        Qdd = Rdd + gamma * A.T @ Fdd @ A
        Qzd = Rzd + 2 * gamma * Bz.T @ Fdd @ A
        Qzz = Rzz + gamma * Bz.T @ Fdd @ Bz
        P = Sp_inv - 2 * beta * Qzz
        cov = np.linalg.inv((P + P.T) / 2)
        U = beta * Qzd
        K = -(cov @ U)                                   # mean action: z = cov U d = -K d
        Fdd = Qdd + U.T @ cov @ U / (2 * beta)
        Fdd = (Fdd + Fdd.T) / 2
        if K_prev is not None and np.max(np.abs(K - K_prev)) < 1e-12:
            break
        K_prev = K
    return K


def min_te_weights(R: np.ndarray, rb: np.ndarray) -> np.ndarray:
    """Weights summing to 1 that minimise the variance of R w - rb."""
    S = np.cov(R.T)
    c = np.array([np.cov(R[:, i], rb)[0, 1] for i in range(R.shape[1])])
    Si = np.linalg.pinv(S)
    one = np.ones(R.shape[1])
    lam = (1 - one @ Si @ c) / (one @ Si @ one)
    return Si @ (c + lam * one)


def run(rets: pd.DataFrame, spy: pd.Series, targets: pd.DataFrame, covs: dict, rule: str, param=None):
    """Simulate a method day by day. Returns daily net active return and daily cost."""
    n = len(BASKET)
    idx = rets.index
    w = targets.iloc[0].to_numpy().copy()
    N = np.linalg.svd(np.ones((1, n)))[2][1:].T          # basis of trades that sum to zero
    gains = {}
    act, costs, act_spy = [], [], []
    last_q = None
    for t in range(len(idx) - 1):
        d = idx[t]
        tgt = targets.loc[d].to_numpy()
        trade = np.zeros(n)
        if rule == "monthly":
            if t == 0 or idx[t].month != idx[t - 1].month:
                trade = tgt - w
        elif rule == "quarterly":
            q = (d.year, (d.month - 1) // 3)
            if q != last_q:
                trade = tgt - w
                last_q = q
        elif rule == "band":
            if np.max(np.abs(w - tgt)) > param:
                trade = tgt - w
        elif rule == "glearner":
            key = covs["month_of"][d]
            if (key, param) not in gains:
                S = covs[key]
                Rdd = -S                                   # lambda = 1
                Rzd = -2 * N.T @ S
                Rzz = -N.T @ S @ N - param * N.T @ N
                gains[(key, param)] = lq_glearning_gain(Rdd, Rzd, Rzz, np.eye(n), N)
            z = -gains[(key, param)] @ (w - tgt)
            trade = N @ z
        w = w + trade
        c = COST * np.abs(trade).sum()
        r_next = rets.iloc[t + 1].to_numpy()
        port = w @ r_next
        act.append(port - c - tgt @ r_next)              # against the target portfolio
        act_spy.append(port - c - spy.iloc[t + 1])
        costs.append(c)
        w = w * (1 + r_next) / (1 + port)                 # weights drift with prices
    return np.array(act), np.array(costs), np.array(act_spy)


def score(act, costs, act_spy):
    return {"tracking_error_%": float(np.std(act) * np.sqrt(252) * 100), "cost_bp_a_year": float(np.mean(costs) * 252 * 1e4),
            "tracking_error_vs_spy_%": float(np.std(act_spy) * np.sqrt(252) * 100)}


def main(data="data/sectors_adjclose.csv"):
    os.makedirs("outputs", exist_ok=True)
    px = pd.read_csv(data, parse_dates=["date"], index_col="date")[["SPY"] + BASKET].dropna()
    r = px.pct_change().dropna()
    start = r.index[r.index >= pd.Timestamp("2000-01-01")][0]
    # monthly targets and covariances from the past 252 days, known at the first day of the month
    month_starts = [d for i, d in enumerate(r.index) if d >= start and (i == 0 or d.month != r.index[i - 1].month)]
    tgt_rows, covs = {}, {"month_of": {}}
    for d in month_starts:
        past = r[r.index < d].iloc[-252:]
        tgt_rows[d] = min_te_weights(past[BASKET].to_numpy(), past["SPY"].to_numpy())
        covs[d] = np.cov(past[BASKET].to_numpy().T)
    days = r.index[r.index >= start]
    targets = pd.DataFrame(tgt_rows, index=BASKET).T.reindex(days, method="ffill")
    current = None
    for d in days:
        if d in tgt_rows:
            current = d
        covs["month_of"][d] = current
    rets, spy = r.loc[days, BASKET], r.loc[days, "SPY"]

    rows = {}
    for rule, params in [("monthly", [None]), ("quarterly", [None]), ("band", BANDS), ("glearner", OMEGAS)]:
        for p in params:
            name = rule if p is None else f"{rule} {p:g}"
            rows[name] = score(*run(rets, spy, targets, covs, rule, p))
            print(f"  {name:18s} vs target {rows[name]['tracking_error_%']:.3f}%   vs SPY {rows[name]['tracking_error_vs_spy_%']:.3f}%   cost {rows[name]['cost_bp_a_year']:.2f} bp a year", flush=True)

    simple = sorted([(v["cost_bp_a_year"], v["tracking_error_%"]) for k, v in rows.items() if not k.startswith("glearner")])
    env_c, env_te = [], []                                  # lower envelope: best tracking error at or below each cost
    best = np.inf
    for c, te in simple:
        best = min(best, te)
        env_c.append(c); env_te.append(best)
    verdict = []
    for om in OMEGAS:
        g = rows[f"glearner {om:g}"]
        if env_c[0] <= g["cost_bp_a_year"] <= env_c[-1]:
            ref = float(np.interp(g["cost_bp_a_year"], env_c, env_te))
            verdict.append({"omega": om, "cost": round(g["cost_bp_a_year"], 2), "glearner_te": round(g["tracking_error_%"], 3),
                            "best_simple_te_same_cost": round(ref, 3),
                            "improvement_%": round((1 - g["tracking_error_%"] / ref) * 100, 1)})
        else:
            verdict.append({"omega": om, "cost": round(g["cost_bp_a_year"], 2), "glearner_te": round(g["tracking_error_%"], 3),
                            "best_simple_te_same_cost": None, "improvement_%": None})
    inside = [v for v in verdict if v["improvement_%"] is not None]
    passed = len(inside) >= 2 and sum(v["improvement_%"] >= 5 for v in inside) > len(inside) / 2
    print("\nAt equal cost (simple rules interpolated):")
    print(pd.DataFrame(verdict).to_string(index=False))
    print("PASS" if passed else "FAIL", f"- {sum(v['improvement_%'] >= 5 for v in inside)} of {len(inside)} settings at least 5% better")
    with open("outputs/tracking_test.json", "w") as fh:
        json.dump({"period": [str(days[0].date()), str(days[-1].date())], "methods": rows,
                   "comparison": verdict, "pass": passed}, fh, indent=2)


if __name__ == "__main__":
    main()
