"""Index tracking with costs as they are: proportional costs, solved by convex optimisation.

Same task, data, targets and real cost (3 bp per unit traded) as tracking_test.py. Two new methods:

  - band to edge: when a weight is more than b from target, trade it back only to the edge of
    the band (not to the target); what that frees up or uses is spread over the weights still
    inside their bands. b in {0.5%, 1%, 2%, 3%, 5%}
  - convex: each day solve  min (w + u - target)' Sigma (w + u - target) + k * cost * |u|_1,
    sum(u) = 0, with Sigma the sectors' covariance (past 252 days). The absolute-value cost makes
    it trade only when the gap is large enough (a band that comes out of the optimisation).
    Because one day of tracking risk is small against one trade's cost, k is a trading-aversion
    factor below 1 (as in Boyd et al., Multi-Period Trading via Convex Optimization);
    k in {0.0003, 0.001, 0.003, 0.01, 0.03}

Pass rule, fixed before the real data: at equal annual cost, the convex method's tracking error
against the target is at least 5% below the best of all simple rules (calendar, band to target,
band to edge; lower envelope, interpolated) for a majority of its settings inside their cost
range, with at least two inside. The same comparison is reported for band to edge against band
to target.

    pip install cvxpy
    python tracking_convex.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import tracking_test as TT

EDGE_BANDS = [0.005, 0.01, 0.02, 0.03, 0.05]
KS = [0.0003, 0.001, 0.003, 0.01, 0.03]


def to_edge(w, tgt, b):
    lo, hi = tgt - b, tgt + b
    out = (w < lo) | (w > hi)
    if not out.any():
        return np.zeros_like(w)
    new = np.clip(w, lo, hi)
    resid = 1.0 - new.sum()                                   # keep fully invested
    inside = ~out
    for _ in range(10):                                        # spread over in-band weights, within bands
        if abs(resid) < 1e-12 or not inside.any():
            break
        room = (hi - new) if resid > 0 else (new - lo)
        room = np.where(inside, np.maximum(room, 0), 0)
        if room.sum() <= 0:
            break
        step = np.minimum(room, abs(resid) * room / room.sum())
        new = new + np.sign(resid) * step
        resid = 1.0 - new.sum()
    if abs(resid) > 1e-12:                                     # no room left: spread evenly
        new = new + resid / len(new)
    return new - w


class ConvexTracker:
    def __init__(self, n):
        import cvxpy as cp
        self.u = cp.Variable(n)
        self.gap = cp.Parameter(n)                              # w - target
        self.L = cp.Parameter((n, n))                           # Cholesky factor of Sigma
        self.k = cp.Parameter(nonneg=True)
        obj = cp.sum_squares(self.L.T @ (self.gap + self.u)) + self.k * TT.COST * cp.norm1(self.u)
        self.prob = cp.Problem(cp.Minimize(obj), [cp.sum(self.u) == 0])

    def trade(self, gap, L, k):
        self.gap.value, self.L.value, self.k.value = gap, L, k
        self.prob.solve(solver="CLARABEL")
        u = self.u.value
        if u is None:
            return np.zeros_like(gap)
        return np.where(np.abs(u) < 1e-7, 0.0, u)


def run(rets, spy, targets, covs, rule, param, tracker=None):
    n = len(TT.BASKET)
    idx = rets.index
    w = targets.iloc[0].to_numpy().copy()
    act, costs = [], []
    chol = {}
    for t in range(len(idx) - 1):
        d = idx[t]
        tgt = targets.loc[d].to_numpy()
        if rule == "edge":
            trade = to_edge(w, tgt, param)
        else:
            key = covs["month_of"][d]
            if key not in chol:
                chol[key] = np.linalg.cholesky(covs[key] + 1e-12 * np.eye(n))
            trade = tracker.trade(w - tgt, chol[key], param)
            trade = trade - trade.sum() / n                    # exact zero sum
            if np.abs(trade).sum() < 1e-6:
                trade = np.zeros(n)
        w = w + trade
        c = TT.COST * np.abs(trade).sum()
        r_next = rets.iloc[t + 1].to_numpy()
        port = w @ r_next
        act.append(port - c - tgt @ r_next)
        costs.append(c)
        w = w * (1 + r_next) / (1 + port)
    act, costs = np.array(act), np.array(costs)
    return {"tracking_error_%": float(np.std(act) * np.sqrt(252) * 100), "cost_bp_a_year": float(np.mean(costs) * 252 * 1e4),
            "trading_days_%": float((costs > 0).mean() * 100)}


def envelope(points):
    pts = sorted(points)
    c, te, best = [], [], np.inf
    for x, y in pts:
        best = min(best, y)
        c.append(x); te.append(best)
    return c, te


def compare(cands, env_c, env_te):
    out = []
    for name, v in cands.items():
        inside = env_c[0] <= v["cost_bp_a_year"] <= env_c[-1]
        ref = float(np.interp(v["cost_bp_a_year"], env_c, env_te)) if inside else None
        out.append({"method": name, "cost": round(v["cost_bp_a_year"], 2), "te": round(v["tracking_error_%"], 3),
                    "best_other_te_same_cost": None if ref is None else round(ref, 3),
                    "improvement_%": None if ref is None else round((1 - v["tracking_error_%"] / ref) * 100, 1)})
    ins = [o for o in out if o["improvement_%"] is not None]
    passed = len(ins) >= 2 and sum(o["improvement_%"] >= 5 for o in ins) > len(ins) / 2
    return out, passed


def main(data="data/sectors_adjclose.csv", previous="outputs/tracking_test.json"):
    os.makedirs("outputs", exist_ok=True)
    px = pd.read_csv(data, parse_dates=["date"], index_col="date")[["SPY"] + TT.BASKET].dropna()
    r = px.pct_change().dropna()
    start = r.index[r.index >= pd.Timestamp("2000-01-01")][0]
    month_starts = [d for i, d in enumerate(r.index) if d >= start and (i == 0 or d.month != r.index[i - 1].month)]
    tgt_rows, covs = {}, {"month_of": {}}
    for d in month_starts:
        past = r[r.index < d].iloc[-252:]
        tgt_rows[d] = TT.min_te_weights(past[TT.BASKET].to_numpy(), past["SPY"].to_numpy())
        covs[d] = np.cov(past[TT.BASKET].to_numpy().T)
    days = r.index[r.index >= start]
    targets = pd.DataFrame(tgt_rows, index=TT.BASKET).T.reindex(days, method="ffill")
    cur = None
    for d in days:
        cur = d if d in tgt_rows else cur
        covs["month_of"][d] = cur
    rets, spy = r.loc[days, TT.BASKET], r.loc[days, "SPY"]

    prev = json.load(open(previous))["methods"] if os.path.exists(previous) else {}
    rows = {}
    for b in EDGE_BANDS:
        rows[f"band to edge {b:g}"] = run(rets, spy, targets, covs, "edge", b)
        print(f"  band to edge {b:g}: {rows[f'band to edge {b:g}']}", flush=True)
    tracker = ConvexTracker(len(TT.BASKET))
    for k in KS:
        rows[f"convex {k:g}"] = run(rets, spy, targets, covs, "convex", k, tracker)
        print(f"  convex {k:g}: {rows[f'convex {k:g}']}", flush=True)

    simple_old = {k: v for k, v in prev.items() if not k.startswith("glearner")}
    edge = {k: v for k, v in rows.items() if k.startswith("band to edge")}
    convex = {k: v for k, v in rows.items() if k.startswith("convex")}
    pts = [(v["cost_bp_a_year"], v["tracking_error_%"]) for v in {**simple_old, **edge}.values()]
    env_c, env_te = envelope(pts)
    cmp_convex, pass_convex = compare(convex, env_c, env_te)
    env_c2, env_te2 = envelope([(v["cost_bp_a_year"], v["tracking_error_%"]) for k, v in simple_old.items() if k.startswith("band")])
    cmp_edge, pass_edge = compare(edge, env_c2, env_te2)
    print("\nConvex optimisation against the best simple rule at equal cost:")
    print(pd.DataFrame(cmp_convex).to_string(index=False))
    print("PASS" if pass_convex else "FAIL")
    print("\nBand to edge against band to target at equal cost:")
    print(pd.DataFrame(cmp_edge).to_string(index=False))
    with open("outputs/tracking_convex.json", "w") as fh:
        json.dump({"methods": rows, "convex_vs_simple": cmp_convex, "convex_pass": pass_convex,
                   "edge_vs_target_band": cmp_edge}, fh, indent=2)


if __name__ == "__main__":
    main()
