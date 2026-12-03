"""Reproduce the simulated example of Dixon & Halperin (2020), section on G-Learner.

Setup as in the paper: 99 stocks and a bond, 30 quarterly steps (7.5 years), $1,000 split
equally, r_f = 2%, market drift 5% and volatility 25%, idiosyncratic volatility 5%, alpha ~
U[-0.05, 0.15], beta ~ U[0.05, 0.85], Table 1 parameters (rho 0.4, lambda 0.001, eta 1.01,
omega 0.15), gamma 0.95, beta 1000, benchmark compounding at 50% a year, 1,000 paths.

The paper's expected returns include c = 20% of the market's realised return in the same
period, so its agent partly sees the market move in advance. That is kept for the reproduction,
and the run is repeated with c = 0 to show what the result rests on.

    python reproduce_paper.py
"""
from __future__ import annotations

import json
import os

import numpy as np

from glearner import Params, simulate, solve

T, DT, N_STOCKS, PATHS = 30, 0.25, 99, 1000
RF, MU_M, SIG_M, SIG_I = 0.02, 0.05, 0.25, 0.05


def run(c: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    p = Params(lam=0.001, eta=1.01, rho=0.4, omega=0.15, gamma=0.95, beta=1000.0)
    alpha = rng.uniform(-0.05, 0.15, N_STOCKS)
    beta = rng.uniform(0.05, 0.85, N_STOCKS)
    sigma_r = SIG_M ** 2 * DT * np.outer(beta, beta) + np.diag(SIG_I ** 2 * (1 - beta ** 2) * DT)
    B = 1000 * np.exp(0.5 * DT * np.arange(1, T + 1))
    x0 = np.full(N_STOCKS + 1, 1000 / (N_STOCKS + 1))
    contrib, g_ret, ew_ret, final = [], [], [], []
    for _ in range(PATHS):
        r_m = rng.normal(MU_M * DT, SIG_M * np.sqrt(DT), T)                      # market, per quarter
        dW = rng.normal(0, np.sqrt(DT), (T, N_STOCKS))
        rbar_stock = alpha * DT + beta * ((1 - c) * MU_M * DT + c * r_m[:, None])  # agent's expected return
        r_stock = rbar_stock + beta * (r_m[:, None] - MU_M * DT) + SIG_I * np.sqrt(1 - beta ** 2) * dW
        rbar = np.column_stack([np.full(T, RF * DT), rbar_stock])
        real = np.column_stack([np.full(T, RF * DT), r_stock])
        pol = solve(rbar, sigma_r, B, p)
        xs, us, cs, _ = simulate(pol, x0, rbar, sigma_r, real, B, p)
        V_before, V_after = xs[:-1].sum(1) + cs, xs[1:].sum(1)
        g_ret.append(V_after / V_before - 1)                                      # return net of new money
        contrib.append(cs)
        final.append(xs[-1].sum())
        ew = x0 * np.cumprod(1 + real, axis=0)                                    # equal weight, never rebalanced
        ew_v = np.concatenate([[x0.sum()], ew.sum(1)])
        ew_ret.append(ew_v[1:] / ew_v[:-1] - 1)
    g_ret, ew_ret, contrib = np.array(g_ret), np.array(ew_ret), np.array(contrib)
    sh = lambda r: float(r.mean() / r.std() * np.sqrt(1 / DT))
    return {"c": c, "sharpe_g_learner": round(sh(g_ret), 2), "sharpe_equal_weight": round(sh(ew_ret), 2),
            "mean_contribution_by_quarter": [round(float(v), 1) for v in contrib.mean(0)],
            "mean_final_value": round(float(np.mean(final)), 0), "benchmark_final": round(float(B[-1]), 0),
            "total_contributions": round(float(contrib.sum(1).mean()), 0)}


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    out = {}
    for c in (0.2, 0.0):
        r = run(c)
        out[f"c={c}"] = r
        q = r["mean_contribution_by_quarter"]
        print(f"c = {c}: Sharpe G-Learner {r['sharpe_g_learner']} vs equal weight {r['sharpe_equal_weight']}; "
              f"contributions q1 {q[0]}, q2 {q[1]}, q26 {q[25]}, q30 {q[29]}; total {r['total_contributions']}; "
              f"final value {r['mean_final_value']} (benchmark {r['benchmark_final']})")
    print("paper (c = 0.2): contributions about 0 at q1, 73 at q2, 1,196 near q26, 1,416 at q30; "
          "Sharpe above equal weight")
    with open("outputs/paper_reproduction.json", "w") as fh:
        json.dump(out, fh, indent=2)
