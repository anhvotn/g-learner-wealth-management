"""G-Learner: entropy-regularised RL for goal-based wealth management.

Implements Dixon & Halperin (2020), "G-Learner and GIRL: Goal Based Wealth Management with
Reinforcement Learning" (arXiv 2002.10990), the model from week 4 of Halperin's course
"Reinforcement Learning in Finance".

Model (dollar amounts; component 0 is the risk-free bond, 1..N-1 risky assets)
    state   x_t  positions before trading
    action  u_t  trades; the cash put in that period is c_t = 1'u_t (negative = withdrawal)
    next    x_{t+1} = A_t (x_t + u_t) + (x_t + u_t) o eps_t,  A_t = diag(1 + rbar_t),
            eps_t ~ N(0, Sigma_r) for the risky assets, 0 for the bond
    reward  R_t = -1'u_t - lambda E[(Phat_{t+1} - (1 + r_t)'(x_t + u_t))^2] - u_t' Omega u_t
            Phat_{t+1} = (1 - rho) B_t + rho * eta * 1'x_t    (target: a benchmark path B_t
            mixed with growth eta of the current portfolio)

G-learning with a Gaussian prior policy pi_0(u|x) = N(ubar + vbar x, Sigma_p) and inverse
temperature beta gives quadratic G- and F-functions and a Gaussian policy at every step,
computed in one backward pass (an entropy-regularised linear-quadratic regulator).

Where the paper's formulas are ambiguous, this code follows the derivation:
  - Omega enters Q^(uu) once (through the reward), not twice
  - the noise term in E[F(x_{t+1})] is a Hadamard product, Sigma_r o F^(xx) (it comes from
    E[(y o eps)' F (y o eps)])
  - the expected cash contribution is 1'(mean action), the sum over assets
  - F_t uses -1/2 (log|Sigma_p| + log|P|) with P the posterior precision; this constant does not
    affect the policy
  - the last step needs no special case: the recursion starts from F_T = 0
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Params:
    lam: float = 0.001        # penalty on missing the target
    eta: float = 1.01         # desired growth of the current portfolio per step
    rho: float = 0.4          # weight of the current portfolio in the target (1 - rho: benchmark)
    omega: float = 0.15       # quadratic trading cost, Omega = omega * I
    gamma: float = 0.95       # discount factor
    beta: float = 1000.0      # inverse temperature (larger = closer to the deterministic optimum)
    prior_var: float = 1e4    # variance of the Gaussian prior policy, dollars^2 (weak prior)


@dataclass
class Policy:
    """Gaussian policy per step: u ~ N(u0[t] + v[t] x, cov[t])."""
    u0: list
    v: list
    cov: list
    F: list                    # (Fxx, Fx, F0) per step, the value function of the policy

    def mean_action(self, t: int, x: np.ndarray) -> np.ndarray:
        return self.u0[t] + self.v[t] @ x

    def sample(self, t: int, x: np.ndarray, rng) -> np.ndarray:
        return rng.multivariate_normal(self.mean_action(t, x), self.cov[t])


def reward_coefficients(rbar: np.ndarray, sigma_r: np.ndarray, B: float, p: Params):
    """One-step reward as R = x'Rxx x + u'Rux x + u'Ruu u + x'Rx + u'Ru + R0 (all exact)."""
    n = len(rbar)
    a = 1.0 + rbar
    S = np.zeros((n, n))
    S[1:, 1:] = sigma_r
    S_hat = S + np.outer(a, a)                       # E[(1 + r)(1 + r)']
    h = p.rho * p.eta * np.ones(n)
    k = (1 - p.rho) * B
    Om = p.omega * np.eye(n)
    Rxx = -p.lam * (np.outer(h, h) - 2 * np.outer(h, a) + S_hat)
    Rxx = (Rxx + Rxx.T) / 2
    Rux = 2 * p.lam * np.outer(a, h) - 2 * p.lam * S_hat
    Ruu = -p.lam * S_hat - Om
    Rx = -2 * p.lam * k * h + 2 * p.lam * k * a
    Ru = -np.ones(n) + 2 * p.lam * k * a
    R0 = -p.lam * k ** 2
    return Rxx, Rux, Ruu, Rx, Ru, R0, S


def solve(rbar_path: np.ndarray, sigma_r: np.ndarray, B_path: np.ndarray, p: Params,
          ubar: np.ndarray | None = None, vbar: np.ndarray | None = None) -> Policy:
    """Backward pass over T steps. rbar_path: (T, n) expected returns per step (bond first);
    sigma_r: (n-1, n-1) or (T, n-1, n-1) covariance of risky returns per step; B_path: (T,)."""
    T, n = rbar_path.shape
    ubar = np.zeros(n) if ubar is None else ubar
    vbar = np.zeros((n, n)) if vbar is None else vbar
    Sp = p.prior_var * np.eye(n)
    Sp_inv = np.linalg.inv(Sp)
    logdet_Sp = np.linalg.slogdet(Sp)[1]
    Fxx, Fx, F0 = np.zeros((n, n)), np.zeros(n), 0.0          # F_T = 0
    u0s, vs, covs, Fs = [None] * T, [None] * T, [None] * T, [None] * T
    for t in range(T - 1, -1, -1):
        sr = sigma_r[t] if sigma_r.ndim == 3 else sigma_r
        Rxx, Rux, Ruu, Rx, Ru, R0, S = reward_coefficients(rbar_path[t], sr, B_path[t], p)
        A = np.diag(1.0 + rbar_path[t])
        M = A @ Fxx @ A + S * Fxx                              # E over next state; S o Fxx
        Qxx = Rxx + p.gamma * M
        Qux = Rux + 2 * p.gamma * M
        Quu = Ruu + p.gamma * M
        Qx = Rx + p.gamma * A @ Fx
        Qu = Ru + p.gamma * A @ Fx
        Q0 = R0 + p.gamma * F0
        P = Sp_inv - 2 * p.beta * Quu                          # posterior precision
        P = (P + P.T) / 2
        cov = np.linalg.inv(P)
        U = Sp_inv @ vbar + p.beta * Qux
        W = Sp_inv @ ubar + p.beta * Qu
        u0s[t] = cov @ W                                       # policy mean: u0 + v x
        vs[t] = cov @ U
        covs[t] = cov
        Fxx = Qxx + (U.T @ cov @ U - vbar.T @ Sp_inv @ vbar) / (2 * p.beta)
        Fxx = (Fxx + Fxx.T) / 2
        Fx = Qx + (U.T @ cov @ W - vbar.T @ Sp_inv @ ubar) / p.beta
        F0 = Q0 + (W @ cov @ W - ubar @ Sp_inv @ ubar - logdet_Sp - np.linalg.slogdet(P)[1]) / (2 * p.beta)
        Fs[t] = (Fxx.copy(), Fx.copy(), float(F0))
    return Policy(u0s, vs, covs, Fs)


def value(policy: Policy, t: int, x: np.ndarray) -> float:
    Fxx, Fx, F0 = policy.F[t]
    return float(x @ Fxx @ x + x @ Fx + F0)


def one_step_reward(x, u, r_realised, rbar, sigma_r, B, p: Params, expected: bool = True) -> float:
    """Reward of one step: expected version (as optimised) or with the realised return."""
    n = len(x)
    y = x + u
    target = (1 - p.rho) * B + p.rho * p.eta * x.sum()
    if expected:
        a = 1 + rbar
        S = np.zeros((n, n)); S[1:, 1:] = sigma_r
        sq = target ** 2 - 2 * target * a @ y + y @ (S + np.outer(a, a)) @ y
    else:
        sq = (target - (1 + r_realised) @ y) ** 2
    return float(-u.sum() - p.lam * sq - p.omega * u @ u)


def simulate(policy: Policy, x0, rbar_path, sigma_r, returns, B_path, p: Params, rng=None, stochastic=False):
    """Run the policy on one path of realised returns (T, n), bond first. Returns states,
    trades, contributions and rewards per step."""
    T, n = rbar_path.shape
    x = np.asarray(x0, float).copy()
    xs, us, cs, rs = [x.copy()], [], [], []
    for t in range(T):
        u = policy.sample(t, x, rng) if stochastic else policy.mean_action(t, x)
        sr = sigma_r[t] if sigma_r.ndim == 3 else sigma_r
        rs.append(one_step_reward(x, u, returns[t], rbar_path[t], sr, B_path[t], p, expected=False))
        x = (x + u) * (1 + returns[t])
        us.append(u); cs.append(u.sum()); xs.append(x.copy())
    return np.array(xs), np.array(us), np.array(cs), np.array(rs)
