import numpy as np
import pytest

from glearner import Params, one_step_reward, reward_coefficients, simulate, solve, value


def _setup(n=4, T=6, seed=0):
    rng = np.random.default_rng(seed)
    rbar = np.column_stack([np.full(T, 0.005), rng.uniform(0.0, 0.03, (T, n - 1))])
    L = rng.normal(0, 0.05, (n - 1, n - 1))
    sigma = L @ L.T + 0.002 * np.eye(n - 1)
    B = 1000 * 1.02 ** np.arange(1, T + 1)
    x0 = np.full(n, 250.0)
    return rng, rbar, sigma, B, x0


def test_reward_expansion_matches_direct_formula():
    rng, rbar, sigma, B, x0 = _setup()
    p = Params()
    Rxx, Rux, Ruu, Rx, Ru, R0, _ = reward_coefficients(rbar[0], sigma, B[0], p)
    for _ in range(5):
        x, u = rng.uniform(0, 500, 4), rng.normal(0, 50, 4)
        quad = x @ Rxx @ x + u @ Rux @ x + u @ Ruu @ u + x @ Rx + u @ Ru + R0
        assert np.isclose(quad, one_step_reward(x, u, None, rbar[0], sigma, B[0], p), rtol=1e-9)


def test_one_step_policy_is_the_reward_maximiser():
    rng, rbar, sigma, B, x0 = _setup(T=1)
    p = Params(beta=1e6, prior_var=1e8)                  # near-deterministic, flat prior
    pol = solve(rbar, sigma, B, p)
    Rxx, Rux, Ruu, Rx, Ru, R0, _ = reward_coefficients(rbar[0], sigma, B[0], p)
    u_star = np.linalg.solve(-2 * Ruu, Rux @ x0 + Ru)    # gradient of the quadratic = 0
    assert np.allclose(pol.mean_action(0, x0), u_star, rtol=1e-4, atol=1e-3)


def test_noise_term_uses_hadamard_product():
    """E[F(x')] for x' = A y + y o eps must equal the formula used in the backward pass."""
    rng, rbar, sigma, B, x0 = _setup()
    n = 4
    F = rng.normal(0, 1, (n, n)); F = F @ F.T
    A = np.diag(1 + rbar[0]); y = rng.uniform(100, 300, n)
    S = np.zeros((n, n)); S[1:, 1:] = sigma
    eps = np.column_stack([np.zeros(200_000), rng.multivariate_normal(np.zeros(n - 1), sigma, 200_000)])
    xn = (A @ y)[None, :] + y[None, :] * eps
    mc = np.einsum("ij,jk,ik->i", xn, F, xn).mean()
    assert np.isclose(mc, y @ (A @ F @ A + S * F) @ y, rtol=5e-3)


def test_value_function_matches_monte_carlo():
    """F_0(x0) = expected discounted reward of the (near-deterministic) policy."""
    rng, rbar, sigma, B, x0 = _setup(T=6)
    p = Params(beta=1e6, prior_var=1e8)
    pol = solve(rbar, sigma, B, p)
    totals = []
    for _ in range(4000):
        r = np.column_stack([rbar[:, 0], rbar[:, 1:] + rng.multivariate_normal(np.zeros(3), sigma, len(rbar))])
        x, tot = x0.copy(), 0.0
        for t in range(len(rbar)):
            u = pol.mean_action(t, x)
            tot += p.gamma ** t * one_step_reward(x, u, None, rbar[t], sigma, B[t], p, expected=True)
            x = (x + u) * (1 + r[t])
        totals.append(tot)
    mc = np.mean(totals)
    assert np.isclose(value(pol, 0, x0), mc, rtol=0.02), (value(pol, 0, x0), mc)


def test_policy_beats_doing_nothing_and_random_trades():
    rng, rbar, sigma, B, x0 = _setup(T=6)
    p = Params()
    pol = solve(rbar, sigma, B, p)

    def score(act):
        tot = []
        for s in range(500):
            g = np.random.default_rng(s)
            r = np.column_stack([rbar[:, 0], rbar[:, 1:] + g.multivariate_normal(np.zeros(3), sigma, len(rbar))])
            x, val = x0.copy(), 0.0
            for t in range(len(rbar)):
                u = act(t, x, g)
                val += p.gamma ** t * one_step_reward(x, u, None, rbar[t], sigma, B[t], p, expected=True)
                x = (x + u) * (1 + r[t])
            tot.append(val)
        return np.mean(tot)
    best = score(lambda t, x, g: pol.mean_action(t, x))
    assert best > score(lambda t, x, g: np.zeros(4))
    assert best > score(lambda t, x, g: pol.mean_action(t, x) + g.normal(0, 20, 4))


def test_simulate_books_contributions_as_sum_of_trades():
    rng, rbar, sigma, B, x0 = _setup(T=3)
    p = Params()
    pol = solve(rbar, sigma, B, p)
    r = np.column_stack([rbar[:, 0], rbar[:, 1:]])
    xs, us, cs, _ = simulate(pol, x0, rbar, sigma, r, B, p)
    assert np.allclose(cs, us.sum(axis=1))
    assert np.allclose(xs[1], (x0 + us[0]) * (1 + r[0]))
