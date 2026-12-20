"""
1D and 2D Numerical Quadrature Evaluators for Exact Order-Statistic Integral Representations
in Proposition 2 and Appendix A Winner-Takes-Most Selection Yardsticks.
"""

from __future__ import annotations

import math
import numpy as np
from scipy import integrate, special, stats

from kingmaking import require


def exact_lambda_mM(m: int, M: int, tail_bound: float = 12.0) -> float:
    """
    Proposition 2, Equation (5): Numerical adaptive quadrature evaluation of the exact
    order-statistic integral representation for Lambda_{m,M}, the expected average of the
    m largest of M independent standard normal draws:
        (1/m) * sum_{k=M-m+1}^M f_{(k:M)}(z) = (M/m) * phi(z) * I_{Phi(z)}(M-m, m).

    The integration window automatically expands with sqrt(2 ln M) for large candidate pools.
    """
    require(isinstance(m, (int, np.integer)) and isinstance(M, (int, np.integer)), "m and M must be integers.")
    require(not isinstance(m, bool) and not isinstance(M, bool), "m and M cannot be booleans.")
    require(1 <= m <= M, f"Require 1 <= m <= M, got m={m}, M={M}.")
    require(math.isfinite(float(tail_bound)) and float(tail_bound) > 0.0, f"Invalid tail_bound={tail_bound!r}.")
    if m == M:
        return 0.0

    bound = max(float(tail_bound), 8.5 + float(np.sqrt(2.0 * np.log(max(int(M), 2)))))

    def integrand(z: float) -> float:
        phi_z = stats.norm.pdf(z)
        cdf_z = stats.norm.cdf(z)
        return float(z * phi_z * special.betainc(M - m, m, cdf_z))

    val, _ = integrate.quad(integrand, -bound, bound, limit=250, epsabs=1e-13, epsrel=1e-13)
    return float((M / m) * val)


def exact_prob_winner_funded(
    Pi: float,
    m: int = 5,
    M: int = 100,
    sigma_q: float = 1.0,
    n_quad: int = 96,
    lower_bound: float = -12.0,
) -> float:
    """
    Appendix A (Winner-takes-most yardstick 1): Numerical Gauss-Legendre / Gauss-Hermite
    quadrature evaluation of the exact integral representation for the probability that
    the highest-quality team (argmax_j q_j) is among the m teams with highest ranking
    signal s_bar_j = q_j + e_bar_j, Var(e_bar_j) = 1 / Pi.

    Uses the exact quantile substitution u = Phi(z_1)^M in (0, 1) (absorbing the sharp
    M * phi(z_1) * Phi(z_1)^{M-1} extreme-value spike for arbitrarily large M) together
    with an adaptive [s_1 - 9*tau, s_1 + 9*tau] inner transition window and analytical
    normal-CDF upper tail so high-precision regimes (small tau) remain resolved.
    """
    require(isinstance(m, (int, np.integer)) and isinstance(M, (int, np.integer)), "m and M must be integers.")
    require(not isinstance(m, bool) and not isinstance(M, bool), "m and M cannot be booleans.")
    require(1 <= m <= M, f"Require 1 <= m <= M, got m={m}, M={M}.")
    require(math.isfinite(float(Pi)) and float(Pi) >= 0.0, f"Pi must be finite and >= 0, got {Pi!r}.")
    require(math.isfinite(float(sigma_q)) and float(sigma_q) > 0.0, f"sigma_q must be finite and > 0, got {sigma_q!r}.")
    require(math.isfinite(float(lower_bound)), f"lower_bound must be finite, got {lower_bound!r}.")
    require(n_quad >= 16, f"n_quad must be >= 16, got {n_quad}.")
    if m >= M:
        return 1.0
    if Pi <= 0.0:
        return float(m / M)
    tau = 1.0 / (sigma_q * np.sqrt(float(Pi)))

    gl_x, gl_w = np.polynomial.legendre.leggauss(int(n_quad))
    u_nodes = 0.5 * (gl_x + 1.0)
    u_weights = 0.5 * gl_w

    log_phi_cdf = np.log(u_nodes) / float(M)
    phi_cdf_z1 = np.exp(log_phi_cdf)[:, None]
    sf_z1 = -np.expm1(log_phi_cdf)[:, None]
    z1 = np.where(
        log_phi_cdf[:, None] > -0.5,
        -special.ndtri(np.clip(sf_z1, 1e-300, 1.0 - 1e-16)),
        special.ndtri(np.clip(phi_cdf_z1, 1e-300, 1.0 - 1e-16)),
    )

    gh_x, gh_w = np.polynomial.hermite.hermgauss(int(n_quad))
    e1 = (tau * np.sqrt(2.0) * gh_x)[None, :]
    e_weights = (gh_w / np.sqrt(np.pi))[None, :]
    s1 = z1 + e1

    low_cut = min(float(lower_bound), -10.0 - float(np.sqrt(2.0 * np.log(max(int(M), 2)))))
    a = np.minimum(z1, np.maximum(low_cut, s1 - 9.0 * tau))
    b = np.minimum(z1, np.maximum(low_cut, s1 + 9.0 * tau))

    half_len = 0.5 * (b - a)
    mid = 0.5 * (b + a)
    x_grid = mid[:, :, None] + half_len[:, :, None] * gl_x[None, None, :]

    integrand = stats.norm.pdf(x_grid) * stats.norm.cdf((x_grid - s1[:, :, None]) / tau)
    p_mid = half_len * np.sum(integrand * gl_w[None, None, :], axis=2)
    p_tail = np.maximum(0.0, phi_cdf_z1 - stats.norm.cdf(b))
    p_plus = p_mid + p_tail

    theta = np.clip(p_plus / np.maximum(phi_cdf_z1, 1e-300), 0.0, 1.0)
    cond_prob = special.betainc(M - m, m, 1.0 - theta)
    joint_weights = u_weights[:, None] * e_weights
    return float(np.clip(np.sum(cond_prob * joint_weights), 0.0, 1.0))


def exact_expected_max_funded_quality(
    Pi: float,
    m: int = 5,
    M: int = 100,
    q_bar: float = 0.0,
    sigma_q: float = 1.0,
    n_grid: int = 320,
    grid_bound: float = 8.0,
) -> float:
    """
    Appendix A (Winner-takes-most yardstick 2): Numerical composite-trapezoid evaluation
    of the exact conditional order-statistic integral representation for E[max_{j in funded} q_j],
    conditioning on the (M-m)-th standardized signal threshold T above which the m funded
    teams are conditionally i.i.d. draws from (q | s_bar > T).
    """
    require(isinstance(m, (int, np.integer)) and isinstance(M, (int, np.integer)), "m and M must be integers.")
    require(not isinstance(m, bool) and not isinstance(M, bool), "m and M cannot be booleans.")
    require(1 <= m <= M, f"Require 1 <= m <= M, got m={m}, M={M}.")
    require(math.isfinite(float(Pi)) and float(Pi) >= 0.0, f"Pi must be finite and >= 0, got {Pi!r}.")
    require(math.isfinite(float(q_bar)), f"q_bar must be finite, got {q_bar!r}.")
    require(math.isfinite(float(sigma_q)) and float(sigma_q) > 0.0, f"sigma_q must be finite and > 0, got {sigma_q!r}.")
    require(math.isfinite(float(grid_bound)) and float(grid_bound) > 0.0, f"grid_bound must be > 0, got {grid_bound!r}.")
    require(n_grid >= 64, f"n_grid must be >= 64, got {n_grid}.")
    if m == M:
        return float(q_bar + sigma_q * exact_lambda_mM(1, M))
    if Pi <= 0.0:
        return float(q_bar + sigma_q * exact_lambda_mM(1, m))

    tau = 1.0 / (sigma_q * np.sqrt(float(Pi)))
    sigma_s_ratio = np.sqrt(1.0 + tau ** 2)
    bound = max(float(grid_bound), 6.5 + float(np.sqrt(2.0 * np.log(max(int(M), 2)))))

    z = np.linspace(-bound, bound, int(n_grid))
    dz = z[1] - z[0]
    phi_z = stats.norm.pdf(z)

    s_tilde = np.linspace(-bound, bound, int(n_grid))
    u = stats.norm.cdf(s_tilde)
    one_minus_u = stats.norm.sf(s_tilde)
    phi_s = stats.norm.pdf(s_tilde)

    log_coeff = (
        special.gammaln(M + 1)
        - special.gammaln(M - m)
        - special.gammaln(m + 1)
    )
    log_f_order = (
        log_coeff
        + (M - m - 1) * np.log(np.maximum(u, 1e-300))
        + m * np.log(np.maximum(one_minus_u, 1e-300))
        + np.log(np.maximum(phi_s, 1e-300))
    )
    f_order = np.exp(log_f_order)

    t_scaled = sigma_s_ratio * s_tilde[:, None]
    prob_above_T_given_z = stats.norm.cdf((z[None, :] - t_scaled) / tau)
    joint_num = phi_z[None, :] * prob_above_T_given_z
    g_cond = joint_num / np.maximum(one_minus_u[:, None], 1e-300)

    G_cond = np.zeros_like(g_cond)
    G_cond[:, 1:] = np.cumsum(0.5 * (g_cond[:, :-1] + g_cond[:, 1:]) * dz, axis=1)
    row_totals = np.maximum(G_cond[:, -1:], 1e-300)
    G_cond = np.clip(G_cond / row_totals, 0.0, 1.0)

    G_pow_m = G_cond ** m
    integrand_max = np.where(z[None, :] >= 0.0, 1.0 - G_pow_m, -G_pow_m)
    mu_max = integrate.trapezoid(integrand_max, z, axis=1)

    expected_std_max = float(integrate.trapezoid(mu_max * f_order, s_tilde))
    return float(q_bar + sigma_q * expected_std_max)


def audit_quadrature_convergence(
    Pi_values: tuple[float, ...] = (0.05, 1.0, 4.5, 50.0),
    M_values: tuple[int, ...] = (20, 100, 500),
    m: int = 5,
) -> dict:
    """
    Audits numerical convergence of all three order-statistic evaluators across quadrature
    orders, composite grid densities, tail cutoffs, and extreme precision / pool regimes.
    """
    max_lambda_tail_diff = 0.0
    max_prob_order_diff = 0.0
    max_prob_standard_diff = 0.0
    max_emax_grid_diff = 0.0

    for M_val in M_values:
        l_std = exact_lambda_mM(m, M_val, tail_bound=11.0)
        l_wide = exact_lambda_mM(m, M_val, tail_bound=15.0)
        max_lambda_tail_diff = max(max_lambda_tail_diff, abs(l_std - l_wide))

        for Pi_val in Pi_values:
            p_96 = exact_prob_winner_funded(Pi_val, m=m, M=M_val, n_quad=96, lower_bound=-12.0)
            p_128 = exact_prob_winner_funded(Pi_val, m=m, M=M_val, n_quad=128, lower_bound=-15.0)
            diff_p = abs(p_96 - p_128)
            max_prob_order_diff = max(max_prob_order_diff, diff_p)
            if Pi_val >= 0.25 or M_val <= 100:
                max_prob_standard_diff = max(max_prob_standard_diff, diff_p)

            e_320 = exact_expected_max_funded_quality(Pi_val, m=m, M=M_val, n_grid=320, grid_bound=8.0)
            e_640 = exact_expected_max_funded_quality(Pi_val, m=m, M=M_val, n_grid=640, grid_bound=10.0)
            max_emax_grid_diff = max(max_emax_grid_diff, abs(e_320 - e_640))

    require(max_lambda_tail_diff < 1e-11, f"Lambda quadrature tail drift too large: {max_lambda_tail_diff:.3e}")
    require(max_prob_standard_diff < 5e-6, f"Winner-prob standard quadrature drift too large: {max_prob_standard_diff:.3e}")
    require(max_prob_order_diff < 5e-5, f"Winner-prob extreme quadrature order drift too large: {max_prob_order_diff:.3e}")
    require(max_emax_grid_diff < 1.5e-3, f"Max-funded-quality grid drift too large: {max_emax_grid_diff:.3e}")

    return {
        "max_lambda_tail_diff": float(max_lambda_tail_diff),
        "max_prob_quad_standard_diff": float(max_prob_standard_diff),
        "max_prob_quad_96_vs_128_diff": float(max_prob_order_diff),
        "max_emax_grid_320_vs_640_diff": float(max_emax_grid_diff),
    }
