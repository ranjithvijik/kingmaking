"""
Exact 1D/2D Gaussian and Order-Statistic Quadrature Routines
for Proposition 2 and Appendix A Winner-Takes-Most Selection Yardsticks.
"""

import numpy as np
from scipy import integrate, special, stats


def exact_lambda_mM(m: int, M: int) -> float:
    """
    Proposition 2, Equation (5): Exact expected average Lambda_{m,M} of the
    m largest of M independent standard normal draws, computed via 1D Gaussian
    quadrature over the exact order-statistic sum density:
        (1/m) * sum_{k=M-m+1}^M f_{(k:M)}(z) = (M/m) * phi(z) * I_{Phi(z)}(M-m, m).
    """
    if m == M:
        return 0.0
    if not (1 <= m < M):
        raise ValueError(f"Require 1 <= m <= M, got m={m}, M={M}")

    def integrand(z: float) -> float:
        phi_z = stats.norm.pdf(z)
        cdf_z = stats.norm.cdf(z)
        return float(z * phi_z * special.betainc(M - m, m, cdf_z))

    val, _ = integrate.quad(integrand, -12.0, 12.0, limit=200, epsabs=1e-13, epsrel=1e-13)
    return float((M / m) * val)


def exact_prob_winner_funded(
    Pi: float, m: int = 5, M: int = 100, sigma_q: float = 1.0, n_quad: int = 64
) -> float:
    """
    Appendix A (Winner-takes-most yardstick 1): Exact probability that the
    highest-quality team (argmax_j q_j) is among the m teams with highest
    ranking signal s_bar_j = q_j + e_bar_j, Var(e_bar_j) = 1 / Pi.
    Evaluated via vectorized Gauss-Hermite / Gauss-Legendre quadrature.
    """
    if m >= M:
        return 1.0
    if Pi <= 0.0:
        return float(m / M)
    tau = 1.0 / (sigma_q * np.sqrt(Pi))

    gh_x, gh_w = np.polynomial.hermite.hermgauss(n_quad)
    z_nodes = np.sqrt(2.0) * gh_x
    probs = gh_w / np.sqrt(np.pi)

    gl_x, gl_w = np.polynomial.legendre.leggauss(n_quad)
    lower = -10.0

    z1 = z_nodes[:, None]
    e1 = tau * z_nodes[None, :]
    s1 = z1 + e1

    half_len = 0.5 * (z1 - lower)
    mid = 0.5 * (z1 + lower)
    x_grid = mid[:, :, None] + half_len[:, :, None] * gl_x[None, None, :]

    integrand = stats.norm.pdf(x_grid) * stats.norm.cdf((x_grid - s1[:, :, None]) / tau)
    p_plus = half_len * np.sum(integrand * gl_w[None, None, :], axis=2)

    phi_cdf_z1 = stats.norm.cdf(z1)
    theta = np.clip(p_plus / np.maximum(phi_cdf_z1, 1e-300), 0.0, 1.0)

    cond_prob = (phi_cdf_z1 ** (M - 1)) * special.betainc(M - m, m, 1.0 - theta)
    joint_weights = probs[:, None] * probs[None, :]
    return float(M * np.sum(cond_prob * joint_weights))


def exact_expected_max_funded_quality(
    Pi: float,
    m: int = 5,
    M: int = 100,
    q_bar: float = 0.0,
    sigma_q: float = 1.0,
    n_grid: int = 320,
) -> float:
    """
    Appendix A (Winner-takes-most yardstick 2): Exact expected quality of the
    best funded team, E[max_{j in funded} q_j].
    Conditions on the (M-m)-th order statistic T of standardized signal S_tilde,
    above which the m funded teams are conditionally i.i.d. draws from (q | s_bar > T).
    """
    if m == M:
        return q_bar + sigma_q * exact_lambda_mM(1, M)
    if not (1 <= m < M):
        raise ValueError(f"Require 1 <= m <= M, got m={m}, M={M}")

    tau = 1.0 / (sigma_q * np.sqrt(Pi))
    sigma_s_ratio = np.sqrt(1.0 + tau ** 2)

    z = np.linspace(-7.5, 7.5, n_grid)
    dz = z[1] - z[0]
    phi_z = stats.norm.pdf(z)

    s_tilde = np.linspace(-7.5, 7.5, n_grid)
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
