"""
1D and 2D Numerical Quadrature Evaluators for Exact Order-Statistic Integral Representations
in Proposition 2 and Appendix A Winner-Takes-Most Selection Yardsticks.
"""

from __future__ import annotations

import functools
import math
import numpy as np
from scipy import integrate, special, stats

from kingmaking import require


@functools.lru_cache(maxsize=64)
def _cached_leggauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(int(n))
    x.setflags(write=False)
    w.setflags(write=False)
    return x, w


@functools.lru_cache(maxsize=32)
def _cached_sin2_outer_rule(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Endpoint-smoothed outer quantile rule u = sin^2(pi*t/2), 1 - u = cos^2(pi*t/2) on t in (0, 1),
    preserving full float64 precision near both u -> 0+ and 1 - u -> 0+ down to 10^{-300}.
    """
    gx, gw = _cached_leggauss(int(n))
    t = 0.5 * (gx + 1.0)
    sin_h = np.sin(0.5 * np.pi * t)
    cos_h = np.cos(0.5 * np.pi * t)
    u = sin_h * sin_h
    one_minus_u = cos_h * cos_h
    weights = 0.25 * np.pi * np.sin(np.pi * t) * gw
    for arr in (t, sin_h, one_minus_u, u, weights):
        arr.setflags(write=False)
    return t, sin_h, u, one_minus_u, weights


@functools.lru_cache(maxsize=16)
def _cached_legendre_right_tail_matrix(k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds the exact K x K spectral Legendre upper-tail integration operator M_right on [-1, 1]
    such that for any degree <= K-1 polynomial sampled at GL nodes x_j, (f @ M_right)_i = int_{x_i}^1 f(t) dt.
    """
    x, w = _cached_leggauss(int(k))
    P = np.polynomial.legendre.legvander(x, k - 1)
    norm_factor = 0.5 * (2.0 * np.arange(k, dtype=float) + 1.0)
    P_ext = np.polynomial.legendre.legvander(x, k)
    J = np.zeros((k, k), dtype=float)
    J[0, :] = 1.0 - x
    for deg in range(1, k):
        J[deg, :] = (P_ext[:, deg - 1] - P_ext[:, deg + 1]) / (2.0 * deg + 1.0)
    m_right = (w[:, None] * P * norm_factor[None, :]) @ J
    m_right.setflags(write=False)
    return x, w, m_right


@functools.lru_cache(maxsize=256)
def _cached_std_max_order_stat(k: int) -> float:
    """Cached E[max(Z_1, ..., Z_k)] for standard normal draws (k >= 1)."""
    if k <= 1:
        return 0.0
    return float(exact_lambda_mM(1, int(k)))


def exact_lambda_mM(m: int, M: int, tail_bound: float = 12.0) -> float:
    """
    Proposition 2, Equation (5): Numerical adaptive quadrature evaluation of the exact
    order-statistic integral representation for Lambda_{m,M}, the expected average of the
    m largest of M independent standard normal draws:
        (1/m) * sum_{k=M-m+1}^M f_{(k:M)}(z) = (M/m) * phi(z) * I_{Phi(z)}(M-m, m).

    The integration window automatically expands with sqrt(2 ln M) and passes analytical
    transition breakpoints to QUADPACK so arbitrarily large candidate pools remain resolved.
    """
    require(isinstance(m, (int, np.integer)) and isinstance(M, (int, np.integer)), "m and M must be integers.")
    require(not isinstance(m, bool) and not isinstance(M, bool), "m and M cannot be booleans.")
    require(1 <= m <= M, f"Require 1 <= m <= M, got m={m}, M={M}.")
    require(math.isfinite(float(tail_bound)) and float(tail_bound) > 0.0, f"Invalid tail_bound={tail_bound!r}.")
    if m == M:
        return 0.0

    bound = max(float(tail_bound), 8.5 + float(np.sqrt(2.0 * np.log(max(int(M), 2)))))
    p_cut = float(M - m) / float(M)
    z_cut = float(special.ndtri(np.clip(p_cut, 1e-15, 1.0 - 1e-15)))
    z_top = float(np.sqrt(2.0 * np.log(max(int(M), 2))))
    pts = sorted({p for p in (0.0, z_cut, z_top) if -bound < p < bound})

    def integrand(z: float) -> float:
        phi_z = stats.norm.pdf(z)
        cdf_z = stats.norm.cdf(z)
        return float(z * phi_z * special.betainc(M - m, m, cdf_z))

    val, _ = integrate.quad(
        integrand,
        -bound,
        bound,
        points=pts,
        limit=300,
        epsabs=1e-13,
        epsrel=1e-13,
    )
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
    Appendix A (Winner-takes-most yardstick 1): Adaptive multi-panel Gauss-Legendre /
    Genz (2004) Bivariate-Normal quadrature evaluation of the exact probability that
    the highest-quality team (argmax_j q_j) is among the m teams with highest ranking
    signal s_bar_j = q_j + e_bar_j, Var(e_bar_j) = 1 / Pi.

    Combines:
      1. Endpoint-smoothed quantile substitution u = Phi(z_1)^M = sin^2(pi*t/2) so both
         u -> 0+ and 1 - u -> 0+ (down to 10^{-300}) are resolved without float64 clipping.
      2. Overflow-safe inverse noise scale gamma = sigma_q * sqrt(Pi) (never dividing by
         zero as Pi -> 0+, guaranteeing exact continuity to m / M at Pi = 10^{-20}..10^{-300}).
      3. Adaptive 3-panel Gauss-Legendre refinement in standard-normal noise eps_1 around
         each z_1's rank-selection transition where I_{1-theta(z_1, eps_1)}(M-m, m) switches
         from 0 to 1 over width O(1 / sqrt(M)).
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

    gamma = float(sigma_q) * math.sqrt(float(Pi))
    if gamma <= 0.0:
        return float(m / M)
    hyp = math.hypot(1.0, gamma)
    inv_hyp = gamma / hyp
    tau_inv_hyp = 1.0 / hyp

    t_nodes, sin_h, _, one_minus_u, u_weights = _cached_sin2_outer_rule(int(n_quad))
    inv_M = 1.0 / float(M)
    log_u = np.where(t_nodes <= 0.5, 2.0 * np.log(np.maximum(sin_h, 1e-300)), np.log1p(-one_minus_u))
    log_phi_cdf = log_u * inv_M
    phi_cdf_z1 = np.exp(log_phi_cdf)
    sf_z1 = np.where(
        one_minus_u < 1e-7,
        (one_minus_u * inv_M) * (1.0 + 0.5 * (1.0 - inv_M) * one_minus_u),
        -np.expm1(log_phi_cdf),
    )
    z1 = np.where(
        t_nodes > 0.5,
        -special.ndtri(np.clip(sf_z1, 1e-300, 0.5)),
        special.ndtri(np.clip(phi_cdf_z1, 1e-300, 0.999999)),
    )

    e_max = 9.5
    haz = stats.norm.pdf(z1) / np.maximum(phi_cdf_z1, 1e-300)
    mu_trunc = -haz
    var_trunc = np.clip(1.0 - z1 * haz - haz * haz, 1e-6, 1.0)
    eff_sd_over_tau = np.hypot(np.sqrt(var_trunc) * gamma, 1.0)
    p0 = float(m) / float(M)
    z_p0 = float(special.ndtri(np.clip(p0, 1e-15, 1.0 - 1e-15)))
    phi_zp0 = max(float(stats.norm.pdf(z_p0)), 1e-12)
    eps_center = (mu_trunc - z1) * gamma - eff_sd_over_tau * z_p0
    beta_sd = math.sqrt((p0 * (1.0 - p0)) / float(M + 1))
    eps_hw = np.clip(9.0 * eff_sd_over_tau * (beta_sd / phi_zp0), 1e-4, e_max)
    e_lo = np.clip(eps_center - eps_hw, -e_max, e_max)
    e_hi = np.clip(eps_center + eps_hw, -e_max, e_max)

    n_side = max(16, int(n_quad) // 5)
    n_mid = max(36, int(n_quad) - 2 * n_side)
    xs_s, ws_s = _cached_leggauss(n_side)
    xs_m, ws_m = _cached_leggauss(n_mid)

    e_left_mid = 0.5 * (-e_max + e_lo)
    e_right_mid = 0.5 * (e_hi + e_max)
    panel_edges = [
        (np.full_like(e_lo, -e_max), e_left_mid, xs_s, ws_s),
        (e_left_mid, e_lo, xs_s, ws_s),
        (e_lo, e_hi, xs_m, ws_m),
        (e_hi, e_right_mid, xs_s, ws_s),
        (e_right_mid, np.full_like(e_hi, e_max), xs_s, ws_s),
    ]
    eps_parts = []
    w_parts = []
    for pa, pb, px, pw in panel_edges:
        hl_p = 0.5 * (pb - pa)[:, None]
        md_p = 0.5 * (pb + pa)[:, None]
        eps_parts.append(md_p + hl_p * px[None, :])
        w_parts.append(hl_p * pw[None, :])
    eps1 = np.hstack(eps_parts)
    dx_w = np.hstack(w_parts)
    e_weights = stats.norm.pdf(eps1) * dx_w

    gxi, gwi = _cached_leggauss(20)
    z1_col = z1[:, None]
    cdf_col = phi_cdf_z1[:, None]
    if gamma <= 5.0:
        kv = -(z1_col * inv_hyp + tau_inv_hyp * eps1)
        half_asin = -0.5 * math.asin(min(1.0, max(-1.0, inv_hyp)))
        th = half_asin * (gxi + 1.0)
        sin_t = np.sin(th)[None, None, :]
        inv_2cos2 = (0.5 / (np.cos(th) ** 2))[None, None, :]
        w_g = ((half_asin / (2.0 * math.pi)) * gwi)[None, None, :]
        expo = -(
            (z1_col ** 2)[:, :, None]
            + (kv ** 2)[:, :, None]
            - (2.0 * z1_col * kv)[:, :, None] * sin_t
        ) * inv_2cos2
        p_plus = cdf_col * stats.norm.cdf(kv) + np.sum(w_g * np.exp(expo), axis=2)
    else:
        tau = 1.0 / gamma
        s1 = z1_col + tau * eps1
        low_cut = min(float(lower_bound), -10.0 - float(np.sqrt(2.0 * np.log(max(int(M), 2)))))
        a = np.minimum(z1_col, np.maximum(low_cut, s1 - 9.0 * tau))
        b = np.minimum(z1_col, np.maximum(low_cut, s1 + 9.0 * tau))
        hl = 0.5 * (b - a)
        md = 0.5 * (b + a)
        xg = md[:, :, None] + hl[:, :, None] * gxi[None, None, :]
        ig = stats.norm.pdf(xg) * stats.norm.cdf((xg - s1[:, :, None]) * gamma)
        p_mid = hl * np.sum(ig * gwi[None, None, :], axis=2)
        p_tail = np.maximum(0.0, cdf_col - stats.norm.cdf(b))
        p_plus = p_mid + p_tail

    theta = np.clip(p_plus / np.maximum(cdf_col, 1e-300), 0.0, 1.0)
    cond_prob = special.betainc(M - m, m, 1.0 - theta)
    return float(np.clip(np.sum(u_weights[:, None] * e_weights * cond_prob), 0.0, 1.0))


def _eval_spectral_expected_std_max(
    gamma: float,
    m: int,
    M: int,
    n_outer: int,
    k_inner: int,
    bound: float,
) -> tuple[float, float, float]:
    """
    Evaluates E[max_{j in funded} Z_j] via Beta(M-m, m+1) quantile outer quadrature and
    multi-panel spectral Legendre upper-tail integration split strictly at z = 0.
    Returns (expected_std_max, outer_probability_mass, max_conditional_density_error).
    """
    hyp = math.hypot(1.0, gamma)
    gx, gw, mr = _cached_legendre_right_tail_matrix(int(k_inner))
    _, _, q_u, om_qu, q_w = _cached_sin2_outer_rule(int(n_outer))
    outer_mass = float(np.sum(q_w))

    u = special.betaincinv(M - m, m + 1, q_u)
    omu = special.betaincinv(m + 1, M - m, om_qu)
    s_tilde = np.where(
        u <= 0.5,
        special.ndtri(np.clip(u, 1e-300, 0.5)),
        -special.ndtri(np.clip(omu, 1e-300, 1.0)),
    )
    sh = s_tilde * hyp
    n_q = len(q_u)
    z_peak = math.sqrt(2.0 * math.log(max(int(M), 2)))

    if gamma > 0.25:
        z_cut = np.clip(sh / gamma, -bound, bound)
        hw = min(3.0, 8.5 / gamma)
        c_lo = np.clip(z_cut - hw, -bound, bound)
        c_hi = np.clip(z_cut + hw, -bound, bound)
    else:
        c_lo = np.full(n_q, -2.0)
        c_hi = np.full(n_q, 2.0)

    neg_pts = np.sort(
        np.column_stack([
            np.full(n_q, -bound),
            np.full(n_q, -min(3.0, 0.5 * bound)),
            np.minimum(c_lo, 0.0),
            np.minimum(c_hi, 0.0),
            np.zeros(n_q),
        ]),
        axis=1,
    )
    pos_pts = np.sort(
        np.column_stack([
            np.zeros(n_q),
            np.full(n_q, min(2.0, 0.6 * z_peak + 0.5)),
            np.full(n_q, min(bound - 0.5, z_peak + 1.0)),
            np.maximum(c_lo, 0.0),
            np.maximum(c_hi, 0.0),
            np.full(n_q, bound),
        ]),
        axis=1,
    )

    a_all = np.hstack([neg_pts[:, :-1], pos_pts[:, :-1]])
    b_all = np.hstack([neg_pts[:, 1:], pos_pts[:, 1:]])
    n_neg_pan = neg_pts.shape[1] - 1
    n_tot_pan = a_all.shape[1]
    hl = 0.5 * (b_all - a_all)
    md = 0.5 * (b_all + a_all)

    z_grid = md[:, :, None] + hl[:, :, None] * gx[None, None, :]
    w_grid = hl[:, :, None] * gw[None, None, :]
    g_vals = (
        stats.norm.pdf(z_grid)
        * stats.norm.cdf(gamma * z_grid - sh[:, None, None])
        / np.maximum(omu[:, None, None], 1e-300)
    )
    pan_masses = np.sum(g_vals * w_grid, axis=2)
    total_mass = np.sum(pan_masses, axis=1)
    max_mass_err = float(np.max(np.abs(total_mass - 1.0)))

    right_cum = np.zeros(n_q, dtype=float)
    mu_max = np.zeros(n_q, dtype=float)
    for p_idx in range(n_tot_pan - 1, -1, -1):
        gp = g_vals[:, p_idx, :]
        gbar_p = right_cum[:, None] + hl[:, p_idx : p_idx + 1] * (gp @ mr)
        right_cum = right_cum + pan_masses[:, p_idx]
        gbar_norm = np.clip(gbar_p / np.maximum(total_mass[:, None], 1e-300), 0.0, 1.0)
        safe_arg = np.where(gbar_norm < 1.0, -gbar_norm, -0.5)
        log_G = np.where(gbar_norm < 1.0, np.log1p(safe_arg), -np.inf)
        if p_idx >= n_neg_pan:
            ig = np.where(gbar_norm < 1.0, -np.expm1(float(m) * log_G), 1.0)
        else:
            ig = np.where(gbar_norm < 1.0, -np.exp(float(m) * log_G), 0.0)
        mu_max += np.sum(ig * w_grid[:, p_idx, :], axis=1)

    return float(np.sum(q_w * mu_max)), outer_mass, max_mass_err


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
    Appendix A (Winner-takes-most yardstick 2): Beta-quantile & spectral multi-panel
    Gauss-Legendre evaluation of the exact conditional order-statistic integral for
    E[max_{j in funded} q_j], conditioning on the (M-m)-th standardized signal threshold
    U = Phi(S_tilde_{(M-m:M)}) ~ Beta(M-m, m+1).

    Automatically refines resolution if conditional probability density normalization
    drifts, verifies that both outer and inner integrated probability densities equal 1
    within tight tolerance, and verifies via require() that E[max_{j in funded} q_j]
    lies between the random-selection benchmark E[q_{(m:m)}] and the perfect-selection
    benchmark E[q_{(M:M)}].
    """
    require(isinstance(m, (int, np.integer)) and isinstance(M, (int, np.integer)), "m and M must be integers.")
    require(not isinstance(m, bool) and not isinstance(M, bool), "m and M cannot be booleans.")
    require(1 <= m <= M, f"Require 1 <= m <= M, got m={m}, M={M}.")
    require(math.isfinite(float(Pi)) and float(Pi) >= 0.0, f"Pi must be finite and >= 0, got {Pi!r}.")
    require(math.isfinite(float(q_bar)), f"q_bar must be finite, got {q_bar!r}.")
    require(math.isfinite(float(sigma_q)) and float(sigma_q) > 0.0, f"sigma_q must be finite and > 0, got {sigma_q!r}.")
    require(math.isfinite(float(grid_bound)) and float(grid_bound) > 0.0, f"grid_bound must be > 0, got {grid_bound!r}.")
    require(n_grid >= 64, f"n_grid must be >= 64, got {n_grid}.")

    m_int = int(m)
    M_int = int(M)
    random_std = _cached_std_max_order_stat(m_int)
    perfect_std = _cached_std_max_order_stat(M_int)
    if m_int == M_int:
        return float(q_bar + sigma_q * perfect_std)
    if Pi <= 0.0:
        return float(q_bar + sigma_q * random_std)

    gamma = float(sigma_q) * math.sqrt(float(Pi))
    if gamma <= 0.0:
        return float(q_bar + sigma_q * random_std)

    n_outer = max(32, min(192, (int(n_grid) // 5) + 8))
    k_inner = max(20, min(96, int(n_grid) // 10))
    bound = max(float(grid_bound), 7.0 + math.sqrt(2.0 * math.log(max(M_int, 2))))

    expected_std_max, outer_mass, max_mass_err = _eval_spectral_expected_std_max(
        gamma, m_int, M_int, n_outer=n_outer, k_inner=k_inner, bound=bound
    )
    if max_mass_err > 1e-6:
        expected_std_max, outer_mass, max_mass_err = _eval_spectral_expected_std_max(
            gamma,
            m_int,
            M_int,
            n_outer=max(n_outer, 96),
            k_inner=min(96, max(48, 2 * k_inner)),
            bound=bound + 3.0,
        )

    require(
        abs(outer_mass - 1.0) < 1e-10,
        f"Outer Beta-quantile probability density failed to integrate to 1: {outer_mass:.12f}",
    )
    require(
        max_mass_err < 1e-4,
        f"Conditional funded-quality density integral deviated from 1 by {max_mass_err:.3e} for (Pi={Pi}, m={m_int}, M={M_int}).",
    )

    std_tol = 1e-6 * max(1.0, abs(perfect_std))
    require(
        random_std - std_tol <= expected_std_max <= perfect_std + std_tol,
        f"Standardized E[max funded q] = {expected_std_max:.8f} fell outside [random={random_std:.8f}, perfect={perfect_std:.8f}] "
        f"for (Pi={Pi}, m={m_int}, M={M_int}).",
    )
    clamped_std_max = min(perfect_std, max(random_std, expected_std_max))
    return float(q_bar + sigma_q * clamped_std_max)


def audit_quadrature_convergence(
    Pi_values: tuple[float, ...] = (0.05, 1.0, 4.5, 50.0),
    M_values: tuple[int, ...] = (20, 100, 500, 1000, 10000),
    m: int = 5,
    funding_shares: tuple[float, ...] = (0.05, 0.25, 0.50),
    zero_precision_Pi: float = 1e-20,
) -> dict:
    """
    Audits numerical convergence and zero-precision continuity of all three order-statistic
    evaluators across quadrature orders, grid densities, tail cutoffs, large candidate pools
    (up to M = 10,000), diverse funding proportions (m / M), and the Pi -> 0+ limit.
    """
    max_lambda_tail_diff = 0.0
    max_prob_order_diff = 0.0
    max_prob_standard_diff = 0.0
    max_emax_grid_diff = 0.0
    max_zero_prob_diff = 0.0
    max_zero_emax_diff = 0.0
    n_pairs_checked = 0

    for M_raw in M_values:
        M_val = int(M_raw)
        m_set = {max(1, min(M_val - 1, int(m)))}
        for share in funding_shares:
            m_set.add(max(1, min(M_val - 1, int(math.floor(float(share) * M_val + 0.5)))))

        for m_use in sorted(m_set):
            n_pairs_checked += 1
            l_std = exact_lambda_mM(m_use, M_val, tail_bound=11.0)
            l_wide = exact_lambda_mM(m_use, M_val, tail_bound=15.0)
            max_lambda_tail_diff = max(max_lambda_tail_diff, abs(l_std - l_wide))

            p_zero = exact_prob_winner_funded(zero_precision_Pi, m=m_use, M=M_val, n_quad=96)
            max_zero_prob_diff = max(max_zero_prob_diff, abs(p_zero - (float(m_use) / float(M_val))))

            e_zero = exact_expected_max_funded_quality(zero_precision_Pi, m=m_use, M=M_val, n_grid=320)
            max_zero_emax_diff = max(max_zero_emax_diff, abs(e_zero - _cached_std_max_order_stat(m_use)))

            for Pi_val in Pi_values:
                p_96 = exact_prob_winner_funded(Pi_val, m=m_use, M=M_val, n_quad=96, lower_bound=-12.0)
                p_128 = exact_prob_winner_funded(Pi_val, m=m_use, M=M_val, n_quad=128, lower_bound=-15.0)
                diff_p = abs(p_96 - p_128)
                max_prob_order_diff = max(max_prob_order_diff, diff_p)
                if Pi_val >= 0.25 or M_val <= 100:
                    max_prob_standard_diff = max(max_prob_standard_diff, diff_p)

                e_320 = exact_expected_max_funded_quality(Pi_val, m=m_use, M=M_val, n_grid=320, grid_bound=8.0)
                e_640 = exact_expected_max_funded_quality(Pi_val, m=m_use, M=M_val, n_grid=640, grid_bound=10.0)
                max_emax_grid_diff = max(max_emax_grid_diff, abs(e_320 - e_640))

    require(max_lambda_tail_diff < 1e-11, f"Lambda quadrature tail drift too large: {max_lambda_tail_diff:.3e}")
    require(max_prob_standard_diff < 1e-6, f"Winner-prob standard quadrature drift too large: {max_prob_standard_diff:.3e}")
    require(max_prob_order_diff < 5e-6, f"Winner-prob extreme quadrature order drift too large: {max_prob_order_diff:.3e}")
    require(max_emax_grid_diff < 5e-5, f"Max-funded-quality grid drift too large: {max_emax_grid_diff:.3e}")
    require(max_zero_prob_diff < 1e-7, f"Winner-prob zero-precision discontinuity too large: {max_zero_prob_diff:.3e}")
    require(max_zero_emax_diff < 1e-6, f"Max-funded-quality zero-precision discontinuity too large: {max_zero_emax_diff:.3e}")

    return {
        "n_pool_funding_pairs_audited": int(n_pairs_checked),
        "max_lambda_tail_diff": float(max_lambda_tail_diff),
        "max_prob_quad_standard_diff": float(max_prob_standard_diff),
        "max_prob_quad_96_vs_128_diff": float(max_prob_order_diff),
        "max_emax_grid_320_vs_640_diff": float(max_emax_grid_diff),
        "max_zero_precision_prob_diff": float(max_zero_prob_diff),
        "max_zero_precision_emax_diff": float(max_zero_emax_diff),
    }
