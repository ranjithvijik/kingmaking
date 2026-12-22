"""
Network Information Aggregation, Generalized Co-Investment Graph Topologies,
Exact & Permutation Shapley Attribution, and Heterogeneous Category-Bias Resilience.

Covers:
  - Baseline Section VI (Propositions 7 & 8, Section VI Remark)
  - Generalized Realistic Co-Investment Topologies (ordered by descending fund size):
      1. Core-Periphery (Proposition 8 baseline)
      2. Multi-Community VC Cliques (Bubna, Das, and Prabhala, 2020)
      3. Scale-Free Preferential Attachment Graph (Barabasi and Albert, 1999)
      4. Strategic Cloud Hub-and-Spoke Network (Federal Trade Commission, 2025)
  - Exact 2^n Shapley Information Value vs. Schur-Complement Marginal Removal Delta_i (Eq. 16)
  - Heterogeneous Category Beliefs ("When the consensus is wrong") under network peeling
"""

from __future__ import annotations

import math
import numpy as np
from scipy import stats

from kingmaking import require
from kingmaking.core import equilibrium_individual_precision, equilibrium_rho


def _require_int_count(val, name: str, min_val: int = 0) -> int:
    """Validates that ``val`` is an exact integer (rejecting booleans and non-integral floats) >= min_val."""
    require(
        isinstance(val, (int, np.integer)) and not isinstance(val, bool),
        f"Parameter '{name}' must be an exact integer, got {val!r} ({type(val).__name__}).",
    )
    ival = int(val)
    require(ival >= min_val, f"Parameter '{name}' must satisfy {name} >= {min_val}, got {ival}.")
    return ival


def _require_finite_scalar(val, name: str, min_val: float | None = None, strict_min: bool = False) -> float:
    """Validates that ``val`` is a finite real scalar (rejecting booleans) satisfying optional lower bound."""
    require(
        isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool),
        f"Parameter '{name}' must be a real scalar, got {val!r} ({type(val).__name__}).",
    )
    fval = float(val)
    require(math.isfinite(fval), f"Parameter '{name}' must be finite, got {val!r}.")
    if min_val is not None:
        if strict_min:
            require(fval > min_val, f"Parameter '{name}' must satisfy {name} > {min_val:g}, got {fval}.")
        else:
            require(fval >= min_val, f"Parameter '{name}' must satisfy {name} >= {min_val:g}, got {fval}.")
    return fval


def validate_correlation_matrix(
    R: np.ndarray,
    allow_empty: bool = True,
    min_eig_tol: float = 1e-10,
) -> np.ndarray:
    """
    Validates that R is a finite, symmetric, unit-diagonal, strictly positive-definite
    correlation matrix at public API boundaries.
    """
    arr = np.asarray(R, dtype=float)
    require(arr.ndim == 2 and arr.shape[0] == arr.shape[1], f"Correlation matrix R must be 2D square, got {arr.shape}.")
    n = arr.shape[0]
    if n == 0:
        require(allow_empty, "Correlation matrix R cannot be empty.")
        return arr
    require(bool(np.all(np.isfinite(arr))), "Correlation matrix R contains non-finite entries.")
    require(
        bool(np.allclose(arr, arr.T, rtol=1e-9, atol=1e-10)),
        "Correlation matrix R must be symmetric.",
    )
    require(
        bool(np.allclose(np.diag(arr), 1.0, rtol=0.0, atol=1e-9)),
        "Correlation matrix R must have unit diagonal.",
    )
    if n > 1:
        off_mask = ~np.eye(n, dtype=bool)
        max_off = float(np.max(np.abs(arr[off_mask])))
        require(max_off < 1.0, f"Off-diagonal correlations must lie strictly in (-1, 1), max |r_ij|={max_off:.6g}.")
        sym = 0.5 * (arr + arr.T)
        min_eig = float(np.min(np.linalg.eigvalsh(sym)))
        require(
            min_eig > min_eig_tol,
            f"Correlation matrix R is not strictly positive definite (min_eig={min_eig:.3e} <= {min_eig_tol:.1e}).",
        )
    return arr


# =============================================================================
# Section VI Core Matrix & Analytical Functions (Propositions 7 & 8, Remark)
# =============================================================================

def build_core_periphery_R(n_c: int, n_p: int, rho0: float = 0.2, phi: float = 0.3) -> np.ndarray:
    """
    Constructs correlation matrix R for exact integer n_c core and n_p peripheral kingmakers.
    Core-core off-diagonal pairs: rho0 + phi. All other off-diagonal pairs: rho0.
    """
    n_c_int = _require_int_count(n_c, "n_c", min_val=0)
    n_p_int = _require_int_count(n_p, "n_p", min_val=0)
    rho0_f = _require_finite_scalar(rho0, "rho0", min_val=0.0, strict_min=True)
    phi_f = _require_finite_scalar(phi, "phi", min_val=0.0, strict_min=False)
    require(rho0_f < 1.0, f"rho0 must lie in (0, 1), got {rho0_f}.")
    require(phi_f < 1.0 and rho0_f + phi_f < 1.0, f"Require 0 <= phi and rho0 + phi < 1, got rho0={rho0_f}, phi={phi_f}.")
    n = n_c_int + n_p_int
    if n == 0:
        return np.zeros((0, 0), dtype=float)
    R = np.full((n, n), rho0_f, dtype=float)
    if n_c_int > 0:
        R[:n_c_int, :n_c_int] = rho0_f + phi_f
    np.fill_diagonal(R, 1.0)
    return validate_correlation_matrix(R)


def gls_weights(R: np.ndarray) -> np.ndarray:
    """Proposition 7: Efficient summary raw weights g = R^{-1} 1."""
    arr = validate_correlation_matrix(R, allow_empty=True)
    if arr.shape[0] == 0:
        return np.array([], dtype=float)
    return np.linalg.solve(arr, np.ones(arr.shape[0], dtype=float))


def neff_from_matrix(R: np.ndarray) -> float:
    """Proposition 7, Equation (15): n_eff(R) = 1' R^{-1} 1 = sum_i g_i."""
    arr = validate_correlation_matrix(R, allow_empty=True)
    n = arr.shape[0]
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0
    return float(np.sum(np.linalg.solve(arr, np.ones(n, dtype=float))))


def marginal_info_loss_eq16(R: np.ndarray) -> np.ndarray:
    """Proposition 7, Equation (16): Delta_i = g_i^2 / [R^{-1}]_{ii}."""
    arr = validate_correlation_matrix(R, allow_empty=True)
    if arr.shape[0] == 0:
        return np.array([], dtype=float)
    if arr.shape[0] == 1:
        return np.array([1.0], dtype=float)
    R_inv = np.linalg.inv(arr)
    g = R_inv @ np.ones(arr.shape[0], dtype=float)
    diag_inv = np.diag(R_inv)
    require(bool(np.all(diag_inv > 1e-12)), "Non-positive diagonal in R^{-1}.")
    return (g ** 2) / diag_inv


def core_conditional_precision_f(n_c: float, rho0: float = 0.2, phi: float = 0.3) -> float:
    """
    Proof of Proposition 8 (Appendix A):
    For n_c >= 1, f(n_c) = n_c / (n_c * phi + a), where a = 1 - rho0 - phi.
    For 0 <= n_c <= 1, f(n_c) = n_c / (1 - rho0), continuous at n_c = 0 and n_c = 1.
    """
    nc_f = _require_finite_scalar(n_c, "n_c", min_val=0.0, strict_min=False)
    rho0_f = _require_finite_scalar(rho0, "rho0", min_val=0.0, strict_min=True)
    phi_f = _require_finite_scalar(phi, "phi", min_val=0.0, strict_min=False)
    require(rho0_f < 1.0 and phi_f < 1.0 and rho0_f + phi_f < 1.0, "Invalid (rho0, phi) in core_conditional_precision_f.")
    if nc_f == 0.0:
        return 0.0
    b = 1.0 - rho0_f
    if nc_f <= 1.0:
        return float(nc_f / b)
    a = 1.0 - rho0_f - phi_f
    return float(nc_f / (nc_f * phi_f + a))


def analytical_core_periphery_neff(n_c: float, n_p: float, rho0: float = 0.2, phi: float = 0.3) -> float:
    """Proof of Proposition 8: P = f(n_c) + n_p / b, n_eff = 1 / (rho0 + 1 / P)."""
    nc_f = _require_finite_scalar(n_c, "n_c", min_val=0.0, strict_min=False)
    np_f = _require_finite_scalar(n_p, "n_p", min_val=0.0, strict_min=False)
    rho0_f = _require_finite_scalar(rho0, "rho0", min_val=0.0, strict_min=True)
    phi_f = _require_finite_scalar(phi, "phi", min_val=0.0, strict_min=False)
    require(rho0_f < 1.0 and phi_f < 1.0 and rho0_f + phi_f < 1.0, "Invalid (rho0, phi) in analytical_core_periphery_neff.")
    if nc_f == 0.0 and np_f == 0.0:
        return 0.0
    b = 1.0 - rho0_f
    P = core_conditional_precision_f(nc_f, rho0=rho0_f, phi=phi_f) + (np_f / b)
    return 0.0 if P <= 0.0 else float(1.0 / (rho0_f + 1.0 / P))


def solve_network_beauty_contest(
    G: np.ndarray,
    r_vec,
    pi_y: float = 0.25,
    pi_p: float = 1.0,
    q_bar: float = 0.0,
    sigma_q: float = 1.0,
) -> dict:
    """Section VI Remark: Linear Bayesian Nash Equilibrium on row-stochastic neighbor graph G."""
    G_arr = np.asarray(G, dtype=float)
    require(
        G_arr.ndim == 2 and G_arr.shape[0] == G_arr.shape[1] and G_arr.shape[0] >= 2,
        f"Neighbor graph G must be a 2D square matrix of size n >= 2, got {G_arr.shape}.",
    )
    require(bool(np.all(np.isfinite(G_arr))), "Neighbor graph G contains non-finite entries.")
    require(
        bool(np.all(G_arr >= -1e-15)),
        f"Row-stochastic neighbor graph G cannot contain negative weights (min={float(np.min(G_arr)):.3e}).",
    )
    row_sums = np.sum(G_arr, axis=1)
    require(
        bool(np.allclose(row_sums, 1.0, rtol=0.0, atol=1e-8)),
        f"Neighbor graph G must be row-stochastic (every row summing to 1.0), got row_sums range "
        f"[{float(np.min(row_sums)):.6f}, {float(np.max(row_sums)):.6f}].",
    )
    require(
        math.isfinite(float(pi_y)) and math.isfinite(float(pi_p)) and math.isfinite(float(sigma_q)) and math.isfinite(float(q_bar)),
        "Precisions pi_y, pi_p, sigma_q, and q_bar must be finite.",
    )
    require(pi_y > 0.0 and pi_p > 0.0 and sigma_q > 0.0, "Precisions pi_y, pi_p and sigma_q must be strictly positive.")
    n = G_arr.shape[0]
    r_arr = np.broadcast_to(np.asarray(r_vec, dtype=float), (n,))
    require(bool(np.all(np.isfinite(r_arr)) and np.all((r_arr >= 0.0) & (r_arr < 1.0))), "All r_i must satisfy 0 <= r_i < 1.")
    pi_q = 1.0 / (sigma_q ** 2)
    Pi_0 = pi_q + pi_y + pi_p
    beta_y, beta_p, c_0 = pi_y / Pi_0, pi_p / Pi_0, pi_q * q_bar / Pi_0

    I_n = np.eye(n)
    R_diag = np.diag(r_arr)

    v = np.linalg.solve(I_n - beta_p * (R_diag @ G_arr), beta_p * (1.0 - r_arr))
    w = np.linalg.solve(I_n - (R_diag @ G_arr), (beta_y / beta_p) * v)
    k_0 = np.linalg.solve(I_n - (R_diag @ G_arr), (c_0 / beta_p) * v)
    omega = w / (w + v)
    return {"k_0": k_0, "w": w, "v": v, "omega": omega}


# =============================================================================
# Generalized Realistic Co-Investment Graph Topologies (Section VI Extension)
# =============================================================================

def _factor_loadings_to_correlation(F_loadings: np.ndarray) -> np.ndarray:
    """
    Converts an (n x K) factor loading matrix F_loadings with row squared norms < 1
    into a valid symmetric positive-definite correlation matrix R = F F' + D_idio.
    """
    row_sq = np.sum(F_loadings ** 2, axis=1)
    require(
        bool(np.all(row_sq < 0.999)),
        f"Factor loading squared row norm >= 0.999 detected (max={float(np.max(row_sq)):.4f}).",
    )
    R = F_loadings @ F_loadings.T
    np.fill_diagonal(R, 1.0)
    return validate_correlation_matrix(R)


def _scale_community_sizes(n_total: int, base_sizes: tuple[int, ...]) -> tuple[int, ...]:
    """Scales community sizes proportionally to sum to arbitrary n_total >= len(base_sizes)."""
    require(n_total >= len(base_sizes), f"n_total={n_total} must be >= {len(base_sizes)} communities.")
    base_sum = sum(base_sizes)
    if n_total == base_sum:
        return base_sizes
    raw = [max(1.0, n_total * (s / float(base_sum))) for s in base_sizes]
    ints = [max(1, int(math.floor(x))) for x in raw]
    diff = n_total - sum(ints)
    order = sorted(range(len(base_sizes)), key=lambda idx: raw[idx] - ints[idx], reverse=(diff >= 0))
    step = 1 if diff >= 0 else -1
    k = 0
    while diff != 0:
        idx = order[k % len(order)]
        if ints[idx] + step >= 1:
            ints[idx] += step
            diff -= step
        k += 1
    return tuple(ints)


def build_multi_community_R(
    n_total: int = 100,
    rho0: float = 0.20,
    phi: float = 0.30,
    community_sizes: tuple[int, ...] = (10, 14, 18, 24, 34),
    community_phis: tuple[float, ...] = (0.30, 0.24, 0.18, 0.12, 0.06),
    bridge_weight: float = 0.05,
) -> np.ndarray:
    """
    Bubna, Das, and Prabhala (2020) Multi-Community VC Cliques:
    Allocators ordered from largest capital (index 0) to smallest (index n_total-1).
    Larger flagship funds cluster in tighter syndication cliques (scaled by ``phi / 0.30``),
    with a cross-clique bridge factor connecting adjacent capital tiers and smooth headroom
    scaling across the entire domain ``0 < rho0 < 1``.
    """
    n_tot = _require_int_count(n_total, "n_total", min_val=1)
    rho0_f = _require_finite_scalar(rho0, "rho0", min_val=0.0, strict_min=True)
    phi_f = _require_finite_scalar(phi, "phi", min_val=0.0, strict_min=False)
    bridge_f = _require_finite_scalar(bridge_weight, "bridge_weight", min_val=0.0, strict_min=False)
    require(rho0_f < 1.0, f"rho0 must lie in (0, 1), got {rho0_f}.")
    require(phi_f < 1.0, f"phi must lie in [0, 1), got {phi_f}.")
    require(
        isinstance(community_sizes, (tuple, list))
        and isinstance(community_phis, (tuple, list))
        and len(community_sizes) >= 1
        and len(community_sizes) == len(community_phis),
        "community_sizes and community_phis must be non-empty sequences of equal length.",
    )
    clean_base_sizes = tuple(_require_int_count(s, "community_size", min_val=1) for s in community_sizes)
    clean_comm_phis = tuple(_require_finite_scalar(p, "community_phi", min_val=0.0) for p in community_phis)

    sizes = _scale_community_sizes(n_tot, clean_base_sizes)
    require(sum(sizes) == n_tot, "Scaled community_sizes must sum to n_total.")

    phi_ratio = phi_f / 0.30
    scaled_phis = tuple(p * phi_ratio for p in clean_comm_phis)
    scaled_bridge = bridge_f * phi_ratio

    max_phi = max(scaled_phis)
    denom = max(max_phi + 0.5 * scaled_bridge, 1e-12)
    scale = min(1.0, 0.88 * (1.0 - rho0_f) / denom) if max_phi > 0.0 else 0.0
    eff_phis = tuple(p * scale for p in scaled_phis)
    eff_bridge = scaled_bridge * scale

    n_comm = len(sizes)
    F_mat = np.zeros((n_tot, 1 + n_comm + (n_comm - 1)), dtype=float)
    F_mat[:, 0] = np.sqrt(rho0_f)

    cursor = 0
    for c_idx, (sz, phi_c) in enumerate(zip(sizes, eff_phis)):
        sl = slice(cursor, cursor + sz)
        has_bridge = eff_bridge if c_idx < n_comm - 1 else 0.0
        F_mat[sl, 1 + c_idx] = np.sqrt(max(0.0, phi_c - has_bridge))
        if c_idx < n_comm - 1:
            bridge_col = 1 + n_comm + c_idx
            F_mat[sl, bridge_col] = np.sqrt(eff_bridge)
            next_half = slice(cursor + sz, cursor + sz + max(1, sizes[c_idx + 1] // 2))
            F_mat[next_half, bridge_col] = np.sqrt(0.5 * eff_bridge)
        cursor += sz

    return _factor_loadings_to_correlation(F_mat)


def build_scale_free_R(
    n_total: int = 100,
    m_attach: int = 3,
    rho0: float = 0.20,
    phi_max: float = 0.34,
    seed: int = 2026,
) -> np.ndarray:
    """
    Barabasi and Albert (1999) Scale-Free Co-Investment Network:
    Early/high-capital nodes (low index) enter first and attract preferential
    co-investment links. Shared social/deal-flow signals propagate over normalized graph
    neighborhoods (I + 0.70 A), scaled so more central hubs carry higher shared-network
    variance phi_i = eff_phi_max * (deg_i / max_deg)^0.75 across all ``0 < rho0 < 1``.
    """
    n_tot = _require_int_count(n_total, "n_total", min_val=4)
    m_att = _require_int_count(m_attach, "m_attach", min_val=1)
    seed_int = _require_int_count(seed, "seed", min_val=0)
    rho0_f = _require_finite_scalar(rho0, "rho0", min_val=0.0, strict_min=True)
    phi_max_f = _require_finite_scalar(phi_max, "phi_max", min_val=0.0, strict_min=False)
    require(rho0_f < 1.0, f"rho0 must lie in (0, 1), got {rho0_f}.")
    eff_phi_max = min(phi_max_f, 0.88 * (1.0 - rho0_f))
    rng = np.random.default_rng(seed_int)
    m0 = max(m_att + 1, 4)
    require(n_tot >= m0, f"n_total={n_tot} must be >= m0={m0}.")
    A = np.zeros((n_tot, n_tot), dtype=float)
    for i in range(m0):
        for j in range(i + 1, m0):
            A[i, j] = 1.0
            A[j, i] = 1.0

    degrees = np.sum(A, axis=1)
    for new_node in range(m0, n_tot):
        probs = degrees[:new_node] / np.sum(degrees[:new_node])
        targets = rng.choice(new_node, size=m_att, replace=False, p=probs)
        for t in targets:
            A[new_node, t] = 1.0
            A[t, new_node] = 1.0
        degrees = np.sum(A, axis=1)

    # Neighborhood influence matrix W = I + 0.70 * A
    W = np.eye(n_tot) + 0.70 * A
    row_norms = np.linalg.norm(W, axis=1, keepdims=True)
    W_unit = W / np.maximum(row_norms, 1e-12)

    rel_deg = degrees / np.maximum(np.max(degrees), 1.0)
    phi_vec = eff_phi_max * (rel_deg ** 0.75)

    F_mat = np.column_stack([
        np.full(n_tot, np.sqrt(rho0_f)),
        np.sqrt(phi_vec)[:, None] * W_unit,
    ])
    return _factor_loadings_to_correlation(F_mat)


def build_strategic_cloud_hub_spoke_R(
    n_total: int = 100,
    n_hyperscalers: int = 4,
    n_core_vcs: int = 10,
    rho0: float = 0.20,
    phi: float = 0.30,
    phi_cloud: float = 0.38,
    phi_core: float = 0.28,
    phi_partnership: float = 0.14,
) -> np.ndarray:
    """
    Federal Trade Commission (2025) Strategic Cloud Hub-and-Spoke Topology:
    - Top n_hyperscalers (indices 0..n_hyperscalers-1: GPU/cloud hyperscalers) share
      cloud-telemetry & compute-allocation factor phi_cloud plus partnership overlap
      phi_partnership with core VCs (scaled proportionally by ``phi / 0.30``).
    - Next n_core_vcs (flagship multistage VCs) share core VC consensus phi_core plus
      cloud partnership factor phi_partnership.
    - Remaining peripheral VCs share baseline SF consensus rho0 plus sparse spoke links.
    """
    n_tot = _require_int_count(n_total, "n_total", min_val=2)
    n_hyp = _require_int_count(n_hyperscalers, "n_hyperscalers", min_val=1)
    n_cvc = _require_int_count(n_core_vcs, "n_core_vcs", min_val=0)
    rho0_f = _require_finite_scalar(rho0, "rho0", min_val=0.0, strict_min=True)
    phi_f = _require_finite_scalar(phi, "phi", min_val=0.0, strict_min=False)
    p_cloud_f = _require_finite_scalar(phi_cloud, "phi_cloud", min_val=0.0, strict_min=False)
    p_core_f = _require_finite_scalar(phi_core, "phi_core", min_val=0.0, strict_min=False)
    p_part_f = _require_finite_scalar(phi_partnership, "phi_partnership", min_val=0.0, strict_min=False)
    require(rho0_f < 1.0, f"rho0 must lie in (0, 1), got {rho0_f}.")
    require(phi_f < 1.0, f"phi must lie in [0, 1), got {phi_f}.")
    require(n_tot >= n_hyp + n_cvc, "n_total must be >= n_hyperscalers + n_core_vcs.")

    phi_ratio = phi_f / 0.30
    sc_cloud = p_cloud_f * phi_ratio
    sc_core = p_core_f * phi_ratio
    sc_part = p_part_f * phi_ratio
    spoke_var = 0.06 * phi_ratio

    denom = max(sc_cloud + spoke_var, sc_core + spoke_var, 1e-12)
    scale = min(1.0, 0.88 * (1.0 - rho0_f) / denom) if denom > 1e-11 else 0.0
    eff_cloud = sc_cloud * scale
    eff_core = sc_core * scale
    eff_part = min(sc_part * scale, eff_cloud, eff_core)
    eff_spoke = spoke_var * scale

    F_mat = np.zeros((n_tot, 4 + n_hyp), dtype=float)
    F_mat[:, 0] = np.sqrt(rho0_f)

    h_sl = slice(0, n_hyp)
    F_mat[h_sl, 1] = np.sqrt(max(0.0, eff_cloud - eff_part))
    F_mat[h_sl, 3] = np.sqrt(eff_part)
    for h_idx in range(n_hyp):
        F_mat[h_idx, 4 + h_idx] = np.sqrt(eff_spoke)

    c_sl = slice(n_hyp, n_hyp + n_cvc)
    F_mat[c_sl, 2] = np.sqrt(max(0.0, eff_core - eff_part))
    F_mat[c_sl, 3] = np.sqrt(eff_part)

    n_spokes = min(20, n_tot - n_hyp - n_cvc)
    for s_offset in range(n_spokes):
        idx = n_hyp + n_cvc + s_offset
        hub_col = 4 + (s_offset % n_hyp)
        F_mat[idx, hub_col] = np.sqrt(eff_spoke)

    return _factor_loadings_to_correlation(F_mat)


def average_off_diagonal_corr(R: np.ndarray) -> float:
    """Computes mean off-diagonal pairwise correlation rho_bar of matrix R."""
    arr = validate_correlation_matrix(R, allow_empty=True)
    n = arr.shape[0]
    if n <= 1:
        return 0.0
    return float((np.sum(arr) - np.trace(arr)) / (n * (n - 1)))


def _prefix_neff_table_validated(arr: np.ndarray, max_k: int) -> np.ndarray:
    """Computes exact prefix n_eff(R[:k, :k]) for k = 0..max_k in one O(max_k^3) border-Schur sweep."""
    prefix = np.zeros(max_k + 1, dtype=float)
    if max_k == 0:
        return prefix
    prefix[1] = 1.0
    if max_k == 1:
        return prefix

    A_inv = np.array([[1.0]], dtype=float)
    for k in range(1, max_k):
        r_vec = arr[:k, k]
        u = A_inv @ r_vec
        raw_schur = 1.0 - float(r_vec @ u)
        require(
            raw_schur > 1e-10,
            f"Non-positive or ill-conditioned Schur complement ({raw_schur:.3e}) at prefix k={k}.",
        )
        gain = ((1.0 - float(np.sum(u))) ** 2) / raw_schur
        prefix[k + 1] = prefix[k] + gain
        if k < max_k - 1:
            k_sz = k + 1
            A_next = np.empty((k_sz, k_sz), dtype=float)
            inv_s = 1.0 / raw_schur
            A_next[:-1, :-1] = A_inv + inv_s * np.outer(u, u)
            A_next[:-1, -1] = -inv_s * u
            A_next[-1, :-1] = -inv_s * u
            A_next[-1, -1] = inv_s
            A_inv = A_next
    return prefix


def continuous_matrix_peeling_neff(R_full: np.ndarray, n_active):
    """
    Evaluates effective judgments n_eff when the top n_active largest allocators
    (indices 0 .. n_active) survive as F rises, via exact submatrix inversion at
    integer headcounts k in {0, 1, ..., N} and piecewise-linear interpolation between
    k = floor(n_active) and k + 1 for fractional expected headcounts.

    Validates ``R_full`` once and evaluates scalar or vectorized ``n_active`` grids in a
    single O(N^3) border-Schur prefix sweep without redundant submatrix eigendecompositions.
    """
    require(not isinstance(n_active, bool), "Parameter 'n_active' cannot be a boolean.")
    n_arr = np.asarray(n_active, dtype=float)
    require(n_arr.size > 0 and bool(np.all(np.isfinite(n_arr))), f"n_active must be finite, got {n_active!r}.")
    require(bool(np.all(n_arr >= 0.0)), f"n_active must satisfy n_active >= 0, got {n_active!r}.")

    arr = validate_correlation_matrix(R_full, allow_empty=True)
    n_max = arr.shape[0]
    if n_max == 0:
        zeros = np.zeros_like(n_arr, dtype=float)
        return float(zeros) if zeros.ndim == 0 else zeros

    clamped = np.minimum(n_arr, float(n_max))
    max_needed_k = min(n_max, int(math.ceil(float(np.max(clamped)))))
    prefix = _prefix_neff_table_validated(arr, max_needed_k)
    grid_k = np.arange(max_needed_k + 1, dtype=float)
    interp_vals = np.interp(clamped, grid_k, prefix)
    return float(interp_vals) if interp_vals.ndim == 0 else interp_vals


# =============================================================================
# Shapley Information Value vs. Marginal Schur-Complement Removal (Eq. 16)
# =============================================================================

def exact_shapley_neff(R: np.ndarray) -> np.ndarray:
    """
    Computes exact Shapley values psi_i for the cooperative information game
    v(S) = n_eff(R_{S,S}) = 1_S' (R_{S,S})^{-1} 1_S across all 2^n subsets S.
    Supported for n <= 14; satisfies sum_i psi_i = n_eff(R) identically.
    """
    arr = validate_correlation_matrix(R, allow_empty=True)
    n = arr.shape[0]
    if n == 0:
        return np.array([], dtype=float)
    require(n <= 14, f"Use permutation_shapley_neff for n={n} > 14.")

    num_masks = 1 << n
    v = np.zeros(num_masks, dtype=float)
    popcount = np.zeros(num_masks, dtype=int)

    for mask in range(1, num_masks):
        nodes = [i for i in range(n) if (mask >> i) & 1]
        popcount[mask] = len(nodes)
        if len(nodes) == 1:
            v[mask] = 1.0
        else:
            sub_R = arr[np.ix_(nodes, nodes)]
            v[mask] = float(np.sum(np.linalg.solve(sub_R, np.ones(len(nodes), dtype=float))))

    fact = [math.factorial(k) for k in range(n + 1)]
    n_fact = fact[n]
    weights_by_size = [fact[s] * fact[n - s - 1] / n_fact for s in range(n)]

    shapley = np.zeros(n, dtype=float)
    for i in range(n):
        bit_i = 1 << i
        acc = 0.0
        for mask in range(num_masks):
            if not (mask & bit_i):
                s_size = popcount[mask]
                acc += weights_by_size[s_size] * (v[mask | bit_i] - v[mask])
        shapley[i] = acc
    return shapley


def exact_symmetric_shapley_neff(
    R: np.ndarray,
    tol: float = 1e-12,
    max_compositions: int = 250000,
    return_diagnostics: bool = False,
):
    """
    Deterministic exact Shapley solver exploiting block/automorphism symmetry of ``R``.
    Partitions ``0..n-1`` into equivalence classes C_1, ..., C_K such that transposing any
    two members of C_g leaves R invariant within ``tol``, reducing 2^n subsets to
    prod_{g=1}^K (|C_g| + 1) distinct coalition compositions (e.g., 25,344 compositions
    instead of 2^24 = 16,777,216 for the 24-investor strategic cloud sub-network), and
    evaluates exact GLS precision via the K x K sufficient class-mean covariance matrix.
    """
    arr = validate_correlation_matrix(R, allow_empty=True)
    n = arr.shape[0]
    if n == 0:
        empty = np.array([], dtype=float)
        return (empty, {"n_classes": 0, "class_sizes": [], "n_distinct_compositions": 1}) if return_diagnostics else empty
    if n == 1:
        single = np.array([1.0], dtype=float)
        return (single, {"n_classes": 1, "class_sizes": [1], "n_distinct_compositions": 2}) if return_diagnostics else single

    assigned = [False] * n
    classes: list[list[int]] = []
    for i in range(n):
        if assigned[i]:
            continue
        cls = [i]
        assigned[i] = True
        for j in range(i + 1, n):
            if assigned[j]:
                continue
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            mask[j] = False
            if bool(np.all(np.abs(arr[i, mask] - arr[j, mask]) <= tol)):
                r_ij = arr[i, j]
                if all(abs(float(arr[c_mem, j]) - float(r_ij)) <= tol for c_mem in cls):
                    cls.append(j)
                    assigned[j] = True
        classes.append(cls)

    k_cls = len(classes)
    sizes = [len(c) for c in classes]
    n_states = 1
    for sz in sizes:
        n_states *= (sz + 1)
    require(
        n_states <= int(max_compositions),
        f"Symmetry-compressed coalition count {n_states} exceeds max_compositions={max_compositions} "
        f"across {k_cls} equivalence classes {sizes}.",
    )

    reps = [c[0] for c in classes]
    b_mat = arr[np.ix_(reps, reps)].copy()
    r_intra = np.array([1.0 if len(c) == 1 else float(arr[c[0], c[1]]) for c in classes], dtype=float)

    strides = [1] * k_cls
    for g in range(k_cls - 2, -1, -1):
        strides[g] = strides[g + 1] * (sizes[g + 1] + 1)

    grids = np.meshgrid(*[np.arange(sz + 1, dtype=int) for sz in sizes], indexing="ij")
    m_grid = np.stack([g_arr.ravel() for g_arr in grids], axis=1)

    v_table = np.zeros(n_states, dtype=float)
    batch_sz = 16384
    for st in range(1, n_states, batch_sz):
        ed = min(n_states, st + batch_sz)
        m_sub = m_grid[st:ed]
        bsz = ed - st
        active = m_sub > 0
        sigma = np.broadcast_to(b_mat[None, :, :], (bsz, k_cls, k_cls)).copy()
        for g in range(k_cls):
            act_g = active[:, g]
            inact_g = ~act_g
            sigma[inact_g, g, :] = 0.0
            sigma[inact_g, :, g] = 0.0
            sigma[inact_g, g, g] = 1.0
            sigma[act_g, g, g] = r_intra[g] + (1.0 - r_intra[g]) / m_sub[act_g, g].astype(float)
        rhs = active.astype(float)
        sol = np.linalg.solve(sigma, rhs[:, :, None])[..., 0]
        v_table[st:ed] = np.sum(rhs * sol, axis=1)

    fact = [math.factorial(k) for k in range(n + 1)]
    shapley_weights = np.array([fact[s] * fact[n - s - 1] / fact[n] for s in range(n)], dtype=float)
    binom_full = [np.array([math.comb(sizes[g], m) for m in range(sizes[g] + 1)], dtype=float) for g in range(k_cls)]

    full_mult = np.ones(n_states, dtype=float)
    for g in range(k_cls):
        full_mult *= binom_full[g][m_grid[:, g]]
    s_totals = np.sum(m_grid, axis=1)

    psi = np.zeros(n, dtype=float)
    for g in range(k_cls):
        idx_base = np.flatnonzero(m_grid[:, g] < sizes[g])
        idx_plus = idx_base + strides[g]
        mult_g = full_mult[idx_base] * ((sizes[g] - m_grid[idx_base, g]) / float(sizes[g]))
        w_g = shapley_weights[s_totals[idx_base]]
        psi_rep = float(np.sum(mult_g * w_g * (v_table[idx_plus] - v_table[idx_base])))
        for node_idx in classes[g]:
            psi[node_idx] = psi_rep

    target_neff = neff_from_matrix(arr)
    require(
        bool(np.isclose(np.sum(psi), target_neff, rtol=1e-11)),
        f"Exact symmetric Shapley sum {np.sum(psi)} != n_eff(R) {target_neff}.",
    )
    if return_diagnostics:
        return psi, {
            "n_nodes": int(n),
            "n_classes": int(k_cls),
            "class_sizes": sizes,
            "n_distinct_compositions": int(n_states),
            "full_coalition_count": int(1 << n),
            "compression_ratio": float((1 << n) / float(n_states)),
            "neff_exact": float(target_neff),
        }
    return psi


def permutation_shapley_neff(
    R: np.ndarray,
    n_perms: int = 4000,
    seed: int = 2026,
    force_permutation: bool = False,
    return_diagnostics: bool = False,
):
    """
    Computes Shapley information values via antithetic random permutations and
    exact incremental border-Schur inverse updates in O(n^3) per permutation,
    guaranteeing sum_i psi_i = n_eff(R) on every permutation.

    For odd ``n_perms``, rounds up to the next even antithetic pair count ``2 * ceil(n_perms / 2)``
    so actual evaluated permutations are never fewer than requested. Pass ``return_diagnostics=True``
    to receive ``(shapley_array, diagnostics_dict)``.
    """
    arr = validate_correlation_matrix(R, allow_empty=True)
    n = arr.shape[0]
    n_perms_int = _require_int_count(n_perms, "n_perms", min_val=2)
    seed_int = _require_int_count(seed, "seed", min_val=0)
    if n == 0:
        empty = np.array([], dtype=float)
        if return_diagnostics:
            return empty, {"requested_n_perms": n_perms_int, "actual_n_perms": 0, "used_exact_solver": True}
        return empty
    if n == 1:
        single = np.array([1.0], dtype=float)
        if return_diagnostics:
            return single, {"requested_n_perms": n_perms_int, "actual_n_perms": 0, "used_exact_solver": True}
        return single
    if n <= 12 and not force_permutation:
        exact_vals = exact_shapley_neff(arr)
        if return_diagnostics:
            return exact_vals, {"requested_n_perms": n_perms_int, "actual_n_perms": 0, "used_exact_solver": True}
        return exact_vals

    rng = np.random.default_rng(seed_int)
    half_perms = (n_perms_int + 1) // 2
    pair_sum = np.zeros(n, dtype=float)
    pair_sq_sum = np.zeros(n, dtype=float)

    # Vectorized incremental border-Schur evaluation in memory-bounded pair chunks,
    # drawing the exact same rng.permutation(n) sequence as scalar pair evaluation.
    pair_chunk = 500
    done_pairs = 0
    while done_pairs < half_perms:
        cur_pairs = min(pair_chunk, half_perms - done_pairs)
        fwd = np.array([rng.permutation(n) for _ in range(cur_pairs)], dtype=np.intp)
        perms = np.empty((2 * cur_pairs, n), dtype=np.intp)
        perms[0::2] = fwd
        perms[1::2] = fwd[:, ::-1]
        bsz = perms.shape[0]
        row_idx = np.arange(bsz)
        gains = np.zeros((bsz, n), dtype=float)
        gains[row_idx, perms[:, 0]] = 1.0
        A_inv = np.ones((bsz, 1, 1), dtype=float)

        for step in range(1, n):
            r_vec = arr[perms[:, :step], perms[:, step:step + 1]]
            u = np.einsum("bij,bj->bi", A_inv, r_vec)
            raw_schur = 1.0 - np.einsum("bi,bi->b", r_vec, u)
            if not bool(np.all(raw_schur > 1e-10)):
                min_s = float(np.min(raw_schur))
                require(
                    False,
                    f"Non-positive or ill-conditioned Schur complement ({min_s:.3e}) at step {step}; "
                    "correlation matrix is nearly singular.",
                )
            one_minus_sum_u = 1.0 - np.sum(u, axis=1)
            gains[row_idx, perms[:, step]] = (one_minus_sum_u ** 2) / raw_schur

            if step < n - 1:
                inv_s = 1.0 / raw_schur
                A_next = np.empty((bsz, step + 1, step + 1), dtype=float)
                A_next[:, :step, :step] = A_inv + inv_s[:, None, None] * (u[:, :, None] * u[:, None, :])
                neg_iu = -inv_s[:, None] * u
                A_next[:, :step, step] = neg_iu
                A_next[:, step, :step] = neg_iu
                A_next[:, step, step] = inv_s
                A_inv = A_next

        pair_means = 0.5 * (gains[0::2] + gains[1::2])
        pair_sum += np.sum(pair_means, axis=0)
        pair_sq_sum += np.sum(pair_means ** 2, axis=0)
        done_pairs += cur_pairs

    total_perms = 2 * half_perms
    shapley_vals = pair_sum / float(half_perms)
    if return_diagnostics:
        if half_perms > 1:
            pair_var = np.maximum(0.0, (pair_sq_sum - float(half_perms) * (shapley_vals ** 2)) / float(half_perms - 1))
            pair_se = np.sqrt(pair_var / float(half_perms))
        else:
            pair_se = np.zeros(n, dtype=float)
        safe_denom = np.where(np.abs(shapley_vals) > 1e-15, np.abs(shapley_vals), 1.0)
        return shapley_vals, {
            "requested_n_perms": n_perms_int,
            "actual_n_perms": total_perms,
            "antithetic_pairs": half_perms,
            "used_exact_solver": False,
            "antithetic_pair_se": pair_se.tolist(),
            "max_rel_antithetic_se": float(np.max(pair_se / safe_denom)),
        }
    return shapley_vals


def multi_seed_permutation_shapley_neff(
    R: np.ndarray,
    n_seeds: int = 12,
    n_perms_per_seed: int = 2000,
    base_seed: int = 2026,
    force_permutation: bool = False,
) -> dict:
    """
    Evaluates permutation Shapley attribution across ``n_seeds`` independent random seeds,
    returning pooled Shapley estimates, across-seed standard errors, Student-t 95%
    confidence intervals, and maximum relative uncertainty diagnostics (for n > 12 networks
    where exact 2^n enumeration is infeasible).
    """
    arr = validate_correlation_matrix(R, allow_empty=False)
    n = arr.shape[0]
    k_seeds = _require_int_count(n_seeds, "n_seeds", min_val=2)
    n_p = _require_int_count(n_perms_per_seed, "n_perms_per_seed", min_val=2)
    b_seed = _require_int_count(base_seed, "base_seed", min_val=0)
    target_neff = neff_from_matrix(arr)

    seed_list = [b_seed + 97 * s_idx for s_idx in range(k_seeds)]
    runs = np.empty((k_seeds, n), dtype=float)
    actual_per_seed = 0
    for s_idx, s_val in enumerate(seed_list):
        est_s, diag_s = permutation_shapley_neff(
            arr,
            n_perms=n_p,
            seed=s_val,
            force_permutation=force_permutation,
            return_diagnostics=True,
        )
        require(
            bool(np.isclose(np.sum(est_s), target_neff, rtol=1e-12)),
            f"Seed {s_val} Shapley sum {np.sum(est_s)} != n_eff {target_neff}.",
        )
        runs[s_idx] = est_s
        actual_per_seed = int(diag_s["actual_n_perms"])

    mean_psi = np.mean(runs, axis=0)
    se_psi = np.std(runs, axis=0, ddof=1) / math.sqrt(float(k_seeds))
    t_crit = float(stats.t.ppf(0.975, df=k_seeds - 1))
    hw_95 = t_crit * se_psi
    ci_lo = mean_psi - hw_95
    ci_hi = mean_psi + hw_95
    alpha_sidak_per_node = 1.0 - (0.95 ** (1.0 / float(n)))
    t_crit_simul_95 = float(stats.t.ppf(1.0 - 0.5 * alpha_sidak_per_node, df=k_seeds - 1))
    t_crit_bonf_95 = float(stats.t.ppf(1.0 - 0.025 / float(n), df=k_seeds - 1))
    hw_simul_95 = t_crit_simul_95 * se_psi
    simul_ci_lo = mean_psi - hw_simul_95
    simul_ci_hi = mean_psi + hw_simul_95
    safe_psi = np.where(np.abs(mean_psi) > 1e-15, np.abs(mean_psi), 1.0)
    rel_se_pct = (se_psi / safe_psi) * 100.0
    rel_hw_pct = (hw_95 / safe_psi) * 100.0
    rel_hw_simul_pct = (hw_simul_95 / safe_psi) * 100.0

    return {
        "n_nodes": int(n),
        "neff_exact": float(target_neff),
        "pooled_sum_check": float(np.sum(mean_psi)),
        "n_independent_seeds": int(k_seeds),
        "seeds_evaluated": seed_list,
        "n_perms_per_seed": int(actual_per_seed),
        "total_permutations": int(k_seeds * actual_per_seed),
        "t_critical_95": t_crit,
        "t_critical_simultaneous_sidak_95": t_crit_simul_95,
        "t_critical_simultaneous_bonferroni_95": t_crit_bonf_95,
        "mean_shapley": mean_psi.tolist(),
        "across_seed_se": se_psi.tolist(),
        "ci95_lo": ci_lo.tolist(),
        "ci95_hi": ci_hi.tolist(),
        "simultaneous_ci95_lo": simul_ci_lo.tolist(),
        "simultaneous_ci95_hi": simul_ci_hi.tolist(),
        "max_rel_se_pct": float(np.max(rel_se_pct)),
        "max_rel_ci95_half_width_pct": float(np.max(rel_hw_pct)),
        "max_rel_simultaneous_ci95_half_width_pct": float(np.max(rel_hw_simul_pct)),
        "simultaneous_interval_qualification": (
            "Sidak simultaneous 95% intervals apply marginal Student-t critical values conditional on the "
            "selected permutation budget; allocator coordinates share the same sampled permutations and satisfy "
            "the deterministic efficiency constraint sum_i psi_i = n_eff(R), inducing cross-coordinate dependence."
        ),
    }


# =============================================================================
# Heterogeneous Category Beliefs ("When the consensus is wrong")
# =============================================================================

def simulate_category_bias_across_peeling(
    F_grid: np.ndarray,
    alpha: float = 1.25,
    n_ref: float = 100.0,
    F_ref: float = 100.0,
    n_core: int = 10,
    rho0: float = 0.20,
    phi: float = 0.30,
    pi_y: float = 0.25,
    pi_p: float = 1.0,
    r_risk: float = 0.0,
    category_bias_theta: float = 1.50,
    alt_category_edge: float = 0.35,
    core_bias_loading: float = 1.00,
    periph_bias_loading: float = 0.15,
    M: int = 100,
    m: int = 5,
    n_sims: int = 25000,
    batch_size: int = 5000,
    seed: int = 2026,
) -> dict:
    """
    Simulates winner discovery across experiment costs F when candidate teams
    belong to two competing AI paradigms:
      - Category A (floor(M/2) teams): SF Consensus favored paradigm, q_j ~ N(0, 1),
        overrated by +theta_cat * gamma_i by allocator i.
      - Category B (M - floor(M/2) teams): Alternative paradigm, q_j ~ N(alt_category_edge, 1),
        no positive consensus hype.
    Propagates background precision ``pi_y``, private diligence precision ``pi_p``, and beauty-contest
    risk ``r_risk`` via Proposition 4 Equation (11) (``equilibrium_rho`` and
    ``equilibrium_individual_precision``, reducing identically to Equation (12) ``precision_valuation``
    when ``phi=0``), handles arbitrary odd/even candidate counts M >= 2, and evaluates F = $1,000m ($1bn)
    exactly.
    """
    require(M >= 2 and 1 <= m < M, f"Require M >= 2 and 1 <= m < M, got m={m}, M={M}.")
    require(n_sims >= 1 and batch_size >= 1, f"Require n_sims >= 1 and batch_size >= 1, got n_sims={n_sims}.")
    rho0_f = _require_finite_scalar(rho0, "rho0", min_val=0.0, strict_min=True)
    require(rho0_f < 1.0, f"rho0 must satisfy 0 < rho0 < 1, got {rho0_f}.")
    phi_f = _require_finite_scalar(phi, "phi", min_val=0.0, strict_min=False)
    require(rho0_f + phi_f < 1.0, f"Require rho0 + phi < 1, got rho0={rho0_f}, phi={phi_f}.")
    pi_y_f = _require_finite_scalar(pi_y, "pi_y", min_val=0.0, strict_min=True)
    pi_p_f = _require_finite_scalar(pi_p, "pi_p", min_val=0.0, strict_min=True)
    r_f = _require_finite_scalar(r_risk, "r_risk", min_val=0.0, strict_min=False)
    require(r_f < 1.0, f"r_risk must lie in [0, 1), got {r_f}.")

    # Equation (11) equilibrium correlation rho(r) and individual valuation precision pi(r).
    # At default rho0 = 0.20, 4 * rho0 / (1 - rho0) == 1 identically so pi_y_eff == pi_y;
    # for custom rho0 != 0.20, scales implied background precision to preserve rho(r=0) = rho0
    # when pi_y = 0.25, pi_p = 1.0.
    pi_y_eff = pi_y_f * (4.0 * rho0_f / (1.0 - rho0_f))
    rho0_eff = float(equilibrium_rho(pi_y_eff, pi_p_f, r_f))
    phi_eff = phi_f * (1.0 - rho0_eff) / (1.0 - rho0_f)
    pi_indiv_mult = float(equilibrium_individual_precision(pi_y_eff, pi_p_f, r_f))

    F_arr = np.asarray(F_grid, dtype=float)
    eval_F = np.append(F_arr, 1000.0)
    n_pts = eval_F.shape[0]

    # Precompute network precision & effective category bias at every F (including exact F = 1000.0)
    neff_net_arr = np.empty(n_pts, dtype=float)
    eff_bias_arr = np.empty(n_pts, dtype=float)
    neff_div_arr = np.empty(n_pts, dtype=float)
    bias_div_arr = np.empty(n_pts, dtype=float)

    for idx, F_val in enumerate(eval_F):
        n_tot = max(1.0, float(n_ref * ((float(F_val) / float(F_ref)) ** (-alpha))))
        nc_act = min(float(n_core), n_tot)
        np_act = max(0.0, n_tot - float(n_core))

        neff_net_arr[idx] = pi_indiv_mult * analytical_core_periphery_neff(nc_act, np_act, rho0=rho0_eff, phi=phi_eff)
        P_c = core_conditional_precision_f(nc_act, rho0=rho0_eff, phi=phi_eff)
        P_p = np_act / (1.0 - rho0_eff)
        w_core_share = P_c / max(P_c + P_p, 1e-12)
        avg_gamma = w_core_share * core_bias_loading + (1.0 - w_core_share) * periph_bias_loading
        eff_bias_arr[idx] = avg_gamma * category_bias_theta

        np_div = max(np_act, 0.5 * n_tot)
        nc_div = n_tot - np_div
        neff_div_arr[idx] = pi_indiv_mult * analytical_core_periphery_neff(nc_div, np_div, rho0=rho0_eff, phi=phi_eff)
        Pc_d = core_conditional_precision_f(nc_div, rho0=rho0_eff, phi=phi_eff)
        Pp_d = np_div / (1.0 - rho0_eff)
        wc_d = Pc_d / max(Pc_d + Pp_d, 1e-12)
        bias_div_arr[idx] = (wc_d * core_bias_loading + (1.0 - wc_d) * periph_bias_loading) * category_bias_theta

    M_A = int(M) // 2
    M_B = int(M) - M_A
    is_cat_A = np.concatenate([np.ones((1, M_A), dtype=float), np.zeros((1, M_B), dtype=float)], axis=1)

    hits_het = np.zeros(n_pts, dtype=np.int64)
    hits_unb = np.zeros(n_pts, dtype=np.int64)
    hits_div = np.zeros(n_pts, dtype=np.int64)

    rng = np.random.default_rng(seed)
    done = 0
    while done < n_sims:
        cur_b = min(int(batch_size), int(n_sims) - done)
        q_A = rng.normal(0.0, 1.0, size=(cur_b, M_A))
        q_B = rng.normal(alt_category_edge, 1.0, size=(cur_b, M_B))
        q_all = np.concatenate([q_A, q_B], axis=1)
        require(q_all.shape == (cur_b, M), f"Candidate matrix shape mismatch: {q_all.shape} != {(cur_b, M)}")
        best_team = np.argmax(q_all, axis=1)[:, None]
        z_std = rng.normal(0.0, 1.0, size=(cur_b, M))

        for idx in range(n_pts):
            noise = z_std / np.sqrt(max(neff_net_arr[idx], 1e-6))

            s_het = q_all + eff_bias_arr[idx] * is_cat_A + noise
            top_het = np.argpartition(s_het, -m, axis=1)[:, -m:]
            hits_het[idx] += int(np.sum(np.any(top_het == best_team, axis=1)))

            s_unb = q_all + noise
            top_unb = np.argpartition(s_unb, -m, axis=1)[:, -m:]
            hits_unb[idx] += int(np.sum(np.any(top_unb == best_team, axis=1)))

            s_div = q_all + bias_div_arr[idx] * is_cat_A + z_std / np.sqrt(max(neff_div_arr[idx], 1e-6))
            top_div = np.argpartition(s_div, -m, axis=1)[:, -m:]
            hits_div[idx] += int(np.sum(np.any(top_div == best_team, axis=1)))

        done += cur_b

    require(done == n_sims, f"Processed sample count {done} != requested {n_sims}.")
    prob_het = (hits_het / float(n_sims)).tolist()
    prob_unb = (hits_unb / float(n_sims)).tolist()
    prob_div = (hits_div / float(n_sims)).tolist()

    return {
        "F_grid": F_arr.tolist(),
        "pi_y_effective": float(pi_y_eff),
        "rho0_effective": float(rho0_eff),
        "phi_effective": float(phi_eff),
        "pi_individual_effective": float(pi_indiv_mult),
        "effective_category_bias": eff_bias_arr[:-1].tolist(),
        "win_prob_biased_peeling": prob_het[:-1],
        "win_prob_unbiased_benchmark": prob_unb[:-1],
        "win_prob_outsider_syndicate_policy": prob_div[:-1],
        "at_F1bn": {
            "F_exact_millions": 1000.0,
            "effective_category_bias": float(eff_bias_arr[-1]),
            "win_prob_biased_pct": float(prob_het[-1] * 100.0),
            "win_prob_outsider_policy_pct": float(prob_div[-1] * 100.0),
            "win_prob_unbiased_pct": float(prob_unb[-1] * 100.0),
        },
    }
