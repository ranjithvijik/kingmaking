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

import math
import numpy as np


# =============================================================================
# Section VI Core Matrix & Analytical Functions (Propositions 7 & 8, Remark)
# =============================================================================

def build_core_periphery_R(n_c: int, n_p: int, rho0: float = 0.2, phi: float = 0.3) -> np.ndarray:
    """
    Constructs correlation matrix R for integer n_c core and n_p peripheral kingmakers.
    Core-core off-diagonal pairs: rho0 + phi. All other off-diagonal pairs: rho0.
    """
    n_c_int = int(round(n_c))
    n_p_int = int(round(n_p))
    n = n_c_int + n_p_int
    if n == 0:
        return np.zeros((0, 0))
    R = np.full((n, n), rho0, dtype=float)
    if n_c_int > 0:
        R[:n_c_int, :n_c_int] = rho0 + phi
    np.fill_diagonal(R, 1.0)
    return R


def gls_weights(R: np.ndarray) -> np.ndarray:
    """Proposition 7: Efficient summary raw weights g = R^{-1} 1."""
    if R.shape[0] == 0:
        return np.array([])
    return np.linalg.solve(R, np.ones(R.shape[0]))


def neff_from_matrix(R: np.ndarray) -> float:
    """Proposition 7, Equation (15): n_eff(R) = 1' R^{-1} 1 = sum_i g_i."""
    n = R.shape[0]
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0
    return float(np.sum(gls_weights(R)))


def marginal_info_loss_eq16(R: np.ndarray) -> np.ndarray:
    """Proposition 7, Equation (16): Delta_i = g_i^2 / [R^{-1}]_{ii}."""
    if R.shape[0] == 0:
        return np.array([])
    if R.shape[0] == 1:
        return np.array([1.0])
    R_inv = np.linalg.inv(R)
    g = R_inv @ np.ones(R.shape[0])
    return (g ** 2) / np.diag(R_inv)


def core_conditional_precision_f(n_c: float, rho0: float = 0.2, phi: float = 0.3) -> float:
    """
    Proof of Proposition 8 (Appendix A):
    For n_c >= 1, f(n_c) = n_c / (n_c * phi + a), where a = 1 - rho0 - phi.
    For 0 <= n_c <= 1, f(n_c) = n_c / (1 - rho0), continuous at n_c = 0 and n_c = 1.
    """
    if n_c <= 0.0:
        return 0.0
    b = 1.0 - rho0
    if n_c <= 1.0:
        return float(n_c / b)
    a = 1.0 - rho0 - phi
    return float(n_c / (n_c * phi + a))


def analytical_core_periphery_neff(n_c: float, n_p: float, rho0: float = 0.2, phi: float = 0.3) -> float:
    """Proof of Proposition 8: P = f(n_c) + n_p / b, n_eff = 1 / (rho0 + 1 / P)."""
    if n_c <= 0.0 and n_p <= 0.0:
        return 0.0
    b = 1.0 - rho0
    P = core_conditional_precision_f(n_c, rho0=rho0, phi=phi) + (max(0.0, n_p) / b)
    return 0.0 if P <= 0.0 else float(1.0 / (rho0 + 1.0 / P))


def solve_network_beauty_contest(
    G: np.ndarray,
    r_vec,
    pi_y: float = 0.25,
    pi_p: float = 1.0,
    q_bar: float = 0.0,
    sigma_q: float = 1.0,
) -> dict:
    """Section VI Remark: Linear Bayesian Nash Equilibrium on neighbor graph G."""
    n = G.shape[0]
    r_arr = np.broadcast_to(np.asarray(r_vec, dtype=float), (n,))
    pi_q = 1.0 / (sigma_q ** 2)
    Pi_0 = pi_q + pi_y + pi_p
    beta_y, beta_p, c_0 = pi_y / Pi_0, pi_p / Pi_0, pi_q * q_bar / Pi_0

    I_n = np.eye(n)
    R_diag = np.diag(r_arr)

    v = np.linalg.solve(I_n - beta_p * (R_diag @ G), beta_p * (1.0 - r_arr))
    w = np.linalg.solve(I_n - (R_diag @ G), (beta_y / beta_p) * v)
    k_0 = np.linalg.solve(I_n - (R_diag @ G), (c_0 / beta_p) * v)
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
    if np.any(row_sq >= 0.999):
        raise ValueError(f"Factor loading squared row norm >= 1 detected (max={np.max(row_sq):.4f})")
    R = F_loadings @ F_loadings.T
    np.fill_diagonal(R, 1.0)
    return R


def build_multi_community_R(
    n_total: int = 100,
    rho0: float = 0.20,
    community_sizes: tuple[int, ...] = (10, 14, 18, 24, 34),
    community_phis: tuple[float, ...] = (0.30, 0.24, 0.18, 0.12, 0.06),
    bridge_weight: float = 0.05,
) -> np.ndarray:
    """
    Bubna, Das, and Prabhala (2020) Multi-Community VC Cliques:
    Allocators ordered from largest capital (index 0) to smallest (index n_total-1).
    Larger flagship funds cluster in tighter syndication cliques (higher community_phi),
    with a cross-clique bridge factor connecting adjacent capital tiers.
    """
    if sum(community_sizes) != n_total:
        raise ValueError("community_sizes must sum to n_total")
    n_comm = len(community_sizes)
    # Columns: [global SF consensus, comm_0..comm_{K-1}, K-1 bridge factors]
    F_mat = np.zeros((n_total, 1 + n_comm + (n_comm - 1)), dtype=float)
    F_mat[:, 0] = np.sqrt(rho0)

    cursor = 0
    for c_idx, (sz, phi_c) in enumerate(zip(community_sizes, community_phis)):
        sl = slice(cursor, cursor + sz)
        # Split excess correlation between pure clique factor and adjacent-tier syndication bridge
        has_bridge = bridge_weight if c_idx < n_comm - 1 else 0.0
        F_mat[sl, 1 + c_idx] = np.sqrt(max(0.0, phi_c - has_bridge))
        if c_idx < n_comm - 1:
            bridge_col = 1 + n_comm + c_idx
            F_mat[sl, bridge_col] = np.sqrt(bridge_weight)
            # First half of next community co-syndicates across the bridge
            next_half = slice(cursor + sz, cursor + sz + max(1, community_sizes[c_idx + 1] // 2))
            F_mat[next_half, bridge_col] = np.sqrt(0.5 * bridge_weight)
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
    co-investment links. Shared social/deal-flow signals propagate over graph
    neighborhoods (I + 0.65 A), scaled so more central hubs carry higher shared-network
    variance phi_i = phi_max * (deg_i / max_deg)^0.8.
    """
    rng = np.random.default_rng(seed)
    m0 = max(m_attach + 1, 4)
    A = np.zeros((n_total, n_total), dtype=float)
    # Initial clique among top m0 largest funds
    for i in range(m0):
        for j in range(i + 1, m0):
            A[i, j] = 1.0
            A[j, i] = 1.0

    degrees = np.sum(A, axis=1)
    for new_node in range(m0, n_total):
        probs = degrees[:new_node] / np.sum(degrees[:new_node])
        targets = rng.choice(new_node, size=m_attach, replace=False, p=probs)
        for t in targets:
            A[new_node, t] = 1.0
            A[t, new_node] = 1.0
        degrees = np.sum(A, axis=1)

    # Neighborhood influence matrix W = I + 0.70 * A
    W = np.eye(n_total) + 0.70 * A
    row_norms = np.linalg.norm(W, axis=1, keepdims=True)
    W_unit = W / np.maximum(row_norms, 1e-12)

    rel_deg = degrees / np.maximum(np.max(degrees), 1.0)
    phi_vec = phi_max * (rel_deg ** 0.75)

    F_mat = np.column_stack([
        np.full(n_total, np.sqrt(rho0)),
        np.sqrt(phi_vec)[:, None] * W_unit,
    ])
    return _factor_loadings_to_correlation(F_mat)


def build_strategic_cloud_hub_spoke_R(
    n_total: int = 100,
    n_hyperscalers: int = 4,
    n_core_vcs: int = 10,
    rho0: float = 0.20,
    phi_cloud: float = 0.38,
    phi_core: float = 0.28,
    phi_partnership: float = 0.14,
) -> np.ndarray:
    """
    Federal Trade Commission (2025) Strategic Cloud Hub-and-Spoke Topology:
    - Top n_hyperscalers (indices 0..3: GPU/cloud hyperscalers like Nvidia, Microsoft,
      Amazon, Google) share intense cloud-telemetry & compute-allocation factor phi_cloud
      plus partnership overlap phi_partnership with core VCs.
    - Next n_core_vcs (indices 4..13: flagship multistage VCs) share core VC consensus
      phi_core plus cloud partnership factor phi_partnership.
    - Remaining peripheral VCs (indices 14..99) share only baseline SF consensus rho0
      plus sparse spoke links to individual cloud hubs.
    """
    # Factors: [0: SF consensus, 1: Cloud hub factor, 2: Core VC factor, 3: Cloud-Core partnership, 4..7: 4 individual cloud spokes]
    F_mat = np.zeros((n_total, 4 + n_hyperscalers), dtype=float)
    F_mat[:, 0] = np.sqrt(rho0)

    # Cloud hyperscalers (largest balance sheets -> survive to highest F)
    h_sl = slice(0, n_hyperscalers)
    F_mat[h_sl, 1] = np.sqrt(phi_cloud - phi_partnership)
    F_mat[h_sl, 3] = np.sqrt(phi_partnership)
    for h_idx in range(n_hyperscalers):
        F_mat[h_idx, 4 + h_idx] = np.sqrt(0.06)

    # Core multistage VCs
    c_sl = slice(n_hyperscalers, n_hyperscalers + n_core_vcs)
    F_mat[c_sl, 2] = np.sqrt(phi_core - phi_partnership)
    F_mat[c_sl, 3] = np.sqrt(phi_partnership)

    # First 20 peripheral funds receive cloud-credits spoke deal flow from one hyperscaler
    n_spokes = min(20, n_total - n_hyperscalers - n_core_vcs)
    for s_offset in range(n_spokes):
        idx = n_hyperscalers + n_core_vcs + s_offset
        hub_col = 4 + (s_offset % n_hyperscalers)
        F_mat[idx, hub_col] = np.sqrt(0.06)

    return _factor_loadings_to_correlation(F_mat)


def average_off_diagonal_corr(R: np.ndarray) -> float:
    """Computes mean off-diagonal pairwise correlation rho_bar of matrix R."""
    n = R.shape[0]
    if n <= 1:
        return 0.0
    return float((np.sum(R) - np.trace(R)) / (n * (n - 1)))


def continuous_matrix_peeling_neff(R_full: np.ndarray, n_active: float) -> float:
    """
    Evaluates effective judgments n_eff when the top n_active largest allocators
    (indices 0 .. n_active) survive as F rises.
    Exact at all integer n_active = k in {1, ..., N}, and smoothly interpolates
    between k = floor(n_active) and k + 1 for fractional expected headcounts.
    """
    n_max = R_full.shape[0]
    if n_active <= 0.0:
        return 0.0
    if n_active >= n_max:
        return neff_from_matrix(R_full)
    if n_active <= 1.0:
        return float(n_active)

    k_lo = int(math.floor(n_active))
    frac = n_active - k_lo
    neff_lo = neff_from_matrix(R_full[:k_lo, :k_lo])
    if frac < 1e-12:
        return neff_lo
    neff_hi = neff_from_matrix(R_full[: k_lo + 1, : k_lo + 1])
    return float((1.0 - frac) * neff_lo + frac * neff_hi)


# =============================================================================
# Shapley Information Value vs. Marginal Schur-Complement Removal (Eq. 16)
# =============================================================================

def exact_shapley_neff(R: np.ndarray) -> np.ndarray:
    """
    Computes exact Shapley values psi_i for the cooperative information game
    v(S) = n_eff(R_{S,S}) = 1_S' (R_{S,S})^{-1} 1_S across all 2^n subsets S.
    Exact for n <= 14; satisfies sum_i psi_i = n_eff(R) identically.
    """
    n = R.shape[0]
    if n == 0:
        return np.array([])
    if n > 14:
        raise ValueError(f"Use permutation_shapley_neff for n={n} > 14.")

    num_masks = 1 << n
    v = np.zeros(num_masks, dtype=float)
    popcount = np.zeros(num_masks, dtype=int)

    for mask in range(1, num_masks):
        nodes = [i for i in range(n) if (mask >> i) & 1]
        popcount[mask] = len(nodes)
        if len(nodes) == 1:
            v[mask] = 1.0
        else:
            sub_R = R[np.ix_(nodes, nodes)]
            v[mask] = float(np.sum(np.linalg.solve(sub_R, np.ones(len(nodes)))))

    # Precompute combinatorial weights |S|! (n - |S| - 1)! / n!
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


def permutation_shapley_neff(R: np.ndarray, n_perms: int = 1200, seed: int = 2026) -> np.ndarray:
    """
    Computes Shapley information values via antithetic random permutations and
    exact incremental Cholesky / block-Schur inverse updates in O(n^3) per permutation
    (as opposed to O(n^4) naive re-inversion), guaranteeing sum_i psi_i = n_eff(R).
    """
    n = R.shape[0]
    if n <= 12:
        return exact_shapley_neff(R)

    rng = np.random.default_rng(seed)
    half_perms = max(1, n_perms // 2)
    shapley_acc = np.zeros(n, dtype=float)

    for _ in range(half_perms):
        p_fwd = rng.permutation(n)
        for perm in (p_fwd, p_fwd[::-1]):
            # Incremental maintenance of A_k = (R_{S_k, S_k})^{-1} via border Schur formula:
            # Adding node idx with correlation vector r_vec to existing S_k:
            #   u = A_k @ r_vec
            #   s = 1 - r_vec' u  (Schur scalar > 0)
            #   g_old = A_k @ 1_k
            #   New n_eff(S_k U {idx}) - n_eff(S_k) = (1 - 1_k' u)^2 / s = (1 - sum(u))^2 / s!
            # Notice how clean that identity is: marginal gain of adding idx to S_k is (1 - 1' A_k r)^2 / (1 - r' A_k r)!
            first = perm[0]
            shapley_acc[first] += 1.0
            A_inv = np.array([[1.0]], dtype=float)
            active = [first]

            for step in range(1, n):
                idx = perm[step]
                r_vec = R[active, idx]
                u = A_inv @ r_vec
                schur = max(1.0 - float(r_vec @ u), 1e-12)
                one_minus_sum_u = 1.0 - float(np.sum(u))
                gain = (one_minus_sum_u ** 2) / schur
                shapley_acc[idx] += gain

                if step < n - 1:
                    # Rank-1 update to build A_{k+1}
                    k_sz = step + 1
                    A_next = np.empty((k_sz, k_sz), dtype=float)
                    inv_s = 1.0 / schur
                    A_next[:-1, :-1] = A_inv + inv_s * np.outer(u, u)
                    A_next[:-1, -1] = -inv_s * u
                    A_next[-1, :-1] = -inv_s * u
                    A_next[-1, -1] = inv_s
                    A_inv = A_next
                    active.append(idx)

    total_perms = 2 * half_perms
    est = shapley_acc / total_perms
    # Project tiny Monte Carlo drift (< 1e-14 on sum because telescoping sum = n_eff(R) on every permutation!)
    return est


# =============================================================================
# Heterogeneous Category Beliefs ("When the consensus is wrong")
# =============================================================================

def simulate_category_bias_across_peeling(
    F_grid: np.ndarray,
    alpha: float = 1.25,
    n_ref: float = 100.0,
    n_core: int = 10,
    rho0: float = 0.20,
    phi: float = 0.30,
    category_bias_theta: float = 1.50,
    alt_category_edge: float = 0.35,
    core_bias_loading: float = 1.00,
    periph_bias_loading: float = 0.15,
    M: int = 100,
    m: int = 5,
    n_sims: int = 25000,
    seed: int = 2026,
) -> dict:
    """
    Simulates winner discovery across experiment costs F when candidate teams
    belong to two competing AI paradigms:
      - Category A (M/2 teams): SF Consensus favored paradigm, q_j ~ N(0, 1),
        overrated by +theta_cat * gamma_i by allocator i.
      - Category B (M/2 teams): Alternative paradigm, q_j ~ N(alt_category_edge, 1),
        no positive consensus hype.
    Core allocators (largest n_core funds) carry full consensus bias loading gamma_c = 1.0,
    while peripheral/outsider allocators carry diversified loading gamma_p = 0.15.
    As F rises and peels peripheral outsiders out, BOTH n_eff falls AND market-average
    category bias rises toward core_bias_loading * theta_cat.
    """
    rng = np.random.default_rng(seed)
    M_half = M // 2
    q_A = rng.normal(0.0, 1.0, size=(n_sims, M_half))
    q_B = rng.normal(alt_category_edge, 1.0, size=(n_sims, M_half))
    q_all = np.concatenate([q_A, q_B], axis=1)
    best_team = np.argmax(q_all, axis=1)[:, None]
    z_std = rng.normal(0.0, 1.0, size=q_all.shape)

    is_cat_A = np.concatenate([np.ones((1, M_half)), np.zeros((1, M_half))], axis=1)

    win_prob_peeling_het = []
    win_prob_peeling_unbiased = []
    win_prob_diverse_outsiders = []
    effective_bias_curve = []

    for F_val in F_grid:
        n_tot = float(n_ref * ((F_val / 100.0) ** (-alpha)))
        n_tot = max(1.0, n_tot)
        nc_act = min(float(n_core), n_tot)
        np_act = max(0.0, n_tot - float(n_core))

        neff_net = analytical_core_periphery_neff(nc_act, np_act, rho0=rho0, phi=phi)
        # Under GLS weighting (or equal-weighted market valuation), compute GLS-weighted bias loading:
        # Conditional precisions: core P_c = f(nc_act), periphery P_p = np_act / (1 - rho0)
        P_c = core_conditional_precision_f(nc_act, rho0=rho0, phi=phi)
        P_p = np_act / (1.0 - rho0)
        w_core_share = P_c / max(P_c + P_p, 1e-12)
        avg_gamma = w_core_share * core_bias_loading + (1.0 - w_core_share) * periph_bias_loading
        eff_bias = avg_gamma * category_bias_theta
        effective_bias_curve.append(float(eff_bias))

        # Market ranking signal with GLS effective precision neff_net (pi = 1)
        noise = z_std / np.sqrt(max(neff_net, 1e-6))

        # 1. Core-heavy biased market (peels diverse periphery first)
        s_het = q_all + eff_bias * is_cat_A + noise
        top_het = np.argpartition(s_het, -m, axis=1)[:, -m:]
        win_prob_peeling_het.append(float(np.mean(np.any(top_het == best_team, axis=1))))

        # 2. Counterfactual: same network precision neff_net, zero category error (theta_cat = 0)
        s_unb = q_all + noise
        top_unb = np.argpartition(s_unb, -m, axis=1)[:, -m:]
        win_prob_peeling_unbiased.append(float(np.mean(np.any(top_unb == best_team, axis=1))))

        # 3. Counterfactual policy: preserve at least 50% outsider syndicate participation
        # while strictly conserving total active headcount (nc_div + np_div == n_tot for all F)
        np_div = max(np_act, 0.5 * n_tot)
        nc_div = n_tot - np_div
        neff_div = analytical_core_periphery_neff(nc_div, np_div, rho0=rho0, phi=phi)
        Pc_d = core_conditional_precision_f(nc_div, rho0=rho0, phi=phi)
        Pp_d = np_div / (1.0 - rho0)
        wc_d = Pc_d / max(Pc_d + Pp_d, 1e-12)
        bias_d = (wc_d * core_bias_loading + (1.0 - wc_d) * periph_bias_loading) * category_bias_theta
        s_div = q_all + bias_d * is_cat_A + z_std / np.sqrt(max(neff_div, 1e-6))
        top_div = np.argpartition(s_div, -m, axis=1)[:, -m:]
        win_prob_diverse_outsiders.append(float(np.mean(np.any(top_div == best_team, axis=1))))

    idx_1bn = int(np.argmin(np.abs(np.asarray(F_grid, dtype=float) - 1000.0)))
    return {
        "F_grid": F_grid.tolist(),
        "effective_category_bias": effective_bias_curve,
        "win_prob_biased_peeling": win_prob_peeling_het,
        "win_prob_unbiased_benchmark": win_prob_peeling_unbiased,
        "win_prob_outsider_syndicate_policy": win_prob_diverse_outsiders,
        "at_F1bn": {
            "win_prob_biased_pct": float(win_prob_peeling_het[idx_1bn] * 100.0),
            "win_prob_outsider_policy_pct": float(win_prob_diverse_outsiders[idx_1bn] * 100.0),
            "win_prob_unbiased_pct": float(win_prob_peeling_unbiased[idx_1bn] * 100.0),
        },
    }
