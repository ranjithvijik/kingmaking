"""
Script 3: Network Core-Periphery Structure, Propositions 7 & 8, Section VI Remark, and Figure 5
Paper: "Kingmaking: How Venture Capitalists Pick Artificial Intelligence Winners"
       Marta Zava (SDA Bocconi School of Management, November 2026)

Ingests ``KingmakingConfig.from_env_or_defaults()`` across all analytical, matrix, Monte Carlo,
and figure routines, using unconditional ``require(...)`` checks.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator

from kingmaking import KingmakingConfig, require
from kingmaking.core import (
    OUTPUT_DIR,
    beauty_contest_weight,
    effective_judgments,
    kingmakers_n,
    save_results_manifest,
    stage_execution_guard,
)
from kingmaking.empirical import load_and_audit_frontier_deals
from kingmaking.networks import (
    analytical_core_periphery_neff,
    build_core_periphery_R,
    core_conditional_precision_f,
    gls_weights,
    marginal_info_loss_eq16,
    neff_from_matrix,
    solve_network_beauty_contest,
)
from kingmaking.plotting import (
    COL_BLUE,
    COL_DARK,
    COL_GRAY,
    COL_GREEN,
    LS_DASHDOT,
    LS_DOTTED,
    LS_SOLID,
    configure_style,
    save_figure,
    style_axes,
)


def verify_proposition_7(cfg: KingmakingConfig, n_sims: int = 80000) -> dict:
    """Verifies Proposition 7 (Equations 15 & 16) via exact algebra and remainder-safe Monte Carlo GLS."""
    R_eq = build_core_periphery_R(0, 12, rho0=cfg.rho, phi=0.0)
    require(
        bool(np.isclose(neff_from_matrix(R_eq), effective_judgments(12, cfg.rho), rtol=1e-12)),
        "Equicorrelated matrix neff != Lemma 1 formula.",
    )

    n_irr = 12
    # Scale excess loadings proportional to 1 - cfg.rho so row squared norms stay < 1 across all 0 < cfg.rho < 1
    headroom = 0.90 * (1.0 - cfg.rho)
    core_var = min(0.45, 0.65 * headroom)
    comm_var = min(0.25, 0.45 * headroom)
    load_sf = np.full(n_irr, np.sqrt(cfg.rho))
    load_core = np.array([np.sqrt(core_var)] * 5 + [0.0] * 7)
    load_comm = np.array([0.0] * 5 + [np.sqrt(comm_var)] * 4 + [0.0] * 3)
    F_mat = np.column_stack([load_sf, load_core, load_comm])
    R_irr = F_mat @ F_mat.T
    np.fill_diagonal(R_irr, 1.0)

    g_irr = gls_weights(R_irr)
    neff_irr = neff_from_matrix(R_irr)
    deltas_eq16 = marginal_info_loss_eq16(R_irr)

    deltas_exact_removal = np.zeros(n_irr)
    for i in range(n_irr):
        keep = [idx for idx in range(n_irr) if idx != i]
        deltas_exact_removal[i] = neff_irr - neff_from_matrix(R_irr[np.ix_(keep, keep)])

    require(
        bool(np.allclose(deltas_eq16, deltas_exact_removal, atol=1e-12, rtol=1e-12)),
        "Proposition 7 Eq. (16) marginal loss != exact leave-one-out removal.",
    )
    require(
        g_irr[-1] > g_irr[0] and deltas_eq16[-1] > deltas_eq16[0],
        "Structural-hole node must receive higher GLS weight and removal value than redundant core node.",
    )

    rng = np.random.default_rng(cfg.seed + 77)
    sigma_e = 1.0
    L_chol = np.linalg.cholesky((sigma_e ** 2) * R_irr)
    w_norm = g_irr / np.sum(g_irr)

    batch_size = 10000
    gls_sq_sum = 0.0
    mean_sq_sum = 0.0
    done = 0
    while done < n_sims:
        cur_b = min(batch_size, n_sims - done)
        errors = rng.standard_normal((cur_b, n_irr)) @ L_chol.T
        gls_sq_sum += float(np.sum((errors @ w_norm) ** 2))
        mean_sq_sum += float(np.sum(np.mean(errors, axis=1) ** 2))
        done += cur_b

    require(done == n_sims, f"Processed {done} != {n_sims} samples in Prop 7 MC.")
    gls_err_var = gls_sq_sum / float(n_sims)
    mean_err_var = mean_sq_sum / float(n_sims)
    theo_gls_var = (sigma_e ** 2) / neff_irr

    require(abs(gls_err_var - theo_gls_var) / theo_gls_var < 0.02, "Prop 7 MC GLS variance mismatch.")
    require(gls_err_var < mean_err_var, "GLS summary must achieve strictly lower variance than unweighted mean.")

    return {
        "neff_irregular": neff_irr,
        "max_eq16_discrepancy": float(np.max(np.abs(deltas_eq16 - deltas_exact_removal))),
        "g_core_node": float(g_irr[0]),
        "g_structural_hole_node": float(g_irr[-1]),
        "delta_core_node": float(deltas_eq16[0]),
        "delta_structural_hole_node": float(deltas_eq16[-1]),
        "mc_gls_var": gls_err_var,
        "exact_gls_var": theo_gls_var,
        "mc_unweighted_mean_var": mean_err_var,
    }


def verify_proposition_8_and_frontier_numbers(cfg: KingmakingConfig) -> dict:
    """Verifies Proposition 8 (parts i, ii, iii) and Section VI.B frontier calibration."""
    nc = int(cfg.n_core)
    n_tot_init = max(int(round(cfg.n_ref)), nc + 10)
    np_init = n_tot_init - nc
    rho0, phi = cfg.rho, cfg.phi
    a = 1.0 - rho0 - phi
    b = 1.0 - rho0
    alpha = cfg.alpha

    R_init = build_core_periphery_R(nc, np_init, rho0, phi)
    neff_mat = neff_from_matrix(R_init)
    neff_ana = analytical_core_periphery_neff(nc, np_init, rho0, phi)
    require(bool(np.isclose(neff_mat, neff_ana, rtol=1e-12)), "Prop 8 matrix vs analytical neff mismatch.")

    for test_nc in [0, 1, 2, 5, nc]:
        for test_np in [0, 1, 5, 20]:
            if test_nc + test_np == 0:
                continue
            require(
                bool(
                    np.isclose(
                        neff_from_matrix(build_core_periphery_R(test_nc, test_np, rho0, phi)),
                        analytical_core_periphery_neff(test_nc, test_np, rho0, phi),
                        rtol=1e-12,
                    )
                ),
                f"Prop 8 submatrix check failed at nc={test_nc}, np={test_np}.",
            )

    for frac_nc in np.linspace(0.0, 1.0, 21):
        require(
            bool(
                np.isclose(
                    analytical_core_periphery_neff(frac_nc, float(np_init), rho0, phi),
                    effective_judgments(float(np_init) + frac_nc, rho0),
                    rtol=1e-12,
                )
            ),
            "Prop 8 fractional continuity on nc in [0, 1] failed.",
        )

    if nc >= 2 and phi > 0.0:
        f_diff_num = core_conditional_precision_f(nc, rho0, phi) - core_conditional_precision_f(nc - 1, rho0, phi)
        f_diff_proof = a / ((nc * phi + a) * ((nc - 1) * phi + a))
        require(bool(np.isclose(f_diff_num, f_diff_proof, rtol=1e-12)), "Prop 8 core marginal precision identity failed.")
        require(f_diff_proof < 1.0 / b, "Prop 8 core marginal precision must be < peripheral 1/b.")

    require(
        bool(
            np.isclose(
                core_conditional_precision_f(1, rho0, phi) - core_conditional_precision_f(0, rho0, phi),
                1.0 / b,
                rtol=1e-12,
            )
        ),
        "Prop 8 f(1) - f(0) != 1/b.",
    )

    deltas_init = marginal_info_loss_eq16(R_init)
    delta_c = float(deltas_init[0])
    delta_p = float(deltas_init[-1])
    if phi > 0.0 and nc >= 2:
        require(delta_p > delta_c, "Prop 8(i) peripheral Delta_p must exceed core Delta_c.")

    min_departure_gap = np.inf
    if phi > 0.0 and nc >= 2:
        for j in range(1, min(nc, np_init) + 1):
            neff_periph_left = analytical_core_periphery_neff(nc, np_init - j, rho0, phi)
            neff_core_left = analytical_core_periphery_neff(nc - j, np_init, rho0, phi)
            gap = neff_core_left - neff_periph_left
            min_departure_gap = min(min_departure_gap, gap)
            require(gap > 0.0, f"Prop 8(ii) departure gap <= 0 at j={j}.")
    else:
        min_departure_gap = 0.0

    n_tot = nc + np_init
    n_pairs = n_tot * (n_tot - 1) // 2
    n_core_pairs = nc * (nc - 1) // 2
    avg_rho = (n_core_pairs * (rho0 + phi) + (n_pairs - n_core_pairs) * rho0) / max(n_pairs, 1)

    F_core_only = float(cfg.F_ref * (cfg.n_ref / float(nc)) ** (1.0 / alpha))
    neff_at_Fcore_network = analytical_core_periphery_neff(nc, 0, rho0, phi)
    neff_at_Fcore_homog = float(effective_judgments(nc, avg_rho))
    neff_at_Fcore_outside = analytical_core_periphery_neff(0, nc, rho0, phi)
    require(
        bool(np.isclose(neff_at_Fcore_network, effective_judgments(nc, rho0 + phi), rtol=1e-12)),
        "Prop 8(iii) core-only neff != Lemma 1 at rho0 + phi.",
    )

    core_ceiling = 1.0 / (rho0 + phi)
    periph_ceiling = 1.0 / rho0
    homog_ceiling = 1.0 / avg_rho
    overstatement_ratio = neff_at_Fcore_homog / neff_at_Fcore_network
    if phi > 0.0 and nc >= 2:
        require(overstatement_ratio > 1.0, "Homogeneous correlation must overstate core-only network precision.")

    if cfg.is_paper_model_params:
        require(round(F_core_only, -1) == 630.0, "Baseline F_core_only != $630m.")
        require(round(neff_at_Fcore_homog, 1) == 3.5, "Baseline homog neff at F_core != 3.5.")
        require(round(neff_at_Fcore_network, 1) == 1.8, "Baseline network neff at F_core != 1.8.")
        require(bool(np.isclose(core_ceiling, 2.0)), "Baseline core ceiling != 2.0.")
        require(round(homog_ceiling, 1) == 4.9, "Baseline homog ceiling != 4.9.")
        require(round(overstatement_ratio) == 2, "Baseline overstatement ratio != ~2x.")

    return {
        "neff_initial_100": neff_ana,
        "delta_p": delta_p,
        "delta_c": delta_c,
        "min_prop8_ii_gap": float(min_departure_gap),
        "avg_rho_100": float(avg_rho),
        "F_core_only_millions": F_core_only,
        "neff_at_Fcore_network": neff_at_Fcore_network,
        "neff_at_Fcore_homog": neff_at_Fcore_homog,
        "neff_at_Fcore_large_outside_core": neff_at_Fcore_outside,
        "overstatement_ratio": float(overstatement_ratio),
        "core_ceiling": core_ceiling,
        "periph_ceiling": periph_ceiling,
        "homog_ceiling": homog_ceiling,
    }


def verify_section6_remark(cfg: KingmakingConfig) -> dict:
    """Verifies the Remark in Section VI.B (p. 23) on neighbor coordination invariance."""
    n = 15
    A = np.zeros((n, n), dtype=float)
    A[:5, :5] = 1.0
    np.fill_diagonal(A, 0.0)
    for p_idx in range(5, n):
        hub = p_idx % 5
        A[p_idx, hub] = 1.0
        A[hub, p_idx] = 1.0
        if p_idx % 2 == 0:
            hub2 = (p_idx + 1) % 5
            A[p_idx, hub2] = 1.0
            A[hub2, p_idx] = 1.0

    degrees = np.sum(A, axis=1)
    G = A / degrees[:, None]

    r_uniform = cfg.r_risk if (not cfg.is_paper_model_params and cfg.r_risk > 0.0) else 0.5
    eq_unif = solve_network_beauty_contest(G, r_uniform, pi_y=cfg.pi_y, pi_p=cfg.pi_p)
    target_omega = float(beauty_contest_weight(cfg.pi_y, cfg.pi_p, r_uniform))
    require(
        bool(np.allclose(eq_unif["omega"], target_omega, atol=1e-13)),
        "Section VI Remark uniform-r invariance failed.",
    )

    r_central = 0.25 + 0.50 * (degrees / np.max(degrees))
    eq_cent = solve_network_beauty_contest(G, r_central, pi_y=cfg.pi_y, pi_p=cfg.pi_p)
    require(
        float(np.min(eq_cent["omega"][:5])) > float(np.max(eq_cent["omega"][5:])),
        "Section VI Remark centrality-increasing r check failed.",
    )

    return {
        "uniform_r_tested": float(r_uniform),
        "uniform_r_max_diff": float(np.max(np.abs(eq_unif["omega"] - target_omega))),
        "uniform_omega": target_omega,
        "centrality_r_core_mean_omega": float(np.mean(eq_cent["omega"][:5])),
        "centrality_r_periph_mean_omega": float(np.mean(eq_cent["omega"][5:])),
    }


def generate_figure5(cfg: KingmakingConfig, show_overlays: bool = True) -> None:
    """Figure 5 (p. 25): Kingmakers in a Network (with empirical pre-product deal overlays)."""
    alpha = cfg.alpha
    F_min = float(cfg.F_ref)
    F_max = float(cfg.F_ref * (max(cfg.n_ref, 2.0) ** (1.0 / alpha)))
    F_vals = np.geomspace(F_min, F_max, 600)
    n_total_F = kingmakers_n(F_vals, alpha=alpha, n_ref=cfg.n_ref, F_ref=cfg.F_ref)

    rho0, phi = cfg.rho, cfg.phi
    N_core_initial = float(cfg.n_core)
    N_tot_initial = max(float(cfg.n_ref), N_core_initial + 10.0)
    N_periph_initial = N_tot_initial - N_core_initial

    n_pairs = N_tot_initial * (N_tot_initial - 1.0) / 2.0
    n_core_pairs = N_core_initial * (N_core_initial - 1.0) / 2.0
    avg_rho = (n_core_pairs * (rho0 + phi) + (n_pairs - n_core_pairs) * rho0) / max(n_pairs, 1.0)

    neff_large_core = np.empty_like(F_vals)
    neff_large_periph = np.empty_like(F_vals)
    neff_no_network = effective_judgments(n_total_F, avg_rho)

    for idx, n_tot in enumerate(n_total_F):
        nc_1 = min(N_core_initial, float(n_tot))
        np_1 = max(0.0, float(n_tot) - N_core_initial)
        neff_large_core[idx] = analytical_core_periphery_neff(nc_1, np_1, rho0, phi)

        np_2 = min(N_periph_initial, float(n_tot))
        nc_2 = max(0.0, float(n_tot) - N_periph_initial)
        neff_large_periph[idx] = analytical_core_periphery_neff(nc_2, np_2, rho0, phi)

    configure_style()
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    style_axes(ax)

    ax.plot(
        F_vals,
        neff_large_periph,
        linestyle=LS_DOTTED,
        color=COL_GREEN,
        linewidth=2.2,
        label="Large allocators outside the core",
        zorder=3,
    )
    ax.plot(
        F_vals,
        neff_no_network,
        linestyle=LS_DASHDOT,
        color=COL_GRAY,
        linewidth=1.85,
        label=r"No network: same average $\rho$",
        zorder=3,
    )
    ax.plot(
        F_vals,
        neff_large_core,
        linestyle=LS_SOLID,
        color=COL_BLUE,
        linewidth=2.1,
        label="Large allocators in the core",
        zorder=4,
    )

    if show_overlays:
        deals_df, _ = load_and_audit_frontier_deals()
        deal_F = deals_df.loc[deals_df["single_round"], "amount_usd_millions"].to_numpy(dtype=float)
        deal_F = deal_F[(deal_F >= F_min) & (deal_F <= F_max)]
        deal_neff = []
        for f_d in deal_F:
            nt = float(kingmakers_n(f_d, alpha=alpha, n_ref=cfg.n_ref, F_ref=cfg.F_ref))
            deal_neff.append(
                analytical_core_periphery_neff(min(N_core_initial, nt), max(0.0, nt - N_core_initial), rho0, phi)
            )
        ax.scatter(
            deal_F,
            deal_neff,
            marker="D",
            s=22,
            facecolor="white",
            edgecolor=COL_BLUE,
            linewidth=1.1,
            zorder=5,
            label="Observed neolab rounds (2023–25)",
        )
        for amt, lbl, dy in [
            (300.0, "Periodic ($300m)", 0.30),
            (500.0, "Poolside ($500m)", 0.32),
            (1000.0, "SSI ($1bn)", -0.36),
            (2000.0, "SSI / TML ($2bn)", 0.28),
        ]:
            if F_min <= amt <= F_max:
                nt = float(kingmakers_n(amt, alpha=alpha, n_ref=cfg.n_ref, F_ref=cfg.F_ref))
                yv = analytical_core_periphery_neff(min(N_core_initial, nt), max(0.0, nt - N_core_initial), rho0, phi)
                ax.annotate(
                    lbl,
                    xy=(amt, yv),
                    xytext=(amt, yv + dy),
                    fontsize=7.8,
                    color=COL_DARK,
                    ha="center",
                    va="center",
                    arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.65},
                    zorder=6,
                )

    y_top = 5.35 if cfg.is_paper_model_params else max(1.5, float(np.max(neff_large_periph)) * 1.16)
    core_ceil = 1.0 / (rho0 + phi)
    ax.axhline(core_ceil, color=COL_BLUE, linestyle=LS_DOTTED, linewidth=1.05, alpha=0.85, zorder=2)
    ax.text(F_min * 1.04, core_ceil + 0.024 * y_top, r"core ceiling $1/(\rho_0 + \phi)$", fontsize=9.0, color="#444444")

    F_core_only = float(cfg.F_ref * (cfg.n_ref / N_core_initial) ** (1.0 / alpha))
    if F_min <= F_core_only <= F_max:
        ax.axvline(F_core_only, color="#555555", linestyle="--", linewidth=0.9, zorder=2)
        ax.text(
            F_core_only * 1.04,
            y_top * 0.89,
            "beyond this cost only\nthe core can fund",
            fontsize=9.0,
            color="#444444",
            va="center",
        )

    ax.set_xscale("log")
    ax.set_xlim(F_min, F_max)
    ax.set_ylim(0.0, y_top)

    xticks = [100, 300, 1000, 3000]
    ax.xaxis.set_major_locator(FixedLocator(xticks))
    ax.xaxis.set_major_formatter(FixedFormatter(["100", "300", "1,000", "3,000"]))
    if cfg.is_paper_model_params:
        ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.minorticks_off()

    ax.set_xlabel(r"Cost of the first informative experiment, $F$ (\$ millions, log scale)")
    ax.set_ylabel(r"Effective independent judgments, $n_{\mathrm{eff}}$")
    ax.legend(loc="lower left", frameon=False, handlelength=2.4, fontsize=8.6)

    fig.tight_layout()
    save_figure(fig, "figure5_kingmakers_in_network")


def main() -> None:
    cfg = KingmakingConfig.from_env_or_defaults()
    with stage_execution_guard(OUTPUT_DIR):
        print("=" * 78)
        print(f"1. PROPOSITION 7: GENERAL NETWORK GLS WEIGHTS & REMOVAL FORMULA [mode={cfg.mode}]")
        print("=" * 78)
        p7 = verify_proposition_7(cfg)
        print(f"Irregular 12-node network n_eff(R)          = {p7['neff_irregular']:.6f}")
        print(f"Max |Eq.(16) Delta_i - exact removal|       = {p7['max_eq16_discrepancy']:.2e}")

        print("\n" + "=" * 78)
        print("2. PROPOSITION 8: CORE-PERIPHERY PEELING & SECTION VI.B FRONTIER NUMBERS")
        print("=" * 78)
        p8 = verify_proposition_8_and_frontier_numbers(cfg)
        print(
            f"At F_core ≈ ${p8['F_core_only_millions']:.0f}m: "
            f"Network n_eff = {p8['neff_at_Fcore_network']:.2f} vs Homog = {p8['neff_at_Fcore_homog']:.2f}"
        )

        print("\n" + "=" * 78)
        print("3. SECTION VI REMARK (P. 23): NETWORK COORDINATION INVARIANCE")
        print("=" * 78)
        rem = verify_section6_remark(cfg)
        print(f"Uniform r={rem['uniform_r_tested']:g} max |omega_i - omega(r)| = {rem['uniform_r_max_diff']:.2e}")

        generate_figure5(cfg, show_overlays=True)
        save_results_manifest(
            {
                "prop7_network": p7,
                "prop8_peeling": p8,
                "section6_remark": rem,
            },
            expected_config=cfg,
        )
        print(f"\nFigure 5 (PNG + PDF) and Section VI JSON manifest saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
