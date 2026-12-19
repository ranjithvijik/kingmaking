"""
Script 3: Network Core-Periphery Structure, Propositions 7 & 8, Section VI Remark, and Figure 5
Paper: "Kingmaking: How Venture Capitalists Pick Artificial Intelligence Winners"
       Marta Zava (SDA Bocconi School of Management, November 2026)

Replicates and validates Section VI and Appendix A proofs for Propositions 7 and 8,
imports shared matrix/network solvers from kingmaking.networks, overlays observed
2023-2025 frontier AI pre-product deals on Figure 5, and exports Section VI results
to outputs/replication_results.json.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator

from kingmaking.core import (
    OUTPUT_DIR,
    beauty_contest_weight,
    effective_judgments,
    kingmakers_n,
    save_results_manifest,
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


def verify_proposition_7(seed=77, n_sims=80000):
    """Verifies Proposition 7 (Equations 15 & 16) via exact algebra and Monte Carlo GLS."""
    R_eq = build_core_periphery_R(0, 12, rho0=0.25, phi=0.0)
    assert np.isclose(neff_from_matrix(R_eq), effective_judgments(12, 0.25), rtol=1e-12)

    n_irr = 12
    load_sf = np.full(n_irr, np.sqrt(0.20))
    load_core = np.array([np.sqrt(0.45)] * 5 + [0.0] * 7)
    load_comm = np.array([0.0] * 5 + [np.sqrt(0.25)] * 4 + [0.0] * 3)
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

    assert np.allclose(deltas_eq16, deltas_exact_removal, atol=1e-12, rtol=1e-12)
    assert g_irr[-1] > g_irr[0] and deltas_eq16[-1] > deltas_eq16[0]

    rng = np.random.default_rng(seed)
    sigma_e = 1.0
    L_chol = np.linalg.cholesky((sigma_e ** 2) * R_irr)
    errors = rng.standard_normal((n_sims, n_irr)) @ L_chol.T

    w_norm = g_irr / np.sum(g_irr)
    gls_err_var = float(np.mean((errors @ w_norm) ** 2))
    mean_err_var = float(np.mean(np.mean(errors, axis=1) ** 2))
    theo_gls_var = (sigma_e ** 2) / neff_irr

    assert abs(gls_err_var - theo_gls_var) / theo_gls_var < 0.015
    assert gls_err_var < mean_err_var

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


def verify_proposition_8_and_frontier_numbers():
    """Verifies Proposition 8 (parts i, ii, iii) and Section VI.B frontier calibration."""
    nc, np_init = 10, 90
    rho0, phi = 0.2, 0.3
    a = 1.0 - rho0 - phi
    b = 1.0 - rho0
    alpha = 1.25

    R_100 = build_core_periphery_R(nc, np_init, rho0, phi)
    neff_mat = neff_from_matrix(R_100)
    neff_ana = analytical_core_periphery_neff(nc, np_init, rho0, phi)
    assert np.isclose(neff_mat, neff_ana, rtol=1e-12)

    for test_nc in [0, 1, 2, 5, 10]:
        for test_np in [0, 1, 5, 20]:
            if test_nc + test_np == 0:
                continue
            assert np.isclose(
                neff_from_matrix(build_core_periphery_R(test_nc, test_np, rho0, phi)),
                analytical_core_periphery_neff(test_nc, test_np, rho0, phi),
                rtol=1e-12,
            )

    for frac_nc in np.linspace(0.0, 1.0, 21):
        assert np.isclose(
            analytical_core_periphery_neff(frac_nc, 90.0, rho0, phi),
            effective_judgments(90.0 + frac_nc, rho0),
            rtol=1e-12,
        )

    f_diff_num = core_conditional_precision_f(nc, rho0, phi) - core_conditional_precision_f(nc - 1, rho0, phi)
    f_diff_proof = a / ((nc * phi + a) * ((nc - 1) * phi + a))
    assert np.isclose(f_diff_num, f_diff_proof, rtol=1e-12)
    assert f_diff_proof < 1.0 / b
    assert np.isclose(
        core_conditional_precision_f(1, rho0, phi) - core_conditional_precision_f(0, rho0, phi),
        1.0 / b,
        rtol=1e-12,
    )

    deltas_100 = marginal_info_loss_eq16(R_100)
    delta_c = float(deltas_100[0])
    delta_p = float(deltas_100[-1])
    assert delta_p > delta_c

    min_departure_gap = np.inf
    for j in range(1, min(nc, np_init) + 1):
        neff_periph_left = analytical_core_periphery_neff(nc, np_init - j, rho0, phi)
        neff_core_left = analytical_core_periphery_neff(nc - j, np_init, rho0, phi)
        gap = neff_core_left - neff_periph_left
        min_departure_gap = min(min_departure_gap, gap)
        assert gap > 0.0

    n_tot = nc + np_init
    n_pairs = n_tot * (n_tot - 1) // 2
    n_core_pairs = nc * (nc - 1) // 2
    avg_rho = (n_core_pairs * (rho0 + phi) + (n_pairs - n_core_pairs) * rho0) / n_pairs

    F_core_only = 100.0 * (100.0 / nc) ** (1.0 / alpha)
    neff_at_Fcore_network = analytical_core_periphery_neff(nc, 0, rho0, phi)
    neff_at_Fcore_homog = effective_judgments(nc, avg_rho)
    neff_at_Fcore_outside = analytical_core_periphery_neff(0, nc, rho0, phi)
    assert np.isclose(neff_at_Fcore_network, effective_judgments(nc, rho0 + phi), rtol=1e-12)

    core_ceiling = 1.0 / (rho0 + phi)
    periph_ceiling = 1.0 / rho0
    homog_ceiling = 1.0 / avg_rho
    overstatement_ratio = neff_at_Fcore_homog / neff_at_Fcore_network

    assert round(F_core_only, -1) == 630.0
    assert round(neff_at_Fcore_homog, 1) == 3.5
    assert round(neff_at_Fcore_network, 1) == 1.8
    assert np.isclose(core_ceiling, 2.0)
    assert round(homog_ceiling, 1) == 4.9
    assert round(overstatement_ratio) == 2

    return {
        "neff_initial_100": neff_ana,
        "delta_p": delta_p,
        "delta_c": delta_c,
        "min_prop8_ii_gap": float(min_departure_gap),
        "avg_rho_100": avg_rho,
        "F_core_only_millions": F_core_only,
        "neff_at_Fcore_network": neff_at_Fcore_network,
        "neff_at_Fcore_homog": neff_at_Fcore_homog,
        "neff_at_Fcore_large_outside_core": neff_at_Fcore_outside,
        "overstatement_ratio": overstatement_ratio,
        "core_ceiling": core_ceiling,
        "periph_ceiling": periph_ceiling,
        "homog_ceiling": homog_ceiling,
    }


def verify_section6_remark():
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

    r_uniform = 0.5
    eq_unif = solve_network_beauty_contest(G, r_uniform, pi_y=0.25, pi_p=1.0)
    target_omega = beauty_contest_weight(0.25, 1.0, r_uniform)
    assert np.allclose(eq_unif["omega"], target_omega, atol=1e-13)

    r_central = 0.25 + 0.50 * (degrees / np.max(degrees))
    eq_cent = solve_network_beauty_contest(G, r_central, pi_y=0.25, pi_p=1.0)
    assert np.min(eq_cent["omega"][:5]) > np.max(eq_cent["omega"][5:])

    return {
        "uniform_r_max_diff": float(np.max(np.abs(eq_unif["omega"] - target_omega))),
        "uniform_omega": target_omega,
        "centrality_r_core_mean_omega": float(np.mean(eq_cent["omega"][:5])),
        "centrality_r_periph_mean_omega": float(np.mean(eq_cent["omega"][5:])),
    }


def generate_figure5(show_overlays: bool = True):
    """Figure 5 (p. 25): Kingmakers in a Network (with empirical pre-product deal overlays)."""
    alpha = 1.25
    F_max = 100.0 * (100.0 ** (1.0 / alpha))
    F_vals = np.geomspace(100.0, F_max, 600)
    n_total_F = kingmakers_n(F_vals, alpha=alpha, n_ref=100.0)

    rho0, phi = 0.2, 0.3
    N_core_initial = 10.0
    N_periph_initial = 90.0
    avg_rho = (45.0 * (rho0 + phi) + (4950.0 - 45.0) * rho0) / 4950.0

    neff_large_core = np.empty_like(F_vals)
    neff_large_periph = np.empty_like(F_vals)
    neff_no_network = effective_judgments(n_total_F, avg_rho)

    for idx, n_tot in enumerate(n_total_F):
        nc_1 = min(N_core_initial, n_tot)
        np_1 = max(0.0, n_tot - N_core_initial)
        neff_large_core[idx] = analytical_core_periphery_neff(nc_1, np_1, rho0, phi)

        np_2 = min(N_periph_initial, n_tot)
        nc_2 = max(0.0, n_tot - N_periph_initial)
        neff_large_periph[idx] = analytical_core_periphery_neff(nc_2, np_2, rho0, phi)

    configure_style()
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    style_axes(ax)

    ax.plot(
        F_vals, neff_large_periph, linestyle=LS_DOTTED, color=COL_GREEN, linewidth=2.2,
        label="Large allocators outside the core", zorder=3,
    )
    ax.plot(
        F_vals, neff_no_network, linestyle=LS_DASHDOT, color=COL_GRAY, linewidth=1.85,
        label=r"No network: same average $\rho$", zorder=3,
    )
    ax.plot(
        F_vals, neff_large_core, linestyle=LS_SOLID, color=COL_BLUE, linewidth=2.1,
        label="Large allocators in the core", zorder=4,
    )

    if show_overlays:
        deals_df, _ = load_and_audit_frontier_deals()
        deal_F = deals_df["amount_usd_millions"].to_numpy(dtype=float)
        deal_F = deal_F[(deal_F >= 100.0) & (deal_F <= F_max)]
        deal_neff = []
        for f_d in deal_F:
            nt = kingmakers_n(f_d, alpha=alpha, n_ref=100.0)
            deal_neff.append(analytical_core_periphery_neff(min(N_core_initial, nt), max(0.0, nt - N_core_initial), rho0, phi))
        ax.scatter(
            deal_F, deal_neff, marker="D", s=22, facecolor="white", edgecolor=COL_BLUE,
            linewidth=1.1, zorder=5, label="Observed neolab rounds (2023–25)",
        )
        for amt, lbl, dy in [
            (230.0, "World Labs", 0.30),
            (500.0, "Poolside ($500m)", 0.32),
            (1000.0, "SSI ($1bn)", -0.36),
            (2000.0, "SSI / TML ($2bn)", 0.28),
        ]:
            nt = kingmakers_n(amt, alpha=alpha, n_ref=100.0)
            yv = analytical_core_periphery_neff(min(N_core_initial, nt), max(0.0, nt - N_core_initial), rho0, phi)
            ax.annotate(
                lbl, xy=(amt, yv), xytext=(amt, yv + dy),
                fontsize=7.8, color=COL_DARK, ha="center", va="center",
                arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.65},
                zorder=6,
            )

    core_ceil = 1.0 / (rho0 + phi)
    ax.axhline(core_ceil, color=COL_BLUE, linestyle=LS_DOTTED, linewidth=1.05, alpha=0.85, zorder=2)
    ax.text(104.0, core_ceil + 0.12, r"core ceiling $1/(\rho_0 + \phi)$", fontsize=9.0, color="#444444")

    F_core_only = 100.0 * (100.0 / N_core_initial) ** (1.0 / alpha)
    ax.axvline(F_core_only, color="#555555", linestyle="--", linewidth=0.9, zorder=2)
    ax.text(
        F_core_only * 1.04, 4.78,
        "beyond this cost only\nthe core can fund",
        fontsize=9.0, color="#444444", va="center",
    )

    ax.set_xscale("log")
    ax.set_xlim(100.0, F_max)
    ax.set_ylim(0.0, 5.35)

    xticks = [100, 300, 1000, 3000]
    ax.xaxis.set_major_locator(FixedLocator(xticks))
    ax.xaxis.set_major_formatter(FixedFormatter(["100", "300", "1,000", "3,000"]))
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.minorticks_off()

    ax.set_xlabel(r"Cost of the first informative experiment, $F$ (\$ millions, log scale)")
    ax.set_ylabel(r"Effective independent judgments, $n_{\mathrm{eff}}$")
    ax.legend(loc="lower left", frameon=False, handlelength=2.4, fontsize=8.6)

    fig.tight_layout()
    save_figure(fig, "figure5_kingmakers_in_network")


def main():
    print("=" * 78)
    print("1. PROPOSITION 7: GENERAL NETWORK GLS WEIGHTS & REMOVAL FORMULA (EQ. 15-16)")
    print("=" * 78)
    p7 = verify_proposition_7()
    print(f"Irregular 12-node network n_eff(R)          = {p7['neff_irregular']:.6f}")
    print(f"Max |Eq.(16) Delta_i - exact removal|       = {p7['max_eq16_discrepancy']:.2e}")

    print("\n" + "=" * 78)
    print("2. PROPOSITION 8: CORE-PERIPHERY PEELING & SECTION VI.B FRONTIER NUMBERS")
    print("=" * 78)
    p8 = verify_proposition_8_and_frontier_numbers()
    print(f"At F ≈ $631m: Network n_eff = {p8['neff_at_Fcore_network']:.2f} vs Homog = {p8['neff_at_Fcore_homog']:.2f}")

    print("\n" + "=" * 78)
    print("3. SECTION VI REMARK (P. 23): NETWORK COORDINATION INVARIANCE")
    print("=" * 78)
    rem = verify_section6_remark()
    print(f"Uniform r=0.5 max |omega_i - omega(r)|      = {rem['uniform_r_max_diff']:.2e}")

    generate_figure5(show_overlays=True)
    save_results_manifest({
        "prop7_network": p7,
        "prop8_peeling": p8,
        "section6_remark": rem,
    })
    print(f"\nFigure 5 (PNG + PDF) and Section VI JSON manifest saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
