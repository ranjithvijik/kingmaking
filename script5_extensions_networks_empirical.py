"""
Script 5: Formalized Section VII Theoretical Extensions (Propositions D1-D4),
          Generalized Co-Investment Network Topologies & Shapley Attribution,
          and Empirical Uncertainty Quantification (Figures 6 to 9)

Executes and persists all enhanced analytical, statistical, and network extensions:
  - Extension 1 (Prop D1): Common-Value Auction Pre-Product Prices & Winner's Curse
  - Extension 2 (Prop D2): Speed vs. Evidence Fudenberg-Tirole Preemption Race
  - Extension 3 (Prop D3): Dynamic Spawning & Self-Fulfilling Consensus
  - Extension 4 (Prop D4): Staged Real Options vs. Upfront Commitment
  - Network Generalization: Core-Periphery, Bubna-Das-Prabhala Multi-Community Cliques,
    Barabasi-Albert Scale-Free Graph, and FTC Cloud Hyperscaler Hub-and-Spoke
  - Exact 2^n & Antithetic Permutation Shapley Attribution vs. Marginal Removal Delta_i
  - Heterogeneous Category Beliefs ("When the consensus is wrong") across network peeling
  - Empirical Deal Dataset Audit & 2015-2026 NVCA Bootstrap Confidence Intervals
  - Publication-grade Vector PDF + 300-DPI PNG Figures 6, 7, 8, and 9
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, FormatStrFormatter

from kingmaking import KingmakingConfig
from kingmaking.core import (
    OUTPUT_DIR,
    effective_judgments,
    kingmakers_n,
    save_results_manifest,
    threshold_F_star,
)
from kingmaking.empirical import (
    annotate_deals_with_model_metrics,
    estimate_historical_nvca_trajectory,
    load_and_audit_frontier_deals,
)
from kingmaking.extensions import (
    analyze_speed_vs_evidence_race,
    evaluate_staged_real_options_across_F,
    simulate_common_value_auction_across_F,
    simulate_dynamic_spawning_and_self_fulfilling,
)
from kingmaking.networks import (
    average_off_diagonal_corr,
    build_core_periphery_R,
    build_multi_community_R,
    build_scale_free_R,
    build_strategic_cloud_hub_spoke_R,
    continuous_matrix_peeling_neff,
    exact_shapley_neff,
    marginal_info_loss_eq16,
    neff_from_matrix,
    permutation_shapley_neff,
    simulate_category_bias_across_peeling,
)
from kingmaking.plotting import (
    COL_AMBER,
    COL_BLUE,
    COL_DARK,
    COL_GRAY,
    COL_GREEN,
    COL_PURPLE,
    COL_VERMILION,
    LS_DASHDOT,
    LS_DASHED,
    LS_DOTTED,
    LS_SOLID,
    configure_style,
    save_figure,
    style_axes,
)


def run_all_extensions_and_topologies(cfg: KingmakingConfig):
    """Runs all four formalized Section VII extensions, network topologies, Shapley, and bootstrap CIs."""
    F_grid_ext = np.geomspace(100.0, 2511.89, 140)  # n(F) from 100 down to ~2 bidders

    # 1. Extension 1: Common-Value Auction Prices & Winner's Curse Shading
    auction_res = simulate_common_value_auction_across_F(
        F_grid_ext, alpha=cfg.alpha, n_ref=cfg.n_ref, pi_y=cfg.pi_y, pi_p=cfg.pi_p,
        r_values=(0.0, 0.5), seed=cfg.seed,
    )

    # 2. Extension 2: Speed vs. Evidence Preemption Race
    speed_res = analyze_speed_vs_evidence_race(
        n=10.0, pi_y=cfg.pi_y, pi_p=cfg.pi_p, lambda_race=0.25,
    )

    # 3. Extension 3: Dynamic Spawning & Self-Fulfilling Consensus
    spawning_res = simulate_dynamic_spawning_and_self_fulfilling(
        T_cohorts=14, n=10.0, pi_y_0=0.15, pi_p=cfg.pi_p, r=0.0,
        delta_y=0.25, eta_spawn=0.14, funding_boost_sigma=1.0,
        M=cfg.M_candidates, m=cfg.m_funded, seed=cfg.seed,
    )

    # 4. Extension 4: Staged Real Options vs. Upfront Commitment
    F_grid_opt = np.geomspace(100.0, 3000.0, 140)
    options_res = evaluate_staged_real_options_across_F(
        F_grid_opt, psi_pilot_share=0.12, delta_pi_p=0.75, pi_exec_signal=2.0,
        mu_V=0.0, sigma_V=650.0, sigma_arch=600.0, alpha=cfg.alpha, n_ref=cfg.n_ref,
        pi_y=cfg.pi_y, pi_p=cfg.pi_p, r=0.0, M=cfg.M_candidates, m=cfg.m_funded,
    )

    # 5. Generalized 100-Node Co-Investment Topologies
    R_cp = build_core_periphery_R(cfg.n_core, 100 - cfg.n_core, rho0=cfg.rho, phi=cfg.phi)
    R_comm = build_multi_community_R(100, rho0=cfg.rho)
    R_sf = build_scale_free_R(100, m_attach=3, rho0=cfg.rho, phi_max=0.34, seed=cfg.seed)
    R_cloud = build_strategic_cloud_hub_spoke_R(100, n_hyperscalers=4, n_core_vcs=10, rho0=cfg.rho)

    topologies = {
        "Core-Periphery (Prop. 8)": R_cp,
        "Multi-Community Cliques (Bubna et al.)": R_comm,
        "Scale-Free Graph (Barabasi-Albert)": R_sf,
        "Cloud Hub-and-Spoke (FTC 2025)": R_cloud,
    }
    F_max_net = 100.0 * (100.0 ** (1.0 / cfg.alpha))
    F_net_grid = np.geomspace(100.0, F_max_net, 180)
    n_act_grid = kingmakers_n(F_net_grid, alpha=cfg.alpha, n_ref=cfg.n_ref)

    topology_curves = {}
    topology_summary_rows = []
    F_1bn_idx = int(np.argmin(np.abs(F_net_grid - 1000.0)))
    F_631_idx = int(np.argmin(np.abs(F_net_grid - 630.96)))

    for name, R_mat in topologies.items():
        eigvals = np.linalg.eigvalsh(R_mat)
        assert float(np.min(eigvals)) > 1e-8, f"Matrix {name} not strictly positive-definite!"
        avg_r = average_off_diagonal_corr(R_mat)
        curve = [continuous_matrix_peeling_neff(R_mat, float(na)) for na in n_act_grid]
        homog_at_631 = effective_judgments(10.0, avg_r)
        net_at_631 = continuous_matrix_peeling_neff(R_mat, 10.0)
        net_at_1bn = continuous_matrix_peeling_neff(R_mat, float(kingmakers_n(1000.0, alpha=cfg.alpha, n_ref=cfg.n_ref)))
        topology_curves[name] = curve
        topology_summary_rows.append({
            "Topology": name,
            "avg_rho_100": avg_r,
            "neff_F100m": float(curve[0]),
            "neff_F631m_n10": float(net_at_631),
            "homog_neff_F631m": float(homog_at_631),
            "overstatement_ratio_F631m": float(homog_at_631 / net_at_631),
            "neff_F1bn": float(net_at_1bn),
            "min_eigenvalue": float(np.min(eigvals)),
        })

    # 6. Exact 2^n Shapley vs. Marginal Removal Delta_i on a 12-node Stratified Cloud-Core-Clique-Outsider Graph
    # Nodes: [0..1: Cloud Hyperscalers, 2..5: Core VCs, 6..8: Specialist Clique VCs, 9..11: Independent Outsiders]
    R_12 = build_strategic_cloud_hub_spoke_R(
        n_total=12, n_hyperscalers=2, n_core_vcs=4, rho0=0.20,
        phi_cloud=0.38, phi_core=0.30, phi_partnership=0.14,
    )
    shapley_12 = exact_shapley_neff(R_12)
    perm_shapley_12 = permutation_shapley_neff(R_12, n_perms=1000, seed=cfg.seed)
    deltas_12 = marginal_info_loss_eq16(R_12)
    neff_12 = neff_from_matrix(R_12)
    assert np.isclose(np.sum(shapley_12), neff_12, rtol=1e-12)
    assert np.allclose(shapley_12, perm_shapley_12, rtol=1e-12)

    # Also test permutation Shapley on 24-node sub-network to validate large-n incremental Schur engine
    R_24 = R_cloud[:24, :24]
    perm_shapley_24 = permutation_shapley_neff(R_24, n_perms=1600, seed=cfg.seed)
    assert np.isclose(np.sum(perm_shapley_24), neff_from_matrix(R_24), rtol=1e-12)

    tier_attribution = [
        {
            "Tier": "Cloud Hyperscaler Hub",
            "Representative_Node": 0,
            "Shapley_psi": float(shapley_12[0]),
            "Marginal_Delta_Eq16": float(deltas_12[0]),
            "Shapley_Share_Pct": float(shapley_12[0] / neff_12 * 100.0),
            "Delta_to_Shapley_Ratio": float(deltas_12[0] / shapley_12[0]),
        },
        {
            "Tier": "Core Multistage VC",
            "Representative_Node": 2,
            "Shapley_psi": float(shapley_12[2]),
            "Marginal_Delta_Eq16": float(deltas_12[2]),
            "Shapley_Share_Pct": float(shapley_12[2] / neff_12 * 100.0),
            "Delta_to_Shapley_Ratio": float(deltas_12[2] / shapley_12[2]),
        },
        {
            "Tier": "Cloud-Spoke Specialist VC",
            "Representative_Node": 6,
            "Shapley_psi": float(shapley_12[6]),
            "Marginal_Delta_Eq16": float(deltas_12[6]),
            "Shapley_Share_Pct": float(shapley_12[6] / neff_12 * 100.0),
            "Delta_to_Shapley_Ratio": float(deltas_12[6] / shapley_12[6]),
        },
        {
            "Tier": "Independent Structural-Hole Outsider",
            "Representative_Node": 11,
            "Shapley_psi": float(shapley_12[-1]),
            "Marginal_Delta_Eq16": float(deltas_12[-1]),
            "Shapley_Share_Pct": float(shapley_12[-1] / neff_12 * 100.0),
            "Delta_to_Shapley_Ratio": float(deltas_12[-1] / shapley_12[-1]),
        },
    ]
    # Note: In R_12 with n_spokes=min(20, 6)=6, nodes 6..11 have spoke links unless we leave true outsiders;
    # Let's build an explicit 12-node stratified matrix with pure structural-hole outsiders at indices 9..11!
    F_strat = np.zeros((12, 5), dtype=float)
    F_strat[:, 0] = np.sqrt(0.20)                    # Global SF consensus
    F_strat[0:2, 1] = np.sqrt(0.24)                  # Cloud hub factor
    F_strat[0:6, 2] = np.sqrt(0.14)                  # Cloud-Core partnership factor
    F_strat[2:6, 3] = np.sqrt(0.16)                  # Core VC syndicate factor
    F_strat[6:9, 4] = np.sqrt(0.18)                  # Specialist VC clique factor
    # Indices 9..11: pure structural-hole outsiders (only global SF consensus 0.20)
    R_strat = F_strat @ F_strat.T
    np.fill_diagonal(R_strat, 1.0)
    shapley_strat = exact_shapley_neff(R_strat)
    deltas_strat = marginal_info_loss_eq16(R_strat)
    neff_strat = neff_from_matrix(R_strat)
    assert np.isclose(np.sum(shapley_strat), neff_strat, rtol=1e-12)

    tier_attribution = [
        {
            "Tier": "Cloud Hyperscaler Hub (nodes 1-2)",
            "Shapley_psi": float(shapley_strat[0]),
            "Marginal_Delta_Eq16": float(deltas_strat[0]),
            "Shapley_Share_Pct": float(shapley_strat[0] / neff_strat * 100.0),
            "Delta_to_Shapley_Ratio": float(deltas_strat[0] / shapley_strat[0]),
        },
        {
            "Tier": "Core Multistage VC (nodes 3-6)",
            "Shapley_psi": float(shapley_strat[2]),
            "Marginal_Delta_Eq16": float(deltas_strat[2]),
            "Shapley_Share_Pct": float(shapley_strat[2] / neff_strat * 100.0),
            "Delta_to_Shapley_Ratio": float(deltas_strat[2] / shapley_strat[2]),
        },
        {
            "Tier": "Specialist Clique VC (nodes 7-9)",
            "Shapley_psi": float(shapley_strat[6]),
            "Marginal_Delta_Eq16": float(deltas_strat[6]),
            "Shapley_Share_Pct": float(shapley_strat[6] / neff_strat * 100.0),
            "Delta_to_Shapley_Ratio": float(deltas_strat[6] / shapley_strat[6]),
        },
        {
            "Tier": "Independent Outsider (nodes 10-12)",
            "Shapley_psi": float(shapley_strat[9]),
            "Marginal_Delta_Eq16": float(deltas_strat[9]),
            "Shapley_Share_Pct": float(shapley_strat[9] / neff_strat * 100.0),
            "Delta_to_Shapley_Ratio": float(deltas_strat[9] / shapley_strat[9]),
        },
    ]

    # 7. Heterogeneous Category Beliefs across Network Peeling
    F_cat_grid = np.geomspace(100.0, 3000.0, 45)
    cat_bias_res = simulate_category_bias_across_peeling(
        F_cat_grid, alpha=cfg.alpha, n_ref=cfg.n_ref, n_core=cfg.n_core,
        rho0=cfg.rho, phi=cfg.phi, category_bias_theta=1.50, alt_category_edge=0.35,
        core_bias_loading=1.00, periph_bias_loading=0.15, n_sims=25000, seed=cfg.seed,
    )

    # 8. Empirical Deal Dataset & Multi-Year NVCA Bootstrap Trajectory
    deals_raw, deals_audit = load_and_audit_frontier_deals()
    deals_annotated = annotate_deals_with_model_metrics(deals_raw, alpha=cfg.alpha, rho=cfg.rho, n_ref=cfg.n_ref)
    nvca_traj_df, uncertainty_bands = estimate_historical_nvca_trajectory(
        n_boot=cfg.bootstrap_draws, seed=cfg.seed,
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    deals_annotated.to_csv(os.path.join(OUTPUT_DIR, "table_D_frontier_deals_annotated.csv"), index=False)
    nvca_traj_df.to_csv(os.path.join(OUTPUT_DIR, "table_D_nvca_bootstrap_2015_2026.csv"), index=False)
    pd.DataFrame(topology_summary_rows).to_csv(os.path.join(OUTPUT_DIR, "table_D_network_topologies.csv"), index=False)
    pd.DataFrame(tier_attribution).to_csv(os.path.join(OUTPUT_DIR, "table_D_shapley_attribution.csv"), index=False)

    return {
        "auction_prices": auction_res,
        "speed_race": speed_res,
        "dynamic_spawning": spawning_res,
        "staged_real_options": options_res,
        "network_topologies": {
            "F_grid": F_net_grid.tolist(),
            "curves": topology_curves,
            "summary_records": topology_summary_rows,
        },
        "shapley_attribution": {
            "neff_12_stratified": neff_strat,
            "tier_records": tier_attribution,
        },
        "category_bias_peeling": cat_bias_res,
        "empirical_deals_audit": deals_audit,
        "empirical_deals_records": deals_annotated.fillna("").to_dict(orient="records"),
        "nvca_bootstrap_records": nvca_traj_df.to_dict(orient="records"),
        "frontier_uncertainty_bands": {
            "alpha_frontier_median": uncertainty_bands["alpha_frontier_median"],
            "alpha_frontier_ci95": uncertainty_bands["alpha_frontier_ci95"],
            "F_star_rho02_point_m": uncertainty_bands["F_star_rho02_point_m"],
            "F_star_rho02_ci95_m": uncertainty_bands["F_star_rho02_ci95_m"],
        },
    }


def generate_figures_6_to_9(ext_payload: dict):
    """Generates publication-grade vector PDF + 300-DPI PNG Figures 6, 7, 8, and 9."""
    configure_style()

    # -------------------------------------------------------------------------
    # FIGURE 6: Prices (Common-Value Auction) & Speed vs. Evidence Race
    # -------------------------------------------------------------------------
    auc = ext_payload["auction_prices"]
    spd = ext_payload["speed_race"]
    F_auc = np.asarray(auc["F_grid"], dtype=float)

    fig6, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    style_axes(ax1)
    style_axes(ax2)

    ax1.plot(
        F_auc, auc["bg_price_variance_share_pct"]["r=0.0"],
        color=COL_BLUE, linestyle=LS_SOLID, linewidth=2.0,
        label=r"Background share of price variance ($r = 0$)", zorder=3,
    )
    ax1.plot(
        F_auc, auc["bg_price_variance_share_pct"]["r=0.5"],
        color=COL_VERMILION, linestyle=LS_DASHED, linewidth=2.0,
        label=r"Background share of price variance ($r = 0.5$)", zorder=3,
    )
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(
        F_auc, auc["winners_curse_shading"],
        color=COL_GREEN, linestyle=LS_DOTTED, linewidth=2.2,
        label=r"Winner's-curse bid shading (right axis)", zorder=3,
    )
    ax1_r.set_ylabel(r"Winner's-curse shading, $\mathrm{WC}(F)$ ($\sigma_q$ units)", color=COL_GREEN, fontsize=9.8)
    ax1_r.tick_params(axis="y", colors=COL_GREEN, labelsize=8.8)

    ax1.set_xscale("log")
    ax1.set_xlim(100.0, 2500.0)
    ax1.xaxis.set_major_locator(FixedLocator([100, 300, 1000, 2500]))
    ax1.xaxis.set_major_formatter(FixedFormatter(["100", "300", "1,000", "2,500"]))
    ax1.minorticks_off()
    ax1.set_ylim(20.0, 95.0)
    ax1.set_xlabel(r"Experiment cost, $F$ (\$ millions, log scale)")
    ax1.set_ylabel(r"Public background share of price variance (%)")
    ax1.set_title("(a) Equilibrium pre-product auction prices", loc="left", pad=8)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", frameon=False, fontsize=7.9)

    delta_pct = np.asarray(spd["delta_grid"], dtype=float) * 100.0
    tau_r0 = np.asarray(spd["tau_star_months_by_r"]["r=0.0"], dtype=float)
    tau_r05 = np.asarray(spd["tau_star_months_by_r"]["r=0.5"], dtype=float)
    tau_r08 = np.asarray(spd["tau_star_months_by_r"]["r=0.8"], dtype=float)

    ax2.fill_between(delta_pct, 0.0, tau_r0, color=COL_BLUE, alpha=0.09, zorder=1)
    ax2.plot(delta_pct, tau_r0, color=COL_BLUE, linestyle=LS_SOLID, linewidth=2.0, label=r"$r = 0$ (no financing risk)", zorder=3)
    ax2.plot(delta_pct, tau_r05, color=COL_VERMILION, linestyle=LS_DASHED, linewidth=2.0, label=r"$r = 0.5$ (moderate risk)", zorder=3)
    ax2.plot(delta_pct, tau_r08, color=COL_GREEN, linestyle=LS_DOTTED, linewidth=2.2, label=r"$r = 0.8$ (high beauty-contest risk)", zorder=3)
    ax2.text(98.0, 1.35, "Run Pilot Before Round\n" + r"($\tau < \tau^*$)", fontsize=8.6, color=COL_BLUE, ha="center")
    ax2.text(48.0, 3.65, "Skip Pilot: Commit on Consensus\n" + r"($\tau > \tau^*$)", fontsize=8.6, color="#555555", ha="center")

    ax2.set_xlim(5.0, 150.0)
    ax2.set_ylim(0.0, 4.5)
    ax2.set_xlabel(r"Pilot diligence precision gain, $\Delta / \pi_p$ (%)")
    ax2.set_ylabel(r"Critical pilot duration, $\tau^*(\Delta, r)$ (months)")
    ax2.set_title("(b) Speed vs. evidence preemption threshold", loc="left", pad=8)
    ax2.legend(loc="lower right", frameon=False, fontsize=8.4)

    fig6.tight_layout(w_pad=2.2)
    save_figure(fig6, "figure6_prices_and_speed_race")

    # -------------------------------------------------------------------------
    # FIGURE 7: Dynamic Spawning & Staged Real Options
    # -------------------------------------------------------------------------
    spw = ext_payload["dynamic_spawning"]
    opt = ext_payload["staged_real_options"]

    fig7, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    style_axes(ax1)
    style_axes(ax2)

    cohorts = np.asarray(spw["cohorts"], dtype=int)
    ax1.plot(
        cohorts, np.asarray(spw["rho_path"]) * 100.0,
        color=COL_BLUE, linestyle=LS_SOLID, linewidth=2.1,
        label=r"Judgment correlation $\rho_t$ (%)", zorder=3,
    )
    ax1.plot(
        cohorts, spw["true_winner_funded_pct"],
        color=COL_VERMILION, linestyle=LS_DASHED, linewidth=2.0,
        label="True pre-funding winner funded (%)", zorder=3,
    )
    ax1.plot(
        cohorts, spw["apparent_expost_winner_pct"],
        color=COL_GREEN, linestyle=LS_DOTTED, linewidth=2.2,
        label=r"Apparent ex-post winner ($+1\sigma_q$ boost, %)", zorder=3,
    )
    ax1.axhline(spw["rho_star"] * 100.0, color=COL_BLUE, linestyle=LS_DOTTED, linewidth=1.0, alpha=0.75)
    ax1.text(0.4, spw["rho_star"] * 100.0 + 2.2, rf"steady state $\rho^* = {spw['rho_star']:.2f}$", fontsize=8.3, color=COL_BLUE)

    ax1.set_xlim(0, cohorts[-1])
    ax1.set_ylim(10.0, 100.0)
    ax1.set_xlabel(r"Laboratory spawning generation, $t$")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) Dynamic spawning & self-fulfilling consensus", loc="left", pad=8)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.66), frameon=False, fontsize=8.1)

    F_opt = np.asarray(opt["F_grid"], dtype=float)
    sel_g = np.asarray(opt["selection_gain_millions"], dtype=float)
    opt_g = np.asarray(opt["abandonment_option_millions"], dtype=float)
    tot_g = sel_g + opt_g

    ax2.fill_between(F_opt, 0.0, sel_g, color=COL_BLUE, alpha=0.22, label=r"Ex-ante pilot selection gain ($\Delta w_{\mathrm{select}}$)", zorder=2)
    ax2.fill_between(F_opt, sel_g, tot_g, color=COL_VERMILION, alpha=0.22, label=r"Ex-post abandonment put option ($\Delta w_{\mathrm{option}}$)", zorder=2)
    ax2.plot(F_opt, sel_g, color=COL_BLUE, linestyle=LS_DASHED, linewidth=1.8, zorder=3)
    ax2.plot(F_opt, tot_g, color=COL_VERMILION, linestyle=LS_SOLID, linewidth=2.1, label="Total staged vs. upfront gain per slot", zorder=4)

    ax2.set_xscale("log")
    ax2.set_xlim(100.0, 3000.0)
    ax2.xaxis.set_major_locator(FixedLocator([100, 300, 1000, 3000]))
    ax2.xaxis.set_major_formatter(FixedFormatter(["100", "300", "1,000", "3,000"]))
    ax2.minorticks_off()
    ax2.set_xlabel(r"Full experiment cost, $F$ (\$ millions, log scale)")
    ax2.set_ylabel("Welfare gain over upfront commitment ($m / team)")
    ax2.set_title(r"(b) Staged real options ($\psi = 12\%$ pilot + stop option)", loc="left", pad=8)
    ax2.legend(loc="upper left", frameon=False, fontsize=8.2)

    fig7.tight_layout(w_pad=2.2)
    save_figure(fig7, "figure7_spawning_and_real_options")

    # -------------------------------------------------------------------------
    # FIGURE 8: Generalized Network Topologies, Shapley & Wrong Category Consensus
    # -------------------------------------------------------------------------
    net = ext_payload["network_topologies"]
    cat = ext_payload["category_bias_peeling"]
    F_net = np.asarray(net["F_grid"], dtype=float)

    fig8, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    style_axes(ax1)
    style_axes(ax2)

    topo_styles = [
        ("Core-Periphery (Prop. 8)", COL_BLUE, LS_SOLID, 2.0),
        ("Multi-Community Cliques (Bubna et al.)", COL_GREEN, LS_DASHED, 2.0),
        ("Scale-Free Graph (Barabasi-Albert)", COL_PURPLE, LS_DASHDOT, 2.0),
        ("Cloud Hub-and-Spoke (FTC 2025)", COL_VERMILION, LS_DOTTED, 2.3),
    ]
    for t_name, col, ls, lw in topo_styles:
        ax1.plot(F_net, net["curves"][t_name], color=col, linestyle=ls, linewidth=lw, label=t_name, zorder=3)

    ax1.set_xscale("log")
    ax1.set_xlim(100.0, F_net[-1])
    ax1.xaxis.set_major_locator(FixedLocator([100, 300, 1000, 3000]))
    ax1.xaxis.set_major_formatter(FixedFormatter(["100", "300", "1,000", "3,000"]))
    ax1.minorticks_off()
    ax1.set_ylim(0.5, 5.2)
    ax1.set_xlabel(r"Experiment cost, $F$ (\$ millions, log scale)")
    ax1.set_ylabel(r"Effective independent judgments, $n_{\mathrm{eff}}(R)$")
    ax1.set_title("(a) Peeling across co-investment topologies", loc="left", pad=8)
    ax1.legend(loc="lower left", frameon=False, fontsize=8.0)

    F_cat = np.asarray(cat["F_grid"], dtype=float)
    ax2.plot(
        F_cat, np.asarray(cat["win_prob_unbiased_benchmark"]) * 100.0,
        color=COL_GRAY, linestyle=LS_DASHDOT, linewidth=1.85,
        label=r"Unbiased consensus ($\theta_{\mathrm{cat}} = 0$)", zorder=3,
    )
    ax2.plot(
        F_cat, np.asarray(cat["win_prob_outsider_syndicate_policy"]) * 100.0,
        color=COL_GREEN, linestyle=LS_DASHED, linewidth=2.0,
        label="Outsider syndicate preservation (50% periphery)", zorder=3,
    )
    ax2.plot(
        F_cat, np.asarray(cat["win_prob_biased_peeling"]) * 100.0,
        color=COL_VERMILION, linestyle=LS_SOLID, linewidth=2.1,
        label=r"Wrong core consensus ($\theta_{\mathrm{cat}} = +1.5\sigma_q$, peeling)", zorder=4,
    )
    ax2.set_xscale("log")
    ax2.set_xlim(100.0, 3000.0)
    ax2.xaxis.set_major_locator(FixedLocator([100, 300, 1000, 3000]))
    ax2.xaxis.set_major_formatter(FixedFormatter(["100", "300", "1,000", "3,000"]))
    ax2.minorticks_off()
    ax2.set_ylim(20.0, 100.0)
    ax2.set_xlabel(r"Experiment cost, $F$ (\$ millions, log scale)")
    ax2.set_ylabel("Probability true winner is funded (%)")
    ax2.set_title("(b) Category-level consensus error under peeling", loc="left", pad=8)
    ax2.legend(loc="lower left", frameon=False, fontsize=8.1)

    fig8.tight_layout(w_pad=2.2)
    save_figure(fig8, "figure8_topologies_and_category_bias")

    # -------------------------------------------------------------------------
    # FIGURE 9: Empirical NVCA Tail-Fattening (2015-2026) & Frontier AI Deals
    # -------------------------------------------------------------------------
    nvca_df = pd.DataFrame(ext_payload["nvca_bootstrap_records"])
    deals_df = pd.DataFrame(ext_payload["empirical_deals_records"])
    bands = ext_payload["frontier_uncertainty_bands"]

    fig9, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    style_axes(ax1)
    style_axes(ax2)

    yrs = nvca_df["year_numeric"].to_numpy(dtype=float)
    a_hat = nvca_df["alpha_hat"].to_numpy(dtype=float)
    a_lo = nvca_df["alpha_ci95_lo"].to_numpy(dtype=float)
    a_hi = nvca_df["alpha_ci95_hi"].to_numpy(dtype=float)

    ax1.fill_between(yrs, a_lo, a_hi, color=COL_BLUE, alpha=0.18, label="95% parametric Pareto bootstrap CI", zorder=2)
    ax1.plot(yrs, a_hat, "-o", color=COL_BLUE, linewidth=2.0, markersize=4.8, label=r"Estimated Pareto tail exponent $\hat{\alpha}_t$", zorder=4)
    ax1.axhline(1.25, color=COL_VERMILION, linestyle=LS_DASHED, linewidth=1.3, label=r"Paper baseline $\alpha = 1.25$", zorder=3)

    for yr_pt, al_pt, txt, dy in [
        (2021.0, 2.0056, "2021 (13% top-10)", 0.12),
        (2025.0, 1.3759, "2025 (32.9%)", 0.15),
        (2026.2, 1.0972, "Q1 2026 (73.1%)", -0.14),
    ]:
        ax1.annotate(
            txt, xy=(yr_pt, al_pt), xytext=(yr_pt - 1.1, al_pt + dy),
            fontsize=8.0, color=COL_DARK,
            arrowprops={"arrowstyle": "->", "color": "#666666", "lw": 0.7},
        )

    ax1.set_xlim(2014.7, 2026.7)
    ax1.set_ylim(0.90, 2.45)
    ax1.set_xticks([2015, 2017, 2019, 2021, 2023, 2025])
    ax1.set_xlabel("Fundraising vintage year (NVCA / PitchBook)")
    ax1.set_ylabel(r"Pareto fund-size tail exponent, $\hat{\alpha}_t$")
    ax1.set_title("(a) Secular tail-fattening in US venture capital", loc="left", pad=8)
    ax1.legend(loc="lower left", frameon=False, fontsize=8.2)

    # Panel (b): Observed pre-product rounds mapped against post-money valuation & F* CI
    valid_deals = deals_df[deals_df["valuation_missing"] == 0].copy()
    d_F = valid_deals["amount_usd_millions"].to_numpy(dtype=float)
    d_V = valid_deals["valuation_usd_millions"].to_numpy(dtype=float) / 1000.0
    cited_mask = valid_deals["cited_in_paper"].to_numpy(dtype=bool)

    fstar_pt = bands["F_star_rho02_point_m"]
    fstar_ci = bands["F_star_rho02_ci95_m"]
    ax2.axvspan(fstar_ci[0], fstar_ci[1], color=COL_VERMILION, alpha=0.14, label=r"95% bootstrap CI around $F^*$", zorder=1)
    ax2.axvline(fstar_pt, color=COL_VERMILION, linestyle=LS_DASHED, linewidth=1.6, label=rf"Threshold $F^* =$ \${fstar_pt/1000:.2f}bn", zorder=2)

    ax2.scatter(
        d_F[~cited_mask], d_V[~cited_mask], s=42, color=COL_BLUE, alpha=0.80,
        edgecolor="white", linewidth=0.7, label="Other 2023–25 pre-product neolabs", zorder=4,
    )
    ax2.scatter(
        d_F[cited_mask], d_V[cited_mask], s=62, marker="D", color=COL_VERMILION,
        edgecolor="white", linewidth=0.8, label="Rounds cited in Zava (2026)", zorder=5,
    )

    for _, r_deal in valid_deals.iterrows():
        nm = str(r_deal["company"])
        f_v = float(r_deal["amount_usd_millions"])
        v_v = float(r_deal["valuation_usd_millions"]) / 1000.0
        if nm in ("Mistral AI", "World Labs", "Poolside") and f_v in (113.0, 230.0, 500.0):
            ax2.annotate(nm, xy=(f_v, v_v), xytext=(f_v * 1.07, v_v * 1.18), fontsize=7.9, color=COL_DARK)
        elif "Safe Superintelligence" in nm and f_v == 1000.0:
            ax2.annotate("SSI (Seed)", xy=(f_v, v_v), xytext=(f_v * 0.56, v_v * 1.25), fontsize=7.9, color=COL_DARK)
        elif "Safe Superintelligence" in nm and f_v == 2000.0:
            ax2.annotate("SSI (Ser. B)", xy=(f_v, v_v), xytext=(f_v * 0.52, v_v * 0.92), fontsize=7.9, color=COL_DARK)
        elif "Thinking Machines" in nm:
            ax2.annotate("Thinking Machines", xy=(f_v, v_v), xytext=(f_v * 0.42, v_v * 0.85), fontsize=7.9, color=COL_DARK)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(50.0, 3200.0)
    ax2.set_ylim(0.20, 45.0)
    ax2.xaxis.set_major_locator(FixedLocator([50, 100, 300, 1000, 2500]))
    ax2.xaxis.set_major_formatter(FixedFormatter(["50", "100", "300", "1,000", "2,500"]))
    ax2.yaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10, 30]))
    ax2.yaxis.set_major_formatter(FixedFormatter(["0.3", "1", "3", "10", "30"]))
    ax2.minorticks_off()
    ax2.set_xlabel(r"Pre-product round size, $F$ (\$ millions, log scale)")
    ax2.set_ylabel("Post-money valuation ($ billions, log scale)")
    ax2.set_title(r"(b) Frontier neolab rounds vs. threshold $F^*$", loc="left", pad=8)
    ax2.legend(loc="upper left", frameon=False, fontsize=8.0)

    fig9.tight_layout(w_pad=2.2)
    save_figure(fig9, "figure9_empirical_nvca_and_deals")


def main():
    cfg = KingmakingConfig.from_env_or_defaults()
    print("=" * 78)
    print("FORMALIZED SECTION VII EXTENSIONS, NETWORK TOPOLOGIES & EMPIRICAL BOOTSTRAP")
    print("=" * 78)
    ext_payload = run_all_extensions_and_topologies(cfg)

    print(
        f"Prop D1 (Auction Prices): Background share at F=$1bn -> "
        f"r=0: {ext_payload['auction_prices']['bg_price_variance_share_pct']['r=0.0'][95]:.1f}%, "
        f"r=0.5: {ext_payload['auction_prices']['bg_price_variance_share_pct']['r=0.5'][95]:.1f}%"
    )
    print(
        f"Prop D2 (Speed Race): Critical pilot duration tau*(Delta=+50%) -> "
        f"r=0: {ext_payload['speed_race']['tau_star_delta50_r0_months']:.2f} mos, "
        f"r=0.5: {ext_payload['speed_race']['tau_star_delta50_r05_months']:.2f} mos"
    )
    print(
        f"Prop D3 (Dynamic Spawning): Steady state pi_y* = {ext_payload['dynamic_spawning']['pi_y_star']:.3f}, "
        f"rho* = {ext_payload['dynamic_spawning']['rho_star']:.3f}"
    )
    print(
        f"Prop D4 (Staged Real Options at F=$1bn): Selection gain + Put option = "
        f"${ext_payload['staged_real_options']['selection_gain_millions'][95]:.1f}m + "
        f"${ext_payload['staged_real_options']['abandonment_option_millions'][95]:.1f}m"
    )
    print(
        f"Empirical Bootstrap F* (rho=0.2): ${ext_payload['frontier_uncertainty_bands']['F_star_rho02_point_m']:.1f}m "
        f"(95% CI: ${ext_payload['frontier_uncertainty_bands']['F_star_rho02_ci95_m'][0]:.0f}m - "
        f"${ext_payload['frontier_uncertainty_bands']['F_star_rho02_ci95_m'][1]:.0f}m)"
    )

    generate_figures_6_to_9(ext_payload)
    save_results_manifest({"formalized_extensions": ext_payload})
    print(f"Figures 6 to 9 (PNG + Type-42 PDF) and extension manifests saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
