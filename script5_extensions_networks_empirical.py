"""
Script 5: Formalized Section VII Theoretical Extensions (Propositions D1-D4),
          Generalized Co-Investment Network Topologies & Shapley Attribution,
          and Empirical Calibration & Uncertainty Quantification (Figures 6 to 9)

Propagates ``KingmakingConfig`` uniformly, replaces all bare ``assert`` checks with ``require(...)``,
benchmarks the incremental-Schur permutation Shapley engine directly against exact 2^n enumeration
at n=12 and n=13 (via ``force_permutation=True``), separates observed NVCA/PitchBook moments from
synthetic calibrated historical benchmarks on Figure 9(a), and labels the Figure 9(b) frontier band
honestly as the Frontier Calibration Sensitivity Band.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator

from kingmaking import KingmakingConfig, require
from kingmaking.core import (
    OUTPUT_DIR,
    effective_judgments,
    kingmakers_n,
    save_results_manifest,
    stage_execution_guard,
)
from kingmaking.empirical import (
    annotate_deals_with_model_metrics,
    dataframe_to_strict_json_records,
    estimate_historical_nvca_trajectory,
    load_and_audit_frontier_deals,
    run_independent_empirical_diagnostics,
    substantiate_economic_calibration_parameters,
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
    exact_symmetric_shapley_neff,
    marginal_info_loss_eq16,
    multi_seed_permutation_shapley_neff,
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


def run_all_extensions_and_topologies(cfg: KingmakingConfig) -> dict:
    """Runs all four formalized Section VII extensions, network topologies, Shapley, and empirical series."""
    F_min = float(cfg.F_ref)
    F_two_bidders = max(F_min * 2.0, float(cfg.F_ref * ((cfg.n_ref / 2.0) ** (1.0 / cfg.alpha))))
    F_grid_ext = np.geomspace(F_min, min(max(F_two_bidders, 2500.0), 6000.0), 140)

    # 1. Extension 1: Common-Value Auction Prices & Winner's Curse Shading
    auction_res = simulate_common_value_auction_across_F(
        F_grid_ext,
        alpha=cfg.alpha,
        n_ref=cfg.n_ref,
        F_ref=cfg.F_ref,
        pi_y=cfg.pi_y,
        pi_p=cfg.pi_p,
        r_values=(0.0, 0.5),
        active_r=cfg.r_risk,
        seed=cfg.seed,
    )

    # 2. Extension 2: Speed vs. Evidence Preemption Race
    speed_res = analyze_speed_vs_evidence_race(
        n=float(cfg.n_core),
        pi_y=cfg.pi_y,
        pi_p=cfg.pi_p,
        active_r=cfg.r_risk,
        pilot_boost=cfg.pilot_boost,
        lambda_race=cfg.lambda_race,
    )

    # 3. Extension 3: Dynamic Spawning & Self-Fulfilling Consensus
    spawning_res = simulate_dynamic_spawning_and_self_fulfilling(
        T_cohorts=14,
        n=float(cfg.n_core),
        pi_y_0=cfg.pi_y0_spawn,
        pi_p=cfg.pi_p,
        r=cfg.r_risk,
        delta_y=cfg.delta_y_decay,
        eta_spawn=cfg.eta_spawn,
        funding_boost_sigma=cfg.funding_boost_sigma,
        M=cfg.M_candidates,
        m=cfg.m_funded,
        seed=cfg.seed,
    )

    # 4. Extension 4: Staged Real Options vs. Upfront Commitment
    # Uniform pilot precision boost delta_pi_p = cfg.pilot_boost * cfg.pi_p across Section V, D2, and D4
    d4_delta_abs = cfg.pilot_boost * cfg.pi_p
    F_grid_opt = np.geomspace(F_min, 3000.0, 140)
    options_res = evaluate_staged_real_options_across_F(
        F_grid_opt,
        psi_pilot_share=cfg.psi_pilot,
        delta_pi_p=d4_delta_abs,
        pi_exec_signal=cfg.pi_exec_signal,
        mu_V=0.0,
        sigma_V=cfg.sigma_V_scale,
        sigma_arch=cfg.sigma_arch,
        alpha=cfg.alpha,
        n_ref=cfg.n_ref,
        F_ref=cfg.F_ref,
        pi_y=cfg.pi_y,
        pi_p=cfg.pi_p,
        r=cfg.r_risk,
        M=cfg.M_candidates,
        m=cfg.m_funded,
    )

    if cfg.is_paper_model_params:
        require(
            round(float(auction_res["at_F1bn"]["bg_price_variance_share_pct"]["r=0.0"]), 1) == 46.3
            and round(float(auction_res["at_F1bn"]["bg_price_variance_share_pct"]["r=0.5"]), 1) == 77.5,
            "Prop D1 paper-baseline regression check failed on S_bg($1bn) (expected 46.3% at r=0 and 77.5% at r=0.5).",
        )
        require(
            round(float(speed_res["tau_star_delta50_r0_months"]), 2) == 1.90
            and round(float(speed_res["tau_star_delta50_r05_months"]), 2) == 3.49,
            "Prop D2 paper-baseline regression check failed on tau*(+50%) (expected 1.90 mos at r=0 and 3.49 mos at r=0.5).",
        )
        require(
            round(float(spawning_res["pi_y_star"]), 3) == 1.045
            and round(float(spawning_res["rho_star"]), 3) == 0.511,
            "Prop D3 paper-baseline regression check failed on (pi_y*, rho*) (expected 1.045 and 0.511).",
        )
        require(
            round(float(options_res["at_F1bn"]["selection_gain_millions"]), 1) == 95.5
            and round(float(options_res["at_F1bn"]["abandonment_option_millions"]), 1) == 63.4,
            f"Prop D4 paper-baseline regression check failed at F=$1bn (psi=0.12, Delta/pi_p=+50%): "
            f"got selection={options_res['at_F1bn']['selection_gain_millions']:.2f}m, "
            f"put={options_res['at_F1bn']['abandonment_option_millions']:.2f}m (expected 95.5m and 63.4m).",
        )

    # Structural parameter sensitivity (+/-25% perturbations on D4 payoff-scale parameters at F=$1bn)
    opt_low_vol = evaluate_staged_real_options_across_F(
        np.array([1000.0]),
        psi_pilot_share=cfg.psi_pilot,
        delta_pi_p=d4_delta_abs,
        pi_exec_signal=cfg.pi_exec_signal,
        sigma_V=0.75 * cfg.sigma_V_scale,
        sigma_arch=0.75 * cfg.sigma_arch,
        alpha=cfg.alpha,
        n_ref=cfg.n_ref,
        F_ref=cfg.F_ref,
        pi_y=cfg.pi_y,
        pi_p=cfg.pi_p,
        r=cfg.r_risk,
        M=cfg.M_candidates,
        m=cfg.m_funded,
    )["at_F1bn"]
    opt_high_vol = evaluate_staged_real_options_across_F(
        np.array([1000.0]),
        psi_pilot_share=cfg.psi_pilot,
        delta_pi_p=d4_delta_abs,
        pi_exec_signal=cfg.pi_exec_signal,
        sigma_V=1.25 * cfg.sigma_V_scale,
        sigma_arch=1.25 * cfg.sigma_arch,
        alpha=cfg.alpha,
        n_ref=cfg.n_ref,
        F_ref=cfg.F_ref,
        pi_y=cfg.pi_y,
        pi_p=cfg.pi_p,
        r=cfg.r_risk,
        M=cfg.M_candidates,
        m=cfg.m_funded,
    )["at_F1bn"]
    structural_sensitivity = {
        "d4_F1bn_total_gain_m_at_0p75x_vol": float(opt_low_vol["total_gain_millions"]),
        "d4_F1bn_total_gain_m_at_1p00x_vol": float(options_res["at_F1bn"]["total_gain_millions"]),
        "d4_F1bn_total_gain_m_at_1p25x_vol": float(opt_high_vol["total_gain_millions"]),
    }

    # 5. Generalized Co-Investment Topologies (scales dynamically with cfg.n_ref so peeling never saturates)
    n_net_total = max(int(round(cfg.n_ref)), int(cfg.n_core) + 14, 24)
    n_core_clip = min(int(cfg.n_core), n_net_total - 10)
    R_cp = build_core_periphery_R(n_core_clip, n_net_total - n_core_clip, rho0=cfg.rho, phi=cfg.phi)
    R_comm = build_multi_community_R(n_net_total, rho0=cfg.rho, phi=cfg.phi)
    R_sf = build_scale_free_R(
        n_net_total, m_attach=3, rho0=cfg.rho, phi_max=0.34 * (cfg.phi / 0.30), seed=cfg.seed
    )
    R_cloud = build_strategic_cloud_hub_spoke_R(
        n_net_total, n_hyperscalers=4, n_core_vcs=min(10, n_net_total - 6), rho0=cfg.rho, phi=cfg.phi
    )

    topologies = {
        "Core-Periphery (Prop. 8)": R_cp,
        "Multi-Community Cliques (Bubna et al.)": R_comm,
        "Scale-Free Graph (Barabasi-Albert)": R_sf,
        "Cloud Hub-and-Spoke (FTC 2025)": R_cloud,
    }
    F_max_net = max(3000.0, float(cfg.F_ref * (max(cfg.n_ref, 2.0) ** (1.0 / cfg.alpha))))
    F_net_grid = np.geomspace(F_min, F_max_net, 180)
    n_act_grid = kingmakers_n(F_net_grid, alpha=cfg.alpha, n_ref=cfg.n_ref, F_ref=cfg.F_ref)

    F_core_m = float(cfg.F_ref * ((cfg.n_ref / float(cfg.n_core)) ** (1.0 / cfg.alpha)))
    n_at_F1bn = float(kingmakers_n(1000.0, alpha=cfg.alpha, n_ref=cfg.n_ref, F_ref=cfg.F_ref))

    topology_curves = {}
    topology_summary_rows = []

    for name, R_mat in topologies.items():
        eigvals = np.linalg.eigvalsh(R_mat)
        require(float(np.min(eigvals)) > 1e-8, f"Matrix {name} not strictly positive-definite!")
        avg_r = average_off_diagonal_corr(R_mat)
        eval_grid = np.concatenate([np.asarray(n_act_grid, dtype=float), [float(cfg.n_core), float(n_at_F1bn)]])
        peeled_vals = np.asarray(continuous_matrix_peeling_neff(R_mat, eval_grid), dtype=float)
        curve = peeled_vals[:-2].tolist()
        homog_at_ncore = float(effective_judgments(float(cfg.n_core), avg_r))
        net_at_ncore = float(peeled_vals[-2])
        net_at_1bn = float(peeled_vals[-1])
        topology_curves[name] = curve
        topology_summary_rows.append({
            "Topology": name,
            "avg_rho_100": avg_r,
            "F_core_millions": F_core_m,
            "n_core_evaluated": int(cfg.n_core),
            "neff_F100m": float(curve[0]),
            "neff_at_n_core": float(net_at_ncore),
            "homog_neff_at_n_core": float(homog_at_ncore),
            "overstatement_ratio_at_n_core": float(homog_at_ncore / net_at_ncore),
            "neff_F1bn": float(net_at_1bn),
            "min_eigenvalue": float(np.min(eigvals)),
        })

    # 6. Genuine Permutation-Engine vs. Exact 2^n Shapley Benchmarks (n=12 forced & n=13 natural)
    R_12 = build_strategic_cloud_hub_spoke_R(
        n_total=12,
        n_hyperscalers=2,
        n_core_vcs=4,
        rho0=cfg.rho,
        phi=cfg.phi,
        phi_cloud=0.38,
        phi_core=0.30,
        phi_partnership=0.14,
    )
    shapley_12_exact = exact_shapley_neff(R_12)
    neff_12 = neff_from_matrix(R_12)
    perm_schedule = (5000, 10000, 20000, 40000, 80000)
    n_p12_req = perm_schedule[0]
    for n_p12_req in perm_schedule:
        shapley_12_perm_forced, diag_12 = permutation_shapley_neff(
            R_12, n_perms=n_p12_req, seed=cfg.seed, force_permutation=True, return_diagnostics=True
        )
        max_rel_err_12 = float(np.max(np.abs(shapley_12_perm_forced - shapley_12_exact) / shapley_12_exact))
        if max_rel_err_12 < 0.05:
            break
    require(bool(np.isclose(np.sum(shapley_12_exact), neff_12, rtol=1e-12)), "Exact Shapley 12 sum != neff.")
    require(bool(np.isclose(np.sum(shapley_12_perm_forced), neff_12, rtol=1e-12)), "Forced Perm Shapley 12 sum != neff.")
    require(
        max_rel_err_12 < 0.05,
        f"Forced permutation Shapley failed adaptive convergence (<5%) at n=12 up to {n_p12_req} perms: {max_rel_err_12:.4f}",
    )

    # Also benchmark n=13 (8,192 coalitions), where permutation_shapley_neff runs its Schur loop naturally
    R_13 = build_strategic_cloud_hub_spoke_R(
        n_total=13,
        n_hyperscalers=2,
        n_core_vcs=5,
        rho0=cfg.rho,
        phi=cfg.phi,
        phi_cloud=0.38,
        phi_core=0.30,
        phi_partnership=0.14,
    )
    shapley_13_exact = exact_shapley_neff(R_13)
    n_p13_req = perm_schedule[0]
    for n_p13_req in perm_schedule:
        shapley_13_perm, diag_13 = permutation_shapley_neff(
            R_13, n_perms=n_p13_req, seed=cfg.seed + 13, return_diagnostics=True
        )
        max_rel_err_13 = float(np.max(np.abs(shapley_13_perm - shapley_13_exact) / shapley_13_exact))
        if max_rel_err_13 < 0.05:
            break
    require(
        bool(np.isclose(np.sum(shapley_13_perm), neff_from_matrix(R_13), rtol=1e-12)),
        "Permutation Shapley 13 sum != neff.",
    )
    require(
        max_rel_err_13 < 0.05,
        f"Permutation Shapley failed adaptive convergence (<5%) at n=13 up to {n_p13_req} perms: {max_rel_err_13:.4f}",
    )

    # Validate incremental-Schur permutation Shapley engine on 24-node sub-network against exact 25,344-composition symmetry solver
    R_24 = R_cloud[:24, :24]
    exact_24, exact_24_diag = exact_symmetric_shapley_neff(R_24, return_diagnostics=True)
    n24_perms_per_seed = 2000
    for n24_perms_per_seed in (2000, 4000, 8000):
        n24_unc = multi_seed_permutation_shapley_neff(
            R_24,
            n_seeds=12,
            n_perms_per_seed=n24_perms_per_seed,
            base_seed=cfg.seed + 24,
        )
        mean_24_arr = np.asarray(n24_unc["mean_shapley"], dtype=float)
        max_rel_err_24 = float(np.max(np.abs(mean_24_arr - exact_24) / exact_24) * 100.0)
        if float(n24_unc["max_rel_ci95_half_width_pct"]) < 5.0 and max_rel_err_24 < 5.0:
            break
    perm_shapley_24 = np.asarray(n24_unc["mean_shapley"], dtype=float)
    require(
        bool(np.isclose(np.sum(perm_shapley_24), neff_from_matrix(R_24), rtol=1e-12)),
        "Permutation Shapley 24 pooled sum != neff.",
    )
    require(
        float(n24_unc["max_rel_ci95_half_width_pct"]) < 5.0 and max_rel_err_24 < 5.0,
        f"24-node multi-seed Shapley failed <5% precision/accuracy: CI hw={n24_unc['max_rel_ci95_half_width_pct']:.3f}%, "
        f"exact rel err={max_rel_err_24:.3f}%",
    )
    ci_lo_24 = np.asarray(n24_unc["ci95_lo"], dtype=float)
    ci_hi_24 = np.asarray(n24_unc["ci95_hi"], dtype=float)
    simul_lo_24 = np.asarray(n24_unc["simultaneous_ci95_lo"], dtype=float)
    simul_hi_24 = np.asarray(n24_unc["simultaneous_ci95_hi"], dtype=float)
    inside_ci_24 = int(np.sum((exact_24 >= ci_lo_24 - 1e-15) & (exact_24 <= ci_hi_24 + 1e-15)))
    inside_simul_ci_24 = int(np.sum((exact_24 >= simul_lo_24 - 1e-15) & (exact_24 <= simul_hi_24 + 1e-15)))

    # Structural correlation parameter sensitivity band on exact 24-node Shapley across (rho0, phi)
    R_24_lo = build_strategic_cloud_hub_spoke_R(
        24, n_hyperscalers=4, n_core_vcs=min(10, n_net_total - 6), rho0=max(0.05, 0.5 * cfg.rho), phi=0.5 * cfg.phi
    )
    R_24_hi = build_strategic_cloud_hub_spoke_R(
        24, n_hyperscalers=4, n_core_vcs=min(10, n_net_total - 6), rho0=min(0.85, 1.5 * cfg.rho), phi=min(0.85, 1.5 * cfg.phi)
    )
    exact_24_lo = exact_symmetric_shapley_neff(R_24_lo)
    exact_24_hi = exact_symmetric_shapley_neff(R_24_hi)

    n24_tier_cis = {
        "cloud_hub_node1": {
            "exact": float(exact_24[0]),
            "mean": float(n24_unc["mean_shapley"][0]),
            "se": float(n24_unc["across_seed_se"][0]),
            "ci95": [float(n24_unc["ci95_lo"][0]), float(n24_unc["ci95_hi"][0])],
            "simultaneous_ci95": [float(simul_lo_24[0]), float(simul_hi_24[0])],
            "structural_param_band_0p5x_to_1p5x": sorted([float(exact_24_lo[0]), float(exact_24_hi[0])]),
        },
        "core_vc_node5": {
            "exact": float(exact_24[4]),
            "mean": float(n24_unc["mean_shapley"][4]),
            "se": float(n24_unc["across_seed_se"][4]),
            "ci95": [float(n24_unc["ci95_lo"][4]), float(n24_unc["ci95_hi"][4])],
            "simultaneous_ci95": [float(simul_lo_24[4]), float(simul_hi_24[4])],
            "structural_param_band_0p5x_to_1p5x": sorted([float(exact_24_lo[4]), float(exact_24_hi[4])]),
        },
        "peripheral_spoke_node15": {
            "exact": float(exact_24[14]),
            "mean": float(n24_unc["mean_shapley"][14]),
            "se": float(n24_unc["across_seed_se"][14]),
            "ci95": [float(n24_unc["ci95_lo"][14]), float(n24_unc["ci95_hi"][14])],
            "simultaneous_ci95": [float(simul_lo_24[14]), float(simul_hi_24[14])],
            "structural_param_band_0p5x_to_1p5x": sorted([float(exact_24_lo[14]), float(exact_24_hi[14])]),
        },
    }
    n24_unc["representative_tiers"] = n24_tier_cis
    n24_unc["exact_symmetry_benchmark"] = {
        "exact_shapley": exact_24.tolist(),
        "n_equivalence_classes": int(exact_24_diag["n_classes"]),
        "class_sizes": exact_24_diag["class_sizes"],
        "n_distinct_compositions": int(exact_24_diag["n_distinct_compositions"]),
        "full_coalition_count": int(exact_24_diag["full_coalition_count"]),
        "max_rel_error_vs_exact_pct": max_rel_err_24,
        "exact_inside_pointwise_ci95_count": inside_ci_24,
        "exact_inside_simultaneous_sidak_ci95_count": inside_simul_ci_24,
        "structural_neff_band_0p5x_to_1p5x_corr": sorted([float(np.sum(exact_24_lo)), float(np.sum(exact_24_hi))]),
        "coverage_interpretation": (
            "Pointwise Student-t 95% intervals across 12 independent permutation seeds measure per-node Monte Carlo "
            "simulation uncertainty (expected 0.95*24 = 22.8 nodes), whereas Sidak-Bonferroni simultaneous 95% bands "
            f"(t_crit = {n24_unc['t_critical_simultaneous_sidak_95']:.3f}) provide familywise coverage across all 24 "
            "nodes simultaneously, and structural_param_band_0p5x_to_1p5x separates economic correlation sensitivity."
        ),
    }

    # 12-node stratified matrix [0..1: Cloud Hubs, 2..5: Core VCs, 6..8: Clique VCs, 9..11: Pure Outsiders]
    # Smoothly bounded by 0.88 * (1 - cfg.rho) so every 0 < cfg.rho < 1 remains strictly positive-definite
    phi_ratio = cfg.phi / 0.30
    h_scale = min(phi_ratio, 0.88 * (1.0 - cfg.rho) / 0.38)
    F_strat = np.zeros((12, 5), dtype=float)
    F_strat[:, 0] = np.sqrt(cfg.rho)
    F_strat[0:2, 1] = np.sqrt(0.24 * h_scale)
    F_strat[0:6, 2] = np.sqrt(0.14 * h_scale)
    F_strat[2:6, 3] = np.sqrt(0.16 * h_scale)
    F_strat[6:9, 4] = np.sqrt(0.18 * h_scale)
    R_strat = F_strat @ F_strat.T
    np.fill_diagonal(R_strat, 1.0)
    shapley_strat = exact_shapley_neff(R_strat)
    deltas_strat = marginal_info_loss_eq16(R_strat)
    neff_strat = neff_from_matrix(R_strat)
    require(bool(np.isclose(np.sum(shapley_strat), neff_strat, rtol=1e-12)), "Stratified Shapley sum != neff.")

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
    F_cat_grid = np.geomspace(F_min, 3000.0, 45)
    cat_bias_res = simulate_category_bias_across_peeling(
        F_cat_grid,
        alpha=cfg.alpha,
        n_ref=cfg.n_ref,
        F_ref=cfg.F_ref,
        n_core=cfg.n_core,
        rho0=cfg.rho,
        phi=cfg.phi,
        pi_y=cfg.pi_y,
        pi_p=cfg.pi_p,
        r_risk=cfg.r_risk,
        category_bias_theta=cfg.theta_cat_bias,
        alt_category_edge=cfg.alt_paradigm_edge,
        core_bias_loading=cfg.core_bias_loading,
        periph_bias_loading=cfg.periph_bias_loading,
        M=cfg.M_candidates,
        m=cfg.m_funded,
        n_sims=25000,
        seed=cfg.seed,
    )

    # 8. Empirical Deal Dataset & Multi-Year NVCA Trajectory + Frontier Sensitivity Band
    deals_raw, deals_audit = load_and_audit_frontier_deals()
    deals_annotated = annotate_deals_with_model_metrics(
        deals_raw, alpha=cfg.alpha, rho=cfg.rho, n_ref=cfg.n_ref, F_ref=cfg.F_ref
    )
    nvca_traj_df, sensitivity_bands = estimate_historical_nvca_trajectory(
        rho=cfg.rho,
        n_ref=cfg.n_ref,
        F_ref=cfg.F_ref,
        baseline_alpha=cfg.alpha,
        n_boot=cfg.bootstrap_draws,
        seed=cfg.seed,
    )
    indep_diag = run_independent_empirical_diagnostics(
        alpha_baseline=cfg.alpha,
        rho=cfg.rho,
        n_ref=cfg.n_ref,
        F_ref=cfg.F_ref,
        c_synd=cfg.c_syndicate,
        gamma_synd=cfg.gamma_syndicate,
        n_pred_sims=20000,
        seed=cfg.seed,
    )
    # Re-evaluate parameter substantiation using the full active KingmakingConfig (including pi_y, pi_p, r_risk, D2-D4 flags)
    indep_diag["economic_calibration_substantiation"] = substantiate_economic_calibration_parameters(cfg=cfg)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    deals_annotated.to_csv(os.path.join(OUTPUT_DIR, "table_D_frontier_deals_annotated.csv"), index=False)
    nvca_traj_df.to_csv(os.path.join(OUTPUT_DIR, "table_D_nvca_bootstrap_2015_2026.csv"), index=False)
    pd.DataFrame(topology_summary_rows).to_csv(os.path.join(OUTPUT_DIR, "table_D_network_topologies.csv"), index=False)
    pd.DataFrame(tier_attribution).to_csv(os.path.join(OUTPUT_DIR, "table_D_shapley_attribution.csv"), index=False)

    # Serialize NaN CI fields cleanly to None (null) for strict RFC-8259 JSON compliance
    nvca_records = dataframe_to_strict_json_records(nvca_traj_df)
    deals_records = dataframe_to_strict_json_records(deals_annotated)

    return {
        "auction_prices": auction_res,
        "speed_race": speed_res,
        "dynamic_spawning": spawning_res,
        "staged_real_options": options_res,
        "structural_parameter_sensitivity": structural_sensitivity,
        "network_topologies": {
            "n_net_total": int(n_net_total),
            "F_grid": F_net_grid.tolist(),
            "F_core_millions": F_core_m,
            "curves": topology_curves,
            "summary_records": topology_summary_rows,
        },
        "shapley_attribution": {
            "neff_12_stratified": neff_strat,
            "permutation_benchmark": {
                "adaptive_perm_schedule": list(perm_schedule),
                "target_max_rel_error": 0.05,
                "n12_forced_max_rel_error": max_rel_err_12,
                "n13_natural_max_rel_error": max_rel_err_13,
                "n_perms_requested": int(max(n_p12_req, n_p13_req)),
                "n12_n_perms_requested": int(n_p12_req),
                "n13_n_perms_requested": int(n_p13_req),
                "n12_actual_perms": int(diag_12["actual_n_perms"]),
                "n13_actual_perms": int(diag_13["actual_n_perms"]),
                "n_perms_tested": int(max(diag_12["actual_n_perms"], diag_13["actual_n_perms"])),
                "n24_multi_seed_uncertainty": n24_unc,
            },
            "tier_records": tier_attribution,
        },
        "category_bias_peeling": cat_bias_res,
        "empirical_deals_audit": deals_audit,
        "empirical_deals_records": deals_records,
        "nvca_bootstrap_records": nvca_records,
        "independent_empirical_diagnostics": indep_diag,
        "frontier_sensitivity_bands": {
            "band_type": sensitivity_bands["band_type"],
            "band_definition": sensitivity_bands["band_definition"],
            "is_symmetric_alpha_band": sensitivity_bands["is_symmetric_alpha_band"],
            "evaluated_at_rho": sensitivity_bands["evaluated_at_rho"],
            "evaluated_at_n_ref": sensitivity_bands["evaluated_at_n_ref"],
            "alpha_point": sensitivity_bands["alpha_point"],
            "alpha_sensitivity_range": sensitivity_bands["alpha_sensitivity_range"],
            "F_star_point_m": sensitivity_bands["F_star_point_m"],
            "F_star_sensitivity_range_m": sensitivity_bands["F_star_sensitivity_range_m"],
            "observed_vintage_bootstrap_cis": sensitivity_bands["observed_vintage_bootstrap_cis"],
            "q1_2026_unit_harmonization": sensitivity_bands["q1_2026_unit_harmonization"],
            "note_2021_fixed_N585_lorenz_alpha": sensitivity_bands["note_2021_fixed_N585_lorenz_alpha"],
        },
    }


def generate_figures_6_to_9(ext_payload: dict, cfg: KingmakingConfig) -> None:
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
        F_auc,
        auc["bg_price_variance_share_pct"]["r=0.0"],
        color=COL_BLUE,
        linestyle=LS_SOLID,
        linewidth=2.0,
        label=r"Background share of price variance ($r = 0$)",
        zorder=3,
    )
    ax1.plot(
        F_auc,
        auc["bg_price_variance_share_pct"]["r=0.5"],
        color=COL_VERMILION,
        linestyle=LS_DASHED,
        linewidth=2.0,
        label=r"Background share of price variance ($r = 0.5$)",
        zorder=3,
    )
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(
        F_auc,
        auc["winners_curse_shading"],
        color=COL_GREEN,
        linestyle=LS_DOTTED,
        linewidth=2.2,
        label=r"Pivotal winner's-curse shading (right axis)",
        zorder=3,
    )
    ax1_r.set_ylim(-0.06, max(1.65, float(np.max(auc["winners_curse_shading"])) * 1.15))
    ax1_r.set_ylabel(
        r"Winner's-curse shading, $\mathrm{WC}_{\mathrm{piv}}(F)$ ($\sigma_q$ units)",
        color=COL_GREEN,
        fontsize=9.6,
    )
    ax1_r.tick_params(axis="y", colors=COL_GREEN, labelsize=8.8)

    ax1.set_xscale("log")
    ax1.set_xlim(float(F_auc[0]), float(F_auc[-1]))
    ax1.xaxis.set_major_locator(FixedLocator([100, 300, 1000, 2500]))
    ax1.xaxis.set_major_formatter(FixedFormatter(["100", "300", "1,000", "2,500"]))
    ax1.minorticks_off()
    ax1.set_ylim(10.0, 98.0)
    ax1.set_xlabel(r"Experiment cost, $F$ (\$ millions, log scale)")
    ax1.set_ylabel(r"Public background share of price variance (%)")
    ax1.set_title("(a) Equilibrium pre-product auction prices", loc="left", pad=8)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", frameon=False, fontsize=7.9)

    delta_pct = np.asarray(spd["boost_fraction_grid"], dtype=float) * 100.0
    tau_r0 = np.asarray(spd["tau_star_months_by_r"]["r=0.0"], dtype=float)
    tau_r05 = np.asarray(spd["tau_star_months_by_r"]["r=0.5"], dtype=float)
    tau_r08 = np.asarray(spd["tau_star_months_by_r"]["r=0.8"], dtype=float)

    ax2.fill_between(delta_pct, 0.0, tau_r0, color=COL_BLUE, alpha=0.09, zorder=1)
    ax2.plot(delta_pct, tau_r0, color=COL_BLUE, linestyle=LS_SOLID, linewidth=2.0, label=r"$r = 0$ (no financing risk)", zorder=3)
    ax2.plot(delta_pct, tau_r05, color=COL_VERMILION, linestyle=LS_DASHED, linewidth=2.0, label=r"$r = 0.5$ (moderate risk)", zorder=3)
    ax2.plot(delta_pct, tau_r08, color=COL_GREEN, linestyle=LS_DOTTED, linewidth=2.2, label=r"$r = 0.8$ (high beauty-contest risk)", zorder=3)
    y_max_tau = max(4.5, float(np.max(tau_r0)) * 1.12) if cfg.is_paper_model_params else max(0.05, float(np.max(tau_r0)) * 1.16)
    y_run_lbl = 0.42 * float(tau_r0[int(0.65 * len(tau_r0))])
    y_skip_lbl = 0.81 * y_max_tau
    ax2.text(98.0, y_run_lbl, "Run Pilot Before Round\n" + r"($\tau < \tau^*$)", fontsize=8.6, color=COL_BLUE, ha="center")
    ax2.text(48.0, y_skip_lbl, "Skip Pilot: Commit on Consensus\n" + r"($\tau > \tau^*$)", fontsize=8.6, color="#555555", ha="center")

    ax2.set_xlim(5.0, 150.0)
    ax2.set_ylim(0.0, y_max_tau)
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
        cohorts,
        np.asarray(spw["rho_path"]) * 100.0,
        color=COL_BLUE,
        linestyle=LS_SOLID,
        linewidth=2.1,
        label=r"Judgment correlation $\rho_t$ (%)",
        zorder=3,
    )
    ax1.plot(
        cohorts,
        spw["true_winner_funded_pct"],
        color=COL_VERMILION,
        linestyle=LS_DASHED,
        linewidth=2.0,
        label="True pre-funding winner funded (%)",
        zorder=3,
    )
    f_boost_lbl = f"{cfg.funding_boost_sigma:g}"
    ax1.plot(
        cohorts,
        spw["apparent_expost_winner_pct"],
        color=COL_GREEN,
        linestyle=LS_DOTTED,
        linewidth=2.2,
        label=rf"Apparent ex-post winner ($+{f_boost_lbl}\sigma_q$ boost, %)",
        zorder=3,
    )
    is_boundary_zero = spw.get("equilibrium_regime") == "boundary_zero"
    steady_lbl = (
        rf"boundary steady state $\rho^* = {spw['rho_star']:.2f}$"
        if is_boundary_zero
        else rf"steady state $\rho^* = {spw['rho_star'] * 100.0:.1f}\%$"
    )
    ax1.axhline(spw["rho_star"] * 100.0, color=COL_BLUE, linestyle=LS_DOTTED, linewidth=1.0, alpha=0.75)
    ax1.text(0.4, spw["rho_star"] * 100.0 + 2.2, steady_lbl, fontsize=8.3, color=COL_BLUE)

    ax1.set_xlim(0, cohorts[-1])
    ax1.set_ylim(0.0 if (is_boundary_zero or min(spw["rho_path"]) * 100.0 < 6.0) else 5.0, 102.0)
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
    ax2.set_xlim(float(F_opt[0]), float(F_opt[-1]))
    ax2.xaxis.set_major_locator(FixedLocator([100, 300, 1000, 3000]))
    ax2.xaxis.set_major_formatter(FixedFormatter(["100", "300", "1,000", "3,000"]))
    ax2.minorticks_off()
    psi_pct_lbl = f"{cfg.psi_pilot * 100.0:.2g}"
    ax2.set_xlabel(r"Full experiment cost, $F$ (\$ millions, log scale)")
    ax2.set_ylabel("Welfare gain over upfront commitment ($m / team)")
    ax2.set_title(rf"(b) Staged real options ($\psi = {psi_pct_lbl}\%$ pilot + stop option)", loc="left", pad=8)
    ax2.legend(loc="upper left", frameon=False, fontsize=8.2)

    fig7.tight_layout(w_pad=2.2)
    save_figure(fig7, "figure7_spawning_and_real_options")

    # -------------------------------------------------------------------------
    # FIGURE 8: Generalized Network Topologies & Wrong Category Consensus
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
    max_topo_y = 5.2
    for t_name, col, ls, lw in topo_styles:
        c_vals = net["curves"][t_name]
        max_topo_y = max(max_topo_y, float(np.max(c_vals)) * 1.08)
        ax1.plot(F_net, c_vals, color=col, linestyle=ls, linewidth=lw, label=t_name, zorder=3)

    ax1.set_xscale("log")
    ax1.set_xlim(float(F_net[0]), float(F_net[-1]))
    ax1.xaxis.set_major_locator(FixedLocator([100, 300, 1000, 3000]))
    ax1.xaxis.set_major_formatter(FixedFormatter(["100", "300", "1,000", "3,000"]))
    ax1.minorticks_off()
    ax1.set_ylim(0.5, max_topo_y)
    ax1.set_xlabel(r"Experiment cost, $F$ (\$ millions, log scale)")
    ax1.set_ylabel(r"Effective independent judgments, $n_{\mathrm{eff}}(R)$")
    ax1.set_title("(a) Peeling across co-investment topologies", loc="left", pad=8)
    ax1.legend(loc="lower left", frameon=False, fontsize=8.0)

    F_cat = np.asarray(cat["F_grid"], dtype=float)
    ax2.plot(
        F_cat,
        np.asarray(cat["win_prob_unbiased_benchmark"]) * 100.0,
        color=COL_GRAY,
        linestyle=LS_DASHDOT,
        linewidth=1.85,
        label=r"Unbiased consensus ($\theta_{\mathrm{cat}} = 0$)",
        zorder=3,
    )
    ax2.plot(
        F_cat,
        np.asarray(cat["win_prob_outsider_syndicate_policy"]) * 100.0,
        color=COL_GREEN,
        linestyle=LS_DASHED,
        linewidth=2.0,
        label="Outsider syndicate preservation (50% periphery)",
        zorder=3,
    )
    theta_lbl = f"{cfg.theta_cat_bias:.2g}"
    ax2.plot(
        F_cat,
        np.asarray(cat["win_prob_biased_peeling"]) * 100.0,
        color=COL_VERMILION,
        linestyle=LS_SOLID,
        linewidth=2.1,
        label=rf"Wrong core consensus ($\theta_{{\mathrm{{cat}}}} = +{theta_lbl}\sigma_q$, peeling)",
        zorder=4,
    )
    ax2.set_xscale("log")
    ax2.set_xlim(float(F_cat[0]), float(F_cat[-1]))
    ax2.xaxis.set_major_locator(FixedLocator([100, 300, 1000, 3000]))
    ax2.xaxis.set_major_formatter(FixedFormatter(["100", "300", "1,000", "3,000"]))
    ax2.minorticks_off()
    ax2.set_ylim(15.0, 100.0)
    ax2.set_xlabel(r"Experiment cost, $F$ (\$ millions, log scale)")
    ax2.set_ylabel("Probability true winner is funded (%)")
    ax2.set_title("(b) Category-level consensus error under peeling", loc="left", pad=8)
    ax2.legend(loc="lower left", frameon=False, fontsize=8.1)

    fig8.tight_layout(w_pad=2.2)
    save_figure(fig8, "figure8_topologies_and_category_bias")

    # -------------------------------------------------------------------------
    # FIGURE 9: Observed NVCA Moments vs. Calibrated Benchmarks & Frontier AI Deals
    # -------------------------------------------------------------------------
    nvca_df = pd.DataFrame(ext_payload["nvca_bootstrap_records"])
    deals_df = pd.DataFrame(ext_payload["empirical_deals_records"])
    bands = ext_payload["frontier_sensitivity_bands"]

    fig9, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    style_axes(ax1)
    style_axes(ax2)

    yrs_all = nvca_df["year_numeric"].to_numpy(dtype=float)
    a_fs_all = nvca_df["alpha_fs_unbiased"].to_numpy(dtype=float)
    a_lor_all = nvca_df["alpha_lorenz"].to_numpy(dtype=float)
    obs_mask = nvca_df["is_observed"].to_numpy(dtype=bool)

    # 1. Plot synthetic calibrated historical benchmarks ONLY as unconnected hollow markers (NO trend line & NO CI!)
    ax1.scatter(
        yrs_all,
        a_lor_all,
        marker="x",
        s=26,
        color=COL_GRAY,
        linewidths=1.05,
        label=r"Continuum Lorenz $\hat{\alpha}_{\mathrm{Lorenz}}$",
        zorder=2,
    )
    ax1.scatter(
        yrs_all[~obs_mask],
        a_fs_all[~obs_mask],
        s=36,
        facecolors="white",
        edgecolors=COL_GRAY,
        linewidths=1.2,
        label=r"Synthetic benchmark $\tilde{\alpha}_{\mathrm{FS}}$ (no CI)",
        zorder=3,
    )

    # 2. Plot observed annual NVCA fund moments separately from unit-mismatched Q1 2026 firm/fund moment
    obs_df = nvca_df[obs_mask].copy()
    annual_obs_df = obs_df[obs_df["unit_type"].astype(str) == "funds"].copy()
    qtr_obs_df = obs_df[obs_df["unit_type"].astype(str) != "funds"].copy()

    if len(annual_obs_df) > 0:
        ann_x = annual_obs_df["year_numeric"].to_numpy(dtype=float)
        ann_y = annual_obs_df["alpha_fs_unbiased"].to_numpy(dtype=float)
        ann_lo = annual_obs_df["alpha_ci95_lo"].to_numpy(dtype=float)
        ann_hi = annual_obs_df["alpha_ci95_hi"].to_numpy(dtype=float)
        ann_err = np.vstack([np.maximum(0.0, ann_y - ann_lo), np.maximum(0.0, ann_hi - ann_y)])
        ax1.errorbar(
            ann_x,
            ann_y,
            yerr=ann_err,
            fmt="o",
            color=COL_BLUE,
            ecolor=COL_BLUE,
            elinewidth=1.4,
            capsize=3.5,
            markersize=6.2,
            label=r"Observed NVCA annual funds $\tilde{\alpha}_{\mathrm{FS}}$ (95% CI)",
            zorder=5,
        )
    if len(qtr_obs_df) > 0:
        q_x = qtr_obs_df["year_numeric"].to_numpy(dtype=float)
        q_y = qtr_obs_df["alpha_fs_unbiased"].to_numpy(dtype=float)
        q_lo = qtr_obs_df["alpha_ci95_lo"].to_numpy(dtype=float)
        q_hi = qtr_obs_df["alpha_ci95_hi"].to_numpy(dtype=float)
        q_err = np.vstack([np.maximum(0.0, q_y - q_lo), np.maximum(0.0, q_hi - q_y)])
        ax1.errorbar(
            q_x,
            q_y,
            yerr=q_err,
            fmt="s",
            mfc="white",
            mec=COL_AMBER,
            color=COL_AMBER,
            ecolor=COL_AMBER,
            elinewidth=1.2,
            capsize=3.2,
            markersize=6.0,
            label=r"Q1 2026 firm/fund moment (descriptive only)",
            zorder=5,
        )
    ax1.axhline(
        cfg.alpha,
        color=COL_VERMILION,
        linestyle=LS_DASHED,
        linewidth=1.3,
        label=rf"Active model $\alpha = {cfg.alpha:.2f}$",
        zorder=3,
    )
    ax1.axhline(
        1.0,
        color="#777777",
        linestyle=LS_DOTTED,
        linewidth=1.05,
        label=r"Finite-mean domain boundary ($\alpha = 1$)",
        zorder=2,
    )

    # Dynamic annotations pulled directly from computed nvca_df rows (zero hardcoded coordinates)
    for _, r_obs in obs_df.iterrows():
        p_str = str(r_obs["period"])
        xv = float(r_obs["year_numeric"])
        yv = float(r_obs["alpha_fs_unbiased"])
        sh_pct = float(r_obs["top_k_capital_share"]) * 100.0
        if p_str == "2021":
            ax1.annotate(
                f"2021 ({sh_pct:.0f}%)",
                xy=(xv, yv),
                xytext=(xv - 2.3, yv + 0.24),
                fontsize=7.9,
                color=COL_DARK,
                arrowprops={"arrowstyle": "->", "color": "#666666", "lw": 0.7},
            )
        elif p_str == "2025":
            ax1.annotate(
                f"2025 ({sh_pct:.1f}%)",
                xy=(xv, yv),
                xytext=(xv - 2.8, yv - 0.34),
                fontsize=7.9,
                color=COL_DARK,
                arrowprops={"arrowstyle": "->", "color": "#666666", "lw": 0.7},
            )
        elif p_str == "2026-Q1":
            ax1.annotate(
                f"Q1 2026 ({sh_pct:.1f}%)",
                xy=(xv, yv),
                xytext=(xv - 3.6, yv - 0.26),
                fontsize=7.9,
                color=COL_DARK,
                arrowprops={"arrowstyle": "->", "color": "#666666", "lw": 0.7},
            )

    ax1.set_xlim(2014.6, 2026.9)
    ax1.set_ylim(0.25, 2.45)
    ax1.set_xticks([2015, 2017, 2019, 2021, 2023, 2025])
    ax1.set_xlabel("Fundraising vintage year (NVCA / PitchBook)")
    ax1.set_ylabel(r"Pareto tail exponent, $\alpha_t$")
    ax1.set_title("(a) Observed NVCA moments vs. historical benchmarks", loc="left", pad=8)
    ax1.legend(loc="lower left", frameon=False, fontsize=7.6)

    # Panel (b): Verified single-round pre-product financings mapped against post-money valuation & Frontier Sensitivity Band
    valid_deals = deals_df[(deals_df["single_round"]) & (deals_df["valuation_missing"] == 0)].copy()
    d_F = valid_deals["amount_usd_millions"].to_numpy(dtype=float)
    d_V = valid_deals["valuation_usd_millions"].to_numpy(dtype=float) / 1000.0
    cited_mask = valid_deals["cited_in_paper"].to_numpy(dtype=bool)

    fstar_pt = float(bands["F_star_point_m"])
    fstar_rng = bands["F_star_sensitivity_range_m"]
    a_rng = bands["alpha_sensitivity_range"]
    ax2.axvspan(
        fstar_rng[0],
        fstar_rng[1],
        color=COL_VERMILION,
        alpha=0.14,
        label=rf"Sensitivity range ($\alpha \in [{a_rng[0]:.2f}, {a_rng[1]:.2f}]$)",
        zorder=1,
    )
    ax2.axvline(
        fstar_pt,
        color=COL_VERMILION,
        linestyle=LS_DASHED,
        linewidth=1.6,
        label=rf"Threshold $F^* =$ \${fstar_pt / 1000.0:.2f}bn",
        zorder=2,
    )

    ax2.scatter(
        d_F[~cited_mask],
        d_V[~cited_mask],
        s=42,
        color=COL_BLUE,
        alpha=0.80,
        edgecolor="white",
        linewidth=0.7,
        label="Other 2023–25 pre-product neolabs",
        zorder=4,
    )
    ax2.scatter(
        d_F[cited_mask],
        d_V[cited_mask],
        s=62,
        marker="D",
        color=COL_VERMILION,
        edgecolor="white",
        linewidth=0.8,
        label="Rounds cited in Zava (2026)",
        zorder=5,
    )

    for _, r_deal in valid_deals.iterrows():
        nm = str(r_deal["company"])
        f_v = float(r_deal["amount_usd_millions"])
        v_v = float(r_deal["valuation_usd_millions"]) / 1000.0
        if nm in ("Mistral AI", "World Labs", "Poolside") and f_v in (113.0, 130.0, 500.0):
            ax2.annotate(nm, xy=(f_v, v_v), xytext=(f_v * 1.07, v_v * 1.18), fontsize=7.9, color=COL_DARK)
        elif "Safe Superintelligence" in nm and f_v == 1000.0:
            ax2.annotate("SSI (Seed)", xy=(f_v, v_v), xytext=(f_v * 0.56, v_v * 1.25), fontsize=7.9, color=COL_DARK)
        elif "Safe Superintelligence" in nm and f_v == 2000.0:
            ax2.annotate("SSI (Ser. B)", xy=(f_v, v_v), xytext=(f_v * 0.52, v_v * 0.92), fontsize=7.9, color=COL_DARK)
        elif "Thinking Machines" in nm:
            ax2.annotate("Thinking Machines", xy=(f_v, v_v), xytext=(f_v * 0.42, v_v * 0.85), fontsize=7.9, color=COL_DARK)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(50.0, max(3200.0, fstar_rng[1] * 1.25))
    ax2.set_ylim(0.20, 45.0)
    ax2.xaxis.set_major_locator(FixedLocator([50, 100, 300, 1000, 2500]))
    ax2.xaxis.set_major_formatter(FixedFormatter(["50", "100", "300", "1,000", "2,500"]))
    ax2.yaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10, 30]))
    ax2.yaxis.set_major_formatter(FixedFormatter(["0.3", "1", "3", "10", "30"]))
    ax2.minorticks_off()
    ax2.set_xlabel(r"Pre-product round size, $F$ (\$ millions, log scale)")
    ax2.set_ylabel("Post-money valuation ($ billions, log scale)")
    ax2.set_title(r"(b) Frontier neolab rounds vs. threshold $F^*$", loc="left", pad=8)
    ax2.legend(loc="upper left", frameon=False, fontsize=7.8)

    fig9.tight_layout(w_pad=2.2)
    save_figure(fig9, "figure9_empirical_nvca_and_deals")


def main() -> None:
    cfg = KingmakingConfig.from_env_or_defaults()
    with stage_execution_guard(OUTPUT_DIR):
        print("=" * 78)
        print(f"FORMALIZED SECTION VII EXTENSIONS, NETWORK TOPOLOGIES & EMPIRICAL CALIBRATION [mode={cfg.mode}]")
        print("=" * 78)
        ext_payload = run_all_extensions_and_topologies(cfg)

        auc_1bn = ext_payload["auction_prices"]["at_F1bn"]
        opt_1bn = ext_payload["staged_real_options"]["at_F1bn"]
        s_band = ext_payload["frontier_sensitivity_bands"]
        p_bench = ext_payload["shapley_attribution"]["permutation_benchmark"]
        print(
            f"Prop D1 (Auction Prices at F=$1bn): S_bg -> "
            f"r=0: {auc_1bn['bg_price_variance_share_pct']['r=0.0']:.1f}%, "
            f"r=0.5: {auc_1bn['bg_price_variance_share_pct']['r=0.5']:.1f}%, "
            f"WC_piv={auc_1bn['winners_curse_shading_vs_n2']:.3f} sigma_q"
        )
        print(
            f"Prop D2 (Speed Race): Critical pilot duration tau* -> "
            f"Delta=+50% (r=0): {ext_payload['speed_race']['tau_star_delta50_r0_months']:.2f} mos | "
            f"Active config (+{cfg.pilot_boost * 100.0:.0f}%, r={cfg.r_risk:g}): "
            f"{ext_payload['speed_race']['tau_star_active_config_months']:.2f} mos"
        )
        print(
            f"Prop D3 (Dynamic Spawning): Steady state pi_y* = {ext_payload['dynamic_spawning']['pi_y_star']:.3f}, "
            f"rho* = {ext_payload['dynamic_spawning']['rho_star']:.3f}"
        )
        print(
            f"Prop D4 (Staged Real Options at F=$1bn, psi={cfg.psi_pilot * 100.0:.2g}%, "
            f"Delta=+{cfg.pilot_boost * 100.0:.0f}%): Selection gain + Put option = "
            f"${opt_1bn['selection_gain_millions']:.1f}m + ${opt_1bn['abandonment_option_millions']:.1f}m"
        )
        print(
            f"Permutation Shapley vs Exact 2^n max relative error: "
            f"n=12 (forced, {diag_12_str(p_bench)}) = {p_bench['n12_forced_max_rel_error'] * 100.0:.2f}%, "
            f"n=13 (8,192 subsets, {int(p_bench.get('n13_actual_perms', 5000))} perms) = "
            f"{p_bench['n13_natural_max_rel_error'] * 100.0:.2f}%"
        )
        print(
            f"Frontier Sensitivity F* (rho={cfg.rho}, n_ref={cfg.n_ref}): ${s_band['F_star_point_m']:.1f}m "
            f"(sensitivity range: ${s_band['F_star_sensitivity_range_m'][0]:.0f}m - "
            f"${s_band['F_star_sensitivity_range_m'][1]:.0f}m)"
        )

        generate_figures_6_to_9(ext_payload, cfg)
        save_results_manifest({"formalized_extensions": ext_payload}, expected_config=cfg)
        print(f"Figures 6 to 9 (PNG + Type-42 PDF) and extension manifests saved to: {OUTPUT_DIR}")


def diag_12_str(p_bench: dict) -> str:
    return f"{int(p_bench.get('n12_actual_perms', p_bench.get('n_perms', 5000)))} perms"


if __name__ == "__main__":
    main()
