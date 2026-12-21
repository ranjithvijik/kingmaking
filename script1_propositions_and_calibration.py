"""
Script 1: Complete Verification of Propositions 1 to 6, Lemma 1, Corollaries 1 to 2,
          Winner-Takes-Most Yardsticks, Section VII Mechanisms, and Calibration (Tables I & BI)
Paper: "Kingmaking: How Venture Capitalists Pick Artificial Intelligence Winners"
       Marta Zava (SDA Bocconi School of Management, November 2026)

Ingests ``KingmakingConfig.from_env_or_defaults()`` so ``--mode replicate`` reproduces every
paper constant strictly while ``--mode scenario`` propagates all CLI parameters uniformly.
All checks use unconditional ``require(...)`` calls (never bare ``assert``) and remainder-safe,
memory-bounded Monte Carlo batching.
"""

from __future__ import annotations

import math
import os
import numpy as np
import pandas as pd

from kingmaking import KingmakingConfig, require
from kingmaking.core import (
    OUTPUT_DIR,
    RESULTS_JSON_PATH,
    background_hurts_threshold,
    beauty_contest_linear_coeffs,
    beauty_contest_weight,
    ceiling_precision,
    compute_table_1,
    compute_table_BI,
    correlation_r_Pi,
    effective_judgments,
    efficient_pooling_precision,
    elasticity_effective_judgments,
    elasticity_selection_gain,
    equilibrium_individual_precision,
    equilibrium_rho,
    expected_funded_quality,
    headcount_gain_bound,
    kingmakers_exact,
    kingmakers_n,
    pareto_alpha_from_top_share,
    pareto_lorenz_top_share,
    precision_valuation,
    required_pilot_delta,
    required_precision_ratio_few_vs_many,
    save_results_manifest,
    stage_execution_guard,
    threshold_F_star,
)
from kingmaking.empirical import load_and_validate_nvca_observed_moments
from kingmaking.quadrature import (
    audit_quadrature_convergence,
    exact_expected_max_funded_quality,
    exact_lambda_mM,
    exact_prob_winner_funded,
)


def verify_pareto_calibration_and_prop1(cfg: KingmakingConfig) -> dict:
    """
    Verifies Appendix B Pareto Lorenz calibration and Proposition 1 (solo &
    syndicated schedules, elasticities, capital inflow elasticity, and tail-fattening sign).
    Reads all observed NVCA/PitchBook fundraising moments from the single canonical source
    ``data/nvca_observed_moments.csv`` via ``load_and_validate_nvca_observed_moments()``.
    """
    _, obs_by_period = load_and_validate_nvca_observed_moments()
    m_2021 = obs_by_period["2021"]
    m_2025 = obs_by_period["2025"]
    m_2026q1 = obs_by_period["2026-Q1"]

    p_2025 = float(m_2025["top_k_count"]) / float(m_2025["total_funds"])
    s_2025 = float(m_2025["top_k_capital_share"])
    p_2026q1 = float(m_2026q1["top_k_count"]) / float(m_2026q1["total_funds"])
    s_2026q1 = float(m_2026q1["top_k_capital_share"])
    p_2021_fixed = float(m_2021["top_k_count"]) / float(m_2025["total_funds"])
    p_2021_obs = float(m_2021["top_k_count"]) / float(m_2021["total_funds"])
    s_2021 = float(m_2021["top_k_capital_share"])

    alpha_2025 = pareto_alpha_from_top_share(p=p_2025, share=s_2025)
    alpha_2026q1 = pareto_alpha_from_top_share(p=p_2026q1, share=s_2026q1)
    alpha_2021_fixed585 = pareto_alpha_from_top_share(p=p_2021_fixed, share=s_2021)
    alpha_2021_obs1621 = pareto_alpha_from_top_share(p=p_2021_obs, share=s_2021)

    require(
        bool(np.isclose(pareto_lorenz_top_share(p_2025, alpha_2025), s_2025, rtol=1e-12)),
        "Lorenz round-trip failed for 2025 moment.",
    )
    require(
        bool(np.isclose(pareto_lorenz_top_share(p_2026q1, alpha_2026q1), s_2026q1, rtol=1e-12)),
        "Lorenz round-trip failed for Q1 2026 moment.",
    )

    drop_11 = 1.0 - 2.0 ** (-1.10)
    drop_active = 1.0 - 2.0 ** (-cfg.alpha)
    drop_14 = 1.0 - 2.0 ** (-1.40)
    c_syn, gamma_syn = float(cfg.c_syndicate), float(cfg.gamma_syndicate)
    synd_mult = (c_syn * gamma_syn) ** cfg.alpha

    rng = np.random.default_rng(cfg.seed)
    N, alpha, k_min, kappa = 1000, cfg.alpha, 250.0, 0.20
    F_test = 300.0
    n_trials = 40000
    batch_size = 4000  # ~32 MB peak memory instead of 640 MB

    solo_count_sum = 0
    syn_count_sum = 0
    done = 0
    while done < n_trials:
        cur_b = min(batch_size, n_trials - done)
        u_draws = rng.uniform(low=1e-12, high=1.0, size=(cur_b, N))
        K_draws = k_min * (u_draws ** (-1.0 / alpha))
        solo_count_sum += int(np.sum(kappa * K_draws >= F_test))
        syn_count_sum += int(np.sum(kappa * c_syn * gamma_syn * K_draws >= F_test))
        done += cur_b

    require(done == n_trials, f"Processed {done} != {n_trials} trials in Prop 1 MC.")
    mc_solo = solo_count_sum / float(n_trials)
    ana_solo = float(kingmakers_exact(F_test, N, kappa, k_min, alpha))
    mc_syn = syn_count_sum / float(n_trials)
    ana_syn = float(kingmakers_exact(F_test, N, kappa, k_min, alpha, c=c_syn, gamma=gamma_syn))

    h = 1e-5
    h_alpha = min(1e-5, 0.25 * (alpha - 1.0))
    num_elast_solo = (
        np.log(kingmakers_exact(F_test * np.exp(h), N, kappa, k_min, alpha))
        - np.log(kingmakers_exact(F_test * np.exp(-h), N, kappa, k_min, alpha))
    ) / (2.0 * h)
    num_elast_syn = (
        np.log(kingmakers_exact(F_test * np.exp(h), N, kappa, k_min, alpha, c=c_syn, gamma=gamma_syn))
        - np.log(kingmakers_exact(F_test * np.exp(-h), N, kappa, k_min, alpha, c=c_syn, gamma=gamma_syn))
    ) / (2.0 * h)
    num_inflow_elast = (
        np.log(kingmakers_exact(F_test, N, kappa, k_min * np.exp(h), alpha))
        - np.log(kingmakers_exact(F_test, N, kappa, k_min * np.exp(-h), alpha))
    ) / (2.0 * h)
    num_dlnn_dalpha = (
        np.log(kingmakers_exact(F_test, N, kappa, k_min, alpha + h_alpha))
        - np.log(kingmakers_exact(F_test, N, kappa, k_min, alpha - h_alpha))
    ) / (2.0 * h_alpha)
    exact_dlnn_dalpha = -np.log(F_test / (kappa * k_min))

    solo_se = math.sqrt(max(ana_solo * max(0.0, 1.0 - ana_solo / N), 1e-12) / n_trials)
    syn_se = math.sqrt(max(ana_syn * max(0.0, 1.0 - ana_syn / N), 1e-12) / n_trials)
    require(round(alpha_2025, 2) == 1.38, f"Expected 2025 Lorenz alpha 1.38, got {alpha_2025:.4f}")
    require(round(alpha_2026q1, 2) == 1.10, f"Expected Q1 2026 Lorenz alpha 1.10, got {alpha_2026q1:.4f}")
    require(
        abs(mc_solo - ana_solo) <= max(0.025 * ana_solo, 5.0 * solo_se + 1e-6),
        f"Prop 1 solo MC mismatch: {mc_solo} vs {ana_solo}",
    )
    require(
        abs(mc_syn - ana_syn) <= max(0.02 * ana_syn, 5.0 * syn_se + 1e-6),
        f"Prop 1 synd MC mismatch: {mc_syn} vs {ana_syn}",
    )
    require(bool(np.isclose(ana_syn / ana_solo, synd_mult)), "Prop 1 syndication multiplier mismatch.")
    require(bool(np.isclose(num_elast_solo, -alpha, rtol=1e-8)), "Prop 1 solo elasticity != -alpha.")
    require(bool(np.isclose(num_elast_syn, -alpha, rtol=1e-8)), "Prop 1 syndicated elasticity != -alpha.")
    require(bool(np.isclose(num_inflow_elast, alpha, rtol=1e-8)), "Prop 1 inflow elasticity != +alpha.")
    require(
        bool(np.isclose(num_dlnn_dalpha, exact_dlnn_dalpha, rtol=1e-8)) and num_dlnn_dalpha < 0.0,
        "Prop 1 tail-fattening sign check failed.",
    )

    return {
        "active_alpha": float(alpha),
        "alpha_2025_NVCA": alpha_2025,
        "alpha_2026Q1_PitchBook": alpha_2026q1,
        "alpha_2021_NVCA": alpha_2021_fixed585,
        "alpha_2021_NVCA_N1621": alpha_2021_obs1621,
        "doubling_loss_pct_alpha110": drop_11 * 100.0,
        "doubling_loss_pct_alpha125": (1.0 - 2.0 ** (-1.25)) * 100.0,
        "doubling_loss_pct_active_alpha": drop_active * 100.0,
        "doubling_loss_pct_alpha140": drop_14 * 100.0,
        "syndicate_5_gamma07_multiplier": float(synd_mult),
        "prop1_solo_mc": mc_solo,
        "prop1_solo_exact": ana_solo,
        "prop1_synd_mc": mc_syn,
        "prop1_synd_exact": ana_syn,
        "num_elasticity_solo": float(num_elast_solo),
        "num_elasticity_synd": float(num_elast_syn),
        "num_inflow_elasticity": float(num_inflow_elast),
        "dlnn_dalpha_num": float(num_dlnn_dalpha),
        "dlnn_dalpha_exact": float(exact_dlnn_dalpha),
    }


def verify_lemma1_and_allocation_rules(cfg: KingmakingConfig, n_sims: int = 80000) -> dict:
    """
    Verifies Lemma 1 (variance of average error, GLS sufficiency of s_bar_j,
    n=200 ceiling example) and Section I.D allocation rules.
    """
    rng = np.random.default_rng(cfg.seed + 42)
    n, rho, sigma_e = int(cfg.n_core), float(cfg.rho), 1.0
    M = max(20, min(50, int(cfg.M_candidates)))
    m = min(int(cfg.m_funded), M - 1)
    sigma_q = 1.0

    Sigma = (sigma_e ** 2) * ((1.0 - rho) * np.eye(n) + rho * np.ones((n, n)))
    ones = np.ones(n)
    gls_w = np.linalg.solve(Sigma, ones)
    gls_w /= np.sum(gls_w)
    max_gls_diff = float(np.max(np.abs(gls_w - 1.0 / n)))
    require(max_gls_diff < 1e-13, f"Equal GLS weight deviation too large: {max_gls_diff:.3e}")

    batch_size = 10000
    err_sq_sum = 0.0
    q_avg_sum = 0.0
    q_single_sum = 0.0
    q_max_sum = 0.0
    done = 0

    while done < n_sims:
        cur_b = min(batch_size, n_sims - done)
        q = rng.normal(0.0, sigma_q, size=(cur_b, M))
        eta = rng.normal(0.0, sigma_e, size=(cur_b, M))
        nu = rng.normal(0.0, sigma_e, size=(cur_b, n, M))
        s = q[:, None, :] + np.sqrt(rho) * eta[:, None, :] + np.sqrt(1.0 - rho) * nu

        s_bar = np.mean(s, axis=1)
        s_single = s[:, 0, :]
        s_max = np.max(s, axis=1)

        err_sq_sum += float(np.sum((s_bar - q) ** 2))

        idx_avg = np.argpartition(s_bar, -m, axis=1)[:, -m:]
        idx_single = np.argpartition(s_single, -m, axis=1)[:, -m:]
        idx_max = np.argpartition(s_max, -m, axis=1)[:, -m:]

        q_avg_sum += float(np.sum(np.mean(np.take_along_axis(q, idx_avg, axis=1), axis=1)))
        q_single_sum += float(np.sum(np.mean(np.take_along_axis(q, idx_single, axis=1), axis=1)))
        q_max_sum += float(np.sum(np.mean(np.take_along_axis(q, idx_max, axis=1), axis=1)))
        done += cur_b

    require(done == n_sims, f"Processed {done} != {n_sims} samples in Lemma 1 MC.")
    mc_var = err_sq_sum / float(n_sims * M)
    theo_var = (sigma_e ** 2) / float(effective_judgments(n, rho))
    neff_200 = float(effective_judgments(200, rho))

    Q_avg = q_avg_sum / float(n_sims)
    Q_single = q_single_sum / float(n_sims)
    Q_max = q_max_sum / float(n_sims)

    require(abs(mc_var - theo_var) / theo_var < 0.015, f"Lemma 1 error variance mismatch: {mc_var} vs {theo_var}")
    require(neff_200 < 1.0 / rho, f"Expected neff(200) < ceiling 1/rho, got {neff_200} vs {1.0/rho}")
    if cfg.is_paper_model_params:
        require(bool(np.isclose(neff_200, 200.0 / 40.8)), "Baseline n_eff(200, 0.2) != 200/40.8.")
    if n >= 2:
        require(Q_avg > Q_max > Q_single, f"Expected Q_avg ({Q_avg}) > Q_max ({Q_max}) > Q_single ({Q_single}).")

    return {
        "max_gls_weight_deviation": max_gls_diff,
        "mc_error_var": mc_var,
        "theo_error_var": theo_var,
        "neff_n200_rho02": float(effective_judgments(200, 0.2)),
        "neff_n200_active_rho": neff_200,
        "Q_average_judgment": Q_avg,
        "Q_most_optimistic_lead": Q_max,
        "Q_single_lead": Q_single,
    }


def verify_prop2_and_winner_takes_most(cfg: KingmakingConfig, n_sims: int = 100000) -> dict:
    """
    Verifies Proposition 2 and Appendix A Winner-Takes-Most yardsticks via
    quadrature convergence checks and remainder-safe Monte Carlo simulation.
    """
    M = int(cfg.M_candidates)
    m = int(cfg.m_funded)
    n = int(cfg.n_core)
    rho = float(cfg.rho)
    sigma_q, sigma_e = 1.0, 1.0

    conv_audit = audit_quadrature_convergence(m=min(m, 5))
    rng = np.random.default_rng(cfg.seed + 84)
    lambda_exact = exact_lambda_mM(m, M)

    pi = 1.0 / (sigma_e ** 2)
    n_eff = float(effective_judgments(n, rho))
    Pi_base = pi * n_eff
    theo_Q = float(expected_funded_quality(Pi_base, m=m, M=M, q_bar=0.0, sigma_q=sigma_q, lambda_mM=lambda_exact))
    theo_prob_win = exact_prob_winner_funded(Pi_base, m=m, M=M, sigma_q=sigma_q)
    theo_max_q = exact_expected_max_funded_quality(Pi_base, m=m, M=M, q_bar=0.0, sigma_q=sigma_q)

    require(
        float(expected_funded_quality(1.5 * Pi_base, m=m, M=M, lambda_mM=lambda_exact)) > theo_Q,
        "Prop 2 dQ/dpi > 0 failed.",
    )
    require(
        float(expected_funded_quality(pi * effective_judgments(n + 5, rho), m=m, M=M, lambda_mM=lambda_exact)) > theo_Q,
        "Prop 2 dQ/dn > 0 failed.",
    )
    if rho + 0.15 < 1.0 and n >= 2:
        require(
            float(expected_funded_quality(pi * effective_judgments(n, rho + 0.15), m=m, M=M, lambda_mM=lambda_exact)) < theo_Q,
            "Prop 2 dQ/drho < 0 failed.",
        )

    batch_size = 10000
    q_mean_sum = 0.0
    q_mean_sq_sum = 0.0
    q_max_sum = 0.0
    q_max_sq_sum = 0.0
    win_hits = 0
    done = 0

    while done < n_sims:
        cur_b = min(batch_size, n_sims - done)
        q = rng.normal(0.0, sigma_q, size=(cur_b, M))
        eta = rng.normal(0.0, sigma_e, size=(cur_b, M))
        nu = rng.normal(0.0, sigma_e, size=(cur_b, n, M))
        s_bar = q + np.sqrt(rho) * eta + np.sqrt(1.0 - rho) * np.mean(nu, axis=1)

        top_m = np.argpartition(s_bar, -m, axis=1)[:, -m:]
        funded_q_batch = np.take_along_axis(q, top_m, axis=1)
        row_means = np.mean(funded_q_batch, axis=1)
        row_maxes = np.max(funded_q_batch, axis=1)
        q_mean_sum += float(np.sum(row_means))
        q_mean_sq_sum += float(np.sum(row_means ** 2))
        q_max_sum += float(np.sum(row_maxes))
        q_max_sq_sum += float(np.sum(row_maxes ** 2))
        best_team = np.argmax(q, axis=1)[:, None]
        win_hits += int(np.sum(np.any(top_m == best_team, axis=1)))
        done += cur_b

    require(done == n_sims, f"Processed {done} != {n_sims} samples in Prop 2 MC.")
    sim_Q = q_mean_sum / float(n_sims)
    sim_max_q = q_max_sum / float(n_sims)
    sim_prob_win = win_hits / float(n_sims)
    var_Q = max(0.0, (q_mean_sq_sum - float(n_sims) * (sim_Q ** 2)) / max(n_sims - 1, 1))
    se_Q = math.sqrt(var_Q / float(n_sims))
    var_max_q = max(0.0, (q_max_sq_sum - float(n_sims) * (sim_max_q ** 2)) / max(n_sims - 1, 1))
    se_max_q = math.sqrt(var_max_q / float(n_sims))
    se_prob_win = math.sqrt(max(theo_prob_win * (1.0 - theo_prob_win), 1e-6) / float(n_sims))

    Pi_grid = [0.5, 1.0, 2.0, 4.5, 10.25, 25.0]
    n_grid_pts = len(Pi_grid)
    wtm_win_hits = np.zeros(n_grid_pts, dtype=np.int64)
    wtm_max_sums = np.zeros(n_grid_pts, dtype=float)
    wtm_max_sq_sums = np.zeros(n_grid_pts, dtype=float)
    wtm_avg_sums = np.zeros(n_grid_pts, dtype=float)

    done = 0
    while done < n_sims:
        cur_b = min(batch_size, n_sims - done)
        q_crn = rng.normal(0.0, sigma_q, size=(cur_b, M))
        z_noise_crn = rng.normal(0.0, 1.0, size=(cur_b, M))
        best_idx_crn = np.argmax(q_crn, axis=1)[:, None]
        for g_idx, Pi_val in enumerate(Pi_grid):
            s_bar_pi = q_crn + z_noise_crn / np.sqrt(Pi_val)
            top_m_pi = np.argpartition(s_bar_pi, -m, axis=1)[:, -m:]
            funded_q = np.take_along_axis(q_crn, top_m_pi, axis=1)
            row_max_pi = np.max(funded_q, axis=1)
            wtm_win_hits[g_idx] += int(np.sum(np.any(top_m_pi == best_idx_crn, axis=1)))
            wtm_max_sums[g_idx] += float(np.sum(row_max_pi))
            wtm_max_sq_sums[g_idx] += float(np.sum(row_max_pi ** 2))
            wtm_avg_sums[g_idx] += float(np.sum(np.mean(funded_q, axis=1)))
        done += cur_b

    wtm_rows = []
    for g_idx, Pi_val in enumerate(Pi_grid):
        wtm_rows.append({
            "Pi": Pi_val,
            "Avg_Q_exact": float(expected_funded_quality(Pi_val, m=m, M=M, sigma_q=sigma_q, lambda_mM=lambda_exact)),
            "Avg_Q_mc": float(wtm_avg_sums[g_idx] / n_sims),
            "Prob_winner_funded_exact": exact_prob_winner_funded(Pi_val, m=m, M=M, sigma_q=sigma_q),
            "Prob_winner_funded_mc": float(wtm_win_hits[g_idx] / n_sims),
            "E_max_funded_q_exact": exact_expected_max_funded_quality(Pi_val, m=m, M=M, q_bar=0.0, sigma_q=sigma_q),
            "E_max_funded_q_mc": float(wtm_max_sums[g_idx] / n_sims),
        })

    wtm_df = pd.DataFrame(wtm_rows)
    tol_Q = max(0.006 * max(abs(theo_Q), 1e-6), 5.0 * se_Q)
    tol_max_q = max(0.006 * max(abs(theo_max_q), 1e-6), 5.0 * se_max_q + 0.004 * abs(theo_max_q))
    tol_prob = max(0.005, 5.0 * se_prob_win)
    require(abs(sim_Q - theo_Q) <= tol_Q, f"Prop 2 Q mismatch: {sim_Q} vs {theo_Q} (tol={tol_Q:.5f})")
    require(
        abs(sim_max_q - theo_max_q) <= tol_max_q,
        f"Prop 2 E[max q] mismatch: {sim_max_q} vs {theo_max_q} (tol={tol_max_q:.5f})",
    )
    require(
        abs(sim_prob_win - theo_prob_win) <= tol_prob,
        f"Prop 2 winner prob mismatch: {sim_prob_win} vs {theo_prob_win} (tol={tol_prob:.5f})",
    )
    for g_idx, row_w in enumerate(wtm_rows):
        ex_max_g = float(row_w["E_max_funded_q_exact"])
        mc_max_g = float(row_w["E_max_funded_q_mc"])
        var_g = max(0.0, (float(wtm_max_sq_sums[g_idx]) - float(n_sims) * (mc_max_g ** 2)) / max(n_sims - 1, 1))
        se_g = math.sqrt(var_g / float(n_sims))
        tol_g = max(0.006 * max(abs(ex_max_g), 1e-6), 5.0 * se_g + 0.004 * abs(ex_max_g))
        require(
            abs(mc_max_g - ex_max_g) <= tol_g,
            f"WTM E[max q] quadrature vs MC exceeded 5-SE tolerance at Pi={row_w['Pi']}: {mc_max_g} vs {ex_max_g}",
        )
        ex_prob_g = float(row_w["Prob_winner_funded_exact"])
        mc_prob_g = float(row_w["Prob_winner_funded_mc"])
        se_prob_g = math.sqrt(max(ex_prob_g * (1.0 - ex_prob_g), 1e-6) / float(n_sims))
        require(
            abs(mc_prob_g - ex_prob_g) <= max(0.005, 5.0 * se_prob_g),
            f"WTM Prob_winner_funded quadrature vs MC exceeded 5-SE tolerance at Pi={row_w['Pi']}: {mc_prob_g} vs {ex_prob_g}",
        )
    require(bool(np.all(np.diff(wtm_df["Prob_winner_funded_exact"]) > 0)), "WTM Prob_winner_funded_exact non-monotone.")
    require(bool(np.all(np.diff(wtm_df["E_max_funded_q_exact"]) > 0)), "WTM E_max_funded_q_exact non-monotone.")

    return {
        "Lambda_mM_exact": lambda_exact,
        "quadrature_convergence_audit": conv_audit,
        "n_eff_base": n_eff,
        "Pi_base": Pi_base,
        "r_Pi_base": float(correlation_r_Pi(Pi_base, sigma_q=sigma_q)),
        "Simulated_Q": sim_Q,
        "Theoretical_Q": theo_Q,
        "Rel_Error_Q_pct": abs(sim_Q - theo_Q) / max(abs(theo_Q), 1e-9) * 100.0,
        "Simulated_Prob_Winner": sim_prob_win,
        "Exact_Prob_Winner": theo_prob_win,
        "Simulated_Max_Funded_Q": sim_max_q,
        "Exact_Max_Funded_Q": theo_max_q,
        "wtm_table": wtm_df,
    }


def verify_prop3_and_corollary1(cfg: KingmakingConfig) -> dict:
    """
    Verifies Proposition 3 (numerical elasticities of n_eff and Q - q_bar,
    properties (i)-(iii), threshold F*) and Corollary 1.
    """
    alpha, rho, n_ref, F_ref = cfg.alpha, cfg.rho, cfg.n_ref, cfg.F_ref
    pi, sigma_q = cfg.pi_p, 1.0
    lam_mM = exact_lambda_mM(cfg.m_funded, cfg.M_candidates)
    h = 1e-6

    F_star = float(threshold_F_star(alpha, rho, n_ref=n_ref, F_ref=F_ref))
    max_eps_err = 0.0
    max_q_eps_err = 0.0
    for F_test in [1.5 * F_ref, 5.0 * F_ref, F_star, 2.2 * F_star]:
        n_val = float(kingmakers_n(F_test, alpha=alpha, n_ref=n_ref, F_ref=F_ref))
        ana_eps = float(elasticity_effective_judgments(n_val, rho, alpha=alpha))

        neff_hi = float(effective_judgments(kingmakers_n(F_test * np.exp(h), alpha, n_ref, F_ref), rho))
        neff_lo = float(effective_judgments(kingmakers_n(F_test * np.exp(-h), alpha, n_ref, F_ref), rho))
        num_eps = (np.log(neff_hi) - np.log(neff_lo)) / (2.0 * h)
        max_eps_err = max(max_eps_err, abs(ana_eps - num_eps))
        require(bool(np.isclose(ana_eps, num_eps, rtol=1e-7)), f"Elasticity mismatch at F={F_test}: {ana_eps} vs {num_eps}")

        ana_q_eps = float(elasticity_selection_gain(n_val, rho, pi=pi, sigma_q=sigma_q, alpha=alpha))
        Q_hi = float(expected_funded_quality(pi * neff_hi, m=cfg.m_funded, M=cfg.M_candidates, sigma_q=sigma_q, lambda_mM=lam_mM))
        Q_lo = float(expected_funded_quality(pi * neff_lo, m=cfg.m_funded, M=cfg.M_candidates, sigma_q=sigma_q, lambda_mM=lam_mM))
        num_q_eps = (np.log(Q_hi) - np.log(Q_lo)) / (2.0 * h)
        max_q_eps_err = max(max_q_eps_err, abs(ana_q_eps - num_q_eps))
        require(bool(np.isclose(ana_q_eps, num_q_eps, rtol=1e-7)), f"Selection elasticity mismatch at F={F_test}")

    F_max_n1 = float(F_ref * (n_ref ** (1.0 / alpha)))
    if F_max_n1 > F_ref * 1.05:
        F_grid = np.geomspace(F_ref, F_max_n1, 200)
        n_grid = kingmakers_n(F_grid, alpha=alpha, n_ref=n_ref, F_ref=F_ref)
        abs_eps = np.abs(elasticity_effective_judgments(n_grid, rho, alpha))
        require(bool(np.all(np.diff(abs_eps) > 0)), "Prop 3(i) |eps(F)| strict monotonicity failed.")
        require(bool(np.all(abs_eps <= alpha * (1.0 - rho) + 1e-11)), "Prop 3(i) |eps(F)| upper bound failed.")

    n_chk = float(cfg.n_core)
    h_rho = min(h, 0.25 * min(rho, 1.0 - rho))
    if h_rho > 1e-15:
        num_deps_drho = (
            abs(float(elasticity_effective_judgments(n_chk, rho + h_rho, alpha)))
            - abs(float(elasticity_effective_judgments(n_chk, rho - h_rho, alpha)))
        ) / (2.0 * h_rho)
        ana_deps_drho = -alpha * n_chk / ((1.0 + (n_chk - 1.0) * rho) ** 2)
        require(
            bool(np.isclose(num_deps_drho, ana_deps_drho, rtol=1e-6)) and num_deps_drho < 0.0,
            "Prop 3(ii) d|eps|/drho check failed.",
        )

    n_at_F_star = float(kingmakers_n(F_star, alpha=alpha, n_ref=n_ref, F_ref=F_ref))
    eps_at_F_star = abs(float(elasticity_effective_judgments(n_at_F_star, rho, alpha=alpha)))
    require(bool(np.isclose(n_at_F_star, 1.0 / rho, rtol=1e-12)), "n(F*) != 1/rho.")
    require(
        bool(np.isclose(eps_at_F_star, alpha * (1.0 - rho) / (2.0 - rho), rtol=1e-12)),
        "|eps(F*)| != alpha(1-rho)/(2-rho).",
    )

    ratio_rho0 = float(required_precision_ratio_few_vs_many(6, 60, 0.0))
    ratio_rho02 = float(required_precision_ratio_few_vs_many(6, 60, 0.2))
    ratio_rho05 = float(required_precision_ratio_few_vs_many(6, 60, 0.5))
    ratio_active_rho = float(required_precision_ratio_few_vs_many(6, 60, rho))
    num_dratio_drho = (
        float(required_precision_ratio_few_vs_many(6, 60, 0.2 + h))
        - float(required_precision_ratio_few_vs_many(6, 60, 0.2 - h))
    ) / (2.0 * h)
    ana_dratio_drho = (60.0 / 6.0) * (6.0 - 60.0) / ((1.0 + 59.0 * 0.2) ** 2)
    require(bool(np.isclose(num_dratio_drho, ana_dratio_drho, rtol=1e-8)) and num_dratio_drho < 0.0, "Cor 1 dratio/drho failed.")
    require(bool(np.isclose(ratio_rho0, 10.0)), "Cor 1 rho=0 ratio != 10.")
    require(bool(np.isclose(ratio_rho02, 1.5625)), "Cor 1 rho=0.2 ratio != 1.5625.")
    require(bool(np.isclose(ratio_rho05, 1.14754098, rtol=1e-6)), "Cor 1 rho=0.5 ratio mismatch.")

    F_star_paper_base = float(threshold_F_star(1.25, 0.20, n_ref=100.0, F_ref=100.0))
    F_star_syndicate = float(cfg.c_syndicate * cfg.gamma_syndicate * F_star)
    ceil_shares_active = {
        lbl: float(rho * float(effective_judgments(kingmakers_n(F_val, alpha=alpha, n_ref=n_ref, F_ref=F_ref), rho)))
        for lbl, F_val in (("$100m", 100.0), ("$300m", 300.0), ("$1bn", 1000.0), ("$2bn", 2000.0))
    }
    return {
        "F_star_paper_baseline_millions": F_star_paper_base,
        "F_star_baseline_millions": F_star_paper_base,
        "F_star_active_millions": F_star,
        "F_star_syndicate_active_millions": F_star_syndicate,
        "ceiling_shares_active": ceil_shares_active,
        "abs_eps_at_F_star": eps_at_F_star,
        "max_elasticity_num_diff_error": float(max_eps_err),
        "max_selection_elasticity_num_diff_error": float(max_q_eps_err),
        "corollary1_n6_vs_n60": {
            "rho=0.0": ratio_rho0,
            "rho=0.2": ratio_rho02,
            "rho=0.5": ratio_rho05,
            "active_rho": ratio_active_rho,
        },
    }


def verify_prop4_and_section4_calibration(cfg: KingmakingConfig, n_sims: int = 100000) -> dict:
    """
    Verifies Proposition 4 (beauty-contest fixed-point uniqueness, empirical
    signal correlation & precision, optimality of omega(r) under loss L_ij,
    and Section IV.A selection metrics at r=0, r=0.5, and active cfg.r_risk).
    """
    pi_y, pi_p = cfg.pi_y, cfg.pi_p
    q_bar, sigma_q = 0.0, 1.0
    n, M, m = int(cfg.n_core), int(cfg.M_candidates), int(cfg.m_funded)

    r_test = 0.5 if cfg.is_paper_model_params else (cfg.r_risk if cfg.r_risk > 0.05 else 0.5)
    pi_q = 1.0 / (sigma_q ** 2)
    Pi_0 = pi_q + pi_y + pi_p
    beta_y, beta_p, c_0 = pi_y / Pi_0, pi_p / Pi_0, pi_q * q_bar / Pi_0

    exact_coeffs = beauty_contest_linear_coeffs(pi_y, pi_p, r_test, q_bar=q_bar, sigma_q=sigma_q)
    # 1. Exact analytical fixed-point operator residual check across all 0 <= r_test < 1
    mult_fp = (1.0 - r_test) + r_test * exact_coeffs["v"]
    fp_res_k = abs(exact_coeffs["k_0"] - (r_test * exact_coeffs["k_0"] + mult_fp * c_0))
    fp_res_w = abs(exact_coeffs["w"] - (r_test * exact_coeffs["w"] + mult_fp * beta_y))
    fp_res_v = abs(exact_coeffs["v"] - (mult_fp * beta_p))
    require(max(fp_res_k, fp_res_w, fp_res_v) < 1e-13, "Prop 4 analytical fixed-point residual check failed.")

    # 2. Adaptive residual-driven contraction iteration check (handles r_test arbitrarily close to 1)
    k_init, w_init, v_init = 0.3, 0.1, 0.9
    k_iter, w_iter, v_iter = k_init, w_init, v_init
    if r_test <= 0.995:
        max_iters = min(30000, max(300, int(math.ceil(math.log(1e-14) / math.log(max(r_test, 1e-12)))) + 50))
        for _ in range(max_iters):
            mult = (1.0 - r_test) + r_test * v_iter
            k_iter = r_test * k_iter + mult * c_0
            w_iter = r_test * w_iter + mult * beta_y
            v_iter = mult * beta_p
            if max(
                abs(k_iter - exact_coeffs["k_0"]),
                abs(w_iter - exact_coeffs["w"]),
                abs(v_iter - exact_coeffs["v"]),
            ) < 1e-12:
                break
        require(bool(np.isclose(k_iter, exact_coeffs["k_0"], atol=1e-11)), "Prop 4 iterative k_0 failed.")
        require(bool(np.isclose(w_iter, exact_coeffs["w"], atol=1e-11)), "Prop 4 iterative w failed.")
        require(bool(np.isclose(v_iter, exact_coeffs["v"], atol=1e-11)), "Prop 4 iterative v failed.")
    else:
        for _ in range(300):
            mult = (1.0 - r_test) + r_test * v_iter
            k_iter = r_test * k_iter + mult * c_0
            w_iter = r_test * w_iter + mult * beta_y
            v_iter = mult * beta_p
        expected_k_decay = (r_test ** 300) * abs(k_init - exact_coeffs["k_0"])
        require(
            abs(k_iter - exact_coeffs["k_0"]) <= expected_k_decay * 1.001 + 1e-12,
            "Prop 4 high-r contraction rate check failed for k_0.",
        )
        require(bool(np.isclose(v_iter, exact_coeffs["v"], atol=1e-11)), "Prop 4 iterative v failed at high r.")

    rng = np.random.default_rng(cfg.seed + 123)
    n_loss_sims = 120000
    n_b_test = max(2, n)
    q_s = rng.normal(q_bar, sigma_q, size=n_loss_sims)
    zeta_s = rng.normal(0.0, 1.0 / np.sqrt(pi_y), size=n_loss_sims)
    xi_s = rng.normal(0.0, 1.0 / np.sqrt(pi_p), size=(n_loss_sims, n_b_test))
    y_s = q_s + zeta_s
    d_s = q_s[:, None] + xi_s

    om_test = exact_coeffs["omega"]
    e_norm = om_test * zeta_s[:, None] + (1.0 - om_test) * xi_s
    mc_pi_r = 1.0 / float(np.mean(e_norm[:, 0] ** 2))
    mc_rho_r = float(np.corrcoef(e_norm[:, 0], e_norm[:, 1])[0, 1])
    theo_pi_r = float(equilibrium_individual_precision(pi_y, pi_p, r_test))
    theo_rho_r = float(equilibrium_rho(pi_y, pi_p, r_test))
    require(abs(mc_pi_r - theo_pi_r) / max(theo_pi_r, 1e-6) < 0.02, "Prop 4 MC pi(r) mismatch.")
    require(abs(mc_rho_r - theo_rho_r) < 0.015, "Prop 4 MC rho(r) mismatch.")

    a_others = exact_coeffs["k_0"] + exact_coeffs["w"] * y_s[:, None] + exact_coeffs["v"] * d_s[:, 1:]
    A_bar_minus_1 = np.mean(a_others, axis=1)
    a_eq_1 = exact_coeffs["k_0"] + exact_coeffs["w"] * y_s + exact_coeffs["v"] * d_s[:, 0]
    loss_vec_eq = (1.0 - r_test) * (a_eq_1 - q_s) ** 2 + r_test * (a_eq_1 - A_bar_minus_1) ** 2
    loss_eq = float(np.mean(loss_vec_eq))

    for delta_omega in [-0.15, 0.15]:
        om_alt = float(np.clip(exact_coeffs["omega"] + delta_omega, 0.005, 0.995))
        if abs(om_alt - exact_coeffs["omega"]) < 1e-3:
            continue
        w_alt = exact_coeffs["lambda"] * om_alt
        v_alt = exact_coeffs["lambda"] * (1.0 - om_alt)
        a_alt_1 = exact_coeffs["k_0"] + w_alt * y_s + v_alt * d_s[:, 0]
        loss_vec_alt = (1.0 - r_test) * (a_alt_1 - q_s) ** 2 + r_test * (a_alt_1 - A_bar_minus_1) ** 2
        diff_vec = loss_vec_alt - loss_vec_eq
        se_diff = float(np.std(diff_vec) / np.sqrt(n_loss_sims))
        if cfg.is_paper_model_params:
            require(float(np.mean(loss_vec_alt)) > loss_eq, f"Beauty-contest equilibrium loss not minimal.")
        else:
            require(
                float(np.mean(diff_vec)) > -4.0 * se_diff - 1e-12,
                f"Beauty-contest equilibrium loss violated beyond MC sampling SE: diff={float(np.mean(diff_vec))}",
            )

    rho_r0 = float(equilibrium_rho(pi_y, pi_p, 0.0))
    rho_r05 = float(equilibrium_rho(pi_y, pi_p, 0.5))
    rho_r08 = float(equilibrium_rho(pi_y, pi_p, 0.8))
    rho_active = float(equilibrium_rho(pi_y, pi_p, cfg.r_risk))
    require(rho_r0 < rho_r05 < rho_r08, "Equilibrium rho(r) not strictly increasing in r.")

    Pi_r0 = float(precision_valuation(n, pi_y, pi_p, 0.0))
    Pi_r05 = float(precision_valuation(n, pi_y, pi_p, 0.5))
    Pi_active = float(precision_valuation(n, pi_y, pi_p, cfg.r_risk))
    Pi_eff = float(efficient_pooling_precision(n, pi_y, pi_p))
    if n >= 2:
        require(Pi_eff > Pi_r0 > Pi_r05, "Expected Pi_eff > Pi(r=0) > Pi(r=0.5) for n >= 2.")

    unfunded_r0_exact = 1.0 - exact_prob_winner_funded(Pi_r0, m=m, M=M, sigma_q=sigma_q)
    unfunded_eff_exact = 1.0 - exact_prob_winner_funded(Pi_eff, m=m, M=M, sigma_q=sigma_q)
    unfunded_r05_exact = 1.0 - exact_prob_winner_funded(Pi_r05, m=m, M=M, sigma_q=sigma_q)
    unfunded_active_exact = 1.0 - exact_prob_winner_funded(Pi_active, m=m, M=M, sigma_q=sigma_q)

    max_q_r0_exact = exact_expected_max_funded_quality(Pi_r0, m=m, M=M, sigma_q=sigma_q)
    max_q_eff_exact = exact_expected_max_funded_quality(Pi_eff, m=m, M=M, sigma_q=sigma_q)
    max_q_r05_exact = exact_expected_max_funded_quality(Pi_r05, m=m, M=M, sigma_q=sigma_q)

    batch_size = 10000
    miss_r0, miss_eff, miss_r05 = 0, 0, 0
    om_0 = float(beauty_contest_weight(pi_y, pi_p, 0.0))
    om_05 = float(beauty_contest_weight(pi_y, pi_p, 0.5))
    om_active = float(beauty_contest_weight(pi_y, pi_p, cfg.r_risk))
    om_eff = pi_y / (pi_y + n * pi_p)

    done = 0
    while done < n_sims:
        cur_b = min(batch_size, n_sims - done)
        q_b = rng.normal(0.0, sigma_q, size=(cur_b, M))
        y_b = q_b + rng.normal(0.0, 1.0 / np.sqrt(pi_y), size=(cur_b, M))
        d_mean_b = q_b + rng.normal(0.0, 1.0 / np.sqrt(n * pi_p), size=(cur_b, M))

        A_r0 = om_0 * y_b + (1.0 - om_0) * d_mean_b
        A_eff = om_eff * y_b + (1.0 - om_eff) * d_mean_b
        A_r05 = om_05 * y_b + (1.0 - om_05) * d_mean_b

        best_j = np.argmax(q_b, axis=1)[:, None]
        miss_r0 += int(np.sum(~np.any(np.argpartition(A_r0, -m, axis=1)[:, -m:] == best_j, axis=1)))
        miss_eff += int(np.sum(~np.any(np.argpartition(A_eff, -m, axis=1)[:, -m:] == best_j, axis=1)))
        miss_r05 += int(np.sum(~np.any(np.argpartition(A_r05, -m, axis=1)[:, -m:] == best_j, axis=1)))
        done += cur_b

    require(done == n_sims, f"Processed {done} != {n_sims} samples in Prop 4 MC.")
    lam_mM = exact_lambda_mM(m, M)
    Q_r0 = float(expected_funded_quality(Pi_r0, m=m, M=M, q_bar=0.0, sigma_q=sigma_q, lambda_mM=lam_mM))
    Q_eff = float(expected_funded_quality(Pi_eff, m=m, M=M, q_bar=0.0, sigma_q=sigma_q, lambda_mM=lam_mM))
    Q_r05 = float(expected_funded_quality(Pi_r05, m=m, M=M, q_bar=0.0, sigma_q=sigma_q, lambda_mM=lam_mM))
    quality_gap_pct = (1.0 - Q_r0 / Q_eff) * 100.0

    if cfg.is_paper_model_params:
        require(bool(np.isclose(rho_r0, 0.2)), "Baseline rho(0) != 0.2.")
        require(bool(np.isclose(rho_r05, 0.5)), "Baseline rho(0.5) != 0.5.")
        require(rho_r08 > 0.85, "Baseline rho(0.8) <= 0.85.")
        require(round(Pi_r0, 1) == 4.5, "Baseline Pi(10, r=0) != 4.5.")
        require(bool(np.isclose(Pi_eff, 10.25)), "Baseline Pi_eff(10) != 10.25.")
        require(round(Pi_r05, 1) == 2.0, "Baseline Pi(10, r=0.5) != 2.0.")
        require(round(unfunded_r0_exact * 100.0) == 12, "Baseline winner unfunded (r=0) != 12%.")
        require(round(unfunded_eff_exact * 100.0) == 4, "Baseline winner unfunded (eff) != 4%.")
        require(round(unfunded_r05_exact * 100.0) == 26, "Baseline winner unfunded (r=0.5) != 26%.")
        require(round(quality_gap_pct) == 5, "Baseline quality gap != 5%.")

    return {
        "active_r_risk": float(cfg.r_risk),
        "equilibrium_loss_r05": loss_eq,
        "mc_rho_r05": mc_rho_r,
        "mc_pi_r05": mc_pi_r,
        "rho_values": {"r=0.0": rho_r0, "r=0.5": rho_r05, "r=0.8": rho_r08, "active_r": rho_active},
        "omega_values": {"r=0.0": om_0, "r=0.5": om_05, "active_r": om_active, "efficient_n10": om_eff},
        "Pi_n10_r0": Pi_r0,
        "Pi_n10_active_r": Pi_active,
        "Pi_n10_eff": Pi_eff,
        "info_share_used_r0_pct": (Pi_r0 / Pi_eff) * 100.0,
        "Pi_n10_r05": Pi_r05,
        "Q_n10": {"r=0.0_avg_val": Q_r0, "efficient_pool": Q_eff, "r=0.5_avg_val": Q_r05},
        "max_funded_q_exact": {
            "r=0.0_avg_val": max_q_r0_exact,
            "efficient_pool": max_q_eff_exact,
            "r=0.5_avg_val": max_q_r05_exact,
        },
        "winner_unfunded_exact_pct": {
            "r=0.0_avg_val": unfunded_r0_exact * 100.0,
            "active_r_avg_val": unfunded_active_exact * 100.0,
            "efficient_pool": unfunded_eff_exact * 100.0,
            "r=0.5_avg_val": unfunded_r05_exact * 100.0,
        },
        "winner_unfunded_mc_pct": {
            "r=0.0_avg_val": (miss_r0 / float(n_sims)) * 100.0,
            "efficient_pool": (miss_eff / float(n_sims)) * 100.0,
            "r=0.5_avg_val": (miss_r05 / float(n_sims)) * 100.0,
        },
        "funded_set_avg_quality_gap_pct": quality_gap_pct,
    }


def verify_prop5_prop6_and_corollary2(cfg: KingmakingConfig) -> dict:
    """
    Verifies Proposition 5, Proposition 6, and Corollary 2 policy comparison,
    propagating cfg.pi_y, cfg.pi_p, cfg.r_risk, cfg.pilot_boost, cfg.alpha, cfg.n_ref, and cfg.n_core.
    """
    pi_y_base, pi_p_base, n_base = cfg.pi_y, cfg.pi_p, int(cfg.n_core)

    for r_val in [0.0, 0.3, 0.5, cfg.r_risk]:
        ceil_thresh = (1.0 - r_val) * pi_p_base
        for mult_y in [0.4, 1.0, 1.8, 3.2, 4.8]:
            test_pi_y = mult_y * pi_y_base
            h_y = max(1e-15, 1e-5 * test_pi_y)
            if abs(test_pi_y - ceil_thresh) > 1e-3 * max(test_pi_y, abs(ceil_thresh), 1e-12):
                dCeil_dpi_y = (
                    float(ceiling_precision(test_pi_y + h_y, pi_p_base, r_val))
                    - float(ceiling_precision(test_pi_y - h_y, pi_p_base, r_val))
                ) / (2.0 * h_y)
                require(
                    (dCeil_dpi_y < 0.0) == (test_pi_y < ceil_thresh),
                    f"Prop 5 ceiling sign mismatch at pi_y={test_pi_y}, r={r_val}",
                )

            for n_val in [1, 2, 3, 10, 50]:
                thresh = float(background_hurts_threshold(n_val, pi_p_base, r_val))
                if abs(test_pi_y - thresh) <= 1e-3 * max(test_pi_y, abs(thresh), 1e-12):
                    continue
                dPi_dpi_y = (
                    float(precision_valuation(n_val, test_pi_y + h_y, pi_p_base, r_val))
                    - float(precision_valuation(n_val, test_pi_y - h_y, pi_p_base, r_val))
                ) / (2.0 * h_y)
                require(
                    (dPi_dpi_y < 0.0) == (test_pi_y < thresh),
                    f"Prop 5 Eq. (13) sign mismatch at n={n_val}, pi_y={test_pi_y}, r={r_val}",
                )

    h_n = 1e-5 * float(n_base)
    h_n2 = 1e-4 * float(n_base)
    h_p = max(1e-15, 1e-5 * pi_p_base)
    for r_val in [0.0, 0.5, cfg.r_risk]:
        dPi_dn = (
            float(precision_valuation(n_base + h_n, pi_y_base, pi_p_base, r_val))
            - float(precision_valuation(n_base - h_n, pi_y_base, pi_p_base, r_val))
        ) / (2.0 * h_n)
        d2Pi_dn2 = (
            float(precision_valuation(n_base + h_n2, pi_y_base, pi_p_base, r_val))
            - 2.0 * float(precision_valuation(n_base, pi_y_base, pi_p_base, r_val))
            + float(precision_valuation(n_base - h_n2, pi_y_base, pi_p_base, r_val))
        ) / (h_n2 ** 2)
        dPi_dpi_p = (
            float(precision_valuation(n_base, pi_y_base, pi_p_base + h_p, r_val))
            - float(precision_valuation(n_base, pi_y_base, pi_p_base - h_p, r_val))
        ) / (2.0 * h_p)
        require(dPi_dn > 0.0 and d2Pi_dn2 < 0.0 and dPi_dpi_p > 0.0, "Prop 6 derivative signs failed.")
        require(
            bool(
                np.isclose(
                    float(ceiling_precision(pi_y_base, pi_p_base, r_val))
                    - float(precision_valuation(n_base, pi_y_base, pi_p_base, r_val)),
                    float(headcount_gain_bound(n_base, pi_y_base, pi_p_base, r_val)),
                    rtol=1e-11,
                )
            ),
            "Prop 6(i) headcount bound mismatch.",
        )

    delta_r0 = required_pilot_delta(n_base, pi_y_base, pi_p_base, 0.0)
    delta_r05 = required_pilot_delta(n_base, pi_y_base, pi_p_base, 0.5)
    delta_active_r = required_pilot_delta(n_base, pi_y_base, pi_p_base, cfg.r_risk)

    deltas_by_n = [required_pilot_delta(nv, pi_y_base, pi_p_base, cfg.r_risk) for nv in [5, 10, 25, 100, 1000]]
    require(bool(np.all(np.diff(deltas_by_n) < 0.0)), "Delta*(n) not strictly decreasing in n.")

    ceil_r0_base = float(ceiling_precision(pi_y_base, pi_p_base, 0.0))
    ceil_r0_double_bg = float(ceiling_precision(2.0 * pi_y_base, pi_p_base, 0.0))
    ceil_r05_base = float(ceiling_precision(pi_y_base, pi_p_base, 0.5))
    ceil_r05_double_bg = float(ceiling_precision(2.0 * pi_y_base, pi_p_base, 0.5))

    if cfg.is_paper_model_params:
        require(round((delta_r0 / pi_p_base) * 100.0) == 29, "Baseline Delta*(10, r=0) != 29%.")
        require(round((delta_r05 / pi_p_base) * 100.0) == 8, "Baseline Delta*(10, r=0.5) != 8%.")
        require(bool(np.isclose(ceil_r0_base, 6.25)) and bool(np.isclose(ceil_r0_double_bg, 4.50)), "Baseline r=0 ceilings mismatch.")
        require(bool(np.isclose(ceil_r05_base, 2.25)) and bool(np.isclose(ceil_r05_double_bg, 2.00)), "Baseline r=0.5 ceilings mismatch.")

    # Corollary 2: Policy instrument comparison at active config (n = cfg.n_core, r = cfg.r_risk, pilot_boost = cfg.pilot_boost)
    F_ncore = float(cfg.F_ref * (cfg.n_ref / float(n_base)) ** (1.0 / cfg.alpha))
    n_start = float(kingmakers_n(F_ncore, alpha=cfg.alpha, n_ref=cfg.n_ref, F_ref=cfg.F_ref))
    lam_mM = exact_lambda_mM(cfg.m_funded, cfg.M_candidates)
    r_pol = float(cfg.r_risk)
    pilot_delta_abs = float(cfg.pilot_boost) * pi_p_base

    def build_row(label: str, Pi_val: float, ceil_val: float) -> dict:
        return {
            "Policy Instrument": label,
            "Pi(n)": float(Pi_val),
            "Ceiling Pi_bar": float(ceil_val),
            "Selection Gain (Q - q_bar)": float(expected_funded_quality(Pi_val, m=cfg.m_funded, M=cfg.M_candidates, lambda_mM=lam_mM)),
            "Winner Unfunded (%)": (1.0 - exact_prob_winner_funded(Pi_val, m=cfg.m_funded, M=cfg.M_candidates)) * 100.0,
        }

    n_synd = float(
        kingmakers_n(F_ncore, alpha=cfg.alpha, n_ref=cfg.n_ref, F_ref=cfg.F_ref, c=cfg.c_syndicate, gamma=cfg.gamma_syndicate)
    )
    n_sub50 = float(kingmakers_n(0.5 * F_ncore, alpha=cfg.alpha, n_ref=cfg.n_ref, F_ref=cfg.F_ref))

    Pi_status_quo = float(precision_valuation(n_start, pi_y_base, pi_p_base, r_pol))
    Pi_inst_a_synd = float(precision_valuation(n_synd, pi_y_base, pi_p_base, r_pol))
    Pi_inst_b_subsidy_50pct = float(precision_valuation(n_sub50, pi_y_base, pi_p_base, r_pol))
    Pi_inst_ab_ceiling = float(ceiling_precision(pi_y_base, pi_p_base, r_pol))
    Pi_inst_c_pilot = float(precision_valuation(n_start, pi_y_base, pi_p_base + pilot_delta_abs, r_pol))
    Pi_inst_c_ceiling = float(ceiling_precision(pi_y_base, pi_p_base + pilot_delta_abs, r_pol))
    Pi_inst_d_public_eval_2x = float(precision_valuation(n_start, 2.0 * pi_y_base, pi_p_base, r_pol))
    Pi_inst_d_ceiling = float(ceiling_precision(2.0 * pi_y_base, pi_p_base, r_pol))

    require(Pi_inst_a_synd < Pi_inst_ab_ceiling, "Syndication cannot exceed baseline ceiling.")
    require(Pi_inst_b_subsidy_50pct < Pi_inst_ab_ceiling, "Subsidy cannot exceed baseline ceiling.")
    require(Pi_inst_c_ceiling > Pi_inst_ab_ceiling, "Pilot must strictly raise ceiling Pi_bar.")
    if pilot_delta_abs > delta_active_r:
        require(Pi_inst_c_pilot > Pi_inst_ab_ceiling, "Pilot boost > Delta* must beat infinite headcount.")
    if cfg.is_paper_model_params:
        require(
            Pi_inst_d_public_eval_2x < Pi_status_quo and Pi_inst_d_ceiling < Pi_inst_ab_ceiling,
            "Baseline 2x public background must hurt precision and ceiling.",
        )

    r_lbl = f"{r_pol:g}"
    boost_pct_lbl = f"{cfg.pilot_boost * 100.0:.0f}%"
    c_lbl = f"{cfg.c_syndicate:g}"
    g_lbl = f"{cfg.gamma_syndicate:g}"
    policy_df = pd.DataFrame([
        build_row(f"Status quo (n={n_base}, F=${F_ncore:.0f}m, r={r_lbl})", Pi_status_quo, Pi_inst_ab_ceiling),
        build_row(f"(a) Syndication of {c_lbl} (gamma={g_lbl} -> n={n_synd:.1f})", Pi_inst_a_synd, Pi_inst_ab_ceiling),
        build_row(f"(b) 50% full-scale compute subsidy (n={n_sub50:.1f})", Pi_inst_b_subsidy_50pct, Pi_inst_ab_ceiling),
        build_row("Upper bound on any (a)/(b) expansion (n -> inf)", Pi_inst_ab_ceiling, Pi_inst_ab_ceiling),
        build_row(f"(c) Pilot research compute (pi_p +{boost_pct_lbl}, n={n_base})", Pi_inst_c_pilot, Pi_inst_c_ceiling),
        build_row("(d) Public leaderboard / sharper background (pi_y x2)", Pi_inst_d_public_eval_2x, Pi_inst_d_ceiling),
    ])

    return {
        "required_pilot_pct_n10_r0": (delta_r0 / pi_p_base) * 100.0,
        "required_pilot_pct_n10_r05": (delta_r05 / pi_p_base) * 100.0,
        "required_pilot_pct_active_config": (delta_active_r / pi_p_base) * 100.0,
        "F_ncore_millions": F_ncore,
        "ceilings_r0_base_vs_2x_bg": (ceil_r0_base, ceil_r0_double_bg),
        "ceilings_r05_base_vs_2x_bg": (ceil_r05_base, ceil_r05_double_bg),
        "policy_table": policy_df,
    }


def verify_section7_extensions(cfg: KingmakingConfig, n_sims: int = 40000) -> dict:
    """Quantitative checks of Section VII mechanisms with dynamic precision (no hardcoded 4.4643)."""
    n = int(cfg.n_core)
    rho_0 = float(equilibrium_rho(cfg.pi_y, cfg.pi_p, 0.0))
    rho_05 = float(equilibrium_rho(cfg.pi_y, cfg.pi_p, 0.5))
    bg_err_share_r0 = (n * rho_0) / (1.0 + (n - 1.0) * rho_0)
    bg_err_share_r05 = (n * rho_05) / (1.0 + (n - 1.0) * rho_05)
    if n >= 2:
        require(bg_err_share_r05 > bg_err_share_r0, "Background error share must rise with r.")

    n_fin = float(kingmakers_n(1000.0, alpha=cfg.alpha, n_ref=cfg.n_ref, F_ref=cfg.F_ref))
    n_with_strat = n_fin + 3.0
    delta_n = 3.0
    delta_neff = float(effective_judgments(n_with_strat, cfg.rho) - effective_judgments(n_fin, cfg.rho))
    require(delta_neff < delta_n, "Strategic entrants must add fewer effective judgments than raw headcount.")
    if cfg.is_paper_model_params:
        require(delta_neff < 0.20 * delta_n, "Baseline strategic entrants delta_neff >= 0.20 * delta_n.")

    n_1000 = float(kingmakers_n(1000.0, alpha=cfg.alpha, n_ref=cfg.n_ref, F_ref=cfg.F_ref))
    n_250 = float(kingmakers_n(250.0, alpha=cfg.alpha, n_ref=cfg.n_ref, F_ref=cfg.F_ref))
    neff_1000 = float(effective_judgments(n_1000, cfg.rho))
    neff_250 = float(effective_judgments(n_250, cfg.rho))
    n_mult_algo = n_250 / n_1000
    neff_mult_algo = neff_250 / neff_1000
    require(n_mult_algo > neff_mult_algo > 1.0, "Algorithmic 4x cost drop must expand n faster than n_eff.")

    rho_cohort0 = float(equilibrium_rho(cfg.pi_y, cfg.pi_p, cfg.r_risk))
    rho_cohort1 = float(equilibrium_rho(2.0 * cfg.pi_y, cfg.pi_p, cfg.r_risk))
    rho_cohort2 = float(equilibrium_rho(3.0 * cfg.pi_y, cfg.pi_p, cfg.r_risk))
    require(rho_cohort0 < rho_cohort1 < rho_cohort2, "Spawning cohorts must increase rho_t.")

    lam_mM = exact_lambda_mM(cfg.m_funded, cfg.M_candidates)
    Pi_no_pilot = float(precision_valuation(n, cfg.pi_y, cfg.pi_p, cfg.r_risk))
    Pi_with_pilot = float(precision_valuation(n, cfg.pi_y, cfg.pi_p * (1.0 + cfg.pilot_boost), cfg.r_risk))
    Q_no_pilot = float(expected_funded_quality(Pi_no_pilot, m=cfg.m_funded, M=cfg.M_candidates, lambda_mM=lam_mM))
    Q_with_pilot = float(expected_funded_quality(Pi_with_pilot, m=cfg.m_funded, M=cfg.M_candidates, lambda_mM=lam_mM))
    max_tolerable_preemption_loss_pct = (1.0 - Q_no_pilot / Q_with_pilot) * 100.0
    require(max_tolerable_preemption_loss_pct > 0.0, "Pilot must yield positive breakeven preemption margin.")

    rng = np.random.default_rng(cfg.seed + 2027)
    M_tot = int(cfg.M_candidates)
    m_f = int(cfg.m_funded)
    batch_size = 5000

    app_hits = 0
    true_bg_hits = 0
    cons_hits = 0
    div_hits = 0
    M_A = M_tot // 2
    M_B = M_tot - M_A
    cat_bias_row = np.concatenate([np.full((1, M_A), float(cfg.theta_cat_bias)), np.zeros((1, M_B))], axis=1)

    done = 0
    while done < n_sims:
        cur_b = min(batch_size, n_sims - done)
        q_draw = rng.normal(0.0, 1.0, size=(cur_b, M_tot))
        y_only = q_draw + rng.normal(0.0, 1.0 / np.sqrt(cfg.pi_y), size=(cur_b, M_tot))
        funded_mask = np.zeros((cur_b, M_tot), dtype=bool)
        top_bg = np.argpartition(y_only, -m_f, axis=1)[:, -m_f:]
        np.put_along_axis(funded_mask, top_bg, True, axis=1)
        ex_post_val = q_draw + float(cfg.funding_boost_sigma) * funded_mask
        app_hits += int(np.sum(np.any(top_bg == np.argmax(ex_post_val, axis=1)[:, None], axis=1)))
        true_bg_hits += int(np.sum(np.any(top_bg == np.argmax(q_draw, axis=1)[:, None], axis=1)))

        q_A = rng.normal(0.0, 1.0, size=(cur_b, M_A))
        q_B = rng.normal(float(cfg.alt_paradigm_edge), 1.0, size=(cur_b, M_B))
        q_all = np.concatenate([q_A, q_B], axis=1)
        best_team = np.argmax(q_all, axis=1)[:, None]
        noise_sd = 1.0 / np.sqrt(max(Pi_no_pilot, 1e-9))
        noise_crn = rng.normal(0.0, noise_sd, size=(cur_b, M_tot))
        top_m_consensus = np.argpartition(q_all + cat_bias_row + noise_crn, -m_f, axis=1)[:, -m_f:]
        top_m_diverse = np.argpartition(q_all + noise_crn, -m_f, axis=1)[:, -m_f:]
        cons_hits += int(np.sum(np.any(top_m_consensus == best_team, axis=1)))
        div_hits += int(np.sum(np.any(top_m_diverse == best_team, axis=1)))
        done += cur_b

    apparent_win_rate = app_hits / float(n_sims)
    true_win_rate_bg_only = true_bg_hits / float(n_sims)
    win_funded_consensus = cons_hits / float(n_sims)
    win_funded_diverse = div_hits / float(n_sims)

    # Domain-wide directional invariants (hold for all valid precisions, risk weights, and non-negative edges)
    require(
        apparent_win_rate >= true_win_rate_bg_only - 1e-9,
        "Ex-post +1 sigma funding boost cannot reduce apparent winner frequency.",
    )
    if cfg.theta_cat_bias > 0.0 and cfg.alt_paradigm_edge >= 0.0:
        require(
            win_funded_diverse >= win_funded_consensus - 0.015,
            "Unbiased diverse outsiders underperformed biased consensus beyond MC noise.",
        )

    # Published-baseline quantitative regression thresholds (reported as scenario diagnostics otherwise)
    if cfg.is_paper_model_params:
        require(
            apparent_win_rate > true_win_rate_bg_only + 0.15,
            "Baseline self-fulfilling boost failed to raise apparent hit rate by >15pp.",
        )
        require(
            win_funded_diverse > win_funded_consensus + 0.10,
            "Baseline diverse outsiders failed to outperform biased consensus by >10pp.",
        )

    return {
        "theta_cat_bias_used": float(cfg.theta_cat_bias),
        "alt_paradigm_edge_used": float(cfg.alt_paradigm_edge),
        "apparent_vs_true_gain_pp": (apparent_win_rate - true_win_rate_bg_only) * 100.0,
        "diverse_vs_biased_gain_pp": (win_funded_diverse - win_funded_consensus) * 100.0,
        "bg_error_variance_share_n10_r0_pct": bg_err_share_r0 * 100.0,
        "bg_error_variance_share_n10_r05_pct": bg_err_share_r05 * 100.0,
        "strategic_3_investors_at_1bn_delta_n": delta_n,
        "strategic_3_investors_at_1bn_delta_neff": float(delta_neff),
        "algo_4x_cost_drop_n_mult": float(n_mult_algo),
        "algo_4x_cost_drop_neff_mult": float(neff_mult_algo),
        "spawning_rho_cohorts_r0": [float(rho_cohort0), float(rho_cohort1), float(rho_cohort2)],
        "pilot_speed_preemption_breakeven_pct": float(max_tolerable_preemption_loss_pct),
        "self_fulfilling_true_vs_apparent_win_pct": [true_win_rate_bg_only * 100.0, apparent_win_rate * 100.0],
        "wrong_consensus_winner_funded_pct": win_funded_consensus * 100.0,
        "diverse_outsiders_winner_funded_pct": win_funded_diverse * 100.0,
    }


def main() -> None:
    cfg = KingmakingConfig.from_env_or_defaults()
    with stage_execution_guard(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        print("=" * 78)
        print(f"1. PARETO TAIL CALIBRATION & PROPOSITION 1 [mode={cfg.mode}, alpha={cfg.alpha}]")
        print("=" * 78)
        p1 = verify_pareto_calibration_and_prop1(cfg)
        print(f"NVCA 2025 Lorenz (top 10/585 = 32.9%)       -> alpha = {p1['alpha_2025_NVCA']:.4f} (paper: 1.38)")
        print(f"PitchBook/NVCA Q1 2026 Lorenz (5/172=73.1%) -> alpha = {p1['alpha_2026Q1_PitchBook']:.4f} (paper: 1.10)")
        print(
            f"NVCA 2021 Lorenz (13.0% share)              -> N=1621: {p1['alpha_2021_NVCA_N1621']:.4f} | "
            f"fixed N=585: {p1['alpha_2021_NVCA']:.4f}"
        )

        print("\n" + "=" * 78)
        print("2. LEMMA 1 (SUFFICIENCY & CEILING) & SECTION I.D ALLOCATION RULES")
        print("=" * 78)
        l1 = verify_lemma1_and_allocation_rules(cfg)
        print(f"Error variance Var(s_bar - q): MC = {l1['mc_error_var']:.5f}, Exact = {l1['theo_error_var']:.5f}")

        print("\n" + "=" * 78)
        print("3. PROPOSITION 2 & APPENDIX A WINNER-TAKES-MOST YARDSTICKS (QUAD + MC)")
        print("=" * 78)
        p2 = verify_prop2_and_winner_takes_most(cfg)
        print(f"Quadrature Lambda_{{m,M}}                   = {p2['Lambda_mM_exact']:.6f}")
        print(f"Expected quality Q: Exact = {p2['Theoretical_Q']:.5f}, MC = {p2['Simulated_Q']:.5f}")

        print("\n" + "=" * 78)
        print("4. PROPOSITION 3, COROLLARY 1, TABLE I & TABLE BI")
        print("=" * 78)
        p3 = verify_prop3_and_corollary1(cfg)
        print(f"Active threshold F* (alpha={cfg.alpha}, rho={cfg.rho}, n_ref={cfg.n_ref}): ${p3['F_star_active_millions']:.2f}m")

        t1 = compute_table_1(
            n_ref=cfg.n_ref,
            rho=cfg.rho,
            F_ref=cfg.F_ref,
            extra_alpha=(None if cfg.is_paper_model_params else cfg.alpha),
        )
        t1.to_csv(os.path.join(OUTPUT_DIR, "table1_calibration.csv"), index=False)
        print(t1.to_string(index=False))

        t_bi = compute_table_BI(F_ref=cfg.F_ref)
        t_bi.to_csv(os.path.join(OUTPUT_DIR, "table_BI_thresholds.csv"), index=False)

        print("\n" + "=" * 78)
        print("5. PROPOSITION 4: BEAUTY CONTEST & SECTION IV.A YARDSTICKS")
        print("=" * 78)
        p4 = verify_prop4_and_section4_calibration(cfg)
        print(
            f"Ranking precision (n={cfg.n_core}): r=0 -> {p4['Pi_n10_r0']:.2f}, "
            f"active r={cfg.r_risk} -> {p4['Pi_n10_active_r']:.2f}, Efficient = {p4['Pi_n10_eff']:.2f}"
        )

        print("\n" + "=" * 78)
        print("6. PROPOSITIONS 5 & 6 AND COROLLARY 2 (EVIDENCE VS. HEADCOUNT & POLICY)")
        print("=" * 78)
        p6 = verify_prop5_prop6_and_corollary2(cfg)
        print(p6["policy_table"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

        print("\n" + "=" * 78)
        print("7. SECTION VII MECHANISM CHECKS")
        print("=" * 78)
        s7 = verify_section7_extensions(cfg)
        print(
            f"Category-level wrong consensus (+{cfg.theta_cat_bias:g} sigma bias): "
            f"winner funded {s7['wrong_consensus_winner_funded_pct']:.1f}% vs "
            f"{s7['diverse_outsiders_winner_funded_pct']:.1f}% (diverse outsiders)"
        )

        p2_serializable = {k: v for k, v in p2.items() if k != "wtm_table"}
        p2_serializable["wtm_records"] = p2["wtm_table"].to_dict(orient="records")
        p6_serializable = {
            "required_pilot_pct_n10_r0": p6["required_pilot_pct_n10_r0"],
            "required_pilot_pct_n10_r05": p6["required_pilot_pct_n10_r05"],
            "required_pilot_pct_active_config": p6["required_pilot_pct_active_config"],
            "F_ncore_millions": p6["F_ncore_millions"],
            "ceilings_r0_base_vs_2x_bg": list(p6["ceilings_r0_base_vs_2x_bg"]),
            "ceilings_r05_base_vs_2x_bg": list(p6["ceilings_r05_base_vs_2x_bg"]),
            "policy_records": p6["policy_table"].to_dict(orient="records"),
        }
        save_results_manifest(
            {
                "mode": cfg.mode,
                "is_paper_baseline": cfg.is_paper_baseline,
                "is_paper_model_params": cfg.is_paper_model_params,
                "is_exact_replication_seed": cfg.is_exact_replication_seed,
                "active_config": cfg.to_dict(),
                "pareto_and_prop1": p1,
                "lemma1_and_rules": l1,
                "prop2_and_wtm": p2_serializable,
                "prop3_and_cor1": p3,
                "table1_records": t1.to_dict(orient="records"),
                "table_BI_records": t_bi.to_dict(orient="records"),
                "prop4_and_sec4": p4,
                "prop5_prop6_cor2": p6_serializable,
                "section7_extensions": s7,
            },
            expected_config=cfg,
        )
        print(f"\nSaved structured replication manifest to: {RESULTS_JSON_PATH}")
        print("All Propositions 1-6, Lemma 1, Corollaries 1-2, and Section VII checks verified!")


if __name__ == "__main__":
    main()
