"""
Script 1: Complete Verification of Propositions 1 to 6, Lemma 1, Corollaries 1 to 2,
          Winner-Takes-Most Yardsticks, Section VII Extensions, and Calibration (Tables I & BI)
Paper: "Kingmaking: How Venture Capitalists Pick Artificial Intelligence Winners"
       Marta Zava (SDA Bocconi School of Management, November 2026)

Replicates and validates every equation, proposition, lemma, corollary, proof derivative,
in-text quantitative claim, and calibration table in Sections I-V, Section VII, and
Appendices A-B via exact quadrature, closed-form algebra, numerical differentiation,
and Monte Carlo simulation. Exports structured results to outputs/replication_results.json
for automated PDF generation.
"""

import os
import numpy as np
import pandas as pd

from kingmaking.core import (
    BASE_DIR,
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
    required_pilot_delta_closed_form,
    required_precision_ratio_few_vs_many,
    save_results_manifest,
    threshold_F_star,
)
from kingmaking.quadrature import (
    exact_expected_max_funded_quality,
    exact_lambda_mM,
    exact_prob_winner_funded,
)


# =============================================================================
# Monte Carlo, Quadrature & Finite-Difference Verification Suites
# =============================================================================

def verify_pareto_calibration_and_prop1(seed=2026):
    """
    Verifies Appendix B Pareto Lorenz calibration and Proposition 1 (solo &
    syndicated schedules, elasticities, capital inflow elasticity, and tail-fattening sign).
    """
    alpha_2025 = pareto_alpha_from_top_share(p=10.0 / 585.0, share=0.329)
    alpha_2026q1 = pareto_alpha_from_top_share(p=5.0 / 172.0, share=0.731)
    alpha_2021 = pareto_alpha_from_top_share(p=10.0 / 585.0, share=0.13)

    # Verify Lorenz round-trip consistency
    assert np.isclose(pareto_lorenz_top_share(10.0 / 585.0, alpha_2025), 0.329, rtol=1e-12)
    assert np.isclose(pareto_lorenz_top_share(5.0 / 172.0, alpha_2026q1), 0.731, rtol=1e-12)

    drop_11 = 1.0 - 2.0 ** (-1.10)
    drop_125 = 1.0 - 2.0 ** (-1.25)
    drop_14 = 1.0 - 2.0 ** (-1.40)
    synd_mult = (5.0 * 0.70) ** 1.25

    rng = np.random.default_rng(seed)
    N, alpha, k_min, kappa = 1000, 1.25, 250.0, 0.20
    c_syn, gamma_syn = 5, 0.70
    F_test = 300.0
    n_trials = 40000

    u_draws = rng.uniform(size=(n_trials, N))
    K_draws = k_min * (u_draws ** (-1.0 / alpha))

    mc_solo = float(np.mean(np.sum(kappa * K_draws >= F_test, axis=1)))
    ana_solo = kingmakers_exact(F_test, N, kappa, k_min, alpha)

    mc_syn = float(np.mean(np.sum(kappa * c_syn * gamma_syn * K_draws >= F_test, axis=1)))
    ana_syn = kingmakers_exact(F_test, N, kappa, k_min, alpha, c=c_syn, gamma=gamma_syn)

    # Numerical elasticities: w.r.t. F (-alpha), w.r.t. proportional capital scale k_min (+alpha),
    # and tail-fattening derivative d ln n / d alpha = -ln(F / (kappa * k_min)) < 0
    h = 1e-5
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
        np.log(kingmakers_exact(F_test, N, kappa, k_min, alpha + h))
        - np.log(kingmakers_exact(F_test, N, kappa, k_min, alpha - h))
    ) / (2.0 * h)
    exact_dlnn_dalpha = -np.log(F_test / (kappa * k_min))

    assert round(alpha_2025, 2) == 1.38
    assert round(alpha_2026q1, 2) == 1.10
    assert abs(mc_solo - ana_solo) / ana_solo < 0.01
    assert abs(mc_syn - ana_syn) / ana_syn < 0.01
    assert np.isclose(ana_syn / ana_solo, synd_mult)
    assert np.isclose(num_elast_solo, -alpha, rtol=1e-8)
    assert np.isclose(num_elast_syn, -alpha, rtol=1e-8)
    assert np.isclose(num_inflow_elast, alpha, rtol=1e-8)
    assert np.isclose(num_dlnn_dalpha, exact_dlnn_dalpha, rtol=1e-8) and num_dlnn_dalpha < 0.0

    return {
        "alpha_2025_NVCA": alpha_2025,
        "alpha_2026Q1_PitchBook": alpha_2026q1,
        "alpha_2021_NVCA": alpha_2021,
        "doubling_loss_pct_alpha110": drop_11 * 100.0,
        "doubling_loss_pct_alpha125": drop_125 * 100.0,
        "doubling_loss_pct_alpha140": drop_14 * 100.0,
        "syndicate_5_gamma07_multiplier": synd_mult,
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


def verify_lemma1_and_allocation_rules(seed=42, n_sims=80000):
    """
    Verifies Lemma 1 (variance of average error, GLS sufficiency of s_bar_j,
    n=200 ceiling example) and Section I.D (average judgment strictly beats
    acting on a single lead investor or on the most optimistic allocator).
    """
    rng = np.random.default_rng(seed)
    n, rho, sigma_e = 10, 0.2, 1.0
    M, m, sigma_q = 50, 5, 1.0

    Sigma = (sigma_e ** 2) * ((1.0 - rho) * np.eye(n) + rho * np.ones((n, n)))
    ones = np.ones(n)
    gls_weights = np.linalg.solve(Sigma, ones)
    gls_weights /= np.sum(gls_weights)
    max_gls_diff = float(np.max(np.abs(gls_weights - 1.0 / n)))
    assert max_gls_diff < 1e-14

    batch_size = 10000
    n_batches = n_sims // batch_size
    err_sq_sum = 0.0
    q_avg_rule, q_single_rule, q_max_rule = [], [], []

    for _ in range(n_batches):
        q = rng.normal(0.0, sigma_q, size=(batch_size, M))
        eta = rng.normal(0.0, sigma_e, size=(batch_size, M))
        nu = rng.normal(0.0, sigma_e, size=(batch_size, n, M))
        s = q[:, None, :] + np.sqrt(rho) * eta[:, None, :] + np.sqrt(1.0 - rho) * nu

        s_bar = np.mean(s, axis=1)
        s_single = s[:, 0, :]
        s_max = np.max(s, axis=1)

        err_sq_sum += float(np.sum((s_bar - q) ** 2))

        idx_avg = np.argpartition(s_bar, -m, axis=1)[:, -m:]
        idx_single = np.argpartition(s_single, -m, axis=1)[:, -m:]
        idx_max = np.argpartition(s_max, -m, axis=1)[:, -m:]

        q_avg_rule.append(np.mean(np.take_along_axis(q, idx_avg, axis=1)))
        q_single_rule.append(np.mean(np.take_along_axis(q, idx_single, axis=1)))
        q_max_rule.append(np.mean(np.take_along_axis(q, idx_max, axis=1)))

    mc_var = err_sq_sum / (n_sims * M)
    theo_var = (sigma_e ** 2) / effective_judgments(n, rho)
    neff_200 = effective_judgments(200, 0.2)

    Q_avg = float(np.mean(q_avg_rule))
    Q_single = float(np.mean(q_single_rule))
    Q_max = float(np.mean(q_max_rule))

    assert abs(mc_var - theo_var) / theo_var < 0.01
    assert neff_200 < 5.0 and np.isclose(neff_200, 200.0 / 40.8)
    assert Q_avg > Q_max > Q_single

    return {
        "max_gls_weight_deviation": max_gls_diff,
        "mc_error_var": mc_var,
        "theo_error_var": theo_var,
        "neff_n200_rho02": neff_200,
        "Q_average_judgment": Q_avg,
        "Q_most_optimistic_lead": Q_max,
        "Q_single_lead": Q_single,
    }


def verify_prop2_and_winner_takes_most(M=100, m=5, n=10, rho=0.2, sigma_q=1.0, sigma_e=1.0,
                                       n_sims=100000, seed=42):
    """
    Verifies Proposition 2 (expected quality Q against exact quadrature Lambda_{m,M},
    plus monotonicity in pi, n, rho) and Appendix A Winner-Takes-Most yardsticks
    (exact quadrature vs Monte Carlo and strict monotonicity of BOTH
    Pr(highest-q team funded) and E[max funded q] in market precision Pi).
    """
    rng = np.random.default_rng(seed)
    lambda_exact = exact_lambda_mM(m, M)

    pi = 1.0 / (sigma_e ** 2)
    n_eff = effective_judgments(n, rho)
    Pi_base = pi * n_eff
    theo_Q = expected_funded_quality(Pi_base, m=m, M=M, q_bar=0.0, sigma_q=sigma_q, lambda_mM=lambda_exact)
    theo_prob_win = exact_prob_winner_funded(Pi_base, m=m, M=M, sigma_q=sigma_q)
    theo_max_q = exact_expected_max_funded_quality(Pi_base, m=m, M=M, q_bar=0.0, sigma_q=sigma_q)

    # Comparative statics signs of Q(pi, n, rho)
    assert expected_funded_quality(1.5 * n_eff, lambda_mM=lambda_exact) > theo_Q
    assert expected_funded_quality(pi * effective_judgments(n + 5, rho), lambda_mM=lambda_exact) > theo_Q
    assert expected_funded_quality(pi * effective_judgments(n, 0.4), lambda_mM=lambda_exact) < theo_Q

    batch_size = 10000
    n_batches = n_sims // batch_size
    q_funded_means, q_funded_maxes = [], []
    win_hits = 0

    for _ in range(n_batches):
        q = rng.normal(0.0, sigma_q, size=(batch_size, M))
        eta = rng.normal(0.0, sigma_e, size=(batch_size, M))
        nu = rng.normal(0.0, sigma_e, size=(batch_size, n, M))
        s_bar = q + np.sqrt(rho) * eta + np.sqrt(1.0 - rho) * np.mean(nu, axis=1)

        top_m = np.argpartition(s_bar, -m, axis=1)[:, -m:]
        funded_q_batch = np.take_along_axis(q, top_m, axis=1)
        q_funded_means.append(np.mean(funded_q_batch))
        q_funded_maxes.append(np.mean(np.max(funded_q_batch, axis=1)))
        best_team = np.argmax(q, axis=1)[:, None]
        win_hits += int(np.sum(np.any(top_m == best_team, axis=1)))

    sim_Q = float(np.mean(q_funded_means))
    sim_max_q = float(np.mean(q_funded_maxes))
    sim_prob_win = win_hits / n_sims

    # Strict monotonicity of Winner-Takes-Most yardsticks across Pi grid (Appendix A, p. 34)
    Pi_grid = [0.5, 1.0, 2.0, 4.5, 10.25, 25.0]
    q_crn = rng.normal(0.0, sigma_q, size=(n_sims, M))
    z_noise_crn = rng.normal(0.0, 1.0, size=(n_sims, M))
    best_idx_crn = np.argmax(q_crn, axis=1)[:, None]

    wtm_rows = []
    for Pi_val in Pi_grid:
        s_bar_pi = q_crn + z_noise_crn / np.sqrt(Pi_val)
        top_m_pi = np.argpartition(s_bar_pi, -m, axis=1)[:, -m:]
        funded_q = np.take_along_axis(q_crn, top_m_pi, axis=1)

        prob_win_mc = float(np.mean(np.any(top_m_pi == best_idx_crn, axis=1)))
        prob_win_exact = exact_prob_winner_funded(Pi_val, m=m, M=M, sigma_q=sigma_q)
        exp_max_mc = float(np.mean(np.max(funded_q, axis=1)))
        exp_max_exact = exact_expected_max_funded_quality(Pi_val, m=m, M=M, q_bar=0.0, sigma_q=sigma_q)
        exp_avg_mc = float(np.mean(funded_q))
        exp_avg_exact = expected_funded_quality(Pi_val, m=m, M=M, sigma_q=sigma_q, lambda_mM=lambda_exact)

        wtm_rows.append({
            "Pi": Pi_val,
            "Avg_Q_exact": exp_avg_exact,
            "Avg_Q_mc": exp_avg_mc,
            "Prob_winner_funded_exact": prob_win_exact,
            "Prob_winner_funded_mc": prob_win_mc,
            "E_max_funded_q_exact": exp_max_exact,
            "E_max_funded_q_mc": exp_max_mc,
        })

    wtm_df = pd.DataFrame(wtm_rows)
    assert abs(sim_Q - theo_Q) / theo_Q < 0.005
    assert abs(sim_max_q - theo_max_q) / theo_max_q < 0.005
    assert abs(sim_prob_win - theo_prob_win) < 0.008
    assert np.allclose(wtm_df["E_max_funded_q_exact"], wtm_df["E_max_funded_q_mc"], rtol=0.006)
    assert np.all(np.diff(wtm_df["Prob_winner_funded_exact"]) > 0)
    assert np.all(np.diff(wtm_df["Prob_winner_funded_mc"]) > 0)
    assert np.all(np.diff(wtm_df["E_max_funded_q_exact"]) > 0)
    assert np.all(np.diff(wtm_df["E_max_funded_q_mc"]) > 0)

    return {
        "Lambda_mM_exact": lambda_exact,
        "n_eff_base": n_eff,
        "Pi_base": Pi_base,
        "r_Pi_base": correlation_r_Pi(Pi_base, sigma_q=sigma_q),
        "Simulated_Q": sim_Q,
        "Theoretical_Q": theo_Q,
        "Rel_Error_Q_pct": abs(sim_Q - theo_Q) / theo_Q * 100.0,
        "Simulated_Prob_Winner": sim_prob_win,
        "Exact_Prob_Winner": theo_prob_win,
        "Simulated_Max_Funded_Q": sim_max_q,
        "Exact_Max_Funded_Q": theo_max_q,
        "wtm_table": wtm_df,
    }


def verify_prop3_and_corollary1():
    """
    Verifies Proposition 3 (numerical elasticities of n_eff and Q - q_bar,
    properties (i)-(iii), threshold F*) and Corollary 1 (concentrated vs diffuse,
    including derivative d(ratio)/d(rho) < 0).
    """
    alpha, rho, n_ref, F_ref = 1.25, 0.20, 100.0, 100.0
    pi, sigma_q = 1.0, 1.0
    lam_5_100 = exact_lambda_mM(5, 100)
    h = 1e-6

    max_eps_err = 0.0
    max_q_eps_err = 0.0
    for F_test in [150.0, 500.0, 1098.5605, 2500.0]:
        n_val = kingmakers_n(F_test, alpha=alpha, n_ref=n_ref, F_ref=F_ref)
        ana_eps = elasticity_effective_judgments(n_val, rho, alpha=alpha)

        neff_hi = effective_judgments(kingmakers_n(F_test * np.exp(h), alpha, n_ref, F_ref), rho)
        neff_lo = effective_judgments(kingmakers_n(F_test * np.exp(-h), alpha, n_ref, F_ref), rho)
        num_eps = (np.log(neff_hi) - np.log(neff_lo)) / (2.0 * h)
        max_eps_err = max(max_eps_err, abs(ana_eps - num_eps))
        assert np.isclose(ana_eps, num_eps, rtol=1e-8)

        ana_q_eps = elasticity_selection_gain(n_val, rho, pi=pi, sigma_q=sigma_q, alpha=alpha)
        Q_hi = expected_funded_quality(pi * neff_hi, m=5, M=100, sigma_q=sigma_q, lambda_mM=lam_5_100)
        Q_lo = expected_funded_quality(pi * neff_lo, m=5, M=100, sigma_q=sigma_q, lambda_mM=lam_5_100)
        num_q_eps = (np.log(Q_hi) - np.log(Q_lo)) / (2.0 * h)
        max_q_eps_err = max(max_q_eps_err, abs(ana_q_eps - num_q_eps))
        assert np.isclose(ana_q_eps, num_q_eps, rtol=1e-8)

    # Properties (i)-(iii)
    F_grid = np.geomspace(100.0, 3981.07, 200)
    n_grid = kingmakers_n(F_grid, alpha)
    abs_eps = np.abs(elasticity_effective_judgments(n_grid, rho, alpha))
    assert np.all(np.diff(abs_eps) > 0)
    assert np.all(abs_eps <= alpha * (1.0 - rho) + 1e-12)

    # Property (ii): d|eps|/drho = -alpha * n / [1 + (n-1)*rho]^2 < 0
    n_chk = 10.0
    num_deps_drho = (
        abs(elasticity_effective_judgments(n_chk, rho + h, alpha))
        - abs(elasticity_effective_judgments(n_chk, rho - h, alpha))
    ) / (2.0 * h)
    ana_deps_drho = -alpha * n_chk / ((1.0 + (n_chk - 1.0) * rho) ** 2)
    assert np.isclose(num_deps_drho, ana_deps_drho, rtol=1e-8) and num_deps_drho < 0.0

    F_star = threshold_F_star(alpha, rho, n_ref=n_ref, F_ref=F_ref)
    n_at_F_star = kingmakers_n(F_star, alpha=alpha, n_ref=n_ref, F_ref=F_ref)
    eps_at_F_star = abs(elasticity_effective_judgments(n_at_F_star, rho, alpha=alpha))
    assert np.isclose(n_at_F_star, 1.0 / rho, rtol=1e-12)
    assert np.isclose(eps_at_F_star, alpha * (1.0 - rho) / (2.0 - rho), rtol=1e-12)

    # Corollary 1 (p. 4, p. 13, Proof p. 35): n_C = 6 vs n_D = 60
    ratio_rho0 = required_precision_ratio_few_vs_many(6, 60, 0.0)
    ratio_rho02 = required_precision_ratio_few_vs_many(6, 60, 0.2)
    ratio_rho05 = required_precision_ratio_few_vs_many(6, 60, 0.5)
    num_dratio_drho = (
        required_precision_ratio_few_vs_many(6, 60, 0.2 + h)
        - required_precision_ratio_few_vs_many(6, 60, 0.2 - h)
    ) / (2.0 * h)
    ana_dratio_drho = (60.0 / 6.0) * (6.0 - 60.0) / ((1.0 + 59.0 * 0.2) ** 2)
    assert np.isclose(num_dratio_drho, ana_dratio_drho, rtol=1e-8) and num_dratio_drho < 0.0
    assert np.isclose(ratio_rho0, 10.0)
    assert np.isclose(ratio_rho02, 1.5625)
    assert np.isclose(ratio_rho05, 1.14754098, rtol=1e-6)

    return {
        "F_star_baseline_millions": F_star,
        "abs_eps_at_F_star": eps_at_F_star,
        "max_elasticity_num_diff_error": float(max_eps_err),
        "max_selection_elasticity_num_diff_error": float(max_q_eps_err),
        "corollary1_n6_vs_n60": {
            "rho=0.0": ratio_rho0,
            "rho=0.2": ratio_rho02,
            "rho=0.5": ratio_rho05,
        },
    }


def verify_prop4_and_section4_calibration(n_sims=100000, seed=123):
    """
    Verifies Proposition 4 (beauty-contest fixed-point uniqueness, empirical
    signal correlation & precision, optimality of omega(r) under loss L_ij,
    and all Section IV.A numerical claims on p. 16 across all 3 yardsticks).
    """
    pi_y, pi_p = 0.25, 1.0
    q_bar, sigma_q = 0.0, 1.0
    n, M, m = 10, 100, 5

    # 1. Iterative best-response verification of linear equilibrium for r = 0.5
    r_test = 0.5
    pi_q = 1.0 / (sigma_q ** 2)
    Pi_0 = pi_q + pi_y + pi_p
    beta_y, beta_p, c_0 = pi_y / Pi_0, pi_p / Pi_0, pi_q * q_bar / Pi_0

    k_iter, w_iter, v_iter = 0.3, 0.1, 0.9
    for _ in range(200):
        mult = (1.0 - r_test) + r_test * v_iter
        k_iter = r_test * k_iter + mult * c_0
        w_iter = r_test * w_iter + mult * beta_y
        v_iter = mult * beta_p

    exact_coeffs = beauty_contest_linear_coeffs(pi_y, pi_p, r_test, q_bar=q_bar, sigma_q=sigma_q)
    assert np.isclose(k_iter, exact_coeffs["k_0"], atol=1e-13)
    assert np.isclose(w_iter, exact_coeffs["w"], atol=1e-13)
    assert np.isclose(v_iter, exact_coeffs["v"], atol=1e-13)

    # 2. Monte Carlo verification of empirical correlation rho(r), precision pi(r), and loss optimality
    rng = np.random.default_rng(seed)
    n_loss_sims = 200000
    q_s = rng.normal(q_bar, sigma_q, size=n_loss_sims)
    zeta_s = rng.normal(0.0, 1.0 / np.sqrt(pi_y), size=n_loss_sims)
    xi_s = rng.normal(0.0, 1.0 / np.sqrt(pi_p), size=(n_loss_sims, n))
    y_s = q_s + zeta_s
    d_s = q_s[:, None] + xi_s

    # Normalized valuation errors e_ij = omega*zeta_j + (1-omega)*xi_ij
    om_test = exact_coeffs["omega"]
    e_norm = om_test * zeta_s[:, None] + (1.0 - om_test) * xi_s
    mc_pi_r = 1.0 / float(np.mean(e_norm[:, 0] ** 2))
    mc_rho_r = float(np.corrcoef(e_norm[:, 0], e_norm[:, 1])[0, 1])
    assert abs(mc_pi_r - equilibrium_individual_precision(pi_y, pi_p, r_test)) < 0.015
    assert abs(mc_rho_r - equilibrium_rho(pi_y, pi_p, r_test)) < 0.01

    a_others = exact_coeffs["k_0"] + exact_coeffs["w"] * y_s[:, None] + exact_coeffs["v"] * d_s[:, 1:]
    A_bar_minus_1 = np.mean(a_others, axis=1)
    a_eq_1 = exact_coeffs["k_0"] + exact_coeffs["w"] * y_s + exact_coeffs["v"] * d_s[:, 0]
    loss_eq = float(np.mean((1.0 - r_test) * (a_eq_1 - q_s) ** 2 + r_test * (a_eq_1 - A_bar_minus_1) ** 2))

    for delta_omega in [-0.15, 0.15]:
        om_alt = np.clip(exact_coeffs["omega"] + delta_omega, 0.01, 0.99)
        w_alt = exact_coeffs["lambda"] * om_alt
        v_alt = exact_coeffs["lambda"] * (1.0 - om_alt)
        a_alt_1 = exact_coeffs["k_0"] + w_alt * y_s + v_alt * d_s[:, 0]
        loss_alt = float(np.mean((1.0 - r_test) * (a_alt_1 - q_s) ** 2 + r_test * (a_alt_1 - A_bar_minus_1) ** 2))
        assert loss_alt > loss_eq

    # 3. Section IV.A text numbers (p. 16)
    rho_r0 = equilibrium_rho(pi_y, pi_p, 0.0)
    rho_r05 = equilibrium_rho(pi_y, pi_p, 0.5)
    rho_r08 = equilibrium_rho(pi_y, pi_p, 0.8)

    Pi_r0 = precision_valuation(n, pi_y, pi_p, 0.0)
    Pi_r05 = precision_valuation(n, pi_y, pi_p, 0.5)
    Pi_eff = efficient_pooling_precision(n, pi_y, pi_p)

    unfunded_r0_exact = 1.0 - exact_prob_winner_funded(Pi_r0, m=m, M=M, sigma_q=sigma_q)
    unfunded_eff_exact = 1.0 - exact_prob_winner_funded(Pi_eff, m=m, M=M, sigma_q=sigma_q)
    unfunded_r05_exact = 1.0 - exact_prob_winner_funded(Pi_r05, m=m, M=M, sigma_q=sigma_q)

    max_q_r0_exact = exact_expected_max_funded_quality(Pi_r0, m=m, M=M, sigma_q=sigma_q)
    max_q_eff_exact = exact_expected_max_funded_quality(Pi_eff, m=m, M=M, sigma_q=sigma_q)
    max_q_r05_exact = exact_expected_max_funded_quality(Pi_r05, m=m, M=M, sigma_q=sigma_q)

    batch_size = 10000
    n_batches = n_sims // batch_size
    miss_r0, miss_eff, miss_r05 = 0, 0, 0
    om_0 = beauty_contest_weight(pi_y, pi_p, 0.0)
    om_05 = beauty_contest_weight(pi_y, pi_p, 0.5)
    om_eff = pi_y / (pi_y + n * pi_p)

    for _ in range(n_batches):
        q_b = rng.normal(0.0, sigma_q, size=(batch_size, M))
        y_b = q_b + rng.normal(0.0, 1.0 / np.sqrt(pi_y), size=(batch_size, M))
        d_mean_b = q_b + rng.normal(0.0, 1.0 / np.sqrt(n * pi_p), size=(batch_size, M))

        A_r0 = om_0 * y_b + (1.0 - om_0) * d_mean_b
        A_eff = om_eff * y_b + (1.0 - om_eff) * d_mean_b
        A_r05 = om_05 * y_b + (1.0 - om_05) * d_mean_b

        best_j = np.argmax(q_b, axis=1)[:, None]
        miss_r0 += int(np.sum(~np.any(np.argpartition(A_r0, -m, axis=1)[:, -m:] == best_j, axis=1)))
        miss_eff += int(np.sum(~np.any(np.argpartition(A_eff, -m, axis=1)[:, -m:] == best_j, axis=1)))
        miss_r05 += int(np.sum(~np.any(np.argpartition(A_r05, -m, axis=1)[:, -m:] == best_j, axis=1)))

    lam_mM = exact_lambda_mM(m, M)
    Q_r0 = expected_funded_quality(Pi_r0, m=m, M=M, q_bar=0.0, sigma_q=sigma_q, lambda_mM=lam_mM)
    Q_eff = expected_funded_quality(Pi_eff, m=m, M=M, q_bar=0.0, sigma_q=sigma_q, lambda_mM=lam_mM)
    Q_r05 = expected_funded_quality(Pi_r05, m=m, M=M, q_bar=0.0, sigma_q=sigma_q, lambda_mM=lam_mM)
    quality_gap_pct = (1.0 - Q_r0 / Q_eff) * 100.0

    assert np.isclose(rho_r0, 0.2)
    assert np.isclose(rho_r05, 0.5)
    assert rho_r08 > 0.85
    assert round(Pi_r0, 1) == 4.5
    assert np.isclose(Pi_eff, 10.25)
    assert round(Pi_r05, 1) == 2.0
    assert round(unfunded_r0_exact * 100.0) == 12
    assert round(unfunded_eff_exact * 100.0) == 4
    assert round(unfunded_r05_exact * 100.0) == 26
    assert round(quality_gap_pct) == 5

    return {
        "equilibrium_loss_r05": loss_eq,
        "mc_rho_r05": mc_rho_r,
        "mc_pi_r05": mc_pi_r,
        "rho_values": {"r=0.0": rho_r0, "r=0.5": rho_r05, "r=0.8": rho_r08},
        "omega_values": {"r=0.0": om_0, "r=0.5": om_05, "efficient_n10": om_eff},
        "Pi_n10_r0": Pi_r0,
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
            "efficient_pool": unfunded_eff_exact * 100.0,
            "r=0.5_avg_val": unfunded_r05_exact * 100.0,
        },
        "winner_unfunded_mc_pct": {
            "r=0.0_avg_val": (miss_r0 / n_sims) * 100.0,
            "efficient_pool": (miss_eff / n_sims) * 100.0,
            "r=0.5_avg_val": (miss_r05 / n_sims) * 100.0,
        },
        "funded_set_avg_quality_gap_pct": quality_gap_pct,
    }


def verify_prop5_prop6_and_corollary2():
    """
    Verifies Proposition 5 (when background hurts, equation 13 + ceiling condition),
    Proposition 6 (concavity, ceiling, closed-form Delta*(n) = 29% at r=0 and 8% at r=0.5,
    ceiling drops 6.25->4.5 and 2.25->2.0 when doubling pi_y), and Corollary 2.
    """
    pi_y_base, pi_p_base, n_base = 0.25, 1.0, 10
    h = 1e-6

    # Proposition 5: verify sign of dPi/dpi_y against threshold (13) and dPi_bar/dpi_y against (1-r)*pi_p
    for r_val in [0.0, 0.3, 0.5]:
        ceil_thresh = (1.0 - r_val) * pi_p_base
        for test_pi_y in [0.10, 0.25, 0.45, 0.80, 1.20]:
            if abs(test_pi_y - ceil_thresh) > 1e-4:
                dCeil_dpi_y = (
                    ceiling_precision(test_pi_y + h, pi_p_base, r_val)
                    - ceiling_precision(test_pi_y - h, pi_p_base, r_val)
                ) / (2.0 * h)
                assert (dCeil_dpi_y < 0.0) == (test_pi_y < ceil_thresh)

            for n_val in [1, 2, 3, 10, 50]:
                thresh = background_hurts_threshold(n_val, pi_p_base, r_val)
                if abs(test_pi_y - thresh) < 1e-4:
                    continue
                dPi_dpi_y = (
                    precision_valuation(n_val, test_pi_y + h, pi_p_base, r_val)
                    - precision_valuation(n_val, test_pi_y - h, pi_p_base, r_val)
                ) / (2.0 * h)
                assert (dPi_dpi_y < 0.0) == (test_pi_y < thresh)

    # Proposition 6(i)-(ii): dPi/dn > 0, d^2Pi/dn^2 < 0, dPi/dpi_p > 0, exact gap formula
    for r_val in [0.0, 0.5]:
        dPi_dn = (
            precision_valuation(n_base + h, pi_y_base, pi_p_base, r_val)
            - precision_valuation(n_base - h, pi_y_base, pi_p_base, r_val)
        ) / (2.0 * h)
        d2Pi_dn2 = (
            precision_valuation(n_base + 1e-4, pi_y_base, pi_p_base, r_val)
            - 2.0 * precision_valuation(n_base, pi_y_base, pi_p_base, r_val)
            + precision_valuation(n_base - 1e-4, pi_y_base, pi_p_base, r_val)
        ) / (1e-8)
        dPi_dpi_p = (
            precision_valuation(n_base, pi_y_base, pi_p_base + h, r_val)
            - precision_valuation(n_base, pi_y_base, pi_p_base - h, r_val)
        ) / (2.0 * h)
        assert dPi_dn > 0.0 and d2Pi_dn2 < 0.0 and dPi_dpi_p > 0.0
        assert np.isclose(
            ceiling_precision(pi_y_base, pi_p_base, r_val) - precision_valuation(n_base, pi_y_base, pi_p_base, r_val),
            headcount_gain_bound(n_base, pi_y_base, pi_p_base, r_val),
            rtol=1e-12,
        )

    # Proposition 6(iii) & Section V.A calibration numbers (p. 19)
    delta_r0 = required_pilot_delta(n_base, pi_y_base, pi_p_base, 0.0)
    delta_r05 = required_pilot_delta(n_base, pi_y_base, pi_p_base, 0.5)

    deltas_by_n = [required_pilot_delta(nv, pi_y_base, pi_p_base, 0.0) for nv in [5, 10, 25, 100, 1000]]
    assert np.all(np.diff(deltas_by_n) < 0.0) and deltas_by_n[-1] < 0.005

    ceil_r0_base = ceiling_precision(0.25, 1.0, 0.0)
    ceil_r0_double_bg = ceiling_precision(0.50, 1.0, 0.0)
    ceil_r05_base = ceiling_precision(0.25, 1.0, 0.5)
    ceil_r05_double_bg = ceiling_precision(0.50, 1.0, 0.5)

    assert round(delta_r0 * 100.0) == 29
    assert round(delta_r05 * 100.0) == 8
    assert np.isclose(ceil_r0_base, 6.25) and np.isclose(ceil_r0_double_bg, 4.50)
    assert np.isclose(ceil_r05_base, 2.25) and np.isclose(ceil_r05_double_bg, 2.00)

    # Corollary 2: Policy instrument comparison starting from n=10 (F=$631m at alpha=1.25), r=0
    F_n10 = 100.0 * (100.0 / 10.0) ** (1.0 / 1.25)
    n_start = kingmakers_n(F_n10, alpha=1.25)
    lam_5_100 = exact_lambda_mM(5, 100)

    def build_row(label, Pi_val, ceil_val):
        return {
            "Policy Instrument": label,
            "Pi(n)": Pi_val,
            "Ceiling Pi_bar": ceil_val,
            "Selection Gain (Q - q_bar)": expected_funded_quality(Pi_val, lambda_mM=lam_5_100),
            "Winner Unfunded (%)": (1.0 - exact_prob_winner_funded(Pi_val, m=5, M=100)) * 100.0,
        }

    Pi_status_quo = precision_valuation(n_start, 0.25, 1.0, 0.0)
    Pi_inst_a_synd = precision_valuation(kingmakers_n(F_n10, 1.25, c=5, gamma=0.7), 0.25, 1.0, 0.0)
    Pi_inst_b_subsidy_50pct = precision_valuation(kingmakers_n(0.5 * F_n10, 1.25), 0.25, 1.0, 0.0)
    Pi_inst_ab_ceiling = ceiling_precision(0.25, 1.0, 0.0)
    Pi_inst_c_pilot_50pct = precision_valuation(n_start, 0.25, 1.5, 0.0)
    Pi_inst_c_ceiling = ceiling_precision(0.25, 1.5, 0.0)
    Pi_inst_d_public_eval_2x = precision_valuation(n_start, 0.50, 1.0, 0.0)
    Pi_inst_d_ceiling = ceiling_precision(0.50, 1.0, 0.0)

    assert Pi_inst_a_synd < Pi_inst_ab_ceiling
    assert Pi_inst_b_subsidy_50pct < Pi_inst_ab_ceiling
    assert Pi_inst_c_pilot_50pct > Pi_inst_ab_ceiling and Pi_inst_c_ceiling > Pi_inst_ab_ceiling
    assert Pi_inst_d_public_eval_2x < Pi_status_quo and Pi_inst_d_ceiling < Pi_inst_ab_ceiling

    policy_df = pd.DataFrame([
        build_row("Status quo (n=10, F=$631m, r=0)", Pi_status_quo, Pi_inst_ab_ceiling),
        build_row("(a) Syndication of 5 (gamma=0.7 -> n=47.9)", Pi_inst_a_synd, Pi_inst_ab_ceiling),
        build_row("(b) 50% full-scale compute subsidy (n=23.8)", Pi_inst_b_subsidy_50pct, Pi_inst_ab_ceiling),
        build_row("Upper bound on any (a)/(b) expansion (n -> inf)", Pi_inst_ab_ceiling, Pi_inst_ab_ceiling),
        build_row("(c) Pilot research compute (pi_p +50%, n=10)", Pi_inst_c_pilot_50pct, Pi_inst_c_ceiling),
        build_row("(d) Public leaderboard / sharper background (pi_y x2)", Pi_inst_d_public_eval_2x, Pi_inst_d_ceiling),
    ])

    return {
        "required_pilot_pct_n10_r0": delta_r0 * 100.0,
        "required_pilot_pct_n10_r05": delta_r05 * 100.0,
        "ceilings_r0_base_vs_2x_bg": (ceil_r0_base, ceil_r0_double_bg),
        "ceilings_r05_base_vs_2x_bg": (ceil_r05_base, ceil_r05_double_bg),
        "policy_table": policy_df,
    }


def verify_section7_extensions(seed=2027, n_sims=40000):
    """
    Quantitative checks of Section VII mechanisms (pp. 23-26):
      1. Prices: Valuation error variance dominated by common background signal y_j.
      2. Incumbents & strategic investors: Add heavily to n(F) but weakly to n_eff.
      3. Cost of the first experiment (algorithmic efficiency): Lowering F from $1bn
         to $250m expands n(F) by 4^alpha = 5.66x but raises n_eff by < 60% once n > 1/rho.
      4. Background over time (spawning): Endogenous precision growth of public pedigree
         pi_{y,t+1} > pi_{y,t} raises judgment correlation rho_t over cohorts even at r=0.
      5. Speed (preemption race): Critical preemption hazard delta_race* above which
         skipping a pilot outperforms waiting for pilot evidence Delta.
      6. When money makes winners: Treatment boost +tau_fund makes funded teams appear
         superior ex post even under pure-background selection, masking selection error.
      7. When the consensus is wrong: Category-level bias (+1.5 sigma) collapses consensus
         winner-discovery relative to unbiased diverse screeners.
    """
    # 1. Prices: Share of average valuation error variance from background y_j (n=10, pi_y=0.25, pi_p=1)
    n = 10
    rho_0 = equilibrium_rho(0.25, 1.0, 0.0)    # 0.2
    rho_05 = equilibrium_rho(0.25, 1.0, 0.5)   # 0.5
    bg_err_share_r0 = (n * rho_0) / (1.0 + (n - 1.0) * rho_0)      # 71.4%
    bg_err_share_r05 = (n * rho_05) / (1.0 + (n - 1.0) * rho_05)   # 90.9%
    assert bg_err_share_r05 > bg_err_share_r0 > 0.70

    # 2. Strategic cloud incumbents (adding 3 hyperscalers at F=$1bn where n=5.62, rho=0.2)
    n_fin = kingmakers_n(1000.0, alpha=1.25)
    n_with_strat = n_fin + 3.0
    delta_n = 3.0
    delta_neff = effective_judgments(n_with_strat, 0.2) - effective_judgments(n_fin, 0.2)
    assert delta_neff < 0.20 * delta_n

    # 3. Algorithmic efficiency: 4x cost drop ($1,000m -> $250m) at alpha=1.25, rho=0.2
    n_1000 = kingmakers_n(1000.0, alpha=1.25)
    n_250 = kingmakers_n(250.0, alpha=1.25)
    neff_1000 = effective_judgments(n_1000, 0.2)
    neff_250 = effective_judgments(n_250, 0.2)
    n_mult_algo = n_250 / n_1000
    neff_mult_algo = neff_250 / neff_1000
    assert n_mult_algo > 5.5 and neff_mult_algo < 1.6

    # 4. Background over time: Spawning increases public legibility pi_y from 0.25 -> 0.50 -> 0.75 at r=0
    rho_cohort0 = equilibrium_rho(0.25, 1.0, 0.0)
    rho_cohort1 = equilibrium_rho(0.50, 1.0, 0.0)
    rho_cohort2 = equilibrium_rho(0.75, 1.0, 0.0)
    assert rho_cohort0 < rho_cohort1 < rho_cohort2

    # 5. Speed / Preemption race: Pilot raises pi_p by +50% (1.0 -> 1.5) for n=10, r=0
    lam_5_100 = exact_lambda_mM(5, 100)
    Q_no_pilot = expected_funded_quality(precision_valuation(10, 0.25, 1.0, 0.0), lambda_mM=lam_5_100)
    Q_with_pilot = expected_funded_quality(precision_valuation(10, 0.25, 1.5, 0.0), lambda_mM=lam_5_100)
    max_tolerable_preemption_loss_pct = (1.0 - Q_no_pilot / Q_with_pilot) * 100.0
    assert 3.0 < max_tolerable_preemption_loss_pct < 5.0

    # 6. When money makes winners: Ex-post value q_j + tau_fund * 1{funded} with tau_fund = 1.0 sigma_q
    rng = np.random.default_rng(seed)
    M_full_test = 100
    q_draw = rng.normal(0.0, 1.0, size=(n_sims, M_full_test))
    y_only = q_draw + rng.normal(0.0, 2.0, size=(n_sims, M_full_test))  # noisy background (pi_y=0.25)
    funded_mask = np.zeros_like(q_draw, dtype=bool)
    top5_bg = np.argpartition(y_only, -5, axis=1)[:, -5:]
    np.put_along_axis(funded_mask, top5_bg, True, axis=1)
    tau_fund = 1.0
    ex_post_val = q_draw + tau_fund * funded_mask
    apparent_win_rate = float(np.mean(np.any(top5_bg == np.argmax(ex_post_val, axis=1)[:, None], axis=1)))
    true_win_rate_bg_only = float(np.mean(np.any(top5_bg == np.argmax(q_draw, axis=1)[:, None], axis=1)))
    assert apparent_win_rate > true_win_rate_bg_only + 0.25

    # 7. Category-level consensus error (M=100: 50 Category A, 50 Category B; m=5 funded)
    M_half, m = 50, 5
    q_A = rng.normal(0.0, 1.0, size=(n_sims, M_half))
    q_B = rng.normal(0.5, 1.0, size=(n_sims, M_half))
    q_all = np.concatenate([q_A, q_B], axis=1)
    best_team = np.argmax(q_all, axis=1)[:, None]

    cat_bias = np.concatenate([np.full((n_sims, M_half), 1.5), np.zeros((n_sims, M_half))], axis=1)
    noise_consensus = rng.normal(0.0, 1.0 / np.sqrt(4.4643), size=q_all.shape)
    noise_diverse = rng.normal(0.0, 1.0 / np.sqrt(4.4643), size=q_all.shape)

    top_m_consensus = np.argpartition(q_all + cat_bias + noise_consensus, -m, axis=1)[:, -m:]
    top_m_diverse = np.argpartition(q_all + noise_diverse, -m, axis=1)[:, -m:]

    win_funded_consensus = float(np.mean(np.any(top_m_consensus == best_team, axis=1)))
    win_funded_diverse = float(np.mean(np.any(top_m_diverse == best_team, axis=1)))
    assert win_funded_diverse > win_funded_consensus + 0.30

    return {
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


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 78)
    print("1. PARETO TAIL CALIBRATION (Appendix B) & PROPOSITION 1 VERIFICATION")
    print("=" * 78)
    p1 = verify_pareto_calibration_and_prop1()
    print(f"NVCA 2025 (top 10/585 = 32.9% share)       -> alpha = {p1['alpha_2025_NVCA']:.4f} (paper: 1.38)")
    print(f"PitchBook/NVCA Q1 2026 (5/172 = 73.1%)     -> alpha = {p1['alpha_2026Q1_PitchBook']:.4f} (paper: 1.10)")
    print(f"NVCA 2021 comparison (top 10/585 = 13.0%)  -> alpha = {p1['alpha_2021_NVCA']:.4f} (thinner tail)")
    print(
        f"Kingmakers lost when F doubles             -> "
        f"{p1['doubling_loss_pct_alpha110']:.1f}% to {p1['doubling_loss_pct_alpha140']:.1f}% "
        f"(paper: 53% to 62%; baseline {p1['doubling_loss_pct_alpha125']:.1f}%)"
    )
    print(
        f"Prop 1 Monte Carlo vs Exact (solo / synd)  -> "
        f"{p1['prop1_solo_mc']:.2f} vs {p1['prop1_solo_exact']:.2f} | "
        f"{p1['prop1_synd_mc']:.2f} vs {p1['prop1_synd_exact']:.2f}"
    )
    print(
        f"Numerical elasticities (F / inflow / tail) -> "
        f"{p1['num_elasticity_solo']:.6f} / +{p1['num_inflow_elasticity']:.6f} / "
        f"d ln n / d alpha = {p1['dlnn_dalpha_num']:.4f}"
    )

    print("\n" + "=" * 78)
    print("2. LEMMA 1 (SUFFICIENCY & CEILING) & SECTION I.D ALLOCATION RULES")
    print("=" * 78)
    l1 = verify_lemma1_and_allocation_rules()
    print(f"Error variance Var(s_bar - q): MC = {l1['mc_error_var']:.5f}, Exact = {l1['theo_error_var']:.5f}")
    print(f"n = 200, rho = 0.2 -> n_eff = {l1['neff_n200_rho02']:.4f} < 5.0 (paper p. 12: 'fewer than five')")
    print(
        f"Selection Q by rule (M=50, m=5, n=10): "
        f"Average s_bar = {l1['Q_average_judgment']:.4f} > "
        f"Max signal = {l1['Q_most_optimistic_lead']:.4f} > "
        f"Single lead = {l1['Q_single_lead']:.4f}"
    )

    print("\n" + "=" * 78)
    print("3. PROPOSITION 2 & APPENDIX A WINNER-TAKES-MOST YARDSTICKS (EXACT + MC)")
    print("=" * 78)
    p2 = verify_prop2_and_winner_takes_most()
    print(f"Exact quadrature Lambda_{{5,100}}            = {p2['Lambda_mM_exact']:.6f}")
    print(
        f"Expected quality Q (n=10, rho=0.2):        "
        f"Exact = {p2['Theoretical_Q']:.5f}, MC = {p2['Simulated_Q']:.5f} "
        f"(rel err = {p2['Rel_Error_Q_pct']:.3f}%)"
    )
    print(
        f"Pr(eventual winner funded):                "
        f"Exact = {p2['Exact_Prob_Winner']:.4f}, MC = {p2['Simulated_Prob_Winner']:.4f}"
    )
    print(
        f"E[max funded team quality]:                "
        f"Exact = {p2['Exact_Max_Funded_Q']:.4f}, MC = {p2['Simulated_Max_Funded_Q']:.4f}"
    )
    print("\nStrict Monotonicity of All Three Selection Yardsticks in Market Precision Pi:")
    print(p2["wtm_table"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 78)
    print("4. PROPOSITION 3, COROLLARY 1, TABLE I & TABLE BI")
    print("=" * 78)
    p3 = verify_prop3_and_corollary1()
    print(f"Baseline threshold F* (alpha=1.25, rho=0.2): ${p3['F_star_baseline_millions']:.2f}m ($1.10bn)")
    print(
        "Corollary 1 required precision edge pi_C/pi_D (n_C=6 vs n_D=60): "
        f"rho=0 -> {p3['corollary1_n6_vs_n60']['rho=0.0']:.2f}x (10x), "
        f"rho=0.2 -> {p3['corollary1_n6_vs_n60']['rho=0.2']:.2f}x (1.6x), "
        f"rho=0.5 -> {p3['corollary1_n6_vs_n60']['rho=0.5']:.2f}x (1.15x)"
    )

    print("\n--- Table I: The Kingmaker Set and What It Knows at Observed Round Sizes ---")
    t1 = compute_table_1()
    t1.to_csv(os.path.join(OUTPUT_DIR, "table1_calibration.csv"), index=False)
    print(t1.to_string(index=False))

    print("\n--- Table BI: The Threshold F* Under Alternative Calibrations ($ millions) ---")
    t_bi = compute_table_BI()
    t_bi.to_csv(os.path.join(OUTPUT_DIR, "table_BI_thresholds.csv"), index=False)
    print(t_bi.to_string(index=False))

    print("\n" + "=" * 78)
    print("5. PROPOSITION 4: BEAUTY CONTEST & SECTION IV.A WINNER-TAKES-MOST NUMBERS")
    print("=" * 78)
    p4 = verify_prop4_and_section4_calibration()
    print(
        f"Equilibrium correlation rho(r) (pi_y/pi_p=0.25): "
        f"r=0 -> {p4['rho_values']['r=0.0']:.2f}, "
        f"r=0.5 -> {p4['rho_values']['r=0.5']:.2f}, "
        f"r=0.8 -> {p4['rho_values']['r=0.8']:.4f} (> 0.85)"
    )
    print(
        f"Ranking precision (n=10): r=0 -> {p4['Pi_n10_r0']:.2f} (paper: 4.5) vs "
        f"Efficient = {p4['Pi_n10_eff']:.2f} ({p4['info_share_used_r0_pct']:.1f}% used); "
        f"r=0.5 -> {p4['Pi_n10_r05']:.2f} (paper: 2.0)"
    )
    print(
        "Eventual winner left UNFUNDED (M=100, m=5, n=10, sigma_q^2=1/pi_p):\n"
        f"  - Avg valuation (r=0):   Exact = {p4['winner_unfunded_exact_pct']['r=0.0_avg_val']:.2f}%, "
        f"MC = {p4['winner_unfunded_mc_pct']['r=0.0_avg_val']:.2f}% (paper: 12%)\n"
        f"  - Efficient pooling:     Exact = {p4['winner_unfunded_exact_pct']['efficient_pool']:.2f}%, "
        f"MC = {p4['winner_unfunded_mc_pct']['efficient_pool']:.2f}% (paper: 4%)\n"
        f"  - Avg valuation (r=0.5): Exact = {p4['winner_unfunded_exact_pct']['r=0.5_avg_val']:.2f}%, "
        f"MC = {p4['winner_unfunded_mc_pct']['r=0.5_avg_val']:.2f}% (paper: 26%)\n"
        f"  - Avg funded quality gap (r=0 vs efficient): {p4['funded_set_avg_quality_gap_pct']:.2f}% (paper: 5%)"
    )

    print("\n" + "=" * 78)
    print("6. PROPOSITIONS 5 & 6 AND COROLLARY 2 (EVIDENCE VS. HEADCOUNT & POLICY)")
    print("=" * 78)
    p6 = verify_prop5_prop6_and_corollary2()
    print(
        f"Pilot precision gain Delta*/pi_p beating infinite headcount (n=10): "
        f"r=0 -> {p6['required_pilot_pct_n10_r0']:.2f}% (paper: 29%), "
        f"r=0.5 -> {p6['required_pilot_pct_n10_r05']:.2f}% (paper: 8%)"
    )
    print(
        f"Ceiling drop when doubling background precision pi_y (0.25 -> 0.50): "
        f"r=0: {p6['ceilings_r0_base_vs_2x_bg'][0]:.2f} -> {p6['ceilings_r0_base_vs_2x_bg'][1]:.2f} | "
        f"r=0.5: {p6['ceilings_r05_base_vs_2x_bg'][0]:.2f} -> {p6['ceilings_r05_base_vs_2x_bg'][1]:.2f}"
    )
    print("\nCorollary 2 Policy Instrument Comparison (evaluated at n=10, F=$631m, r=0):")
    print(p6["policy_table"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 78)
    print("7. SECTION VII EXTENSIONS (PRICES, STRATEGIC INVESTORS & CATEGORY BIAS)")
    print("=" * 78)
    s7 = verify_section7_extensions()
    print(
        f"Share of avg-valuation error variance from background (n=10): "
        f"r=0 -> {s7['bg_error_variance_share_n10_r0_pct']:.1f}%, "
        f"r=0.5 -> {s7['bg_error_variance_share_n10_r05_pct']:.1f}%"
    )
    print(
        f"Adding 3 strategic cloud investors at F=$1bn: "
        f"+{s7['strategic_3_investors_at_1bn_delta_n']:.1f} to n, "
        f"only +{s7['strategic_3_investors_at_1bn_delta_neff']:.3f} to n_eff"
    )
    print(
        f"Category-level wrong consensus (+1.5 sigma bias): "
        f"winner funded {s7['wrong_consensus_winner_funded_pct']:.1f}% (consensus) vs "
        f"{s7['diverse_outsiders_winner_funded_pct']:.1f}% (diverse outsiders)"
    )

    # Persist structured JSON manifest for automated PDF generation
    p2_serializable = {k: v for k, v in p2.items() if k != "wtm_table"}
    p2_serializable["wtm_records"] = p2["wtm_table"].to_dict(orient="records")
    p6_serializable = {
        "required_pilot_pct_n10_r0": p6["required_pilot_pct_n10_r0"],
        "required_pilot_pct_n10_r05": p6["required_pilot_pct_n10_r05"],
        "ceilings_r0_base_vs_2x_bg": list(p6["ceilings_r0_base_vs_2x_bg"]),
        "ceilings_r05_base_vs_2x_bg": list(p6["ceilings_r05_base_vs_2x_bg"]),
        "policy_records": p6["policy_table"].to_dict(orient="records"),
    }
    save_results_manifest({
        "pareto_and_prop1": p1,
        "lemma1_and_rules": l1,
        "prop2_and_wtm": p2_serializable,
        "prop3_and_cor1": p3,
        "table1_records": t1.to_dict(orient="records"),
        "table_BI_records": t_bi.to_dict(orient="records"),
        "prop4_and_sec4": p4,
        "prop5_prop6_cor2": p6_serializable,
        "section7_extensions": s7,
    })
    print(f"\nSaved structured replication manifest to: {RESULTS_JSON_PATH}")
    print("All Propositions 1-6, Lemma 1, Corollaries 1-2, and Section VII checks verified!")


if __name__ == "__main__":
    main()
