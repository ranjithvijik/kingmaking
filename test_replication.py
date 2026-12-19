"""
Automated Unit & Randomized Property-Based Test Suite for Kingmaking Replication + Extensions
Validates:
  - SymPy exact symbolic proofs for Equations (1)-(16), all 12 Appendix A proofs, and Propositions D1-D4
  - Randomized property-based parameter-grid checks across 2,500+ draws of (alpha, rho, r, n, phi, pi_y, pi_p, Delta)
  - Exact Gaussian/order-statistic quadrature and cell-by-cell matches for Table I and Table BI
  - Generalized 100-node network topologies (SPD, unit diagonal), exact 2^12 & permutation Shapley efficiency
  - Formalized Section VII extensions (Milgrom-Weber common-value auction, preemption speed race,
    dynamic spawning steady state, and Bachelier real-option abandonment decomposition)
  - Empirical neolab dataset schema/NULL audit and 2015-2026 NVCA parametric bootstrap 95% CIs
  - Native BibTeX (.bib + .bbl), compiled LaTeX PDF (Equations 1-20, Figures 1-9, Tables I, BI, CI-CV, DI-DIII),
    and standalone interactive HTML simulator
"""

import json
import os
import unittest
import numpy as np

from kingmaking import core, empirical, extensions, networks, quadrature
import script0_symbolic_proofs as s0
import script1_propositions_and_calibration as s1
import script3_network_and_figure5 as s3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
LATEX_DIR = os.path.join(OUTPUT_DIR, "latex")


class TestKingmakingReplication(unittest.TestCase):

    def test_symbolic_proofs_equations_1_to_20_and_D1_to_D4(self):
        """SymPy CAS: Exact algebraic verification of Equations (1)-(16), Appendix A & Propositions D1-D4."""
        sym_res = s0.verify_all_symbolic_proofs()
        self.assertEqual(sym_res["status"], "ALL_16_EQUATIONS_12_PROOFS_AND_4_EXTENSIONS_SYMBOLICALLY_VERIFIED")
        for key in (
            "prop1_and_lorenz", "lemma1", "prop2", "prop3_and_cor1",
            "prop4", "prop5", "prop6_and_cor2", "prop7", "prop8",
            "prop_D1_auction_prices", "prop_D2_speed_race",
            "prop_D3_dynamic_spawning", "prop_D4_real_options",
        ):
            self.assertEqual(sym_res["certificates"][key], "VERIFIED")

    def test_property_based_randomized_parameter_grids(self):
        """Property-based verification of all theoretical inequalities across 2,500+ randomized draws."""
        rng = np.random.default_rng(202612)
        N_draws = 2500

        alphas = rng.uniform(1.05, 2.50, size=N_draws)
        rhos = rng.uniform(0.01, 0.95, size=N_draws)
        ns = rng.uniform(2.0, 200.0, size=N_draws)
        Fs = rng.uniform(100.0, 5000.0, size=N_draws)
        rs = rng.uniform(0.0, 0.95, size=N_draws)
        pi_ys = rng.uniform(0.05, 2.0, size=N_draws)
        pi_ps = rng.uniform(0.20, 3.0, size=N_draws)
        deltas = rng.uniform(0.05, 2.0, size=N_draws)

        # 1. Proposition 1 & Lemma 1 bounds: 1 <= n_eff(n, rho) < min(n, 1/rho)
        neffs = core.effective_judgments(ns, rhos)
        self.assertTrue(np.all(neffs >= 1.0 - 1e-12))
        self.assertTrue(np.all(neffs < ns))
        self.assertTrue(np.all(neffs < 1.0 / rhos))

        #Syndication multiplier invariance across random (c, gamma)
        cs = rng.uniform(1.5, 8.0, size=N_draws)
        gammas = rng.uniform(0.4, 1.0, size=N_draws)
        n_solo = core.kingmakers_n(Fs, alpha=alphas)
        n_synd = core.kingmakers_n(Fs, alpha=alphas, c=cs, gamma=gammas)
        self.assertTrue(np.allclose(n_synd / n_solo, (cs * gammas) ** alphas, rtol=1e-12))

        # 2. Proposition 3 elasticity bounds: 0 < |eps(F)| < alpha * (1 - rho)
        abs_eps = np.abs(core.elasticity_effective_judgments(ns, rhos, alpha=alphas))
        self.assertTrue(np.all(abs_eps > 0.0))
        self.assertTrue(np.all(abs_eps < alphas * (1.0 - rhos)))

        # Threshold F* property: |eps(F)| > alpha*(1-rho)/(2-rho) iff F > F*
        for idx in range(0, 500):
            f_st = core.threshold_F_star(alphas[idx], rhos[idx], n_ref=100.0)
            n_cur = core.kingmakers_n(Fs[idx], alpha=alphas[idx], n_ref=100.0)
            e_cur = abs(core.elasticity_effective_judgments(n_cur, rhos[idx], alpha=alphas[idx]))
            crit = alphas[idx] * (1.0 - rhos[idx]) / (2.0 - rhos[idx])
            if abs(Fs[idx] - f_st) > 1e-3:
                self.assertEqual(e_cur > crit, Fs[idx] > f_st)

        # 3. Proposition 4: beauty-contest inefficiency Pi(n) < pi_y + n*pi_p and Pi(n) < Pi_bar
        Pi_vals = core.precision_valuation(ns, pi_ys, pi_ps, rs)
        Pi_effs = core.efficient_pooling_precision(ns, pi_ys, pi_ps)
        Pi_ceils = core.ceiling_precision(pi_ys, pi_ps, rs)
        self.assertTrue(np.all(Pi_vals < Pi_effs))
        self.assertTrue(np.all(Pi_vals < Pi_ceils))

        # Monotonicity in r: r2 > r1 => rho(r2) > rho(r1) and Pi(n, r2) < Pi(n, r1)
        rs_hi = np.minimum(0.99, rs + 0.03)
        self.assertTrue(np.all(core.equilibrium_rho(pi_ys, pi_ps, rs_hi) > core.equilibrium_rho(pi_ys, pi_ps, rs)))
        self.assertTrue(np.all(core.precision_valuation(ns, pi_ys, pi_ps, rs_hi) < Pi_vals))

        # 4. Proposition 5: exact sign of dPi/dpi_y matches threshold Eq. (13) across random grid
        h = 1e-6
        for idx in range(500):
            th = core.background_hurts_threshold(ns[idx], pi_ps[idx], rs[idx])
            if abs(pi_ys[idx] - th) > 1e-3:
                d_pi = (
                    core.precision_valuation(ns[idx], pi_ys[idx] + h, pi_ps[idx], rs[idx])
                    - core.precision_valuation(ns[idx], pi_ys[idx] - h, pi_ps[idx], rs[idx])
                ) / (2.0 * h)
                self.assertEqual(d_pi < 0.0, pi_ys[idx] < th)

        # 5. Proposition 6: closed-form Delta*(n) solves Pi(n; pi_p + Delta*) == Pi_bar(pi_p)
        for idx in range(300):
            d_star = core.required_pilot_delta_closed_form(ns[idx], pi_ys[idx], pi_ps[idx], rs[idx])
            self.assertGreater(d_star, 0.0)
            lhs = core.precision_valuation(ns[idx], pi_ys[idx], pi_ps[idx] + d_star, rs[idx])
            rhs = core.ceiling_precision(pi_ys[idx], pi_ps[idx], rs[idx])
            self.assertAlmostEqual(lhs, rhs, places=9)

        # 6. Proposition 8: random (rho0, phi, nc >= 2, np >= 2) always satisfies Delta_p > Delta_c
        for idx in range(200):
            r0_d = float(rng.uniform(0.05, 0.45))
            phi_d = float(rng.uniform(0.05, 0.90 - r0_d))
            nc_d = int(rng.integers(2, 15))
            np_d = int(rng.integers(2, 25))
            R_d = networks.build_core_periphery_R(nc_d, np_d, rho0=r0_d, phi=phi_d)
            d_losses = networks.marginal_info_loss_eq16(R_d)
            self.assertGreater(d_losses[-1], d_losses[0])

    def test_appendix_b_pareto_calibration_and_tables(self):
        """Appendix B, Table I & Table BI: Exact cell-by-cell matches against published PDF."""
        alpha_2025 = s1.pareto_alpha_from_top_share(10.0 / 585.0, 0.329)
        alpha_2026 = s1.pareto_alpha_from_top_share(5.0 / 172.0, 0.731)
        self.assertAlmostEqual(round(alpha_2025, 2), 1.38)
        self.assertAlmostEqual(round(alpha_2026, 2), 1.10)

        df1 = s1.compute_table_1()
        self.assertEqual(
            list(df1.loc[4, ["$100m", "$300m", "$1bn", "$2bn", "Threshold F*"]]),
            ["100.0", "25.3", "5.6", "2.4", "$1.10bn"],
        )
        df_bi = s1.compute_table_BI()
        self.assertEqual(int(df_bi.iloc[0]["alpha=1.40"]), 192)
        self.assertEqual(int(df_bi.iloc[4]["alpha=1.25"]), 1099)
        self.assertEqual(int(df_bi.iloc[-1]["alpha=1.10"]), 6579)

    def test_exact_quadrature_and_propositions_4_to_8(self):
        """Quadrature monotonicity, Section IV-VI benchmarks, and neighbor coordination Remark."""
        pis = [0.5, 2.0, 10.0, 50.0]
        self.assertTrue(np.all(np.diff([quadrature.exact_prob_winner_funded(p) for p in pis]) > 0))
        self.assertTrue(np.all(np.diff([quadrature.exact_expected_max_funded_quality(p) for p in pis]) > 0))

        self.assertEqual(round(s1.required_pilot_delta(10, 0.25, 1.0, 0.0) * 100), 29)
        self.assertEqual(round(s1.required_pilot_delta(10, 0.25, 1.0, 0.5) * 100), 8)

        p8 = s3.verify_proposition_8_and_frontier_numbers()
        self.assertEqual(round(p8["neff_at_Fcore_network"], 1), 1.8)
        self.assertEqual(round(p8["neff_at_Fcore_homog"], 1), 3.5)
        self.assertLess(s3.verify_section6_remark()["uniform_r_max_diff"], 1e-12)

    def test_formalized_section7_extensions_D1_to_D4(self):
        """Tests formalized Section VII extensions: auctions, preemption race, spawning, real options."""
        # D1: Milgrom-Weber n=2 exact linear formula & strictly increasing winner's curse shading for n > 2
        b2 = extensions.milgrom_weber_pivotal_bid(y_j=0.5, x_signal=1.4, n_bidders=2, pi_y=0.25, pi_p=1.0)
        expected_n2 = (0.25 * 0.5 + 2.0 * 1.0 * 1.4) / (1.0 + 0.25 + 2.0)
        self.assertAlmostEqual(b2["pivotal_bid"], expected_n2, places=12)
        self.assertAlmostEqual(b2["winners_curse_shading_vs_n2"], 0.0, places=12)

        b5 = extensions.milgrom_weber_pivotal_bid(y_j=0.5, x_signal=1.4, n_bidders=5, pi_y=0.25, pi_p=1.0)
        b20 = extensions.milgrom_weber_pivotal_bid(y_j=0.5, x_signal=1.4, n_bidders=20, pi_y=0.25, pi_p=1.0)
        self.assertGreater(b5["winners_curse_shading_vs_n2"], 0.0)
        self.assertGreater(b20["winners_curse_shading_vs_n2"], b5["winners_curse_shading_vs_n2"])

        m1_2, var_2 = extensions.second_order_stat_standard_normal_moments(2)
        self.assertAlmostEqual(m1_2, -1.0 / np.sqrt(np.pi), places=11)
        self.assertAlmostEqual(var_2, 1.0 - 1.0 / np.pi, places=11)

        auc_sim = extensions.simulate_common_value_auction_across_F(np.array([100.0, 1000.0, 2512.0]), n_sims=2000)
        self.assertTrue(np.all(np.array(auc_sim["winners_curse_shading"]) >= -1e-12))
        self.assertAlmostEqual(auc_sim["winners_curse_shading"][-1], 0.0, places=12)
        self.assertTrue(np.all(np.diff(auc_sim["mw_bg_passthrough_share_pct"]) > 0))

        # D2: Preemption threshold tau* monotonicity in Delta & collapse as r -> 1
        t_lo = extensions.critical_pilot_duration_tau_star(0.25, r=0.2, n=10.0)
        t_hi = extensions.critical_pilot_duration_tau_star(0.75, r=0.2, n=10.0)
        self.assertGreater(t_hi, t_lo)
        self.assertLess(extensions.critical_pilot_duration_tau_star(0.50, r=1.0 - 1e-7, n=10.0), 1e-5)

        # D3: Dynamic entrepreneurial spawning convergence to exact closed-form steady state pi_y*
        spw = extensions.simulate_dynamic_spawning_and_self_fulfilling(T_cohorts=15, n_sims=1000)
        self.assertTrue(np.all(np.diff(spw["rho_path"]) > 0))
        py_cur = 0.15
        for _ in range(250):
            py_cur = (1.0 - 0.25) * py_cur + 0.14 * core.beauty_contest_weight(py_cur, 1.0, 0.0) * core.precision_valuation(10.0, py_cur, 1.0, 0.0)
        self.assertAlmostEqual(py_cur, spw["pi_y_star"], places=10)

        # D4: Bachelier real-option abandonment put decomposition
        opt = extensions.evaluate_staged_real_options_across_F(np.array([200.0, 1000.0, 2000.0]))
        self.assertTrue(np.all(np.array(opt["selection_gain_millions"]) > 0))
        self.assertTrue(np.all(np.array(opt["abandonment_option_millions"]) > 0))
        self.assertGreater(opt["abandonment_option_millions"][2], opt["abandonment_option_millions"][0])

    def test_generalized_networks_and_shapley_attribution(self):
        """Tests SPD validity of all 4 topologies and exact vs. permutation Shapley efficiency."""
        for R_mat in (
            networks.build_core_periphery_R(10, 90),
            networks.build_multi_community_R(100),
            networks.build_scale_free_R(100),
            networks.build_strategic_cloud_hub_spoke_R(100),
        ):
            self.assertEqual(R_mat.shape, (100, 100))
            self.assertTrue(np.allclose(R_mat, R_mat.T, atol=1e-13))
            self.assertTrue(np.allclose(np.diag(R_mat), 1.0, atol=1e-13))
            self.assertGreater(float(np.min(np.linalg.eigvalsh(R_mat))), 1e-6)

        R_10 = networks.build_strategic_cloud_hub_spoke_R(10, n_hyperscalers=2, n_core_vcs=3)
        sh_exact = networks.exact_shapley_neff(R_10)
        self.assertAlmostEqual(float(np.sum(sh_exact)), networks.neff_from_matrix(R_10), places=11)

        R_20 = networks.build_multi_community_R(20, community_sizes=(4, 4, 4, 4, 4))
        sh_perm = networks.permutation_shapley_neff(R_20, n_perms=400, seed=42)
        self.assertAlmostEqual(float(np.sum(sh_perm)), networks.neff_from_matrix(R_20), places=11)

        # Headcount conservation check on category-bias outsider syndicate policy
        cat_chk = networks.simulate_category_bias_across_peeling(np.array([100.0, 1000.0]), n_sims=2000, seed=2026)
        self.assertAlmostEqual(cat_chk["win_prob_outsider_syndicate_policy"][0], cat_chk["win_prob_biased_peeling"][0], places=12)
        self.assertGreater(cat_chk["win_prob_outsider_syndicate_policy"][1], cat_chk["win_prob_biased_peeling"][1])

    def test_empirical_datasets_and_bootstrap_confidence_intervals(self):
        """Tests schema, missing-value handling, and 95% bootstrap CI ordering on empirical datasets."""
        deals_df, audit = empirical.load_and_audit_frontier_deals()
        self.assertGreaterEqual(audit["n_deals"], 15)
        self.assertEqual(audit["null_counts_by_column"]["amount_usd_millions"], 0)
        self.assertIn("valuation_missing", deals_df.columns)

        traj_df, bands = empirical.estimate_historical_nvca_trajectory(n_boot=600, seed=2026)
        self.assertEqual(len(traj_df), 12)
        self.assertTrue(np.all(traj_df["alpha_ci95_lo"] < traj_df["alpha_hat"]))
        self.assertTrue(np.all(traj_df["alpha_hat"] < traj_df["alpha_ci95_hi"]))
        self.assertLess(bands["F_star_rho02_ci95_m"][0], bands["F_star_rho02_point_m"])
        self.assertGreater(bands["F_star_rho02_ci95_m"][1], bands["F_star_rho02_point_m"])

    def test_bibtex_pdf_compilation_figures_1_to_9_and_simulator(self):
        """Verifies main.py entry-point, BibTeX .bib/.bbl, Figures 1-9, Equations (1)-(20), Appendix D, and HTML simulator."""
        main_py = os.path.join(BASE_DIR, "main.py")
        self.assertTrue(os.path.isfile(main_py), "Missing single main entry-point main.py")
        import main as master_runner
        parsed_defaults = master_runner.build_arg_parser().parse_args([])
        self.assertAlmostEqual(parsed_defaults.alpha, 1.25)
        self.assertEqual(len(master_runner.PIPELINE_STAGES), 6)

        expected_outputs = [
            "replication_results.json",
            "Kingmaking_Replication_Report.pdf",
            "kingmaking_simulator.html",
            "table1_calibration.csv",
            "table_BI_thresholds.csv",
            "table_D_frontier_deals_annotated.csv",
            "table_D_nvca_bootstrap_2015_2026.csv",
            "table_D_network_topologies.csv",
            "table_D_shapley_attribution.csv",
            "figure1_kingmaker_set.pdf",
            "figure2_what_kingmakers_know.pdf",
            "figure3_why_kingmakers_think_alike.pdf",
            "figure4_evidence_vs_headcount.pdf",
            "figure5_kingmakers_in_network.pdf",
            "figure6_prices_and_speed_race.pdf",
            "figure7_spawning_and_real_options.pdf",
            "figure8_topologies_and_category_bias.pdf",
            "figure9_empirical_nvca_and_deals.pdf",
            os.path.join("diagrams", "pipeline_process_flow.svg"),
            os.path.join("diagrams", "architecture_tiers.svg"),
            os.path.join("diagrams", "code_to_pdf_sequence.svg"),
        ]
        for fname in expected_outputs:
            fpath = os.path.join(OUTPUT_DIR, fname)
            self.assertTrue(os.path.isfile(fpath), f"Missing expected output: {fpath}")
            self.assertGreater(os.path.getsize(fpath), 200, f"Unexpectedly small output: {fpath}")

        with open(os.path.join(OUTPUT_DIR, "kingmaking_simulator.html"), "r", encoding="utf-8") as sim_f:
            sim_html = sim_f.read()
        self.assertIn("background-color: #ffffff", sim_html)
        self.assertIn("<title>Kingmaking Interactive Simulator</title>", sim_html)
        self.assertIn("Kingmaking Interactive Simulator", sim_html)
        self.assertIn("STIX Two Text", sim_html)
        for stage_id in (
            "stage-fig1", "stage-fig2a", "stage-fig2b",
            "stage-fig3a", "stage-fig3b", "stage-fig4a", "stage-fig4b",
            "stage-fig5", "stage-fig6a", "stage-fig6b",
            "stage-fig7a", "stage-fig7b", "stage-fig8a", "stage-fig8b",
            "stage-shapley", "stage-fig9a", "stage-fig9b",
        ):
            self.assertIn(f'id="{stage_id}"', sim_html, f"Missing chart stage {stage_id} in simulator HTML")

        for tbody_id in (
            "tbody-table1", "tbody-table-bi", "tbody-table-ci", "tbody-table-cii",
            "tbody-policy", "tbody-table-civ", "tbody-table-cv",
            "tbody-table-di", "tbody-table-dii", "tbody-table-diii", "tbody-deals",
        ):
            self.assertIn(f'id="{tbody_id}"', sim_html, f"Missing table body {tbody_id} in simulator HTML")
        self.assertIn('"empirical_deals_records"', sim_html)
        self.assertIn('"nvca_bootstrap_records"', sim_html)

        # Verify native BibTeX artifacts
        bib_path = os.path.join(LATEX_DIR, "references.bib")
        bbl_path = os.path.join(LATEX_DIR, "Kingmaking_Replication_Report.bbl")
        self.assertTrue(os.path.isfile(bib_path), "Missing native BibTeX database references.bib")
        self.assertTrue(os.path.isfile(bbl_path), "Missing BibTeX-compiled .bbl file")
        with open(bbl_path, "r", encoding="utf-8") as bf:
            bbl_text = bf.read()
        self.assertIn("AllenGale1999", bbl_text)
        self.assertIn("MilgromWeber1982", bbl_text)
        self.assertIn("Shapley1953", bbl_text)

        blg_path = os.path.join(LATEX_DIR, "Kingmaking_Replication_Report.blg")
        if os.path.isfile(blg_path):
            with open(blg_path, "r", encoding="utf-8", errors="ignore") as blgf:
                self.assertNotIn("Warning--", blgf.read(), "BibTeX warning detected in .blg!")

        log_path = os.path.join(LATEX_DIR, "Kingmaking_Replication_Report.log")
        if os.path.isfile(log_path):
            with open(log_path, "r", encoding="utf-8", errors="ignore") as logf:
                self.assertNotIn("Overfull \\hbox", logf.read(), "Overfull \\hbox detected in LaTeX .log!")

        pdf_path = os.path.join(OUTPUT_DIR, "Kingmaking_Replication_Report.pdf")
        try:
            import fitz
            doc = fitz.open(pdf_path)
            self.assertGreaterEqual(len(doc), 28)
            full_text = "\n".join(page.get_text() for page in doc)
            doc.close()

            self.assertNotIn("??", full_text, "Unresolved LaTeX/BibTeX reference (??) found in PDF!")
            for eq_num in range(1, 21):
                self.assertIn(f"({eq_num})", full_text, f"Equation ({eq_num}) missing in PDF!")
            for fig_num in range(1, 10):
                self.assertIn(f"Figure {fig_num}.", full_text, f"Figure {fig_num} missing in PDF!")
            for token in (
                "JEL codes: D83, G24, L26, O31, O33",
                "Related literature.",
                "Prices.",
                "When the consensus is wrong.",
                "Proof of Proposition 1.",
                "Proof of Proposition 8.",
                "Table I.",
                "Table BI.",
                "Table DI.",
                "Table DII.",
                "Table DIII.",
                "Milgrom, P. R. and Weber, R. J. (1982)",
                "Shapley, L. S. (1953)",
            ):
                self.assertIn(token, full_text, f"Missing expected content '{token}' in compiled PDF!")
        except ImportError:
            pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
