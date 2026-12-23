"""
Automated Unit, AST, Boundary & Randomized Property-Based Test Suite
for Kingmaking (Zava 2026) Replication + Formalized Extensions.

Validates:
  1. SymPy symbolic verification of Equations (1)-(20), Appendix A, and Propositions D1-D4
  2. AST guarantee of zero removable ``assert`` statements across all production modules & scripts
  3. Config validation, cross-field SPD constraints (rho + phi < 1), and replicate vs. scenario mode
  4. Lock-safe atomic manifest writes and explicit ValidationError on malformed JSON
  5. Mixed scalar/array NumPy broadcasting across all public core analytical functions
  6. Multi-order quadrature & composite-grid convergence across extreme Pi and M regimes
  7. Matrix boundary validation, forced permutation-Shapley accuracy at n=10 & n=13, odd-M & exact-$1bn checks
  8. Finite-sample median-unbiased Pareto estimator reproducing observed top-k shares, firm/fund harmonization,
     absence of fake CIs on synthetic historical benchmarks, and Frontier Calibration Sensitivity Band
  9. HTML-safe inline <script> JSON escaping and dual-mode (native LaTeX+BibTeX vs. Matplotlib fallback) PDF contract
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np
import pandas as pd

from kingmaking import KingmakingConfig, ValidationError, core, empirical, extensions, networks, quadrature, require
import script0_symbolic_proofs as s0
import script1_propositions_and_calibration as s1
import script3_network_and_figure5 as s3
import script4_generate_pdf as s4

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
LATEX_DIR = os.path.join(OUTPUT_DIR, "latex")


class TestKingmakingReplication(unittest.TestCase):

    def test_zero_removable_assert_statements_and_require_under_O(self):
        """AST audit: zero bare ``assert`` statements in production modules & stage scripts."""
        with self.assertRaises(ValidationError):
            require(False, "unconditional validation check")

        checked_files = [
            os.path.join(BASE_DIR, "main.py"),
            os.path.join(BASE_DIR, "script0_symbolic_proofs.py"),
            os.path.join(BASE_DIR, "script1_propositions_and_calibration.py"),
            os.path.join(BASE_DIR, "script2_figures_1_to_4.py"),
            os.path.join(BASE_DIR, "script3_network_and_figure5.py"),
            os.path.join(BASE_DIR, "script4_generate_pdf.py"),
            os.path.join(BASE_DIR, "script5_extensions_networks_empirical.py"),
            os.path.join(BASE_DIR, "kingmaking", "__init__.py"),
            os.path.join(BASE_DIR, "kingmaking", "core.py"),
            os.path.join(BASE_DIR, "kingmaking", "quadrature.py"),
            os.path.join(BASE_DIR, "kingmaking", "networks.py"),
            os.path.join(BASE_DIR, "kingmaking", "extensions.py"),
            os.path.join(BASE_DIR, "kingmaking", "empirical.py"),
        ]
        for fpath in checked_files:
            with open(fpath, "r", encoding="utf-8") as src_f:
                tree = ast.parse(src_f.read(), filename=fpath)
            assert_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
            self.assertEqual(
                len(assert_nodes),
                0,
                f"Removable bare 'assert' found in {os.path.basename(fpath)} at line(s) "
                f"{[n.lineno for n in assert_nodes]}; use kingmaking.require() instead.",
            )

    def test_config_validation_mode_separation_and_scenario_propagation(self):
        """Config domain/finiteness/cross-field checks and immutable replicate vs. scenario propagation."""
        base_cfg = KingmakingConfig()
        self.assertEqual(base_cfg.mode, "replicate")
        self.assertTrue(base_cfg.is_paper_model_params)
        self.assertTrue(base_cfg.is_exact_replication_seed)
        self.assertTrue(base_cfg.is_paper_baseline)

        # Frozen dataclass: post-validation mutation is impossible
        with self.assertRaises(FrozenInstanceError):
            base_cfg.alpha = 1.50  # type: ignore[misc]

        # Replicate mode with custom seed/bootstrap_draws flips is_paper_baseline False while keeping model params True
        reseed_cfg = KingmakingConfig(mode="replicate", seed=9999, bootstrap_draws=500)
        self.assertTrue(reseed_cfg.is_paper_model_params)
        self.assertFalse(reseed_cfg.is_exact_replication_seed)
        self.assertFalse(reseed_cfg.is_paper_baseline)

        # Immutable replicate mode rejects non-baseline economic or structural parameters
        with self.assertRaises(ValidationError):
            KingmakingConfig(mode="replicate", alpha=1.40)
        with self.assertRaises(ValidationError):
            KingmakingConfig(mode="replicate", r_risk=0.25)
        with self.assertRaises(ValidationError):
            KingmakingConfig(mode="replicate", psi_pilot=0.20)

        # Domain & cross-field bounds rejected even in scenario mode (including negative seeds)
        invalid_kwargs_list = [
            {"mode": "invalid_mode"},
            {"mode": "scenario", "seed": -1},
            {"mode": "replicate", "seed": -5},
            {"mode": "scenario", "alpha": 1.0},
            {"mode": "scenario", "alpha": float("nan")},
            {"mode": "scenario", "rho": 0.0},
            {"mode": "scenario", "rho": 1.0},
            {"mode": "scenario", "rho": float("inf")},
            {"mode": "scenario", "phi": -0.05},
            {"mode": "scenario", "rho": 0.60, "phi": 0.40},  # rho + phi >= 1 -> singular core matrix
            {"mode": "scenario", "n_ref": 0.0},
            {"mode": "scenario", "pi_y": -0.1},
            {"mode": "scenario", "pi_p": 0.0},
            {"mode": "scenario", "r_risk": 1.0},
            {"mode": "scenario", "r_risk": -0.1},
            {"mode": "scenario", "pilot_boost": 0.0},
            {"mode": "scenario", "psi_pilot": 0.0},
            {"mode": "scenario", "psi_pilot": 1.0},
            {"mode": "scenario", "lambda_race": 0.0},
            {"mode": "scenario", "sigma_V_scale": -1.0},
            {"mode": "scenario", "delta_y_decay": 1.0},
            {"mode": "scenario", "theta_cat_bias": -0.1},
            {"mode": "scenario", "m_funded": 100, "M_candidates": 100},
            {"mode": "scenario", "bootstrap_draws": 10},
            {"mode": "scenario", "alpha": True},
        ]
        for bad_kw in invalid_kwargs_list:
            with self.assertRaises(ValidationError, msg=f"Expected ValidationError for {bad_kw}"):
                KingmakingConfig(**bad_kw)

        # Valid scenario mode propagates custom parameters through stage verifiers
        scen_cfg = KingmakingConfig(
            mode="scenario",
            alpha=1.40,
            rho=0.25,
            phi=0.25,
            n_ref=80.0,
            pi_y=0.30,
            pi_p=1.20,
            r_risk=0.30,
            pilot_boost=0.60,
            bootstrap_draws=100,
            seed=99,
        )
        self.assertFalse(scen_cfg.is_paper_baseline)
        p3_scen = s1.verify_prop3_and_corollary1(scen_cfg)
        self.assertAlmostEqual(
            p3_scen["F_star_active_millions"],
            core.threshold_F_star(1.40, 0.25, n_ref=80.0),
            places=9,
        )
        p6_scen = s1.verify_prop5_prop6_and_corollary2(scen_cfg)
        self.assertIn("+60%", p6_scen["policy_table"]["Policy Instrument"].iloc[4])
        self.assertIn("r=0.3", p6_scen["policy_table"]["Policy Instrument"].iloc[0])
        p8_scen = s3.verify_proposition_8_and_frontier_numbers(scen_cfg)
        self.assertAlmostEqual(p8_scen["core_ceiling"], 1.0 / (0.25 + 0.25), places=11)

    def test_atomic_manifest_and_corrupt_json_rejection(self):
        """Atomic manifest merge and explicit failure on corrupted JSON state."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            mpath = os.path.join(tmp_dir, "replication_results.json")
            core.save_results_manifest({"stage_a": 1}, json_path=mpath)
            core.save_results_manifest({"stage_b": 2}, json_path=mpath)
            loaded = core.load_results_manifest(mpath)
            self.assertEqual(loaded, {"stage_a": 1, "stage_b": 2})
            leftovers = [fn for fn in os.listdir(tmp_dir) if fn.startswith(".tmp_")]
            self.assertEqual(leftovers, [])

            # Non-finite values (NaN / Infinity) must be rejected on write AND read (RFC-8259)
            with self.assertRaises(ValidationError):
                core.save_results_manifest({"bad_nan": float("nan")}, json_path=mpath)
            with self.assertRaises(ValidationError):
                core.save_results_manifest({"bad_inf": float("inf")}, json_path=mpath)

            df_nan = pd.DataFrame({"yr": [2020, 2025], "ci_lo": [np.nan, 1.05]})
            recs = empirical.dataframe_to_strict_json_records(df_nan)
            self.assertIsNone(recs[0]["ci_lo"])
            self.assertEqual(recs[1]["ci_lo"], 1.05)
            strict_dumped = json.dumps(recs, allow_nan=False)
            self.assertIn("null", strict_dumped)

            with open(mpath, "w", encoding="utf-8") as nan_f:
                nan_f.write('{"legacy_nan": NaN}')
            with self.assertRaises(ValidationError):
                core.load_results_manifest(mpath)

            # Overflowed numeric JSON literal (1e999 -> inf) and duplicate object keys must raise ValidationError
            with open(mpath, "w", encoding="utf-8") as ovf_f:
                ovf_f.write('{"overflow_val": 1e999}')
            with self.assertRaises(ValidationError):
                core.load_results_manifest(mpath)

            with open(mpath, "w", encoding="utf-8") as dup_f:
                dup_f.write('{"dup": 1, "dup": 2}')
            with self.assertRaises(ValidationError):
                core.load_results_manifest(mpath)

            # 0-dimensional NumPy arrays must normalize cleanly without TypeError
            self.assertAlmostEqual(core.normalize_for_strict_json(np.array(3.14159)), 3.14159, places=12)
            with self.assertRaises(ValidationError):
                core.normalize_for_strict_json(np.array(float("nan")))

            # Config-fingerprint mismatch must reject mixed-scenario merges unless allow_config_replace=True
            fp_mpath = os.path.join(tmp_dir, "fingerprinted.json")
            base_c = KingmakingConfig()
            scen_c = KingmakingConfig(mode="scenario", alpha=1.40)
            core.save_results_manifest({"stage_1": "ok"}, json_path=fp_mpath, expected_config=base_c)
            with self.assertRaises(ValidationError):
                core.save_results_manifest({"stage_2": "mixed"}, json_path=fp_mpath, expected_config=scen_c)
            core.save_results_manifest(
                {"stage_1": "replaced"},
                json_path=fp_mpath,
                expected_config=scen_c,
                allow_config_replace=True,
            )
            self.assertEqual(core.load_results_manifest(fp_mpath)["config_fingerprint"], scen_c.fingerprint)

            # Corrupt existing manifest must raise ValidationError, never silently reset to {}
            with open(mpath, "w", encoding="utf-8") as bad_f:
                bad_f.write("{corrupt json")
            with self.assertRaises(ValidationError):
                core.save_results_manifest({"stage_c": 3}, json_path=mpath)
            with self.assertRaises(ValidationError):
                core.load_results_manifest(mpath)

            # Cross-process non-blocking whole-build advisory lock contention check
            lock_path = os.path.join(tmp_dir, ".kingmaking_build.lock")
            with core.advisory_file_lock(lock_path, blocking=False):
                probe = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        (
                            "import sys\n"
                            f"sys.path.insert(0, {BASE_DIR!r})\n"
                            "from kingmaking import ValidationError\n"
                            "from kingmaking.core import advisory_file_lock\n"
                            "try:\n"
                            f"    with advisory_file_lock({lock_path!r}, blocking=False): pass\n"
                            "except ValidationError:\n"
                            "    sys.exit(42)\n"
                            "sys.exit(0)"
                        ),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(probe.returncode, 42, f"Expected lock contention exit 42, got {probe.returncode}: {probe.stderr}")

    def test_mixed_scalar_and_array_broadcasting(self):
        """All public analytical functions broadcast mixed scalar and array inputs without TypeError."""
        arr3 = np.array([0.10, 0.25, 0.50])
        c_res = core.ceiling_precision(arr3, 1.0, 0.0)
        self.assertIsInstance(c_res, np.ndarray)
        self.assertEqual(c_res.shape, (3,))
        self.assertIsInstance(core.ceiling_precision(0.25, 1.0, 0.0), float)

        ep_res = core.efficient_pooling_precision(10, arr3, 1.0)
        self.assertIsInstance(ep_res, np.ndarray)
        self.assertEqual(ep_res.shape, (3,))
        self.assertIsInstance(core.efficient_pooling_precision(10, 0.25, 1.0), float)

        ej_res = core.effective_judgments(10, arr3)
        self.assertIsInstance(ej_res, np.ndarray)
        self.assertEqual(ej_res.shape, (3,))

        kn_res = core.kingmakers_n(1000.0, alpha=np.array([1.10, 1.25, 1.40]))
        self.assertIsInstance(kn_res, np.ndarray)
        self.assertEqual(kn_res.shape, (3,))

        bc_res = core.beauty_contest_weight(arr3, 1.0, 0.2)
        self.assertIsInstance(bc_res, np.ndarray)
        self.assertEqual(bc_res.shape, (3,))

        # Overflow-free evaluation of correlation_r_Pi at extreme float64 inputs
        self.assertEqual(core.correlation_r_Pi(1e300, sigma_q=1e100), 1.0)
        self.assertEqual(core.equilibrium_rho(1e300, 1e300, 0.0), 0.5)

        # Public API domain and finiteness guards
        for bad_call in (
            lambda: core.kingmakers_n(-10.0),
            lambda: core.kingmakers_n(float("nan")),
            lambda: core.effective_judgments(0.0, 0.2),
            lambda: core.effective_judgments(10.0, 1.2),
            lambda: core.precision_valuation(10.0, -0.1, 1.0, 0.0),
            lambda: core.precision_valuation(10.0, 0.25, 1.0, 1.2),
            lambda: core.threshold_F_star(1.0, 0.2),
        ):
            with self.assertRaises(ValidationError):
                bad_call()

    def test_symbolic_proofs_equations_1_to_20_and_D1_to_D4(self):
        """SymPy CAS: Exact algebraic verification of Equations (1)-(20), Appendix A & Propositions D1-D4."""
        sym_res = s0.verify_all_symbolic_proofs()
        self.assertEqual(sym_res["status"], "ALL_20_EQUATIONS_12_PROOFS_AND_4_EXTENSIONS_SYMBOLICALLY_VERIFIED")
        self.assertTrue(sym_res["optimized_bytecode_safe"])
        for key in (
            "prop1_and_lorenz",
            "lemma1",
            "prop2",
            "prop3_and_cor1",
            "prop4",
            "prop5",
            "prop6_and_cor2",
            "prop7",
            "prop8",
            "prop_D1_auction_prices",
            "prop_D2_speed_race",
            "prop_D3_dynamic_spawning",
            "prop_D4_real_options",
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

        neffs = core.effective_judgments(ns, rhos)
        self.assertTrue(np.all(neffs >= 1.0 - 1e-12))
        self.assertTrue(np.all(neffs < ns))
        self.assertTrue(np.all(neffs < 1.0 / rhos))

        cs = rng.uniform(1.5, 8.0, size=N_draws)
        gammas = rng.uniform(0.4, 1.0, size=N_draws)
        n_solo = core.kingmakers_n(Fs, alpha=alphas)
        n_synd = core.kingmakers_n(Fs, alpha=alphas, c=cs, gamma=gammas)
        self.assertTrue(np.allclose(n_synd / n_solo, (cs * gammas) ** alphas, rtol=1e-11))

        abs_eps = np.abs(core.elasticity_effective_judgments(ns, rhos, alpha=alphas))
        self.assertTrue(np.all(abs_eps > 0.0))
        self.assertTrue(np.all(abs_eps < alphas * (1.0 - rhos)))

        for idx in range(500):
            f_st = core.threshold_F_star(alphas[idx], rhos[idx], n_ref=100.0)
            n_cur = core.kingmakers_n(Fs[idx], alpha=alphas[idx], n_ref=100.0)
            e_cur = abs(core.elasticity_effective_judgments(n_cur, rhos[idx], alpha=alphas[idx]))
            crit = alphas[idx] * (1.0 - rhos[idx]) / (2.0 - rhos[idx])
            if abs(Fs[idx] - f_st) > 1e-3:
                self.assertEqual(e_cur > crit, Fs[idx] > f_st)

        Pi_vals = core.precision_valuation(ns, pi_ys, pi_ps, rs)
        Pi_effs = core.efficient_pooling_precision(ns, pi_ys, pi_ps)
        Pi_ceils = core.ceiling_precision(pi_ys, pi_ps, rs)
        self.assertTrue(np.all(Pi_vals < Pi_effs))
        self.assertTrue(np.all(Pi_vals < Pi_ceils))

        rs_hi = np.minimum(0.99, rs + 0.03)
        self.assertTrue(np.all(core.equilibrium_rho(pi_ys, pi_ps, rs_hi) > core.equilibrium_rho(pi_ys, pi_ps, rs)))
        self.assertTrue(np.all(core.precision_valuation(ns, pi_ys, pi_ps, rs_hi) < Pi_vals))

        h = 1e-6
        for idx in range(500):
            th = core.background_hurts_threshold(ns[idx], pi_ps[idx], rs[idx])
            if abs(pi_ys[idx] - th) > 1e-3:
                d_pi = (
                    core.precision_valuation(ns[idx], pi_ys[idx] + h, pi_ps[idx], rs[idx])
                    - core.precision_valuation(ns[idx], pi_ys[idx] - h, pi_ps[idx], rs[idx])
                ) / (2.0 * h)
                self.assertEqual(d_pi < 0.0, pi_ys[idx] < th)

        for idx in range(300):
            d_star = core.required_pilot_delta_closed_form(ns[idx], pi_ys[idx], pi_ps[idx], rs[idx])
            self.assertGreater(d_star, 0.0)
            lhs = core.precision_valuation(ns[idx], pi_ys[idx], pi_ps[idx] + d_star, rs[idx])
            rhs = core.ceiling_precision(pi_ys[idx], pi_ps[idx], rs[idx])
            self.assertAlmostEqual(lhs, rhs, places=8)

        for _ in range(200):
            r0_d = float(rng.uniform(0.05, 0.45))
            phi_d = float(rng.uniform(0.05, 0.90 - r0_d))
            nc_d = int(rng.integers(2, 15))
            np_d = int(rng.integers(2, 25))
            R_d = networks.build_core_periphery_R(nc_d, np_d, rho0=r0_d, phi=phi_d)
            d_losses = networks.marginal_info_loss_eq16(R_d)
            self.assertGreater(d_losses[-1], d_losses[0])

    def test_appendix_b_pareto_calibration_and_tables(self):
        """Appendix B, Table I & Table BI: Exact cell-by-cell matches against published PDF."""
        alpha_2025 = core.pareto_alpha_from_top_share(10.0 / 585.0, 0.329)
        alpha_2026 = core.pareto_alpha_from_top_share(5.0 / 172.0, 0.731)
        self.assertAlmostEqual(round(alpha_2025, 2), 1.38)
        self.assertAlmostEqual(round(alpha_2026, 2), 1.10)

        df1 = core.compute_table_1()
        self.assertEqual(
            list(df1.loc[4, ["$100m", "$300m", "$1bn", "$2bn", "Threshold F*"]]),
            ["100.0", "25.3", "5.6", "2.4", "$1.10bn"],
        )
        df_bi = core.compute_table_BI()
        self.assertEqual(int(df_bi.iloc[0]["alpha=1.40"]), 192)
        self.assertEqual(int(df_bi.iloc[4]["alpha=1.25"]), 1099)
        self.assertEqual(int(df_bi.iloc[-1]["alpha=1.10"]), 6579)

    def test_quadrature_convergence_and_propositions_4_to_8(self):
        """Multi-order quadrature convergence, Section IV-VI benchmarks, and neighbor Remark."""
        conv = quadrature.audit_quadrature_convergence(
            Pi_values=(0.05, 1.0, 4.5, 50.0),
            M_values=(20, 100, 500),
            m=5,
        )
        self.assertLess(conv["max_lambda_tail_diff"], 1e-11)
        self.assertLess(conv["max_prob_quad_96_vs_128_diff"], 5e-5)
        self.assertLess(conv["max_emax_grid_320_vs_640_diff"], 3e-3)

        pis = [0.5, 2.0, 10.0, 50.0]
        self.assertTrue(np.all(np.diff([quadrature.exact_prob_winner_funded(p) for p in pis]) > 0))
        self.assertTrue(np.all(np.diff([quadrature.exact_expected_max_funded_quality(p) for p in pis]) > 0))

        self.assertEqual(round(core.required_pilot_delta(10, 0.25, 1.0, 0.0) * 100), 29)
        self.assertEqual(round(core.required_pilot_delta(10, 0.25, 1.0, 0.5) * 100), 8)

        base_cfg = KingmakingConfig()
        p8 = s3.verify_proposition_8_and_frontier_numbers(base_cfg)
        self.assertEqual(round(p8["neff_at_Fcore_network"], 1), 1.8)
        self.assertEqual(round(p8["neff_at_Fcore_homog"], 1), 3.5)
        self.assertLess(s3.verify_section6_remark(base_cfg)["uniform_r_max_diff"], 1e-12)

    def test_formalized_section7_extensions_D1_to_D4(self):
        """Tests formalized Section VII extensions: auctions, preemption race, spawning, real options."""
        b2 = extensions.milgrom_weber_pivotal_bid(y_j=0.5, x_signal=1.4, n_bidders=2, pi_y=0.25, pi_p=1.0)
        expected_n2 = (0.25 * 0.5 + 2.0 * 1.0 * 1.4) / (1.0 + 0.25 + 2.0)
        self.assertAlmostEqual(b2["pivotal_bid"], expected_n2, places=10)
        self.assertAlmostEqual(b2["winners_curse_shading_vs_n2"], 0.0, places=10)

        b5 = extensions.milgrom_weber_pivotal_bid(y_j=0.5, x_signal=1.4, n_bidders=5, pi_y=0.25, pi_p=1.0)
        b20 = extensions.milgrom_weber_pivotal_bid(y_j=0.5, x_signal=1.4, n_bidders=20, pi_y=0.25, pi_p=1.0)
        self.assertGreater(b5["winners_curse_shading_vs_n2"], 0.0)
        self.assertGreater(b20["winners_curse_shading_vs_n2"], b5["winners_curse_shading_vs_n2"])

        m1_2, var_2 = extensions.second_order_stat_standard_normal_moments(2)
        self.assertAlmostEqual(m1_2, -1.0 / np.sqrt(np.pi), places=9)
        self.assertAlmostEqual(var_2, 1.0 - 1.0 / np.pi, places=9)

        auc_sim = extensions.simulate_common_value_auction_across_F(np.array([100.0, 1000.0, 2512.0]), n_sims=2000)
        self.assertGreaterEqual(auc_sim["n_bidders_floored_at_2_grid_points"], 1)
        self.assertTrue(np.all(np.array(auc_sim["winners_curse_shading"]) >= -1e-12))
        self.assertAlmostEqual(auc_sim["winners_curse_shading"][-1], 0.0, places=10)
        self.assertTrue(np.all(np.diff(auc_sim["mw_bg_passthrough_share_pct"]) > 0))

        t_lo = extensions.critical_pilot_duration_tau_star(0.25, r=0.2, n=10.0)
        t_hi = extensions.critical_pilot_duration_tau_star(0.75, r=0.2, n=10.0)
        self.assertGreater(t_hi, t_lo)
        self.assertLess(extensions.critical_pilot_duration_tau_star(0.50, r=1.0 - 1e-7, n=10.0), 1e-5)

        # Fractional pilot_boost unit consistency when pi_p != 1.0 (e.g., pi_p=2.0, pilot_boost=0.50 => Delta_abs=1.0)
        race_pip2 = extensions.analyze_speed_vs_evidence_race(
            n=10.0,
            pi_y=0.25,
            pi_p=2.0,
            active_r=0.0,
            pilot_boost=0.50,
            lambda_race=0.25,
        )
        expected_tau_pip2 = extensions.critical_pilot_duration_tau_star(
            1.0, r=0.0, n=10.0, pi_y=0.25, pi_p=2.0, lambda_race=0.25
        ) * 12.0
        self.assertAlmostEqual(race_pip2["active_delta_pi_p_abs"], 1.0, places=12)
        self.assertAlmostEqual(race_pip2["tau_star_active_config_months"], expected_tau_pip2, places=12)
        self.assertGreater(race_pip2["tau_star_active_config_months"], 0.80)

        spw = extensions.simulate_dynamic_spawning_and_self_fulfilling(T_cohorts=15, n_sims=777, batch_size=300)
        self.assertFalse(spw["interior_regime_adjusted"])
        self.assertEqual(spw["equilibrium_regime"], "interior_positive")
        spw_bnd = extensions.simulate_dynamic_spawning_and_self_fulfilling(n=1.5, T_cohorts=6, n_sims=200, batch_size=200)
        self.assertFalse(spw_bnd["interior_regime_adjusted"])
        self.assertEqual(spw_bnd["equilibrium_regime"], "boundary_zero")
        self.assertEqual(spw_bnd["n_spawning_headcount"], 1.5)
        self.assertEqual(spw_bnd["rho_star"], 0.0)
        spw_opt = extensions.simulate_dynamic_spawning_and_self_fulfilling(
            n=1.5, T_cohorts=6, n_sims=200, batch_size=200, allow_headcount_adjustment=True
        )
        self.assertTrue(spw_opt["interior_regime_adjusted"])
        self.assertEqual(spw_opt["equilibrium_regime"], "adjusted_interior_opt_in")
        self.assertEqual(spw_opt["requested_n"], 1.5)
        self.assertTrue(np.all(np.diff(spw["rho_path"]) > 0))
        py_cur = 0.15
        for _ in range(250):
            py_cur = (1.0 - 0.25) * py_cur + 0.14 * core.beauty_contest_weight(py_cur, 1.0, 0.0) * core.precision_valuation(10.0, py_cur, 1.0, 0.0)
        self.assertAlmostEqual(py_cur, spw["pi_y_star"], places=9)

        opt = extensions.evaluate_staged_real_options_across_F(np.array([200.0, 1000.0, 2000.0]))
        self.assertTrue(np.all(np.array(opt["selection_gain_millions"]) > 0))
        self.assertTrue(np.all(np.array(opt["abandonment_option_millions"]) > 0))
        self.assertGreater(opt["abandonment_option_millions"][2], opt["abandonment_option_millions"][0])

    def test_networks_matrix_validation_forced_shapley_and_odd_M(self):
        """Tests matrix boundary validation, forced permutation Shapley at n=10 & n=13, odd M, and exact $1bn."""
        for R_mat in (
            networks.build_core_periphery_R(10, 90),
            networks.build_multi_community_R(100),
            networks.build_scale_free_R(100),
            networks.build_strategic_cloud_hub_spoke_R(100),
        ):
            self.assertEqual(R_mat.shape, (100, 100))
            self.assertTrue(np.allclose(R_mat, R_mat.T, atol=1e-12))
            self.assertTrue(np.allclose(np.diag(R_mat), 1.0, atol=1e-12))
            self.assertGreater(float(np.min(np.linalg.eigvalsh(R_mat))), 1e-6)

        # Row-stochastic graph contract enforcement in solve_network_beauty_contest
        valid_G = np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
        bc_sol = networks.solve_network_beauty_contest(valid_G, r_vec=0.4)
        self.assertEqual(bc_sol["omega"].shape, (3,))
        with self.assertRaises(ValidationError):
            networks.solve_network_beauty_contest(np.array([[0.0, -0.2, 1.2], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]), r_vec=0.4)
        with self.assertRaises(ValidationError):
            networks.solve_network_beauty_contest(np.array([[0.0, 0.3, 0.3], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]), r_vec=0.4)

        # High-correlation regime (rho = 0.94, 0.96, 0.985) and dynamic n_total > 100 scaling
        for rho_hi in (0.94, 0.96, 0.985):
            phi_hi = 0.005
            for R_hi in (
                networks.build_core_periphery_R(10, 30, rho0=rho_hi, phi=phi_hi),
                networks.build_multi_community_R(40, rho0=rho_hi, phi=phi_hi),
                networks.build_scale_free_R(40, rho0=rho_hi),
                networks.build_strategic_cloud_hub_spoke_R(40, rho0=rho_hi, phi=phi_hi),
            ):
                self.assertGreater(networks.neff_from_matrix(R_hi), 1.0)
            hi_cfg = KingmakingConfig(mode="scenario", rho=rho_hi, phi=phi_hi)
            p7_hi = s3.verify_proposition_7(hi_cfg)
            self.assertGreater(p7_hi["neff_irregular"], 1.0)

        for R_140 in (
            networks.build_multi_community_R(140, rho0=0.20, phi=0.30),
            networks.build_scale_free_R(140, rho0=0.20),
            networks.build_strategic_cloud_hub_spoke_R(140, rho0=0.20, phi=0.30),
        ):
            self.assertEqual(R_140.shape, (140, 140))
            self.assertGreater(networks.neff_from_matrix(R_140), 1.0)

        # Invalid correlation matrices must raise ValidationError (never masked by clipping)
        bad_asym = np.array([[1.0, 0.4], [0.2, 1.0]])
        bad_diag = np.array([[1.2, 0.2], [0.2, 1.0]])
        bad_singular = np.ones((3, 3), dtype=float)
        bad_indef = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]])
        for bad_R in (bad_asym, bad_diag, bad_singular, bad_indef):
            with self.assertRaises(ValidationError):
                networks.neff_from_matrix(bad_R)
            with self.assertRaises(ValidationError):
                networks.permutation_shapley_neff(bad_R, force_permutation=True)

        # Forced permutation Shapley vs exact 2^n enumeration at n=10 and natural n=13
        R_10 = networks.build_strategic_cloud_hub_spoke_R(10, n_hyperscalers=2, n_core_vcs=3)
        sh_exact_10 = networks.exact_shapley_neff(R_10)
        sh_perm_10_a = networks.permutation_shapley_neff(R_10, n_perms=4000, seed=101, force_permutation=True)
        sh_perm_10_b = networks.permutation_shapley_neff(R_10, n_perms=4000, seed=202, force_permutation=True)
        self.assertAlmostEqual(float(np.sum(sh_exact_10)), networks.neff_from_matrix(R_10), places=10)
        self.assertAlmostEqual(float(np.sum(sh_perm_10_a)), networks.neff_from_matrix(R_10), places=10)
        self.assertLess(float(np.max(np.abs(sh_perm_10_a - sh_exact_10) / sh_exact_10)), 0.03)
        self.assertLess(float(np.max(np.abs(sh_perm_10_b - sh_exact_10) / sh_exact_10)), 0.03)

        R_13 = networks.build_strategic_cloud_hub_spoke_R(13, n_hyperscalers=2, n_core_vcs=5)
        sh_exact_13 = networks.exact_shapley_neff(R_13)
        sh_perm_13 = networks.permutation_shapley_neff(R_13, n_perms=5000, seed=303)
        self.assertAlmostEqual(float(np.sum(sh_perm_13)), networks.neff_from_matrix(R_13), places=10)
        self.assertLess(float(np.max(np.abs(sh_perm_13 - sh_exact_13) / sh_exact_13)), 0.035)

        # Odd requested permutation count rounds up to even antithetic pair count and reports diagnostics
        sh_odd, odd_diag = networks.permutation_shapley_neff(
            R_10, n_perms=1001, seed=404, force_permutation=True, return_diagnostics=True
        )
        self.assertEqual(odd_diag["requested_n_perms"], 1001)
        self.assertEqual(odd_diag["actual_n_perms"], 1002)
        self.assertAlmostEqual(float(np.sum(sh_odd)), networks.neff_from_matrix(R_10), places=10)

        # Vectorized single-pass border-Schur prefix peeling matches exact submatrix interpolation
        test_n_grid = np.array([0.0, 0.65, 1.0, 4.35, 13.0, 20.0])
        vec_peel = networks.continuous_matrix_peeling_neff(R_13, test_n_grid)
        self.assertEqual(vec_peel.shape, (6,))
        self.assertAlmostEqual(vec_peel[0], 0.0, places=12)
        self.assertAlmostEqual(vec_peel[1], 0.65, places=12)
        self.assertAlmostEqual(vec_peel[2], 1.0, places=12)
        exact_4 = networks.neff_from_matrix(R_13[:4, :4])
        exact_5 = networks.neff_from_matrix(R_13[:5, :5])
        self.assertAlmostEqual(vec_peel[3], 0.65 * exact_4 + 0.35 * exact_5, places=12)
        self.assertAlmostEqual(vec_peel[4], networks.neff_from_matrix(R_13), places=12)
        self.assertAlmostEqual(vec_peel[5], networks.neff_from_matrix(R_13), places=12)

        # Strict public network input validators (reject non-integer counts, negative counts, non-finite peeling)
        for bad_net_call in (
            lambda: networks.build_core_periphery_R(3.7, 10),  # type: ignore[arg-type]
            lambda: networks.build_core_periphery_R(-1, 10),
            lambda: networks.core_conditional_precision_f(-0.5),
            lambda: networks.analytical_core_periphery_neff(5.0, -1.0),
            lambda: networks.continuous_matrix_peeling_neff(R_10, float("nan")),
            lambda: networks.continuous_matrix_peeling_neff(R_10, -0.2),
            lambda: networks.build_multi_community_R(20, community_sizes=(10, 10), community_phis=(0.2,)),
            lambda: networks.permutation_shapley_neff(R_10, n_perms=100.5),  # type: ignore[arg-type]
        ):
            with self.assertRaises(ValidationError):
                bad_net_call()

        # Odd candidate count M=21, non-multiple n_sims=333 (batch_size=100), and grid omitting 1000.0
        cat_odd = networks.simulate_category_bias_across_peeling(
            np.array([100.0, 400.0, 2200.0]),
            M=21,
            m=3,
            n_sims=333,
            batch_size=100,
            seed=2026,
        )
        self.assertEqual(cat_odd["at_F1bn"]["F_exact_millions"], 1000.0)
        self.assertAlmostEqual(
            cat_odd["win_prob_outsider_syndicate_policy"][0],
            cat_odd["win_prob_biased_peeling"][0],
            places=10,
        )

    def test_empirical_finite_sample_unbiased_pareto_and_sensitivity_separation(self):
        """Finite-sample median-unbiased Pareto estimator reproduces S_obs; no fake CIs on benchmarks."""
        deals_df, audit = empirical.load_and_audit_frontier_deals()
        self.assertEqual(audit["n_deals"], 17)
        self.assertEqual(audit["n_verified_single_rounds"], 15)
        self.assertEqual(audit["n_quarantined_multi_round"], 2)
        self.assertEqual(audit["n_distinct_companies_single_round"], 11)
        self.assertEqual(audit["n_distinct_companies_strict_pre_tech"], 8)
        self.assertAlmostEqual(audit["strict_pre_tech_round_size_median_m"], 166.5, places=6)
        self.assertEqual(audit["n_present_https_source_urls"], 17)
        self.assertEqual(audit["n_pre_technical_evidence"], 10)
        self.assertEqual(audit["n_with_partner_or_private_testing"], 1)
        self.assertEqual(audit["n_with_public_model_announcement"], 2)
        self.assertEqual(audit["n_with_public_demo_or_paper"], 2)
        self.assertEqual(audit["n_with_prior_technical_evidence"], 5)
        self.assertEqual(audit["null_counts_by_column"]["amount_usd_millions"], 0)
        self.assertIn("valuation_missing", deals_df.columns)
        self.assertTrue(deals_df["source_url"].str.startswith("https://").all())
        self.assertEqual(int(deals_df["single_round"].sum()), 15)
        self.assertEqual(int((~deals_df["single_round"]).sum()), 2)

        # Unclipped bootstrap inversion vs. direct per-draw brentq root-solving on extreme Q1 2026 concentration
        boot_interp = empirical.bootstrap_pareto_alpha_ci(172, 5, 0.731, n_boot=60, seed=2026, direct_root_solve=False)
        boot_direct = empirical.bootstrap_pareto_alpha_ci(172, 5, 0.731, n_boot=60, seed=2026, direct_root_solve=True)
        self.assertEqual(boot_interp["n_clipped_boundary_draws"], 0)
        self.assertEqual(boot_direct["n_clipped_boundary_draws"], 0)
        self.assertLess(float(np.max(np.abs(boot_interp["boot_samples"] - boot_direct["boot_samples"]))), 5e-3)

        # Independent simulation check: alpha_fs_unbiased must reproduce observed top-k share!
        rng = np.random.default_rng(77777)
        for N_val, k_val, s_obs in [(585, 10, 0.329), (172, 5, 0.731), (1621, 10, 0.130)]:
            a_fs = empirical.finite_sample_median_unbiased_pareto_alpha(N_val, k_val, s_obs, n_mc=2000, seed=55)
            u_indep = rng.uniform(1e-12, 1.0, size=(3000, N_val))
            e_sh, top_sh = empirical._prepare_exp_order_stats(u_indep, k_val)
            med_indep = float(np.median(empirical._top_k_shares_from_shifted_exp(e_sh, top_sh, a_fs)))
            self.assertAlmostEqual(med_indep, s_obs, delta=0.015)

        traj_df, bands = empirical.estimate_historical_nvca_trajectory(n_boot=500, seed=2026)
        self.assertEqual(len(traj_df), 12)
        obs_rows = traj_df[traj_df["is_observed"]]
        bench_rows = traj_df[~traj_df["is_observed"]]
        self.assertEqual(len(obs_rows), 3)  # 2021, 2025, 2026-Q1
        self.assertEqual(len(bench_rows), 9)
        self.assertTrue(obs_rows["alpha_ci95_lo"].notna().all())
        self.assertTrue(obs_rows["alpha_ci95_hi"].notna().all())
        self.assertTrue(np.all(obs_rows["alpha_ci95_lo"] < obs_rows["alpha_ci95_hi"]))
        # Synthetic calibrated historical benchmarks must carry NO sampling confidence intervals
        self.assertTrue(bench_rows["alpha_ci95_lo"].isna().all())
        self.assertTrue(bench_rows["alpha_ci95_hi"].isna().all())

        self.assertEqual(bands["band_type"], "frontier_calibration_sensitivity_range")
        self.assertLess(bands["F_star_sensitivity_range_m"][0], bands["F_star_point_m"])
        self.assertGreater(bands["F_star_sensitivity_range_m"][1], bands["F_star_point_m"])
        self.assertEqual(len(bands["q1_2026_unit_harmonization"]), 5)

        # Theoretical continuum domain separation (alpha > 1): Q1 2026 alpha_fs < 1 suppresses F_star_hat_m
        q1_row = traj_df[traj_df["period"] == "2026-Q1"].iloc[0]
        r2021_row = traj_df[traj_df["period"] == "2021"].iloc[0]
        self.assertFalse(bool(q1_row["within_theoretical_domain"]))
        self.assertTrue(pd.isna(q1_row["F_star_hat_m"]))
        self.assertGreater(float(q1_row["F_star_extrapolated_m"]), 1000.0)
        self.assertTrue(bool(r2021_row["within_theoretical_domain"]))
        self.assertTrue(bool(r2021_row["ci_within_theoretical_domain"]))
        self.assertTrue(pd.notna(r2021_row["F_star_hat_m"]))

        # Near-boundary scenario sensitivity band (1.0 < alpha < 1.03) must contain active alpha & F*
        near_one_band = empirical.compute_frontier_sensitivity_band(baseline_alpha=1.01)
        self.assertFalse(near_one_band["is_symmetric_alpha_band"])
        self.assertGreater(near_one_band["alpha_sensitivity_range"][0], 1.0)
        self.assertLess(near_one_band["alpha_sensitivity_range"][0], 1.01)
        self.assertGreater(near_one_band["alpha_sensitivity_range"][1], 1.01)
        self.assertLess(near_one_band["F_star_sensitivity_range_m"][0], near_one_band["F_star_point_m"])
        self.assertGreater(near_one_band["F_star_sensitivity_range_m"][1], near_one_band["F_star_point_m"])

    def test_html_safe_script_serialization_and_dual_pdf_build_contract(self):
        """Verifies HTML-safe inline JSON serialization, fallback PDF builder, and active build outputs."""
        escaped = s4.html_safe_json_dumps({"attack": "</script><!--\u2028\u2029"})
        self.assertNotIn("</script>", escaped)
        self.assertIn("<\\/script>", escaped)
        self.assertNotIn("<!--", escaped)
        self.assertIn("<\\!--", escaped)
        self.assertNotIn("\u2028", escaped)
        self.assertNotIn("\u2029", escaped)

        with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as bad_tpl:
            bad_tpl.write("<html><body>no manifest markers here</body></html>")
            bad_tpl_path = bad_tpl.name
        try:
            manifest = core.load_results_manifest()
            with self.assertRaises(ValidationError):
                s4.build_simulator_html(manifest, bad_tpl_path)
        finally:
            os.unlink(bad_tpl_path)

        # Exercise pure-Python Matplotlib fallback PDF generator directly in an isolated temp path
        import fitz  # Mandatory dependency (pinned in requirements.txt)

        manifest = core.load_results_manifest()
        with tempfile.TemporaryDirectory() as tmp_pdf_dir:
            tmp_pdf = os.path.join(tmp_pdf_dir, "fallback_report.pdf")
            with mock.patch.object(s4, "FINAL_PDF_PATH", tmp_pdf):
                s4.generate_fallback_matplotlib_pdf(manifest)
            self.assertTrue(os.path.isfile(tmp_pdf))
            fb_doc = fitz.open(tmp_pdf)
            self.assertGreaterEqual(len(fb_doc), 10)  # summary page + 9 figure pages
            fb_text = fb_doc[0].get_text()
            fb_doc.close()
            self.assertIn("Pure-Python Fallback", fb_text)

        # Verify all expected outputs on disk (including BOTH 9 PDFs and 9 PNGs + 3 SVGs)
        import main as master_runner

        parsed_defaults = master_runner.build_arg_parser().parse_args([])
        self.assertEqual(parsed_defaults.mode, "replicate")
        self.assertAlmostEqual(parsed_defaults.alpha, 1.25)
        self.assertEqual(len(master_runner.PIPELINE_STAGES), 6)

        expected_outputs = list(master_runner.EXPECTED_FINAL_ARTIFACTS) + [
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
        self.assertIn("Frontier sensitivity range", sim_html)

        # Strict RFC-8259 JSON compliance check on BOTH replication_results.json AND inline simulator JSON
        def _reject_non_rfc8259(token: str) -> None:
            raise ValidationError(f"Non-RFC-8259 JSON constant encountered: {token}")

        with open(os.path.join(OUTPUT_DIR, "replication_results.json"), "r", encoding="utf-8") as jf:
            strict_disk_manifest = json.loads(jf.read(), parse_constant=_reject_non_rfc8259)
        self.assertIn("formalized_extensions", strict_disk_manifest)

        m_start = "/*__MANIFEST_START__*/"
        m_end = "/*__MANIFEST_END__*/"
        self.assertEqual(sim_html.count(m_start), 1)
        self.assertEqual(sim_html.count(m_end), 1)
        inline_json_escaped = sim_html.split(m_start, 1)[1].split(m_end, 1)[0].strip()
        inline_json_raw = inline_json_escaped.replace("<\\/", "</").replace("<\\!--", "<!--")
        strict_inline_manifest = json.loads(inline_json_raw, parse_constant=_reject_non_rfc8259)
        self.assertIn("nvca_bootstrap_records", strict_inline_manifest)
        self.assertIn("empirical_deals_records", strict_inline_manifest)

        with open(os.path.join(BASE_DIR, "kingmaking", "simulator_template.html"), "r", encoding="utf-8") as tpl_f:
            tpl_html = tpl_f.read()
        self.assertEqual(tpl_html.count(m_start), 1)
        self.assertEqual(tpl_html.count(m_end), 1)
        tpl_inline_raw = tpl_html.split(m_start, 1)[1].split(m_end, 1)[0].strip().replace("<\\/", "</").replace("<\\!--", "<!--")
        json.loads(tpl_inline_raw, parse_constant=_reject_non_rfc8259)
        for stage_id in (
            "stage-fig1",
            "stage-fig2a",
            "stage-fig2b",
            "stage-fig3a",
            "stage-fig3b",
            "stage-fig4a",
            "stage-fig4b",
            "stage-fig5",
            "stage-fig6a",
            "stage-fig6b",
            "stage-fig7a",
            "stage-fig7b",
            "stage-fig8a",
            "stage-fig8b",
            "stage-shapley",
            "stage-fig9a",
            "stage-fig9b",
        ):
            self.assertIn(f'id="{stage_id}"', sim_html, f"Missing chart stage {stage_id}")

        build_mode = manifest.get("build_metadata", {}).get("pdf_build_mode")
        self.assertIn(build_mode, ("latex", "fallback"))

        pdf_path = os.path.join(OUTPUT_DIR, "Kingmaking_Replication_Report.pdf")
        doc = fitz.open(pdf_path)
        num_pages = len(doc)
        full_text = "\n".join(page.get_text() for page in doc)
        doc.close()

        if build_mode == "latex":
            bib_path = os.path.join(LATEX_DIR, "references.bib")
            bbl_path = os.path.join(LATEX_DIR, "Kingmaking_Replication_Report.bbl")
            self.assertTrue(os.path.isfile(bib_path))
            self.assertTrue(os.path.isfile(bbl_path))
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
                    log_text = logf.read()
                    self.assertNotIn("Overfull \\hbox", log_text, "Overfull \\hbox detected in LaTeX .log!")
                    self.assertNotIn(
                        "destination with the same identifier",
                        log_text,
                        "Duplicate hyperref PDF page destination warning (ext4) detected in LaTeX .log!",
                    )

            self.assertGreaterEqual(num_pages, 28)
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
        else:
            self.assertGreaterEqual(num_pages, 10)
            self.assertIn("Pure-Python Fallback", full_text)

    def test_round3_extreme_boundary_scenarios_and_python_js_parity(self):
        """Verifies extreme accepted scenarios (r->1, tiny precisions, alpha->1) and Python-JS parity."""
        # 1. High financing risk near 1 (r_risk = 0.999) converges cleanly without 300-step failure
        cfg_high_r = KingmakingConfig(mode="scenario", r_risk=0.999, seed=77)
        p4_hi_r = s1.verify_prop4_and_section4_calibration(cfg_high_r, n_sims=6000)
        self.assertGreater(p4_hi_r["rho_values"]["active_r"], 0.99)

        # 2. Tiny positive precisions (1e-6) and near-one Pareto exponent (1.002) do not underflow finite diffs
        cfg_tiny_pi = KingmakingConfig(mode="scenario", alpha=1.002, pi_y=1e-6, pi_p=1e-6, seed=88)
        p1_tiny = s1.verify_pareto_calibration_and_prop1(cfg_tiny_pi)
        self.assertAlmostEqual(p1_tiny["num_elasticity_solo"], -1.002, places=6)
        p3_tiny = s1.verify_prop3_and_corollary1(cfg_tiny_pi)
        self.assertGreater(p3_tiny["F_star_active_millions"], 100.0)
        p6_tiny = s1.verify_prop5_prop6_and_corollary2(cfg_tiny_pi)
        self.assertEqual(len(p6_tiny["policy_table"]), 6)

        # 3. Custom category-bias scenario with zero alternative edge succeeds without baseline +10pp abort
        cfg_zero_edge = KingmakingConfig(mode="scenario", theta_cat_bias=0.55, alt_paradigm_edge=0.0, seed=99)
        s7_zero = s1.verify_section7_extensions(cfg_zero_edge, n_sims=4000)
        self.assertIn("diverse_vs_biased_gain_pp", s7_zero)

        # 4. Standalone stage_execution_guard blocks concurrent standalone runs when KINGMAKING_BUILD_LOCK_HELD is unset
        with tempfile.TemporaryDirectory() as lock_dir:
            with core.advisory_file_lock(os.path.join(lock_dir, core.BUILD_LOCK_FILENAME), blocking=False):
                clean_env = os.environ.copy()
                clean_env.pop("KINGMAKING_BUILD_LOCK_HELD", None)
                probe_guard = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        (
                            "import sys\n"
                            f"sys.path.insert(0, {BASE_DIR!r})\n"
                            "from kingmaking import ValidationError\n"
                            "from kingmaking.core import stage_execution_guard\n"
                            "try:\n"
                            f"    with stage_execution_guard({lock_dir!r}): pass\n"
                            "except ValidationError:\n"
                            "    sys.exit(43)\n"
                            "sys.exit(0)"
                        ),
                    ],
                    env=clean_env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(probe_guard.returncode, 43)

        # 5. Small lambda_race (0.01) & large pilot_boost (1.50) succeed without fixed 1e-3 tau* crash
        race_low_lam = extensions.analyze_speed_vs_evidence_race(
            n=10.0, pi_y=0.25, pi_p=1.0, active_r=0.0, pilot_boost=1.50, lambda_race=0.01
        )
        self.assertGreater(race_low_lam["tau_star_active_config_months"], 40.0)

        # 6. Replicate mode with custom --seed 7 still executes deterministic paper-value checks
        cfg_reseed = KingmakingConfig(mode="replicate", seed=7)
        self.assertTrue(cfg_reseed.is_paper_model_params)
        self.assertFalse(cfg_reseed.is_paper_baseline)
        p4_reseed = s1.verify_prop4_and_section4_calibration(cfg_reseed, n_sims=6000)
        self.assertEqual(round(p4_reseed["Pi_n10_r0"], 1), 4.5)
        p6_reseed = s1.verify_prop5_prop6_and_corollary2(cfg_reseed)
        self.assertEqual(round(p6_reseed["required_pilot_pct_n10_r0"]), 29)

        # 7. Category-bias peeling simulation responds to pi_p and r_risk in scenario mode
        cat_hi_pi = networks.simulate_category_bias_across_peeling(
            np.array([1000.0]), pi_p=4.0, r_risk=0.0, n_sims=4000, seed=55
        )
        cat_lo_pi = networks.simulate_category_bias_across_peeling(
            np.array([1000.0]), pi_p=0.25, r_risk=0.80, n_sims=4000, seed=55
        )
        self.assertGreater(
            cat_hi_pi["at_F1bn"]["win_prob_unbiased_pct"],
            cat_lo_pi["at_F1bn"]["win_prob_unbiased_pct"] + 10.0,
        )

        # 8. Separate observed vs. synthetic NVCA CSVs, strict boolean parser, and D1 MC validation
        self.assertTrue(os.path.isfile(empirical.NVCA_OBSERVED_CSV_PATH))
        self.assertTrue(os.path.isfile(empirical.NVCA_BENCHMARKS_CSV_PATH))
        self.assertFalse(os.path.exists(os.path.join(BASE_DIR, "data", "nvca_concentration_2015_2026.csv")))
        self.assertFalse(empirical._parse_strict_bool("False"))
        self.assertTrue(empirical._parse_strict_bool("True"))
        with self.assertRaises(ValueError):
            empirical._parse_strict_bool("not_a_bool")
        obs_only_df, _ = empirical.estimate_historical_nvca_trajectory(
            include_synthetic_benchmarks=False, n_boot=80, seed=2026
        )
        self.assertEqual(len(obs_only_df), 3)
        self.assertTrue(obs_only_df["is_observed"].all())
        bench_raw = pd.read_csv(empirical.NVCA_BENCHMARKS_CSV_PATH)
        self.assertEqual(len(bench_raw), 9)
        self.assertNotEqual(
            float(bench_raw.loc[bench_raw["period"] == 2015, "total_commitments_usd_bn"].iloc[0]),
            float(bench_raw.loc[bench_raw["period"] == 2016, "total_commitments_usd_bn"].iloc[0]),
        )

        # 9. Uniform D4 pilot boost & D1 MC validation checks
        manifest = core.load_results_manifest()
        self.assertAlmostEqual(
            manifest["formalized_extensions"]["staged_real_options"]["pilot_boost_fraction"],
            manifest["active_config"]["pilot_boost"],
            places=12,
        )
        for mc_row in manifest["formalized_extensions"]["auction_prices"]["mc_auction_validation"]:
            self.assertLess(
                abs(mc_row["mc_bg_price_var_share_r05_pct"] - mc_row["exact_bg_price_var_share_r05_pct"]),
                3.5,
            )

        # 5. Python-to-JavaScript numerical parity check across simulator mathematical solvers
        node_bin = shutil.which("node")
        if node_bin is not None:
            js_probe = r"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync("outputs/kingmaking_simulator.html", "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
function stub() {
  return {
    value: "1.25", innerHTML: "", textContent: "", style: { setProperty(){} }, dataset: {},
    setAttribute(){}, getAttribute(){ return ""; }, appendChild(){}, remove(){},
    classList: { toggle(){}, add(){}, remove(){}, contains(){ return false; } },
    addEventListener(){}, querySelector(){ return stub(); }, querySelectorAll(){ return []; },
    getBoundingClientRect(){ return { width: 640, height: 320, left: 0, top: 0 }; }
  };
}
const ctx = {
  console, HTMLElement: function(){}, Math, Number, String, Boolean, Array, Object, JSON,
  RegExp, Error, Set, Map, Float64Array, parseFloat, parseInt, isNaN, isFinite,
  window: { addEventListener(){}, innerWidth: 1440 },
  document: {
    createElement: stub, createElementNS: stub, getElementById: stub,
    querySelector: stub, querySelectorAll(){ return []; }, addEventListener(){}
  }
};
vm.createContext(ctx);
vm.runInContext(script, ctx);
const out = {
  n_1bn: ctx.kingmakersN(1000.0, 1.25, 100.0),
  n_synd: ctx.kingmakersN(1000.0, 1.25, 100.0, 5.0, 0.7),
  neff: ctx.effectiveJudgments(5.623413251903491, 0.20),
  fstar: ctx.thresholdFStar(1.25, 0.20, 100.0),
  rho05: ctx.rhoEq(0.25, 1.0, 0.50),
  pi_n10_r05: ctx.precisionPi(10.0, 0.25, 1.0, 0.50),
  ceil_r05: ctx.ceilingPi(0.25, 1.0, 0.50),
  delta_req: ctx.requiredPilotDelta(10.0, 0.25, 1.0, 0.50),
  q_gain: ctx.expectedGainQ(4.5),
  prob_win: ctx.probWinnerFunded(4.5),
  put_val: ctx.bachelierPut(1200.0, 550.0, 880.0)
};
process.stdout.write(JSON.stringify(out));
"""
            proc = subprocess.run([node_bin, "-e", js_probe], cwd=BASE_DIR, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"Node JS parity probe failed: {proc.stderr}")
            js_vals = json.loads(proc.stdout)
            self.assertAlmostEqual(js_vals["n_1bn"], core.kingmakers_n(1000.0, 1.25, 100.0), places=11)
            self.assertAlmostEqual(js_vals["n_synd"], core.kingmakers_n(1000.0, 1.25, 100.0, c=5.0, gamma=0.7), places=11)
            self.assertAlmostEqual(js_vals["neff"], core.effective_judgments(5.623413251903491, 0.20), places=11)
            self.assertAlmostEqual(js_vals["fstar"], core.threshold_F_star(1.25, 0.20, 100.0), places=10)
            self.assertAlmostEqual(js_vals["rho05"], core.equilibrium_rho(0.25, 1.0, 0.50), places=12)
            self.assertAlmostEqual(js_vals["pi_n10_r05"], core.precision_valuation(10.0, 0.25, 1.0, 0.50), places=12)
            self.assertAlmostEqual(js_vals["ceil_r05"], core.ceiling_precision(0.25, 1.0, 0.50), places=12)
            self.assertAlmostEqual(js_vals["delta_req"], core.required_pilot_delta_closed_form(10.0, 0.25, 1.0, 0.50), places=11)
            self.assertAlmostEqual(js_vals["q_gain"], core.expected_funded_quality(4.5), delta=1e-5)
            self.assertAlmostEqual(js_vals["prob_win"], quadrature.exact_prob_winner_funded(4.5), delta=1.5e-3)
            self.assertAlmostEqual(js_vals["put_val"], extensions.bachelier_abandonment_put(1200.0, 550.0, 880.0), delta=0.05)

    def test_round4_audit_regressions(self):
        """Locks down D1-D4 paper-baseline values, Eq. (11) category-bias parity, pi_p>>pi_y tau*, and clean keys."""
        import script2_figures_1_to_4 as s2

        # 1. Propositions D1-D4 paper-baseline regression lock ($95.5m selection + $63.4m put at +50% unified boost)
        manifest = core.load_results_manifest()
        if KingmakingConfig(**manifest["active_config"]).is_paper_model_params:
            ext = manifest["formalized_extensions"]
            self.assertEqual(
                round(float(ext["auction_prices"]["at_F1bn"]["bg_price_variance_share_pct"]["r=0.0"]), 1), 46.3
            )
            self.assertEqual(
                round(float(ext["auction_prices"]["at_F1bn"]["bg_price_variance_share_pct"]["r=0.5"]), 1), 77.5
            )
            self.assertEqual(round(float(ext["speed_race"]["tau_star_delta50_r0_months"]), 2), 1.90)
            self.assertEqual(round(float(ext["speed_race"]["tau_star_delta50_r05_months"]), 2), 3.49)
            self.assertEqual(round(float(ext["dynamic_spawning"]["pi_y_star"]), 3), 1.045)
            self.assertEqual(round(float(ext["dynamic_spawning"]["rho_star"]), 3), 0.511)
            self.assertEqual(round(float(ext["staged_real_options"]["at_F1bn"]["selection_gain_millions"]), 1), 95.5)
            self.assertEqual(
                round(float(ext["staged_real_options"]["at_F1bn"]["abandonment_option_millions"]), 1), 63.4
            )

        # 2. Category-bias peeling matches Eq. (11) equilibrium_rho & equilibrium_individual_precision and Eq. (12) Pi(n)
        for r_val, exp_rho, exp_pi in ((0.0, 0.200, 1.250), (0.5, 0.500, 1.125), (0.8, 0.25 / 0.29, 0.2025 / 0.29)):
            cat_r = networks.simulate_category_bias_across_peeling(
                np.array([1000.0]), pi_y=0.25, pi_p=1.0, r_risk=r_val, n_sims=200, seed=2026
            )
            self.assertAlmostEqual(cat_r["rho0_effective"], exp_rho, places=12)
            self.assertAlmostEqual(cat_r["pi_individual_effective"], exp_pi, places=12)
            self.assertAlmostEqual(
                cat_r["pi_individual_effective"]
                * networks.analytical_core_periphery_neff(6.0, 4.0, rho0=cat_r["rho0_effective"], phi=0.0),
                float(core.precision_valuation(10.0, 0.25, 1.0, r_val)),
                places=12,
            )
        cat_piy_lo = networks.simulate_category_bias_across_peeling(
            np.array([1000.0]), pi_y=0.05, pi_p=1.0, r_risk=0.5, n_sims=200, seed=2026
        )
        cat_piy_hi = networks.simulate_category_bias_across_peeling(
            np.array([1000.0]), pi_y=1.50, pi_p=1.0, r_risk=0.5, n_sims=200, seed=2026
        )
        self.assertLess(cat_piy_lo["rho0_effective"], cat_piy_hi["rho0_effective"])

        # 3. High pi_p >> pi_y (--pi-p 60 and --pi-p 120) succeeds cleanly in analyze_speed_vs_evidence_race
        for hi_pi_p, lo_pi_y in ((60.0, 0.25), (120.0, 0.10)):
            race_hi = extensions.analyze_speed_vs_evidence_race(
                n=10.0, pi_y=lo_pi_y, pi_p=hi_pi_p, active_r=0.0, pilot_boost=0.50, lambda_race=0.25
            )
            self.assertGreater(race_hi["tau_star_active_config_months"], 0.0)

        # 4. Legacy *_F631m* keys removed from topology summary records
        for topo_row in manifest["formalized_extensions"]["network_topologies"]["summary_records"]:
            self.assertIn("neff_at_n_core", topo_row)
            self.assertIn("homog_neff_at_n_core", topo_row)
            self.assertIn("overstatement_ratio_at_n_core", topo_row)
            self.assertNotIn("neff_F631m_n10", topo_row)
            self.assertNotIn("homog_neff_F631m", topo_row)
            self.assertNotIn("overstatement_ratio_F631m", topo_row)

        # 5. Custom deals CSV without the 5 canonical landmark amounts falls back cleanly in script2
        raw_deals_df = pd.read_csv(empirical.DEALS_CSV_PATH)
        custom_deals_df = raw_deals_df.copy()
        custom_deals_df["amount_usd_millions"] = custom_deals_df["amount_usd_millions"] * 1.13 + 7.0
        custom_deals_df["valuation_usd_millions"] = custom_deals_df["valuation_usd_millions"] * 1.25 + 20.0
        with tempfile.TemporaryDirectory() as tmp_d:
            custom_csv = os.path.join(tmp_d, "custom_deals.csv")
            custom_deals_df.to_csv(custom_csv, index=False)
            _, _, custom_landmarks = s2._featured_deal_points(deals_csv_path=custom_csv)
            self.assertGreaterEqual(len(custom_landmarks), 1)

        # 6. Bootstrap lookup deduplicates upper-tail saturation plateaus cleanly against direct root-solving
        b_grid = empirical.bootstrap_pareto_alpha_ci(172, 5, 0.90, n_boot=100, seed=2026, direct_root_solve=False)
        b_direct = empirical.bootstrap_pareto_alpha_ci(172, 5, 0.90, n_boot=100, seed=2026, direct_root_solve=True)
        self.assertAlmostEqual(b_grid["alpha_ci95_lo"], b_direct["alpha_ci95_lo"], delta=0.01)
        self.assertAlmostEqual(b_grid["alpha_ci95_hi"], b_direct["alpha_ci95_hi"], delta=0.02)

    def test_round5_execution_audit_regressions(self):
        """Covers custom-alpha Table I lookup (1.375), simulator active_config init, TeX probe, and deal ID/URL checks."""
        import copy

        # 1. Issue 1: Custom alpha = 1.375 preserves full precision (85% / 51% / 29%) and never falls back to 1.25
        t1_1375 = core.compute_table_1(n_ref=100.0, rho=0.20, F_ref=100.0, extra_alpha=1.375).to_dict(orient="records")
        row_1375 = s4._find_table1_share_row(t1_1375, 1.375)
        self.assertEqual((row_1375["$300m"], row_1375["$1bn"], row_1375["$2bn"]), ("0.85", "0.51", "0.29"))
        with self.assertRaises(ValidationError):
            s4._find_table1_share_row(t1_1375, 1.999)

        base_manifest = copy.deepcopy(core.load_results_manifest())
        scen_1375_cfg = KingmakingConfig(mode="scenario", alpha=1.375)
        custom_manifest_1375 = copy.deepcopy(base_manifest)
        custom_manifest_1375["mode"] = "scenario"
        custom_manifest_1375["active_config"] = scen_1375_cfg.to_dict()
        custom_manifest_1375["table1_records"] = t1_1375
        custom_manifest_1375["prop3_and_cor1"] = s1.verify_prop3_and_corollary1(scen_1375_cfg)
        macros_1375 = s4.build_macros_tex(custom_manifest_1375)
        self.assertIn(r"\newcommand{\CeilShareThreeHundredInt}{85}", macros_1375)
        self.assertIn(r"\newcommand{\CeilShareOneBnInt}{51}", macros_1375)
        self.assertIn(r"\newcommand{\CeilShareTwoBnInt}{29}", macros_1375)

        # 2. Issue 2: Simulator initializes sliders & readouts from active_config (alpha=1.35, rho=0.25, r=0.30, delta=0.60)
        sim_tpl = os.path.join(BASE_DIR, "kingmaking", "simulator_template.html")
        custom_sim_manifest = copy.deepcopy(base_manifest)
        custom_sim_manifest["mode"] = "scenario"
        custom_sim_manifest["active_config"] = KingmakingConfig(
            mode="scenario", alpha=1.35, rho=0.25, r_risk=0.30, pilot_boost=0.60
        ).to_dict()
        rendered_custom_html = s4.build_simulator_html(custom_sim_manifest, sim_tpl)
        self.assertIn('id="sl-alpha" type="range" min="1.05" max="2.10" step="0.01" value="1.35"', rendered_custom_html)
        self.assertIn('id="sl-rho0" type="range" min="0.05" max="0.60" step="0.01" value="0.25"', rendered_custom_html)
        self.assertIn('id="sl-r" type="range" min="0.00" max="0.88" step="0.02" value="0.30"', rendered_custom_html)
        self.assertIn('id="sl-delta" type="range" min="0.05" max="1.50" step="0.05" value="0.60"', rendered_custom_html)

        node_bin = shutil.which("node")
        if node_bin is not None:
            with tempfile.TemporaryDirectory() as tmp_sim_dir:
                tmp_html_path = os.path.join(tmp_sim_dir, "custom_sim.html")
                with open(tmp_html_path, "w", encoding="utf-8") as hf:
                    hf.write(rendered_custom_html)
                js_init_probe = rf"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync({json.dumps(tmp_html_path)}, "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const elements = new Map();
function makeEl(id, initProps = {{}}) {{
  const el = Object.assign({{
    id, value: "1.25", min: "", max: "", step: "", innerHTML: "", textContent: "",
    style: {{ setProperty(){{}} }}, dataset: {{}},
    setAttribute(k, v){{ this[k] = String(v); }}, getAttribute(k){{ return this[k] || ""; }},
    appendChild(){{}}, remove(){{}},
    classList: {{ toggle(){{}}, add(){{}}, remove(){{}}, contains(){{ return false; }} }},
    addEventListener(){{}}, querySelector(){{ return makeEl("child"); }}, querySelectorAll(){{ return []; }},
    getBoundingClientRect(){{ return {{ width: 640, height: 320, left: 0, top: 0 }}; }}
  }}, initProps);
  elements.set(id, el);
  return el;
}}
makeEl("sl-F", {{ min: "2.0", max: "3.69897", step: "0.005", value: "3.0" }});
makeEl("sl-alpha", {{ min: "1.05", max: "2.10", step: "0.01", value: "1.25" }});
makeEl("sl-rho0", {{ min: "0.05", max: "0.60", step: "0.01", value: "0.20" }});
makeEl("sl-phi", {{ min: "0.00", max: "0.45", step: "0.01", value: "0.30" }});
makeEl("sl-r", {{ min: "0.00", max: "0.88", step: "0.02", value: "0.00" }});
makeEl("sl-piy", {{ min: "0.05", max: "1.00", step: "0.05", value: "0.25" }});
makeEl("sl-delta", {{ min: "0.05", max: "1.50", step: "0.05", value: "0.50" }});
makeEl("sl-nref", {{ min: "40", max: "220", step: "10", value: "100" }});
const ctx = {{
  console, HTMLElement: function(){{}}, Math, Number, String, Boolean, Array, Object, JSON,
  RegExp, Error, Set, Map, Float64Array, parseFloat, parseInt, isNaN, isFinite,
  window: {{ addEventListener(){{}}, innerWidth: 1440 }},
  document: {{
    createElement: (t) => makeEl(t), createElementNS: (_, t) => makeEl(t),
    getElementById: (id) => elements.get(id) || makeEl(id),
    querySelector: (s) => makeEl(s), querySelectorAll(){{ return []; }}, addEventListener(){{}}
  }}
}};
vm.createContext(ctx);
vm.runInContext(script, ctx);
process.stdout.write(JSON.stringify({{
  params: ctx.getParams(),
  desc: elements.get("scenario-desc") ? elements.get("scenario-desc").innerHTML : ""
}}));
"""
                proc_sim = subprocess.run([node_bin, "-e", js_init_probe], cwd=BASE_DIR, capture_output=True, text=True)
                self.assertEqual(proc_sim.returncode, 0, f"Node simulator init probe failed: {proc_sim.stderr}")
                sim_init = json.loads(proc_sim.stdout)
                self.assertAlmostEqual(sim_init["params"]["alpha"], 1.35, places=9)
                self.assertAlmostEqual(sim_init["params"]["rho0"], 0.25, places=9)
                self.assertAlmostEqual(sim_init["params"]["r"], 0.30, places=9)
                self.assertAlmostEqual(sim_init["params"]["delta"], 0.60, places=9)
                self.assertIn("Active CLI Scenario Configuration", sim_init["desc"])

        # 3. Issue 3: Functional TeX toolchain probe distinguishes broken binaries from functional TeX installations
        self.assertFalse(s4.probe_functional_latex_toolchain(None, None)[0])
        with tempfile.TemporaryDirectory() as broken_tex_dir:
            broken_bin = os.path.join(broken_tex_dir, "broken_tex")
            with open(broken_bin, "w", encoding="utf-8") as bf:
                bf.write("#!/bin/sh\nexit 1\n")
            os.chmod(broken_bin, 0o755)
            ok_broken, reason_broken = s4.probe_functional_latex_toolchain(broken_bin, broken_bin)
            self.assertFalse(ok_broken)
            self.assertIn("failed", reason_broken)

        # 4. Issue 4: Empirical validator rejects fractional/non-positive deal_ids and malformed https:// URLs
        valid_deals_df = pd.read_csv(empirical.DEALS_CSV_PATH)
        with tempfile.TemporaryDirectory() as bad_csv_dir:
            frac_id_df = valid_deals_df.copy()
            frac_id_df["deal_id"] = frac_id_df["deal_id"].astype(float) + 0.5
            frac_csv = os.path.join(bad_csv_dir, "frac_id.csv")
            frac_id_df.to_csv(frac_csv, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_audit_frontier_deals(csv_path=frac_csv)

            zero_id_df = valid_deals_df.copy()
            zero_id_df.loc[0, "deal_id"] = 0
            zero_csv = os.path.join(bad_csv_dir, "zero_id.csv")
            zero_id_df.to_csv(zero_csv, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_audit_frontier_deals(csv_path=zero_csv)

            for bad_url in (
                "https://",
                "https:///path-only",
                "https://singleword/article",
                "https://techcrunch.com/has space/article",
                "https://user:pass@techcrunch.com/article",
                "https://techcrunch.com:notaport/article",
                "http://techcrunch.com/article",
            ):
                bad_url_df = valid_deals_df.copy()
                bad_url_df.loc[0, "source_url"] = bad_url
                bad_url_csv = os.path.join(bad_csv_dir, "bad_url.csv")
                bad_url_df.to_csv(bad_url_csv, index=False)
                with self.assertRaises(ValidationError, msg=f"Expected ValidationError for malformed URL {bad_url!r}"):
                    empirical.load_and_audit_frontier_deals(csv_path=bad_url_csv)

    def test_round6_independent_empirical_validation(self):
        """Verifies official NVCA 2015-2025 counts (N_2021=1,621), single-round deal disaggregation, and diagnostics."""
        # 1. Official NVCA 2026 Yearbook US VC fund counts across 2015-2025
        traj_df, _ = empirical.estimate_historical_nvca_trajectory(n_boot=200, seed=2026)
        expected_nvca_counts = {
            "2015": 593,
            "2016": 636,
            "2017": 694,
            "2018": 806,
            "2019": 802,
            "2020": 944,
            "2021": 1621,
            "2022": 1782,
            "2023": 1370,
            "2024": 1019,
            "2025": 585,
            "2026-Q1": 172,
        }
        actual_counts = {str(r["period"]): int(r["total_funds"]) for _, r in traj_df.iterrows()}
        self.assertEqual(actual_counts, expected_nvca_counts)

        row_2021 = traj_df[traj_df["period"] == "2021"].iloc[0]
        row_2025 = traj_df[traj_df["period"] == "2025"].iloc[0]
        row_q1 = traj_df[traj_df["period"] == "2026-Q1"].iloc[0]
        self.assertAlmostEqual(float(row_2021["alpha_lorenz"]), 1.6693654139, places=7)
        self.assertAlmostEqual(float(row_2021["F_star_lorenz_m"]), 601.6667704, places=4)
        self.assertFalse(bool(row_2021["excluded_from_structural_calibration"]))
        self.assertFalse(bool(row_2025["excluded_from_structural_calibration"]))
        self.assertTrue(bool(row_q1["excluded_from_structural_calibration"]))

        # 2. Single-round quarantine, 3-level technical evidence, date precision & repaired non-404 URLs
        deals_df, _ = empirical.load_and_audit_frontier_deals()
        wl_rows = deals_df[deals_df["company"] == "World Labs"]
        self.assertEqual(len(wl_rows), 1)
        self.assertAlmostEqual(float(wl_rows.iloc[0]["amount_usd_millions"]), 230.0)
        self.assertFalse(bool(wl_rows.iloc[0]["single_round"]))
        self.assertEqual(int(wl_rows.iloc[0]["valuation_missing"]), 1)

        pool_rows = deals_df[deals_df["company"] == "Poolside"].sort_values("amount_usd_millions")
        self.assertEqual(pool_rows["amount_usd_millions"].tolist(), [126.0, 500.0])
        self.assertFalse(bool(pool_rows.iloc[0]["single_round"]))
        self.assertEqual(int(pool_rows.iloc[0]["valuation_missing"]), 1)
        self.assertTrue(bool(pool_rows.iloc[1]["single_round"]))
        self.assertEqual(pool_rows.iloc[1]["technical_evidence_status"], "partner_or_private_testing_reported")
        self.assertFalse(bool(pool_rows.iloc[1]["pre_technical_evidence"]))

        ref_rows = deals_df[deals_df["company"] == "Reflection AI"].sort_values("amount_usd_millions")
        self.assertEqual(ref_rows["amount_usd_millions"].tolist(), [25.0, 105.0])
        self.assertEqual(str(ref_rows.iloc[0]["date"]), "2025-03")
        self.assertEqual(str(ref_rows.iloc[0]["date_precision"]), "announcement_month")

        h_row = deals_df[deals_df["company"] == "H Company"].iloc[0]
        self.assertEqual(h_row["instrument_type"], "mixed_equity_convertible")
        self.assertEqual(int(h_row["valuation_missing"]), 1)
        self.assertNotIn("$100m", str(h_row["audit_note"]))
        self.assertNotIn("$120m", str(h_row["audit_note"]))

        removed_404_urls = {
            "https://techcrunch.com/2023/08/28/ai-coding-startup-poolside-raises-126m/",
            "https://magic.dev/blog/series-b",
            "https://poolside.ai/blog/announcing-our-500m-series-b",
            "https://techcrunch.com/2025/03/07/ex-deepmind-researchers-raise-130m-for-reflection-ai-to-build-superintelligent-autonomous-coding-systems/",
        }
        self.assertTrue(removed_404_urls.isdisjoint(set(deals_df["source_url"].tolist())))

        # 3. Econometric & structural diagnostics (2025 top-10 reconstruction, Pareto vs. Lognormal, Poisson, syndication)
        diag = empirical.run_independent_empirical_diagnostics(n_pred_sims=4000, seed=2026)
        top10 = diag["nvca_2025_top10_reconstruction"]
        self.assertAlmostEqual(top10["top10_sum_usd_m"], 22063.68, places=2)
        self.assertAlmostEqual(top10["reconstructed_top10_share"], 22063.68 / 67000.0, places=9)
        self.assertEqual(top10["n_distinct_firms"], 8)
        self.assertEqual(top10["lightspeed_vehicles_in_top10"], 3)

        dist = diag["distribution_comparison_2025"]
        self.assertAlmostEqual(dist["full_pareto"]["implied_median_m"], 51.7846107, places=5)
        self.assertAlmostEqual(dist["lognormal"]["implied_median_m"], 28.1553527, places=5)
        self.assertAlmostEqual(dist["full_pareto"]["implied_median_published_mean_basis_m"], 57.6038097, places=5)
        self.assertAlmostEqual(dist["lognormal"]["implied_median_published_mean_basis_m"], 31.3192580, places=5)
        self.assertFalse(bool(dist["upper_tail_bucket_slopes_2025"]["is_formal_distribution_fit"]))
        self.assertAlmostEqual(dist["upper_tail_bucket_slopes_2025"]["local_alpha_250_to_500m"], 1.412975, places=5)
        self.assertAlmostEqual(dist["upper_tail_bucket_slopes_2025"]["local_alpha_500_to_1000m"], 1.599462, places=5)

        p1bn = diag["poisson_stochastic_availability"]["$1bn"]
        p2bn = diag["poisson_stochastic_availability"]["$2bn"]
        self.assertAlmostEqual(p1bn["poisson_expected_neff"], 2.7855647, places=5)
        self.assertAlmostEqual(p1bn["poisson_conditional_neff_ge1"], 2.7956635, places=5)
        self.assertAlmostEqual(p2bn["poisson_expected_neff"], 1.6740383, places=5)
        self.assertAlmostEqual(p2bn["poisson_conditional_neff_ge1"], 1.8477448, places=5)
        self.assertAlmostEqual(p2bn["prob_zero_allocators_pct"], 9.4010009, places=5)

        tid = diag["threshold_identification_and_syndication"]
        self.assertAlmostEqual(tid["F_star_syndicate_active_millions"], 3844.9619016, places=4)
        self.assertAlmostEqual(tid["F_star_syndicate_c5_gamma07_millions"], 3844.9619016, places=4)
        self.assertAlmostEqual(tid["table_BI_full_grid_min_millions"], 192.4167449, places=4)
        self.assertAlmostEqual(tid["table_BI_full_grid_max_millions"], 6579.3322466, places=4)

    def test_round7_reaudit_syndication_pilot_and_schema_regressions(self):
        """Covers cd8f267 re-audit fixes: simulator pilot %, syndication propagation, PDF prose, and mandatory columns."""
        import copy

        base_manifest = copy.deepcopy(core.load_results_manifest())

        # 1. Custom syndication (c=3, gamma=0.5) & pi_p=2 in HTML simulator and PDF macros/prose
        synd_cfg = KingmakingConfig(mode="scenario", c_syndicate=3.0, gamma_syndicate=0.50, pi_p=2.0)
        synd_diag = empirical.run_independent_empirical_diagnostics(
            alpha_baseline=synd_cfg.alpha,
            rho=synd_cfg.rho,
            n_ref=synd_cfg.n_ref,
            F_ref=synd_cfg.F_ref,
            c_synd=synd_cfg.c_syndicate,
            gamma_synd=synd_cfg.gamma_syndicate,
            n_pred_sims=1000,
            seed=2026,
        )
        self.assertAlmostEqual(
            synd_diag["threshold_identification_and_syndication"]["F_star_syndicate_active_millions"],
            1647.8408150,
            places=4,
        )

        synd_manifest = copy.deepcopy(base_manifest)
        synd_manifest["mode"] = "scenario"
        synd_manifest["active_config"] = synd_cfg.to_dict()
        synd_manifest["pareto_and_prop1"] = s1.verify_pareto_calibration_and_prop1(synd_cfg)
        synd_manifest["formalized_extensions"]["independent_empirical_diagnostics"] = synd_diag

        macros_synd = s4.build_macros_tex(synd_manifest)
        self.assertIn(r"\newcommand{\ActiveCSynd}{3}", macros_synd)
        self.assertIn(r"\newcommand{\ActiveGammaSynd}{0.50}", macros_synd)
        self.assertIn(r"\newcommand{\ExtFStarSyndBn}{1.65}", macros_synd)

        main_tex = s4.build_main_report_tex()
        self.assertNotIn("syndicates of five allocators with efficiency", main_tex)
        self.assertNotIn("independent five-member syndication", main_tex)
        self.assertNotIn(r"Under fixed $\alpha = 1.25$", main_tex)
        self.assertIn(r"\ActiveCSynd", main_tex)
        self.assertIn(r"\ActiveGammaSynd", main_tex)
        self.assertIn(r"\ActiveAlphaLabel", main_tex)

        t_d3_tex = s4.build_table_D3_nvca_bootstrap_tex(base_manifest)
        self.assertIn("only the associated 95\\% threshold confidence interval is suppressed", t_d3_tex)

        # Verify simulator relative pilot % (+113.6% not +227.2%) and active syndication (9.3 not 26.9) in Node VM
        sim_tpl = os.path.join(BASE_DIR, "kingmaking", "simulator_template.html")
        rendered_synd_html = s4.build_simulator_html(synd_manifest, sim_tpl)
        node_bin = shutil.which("node")
        if node_bin is not None:
            with tempfile.TemporaryDirectory() as tmp_sim_dir:
                tmp_html_path = os.path.join(tmp_sim_dir, "synd_sim.html")
                with open(tmp_html_path, "w", encoding="utf-8") as hf:
                    hf.write(rendered_synd_html)
                js_synd_probe = rf"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync({json.dumps(tmp_html_path)}, "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const elements = new Map();
function makeEl(id, initProps = {{}}) {{
  const el = Object.assign({{
    id, value: "1.25", min: "", max: "", step: "", innerHTML: "", textContent: "",
    style: {{ setProperty(){{}} }}, dataset: {{}},
    setAttribute(k, v){{ this[k] = String(v); }}, getAttribute(k){{ return this[k] || ""; }},
    appendChild(){{}}, remove(){{}},
    classList: {{ toggle(){{}}, add(){{}}, remove(){{}}, contains(){{ return false; }} }},
    addEventListener(){{}}, querySelector(){{ return makeEl("child"); }}, querySelectorAll(){{ return []; }},
    getBoundingClientRect(){{ return {{ width: 640, height: 320, left: 0, top: 0 }}; }}
  }}, initProps);
  elements.set(id, el);
  return el;
}}
makeEl("sl-F", {{ min: "2.0", max: "3.69897", step: "0.005", value: "3.0" }});
makeEl("sl-alpha", {{ min: "1.05", max: "2.10", step: "0.01", value: "1.25" }});
makeEl("sl-rho0", {{ min: "0.05", max: "0.60", step: "0.01", value: "0.20" }});
makeEl("sl-phi", {{ min: "0.00", max: "0.45", step: "0.01", value: "0.30" }});
makeEl("sl-r", {{ min: "0.00", max: "0.88", step: "0.02", value: "0.00" }});
makeEl("sl-piy", {{ min: "0.05", max: "1.00", step: "0.05", value: "0.25" }});
makeEl("sl-delta", {{ min: "0.05", max: "1.50", step: "0.05", value: "0.50" }});
makeEl("sl-nref", {{ min: "40", max: "220", step: "10", value: "100" }});
const ctx = {{
  console, HTMLElement: function(){{}}, Math, Number, String, Boolean, Array, Object, JSON,
  RegExp, Error, Set, Map, Float64Array, parseFloat, parseInt, isNaN, isFinite,
  window: {{ addEventListener(){{}}, innerWidth: 1440 }},
  document: {{
    createElement: (t) => makeEl(t), createElementNS: (_, t) => makeEl(t),
    getElementById: (id) => elements.get(id) || makeEl(id),
    querySelector: (s) => makeEl(s), querySelectorAll(){{ return []; }}, addEventListener(){{}}
  }}
}};
vm.createContext(ctx);
vm.runInContext(script, ctx);
process.stdout.write(JSON.stringify({{
  params: ctx.getParams(),
  kpiPilot: elements.get("kpi-pilot") ? elements.get("kpi-pilot").textContent : "",
  kpiNSub: elements.get("kpi-n-sub") ? elements.get("kpi-n-sub").textContent : "",
  tableCiiiHtml: elements.get("tbody-policy") ? elements.get("tbody-policy").innerHTML : ""
}}));
"""
                proc_synd = subprocess.run([node_bin, "-e", js_synd_probe], cwd=BASE_DIR, capture_output=True, text=True)
                self.assertEqual(proc_synd.returncode, 0, f"Node syndication probe failed: {proc_synd.stderr}")
                synd_out = json.loads(proc_synd.stdout)
                self.assertAlmostEqual(synd_out["params"]["cSyn"], 3.0, places=9)
                self.assertAlmostEqual(synd_out["params"]["gammaSyn"], 0.5, places=9)
                self.assertAlmostEqual(synd_out["params"]["piP"], 2.0, places=9)
                self.assertEqual(synd_out["kpiPilot"], "+113.6%")
                self.assertEqual(synd_out["kpiNSub"], "Syndicate of 3: 9.3")
                self.assertIn("(a) Syndication of 3 (γ = 0.50", synd_out["tableCiiiHtml"])

        # 2. Mandatory classification columns: removing any classification column MUST raise ValidationError
        raw_deals = pd.read_csv(empirical.DEALS_CSV_PATH)
        with tempfile.TemporaryDirectory() as tmp_schema_dir:
            for req_col in (
                "single_round",
                "pre_technical_evidence",
                "technical_evidence_status",
                "instrument_type",
                "date_precision",
            ):
                dropped_df = raw_deals.drop(columns=[req_col])
                dropped_csv = os.path.join(tmp_schema_dir, f"drop_{req_col}.csv")
                dropped_df.to_csv(dropped_csv, index=False)
                with self.assertRaises(
                    ValidationError, msg=f"Removing mandatory column {req_col!r} did not raise ValidationError"
                ):
                    empirical.load_and_audit_frontier_deals(csv_path=dropped_csv)

            bad_status_df = raw_deals.copy()
            bad_status_df.loc[0, "technical_evidence_status"] = "unknown_level"
            bad_status_csv = os.path.join(tmp_schema_dir, "bad_status.csv")
            bad_status_df.to_csv(bad_status_csv, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_audit_frontier_deals(csv_path=bad_status_csv)

    def test_round8_extended_stress_magic_and_poisson_regressions(self):
        """Covers 4b156bf re-audit: D4 pi_exec_signal, D3 spawning/boundary parity, Magic Feb 2024, Fig 2, and Poisson."""
        import copy
        import matplotlib.pyplot as plt
        import script2_figures_1_to_4 as s2

        # 1. D3 exact headcount preservation (Test A interior eta=0.026 & Test B boundary eta=0.010 at n=10, delta_y=0.25)
        spw_test_a = extensions.simulate_dynamic_spawning_and_self_fulfilling(
            n=10.0, delta_y=0.25, eta_spawn=0.026, r=0.0, T_cohorts=4, n_sims=100, batch_size=100
        )
        self.assertEqual(spw_test_a["n_spawning_headcount"], 10.0)
        self.assertFalse(spw_test_a["interior_regime_adjusted"])
        self.assertEqual(spw_test_a["equilibrium_regime"], "interior_positive")
        pi_star_a = extensions.dynamic_spawning_steady_state_pi_y(n=10.0, delta_y=0.25, eta_spawn=0.026, r=0.0)
        self.assertAlmostEqual(spw_test_a["rho_star"], pi_star_a / (1.0 + pi_star_a), places=12)
        self.assertAlmostEqual(spw_test_a["rho_star"] * 100.0, 0.4444444444, places=7)

        spw_test_b = extensions.simulate_dynamic_spawning_and_self_fulfilling(
            n=10.0, delta_y=0.25, eta_spawn=0.010, r=0.0, T_cohorts=4, n_sims=100, batch_size=100
        )
        self.assertEqual(spw_test_b["n_spawning_headcount"], 10.0)
        self.assertFalse(spw_test_b["interior_regime_adjusted"])
        self.assertEqual(spw_test_b["equilibrium_regime"], "boundary_zero")
        self.assertEqual(spw_test_b["pi_y_star"], 0.0)
        self.assertEqual(spw_test_b["rho_star"], 0.0)

        # 2. Conditional Poisson E[n_eff(N) | N >= 1] >= 1.0 across tiny expected headcounts down to 1e-50
        p_main = core.poisson_stochastic_neff(2.364354, 0.20)
        self.assertAlmostEqual(p_main["poisson_conditional_neff_ge1"], 1.8477448, places=6)
        p_1e12 = core.poisson_stochastic_neff(1e-12, 0.20)
        self.assertAlmostEqual(p_1e12["poisson_conditional_neff_ge1"], 1.0 + (1.0 / 3.0) * 1e-12, places=15)
        for tiny_lam in (1e-8, 1e-15, 1e-17, 1e-50):
            p_tiny = core.poisson_stochastic_neff(tiny_lam, 0.20)
            self.assertGreaterEqual(p_tiny["poisson_conditional_neff_ge1"], 1.0)

        # 3. Magic Feb 2024 ($117m) reclassification & strict pre-technical-evidence subset (10 rounds, 8 companies, $166.5m median)
        deals_df, _ = empirical.load_and_audit_frontier_deals()
        magic_b = deals_df[(deals_df["company"] == "Magic") & (deals_df["amount_usd_millions"] == 117.0)].iloc[0]
        self.assertFalse(bool(magic_b["pre_technical_evidence"]))
        self.assertEqual(str(magic_b["technical_evidence_status"]), "public_model_announcement_pre_round")
        strict_sub = deals_df[deals_df["single_round"] & deals_df["pre_technical_evidence"]]
        self.assertEqual(len(strict_sub), 10)
        self.assertEqual(int(strict_sub["company"].nunique()), 8)
        self.assertAlmostEqual(float(strict_sub["amount_usd_millions"].median()), 166.5, places=9)

        # 4. Figure 1 & Figure 2 plotted scatter coordinates exclude quarantined multi-round deals ($126m, $230m)
        captured_scatters: dict[str, list[list[float]]] = {}

        def _capture_save(fig_obj, fig_name: str) -> None:
            pts_list: list[list[float]] = []
            for ax_obj in fig_obj.axes:
                for coll in ax_obj.collections:
                    offs = coll.get_offsets()
                    if len(offs) > 6:
                        pts_list.append([round(float(x), 4) for x in offs[:, 0]])
            captured_scatters[fig_name] = pts_list
            plt.close(fig_obj)

        with mock.patch.object(s2, "save_figure", side_effect=_capture_save):
            s2.generate_figure1(KingmakingConfig())
            s2.generate_figure2(KingmakingConfig())

        self.assertEqual(len(captured_scatters["figure1_kingmaker_set"]), 1)
        self.assertEqual(len(captured_scatters["figure1_kingmaker_set"][0]), 12)
        self.assertEqual(len(captured_scatters["figure2_what_kingmakers_know"]), 2)
        for panel_xs in captured_scatters["figure2_what_kingmakers_know"]:
            self.assertEqual(len(panel_xs), 12)
            self.assertNotIn(126.0, panel_xs)
            self.assertNotIn(230.0, panel_xs)

        # 5. Extended economic stress scenario HTML simulator parity (isolated baseline fixture + active-output parity)
        node_bin = shutil.which("node")
        if node_bin is not None:
            active_disk_manifest = copy.deepcopy(core.load_results_manifest())
            base_manifest = copy.deepcopy(active_disk_manifest)
            base_manifest.update(mode="replicate", active_config=KingmakingConfig().to_dict())
            sim_tpl = os.path.join(BASE_DIR, "kingmaking", "simulator_template.html")
            stress_cfg = KingmakingConfig(
                mode="scenario",
                pi_exec_signal=0.5,
                delta_y_decay=0.35,
                eta_spawn=0.10,
                pi_y0_spawn=0.40,
                funding_boost_sigma=0.25,
                theta_cat_bias=0.70,
                pilot_boost=0.05,
            )
            stress_manifest = copy.deepcopy(base_manifest)
            stress_manifest["mode"] = "scenario"
            stress_manifest["active_config"] = stress_cfg.to_dict()

            f_grid41 = 100.0 * (30.0 ** (41.0 / 60.0))
            py_d4_base = extensions.evaluate_staged_real_options_across_F(np.array([f_grid41]))
            exp_d4_base = float(py_d4_base["selection_gain_millions"][0] + py_d4_base["abandonment_option_millions"][0])
            py_d4_stress = extensions.evaluate_staged_real_options_across_F(
                np.array([f_grid41]),
                psi_pilot_share=stress_cfg.psi_pilot,
                delta_pi_p=stress_cfg.pilot_boost * stress_cfg.pi_p,
                pi_exec_signal=stress_cfg.pi_exec_signal,
                sigma_V=stress_cfg.sigma_V_scale,
                sigma_arch=stress_cfg.sigma_arch,
                alpha=stress_cfg.alpha,
                n_ref=stress_cfg.n_ref,
                F_ref=stress_cfg.F_ref,
                pi_y=stress_cfg.pi_y,
                pi_p=stress_cfg.pi_p,
                r=stress_cfg.r_risk,
            )
            exp_d4_stress = float(
                py_d4_stress["selection_gain_millions"][0] + py_d4_stress["abandonment_option_millions"][0]
            )

            def _probe_simulator_charts(manifest_obj: dict) -> dict:
                rendered_html = s4.build_simulator_html(manifest_obj, sim_tpl)
                with tempfile.TemporaryDirectory() as tmp_d:
                    hp = os.path.join(tmp_d, "probe_sim.html")
                    with open(hp, "w", encoding="utf-8") as hf:
                        hf.write(rendered_html)
                    js_code = rf"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync({json.dumps(hp)}, "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const elements = new Map();
function makeEl(id, initProps = {{}}) {{
  const el = Object.assign({{
    id, value: "1.25", min: "", max: "", step: "", innerHTML: "", textContent: "",
    style: {{ setProperty(){{}} }}, dataset: {{}},
    setAttribute(k, v){{ this[k] = String(v); }}, getAttribute(k){{ return this[k] || ""; }},
    appendChild(){{}}, remove(){{}},
    classList: {{ toggle(){{}}, add(){{}}, remove(){{}}, contains(){{ return false; }} }},
    addEventListener(){{}}, querySelector(){{ return makeEl("child"); }}, querySelectorAll(){{ return []; }},
    getBoundingClientRect(){{ return {{ width: 640, height: 320, left: 0, top: 0 }}; }}
  }}, initProps);
  elements.set(id, el);
  return el;
}}
makeEl("sl-F", {{ min: "2.0", max: "3.69897", step: "0.005", value: "3.0" }});
makeEl("sl-alpha", {{ min: "1.05", max: "2.10", step: "0.01", value: "1.25" }});
makeEl("sl-rho0", {{ min: "0.05", max: "0.60", step: "0.01", value: "0.20" }});
makeEl("sl-phi", {{ min: "0.00", max: "0.45", step: "0.01", value: "0.30" }});
makeEl("sl-r", {{ min: "0.00", max: "0.88", step: "0.02", value: "0.00" }});
makeEl("sl-piy", {{ min: "0.05", max: "1.00", step: "0.05", value: "0.25" }});
makeEl("sl-delta", {{ min: "0.05", max: "1.50", step: "0.05", value: "0.50" }});
makeEl("sl-nref", {{ min: "40", max: "220", step: "10", value: "100" }});
const ctx = {{
  console, HTMLElement: function(){{}}, Math, Number, String, Boolean, Array, Object, JSON,
  RegExp, Error, Set, Map, Float64Array, parseFloat, parseInt, isNaN, isFinite,
  window: {{ addEventListener(){{}}, innerWidth: 1440 }},
  document: {{
    createElement: (t) => makeEl(t), createElementNS: (_, t) => makeEl(t),
    getElementById: (id) => elements.get(id) || makeEl(id),
    querySelector: (s) => makeEl(s), querySelectorAll(){{ return []; }}, addEventListener(){{}}
  }}
}};
vm.createContext(ctx);
vm.runInContext(script, ctx);
const captured = {{}};
const origMount = ctx.mountInteractiveChart;
ctx.mountInteractiveChart = (id, cfg) => {{
  if (id === "stage-fig7a") captured.initialRho = cfg.series[2].pts[0][1];
  if (id === "stage-fig7b") captured.staged41 = cfg.series[0].pts[41][1];
  if (id === "stage-fig8b") captured.catBiasedMid = cfg.series[2].pts[16][1];
  return origMount(id, cfg);
}};
ctx.renderAll();
captured.policyHtml = elements.get("tbody-policy") ? elements.get("tbody-policy").innerHTML : "";
captured.civHtml = elements.get("tbody-table-civ") ? elements.get("tbody-table-civ").innerHTML : "";
process.stdout.write(JSON.stringify(captured));
"""
                    pr = subprocess.run([node_bin, "-e", js_code], cwd=BASE_DIR, capture_output=True, text=True)
                    self.assertEqual(pr.returncode, 0, f"Node stress probe failed: {pr.stderr}")
                    return json.loads(pr.stdout)

            base_sim = _probe_simulator_charts(base_manifest)
            stress_sim = _probe_simulator_charts(stress_manifest)

            # Baseline vs Stress initial D3 correlation (13.0435% vs 28.5714%)
            self.assertAlmostEqual(base_sim["initialRho"], 100.0 * 0.15 / 1.15, places=6)
            self.assertAlmostEqual(stress_sim["initialRho"], 100.0 * 0.40 / 1.40, places=6)

            # Baseline vs Stress D4 staged real-options gain at grid point 41 ($164.566m vs $93.716m)
            self.assertAlmostEqual(base_sim["staged41"], exp_d4_base, delta=0.05)
            self.assertAlmostEqual(stress_sim["staged41"], exp_d4_stress, delta=0.05)
            self.assertAlmostEqual(stress_sim["staged41"], 93.716, delta=0.05)

            # Dynamic policy highlighting: baseline highlights (c) Pilot; stress (+5% pilot) highlights (a) Syndication
            base_rows = [r for r in base_sim["policyHtml"].split("<tr ") if "scope=\"row\"" in r]
            stress_rows = [r for r in stress_sim["policyHtml"].split("<tr ") if "scope=\"row\"" in r]
            self.assertIn("is-highlight", base_rows[4])
            self.assertNotIn("is-highlight", base_rows[1])
            self.assertIn("is-highlight", stress_rows[1])
            self.assertNotIn("is-highlight", stress_rows[4])

            # Category bias response: theta_cat_bias = 0.70 strictly raises winner survival vs 1.50
            self.assertGreater(stress_sim["catBiasedMid"], base_sim["catBiasedMid"] + 15.0)
            self.assertIn("+0.25σ_q compute treatment boost", stress_sim["civHtml"])
            self.assertIn("+0.70σ_q category bias", stress_sim["civHtml"])

            # Active disk manifest parity (passes identically under baseline OR any custom CLI scenario run)
            act_cfg = KingmakingConfig(**active_disk_manifest["active_config"])
            active_sim = _probe_simulator_charts(active_disk_manifest)
            u_act = 1.0 - act_cfg.r_risk
            exp_act_rho0 = 100.0 * act_cfg.pi_y0_spawn / (act_cfg.pi_y0_spawn + u_act * u_act * act_cfg.pi_p)
            py_d4_act = extensions.evaluate_staged_real_options_across_F(
                np.array([f_grid41]),
                psi_pilot_share=act_cfg.psi_pilot,
                delta_pi_p=act_cfg.pilot_boost * act_cfg.pi_p,
                pi_exec_signal=act_cfg.pi_exec_signal,
                sigma_V=act_cfg.sigma_V_scale,
                sigma_arch=act_cfg.sigma_arch,
                alpha=act_cfg.alpha,
                n_ref=act_cfg.n_ref,
                F_ref=act_cfg.F_ref,
                pi_y=act_cfg.pi_y,
                pi_p=act_cfg.pi_p,
                r=act_cfg.r_risk,
            )
            exp_d4_act = float(
                py_d4_act["selection_gain_millions"][0] + py_d4_act["abandonment_option_millions"][0]
            )
            self.assertAlmostEqual(active_sim["initialRho"], exp_act_rho0, places=6)
            self.assertAlmostEqual(active_sim["staged41"], exp_d4_act, delta=0.05)

    def test_round9_preset_reset_exact_f_and_vintage_gating(self):
        """Covers 9811f02 re-audit: preset full reset, exact sub-$100m/$5bn F, raw n(F)<1, vintage gating, and Form D."""
        import copy

        # 1. SEC Form D provenance, progressive sample-restriction medians, and 54-case sensitivity grid
        deals_df, audit = empirical.load_and_audit_frontier_deals()
        self.assertEqual(audit["n_sec_form_d_corroborated"], 3)
        ess = deals_df[deals_df["company"] == "Essential AI"].iloc[0]
        self.assertEqual(str(ess["date_precision"]), "announcement_month")
        self.assertEqual(str(ess["sec_first_sale_date"]), "2023-10-30")
        self.assertAlmostEqual(float(ess["sec_form_d_sold_usd_millions"]), 36.50, places=2)
        magic_320 = deals_df[(deals_df["company"] == "Magic") & (deals_df["amount_usd_millions"] == 320.0)].iloc[0]
        self.assertEqual(str(magic_320["date_precision"]), "announcement_month")
        self.assertEqual(str(magic_320["sec_first_sale_date"]), "2024-03-29")
        self.assertAlmostEqual(float(magic_320["sec_form_d_sold_usd_millions"]), 320.75, places=2)

        rob = audit["sample_restriction_robustness"]
        self.assertEqual(
            (rob["verified_single_rounds"]["n_transactions"], rob["verified_single_rounds"]["median_usd_m"]),
            (15, 220.0),
        )
        self.assertEqual(
            (
                rob["strict_no_prior_technical_disclosure"]["n_transactions"],
                rob["strict_no_prior_technical_disclosure"]["median_usd_m"],
            ),
            (10, 166.5),
        )
        self.assertEqual(
            (
                rob["priced_equity_no_prior_disclosure"]["n_transactions"],
                rob["priced_equity_no_prior_disclosure"]["median_usd_m"],
            ),
            (9, 113.0),
        )
        self.assertEqual(
            (
                rob["first_listed_single_round_per_company"]["n_transactions"],
                rob["first_listed_single_round_per_company"]["n_above_paper_F_star"],
            ),
            (11, 1),
        )
        self.assertEqual(
            (
                rob["strict_no_disclosure_excluding_2bn_firms"]["n_transactions"],
                rob["strict_no_disclosure_excluding_2bn_firms"]["median_usd_m"],
            ),
            (7, 105.0),
        )

        diag = empirical.run_independent_empirical_diagnostics(n_pred_sims=500, seed=2026)
        tid = diag["threshold_identification_and_syndication"]
        self.assertEqual(tid["n_sensitivity_grid_cases"], 54)
        self.assertAlmostEqual(tid["F_star_2025_lorenz_millions"], 882.2182, places=2)
        self.assertGreater(tid["F_star_2025_fs_millions"], 1150.0)

        # 2. Simulator preset full-config reset, exact transaction F ($25m/$56.5m/$70m/$113m/$5bn), raw n<1, and vintage gating
        sim_tpl = os.path.join(BASE_DIR, "kingmaking", "simulator_template.html")
        with open(sim_tpl, "r", encoding="utf-8") as tf:
            tpl_raw = tf.read()
        self.assertNotIn("18 Disaggregated Frontier AI Rounds", tpl_raw)

        node_bin = shutil.which("node")
        if node_bin is not None:
            synd_manifest = copy.deepcopy(core.load_results_manifest())
            synd_manifest.update(
                mode="scenario",
                active_config=KingmakingConfig(
                    mode="scenario", c_syndicate=3.0, gamma_syndicate=0.50, pi_p=2.0
                ).to_dict(),
            )
            rendered_synd = s4.build_simulator_html(synd_manifest, sim_tpl)
            with tempfile.TemporaryDirectory() as tmp_d:
                hp = os.path.join(tmp_d, "round9_sim.html")
                with open(hp, "w", encoding="utf-8") as hf:
                    hf.write(rendered_synd)
                js_r9 = rf"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync({json.dumps(hp)}, "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const elements = new Map();
function makeEl(id, initProps = {{}}) {{
  const el = Object.assign({{
    id, value: "1.25", min: "", max: "", step: "", innerHTML: "", textContent: "",
    style: {{ setProperty(){{}} }}, dataset: {{}},
    setAttribute(k, v){{ this[k] = String(v); }}, getAttribute(k){{ return this[k] || ""; }},
    appendChild(){{}}, remove(){{}},
    classList: {{ toggle(){{}}, add(){{}}, remove(){{}}, contains(){{ return false; }} }},
    addEventListener(){{}}, querySelector(){{ return makeEl("child"); }}, querySelectorAll(){{ return []; }},
    getBoundingClientRect(){{ return {{ width: 640, height: 320, left: 0, top: 0 }}; }}
  }}, initProps);
  elements.set(id, el);
  return el;
}}
makeEl("sl-F", {{ min: "1.39794", max: "3.69897", step: "any", value: "3.0" }});
makeEl("sl-alpha", {{ min: "1.05", max: "2.10", step: "0.01", value: "1.25" }});
makeEl("sl-rho0", {{ min: "0.05", max: "0.60", step: "0.01", value: "0.20" }});
makeEl("sl-phi", {{ min: "0.00", max: "0.45", step: "0.01", value: "0.30" }});
makeEl("sl-r", {{ min: "0.00", max: "0.88", step: "0.02", value: "0.00" }});
makeEl("sl-piy", {{ min: "0.05", max: "1.00", step: "0.05", value: "0.25" }});
makeEl("sl-delta", {{ min: "0.05", max: "1.50", step: "0.05", value: "0.50" }});
makeEl("sl-nref", {{ min: "40", max: "220", step: "10", value: "100" }});
const ctx = {{
  console, HTMLElement: function(){{}}, Math, Number, String, Boolean, Array, Object, JSON,
  RegExp, Error, Set, Map, Float64Array, parseFloat, parseInt, isNaN, isFinite,
  window: {{ addEventListener(){{}}, innerWidth: 1440 }},
  document: {{
    createElement: (t) => makeEl(t), createElementNS: (_, t) => makeEl(t),
    getElementById: (id) => elements.get(id) || makeEl(id),
    querySelector: (s) => makeEl(s), querySelectorAll(){{ return []; }}, addEventListener(){{}}
  }}
}};
vm.createContext(ctx);
vm.runInContext(script, ctx);

const out = {{}};
// A. Initial custom syndication state (pi_p=2, c=3, gamma=0.5)
out.initPilot = elements.get("kpi-pilot").textContent;
out.initNSub = elements.get("kpi-n-sub").textContent;
out.initPipLbl = elements.get("lbl-pip-val").textContent;
out.hdrDeals = elements.get("hdr-deals-summary").textContent;

// B. Clicking Paper Baseline preset MUST reset hidden pi_p=1, c=5, gamma=0.7 (+56.8%, Syndicate of 5: 26.9)
ctx.applyScenarioPreset("baseline", null);
out.resetParams = ctx.getParams();
out.resetPilot = elements.get("kpi-pilot").textContent;
out.resetNSub = elements.get("kpi-n-sub").textContent;
out.resetPipLbl = elements.get("lbl-pip-val").textContent;

// C. Exact deal values ($25m, $56.5m, $70m, $113m, $5,000m) without $100m clamping or log quantization
out.selectedF = [];
for (const fv of [25.0, 56.5, 70.0, 113.0, 5000.0]) {{
  ctx.setCostFromChart(fv, "Deal test");
  out.selectedF.push({{
    requested: fv,
    actualF: ctx.getParams().F,
    valFText: elements.get("val-F").textContent,
    kpiN: elements.get("kpi-n").textContent,
    kpiNSub: elements.get("kpi-n-sub").textContent,
    desc: elements.get("scenario-desc").innerHTML
  }});
}}

// D. NVCA vintage provenance gating & unrounded 2025 alpha_lorenz
ctx.applyScenarioPreset("baseline", null);
ctx.setAlphaFromVintage(1.78999044, "2015", {{
  isObserved: false, excluded: true, unitType: "funds", provenance: "calibrated_historical_benchmark", withinDomain: true
}});
out.after2015Alpha = ctx.getParams().alpha;
out.after2015Desc = elements.get("scenario-desc").innerHTML;

ctx.setAlphaFromVintage(1.09716885, "2026-Q1", {{
  isObserved: true, excluded: true, unitType: "firms_over_funds", provenance: "exact_published", withinDomain: false
}});
out.afterQ1Alpha = ctx.getParams().alpha;
out.afterQ1Desc = elements.get("scenario-desc").innerHTML;

const exact2025 = 1.3759126709448255;
ctx.setAlphaFromVintage(exact2025, "2025", {{
  isObserved: true, excluded: false, unitType: "funds", provenance: "exact_published", withinDomain: true
}});
out.after2025Alpha = ctx.getParams().alpha;
out.after2025Desc = elements.get("scenario-desc").innerHTML;

process.stdout.write(JSON.stringify(out));
"""
                pr9 = subprocess.run([node_bin, "-e", js_r9], cwd=BASE_DIR, capture_output=True, text=True)
                self.assertEqual(pr9.returncode, 0, f"Node Round-9 probe failed: {pr9.stderr}")
                r9 = json.loads(pr9.stdout)

                self.assertEqual(r9["initPilot"], "+113.6%")
                self.assertEqual(r9["initNSub"], "Syndicate of 3: 9.3")
                self.assertEqual(r9["initPipLbl"], "2")
                self.assertIn("17 Ledger Entries", r9["hdrDeals"])

                self.assertAlmostEqual(r9["resetParams"]["piP"], 1.0, places=12)
                self.assertAlmostEqual(r9["resetParams"]["cSyn"], 5.0, places=12)
                self.assertAlmostEqual(r9["resetParams"]["gammaSyn"], 0.70, places=12)
                self.assertEqual(r9["resetPilot"], "+56.8%")
                self.assertEqual(r9["resetNSub"], "Syndicate of 5: 26.9")
                self.assertEqual(r9["resetPipLbl"], "1")

                for item in r9["selectedF"]:
                    self.assertAlmostEqual(item["actualF"], item["requested"], places=9)
                self.assertEqual(r9["selectedF"][0]["valFText"], "$25m")
                self.assertEqual(r9["selectedF"][1]["valFText"], "$56.5m")
                self.assertEqual(r9["selectedF"][2]["valFText"], "$70m")
                self.assertEqual(r9["selectedF"][3]["valFText"], "$113m")
                self.assertEqual(r9["selectedF"][4]["valFText"], "$5.00bn")
                self.assertIn("below the calibrated frontier domain", r9["selectedF"][0]["desc"])
                self.assertEqual(r9["selectedF"][4]["kpiN"], "0.75")
                self.assertIn("Π uses n≥1 floor (1.00)", r9["selectedF"][4]["kpiNSub"])

                self.assertAlmostEqual(r9["after2015Alpha"], 1.25, places=12)
                self.assertIn("Provenance Gate", r9["after2015Desc"])
                self.assertAlmostEqual(r9["afterQ1Alpha"], 1.25, places=12)
                self.assertIn("Provenance Gate", r9["afterQ1Desc"])
                self.assertAlmostEqual(r9["after2025Alpha"], 1.3759126709448255, places=12)
                self.assertIn("Observed NVCA 2026 Yearbook", r9["after2025Desc"])

    def test_round10_ssi_conditional_calendar_chronology_and_lognormal_robustness(self):
        """Covers 893170f re-audit: conditional SSI prose (all 3 branches), calendar/chronology validation, and 4-moment Lognormal robustness."""
        import copy

        # 1. All 3 branches of conditional SSI $1bn threshold interpretation + custom scenario LaTeX macro check
        reg_sw, tex_sw = s4.format_ssi_threshold_comparison_tex(882.22, 1202.56, ssi_amount_m=1000.0)
        self.assertEqual(reg_sw, "switches_sides")
        self.assertIn("switch sides", tex_sw)

        reg_hi, tex_hi = s4.format_ssi_threshold_comparison_tex(1037.55, 1447.31, ssi_amount_m=1000.0)
        self.assertEqual(reg_hi, "both_thresholds_above_ssi_1bn")
        self.assertIn("leaving both 2025 thresholds above", tex_hi)
        self.assertNotIn("switch sides", tex_hi)

        reg_lo, tex_lo = s4.format_ssi_threshold_comparison_tex(322.11, 380.44, ssi_amount_m=1000.0)
        self.assertEqual(reg_lo, "both_thresholds_at_or_below_ssi_1bn")
        self.assertIn("at or above both 2025 thresholds", tex_lo)
        self.assertNotIn("switch sides", tex_lo)

        diag_rho25 = empirical.run_independent_empirical_diagnostics(
            alpha_baseline=1.375, rho=0.25, n_ref=100.0, n_pred_sims=200, seed=2026
        )
        tid_25 = diag_rho25["threshold_identification_and_syndication"]
        self.assertFalse(tid_25["ssi_1bn_2025_estimator_switches_sides"])
        self.assertEqual(tid_25["ssi_1bn_2025_estimator_regime"], "both_thresholds_above_ssi_1bn")

        custom_manifest = copy.deepcopy(core.load_results_manifest())
        custom_manifest["mode"] = "scenario"
        custom_manifest["active_config"] = KingmakingConfig(
            mode="scenario", alpha=1.375, rho=0.25, r_risk=0.30, pilot_boost=0.60
        ).to_dict()
        if not any(
            r.get("Metric") == "Share of ceiling, rho * n_eff"
            and r.get("alpha_numeric") is not None
            and abs(float(r["alpha_numeric"]) - 1.375) <= 1e-9
            for r in custom_manifest["table1_records"]
        ):
            custom_manifest["table1_records"].append({
                "alpha": "1.375",
                "alpha_numeric": 1.375,
                "Metric": "Share of ceiling, rho * n_eff",
                "$100m": 0.25 * float(core.effective_judgments(core.kingmakers_n(100.0, 1.375), 0.25)),
                "$300m": 0.25 * float(core.effective_judgments(core.kingmakers_n(300.0, 1.375), 0.25)),
                "$1bn": 0.25 * float(core.effective_judgments(core.kingmakers_n(1000.0, 1.375), 0.25)),
                "$2bn": 0.25 * float(core.effective_judgments(core.kingmakers_n(2000.0, 1.375), 0.25)),
                "Threshold F*": "",
            })
        custom_manifest["formalized_extensions"]["independent_empirical_diagnostics"] = diag_rho25
        custom_macros = s4.build_macros_tex(custom_manifest)
        self.assertIn("leaving both 2025 thresholds above", custom_macros)
        self.assertNotIn("switch sides", custom_macros)

        # 2. Magic Feb 12, 2024 SEC date, Magic Aug 2024 LTM-1 provenance, and Sakana AI Mar 19, 2024 arXiv URL
        deals_df, aud = empirical.load_and_audit_frontier_deals()
        magic_b = deals_df[(deals_df["company"] == "Magic") & (deals_df["amount_usd_millions"] == 117.0)].iloc[0]
        self.assertEqual(str(magic_b["sec_first_sale_date"]), "2024-02-12")
        magic_s = deals_df[(deals_df["company"] == "Magic") & (deals_df["amount_usd_millions"] == 320.0)].iloc[0]
        self.assertEqual(str(magic_s["sec_first_sale_date"]), "2024-03-29")
        self.assertEqual(str(magic_s["prior_technical_disclosure_date"]), "2023-06-06")
        self.assertEqual(str(magic_s["prior_technical_evidence_url"]), "https://magic.dev/blog/ltm-1")
        self.assertEqual(str(magic_s["technical_evidence_status"]), "public_model_announcement_pre_round")
        sakana = deals_df[deals_df["company"] == "Sakana AI"].iloc[0]
        self.assertEqual(str(sakana["prior_technical_disclosure_date"]), "2024-03-19")
        self.assertEqual(str(sakana["prior_technical_evidence_url"]), "https://arxiv.org/abs/2403.13187")
        self.assertEqual(aud["n_with_public_model_announcement"], 2)
        self.assertEqual(aud["n_with_public_demo_or_paper"], 2)

        # 3. Strict calendar-date parsing, cross-field SEC/evidence URL requirements, and chronological consistency
        raw_deals = pd.read_csv(empirical.DEALS_CSV_PATH)
        with tempfile.TemporaryDirectory() as tmp_d:
            # (a) Impossible calendar date (February 31, 2024)
            bad_cal = raw_deals.copy()
            bad_cal.loc[bad_cal["deal_id"] == 4, "sec_first_sale_date"] = "2024-02-31"
            p_cal = os.path.join(tmp_d, "bad_cal.csv")
            bad_cal.to_csv(p_cal, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_audit_frontier_deals(p_cal)

            # (b) SEC first-sale date without SEC source URL (and non-sec.gov URL)
            no_sec_url = raw_deals.copy()
            no_sec_url.loc[no_sec_url["deal_id"] == 3, "sec_filing_url"] = np.nan
            p_nsec = os.path.join(tmp_d, "no_sec_url.csv")
            no_sec_url.to_csv(p_nsec, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_audit_frontier_deals(p_nsec)

            non_sec_host = raw_deals.copy()
            non_sec_host.loc[non_sec_host["deal_id"] == 3, "sec_filing_url"] = "https://example.com/formd.xml"
            p_hsec = os.path.join(tmp_d, "non_sec_host.csv")
            non_sec_host.to_csv(p_hsec, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_audit_frontier_deals(p_hsec)

            # (c) Future October 2026 technical disclosure classified as preceding a 2024 financing
            bad_future = raw_deals.copy()
            bad_future.loc[bad_future["deal_id"] == 8, "prior_technical_disclosure_date"] = "2026-10-15"
            p_fut = os.path.join(tmp_d, "bad_future.csv")
            bad_future.to_csv(p_fut, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_audit_frontier_deals(p_fut)

            # (d) Technical disclosure dated Aug 2024 after March 29, 2024 SEC first-sale commitment
            bad_after_sec = raw_deals.copy()
            bad_after_sec.loc[bad_after_sec["deal_id"] == 7, "prior_technical_disclosure_date"] = "2024-08-29"
            p_asec = os.path.join(tmp_d, "bad_after_sec.csv")
            bad_after_sec.to_csv(p_asec, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_audit_frontier_deals(p_asec)

        # 4. Four-moment 2025 NVCA Pareto vs. Lognormal comparison, Lognormal eligibility, and Top-10 check capacity
        diag_base = empirical.run_independent_empirical_diagnostics(n_pred_sims=200, seed=2026)
        dist = diag_base["distribution_comparison_2025"]
        self.assertTrue(dist["full_pareto"]["k_min_exceeds_observed_median"])
        self.assertAlmostEqual(dist["full_pareto"]["k_min_m"], 31.2907, places=3)
        fm = dist["four_moment_out_of_sample_comparison"]
        self.assertTrue(fm["lognormal_dominates_all_four_moments"])
        self.assertLess(fm["lognormal_bracket_mae_pp"], 4.0)
        self.assertGreater(fm["pareto_bracket_mae_pp"], 15.0)
        br_map = {int(b["threshold_usd_m"]): b for b in fm["capital_brackets"]}
        self.assertAlmostEqual(br_map[250]["observed_share_pct"], 69.552239, places=4)
        self.assertAlmostEqual(br_map[250]["pareto_pred_share_agg_mean_pct"], 45.785654, places=4)
        self.assertAlmostEqual(br_map[250]["lognormal_pred_share_agg_mean_pct"], 64.490026, places=4)
        self.assertAlmostEqual(br_map[500]["observed_share_pct"], 52.238806, places=4)
        self.assertAlmostEqual(br_map[500]["pareto_pred_share_agg_mean_pct"], 35.283238, places=4)
        self.assertAlmostEqual(br_map[500]["lognormal_pred_share_agg_mean_pct"], 48.317409, places=4)
        self.assertAlmostEqual(br_map[1000]["observed_share_pct"], 34.477612, places=4)
        self.assertAlmostEqual(br_map[1000]["pareto_pred_share_agg_mean_pct"], 27.189890, places=4)
        self.assertAlmostEqual(br_map[1000]["lognormal_pred_share_agg_mean_pct"], 32.420727, places=4)

        ln_rob = diag_base["lognormal_eligibility_robustness"]
        self.assertAlmostEqual(ln_rob["kappa_1.00"]["F_star_solo_millions"], 1288.43, places=1)
        self.assertAlmostEqual(ln_rob["kappa_0.50"]["F_star_solo_millions"], 942.30, places=1)
        self.assertAlmostEqual(ln_rob["kappa_0.25"]["F_star_solo_millions"], 725.31, places=1)
        self.assertGreater(
            ln_rob["kappa_0.50"]["by_round_size"]["$2bn"]["local_thinning_alpha"],
            ln_rob["kappa_0.50"]["by_round_size"]["$100m"]["local_thinning_alpha"] + 0.8,
        )

        # Scalar/array broadcasting on lognormal_kingmakers_n and lognormal_local_elasticity_alpha
        mu_ln = dist["lognormal"]["mu_log_m"]
        sig_ln = dist["lognormal"]["sigma"]
        arr_n = empirical.lognormal_kingmakers_n(np.array([100.0, 1000.0]), mu_ln, sig_ln, kappa=0.50)
        self.assertEqual(arr_n.shape, (2,))
        self.assertAlmostEqual(float(arr_n[0]), 100.0, places=9)
        self.assertAlmostEqual(
            float(arr_n[1]),
            empirical.lognormal_kingmakers_n(1000.0, mu_ln, sig_ln, kappa=0.50),
            places=12,
        )

        chk_cap = diag_base["nvca_2025_top10_reconstruction"]["top10_check_capacity_at_1bn"]
        self.assertEqual([c["eligible_top10_vehicles"] for c in chk_cap], [0, 0, 1, 5, 10])
        self.assertEqual([c["eligible_top10_distinct_firms"] for c in chk_cap], [0, 0, 1, 4, 8])

        d4_tex = s4.build_table_D4_distributional_robustness_tex(custom_manifest)
        self.assertIn("Panel A: Within-Vintage 2025 NVCA Moments", d4_tex)
        self.assertIn("64.49\\%", d4_tex)
        self.assertIn("LN fixed-$n_{\\mathrm{ref}}$ ($\\kappa = 0.50$)", d4_tex)

    def test_round11_floored_elasticity_fixed_pop_and_historical_2015_2024_validation(self):
        """Covers 53cd52b re-audit: floored elasticity derivative parity (60 pts), fixed-pop LN, 2015-2024 NVCA validation, None threshold, and JS manifest sync."""
        import copy
        import math

        # 1. Exact symmetric finite-difference elasticity parity across all 5 scenarios x 3 kappa x 4 F = 60 points
        scenarios = [
            ("baseline", 1.25, 0.20, 100.0),
            ("custom", 1.375, 0.25, 100.0),
            ("synd", 1.25, 0.20, 100.0),
            ("stress", 1.25, 0.20, 100.0),
            ("boundary", 1.25, 0.40, 50.0),
        ]
        n_floor_binding_cases = 0
        for _, a_v, r_v, nr_v in scenarios:
            d_s = empirical.run_independent_empirical_diagnostics(
                alpha_baseline=a_v, rho=r_v, n_ref=nr_v, n_pred_sims=40, seed=2026
            )
            mu_ln = d_s["distribution_comparison_2025"]["lognormal"]["mu_log_m"]
            sig_ln = d_s["distribution_comparison_2025"]["lognormal"]["sigma"]
            ln_r = d_s["lognormal_eligibility_robustness"]
            for k_str, k_val in (("kappa_1.00", 1.00), ("kappa_0.50", 0.50), ("kappa_0.25", 0.25)):
                self.assertAlmostEqual(
                    ln_r[k_str]["ceiling_share_at_F_star_pct"], 100.0 / (2.0 - r_v), places=10
                )
                for _, pt in ln_r[k_str]["by_round_size"].items():
                    fv = float(pt["F_millions"])
                    h = 1e-6
                    f_hi = fv * math.exp(h)
                    f_lo = fv * math.exp(-h)
                    ne_hi = float(
                        core.effective_judgments(
                            max(1.0, float(empirical.lognormal_kingmakers_n(f_hi, mu_ln, sig_ln, k_val, nr_v))),
                            r_v,
                        )
                    )
                    ne_lo = float(
                        core.effective_judgments(
                            max(1.0, float(empirical.lognormal_kingmakers_n(f_lo, mu_ln, sig_ln, k_val, nr_v))),
                            r_v,
                        )
                    )
                    num_elast = abs(-(math.log(ne_hi) - math.log(ne_lo)) / (2.0 * h))
                    if pt["floor_binds_n_lt_1"]:
                        n_floor_binding_cases += 1
                        self.assertEqual(pt["abs_elasticity_eps"], 0.0)
                        self.assertEqual(pt["abs_elasticity_eps_floored"], 0.0)
                        self.assertGreater(pt["abs_elasticity_eps_continuous"], 0.5)
                    self.assertAlmostEqual(pt["abs_elasticity_eps"], num_elast, places=7)
        self.assertEqual(n_floor_binding_cases, 6)

        # Exact transition kink n == 1.0 -> abs_elasticity_eps_floored is None
        kink_pt = empirical._compute_lognormal_point_metrics(fv=1500.0, n_ln_raw=1.0, alpha_loc=1.8, rho=0.20)
        self.assertIsNone(kink_pt["abs_elasticity_eps_floored"])
        self.assertAlmostEqual(kink_pt["abs_elasticity_eps_continuous"], 1.8 * 0.8, places=12)

        # Zero "halfway" wording in empirical.py
        with open(os.path.join(BASE_DIR, "kingmaking", "empirical.py"), "r", encoding="utf-8") as ef:
            self.assertNotIn("halfway", ef.read().lower())

        # 2. Nonexistent threshold returns None (never 0.0)
        diag_b = empirical.run_independent_empirical_diagnostics(n_pred_sims=60, seed=2026)
        mu_b = diag_b["distribution_comparison_2025"]["lognormal"]["mu_log_m"]
        sig_b = diag_b["distribution_comparison_2025"]["lognormal"]["sigma"]
        self.assertIsNone(empirical.lognormal_threshold_F_star(mu_b, sig_b, rho=0.05, kappa=1.0, n_ref=1.0))
        self.assertIsNone(
            empirical.lognormal_fixed_pop_threshold_F_star(mu_b, sig_b, n_population=4.0, rho=0.20, kappa=1.0)
        )

        # 3. Fixed-population vs. fixed-reference lognormal sensitivity + zero-investor probability at $2bn, kappa=0.25
        ln_b = diag_b["lognormal_eligibility_robustness"]
        self.assertEqual(round(ln_b["kappa_1.00"]["implied_investor_population"]), 445)
        self.assertEqual(round(ln_b["kappa_0.50"]["implied_investor_population"]), 827)
        self.assertEqual(round(ln_b["kappa_0.25"]["implied_investor_population"]), 1767)
        pt_q25_2b = ln_b["kappa_0.25"]["by_round_size"]["$2bn"]
        self.assertAlmostEqual(pt_q25_2b["n_kingmakers_raw"], 0.658308, places=4)
        self.assertAlmostEqual(pt_q25_2b["prob_zero_allocators_pct"], 51.770630, places=4)
        self.assertAlmostEqual(pt_q25_2b["n_eff_poisson_expected"], 0.592408, places=4)

        fpop = ln_b["fixed_population_counterfactuals"]
        fp_445 = fpop["pop_calibrated_at_kappa1"]["by_kappa"]
        self.assertAlmostEqual(fp_445["kappa_1.00"]["F_star_solo_millions"], 1288.4333, places=2)
        self.assertAlmostEqual(fp_445["kappa_0.50"]["F_star_solo_millions"], 644.2166, places=2)
        self.assertAlmostEqual(fp_445["kappa_0.25"]["F_star_solo_millions"], 322.1083, places=2)
        self.assertAlmostEqual(fp_445["kappa_0.25"]["reduction_vs_fixed_ref_pct"], 55.5898, places=2)

        fp_585 = fpop["pop_nvca_2025_funds_585"]["by_kappa"]
        self.assertAlmostEqual(fp_585["kappa_1.00"]["F_star_solo_millions"], 1529.174, places=1)
        self.assertAlmostEqual(fp_585["kappa_0.50"]["F_star_solo_millions"], 764.587, places=1)
        self.assertAlmostEqual(fp_585["kappa_0.25"]["F_star_solo_millions"], 382.294, places=1)

        # 4. 2015-2024 historical NVCA Yearbook 10-vintage validation (35/40 Lognormal wins, zero synthetic benchmarks)
        hist = diag_b["distribution_comparison_2025"]["historical_2015_2024_validation"]
        self.assertFalse(hist["uses_synthetic_concentration_benchmarks"])
        self.assertEqual(hist["n_historical_vintages"], 10)
        self.assertEqual(hist["n_total_moment_comparisons"], 40)
        self.assertAlmostEqual(hist["pareto_median_mae_usd_m"], 15.9562, places=2)
        self.assertAlmostEqual(hist["lognormal_median_mae_usd_m"], 4.1987, places=2)
        self.assertEqual(hist["lognormal_better_median_count"], 8)
        self.assertEqual(hist["pareto_better_median_count"], 2)
        self.assertAlmostEqual(hist["pareto_capital_share_mae_pp"], 17.3900, places=2)
        self.assertAlmostEqual(hist["lognormal_capital_share_mae_pp"], 7.5477, places=2)
        self.assertEqual(hist["lognormal_better_capital_share_count"], 27)
        self.assertEqual(hist["pareto_better_capital_share_count"], 3)
        self.assertEqual(hist["lognormal_better_total_count"], 35)
        v2021 = next(v for v in hist["vintages"] if v["year"] == 2021)
        self.assertAlmostEqual(v2021["observed_median_usd_m"], 30.00, places=2)
        self.assertAlmostEqual(v2021["pareto_pred_median_usd_m"], 47.42, places=2)
        self.assertAlmostEqual(v2021["lognormal_pred_median_usd_m"], 25.78, places=2)
        self.assertAlmostEqual(v2021["brackets"]["ge_250m"]["observed_pct"], 70.8152, places=2)
        self.assertAlmostEqual(v2021["brackets"]["ge_250m"]["pareto_pred_pct"], 44.30, places=1)
        self.assertAlmostEqual(v2021["brackets"]["ge_250m"]["lognormal_pred_pct"], 62.52, places=1)

        # 5. Simulator manifest-driven lognormal parameters & IEEE-754 parity (< 1e-9 $m vs Python)
        node_bin = shutil.which("node")
        if node_bin is not None:
            sim_tpl = os.path.join(BASE_DIR, "kingmaking", "simulator_template.html")
            base_m = copy.deepcopy(core.load_results_manifest())
            base_m.update(mode="replicate", active_config=KingmakingConfig().to_dict())
            base_m["formalized_extensions"]["independent_empirical_diagnostics"] = diag_b
            rendered = s4.build_simulator_html(base_m, sim_tpl)
            with tempfile.TemporaryDirectory() as tmp_d:
                hp = os.path.join(tmp_d, "round11_sim.html")
                with open(hp, "w", encoding="utf-8") as hf:
                    hf.write(rendered)
                js_r11 = rf"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync({json.dumps(hp)}, "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const elements = new Map();
function makeEl(id, initProps = {{}}) {{
  const el = Object.assign({{
    id, value: "1.25", min: "", max: "", step: "", innerHTML: "", textContent: "",
    style: {{ setProperty(){{}} }}, dataset: {{}},
    setAttribute(k, v){{ this[k] = String(v); }}, getAttribute(k){{ return this[k] || ""; }},
    appendChild(){{}}, remove(){{}},
    classList: {{ toggle(){{}}, add(){{}}, remove(){{}}, contains(){{ return false; }} }},
    addEventListener(){{}}, querySelector(){{ return makeEl("child"); }}, querySelectorAll(){{ return []; }},
    getBoundingClientRect(){{ return {{ width: 640, height: 320, left: 0, top: 0 }}; }}
  }}, initProps);
  elements.set(id, el);
  return el;
}}
makeEl("sl-F", {{ min: "1.39794", max: "3.69897", step: "any", value: "3.0" }});
makeEl("sl-alpha", {{ min: "1.05", max: "2.10", step: "0.01", value: "1.25" }});
makeEl("sl-rho0", {{ min: "0.05", max: "0.60", step: "0.01", value: "0.20" }});
makeEl("sl-phi", {{ min: "0.00", max: "0.45", step: "0.01", value: "0.30" }});
makeEl("sl-r", {{ min: "0.00", max: "0.88", step: "0.02", value: "0.00" }});
makeEl("sl-piy", {{ min: "0.05", max: "1.00", step: "0.05", value: "0.25" }});
makeEl("sl-delta", {{ min: "0.05", max: "1.50", step: "0.05", value: "0.50" }});
makeEl("sl-nref", {{ min: "40", max: "220", step: "10", value: "100" }});
const ctx = {{
  console, HTMLElement: function(){{}}, Math, Number, String, Boolean, Array, Object, JSON,
  RegExp, Error, Set, Map, Float64Array, parseFloat, parseInt, isNaN, isFinite,
  window: {{ addEventListener(){{}}, innerWidth: 1440 }},
  document: {{
    createElement: (t) => makeEl(t), createElementNS: (_, t) => makeEl(t),
    getElementById: (id) => elements.get(id) || makeEl(id),
    querySelector: (s) => makeEl(s), querySelectorAll(){{ return []; }}, addEventListener(){{}}
  }}
}};
vm.createContext(ctx);
vm.runInContext(script, ctx);
const lnP = ctx.getLognormal2025Params();
const fStars = [1.0, 0.5, 0.25].map((k) => ctx.lognormalThresholdFStar(k, 0.20, 100.0));
const pop1 = ctx.lognormalImpliedPopulation(1.0, 100.0);
const fStarsPop = [1.0, 0.5, 0.25].map((k) => ctx.lognormalFixedPopThresholdFStar(k, 0.20, pop1));
const noCrossRef = ctx.lognormalThresholdFStar(1.0, 0.05, 1.0);
const noCrossPop = ctx.lognormalFixedPopThresholdFStar(1.0, 0.20, 4.0);
ctx.setCostFromChart(5000.0, "High F test");
const elastAt5Bn = elements.get("kpi-elast-sub").textContent;
const divHtml = elements.get("tbody-table-div").innerHTML;
process.stdout.write(JSON.stringify({{ lnP, fStars, fStarsPop, noCrossRef, noCrossPop, elastAt5Bn, divHtml }}));
"""
                pr11 = subprocess.run([node_bin, "-e", js_r11], cwd=BASE_DIR, capture_output=True, text=True)
                self.assertEqual(pr11.returncode, 0, f"Node Round-11 probe failed: {pr11.stderr}")
                r11 = json.loads(pr11.stdout)
                self.assertAlmostEqual(r11["lnP"]["mu"], mu_b, places=14)
                self.assertAlmostEqual(r11["lnP"]["sigma"], sig_b, places=14)
                for js_v, k_tag in zip(r11["fStars"], ("kappa_1.00", "kappa_0.50", "kappa_0.25")):
                    self.assertAlmostEqual(js_v, ln_b[k_tag]["F_star_solo_millions"], places=9)
                for js_v, k_tag in zip(r11["fStarsPop"], ("kappa_1.00", "kappa_0.50", "kappa_0.25")):
                    self.assertAlmostEqual(js_v, fp_445[k_tag]["F_star_solo_millions"], places=9)
                self.assertIsNone(r11["noCrossRef"])
                self.assertIsNone(r11["noCrossPop"])
                self.assertIn("|ε(F)| = 0.00 (floored;", r11["elastAt5Bn"])
                self.assertIn("35/40 Historical Moments Favor Lognormal", r11["divHtml"])
                self.assertIn("51.8%", r11["divHtml"])

    def test_round12_adaptive_shapley_reversed_rankings_and_historical_csv_guards(self):
        """Covers 6fea057 re-audit: adaptive Shapley (alpha=1.10, rho=0.40 & multi-seed), conditional LN-vs-Pareto rankings, historical CSV guards, 526-fund denom, and NegBin."""
        import copy

        # 1. Adaptive permutation Shapley convergence under high correlation (rho=0.40) across multiple seeds
        R_13_hi = networks.build_strategic_cloud_hub_spoke_R(
            n_total=13,
            n_hyperscalers=2,
            n_core_vcs=5,
            rho0=0.40,
            phi=0.30,
            phi_cloud=0.38,
            phi_core=0.30,
            phi_partnership=0.14,
        )
        exact_13 = networks.exact_shapley_neff(R_13_hi)
        schedule = (5000, 10000, 20000, 40000, 80000)
        for base_seed in (2026, 7, 101):
            converged_err = 1.0
            used_p = schedule[0]
            for used_p in schedule:
                est_13, d13 = networks.permutation_shapley_neff(
                    R_13_hi, n_perms=used_p, seed=base_seed + 13, return_diagnostics=True
                )
                converged_err = float(np.max(np.abs(est_13 - exact_13) / exact_13))
                if converged_err < 0.05:
                    break
            self.assertLess(converged_err, 0.05)
            self.assertGreaterEqual(d13["actual_n_perms"], 5000)

        # 2. Conditional Pareto vs. Lognormal directional interpretation across all ranking regimes
        # (a) Baseline (alpha=1.25, rho=0.20): Lognormal higher on both n_eff($1bn) and F*
        cmp_base = s4.format_pareto_vs_lognormal_comparison_tex(
            neff_ln_1bn=3.2415, neff_par_1bn=2.9204, fstar_ln_k1_m=1288.43, fstar_par_m=1098.56
        )
        self.assertEqual(cmp_base["neff_direction"], "higher")
        self.assertEqual(cmp_base["fstar_direction"], "higher")
        self.assertIn("higher effective judgments at \\$1bn", cmp_base["latex_clause"])
        self.assertIn("a higher critical threshold", cmp_base["latex_clause"])

        # (b) Heavy-tail high-correlation stress (alpha=1.10, rho=0.40): Lognormal LOWER on both (2.08 vs 2.10, $1,968m vs $2,860m)
        diag_110_040 = empirical.run_independent_empirical_diagnostics(
            alpha_baseline=1.10, rho=0.40, n_ref=100.0, n_pred_sims=40, seed=2026
        )
        ln_110 = diag_110_040["lognormal_eligibility_robustness"]["kappa_1.00"]
        neff_par_110 = float(core.effective_judgments(core.kingmakers_n(1000.0, alpha=1.10, n_ref=100.0), 0.40))
        fstar_par_110 = float(core.threshold_F_star(1.10, 0.40, n_ref=100.0))
        cmp_rev = s4.format_pareto_vs_lognormal_comparison_tex(
            neff_ln_1bn=ln_110["by_round_size"]["$1bn"]["n_eff_floored_ge1"],
            neff_par_1bn=neff_par_110,
            fstar_ln_k1_m=ln_110["F_star_solo_millions"],
            fstar_par_m=fstar_par_110,
        )
        self.assertEqual(cmp_rev["neff_direction"], "lower")
        self.assertEqual(cmp_rev["fstar_direction"], "lower")
        self.assertIn("lower effective judgments at \\$1bn", cmp_rev["latex_clause"])
        self.assertIn("a lower critical threshold", cmp_rev["latex_clause"])

        # Verify full build_macros_tex under (alpha=1.10, rho=0.40) emits lower-on-both prose
        rev_manifest = copy.deepcopy(core.load_results_manifest())
        rev_manifest["mode"] = "scenario"
        rev_manifest["active_config"] = KingmakingConfig(mode="scenario", alpha=1.10, rho=0.40).to_dict()
        rev_manifest["prop3_and_cor1"]["F_star_active_millions"] = fstar_par_110
        rev_manifest["formalized_extensions"]["independent_empirical_diagnostics"] = diag_110_040
        rev_macros = s4.build_macros_tex(rev_manifest)
        self.assertIn("lower effective judgments at \\$1bn", rev_macros)
        self.assertIn("a lower critical threshold", rev_macros)
        self.assertNotIn("higher effective judgments at \\$1bn", rev_macros)

        # (c) Mixed ranking (higher n_eff at $1bn, lower F*) & (d) Nonexistent threshold (None)
        cmp_mix = s4.format_pareto_vs_lognormal_comparison_tex(3.10, 2.95, 1050.0, 1200.0)
        self.assertEqual((cmp_mix["neff_direction"], cmp_mix["fstar_direction"]), ("higher", "lower"))
        self.assertIn("higher effective judgments", cmp_mix["latex_clause"])
        self.assertIn("a lower critical threshold", cmp_mix["latex_clause"])
        cmp_none = s4.format_pareto_vs_lognormal_comparison_tex(1.00, 1.00, None, 250.0)
        self.assertEqual((cmp_none["neff_direction"], cmp_none["fstar_direction"]), ("equal", "not comparable"))
        self.assertIn("no positive threshold crossing", cmp_none["latex_clause"])

        # 3. Historical NVCA CSV economic & accounting consistency guards (all 4 corruption types rejected)
        raw_hist = pd.read_csv(empirical.NVCA_HISTORICAL_BRACKETS_CSV_PATH)
        with tempfile.TemporaryDirectory() as tmp_d:
            # (a) Duplicate 2016 replacing 2015
            bad_dup = raw_hist.copy()
            bad_dup.loc[bad_dup["year"] == 2015, "year"] = 2016
            p_dup = os.path.join(tmp_d, "dup_yr.csv")
            bad_dup.to_csv(p_dup, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_validate_historical_nvca_brackets(p_dup)

            # (b) 99,999 disclosed funds among 593 total funds
            bad_disc = raw_hist.copy()
            bad_disc.loc[bad_disc["year"] == 2015, "disclosed_size_fund_count"] = 99999
            p_disc = os.path.join(tmp_d, "bad_disc.csv")
            bad_disc.to_csv(p_disc, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_validate_historical_nvca_brackets(p_disc)

            # (c) Negative fundraising (-$5bn)
            bad_neg = raw_hist.copy()
            bad_neg.loc[bad_neg["year"] == 2018, "cap_lt_50m_usd_bn"] = -5.0
            p_neg = os.path.join(tmp_d, "bad_neg.csv")
            bad_neg.to_csv(p_neg, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_validate_historical_nvca_brackets(p_neg)

            # (d) $999bn fundraising bracket against $45.52bn total
            bad_br = raw_hist.copy()
            bad_br.loc[bad_br["year"] == 2015, "cap_ge_1bn_usd_bn"] = 999.0
            p_br = os.path.join(tmp_d, "bad_br.csv")
            bad_br.to_csv(p_br, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_validate_historical_nvca_brackets(p_br)

        # 4. Disclosed-fund denominator (N_2025 = 526) robustness & overdispersed Negative-Binomial availability
        diag_base = empirical.run_independent_empirical_diagnostics(n_pred_sims=40, seed=2026)
        disc_s = diag_base["distribution_comparison_2025"]["disclosed_fund_denominator_sensitivity"]
        self.assertEqual(disc_s["disclosed_2025_funds"], 526)
        self.assertAlmostEqual(disc_s["alpha_lorenz_disclosed"], 1.38993, places=4)
        self.assertAlmostEqual(disc_s["sigma_lognormal_disclosed"], 1.63193, places=4)
        h_disc = disc_s["historical_2015_2024_disclosed_basis"]
        self.assertEqual(h_disc["lognormal_better_median_count"], 10)
        self.assertEqual(h_disc["lognormal_better_capital_share_count"], 26)
        self.assertEqual(h_disc["lognormal_better_total_count"], 36)
        self.assertAlmostEqual(h_disc["pareto_median_mae_usd_m"], 31.08, places=1)
        self.assertAlmostEqual(h_disc["lognormal_median_mae_usd_m"], 7.67, places=1)
        self.assertAlmostEqual(h_disc["pareto_capital_share_mae_pp"], 14.82, places=1)
        self.assertAlmostEqual(h_disc["lognormal_capital_share_mae_pp"], 5.06, places=1)
        self.assertLess(disc_s["max_abs_threshold_rel_diff_pct"], 1.30)

        nb_2b = diag_base["negative_binomial_overdispersed_availability"]["$2bn"]
        pois_2b = diag_base["poisson_stochastic_availability"]["$2bn"]
        self.assertGreater(nb_2b["prob_zero_allocators_pct"], pois_2b["prob_zero_allocators_pct"] + 5.0)
        self.assertLess(nb_2b["negbin_expected_neff"], pois_2b["poisson_expected_neff"])
        # As dispersion_r -> infinity, NegBin converges smoothly to Poisson
        nb_inf = core.negative_binomial_stochastic_neff(2.364354, 0.20, dispersion_r=1e7)
        self.assertAlmostEqual(nb_inf["negbin_expected_neff"], pois_2b["poisson_expected_neff"], places=5)

    def test_round13_negbin_pgf_stability_nvca_cross_file_reconciliation_and_n24_shapley_cis(self):
        """Covers 327516f re-audit: extreme NegBin/Poisson PGF stability, small-mean Jensen gap, NVCA cross-file & bracket diffs, r_disp grid, and N=24 Shapley CIs."""
        from scipy import integrate as sp_integrate

        # 1. Negative-Binomial PGF stability across all extreme auditor benchmark points + independent PGF verification
        def _independent_nb_pgf(lam: float, rho: float, r: float) -> float:
            if rho == 0.0:
                return lam
            if rho == 1.0:
                return -math.expm1(-r * math.log1p(lam / r))
            val, _ = sp_integrate.quad(
                lambda x: lam * ((1.0 + (lam / r) * (1.0 - (x ** rho))) ** (-(r + 1.0))),
                0.0,
                1.0,
                epsabs=1e-12,
                epsrel=1e-11,
                limit=300,
            )
            return float(val)

        auditor_nb_cases = [
            (2.36435, 0.20, 2.0, 1.516733237),
            (100.0, 0.20, 2.0, 4.661696113),
            (100.0, 0.00, 0.01, 100.0),
            (100.0, 0.20, 0.01, 0.3437772294),
            (1000.0, 0.20, 100000.0, _independent_nb_pgf(1000.0, 0.20, 100000.0)),
            (100000.0, 0.00, 2.0, 100000.0),
            (100000.0, 0.20, 2.0, 4.999600224),
        ]
        for lam_v, rho_v, r_v, exp_ref in auditor_nb_cases:
            res_nb = core.negative_binomial_stochastic_neff(lam_v, rho_v, dispersion_r=r_v)
            self.assertAlmostEqual(
                res_nb["negbin_expected_neff"],
                exp_ref,
                delta=max(1e-6, abs(exp_ref) * 1e-8),
                msg=f"Mismatch at (lam={lam_v}, rho={rho_v}, r={r_v})",
            )
        nb_rho1 = core.negative_binomial_stochastic_neff(100.0, 1.0, dispersion_r=0.01)
        self.assertAlmostEqual(nb_rho1["negbin_expected_neff"], 1.0 - nb_rho1["prob_zero_allocators"], places=14)
        pois_huge_0 = core.poisson_stochastic_neff(100000.0, 0.0)
        self.assertAlmostEqual(pois_huge_0["poisson_expected_neff"], 100000.0, places=9)
        pois_huge_02 = core.poisson_stochastic_neff(100000.0, 0.20)
        self.assertAlmostEqual(pois_huge_02["poisson_expected_neff"], 100000.0 / (1.0 + 99999.0 * 0.20), places=5)

        # 2. Small-mean Jensen percentage converges smoothly to 0% (eliminating artificial 99% floor artifact)
        for tiny_lam in (1e-12, 1e-17, 1e-50, 1e-200):
            nb_tiny = core.negative_binomial_stochastic_neff(tiny_lam, 0.20, dispersion_r=2.0)
            ps_tiny = core.poisson_stochastic_neff(tiny_lam, 0.20)
            self.assertLess(nb_tiny["jensen_reduction_pct"], 1e-9)
            self.assertGreaterEqual(nb_tiny["jensen_reduction_pct"], 0.0)
            self.assertLess(ps_tiny["jensen_reduction_pct"], 1e-9)
            self.assertGreaterEqual(ps_tiny["jensen_reduction_pct"], 0.0)
            nb_tiny_r0 = core.negative_binomial_stochastic_neff(tiny_lam, 0.0, dispersion_r=0.01)
            self.assertEqual(nb_tiny_r0["jensen_reduction_pct"], 0.0)

        # 3. Historical NVCA versioned bracket-reconciliation & cross-file count guards reject both auditor probes
        raw_hist = pd.read_csv(empirical.NVCA_HISTORICAL_BRACKETS_CSV_PATH)
        with tempfile.TemporaryDirectory() as td:
            # Probe A: 2022 >$1bn increased from $117.5bn to $121.5bn (+$4.0bn discrepancy) -> MUST REJECT
            p_br22 = os.path.join(td, "probe_2022_bracket.csv")
            bad_br22 = raw_hist.copy()
            bad_br22.loc[bad_br22["year"] == 2022, "cap_ge_1bn_usd_bn"] = 121.5
            bad_br22.to_csv(p_br22, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_validate_historical_nvca_brackets(p_br22)

            # Probe B: 2022 total_funds increased from 1,782 to 5,000 -> MUST REJECT via cross-file check
            p_cnt22 = os.path.join(td, "probe_2022_count.csv")
            bad_cnt22 = raw_hist.copy()
            bad_cnt22.loc[bad_cnt22["year"] == 2022, "total_funds"] = 5000
            bad_cnt22.to_csv(p_cnt22, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_validate_historical_nvca_brackets(p_cnt22)

            # Probe C: 2022 total_funds altered in nvca_synthetic_benchmarks.csv -> MUST REJECT in trajectory loader
            p_syn22 = os.path.join(td, "probe_syn_2022.csv")
            bad_syn = pd.read_csv(empirical.NVCA_BENCHMARKS_CSV_PATH)
            bad_syn.loc[bad_syn["period"].astype(str) == "2022", "total_funds"] = 5000
            bad_syn.to_csv(p_syn22, index=False)
            with self.assertRaises(ValidationError):
                empirical.estimate_historical_nvca_trajectory(
                    n_boot=20, seed=2026, benchmarks_csv_path=p_syn22
                )

        # 4. 4-denominator historical matrix, 7 published NVCA discrepancies, and dispersion sensitivity table
        diag = empirical.run_independent_empirical_diagnostics(alpha_baseline=1.25, rho=0.20, n_pred_sims=2000, seed=2026)
        rec_aud = diag["distribution_comparison_2025"]["nvca_source_reconciliation_audit"]
        self.assertEqual(rec_aud["n_years_exceeding_rounding_bound"], 7)
        self.assertEqual(rec_aud["years_exceeding_rounding_bound"], [2018, 2019, 2020, 2021, 2023, 2024, 2025])
        fmat = rec_aud["four_denominator_historical_2015_2024_matrix"]
        self.assertEqual(fmat["all_funds_annual_capital"]["lognormal_total_wins"], 35)
        self.assertEqual(fmat["all_funds_bracket_capital"]["lognormal_total_wins"], 35)
        self.assertEqual(fmat["disclosed_funds_annual_capital"]["lognormal_total_wins"], 36)
        self.assertEqual(fmat["disclosed_funds_bracket_capital"]["lognormal_total_wins"], 36)
        self.assertAlmostEqual(fmat["all_funds_bracket_capital"]["pareto_cap_mae_pp"], 17.57, places=2)
        self.assertAlmostEqual(fmat["all_funds_bracket_capital"]["lognormal_cap_mae_pp"], 7.73, places=2)
        self.assertAlmostEqual(fmat["disclosed_funds_bracket_capital"]["pareto_cap_mae_pp"], 15.00, places=2)
        self.assertAlmostEqual(fmat["disclosed_funds_bracket_capital"]["lognormal_cap_mae_pp"], 5.19, places=2)

        disp_rows = diag["negative_binomial_overdispersed_availability"]["dispersion_sensitivity_at_2bn"]["rows"]
        self.assertEqual(len(disp_rows), 6)
        expected_p0 = [41.78, 29.72, 21.00, 14.43, 10.70, 9.40]
        expected_neff = [1.222, 1.397, 1.517, 1.605, 1.656, 1.674]
        for row_d, p0_ref, ne_ref in zip(disp_rows, expected_p0, expected_neff):
            self.assertAlmostEqual(row_d["pareto_prob_zero_pct"], p0_ref, places=2)
            self.assertAlmostEqual(row_d["pareto_expected_neff"], ne_ref, places=3)

        # 5. 24-investor multi-seed Shapley confidence intervals & Table DV / Conclusion synthesis rendering
        R_24 = networks.build_strategic_cloud_hub_spoke_R(n_total=100)[:24, :24]
        unc_24 = networks.multi_seed_permutation_shapley_neff(R_24, n_seeds=12, n_perms_per_seed=2000, base_seed=2050)
        self.assertEqual(unc_24["n_nodes"], 24)
        self.assertEqual(unc_24["total_permutations"], 24000)
        self.assertAlmostEqual(unc_24["pooled_sum_check"], unc_24["neff_exact"], places=11)
        self.assertLess(unc_24["max_rel_ci95_half_width_pct"], 5.0)
        main_tex = s4.build_main_report_tex()
        self.assertIn(r"\topicpar{\emph{Empirical scope and distributional robustness.}}", main_tex)
        self.assertIn(r"\input{table_D5_dispersion_sensitivity.tex}", main_tex)
        import copy
        base_m = core.load_results_manifest(core.RESULTS_JSON_PATH)
        d5_tex = s4.build_table_D5_dispersion_sensitivity_tex(base_m)
        self.assertIn(r"\label{tab:disp_sens}", d5_tex)
        self.assertIn(r"Poisson limit ($r_{\mathrm{disp}} \to \infty$)", d5_tex)

        node_bin = shutil.which("node")
        if node_bin:
            tpl_path = os.path.join(BASE_DIR, "kingmaking", "simulator_template.html")
            base_fixture = copy.deepcopy(base_m)
            base_fixture.update(mode="replicate", active_config=KingmakingConfig().to_dict())
            sim_html_base = s4.build_simulator_html(base_fixture, tpl_path)
            sim_html_act = s4.build_simulator_html(base_m, tpl_path)
            act_cfg = base_m["active_config"]
            act_lam_2b = float(
                core.kingmakers_n(
                    2000.0,
                    alpha=float(act_cfg["alpha"]),
                    n_ref=float(act_cfg["n_ref"]),
                    F_ref=float(act_cfg.get("F_ref", 100.0)),
                )
            )
            act_p0_05 = core.negative_binomial_stochastic_neff(act_lam_2b, float(act_cfg["rho"]), 0.5)["prob_zero_allocators_pct"]
            act_p0_20 = core.negative_binomial_stochastic_neff(act_lam_2b, float(act_cfg["rho"]), 2.0)["prob_zero_allocators_pct"]
            with tempfile.TemporaryDirectory() as td_js:
                hp_base = os.path.join(td_js, "sim_r13_base.html")
                hp_act = os.path.join(td_js, "sim_r13_act.html")
                with open(hp_base, "w", encoding="utf-8") as hf:
                    hf.write(sim_html_base)
                with open(hp_act, "w", encoding="utf-8") as hf:
                    hf.write(sim_html_act)
                js_r13 = f"""
const fs = require("fs");
const vm = require("vm");
function runSim(path) {{
  const html = fs.readFileSync(path, "utf8");
  const script = html.match(/<script>([\\s\\S]*?)<\\/script>/)[1];
  const elements = new Map();
  function makeEl(id, initProps = {{}}) {{
    const el = Object.assign({{
      id, value: "1.25", min: "", max: "", step: "", innerHTML: "", textContent: "",
      style: {{ setProperty(){{}} }}, dataset: {{}},
      setAttribute(k, v){{ this[k] = String(v); }}, getAttribute(k){{ return this[k] || ""; }},
      appendChild(){{}}, remove(){{}},
      classList: {{ toggle(){{}}, add(){{}}, remove(){{}}, contains(){{ return false; }} }},
      addEventListener(){{}}, querySelector(){{ return makeEl("child"); }}, querySelectorAll(){{ return []; }},
      getBoundingClientRect(){{ return {{ width: 640, height: 320, left: 0, top: 0 }}; }}
    }}, initProps);
    elements.set(id, el);
    return el;
  }}
  for (const [id, defVal] of [["sl-F","3.0"],["sl-alpha","1.25"],["sl-rho0","0.20"],["sl-phi","0.30"],["sl-r","0.00"],["sl-piy","0.25"],["sl-delta","0.50"],["sl-nref","100"]]) {{
    const m = html.match(new RegExp('<input id="' + id + '"[^>]*value="([^"]+)"'));
    makeEl(id, {{ min: "0.01", max: "250", step: "any", value: m ? m[1] : defVal }});
  }}
  const ctx = {{
    console, HTMLElement: function(){{}}, Math, Number, String, Boolean, Array, Object, JSON,
    RegExp, Error, Set, Map, Float64Array, parseFloat, parseInt, isNaN, isFinite,
    window: {{ addEventListener(){{}}, innerWidth: 1440 }},
    document: {{
      createElement: (t) => makeEl(t), createElementNS: (_, t) => makeEl(t),
      getElementById: (id) => elements.get(id) || makeEl(id),
      querySelector: (s) => makeEl(s), querySelectorAll(){{ return []; }}, addEventListener(){{}}
    }}
  }};
  vm.createContext(ctx);
  vm.runInContext(script, ctx);
  return {{
    nb2: ctx.stochasticNeffPGF(2.36435, 0.20, 2.0),
    nbExtreme: ctx.stochasticNeffPGF(100.0, 0.20, 0.01),
    poisLim: ctx.stochasticNeffPGF(2.36435, 0.20, null),
    dvHtml: elements.get("tbody-table-dv").innerHTML
  }};
}}
process.stdout.write(JSON.stringify({{ base: runSim({json.dumps(hp_base)}), act: runSim({json.dumps(hp_act)}) }}));
"""
                pr13 = subprocess.run([node_bin, "-e", js_r13], cwd=BASE_DIR, capture_output=True, text=True)
                self.assertEqual(pr13.returncode, 0, f"Node Round-13 probe failed: {pr13.stderr}")
                r13 = json.loads(pr13.stdout)
                self.assertAlmostEqual(r13["base"]["nb2"]["expNeff"], 1.516733237, places=6)
                self.assertAlmostEqual(r13["base"]["nbExtreme"]["expNeff"], 0.343777229, places=5)
                self.assertAlmostEqual(
                    r13["base"]["poisLim"]["expNeff"],
                    core.poisson_stochastic_neff(2.36435, 0.20)["poisson_expected_neff"],
                    places=6,
                )
                self.assertIn("41.78%", r13["base"]["dvHtml"])
                self.assertIn("21.00%", r13["base"]["dvHtml"])
                self.assertIn(f"{act_p0_05:.2f}%", r13["act"]["dvHtml"])
                self.assertIn(f"{act_p0_20:.2f}%", r13["act"]["dvHtml"])

    def test_round14_nvca_cell_guards_discrete_envelope_exact24_shapley_and_economic_identification(self):
        """Covers 0fda9bc Round-14 audit: NVCA cell/top10/float guards, tight discrete envelope B_d, exact 24-node Shapley, 1e12 Poisson, 4 availability models, constant-alpha jump, manager vs vehicle, and source SHA-256."""
        import copy
        import main as main_mod

        # 1. All three Round-14 NVCA corruption probes MUST raise ValidationError (including standalone loader)
        raw_hist = pd.read_csv(empirical.NVCA_HISTORICAL_BRACKETS_CSV_PATH)
        raw_obs = pd.read_csv(empirical.NVCA_OBSERVED_CSV_PATH)
        with tempfile.TemporaryDirectory() as td:
            # Mutation A: Change 2025 median from $26m to $112m -> MUST REJECT
            p_med = os.path.join(td, "mut_median_2025.csv")
            bad_med = raw_hist.copy()
            bad_med.loc[bad_med["year"] == 2025, "reported_median_fund_size_usd_m"] = 112.0
            bad_med.to_csv(p_med, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_validate_historical_nvca_brackets(p_med)
            with self.assertRaises(ValidationError):
                empirical.run_independent_empirical_diagnostics(brackets_csv_path=p_med, n_pred_sims=200)

            # Mutation B: Transfer $5bn between adjacent 2025 brackets ($23.1bn -> $18.1bn, $11.9bn -> $16.9bn)
            # Rejected BOTH by structural top-10 >=$1bn coverage ($18.1bn < $22.06368bn) AND versioned cell check!
            p_xfer = os.path.join(td, "mut_transfer_5bn.csv")
            bad_xfer = raw_hist.copy()
            bad_xfer.loc[bad_xfer["year"] == 2025, "cap_ge_1bn_usd_bn"] = 18.1
            bad_xfer.loc[bad_xfer["year"] == 2025, "cap_500m_1bn_usd_bn"] = 16.9
            bad_xfer.to_csv(p_xfer, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_validate_historical_nvca_brackets(
                    p_xfer, enforce_versioned_source_reference=False
                )
            with self.assertRaises(ValidationError):
                empirical.load_and_validate_historical_nvca_brackets(p_xfer)

            # Mutation C: Change observed fund count from 585 to 585.9 -> MUST REJECT in standalone diagnostics & loader
            p_flt = os.path.join(td, "mut_float_585p9.csv")
            bad_flt = raw_obs.copy()
            bad_flt["total_funds"] = bad_flt["total_funds"].astype(float)
            bad_flt.loc[bad_flt["period"].astype(str) == "2025", "total_funds"] = 585.9
            bad_flt.to_csv(p_flt, index=False)
            with self.assertRaises(ValidationError):
                empirical.run_independent_empirical_diagnostics(observed_csv_path=p_flt, n_pred_sims=200)
            with self.assertRaises(ValidationError):
                empirical.validate_nvca_moments_dataframe(pd.read_csv(p_flt))

        # 2. Tight discrete upper concave envelope B_d(lambda) vs. continuum plug-in bound & extreme 10^12 Poisson
        lam_2b = float(core.kingmakers_n(2000.0, alpha=1.25, n_ref=100.0, F_ref=100.0))
        bd_2b = core.discrete_concave_envelope_neff(lam_2b, 0.20)
        nb_2b = core.negative_binomial_stochastic_neff(lam_2b, 0.20, dispersion_r=2.0)
        self.assertAlmostEqual(bd_2b, 1.840169, places=6)
        self.assertAlmostEqual(nb_2b["plugin_neff"], 1.857497, places=6)
        self.assertAlmostEqual(nb_2b["discrete_jensen_reduction_pct"], 17.58, places=2)
        self.assertAlmostEqual(nb_2b["jensen_reduction_pct"], 17.58, places=2)
        self.assertAlmostEqual(nb_2b["plugin_upper_bound_reduction_pct"], 18.35, places=2)

        pois_1e12 = core.poisson_stochastic_neff(1e12, 0.50)
        self.assertAlmostEqual(pois_1e12["poisson_expected_neff"], 1.999999999998, places=12)

        # 3. Exact 25,344-composition 24-node symmetry Shapley benchmark
        R_12_chk = networks.build_strategic_cloud_hub_spoke_R(n_total=12, n_hyperscalers=2, n_core_vcs=4)
        ex12_bit = networks.exact_shapley_neff(R_12_chk)
        ex12_sym, d12_sym = networks.exact_symmetric_shapley_neff(R_12_chk, return_diagnostics=True)
        self.assertLess(float(np.max(np.abs(ex12_bit - ex12_sym))), 1e-13)
        self.assertEqual(d12_sym["n_distinct_compositions"], 320)

        R_24_base = networks.build_strategic_cloud_hub_spoke_R(n_total=100)[:24, :24]
        ex24_base, d24_sym = networks.exact_symmetric_shapley_neff(R_24_base, return_diagnostics=True)
        self.assertEqual(d24_sym["n_distinct_compositions"], 25344)
        self.assertAlmostEqual(float(np.sum(ex24_base)), 3.723889656, places=8)
        unc24_base = networks.multi_seed_permutation_shapley_neff(
            R_24_base, n_seeds=12, n_perms_per_seed=2000, base_seed=2050
        )
        max_rel_24 = float(np.max(np.abs(np.asarray(unc24_base["mean_shapley"]) - ex24_base) / ex24_base) * 100.0)
        self.assertAlmostEqual(max_rel_24, 3.04, places=2)

        # 4. Four moment-matched availability models, constant-alpha paired jump test, and vehicle-vs-manager thresholds
        mm_2b = core.compare_moment_matched_availability_models(lam_2b, 0.20, dispersion_r=2.0)
        self.assertAlmostEqual(mm_2b["variance_n"], 5.159439, places=5)
        expected_mm = [
            ("lognormal_mixed_poisson", 18.63, 1.5334),
            ("negative_binomial", 21.00, 1.5167),
            ("two_positive_states", 25.90, 1.4834),
            ("shutdown_or_active_zip", 35.25, 1.4517),
        ]
        for mod_row, (ek, ep0, ene) in zip(mm_2b["models"], expected_mm):
            self.assertEqual(mod_row["model_key"], ek)
            self.assertAlmostEqual(mod_row["prob_zero_allocators_pct"], ep0, places=2)
            self.assertAlmostEqual(mod_row["expected_neff"], ene, delta=2e-4)

        diag14 = empirical.run_independent_empirical_diagnostics(alpha_baseline=1.25, rho=0.20, n_pred_sims=2000, seed=2026)
        vm_5 = diag14["nvca_2025_top10_reconstruction"]["vehicles_vs_distinct_managers_thresholds"]
        k05_row = next(x for x in vm_5["by_kappa"] if abs(x["kappa"] - 0.50) < 1e-9)
        self.assertAlmostEqual(k05_row["five_vehicle_threshold_usd_m"], 1090.0, places=6)
        self.assertAlmostEqual(k05_row["five_distinct_manager_threshold_usd_m"], 888.825, places=6)
        self.assertTrue(k05_row["one_bn_switches_sides_vehicles_vs_managers"])

        cj = diag14["constant_alpha_concentration_jump_test"]
        self.assertEqual(cj["n_paired_simulations"], 30000)
        probs_ca = [x["prob_jump_ge_observed_pct"] for x in cj["by_constant_alpha"]]
        self.assertTrue(all(probs_ca[i] > probs_ca[i + 1] for i in range(len(probs_ca) - 1)))
        self.assertGreater(probs_ca[0], 18.0)
        self.assertGreater(probs_ca[-1], 5.0)

        # 5. Archival source-code SHA-256 provenance & JS extreme-Poisson / Panel B parity
        prov = main_mod.get_environment_provenance()
        self.assertEqual(len(prov["source_tree_sha256"]), 64)
        self.assertEqual(len(prov["simulator_template_code_sha256"]), 64)
        self.assertIn("nvca_historical_brackets_2015_2025.csv", prov["dataset_sha256"])
        self.assertIn("kingmaking/core.py", prov["source_file_sha256"])

        raw_manifest = core.load_results_manifest(core.RESULTS_JSON_PATH)
        rec_prov = raw_manifest["provenance"]
        self.assertEqual(rec_prov["source_tree_sha256"], prov["source_tree_sha256"])
        self.assertEqual(rec_prov["simulator_template_code_sha256"], prov["simulator_template_code_sha256"])
        self.assertEqual(rec_prov["source_file_sha256"]["kingmaking/core.py"], prov["source_file_sha256"]["kingmaking/core.py"])

        base_m = copy.deepcopy(raw_manifest)
        base_m.update(mode="replicate", active_config=KingmakingConfig().to_dict())
        node_bin = shutil.which("node")
        if node_bin:
            tpl_path = os.path.join(BASE_DIR, "kingmaking", "simulator_template.html")
            sim_html = s4.build_simulator_html(base_m, tpl_path)
            with tempfile.TemporaryDirectory() as td_js:
                hp = os.path.join(td_js, "sim_r14.html")
                with open(hp, "w", encoding="utf-8") as hf:
                    hf.write(sim_html)
                js_r14 = f"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync({json.dumps(hp)}, "utf8");
const script = html.match(/<script>([\\s\\S]*?)<\\/script>/)[1];
const elements = new Map();
function makeEl(id, initProps = {{}}) {{
  const el = Object.assign({{
    id, value: "1.25", min: "", max: "", step: "", innerHTML: "", textContent: "",
    style: {{ setProperty(){{}} }}, dataset: {{}},
    setAttribute(k, v){{ this[k] = String(v); }}, getAttribute(k){{ return this[k] || ""; }},
    appendChild(){{}}, remove(){{}},
    classList: {{ toggle(){{}}, add(){{}}, remove(){{}}, contains(){{ return false; }} }},
    addEventListener(){{}}, querySelector(){{ return makeEl("child"); }}, querySelectorAll(){{ return []; }},
    getBoundingClientRect(){{ return {{ width: 640, height: 320, left: 0, top: 0 }}; }}
  }}, initProps);
  elements.set(id, el);
  return el;
}}
for (const [id, defVal] of [["sl-F","3.0"],["sl-alpha","1.25"],["sl-rho0","0.20"],["sl-phi","0.30"],["sl-r","0.00"],["sl-piy","0.25"],["sl-delta","0.50"],["sl-nref","100"]]) {{
  makeEl(id, {{ min: "0.01", max: "250", step: "any", value: defVal }});
}}
const ctx = {{
  console, HTMLElement: function(){{}}, Math, Number, String, Boolean, Array, Object, JSON,
  RegExp, Error, Set, Map, Float64Array, parseFloat, parseInt, isNaN, isFinite,
  window: {{ addEventListener(){{}}, innerWidth: 1440 }},
  document: {{
    createElement: (t) => makeEl(t), createElementNS: (_, t) => makeEl(t),
    getElementById: (id) => elements.get(id) || makeEl(id),
    querySelector: (s) => makeEl(s), querySelectorAll(){{ return []; }}, addEventListener(){{}}
  }}
}};
vm.createContext(ctx);
vm.runInContext(script, ctx);
const p12 = ctx.stochasticNeffPGF(1e12, 0.50, null);
const bd2 = ctx.discreteConcaveEnvelopeNeff({lam_2b}, 0.20);
const mm = ctx.momentMatchedAvailabilityModels({lam_2b}, 0.20, 2.0);
const dvHtml = elements.get("tbody-table-dv").innerHTML;
process.stdout.write(JSON.stringify({{ p12, bd2, mm, dvHtml }}));
"""
                pr14 = subprocess.run([node_bin, "-e", js_r14], cwd=BASE_DIR, capture_output=True, text=True)
                self.assertEqual(pr14.returncode, 0, f"Node Round-14 probe failed: {pr14.stderr}")
                r14 = json.loads(pr14.stdout)
                self.assertAlmostEqual(r14["p12"]["expNeff"], 1.999999999998, places=11)
                self.assertAlmostEqual(r14["bd2"], 1.840169, places=6)
                self.assertAlmostEqual(r14["mm"][0]["probZeroPct"], 18.63, places=2)
                self.assertAlmostEqual(r14["mm"][3]["probZeroPct"], 35.25, places=2)
                self.assertIn("17.58%", r14["dvHtml"])
                self.assertIn("35.25%", r14["dvHtml"])

    def test_round15_all_nine_path_to_100_improvements(self):
        """
        Verifies all 9 comprehensive improvements: zero duplicated constants in script1, observed-moments & SEC
        Form D cell guards, 4-family KL + non-parametric [10,11]/5 bounds, pooled H0 test + 11-yr observed NVCA
        trend, simultaneous 24/24 Sidak Shapley CIs, source_git_dirty + provenance verifier, 11-parameter
        empirical calibration substantiation (Table DVI), 16-pt JS PGF (<1e-13 at 1e12), and Table DVI UI.
        """
        import ast
        import copy
        import shutil
        import subprocess
        import main as main_mod
        import script4_generate_pdf as s4

        # 1. Zero duplicated empirical constants in script1_propositions_and_calibration.py (AST literal check)
        s1_path = os.path.join(BASE_DIR, "script1_propositions_and_calibration.py")
        with open(s1_path, "r", encoding="utf-8") as sf:
            s1_tree = ast.parse(sf.read(), filename=s1_path)
        forbidden_literals = {0.329, 0.731, 1621, 1621.0, 585, 585.0, 172, 172.0}
        found_dups = []
        for node in ast.walk(s1_tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                if node.value in forbidden_literals:
                    found_dups.append(node.value)
        self.assertEqual(found_dups, [], f"Duplicated empirical literals remained in script1: {found_dups}")

        # 2. Cell-level mutation guards on nvca_observed_moments.csv and frontier_ai_rounds.csv
        raw_obs = pd.read_csv(empirical.NVCA_OBSERVED_CSV_PATH)
        raw_deals = pd.read_csv(empirical.DEALS_CSV_PATH)
        with tempfile.TemporaryDirectory() as td:
            # Mutate 2025 top_k_capital_share 0.329 -> 0.410 -> MUST REJECT across all loaders
            p_obs_mut = os.path.join(td, "mut_obs_share.csv")
            bad_obs = raw_obs.copy()
            bad_obs.loc[bad_obs["period"].astype(str) == "2025", "top_k_capital_share"] = 0.410
            bad_obs.to_csv(p_obs_mut, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_validate_nvca_observed_moments(p_obs_mut)
            with self.assertRaises(ValidationError):
                empirical.run_independent_empirical_diagnostics(observed_csv_path=p_obs_mut, n_pred_sims=100)

            # Mutate SEC Form D sold amount on Essential AI ($36.50m -> $99.00m) -> MUST REJECT
            p_sec_mut = os.path.join(td, "mut_sec_amt.csv")
            bad_sec = raw_deals.copy()
            bad_sec.loc[bad_sec["deal_id"] == 3, "sec_form_d_sold_usd_millions"] = 99.00
            bad_sec.to_csv(p_sec_mut, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_audit_frontier_deals(p_sec_mut)

            # Mutate post-money valuation equal to round amount (violating strict valuation > amount) -> MUST REJECT
            p_val_mut = os.path.join(td, "mut_val_eq_amt.csv")
            bad_val = raw_deals.copy()
            bad_val.loc[bad_val["deal_id"] == 1, "valuation_usd_millions"] = 113.0
            bad_val.to_csv(p_val_mut, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_audit_frontier_deals(p_val_mut)

            # Duplicate (company, round_type, date) tuple -> MUST REJECT
            p_dup_deal = os.path.join(td, "mut_dup_tuple.csv")
            bad_dup = pd.concat([raw_deals, raw_deals.iloc[[0]].assign(deal_id=999)], ignore_index=True)
            bad_dup.to_csv(p_dup_deal, index=False)
            with self.assertRaises(ValidationError):
                empirical.load_and_audit_frontier_deals(p_dup_deal)

        # 3. Clean provenance digest verification & source_git_dirty separation
        raw_manifest = core.load_results_manifest(core.RESULTS_JSON_PATH)
        prov_ver = main_mod.verify_artifact_provenance_integrity(raw_manifest)
        self.assertTrue(prov_ver["verified"])
        self.assertIn("source_git_dirty", raw_manifest["provenance"])
        tampered_m = copy.deepcopy(raw_manifest)
        tampered_m["provenance"]["source_tree_sha256"] = "0" * 64
        with self.assertRaises(ValidationError):
            main_mod.verify_artifact_provenance_integrity(tampered_m)

        # 4. Alternative distributions (Truncated Pareto, Weibull), non-parametric bounds, pooled H0 test, 11-yr panel, & Table DVI substantiation
        _, deals_aud = empirical.load_and_audit_frontier_deals()
        sec_rec = deals_aud["sec_vs_announced_proceeds_sensitivity"]
        self.assertTrue(sec_rec["subset_medians_invariant"])
        self.assertTrue(sec_rec["essential_ai_statutory_reconciliation"]["within_rule_503a3ii_10pct_offering_tolerance"])
        self.assertFalse(sec_rec["essential_ai_statutory_reconciliation"]["complete_closing_structure_publicly_verified"])
        self.assertLess(sec_rec["essential_ai_statutory_reconciliation"]["excess_over_initial_reg_d_ceiling_pct"], 10.0)

        idiag = raw_manifest["formalized_extensions"]["independent_empirical_diagnostics"]
        alt_b = idiag["distribution_comparison_2025"]["alternative_parametric_and_nonparametric_benchmarks"]
        fams = alt_b["families"]
        self.assertLess(fams["weibull"]["disjoint_6bracket_kl_divergence"], fams["full_pareto"]["disjoint_6bracket_kl_divergence"])
        self.assertLess(fams["lognormal"]["disjoint_6bracket_kl_divergence"], fams["full_pareto"]["disjoint_6bracket_kl_divergence"])
        self.assertLess(fams["upper_truncated_pareto"]["disjoint_6bracket_kl_divergence"], fams["full_pareto"]["disjoint_6bracket_kl_divergence"])
        np_b = alt_b["nonparametric_2025_single_vintage_bounds"]
        self.assertEqual(np_b["exact_single_vintage_2025_funds_ge_1bn_range"], [10, 11])
        self.assertEqual(np_b["exact_single_vintage_2025_funds_ge_2bn"], 5)
        self.assertEqual(np_b["exact_single_vintage_2025_funds_for_2bn_at_kappa_0p50"], 1)
        self.assertEqual(np_b["exact_single_vintage_2025_funds_for_2bn_at_kappa_0p25"], 0)

        p_h0 = idiag["constant_alpha_concentration_jump_test"]["formal_pooled_null_hypothesis_test"]
        self.assertFalse(p_h0["reject_constant_alpha_at_5pct"])
        self.assertGreater(p_h0["p_value_one_sided_jump"], 0.05)
        self.assertGreater(p_h0["mechanical_fund_contraction_effect_pp"], 4.0)

        obs_pan = idiag["observed_nvca_concentration_panel_2015_2025"]
        self.assertFalse(obs_pan["uses_synthetic_benchmarks"])
        self.assertEqual(obs_pan["n_observed_years"], 11)
        self.assertTrue(obs_pan["trends"]["mega_fund_ge_1bn_share_pct"]["significant_upward_trend_at_5pct"])
        self.assertTrue(obs_pan["trends"]["upper_half_ge_500m_share_pct"]["significant_upward_trend_at_5pct"])
        self.assertFalse(obs_pan["trends"]["mean_to_median_skewness_ratio"]["significant_upward_trend_at_5pct"])

        # Simultaneous 24-node Sidak 95% Shapley coverage & parameter substantiation tornado
        ex24 = raw_manifest["formalized_extensions"]["shapley_attribution"]["permutation_benchmark"]["n24_multi_seed_uncertainty"]["exact_symmetry_benchmark"]
        self.assertGreaterEqual(ex24["exact_inside_simultaneous_sidak_ci95_count"], 23)
        self.assertEqual(len(ex24["structural_neff_band_0p5x_to_1p5x_corr"]), 2)

        csub = idiag["economic_calibration_substantiation"]
        self.assertEqual(len(csub["parameter_substantiation_rows"]), 11)
        dp_3yr = csub["multi_vintage_dry_powder_n_ref_reconstruction"]["three_year_active_2023_2025"]["by_lpa_cap"]["kappa_0.20"]["estimated_active_us_vc_vehicles"]
        self.assertTrue(80.0 <= dp_3yr <= 120.0)
        d6_tex = s4.build_table_D6_parameter_substantiation_tex(raw_manifest)
        self.assertIn(r"\label{tab:param_substantiation}", d6_tex)
        self.assertIn("230.503(a)(3)(ii)", d6_tex)

        # 5. 16-pt JS PGF precision (<1e-13 at 1e12) & Table DVI DOM rendering
        node_bin = shutil.which("node")
        if node_bin:
            base_m = copy.deepcopy(raw_manifest)
            base_m.update(mode="replicate", active_config=KingmakingConfig().to_dict())
            tpl_path = os.path.join(BASE_DIR, "kingmaking", "simulator_template.html")
            sim_html = s4.build_simulator_html(base_m, tpl_path)
            js_r15 = """
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync(0, "utf8");
const script = html.match(/<script>([\\s\\S]*?)<\\/script>/)[1];
const elements = new Map();
function makeEl(id, initProps = {}) {
  const el = Object.assign({
    id, value: "1.25", min: "", max: "", step: "", innerHTML: "", textContent: "",
    style: { setProperty(){} }, dataset: {},
    setAttribute(k, v){ this[k] = String(v); }, getAttribute(k){ return this[k] || ""; },
    appendChild(){}, remove(){},
    classList: { toggle(){}, add(){}, remove(){}, contains(){ return false; } },
    addEventListener(){}, querySelector(){ return makeEl("child"); }, querySelectorAll(){ return []; },
    getBoundingClientRect(){ return { width: 640, height: 320, left: 0, top: 0 }; }
  }, initProps);
  elements.set(id, el);
  return el;
}
for (const [id, defVal] of [["sl-F","3.0"],["sl-alpha","1.25"],["sl-rho0","0.20"],["sl-phi","0.30"],["sl-r","0.00"],["sl-piy","0.25"],["sl-delta","0.50"],["sl-nref","100"]]) {
  makeEl(id, { min: "0.01", max: "250", step: "any", value: defVal });
}
const ctx = {
  console, HTMLElement: function(){}, Math, Number, String, Boolean, Array, Object, JSON,
  RegExp, Error, Set, Map, Float64Array, parseFloat, parseInt, isNaN, isFinite,
  window: { addEventListener(){}, innerWidth: 1440 },
  document: {
    createElement: (t) => makeEl(t), createElementNS: (_, t) => makeEl(t),
    getElementById: (id) => elements.get(id) || makeEl(id),
    querySelector: (s) => makeEl(s), querySelectorAll(){ return []; }, addEventListener(){}
  }
};
vm.createContext(ctx);
vm.runInContext(script, ctx);
const p12 = ctx.stochasticNeffPGF(1e12, 0.50, null);
const dviHtml = elements.get("tbody-table-dvi").innerHTML;
const divHtml = elements.get("tbody-table-div").innerHTML;
const cvHtml = elements.get("tbody-table-cv").innerHTML;
process.stdout.write(JSON.stringify({ exp12: p12.expNeff, dviHtml, divHtml, cvHtml }));
"""
            pr15 = subprocess.run([node_bin, "-e", js_r15], input=sim_html, cwd=BASE_DIR, capture_output=True, text=True)
            self.assertEqual(pr15.returncode, 0, f"Node Round-15 probe failed: {pr15.stderr}")
            r15 = json.loads(pr15.stdout)
            self.assertLess(abs(r15["exp12"] - 1.999999999998), 1e-13)
            self.assertIn("230.503(a)(3)(ii)", r15["dviHtml"])
            self.assertIn("Non-parametric 2025 NVCA", r15["divHtml"])
            self.assertIn("Merkle Provenance", r15["cvHtml"])

    def test_round16_independent_audit_fixes(self):
        """
        Round 16 Audit Regression Suite:
          1. Table DVI selectivity discrete arc log-elasticity (-1.2867 baseline, -2.0523 at pi_p=2)
             and M_candidates-scaled funded project counts (M=200 -> 24.04% at 2%, 1.88% at 10%).
          2. Per-draw refitted pooled Pareto bootstrap omnibus test (refitted p_omni < fixed-param p_omni)
             and separated primary directional vs. bootstrap-calibrated joint 5% decision rules.
          3. Dynamic 2025 finite-sample Pareto alpha (1.20, zero hardcoded '1.27'), full 36.0-182.9
             US VC dry-powder range, calibrated Essential AI statutory note (no definitive Reg S claim),
             and corrected Gompers et al. (2020) / Hoffmann / Cottier / valuation-MAD interpretations.
          4. Dynamic interactive Table DVI in simulator_template.html responding live to slider changes
             (alpha=1.50 -> F*=$737m) and rendering None / 'N/A (η≥δ_y)' when eta >= delta_y.
          5. Degree-preserving Curveball bipartite network randomization test (5,000 draws), 4-family
             2015-2024 historical validation (Weibull 9/10 KL wins, Truncated Pareto $3.86m Med MAE),
             and row-order invariance of 11-year NVCA Kendall's tau trend tests.
        """
        import copy
        import shutil
        import script4_generate_pdf as s4

        # 1. Selectivity discrete arc elasticity & M_candidates scaling
        sub_base = empirical.substantiate_economic_calibration_parameters(cfg=KingmakingConfig())
        rows_base = {r["parameter"]: r for r in sub_base["parameter_substantiation_rows"]}
        m_base = rows_base["m_over_M"]
        self.assertEqual(m_base["elasticity_method"], "symmetric_discrete_arc_m_pm_1")
        self.assertEqual(m_base["empirical_range"], [0.01, 0.10])
        self.assertEqual(m_base["funded_counts_at_range_bounds"], [1, 10])
        self.assertAlmostEqual(m_base["local_log_elasticity"], -1.2867, places=3)
        self.assertAlmostEqual(m_base["target_at_range_bounds"][0], 54.9722, places=2)
        self.assertAlmostEqual(m_base["target_at_range_bounds"][1], 4.7137, places=2)

        sub_pip2 = empirical.substantiate_economic_calibration_parameters(
            cfg=KingmakingConfig(mode="scenario", pi_p=2.0)
        )
        rows_pip2 = {r["parameter"]: r for r in sub_pip2["parameter_substantiation_rows"]}
        self.assertAlmostEqual(rows_pip2["m_over_M"]["local_log_elasticity"], -2.0523, places=3)

        sub_m200 = empirical.substantiate_economic_calibration_parameters(
            cfg=KingmakingConfig(mode="scenario", m_funded=10, M_candidates=200)
        )
        rows_m200 = {r["parameter"]: r for r in sub_m200["parameter_substantiation_rows"]}
        self.assertEqual(rows_m200["m_over_M"]["funded_counts_at_range_bounds"], [2, 20])
        self.assertAlmostEqual(rows_m200["m_over_M"]["target_at_2pct_and_10pct_shares"][0], 24.0363, places=3)
        self.assertAlmostEqual(rows_m200["m_over_M"]["target_at_2pct_and_10pct_shares"][1], 1.8831, places=3)

        # 2. Invalid spawning equilibrium endpoint (eta >= delta_y -> None / \text{N/A}, never 0.0)
        cfg_dy20 = KingmakingConfig(mode="scenario", delta_y_decay=0.20, eta_spawn=0.14)
        sub_dy20 = empirical.substantiate_economic_calibration_parameters(cfg=cfg_dy20)
        eta_dy20 = next(r for r in sub_dy20["parameter_substantiation_rows"] if r["parameter"] == "eta_spawn")
        self.assertFalse(eta_dy20["upper_bound_stationary_feasible"])
        self.assertIsNone(eta_dy20["target_at_range_bounds"][1])
        raw_manifest = core.load_results_manifest(core.RESULTS_JSON_PATH)
        m_dy20 = copy.deepcopy(raw_manifest)
        m_dy20["active_config"] = cfg_dy20.to_dict()
        m_dy20["formalized_extensions"]["independent_empirical_diagnostics"]["economic_calibration_substantiation"] = sub_dy20
        d6_dy20_tex = s4.build_table_D6_parameter_substantiation_tex(m_dy20)
        self.assertIn(r"\text{N/A}", d6_dy20_tex)

        # 3. Dynamic 1.20 FS alpha (zero '1.27'), dry-powder range, literature precision, & Essential AI statutory note
        alpha_note = rows_base["alpha"]["empirical_substantiation"]
        self.assertIn("(1.20)", alpha_note)
        self.assertNotIn("1.27", alpha_note)
        nref_note = rows_base["n_ref"]["empirical_substantiation"]
        self.assertIn("36.0-182.9", nref_note)
        self.assertIn("65.7-124.7", nref_note)
        self.assertIn("54-201", nref_note)
        self.assertIn("~1 deal per ~100", m_base["empirical_substantiation"])
        self.assertIn("83-day", rows_base["lambda_race"]["empirical_substantiation"])
        self.assertIn("118-hr", rows_base["lambda_race"]["empirical_substantiation"])
        self.assertIn("1.2x-4x", rows_base["psi_pilot"]["empirical_substantiation"])
        self.assertIn("$219m", rows_base["sigma_V_scale"]["empirical_substantiation"])
        self.assertIn("$1034m", rows_base["sigma_V_scale"]["empirical_substantiation"])

        deals_df, deals_aud = empirical.load_and_audit_frontier_deals()
        ess_row = deals_df.loc[deals_df["deal_id"] == 3].iloc[0]
        self.assertNotIn("Reg S", str(ess_row["audit_note"]))
        self.assertNotIn("Regulation S", str(ess_row["audit_note"]))
        ess_rec = deals_aud["sec_vs_announced_proceeds_sensitivity"]["essential_ai_statutory_reconciliation"]
        self.assertNotIn("Regulation S", ess_rec["regulatory_explanation"])
        self.assertFalse(ess_rec["complete_closing_structure_publicly_verified"])

        # 4. Degree-preserving Curveball bipartite randomization, refitted pooled bootstrap, & 4-family 2015-2024 fit
        bip = sub_base["frontier_ai_syndicate_co_investment_evidence"]["degree_preserving_bipartite_randomization_test"]
        self.assertEqual(bip["n_randomized_networks"], 5000)
        self.assertTrue(bip["preserves_exact_investor_degrees_and_round_sizes"])
        self.assertFalse(bip["exceeds_degree_preserving_null_at_5pct"])
        self.assertTrue(bip["jaccard_randomized_ci95"][0] <= bip["jaccard_observed"] <= bip["jaccard_randomized_ci95"][1])

        idiag = raw_manifest["formalized_extensions"]["independent_empirical_diagnostics"]
        p_h0 = idiag["constant_alpha_concentration_jump_test"]["formal_pooled_null_hypothesis_test"]
        self.assertTrue(p_h0["refitted_within_bootstrap"])
        self.assertEqual(p_h0["primary_decision_rule"], "pre_specified_one_sided_jump_5pct")
        self.assertTrue(0.15 < p_h0["p_value_refitted_omnibus_q"] < 0.35)
        self.assertLess(
            p_h0["p_value_refitted_omnibus_q"],
            p_h0["p_value_fixed_parameter_omnibus_q_diagnostic"] - 0.10,
        )
        self.assertTrue(0.12 < p_h0["p_value_joint_calibrated"] < 0.33)
        self.assertGreater(p_h0["uncalibrated_or_rule_empirical_size_at_5pct"], 0.055)

        h4 = idiag["distribution_comparison_2025"]["alternative_parametric_and_nonparametric_benchmarks"][
            "historical_2015_2024_four_family_comparison"
        ]
        self.assertEqual(h4["best_historical_6bracket_kl_family"], "weibull")
        self.assertEqual(h4["by_family"]["weibull"]["historical_6bracket_kl_vintage_wins_of_10"], 9)
        self.assertEqual(h4["best_historical_median_mae_family"], "upper_truncated_pareto")
        self.assertLess(
            h4["by_family"]["upper_truncated_pareto"]["historical_2015_2024_median_mae_usd_m"],
            h4["by_family"]["lognormal"]["historical_2015_2024_median_mae_usd_m"],
        )

        # 5. Historical NVCA panel chronological sort invariance (reversed & shuffled input rows)
        bdf_orig = empirical.load_and_validate_historical_nvca_brackets()
        pan_orig = empirical.analyze_observed_nvca_concentration_panel_2015_2025(bdf_orig)
        pan_rev = empirical.analyze_observed_nvca_concentration_panel_2015_2025(bdf_orig.iloc[::-1].reset_index(drop=True))
        pan_shuf = empirical.analyze_observed_nvca_concentration_panel_2015_2025(
            bdf_orig.sample(frac=1.0, random_state=42).reset_index(drop=True)
        )
        self.assertEqual(pan_rev["years"], list(range(2015, 2026)))
        self.assertEqual(pan_shuf["years"], list(range(2015, 2026)))
        tau_orig = pan_orig["trends"]["mega_fund_ge_1bn_share_pct"]["kendall_tau"]
        self.assertGreater(tau_orig, 0.45)
        self.assertAlmostEqual(pan_rev["trends"]["mega_fund_ge_1bn_share_pct"]["kendall_tau"], tau_orig, places=13)
        self.assertAlmostEqual(pan_shuf["trends"]["mega_fund_ge_1bn_share_pct"]["kendall_tau"], tau_orig, places=13)

        # 6. Node VM verification of dynamic interactive Table DVI slider updates & N/A spawning rendering
        node_bin = shutil.which("node")
        if node_bin:
            tpl_path = os.path.join(BASE_DIR, "kingmaking", "simulator_template.html")
            base_m = copy.deepcopy(raw_manifest)
            base_m.update(mode="replicate", active_config=KingmakingConfig().to_dict())
            sim_html = s4.build_simulator_html(base_m, tpl_path)
            sim_dy20_html = s4.build_simulator_html(m_dy20, tpl_path)
            js_r16 = """
const fs = require("fs");
const vm = require("vm");
function runProbe(html, newAlpha) {
  const script = html.match(/<script>([\\s\\S]*?)<\\/script>/)[1];
  const elements = new Map();
  const rangeSliders = [];
  function makeEl(id, initProps = {}) {
    const listeners = {};
    const el = Object.assign({
      id, value: "1.25", min: "", max: "", step: "", innerHTML: "", textContent: "",
      _listeners: listeners,
      style: { setProperty(){} }, dataset: {},
      setAttribute(k, v){ this[k] = String(v); }, getAttribute(k){ return this[k] || ""; },
      appendChild(){}, remove(){},
      classList: { toggle(){}, add(){}, remove(){}, contains(){ return false; } },
      addEventListener(ev, fn){ listeners[ev] = fn; },
      querySelector(){ return makeEl("child"); }, querySelectorAll(){ return []; },
      getBoundingClientRect(){ return { width: 640, height: 320, left: 0, top: 0 }; }
    }, initProps);
    elements.set(id, el);
    return el;
  }
  for (const [id, defVal] of [["sl-F","3.0"],["sl-alpha","1.25"],["sl-rho0","0.20"],["sl-phi","0.30"],["sl-r","0.00"],["sl-piy","0.25"],["sl-delta","0.50"],["sl-nref","100"]]) {
    rangeSliders.push(makeEl(id, { min: "0.01", max: "250", step: "any", value: defVal }));
  }
  const ctx = {
    console, HTMLElement: function(){}, Math, Number, String, Boolean, Array, Object, JSON,
    RegExp, Error, Set, Map, Float64Array, parseFloat, parseInt, isNaN, isFinite,
    window: { addEventListener(){}, innerWidth: 1440 },
    document: {
      createElement: (t) => makeEl(t), createElementNS: (_, t) => makeEl(t),
      getElementById: (id) => elements.get(id) || makeEl(id),
      querySelector: (s) => makeEl(s),
      querySelectorAll: (sel) => (String(sel).includes("range") ? rangeSliders : []),
      addEventListener(){}
    }
  };
  vm.createContext(ctx);
  vm.runInContext(script, ctx);
  const initDvi = elements.get("tbody-table-dvi").innerHTML;
  if (newAlpha !== null) {
    const slA = elements.get("sl-alpha");
    slA.value = String(newAlpha);
    if (slA._listeners.input) slA._listeners.input();
    else ctx.renderAll();
  }
  const afterDvi = elements.get("tbody-table-dvi").innerHTML;
  return { initDvi, afterDvi };
}
const payload = JSON.parse(fs.readFileSync(0, "utf8"));
const pBase = runProbe(payload.baseHtml, 1.50);
const pDy20 = runProbe(payload.dy20Html, null);
process.stdout.write(JSON.stringify({
  initDvi: pBase.initDvi,
  alpha15Dvi: pBase.afterDvi,
  dy20Dvi: pDy20.initDvi
}));
"""
            pr16 = subprocess.run(
                [node_bin, "-e", js_r16],
                input=json.dumps({"baseHtml": sim_html, "dy20Html": sim_dy20_html}),
                cwd=BASE_DIR,
                capture_output=True,
                text=True,
            )
            self.assertEqual(pr16.returncode, 0, f"Node Round-16 probe failed: {pr16.stderr}")
            r16 = json.loads(pr16.stdout)
            self.assertIn("$1,099m", r16["initDvi"])
            self.assertIn("-1.29", r16["initDvi"])
            self.assertNotIn("1.27", r16["initDvi"])
            self.assertIn("1.5 [1.1, 1.56]", r16["alpha15Dvi"])
            self.assertIn("$737m", r16["alpha15Dvi"])
            self.assertNotIn("$1,099m [", r16["alpha15Dvi"])
            self.assertIn("N/A", r16["dy20Dvi"])

    def test_full_module_and_stage_coverage_and_edge_branches(self):
        """
        Comprehensive module, boundary-branch, figure-engine, table-builder, BibTeX, SVG diagram,
        and CLI orchestrator coverage suite driving statement coverage across kingmaking/*,
        main.py, run_all.py, and script0..5.py to ~98-99% without mutating live outputs/.
        """
        import copy
        import fcntl
        import io
        import re
        import runpy
        from contextlib import redirect_stderr, redirect_stdout
        from unittest import mock
        import xml.etree.ElementTree as ET
        import matplotlib.pyplot as plt

        import main as main_mod
        import run_all as run_all_mod
        import script0_symbolic_proofs as s0
        import script1_propositions_and_calibration as s1
        import script2_figures_1_to_4 as s2
        import script3_network_and_figure5 as s3
        import script4_generate_pdf as s4
        import script5_extensions_networks_empirical as s5
        from kingmaking import bibtex_db, plotting, readme_diagrams

        self.assertIs(run_all_mod.main, main_mod.main)

        # 1. KingmakingConfig env loader & replicate integer-deviation guards (kingmaking/__init__.py -> 100%)
        with self.assertRaises(ValidationError):
            KingmakingConfig(mode="replicate", M_candidates=50)
        self.assertFalse(KingmakingConfig(mode="scenario", M_candidates=50).is_paper_model_params)

        with mock.patch.dict(os.environ, {"KINGMAKING_CONFIG_JSON": ""}, clear=False):
            self.assertEqual(KingmakingConfig.from_env_or_defaults(), KingmakingConfig())
        valid_env_cfg = KingmakingConfig(mode="scenario", alpha=1.35, M_candidates=80)
        with mock.patch.dict(os.environ, {"KINGMAKING_CONFIG_JSON": json.dumps(valid_env_cfg.to_dict())}, clear=False):
            self.assertEqual(KingmakingConfig.from_env_or_defaults(), valid_env_cfg)
        for bad_json in ('{"alpha": NaN}', '{"alpha": 1e999}', "{bad_json", "[1, 2, 3]", '{"unknown_field": 1}'):
            with mock.patch.dict(os.environ, {"KINGMAKING_CONFIG_JSON": bad_json}, clear=False):
                with self.assertRaises(ValidationError):
                    KingmakingConfig.from_env_or_defaults()

        # 2. BibTeX database, Matplotlib publication plotting, & SVG diagram generator (100% each)
        bib_txt = bibtex_db.build_references_bib()
        bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_txt))
        self.assertEqual(len(bib_keys), 56)

        with tempfile.TemporaryDirectory(prefix="km_cov_") as td:
            plotting.configure_style()
            fig_tmp, ax_tmp = plt.subplots(figsize=(3.2, 2.2))
            plotting.style_axes(ax_tmp)
            ax_tmp.plot([1.0, 2.0], [1.0, 4.0])
            plotting.save_figure(fig_tmp, "cov_probe_fig", output_dir=td)
            self.assertTrue(os.path.isfile(os.path.join(td, "cov_probe_fig.png")))
            self.assertTrue(os.path.isfile(os.path.join(td, "cov_probe_fig.pdf")))

            diag_dir = os.path.join(td, "diagrams")
            svg_paths = readme_diagrams.export_all_readme_diagrams(diag_dir)
            self.assertEqual(len(svg_paths), 3)
            for sp in svg_paths:
                with open(sp, "r", encoding="utf-8") as sf:
                    svg_raw = sf.read()
                ET.fromstring(svg_raw)
                self.assertIn("#ffffff", svg_raw)
                self.assertNotIn("<script", svg_raw.lower())
                self.assertNotIn("foreignobject", svg_raw.lower())

            # 3. Quadrature & Extensions boundary branches (100% each)
            self.assertEqual(quadrature.exact_lambda_mM(8, 8), 0.0)
            self.assertEqual(quadrature.exact_prob_winner_funded(1.0, m=8, M=8), 1.0)
            self.assertAlmostEqual(quadrature.exact_prob_winner_funded(0.0, m=2, M=8), 0.25, places=12)
            self.assertAlmostEqual(
                quadrature.exact_expected_max_funded_quality(1.0, m=8, M=8),
                quadrature.exact_lambda_mM(1, 8),
                places=12,
            )
            self.assertAlmostEqual(
                quadrature.exact_expected_max_funded_quality(0.0, m=3, M=8),
                quadrature.exact_lambda_mM(1, 3),
                places=12,
            )
            auc_custom_r = extensions.simulate_common_value_auction_across_F(
                np.array([100.0, 500.0]), active_r=0.25, n_sims=200, seed=2026
            )
            self.assertIn("r=0.25", auc_custom_r["bg_price_variance_share_pct"])
            self.assertAlmostEqual(extensions.bachelier_abandonment_put(100.0, 0.0, 140.0), 40.0, places=12)

            # 4. Core locking, strict JSON normalization, manifest guards & extreme PGF limits
            with self.assertRaises(ValidationError):
                core._require_lt(np.array([1.0]), 1.0, "r")
            lock_test = os.path.join(td, "contended.lock")
            with open(lock_test, "a+b") as lf_hold:
                fcntl.flock(lf_hold.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    with self.assertRaises(ValidationError):
                        with core.advisory_file_lock(lock_test, blocking=False):
                            pass
                finally:
                    fcntl.flock(lf_hold.fileno(), fcntl.LOCK_UN)

            with mock.patch.dict(os.environ, {"KINGMAKING_BUILD_LOCK_HELD": "held_tok"}, clear=False):
                with core.stage_execution_guard(td):
                    pass
            env_unlocked = {k: v for k, v in os.environ.items() if k != "KINGMAKING_BUILD_LOCK_HELD"}
            with mock.patch.dict(os.environ, env_unlocked, clear=True):
                with core.stage_execution_guard(td):
                    pass

            norm_obj = core.normalize_for_strict_json({
                "b": np.bool_(True),
                "s": np.array(3.5),
                "v": np.array([1.0, 2.0]),
            })
            self.assertIs(norm_obj["b"], True)
            self.assertEqual(norm_obj["v"], [1.0, 2.0])
            with self.assertRaises(ValidationError):
                core.normalize_for_strict_json({"bad": object()})

            tmp_man = os.path.join(td, "manifest_branch.json")
            cfg_a = KingmakingConfig()
            with open(tmp_man, "w", encoding="utf-8") as mf:
                json.dump({"active_config": cfg_a.to_dict(), "run_id": "run_1"}, mf)
            core.save_results_manifest(
                {"config_fingerprint": cfg_a.fingerprint, "run_id": "run_1", "k1": 1},
                json_path=tmp_man,
            )
            core.save_results_manifest(
                {"active_config": cfg_a.to_dict(), "run_id": "run_1", "k2": 2},
                json_path=tmp_man,
            )
            with self.assertRaises(ValidationError):
                core.save_results_manifest(
                    {"config_fingerprint": cfg_a.fingerprint, "run_id": "run_2", "k3": 3},
                    json_path=tmp_man,
                )
            tmp_def_man = os.path.join(td, "def_manifest.json")
            with mock.patch.object(core, "RESULTS_JSON_PATH", tmp_def_man):
                with mock.patch.dict(os.environ, {"KINGMAKING_RUN_ID": "env_run_9", "KINGMAKING_CONFIG_JSON": ""}, clear=False):
                    core.save_results_manifest({"hello": 1}, json_path=tmp_def_man)
                    loaded_def = core.load_results_manifest(tmp_def_man)
                    self.assertEqual(loaded_def["run_id"], "env_run_9")

            self.assertAlmostEqual(core.discrete_concave_envelope_neff(1e16, 0.20), 5.0, places=9)
            self.assertAlmostEqual(core.poisson_stochastic_neff(1e-5, 0.0)["poisson_expected_neff"], 1e-5, places=12)
            self.assertAlmostEqual(core.poisson_stochastic_neff(1e-5, 1.0)["poisson_conditional_neff_ge1"], 1.0, places=12)
            self.assertAlmostEqual(core.poisson_stochastic_neff(2.0, 1.0)["poisson_conditional_neff_ge1"], 1.0, places=12)
            nb_huge = core.negative_binomial_stochastic_neff(1e10, 0.20, dispersion_r=1.0)
            self.assertTrue(0.0 < nb_huge["negbin_expected_neff"] <= 5.0)
            self.assertAlmostEqual(core.negative_binomial_stochastic_neff(1e-5, 0.0, dispersion_r=2.0)["negbin_expected_neff"], 1e-5, places=12)
            self.assertAlmostEqual(core.negative_binomial_stochastic_neff(1e-5, 1.0, dispersion_r=2.0)["negbin_conditional_neff_ge1"], 1.0, places=12)
            mm_low_r = core.compare_moment_matched_availability_models(2.4, 0.20, dispersion_r=0.5)
            self.assertEqual(len(mm_low_r["models"]), 4)

            # 5. Network empty/singleton/exact-fallback boundary branches
            empty_R = networks.build_core_periphery_R(0, 0)
            one_R = np.ones((1, 1), dtype=float)
            self.assertEqual(empty_R.shape, (0, 0))
            with self.assertRaises(ValidationError):
                networks.validate_correlation_matrix(empty_R, allow_empty=False)
            self.assertEqual(networks.gls_weights(empty_R).size, 0)
            self.assertEqual(networks.neff_from_matrix(empty_R), 0.0)
            self.assertEqual(networks.marginal_info_loss_eq16(empty_R).size, 0)
            self.assertEqual(networks.marginal_info_loss_eq16(one_R).tolist(), [1.0])
            self.assertEqual(networks.analytical_core_periphery_neff(0.0, 0.0), 0.0)
            self.assertEqual(networks.average_off_diagonal_corr(empty_R), 0.0)
            self.assertEqual(networks.average_off_diagonal_corr(one_R), 0.0)
            self.assertEqual(networks.continuous_matrix_peeling_neff(empty_R, 3.0), 0.0)
            self.assertEqual(networks.continuous_matrix_peeling_neff(one_R, 0.0), 0.0)
            self.assertEqual(networks.continuous_matrix_peeling_neff(one_R, 1.0), 1.0)
            self.assertEqual(networks.exact_shapley_neff(empty_R).size, 0)
            self.assertEqual(networks.exact_symmetric_shapley_neff(empty_R).size, 0)
            self.assertEqual(networks.exact_symmetric_shapley_neff(empty_R, return_diagnostics=True)[0].size, 0)
            self.assertEqual(networks.exact_symmetric_shapley_neff(one_R).tolist(), [1.0])
            self.assertEqual(networks.exact_symmetric_shapley_neff(one_R, return_diagnostics=True)[0].tolist(), [1.0])
            self.assertEqual(networks.permutation_shapley_neff(empty_R).size, 0)
            self.assertEqual(networks.permutation_shapley_neff(empty_R, return_diagnostics=True)[0].size, 0)
            self.assertEqual(networks.permutation_shapley_neff(one_R).tolist(), [1.0])
            self.assertEqual(networks.permutation_shapley_neff(one_R, return_diagnostics=True)[0].tolist(), [1.0])
            r4 = networks.build_core_periphery_R(2, 2)
            self.assertEqual(networks.permutation_shapley_neff(r4).size, 4)
            self.assertTrue(networks.permutation_shapley_neff(r4, return_diagnostics=True)[1]["used_exact_solver"])
            _, d_one_pair = networks.permutation_shapley_neff(
                r4, n_perms=2, force_permutation=True, return_diagnostics=True
            )
            self.assertEqual(d_one_pair["antithetic_pairs"], 1)

            # 6. Empirical helper & boundary branches
            raw_manifest = core.load_results_manifest(core.RESULTS_JSON_PATH)
            cached_idiag_full = raw_manifest["formalized_extensions"]["independent_empirical_diagnostics"]
            deals_df, _ = empirical.load_and_audit_frontier_deals()
            ann_df = empirical.annotate_deals_with_model_metrics(deals_df)
            self.assertIn("implied_n_eff", ann_df.columns)
            b_direct = empirical.bootstrap_pareto_alpha_ci(60, 5, 0.35, n_boot=10, seed=2026, direct_root_solve=True)
            self.assertGreater(b_direct["alpha_ci95_hi"], b_direct["alpha_ci95_lo"])
            with mock.patch.object(
                empirical,
                "run_formal_pooled_concentration_hypothesis_test",
                return_value=cached_idiag_full["constant_alpha_concentration_jump_test"][
                    "formal_pooled_null_hypothesis_test"
                ],
            ), mock.patch.object(
                empirical,
                "substantiate_economic_calibration_parameters",
                return_value=cached_idiag_full["economic_calibration_substantiation"],
            ):
                diag_low_rho = empirical.run_independent_empirical_diagnostics(rho=0.05, n_pred_sims=60, seed=2026)
            self.assertEqual(
                diag_low_rho["threshold_identification_and_syndication"]["ssi_1bn_2025_estimator_regime"],
                "both_thresholds_at_or_below_ssi_1bn",
            )
            sub_edge = empirical.substantiate_economic_calibration_parameters(
                cfg=KingmakingConfig(mode="scenario", r_risk=0.25, eta_spawn=0.01, M_candidates=2, m_funded=1)
            )
            self.assertEqual(len(sub_edge["parameter_substantiation_rows"]), 11)

            # 7. Stage scripts (script0..5) figure engines, table builders & main() entry points in isolated td
            buf_out = io.StringIO()
            s0_man = os.path.join(td, "s0.json")
            with redirect_stdout(buf_out), mock.patch.object(s0, "OUTPUT_DIR", td), mock.patch.object(
                s0, "verify_all_symbolic_proofs", return_value=raw_manifest["symbolic_proofs"]
            ), mock.patch.object(
                s0, "save_results_manifest", side_effect=lambda p, **kw: core.save_results_manifest(p, json_path=s0_man, **kw)
            ):
                s0.main()

            l1_fast = s1.verify_lemma1_and_allocation_rules(KingmakingConfig(), n_sims=1500)
            p2_fast = s1.verify_prop2_and_winner_takes_most(KingmakingConfig(), n_sims=1500)
            self.assertIn("mc_error_var", l1_fast)
            self.assertIn("Theoretical_Q", p2_fast)
            s1_man = os.path.join(td, "s1.json")
            with redirect_stdout(buf_out), mock.patch.object(s1, "OUTPUT_DIR", td), mock.patch.object(
                s1, "RESULTS_JSON_PATH", s1_man
            ), mock.patch.object(
                s1, "verify_lemma1_and_allocation_rules", return_value=l1_fast
            ), mock.patch.object(
                s1, "verify_prop2_and_winner_takes_most", return_value=p2_fast
            ), mock.patch.object(
                s1, "save_results_manifest", side_effect=lambda p, **kw: core.save_results_manifest(p, json_path=s1_man, **kw)
            ):
                s1.main()
            self.assertTrue(os.path.isfile(os.path.join(td, "table1_calibration.csv")))

            def _save_to_td(fig, base, output_dir=td):
                return plotting.save_figure(fig, base, output_dir=td)

            # Custom deals subset without canonical landmark amounts to cover _featured_deal_points fallback
            custom_deals_p = os.path.join(td, "sub_deals.csv")
            raw_deals_csv = pd.read_csv(empirical.DEALS_CSV_PATH)
            sub_deals_csv = raw_deals_csv[raw_deals_csv["deal_id"].isin([3, 4, 5, 6, 8])].copy()
            sub_deals_csv.to_csv(custom_deals_p, index=False)
            _, _, fb_landmarks = s2._featured_deal_points(deals_csv_path=custom_deals_p)
            self.assertGreaterEqual(len(fb_landmarks), 1)

            cfg_fig_scen = KingmakingConfig(
                mode="scenario", alpha=1.35, rho=0.25, r_risk=0.30, c_syndicate=3.0, gamma_syndicate=0.60
            )
            with redirect_stdout(buf_out), mock.patch.object(s2, "OUTPUT_DIR", td), mock.patch.object(
                s2, "save_figure", side_effect=_save_to_td
            ):
                s2.generate_figure1(cfg_fig_scen, show_overlays=True)
                s2.generate_figure2(cfg_fig_scen, show_overlays=True)
                s2.generate_figure3(cfg_fig_scen)
                s2.generate_figure4(cfg_fig_scen)
                s2.main()

            s3_man = os.path.join(td, "s3.json")
            p8_phi0 = s3.verify_proposition_8_and_frontier_numbers(KingmakingConfig(mode="scenario", phi=0.0))
            self.assertEqual(p8_phi0["min_prop8_ii_gap"], 0.0)
            with redirect_stdout(buf_out), mock.patch.object(s3, "OUTPUT_DIR", td), mock.patch.object(
                s3, "save_figure", side_effect=_save_to_td
            ), mock.patch.object(
                s3, "verify_proposition_7", side_effect=lambda c, n_sims=2000: raw_manifest["prop7_network"]
            ), mock.patch.object(
                s3, "save_results_manifest", side_effect=lambda p, **kw: core.save_results_manifest(p, json_path=s3_man, **kw)
            ):
                s3.generate_figure5(cfg_fig_scen, show_overlays=True)
                s3.main()

            # Stage 5 figure engines + main() in isolated td
            ext_scen = copy.deepcopy(raw_manifest["formalized_extensions"])
            with redirect_stdout(buf_out), mock.patch.object(s5, "OUTPUT_DIR", td), mock.patch.object(
                s5, "save_figure", side_effect=_save_to_td
            ):
                s5.generate_figures_6_to_9(ext_scen, KingmakingConfig())
                ext_bnd = copy.deepcopy(ext_scen)
                ext_bnd["dynamic_spawning"]["equilibrium_regime"] = "boundary_zero"
                s5.generate_figures_6_to_9(
                    ext_bnd, KingmakingConfig(mode="scenario", alpha=1.35, r_risk=0.30, eta_spawn=0.01)
                )
            self.assertEqual(s5.diag_12_str({}), "5000 perms")
            s5_man = os.path.join(td, "s5.json")
            cached_idiag = raw_manifest["formalized_extensions"]["independent_empirical_diagnostics"]
            with redirect_stdout(buf_out), mock.patch.object(s5, "OUTPUT_DIR", td), mock.patch.object(
                s5, "save_figure", side_effect=_save_to_td
            ), mock.patch.object(
                s5, "run_independent_empirical_diagnostics", return_value=cached_idiag
            ), mock.patch.object(
                s5, "save_results_manifest", side_effect=lambda p, **kw: core.save_results_manifest(p, json_path=s5_man, **kw)
            ), mock.patch.dict(
                os.environ,
                {"KINGMAKING_CONFIG_JSON": json.dumps(KingmakingConfig(bootstrap_draws=50).to_dict())},
                clear=False,
            ):
                s5.main()
            self.assertTrue(os.path.isfile(os.path.join(td, "table_D_network_topologies.csv")))

            # Stage 4 table builders, formatting helpers, TeX locators & fallback main() in isolated td
            self.assertEqual(s4.tex_sci(0.0), "0")
            self.assertIn(r"\textbackslash{}", s4.tex_escape("\\&%$#_{}~^"))
            self.assertEqual(s4.comparison_label(None, 1.0), "not comparable")
            self.assertEqual(s4.comparison_label(float("nan"), 1.0), "not comparable")
            self.assertEqual(s4.comparison_label(1.0, 1.0), "equal")
            eq_cmp = s4.format_pareto_vs_lognormal_comparison_tex(2.5, 2.5, 1000.0, 1000.0)
            self.assertEqual(eq_cmp["neff_direction"], "equal")
            none_cmp = s4.format_pareto_vs_lognormal_comparison_tex(2.5, 2.0, None, 1000.0)
            self.assertIn("no positive threshold crossing", none_cmp["latex_clause"])
            with self.assertRaises(ValidationError):
                s4._find_table1_share_row([{"alpha": "not_float", "Metric": "Other"}], 1.99)
            with mock.patch("shutil.which", return_value=None), mock.patch("os.path.isfile", return_value=False):
                self.assertIsNone(s4.find_pdflatex())
                self.assertIsNone(s4.find_bibtex())
            self.assertFalse(s4.probe_functional_latex_toolchain(None, None)[0])
            with mock.patch("subprocess.run", return_value=mock.Mock(returncode=1)):
                self.assertFalse(s4.probe_functional_latex_toolchain("/bin/echo", "/bin/echo")[0])

            for builder in (
                s4.build_macros_tex,
                s4.build_table1_tex,
                s4.build_table_BI_tex,
                s4.build_table_wtm_tex,
                s4.build_table_sec4_tex,
                s4.build_table_policy_tex,
                s4.build_table_sec7_tex,
                s4.build_table_audit_tex,
                s4.build_table_D1_topologies_tex,
                s4.build_table_D2_shapley_tex,
                s4.build_table_D3_nvca_bootstrap_tex,
                s4.build_table_D4_distributional_robustness_tex,
                s4.build_table_D5_dispersion_sensitivity_tex,
                s4.build_table_D6_parameter_substantiation_tex,
            ):
                tex_frag = builder(raw_manifest)
                self.assertTrue(len(tex_frag) > 50)

            # Exercise legacy/optional-field fallbacks across script4 builders
            legacy_m = copy.deepcopy(raw_manifest)
            legacy_m["formalized_extensions"]["shapley_attribution"]["permutation_benchmark"][
                "n24_multi_seed_uncertainty"
            ] = None
            legacy_m["formalized_extensions"]["independent_empirical_diagnostics"][
                "negative_binomial_overdispersed_availability"
            ].pop("dispersion_sensitivity_at_2bn", None)
            legacy_m["formalized_extensions"]["independent_empirical_diagnostics"][
                "negative_binomial_overdispersed_availability"
            ].pop("moment_matched_availability_models_at_2bn", None)
            legacy_m["formalized_extensions"]["dynamic_spawning"]["equilibrium_regime"] = "boundary_zero"
            self.assertIn(r"\end{table}", s4.build_table_D2_shapley_tex(legacy_m))
            self.assertIn(r"\end{table}", s4.build_table_D5_dispersion_sensitivity_tex(legacy_m))
            self.assertIn("boundary-decay regime", s4.build_macros_tex(legacy_m))
            legacy_m["formalized_extensions"]["dynamic_spawning"]["equilibrium_regime"] = "adjusted_interior_opt_in"
            legacy_m["formalized_extensions"]["dynamic_spawning"]["interior_regime_adjusted"] = True
            self.assertIn("opt-in interior headcount", s4.build_macros_tex(legacy_m))
            legacy_d6 = copy.deepcopy(raw_manifest)
            cached_csub = legacy_d6["formalized_extensions"]["independent_empirical_diagnostics"].pop(
                "economic_calibration_substantiation"
            )
            with mock.patch.object(empirical, "substantiate_economic_calibration_parameters", return_value=cached_csub):
                self.assertIn(r"\end{table}", s4.build_table_D6_parameter_substantiation_tex(legacy_d6))

            s4_man = os.path.join(td, "s4_results.json")
            with open(s4_man, "w", encoding="utf-8") as mf:
                json.dump(raw_manifest, mf)
            s4_latex = os.path.join(td, "latex")
            s4_pdf = os.path.join(td, "Kingmaking_Replication_Report.pdf")
            with redirect_stdout(buf_out), mock.patch.object(s4, "OUTPUT_DIR", td), mock.patch.object(
                s4, "LATEX_DIR", s4_latex
            ), mock.patch.object(s4, "RESULTS_JSON_PATH", s4_man), mock.patch.object(
                s4, "FINAL_PDF_PATH", s4_pdf
            ), mock.patch.object(
                s4, "save_results_manifest", side_effect=lambda p, **kw: core.save_results_manifest(p, json_path=s4_man, **kw)
            ), mock.patch.dict(
                os.environ,
                {
                    "KINGMAKING_FORCE_PDF_FALLBACK": "1",
                    "KINGMAKING_CONFIG_JSON": json.dumps(raw_manifest["active_config"]),
                },
                clear=False,
            ):
                s4.main()
            self.assertTrue(os.path.isfile(s4_pdf))

            # Also cover native LaTeX 4-pass orchestration branch in s4.main() via mocked pdflatex/bibtex
            def _fake_tex_subproc(cmd, cwd=None, **kwargs):
                if cwd and os.path.isdir(cwd):
                    with open(os.path.join(cwd, "Kingmaking_Replication_Report.pdf"), "wb") as pf:
                        pf.write(b"%PDF-1.4 mock\n")
                return mock.Mock(returncode=0, stdout="ok", stderr="")

            s4_pdf_ltx = os.path.join(td, "Kingmaking_Replication_Report_ltx.pdf")
            with redirect_stdout(buf_out), mock.patch.object(s4, "OUTPUT_DIR", td), mock.patch.object(
                s4, "LATEX_DIR", s4_latex
            ), mock.patch.object(s4, "RESULTS_JSON_PATH", s4_man), mock.patch.object(
                s4, "FINAL_PDF_PATH", s4_pdf_ltx
            ), mock.patch.object(s4, "find_pdflatex", return_value="/usr/bin/true"), mock.patch.object(
                s4, "find_bibtex", return_value="/usr/bin/true"
            ), mock.patch.object(
                s4, "probe_functional_latex_toolchain", return_value=(True, "mock_ok")
            ), mock.patch.object(s4.subprocess, "run", side_effect=_fake_tex_subproc), mock.patch.object(
                s4, "save_results_manifest", side_effect=lambda p, **kw: core.save_results_manifest(p, json_path=s4_man, **kw)
            ), mock.patch.dict(
                os.environ,
                {
                    "KINGMAKING_FORCE_PDF_FALLBACK": "0",
                    "KINGMAKING_CONFIG_JSON": json.dumps(raw_manifest["active_config"]),
                },
                clear=False,
            ):
                s4.main()
            self.assertTrue(os.path.isfile(s4_pdf_ltx))

            # Cover LaTeX/BibTeX pass failure error reporting branches in s4.main()
            for fail_call_idx in (1, 2, 3):
                call_counter = {"n": 0}

                def _fail_nth(cmd, cwd=None, _target=fail_call_idx, _cnt=call_counter, **kwargs):
                    _cnt["n"] += 1
                    rc = 1 if _cnt["n"] == _target else 0
                    return mock.Mock(returncode=rc, stdout="tex err out", stderr="tex err")

                with redirect_stdout(buf_out), mock.patch.object(s4, "OUTPUT_DIR", td), mock.patch.object(
                    s4, "LATEX_DIR", s4_latex
                ), mock.patch.object(s4, "RESULTS_JSON_PATH", s4_man), mock.patch.object(
                    s4, "FINAL_PDF_PATH", s4_pdf_ltx
                ), mock.patch.object(s4, "find_pdflatex", return_value="/usr/bin/true"), mock.patch.object(
                    s4, "find_bibtex", return_value="/usr/bin/true"
                ), mock.patch.object(
                    s4, "probe_functional_latex_toolchain", return_value=(True, "mock_ok")
                ), mock.patch.object(s4.subprocess, "run", side_effect=_fail_nth), mock.patch.dict(
                    os.environ,
                    {
                        "KINGMAKING_FORCE_PDF_FALLBACK": "0",
                        "KINGMAKING_CONFIG_JSON": json.dumps(raw_manifest["active_config"]),
                    },
                    clear=False,
                ):
                    with self.assertRaises(RuntimeError):
                        s4.main()

            # Cover readme_diagrams.__main__ entry point redirected to isolated td
            with redirect_stdout(buf_out), mock.patch("os.makedirs"), mock.patch("builtins.open", mock.mock_open()):
                runpy.run_path(os.path.join(BASE_DIR, "kingmaking", "readme_diagrams.py"), run_name="__main__")

            # 8. Master CLI Orchestrator (main.py & run_all.py)
            git_p = main_mod.get_git_provenance()
            self.assertIn("git_revision", git_p)
            env_fb = main_mod.get_subprocess_env(KingmakingConfig(), "rid_cov", force_pdf_fallback=True)
            self.assertEqual(env_fb["KINGMAKING_FORCE_PDF_FALLBACK"], "1")
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("MPLCONFIGDIR", None)
                with mock.patch("os.access", return_value=False):
                    env_nf = main_mod.get_subprocess_env(KingmakingConfig(), "rid_cov", force_pdf_fallback=False)
                    self.assertNotIn("KINGMAKING_FORCE_PDF_FALLBACK", env_nf)
                    self.assertIn("MPLCONFIGDIR", env_nf)

            with redirect_stdout(buf_out), mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)):
                dt_ok = main_mod.run_stage(1, 1, "script0_symbolic_proofs.py", "Test stage", env=env_fb)
                self.assertGreaterEqual(dt_ok, 0.0)
            with redirect_stdout(buf_out), mock.patch("subprocess.run", return_value=mock.Mock(returncode=2)):
                with self.assertRaises(SystemExit) as cm_st:
                    main_mod.run_stage(1, 1, "script0_symbolic_proofs.py", "Fail stage", env=env_fb)
                self.assertEqual(cm_st.exception.code, 2)

            prep_dir = os.path.join(td, "prep_out")
            os.makedirs(os.path.join(prep_dir, "latex"), exist_ok=True)
            with open(os.path.join(prep_dir, "Kingmaking_Replication_Report.pdf"), "wb") as df:
                df.write(b"stale")
            prep_man = os.path.join(prep_dir, "replication_results.json")
            with mock.patch.object(main_mod, "OUTPUT_DIR", prep_dir), mock.patch.object(
                main_mod,
                "save_results_manifest",
                side_effect=lambda p, **kw: core.save_results_manifest(p, json_path=prep_man, **kw),
            ):
                mt = main_mod.prepare_clean_build(KingmakingConfig(), run_id="prep_rid")
                self.assertGreater(mt, 0.0)
                self.assertFalse(os.path.exists(os.path.join(prep_dir, "Kingmaking_Replication_Report.pdf")))

            # Verify live artifacts with min_mtime=0.0 (syncing in-memory provenance for standalone dev runs),
            # plus missing/stale artifact SystemExit(1) in empty/stale dir
            live_cfg = KingmakingConfig(**raw_manifest["active_config"])
            live_rid = str(raw_manifest.get("run_id", ""))
            synced_manifest = copy.deepcopy(raw_manifest)
            live_env_now = main_mod.get_environment_provenance()
            synced_manifest.setdefault("provenance", {}).update({
                "source_tree_sha256": live_env_now["source_tree_sha256"],
                "simulator_template_code_sha256": live_env_now["simulator_template_code_sha256"],
                "source_file_sha256": live_env_now["source_file_sha256"],
                "dataset_sha256": live_env_now["dataset_sha256"],
            })
            with mock.patch.object(main_mod, "load_results_manifest", return_value=synced_manifest):
                ver_files, ver_pages, ver_mode = main_mod.verify_final_artifacts(0.0, live_cfg, live_rid)
            self.assertEqual(len(ver_files), len(main_mod.EXPECTED_FINAL_ARTIFACTS))
            self.assertIn(ver_mode, ("latex", "fallback"))
            self.assertGreaterEqual(ver_pages, 2)
            fb_manifest = copy.deepcopy(synced_manifest)
            fb_manifest["build_metadata"] = {"pdf_build_mode": "fallback"}
            with mock.patch.object(main_mod, "load_results_manifest", return_value=fb_manifest):
                _, _, fb_mode_res = main_mod.verify_final_artifacts(0.0, live_cfg, live_rid)
            self.assertEqual(fb_mode_res, "fallback")

            with redirect_stdout(buf_out):
                with self.assertRaises(SystemExit) as cm_stale:
                    main_mod.verify_final_artifacts(1e18, live_cfg, live_rid)
                self.assertEqual(cm_stale.exception.code, 1)

            with redirect_stdout(buf_out), mock.patch.object(main_mod, "OUTPUT_DIR", prep_dir):
                with self.assertRaises(SystemExit) as cm_miss:
                    main_mod.verify_final_artifacts(0.0, KingmakingConfig(), "prep_rid")
                self.assertEqual(cm_miss.exception.code, 1)

            # CLI config error -> exit 2; concurrency lock error -> exit 3; verification error -> exit 1; success -> 0
            buf_err = io.StringIO()
            with redirect_stderr(buf_err):
                with self.assertRaises(SystemExit) as cm_cfg:
                    main_mod.main(["--alpha", "1.50"])
                self.assertEqual(cm_cfg.exception.code, 2)

            orch_dir = os.path.join(td, "orch_out")
            os.makedirs(orch_dir, exist_ok=True)
            orch_lock = os.path.join(orch_dir, core.BUILD_LOCK_FILENAME)
            with open(orch_lock, "a+b") as olf:
                fcntl.flock(olf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    with redirect_stderr(buf_err), mock.patch.object(main_mod, "OUTPUT_DIR", orch_dir):
                        with self.assertRaises(SystemExit) as cm_lock:
                            main_mod.main(["--skip-tests"])
                        self.assertEqual(cm_lock.exception.code, 3)
                finally:
                    fcntl.flock(olf.fileno(), fcntl.LOCK_UN)

            mock_verified = [
                ("Kingmaking_Replication_Report.pdf", 748000),
                ("kingmaking_simulator.html", 421000),
                ("replication_results.json", 345000),
            ]
            with redirect_stdout(buf_out), mock.patch.object(main_mod, "OUTPUT_DIR", orch_dir), mock.patch.object(
                main_mod, "prepare_clean_build", return_value=0.0
            ), mock.patch.object(main_mod, "run_stage", return_value=0.01), mock.patch.object(
                main_mod, "verify_final_artifacts", return_value=(mock_verified, 38, "latex")
            ):
                main_mod.main([])
                main_mod.main(["--skip-tests"])

            with redirect_stdout(buf_out), redirect_stderr(buf_err), mock.patch.object(
                main_mod, "OUTPUT_DIR", orch_dir
            ), mock.patch.object(main_mod, "prepare_clean_build", return_value=0.0), mock.patch.object(
                main_mod, "run_stage", return_value=0.01
            ), mock.patch.object(
                main_mod, "verify_final_artifacts", side_effect=ValidationError("synthetic verification error")
            ):
                with self.assertRaises(SystemExit) as cm_ver:
                    main_mod.main(["--skip-tests"])
                self.assertEqual(cm_ver.exception.code, 1)

            with mock.patch("main.main") as mocked_main:
                runpy.run_path(os.path.join(BASE_DIR, "run_all.py"), run_name="__main__")
                mocked_main.assert_called_once()

    # Exact verified coverage.py statement metrics & documentation inventory across the 17 production .py files
    VERIFIED_COVERAGE_BASELINE = {
        "covered_statements": 6341,
        "total_statements": 6433,
        "percent_covered_1dp": 98.6,
        "min_file_percent": 96.0,
        "high_cov_ge99_modules": 14,
        "expected_production_modules": 17,
        "expected_sec6_runtime_symbols": 65,
        "expected_readme_math_spans": 254,
    }

    def _reconcile_readme_coverage_json(self, readme_txt: str, cov_json: dict) -> None:
        """Reconciles README.md documented coverage counts, module inventory, and >=99% counts against a coverage.py JSON report."""
        import re
        import main as main_mod

        prov_files = main_mod.compute_source_code_provenance()["source_file_sha256"]
        prod_py_rel = sorted(k for k in prov_files if k.endswith(".py") and k != "test_replication.py")

        cov_pct_matches = re.findall(
            r"`?(\d+\.\d+)%`?\s*(?:`coverage\.py`\s*)?(?:statement\s+coverage|cov\))",
            readme_txt,
        )
        self.assertGreaterEqual(len(cov_pct_matches), 4)
        self.assertEqual(len(set(cov_pct_matches)), 1)
        doc_pct = float(cov_pct_matches[0])

        stmt_pair_matches = re.findall(r"`([\d,]+)\s*/\s*([\d,]+)`\s*statements", readme_txt)
        self.assertGreaterEqual(len(stmt_pair_matches), 2)
        self.assertEqual(len(set(stmt_pair_matches)), 1)
        doc_hit = int(stmt_pair_matches[0][0].replace(",", ""))
        doc_tot = int(stmt_pair_matches[0][1].replace(",", ""))

        totals = cov_json.get("totals", {})
        rep_hit = int(totals["covered_lines"])
        rep_tot = int(totals["num_statements"])
        rep_pct = round(100.0 * float(rep_hit) / float(rep_tot), 1)
        self.assertEqual(doc_hit, rep_hit, f"README covered statements {doc_hit} != coverage JSON {rep_hit}")
        self.assertEqual(doc_tot, rep_tot, f"README total statements {doc_tot} != coverage JSON {rep_tot}")
        self.assertEqual(doc_pct, rep_pct, f"README coverage % {doc_pct} != coverage JSON {rep_pct}")

        files_map = cov_json.get("files", {})
        self.assertIsInstance(files_map, dict, "Coverage JSON 'files' entry must be a dict")
        base_prefix = BASE_DIR.replace("\\", "/").rstrip("/") + "/"
        norm_prod_files = {}
        for raw_key, f_obj in files_map.items():
            k_norm = str(raw_key).replace("\\", "/")
            if k_norm.startswith(base_prefix):
                k_norm = k_norm[len(base_prefix) :]
            k_norm = k_norm.lstrip("./")
            if k_norm == "test_replication.py":
                continue
            norm_prod_files[k_norm] = f_obj

        expected_prod_set = set(prod_py_rel)
        reported_prod_set = set(norm_prod_files.keys())
        self.assertEqual(
            reported_prod_set,
            expected_prod_set,
            f"Coverage JSON production module set mismatch: missing={sorted(expected_prod_set - reported_prod_set)}, "
            f"unexpected={sorted(reported_prod_set - expected_prod_set)}",
        )

        min_f_pct = min(
            float(f_obj["summary"]["percent_covered"])
            for f_obj in norm_prod_files.values()
        )
        min_claim_m = re.search(r"every\s+file\s+\$\\ge\$\s+(\d+)%", readme_txt)
        self.assertIsNotNone(min_claim_m, "Missing 'every file $\\ge$ XX%' minimum per-file coverage claim in README.md")
        self.assertGreaterEqual(
            min_f_pct + 1e-9,
            float(min_claim_m.group(1)),
            f"Per-file minimum coverage {min_f_pct:.2f}% < README claim {min_claim_m.group(1)}%",
        )

        high_cov_pairs = re.findall(
            r"`?(\d+)\s*(?:/|\s+of\s+)\s*(\d+)`?\s*files\s+at\s+`?99%[–-]100%`?",
            readme_txt,
        )
        self.assertGreaterEqual(len(high_cov_pairs), 2, "Expected >=2 high-coverage (>=99%) module count claims in README.md")
        self.assertEqual(len(set(high_cov_pairs)), 1, f"Inconsistent >=99% module counts in README.md: {high_cov_pairs}")
        doc_ge99_num = int(high_cov_pairs[0][0])
        doc_ge99_den = int(high_cov_pairs[0][1])
        actual_ge99_num = sum(
            1
            for f_obj in norm_prod_files.values()
            if float(f_obj["summary"]["percent_covered"]) >= 99.0 - 1e-9
        )
        self.assertEqual(
            doc_ge99_den,
            len(prod_py_rel),
            f"README >=99% module denominator {doc_ge99_den} != {len(prod_py_rel)} production files",
        )
        self.assertEqual(
            doc_ge99_num,
            actual_ge99_num,
            f"README >=99% module count {doc_ge99_num}/{doc_ge99_den} != coverage JSON actual {actual_ge99_num}/{len(prod_py_rel)}",
        )

    def _audit_readme_and_diagrams(
        self,
        readme_txt: str,
        diagram_dir: str,
        raw_manifest: dict,
        enforce_exact_coverage_baseline: bool = True,
        coverage_json: dict | None = None,
    ) -> None:
        """
        Strict programmatic verifier reconciling README.md and saved outputs/diagrams/*.svg
        against live codebase AST/statement counts, runtime module symbols, CSV datasets,
        BibTeX entries, CLI flags, saved SVG contents on disk, and CommonMark/GitHub/KaTeX math rendering rules.
        """
        import importlib
        import inspect
        import re
        import string
        import main as main_mod
        import script4_generate_pdf as s4
        from kingmaking import bibtex_db, readme_diagrams

        # 1. Verify every relative file link & heading anchor in README.md
        headings = re.findall(r"^#{1,6}\s+(.+)$", readme_txt, flags=re.MULTILINE)
        valid_anchors = set()
        for h in headings:
            slug = re.sub(r"[^\w\s-]", "", h.lower()).strip().replace(" ", "-")
            valid_anchors.add(f"#{slug}")

        md_links = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", readme_txt)
        self.assertGreaterEqual(len(md_links), 25)
        for target in md_links:
            t_clean = target.strip()
            if t_clean.startswith(("http://", "https://", "mailto:")):
                continue
            if t_clean.startswith("#"):
                self.assertIn(t_clean, valid_anchors, f"Broken README heading anchor: {t_clean}")
                continue
            rel_file = t_clean.split("#", 1)[0]
            abs_file = os.path.join(BASE_DIR, rel_file)
            self.assertTrue(os.path.exists(abs_file), f"Broken README file link: {rel_file}")
            if os.path.isfile(abs_file):
                self.assertGreater(os.path.getsize(abs_file), 0, f"Empty file linked in README: {rel_file}")

        # 2. Verify every CLI flag in main.py is documented in README.md
        parser = main_mod.build_arg_parser()
        cli_flags = [
            opt
            for act in parser._actions
            for opt in act.option_strings
            if opt.startswith("--") and opt != "--help"
        ]
        self.assertGreaterEqual(len(cli_flags), 25)
        for flag in cli_flags:
            self.assertIn(f"`{flag}`", readme_txt, f"CLI flag {flag} missing from README.md documentation!")

        # 2b. Runtime symbol resolution for every documented Python function & class in Section 6
        self.assertIn("## 6. File-by-File Interaction & Dataflow Reference", readme_txt)
        sec6_txt = readme_txt.split("## 6. File-by-File Interaction & Dataflow Reference", 1)[1].split("\n## 7.", 1)[0]
        resolved_sec6_symbols = []
        for s6_line in sec6_txt.splitlines():
            row_m = re.match(r"^\|\s*\[([^\]]+\.py)\]\(([^)]+\.py)\)\s*\|([^|]*)\|", s6_line)
            if not row_m:
                continue
            rel_py = row_m.group(2).strip()
            col_desc = row_m.group(3)
            if rel_py == "kingmaking/__init__.py":
                mod_name = "kingmaking"
            elif rel_py.startswith("kingmaking/"):
                mod_name = "kingmaking." + rel_py.split("/", 1)[1][:-3]
            else:
                mod_name = rel_py[:-3]
            live_mod = importlib.import_module(mod_name)
            live_mod_classes = [obj for _, obj in inspect.getmembers(live_mod, inspect.isclass)]
            for code_tok in re.findall(r"`([^`]+)`", col_desc):
                fn_m = re.match(r"^([A-Za-z_][A-Za-z0-9_.]*)\(\)$", code_tok)
                cls_m = re.match(r"^([A-Z][a-z][A-Za-z0-9]*)$", code_tok)
                if fn_m:
                    sym_nm = fn_m.group(1)
                    if "." in sym_nm:
                        ext_m_nm, ext_attr = sym_nm.rsplit(".", 1)
                        target_obj = getattr(importlib.import_module(ext_m_nm), ext_attr, None)
                    else:
                        target_obj = getattr(live_mod, sym_nm, None)
                        if target_obj is None:
                            for cls_obj in live_mod_classes:
                                if hasattr(cls_obj, sym_nm):
                                    target_obj = getattr(cls_obj, sym_nm)
                                    break
                    self.assertTrue(
                        target_obj is not None and callable(target_obj),
                        f"README Section 6 documents nonexistent/non-callable '{sym_nm}()' in {rel_py}!",
                    )
                    resolved_sec6_symbols.append((mod_name, sym_nm))
                elif cls_m and code_tok not in ("SymPy", "PyMuPDF", "Remark"):
                    sym_nm = cls_m.group(1)
                    target_obj = getattr(live_mod, sym_nm, None)
                    self.assertIsNotNone(
                        target_obj,
                        f"README Section 6 documents nonexistent class/symbol '{sym_nm}' in {rel_py}!",
                    )
                    resolved_sec6_symbols.append((mod_name, sym_nm))
        expected_sym_min = int(self.VERIFIED_COVERAGE_BASELINE["expected_sec6_runtime_symbols"])
        self.assertGreaterEqual(len(resolved_sec6_symbols), expected_sym_min)
        if enforce_exact_coverage_baseline:
            self.assertEqual(
                len(resolved_sec6_symbols),
                expected_sym_min,
                f"README Section 6 runtime symbol inventory {len(resolved_sec6_symbols)} != expected {expected_sym_min}!",
            )

        # 3. Verify live test-suite count & byte-for-byte parity of ALL THREE saved SVG files on disk
        n_test_suites = sum(1 for attr in dir(self.__class__) if attr.startswith("test_"))
        self.assertEqual(n_test_suites, 32)
        for expected_phrase in (
            f"{n_test_suites}-suite",
            f"{n_test_suites} Unit Suites",
            f"{n_test_suites} comprehensive test methods",
            f"The {n_test_suites} test suites",
        ):
            self.assertIn(expected_phrase, readme_txt)
        for stale_n in (25, 26, 27, 28, 29, 30, 31):
            self.assertNotIn(f"{stale_n}-suite", readme_txt)
            self.assertNotIn(f"The {stale_n} test suites", readme_txt)

        expected_svgs = {
            "pipeline_process_flow.svg": readme_diagrams.build_pipeline_process_flow_svg(),
            "architecture_tiers.svg": readme_diagrams.build_architecture_tiers_svg(),
            "code_to_pdf_sequence.svg": readme_diagrams.build_code_to_pdf_sequence_svg(),
        }
        self.assertIn(f"{n_test_suites} unittest suites", expected_svgs["pipeline_process_flow.svg"])
        self.assertIn(f"{n_test_suites} unittest suites", expected_svgs["architecture_tiers.svg"])
        for svg_fn, live_svg_txt in expected_svgs.items():
            disk_svg_path = os.path.join(diagram_dir, svg_fn)
            self.assertTrue(os.path.isfile(disk_svg_path), f"Missing saved diagram SVG: {disk_svg_path}")
            with open(disk_svg_path, "r", encoding="utf-8") as sf:
                disk_svg_txt = sf.read()
            self.assertEqual(
                disk_svg_txt,
                live_svg_txt,
                f"Saved SVG {svg_fn} on disk is stale/corrupted relative to live generator!",
            )

        # 4. Reconcile ALL documented dataset counts in README.md directly against live CSV datasets
        _, deals_aud = empirical.load_and_audit_frontier_deals()
        n_deals_live = int(deals_aud["n_deals"])
        n_single_live = int(deals_aud["n_verified_single_rounds"])
        n_quar_live = int(deals_aud["n_quarantined_multi_round"])
        n_pre_live = int(deals_aud["n_pre_technical_evidence"])
        n_pre_cos_live = int(deals_aud["n_distinct_companies_strict_pre_tech"])

        deal_total_tokens = (
            re.findall(r"\b(\d+)-record\s+(?:frontier\s+AI|pre-commercial)", readme_txt)
            + re.findall(r"\b(\d+)\s+(?:pre-commercial\s+)?frontier\s+AI\s+(?:financing\s+)?records", readme_txt)
        )
        self.assertGreaterEqual(len(deal_total_tokens), 4, "Expected >=4 total deal-count references in README.md")
        for tok in deal_total_tokens:
            self.assertEqual(int(tok), n_deals_live, f"README total deal count {tok} != live {n_deals_live}")
        url_ratio_tokens = re.findall(
            r"\b(\d+)/(\d+)\s+(?:open-access\s+(?:\*\*HTTP\s+200\*\*|HTTP-200)|HTTP-200)",
            readme_txt,
        )
        self.assertGreaterEqual(len(url_ratio_tokens), 3)
        for num_t, den_t in url_ratio_tokens:
            self.assertEqual((int(num_t), int(den_t)), (n_deals_live, n_deals_live))
        single_tokens = re.findall(
            r"(?:Overlays\s+(\d+)\s+verified\s+single-round|(\d+)\s+verified\s+`single_round=True`|`(\d+)`\s+verified\s+single\s+rounds|\((\d+)\s+single\s+rounds)",
            readme_txt,
        )
        flat_single = [int(x) for grp in single_tokens for x in grp if x]
        self.assertGreaterEqual(len(flat_single), 4)
        for v_s in flat_single:
            self.assertEqual(v_s, n_single_live)
        quar_tokens = re.findall(
            r"(?:quarantining\s+(\d+)\s+combined|(\d+)\s+quarantined\s+`single_round=False`|`(\d+)`\s+quarantined\s+multi-round|\+\s+(\d+)\s+quarantined)",
            readme_txt,
        )
        flat_quar = [int(x) for grp in quar_tokens for x in grp if x]
        self.assertGreaterEqual(len(flat_quar), 4)
        for v_q in flat_quar:
            self.assertEqual(v_q, n_quar_live)
        pre_pairs = re.findall(
            r"separating\s+(\d+)\s+strict\s+pre-technical-evidence\s+rounds\s+across\s+(\d+)\s+companies",
            readme_txt,
        )
        self.assertEqual(pre_pairs, [(str(n_pre_live), str(n_pre_cos_live))])

        bdf_nvca = empirical.load_and_validate_historical_nvca_brackets()
        obs_nvca = pd.read_csv(empirical.NVCA_OBSERVED_CSV_PATH)
        syn_nvca = pd.read_csv(empirical.NVCA_BENCHMARKS_CSV_PATH)
        n_nvca_vintages = int(len(bdf_nvca))
        num_obs_cols = [
            c for c in bdf_nvca.columns if c != "year" and pd.api.types.is_numeric_dtype(bdf_nvca[c])
        ]
        n_nvca_cells = int(n_nvca_vintages * len(num_obs_cols))
        n_obs_moments = int(len(obs_nvca))
        n_syn_bench = int(len(syn_nvca))

        nvca_yr_tokens = (
            re.findall(r"\b(\d+)-year\s+(?:chronologically\s+sorted|row-order-invariant)", readme_txt)
            + re.findall(r"\b(\d+)\s+official\s+NVCA\s+2026\s+Yearbook\s+annual\s+(?:vintages|medians)", readme_txt)
        )
        self.assertGreaterEqual(len(nvca_yr_tokens), 4, "Expected >=4 NVCA 11-vintage references in README.md")
        for tok in nvca_yr_tokens:
            self.assertEqual(int(tok), n_nvca_vintages, f"README NVCA vintage count {tok} != live {n_nvca_vintages}")
        nvca_cell_tokens = re.findall(r"\b(\d+)(?:\s+source-verified\s+numerical\s+cells|-cell\s+Yearbook)", readme_txt)
        self.assertGreaterEqual(len(nvca_cell_tokens), 2)
        for tok in nvca_cell_tokens:
            self.assertEqual(int(tok), n_nvca_cells)
        obs_toks = re.findall(r"\b(\d+)\s+(?:versioned,\s+cell-guarded\s+empirical|published\s+empirical)\s+NVCA", readme_txt)
        self.assertGreaterEqual(len(obs_toks), 2)
        for tok in obs_toks:
            self.assertEqual(int(tok), n_obs_moments)
        syn_toks = re.findall(
            r"\b(\d+)\s+(?:official\s+NVCA\s+2026\s+Yearbook\s+annual\s+fund\s+counts|synthetic\s+historical\s+VC)",
            readme_txt,
        )
        self.assertGreaterEqual(len(syn_toks), 2)
        for tok in syn_toks:
            self.assertEqual(int(tok), n_syn_bench)

        # 5. Reconcile ALL coverage percentages & statement totals against live production Python AST/parser
        cov_pct_matches = re.findall(
            r"`?(\d+\.\d+)%`?\s*(?:`coverage\.py`\s*)?(?:statement\s+coverage|cov\))",
            readme_txt,
        )
        self.assertGreaterEqual(len(cov_pct_matches), 4, "Expected >=4 coverage percentage tokens in README.md")
        self.assertEqual(len(set(cov_pct_matches)), 1, f"Inconsistent coverage percentages in README.md: {cov_pct_matches}")
        doc_cov_pct = float(cov_pct_matches[0])
        self.assertGreaterEqual(doc_cov_pct, 97.0)
        self.assertLessEqual(doc_cov_pct, 100.0)

        stmt_pair_matches = re.findall(r"`([\d,]+)\s*/\s*([\d,]+)`\s*statements", readme_txt)
        self.assertGreaterEqual(len(stmt_pair_matches), 2)
        self.assertEqual(len(set(stmt_pair_matches)), 1)
        doc_cov_hit = int(stmt_pair_matches[0][0].replace(",", ""))
        doc_cov_tot = int(stmt_pair_matches[0][1].replace(",", ""))
        self.assertEqual(
            round(100.0 * float(doc_cov_hit) / float(doc_cov_tot), 1),
            doc_cov_pct,
            f"README coverage percentage {doc_cov_pct}% does not match ratio {doc_cov_hit}/{doc_cov_tot}!",
        )
        self.assertIn(f"({cov_pct_matches[0]}% cov)", expected_svgs["architecture_tiers.svg"])
        if enforce_exact_coverage_baseline:
            self.assertEqual(
                doc_cov_hit,
                int(self.VERIFIED_COVERAGE_BASELINE["covered_statements"]),
                f"README covered statement count {doc_cov_hit} != verified baseline {self.VERIFIED_COVERAGE_BASELINE['covered_statements']}!",
            )
            self.assertEqual(
                doc_cov_tot,
                int(self.VERIFIED_COVERAGE_BASELINE["total_statements"]),
                f"README total statement count {doc_cov_tot} != verified baseline {self.VERIFIED_COVERAGE_BASELINE['total_statements']}!",
            )
            self.assertEqual(
                doc_cov_pct,
                float(self.VERIFIED_COVERAGE_BASELINE["percent_covered_1dp"]),
                f"README coverage percentage {doc_cov_pct}% != verified baseline {self.VERIFIED_COVERAGE_BASELINE['percent_covered_1dp']}%!",
            )
        prov_files = main_mod.compute_source_code_provenance()["source_file_sha256"]
        prod_py_rel = sorted(k for k in prov_files if k.endswith(".py") and k != "test_replication.py")
        py_cnt_matches = re.findall(r"all\s+(\d+)\s+Python\s+files", readme_txt)
        self.assertGreaterEqual(len(py_cnt_matches), 2)
        for p_tok in py_cnt_matches:
            self.assertEqual(int(p_tok), len(prod_py_rel))

        high_cov_pairs = re.findall(
            r"`?(\d+)\s*(?:/|\s+of\s+)\s*(\d+)`?\s*files\s+at\s+`?99%[–-]100%`?",
            readme_txt,
        )
        self.assertGreaterEqual(len(high_cov_pairs), 2, "Expected >=2 high-coverage (>=99%) module claims in README.md")
        self.assertEqual(len(set(high_cov_pairs)), 1, f"Inconsistent >=99% module counts in README.md: {high_cov_pairs}")
        doc_ge99_num = int(high_cov_pairs[0][0])
        doc_ge99_den = int(high_cov_pairs[0][1])
        self.assertEqual(doc_ge99_den, len(prod_py_rel))
        self.assertGreaterEqual(doc_ge99_num, 0)
        self.assertLessEqual(doc_ge99_num, doc_ge99_den)
        if enforce_exact_coverage_baseline:
            self.assertEqual(
                doc_ge99_num,
                int(self.VERIFIED_COVERAGE_BASELINE["high_cov_ge99_modules"]),
                f"README >=99% module count {doc_ge99_num}/{doc_ge99_den} != verified baseline "
                f"{self.VERIFIED_COVERAGE_BASELINE['high_cov_ge99_modules']}/{len(prod_py_rel)}!",
            )

        cov_json_env = os.environ.get("KINGMAKING_COVERAGE_JSON", "").strip()
        if coverage_json is not None:
            self._reconcile_readme_coverage_json(readme_txt, coverage_json)
        elif cov_json_env:
            self.assertTrue(
                os.path.isfile(cov_json_env),
                f"KINGMAKING_COVERAGE_JSON points to nonexistent coverage JSON file: {cov_json_env!r}",
            )
            with open(cov_json_env, "r", encoding="utf-8") as cjf:
                self._reconcile_readme_coverage_json(readme_txt, json.load(cjf))
        try:
            import coverage as _cov_pkg
        except ImportError:
            _cov_pkg = None
        if _cov_pkg is not None:
            cov_analyzer = _cov_pkg.Coverage.current() or _cov_pkg.Coverage(data_file=None)
            live_stmt_tot = sum(
                len(cov_analyzer.analysis2(os.path.join(BASE_DIR, rp))[1]) for rp in prod_py_rel
            )
            # Under python -O (__debug__ is False), CPython retains `if not __debug__:` (+1 statement in main.py).
            expected_doc_stmt_tot = live_stmt_tot if __debug__ else (live_stmt_tot - 1)
            self.assertEqual(
                doc_cov_tot,
                expected_doc_stmt_tot,
                f"README statement total {doc_cov_tot} != live coverage.py analysis2 total {expected_doc_stmt_tot}!",
            )

        # 6. Verify BibTeX count, citation integrity, Jang-Kaplan NBER title, and Gompers Table 4 reference
        bib_txt = bibtex_db.build_references_bib()
        bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_txt))
        self.assertEqual(len(bib_keys), 56)
        self.assertIn("56-entry", readme_txt)
        self.assertIn("Venture Capital Start-up Selection", bib_txt)
        self.assertNotIn("Evidence} from Sourced Deals", bib_txt)
        all_report_tex = "\n".join([
            s4.build_main_report_tex(),
            s4.build_macros_tex(raw_manifest),
            s4.build_table1_tex(raw_manifest),
            s4.build_table_BI_tex(raw_manifest),
            s4.build_table_wtm_tex(raw_manifest),
            s4.build_table_sec4_tex(raw_manifest),
            s4.build_table_policy_tex(raw_manifest),
            s4.build_table_sec7_tex(raw_manifest),
            s4.build_table_audit_tex(raw_manifest),
            s4.build_table_D1_topologies_tex(raw_manifest),
            s4.build_table_D2_shapley_tex(raw_manifest),
            s4.build_table_D3_nvca_bootstrap_tex(raw_manifest),
            s4.build_table_D4_distributional_robustness_tex(raw_manifest),
            s4.build_table_D5_dispersion_sensitivity_tex(raw_manifest),
            s4.build_table_D6_parameter_substantiation_tex(raw_manifest),
        ])
        self.assertIn("Tab.~4", all_report_tex)
        self.assertNotIn("Tab.~3", all_report_tex)
        cited_groups = re.findall(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\]){0,2}\{([^}]+)\}", all_report_tex)
        self.assertGreaterEqual(len(cited_groups), 15)
        for grp in cited_groups:
            for ck in grp.split(","):
                ck_s = ck.strip()
                if ck_s and ck_s != "*":
                    self.assertIn(ck_s, bib_keys, f"Citation key {ck_s!r} in LaTeX report missing from bibtex_db.py!")

        if raw_manifest.get("build_metadata", {}).get("pdf_build_mode") == "latex" and raw_manifest.get("is_paper_model_params"):
            import fitz

            with fitz.open(s4.FINAL_PDF_PATH) as doc:
                n_pdf_pages = len(doc)
            self.assertGreaterEqual(n_pdf_pages, 37)
            pdf_page_toks = re.findall(r"\b(\d+)-[pP]age\b", readme_txt)
            self.assertGreaterEqual(len(pdf_page_toks), 5)
            for p_tk in pdf_page_toks:
                self.assertEqual(int(p_tk), n_pdf_pages, f"README page count {p_tk}-page != live PDF {n_pdf_pages} pages")
            for svg_nm, svg_body in expected_svgs.items():
                for svg_ptk in re.findall(r"\b(\d+)-[pP]age\b", svg_body):
                    self.assertEqual(
                        int(svg_ptk),
                        n_pdf_pages,
                        f"Diagram {svg_nm} page count {svg_ptk}-page != live PDF {n_pdf_pages} pages",
                    )

        # 7. Enforce GitHub (cmark-gfm + MathJax) & KaTeX Markdown math rendering invariants across README.md
        def _assert_clean_readme_tex(expr: str, loc: str) -> None:
            self.assertTrue(bool(expr), f"Empty math block at {loc}")
            self.assertFalse(expr[0].isspace() or expr[-1].isspace(), f"Whitespace-padded math at {loc}: {expr!r}")
            self.assertNotIn("*", expr, f"Literal '*' inside math breaks Markdown emphasis at {loc}: {expr!r}")
            self.assertNotIn("|", expr, f"Literal '|' inside math breaks GFM tables at {loc}: {expr!r}")
            self.assertNotIn("$", expr, f"Dollar sign inside math breaks delimiter pairing at {loc}: {expr!r}")
            self.assertIsNone(
                re.search(r"\\([^A-Za-z])", expr),
                f"Backslash-escaped punctuation inside math breaks CommonMark/TeX at {loc}: {expr!r}",
            )
            self.assertIsNone(
                re.search(r"<[^\s]", expr),
                f"Unspaced '<' inside math risks HTML-tag parsing at {loc}: {expr!r}",
            )
            depth = 0
            for j, ec in enumerate(expr):
                if ec == "{":
                    depth += 1
                elif ec == "}":
                    depth -= 1
                    self.assertGreaterEqual(depth, 0, f"Unbalanced closing brace at {loc}: {expr!r}")
                elif ec == "_":
                    prev_c = expr[j - 1] if j > 0 else " "
                    next_c = expr[j + 1] if j + 1 < len(expr) else " "
                    if prev_c.isspace() or prev_c in string.punctuation:
                        self.assertTrue(
                            prev_c == " " and next_c == " ",
                            f"Emphasis-prone '_' at {loc} ({prev_c!r}_{next_c!r}); wrap with spaces ' _ ': {expr!r}",
                        )
            self.assertEqual(depth, 0, f"Unbalanced braces in math at {loc}: {expr!r}")

        in_fence = False
        in_display = False
        display_buf = []
        display_start = 0
        validated_math_spans = 0
        for line_no, raw_line in enumerate(readme_txt.splitlines(), 1):
            stripped_line = raw_line.strip()
            if stripped_line.startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            if stripped_line == "$$":
                if not in_display:
                    in_display = True
                    display_buf = []
                    display_start = line_no
                else:
                    in_display = False
                    validated_math_spans += 1
                    _assert_clean_readme_tex(
                        " ".join(x.strip() for x in display_buf).strip(),
                        f"README.md:L{display_start}",
                    )
                continue
            if in_display:
                display_buf.append(raw_line)
                continue
            for code_m in re.finditer(r"`([^`]+)`", raw_line):
                self.assertNotIn(
                    "\\$",
                    code_m.group(1),
                    f"Literal '\\$' inside inline code span at README.md:L{line_no}: {code_m.group(0)}",
                )
            masked_line = re.sub(r"`[^`]+`", lambda m: "C" * len(m.group(0)), raw_line)
            self.assertNotIn("$$", masked_line, f"Single-line '$$' display math at README.md:L{line_no}")
            for bold_m in re.finditer(r"\*\*([^*]+)\*\*", masked_line):
                self.assertNotIn(
                    "$",
                    bold_m.group(1),
                    f"Inline math nested inside '**...**' bold span at README.md:L{line_no}: {bold_m.group(0)}",
                )
            idx_c = 0
            n_chars = len(masked_line)
            in_inline_math = False
            math_buf = []
            while idx_c < n_chars:
                ch = masked_line[idx_c]
                if not in_inline_math:
                    if ch == "\\" and idx_c + 1 < n_chars and masked_line[idx_c + 1] == "$":
                        idx_c += 2
                        continue
                    if ch == "$":
                        if idx_c > 0:
                            self.assertFalse(
                                masked_line[idx_c - 1].isalnum() or masked_line[idx_c - 1] in ("*", "_", "$", "`"),
                                f"Invalid char before opening '$' at README.md:L{line_no}",
                            )
                        in_inline_math = True
                        math_buf = []
                        idx_c += 1
                        continue
                    idx_c += 1
                else:
                    self.assertFalse(
                        ch == "\\" and idx_c + 1 < n_chars and masked_line[idx_c + 1] == "$",
                        f"Escaped '\\$' inside inline math at README.md:L{line_no}",
                    )
                    if ch == "$":
                        expr_str = "".join(math_buf)
                        validated_math_spans += 1
                        _assert_clean_readme_tex(expr_str, f"README.md:L{line_no}")
                        if idx_c + 1 < n_chars:
                            self.assertFalse(
                                masked_line[idx_c + 1].isalnum() or masked_line[idx_c + 1] in ("*", "_", "$", "`"),
                                f"Invalid char after closing '$' at README.md:L{line_no}: ${expr_str}$",
                            )
                        in_inline_math = False
                        idx_c += 1
                        continue
                    math_buf.append(ch)
                    idx_c += 1
            self.assertFalse(in_inline_math, f"Unclosed '$' inline math span at README.md:L{line_no}")
        self.assertFalse(in_fence, "Unclosed fenced code block in README.md")
        self.assertFalse(in_display, "Unclosed '$$' display math block in README.md")
        expected_math_min = int(self.VERIFIED_COVERAGE_BASELINE["expected_readme_math_spans"])
        self.assertGreaterEqual(validated_math_spans, expected_math_min)
        if enforce_exact_coverage_baseline:
            self.assertEqual(
                validated_math_spans,
                expected_math_min,
                f"README mathematical span inventory {validated_math_spans} != expected {expected_math_min}!",
            )

    def test_readme_completeness_links_cli_flags_and_counts_accuracy(self):
        """
        Programmatically audits README.md and saved outputs/diagrams/*.svg against live CSV datasets,
        coverage.py statement totals, BibTeX entries, CLI flags, and GFM/KaTeX math rendering invariants.
        """
        readme_path = os.path.join(BASE_DIR, "README.md")
        self.assertTrue(os.path.isfile(readme_path))
        with open(readme_path, "r", encoding="utf-8") as rf:
            readme_txt = rf.read()
        raw_manifest = core.load_results_manifest(core.RESULTS_JSON_PATH)
        self._audit_readme_and_diagrams(
            readme_txt,
            os.path.join(BASE_DIR, "outputs", "diagrams"),
            raw_manifest,
        )

    def test_round17_independent_audit_fixes(self):
        """
        Round 17 Audit Regression Suite:
          1. P1: Exact analytical & domain-aware numerical log-elasticities across all boundary probes
                 (alpha=1.01, rho=0.99/phi=0.005, psi_pilot=0.99, r_risk=0.98 -> +1.729) + JS parity.
          2. P1: Analytical inverse-survival Weibull/Lognormal/Pareto/Truncated-Pareto thresholds down
                 to sub-$1m ($6,561, $325,428, $870,438 at n_ref=1, rho=0.22/0.25/0.27).
          3. P1: Standardized Python/JS half-up funded-project rounding parity (M=25, 10% -> 3/25 = 12%,
                 15.33% unfunded) + realized funded proportion reporting.
          4. P2: Frozen-2021 out-of-sample 2022-2025 forward distribution validation, Jang-Kaplan (2025)
                 NBER WP 33483 title & Gompers et al. (2020) Table 4 reference, and Sakana AI FX sensitivity.
          5. P2/P3: Controlled negative mutation tests rejecting corrupted README counts/coverage/math &
                 obsolete SVGs on disk, plus unavailable-Git archive vs. clean-Git checkout provenance.
        """
        import copy
        import math
        from unittest import mock
        import main as main_mod
        import script4_generate_pdf as s4

        # 1. All four Table DVI boundary configurations succeed and r_risk=0.98 gives ~ +1.729 (not 0.0!)
        for b_kw in (
            dict(mode="scenario", alpha=1.01),
            dict(mode="scenario", rho=0.99, phi=0.005),
            dict(mode="scenario", psi_pilot=0.99),
            dict(mode="scenario", r_risk=0.98),
        ):
            b_cfg = KingmakingConfig(**b_kw)
            sub_res = empirical.substantiate_economic_calibration_parameters(cfg=b_cfg)
            el_map = {r["parameter"]: float(r["local_log_elasticity"]) for r in sub_res["parameter_substantiation_rows"]}
            for pv in el_map.values():
                self.assertTrue(math.isfinite(pv))
            self.assertAlmostEqual(
                el_map["alpha"],
                -math.log(b_cfg.n_ref * b_cfg.rho) / b_cfg.alpha,
                places=12,
            )
            if "r_risk" in b_kw:
                self.assertAlmostEqual(el_map["r_risk"], 1.7285, places=3)

        # 2. Sub-$1m analytical Weibull inverse-survival roots & 2021->2022-2025 forward OOS validation
        bdf = empirical.load_and_validate_historical_nvca_brackets()
        _, obs_lu = empirical.load_and_validate_nvca_observed_moments()
        r25_br = bdf[bdf["year"] == 2025].iloc[0]
        r25_obs = obs_lu["2025"]
        tot25_m = float(r25_obs["total_commitments_usd_bn"]) * 1000.0
        n25 = int(r25_obs["total_funds"])
        k25 = int(r25_obs["top_k_count"])
        s25 = float(r25_obs["top_k_capital_share"])
        a25 = float(core.pareto_alpha_from_top_share(k25 / n25, s25))
        mu25 = tot25_m / n25
        km25 = mu25 * (1.0 - 1.0 / a25)
        med_p25 = km25 * (2.0 ** (1.0 / a25))
        from scipy import stats as sp_stats
        sig25 = float(sp_stats.norm.ppf(s25) - sp_stats.norm.ppf(k25 / n25))
        med_l25 = mu25 * math.exp(-0.5 * sig25 * sig25)
        mu_l25 = math.log(med_l25)

        expected_weibull_fstar_usd = {
            0.10: None,
            0.22: 6561.12,
            0.25: 325428.35,
            0.27: 870437.98,
            0.28: 1246348.32,
        }
        out_alt = None
        for rh_probe, exp_usd in expected_weibull_fstar_usd.items():
            out_alt = empirical.fit_alternative_2025_fund_distributions(
                r25_br, tot25_m, n25, k25, s25, a25, km25, med_p25, mu_l25, sig25, med_l25,
                rho=rh_probe, n_ref=1.0, F_ref=100.0,
            )
            fs_w_m = out_alt["families"]["weibull"]["F_star_solo_ref_anchored_usd_m"]
            if exp_usd is None:
                self.assertIsNone(fs_w_m)
            else:
                self.assertIsNotNone(fs_w_m)
                self.assertAlmostEqual(fs_w_m * 1e6, exp_usd, delta=1.0)

        fwd_oos = out_alt["forward_2021_to_2025_three_family_validation"]
        self.assertEqual(fwd_oos["excluded_family"], "upper_truncated_pareto")
        self.assertEqual(fwd_oos["best_median_mae_family"], "weibull")
        self.assertEqual(fwd_oos["best_capital_share_mae_family"], "weibull")
        self.assertEqual(fwd_oos["best_6bracket_kl_family"], "weibull")
        f_by = fwd_oos["by_family"]
        self.assertAlmostEqual(f_by["full_pareto"]["median_mae_usd_m"], 38.63, places=2)
        self.assertAlmostEqual(f_by["lognormal"]["median_mae_usd_m"], 15.63, places=2)
        self.assertAlmostEqual(f_by["weibull"]["median_mae_usd_m"], 4.20, places=2)
        self.assertAlmostEqual(f_by["full_pareto"]["capital_share_mae_pp"], 37.31, places=2)
        self.assertAlmostEqual(f_by["lognormal"]["capital_share_mae_pp"], 23.74, places=2)
        self.assertAlmostEqual(f_by["weibull"]["capital_share_mae_pp"], 14.16, places=2)
        self.assertAlmostEqual(f_by["full_pareto"]["mean_6bracket_kl_divergence"], 0.5116, places=4)
        self.assertAlmostEqual(f_by["lognormal"]["mean_6bracket_kl_divergence"], 0.2093, places=4)
        self.assertAlmostEqual(f_by["weibull"]["mean_6bracket_kl_divergence"], 0.1123, places=4)
        self.assertAlmostEqual(f_by["full_pareto"]["predicted_2025_top10_share_pct"], 19.56, places=2)
        self.assertAlmostEqual(f_by["lognormal"]["predicted_2025_top10_share_pct"], 22.91, places=2)
        self.assertAlmostEqual(f_by["weibull"]["predicted_2025_top10_share_pct"], 24.80, places=2)

        # 3. Python-JS parity on M=25 half-up rounding (25 * 0.10 = 2.5 -> 3 funded -> 15.33% unfunded) & r_risk=0.98
        cfg_m25 = KingmakingConfig(mode="scenario", M_candidates=25, m_funded=2, r_risk=0.98)
        sub_m25 = empirical.substantiate_economic_calibration_parameters(cfg=cfg_m25)
        rows_m25 = {r["parameter"]: r for r in sub_m25["parameter_substantiation_rows"]}
        m_row_25 = rows_m25["m_over_M"]
        self.assertEqual(m_row_25["funded_counts_at_range_bounds"], [1, 3])
        self.assertEqual(m_row_25["realized_funded_shares_at_range_bounds"], [0.04, 0.12])
        # Verify M=25, r_risk=0 in Python & JS both give 15.33% (NOT 25.55%) at 10% selection rate
        cfg_m25_r0 = KingmakingConfig(mode="scenario", M_candidates=25, m_funded=2, r_risk=0.0)
        sub_m25_r0 = empirical.substantiate_economic_calibration_parameters(cfg=cfg_m25_r0)
        m_row_25_r0 = {r["parameter"]: r for r in sub_m25_r0["parameter_substantiation_rows"]}["m_over_M"]
        self.assertAlmostEqual(m_row_25_r0["target_at_range_bounds"][1], 15.33, places=2)

        node_bin = shutil.which("node")
        if node_bin:
            base_m = copy.deepcopy(core.load_results_manifest(core.RESULTS_JSON_PATH))
            base_m["mode"] = "scenario"
            base_m["active_config"] = cfg_m25_r0.to_dict()
            tpl_path = os.path.join(BASE_DIR, "kingmaking", "simulator_template.html")
            sim_m25_html = s4.build_simulator_html(base_m, tpl_path)
            with tempfile.TemporaryDirectory() as td_js:
                hp = os.path.join(td_js, "sim_r17.html")
                with open(hp, "w", encoding="utf-8") as hf:
                    hf.write(sim_m25_html)
                js_probe = f"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync({json.dumps(hp)}, "utf8");
const script = html.match(/<script>([\\s\\S]*?)<\\/script>/)[1];
const elements = new Map();
function makeEl(id, initProps = {{}}) {{
  const el = Object.assign({{
    id, value: "1.25", min: "", max: "", step: "", innerHTML: "", textContent: "",
    style: {{ setProperty(){{}} }}, dataset: {{}},
    setAttribute(k, v){{ this[k] = String(v); }}, getAttribute(k){{ return this[k] || ""; }},
    appendChild(){{}}, remove(){{}},
    classList: {{ toggle(){{}}, add(){{}}, remove(){{}}, contains(){{ return false; }} }},
    addEventListener(){{}}, querySelector(){{ return makeEl("c"); }}, querySelectorAll(){{ return []; }},
    getBoundingClientRect(){{ return {{ width: 640, height: 320, left: 0, top: 0 }}; }}
  }}, initProps);
  elements.set(id, el);
  return el;
}}
for (const [id, defVal] of [["sl-F","3.0"],["sl-alpha","1.25"],["sl-rho0","0.20"],["sl-phi","0.30"],["sl-r","0.00"],["sl-piy","0.25"],["sl-delta","0.50"],["sl-nref","100"]]) {{
  const m = html.match(new RegExp('<input id="' + id + '"[^>]*value="([^"]+)"'));
  makeEl(id, {{ min: "0.01", max: "250", step: "any", value: m ? m[1] : defVal }});
}}
const ctx = {{
  console, HTMLElement: function(){{}}, Math, Number, String, Boolean, Array, Object, JSON,
  RegExp, Error, Set, Map, Float64Array, parseFloat, parseInt, isNaN, isFinite,
  setTimeout: (fn)=>fn(), clearTimeout(){{}}, requestAnimationFrame: (fn)=>fn(),
  navigator: {{ clipboard: {{ writeText: async()=>{{}} }} }},
  window: {{ addEventListener(){{}}, innerWidth: 1440 }},
  document: {{
    createElement: (t) => makeEl(t), createElementNS: (_, t) => makeEl(t),
    getElementById: (id) => elements.get(id) || makeEl(id),
    querySelector: (s) => makeEl(s), querySelectorAll(){{ return []; }}, addEventListener(){{}}
  }}
}};
ctx.window.document = ctx.document;
ctx.globalThis = ctx;
vm.createContext(ctx);
vm.runInContext(script, ctx);
process.stdout.write(elements.get("tbody-table-dvi").innerHTML);
"""
                proc = subprocess.run([node_bin, "-e", js_probe], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, f"Node Round-17 probe failed: {proc.stderr}")
                dvi_html = proc.stdout
                self.assertIn("25.55 [45.76, 15.33]", dvi_html)
                self.assertNotIn("25.55]", dvi_html)
                self.assertIn("Table 4", dvi_html)
                self.assertNotIn("Table 3", dvi_html)
                self.assertIn("0.08 [0.04, 0.12]", dvi_html)

        # 4. Sakana AI 3-convention FX sensitivity & archive vs. Git checkout provenance separation
        _, deals_aud = empirical.load_and_audit_frontier_deals()
        sak_fx = deals_aud["sakana_ai_fx_conversion_sensitivity"]
        self.assertTrue(sak_fx["full_sample_median_invariant"])
        self.assertTrue(sak_fx["strict_pre_tech_median_invariant"])
        self.assertTrue(sak_fx["above_F_star_count_invariant"])
        first_meds = [round(c["first_round_per_company_median_usd_m"], 2) for c in sak_fx["conventions"]]
        self.assertEqual(first_meds, [200.0, 211.61, 214.0])

        with tempfile.TemporaryDirectory() as no_git_dir:
            gp_arch = main_mod.get_git_provenance(repo_dir=no_git_dir)
            self.assertFalse(gp_arch["git_available"])
            self.assertEqual(gp_arch["git_revision"], "unavailable")
            self.assertIsNone(gp_arch["git_dirty"])
            self.assertIsNone(gp_arch["source_git_dirty"])
            self.assertEqual(gp_arch["git_status_state"], "unavailable_no_git_metadata")

        with mock.patch("main.subprocess.check_output", side_effect=FileNotFoundError("no git")):
            gp_nogit_bin = main_mod.get_git_provenance()
            self.assertFalse(gp_nogit_bin["git_available"])
            self.assertIsNone(gp_nogit_bin["source_git_dirty"])

        # 5. Controlled negative mutation tests on README.md and saved outputs/diagrams/*.svg
        with open(os.path.join(BASE_DIR, "README.md"), "r", encoding="utf-8") as rf:
            valid_readme = rf.read()
        raw_m = core.load_results_manifest(core.RESULTS_JSON_PATH)
        live_diag_dir = os.path.join(BASE_DIR, "outputs", "diagrams")

        # Mutation A: 17 financing observations -> 97
        mut_deals = valid_readme.replace("17 frontier AI records", "97 frontier AI records", 1)
        self.assertNotEqual(mut_deals, valid_readme)
        with self.assertRaises(AssertionError):
            self._audit_readme_and_diagrams(mut_deals, live_diag_dir, raw_m)

        # Mutation B: 11 NVCA vintages -> 111
        mut_nvca = valid_readme.replace("11 official NVCA 2026 Yearbook annual vintages", "111 official NVCA 2026 Yearbook annual vintages", 1)
        self.assertNotEqual(mut_nvca, valid_readme)
        with self.assertRaises(AssertionError):
            self._audit_readme_and_diagrams(mut_nvca, live_diag_dir, raw_m)

        # Mutation C: Coverage percentage -> 11.3%
        import re as _re
        mut_cov = _re.sub(r"\d+\.\d+%(?=`?\s*`coverage\.py`\s*statement\s+coverage)", "11.3%", valid_readme, count=1)
        self.assertNotEqual(mut_cov, valid_readme)
        with self.assertRaises(AssertionError):
            self._audit_readme_and_diagrams(mut_cov, live_diag_dir, raw_m)

        # Mutation D: Replace saved SVGs on disk with obsolete diagrams
        with tempfile.TemporaryDirectory() as bad_svg_dir:
            for fn_s in ("pipeline_process_flow.svg", "architecture_tiers.svg", "code_to_pdf_sequence.svg"):
                with open(os.path.join(bad_svg_dir, fn_s), "w", encoding="utf-8") as sf:
                    sf.write('<svg xmlns="http://www.w3.org/2000/svg"><text>obsolete</text></svg>\n')
            with self.assertRaises(AssertionError):
                self._audit_readme_and_diagrams(valid_readme, bad_svg_dir, raw_m)

        # Mutation E: Broken Markdown equation ($F^*(\alpha, \rho)$)
        mut_math = valid_readme.replace("$F^{\\ast}(\\alpha, \\rho)$", "$F^*(\\alpha, \\rho)$", 1)
        self.assertNotEqual(mut_math, valid_readme)
        with self.assertRaises(AssertionError):
            self._audit_readme_and_diagrams(mut_math, live_diag_dir, raw_m)

    def test_round18_independent_audit_fixes(self):
        """
        Round 18 Audit Regression Suite:
          1. P1: 96-point outer + 20-point Genz BVN JavaScript quadrature parity (< 0.001 pp max diff
                 vs. Python exact_prob_winner_funded across all 4 auditor reproducers + 64-point extreme
                 parameter grid, including r=0.98, alpha=1.01, m=5 and m=10).
          2. P1: Git provenance rejection of unrelated parent Git repositories (including gitignored
                 archive subdirectories) and incomplete HEAD trees via disposable Git fixtures, ensuring
                 identical statement coverage in Git checkouts and .git-less source archives.
          3. P2: None / 'N/A' marking of infeasible sensitivity bounds (rho=0.99, phi=0.005 -> [None, None],
                 rho=0.70, phi=0.10 -> [0.85, None]) across Python, LaTeX Table DVI, and JS simulator.
          4. P2: Custom CSV & DataFrame propagation through fit_alternative_2025_fund_distributions(),
                 evaluate_historical_nvca_distributions_2015_2024(), estimate_historical_nvca_trajectory(),
                 and run_independent_empirical_diagnostics() without reloading default CSVs.
          5. P2: Dynamic applicable family counts (0, 1, 2, 3, and 4 positive 2025 thresholds) in PDF
                 Table DIV notes and live HTML simulator.
          6. P2: Consistent 4-field Git/SHA-256 provenance across replication_results.json,
                 kingmaking_simulator.html MANIFEST.provenance, and PDF /Info Keywords metadata, plus
                 negative README mutations for nonexistent runtime symbols and tampered coverage counts.
        """
        import copy
        import math
        import re as _re
        import shutil
        import subprocess
        from unittest import mock
        import fitz
        import main as main_mod
        import script4_generate_pdf as s4
        from kingmaking import quadrature

        raw_manifest = core.load_results_manifest(core.RESULTS_JSON_PATH)
        tpl_path = os.path.join(BASE_DIR, "kingmaking", "simulator_template.html")

        # 1. P1: Browser/Node JS vs. Python 96-point quadrature parity across full parameter domain
        auditor_and_extreme_grid = [
            # 4 exact Round-17 auditor reproducers (evaluated at F = $1,000m)
            ("Baseline, 5 slots", dict(alpha=1.25, rho=0.20, n_ref=100.0, pi_y=0.25, pi_p=1.0, r_risk=0.00, m=5, M=100)),
            ("Risk 0.88, 10 slots", dict(alpha=1.25, rho=0.20, n_ref=100.0, pi_y=0.25, pi_p=1.0, r_risk=0.88, m=10, M=100)),
            ("Risk 0.98, a 1.01, 5 slots", dict(alpha=1.01, rho=0.20, n_ref=100.0, pi_y=0.25, pi_p=1.0, r_risk=0.98, m=5, M=100)),
            ("Risk 0.98, a 1.01, 10 slots", dict(alpha=1.01, rho=0.20, n_ref=100.0, pi_y=0.25, pi_p=1.0, r_risk=0.98, m=10, M=100)),
        ]
        for a_g in (1.005, 1.05, 1.25, 1.80, 2.50):
            for r_g in (0.0, 0.50, 0.92, 0.995):
                for m_g, M_g in ((1, 25), (5, 100), (18, 40)):
                    auditor_and_extreme_grid.append(
                        (
                            f"Grid a={a_g},r={r_g},m={m_g}/{M_g}",
                            dict(alpha=a_g, rho=0.20, n_ref=100.0, pi_y=0.25, pi_p=1.0, r_risk=r_g, m=m_g, M=M_g),
                        )
                    )
        # Also include large-M / large-m Lentz continued-fraction branch (M=250, m=80) & high-Pi direct GL20 branch (Pi > 25)
        auditor_and_extreme_grid.extend([
            ("Large M=250, m=80, r=0.95", dict(alpha=1.10, rho=0.20, n_ref=100.0, pi_y=0.15, pi_p=1.0, r_risk=0.95, m=80, M=250)),
            ("High Pi>25, m=5, M=100", dict(alpha=1.25, rho=0.05, n_ref=200.0, pi_y=0.10, pi_p=5.0, r_risk=0.00, m=5, M=100)),
            ("High Pi>25, m=30, M=200", dict(alpha=1.20, rho=0.05, n_ref=200.0, pi_y=0.10, pi_p=5.0, r_risk=0.00, m=30, M=200)),
        ])

        js_payload_cases = []
        py_expected_unfunded_pct = []
        for lbl, prm in auditor_and_extreme_grid:
            n_1b = max(1.0, float(core.kingmakers_n(1000.0, alpha=prm["alpha"], n_ref=prm["n_ref"])))
            pi_1b = float(core.precision_valuation(n_1b, prm["pi_y"], prm["pi_p"], prm["r_risk"]))
            unf_py = (1.0 - quadrature.exact_prob_winner_funded(pi_1b, m=prm["m"], M=prm["M"], n_quad=96)) * 100.0
            js_payload_cases.append({"lbl": lbl, "Pi": pi_1b, "m": prm["m"], "M": prm["M"]})
            py_expected_unfunded_pct.append(unf_py)

        # Confirm exact Python auditor ground truth on the 4 reproducers
        self.assertAlmostEqual(py_expected_unfunded_pct[0], 14.7753, places=3)
        self.assertAlmostEqual(py_expected_unfunded_pct[1], 40.1595, places=3)
        self.assertAlmostEqual(py_expected_unfunded_pct[2], 69.2685, places=3)
        self.assertAlmostEqual(py_expected_unfunded_pct[3], 53.8702, places=3)

        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "Node.js binary is required for automated browser/JS numerical parity tests.")
        if node_bin:
            # Also build custom scenario HTML for (r=0.98, alpha=1.01, m_funded=10, M_candidates=100) AND (rho=0.99, phi=0.005)
            cfg_ext10 = KingmakingConfig(mode="scenario", alpha=1.01, r_risk=0.98, m_funded=10, M_candidates=100)
            m_ext10 = copy.deepcopy(raw_manifest)
            m_ext10.update(mode="scenario", active_config=cfg_ext10.to_dict())
            sim_ext10_html = s4.build_simulator_html(m_ext10, tpl_path)

            cfg_phi_hi = KingmakingConfig(mode="scenario", rho=0.99, phi=0.005)
            m_phi_hi = copy.deepcopy(raw_manifest)
            m_phi_hi.update(mode="scenario", active_config=cfg_phi_hi.to_dict())
            sim_phi_hi_html = s4.build_simulator_html(m_phi_hi, tpl_path)

            cfg_1fam = KingmakingConfig(mode="scenario", n_ref=1.0, rho=0.20)
            m_1fam = copy.deepcopy(raw_manifest)
            m_1fam.update(mode="scenario", active_config=cfg_1fam.to_dict())
            sim_1fam_html = s4.build_simulator_html(m_1fam, tpl_path)

            js_r18 = """
const fs = require("fs");
const vm = require("vm");
function bootSim(html) {
  const script = html.match(/<script>([\\s\\S]*?)<\\/script>/)[1];
  const elements = new Map();
  function makeEl(id, initProps = {}) {
    const el = Object.assign({
      id, value: "1.25", min: "", max: "", step: "", innerHTML: "", textContent: "",
      style: { setProperty(){} }, dataset: {},
      setAttribute(k, v){ this[k] = String(v); }, getAttribute(k){ return this[k] || ""; },
      appendChild(){}, remove(){},
      classList: { toggle(){}, add(){}, remove(){}, contains(){ return false; } },
      addEventListener(){}, querySelector(){ return makeEl("c"); }, querySelectorAll(){ return []; },
      getBoundingClientRect(){ return { width: 640, height: 320, left: 0, top: 0 }; }
    }, initProps);
    elements.set(id, el);
    return el;
  }
  for (const [id, defVal] of [["sl-F","3.0"],["sl-alpha","1.25"],["sl-rho0","0.20"],["sl-phi","0.30"],["sl-r","0.00"],["sl-piy","0.25"],["sl-delta","0.50"],["sl-nref","100"]]) {
    const m = html.match(new RegExp('<input id="' + id + '"[^>]*value="([^"]+)"'));
    makeEl(id, { min: "0.001", max: "250", step: "any", value: m ? m[1] : defVal });
  }
  const ctx = {
    console, HTMLElement: function(){}, Math, Number, String, Boolean, Array, Object, JSON,
    RegExp, Error, Set, Map, Float64Array, parseFloat, parseInt, isNaN, isFinite,
    setTimeout: (fn)=>fn(), clearTimeout(){}, requestAnimationFrame: (fn)=>fn(),
    navigator: { clipboard: { writeText: async()=>{} } },
    window: { addEventListener(){}, innerWidth: 1440 },
    document: {
      createElement: (t) => makeEl(t), createElementNS: (_, t) => makeEl(t),
      getElementById: (id) => elements.get(id) || makeEl(id),
      querySelector: (s) => makeEl(s), querySelectorAll(){ return []; }, addEventListener(){}
    }
  };
  ctx.window.document = ctx.document;
  ctx.globalThis = ctx;
  vm.createContext(ctx);
  vm.runInContext(script, ctx);
  return { ctx, elements };
}
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const sExt = bootSim(input.ext10Html);
const gridUnf = input.cases.map((c) => (1.0 - sExt.ctx.probWinnerFunded(c.Pi, c.m, c.M)) * 100.0);
const kpiUnf10 = sExt.elements.get("kpi-unfunded").textContent;
const sPhi = bootSim(input.phiHiHtml);
const phiDviHtml = sPhi.elements.get("tbody-table-dvi").innerHTML;
const phiCvHtml = sPhi.elements.get("tbody-table-cv").innerHTML;
const s1Fam = bootSim(input.oneFamHtml);
const oneFamDivHtml = s1Fam.elements.get("tbody-table-div").innerHTML;
process.stdout.write(JSON.stringify({ gridUnf, kpiUnf10, phiDviHtml, phiCvHtml, oneFamDivHtml }));
"""
            pr18 = subprocess.run(
                [node_bin, "-e", js_r18],
                input=json.dumps({
                    "cases": js_payload_cases,
                    "ext10Html": sim_ext10_html,
                    "phiHiHtml": sim_phi_hi_html,
                    "oneFamHtml": sim_1fam_html,
                }),
                cwd=BASE_DIR,
                capture_output=True,
                text=True,
            )
            self.assertEqual(pr18.returncode, 0, f"Node Round-18 parity probe failed: {pr18.stderr}")
            r18_js = json.loads(pr18.stdout)
            max_abs_pp_diff = max(
                abs(js_u - py_u) for js_u, py_u in zip(r18_js["gridUnf"], py_expected_unfunded_pct)
            )
            self.assertLess(
                max_abs_pp_diff,
                1e-4,
                f"JS vs Python quadrature discrepancy {max_abs_pp_diff:.6f} pp exceeds 0.0001 pp!",
            )
            # Top KPI card in 10-slot r=0.98 alpha=1.01 scenario must display 53.9% (10-slot), NOT 69.3% (5-slot)
            self.assertEqual(r18_js["kpiUnf10"], "53.9%")
            # Infeasible phi endpoints at rho=0.99, phi=0.005 must show N/A (ρ_c≥1), NEVER [0.99, 0.99]
            self.assertIn("N/A (ρ_c≥1)", r18_js["phiDviHtml"])
            self.assertNotIn("[0.99, 0.99]", r18_js["phiDviHtml"])
            # 1-family threshold cell at n_ref=1.0, rho=0.20 must dynamically show 1/4, TruncPar
            self.assertIn("2025 F* (1/4, TruncPar):", r18_js["oneFamDivHtml"])
            self.assertNotIn("$882m–$1,820m", r18_js["oneFamDivHtml"])

        # 2. P1: Git provenance rejection of unrelated parent Git repos & full disposable Git branch coverage
        with mock.patch("main.subprocess.check_output", return_value=""):
            gp_empty = main_mod.get_git_provenance()
            self.assertFalse(gp_empty["git_available"])
            self.assertEqual(gp_empty["git_status_state"], "unavailable_no_git_metadata")

        git_bin = shutil.which("git")
        if git_bin:
            git_env = os.environ.copy()
            git_env.update({
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
            })
            with tempfile.TemporaryDirectory() as td_git:
                # Case A: Unrelated parent Git repository with gitignored kingmaking archive subdirectory
                parent_repo = os.path.join(td_git, "unrelated_parent")
                os.makedirs(parent_repo, exist_ok=True)
                subprocess.run([git_bin, "init", "-q"], cwd=parent_repo, env=git_env, check=True)
                with open(os.path.join(parent_repo, ".gitignore"), "w", encoding="utf-8") as gf:
                    gf.write("ignored_archive/\n")
                with open(os.path.join(parent_repo, "unrelated.txt"), "w", encoding="utf-8") as uf:
                    uf.write("unrelated repo\n")
                subprocess.run([git_bin, "add", ".gitignore", "unrelated.txt"], cwd=parent_repo, env=git_env, check=True)
                subprocess.run([git_bin, "commit", "-q", "-m", "parent init"], cwd=parent_repo, env=git_env, check=True)

                ignored_sub = os.path.join(parent_repo, "ignored_archive", "kingmaking")
                os.makedirs(ignored_sub, exist_ok=True)
                gp_parent = main_mod.get_git_provenance(repo_dir=ignored_sub)
                self.assertFalse(gp_parent["git_available"])
                self.assertEqual(gp_parent["git_revision"], "unavailable")
                self.assertIsNone(gp_parent["git_dirty"])
                self.assertIsNone(gp_parent["source_git_dirty"])
                self.assertEqual(gp_parent["git_status_state"], "unavailable_unrelated_parent_git_repo")

                # Case B: Git repository rooted at repo_dir, but HEAD does NOT track canonical Kingmaking files
                gp_untracked = main_mod.get_git_provenance(repo_dir=parent_repo)
                self.assertFalse(gp_untracked["git_available"])
                self.assertEqual(gp_untracked["git_revision"], "unavailable")
                self.assertEqual(gp_untracked["git_status_state"], "unavailable_untracked_source_tree")

                # Case C: Verified clean Git repository rooted at repo_dir tracking all required canonical files
                valid_repo = os.path.join(td_git, "verified_kingmaking_repo")
                os.makedirs(os.path.join(valid_repo, "sub"), exist_ok=True)
                req_fix = ["main.py", "sub/mod.py"]
                for rp_f in req_fix:
                    with open(os.path.join(valid_repo, rp_f), "w", encoding="utf-8") as rf_w:
                        rf_w.write("# tracked\n")
                subprocess.run([git_bin, "init", "-q"], cwd=valid_repo, env=git_env, check=True)
                subprocess.run([git_bin, "add", *req_fix], cwd=valid_repo, env=git_env, check=True)
                subprocess.run([git_bin, "commit", "-q", "-m", "clean init"], cwd=valid_repo, env=git_env, check=True)

                gp_clean = main_mod.get_git_provenance(repo_dir=valid_repo, required_tracked_paths=req_fix)
                self.assertTrue(gp_clean["git_available"])
                self.assertEqual(len(gp_clean["git_revision"]), 12)
                self.assertFalse(gp_clean["git_dirty"])
                self.assertFalse(gp_clean["source_git_dirty"])
                self.assertEqual(gp_clean["git_status_state"], "verified_clean_source_checkout")

                # Case D: Modified tracked source file -> modified_source_working_tree
                with open(os.path.join(valid_repo, "sub/mod.py"), "a", encoding="utf-8") as rf_a:
                    rf_a.write("x = 1\n")
                gp_dirty = main_mod.get_git_provenance(repo_dir=valid_repo, required_tracked_paths=req_fix)
                self.assertTrue(gp_dirty["git_available"])
                self.assertTrue(gp_dirty["git_dirty"])
                self.assertTrue(gp_dirty["source_git_dirty"])
                self.assertEqual(gp_dirty["git_status_state"], "modified_source_working_tree")

        # 3. P2: Infeasible sensitivity endpoints for phi (both infeasible at rho=0.99, upper infeasible at rho=0.70)
        sub_99 = empirical.substantiate_economic_calibration_parameters(
            cfg=KingmakingConfig(mode="scenario", rho=0.99, phi=0.005)
        )
        phi_99 = next(r for r in sub_99["parameter_substantiation_rows"] if r["parameter"] == "phi")
        self.assertAlmostEqual(phi_99["target_baseline"], 0.995, places=6)
        self.assertFalse(phi_99["lower_bound_domain_feasible"])
        self.assertFalse(phi_99["upper_bound_domain_feasible"])
        self.assertEqual(phi_99["target_at_range_bounds"], [None, None])
        m_99_tex_in = copy.deepcopy(raw_manifest)
        m_99_tex_in["active_config"] = KingmakingConfig(mode="scenario", rho=0.99, phi=0.005).to_dict()
        m_99_tex_in["formalized_extensions"]["independent_empirical_diagnostics"]["economic_calibration_substantiation"] = sub_99
        d6_99_tex = s4.build_table_D6_parameter_substantiation_tex(m_99_tex_in)
        self.assertIn(r"[\text{N/A}, \text{N/A}]", d6_99_tex)
        self.assertNotIn("[0.99, 0.99]", d6_99_tex)

        sub_70 = empirical.substantiate_economic_calibration_parameters(
            cfg=KingmakingConfig(mode="scenario", rho=0.70, phi=0.10)
        )
        phi_70 = next(r for r in sub_70["parameter_substantiation_rows"] if r["parameter"] == "phi")
        self.assertTrue(phi_70["lower_bound_domain_feasible"])
        self.assertFalse(phi_70["upper_bound_domain_feasible"])
        self.assertAlmostEqual(phi_70["target_at_range_bounds"][0], 0.85, places=6)
        self.assertIsNone(phi_70["target_at_range_bounds"][1])

        # 4. P2: Custom CSV propagation through run_independent_empirical_diagnostics & nested distribution helpers
        base_obs_df = pd.read_csv(empirical.NVCA_OBSERVED_CSV_PATH)
        base_br_df = pd.read_csv(empirical.NVCA_HISTORICAL_BRACKETS_CSV_PATH)
        with tempfile.TemporaryDirectory() as td_csv:
            custom_obs_path = os.path.join(td_csv, "custom_obs.csv")
            custom_br_path = os.path.join(td_csv, "custom_brackets.csv")
            c_obs = base_obs_df.copy()
            c_obs.loc[c_obs["period"].astype(str) == "2021", "top_k_capital_share"] = 0.210
            c_obs.to_csv(custom_obs_path, index=False)

            c_br = base_br_df.copy()
            c_br.loc[c_br["year"] <= 2024, "reported_median_fund_size_usd_m"] = (
                c_br.loc[c_br["year"] <= 2024, "reported_median_fund_size_usd_m"] + 12.0
            )
            c_br.to_csv(custom_br_path, index=False)

            diag_custom = empirical.run_independent_empirical_diagnostics(
                n_pred_sims=200,
                seed=2026,
                observed_csv_path=custom_obs_path,
                brackets_csv_path=custom_br_path,
                enforce_versioned_source_reference=False,
            )
            alt_def = raw_manifest["formalized_extensions"]["independent_empirical_diagnostics"][
                "distribution_comparison_2025"
            ]["alternative_parametric_and_nonparametric_benchmarks"]
            alt_cus = diag_custom["distribution_comparison_2025"]["alternative_parametric_and_nonparametric_benchmarks"]
            self.assertNotAlmostEqual(
                alt_cus["forward_2021_to_2025_three_family_validation"]["calibrated_2021_parameters"]["pareto_alpha_2021"],
                alt_def["forward_2021_to_2025_three_family_validation"]["calibrated_2021_parameters"]["pareto_alpha_2021"],
                places=2,
            )
            self.assertAlmostEqual(
                alt_cus["forward_2021_to_2025_three_family_validation"]["calibrated_2021_parameters"]["pareto_alpha_2021"],
                float(core.pareto_alpha_from_top_share(10.0 / 1621.0, 0.210)),
                places=9,
            )
            self.assertNotAlmostEqual(
                alt_cus["historical_2015_2024_four_family_comparison"]["by_family"]["lognormal"][
                    "historical_2015_2024_median_mae_usd_m"
                ],
                alt_def["historical_2015_2024_four_family_comparison"]["by_family"]["lognormal"][
                    "historical_2015_2024_median_mae_usd_m"
                ],
                places=2,
            )
            # Also verify standalone fit_alternative_2025_fund_distributions CSV path fallback (without DataFrames)
            r25_b = c_br.loc[c_br["year"] == 2025].iloc[0]
            alt_paths_only = empirical.fit_alternative_2025_fund_distributions(
                row_2025_br=r25_b,
                total_2025_cap_m=67000.0,
                total_2025_funds=585,
                top_k_2025=10,
                s_2025=0.329,
                alpha_2025_lorenz=float(core.pareto_alpha_from_top_share(10.0 / 585.0, 0.329)),
                pareto_kmin_agg_m=31.29,
                pareto_median_agg_m=51.80,
                mu_log_agg=3.14,
                lognormal_sigma=1.80,
                lognormal_median_agg_m=23.10,
                brackets_csv_path=custom_br_path,
                observed_csv_path=custom_obs_path,
                enforce_versioned_source_reference=False,
            )
            self.assertAlmostEqual(
                alt_paths_only["forward_2021_to_2025_three_family_validation"]["calibrated_2021_parameters"]["pareto_alpha_2021"],
                float(core.pareto_alpha_from_top_share(10.0 / 1621.0, 0.210)),
                places=9,
            )
            _, traj_sens_cus = empirical.estimate_historical_nvca_trajectory(
                observed_csv_path=custom_obs_path,
                brackets_csv_path=custom_br_path,
                include_synthetic_benchmarks=False,
                enforce_versioned_source_reference=False,
                n_boot=60,
            )
            self.assertAlmostEqual(
                traj_sens_cus["note_2021_official_N1621_lorenz_alpha"],
                float(core.pareto_alpha_from_top_share(10.0 / 1621.0, 0.210)),
                places=9,
            )

        # 5. P2: Dynamic applicable family counts (0, 1, 2, 3, and 4 positive thresholds) in Table DIV LaTeX
        r25_br0 = base_br_df[base_br_df["year"] == 2025].iloc[0]
        r25_obs0 = base_obs_df[base_obs_df["period"].astype(str) == "2025"].iloc[0]
        tot25_m0 = float(r25_obs0["total_commitments_usd_bn"]) * 1000.0
        n25_0, k25_0, s25_0 = int(r25_obs0["total_funds"]), int(r25_obs0["top_k_count"]), float(r25_obs0["top_k_capital_share"])
        a25_0 = float(core.pareto_alpha_from_top_share(k25_0 / n25_0, s25_0))
        mu25_0 = tot25_m0 / n25_0
        km25_0 = mu25_0 * (1.0 - 1.0 / a25_0)
        med_p25_0 = km25_0 * (2.0 ** (1.0 / a25_0))
        from scipy import stats as _sp_st
        sig25_0 = float(_sp_st.norm.ppf(s25_0) - _sp_st.norm.ppf(k25_0 / n25_0))
        med_l25_0 = mu25_0 * math.exp(-0.5 * sig25_0 * sig25_0)
        mu_l25_0 = math.log(med_l25_0)

        expected_family_branches = [
            (0.05, 0, "none of the 4 evaluated families admits a positive"),
            (0.20, 1, "only 1 of the 4 evaluated families (upper-truncated Pareto)"),
            (0.21, 2, "across the 2 applicable families with positive thresholds"),
            (0.22, 3, "across the 3 applicable families with positive thresholds"),
            (0.25, 4, "across all four families"),
        ]
        for rh_b, exp_cnt, exp_phrase in expected_family_branches:
            alt_b_out = empirical.fit_alternative_2025_fund_distributions(
                r25_br0, tot25_m0, n25_0, k25_0, s25_0, a25_0, km25_0, med_p25_0, mu_l25_0, sig25_0, med_l25_0,
                rho=rh_b, n_ref=1.0, F_ref=100.0,
                historical_brackets_df=base_br_df,
                observed_moments_df=base_obs_df,
            )
            self.assertEqual(
                alt_b_out["historical_2015_2024_four_family_comparison"]["n_families_with_positive_2025_threshold"],
                exp_cnt,
            )
            m_d4 = copy.deepcopy(raw_manifest)
            m_d4["active_config"] = KingmakingConfig(mode="scenario", n_ref=1.0, rho=rh_b).to_dict()
            m_d4["formalized_extensions"]["independent_empirical_diagnostics"]["distribution_comparison_2025"][
                "alternative_parametric_and_nonparametric_benchmarks"
            ] = alt_b_out
            d4_tex = s4.build_table_D4_distributional_robustness_tex(m_d4)
            self.assertIn(exp_phrase, d4_tex)
            if exp_cnt != 4:
                self.assertNotIn("across all four families", d4_tex)
                self.assertNotIn("across the four families", d4_tex)

        # 6. P2: Cross-artifact provenance parity across JSON, HTML simulator, and PDF /Info Keywords
        sim_rendered = s4.build_simulator_html(raw_manifest, tpl_path)
        sim_m_match = _re.search(r"/\*__MANIFEST_START__\*/([\s\S]*?)/\*__MANIFEST_END__\*/", sim_rendered)
        self.assertIsNotNone(sim_m_match)
        sim_emb_prov = json.loads(sim_m_match.group(1))["provenance"]
        for req_k in ("source_tree_sha256", "git_available", "git_revision", "source_git_dirty", "git_status_state"):
            self.assertIn(req_k, sim_emb_prov)
            self.assertEqual(sim_emb_prov[req_k], raw_manifest["provenance"][req_k])
        with fitz.open(s4.FINAL_PDF_PATH) as pdf_doc:
            pdf_kw = str((pdf_doc.metadata or {}).get("keywords") or "")
        for req_k in ("source_tree_sha256=", "git_available=", "source_git_dirty=", "git_status_state="):
            self.assertIn(req_k, pdf_kw)

        # Exercise min_mtime > 0.0 cross-artifact provenance parity check in verify_final_artifacts()
        synced_m1 = copy.deepcopy(raw_manifest)
        live_env1 = main_mod.get_environment_provenance()
        synced_m1.setdefault("provenance", {}).update({
            "source_tree_sha256": live_env1["source_tree_sha256"],
            "simulator_template_code_sha256": live_env1["simulator_template_code_sha256"],
            "source_file_sha256": live_env1["source_file_sha256"],
            "dataset_sha256": live_env1["dataset_sha256"],
        })
        if raw_manifest["provenance"].get("source_tree_sha256") == live_env1["source_tree_sha256"]:
            ver1, pg1, md1 = main_mod.verify_final_artifacts(
                1.0, KingmakingConfig(**raw_manifest["active_config"]), str(raw_manifest["run_id"])
            )
            self.assertEqual(len(ver1), len(main_mod.EXPECTED_FINAL_ARTIFACTS))
            self.assertGreaterEqual(pg1, 2)
            self.assertIn(md1, ("latex", "fallback"))

        # Exercise URL/date validator & inverse-survival boundary guards in empirical.py
        self.assertIsNone(empirical._parse_iso_calendar_date(123))
        self.assertIsNone(empirical._parse_iso_calendar_date("1985-01-01"))
        self.assertIsNone(empirical._parse_iso_year_month_end(123))
        self.assertIsNone(empirical._parse_iso_year_month_end("1985-01"))
        self.assertFalse(empirical._is_sec_edgar_https_url("http://sec.gov/x"))
        self.assertFalse(empirical._is_valid_https_source_url(""))
        self.assertFalse(empirical._is_valid_https_source_url("https://bad_host.com/a"))
        self.assertFalse(empirical._is_valid_https_source_url("https://example.123/a"))
        with self.assertRaises(ValidationError):
            _ = empirical.fit_alternative_2025_fund_distributions(
                r25_br0, tot25_m0, n25_0, k25_0, s25_0, a25_0, km25_0, med_p25_0, mu_l25_0, sig25_0, med_l25_0,
                rho=0.20, n_ref=100.0, F_ref=0.0,
                historical_brackets_df=base_br_df,
                observed_moments_df=base_obs_df,
            )
        for fref_b in (20.0, 5000.0):
            _ = empirical.fit_alternative_2025_fund_distributions(
                r25_br0, tot25_m0, n25_0, k25_0, s25_0, a25_0, km25_0, med_p25_0, mu_l25_0, sig25_0, med_l25_0,
                rho=0.20, n_ref=100.0, F_ref=fref_b,
                historical_brackets_df=base_br_df,
                observed_moments_df=base_obs_df,
            )

        # 7. P2: Negative README mutations for nonexistent function/class symbols & tampered coverage counts/JSON
        with open(os.path.join(BASE_DIR, "README.md"), "r", encoding="utf-8") as rf:
            valid_readme = rf.read()
        live_diag_dir = os.path.join(BASE_DIR, "outputs", "diagrams")

        mut_bad_fn = valid_readme.replace("`kingmakers_n()`", "`nonexistent_kingmaker_fn()`", 1)
        self.assertNotEqual(mut_bad_fn, valid_readme)
        with self.assertRaises(AssertionError):
            self._audit_readme_and_diagrams(mut_bad_fn, live_diag_dir, raw_manifest)

        mut_bad_cls = valid_readme.replace("`ValidationError`", "`NonexistentValidationClass`", 1)
        self.assertNotEqual(mut_bad_cls, valid_readme)
        with self.assertRaises(AssertionError):
            self._audit_readme_and_diagrams(mut_bad_cls, live_diag_dir, raw_manifest)

        # Mutate BOTH covered statement count AND percentage consistently (so ratio still rounds!) -> MUST REJECT
        tot_b = int(self.VERIFIED_COVERAGE_BASELINE["total_statements"])
        fake_hit = int(self.VERIFIED_COVERAGE_BASELINE["covered_statements"]) - 65
        fake_pct = f"{round(100.0 * fake_hit / tot_b, 1):.1f}"
        orig_pair = f"{int(self.VERIFIED_COVERAGE_BASELINE['covered_statements']):,d} / {tot_b:,d}"
        fake_pair = f"{fake_hit:,d} / {tot_b:,d}"
        orig_pct_s = f"{float(self.VERIFIED_COVERAGE_BASELINE['percent_covered_1dp']):.1f}%"
        mut_cov_pair = valid_readme.replace(orig_pair, fake_pair).replace(orig_pct_s, f"{fake_pct}%")
        self.assertNotEqual(mut_cov_pair, valid_readme)
        with self.assertRaises(AssertionError):
            self._audit_readme_and_diagrams(mut_cov_pair, live_diag_dir, raw_manifest)

        # Reconcile valid README against matching full-17-module coverage JSON (passes) vs. mismatched coverage JSON (fails)
        prod_py_rel_18 = sorted(
            k for k in main_mod.compute_source_code_provenance()["source_file_sha256"]
            if k.endswith(".py") and k != "test_replication.py"
        )
        expected_ge99 = int(self.VERIFIED_COVERAGE_BASELINE["high_cov_ge99_modules"])
        files_fixture_18 = {}
        for idx_f, rp_f in enumerate(prod_py_rel_18):
            pct_f = 99.6 if idx_f < expected_ge99 else 97.2
            files_fixture_18[rp_f] = {"summary": {"percent_covered": pct_f}}
        matching_cov_json = {
            "totals": {
                "covered_lines": int(self.VERIFIED_COVERAGE_BASELINE["covered_statements"]),
                "num_statements": tot_b,
            },
            "files": files_fixture_18,
        }
        self._reconcile_readme_coverage_json(valid_readme, matching_cov_json)
        bad_cov_json = copy.deepcopy(matching_cov_json)
        bad_cov_json["totals"]["covered_lines"] = fake_hit
        with self.assertRaises(AssertionError):
            self._reconcile_readme_coverage_json(valid_readme, bad_cov_json)
        low_file_cov_json = copy.deepcopy(matching_cov_json)
        low_file_cov_json["files"]["main.py"]["summary"]["percent_covered"] = 91.0
        with self.assertRaises(AssertionError):
            self._reconcile_readme_coverage_json(valid_readme, low_file_cov_json)

    def test_round19_independent_audit_fixes(self):
        """
        Round 19 Audit Regression Suite:
          1. P1: Beta-quantile & spectral Legendre expected maximum funded quality across large
                 candidate pools up to M=10,000 and m=5,000 at Pi=0.05 (3.8008 > random 3.6776),
                 automatic grid-refinement branch, conditional density conservation, benchmark
                 bracketing, and zero-precision (Pi=1e-20..1e-300) / high-precision (Pi=1e8) limits.
          2. P1: Independent 1D/2D reference integration & zero-precision continuity verification
                 for exact_prob_winner_funded (Python) and probWinnerFunded / exactMaxFundedAndApparentWin
                 (Node JS) across (100,5,3.6522), (1000,50,0.05), (1000,500,0.05), (10000,500,0.05),
                 and Pi=1e-20 (5.000000% across M=100, 1000, 10000), plus expanded 18-pair convergence audit.
          3. P2: Simulator missing-manifest & malformed-manifest empirical data guards (stripping or
                 corrupting nvca_bootstrap_records, empirical_deals_records, and
                 independent_empirical_diagnostics renders explicit 'unavailable or malformed' notices
                 and zero obsolete 585 / 2.01 / $445m / calibratable Q1-2026 fallback values).
          4. P3: README & coverage JSON negative mutation guards rejecting 17/17 (>=99%) module
                 inflation, nonexistent KINGMAKING_COVERAGE_JSON file paths, incomplete/extra
                 production module sets in coverage JSON, and deleted Section 6 symbols or math spans.
        """
        import copy
        import math
        import re as _re
        import shutil
        import subprocess
        from unittest import mock
        from scipy import integrate, special, stats
        import main as main_mod
        import script4_generate_pdf as s4
        from kingmaking import quadrature

        # 1. P1.1: Large-pool Beta-quantile spectral expected maximum funded quality (Pi = 0.05 & boundary limits)
        auditor_emax_benchmarks = [
            (100, 5, 1.5795, 3e-4),
            (1000, 500, 3.1678, 3e-4),
            (10000, 500, 3.4250, 3e-4),
            (10000, 2500, 3.7127, 3e-4),
            (10000, 5000, 3.8008, 3e-4),
        ]
        for M_b, m_b, exp_val, tol_b in auditor_emax_benchmarks:
            v_def = quadrature.exact_expected_max_funded_quality(0.05, m=m_b, M=M_b)
            v_ref = quadrature.exact_expected_max_funded_quality(0.05, m=m_b, M=M_b, n_grid=1280, grid_bound=11.0)
            rand_b = quadrature.exact_lambda_mM(1, m_b)
            perf_b = quadrature.exact_lambda_mM(1, M_b)
            self.assertAlmostEqual(v_def, exp_val, delta=tol_b)
            self.assertLess(abs(v_def - v_ref), 1e-6)
            self.assertGreater(v_def, rand_b)
            self.assertLess(v_def, perf_b)

        # Explicitly confirm (M=10000, m=5000) random benchmark is ~3.6776 and Pi=0.05 gives ~3.8008 > 3.6776
        rand_5000 = quadrature.exact_lambda_mM(1, 5000)
        self.assertAlmostEqual(rand_5000, 3.6776, places=4)
        self.assertAlmostEqual(quadrature.exact_expected_max_funded_quality(1e-20, m=5000, M=10000), rand_5000, places=7)
        self.assertAlmostEqual(quadrature.exact_expected_max_funded_quality(1e-300, m=5000, M=10000), rand_5000, places=7)
        self.assertAlmostEqual(
            quadrature.exact_expected_max_funded_quality(1e8, m=5, M=100),
            quadrature.exact_lambda_mM(1, 100),
            places=5,
        )
        # m = 1 edge case (random benchmark = E[Z_1] = 0.0) & tiny positive gamma underflow guard (Pi = 1e-323 -> 0)
        self.assertGreater(quadrature.exact_expected_max_funded_quality(0.5, m=1, M=50), 0.0)
        self.assertAlmostEqual(quadrature.exact_expected_max_funded_quality(1e-320, m=1, M=50, sigma_q=1e-170), 0.0, places=12)
        self.assertAlmostEqual(quadrature.exact_prob_winner_funded(1e-320, m=5, M=100, sigma_q=1e-170), 0.05, places=12)

        # Exercise automatic grid-refinement branch in exact_expected_max_funded_quality when coarse mass err > 1e-6
        orig_eval_spec = quadrature._eval_spectral_expected_std_max
        call_counter = {"n": 0}

        def _force_one_refinement(*args, **kwargs):
            call_counter["n"] += 1
            val_s, out_m, err_m = orig_eval_spec(*args, **kwargs)
            if call_counter["n"] == 1:
                return val_s, out_m, 5e-5
            return val_s, out_m, err_m

        with mock.patch.object(quadrature, "_eval_spectral_expected_std_max", side_effect=_force_one_refinement):
            refined_v = quadrature.exact_expected_max_funded_quality(0.05, m=5, M=100)
        self.assertEqual(call_counter["n"], 2)
        self.assertAlmostEqual(refined_v, 1.579516, places=5)

        # 2. P1.2: Independent numerical reference integration & zero-precision continuity
        def _independent_reference_prob_winner_funded(Pi_val: float, m_val: int, M_val: int, n_ref: int = 160) -> float:
            """
            Independent composite Gauss-Legendre + Owen (1956) T-function Bivariate-Normal
            reference integrator (using neither the sin^2 outer transform nor Genz 2004 BVN).
            """
            gam = math.sqrt(float(Pi_val))
            hyp = math.hypot(1.0, gam)
            rho_bvn = -gam / hyp
            s1m = math.sqrt(max(1e-300, 1.0 - rho_bvn * rho_bvn))

            edges_u = (0.0, 0.05, 0.50, 0.95, 0.999, 1.0)
            gx, gw = np.polynomial.legendre.leggauss(int(n_ref) // 4)
            u_list, wu_list = [], []
            for ua, ub in zip(edges_u[:-1], edges_u[1:]):
                hl_u, md_u = 0.5 * (ub - ua), 0.5 * (ub + ua)
                u_list.append(md_u + hl_u * gx)
                wu_list.append(hl_u * gw)
            u_arr = np.concatenate(u_list)
            wu_arr = np.concatenate(wu_list)
            lp = np.log(u_arr) / float(M_val)
            cdf_z = np.exp(lp)
            z1 = np.where(
                lp > -0.5,
                -special.ndtri(np.clip(-np.expm1(lp), 1e-300, 0.5)),
                special.ndtri(np.clip(cdf_z, 1e-300, 0.999999)),
            )

            p0 = float(m_val) / float(M_val)
            zp0 = float(special.ndtri(p0))
            ph0 = max(float(stats.norm.pdf(zp0)), 1e-12)
            bsd = math.sqrt((p0 * (1.0 - p0)) / float(M_val + 1))
            haz = stats.norm.pdf(z1) / np.maximum(cdf_z, 1e-300)
            vt = np.clip(1.0 - z1 * haz - haz * haz, 1e-6, 1.0)
            esd = np.hypot(np.sqrt(vt) * gam, 1.0)
            ec = (-haz - z1) * gam - esd * zp0
            hw = np.clip(9.5 * esd * (bsd / ph0), 1e-4, 9.5)
            elo = np.clip(ec - hw, -9.5, 9.5)
            ehi = np.clip(ec + hw, -9.5, 9.5)
            elm = 0.5 * (-9.5 + elo)
            erm = 0.5 * (ehi + 9.5)

            gxs, gws = np.polynomial.legendre.leggauss(24)
            gxm, gwm = np.polynomial.legendre.leggauss(72)
            ep_l, we_l = [], []
            for pa, pb, px, pw in (
                (np.full_like(elo, -9.5), elm, gxs, gws),
                (elm, elo, gxs, gws),
                (elo, ehi, gxm, gwm),
                (ehi, erm, gxs, gws),
                (erm, np.full_like(ehi, 9.5), gxs, gws),
            ):
                hl_e = 0.5 * (pb - pa)[:, None]
                md_e = 0.5 * (pb + pa)[:, None]
                ep_l.append(md_e + hl_e * px[None, :])
                we_l.append(hl_e * pw[None, :])
            eps = np.hstack(ep_l)
            we = stats.norm.pdf(eps) * np.hstack(we_l)

            h = np.broadcast_to(z1[:, None], eps.shape)
            k = -(z1[:, None] * (gam / hyp) + (1.0 / hyp) * eps)
            h_safe = np.where(np.abs(h) < 1e-14, 1e-14, h)
            k_safe = np.where(np.abs(k) < 1e-14, 1e-14, k)
            t_hk = np.where(np.abs(h) < 1e-14, 0.0, special.owens_t(h_safe, (k - rho_bvn * h) / (h_safe * s1m)))
            t_kh = np.where(np.abs(k) < 1e-14, 0.0, special.owens_t(k_safe, (h - rho_bvn * k) / (k_safe * s1m)))
            ind = np.where((h * k > 0.0) | ((h * k == 0.0) & ((h + k) >= 0.0)), 0.0, 0.5)
            p_plus = np.clip(0.5 * (stats.norm.cdf(h) + stats.norm.cdf(k)) - t_hk - t_kh - ind, 0.0, cdf_z[:, None])
            th = np.clip(p_plus / np.maximum(cdf_z[:, None], 1e-300), 0.0, 1.0)
            cond = special.betainc(M_val - m_val, m_val, 1.0 - th)
            return float(np.sum(wu_arr[:, None] * we * cond))

        auditor_prob_benchmarks = [
            (100, 5, 3.6522, 85.2247),
            (1000, 50, 0.05, 16.9000),
            (1000, 500, 0.05, 76.5059),
            (10000, 500, 0.05, 20.5431),
        ]
        for M_p, m_p, pi_p_val, auditor_pct in auditor_prob_benchmarks:
            py_pct = quadrature.exact_prob_winner_funded(pi_p_val, m=m_p, M=M_p) * 100.0
            ind_pct = _independent_reference_prob_winner_funded(pi_p_val, m_p, M_p) * 100.0
            self.assertLess(abs(py_pct - ind_pct), 5e-5, f"Owen-T reference mismatch on ({M_p},{m_p},{pi_p_val}): {py_pct} vs {ind_pct}")
            self.assertAlmostEqual(py_pct, auditor_pct, delta=3e-4)

        # Zero-precision continuity across M=100, 1000, 10000 and diverse funding shares
        for M_z, m_z in ((100, 5), (1000, 50), (1000, 500), (10000, 500), (10000, 2500), (10000, 5000)):
            theo_lim_pct = 100.0 * float(m_z) / float(M_z)
            self.assertAlmostEqual(quadrature.exact_prob_winner_funded(1e-20, m=m_z, M=M_z) * 100.0, theo_lim_pct, places=6)
            self.assertAlmostEqual(quadrature.exact_prob_winner_funded(1e-300, m=m_z, M=M_z) * 100.0, theo_lim_pct, places=6)

        exp_conv = quadrature.audit_quadrature_convergence()
        self.assertGreaterEqual(exp_conv["n_pool_funding_pairs_audited"], 15)
        self.assertLess(exp_conv["max_prob_quad_96_vs_128_diff"], 1e-6)
        self.assertLess(exp_conv["max_emax_grid_320_vs_640_diff"], 1e-5)
        self.assertLess(exp_conv["max_zero_precision_prob_diff"], 1e-7)
        self.assertLess(exp_conv["max_zero_precision_emax_diff"], 1e-6)

        # 3. P1.2 (JS) & P2: Node VM verification of large-pool/zero-precision JS parity & stripped/malformed empirical fallbacks
        raw_manifest = core.load_results_manifest(core.RESULTS_JSON_PATH)
        tpl_path = os.path.join(BASE_DIR, "kingmaking", "simulator_template.html")
        sim_full_html = s4.build_simulator_html(raw_manifest, tpl_path)
        m_span = _re.search(r"(/\*__MANIFEST_START__\*/)([\s\S]*?)(/\*__MANIFEST_END__\*/)", sim_full_html)
        self.assertIsNotNone(m_span)

        emb_stripped = json.loads(m_span.group(2))
        emb_stripped.pop("nvca_bootstrap_records", None)
        emb_stripped.pop("empirical_deals_records", None)
        emb_stripped.pop("independent_empirical_diagnostics", None)
        sim_stripped_html = sim_full_html[: m_span.start(2)] + json.dumps(emb_stripped) + sim_full_html[m_span.end(2) :]

        emb_malformed = json.loads(m_span.group(2))
        emb_malformed["nvca_bootstrap_records"] = [
            {"period": "2021", "year_numeric": 2021.0, "total_funds": "585", "top_k_count": 10, "top_k_capital_share": 0.13},
            {"period": "2026-Q1", "year_numeric": 2026.2, "total_funds": 172, "top_k_count": 5, "top_k_capital_share": 0.731},
        ]
        emb_malformed["empirical_deals_records"] = [{"deal_id": "bad", "company": ""}]
        sim_malformed_html = sim_full_html[: m_span.start(2)] + json.dumps(emb_malformed) + sim_full_html[m_span.end(2) :]

        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin)
        if node_bin:
            js_r19 = """
const fs = require("fs");
const vm = require("vm");
function bootSim(html) {
  const script = html.match(/<script>([\\s\\S]*?)<\\/script>/)[1];
  const elements = new Map();
  function makeEl(id, initProps = {}) {
    const el = Object.assign({
      id, value: "1.25", min: "0.001", max: "250", step: "any", innerHTML: "", textContent: "",
      style: { setProperty(){} }, dataset: {},
      setAttribute(k, v){ this[k] = String(v); }, getAttribute(k){ return this[k] || ""; },
      appendChild(){}, remove(){},
      classList: { toggle(){}, add(){}, remove(){}, contains(){ return false; } },
      addEventListener(){}, querySelector(){ return makeEl("c"); }, querySelectorAll(){ return []; },
      getBoundingClientRect(){ return { width: 640, height: 320, left: 0, top: 0 }; }
    }, initProps);
    elements.set(id, el);
    return el;
  }
  for (const [id, defVal] of [["sl-F","3.0"],["sl-alpha","1.25"],["sl-rho0","0.20"],["sl-phi","0.30"],["sl-r","0.00"],["sl-piy","0.25"],["sl-delta","0.50"],["sl-nref","100"]]) {
    const m = html.match(new RegExp('<input id="' + id + '"[^>]*value="([^"]+)"'));
    makeEl(id, { value: m ? m[1] : defVal });
  }
  const ctx = {
    console, HTMLElement: function(){}, Math, Number, String, Boolean, Array, Object, JSON,
    RegExp, Error, Set, Map, Float64Array, parseFloat, parseInt, isNaN, isFinite,
    setTimeout: (fn)=>fn(), clearTimeout(){}, requestAnimationFrame: (fn)=>fn(),
    navigator: { clipboard: { writeText: async()=>{} } },
    window: { addEventListener(){}, innerWidth: 1440 },
    document: {
      createElement: (t) => makeEl(t), createElementNS: (_, t) => makeEl(t),
      getElementById: (id) => elements.get(id) || makeEl(id),
      querySelector: (s) => makeEl(s), querySelectorAll(){ return []; }, addEventListener(){}
    }
  };
  ctx.window.document = ctx.document;
  ctx.globalThis = ctx;
  vm.createContext(ctx);
  vm.runInContext(script, ctx);
  return { ctx, elements };
}
const inp = JSON.parse(fs.readFileSync(0, "utf8"));
const full = bootSim(inp.fullHtml);
const strip = bootSim(inp.strippedHtml);
const malf = bootSim(inp.malformedHtml);
const jsProbs = inp.probCases.map((c) => full.ctx.probWinnerFunded(c.Pi, c.m, c.M) * 100.0);
const jsEmax = inp.emaxCases.map((c) => full.ctx.exactMaxFundedAndApparentWin(c.Pi, 1.0, c.m, c.M).maxFundedQ);
process.stdout.write(JSON.stringify({
  jsProbs,
  jsEmax,
  stripDiii: strip.elements.get("tbody-table-diii").innerHTML,
  stripFig9a: strip.elements.get("stage-fig9a").innerHTML,
  stripDeals: strip.elements.get("tbody-deals").innerHTML,
  stripFig9b: strip.elements.get("stage-fig9b").innerHTML,
  stripDiv: strip.elements.get("tbody-table-div").innerHTML,
  stripDvi: strip.elements.get("tbody-table-dvi").innerHTML,
  malfDiii: malf.elements.get("tbody-table-diii").innerHTML,
  malfDeals: malf.elements.get("tbody-deals").innerHTML
}));
"""
            prob_cases_19 = [
                {"Pi": 3.6522, "m": 5, "M": 100},
                {"Pi": 0.05, "m": 50, "M": 1000},
                {"Pi": 0.05, "m": 500, "M": 1000},
                {"Pi": 0.05, "m": 500, "M": 10000},
                {"Pi": 50.0, "m": 2500, "M": 10000},
                {"Pi": 1e-20, "m": 5, "M": 100},
                {"Pi": 1e-20, "m": 50, "M": 1000},
                {"Pi": 1e-20, "m": 500, "M": 10000},
                {"Pi": 1e-300, "m": 500, "M": 10000},
            ]
            emax_cases_19 = [
                {"Pi": 0.05, "m": 5, "M": 100},
                {"Pi": 0.05, "m": 500, "M": 1000},
                {"Pi": 0.05, "m": 500, "M": 10000},
                {"Pi": 0.05, "m": 2500, "M": 10000},
                {"Pi": 0.05, "m": 5000, "M": 10000},
                {"Pi": 1e-20, "m": 5000, "M": 10000},
            ]
            pr19 = subprocess.run(
                [node_bin, "-e", js_r19],
                input=json.dumps({
                    "fullHtml": sim_full_html,
                    "strippedHtml": sim_stripped_html,
                    "malformedHtml": sim_malformed_html,
                    "probCases": prob_cases_19,
                    "emaxCases": emax_cases_19,
                }),
                cwd=BASE_DIR,
                capture_output=True,
                text=True,
            )
            self.assertEqual(pr19.returncode, 0, f"Node Round-19 probe failed: {pr19.stderr}")
            r19_out = json.loads(pr19.stdout)
            for c_p, js_p in zip(prob_cases_19, r19_out["jsProbs"]):
                py_p = quadrature.exact_prob_winner_funded(c_p["Pi"], m=c_p["m"], M=c_p["M"]) * 100.0
                self.assertLess(abs(js_p - py_p), 1e-5, f"JS vs Python probWinnerFunded mismatch on {c_p}: {js_p} vs {py_p}")
            for c_e, js_e in zip(emax_cases_19, r19_out["jsEmax"]):
                py_e = quadrature.exact_expected_max_funded_quality(c_e["Pi"], m=c_e["m"], M=c_e["M"])
                self.assertLess(abs(js_e - py_e), 1e-4, f"JS vs Python E[max q] mismatch on {c_e}: {js_e} vs {py_e}")

            for html_frag in (
                r19_out["stripDiii"],
                r19_out["stripFig9a"],
                r19_out["stripDeals"],
                r19_out["stripFig9b"],
                r19_out["stripDiv"],
                r19_out["stripDvi"],
                r19_out["malfDiii"],
                r19_out["malfDeals"],
            ):
                self.assertIn("unavailable or malformed", html_frag)
            for forbidden_tok in ("585", "2.01", "2.0056", "445", "1532", "Calibratable"):
                self.assertNotIn(forbidden_tok, r19_out["stripDiii"])
                self.assertNotIn(forbidden_tok, r19_out["stripFig9a"])
                self.assertNotIn(forbidden_tok, r19_out["malfDiii"])

        # 4. P3: Negative README & coverage JSON mutation tests
        with open(os.path.join(BASE_DIR, "README.md"), "r", encoding="utf-8") as rf:
            valid_readme = rf.read()
        live_diag_dir = os.path.join(BASE_DIR, "outputs", "diagrams")

        # Mutation A: 14/17 -> 17/17 modules >= 99% (rejected both with and without coverage JSON!)
        mut_17_of_17 = valid_readme.replace("`14/17` files at `99%–100%`", "`17/17` files at `99%–100%`").replace(
            "14 of 17 files at `99%–100%`", "17 of 17 files at `99%–100%`"
        )
        self.assertNotEqual(mut_17_of_17, valid_readme)
        with self.assertRaises(AssertionError):
            self._audit_readme_and_diagrams(mut_17_of_17, live_diag_dir, raw_manifest)

        prod_py_rel_19 = sorted(
            k for k in main_mod.compute_source_code_provenance()["source_file_sha256"]
            if k.endswith(".py") and k != "test_replication.py"
        )
        exp_ge99_19 = int(self.VERIFIED_COVERAGE_BASELINE["high_cov_ge99_modules"])
        full_cov_fixture = {
            "totals": {
                "covered_lines": int(self.VERIFIED_COVERAGE_BASELINE["covered_statements"]),
                "num_statements": int(self.VERIFIED_COVERAGE_BASELINE["total_statements"]),
            },
            "files": {
                rp: {"summary": {"percent_covered": 99.7 if idx < exp_ge99_19 else 97.4}}
                for idx, rp in enumerate(prod_py_rel_19)
            },
        }
        with self.assertRaises(AssertionError):
            self._reconcile_readme_coverage_json(mut_17_of_17, full_cov_fixture)

        # Mutation B: KINGMAKING_COVERAGE_JSON set to nonexistent path -> MUST FAIL EXPLICITLY
        missing_cov_path = os.path.join(BASE_DIR, "outputs", "nonexistent_round19_coverage_report.json")
        self.assertFalse(os.path.exists(missing_cov_path))
        with mock.patch.dict(os.environ, {"KINGMAKING_COVERAGE_JSON": missing_cov_path}, clear=False):
            with self.assertRaises(AssertionError):
                self._audit_readme_and_diagrams(valid_readme, live_diag_dir, raw_manifest)

        # Mutation C: Coverage JSON missing a production module or containing an unexpected module -> MUST FAIL
        incomplete_cov_json = copy.deepcopy(full_cov_fixture)
        incomplete_cov_json["files"].pop("kingmaking/quadrature.py")
        with self.assertRaises(AssertionError):
            self._reconcile_readme_coverage_json(valid_readme, incomplete_cov_json)

        extra_mod_cov_json = copy.deepcopy(full_cov_fixture)
        extra_mod_cov_json["files"]["kingmaking/rogue_untracked_module.py"] = {"summary": {"percent_covered": 100.0}}
        with self.assertRaises(AssertionError):
            self._reconcile_readme_coverage_json(valid_readme, extra_mod_cov_json)

        # Mutation D: Deleting a documented runtime symbol in Section 6 or a math span in README -> MUST FAIL
        mut_del_sym = valid_readme.replace(", `audit_quadrature_convergence()`", "", 1)
        self.assertNotEqual(mut_del_sym, valid_readme)
        with self.assertRaises(AssertionError):
            self._audit_readme_and_diagrams(mut_del_sym, live_diag_dir, raw_manifest)

        mut_del_math = valid_readme.replace("($F$)", "(F)", 1)
        self.assertNotEqual(mut_del_math, valid_readme)
        with self.assertRaises(AssertionError):
            self._audit_readme_and_diagrams(mut_del_math, live_diag_dir, raw_manifest)

    def test_round20_independent_audit_fixes(self):
        """
        Round 20 Audit Regression Suite (covering all 7 Round-19 auditor regression tests):
          1. Apparent winner equals true winner at zero boost (exact identity at boost=0 and
             continuous limit at boost=1e-13 across Python & Node JS, plus dynamic Table CIV
             & LaTeX narrative with zero 'diverges sharply' static claim).
          2. Apparent winner matches independent QUADPACK 2D numerical integration & 400k-draw
             Common-Random-Numbers Monte Carlo across positive/negative boosts (99.9192% default
             +1s, 90.5396% at r=0.88, pi_y=0.05, +1s, single-slot m=1, and single-unfunded m=M-1).
          3. High-precision single-slot browser-Python parity (< 1e-5 pp across Pi in
             {3000, 10000, 1000000} for M in {100, 1000}, m=1).
          4. Economically inconsistent NVCA records rejected in browser validator (duplicate
             periods/years, single incomplete series, 2021 fund count mutated from 1621 to 585
             with or without alpha recalculation, impossible top-k share s_k < k/N, reversed CIs,
             non-null synthetic CIs, and un-excluded firms_over_funds rows).
          5. Large-pool precision monotonicity (M=1,000,000, m=1 across Pi=25.0 -> 55.0155%,
             Pi=25.001 -> 55.0162%, Pi=100.0 -> 75.0542% in Python & Node JS).
          6. High-precision selection probability limit (M=10,000,000, m=1, Pi=1,000,000 ->
             99.7012% in Python & Node JS, zero 0.999999 ndtri clipping).
          7. Automatic expected-maximum multi-level refinement on economic bound violations
             (M=1,000,000, m=999,999, Pi=0.05 -> 4.862897486 without exception, plus final
             ValidationError retention when an unresolvable bound violation persists).
        """
        import copy
        import math
        import shutil
        import subprocess
        from unittest import mock
        from scipy import integrate, special, stats
        import script4_generate_pdf as s4
        from kingmaking import ValidationError, core, extensions, quadrature

        # ---------------------------------------------------------------------
        # 1 & 2. Apparent ex-post winner: zero-boost identity, independent 2D
        #        QUADPACK integration, and 400k-draw CRN Monte Carlo benchmarks
        # ---------------------------------------------------------------------
        n_1bn = float(core.kingmakers_n(1000.0, 1.25, 100.0, 100.0))
        pi_def = float(core.precision_valuation(n_1bn, 0.25, 1.0, 0.0))
        pi_r88 = float(core.precision_valuation(n_1bn, 0.05, 1.0, 0.88))

        def _independent_quadpack_apparent_winner(Pi_val: float, boost_val: float, m_val: int, M_val: int) -> float:
            """
            Independent composite Gauss-Legendre / QUADPACK reference evaluator of
            Pr(max_{j in funded} (Z_j + boost) > max_{k in unfunded} Z_k) conditioning on
            S_tilde_{(M-m:M)} = s_tilde without using _cached_legendre_right_tail_matrix.
            """
            gam = math.sqrt(max(float(Pi_val), 0.0))
            hyp = math.hypot(1.0, gam)
            a_b, b_b = M_val - m_val, m_val + 1
            n_bel = M_val - m_val - 1

            # 64-pt composite Gauss-Legendre over Beta quantile q in (0, 1)
            gx_q, gw_q = np.polynomial.legendre.leggauss(16)
            q_edges = (0.0, 0.02, 0.25, 0.75, 0.98, 1.0)
            q_pts, q_wts = [], []
            for qa, qb in zip(q_edges[:-1], q_edges[1:]):
                hq, mq = 0.5 * (qb - qa), 0.5 * (qb + qa)
                q_pts.append(mq + hq * gx_q)
                q_wts.append(hq * gw_q)
            q_arr = np.concatenate(q_pts)
            qw_arr = np.concatenate(q_wts)

            # Fine 4,000-point uniform midpoint z-grid (completely independent of Gauss-Legendre inner rules)
            z_lo = -11.5 - abs(boost_val)
            z_hi = 11.5 + abs(boost_val)
            n_unif = 4000
            dz = (z_hi - z_lo) / float(n_unif)
            z_vec = z_lo + (np.arange(n_unif, dtype=float) + 0.5) * dz
            zw_vec = np.full(n_unif, dz, dtype=float)
            phi_z = stats.norm.pdf(z_vec)
            w_vec = z_vec + float(boost_val)
            phi_w = stats.norm.pdf(w_vec)

            total_p = 0.0
            for qv, qwv in zip(q_arr, qw_arr):
                uv = float(special.betaincinv(a_b, b_b, qv))
                omuv = float(special.betaincinv(b_b, a_b, 1.0 - qv))
                st = float(special.ndtri(uv)) if uv <= 0.5 else -float(special.ndtri(omuv))
                sh = st * hyp
                gh = phi_z * stats.norm.cdf(gam * z_vec - sh) / max(omuv, 1e-300)
                gl = phi_w * stats.norm.cdf(sh - gam * w_vec) / max(uv, 1e-300)

                # Composite Simpson/GL cumulative integral via exact prefix weights
                dh = gh * zw_vec
                dl = gl * zw_vec
                th = max(float(np.sum(dh)), 1e-300)
                tl = max(float(np.sum(dl)), 1e-300)
                H_mid = np.clip((np.cumsum(dh) - 0.5 * dh) / th, 0.0, 1.0)
                L_mid = np.clip((np.cumsum(dl) - 0.5 * dl) / tl, 0.0, 1.0)
                B_mid = stats.norm.cdf(w_vec * hyp - gam * st)
                gu = B_mid * (L_mid ** n_bel if n_bel > 0 else 1.0)
                f_max = float(m_val) * (H_mid ** (m_val - 1) if m_val > 1 else 1.0) * (gh / th)
                total_p += float(qwv) * float(np.sum(gu * f_max * zw_vec))
            return total_p

        # Zero-boost exact identity & continuous limit across diverse (Pi, m, M)
        for pi_chk, m_chk, M_chk in (
            (pi_r88, 5, 100),
            (pi_def, 5, 100),
            (2.5, 1, 50),
            (1.5, 19, 20),
            (0.0, 5, 100),
            (0.04, 3, 30),
        ):
            true_p = quadrature.exact_prob_winner_funded(pi_chk, m=m_chk, M=M_chk)
            app_zero = quadrature.exact_prob_apparent_ex_post_winner(pi_chk, 0.0, m=m_chk, M=M_chk)
            app_tiny = quadrature.exact_prob_apparent_ex_post_winner(pi_chk, 1e-13, m=m_chk, M=M_chk)
            self.assertEqual(app_zero, true_p)
            self.assertLess(abs(app_tiny - true_p) * 100.0, 1e-5)

        self.assertEqual(quadrature.exact_prob_apparent_ex_post_winner(1.5, 1.0, m=20, M=20), 1.0)

        # Auditor positive-boost & zero-boost table values vs independent integration & 400k CRN Monte Carlo
        app_def_1 = quadrature.exact_prob_apparent_ex_post_winner(pi_def, 1.0, m=5, M=100) * 100.0
        app_r88_1 = quadrature.exact_prob_apparent_ex_post_winner(pi_r88, 1.0, m=5, M=100) * 100.0
        app_r88_0 = quadrature.exact_prob_apparent_ex_post_winner(pi_r88, 0.0, m=5, M=100) * 100.0
        app_r88_neg = quadrature.exact_prob_apparent_ex_post_winner(pi_r88, -0.5, m=5, M=100) * 100.0

        self.assertAlmostEqual(app_def_1, 99.9192, places=3)
        self.assertAlmostEqual(app_r88_1, 90.5396, places=3)
        self.assertAlmostEqual(app_r88_0, 42.9899, places=3)
        self.assertLess(app_r88_neg, app_r88_0)

        ind_def_1 = _independent_quadpack_apparent_winner(pi_def, 1.0, 5, 100) * 100.0
        ind_r88_1 = _independent_quadpack_apparent_winner(pi_r88, 1.0, 5, 100) * 100.0
        ind_m19_1 = _independent_quadpack_apparent_winner(1.5, 0.8, 19, 20) * 100.0
        app_m19_1 = quadrature.exact_prob_apparent_ex_post_winner(1.5, 0.8, m=19, M=20) * 100.0
        self.assertLess(abs(app_def_1 - ind_def_1), 5e-3)
        self.assertLess(abs(app_r88_1 - ind_r88_1), 5e-3)
        self.assertLess(abs(app_m19_1 - ind_m19_1), 5e-3)

        # 400,000-draw CRN Monte Carlo validation of positive & zero boost
        rng_mc = np.random.default_rng(202620)
        n_mc_tot = 400000
        b_mc = 20000
        hits_def1, hits_r88_1, hits_r88_0 = 0, 0, 0
        sd_def = 1.0 / math.sqrt(pi_def)
        sd_r88 = 1.0 / math.sqrt(pi_r88)
        for _ in range(n_mc_tot // b_mc):
            q_d = rng_mc.normal(0.0, 1.0, size=(b_mc, 100))
            e_d = rng_mc.normal(0.0, 1.0, size=(b_mc, 100))
            top_def = np.argpartition(q_d + sd_def * e_d, -5, axis=1)[:, -5:]
            mask_def = np.zeros((b_mc, 100), dtype=bool)
            np.put_along_axis(mask_def, top_def, True, axis=1)
            hits_def1 += int(np.sum(np.any(top_def == np.argmax(q_d + mask_def, axis=1)[:, None], axis=1)))

            top_r88 = np.argpartition(q_d + sd_r88 * e_d, -5, axis=1)[:, -5:]
            mask_r88 = np.zeros((b_mc, 100), dtype=bool)
            np.put_along_axis(mask_r88, top_r88, True, axis=1)
            hits_r88_1 += int(np.sum(np.any(top_r88 == np.argmax(q_d + mask_r88, axis=1)[:, None], axis=1)))
            hits_r88_0 += int(np.sum(np.any(top_r88 == np.argmax(q_d, axis=1)[:, None], axis=1)))

        mc_def_1 = 100.0 * hits_def1 / float(n_mc_tot)
        mc_r88_1 = 100.0 * hits_r88_1 / float(n_mc_tot)
        mc_r88_0 = 100.0 * hits_r88_0 / float(n_mc_tot)
        se_r88_1 = 100.0 * math.sqrt(0.9054 * (1.0 - 0.9054) / float(n_mc_tot))
        se_r88_0 = 100.0 * math.sqrt(0.4299 * (1.0 - 0.4299) / float(n_mc_tot))
        self.assertLess(abs(app_def_1 - mc_def_1), 0.03)
        self.assertLess(abs(app_r88_1 - mc_r88_1), 3.5 * se_r88_1)
        self.assertLess(abs(app_r88_0 - mc_r88_0), 3.5 * se_r88_0)

        # Verify extensions.simulate_dynamic_spawning_and_self_fulfilling exact curve & zero-boost identity
        spw_zero = extensions.simulate_dynamic_spawning_and_self_fulfilling(
            T_cohorts=4, n=6.0, funding_boost_sigma=0.0, n_sims=4000, seed=99
        )
        self.assertEqual(spw_zero["apparent_expost_winner_exact_pct"], spw_zero["true_winner_funded_pct"])

        # Dynamic Table CIV LaTeX narrative under 0, positive, and negative boost
        raw_manifest = core.load_results_manifest(core.RESULTS_JSON_PATH)
        m_tex_zero = copy.deepcopy(raw_manifest)
        m_tex_zero["active_config"]["funding_boost_sigma"] = 0.0
        m_tex_zero["section7_extensions"]["self_fulfilling_true_vs_apparent_win_pct"] = [42.9899, 42.9899]
        tex_sec7_zero = s4.build_table_sec7_tex(m_tex_zero)
        self.assertIn(r"$0\sigma_q$ compute boost", tex_sec7_zero)
        self.assertIn("(identity)", tex_sec7_zero)
        self.assertNotIn(r"$+1\sigma_q$", tex_sec7_zero)

        m_tex_neg = copy.deepcopy(raw_manifest)
        m_tex_neg["active_config"]["funding_boost_sigma"] = -0.5
        tex_sec7_neg = s4.build_table_sec7_tex(m_tex_neg)
        self.assertIn(r"$-0.5\sigma_q$ compute boost", tex_sec7_neg)

        # ---------------------------------------------------------------------
        # 5 & 6. Extreme candidate pools (M = 1e6, 1e7): precision monotonicity
        #        across Pi=25 seam & high-precision selection limit (99.7012%)
        # ---------------------------------------------------------------------
        p_1m_25 = quadrature.exact_prob_winner_funded(25.0, m=1, M=1_000_000) * 100.0
        p_1m_25001 = quadrature.exact_prob_winner_funded(25.001, m=1, M=1_000_000) * 100.0
        p_1m_100 = quadrature.exact_prob_winner_funded(100.0, m=1, M=1_000_000) * 100.0
        p_10m_1m = quadrature.exact_prob_winner_funded(1_000_000.0, m=1, M=10_000_000) * 100.0

        self.assertAlmostEqual(p_1m_25, 55.0155, places=3)
        self.assertAlmostEqual(p_1m_25001, 55.0162, places=3)
        self.assertAlmostEqual(p_1m_100, 75.0542, places=3)
        self.assertAlmostEqual(p_10m_1m, 99.7012, places=3)
        self.assertLess(p_1m_25, p_1m_25001)
        self.assertLess(p_1m_25001, p_1m_100)
        self.assertLess(
            abs(p_10m_1m - quadrature.exact_prob_winner_funded(1_000_000.0, m=1, M=10_000_000, n_quad=144) * 100.0),
            1e-6,
        )

        # ---------------------------------------------------------------------
        # 7. Automatic expected-maximum multi-level refinement on economic bounds
        # ---------------------------------------------------------------------
        emax_320 = quadrature.exact_expected_max_funded_quality(0.05, m=999_999, M=1_000_000, n_grid=320)
        emax_640 = quadrature.exact_expected_max_funded_quality(0.05, m=999_999, M=1_000_000, n_grid=640)
        self.assertAlmostEqual(emax_320, 4.862897486, places=8)
        self.assertLess(abs(emax_320 - emax_640), 1e-8)

        # Verify unresolvable economic-bound failure exhausts all 3 levels and retains ValidationError
        unres_calls = {"n": 0}

        def _unresolvable_bound_violation(*args, **kwargs):
            unres_calls["n"] += 1
            return -0.25, 1.0, 0.0

        with mock.patch.object(quadrature, "_eval_spectral_expected_std_max", side_effect=_unresolvable_bound_violation):
            with self.assertRaises(ValidationError):
                quadrature.exact_expected_max_funded_quality(0.05, m=5, M=100)
        self.assertEqual(unres_calls["n"], 3)

        # ---------------------------------------------------------------------
        # 3 & 4 (plus 1, 2, 5, 6 in Node JS): Browser-Python high-precision
        #       single-slot parity, apparent-winner parity, dynamic zero-boost
        #       DOM narrative, and NVCA structural invariant mutation rejection
        # ---------------------------------------------------------------------
        tpl_path = os.path.join(BASE_DIR, "kingmaking", "simulator_template.html")
        sim_base_html = s4.build_simulator_html(raw_manifest, tpl_path)

        z_manifest = copy.deepcopy(raw_manifest)
        z_manifest["mode"] = "scenario"
        z_manifest["active_config"]["mode"] = "scenario"
        z_manifest["active_config"]["r_risk"] = 0.88
        z_manifest["active_config"]["pi_y"] = 0.05
        z_manifest["active_config"]["funding_boost_sigma"] = 0.0
        sim_zero_boost_html = s4.build_simulator_html(z_manifest, tpl_path)

        modest_manifest = copy.deepcopy(raw_manifest)
        modest_manifest["mode"] = "scenario"
        modest_manifest["active_config"]["mode"] = "scenario"
        modest_manifest["active_config"]["funding_boost_sigma"] = 0.02
        sim_modest_boost_html = s4.build_simulator_html(modest_manifest, tpl_path)

        neg_manifest = copy.deepcopy(raw_manifest)
        neg_manifest["mode"] = "scenario"
        neg_manifest["active_config"]["mode"] = "scenario"
        neg_manifest["active_config"]["funding_boost_sigma"] = -0.5
        sim_neg_boost_html = s4.build_simulator_html(neg_manifest, tpl_path)

        def _build_nvca_mutated_html(mut_fn):
            mc = copy.deepcopy(raw_manifest)
            mut_fn(mc["formalized_extensions"]["nvca_bootstrap_records"], mc)
            return s4.build_simulator_html(mc, tpl_path)

        nvca_mutations = {
            "duplicate_period": _build_nvca_mutated_html(lambda recs, _: recs.append(copy.deepcopy(recs[6]))),
            "duplicate_year_numeric": _build_nvca_mutated_html(
                lambda recs, _: recs.append(dict(copy.deepcopy(recs[6]), period="2021-dup"))
            ),
            "single_incomplete_series": _build_nvca_mutated_html(
                lambda recs, _: recs.__setitem__(slice(None), copy.deepcopy([r for r in recs if r["period"] == "2025"]))
            ),
            "n2021_changed_to_585_stale_alpha": _build_nvca_mutated_html(
                lambda recs, _: [r.__setitem__("total_funds", 585) for r in recs if r["period"] == "2021"]
            ),
            "n2021_changed_to_585_recalc_alpha": _build_nvca_mutated_html(
                lambda recs, _: [
                    (
                        r.__setitem__("total_funds", 585),
                        r.__setitem__("alpha_lorenz", float(core.pareto_alpha_from_top_share(10.0 / 585.0, 0.13))),
                    )
                    for r in recs
                    if r["period"] == "2021"
                ]
            ),
            "impossible_top_k_share": _build_nvca_mutated_html(
                lambda recs, _: [r.__setitem__("top_k_capital_share", 0.001) for r in recs if r["period"] == "2021"]
            ),
            "reversed_alpha_ci": _build_nvca_mutated_html(
                lambda recs, _: [
                    (
                        r.__setitem__("alpha_ci95_lo", 1.95),
                        r.__setitem__("alpha_ci95_hi", 1.10),
                    )
                    for r in recs
                    if r["period"] == "2021"
                ]
            ),
            "reversed_fstar_ci": _build_nvca_mutated_html(
                lambda recs, _: [
                    (
                        r.__setitem__("F_star_ci95_lo_m", 1500.0),
                        r.__setitem__("F_star_ci95_hi_m", 400.0),
                    )
                    for r in recs
                    if r["period"] == "2021"
                ]
            ),
            "synthetic_with_nonnull_ci": _build_nvca_mutated_html(
                lambda recs, _: [r.__setitem__("alpha_se", 0.12) for r in recs if r["period"] == "2019"]
            ),
            "firm_row_marked_calibratable": _build_nvca_mutated_html(
                lambda recs, _: [
                    r.__setitem__("excluded_from_structural_calibration", False)
                    for r in recs
                    if r["period"] == "2026-Q1"
                ]
            ),
        }

        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin)
        if node_bin:
            js_r20 = r"""
const fs = require("fs");
function bootFast(html) {
  const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
  const elements = new Map();
  function makeEl(id, initProps = {}) {
    const el = Object.assign({
      id, value: "1.25", min: "0.001", max: "250", step: "any", innerHTML: "", textContent: "",
      style: { setProperty(){} }, dataset: {},
      setAttribute(k, v){ this[k] = String(v); }, getAttribute(k){ return this[k] || ""; },
      appendChild(){}, remove(){},
      classList: { toggle(){}, add(){}, remove(){}, contains(){ return false; } },
      addEventListener(){}, querySelector(){ return makeEl("c"); }, querySelectorAll(){ return []; },
      getBoundingClientRect(){ return { width: 640, height: 320, left: 0, top: 0 }; }
    }, initProps);
    elements.set(id, el);
    return el;
  }
  for (const [id, defVal] of [["sl-F","3.0"],["sl-alpha","1.25"],["sl-rho0","0.20"],["sl-phi","0.30"],["sl-r","0.00"],["sl-piy","0.25"],["sl-delta","0.50"],["sl-nref","100"]]) {
    const m = html.match(new RegExp('<input id="' + id + '"[^>]*value="([^"]+)"'));
    makeEl(id, { value: m ? m[1] : defVal });
  }
  global.HTMLElement = function(){};
  global.requestAnimationFrame = (fn)=>fn();
  global.navigator = { clipboard: { writeText: async()=>{} } };
  global.window = { addEventListener(){}, innerWidth: 1440 };
  global.document = {
    createElement: (t) => makeEl(t), createElementNS: (_, t) => makeEl(t),
    getElementById: (id) => elements.get(id) || makeEl(id),
    querySelector: (s) => makeEl(s), querySelectorAll(){ return []; }, addEventListener(){}
  };
  global.window.document = global.document;
  const fn = new Function(script + "\nreturn { probWinnerFunded, exactMaxFundedAndApparentWin, getValidatedNvcaRecords };");
  const api = fn();
  return { api, elements };
}
const inp = JSON.parse(fs.readFileSync(0, "utf8"));
const base = bootFast(inp.baseHtml);
const jsProbs = inp.probCases.map((c) => base.api.probWinnerFunded(c.Pi, c.m, c.M) * 100.0);
const jsApps = inp.appCases.map((c) => base.api.exactMaxFundedAndApparentWin(c.Pi, c.boost, c.m, c.M).apparentWinPct);
const baseValid = base.api.getValidatedNvcaRecords().valid;
const baseCiv = base.elements.get("tbody-table-civ").innerHTML;

const zeroB = bootFast(inp.zeroHtml);
const zeroCiv = zeroB.elements.get("tbody-table-civ").innerHTML;
const zeroSub7a = zeroB.elements.get("sub-fig7a").innerHTML;

const modB = bootFast(inp.modestHtml);
const modCiv = modB.elements.get("tbody-table-civ").innerHTML;

const negB = bootFast(inp.negHtml);
const negCiv = negB.elements.get("tbody-table-civ").innerHTML;

const mutOut = {};
for (const [k, hMut] of Object.entries(inp.mutHtmls)) {
  const b = bootFast(hMut);
  mutOut[k] = {
    valid: b.api.getValidatedNvcaRecords().valid,
    diii: b.elements.get("tbody-table-diii").innerHTML,
    fig9a: b.elements.get("stage-fig9a").innerHTML
  };
}
process.stdout.write(JSON.stringify({
  baseValid, jsProbs, jsApps, baseCiv, zeroCiv, zeroSub7a, modCiv, negCiv, mutOut
}));
"""
            prob_cases_20 = [
                {"M": 100, "m": 1, "Pi": 10000.0},
                {"M": 1000, "m": 1, "Pi": 3000.0},
                {"M": 1000, "m": 1, "Pi": 10000.0},
                {"M": 1000, "m": 1, "Pi": 1000000.0},
                {"M": 1000000, "m": 1, "Pi": 25.0},
                {"M": 1000000, "m": 1, "Pi": 25.001},
                {"M": 1000000, "m": 1, "Pi": 100.0},
                {"M": 10000000, "m": 1, "Pi": 1000000.0},
            ]
            app_cases_20 = [
                {"M": 100, "m": 5, "Pi": pi_def, "boost": 1.0},
                {"M": 100, "m": 5, "Pi": pi_r88, "boost": 1.0},
                {"M": 100, "m": 5, "Pi": pi_r88, "boost": 0.0},
                {"M": 100, "m": 5, "Pi": pi_r88, "boost": 1e-13},
                {"M": 100, "m": 5, "Pi": pi_r88, "boost": -0.5},
                {"M": 50, "m": 1, "Pi": 2.5, "boost": 1.0},
                {"M": 20, "m": 19, "Pi": 1.5, "boost": 0.8},
            ]
            pr20 = subprocess.run(
                [node_bin, "-e", js_r20],
                input=json.dumps({
                    "baseHtml": sim_base_html,
                    "zeroHtml": sim_zero_boost_html,
                    "modestHtml": sim_modest_boost_html,
                    "negHtml": sim_neg_boost_html,
                    "probCases": prob_cases_20,
                    "appCases": app_cases_20,
                    "mutHtmls": nvca_mutations,
                }),
                cwd=BASE_DIR,
                capture_output=True,
                text=True,
            )
            self.assertEqual(pr20.returncode, 0, f"Node Round-20 probe failed: {pr20.stderr}")
            r20_out = json.loads(pr20.stdout)
            self.assertTrue(r20_out["baseValid"])

            for c_p, js_p in zip(prob_cases_20, r20_out["jsProbs"]):
                py_p = quadrature.exact_prob_winner_funded(c_p["Pi"], m=c_p["m"], M=c_p["M"]) * 100.0
                self.assertLess(abs(js_p - py_p), 1e-5, f"High-precision/extreme-M JS mismatch on {c_p}: {js_p} vs {py_p}")

            # Verify strict large-pool JS monotonicity across Pi=25 seam
            self.assertLess(r20_out["jsProbs"][4], r20_out["jsProbs"][5])
            self.assertLess(r20_out["jsProbs"][5], r20_out["jsProbs"][6])
            self.assertAlmostEqual(r20_out["jsProbs"][7], 99.7012, places=3)

            for c_a, js_a in zip(app_cases_20, r20_out["jsApps"]):
                py_a = quadrature.exact_prob_apparent_ex_post_winner(c_a["Pi"], c_a["boost"], m=c_a["m"], M=c_a["M"]) * 100.0
                self.assertLess(abs(js_a - py_a), 1e-5, f"Apparent-winner JS mismatch on {c_a}: {js_a} vs {py_a}")

            # Zero-boost DOM identity & dynamic narrative assertions
            self.assertIn("True winner funded 42.99% vs. apparent ex-post winner 42.99%", r20_out["zeroCiv"])
            self.assertIn("Δ = 0.00 pp; exact identity", r20_out["zeroCiv"])
            self.assertIn("coincide identically", r20_out["zeroCiv"])
            self.assertNotIn("diverges sharply", r20_out["zeroCiv"])
            self.assertIn("coinciding identically", r20_out["zeroSub7a"])
            self.assertIn("self-fulfilling wedge", r20_out["baseCiv"])
            self.assertIn("modest wedge", r20_out["modCiv"])
            self.assertIn("Negative post-funding treatment", r20_out["negCiv"])

            # Every controlled NVCA mutation must fail validation and render unavailable notice
            for mut_name, mut_res in r20_out["mutOut"].items():
                self.assertFalse(mut_res["valid"], f"NVCA mutation {mut_name!r} was erroneously accepted!")
                self.assertIn("unavailable or malformed", mut_res["diii"], f"Missing unavailable notice in Table DIII for {mut_name!r}")
                self.assertIn("unavailable or malformed", mut_res["fig9a"], f"Missing unavailable notice in Fig 9a for {mut_name!r}")
                self.assertNotIn("Calibratable", mut_res["diii"], f"Calibratable badge leaked under NVCA mutation {mut_name!r}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
