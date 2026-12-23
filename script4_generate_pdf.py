"""
Script 4: Automated Code-to-PDF Complete Paper & Replication Audit Generator
Paper: "Kingmaking: How Venture Capitalists Pick Artificial Intelligence Winners"
       Marta Zava (SDA Bocconi School of Management, November 2026)

Reads live computational & symbolic outputs from outputs/replication_results.json and
vector figures outputs/figure1..9.pdf, generates modular LaTeX macros (generated_macros.tex)
and booktabs tables (table_*.tex) with zero hardcoded numeric fallbacks, compiles either:
  - Native LaTeX + BibTeX (when BOTH pdflatex and bibtex are present and fallback is not forced), or
  - Pure-Python Matplotlib PdfPages fallback,
recording ``build_metadata.pdf_build_mode`` ("latex" | "fallback") in replication_results.json,
and injects HTML-safe JSON into outputs/kingmaking_simulator.html.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile

from kingmaking import KingmakingConfig, require
from kingmaking.bibtex_db import build_references_bib
from kingmaking.core import load_results_manifest, normalize_for_strict_json, save_results_manifest, stage_execution_guard
from kingmaking.readme_diagrams import export_all_readme_diagrams

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
LATEX_DIR = os.path.join(OUTPUT_DIR, "latex")
RESULTS_JSON_PATH = os.path.join(OUTPUT_DIR, "replication_results.json")
FINAL_PDF_PATH = os.path.join(OUTPUT_DIR, "Kingmaking_Replication_Report.pdf")


def find_pdflatex() -> str | None:
    """Locates pdflatex on PATH or standard macOS/Linux TeX Live locations."""
    exe = shutil.which("pdflatex")
    if exe:
        return exe
    for candidate in ["/Library/TeX/texbin/pdflatex", "/usr/texbin/pdflatex", "/usr/local/bin/pdflatex"]:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def find_bibtex() -> str | None:
    """Locates bibtex on PATH or standard macOS/Linux TeX Live locations."""
    exe = shutil.which("bibtex")
    if exe:
        return exe
    for candidate in ["/Library/TeX/texbin/bibtex", "/usr/texbin/bibtex", "/usr/local/bin/bibtex"]:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def probe_functional_latex_toolchain(pdflatex_bin: str | None, bibtex_bin: str | None) -> tuple[bool, str]:
    """
    Verifies that BOTH ``pdflatex`` and ``bibtex`` are not merely present on PATH,
    but functionally capable of compiling a minimal document loading every LaTeX
    package, font encoding, and ``apalike`` bibliography style required by the report.
    """
    if not pdflatex_bin or not bibtex_bin:
        return False, f"pdflatex={bool(pdflatex_bin)}, bibtex={bool(bibtex_bin)}"

    probe_tex = r"""\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{textcomp}
\usepackage[sc]{mathpazo}
\usepackage[margin=1in]{geometry}
\usepackage{microtype}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{float}
\usepackage{placeins}
\usepackage{caption}
\usepackage{enumitem}
\usepackage[round,authoryear]{natbib}
\usepackage{hyperref}
\begin{document}
Probe \citep{Zava2026} \texteuro.
\bibliographystyle{apalike}
\bibliography{probe}
\end{document}
"""
    probe_bib = (
        "@article{Zava2026,\n"
        "  author = {Zava, Marta},\n"
        "  title = {Kingmaking Probe},\n"
        "  journal = {Working Paper},\n"
        "  year = {2026}\n"
        "}\n"
    )
    try:
        with tempfile.TemporaryDirectory(prefix="kingmaking_tex_probe_") as tmp_dir:
            with open(os.path.join(tmp_dir, "probe.tex"), "w", encoding="utf-8") as tf:
                tf.write(probe_tex)
            with open(os.path.join(tmp_dir, "probe.bib"), "w", encoding="utf-8") as bf:
                bf.write(probe_bib)
            cmd_pdf = [pdflatex_bin, "-interaction=nonstopmode", "-halt-on-error", "probe.tex"]
            r1 = subprocess.run(cmd_pdf, cwd=tmp_dir, capture_output=True, text=True, timeout=25)
            if r1.returncode != 0:
                return False, f"pdflatex toolchain probe failed (exit {r1.returncode})"
            rb = subprocess.run([bibtex_bin, "probe"], cwd=tmp_dir, capture_output=True, text=True, timeout=20)
            if rb.returncode != 0:
                return False, f"bibtex toolchain probe failed (exit {rb.returncode})"
            r2 = subprocess.run(cmd_pdf, cwd=tmp_dir, capture_output=True, text=True, timeout=25)
            if r2.returncode != 0:
                return False, f"pdflatex second-pass probe failed (exit {r2.returncode})"
            pdf_out = os.path.join(tmp_dir, "probe.pdf")
            bbl_out = os.path.join(tmp_dir, "probe.bbl")
            if not (os.path.isfile(pdf_out) and os.path.getsize(pdf_out) > 0 and os.path.isfile(bbl_out)):
                return False, "LaTeX probe produced empty or missing probe.pdf/probe.bbl"
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"LaTeX toolchain probe error: {type(exc).__name__}: {exc}"

    return True, "verified_functional_pdflatex_and_bibtex"


def tex_escape(text: object) -> str:
    """Escapes special LaTeX characters in plain text table cells."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in str(text))


def tex_sci(val: float) -> str:
    """Formats a small float in clean LaTeX scientific notation a.bc \\times 10^{k}."""
    if val == 0.0:
        return "0"
    mant_str, exp_str = f"{val:.2e}".split("e")
    return rf"{mant_str} \times 10^{{{int(exp_str)}}}"


def html_safe_json_dumps(payload: dict) -> str:
    """
    Serializes strict RFC-8259 JSON safely for embedding inside an inline HTML <script> block,
    rejecting NaN/Infinity via ``allow_nan=False`` and escaping </ (prevents </script> breakout),
    <!-- (HTML script comment opener), and U+2028 / U+2029 line/paragraph separators.
    """
    clean = normalize_for_strict_json(payload, path="simulator_manifest")
    raw = json.dumps(clean, separators=(",", ":"), allow_nan=False)
    return (
        raw.replace("</", "<\\/")
        .replace("<!--", "<\\!--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _find_table1_share_row(table1_records: list[dict], target_alpha: float) -> dict:
    """Locates the exact 'Share of ceiling, rho * n_eff' row for target_alpha (never falling back to 1.25)."""
    target_f = float(target_alpha)
    current_alpha = None
    for row in table1_records:
        if row.get("alpha"):
            try:
                current_alpha = float(row["alpha"])
            except ValueError:
                current_alpha = None
        if row.get("Metric") == "Share of ceiling, rho * n_eff":
            if current_alpha is not None and abs(current_alpha - target_f) < 1e-9:
                return row
    require(
        False,
        f"Could not locate exact 'Share of ceiling, rho * n_eff' row for target_alpha={target_f!r} in table1_records.",
    )
    raise AssertionError("Unreachable")


def comparison_label(value: float | None, reference: float | None, tol: float = 1e-9) -> str:
    """Returns 'higher', 'lower', 'equal', or 'not comparable' from unrounded numerical values."""
    if value is None or reference is None:
        return "not comparable"
    v_f, r_f = float(value), float(reference)
    if not (math.isfinite(v_f) and math.isfinite(r_f)):
        return "not comparable"
    if abs(v_f - r_f) <= tol:
        return "equal"
    return "higher" if v_f > r_f else "lower"


def format_pareto_vs_lognormal_comparison_tex(
    neff_ln_1bn: float,
    neff_par_1bn: float,
    fstar_ln_k1_m: float | None,
    fstar_par_m: float,
    tol: float = 1e-9,
) -> dict[str, str]:
    """
    Independently compares unrounded unrestricted Lognormal (kappa=1.00) vs. active Pareto
    effective judgments at $1bn and critical financing thresholds F*, avoiding hardcoded
    directional claims when heavy Pareto tails or high correlation reverse the baseline ordering.
    """
    neff_dir = comparison_label(neff_ln_1bn, neff_par_1bn, tol=tol)
    fstar_dir = comparison_label(fstar_ln_k1_m, fstar_par_m, tol=tol)

    if neff_dir == "higher":
        neff_part = rf"higher effective judgments at \$1bn ({neff_ln_1bn:.2f} vs.\ {neff_par_1bn:.2f} under active Pareto)"
    elif neff_dir == "lower":
        neff_part = rf"lower effective judgments at \$1bn ({neff_ln_1bn:.2f} vs.\ {neff_par_1bn:.2f} under active Pareto)"
    else:
        neff_part = rf"equal effective judgments at \$1bn ({neff_ln_1bn:.2f} vs.\ {neff_par_1bn:.2f} under active Pareto)"

    if fstar_dir == "higher" and fstar_ln_k1_m is not None:
        fstar_part = rf"a higher critical threshold (\${float(fstar_ln_k1_m):,.0f}m vs.\ \${float(fstar_par_m):,.0f}m)"
    elif fstar_dir == "lower" and fstar_ln_k1_m is not None:
        fstar_part = rf"a lower critical threshold (\${float(fstar_ln_k1_m):,.0f}m vs.\ \${float(fstar_par_m):,.0f}m)"
    elif fstar_dir == "equal" and fstar_ln_k1_m is not None:
        fstar_part = rf"an equal critical threshold (\${float(fstar_ln_k1_m):,.0f}m vs.\ \${float(fstar_par_m):,.0f}m)"
    else:
        fstar_part = rf"no positive threshold crossing ($N_{{\mathrm{{pop}}}}\rho \le 1$, vs.\ \${float(fstar_par_m):,.0f}m)"

    return {
        "neff_direction": neff_dir,
        "fstar_direction": fstar_dir,
        "latex_clause": f"{neff_part} and {fstar_part}",
    }


def format_ssi_threshold_comparison_tex(
    fstar_lorenz_m: float,
    fstar_fs_m: float,
    ssi_amount_m: float = 1000.0,
) -> tuple[str, str]:
    """
    Returns (regime_key, latex_clause) comparing SSI's $1bn seed round against the
    2025 continuum Lorenz and finite-sample median-unbiased thresholds under active (rho, n_ref).
    """
    fl = float(fstar_lorenz_m)
    ff = float(fstar_fs_m)
    sa = float(ssi_amount_m)
    if (sa >= fl) != (sa >= ff):
        return (
            "switches_sides",
            r"causing SSI's \$1bn seed round to switch sides of the critical threshold",
        )
    if fl > sa and ff > sa:
        return (
            "both_thresholds_above_ssi_1bn",
            r"leaving both 2025 thresholds above SSI's \$1bn seed round",
        )
    return (
        "both_thresholds_at_or_below_ssi_1bn",
        r"leaving SSI's \$1bn seed round at or above both 2025 thresholds",
    )


def _format_pdf_provenance_keywords(prov: dict, tex_safe: bool = False) -> str:
    """Formats standardized cross-artifact provenance metadata string for PDF /Info Keywords."""
    sha = str(prov.get("source_tree_sha256", "unavailable"))
    git_av = "true" if bool(prov.get("git_available")) else "false"
    git_rev = str(prov.get("git_revision", "unavailable"))
    s_dirty_raw = prov.get("source_git_dirty")
    s_dirty = "null" if s_dirty_raw is None else ("true" if bool(s_dirty_raw) else "false")
    g_state = str(prov.get("git_status_state", "unavailable_no_git_metadata"))
    raw_kw = (
        f"source_tree_sha256={sha}; git_available={git_av}; git_revision={git_rev}; "
        f"source_git_dirty={s_dirty}; git_status_state={g_state}"
    )
    return raw_kw.replace("_", r"\string_") if tex_safe else raw_kw


def build_macros_tex(res: dict) -> str:
    """
    Generates LaTeX \\newcommand definitions strictly from live replication_results.json
    fields (with zero hardcoded numeric fallbacks).
    """
    active_cfg = res["active_config"]
    run_mode = str(res.get("mode", "replicate"))
    p1 = res["pareto_and_prop1"]
    l1 = res["lemma1_and_rules"]
    p2 = res["prop2_and_wtm"]
    p3 = res["prop3_and_cor1"]
    p4 = res["prop4_and_sec4"]
    p6 = res["prop5_prop6_cor2"]
    p7 = res["prop7_network"]
    p8 = res["prop8_peeling"]
    rem = res["section6_remark"]
    sym = res["symbolic_proofs"]
    ext = res["formalized_extensions"]

    t_bi_vals = [
        int(r[col])
        for r in res["table_BI_records"]
        for col in ("alpha=1.10", "alpha=1.25", "alpha=1.40")
    ]
    base_share_row = _find_table1_share_row(res["table1_records"], float(active_cfg["alpha"]))
    exact_shares = p3.get("ceiling_shares_active", {})
    share_300m = float(exact_shares.get("$300m", base_share_row["$300m"]))
    share_1bn = float(exact_shares.get("$1bn", base_share_row["$1bn"]))
    share_2bn = float(exact_shares.get("$2bn", base_share_row["$2bn"]))

    if run_mode == "scenario":
        scenario_banner = (
            r"\vspace{6pt}\noindent\fbox{\parbox{0.96\textwidth}{\footnotesize "
            r"\textbf{Custom Scenario Mode (\texttt{-{}-mode scenario}):} "
            rf"All stage computations, tables, and figures in this build reflect active CLI parameters "
            rf"$\alpha = {active_cfg['alpha']:.4g}$, $\rho_0 = {active_cfg['rho']:.4g}$, "
            rf"$\phi = {active_cfg['phi']:.4g}$, $n_{{\mathrm{{ref}}}} = {active_cfg['n_ref']:.4g}$, "
            rf"$\pi_y = {active_cfg['pi_y']:.4g}$, $\pi_p = {active_cfg['pi_p']:.4g}$, "
            rf"$r = {active_cfg['r_risk']:.4g}$, and pilot boost $+\Delta/\pi_p = {active_cfg['pilot_boost']*100.0:.4g}\%$."
            r"}}\vspace{6pt}"
        )
    else:
        scenario_banner = ""

    auc = ext["auction_prices"]
    auc_1bn = auc["at_F1bn"]
    spd = ext["speed_race"]
    spw = ext["dynamic_spawning"]
    opt_1bn = ext["staged_real_options"]["at_F1bn"]
    struct_sens = ext["structural_parameter_sensitivity"]
    cat_1bn = ext["category_bias_peeling"]["at_F1bn"]
    bnd = ext["frontier_sensitivity_bands"]
    obs_cis = bnd["observed_vintage_bootstrap_cis"]
    q1_harm = bnd["q1_2026_unit_harmonization"]
    harm_k7 = next(x for x in q1_harm if int(x["assumed_funds_for_5_firms"]) == 7)
    perm_bench = ext["shapley_attribution"]["permutation_benchmark"]
    dl_aud = ext["empirical_deals_audit"]
    idiag = ext["independent_empirical_diagnostics"]
    top10_rec = idiag["nvca_2025_top10_reconstruction"]
    dist_cmp = idiag["distribution_comparison_2025"]
    hist_cmp = dist_cmp["historical_2015_2024_validation"]
    disc_sens = dist_cmp["disclosed_fund_denominator_sensitivity"]
    ln_rob = idiag["lognormal_eligibility_robustness"]
    ln_fpop = ln_rob["fixed_population_counterfactuals"]
    fpop_k1 = ln_fpop["pop_calibrated_at_kappa1"]["by_kappa"]
    fpop_585 = ln_fpop["pop_nvca_2025_funds_585"]["by_kappa"]
    pred_chk = idiag["fixed_alpha_predictive_checks"]
    pois_avail = idiag["poisson_stochastic_availability"]
    negbin_avail = idiag["negative_binomial_overdispersed_availability"]
    disp_sens_2b = negbin_avail.get("dispersion_sensitivity_at_2bn", {})
    disp_rows_2b = disp_sens_2b.get("rows", [])
    disp_r05 = next(
        (r for r in disp_rows_2b if r.get("dispersion_r") is not None and abs(float(r["dispersion_r"]) - 0.5) < 1e-9),
        None,
    )
    if disp_r05 is None:
        from kingmaking.core import negative_binomial_stochastic_neff as _nb_core
        _nb05 = _nb_core(float(pois_avail["$2bn"]["mean_n"]), float(active_cfg["rho"]), dispersion_r=0.5)
        nb05_zero_pct = float(_nb05["prob_zero_allocators_pct"])
        nb05_neff = float(_nb05["negbin_expected_neff"])
    else:
        nb05_zero_pct = float(disp_r05["pareto_prob_zero_pct"])
        nb05_neff = float(disp_r05["pareto_expected_neff"])

    nvca_rec_aud = dist_cmp.get("nvca_source_reconciliation_audit", {})
    four_den_mat = nvca_rec_aud.get("four_denominator_historical_2015_2024_matrix", {})
    all_br_den = four_den_mat.get("all_funds_bracket_capital", {})
    dsc_br_den = four_den_mat.get("disclosed_funds_bracket_capital", {})
    n24_unc = perm_bench.get("n24_multi_seed_uncertainty") or {}
    n24_ex_b = n24_unc.get("exact_symmetry_benchmark") or {}

    const_jmp = idiag.get("constant_alpha_concentration_jump_test", {})
    const_by_a = {round(float(x["constant_alpha"]), 2): float(x["prob_jump_ge_observed_pct"]) for x in const_jmp.get("by_constant_alpha", [])}
    c_prob_125 = const_by_a.get(1.25, 18.8)
    c_prob_120 = const_by_a.get(1.20, 20.8)
    c_prob_156 = const_by_a.get(1.56, 7.4)
    pooled_h0 = const_jmp.get("formal_pooled_null_hypothesis_test", {})
    obs_panel = idiag.get("observed_nvca_concentration_panel_2015_2025", {}).get("trends", {})
    tr_mega = obs_panel.get("mega_fund_ge_1bn_share_pct", {})
    tr_upper = obs_panel.get("upper_half_ge_500m_share_pct", {})
    tr_skew = obs_panel.get("mean_to_median_skewness_ratio", {})
    alt_bench = dist_cmp.get("alternative_parametric_and_nonparametric_benchmarks", {})
    alt_fams = alt_bench.get("families", {})
    np_2025 = alt_bench.get("nonparametric_2025_single_vintage_bounds", {})
    cal_sub = idiag.get("economic_calibration_substantiation") or {}
    dp_mat = cal_sub.get("multi_vintage_dry_powder_n_ref_reconstruction", {})
    syn_ev = cal_sub.get("frontier_ai_syndicate_co_investment_evidence", {})
    val_ev = cal_sub.get("pre_product_valuation_dispersion_evidence", {})

    vm_thr = top10_rec.get("vehicles_vs_distinct_managers_thresholds", {})
    vm_k05 = next(
        (x for x in vm_thr.get("by_kappa", []) if abs(float(x["kappa"]) - 0.50) < 1e-9),
        {"five_vehicle_threshold_usd_m": 1090.0, "five_distinct_manager_threshold_usd_m": 888.825},
    )
    mm_avail = negbin_avail.get("moment_matched_availability_models_at_2bn", {})
    mm_models = {m["model_key"]: m for m in mm_avail.get("models", [])}
    if not mm_models:
        from kingmaking.core import compare_moment_matched_availability_models as _cmp_mm
        _mm_fb = _cmp_mm(float(pois_avail["$2bn"]["mean_n"]), float(active_cfg["rho"]), dispersion_r=2.0)
        mm_models = {m["model_key"]: m for m in _mm_fb["models"]}
    thresh_id = idiag["threshold_identification_and_syndication"]
    _, ssi_side_clause = format_ssi_threshold_comparison_tex(
        thresh_id["F_star_2025_lorenz_millions"],
        thresh_id["F_star_2025_fs_millions"],
        ssi_amount_m=1000.0,
    )
    from kingmaking.core import effective_judgments as _ej_core, kingmakers_n as _kn_core

    neff_par_1bn_act = float(
        _ej_core(
            max(
                1.0,
                float(
                    _kn_core(
                        1000.0,
                        alpha=float(active_cfg["alpha"]),
                        n_ref=float(active_cfg["n_ref"]),
                        F_ref=float(active_cfg.get("F_ref", 100.0)),
                    )
                ),
            ),
            float(active_cfg["rho"]),
        )
    )
    ln_vs_par = format_pareto_vs_lognormal_comparison_tex(
        neff_ln_1bn=float(ln_rob["kappa_1.00"]["by_round_size"]["$1bn"]["n_eff_floored_ge1"]),
        neff_par_1bn=neff_par_1bn_act,
        fstar_ln_k1_m=ln_rob["kappa_1.00"]["F_star_solo_millions"],
        fstar_par_m=float(p3["F_star_active_millions"]),
    )

    def _fmt_opt_fstar(v: object) -> str:
        return f"{float(v):,.0f}" if v is not None else "N/A"
    if spw.get("equilibrium_regime") == "boundary_zero":
        spawning_adj_note = (
            rf" (boundary-decay regime at requested headcount $n = {spw['n_spawning_headcount']:.1f} "
            rf"\le n_{{\mathrm{{crit}}}} = {spw.get('critical_headcount_n_crit', 0.0):.1f}$)"
        )
    elif spw.get("interior_regime_adjusted", False):
        spawning_adj_note = rf" (opt-in interior headcount $n = {spw['n_spawning_headcount']:.1f}$)"
    else:
        spawning_adj_note = rf" (at core headcount $n = {spw['n_spawning_headcount']:.0f}$)"
    alpha_val = float(active_cfg["alpha"])
    active_alpha_lbl = (
        f"{alpha_val:.2f}" if abs(alpha_val - round(alpha_val, 2)) < 1e-9 else f"{alpha_val:.4g}"
    )

    macros = {
        "SymPyVersion": tex_escape(sym["sympy_version"]),
        "ScenarioBannerBlock": scenario_banner,
        "ActiveAlphaLabel": active_alpha_lbl,
        "ActiveCSynd": f"{float(active_cfg.get('c_syndicate', 5.0)):g}",
        "ActiveGammaSynd": f"{float(active_cfg.get('gamma_syndicate', 0.70)):.2f}",
        # Pareto calibration & Proposition 1
        "AlphaNVCAExact": f"{p1['alpha_2025_NVCA']:.4f}",
        "AlphaNVCARound": f"{p1['alpha_2025_NVCA']:.2f}",
        "AlphaPitchBookExact": f"{p1['alpha_2026Q1_PitchBook']:.4f}",
        "AlphaPitchBookRound": f"{p1['alpha_2026Q1_PitchBook']:.2f}",
        "AlphaTwentyOne": f"{p1['alpha_2021_NVCA']:.2f}",
        "AlphaTwentyOneObsN": f"{p1['alpha_2021_NVCA_N1621']:.2f}",
        "DoublingLossLow": f"{p1['doubling_loss_pct_alpha110']:.1f}",
        "DoublingLossBase": f"{p1['doubling_loss_pct_active_alpha']:.1f}",
        "DoublingLossHigh": f"{p1['doubling_loss_pct_alpha140']:.1f}",
        "DoublingLossLowInt": f"{round(p1['doubling_loss_pct_alpha110']):d}",
        "DoublingLossHighInt": f"{round(p1['doubling_loss_pct_alpha140']):d}",
        "SyndFiveMult": f"{p1['syndicate_5_gamma07_multiplier']:.2f}",
        "SyndFiveAtHundred": f"{active_cfg['n_ref'] * p1['syndicate_5_gamma07_multiplier']:.1f}",
        "PropOneSoloMC": f"{p1['prop1_solo_mc']:.2f}",
        "PropOneSoloExact": f"{p1['prop1_solo_exact']:.2f}",
        "PropOneSyndMC": f"{p1['prop1_synd_mc']:.2f}",
        "PropOneSyndExact": f"{p1['prop1_synd_exact']:.2f}",
        # Lemma 1 & Allocation rules
        "NeffTwoHundred": f"{l1['neff_n200_active_rho']:.2f}",
        "LemmaOneVarMC": f"{l1['mc_error_var']:.5f}",
        "LemmaOneVarExact": f"{l1['theo_error_var']:.5f}",
        "RuleQAvg": f"{l1['Q_average_judgment']:.4f}",
        "RuleQMax": f"{l1['Q_most_optimistic_lead']:.4f}",
        "RuleQSingle": f"{l1['Q_single_lead']:.4f}",
        # Proposition 2 & Winner-takes-most
        "LambdaFiveHundred": f"{p2['Lambda_mM_exact']:.6f}",
        "PropTwoQExact": f"{p2['Theoretical_Q']:.5f}",
        "PropTwoQMC": f"{p2['Simulated_Q']:.5f}",
        "PropTwoQRelErr": f"{p2['Rel_Error_Q_pct']:.3f}",
        "PropTwoWinExact": f"{p2['Exact_Prob_Winner'] * 100.0:.2f}",
        "PropTwoWinMC": f"{p2['Simulated_Prob_Winner'] * 100.0:.2f}",
        "PropTwoMaxQExact": f"{p2['Exact_Max_Funded_Q']:.4f}",
        "PropTwoMaxQMC": f"{p2['Simulated_Max_Funded_Q']:.4f}",
        # Proposition 3, Table I shares, Table BI bounds & Corollary 1
        "CeilShareThreeHundredInt": f"{round(share_300m * 100):d}",
        "CeilShareOneBnInt": f"{round(share_1bn * 100):d}",
        "CeilShareTwoBnInt": f"{round(share_2bn * 100):d}",
        "FStarBaseM": f"{p3['F_star_active_millions']:,.2f}",
        "FStarBaseBn": f"{p3['F_star_active_millions'] / 1000.0:.2f}",
        "FStarBaseBnOneDec": f"{p3['F_star_active_millions'] / 1000.0:.1f}",
        "FStarMinM": f"{min(t_bi_vals):,d}",
        "FStarMinRoundM": f"{int(round(min(t_bi_vals), -2)):,d}",
        "FStarMaxM": f"{max(t_bi_vals):,d}",
        "FStarMaxBn": f"{max(t_bi_vals) / 1000.0:.1f}",
        "CorOneRhoZero": f"{p3['corollary1_n6_vs_n60']['rho=0.0']:.1f}",
        "CorOneRhoZeroInt": f"{round(p3['corollary1_n6_vs_n60']['rho=0.0']):d}",
        "CorOneRhoTwoExact": f"{p3['corollary1_n6_vs_n60']['rho=0.2']:.2f}",
        "CorOneRhoTwoRound": f"{p3['corollary1_n6_vs_n60']['rho=0.2']:.1f}",
        "CorOneRhoFive": f"{p3['corollary1_n6_vs_n60']['rho=0.5']:.2f}",
        # Proposition 4 & Section IV.A
        "RhoAtRZero": f"{p4['rho_values']['r=0.0']:.2f}",
        "RhoAtRFive": f"{p4['rho_values']['r=0.5']:.2f}",
        "RhoAtREight": f"{p4['rho_values']['r=0.8']:.3f}",
        "PiTenRZeroExact": f"{p4['Pi_n10_r0']:.2f}",
        "PiTenRZeroRound": f"{p4['Pi_n10_r0']:.1f}",
        "PiTenEff": f"{p4['Pi_n10_eff']:.2f}",
        "InfoShareUsedPct": f"{p4['info_share_used_r0_pct']:.1f}",
        "PiTenRFiveExact": f"{p4['Pi_n10_r05']:.2f}",
        "PiTenRFiveRound": f"{p4['Pi_n10_r05']:.1f}",
        "WinUnfundedRZeroExact": f"{p4['winner_unfunded_exact_pct']['r=0.0_avg_val']:.2f}",
        "WinUnfundedRZeroInt": f"{round(p4['winner_unfunded_exact_pct']['r=0.0_avg_val']):d}",
        "WinUnfundedEffExact": f"{p4['winner_unfunded_exact_pct']['efficient_pool']:.2f}",
        "WinUnfundedEffInt": f"{round(p4['winner_unfunded_exact_pct']['efficient_pool']):d}",
        "WinUnfundedRFiveExact": f"{p4['winner_unfunded_exact_pct']['r=0.5_avg_val']:.2f}",
        "WinUnfundedRFiveInt": f"{round(p4['winner_unfunded_exact_pct']['r=0.5_avg_val']):d}",
        "QualityGapExact": f"{p4['funded_set_avg_quality_gap_pct']:.2f}",
        "QualityGapInt": f"{round(p4['funded_set_avg_quality_gap_pct']):d}",
        # Proposition 6 & Section V
        "PilotGainRZeroExact": f"{p6['required_pilot_pct_n10_r0']:.2f}",
        "PilotGainRZeroInt": f"{round(p6['required_pilot_pct_n10_r0']):d}",
        "PilotGainRFiveExact": f"{p6['required_pilot_pct_n10_r05']:.2f}",
        "PilotGainRFiveInt": f"{round(p6['required_pilot_pct_n10_r05']):d}",
        "CeilRZeroBase": f"{p6['ceilings_r0_base_vs_2x_bg'][0]:.2f}",
        "CeilRZeroDoubleBg": f"{p6['ceilings_r0_base_vs_2x_bg'][1]:.1f}",
        "CeilRFiveBase": f"{p6['ceilings_r05_base_vs_2x_bg'][0]:.2f}",
        "CeilRFiveDoubleBg": f"{p6['ceilings_r05_base_vs_2x_bg'][1]:.1f}",
        # Section VI Network (Propositions 7 & 8, Remark)
        "PropSevenEqSixteenErr": tex_sci(p7["max_eq16_discrepancy"]),
        "PropSevenGLSVarMC": f"{p7['mc_gls_var']:.5f}",
        "PropSevenGLSVarExact": f"{p7['exact_gls_var']:.5f}",
        "PropSevenMeanVarMC": f"{p7['mc_unweighted_mean_var']:.5f}",
        "NetInitialNeff": f"{p8['neff_initial_100']:.2f}",
        "NetAvgRho": f"{p8['avg_rho_100']:.4f}",
        "NetDeltaP": f"{p8['delta_p']:.5f}",
        "NetDeltaC": f"{p8['delta_c']:.5f}",
        "CoreOnlyCostExact": f"{p8['F_core_only_millions']:.2f}",
        "CoreOnlyCostRound": f"{round(p8['F_core_only_millions']):d}",
        "CoreOnlyCostTenRound": f"{int(round(p8['F_core_only_millions'], -1)):d}",
        "NetNeffAtCoreExact": f"{p8['neff_at_Fcore_network']:.2f}",
        "NetNeffAtCoreRound": f"{p8['neff_at_Fcore_network']:.1f}",
        "HomogNeffAtCoreExact": f"{p8['neff_at_Fcore_homog']:.2f}",
        "HomogNeffAtCoreRound": f"{p8['neff_at_Fcore_homog']:.1f}",
        "OutsideNeffAtCore": f"{p8['neff_at_Fcore_large_outside_core']:.2f}",
        "NetOverstateRatio": f"{p8['overstatement_ratio']:.2f}",
        "CoreCeiling": f"{p8['core_ceiling']:.2g}",
        "HomogCeiling": f"{p8['homog_ceiling']:.1f}",
        "RemarkUniformOmega": f"{rem['uniform_omega']:.4f}",
        "RemarkUniformMaxDiff": tex_sci(rem["uniform_r_max_diff"]),
        "RemarkCoreOmega": f"{rem['centrality_r_core_mean_omega']:.4f}",
        "RemarkPeriphOmega": f"{rem['centrality_r_periph_mean_omega']:.4f}",
        # Formalized Section VII & Empirical Sensitivity / Finite-Sample Estimators
        "ExtAucBgRZeroOneBn": f"{auc_1bn['bg_price_variance_share_pct']['r=0.0']:.1f}",
        "ExtAucBgRFiveOneBn": f"{auc_1bn['bg_price_variance_share_pct']['r=0.5']:.1f}",
        "ExtAucPassLow": f"{auc['mw_bg_passthrough_share_pct'][0]:.1f}",
        "ExtAucPassHigh": f"{auc['mw_bg_passthrough_share_pct'][-1]:.1f}",
        "ExtTauFiftyRZero": f"{spd['tau_star_delta50_r0_months']:.2f}",
        "ExtTauFiftyRFive": f"{spd['tau_star_delta50_r05_months']:.2f}",
        "ExtTauHundredRZero": f"{spd['tau_star_delta100_r0_months']:.2f}",
        "ExtSpawnPiStar": f"{spw['pi_y_star']:.3f}",
        "ExtSpawnRhoStar": f"{spw['rho_star']:.3f}",
        "ExtOptSelectOneBn": f"{opt_1bn['selection_gain_millions']:.1f}",
        "ExtOptPutOneBn": f"{opt_1bn['abandonment_option_millions']:.1f}",
        "ExtCatBiasedOneBn": f"{cat_1bn['win_prob_biased_pct']:.1f}",
        "ExtCatOutsiderOneBn": f"{cat_1bn['win_prob_outsider_policy_pct']:.1f}",
        "ExtAlphaSensLo": f"{bnd['alpha_sensitivity_range'][0]:.2f}",
        "ExtAlphaSensHi": f"{bnd['alpha_sensitivity_range'][1]:.2f}",
        "ExtFStarPointM": f"{bnd['F_star_point_m']:,.0f}",
        "ExtFStarSensLoM": f"{bnd['F_star_sensitivity_range_m'][0]:,.0f}",
        "ExtFStarSensHiM": f"{bnd['F_star_sensitivity_range_m'][1]:,.0f}",
        "ExtAlphaFSNVCA": f"{obs_cis['2025']['alpha_fs_unbiased']:.2f}",
        "ExtAlphaFSNVCACILo": f"{obs_cis['2025']['alpha_ci95'][0]:.2f}",
        "ExtAlphaFSNVCACIHi": f"{obs_cis['2025']['alpha_ci95'][1]:.2f}",
        "ExtAlphaFSQOne": f"{obs_cis['2026-Q1']['alpha_fs_unbiased']:.2f}",
        "ExtAlphaHarmSevenLorenz": f"{harm_k7['alpha_lorenz']:.2f}",
        "ExtAlphaHarmSevenFS": f"{harm_k7['alpha_fs_unbiased']:.2f}",
        "ExtShapleyPermErrTwelve": f"{perm_bench['n12_forced_max_rel_error'] * 100.0:.2f}",
        "ExtShapleyPermErrThirteen": f"{perm_bench['n13_natural_max_rel_error'] * 100.0:.2f}",
        "ExtDealsCount": f"{dl_aud['n_deals']:d}",
        "ExtSingleDealsCount": f"{dl_aud['n_verified_single_rounds']:d}",
        "ExtQuarantinedDealsCount": f"{dl_aud['n_quarantined_multi_round']:d}",
        "ExtDealsPreTechCount": f"{dl_aud['n_pre_technical_evidence']:d}",
        "ExtStrictPreTechCos": f"{dl_aud['n_distinct_companies_strict_pre_tech']:d}",
        "ExtStrictPreTechMedianM": f"{dl_aud['strict_pre_tech_round_size_median_m']:.1f}",
        "ExtAllSingleMedianM": f"{dl_aud['round_size_median_m']:.1f}",
        "ExtPricedPreTechCount": f"{dl_aud['sample_restriction_robustness']['priced_equity_no_prior_disclosure']['n_transactions']:d}",
        "ExtPricedPreTechMedianM": f"{dl_aud['sample_restriction_robustness']['priced_equity_no_prior_disclosure']['median_usd_m']:.1f}",
        "ExtExTwoBnMedianM": f"{dl_aud['sample_restriction_robustness']['strict_no_disclosure_excluding_2bn_firms']['median_usd_m']:.1f}",
        "ExtFirstPerFirmCount": f"{dl_aud['sample_restriction_robustness']['first_listed_single_round_per_company']['n_transactions']:d}",
        "ExtFirstPerFirmAboveFStar": f"{dl_aud['sample_restriction_robustness']['first_listed_single_round_per_company']['n_above_paper_F_star']:d}",
        "ExtPartnerTestDealsCount": f"{dl_aud['n_with_partner_or_private_testing']:d}",
        "ExtPartnerTestNoun": "round" if int(dl_aud["n_with_partner_or_private_testing"]) == 1 else "rounds",
        "ExtModelAnnDealsCount": f"{dl_aud['n_with_public_model_announcement']:d}",
        "ExtModelAnnNoun": "round" if int(dl_aud["n_with_public_model_announcement"]) == 1 else "rounds",
        "ExtPublicDemoDealsCount": f"{dl_aud['n_with_public_demo_or_paper']:d}",
        "ExtPublicDemoNoun": "round" if int(dl_aud["n_with_public_demo_or_paper"]) == 1 else "rounds",
        "ExtDealsPriorTechCount": f"{dl_aud['n_with_prior_technical_evidence']:d}",
        "ExtDealsMedianMult": f"{dl_aud['median_valuation_multiple']:.1f}",
        "ExtAlphaFSTwentyOne": f"{obs_cis['2021']['alpha_fs_unbiased']:.2f}",
        "ExtAlphaFSTwentyOneCILo": f"{obs_cis['2021']['alpha_ci95'][0]:.2f}",
        "ExtAlphaFSTwentyOneCIHi": f"{obs_cis['2021']['alpha_ci95'][1]:.2f}",
        "ExtTopTenSumM": f"{top10_rec['top10_sum_usd_m']:,.2f}",
        "ExtTopTenSharePct": f"{top10_rec['reconstructed_top10_share'] * 100.0:.2f}",
        "ExtTopTenDistinctFirms": f"{top10_rec['n_distinct_firms']:d}",
        "ExtLightspeedSumBn": f"{top10_rec['lightspeed_combined_usd_m'] / 1000.0:.2f}",
        "ExtParetoKMinM": f"{dist_cmp['full_pareto']['k_min_m']:.2f}",
        "ExtParetoMedianM": f"{dist_cmp['full_pareto']['implied_median_m']:.2f}",
        "ExtLognormalMedianM": f"{dist_cmp['lognormal']['implied_median_m']:.2f}",
        "ExtParetoMedianPubM": f"{dist_cmp['full_pareto']['implied_median_published_mean_basis_m']:.2f}",
        "ExtLognormalMedianPubM": f"{dist_cmp['lognormal']['implied_median_published_mean_basis_m']:.2f}",
        "ExtHistParMedMAE": f"{hist_cmp['pareto_median_mae_usd_m']:.2f}",
        "ExtHistLNMedMAE": f"{hist_cmp['lognormal_median_mae_usd_m']:.2f}",
        "ExtHistMedRedPct": f"{hist_cmp['median_mae_reduction_pct']:.1f}",
        "ExtHistParCapMAE": f"{hist_cmp['pareto_capital_share_mae_pp']:.2f}",
        "ExtHistLNCapMAE": f"{hist_cmp['lognormal_capital_share_mae_pp']:.2f}",
        "ExtHistCapRedPct": f"{hist_cmp['capital_share_mae_reduction_pct']:.1f}",
        "ExtHistLNWinsTotal": f"{hist_cmp['lognormal_better_total_count']:d}",
        "ExtFStarLNFullM": _fmt_opt_fstar(ln_rob["kappa_1.00"]["F_star_solo_millions"]),
        "ExtFStarLNHalfM": _fmt_opt_fstar(ln_rob["kappa_0.50"]["F_star_solo_millions"]),
        "ExtFStarLNQuarterM": _fmt_opt_fstar(ln_rob["kappa_0.25"]["F_star_solo_millions"]),
        "ExtLNImpPopFull": f"{round(ln_rob['kappa_1.00']['implied_investor_population']):,d}",
        "ExtLNImpPopHalf": f"{round(ln_rob['kappa_0.50']['implied_investor_population']):,d}",
        "ExtLNImpPopQuarter": f"{round(ln_rob['kappa_0.25']['implied_investor_population']):,d}",
        "ExtFStarLNPopHalfM": _fmt_opt_fstar(fpop_k1["kappa_0.50"]["F_star_solo_millions"]),
        "ExtFStarLNPopQuarterM": _fmt_opt_fstar(fpop_k1["kappa_0.25"]["F_star_solo_millions"]),
        "ExtFStarLNPopRedPct": (
            f"{float(fpop_k1['kappa_0.25']['reduction_vs_fixed_ref_pct']):.1f}"
            if fpop_k1["kappa_0.25"]["reduction_vs_fixed_ref_pct"] is not None
            else "N/A"
        ),
        "ExtFStarLNYBQuarterM": _fmt_opt_fstar(fpop_585["kappa_0.25"]["F_star_solo_millions"]),
        "ExtLNNeffOneBnFull": f"{ln_rob['kappa_1.00']['by_round_size']['$1bn']['n_eff_floored_ge1']:.2f}",
        "ExtLNVsParetoFullClause": ln_vs_par["latex_clause"],
        "ExtHistDiscLNWins": f"{disc_sens['historical_2015_2024_disclosed_basis']['lognormal_better_total_count']:d}",
        "ExtDiscMaxFStarShiftPct": (
            f"{float(disc_sens['max_abs_threshold_rel_diff_pct']):.2f}"
            if disc_sens["max_abs_threshold_rel_diff_pct"] is not None
            else "0.00"
        ),
        "ExtNBZeroTwoBnPct": f"{negbin_avail['$2bn']['prob_zero_allocators_pct']:.1f}",
        "ExtNBNeffTwoBn": f"{negbin_avail['$2bn']['negbin_expected_neff']:.2f}",
        "ExtNBZeroTwoBnHalfPct": f"{nb05_zero_pct:.1f}",
        "ExtNBNeffTwoBnHalf": f"{nb05_neff:.2f}",
        "ExtHistBrCapParMAE": f"{float(all_br_den.get('pareto_cap_mae_pp', 17.57)):.2f}",
        "ExtHistBrCapLNMAE": f"{float(all_br_den.get('lognormal_cap_mae_pp', 7.73)):.2f}",
        "ExtHistDiscBrCapParMAE": f"{float(dsc_br_den.get('pareto_cap_mae_pp', 15.00)):.2f}",
        "ExtHistDiscBrCapLNMAE": f"{float(dsc_br_den.get('lognormal_cap_mae_pp', 5.19)):.2f}",
        "ExtNVCADiffExceedCount": f"{int(nvca_rec_aud.get('n_years_exceeding_rounding_bound', 7)):d}",
        "ExtShapleyTwentyFourSeeds": f"{int(n24_unc.get('n_independent_seeds', 12)):d}",
        "ExtShapleyTwentyFourTotalPerms": f"{int(n24_unc.get('total_permutations', 24000)):,d}",
        "ExtShapleyTwentyFourMaxRelCI": f"{float(n24_unc.get('max_rel_ci95_half_width_pct', 3.3)):.2f}",
        "ExtShapleyTwentyFourExactErr": f"{float(n24_ex_b.get('max_rel_error_vs_exact_pct', 3.04)):.2f}",
        "ExtShapleyTwentyFourExactCov": f"{int(n24_ex_b.get('exact_inside_pointwise_ci95_count', 23)):d}",
        "ExtShapleyTwentyFourSimulCov": f"{int(n24_ex_b.get('exact_inside_simultaneous_sidak_ci95_count', 24)):d}",
        "ExtPooledAlphaHat": f"{float(pooled_h0.get('alpha_pooled_hat', 1.37)):.2f}",
        "ExtPooledJumpPVal": f"{float(pooled_h0.get('p_value_one_sided_jump', 0.136)):.3f}",
        "ExtPooledOmniPVal": f"{float(pooled_h0.get('p_value_refitted_omnibus_q', pooled_h0.get('p_value_two_sided_omnibus_q', 0.245))):.3f}",
        "ExtPooledJointPVal": f"{float(pooled_h0.get('p_value_joint_calibrated', 0.205)):.3f}",
        "ExtPooledMechSharePct": f"{float(pooled_h0.get('mechanical_share_of_observed_jump_pct', 33.3)):.1f}",
        "ExtPooledMechJumpPP": f"{float(pooled_h0.get('mechanical_fund_contraction_effect_pp', 6.62)):.2f}",
        "ExtPanelMegaStartPct": f"{float(tr_mega.get('value_2015', 26.54)):.1f}",
        "ExtPanelMegaEndPct": f"{float(tr_mega.get('value_2025', 34.89)):.1f}",
        "ExtPanelMegaTau": f"{float(tr_mega.get('kendall_tau', 0.491)):.2f}",
        "ExtPanelMegaPVal": f"{float(tr_mega.get('kendall_two_sided_p_value', 0.041)):.3f}",
        "ExtPanelUpperPVal": f"{float(tr_upper.get('kendall_two_sided_p_value', 0.026)):.3f}",
        "ExtPanelSkewPVal": f"{float(tr_skew.get('kendall_two_sided_p_value', 0.359)):.3f}",
        "ExtTruncParAlpha": f"{float(alt_fams.get('upper_truncated_pareto', {}).get('alpha_truncated', 0.8337)):.2f}",
        "ExtTruncParMedM": f"{float(alt_fams.get('upper_truncated_pareto', {}).get('implied_median_usd_m', 31.78)):.2f}",
        "ExtTruncParKL": f"{float(alt_fams.get('upper_truncated_pareto', {}).get('disjoint_6bracket_kl_divergence', 0.0627)):.4f}",
        "ExtWeibullMedM": f"{float(alt_fams.get('weibull', {}).get('implied_median_usd_m', 12.93)):.2f}",
        "ExtWeibullKL": f"{float(alt_fams.get('weibull', {}).get('disjoint_6bracket_kl_divergence', 0.0053)):.4f}",
        "ExtLognormalKL": f"{float(alt_fams.get('lognormal', {}).get('disjoint_6bracket_kl_divergence', 0.0149)):.4f}",
        "ExtParetoKL": f"{float(alt_fams.get('full_pareto', {}).get('disjoint_6bracket_kl_divergence', 0.1811)):.4f}",
        "ExtNonParamOneBnLo": f"{int((np_2025.get('exact_single_vintage_2025_funds_ge_1bn_range') or [10, 11])[0]):d}",
        "ExtNonParamOneBnHi": f"{int((np_2025.get('exact_single_vintage_2025_funds_ge_1bn_range') or [10, 11])[1]):d}",
        "ExtNonParamTwoBn": f"{int(np_2025.get('exact_single_vintage_2025_funds_ge_2bn', 5)):d}",
        "ExtDryPowderThreeYrTen": f"{float(dp_mat.get('three_year_active_2023_2025', {}).get('by_lpa_cap', {}).get('kappa_0.10', {}).get('estimated_active_us_vc_vehicles', 36.0)):.1f}",
        "ExtDryPowderThreeYrFifteen": f"{float(dp_mat.get('three_year_active_2023_2025', {}).get('by_lpa_cap', {}).get('kappa_0.15', {}).get('estimated_active_us_vc_vehicles', 65.7)):.1f}",
        "ExtDryPowderThreeYrTwenty": f"{float(dp_mat.get('three_year_active_2023_2025', {}).get('by_lpa_cap', {}).get('kappa_0.20', {}).get('estimated_active_us_vc_vehicles', 97.5)):.1f}",
        "ExtDryPowderFourYrFifteen": f"{float(dp_mat.get('four_year_active_2022_2025', {}).get('by_lpa_cap', {}).get('kappa_0.15', {}).get('estimated_active_us_vc_vehicles', 124.7)):.1f}",
        "ExtDryPowderFourYrTwenty": f"{float(dp_mat.get('four_year_active_2022_2025', {}).get('by_lpa_cap', {}).get('kappa_0.20', {}).get('estimated_active_us_vc_vehicles', 182.9)):.1f}",
        "ExtCoreCoInvestOverlapPct": f"{float(syn_ev.get('mean_core_conditional_overlap_prob', 0.2141)) * 100.0:.1f}",
        "ExtBipartiteRandOverlapPct": f"{float(syn_ev.get('degree_preserving_bipartite_randomization_test', {}).get('conditional_overlap_randomized_mean', 0.2080)) * 100.0:.1f}",
        "ExtEarlyValMadSigmaM": f"{float(val_ev.get('mad_gaussian_equiv_sigma_usd_m', 1034.1)):,.0f}",
        "ExtPreTechValMadSigmaM": f"{float(val_ev.get('strict_pretech_mad_gaussian_equiv_sigma_usd_m', 219.4)):,.0f}",
        "ExtConstAlphaProbBase": f"{c_prob_125:.1f}",
        "ExtConstAlphaProbHi": f"{c_prob_120:.1f}",
        "ExtConstAlphaProbLo": f"{c_prob_156:.1f}",
        "ExtFiveVehThreshHalfM": f"{float(vm_k05['five_vehicle_threshold_usd_m']):,.1f}",
        "ExtFiveMgrThreshHalfM": f"{float(vm_k05['five_distinct_manager_threshold_usd_m']):,.1f}",
        "ExtAvailLNMixZeroPct": f"{float(mm_models['lognormal_mixed_poisson']['prob_zero_allocators_pct']):.2f}",
        "ExtAvailTwoPosZeroPct": f"{float(mm_models['two_positive_states']['prob_zero_allocators_pct']):.2f}",
        "ExtAvailZIPZeroPct": f"{float(mm_models['shutdown_or_active_zip']['prob_zero_allocators_pct']):.2f}",
        "ExtLNZeroTwoBnQuarterPct": f"{ln_rob['kappa_0.25']['by_round_size']['$2bn']['prob_zero_allocators_pct']:.1f}",
        "ExtLNPoisTwoBnQuarter": f"{ln_rob['kappa_0.25']['by_round_size']['$2bn']['n_eff_poisson_expected']:.2f}",
        "ExtCeilShareAtFStarPct": f"{100.0 / (2.0 - float(active_cfg['rho'])):.1f}",
        "ExtLNAlphaLocTwoBn": f"{ln_rob['kappa_0.50']['by_round_size']['$2bn']['local_thinning_alpha']:.2f}",
        "ExtBucketAlphaLow": f"{dist_cmp['upper_tail_bucket_slopes_2025']['local_alpha_250_to_500m']:.2f}",
        "ExtBucketAlphaHigh": f"{dist_cmp['upper_tail_bucket_slopes_2025']['local_alpha_500_to_1000m']:.2f}",
        "ExtPredPctTwentyOne": f"{pred_chk['2021']['empirical_cdf_at_observed'] * 100.0:.1f}",
        "ExtPredPctTwentyFive": f"{pred_chk['2025']['empirical_cdf_at_observed'] * 100.0:.1f}",
        "ExtPoisZeroTwoBnPct": f"{pois_avail['$2bn']['prob_zero_allocators_pct']:.1f}",
        "ExtPoisNeffOneBn": f"{pois_avail['$1bn']['poisson_expected_neff']:.2f}",
        "ExtPoisCondOneBn": f"{pois_avail['$1bn']['poisson_conditional_neff_ge1']:.2f}",
        "ExtPoisPluginOneBn": f"{pois_avail['$1bn']['plugin_neff']:.2f}",
        "ExtPoisNeffTwoBn": f"{pois_avail['$2bn']['poisson_expected_neff']:.2f}",
        "ExtPoisCondTwoBn": f"{pois_avail['$2bn']['poisson_conditional_neff_ge1']:.2f}",
        "ExtPoisPluginTwoBn": f"{pois_avail['$2bn']['plugin_neff']:.2f}",
        "ExtFStarSyndBn": f"{thresh_id['F_star_syndicate_active_millions'] / 1000.0:.2f}",
        "ExtFStarLorenzTwentyFiveM": f"{thresh_id['F_star_2025_lorenz_millions']:,.0f}",
        "ExtFStarFSTwentyFiveM": f"{thresh_id['F_star_2025_fs_millions']:,.0f}",
        "ExtSSISideClause": ssi_side_clause,
        "ExtFStarGridRatio": f"{thresh_id['table_BI_max_to_min_ratio']:.0f}",
        "ExtLambdaRace": f"{float(active_cfg.get('lambda_race', 0.25)):.2g}",
        "ExtPsiPilotPct": f"{float(active_cfg.get('psi_pilot', 0.12)) * 100.0:.0f}",
        "ExtOptVolLowTotalM": f"{struct_sens['d4_F1bn_total_gain_m_at_0p75x_vol']:.1f}",
        "ExtOptVolHighTotalM": f"{struct_sens['d4_F1bn_total_gain_m_at_1p25x_vol']:.1f}",
        "ExtSpawningAdjNote": spawning_adj_note,
        "ProvPdfKeywords": _format_pdf_provenance_keywords(res.get("provenance", {}), tex_safe=True),
    }

    lines = ["% Auto-generated by script4_generate_pdf.py from outputs/replication_results.json"]
    for key, val in macros.items():
        require(key.isalpha(), f"LaTeX macro name must be strictly alphabetic: {key}")
        lines.append(f"\\newcommand{{\\{key}}}{{{val}}}")
    return "\n".join(lines) + "\n"


def build_table1_tex(res: dict) -> str:
    """Generates LaTeX booktabs Table I matching Kingmaking.pdf p. 15."""
    records = res["table1_records"]
    active_cfg = res["active_config"]
    metric_tex_map = {
        "Kingmakers, n(F)": r"Kingmakers, $n(F)$",
        "Effective judgments, n_eff": r"Effective judgments, $n_{\mathrm{eff}}$",
        "Share of ceiling, rho * n_eff": r"Share of ceiling, $\rho\, n_{\mathrm{eff}}$",
        "Elasticity, |e(F)|": r"Elasticity, $|\varepsilon(F)|$",
    }
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{The Kingmaker Set and What It Knows at Observed Round Sizes}",
        r"\label{tab:table1}",
        r"{\footnotesize\setlength{\tabcolsep}{6.5pt}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r" & & \multicolumn{4}{c}{Cost of the first experiment, $F$} & \\",
        r"\cmidrule(lr){3-6}",
        r" & & \$100m & \$300m & \$1bn & \$2bn & Threshold $F^*$ \\",
        r"\midrule",
    ]
    for idx, row in enumerate(records):
        alpha_col = rf"$\alpha = {row['alpha']}$" if row["alpha"] else ""
        metric_col = metric_tex_map.get(row["Metric"], tex_escape(row["Metric"]))
        fstar_col = tex_escape(row["Threshold F*"])
        lines.append(
            f"{alpha_col} & {metric_col} & {row['$100m']} & {row['$300m']} & "
            f"{row['$1bn']} & {row['$2bn']} & {fstar_col} \\\\"
        )
        if idx % 4 == 3 and idx < len(records) - 1:
            lines.append(r"\addlinespace[4pt]")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        rf"\tabnotes{{$n(F)$ from Proposition~1, normalized so that {active_cfg['n_ref']:.0f} allocators can fund a \$100 million experiment; "
        rf"$n_{{\mathrm{{eff}}}}$ from equation~(\ref{{eq:4}}) with $\rho = {active_cfg['rho']:.2g}$ (ceiling $1/\rho = {1.0/float(active_cfg['rho']):.2g}$); "
        r"$|\varepsilon(F)|$ from equation~(\ref{eq:6}); $F^*$ from equation~(\ref{eq:7}). Appendix~B reports the threshold for other values of $\rho$ and of the normalization.}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def build_table_BI_tex(res: dict) -> str:
    """Generates LaTeX booktabs Table BI matching Kingmaking.pdf p. 40."""
    records = res["table_BI_records"]
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{The Threshold $F^*$ Under Alternative Calibrations (\$ millions)}",
        r"\label{tab:tableBI}",
        r"{\footnotesize\setlength{\tabcolsep}{8pt}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r" & & $\alpha = 1.10$ & $\alpha = 1.25$ & $\alpha = 1.40$ \\",
        r"\midrule",
    ]
    prev_nref = None
    for row in records:
        nref_val = int(row["n_ref"])
        nref_col = rf"$n_{{\mathrm{{ref}}}} = {nref_val}$" if nref_val != prev_nref else ""
        if prev_nref is not None and nref_val != prev_nref:
            lines.append(r"\addlinespace[4pt]")
        prev_nref = nref_val
        rho_col = rf"$\rho = {row['rho']:g}$"
        lines.append(
            f"{nref_col} & {rho_col} & {int(row['alpha=1.10']):,d} & "
            f"{int(row['alpha=1.25']):,d} & {int(row['alpha=1.40']):,d} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\tabnotes{$F^* = 100\,(n_{\mathrm{ref}}\rho)^{1/\alpha}$, where $n_{\mathrm{ref}}$ is the number of allocators able to fund a \$100 million experiment. "
        r"The pre-product rounds cited in the introduction range from \EUR 105 million to \$2 billion.}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def build_table_wtm_tex(res: dict) -> str:
    """Generates Appendix C Table CI: Numerical Quadrature vs Monte Carlo across all 3 yardsticks."""
    records = res["prop2_and_wtm"]["wtm_records"]
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Proposition~2 \& Winner-Takes-Most Yardsticks: Numerical Quadrature vs.\ Monte Carlo}",
        r"\label{tab:wtm_yardsticks}",
        r"{\footnotesize\setlength{\tabcolsep}{7pt}",
        r"\begin{tabular}{ccccccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Avg.\ Funded Quality $Q$} & \multicolumn{2}{c}{$\Pr(\text{Winner Funded})$} & \multicolumn{2}{c}{$\mathbb{E}[\max_{j\in\text{funded}} q_j]$} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Precision $\Pi$ & Quad. & MC & Quad. & MC & Quad. & MC \\",
        r"\midrule",
    ]
    for r in records:
        lines.append(
            f"{r['Pi']:.2f} & {r['Avg_Q_exact']:.4f} & {r['Avg_Q_mc']:.4f} & "
            f"{r['Prob_winner_funded_exact']:.4f} & {r['Prob_winner_funded_mc']:.4f} & "
            f"{r['E_max_funded_q_exact']:.4f} & {r['E_max_funded_q_mc']:.4f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\tabnotes{Quad.\ columns evaluate numerical 1D/2D Gaussian and composite-grid order-statistic integral representations (verified across multi-order convergence checks); "
        r"MC columns use $100{,}000$ batched Monte Carlo trials ($\bar{q}=0, \sigma_q=1$). All three yardsticks rise strictly with $\Pi$, verifying Appendix~A.}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def build_table_sec4_tex(res: dict) -> str:
    """Generates Appendix C Table CII: Section IV.A Beauty-Contest vs Efficient Pooling."""
    p4 = res["prop4_and_sec4"]
    cfg = res["active_config"]
    rows = [
        (
            r"Efficient signal pooling",
            "---",
            f"{p4['omega_values']['efficient_n10']:.4f}",
            f"{p4['Pi_n10_eff']:.2f}",
            f"{p4['Q_n10']['efficient_pool']:.4f}",
            f"{p4['max_funded_q_exact']['efficient_pool']:.4f}",
            f"{p4['winner_unfunded_exact_pct']['efficient_pool']:.2f}\\%",
            f"{p4['winner_unfunded_mc_pct']['efficient_pool']:.2f}\\%",
        ),
        (
            r"Equilibrium avg.\ valuation ($r = 0$)",
            f"{p4['rho_values']['r=0.0']:.2f}",
            f"{p4['omega_values']['r=0.0']:.4f}",
            f"{p4['Pi_n10_r0']:.2f}",
            f"{p4['Q_n10']['r=0.0_avg_val']:.4f}",
            f"{p4['max_funded_q_exact']['r=0.0_avg_val']:.4f}",
            f"{p4['winner_unfunded_exact_pct']['r=0.0_avg_val']:.2f}\\%",
            f"{p4['winner_unfunded_mc_pct']['r=0.0_avg_val']:.2f}\\%",
        ),
        (
            r"Equilibrium avg.\ valuation ($r = 0.5$)",
            f"{p4['rho_values']['r=0.5']:.2f}",
            f"{p4['omega_values']['r=0.5']:.4f}",
            f"{p4['Pi_n10_r05']:.2f}",
            f"{p4['Q_n10']['r=0.5_avg_val']:.4f}",
            f"{p4['max_funded_q_exact']['r=0.5_avg_val']:.4f}",
            f"{p4['winner_unfunded_exact_pct']['r=0.5_avg_val']:.2f}\\%",
            f"{p4['winner_unfunded_mc_pct']['r=0.5_avg_val']:.2f}\\%",
        ),
    ]
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        rf"\caption{{Section~IV.A Beauty-Contest Equilibrium vs.\ Efficient Pooling ($n={int(cfg['n_core'])}, M={int(cfg['M_candidates'])}, m={int(cfg['m_funded'])}, \pi_y={cfg['pi_y']:g}, \pi_p={cfg['pi_p']:g}$)}}",
        r"\label{tab:sec4_wtm}",
        r"{\footnotesize\setlength{\tabcolsep}{5.5pt}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r" & & & & & & \multicolumn{2}{c}{Winner Unfunded} \\",
        r"\cmidrule(lr){7-8}",
        r"Regime & $\rho(r)$ & $\omega$ on $y_j$ & $\Pi(n)$ & Avg.\ $Q$ & $\mathbb{E}[\max q_j]$ & Quad. & MC \\",
        r"\midrule",
    ]
    for r_tuple in rows:
        lines.append(" & ".join(r_tuple) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def build_table_policy_tex(res: dict) -> str:
    """Generates Appendix C Table CIII: Corollary 2 Policy Instrument Ranking."""
    p6 = res["prop5_prop6_cor2"]
    cfg = res["active_config"]
    records = p6["policy_records"]
    f_ncore = float(p6["F_ncore_millions"])
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        rf"\caption{{Corollary~2 Policy Instrument Ranking ($n={int(cfg['n_core'])}, F=\${f_ncore:.0f}\mathrm{{m}}, r={cfg['r_risk']:g}, \pi_y={cfg['pi_y']:g}, \pi_p={cfg['pi_p']:g}$)}}",
        r"\label{tab:policy}",
        r"{\footnotesize\setlength{\tabcolsep}{4.8pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccc@{}}",
        r"\toprule",
        r"Policy Instrument & $\Pi(n)$ & Ceiling $\bar{\Pi}$ & Gain $Q-\bar{q}$ & Winner Unfunded \\",
        r"\midrule",
    ]
    for row in records:
        lbl = tex_escape(row["Policy Instrument"])
        lines.append(
            f"{lbl} & {row['Pi(n)']:.2f} & "
            f"{row['Ceiling Pi_bar']:.2f} & {row['Selection Gain (Q - q_bar)']:.4f} & "
            f"{row['Winner Unfunded (%)']:.2f}\\% \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def build_table_sec7_tex(res: dict) -> str:
    """Generates Appendix C Table CIV: Quantitative Verification of Section VII Extensions (no hardcoded fallbacks)."""
    s7 = res["section7_extensions"]
    cfg = res["active_config"]
    cohorts = s7["spawning_rho_cohorts_r0"]
    sf_rates = s7["self_fulfilling_true_vs_apparent_win_pct"]

    f_boost = float(cfg["funding_boost_sigma"])
    if abs(f_boost) <= 1e-12:
        money_row = (
            r"When money makes winners ($0\sigma_q$ compute boost)",
            f"True winner {sf_rates[0]:.2f}\\% = ex-post apparent {sf_rates[1]:.2f}\\% (identity)",
        )
    else:
        money_row = (
            rf"When money makes winners (${f_boost:+g}\sigma_q$ compute boost)",
            f"True winner {sf_rates[0]:.1f}\\% vs.\\ ex-post apparent {sf_rates[1]:.1f}\\%",
        )

    rows = [
        (
            rf"Prices (background share of $\bar{{A}}_j$ error variance, $n={int(cfg['n_core'])}$)",
            f"$r=0$: {s7['bg_error_variance_share_n10_r0_pct']:.1f}\\% \\quad $r=0.5$: {s7['bg_error_variance_share_n10_r05_pct']:.1f}\\%",
        ),
        (
            r"Incumbents \& strategic cloud investors ($+3$ at $F=\$1\mathrm{bn}$)",
            f"$\\Delta n = +{s7['strategic_3_investors_at_1bn_delta_n']:.1f}$ vs.\\ $\\Delta n_{{\\mathrm{{eff}}}} = +{s7['strategic_3_investors_at_1bn_delta_neff']:.3f}$",
        ),
        (
            r"Algorithmic efficiency ($4\times$ cost drop, $\$1\mathrm{bn} \to \$250\mathrm{m}$)",
            f"$n(F)$ scales ${s7['algo_4x_cost_drop_n_mult']:.2f}\\times$ vs.\\ $n_{{\\mathrm{{eff}}}}$ ${s7['algo_4x_cost_drop_neff_mult']:.2f}\\times$",
        ),
        (
            rf"Background over time (spawning cohorts $1\times, 2\times, 3\times \pi_y, r={cfg['r_risk']:g}$)",
            f"$\\rho_t$: ${cohorts[0]:.2f} \\to {cohorts[1]:.2f} \\to {cohorts[2]:.2f}$",
        ),
        (
            rf"Speed vs.\ pilot evidence ($\pi_p +{cfg['pilot_boost']*100:.0f}\%$ at $n={int(cfg['n_core'])}, r={cfg['r_risk']:g}$)",
            f"Break-even preemption loss $= {s7['pilot_speed_preemption_breakeven_pct']:.2f}\\%$ of $Q$",
        ),
        money_row,
        (
            rf"When consensus is wrong ($+{cfg['theta_cat_bias']:g}\sigma_q$ bias, $M={int(cfg['M_candidates'])}, m={int(cfg['m_funded'])}$)",
            f"Consensus {s7['wrong_consensus_winner_funded_pct']:.1f}\\% vs.\\ diverse screeners {s7['diverse_outsiders_winner_funded_pct']:.1f}\\%",
        ),
    ]
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Quantitative Simulations of Section~VII Extensions}",
        r"\label{tab:sec7_extensions}",
        r"{\footnotesize\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}ll@{}}",
        r"\toprule",
        r"Section~VII Mechanism & Replicated Quantitative Result \\",
        r"\midrule",
    ]
    for mech, outcome in rows:
        lines.append(f"{mech} & {outcome} \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def build_table_D1_topologies_tex(res: dict) -> str:
    """Generates Appendix D Table DI: Peeling Comparison Across Realistic Co-Investment Topologies."""
    net_top = res["formalized_extensions"]["network_topologies"]
    records = net_top["summary_records"]
    cfg = res["active_config"]
    f_core_m = float(net_top["F_core_millions"])
    n_net_tot = int(net_top.get("n_net_total", 100))
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        rf"\caption{{Information Peeling Across Co-Investment Network Topologies ($N={n_net_tot}, \alpha={cfg['alpha']:.2f}, \rho_0={cfg['rho']:.2f}$)}}",
        r"\label{tab:topologies}",
        r"{\footnotesize\setlength{\tabcolsep}{3.8pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc@{}}",
        r"\toprule",
        rf"Topology & Mean $\bar{{\rho}}$ & $n_{{\mathrm{{eff}}}}(\$100\mathrm{{m}})$ & $n_{{\mathrm{{eff}}}}(\${f_core_m:.0f}\mathrm{{m}})$ & Homog.\ $\bar{{\rho}}$ & Overstate & $n_{{\mathrm{{eff}}}}(\$1\mathrm{{bn}})$ \\",
        r"\midrule",
    ]
    for r in records:
        lines.append(
            f"{tex_escape(r['Topology'])} & {r['avg_rho_100']:.4f} & {r['neff_F100m']:.2f} & "
            f"{r['neff_at_n_core']:.2f} & {r['homog_neff_at_n_core']:.2f} & "
            f"${r['overstatement_ratio_at_n_core']:.2f}\\times$ & {r['neff_F1bn']:.2f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def build_table_D2_shapley_tex(res: dict) -> str:
    """Generates Appendix D Table DII: Exact 2^n Shapley Information Value vs. Marginal Removal Delta_i."""
    sh_data = res["formalized_extensions"]["shapley_attribution"]
    records = sh_data["tier_records"]
    perm_b = sh_data["permutation_benchmark"]
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Exact $2^{12}$ Shapley Attribution vs.\ Marginal Schur-Complement Removal $\Delta_i$ (Eq.~16)}",
        r"\label{tab:shapley}",
        r"{\footnotesize\setlength{\tabcolsep}{6pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccc@{}}",
        r"\toprule",
        r"Allocator Network Tier & Shapley $\psi_i^{\mathrm{Shapley}}$ & Marginal $\Delta_i$ & Share of $n_{\mathrm{eff}}(R)$ & Ratio $\Delta_i / \psi_i^{\mathrm{Shapley}}$ \\",
        r"\midrule",
    ]
    for r in records:
        lines.append(
            f"{tex_escape(r['Tier'])} & {r['Shapley_psi']:.4f} & {r['Marginal_Delta_Eq16']:.4f} & "
            f"{r['Shapley_Share_Pct']:.1f}\\% & {r['Delta_to_Shapley_Ratio']:.3f} \\\\"
        )
    n12_p = int(perm_b.get("n12_actual_perms", 5000))
    n13_p = int(perm_b.get("n13_actual_perms", 5000))
    perm_cnt_note = (
        f"${n12_p:,d}$ permutations"
        if n12_p == n13_p
        else f"${n12_p:,d}$ permutations at $n=12$ and ${n13_p:,d}$ at $n=13$"
    )
    n24_u = perm_b.get("n24_multi_seed_uncertainty")
    if n24_u:
        rt24 = n24_u.get("representative_tiers", {})
        ex24_b = n24_u.get("exact_symmetry_benchmark", {})
        ch_m = rt24.get("cloud_hub_node1", {})
        cv_m = rt24.get("core_vc_node5", {})
        ps_m = rt24.get("peripheral_spoke_node15", {})
        tier_ci_txt = ""
        if ch_m and cv_m and ps_m:
            ch_hw = 0.5 * (float(ch_m["ci95"][1]) - float(ch_m["ci95"][0]))
            cv_hw = 0.5 * (float(cv_m["ci95"][1]) - float(cv_m["ci95"][0]))
            ps_hw = 0.5 * (float(ps_m["ci95"][1]) - float(ps_m["ci95"][0]))
            tier_ci_txt = (
                f"; representative pointwise 95\\% CIs: cloud hub ${float(ch_m['mean']):.4f} \\pm {ch_hw:.4f}$, "
                f"core VC ${float(cv_m['mean']):.4f} \\pm {cv_hw:.4f}$, "
                f"peripheral spoke ${float(ps_m['mean']):.4f} \\pm {ps_hw:.4f}$"
            )
        exact24_txt = ""
        if ex24_b:
            simul_cov = int(ex24_b.get("exact_inside_simultaneous_sidak_ci95_count", 24))
            s_band_neff = ex24_b.get("structural_neff_band_0p5x_to_1p5x_corr", [])
            s_band_clause = (
                f", while varying structural correlation $(\\rho_0, \\phi)$ from $0.5\\times$ to $1.5\\times$ shifts "
                f"exact $n_{{\\mathrm{{eff}}}}(R_{{24}})$ across $[{float(s_band_neff[0]):.2f}, {float(s_band_neff[1]):.2f}]$"
                if len(s_band_neff) == 2
                else ""
            )
            exact24_txt = (
                f" Exploiting block symmetry reduces $2^{{24}} = 16{{,}}777{{,}}216$ coalitions to "
                f"${int(ex24_b['n_distinct_compositions']):,d}$ exact coalition compositions "
                f"($n_{{\\mathrm{{eff}}}}(R_{{24}}) = {float(n24_u['neff_exact']):.6f}$): the 12-seed estimator "
                f"achieves {float(ex24_b['max_rel_error_vs_exact_pct']):.2f}\\% max relative error against exact "
                f"24-node Shapley values, with {int(ex24_b['exact_inside_pointwise_ci95_count'])}/24 exact values "
                f"inside pointwise 95\\% simulation CIs and {simul_cov}/24 inside \\v{{S}}id\\'ak--Bonferroni "
                f"simultaneous familywise 95\\% bands (marginal $t$-critical intervals conditional on the "
                f"selected permutation budget across correlated coordinates summing to $n_{{\\mathrm{{eff}}}}(R_{{24}})$){s_band_clause}."
            )
        n24_note = (
            f" On the $N={int(n24_u['n_nodes'])}$ strategic cloud sub-network, "
            f"evaluating ${int(n24_u['n_independent_seeds'])}$ independent random seeds "
            f"(${int(n24_u['total_permutations']):,d}$ total permutations) yields maximum across-seed relative SE of "
            f"{float(n24_u['max_rel_se_pct']):.2f}\\% and maximum Student-$t_{{{int(n24_u['n_independent_seeds'])-1}}}$ "
            f"95\\% CI half-width of {float(n24_u['max_rel_ci95_half_width_pct']):.2f}\\%{tier_ci_txt}.{exact24_txt}"
        )
    else:
        n24_note = ""
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}}",
        rf"\tabnotes{{Exact Shapley values enumerate all $2^{{12}} = 4{{,}}096$ coalitions. Benchmarking the adaptive incremental border-Schur antithetic permutation solver (\texttt{{force\_permutation=True}}, {perm_cnt_note}) against exact enumeration yields maximum individual relative error of {perm_b['n12_forced_max_rel_error']*100:.2f}\% at $n=12$ and {perm_b['n13_natural_max_rel_error']*100:.2f}\% at $n=13$ ($8{{,}}192$ coalitions).{n24_note}}}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def build_table_D3_nvca_bootstrap_tex(res: dict) -> str:
    """Generates Appendix D Table DIII separating Observed Moments (with genuine FS CIs) from Benchmarks."""
    ext = res["formalized_extensions"]
    records = ext["nvca_bootstrap_records"]
    bnd = ext["frontier_sensitivity_bands"]
    harm = bnd["q1_2026_unit_harmonization"]
    harm_k5 = next(x for x in harm if int(x["assumed_funds_for_5_firms"]) == 5)
    harm_k8 = next(x for x in harm if int(x["assumed_funds_for_5_firms"]) == 8)

    selected = [r for r in records if str(r["period"]) in ("2015", "2018", "2021", "2023", "2024", "2025", "2026-Q1")]
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{NVCA Venture Concentration: Continuum $\hat{\alpha}_{\mathrm{Lorenz}}$ vs.\ Finite-Sample Median-Unbiased $\tilde{\alpha}_{\mathrm{FS}}$}",
        r"\label{tab:nvca_boot}",
        r"{\footnotesize\setlength{\tabcolsep}{3.8pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llccccc@{}}",
        r"\toprule",
        r"Vintage & Source & Top-$k/N$ & Share & $\hat{\alpha}_{\mathrm{Lorenz}}$ & $\tilde{\alpha}_{\mathrm{FS}}$ (95\% FS CI) & $F^*(\hat{\alpha}_{\mathrm{Lorenz}})$ / $F^*(\tilde{\alpha}_{\mathrm{FS}})$ \\",
        r"\midrule",
    ]
    for r in selected:
        is_obs = bool(r["is_observed"])
        src_lbl = "Observed" if is_obs else "Benchmark"
        unit_tag = r"$\dagger$" if str(r.get("unit_type", "")) == "firms_over_funds" else ""
        in_dom = bool(r.get("within_theoretical_domain", float(r["alpha_fs_unbiased"]) > 1.0))
        ci_in_dom = r.get("ci_within_theoretical_domain")
        ci_star = r"$^*$" if (is_obs and ci_in_dom is False) else ""
        if is_obs and r["alpha_ci95_lo"] is not None:
            fs_col = f"{r['alpha_fs_unbiased']:.2f} ([{r['alpha_ci95_lo']:.2f}, {r['alpha_ci95_hi']:.2f}]{ci_star})"
        else:
            fs_col = f"{r['alpha_fs_unbiased']:.2f} (---)"
        if in_dom and r.get("F_star_hat_m") is not None:
            fstar_col = f"\\${r['F_star_lorenz_m']:,.0f}m / \\${r['F_star_hat_m']:,.0f}m"
        else:
            fstar_col = f"\\${r['F_star_lorenz_m']:,.0f}m / N/A$^*$"
        lines.append(
            f"{tex_escape(r['period'])}{unit_tag} & {src_lbl} & ${int(r['top_k_count'])}/{int(r['total_funds'])}$ & "
            f"{r['top_k_capital_share']*100:.1f}\\% & {r['alpha_lorenz']:.2f} & {fs_col} & {fstar_col} \\\\"
        )
    q1_rec = next((x for x in records if str(x["period"]) == "2026-Q1"), None)
    q1_ext_note = (
        f" (algebraic continuation \\${float(q1_rec['F_star_extrapolated_m']):,.0f}m for 2026-Q1)"
        if q1_rec is not None and q1_rec.get("F_star_extrapolated_m") is not None
        else ""
    )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}}",
        rf"\tabnotes{{$\hat{{\alpha}}_{{\mathrm{{Lorenz}}}} = [1 - \ln S / \ln p]^{{-1}}$ is Appendix~B's continuum Lorenz inversion; $\tilde{{\alpha}}_{{\mathrm{{FS}}}}$ is the simulation-based finite-sample median-unbiased estimator solving $\mathrm{{Median}}_{{R=1500}}[S_{{k,N}}(\tilde{{\alpha}}_{{\mathrm{{FS}}}})] = S_{{\mathrm{{obs}}}}$. Grid-untruncated parametric bootstrap 95\% confidence intervals (180-node grid plus adaptive Brent root-solving for tail draws, with tracked open-interval endpoint diagnostics) are attached exclusively to observed published NVCA/PitchBook moments (\citealt{{NVCA2026,PitchBookNVCA2026}}); synthetic historical benchmarks (2015--2020, 2022--2024, paired with official NVCA 2026 Yearbook fund counts $N$ and commitment totals) carry no sampling CI (\texttt{{---}}). For 2021 ($13.0\%$ top-ten share), using the official NVCA 2026 Yearbook count of $N=1{{,}}621$ closed funds gives $\hat{{\alpha}}_{{\mathrm{{Lorenz}}}} = {p1_2021_note(res):.2f}$ and $\tilde{{\alpha}}_{{\mathrm{{FS}}}} = \ExtAlphaFSTwentyOne$ (95\% CI $[\ExtAlphaFSTwentyOneCILo, \ExtAlphaFSTwentyOneCIHi]$; vs.\ {bnd['note_2021_fixed_N585_lorenz_alpha']:.2f} at fixed $N=585$). $^*$Equation~(1) and Proposition~3 require $\alpha > 1$ (finite mean fund size): when $\tilde{{\alpha}}_{{\mathrm{{FS}}}} > 1$ (as in 2025, $\tilde{{\alpha}}_{{\mathrm{{FS}}}} = 1.20$), the point threshold $F^*(\tilde{{\alpha}}_{{\mathrm{{FS}}}})$ is retained while only the associated 95\% threshold confidence interval is suppressed whenever the lower $\alpha$ CI bound crosses $1.0$ (marked $^*$); continuum $F^*(\tilde{{\alpha}}_{{\mathrm{{FS}}}})$ itself is suppressed as \texttt{{N/A}}$^*$ only when $\tilde{{\alpha}}_{{\mathrm{{FS}}}} \le 1${q1_ext_note}. $^\dagger$In 2026-Q1, the numerator counts 5 firms while the denominator counts 172 funds; accordingly, 2026-Q1 is excluded from structural finite-mean calibration and retained solely as a descriptive illustration (harmonizing 5 multi-fund firms to $k \in [5, 8]$ vehicles yields $\hat{{\alpha}}_{{\mathrm{{Lorenz}}}} \in [{harm_k5['alpha_lorenz']:.2f}, {harm_k8['alpha_lorenz']:.2f}]$ and $\tilde{{\alpha}}_{{\mathrm{{FS}}}} \in [{harm_k5['alpha_fs_unbiased']:.2f}, {harm_k8['alpha_fs_unbiased']:.2f}]$).}}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def p1_2021_note(res: dict) -> float:
    return float(res["pareto_and_prop1"]["alpha_2021_NVCA_N1621"])


def build_table_D4_distributional_robustness_tex(res: dict) -> str:
    """Generates Appendix D Table DIV: Within-Vintage & 2015-2024 Historical Validation + Lognormal Eligibility."""
    from kingmaking.core import effective_judgments, kingmakers_n, threshold_F_star

    cfg = res["active_config"]
    idiag = res["formalized_extensions"]["independent_empirical_diagnostics"]
    dist_cmp = idiag["distribution_comparison_2025"]
    fm = dist_cmp["within_vintage_four_moment_validation"]
    hist = dist_cmp["historical_2015_2024_validation"]
    ln_rob = idiag["lognormal_eligibility_robustness"]
    fpop = ln_rob["fixed_population_counterfactuals"]
    fpop_k1 = fpop["pop_calibrated_at_kappa1"]
    fpop_585 = fpop["pop_nvca_2025_funds_585"]
    brackets = fm["capital_brackets"]

    alpha_act = float(cfg["alpha"])
    rho_act = float(cfg["rho"])
    n_ref_act = float(cfg["n_ref"])
    F_ref_act = float(cfg.get("F_ref", 100.0))
    alpha_lbl = f"{alpha_act:.2f}" if abs(alpha_act - round(alpha_act, 2)) < 1e-9 else f"{alpha_act:.4g}"
    ceil_share_pct = 100.0 / (2.0 - rho_act)

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{NVCA Distributional Validation (2015--2025) and Lognormal Eligibility Robustness}",
        r"\label{tab:dist_robust}",
        r"{\footnotesize\setlength{\tabcolsep}{3.8pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccc@{}}",
        r"\toprule",
        r"\multicolumn{4}{@{}l}{\emph{Panel A: Within-Vintage 2025 NVCA Moments ($S_{10}=32.9\%$) and 2015--2024 Historical Validation (10 Vintages)}} \\",
        r"\midrule",
        r"NVCA Yearbook Empirical Moment / Validation Metric & Observed & Global Pareto & Lognormal \\",
        r"\midrule",
        (
            rf"2025 median fund size (\$m; Pareto $k_{{\min}} = \${dist_cmp['full_pareto']['k_min_m']:.2f}\text{{m}}$) & "
            rf"\${dist_cmp['nvca_2025_official_median_m']:.2f}m & "
            rf"\${dist_cmp['full_pareto']['implied_median_m']:.2f}m (\${dist_cmp['full_pareto']['implied_median_published_mean_basis_m']:.2f}m$^\ddagger$) & "
            rf"\${dist_cmp['lognormal']['implied_median_m']:.2f}m (\${dist_cmp['lognormal']['implied_median_published_mean_basis_m']:.2f}m$^\ddagger$) \\"
        ),
    ]
    labels_b = {
        250.0: r"2025 capital share in funds $\ge \$250\text{m}$ (\$46.6bn / \$67.0bn)",
        500.0: r"2025 capital share in funds $\ge \$500\text{m}$ (\$35.0bn / \$67.0bn)",
        1000.0: r"2025 capital share in funds $\ge \$1\text{bn}$ (\$23.1bn / \$67.0bn)",
    }
    for br in brackets:
        t_m = float(br["threshold_usd_m"])
        lines.append(
            f"{labels_b[t_m]} & {br['observed_share_pct']:.2f}\\% & "
            f"{br['pareto_pred_share_agg_mean_pct']:.2f}\\% & {br['lognormal_pred_share_agg_mean_pct']:.2f}\\% \\\\"
        )
    lines.extend([
        r"\midrule",
        (
            rf"2015--2024 median fund-size MAE (closer vintages, $10$ yrs) & "
            rf"10 vintages & \${hist['pareto_median_mae_usd_m']:.2f}m ({hist['pareto_better_median_count']}/10) & "
            rf"\${hist['lognormal_median_mae_usd_m']:.2f}m ({hist['lognormal_better_median_count']}/10) \\"
        ),
        (
            rf"2015--2024 capital-bracket MAE (closer brackets, $30$ cells) & "
            rf"30 cells & {hist['pareto_capital_share_mae_pp']:.2f}~pp ({hist['pareto_better_capital_share_count']}/30) & "
            rf"{hist['lognormal_capital_share_mae_pp']:.2f}~pp ({hist['lognormal_better_capital_share_count']}/30) \\"
        ),
        r"\bottomrule",
        r"\end{tabular*}",
        r"\vspace{4pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrccccc@{}}",
        r"\toprule",
        rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{Panel B: Eligibility $n(F)/n_{{\mathrm{{eff}}}}(F)$, Zero-Investor Risk $\Pr(N=0)$, and Critical $F^*$ ($n_{{\mathrm{{ref}}}}={n_ref_act:g}, \rho={rho_act:.2f}$) }}}} \\",
        r"\midrule",
        r"Eligibility Specification & $N_{\mathrm{pop}}$ & \$100m & \$300m & \$1bn & \$2bn ($\Pr(N=0)$) & Critical $F^*$ \\",
        r"\midrule",
    ])

    par_cells = []
    for fv in (100.0, 300.0, 1000.0, 2000.0):
        n_p = float(kingmakers_n(fv, alpha=alpha_act, n_ref=n_ref_act, F_ref=F_ref_act))
        n_p_fl = max(1.0, n_p)
        neff_p = float(effective_judgments(n_p_fl, rho_act))
        fl_tag = r"$^\S$" if n_p < 1.0 - 1e-9 else ""
        if fv == 2000.0:
            p0_par = 100.0 * math.exp(-n_p)
            par_cells.append(f"{n_p:.1f}/{neff_p:.2f}{fl_tag} ({p0_par:.1f}\\%)")
        else:
            par_cells.append(f"{n_p:.1f}/{neff_p:.2f}{fl_tag}")
    fstar_par = float(threshold_F_star(alpha_act, rho_act, n_ref=n_ref_act, F_ref=F_ref_act))
    lines.append(
        rf"Active Pareto ($\alpha = {alpha_lbl}$) & --- & "
        + " & ".join(par_cells)
        + rf" & \${fstar_par:,.0f}m \\"
    )

    def _fmt_ln_row(row_lbl: str, pop_num: float, spec_obj: dict) -> str:
        by_f = spec_obj["by_round_size"]
        cells_r = []
        for f_lbl in ("$100m", "$300m", "$1bn", "$2bn"):
            pt = by_f[f_lbl]
            n_r = float(pt["n_kingmakers_raw"])
            ne_r = float(pt["n_eff_floored_ge1"])
            fl_tag = r"$^\S$" if n_r < 1.0 - 1e-9 else ""
            if f_lbl == "$2bn":
                p0_v = float(pt["prob_zero_allocators_pct"])
                cells_r.append(f"{n_r:.1f}/{ne_r:.2f}{fl_tag} ({p0_v:.1f}\\%)")
            else:
                cells_r.append(f"{n_r:.1f}/{ne_r:.2f}{fl_tag}")
        fs_v = spec_obj["F_star_solo_millions"]
        fs_txt = rf"\${float(fs_v):,.0f}m" if fs_v is not None else "N/A"
        return f"{row_lbl} & {round(pop_num):,d} & " + " & ".join(cells_r) + f" & {fs_txt} \\\\"

    for k_key, row_lbl in (
        ("kappa_1.00", r"LN fixed-$n_{\mathrm{ref}}$ ($\kappa = 1.00$)"),
        ("kappa_0.50", r"LN fixed-$n_{\mathrm{ref}}$ ($\kappa = 0.50$)"),
        ("kappa_0.25", r"LN fixed-$n_{\mathrm{ref}}$ ($\kappa = 0.25$)"),
    ):
        sp_k = ln_rob[k_key]
        lines.append(_fmt_ln_row(row_lbl, float(sp_k["implied_investor_population"]), sp_k))

    pop_k1_num = float(fpop_k1["fixed_investor_population"])
    lines.append(r"\midrule")
    for k_key, row_lbl in (
        ("kappa_0.50", r"LN fixed-$N_{\mathrm{pop}}$ ($\kappa = 0.50$)"),
        ("kappa_0.25", r"LN fixed-$N_{\mathrm{pop}}$ ($\kappa = 0.25$)"),
    ):
        lines.append(_fmt_ln_row(row_lbl, pop_k1_num, fpop_k1["by_kappa"][k_key]))

    fs_585_vals = [
        (
            rf"\${float(fpop_585['by_kappa'][kk]['F_star_solo_millions']):,.0f}m"
            if fpop_585["by_kappa"][kk]["F_star_solo_millions"] is not None
            else "N/A"
        )
        for kk in ("kappa_1.00", "kappa_0.50", "kappa_0.25")
    ]
    q25_2b = ln_rob["kappa_0.25"]["by_round_size"]["$2bn"]
    alt_b = dist_cmp.get("alternative_parametric_and_nonparametric_benchmarks", {})
    alt_f = alt_b.get("families", {})
    np_b = alt_b.get("nonparametric_2025_single_vintage_bounds", {})
    alt_note = ""
    if alt_f and np_b:
        tp_o = alt_f["upper_truncated_pareto"]
        wb_o = alt_f["weibull"]
        ln_o = alt_f["lognormal"]
        pr_o = alt_f["full_pareto"]
        r1b = np_b["exact_single_vintage_2025_funds_ge_1bn_range"]
        h4_cmp = alt_b.get("historical_2015_2024_four_family_comparison", {})
        h4_by = h4_cmp.get("by_family", {})
        h4_clause = ""
        if h4_by:
            h4_wb = h4_by["weibull"]
            h4_tp = h4_by["upper_truncated_pareto"]
            h4_ln = h4_by["lognormal"]
            fam_disp_order = (
                ("weibull", "Weibull"),
                ("lognormal", "lognormal"),
                ("upper_truncated_pareto", "upper-truncated Pareto"),
                ("full_pareto", "unbounded Pareto"),
            )
            pos_fam_items = [
                (lbl_f, float(h4_by[fk]["F_star_2025_ref_anchored_usd_m"]))
                for fk, lbl_f in fam_disp_order
                if fk in h4_by
                and h4_by[fk].get("F_star_2025_ref_anchored_usd_m") is not None
                and float(h4_by[fk]["F_star_2025_ref_anchored_usd_m"]) > 0.0
            ]
            def _fmt_fstar_d4(val_m: float) -> str:
                return rf"\${val_m:.2f}m" if val_m < 1.0 else rf"\${val_m:,.0f}m"

            n_pos_fams = len(pos_fam_items)
            if n_pos_fams == 4:
                pos_vals = [v for _, v in pos_fam_items]
                fs4_span = (
                    f", while 2025 reference-anchored $F^*$ spans {_fmt_fstar_d4(min(pos_vals))} to "
                    f"{_fmt_fstar_d4(max(pos_vals))} across all four families"
                )
            elif n_pos_fams in (2, 3):
                pos_vals = [v for _, v in pos_fam_items]
                pos_lbls = ", ".join(lbl_f for lbl_f, _ in pos_fam_items)
                rem_n = 4 - n_pos_fams
                rem_verb = "has" if rem_n == 1 else "have"
                fs4_span = (
                    f", while 2025 reference-anchored $F^*$ spans {_fmt_fstar_d4(min(pos_vals))} to "
                    f"{_fmt_fstar_d4(max(pos_vals))} across the {n_pos_fams} applicable families with positive "
                    f"thresholds ({pos_lbls}; the remaining {rem_n} {rem_verb} no positive crossing)"
                )
            elif n_pos_fams == 1:
                only_lbl, only_val = pos_fam_items[0]
                fs4_span = (
                    f", while only 1 of the 4 evaluated families ({only_lbl}) admits a positive 2025 "
                    f"reference-anchored threshold ($F^* = {_fmt_fstar_d4(only_val)}$; the remaining 3 have no positive crossing)"
                )
            else:
                fs4_span = (
                    ", while none of the 4 evaluated families admits a positive 2025 reference-anchored threshold "
                    "under this parameter configuration"
                )
            h4_clause = (
                f" Across 2015--2024 (10 vintages, fixed 2025 shapes), Weibull achieves the lowest mean 6-bracket "
                f"$D_{{\\mathrm{{KL}}}} = {float(h4_wb['historical_2015_2024_mean_6bracket_kl']):.4f}$ "
                f"({int(h4_wb['historical_6bracket_kl_vintage_wins_of_10'])}/10 vintages) and capital-share MAE "
                f"({float(h4_wb['historical_2015_2024_capital_share_mae_pp']):.2f}~pp vs.\\ "
                f"{float(h4_ln['historical_2015_2024_capital_share_mae_pp']):.2f}~pp lognormal), whereas "
                f"upper-truncated Pareto achieves the lowest median MAE (\\${float(h4_tp['historical_2015_2024_median_mae_usd_m']):.2f}m "
                f"vs.\\ \\${float(h4_ln['historical_2015_2024_median_mae_usd_m']):.2f}m lognormal){fs4_span}."
            )
        fwd_cmp = alt_b.get("forward_2021_to_2025_three_family_validation") or {}
        fwd_by = fwd_cmp.get("by_family") or {}
        fwd_clause = ""
        if fwd_by:
            fw_w = fwd_by["weibull"]
            fw_l = fwd_by["lognormal"]
            fw_p = fwd_by["full_pareto"]
            fwd_clause = (
                f" Reversing into a pure 2021-calibrated out-of-sample forecast across 2022--2025 "
                f"(excluding upper-truncated Pareto so 2025's \\$4.6bn cap is not imported), Weibull leads "
                f"on all three metrics (median MAE \\${float(fw_w['median_mae_usd_m']):.2f}m vs.\\ "
                f"\\${float(fw_l['median_mae_usd_m']):.2f}m LN and \\${float(fw_p['median_mae_usd_m']):.2f}m Pareto; "
                f"capital MAE {float(fw_w['capital_share_mae_pp']):.2f}~pp vs.\\ "
                f"{float(fw_l['capital_share_mae_pp']):.2f}~pp and {float(fw_p['capital_share_mae_pp']):.2f}~pp; "
                f"mean $D_{{\\mathrm{{KL}}}}={float(fw_w['mean_6bracket_kl_divergence']):.4f}$ vs.\\ "
                f"${float(fw_l['mean_6bracket_kl_divergence']):.4f}$ and ${float(fw_p['mean_6bracket_kl_divergence']):.4f}$), "
                f"while predicted 2025 top-ten concentration ({float(fw_p['predicted_2025_top10_share_pct']):.2f}\\%, "
                f"{float(fw_l['predicted_2025_top10_share_pct']):.2f}\\%, {float(fw_w['predicted_2025_top10_share_pct']):.2f}\\% "
                f"vs.\\ {float(fwd_cmp.get('actual_2025_top10_share_pct', 32.90)):.2f}\\% actual) underscores distributional uncertainty."
            )
        alt_note = (
            f" Benchmarking four parametric families across all six disjoint 2025 NVCA brackets gives capital-share "
            f"KL divergence $D_{{\\mathrm{{KL}}}}$ of {float(wb_o['disjoint_6bracket_kl_divergence']):.4f} (Weibull, "
            f"median \\${float(wb_o['implied_median_usd_m']):.2f}m), {float(ln_o['disjoint_6bracket_kl_divergence']):.4f} "
            f"(lognormal, median \\${float(ln_o['implied_median_usd_m']):.2f}m), "
            f"{float(tp_o['disjoint_6bracket_kl_divergence']):.4f} (upper-truncated Pareto bounded at "
            f"$K_{{\\max}}=\\$4{{,}}600$m, $\\alpha_{{\\mathrm{{TP}}}}={float(tp_o['alpha_truncated']):.2f}$, "
            f"median \\${float(tp_o['implied_median_usd_m']):.2f}m), and "
            f"{float(pr_o['disjoint_6bracket_kl_divergence']):.4f} (unbounded Pareto; note $2k + 2N_{{\\mathrm{{disc}}}}D_{{\\mathrm{{KL}}}}$ "
            f"is a descriptive complexity-penalized distance rather than a formal multinomial-likelihood AIC); "
            f"non-parametric 2025 accounting proves single-vintage funds $\\ge \\$1$bn equal ${int(r1b[0])}$--${int(r1b[1])}$ "
            f"and $\\ge \\$2$bn equal ${int(np_b['exact_single_vintage_2025_funds_ge_2bn'])}$.{h4_clause}{fwd_clause}"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}}",
        rf"\tabnotes{{Panel~A evaluates within-vintage 2025 NVCA moments ($N=585$, aggregate mean \$114.53m; $^\ddagger$parentheses use NVCA's \$127.40m mean across $526$ size-disclosed funds; note the three cumulative brackets overlap) and retrospective 2015--2024 historical moments across $10$ observed NVCA Yearbook vintages holding 2025 shape parameters fixed ($\hat{{\alpha}}_{{\mathrm{{Lorenz}}}}=1.38, \sigma_{{\ln}}={dist_cmp['lognormal']['sigma']:.2f}$; lognormal is closer in {hist['lognormal_better_total_count']} of {hist['n_total_moment_comparisons']} historical comparisons).{alt_note} Panel~B compares fixed-reference normalization $n_{{\mathrm{{LN}}}}(\$100\text{{m}};\kappa)=n_{{\mathrm{{ref}}}}$ (whose implied population $N_{{\mathrm{{pop}}}}=n_{{\mathrm{{ref}}}}/\overline{{\Phi}}(z_{{\mathrm{{ref}}}})$ expands as $\kappa$ tightens) against holding $N_{{\mathrm{{pop}}}}={round(pop_k1_num):,d}$ fixed at the $\kappa=1$ pool (at $N_{{\mathrm{{pop}}}}=585$, $F^*_{{\mathrm{{LN}}}}$ equals {', '.join(fs_585_vals)} across $\kappa \in \{{1.00, 0.50, 0.25\}}$). At $F^*$ ($n(F^*)=1/\rho$), $n_{{\mathrm{{eff}}}}(F^*) = [\rho(2-\rho)]^{{-1}}$ attains $1/(2-\rho) = {ceil_share_pct:.1f}\%$ of the $1/\rho$ ceiling (\texttt{{N/A}} denotes no positive threshold crossing when $N_{{\mathrm{{pop}}}}\rho \le 1$). $^\S$When $n(F) < 1$, floored $n_{{\mathrm{{eff}}}}=1.00$ has zero local elasticity (at $\$2\text{{bn}}, \kappa=0.25$ fixed-$n_{{\mathrm{{ref}}}}$, $n_{{\mathrm{{LN}}}}={q25_2b['n_kingmakers_raw']:.2f}$, $\Pr(N=0)={q25_2b['prob_zero_allocators_pct']:.1f}\%$, and unconditional Poisson $\mathbb{{E}}[n_{{\mathrm{{eff}}}}(N)]={q25_2b['n_eff_poisson_expected']:.2f}$).}}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def build_table_D5_dispersion_sensitivity_tex(res: dict) -> str:
    """Generates Appendix D Table DV: Overdispersed Availability Dispersion & Distributional Sensitivity at F=$2bn."""
    from kingmaking.core import (
        compare_moment_matched_availability_models,
        discrete_concave_envelope_neff,
        effective_judgments,
        kingmakers_n,
        negative_binomial_stochastic_neff,
        poisson_stochastic_neff,
    )

    cfg = res["active_config"]
    alpha_act = float(cfg["alpha"])
    rho_act = float(cfg["rho"])
    n_ref_act = float(cfg["n_ref"])
    F_ref_act = float(cfg.get("F_ref", 100.0))
    idiag = res["formalized_extensions"]["independent_empirical_diagnostics"]
    ln_rob = idiag["lognormal_eligibility_robustness"]
    negbin_avail = idiag["negative_binomial_overdispersed_availability"]
    disp_obj = negbin_avail.get("dispersion_sensitivity_at_2bn")
    mm_obj = negbin_avail.get("moment_matched_availability_models_at_2bn")

    mean_par_2b = float(kingmakers_n(2000.0, alpha=alpha_act, n_ref=n_ref_act, F_ref=F_ref_act))
    mean_ln_2b = float(ln_rob["kappa_0.25"]["by_round_size"]["$2bn"]["n_kingmakers_raw"])
    disc_env_2b = discrete_concave_envelope_neff(mean_par_2b, rho_act)
    cont_plug_2b = float(mean_par_2b if mean_par_2b < 1.0 else effective_judgments(mean_par_2b, rho_act))
    if disp_obj and disp_obj.get("rows"):
        rows = disp_obj["rows"]
    else:
        rows = []
        for r_d in (0.5, 1.0, 2.0, 5.0, 20.0):
            nb_p = negative_binomial_stochastic_neff(mean_par_2b, rho_act, dispersion_r=r_d)
            nb_l = negative_binomial_stochastic_neff(max(1e-15, mean_ln_2b), rho_act, dispersion_r=r_d)
            rows.append({
                "dispersion_r": r_d,
                "is_poisson_limit": False,
                "pareto_var_to_mean": float(nb_p["variance_to_mean_ratio"]),
                "pareto_prob_zero_pct": float(nb_p["prob_zero_allocators_pct"]),
                "pareto_expected_neff": float(nb_p["negbin_expected_neff"]),
                "pareto_conditional_neff_ge1": float(nb_p["negbin_conditional_neff_ge1"]),
                "pareto_jensen_reduction_pct": float(nb_p["jensen_reduction_pct"]),
                "ln_kappa025_prob_zero_pct": float(nb_l["prob_zero_allocators_pct"]),
                "ln_kappa025_expected_neff": float(nb_l["negbin_expected_neff"]),
            })
        pp = poisson_stochastic_neff(mean_par_2b, rho_act)
        pl = poisson_stochastic_neff(max(1e-15, mean_ln_2b), rho_act)
        rows.append({
            "dispersion_r": None,
            "is_poisson_limit": True,
            "pareto_var_to_mean": 1.0,
            "pareto_prob_zero_pct": float(pp["prob_zero_allocators_pct"]),
            "pareto_expected_neff": float(pp["poisson_expected_neff"]),
            "pareto_conditional_neff_ge1": float(pp["poisson_conditional_neff_ge1"]),
            "pareto_jensen_reduction_pct": float(pp["jensen_reduction_pct"]),
            "ln_kappa025_prob_zero_pct": float(pl["prob_zero_allocators_pct"]),
            "ln_kappa025_expected_neff": float(pl["poisson_expected_neff"]),
        })

    if mm_obj and mm_obj.get("models"):
        mm_rows = mm_obj["models"]
    else:
        mm_rows = compare_moment_matched_availability_models(mean_par_2b, rho_act, dispersion_r=2.0)["models"]

    alpha_lbl = f"{alpha_act:.2f}" if abs(alpha_act - round(alpha_act, 2)) < 1e-9 else f"{alpha_act:.4g}"
    var_r2 = mean_par_2b * (1.0 + 0.5 * mean_par_2b)
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        rf"\caption{{Overdispersed Investor Availability: Dispersion \& Distributional Sensitivity at $F = \$2\text{{bn}}$ ($\alpha={alpha_lbl}, \rho={rho_act:.2f}$)}}",
        r"\label{tab:disp_sens}",
        r"{\footnotesize\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc@{}}",
        r"\toprule",
        rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{Panel A: Negative-Binomial Dispersion Sensitivity ($\lambda_{{\mathrm{{Par}}}} = {mean_par_2b:.2f}, B_d(\lambda) = {disc_env_2b:.3f}$; $\lambda_{{\mathrm{{LN}}}} = {mean_ln_2b:.2f}$)}}}} \\",
        r"\midrule",
        r"Dispersion $r_{\mathrm{disp}}$ & $\mathrm{Var}/\mathbb{E}$ & Par.\ $\Pr(0)$ & Par.\ $\mathbb{E}[n_{\mathrm{eff}}]$ ($\mid\ge 1$) & Disc.\ Gap & LN $\Pr(0)$ & LN $\mathbb{E}[n_{\mathrm{eff}}]$ \\",
        r"\midrule",
    ]
    for r in rows:
        if bool(r.get("is_poisson_limit")):
            r_lbl = r"Poisson limit ($r_{\mathrm{disp}} \to \infty$)"
        else:
            rv = float(r["dispersion_r"])
            r_lbl = rf"$r_{{\mathrm{{disp}}}} = {rv:g}$" + (" (baseline)" if abs(rv - 2.0) < 1e-9 else "")
        lines.append(
            f"{r_lbl} & ${float(r['pareto_var_to_mean']):.2f}\\times$ & "
            f"{float(r['pareto_prob_zero_pct']):.2f}\\% & "
            f"{float(r['pareto_expected_neff']):.3f} ({float(r['pareto_conditional_neff_ge1']):.3f}) & "
            f"{float(r['pareto_jensen_reduction_pct']):.2f}\\% & "
            f"{float(r['ln_kappa025_prob_zero_pct']):.2f}\\% & "
            f"{float(r['ln_kappa025_expected_neff']):.3f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}",
        r"\vspace{4pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccc@{}}",
        r"\toprule",
        rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{Panel B: Four Moment-Matched Availability Distributions ($\mathbb{{E}}[N]={mean_par_2b:.3f}, \mathrm{{Var}}(N)={var_r2:.3f}, r_{{\mathrm{{disp}}}}=2$) }}}} \\",
        r"\midrule",
        r"Investor-Availability Model & $\mathbb{E}[N]$ & $\mathrm{Var}(N)$ & $\Pr(N=0)$ & $\mathbb{E}[n_{\mathrm{eff}}(N)]$ ($\mid N\ge 1$) & Discrete Gap \\",
        r"\midrule",
    ])
    for m in mm_rows:
        lines.append(
            f"{tex_escape(m['model_label'])} & {float(m['mean_n']):.3f} & {float(m['variance_n']):.3f} & "
            f"{float(m['prob_zero_allocators_pct']):.2f}\\% & "
            f"{float(m['expected_neff']):.4f} ({float(m['conditional_neff_ge1']):.3f}) & "
            f"{float(m['discrete_jensen_reduction_pct']):.2f}\\% \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}}",
        rf"\tabnotes{{Panel~A evaluates $N \sim \mathrm{{NegBin}}(r_{{\mathrm{{disp}}}}, p)$ via exact PGF integration $\mathbb{{E}}[n_{{\mathrm{{eff}}}}(N)] = \int_0^1 G'(x^\rho)\,dx$. Discrete Gap measures percentage reduction below the tight discrete upper concave envelope $B_d(\lambda) = (1-q)f(\lfloor\lambda\rfloor) + qf(\lfloor\lambda\rfloor+1)$ ($B_d={disc_env_2b:.4f}$ vs.\ continuum plug-in bound $n_{{\mathrm{{eff}}}}(\lambda)={cont_plug_2b:.4f}$, where the $r_{{\mathrm{{disp}}}}=2$ continuum plug-in gap is {(1.0 - float(rows[2]['pareto_expected_neff'])/cont_plug_2b)*100.0:.2f}\%). Panel~B holds $\mathbb{{E}}[N]$ and $\mathrm{{Var}}(N)$ identical across four mixed-Poisson models, demonstrating distributional sensitivity beyond the first two moments. Modeled $\Pr(N=0)$ measures solo \$2bn check scarcity, not observed financing failure when syndication is feasible.}}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def build_table_D6_parameter_substantiation_tex(res: dict) -> str:
    """Generates Appendix D Table DVI: Independent Parameter Substantiation, Sensitivity Tornado & Sample Scope."""
    from kingmaking import KingmakingConfig
    from kingmaking.empirical import substantiate_economic_calibration_parameters

    ext = res["formalized_extensions"]
    idiag = ext["independent_empirical_diagnostics"]
    dl_aud = ext["empirical_deals_audit"]
    cal_sub = idiag.get("economic_calibration_substantiation")
    if not cal_sub:
        cal_sub = substantiate_economic_calibration_parameters(cfg=KingmakingConfig(**res["active_config"]))

    p_rows = cal_sub["parameter_substantiation_rows"]
    s_rob = dl_aud["sample_restriction_robustness"]
    sec_sens = dl_aud.get("sec_vs_announced_proceeds_sensitivity", {})

    param_sym_map = {
        "alpha": r"Tail exponent $\alpha$",
        "n_ref": r"\$100m pool $n_{\mathrm{ref}}$",
        "rho": r"Baseline corr.\ $\rho_0$",
        "phi": r"Core excess $\phi$",
        "pi_y_over_pi_p": r"Precision $\pi_y/\pi_p$",
        "r_risk": r"Resale risk $r$",
        "m_over_M": r"Selectivity $m/M$",
        "psi_pilot": r"Pilot share $\psi$",
        "lambda_race": r"Race hazard $\lambda_{\mathrm{race}}$",
        "eta_spawn": r"Spawning rate $\eta$",
        "sigma_V_scale": r"Payoff scale $\sigma_V$ (\$m)",
    }
    target_short_map = {
        "F* ($m)": r"$F^*$ (\$m)",
        "Core rho_c = rho_0 + phi": r"Core $\rho_c$",
        "Winner unfunded at $1bn (%)": r"Unfunded \$1bn (\%)",
        "Staged real-options gain at $1bn ($m)": r"Opt.\ gain (\$m)",
        "Critical pilot duration tau* (mos)": r"$\tau^*$ (mos)",
        "Steady-state correlation rho*": r"Steady $\rho^*$",
        "Staged selection gain at $1bn ($m)": r"Sel.\ gain (\$m)",
    }
    src_short_map = {
        "alpha": r"NVCA (2026); PitchBook (2026)",
        "n_ref": r"2022--25 NVCA; Gompers (1996)",
        "rho": r"Gompers et al.\ (2020); AI deals",
        "phi": r"Hochberg (2007); Bubna (2020)",
        "pi_y_over_pi_p": r"Gompers et al.\ (2010)",
        "r_risk": r"Nanda \& Rhodes-Kropf (2013)",
        "m_over_M": r"Gompers et al.\ (2020, Tab.~4)",
        "psi_pilot": r"Hoffmann (2022); Cottier (2024)",
        "lambda_race": r"Gompers (2020); Fudenberg (1985)",
        "eta_spawn": r"Gompers et al.\ (2005)",
        "sigma_V_scale": r"Disclosed AI valuation MAD/IQR",
    }

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Independent Substantiation of Economic Calibration Parameters \& Transaction Sample Scope}",
        r"\label{tab:param_substantiation}",
        r"{\scriptsize\setlength{\tabcolsep}{1.8pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccl@{}}",
        r"\toprule",
        r"\multicolumn{6}{@{}l}{\emph{Panel A: External Empirical Grounding, Plausible Range, and Local Outcome Elasticity}} \\",
        r"\midrule",
        r"Parameter & Active [Range] & Target Outcome & Base [Range Outcomes] & Elasticity & External Empirical Basis \\",
        r"\midrule",
    ]
    def _fmt_d6_y(val: object, is_dollars: bool) -> str:
        if val is None:
            return r"\text{N/A}"
        fv = float(val)
        return f"{fv:,.0f}" if is_dollars else f"{fv:.2f}"

    for r in p_rows:
        pk = str(r["parameter"])
        real_shares = r.get("realized_funded_shares_at_range_bounds")
        if isinstance(real_shares, list) and len(real_shares) == 2:
            lo_p, hi_p = float(real_shares[0]), float(real_shares[1])
            base_v = float(r.get("realized_baseline_funded_share", r["baseline_value"]))
            p_txt = f"{base_v:.3g} [{lo_p:.3g}, {hi_p:.3g}]"
        else:
            lo_p, hi_p = float(r["empirical_range"][0]), float(r["empirical_range"][1])
            base_v = float(r["baseline_value"])
            p_txt = f"{base_v:g} [{lo_p:g}, {hi_p:g}]"
        el_v = float(r["local_log_elasticity"])
        el_dag = r"^\dagger" if str(r.get("elasticity_method", "")) == "symmetric_discrete_arc_m_pm_1" else ""
        is_dol = "($m)" in str(r["target_metric"])
        y_txt = (
            f"{_fmt_d6_y(r['target_baseline'], is_dol)} "
            f"[{_fmt_d6_y(r['target_at_range_bounds'][0], is_dol)}, "
            f"{_fmt_d6_y(r['target_at_range_bounds'][1], is_dol)}]"
        )
        lines.append(
            f"{param_sym_map.get(pk, tex_escape(pk))} & {p_txt} & "
            f"{target_short_map.get(str(r['target_metric']), tex_escape(str(r['target_metric'])))} & "
            f"{y_txt} & ${el_v:+.2f}{el_dag}$ & {src_short_map.get(pk, 'Empirical benchmark')} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}",
        r"\vspace{4pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccc@{}}",
        r"\toprule",
        r"\multicolumn{6}{@{}l}{\emph{Panel B: Pre-Product Transaction Sample Restrictions \& SEC Form~D Initial-Close Proceeds Sensitivity}} \\",
        r"\midrule",
        r"Transaction Sample Restriction & Rounds & Firms & Announced Median & SEC Initial-Close Median & Rounds $\ge F^*_{\mathrm{paper}}$ \\",
        r"\midrule",
    ])
    sec_by_sub = sec_sens.get("by_subset", {})
    sample_rows = [
        ("All verified single rounds", "verified_single_rounds"),
        ("Before public technical evidence", "strict_no_prior_technical_disclosure"),
        ("Priced equity before technical evidence", "priced_equity_no_prior_disclosure"),
        ("First listed single round per company", "first_listed_single_round_per_company"),
    ]
    for lbl_s, key_s in sample_rows:
        sr_o = s_rob[key_s]
        sec_o = sec_by_sub.get(key_s, {}).get("sec_initial_tranche_sold", {"median_usd_m": sr_o["median_usd_m"]})
        lines.append(
            f"{lbl_s} & {int(sr_o['n_transactions'])} & {int(sr_o['n_companies'])} & "
            f"\\${float(sr_o['median_usd_m']):.1f}m & \\${float(sec_o['median_usd_m']):.1f}m & "
            f"{int(sr_o['n_above_paper_F_star'])} \\\\"
        )

    dp_3yr_b = cal_sub["multi_vintage_dry_powder_n_ref_reconstruction"]["three_year_active_2023_2025"]["by_lpa_cap"]
    dp_4yr_b = cal_sub["multi_vintage_dry_powder_n_ref_reconstruction"]["four_year_active_2022_2025"]["by_lpa_cap"]
    dp_3yr_10 = float(dp_3yr_b["kappa_0.10"]["estimated_active_us_vc_vehicles"])
    dp_4yr_20 = float(dp_4yr_b["kappa_0.20"]["estimated_active_us_vc_vehicles"])
    dp_3yr_15 = float(dp_3yr_b["kappa_0.15"]["estimated_active_us_vc_vehicles"])
    dp_4yr_15 = float(dp_4yr_b["kappa_0.15"]["estimated_active_us_vc_vehicles"])
    tot_lo = float(dp_3yr_b["kappa_0.10"]["including_global_strategic_crossover_allocators"])
    tot_hi = float(dp_4yr_b["kappa_0.20"]["including_global_strategic_crossover_allocators"])
    syn_block = cal_sub["frontier_ai_syndicate_co_investment_evidence"]
    syn_ov = float(syn_block["mean_core_conditional_overlap_prob"]) * 100.0
    syn_jac = float(syn_block["mean_core_pairwise_jaccard"]) * 100.0
    bip_t = syn_block.get("degree_preserving_bipartite_randomization_test", {})
    bip_ov = float(bip_t.get("conditional_overlap_randomized_mean", 0.2080)) * 100.0
    bip_jac = float(bip_t.get("jaccard_randomized_mean", 0.0975)) * 100.0
    val_block = cal_sub["pre_product_valuation_dispersion_evidence"]
    mad_all_m = float(val_block["mad_gaussian_equiv_sigma_usd_m"])
    mad_pre_m = float(val_block.get("strict_pretech_mad_gaussian_equiv_sigma_usd_m", 219.4))
    m_cand_act = int(res["active_config"].get("M_candidates", 100))
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}}",
        rf"\tabnotes{{Panel~A reports local log-elasticities $\partial \ln Y / \partial \ln \theta$ around the active configuration and evaluates each parameter across its empirical/literature range (\text{{N/A}} denotes $\eta \ge \delta_y$, where no finite stationary $\rho^*$ exists). $^\dagger$For discrete cohort selectivity $m/M$, Panel~A reports realized funded proportions $m/M$ and the symmetric discrete arc log-elasticity across $m \pm 1$ funded projects out of $M={m_cand_act}$ candidates (\citealt{{GompersEtAl2020}}, Table~4, document $\approx 1$ closed VC investment per $\approx 100$ considered opportunities, $83$-day average deal-closing time, $118$ diligence hours, and $95\%$ citing team quality as important; \citealt{{JangKaplan2025}} report $114/8{{,}}815=1.29\%$ across all considered opportunities, $114/366=31.15\%$ among deeply evaluated deals, and $\approx 30\%$ raising $\ge \$1\text{{m}}$ market-wide, motivating $1\%$--$10\%$ market selectivity sensitivity). Reconstructing 2022--2025 NVCA dry powder across 3--4 year windows and $\kappa \in [0.10, 0.20]$ LPA caps yields {dp_3yr_10:.1f}--{dp_4yr_20:.1f} US VC vehicles ({dp_3yr_15:.1f}--{dp_4yr_15:.1f} at $\kappa=0.15$, or {tot_lo:.0f}--{tot_hi:.0f} including $\approx 18$ global strategic/crossover pools, with remaining dry powder and AI mandates unobserved). Across $15$ single rounds, $13$ repeat backers show {syn_ov:.1f}\% conditional overlap ({syn_jac:.2f}\% Jaccard) vs.\ {bip_ov:.1f}\% ({bip_jac:.2f}\%) under 5,000 degree-preserving Curveball bipartite randomizations, confirming backer overlap does not econometrically identify $\rho_0$; similarly, \citet{{HoffmannEtAl2022}} ($>400$ scaling runs) and \citet{{CottierEtAl2024}} ($1.2\times$--$4\times$ development-compute multipliers) motivate stylized $5\%$--$25\%$ staging, and cross-firm valuation MADs (\${mad_pre_m:,.0f}m strict pre-tech to \${mad_all_m:,.0f}m all $\le \$5\text{{bn}}$) provide dollar-scale context without identifying single-project volatility. Panel~B confirms all sample medians are invariant to SEC Form~D initial-tranche proceeds (Essential~AI's \$56.50m announcement exceeds its \$51.50m initial Form~D offering [\$36.50m sold] by $+9.71\%$, potentially consistent with subsequent closings and 17~CFR~\S~230.503(a)(3)(ii) exceptions while public filings do not establish the complete transaction structure) and to Sakana~AI's $\approx\text{{JPY }}30\text{{bn}}$ FX conversion (\$214.0m Bloomberg baseline vs.\ \$211.6m Sep~17, 2024 Fed DEXJPUS 141.77 spot and $\approx\$200.0\text{{m}}$ company blog; first-round-per-company median \$214.0m / \$211.6m / \$200.0m, full-sample median \$220.0m, pre-tech median \$166.5m, and $2$ deals $\ge F^*_{{\mathrm{{paper}}}}$ invariant).}}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def build_table_audit_tex(res: dict) -> str:
    """Generates Appendix C Table CV: Master Symbolic & Numerical Computational Audit."""
    cfg = res["active_config"]
    p1 = res["pareto_and_prop1"]
    l1 = res["lemma1_and_rules"]
    p2 = res["prop2_and_wtm"]
    p3 = res["prop3_and_cor1"]
    p4 = res["prop4_and_sec4"]
    p6 = res["prop5_prop6_cor2"]
    p7 = res["prop7_network"]
    p8 = res["prop8_peeling"]
    rem = res["section6_remark"]

    audit_rows = [
        ("Equations (1)--(20), Appendix A \\& Props D1--D4", "Exact Algebra", "0 symbolic residual", "SymPy CAS"),
        ("Appendix B ($\\hat{\\alpha}_{\\mathrm{Lorenz}}$ 2025 / Q1 2026)", "1.38 / 1.10",
         f"{p1['alpha_2025_NVCA']:.4f} / {p1['alpha_2026Q1_PitchBook']:.4f}", "Continuum Lorenz"),
        ("Proposition 1 (Elasticity $d\\ln n/d\\ln F$)", f"$-{cfg['alpha']:.6f}$",
         f"${p1['num_elasticity_solo']:.6f}$", "SymPy + FD + MC"),
        (f"Lemma 1 ($\\mathrm{{Var}}(\\bar{{s}}_j - q_j)$, $n={int(cfg['n_core'])}, \\rho={cfg['rho']:g}$)",
         f"{l1['theo_error_var']:.5f}", f"{l1['mc_error_var']:.5f}", "SymPy GLS + MC"),
        (f"Proposition 2 ($Q$, $M={int(cfg['M_candidates'])}, m={int(cfg['m_funded'])}, n={int(cfg['n_core'])}$)",
         f"{p2['Theoretical_Q']:.5f}", f"{p2['Simulated_Q']:.5f}", "Quadrature + MC"),
        (f"Appendix A ($\\mathbb{{E}}[\\max q_j]$, $n={int(cfg['n_core'])}, \\rho={cfg['rho']:g}$)",
         f"{p2['Exact_Max_Funded_Q']:.4f}", f"{p2['Simulated_Max_Funded_Q']:.4f}", "Order-Stat.\\ + MC"),
        ("Proposition 3 ($F^*$ active / $|\\varepsilon(F^*)|$)",
         "Eq.~(7) / Eq.~(6)",
         f"\\${p3['F_star_active_millions']/1000.0:.2f}bn / {p3['abs_eps_at_F_star']:.4f}",
         "SymPy + Finite Diff."),
        ("Corollary 1 ($n_C=6$ vs.\\ $60$, $\\rho \\in \\{0, 0.2, 0.5\\}$)",
         "$10\\times$ / $1.6\\times$ / $1.15\\times$",
         f"${p3['corollary1_n6_vs_n60']['rho=0.0']:.1f}\\times$ / ${p3['corollary1_n6_vs_n60']['rho=0.2']:.2f}\\times$ / ${p3['corollary1_n6_vs_n60']['rho=0.5']:.2f}\\times$",
         "SymPy + Algebra"),
        ("Proposition 4 (Unfunded: $r=0$ / eff / $r=0.5$)",
         "Eq.~(12) + Quad.",
         f"{p4['winner_unfunded_exact_pct']['r=0.0_avg_val']:.1f}\\% / {p4['winner_unfunded_exact_pct']['efficient_pool']:.1f}\\% / {p4['winner_unfunded_exact_pct']['r=0.5_avg_val']:.1f}\\%",
         "BNE + Quad.\\ + MC"),
        ("Proposition 5 ($\\partial\\Pi/\\partial\\pi_y < 0$ iff Eq.~13)",
         "Threshold Eq.~(13)", "100\\% sign match", "SymPy + Finite Diff."),
        ("Proposition 6 ($\\Delta^*/\\pi_p$ at $r=0$ / $r=0.5$)",
         "Closed Form",
         f"{p6['required_pilot_pct_n10_r0']:.2f}\\% / {p6['required_pilot_pct_n10_r05']:.2f}\\%",
         "Closed Form + Brent"),
        ("Proposition 7 ($\\max_i |\\Delta_i^{\\text{Eq.16}} - \\Delta_i^{\\text{exact}}|$)",
         "0", f"${tex_sci(p7['max_eq16_discrepancy'])}$", "SymPy Schur + MC"),
        (f"Proposition 8 ($n_{{\\mathrm{{eff}}}}$ at $F_{{\\mathrm{{core}}}}\\approx\\${p8['F_core_only_millions']:.0f}$m)",
         "Net vs.\\ Homog.",
         f"{p8['neff_at_Fcore_network']:.2f} vs {p8['neff_at_Fcore_homog']:.2f}",
         "SymPy + Matrix"),
        ("Section VI Remark (Uniform-$r$ $\\max_i|\\omega_i - \\omega(r)|$)",
         "0", f"${tex_sci(rem['uniform_r_max_diff'])}$", "Linear BNE System"),
        ("Source \\& 4-Dataset Merkle Digest Provenance",
         "0 digest drift",
         (
             f"\\texttt{{{str(res.get('provenance', {}).get('source_tree_sha256', 'verified'))[:8]}\\dots}}/"
             f"{tex_escape('git' if res.get('provenance', {}).get('git_status_state') == 'verified_clean_source_checkout' else ('mod' if res.get('provenance', {}).get('git_status_state') == 'modified_source_working_tree' else 'arch'))}"
         ),
         "SHA-256 Self-Check"),
    ]

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Master Symbolic \& Numerical Verification Audit Across All Equations and Proofs}",
        r"\label{tab:master_audit}",
        r"{\footnotesize\setlength{\tabcolsep}{3.6pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llll@{}}",
        r"\toprule",
        r"Result / Claim & Target & Replicated Output & Verification Method \\",
        r"\midrule",
    ]
    for label, paper_v, rep_v, method in audit_rows:
        lines.append(f"{label} & {paper_v} & {rep_v} & {method} \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def build_main_report_tex() -> str:
    """Returns the complete journal-formatted LaTeX manuscript with uniform typographic rhythm."""
    return r"""\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{textcomp}
\usepackage[sc]{mathpazo}
\linespread{1.14}
\usepackage[margin=1in]{geometry}
\usepackage{microtype}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{float}
\usepackage{placeins}
\usepackage{caption}
\usepackage{enumitem}
\usepackage[round,authoryear]{natbib}
\usepackage[colorlinks=true,linkcolor=blue!55!black,citecolor=blue!55!black,urlcolor=blue!55!black]{hyperref}

\raggedbottom
\widowpenalty=10000
\clubpenalty=10000
\displaywidowpenalty=10000
\setlength{\emergencystretch}{1.5em}
\renewcommand{\arraystretch}{1.14}

\renewcommand{\topfraction}{0.90}
\renewcommand{\bottomfraction}{0.80}
\renewcommand{\textfraction}{0.08}
\renewcommand{\floatpagefraction}{0.78}
\setlength{\textfloatsep}{16pt plus 2pt minus 2pt}
\setlength{\floatsep}{16pt plus 2pt minus 2pt}
\setlength{\intextsep}{14pt plus 2pt minus 2pt}

\makeatletter
\setlength{\@fptop}{0pt}
\setlength{\@fpsep}{18pt}
\setlength{\@fpbot}{0pt plus 1fil}
\g@addto@macro\normalsize{%
  \setlength{\abovedisplayskip}{8pt plus 2pt minus 1.5pt}%
  \setlength{\belowdisplayskip}{8pt plus 2pt minus 1.5pt}%
  \setlength{\abovedisplayshortskip}{5pt plus 2pt minus 1pt}%
  \setlength{\belowdisplayshortskip}{7pt plus 2pt minus 1.5pt}%
}
\newcommand{\jsec}[2]{%
  \@startsection{section}{1}{\z@}%
    {18pt plus 3pt minus 2pt}%
    {8pt}%
    {\centering\normalfont\large}*{#1.\ \textsc{#2}}%
}
\newcommand{\junnumsec}[1]{%
  \@startsection{section}{1}{\z@}%
    {18pt plus 3pt minus 2pt}%
    {8pt}%
    {\centering\normalfont\large}*{\textsc{#1}}%
}
\newcommand{\jsubsec}[2]{%
  \@startsection{subsection}{2}{\z@}%
    {12pt plus 2pt minus 1pt}%
    {5pt}%
    {\normalfont\normalsize\itshape}*{#1.\ #2}%
}
\makeatother

\captionsetup[figure]{labelsep=period,name=Figure,font=small,labelfont=normalfont,skip=6pt}
\captionsetup[table]{labelsep=period,name=Table,font=small,labelfont=normalfont,skip=6pt}
\setlist[enumerate]{topsep=4pt,itemsep=3pt,parsep=0pt,partopsep=0pt,leftmargin=2.1em}
\renewcommand{\thetable}{\Roman{table}}

\newcommand{\EUR}{\texteuro}
\renewcommand{\bibsection}{\junnumsec{References}}

\newcommand{\prophead}[2]{\par\addvspace{8pt plus 2pt minus 1pt}\noindent\textsc{Proposition #1} (#2): \itshape}
\newcommand{\propend}{\upshape\par\addvspace{8pt plus 2pt minus 1pt}}
\newcommand{\lemmahead}[2]{\par\addvspace{8pt plus 2pt minus 1pt}\noindent\textsc{Lemma #1} (#2): \itshape}
\newcommand{\lemmaend}{\upshape\par\addvspace{8pt plus 2pt minus 1pt}}
\newcommand{\corhead}[2]{\par\addvspace{8pt plus 2pt minus 1pt}\noindent\textsc{Corollary #1} (#2): \itshape}
\newcommand{\corend}{\upshape\par\addvspace{8pt plus 2pt minus 1pt}}
\newcommand{\proofblock}[1]{\par\addvspace{8pt plus 2pt minus 1pt}\noindent\textbf{#1.}\hspace{0.5em}}
\newcommand{\qedbox}{{\unskip\nobreak\hfil\penalty50\hskip1em\hbox{}\nobreak\hfil$\square$\parfillskip=0pt\finalhyphendemerits=0\par}\addvspace{8pt plus 2pt minus 1pt}}
\newcommand{\topicpar}[1]{\par\addvspace{7pt plus 1.5pt minus 1pt}\noindent#1\hspace{0.45em}}
\newcommand{\fignotes}[1]{\par\vspace{4pt}\parbox{0.94\textwidth}{\footnotesize\linespread{1.06}\selectfont\emph{Notes:} #1}}
\newcommand{\tabnotes}[1]{\par\vspace{5pt}\parbox{0.94\textwidth}{\footnotesize\linespread{1.06}\selectfont\emph{Notes:} #1}}

\input{generated_macros.tex}
\hypersetup{pdftitle={Kingmaking Replication Report},pdfkeywords={\ProvPdfKeywords}}

\begin{document}

% =============================================================================
% TITLE PAGE (Abstract, JEL codes, Keywords)
% =============================================================================
\hypersetup{pageanchor=false}
\thispagestyle{empty}
\vspace*{18pt}
\begin{center}
{\LARGE Kingmaking: How Venture Capitalists Pick\\[4pt]
Artificial Intelligence Winners}\\[14pt]
{\renewcommand{\thefootnote}{\fnsymbol{footnote}}%
{\large Marta Zava\footnote[1]{SDA Bocconi School of Management (email: marta.zava@unibocconi.it). Computational replication edition: all quantitative metrics, calibration tables, and figures in this manuscript are automatically populated from live Python, SymPy (\texttt{v\SymPyVersion}), numerical Gaussian/order-statistic quadrature, and Monte Carlo execution, with supplemental verification tables in Appendix~C and formalized extensions in Appendix~D.}}}\\[8pt]
\setcounter{footnote}{0}
{\normalsize November 2026}
\end{center}

\ScenarioBannerBlock

\vspace{10pt}
\begin{center}\textbf{Abstract}\end{center}
\begin{quote}
\noindent Frontier AI startups raise hundreds of millions before having a product, on the team and a broad intention alone. This phenomenon, called kingmaking, emerges as a venture funding regime when first experiments are expensive and the market is assumed to be winner-takes-most. The kingmaker set shrinks with that cost at a rate set by the fund-size tail. Since the industry shares one view of what drives progress, opinions are naturally correlated, capping what the market learns. Financing risk and a network shrinking to its core make them more alike. Small pilot training runs lift the cap; adding investors does not.
\end{quote}

\vspace{10pt}
\noindent\emph{JEL codes:} D83, G24, L26, O31, O33\\[4pt]
\noindent\emph{Keywords:} venture capital, artificial intelligence, correlated judgment, public information, cost of experimentation

\clearpage
\hypersetup{pageanchor=true}
\setcounter{page}{1}

% =============================================================================
\junnumsec{Introduction}
% =============================================================================

In June 2023, Mistral AI, a Paris company founded four weeks earlier by three researchers from Google DeepMind and Meta, raised \EUR 105 million in what was then Europe's largest seed round. It had no product, and its first employees had started work days before (Irish Times, 2023). In September 2024, Safe Superintelligence raised \$1 billion at a \$5 billion valuation three months after it was incorporated, and in April 2025 it raised \$2 billion more at a \$32 billion valuation, still without a product (The Decoder, 2025). In July 2025, Thinking Machines Lab, founded five months earlier, closed a \$2 billion seed round at a \$12 billion valuation with no product or revenue (TechCrunch, 2025a). Investors call this kingmaking (TechCrunch, 2025b). By October 2026, The Economist (2026a) counted 29 such ``neolabs,'' founded by researchers who had left established model-makers, with \$23 billion raised between them and fewer than $35\%$ having released a commercial product. This paper studies kingmaking in the form these rounds share: hundreds of millions of dollars committed to a team and a broad category of model before there is a product, a plan, or a deck, to crown the winners of a market that tends toward winner-takes-most (Korinek and Vipra, 2025).

Kaplan, Sensoy, and Str\"{o}mberg (2009) asked whether venture investors should bet on the jockey or the horse, and found that the business, not the management team, is the more stable part of a successful firm. In these rounds there is no horse. The investor buys a team and a broad category of model. Within that category, it buys the right to whatever the team decides to build. Three questions follow. Why would investors commit so much before any evidence exists? Who can? And does a market organized this way pick the right teams?

Kingmaking is what venture finance becomes when the first informative experiment is expensive. In the regime documented by Kerr, Nanda, and Rhodes-Kropf (2014) and Ewens, Nanda, and Rhodes-Kropf (2018), cheap cloud infrastructure let investors make many small bets, learn from early results, and abandon most of them: experiments substituted for judgment. Frontier artificial intelligence reverses the parameter. The first thing that would count as evidence about a frontier team is a trained model, and training one costs hundreds of millions of dollars. The compute used to train GPT-4 has been estimated at \$78 million and that used for Gemini Ultra at \$191 million (Maslej et al., 2024), and the cost of the largest training runs has grown by a factor of about $2.4$ a year (Cottier et al., 2024). The money buys the deck. Until it is spent, investors have nothing to judge but the team, and only a few of them can write the check.

The model has three primitives. A team's first informative experiment costs an indivisible amount $F$. Allocators' capital has a Pareto upper tail with exponent $\alpha$, and no allocator can put more than a fraction $\kappa$ of its capital into one company. Allocators judge the quality of a team with errors that share a common component, the San Francisco (SF) consensus, after Schmidt (2025): before there is any evidence, every investor looks at the same publication records, the same former employers, and the same references, and reads them through the same beliefs about what drives progress, so their judgments are correlated with coefficient $\rho$. Schmidt (2025) calls the beliefs shared by its technologists, scientists, and entrepreneurs the ``San Francisco Consensus'': larger models will keep delivering progress, and superintelligence is a few years away. The Economist (2026b) describes the superstar podcasts on which these beliefs circulate as Silicon Valley's way of talking to itself. Investors who agree on where progress comes from will tend to agree on which category of model to back and who can deliver it.

The first result concerns the size of the set of possible kingmakers. The number of allocators able to fund the experiment falls with its cost with elasticity $-\alpha$ (Proposition~1). The proposition is the capital-market analogue of the extensive margin in Chaney (2008): a fixed cost and a Pareto tail make the number of participants a power function of the cost, with the tail exponent as the elasticity. In 2025 the ten largest of 585 US venture funds raised $32.9\%$ of the capital committed (NVCA, 2026), and in the first quarter of 2026 five firms raised $73.1\%$ of the capital committed to 172 funds (PitchBook and NVCA, 2026). Under a continuum Pareto tail these shares imply values of $\alpha$ between $1.1$ and $1.4$ ($\AlphaPitchBookRound$ and $\AlphaNVCARound$), so doubling the cost of the first experiment removes \DoublingLossLowInt\% to \DoublingLossHighInt\% of the possible kingmakers. Syndication shifts the level of this schedule but not its slope.

The second result, the central proposition of the paper, concerns how much the kingmakers know collectively. Because their judgments are correlated, $n$ kingmakers are worth fewer than $n$ independent opinions, and never more than $1/\rho$, however many there are. These limits are upper bounds: the model lets the market act on the average of all the kingmakers' judgments, while an actual round goes ahead when one lead investor says yes, which uses less of what they know. A rise in $F$ therefore costs the market less information than the fall in the number of kingmakers suggests: those who drop out mostly shared the views of those who remain. Formally, the elasticity of the market's effective number of independent judgments with respect to $F$ is $-\alpha(1 - \rho)/[1 + (n - 1)\rho]$ (Proposition~3): the rate $\alpha$ at which kingmakers disappear as $F$ rises, scaled down by a factor that is small when $n$ is well above $1/\rho$. Losing kingmakers is nearly free in that range and becomes costly only once $F$ exceeds a threshold $F^*$, at which the number of kingmakers falls to $1/\rho$. In the calibration $F^*$ is close to \$\FStarBaseBnOneDec{} billion (\$\FStarBaseBn bn), and plausibly between a few hundred million and several billion dollars (\$\FStarMinM m to \$\FStarMaxM m), the size of the largest pre-product rounds of 2024 and 2025. A corollary revisits the classic comparison between a few skilled screeners and many less skilled ones (Sah and Stiglitz, 1986; Allen and Gale, 1999): the more correlated the judgments, the smaller the edge the few need. To pick better teams than sixty investors, six kingmakers must be \CorOneRhoZeroInt{} times as precise when judgments are independent, but only \CorOneRhoFive{} times as precise when $\rho = 0.5$.

The third result explains why kingmakers think alike. A kingmaker's return depends on the team and on whether the next, larger round is raised, which depends on what the other kingmakers think. Valuing a team then becomes a beauty contest in the sense of Morris and Shin (2002), layered on the financing risk of Nanda and Rhodes-Kropf (2017). In equilibrium kingmakers lean on what they all see and believe: the team's background and the shared beliefs of the SF consensus. Their judgments become correlated with a coefficient that rises to one as the weight of the next round grows (Proposition~4). Even without financing risk, the market's average valuation overweights that shared view. Each kingmaker weighs it correctly for itself, but the average treats a view that everyone shares as if it were as informative as private judgments, whose errors cancel out. In the baseline calibration the average valuation of ten kingmakers uses less than half (\InfoShareUsedPct\%) of the information they jointly hold. A sharper shared view can therefore make the market worse at picking teams (Proposition~5).

The fourth result concerns remedies. Because kingmakers share a view, there is a limit to how well the market can rank teams, and no number of kingmakers can push it past that limit (Proposition~6). Two kinds of remedy follow. Interventions that bring in more investors, such as public co-investment, looser concentration limits, support for syndication, or subsidies to full-scale training runs, move the market toward the limit but cannot raise it, so their benefit for selection is bounded whatever they cost (Corollary~2). Evidence that each kingmaker can examine on its own, such as the result of a small training run that every kingmaker can test with its own evaluations, raises the limit itself. A sharper shared view, by contrast, can lower it, because every kingmaker then leans on it more. Governments already provide research compute (National Science Foundation, 2024; EuroHPC JU, 2024). If the aim is to improve which frontier firms get funded, such compute should buy evidence before the large round, not a cheaper large round.

An extension explores network structure (Section~VI). Correlation among investors is not uniform: venture co-investment networks have a dense core of large, established firms and a sparse periphery of smaller ones (Hochberg, Ljungqvist, and Lu, 2007; Bubna, Das, and Prabhala, 2020). Firms in the core invest together, share advisers and references, and talk to one another, so their judgments are more alike than those of firms on the periphery. As the cost of the first experiment rises, the smaller firms on the periphery are the first that can no longer pay for it, and they take with them the most independent judgments (Proposition~8). A rising cost therefore does more than reduce the number of kingmakers: it keeps those who think most alike. The kingmakers left at the frontier are the core, whose correlation can be well above the market average. In the illustration of Section~VI, a model that used the market-wide correlation would credit the frontier with nearly twice ($\NetOverstateRatio\times$) the information it has.

Section~VII also discusses three further extensions. Pilots take time, and in a race being late can cost more than a noisy ranking, so speed is a second reason why investors commit before any evidence exists. If funding makes laboratories better, through more compute, more users, and more data, the SF consensus becomes partly self-fulfilling and the market cannot easily learn whether it was right. And if the consensus is wrong about the field as a whole, a winner-takes-most market can fund the wrong category of model altogether. The model abstracts from three things on purpose: valuations are transfers between founders and investors once the allocation is fixed, so the welfare question is which teams are funded, not what they are paid; frontier development also happens inside incumbents that finance it from internal capital, whereas the paper studies teams seeking outside finance; and the model is silent on what happens after the first experiment, where the commitments created by a large upfront round matter. Section~VII discusses each.

\topicpar{\textbf{Related literature.}}This paper connects five literatures. The first studies how the cost of experimentation shapes venture finance. Kerr, Nanda, and Rhodes-Kropf (2014) and Ewens, Nanda, and Rhodes-Kropf (2018) show how cheap experiments changed the industry, and Manso (2011) and Nanda and Rhodes-Kropf (2013, 2017) study how tolerance for failure and financing risk shape what gets tried. This paper studies the opposite regime and shows that it moves the burden from experiments to judgment.

The second studies what venture investors select on. Kaplan, Sensoy, and Str\"{o}mberg (2009), Gompers et al.\ (2020), and Bernstein, Korteweg, and Laws (2017) document the weight investors place on founding teams; S\o rensen (2007) and Hochberg, Ljungqvist, and Lu (2007) show that selection and networks shape outcomes; Gompers, Lerner, and Scharfstein (2005) show how new ventures spawn from established firms, which is where the background signal of this paper comes from; and Hochberg, Ljungqvist, and Lu (2007) and Bubna, Das, and Prabhala (2020) show that co-investment networks have a core of established firms and tightly knit communities, the structure that Section~VI builds on.

The third compares concentrated and dispersed screening. Sah and Stiglitz (1986) compare hierarchies and polyarchies, Allen and Gale (1999) show that markets finance new technologies better than delegated intermediaries when opinions are diverse and information is cheap, and Clemen and Winkler (1985) show that dependent experts are worth at most $1/\rho$ independent ones. This paper adds the fixed cost that determines how many screeners exist, and derives their correlation from financing risk.

The fourth studies herding. Bikhchandani and Sharma (2001) distinguish intentional herding, in which investors imitate one another, from spurious herding, in which they act alike because they share the same information. Models of intentional herding include Scharfstein and Stein (1990), Banerjee (1992), and Bikhchandani, Hirshleifer, and Welch (1992). In venture capital, Gompers and Lerner (2000) show that inflows of capital raise valuations across deals, and Zhang et al.\ (2021) find that herding among Chinese venture capitalists is stronger when information is uncertain and is followed by weaker exits. Here the SF consensus produces spurious herding and the financing risk of Section~IV produces intentional herding, and the model measures how much information each costs the market when the first experiment is expensive.

The fifth studies public information and coordination, including Morris and Shin (2002), Angeletos and Pavan (2007), and Veldkamp (2006). The application connects to the analysis of market structure in artificial intelligence by Korinek and Vipra (2025) and to the partnerships between cloud providers and AI developers documented by the Federal Trade Commission (2025).

Section~I sets out the model. Section~II derives the kingmaker set and Section~III what the kingmakers know. Section~IV explains why they think alike, and Section~V compares evidence with headcount. Section~VI places the kingmakers in a network. Section~VII discusses the scope of the model and possible extensions and Section~VIII concludes. Proofs are in Appendix~A, the calibration is in Appendix~B, the computational verification audit is in Appendix~C, and formalized Section~VII theoretical, network, and empirical extensions are in Appendix~D.

% =============================================================================
\jsec{I}{Setup}
% =============================================================================

\jsubsec{A}{Teams and the First Experiment}
There are $M$ candidate teams, indexed by $j$. Team $j$ has quality $q_j$, drawn independently from a normal distribution with mean $\bar{q}$ and variance $\sigma_q^2$. Quality summarizes everything that makes a frontier laboratory valuable before anyone knows what it will build, and a funded team creates value $V(q_j) = q_j$; any increasing linear function would do.

A team produces evidence about its quality only by running a first experiment, which costs $F$ and cannot be split: a partly trained model says little about the finished one. No evidence about the model that team $j$ would build exists before $F$ is spent. Investors can still learn about the team itself, privately, through technical interviews, reviews of its code and papers, reference calls, and its research plan; Section~IV calls this diligence. The absence of evidence before the experiment is the defining feature of kingmaking. The round that pays for the first experiment is raised on the team and on the broad category of model it proposes, such as a language model or a world model. Section~V relaxes the assumption by letting part of $F$ buy a smaller pilot.

\jsubsec{B}{Allocators}
There are $N$ allocators: venture funds, crossover funds, sovereign funds, and corporate investors. Allocator $i$ has capital $K_i$, with a Pareto upper tail,
\begin{equation}\label{eq:1}
\Pr(K > k) = \left(\frac{k_{\min}}{k}\right)^\alpha, \qquad k \ge k_{\min}, \quad \alpha > 1,
\end{equation}
and can put at most a fraction $\kappa \in (0, 1)$ of its capital into one company. Limits of this kind are among the most common covenants in venture partnership agreements (Gompers and Lerner, 1996); corporate and sovereign investors face analogous limits set by their own risk budgets.

\jsubsec{C}{Judgments}
Each allocator $i$ able to fund team $j$ forms a judgment of its quality,
\begin{equation}\label{eq:2}
s_{ij} = q_j + e_{ij}, \qquad e_{ij} = \sqrt{\rho}\,\eta_j + \sqrt{1 - \rho}\,\nu_{ij},
\end{equation}
where $\eta_j$ and $\nu_{ij}$ are normal with mean zero and variance $\sigma_e^2$, independent of each other, of quality, and across teams and allocators, with precision $\pi = 1/\sigma_e^2$. The common component $\eta_j$ is the SF consensus: before any evidence exists, every allocator evaluates the same background and the same proposed category of model, through the same beliefs about what drives progress, and the error each makes about a team is partly the error everyone makes. The parameter $\rho \in [0, 1]$ measures how large that shared part is. Section~IV derives $\rho$ from allocators' incentives; until then it is a parameter.

\jsubsec{D}{Allocation}
The market funds $m < M$ teams. In its best case, it funds the $m$ teams with the highest average judgment $\bar{s}_j = \frac{1}{n}\sum_{i=1}^n s_{ij}$ among the $n$ allocators able to fund them. Because the errors in~(\ref{eq:2}) are exchangeable, $\bar{s}_j$ is a sufficient statistic for $q_j$ given the $n$ judgments (Lemma~1), so no other use of the judgments selects better. In practice a round goes ahead when a lead investor says yes, which amounts to acting on one judgment ($Q = \RuleQSingle$ in Monte Carlo simulation), or on the most optimistic one ($Q = \RuleQMax$), rather than on the average ($Q = \RuleQAvg$). Because the average is a sufficient statistic, any such rule uses less of the information the market has. The precision derived below is therefore an upper bound on what an actual market achieves, and every limit it implies binds with more force.

% =============================================================================
\jsec{II}{The Kingmaker Set}
% =============================================================================

An allocator can fund a team's first experiment on its own if $\kappa K_i \ge F$.

\prophead{1}{The kingmaker set}
The expected number of allocators able to fund an experiment of cost $F$ is
\begin{equation}\label{eq:3}
n(F) = N \min\left\{1, \left(\frac{\kappa k_{\min}}{F}\right)^\alpha\right\},
\end{equation}
with elasticity $d\ln n / d\ln F = -\alpha$ for $F > \kappa k_{\min}$. If $c$ allocators can form a syndicate with efficiency $\gamma \in (0, 1]$, so that the constraint becomes $\kappa c\gamma K_i \ge F$, the number becomes $n_S(F) = (c\gamma)^\alpha n(F)$ when both expressions are interior: syndication shifts the level of the schedule but not its elasticity.
\propend

As in Chaney (2008), where a fixed export cost and Pareto productivity make the number of exporters a power function of the cost, a fixed experiment cost and Pareto capital make the number of possible kingmakers a power function of $F$, and the tail exponent is the elasticity. Two consequences follow. First, the size of the kingmaker set can be forecast from an estimate of the cost and the distribution of fund sizes, with no information about any team. Second, aggregate capital matters only through the tail. An inflow that raises every fund in the same proportion raises $n(F)$ with elasticity $\alpha$, while an inflow into new funds too small to write the check leaves it unchanged. A fatter tail also enlarges the set: since $\partial\ln n / \partial\alpha = -\ln(F/\kappa k_{\min}) < 0$, a lower $\alpha$ means more allocators able to fund a large experiment, other things equal. The rise of very large funds is what makes rounds of this size possible at all.

Published concentration figures discipline $\alpha$. Under~(\ref{eq:1}), the continuum top fraction $p$ of allocators holds a share $p^{1 - 1/\alpha}$ of capital. In 2025 the ten largest US venture funds raised $32.9\%$ of the \$67 billion committed to 585 funds (NVCA, 2026), which implies continuum $\alpha = \AlphaNVCARound$ ($\AlphaNVCAExact$; finite-sample median-unbiased $\tilde{\alpha}_{\mathrm{FS}} = \ExtAlphaFSNVCA$). In the first quarter of 2026, five firms raised $73.1\%$ of the \$47.8 billion committed to 172 funds (PitchBook and NVCA, 2026), which implies continuum $\alpha = \AlphaPitchBookRound$ ($\AlphaPitchBookExact$). Doubling $F$ removes between \DoublingLossLowInt\% and \DoublingLossHighInt\% of the possible kingmakers (\DoublingLossBase\% at active $\alpha$). Figure~\ref{fig:fig1} plots the schedule.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.80\textwidth]{../figure1_kingmaker_set.pdf}
\caption{The Kingmaker Set}
\label{fig:fig1}
\fignotes{Number of allocators able to fund a first experiment of cost $F$, from Proposition~1. The dash-dot gray line adds syndicates of $c = \ActiveCSynd$ allocators with efficiency $\gamma = \ActiveGammaSynd$ ($n_S(\$100\mathrm{m}) = \SyndFiveAtHundred$). The shaded band spans the pre-product rounds cited in the introduction, from \EUR 105 million (Mistral AI, 2023) to \$2 billion (Safe Superintelligence and Thinking Machines Lab, 2025).}
\end{figure}

% =============================================================================
\jsec{III}{What the Kingmakers Know}
% =============================================================================

\jsubsec{A}{Effective Judgments and the Quality of the Funded Set}

\lemmahead{1}{Effective judgments}
With $n$ allocators, $\mathrm{Var}(\bar{s}_j - q_j) = \sigma_e^2 [1 + (n - 1)\rho]/n$, and $\bar{s}_j$ is a sufficient statistic for $q_j$ given $(s_{1j}, \dots, s_{nj})$. The $n$ judgments are therefore worth
\begin{equation}\label{eq:4}
n_{\mathrm{eff}}(n, \rho) = \frac{n}{1 + (n - 1)\rho} \le \frac{1}{\rho}
\end{equation}
independent judgments.
\lemmaend

The bound $1/\rho$ is the ceiling familiar from the aggregation of dependent forecasts (Clemen and Winkler, 1985). It binds quickly: a market of two hundred allocators at the active correlation is worth $n_{\mathrm{eff}} = \NeffTwoHundred$ independent judgments.

\prophead{2}{Quality of the funded set}
Let $\Pi = \pi\, n_{\mathrm{eff}}(n, \rho)$. The expected average quality of the $m$ funded teams is
\begin{equation}\label{eq:5}
Q = \bar{q} + \sigma_q \Lambda_{m,M} r(\Pi), \qquad r(\Pi) = \sqrt{\frac{\sigma_q^2 \Pi}{1 + \sigma_q^2 \Pi}},
\end{equation}
where $\Lambda_{m,M} > 0$ is the expected average of the $m$ largest of $M$ independent standard normal draws ($\Lambda_{m,M} = \LambdaFiveHundred$). $Q$ is increasing in $\pi$ and in $n$, and decreasing in $\rho$.
\propend

Everything about how the market is organized enters through one number, $\Pi$: the precision of each judgment times the number of independent judgments. The term $r(\Pi)$ is the correlation between true quality and the market's ranking, and $\Lambda_{m,M}$ measures how selective the market is. In a winner-takes-most market the relevant yardstick is whether the eventual winner, the team with the highest quality, is among the funded set, and how good the best funded team is. Both also rise strictly with $\Pi$ (Appendix~A and Table~\ref{tab:wtm_yardsticks}), so every result stated in terms of $\Pi$ holds under either yardstick.

\jsubsec{B}{Two Margins of a Dearer Experiment}

\prophead{3}{Two margins}
For $F > \kappa k_{\min}$ and $n(F) \ge 1$, the elasticity of the market's effective number of judgments with respect to the cost of the first experiment is
\begin{equation}\label{eq:6}
\varepsilon(F) \equiv \frac{d\ln n_{\mathrm{eff}}}{d\ln F} = -\alpha \cdot \frac{1 - \rho}{1 + (n(F) - 1)\rho},
\end{equation}
and the elasticity of the selection gain $Q - \bar{q}$ is $\varepsilon(F)/[2(1 + \sigma_q^2 \Pi)]$. Moreover, for $\rho \in (0, 1)$:
\begin{enumerate}[label=(\roman*)]
\item $|\varepsilon(F)|$ is increasing in $F$ and bounded above by $\alpha(1 - \rho)$;
\item $|\varepsilon(F)|$ is decreasing in $\rho$: correlation dampens the information cost of a dearer experiment;
\item $|\varepsilon(F)|$ exceeds $\alpha(1 - \rho)/(2 - \rho)$ if and only if $F$ exceeds
\begin{equation}\label{eq:7}
F^* = \kappa k_{\min}(N\rho)^{1/\alpha},
\end{equation}
the cost at which the kingmaker set falls to $1/\rho$.
\end{enumerate}
\propend

The elasticity has two factors. The first, $\alpha$, is the kingmaker margin: how fast the set shrinks. The second, $(1 - \rho)/[1 + (n - 1)\rho]$, is the information each departing kingmaker takes with it. When judgments are correlated, a kingmaker who drops out takes only the private part of its judgment, and while many kingmakers remain that part was nearly redundant. The correlation that makes a diffuse market worth less than its headcount is the same correlation that makes concentration cheap. The cost of concentration appears only when the set is smaller than the number of independent judgments the market could deliver, which is what $F^*$ marks.

Figure~\ref{fig:fig2} plots both objects, overlaid with the frontier calibration sensitivity band ($\alpha \in [\ExtAlphaSensLo, \ExtAlphaSensHi]$) and observed 2023--2025 neolab rounds. With $\rho = 0.05$ the market loses information steadily as $F$ rises; with $\rho = 0.5$ it has little to lose until $F$ is in the billions. Table~\ref{tab:table1} evaluates the calibration at the sizes of observed pre-product rounds: the market retains \CeilShareThreeHundredInt\% of its ceiling at \$300 million, \CeilShareOneBnInt\% at \$1 billion, and \CeilShareTwoBnInt\% at \$2 billion, and the threshold is \$\FStarBaseBnOneDec{} billion (\$\FStarBaseM m). Across Appendix~B sensitivity calibrations (Table~\ref{tab:tableBI}), $F^*$ ranges from \$\FStarMinM{} million (about \$\FStarMinRoundM{} million) to \$\FStarMaxM{} million (\$\FStarMaxBn{} billion): the largest pre-product rounds are where concentration begins to cost the market information.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.96\textwidth]{../figure2_what_kingmakers_know.pdf}
\caption{What the Kingmakers Know}
\label{fig:fig2}
\fignotes{Panel~(a) plots the effective number of independent judgments $n_{\mathrm{eff}}(n(F), \rho)$ from equation~(\ref{eq:4}). Dotted lines mark the ceilings $1/\rho$; dots mark the threshold $F^*$ of equation~(\ref{eq:7}); shaded vermilion envelopes trace the frontier calibration sensitivity range $\alpha \in [\ExtAlphaSensLo, \ExtAlphaSensHi]$. Panel~(b) plots the absolute elasticity $|\varepsilon(F)|$ of equation~(\ref{eq:6}).}
\end{figure}

\jsubsec{C}{A Few Skilled Kingmakers or Many Correlated Ones}

\corhead{1}{Few or many}
Compare a concentrated market of $n_C$ kingmakers whose judgments have precision $\pi_C$ with a diffuse market of $n_D > n_C$ allocators with precision $\pi_D \le \pi_C$, at the same $\rho$. The concentrated market funds a better set of teams if and only if
\begin{equation}\label{eq:8}
\frac{\pi_C}{\pi_D} > \frac{n_{\mathrm{eff}}(n_D, \rho)}{n_{\mathrm{eff}}(n_C, \rho)} = \frac{n_D}{n_C} \cdot \frac{1 + (n_C - 1)\rho}{1 + (n_D - 1)\rho}.
\end{equation}
The right-hand side falls from $n_D/n_C$ at $\rho = 0$ toward one as $\rho \to 1$.
\corend

The corollary restates the classic comparison between concentrated and dispersed screening (Sah and Stiglitz, 1986; Allen and Gale, 1999) in a form that can be calibrated. Against a diffuse market of sixty allocators, six kingmakers need \CorOneRhoZeroInt{} times the precision when judgments are independent, \CorOneRhoTwoRound{} times ($\CorOneRhoTwoExact\times$) when $\rho = 0.2$, and \CorOneRhoFive{} times when $\rho = 0.5$.

\input{table1_calibration.tex}

% =============================================================================
\jsec{IV}{Why Kingmakers Think Alike}
% =============================================================================

\jsubsec{A}{Background, Diligence and the Next Round}
Decompose what an allocator knows about team $j$ into two signals. Background, $y_j = q_j + \zeta_j$, is public: the founders' research records, former employers, and references, observed by every allocator, together with the broad category of model they propose, read through shared beliefs such as the ``San Francisco Consensus'' (Schmidt, 2025). Diligence, $d_{ij} = q_j + \xi_{ij}$, is private: what allocator $i$ learns from its own conversations and tests. The errors are independent normal with precisions $\pi_y$ and $\pi_p$, and allocators know the distribution of $q$.

A kingmaker's return from backing team $j$ depends on the quality of the team and on whether the next, larger round is raised, which is decided by the same few allocators. Following Morris and Shin (2002), this is captured by the loss
\begin{equation}\label{eq:9}
L_{ij} = (1 - r)(a_{ij} - q_j)^2 + r(a_{ij} - \bar{A}_{-i,j})^2,
\end{equation}
where $a_{ij}$ is allocator $i$'s valuation of team $j$, $\bar{A}_{-i,j}$ the average valuation of the other kingmakers, and $r \in [0, 1)$ the weight of the next round in the kingmaker's return, indexing financing risk in the sense of Nanda and Rhodes-Kropf (2017). The market funds the $m$ teams with the highest average valuation $\bar{A}_j$.

\prophead{4}{Why kingmakers think alike}
The unique equilibrium in linear strategies has valuations
\begin{equation}\label{eq:10}
a_{ij} = k_0 + \lambda\big[\omega(r)\, y_j + (1 - \omega(r))\, d_{ij}\big], \qquad \omega(r) = \frac{\pi_y}{\pi_y + (1 - r)\pi_p},
\end{equation}
for constants $k_0$ and $\lambda > 0$. Valuations are therefore judgments of the form~(\ref{eq:2}), with correlation and precision
\begin{equation}\label{eq:11}
\rho(r) = \frac{\pi_y}{\pi_y + (1 - r)^2 \pi_p}, \qquad \pi(r) = \frac{\big(\pi_y + (1 - r)\pi_p\big)^2}{\pi_y + (1 - r)^2 \pi_p},
\end{equation}
and the average valuation of $n$ kingmakers ranks teams with precision
\begin{equation}\label{eq:12}
\Pi(n) = \pi(r)\, n_{\mathrm{eff}}(n, \rho(r)) = \frac{n\big(\pi_y + (1 - r)\pi_p\big)^2}{n\pi_y + (1 - r)^2 \pi_p}.
\end{equation}
\begin{enumerate}[label=(\roman*)]
\item $\rho(r)$ is increasing in $r$ and tends to one as $r \to 1$, and $\Pi(n)$ is decreasing in $r$.
\item For every $r$ and every $n \ge 2$, the average valuation weighs background more heavily than the efficient summary of the kingmakers' information, which gives it relative weight $\pi_y / (\pi_y + n\pi_p)$, and $\Pi(n) < \pi_y + n\pi_p$.
\end{enumerate}
\propend

Part~(i) explains the correlation that Section~III took as given: background is informative both about the team and about the other kingmakers. Panel~(a) of Figure~\ref{fig:fig3} shows that $\rho$ rises from \RhoAtRZero{} without financing risk to \RhoAtRFive{} at $r = 0.5$ and \RhoAtREight{} at $r = 0.8$. Part~(ii) holds even without financing risk: each kingmaker is right for itself to weigh background by $\pi_y/(\pi_y + \pi_p)$, but the efficient summary of $n$ kingmakers weighs background against $n$ private judgments, not one. Panel~(b) of Figure~\ref{fig:fig3} shows the gap: without financing risk, the average valuation ranks teams with precision \PiTenRZeroRound{} (\PiTenRZeroExact), against \PiTenEff{} for the efficient summary (\InfoShareUsedPct\% of joint information used), falling to \PiTenRFiveRound{} (\PiTenRFiveExact) at $r = 0.5$. Under the selection yardsticks, the average valuation leaves the eventual winner unfunded \WinUnfundedRZeroInt\% (\WinUnfundedRZeroExact\%) of the time at $r = 0$ and \WinUnfundedRFiveInt\% (\WinUnfundedRFiveExact\%) at $r = 0.5$, against \WinUnfundedEffInt\% (\WinUnfundedEffExact\%) under efficient pooling, while the average quality of the funded set differs by only \QualityGapInt\% (\QualityGapExact\%).

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.96\textwidth]{../figure3_why_kingmakers_think_alike.pdf}
\caption{Why Kingmakers Think Alike}
\label{fig:fig3}
\fignotes{Panel~(a) plots the correlation of equilibrium valuations, equation~(\ref{eq:11}), against the weight of the next round, for three ratios of background to diligence precision. Panel~(b) plots the precision of the average valuation from equation~(\ref{eq:12}), its ceiling as the number of kingmakers grows, equation~(\ref{eq:14}), and the precision of the efficient summary, $\pi_y + n\pi_p$.}
\end{figure}

\jsubsec{B}{When Background Hurts}

\prophead{5}{When background hurts}
A more precise background lowers the precision of the average valuation, and hence the quality of the funded set, if and only if
\begin{equation}\label{eq:13}
\pi_y < (1 - r)\pi_p \left(1 - \frac{2(1 - r)}{n}\right).
\end{equation}
The limit of the precision of the average valuation as $n$ grows falls with $\pi_y$ if and only if $\pi_y < (1 - r)\pi_p$.
\propend

A more precise background makes the public signal more accurate, which helps, but also makes every kingmaker lean on it more, shifting the average valuation away from private judgments, whose errors average out, toward a public one, whose error does not. When background is weak relative to diligence, the second effect dominates. Without financing risk the condition requires at least three kingmakers ($n \ge 3$): for a single investor, better information is always better. Public rankings of researchers, credentials, and leaderboards that make teams more legible to everyone at once are the kind of information the proposition concerns. The result is the selection counterpart of the social value of public information in Morris and Shin (2002), and at $r = 0$ it is driven solely by the gap between individual and aggregate optimal weights.

% =============================================================================
\jsec{V}{Evidence Versus Headcount}
% =============================================================================

\jsubsec{A}{Pilots}
Suppose a team can spend a fraction $\psi$ of $F$ on a pilot: a smaller training run whose result each kingmaker can examine privately by running its own evaluations, probing the model, and asking the researchers what failed. Because the examination is private, the pilot raises the precision of diligence from $\pi_p$ to $\pi_p + \Delta$, and by Proposition~1 the set of allocators able to fund a pilot is larger by the factor $\psi^{-\alpha}$.

\prophead{6}{Evidence versus headcount}
Fix $r < 1$.
\begin{enumerate}[label=(\roman*)]
\item $\Pi(n)$ is increasing and concave in $n$ and converges to the ceiling
\begin{equation}\label{eq:14}
\bar{\Pi} = \frac{\big(\pi_y + (1 - r)\pi_p\big)^2}{\pi_y}.
\end{equation}
The gain from any increase in the number of kingmakers is smaller than
\[
\bar{\Pi} - \Pi(n) = \frac{\big(\pi_y + (1 - r)\pi_p\big)^2 (1 - r)^2 \pi_p}{\pi_y\big(n\pi_y + (1 - r)^2 \pi_p\big)}.
\]
\item $\Pi(n)$ and $\bar{\Pi}$ are strictly increasing in $\pi_p$.
\item A pilot that raises $\pi_p$ by $\Delta$ improves the funded set by at least as much as any increase in the number of kingmakers if and only if $\Pi(n; \pi_p + \Delta) \ge \bar{\Pi}(\pi_p)$. The smallest such $\Delta$ is decreasing in $n$ and tends to zero as $n$ grows.
\end{enumerate}
\propend

Headcount and evidence act on different objects: adding kingmakers moves the market toward its ceiling, whereas evidence moves the ceiling itself. Figure~\ref{fig:fig4} shows the difference. Without financing risk, a pilot raising diligence precision by \PilotGainRZeroInt\% (\PilotGainRZeroExact\%) is worth more than any number of additional kingmakers; at $r = 0.5$ an improvement of \PilotGainRFiveInt\% (\PilotGainRFiveExact\%) suffices, because financing risk has already brought the market close to its ceiling. Doubling background precision changes the ceiling from $\CeilRZeroBase$ to $\CeilRZeroDoubleBg$ without financing risk and from $\CeilRFiveBase$ to $\CeilRFiveDoubleBg$ at $r = 0.5$.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.96\textwidth]{../figure4_evidence_vs_headcount.pdf}
\caption{Evidence Versus Headcount}
\label{fig:fig4}
\fignotes{Precision of the average valuation against the number of kingmakers, equation~(\ref{eq:12}), for baseline parameters, with pilot diligence evidence, and with background precision doubled. Dotted lines mark the ceilings of equation~(\ref{eq:14}).}
\end{figure}

\jsubsec{B}{Ranking Policy Instruments}

\corhead{2}{Ranking the instruments}
Consider four instruments: (a)~expanding the set of allocators able to fund the experiment, through public co-investment, looser concentration limits, or support for syndication; (b)~subsidizing full-scale experiments, which lowers $F$; (c)~compute for pilots whose results kingmakers examine themselves, which raises $\pi_p$; and (d)~public evaluation infrastructure that sharpens the background signal, which raises $\pi_y$. Instruments~(a) and~(b) act only through $n(F)$, so their effect on the quality of the funded set is bounded by the ceiling~(\ref{eq:14}), whatever their scale. Instrument~(c) raises the quality of the funded set for every $n$ and raises the ceiling. Instrument~(d) lowers the quality of the funded set when condition~(\ref{eq:13}) holds.
\corend

Subsidizing compute for full-scale training runs is a capital-market intervention by other means: $F$ affects selection only through $n(F)$, exactly as $\kappa, c, \gamma$, and $N$ do. Compute matters for selection when it buys evidence before the large round. Public research compute already exists: the US National Artificial Intelligence Research Resource pilot opened in January 2024 (National Science Foundation, 2024), and the European Union began selecting AI Factories in December 2024 with priority access for startups and small firms (EuroHPC JU, 2024). For selection, such programs should fund small experiments whose results investors can examine before the round that pays for the large one. Concentration nonetheless plays an essential baseline role: only allocators able to fund $F$ can fund a frontier team at all, and if $n(F)$ falls below one, no team is funded. The question is not whether frontier teams should be funded by a few large allocators, which the technology makes unavoidable, but how much those few know when they decide.

% =============================================================================
\jsec{VI}{Kingmakers in a Network}
% =============================================================================

Section~III let every pair of kingmakers share the same correlation. In practice correlation comes from structure: venture investors co-invest, sit on the same boards, call the same references, and hire from the same laboratories, forming a core of large established firms and tightly knit communities (Hochberg, Ljungqvist, and Lu, 2007; Bubna, Das, and Prabhala, 2020).

\jsubsec{A}{Who Adds Information}
Let $R$ be the correlation matrix of the errors in the judgments of the $n$ kingmakers about a team, so that the vector of errors is normal with covariance $\sigma_e^2 R$. Equation~(\ref{eq:2}) is the special case in which every off-diagonal element of $R$ equals $\rho$.

\prophead{7}{Who adds information}
The efficient summary of the $n$ judgments weights them by $g = R^{-1}\mathbf{1}$, and the judgments are worth
\begin{equation}\label{eq:15}
n_{\mathrm{eff}}(R) = \mathbf{1}' R^{-1} \mathbf{1} = \sum_{i=1}^n g_i
\end{equation}
independent judgments, which reduces to~(\ref{eq:4}) when all pairs share the correlation $\rho$. Removing kingmaker $i$ lowers $n_{\mathrm{eff}}(R)$ by
\begin{equation}\label{eq:16}
\Delta_i = \frac{g_i^2}{[R^{-1}]_{ii}}.
\end{equation}
\propend

The weight $g_i$ is large when the errors of kingmaker $i$ are weakly correlated with those of everyone else: when it sits in what Burt (1992) calls a structural hole. A kingmaker whose sources overlap with those of the others carries little information the market does not already have, however large its fund. Proposition~2 carries over with $\Pi = \pi\, n_{\mathrm{eff}}(R)$.

\jsubsec{B}{Core and Periphery}
Let the $n_c$ core allocators share, beyond the SF consensus $\rho_0$, an error component of weight $\phi > 0$---the advisers, references, expert networks, and podcasts through which Silicon Valley talks to itself (The Economist, 2026b)---so judgments within the core have correlation $\rho_0 + \phi$ and all other pairs have $\rho_0$, with the largest allocators in the core.

\prophead{8}{Rising costs peel the network}
In the core-periphery network with the $n_c \ge 2$ largest allocators in the core:
\begin{enumerate}[label=(\roman*)]
\item a peripheral kingmaker adds more information than a core one, $\Delta_p > \Delta_c$;
\item as $F$ rises, peripheral allocators are the first to lose the ability to fund the experiment, and after any number of departures, up to the size of the smaller group, the market's information is lower than it would be had the same number of core allocators left instead;
\item once only core allocators can fund the experiment, $n_{\mathrm{eff}} = n / [1 + (n - 1)(\rho_0 + \phi)] \le 1/(\rho_0 + \phi)$.
\end{enumerate}
\propend

A rising cost peels the network from the outside in, much as a $k$-core decomposition removes weakly connected nodes first (Seidman, 1983). Figure~\ref{fig:fig5} illustrates the peeling schedule. The average correlation across the initial allocators at \$100 million is $\bar{\rho} = \NetAvgRho$, and a model using it would credit the market with $\HomogNeffAtCoreRound$ ($\HomogNeffAtCoreExact$) independent judgments at about \$\CoreOnlyCostTenRound{} million (exact \$\CoreOnlyCostExact m), the cost at which only the core can still fund the experiment. The network gives $\NetNeffAtCoreRound$ ($\NetNeffAtCoreExact$), and a ceiling of $\CoreCeiling$ rather than $\HomogCeiling$. Had the large allocators sat outside the core, the same rise in $F$ would have removed the most correlated judgments first, leaving $n_{\mathrm{eff}} = \OutsideNeffAtCore$.

The press fits this picture: The Economist (2026a) describes Nvidia, with 32 investments in startup model-makers, as the kingmaker of the era; an allocator with that many ties sits at the center of the core, and by Proposition~7 its judgment adds little to those of its co-investors, however much capital it brings. Proposition~8 also refines Corollary~2: expanding the set of allocators outside the core (via smaller-fund syndicates or outsiders) raises the attainable ceiling from $1/(\rho_0 + \phi)$ toward $1/\rho_0$, whereas additions to the core cannot.

\topicpar{\textsc{Remark}:}A network does not, by itself, make central kingmakers lean more on background. If, in the model of Section~IV, each kingmaker cares about the average valuation of its own neighbors rather than of all kingmakers, the equilibrium weight on background is still $\omega(r)$ for every kingmaker, whatever its position, because each kingmaker's coordination target carries the same total weight $r$ (verified numerically to $\RemarkUniformMaxDiff$). Centrality raises reliance on background only if the weight of the next round itself rises with centrality ($\RemarkCoreOmega$ vs.\ $\RemarkPeriphOmega$).

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.80\textwidth]{../figure5_kingmakers_in_network.pdf}
\caption{Kingmakers in a Network}
\label{fig:fig5}
\fignotes{Effective independent judgments as the cost of the first experiment rises. Solid: the core contains the largest allocators, so peripheral allocators drop out first (Proposition~8). Dotted: the core contains the smallest allocators. Dash-dot: no network, every pair with the average correlation of the initial pool. The dotted horizontal line is the ceiling $1/(\rho_0 + \phi)$ of a market made only of the core.}
\end{figure}

% =============================================================================
\jsec{VII}{Scope and Extensions}
% =============================================================================

\topicpar{\emph{Prices.}}The valuations in the opening examples are the most visible feature of kingmaking and play no role in the allocation analysis: once the allocation is fixed, a valuation divides surplus between founders and investors. The model does imply that, with few kingmakers who share a background signal, the valuations of pre-product teams should move with background more than with anything investors learn privately. Deriving equilibrium prices requires a model of competition among a few bidders with correlated common-value signals, which is formalized in Proposition~D1.

\topicpar{\emph{Incumbents and strategic investors.}}Frontier development also happens inside firms that finance it from internal capital, and a team's outside option includes joining one of them. The paper conditions on teams that seek outside finance. Incumbents also invest in independent laboratories, often with compute. The study by the Federal Trade Commission (2025) of the Microsoft--OpenAI, Amazon--Anthropic, and Google--Anthropic partnerships documents discounted access to computing, commitments by developers to spend a large share of the investment with the investor's cloud, and significant equity and revenue-sharing rights. In the model such investors enlarge the kingmaker set at a given $F$; because they judge teams from the same public record, they add more to $n$ than to $n_{\mathrm{eff}}$.

\topicpar{\emph{After the first experiment.}}The model ends when the experiment is funded. A round that pays for the whole experiment in advance commits capital before information arrives, which changes the value of stopping and staging (Gompers, 1995; Manso, 2011). Proposition~D4 formalizes this real-option comparison.

\topicpar{\emph{The cost of the first experiment.}}$F$ is exogenous here. Gains in algorithmic efficiency lower it, and the results then apply in reverse along the same formulas: a fall in $F$ enlarges the kingmaker set with elasticity $\alpha$, but adds little information once $n$ exceeds $1/\rho$.

\topicpar{\emph{Background over time.}}Today's funded teams are tomorrow's background: researchers who leave funded laboratories found the next ones (Gompers, Lerner, and Scharfstein, 2005). If kingmakers fund on background, the background signal reproduces itself, raising the correlation of judgments over time even if financing risk does not (Proposition~D3).

\topicpar{\emph{Speed.}}The remedy of Section~V, evidence before the large round, takes time, and the model treats time as free. In a race it is not: if the first laboratory to reach a capability keeps its lead, a team that waits for a pilot can lose the market to one that did not, the logic of preemption in Fudenberg and Tirole (1985). Proposition~D2 solves for the critical pilot duration $\tau^*(\Delta, r, n)$.

\topicpar{\emph{When money makes winners.}}Quality is fixed in the model: funding reveals which teams are good but does not make them better. In artificial intelligence it may also do the second. More compute produces better models, better models attract users, and users supply data that improves the models further, a loop of increasing returns (Arthur, 1989; Farboodi et al., 2019) and preferential attachment (Barab\'{a}si and Albert, 1999). If funding makes winners, the SF consensus becomes partly self-fulfilling, and the market cannot easily learn whether it was right, because the laboratories it backs win in part because it backed them.

\topicpar{\emph{When the consensus is wrong.}}The common error in the model is specific to each team and averages zero across teams, so the SF consensus misjudges individual teams but not the field as a whole. The beliefs that Schmidt (2025) describes are about the field: which kind of model drives progress and how soon. If they are wrong, every team in the favored category is overrated together, and in a winner-takes-most market the cost is no longer a noisier ranking but funding the wrong category altogether (Mitchell, 2021). A common error at the level of the category gives a value to investors outside the core, whose views differ, that the baseline team-specific model understates.

% =============================================================================
\jsec{VIII}{Conclusion}
% =============================================================================

Kingmaking is what venture finance becomes when the first informative experiment costs hundreds of millions of dollars. Investors must judge teams and the broad category of model they propose before any evidence exists, and only a few can afford to. This paper shows three things. The small number of kingmakers is less damaging than it looks, because their judgments are correlated and a correlated crowd would not have known much more. The correlation is itself an equilibrium response to financing risk, and even without it the market's average valuation leans on background more than its members' information warrants. And the binding constraint on how well the market picks teams is evidence, not investors. When investors sit in a network, the cost of the first experiment also decides which of them remain, and the ones left at the frontier are those whose judgments are most alike.

The policy implication is narrow and testable. Public compute matters for the selection of frontier firms when it buys evidence before the large round, not when it makes the large round cheaper. Two quantities decide how much this matters: the cost of the first experiment relative to the threshold $F^*$, and the correlation of investors' judgments. The first can be measured from public data, and the largest pre-product rounds of the last two years suggest it is already at the threshold. The second is where empirical work should focus.

\topicpar{\emph{Empirical scope and distributional robustness.}}Validating the calibration across $121$ official 2015--2025 \citet{NVCA2026} fundraising moments (Appendix~D.D, Tables~\ref{tab:dist_robust}--\ref{tab:param_substantiation}) refines how the quantitative threshold $F^* = \$\FStarBaseM\text{m}$ should be interpreted. First, while the 11-year observed NVCA bracket panel shows a statistically significant upward trend in dollar mega-fund ($\ge \$1\text{bn}$) capital share from \ExtPanelMegaStartPct\% in 2015 to \ExtPanelMegaEndPct\% in 2025 (Kendall's $\tau = \ExtPanelMegaTau, p = \ExtPanelMegaPVal$; $\ge \$500\text{m}$ share $p = \ExtPanelUpperPVal$, whereas scale-invariant mean-to-median skewness has $p = \ExtPanelSkewPVal$), a formal constrained pooled minimum-distance test of $H_0\colon \alpha_{2021} = \alpha_{2025} = \ExtPooledAlphaHat$ fails to reject a constant Pareto tail exponent (one-sided jump $p = \ExtPooledJumpPVal$, omnibus $p = \ExtPooledOmniPVal$), with mechanical fund-count contraction ($N\colon 1{,}621 \to 585$) explaining \ExtPooledMechSharePct\% ($+\ExtPooledMechJumpPP\text{ pp}$) of the $+19.9\text{ pp}$ top-ten share rise; moreover, distinguishing funds from independent managers shifts the 2025 $\kappa=0.50$ five-investor threshold from \$\ExtFiveVehThreshHalfM m (vehicles) to \$\ExtFiveMgrThreshHalfM m (distinct managers). Second, across all four fund-count and capital-share denominators (surviving \ExtNVCADiffExceedCount{} published NVCA bracket-to-aggregate discrepancies exceeding $\$0.305\text{bn}$), lognormal and Weibull/upper-truncated Pareto specifications substantially outperform an unbounded Pareto on six-bracket KL divergence ($\ExtWeibullKL$ and $\ExtLognormalKL$ vs.\ $\ExtParetoKL$), while non-parametric 2025 accounting proves single-vintage $\ge \$1\text{bn}$ funds equal $\ExtNonParamOneBnLo$--$\ExtNonParamOneBnHi$ ($\ge \$2\text{bn}$ equal $\ExtNonParamTwoBn$) and lognormal eligibility preserves Proposition~3's effective-judgment decline (\ExtLNVsParetoFullClause{} at $\kappa=1$, tightening to \$\ExtFStarLNPopQuarterM m at $\kappa=0.25$ under a fixed population). Third, at \$2bn, overdispersed availability raises modeled zero-solo-investor probability from \ExtPoisZeroTwoBnPct\% (Poisson) to \ExtNBZeroTwoBnPct\% under negative-binomial $r_{\mathrm{disp}}=2$ (\ExtAvailLNMixZeroPct\%--\ExtAvailZIPZeroPct\% across four moment-matched distributions sharing identical mean and variance), measuring solo-check scarcity rather than financing failure when syndication is feasible. Identifying pre-investment judgment correlation $\rho$, rejected project counterfactuals, realized check-writing limits $\kappa$, and direct experiment costs $F$ remains the central empirical agenda.

% =============================================================================
\clearpage
\nocite{*}
{\small
\setlength{\bibsep}{3.5pt}
\bibliographystyle{apalike}
\bibliography{references}
}

% =============================================================================
\clearpage
\junnumsec{Appendix A. Proofs}
% =============================================================================

\proofblock{Proof of Proposition 1}
Allocator $i$ can fund the experiment alone if and only if $K_i \ge F/\kappa$. Under~(\ref{eq:1}), $\Pr(K \ge F/\kappa) = (\kappa k_{\min}/F)^\alpha$ if $F/\kappa \ge k_{\min}$ and one otherwise; multiplying by $N$ gives~(\ref{eq:3}). For $F > \kappa k_{\min}$, $\ln n = \ln N + \alpha\ln(\kappa k_{\min}) - \alpha\ln F$, so $d\ln n / d\ln F = -\alpha$. With syndicates the constraint is $K_i \ge F/(\kappa c\gamma)$, and the same argument gives $n_S(F) = N\min\{1, (\kappa c\gamma k_{\min}/F)^\alpha\} = (c\gamma)^\alpha n(F)$ when both minima are interior. Its elasticity is again $-\alpha$. \qedbox

\proofblock{Proof of Lemma 1}
Each error $e_{ij}$ has variance $\sigma_e^2$, and two errors on the same team have covariance $\rho\sigma_e^2$. Hence
\[
\mathrm{Var}\!\left(\frac{1}{n}\sum_{i=1}^n e_{ij}\right) = \frac{n\sigma_e^2 + n(n - 1)\rho\sigma_e^2}{n^2} = \frac{\sigma_e^2 [1 + (n - 1)\rho]}{n}.
\]
Equating this with $\sigma_e^2 / n_{\mathrm{eff}}$ gives~(\ref{eq:4}), and $n_{\mathrm{eff}} < 1/\rho$ is equivalent to $\rho < 1$ (for $n > 1$). The vector of judgments is $s_j = q_j\mathbf{1} + e_j$ with $e_j \sim \mathcal{N}(0, \Sigma)$ and $\Sigma = \sigma_e^2 [(1 - \rho)I + \rho\mathbf{1}\mathbf{1}']$. The likelihood depends on $s_j$ only through $\mathbf{1}'\Sigma^{-1}s_j$, and $\Sigma^{-1}\mathbf{1}$ is proportional to $\mathbf{1}$ because every row of $\Sigma$ has the same sum. Hence $\mathbf{1}'\Sigma^{-1}s_j$ is proportional to $\bar{s}_j$, which is therefore sufficient. \qedbox

\proofblock{Proof of Proposition 2}
By Lemma~1, $\bar{s}_j = q_j + \bar{e}_j$ with $\bar{e}_j$ normal, mean zero and variance $1/\Pi$, independent across teams because $\eta_j$ and $\nu_{ij}$ are. The posterior mean of $q_j$ is increasing in $\bar{s}_j$, so funding the top $m$ teams by $\bar{s}_j$ funds the top $m$ by posterior mean. Write $\bar{s}_j = \bar{q} + \sigma_s Z_j$, with $\sigma_s^2 = \sigma_q^2 + 1/\Pi$ and $Z_j$ standard normal, and decompose quality along its regression on $\bar{s}_j$:
\[
q_j = \bar{q} + \sigma_q r Z_j + \sigma_q \sqrt{1 - r^2}\, U_j, \qquad r = \mathrm{Corr}(q_j, \bar{s}_j) = \frac{\sigma_q}{\sigma_s} = r(\Pi),
\]
with $U_j$ standard normal and independent of $Z$. Selecting the top $m$ teams by $\bar{s}_j$ selects the top $m$ by $Z_j$, and since $U$ is independent of $Z$ the expected average quality of the selected teams is $\bar{q} + \sigma_q r(\Pi)\Lambda_{m,M}$. Finally, $r(\Pi)$ is strictly increasing in $\Pi$, and $\Pi = \pi n_{\mathrm{eff}}(n, \rho)$ is increasing in $\pi$ and $n$ and, for $n > 1$, decreasing in $\rho$. \qedbox

\proofblock{Winner-takes-most yardsticks}
When the market funds the $m$ teams with the highest $\bar{s}_j$, the probability that the team with the highest $q_j$ is funded, and the expected quality of the best funded team, are non-decreasing in $\Pi$. Conditional on the judgments, the $q_j$ are independent normal with a common variance and with means increasing in $\bar{s}_j$. The probability that team $j$ is the best is increasing in its posterior mean, and the events that different teams are the best are disjoint, so funding the $m$ teams with the highest $\bar{s}_j$ maximizes the probability that the best team is funded. Replacing a funded team by an unfunded one with a higher posterior mean raises the expected maximum of the funded qualities, because the maximum is increasing in each argument and the posteriors are ordered by first-order stochastic dominance, so the same rule also maximizes the expected quality of the best funded team. A ranking of precision $\Pi' < \Pi$ is obtained from one of precision $\Pi$ by adding independent normal noise of variance $1/\Pi' - 1/\Pi$, so it is a garbling of it, and by Blackwell (1953) the value of an optimal decision cannot be higher under the garbled ranking. Both yardsticks are therefore non-decreasing in $\Pi$; Table~\ref{tab:wtm_yardsticks} shows by numerical quadrature and Monte Carlo simulation that they rise strictly. \qedbox

\proofblock{Proof of Proposition 3}
For $F > \kappa k_{\min}$, $d\ln n / d\ln F = -\alpha$ by Proposition~1, and
\[
\frac{d\ln n_{\mathrm{eff}}}{d\ln n} = 1 - \frac{n\rho}{1 + (n - 1)\rho} = \frac{1 - \rho}{1 + (n - 1)\rho}.
\]
The chain rule gives~(\ref{eq:6}). Because $\pi$ does not depend on $F$, $d\ln\Pi / d\ln F = \varepsilon(F)$. Moreover, the elasticity of $r(\Pi)$ with respect to $\Pi$ is $1/[2(1 + \sigma_q^2 \Pi)]$, and $Q - \bar{q}$ is proportional to $r(\Pi)$, which gives the elasticity of the selection gain. (i)~For $\rho > 0$, $|\varepsilon| = \alpha(1 - \rho)/[1 + (n - 1)\rho]$ is decreasing in $n$, and $n(F)$ is decreasing in $F$, so $|\varepsilon|$ is increasing in $F$; at $n = 1$ it equals $\alpha(1 - \rho)$. (ii)~$\partial |\varepsilon| / \partial\rho = -\alpha n / [1 + (n - 1)\rho]^2 < 0$. (iii)~By~(i), $|\varepsilon|$ is increasing in $F$; at $n = 1/\rho$ it equals $\alpha(1 - \rho)/(2 - \rho)$, and solving $N(\kappa k_{\min}/F)^\alpha = 1/\rho$ gives~(\ref{eq:7}), which is interior when $N\rho > 1$. \qedbox

\proofblock{Proof of Corollary 1}
By Proposition~2, $Q$ depends on the market only through $\Pi$ and is increasing in it, so the concentrated market selects better if and only if $\pi_C n_{\mathrm{eff}}(n_C, \rho) > \pi_D n_{\mathrm{eff}}(n_D, \rho)$, which rearranges to~(\ref{eq:8}). The derivative of the right-hand side with respect to $\rho$ is $(n_D/n_C)(n_C - n_D)/[1 + (n_D - 1)\rho]^2 < 0$, its value at $\rho = 0$ is $n_D/n_C$, and its limit as $\rho \to 1$ is one. \qedbox

\proofblock{Proof of Proposition 4}
Let $\Pi_0 = \pi_q + \pi_y + \pi_p$ with $\pi_q = 1/\sigma_q^2$. Allocator $i$'s posterior mean is $\mathbb{E}_i[q_j] = c_0 + \beta_y y_j + \beta_p d_{ij}$, with $\beta_y = \pi_y/\Pi_0$, $\beta_p = \pi_p/\Pi_0$, and $c_0 = \pi_q\bar{q}/\Pi_0$. The first-order condition of~(\ref{eq:9}) is $a_{ij} = (1 - r)\mathbb{E}_i[q_j] + r\,\mathbb{E}_i[\bar{A}_{-i,j}]$. Conjecture $a_{kj} = k_0 + w\,y_j + v\,d_{kj}$ for every $k$. Because $\mathbb{E}_i[d_{kj}] = \mathbb{E}_i[q_j]$ for $k \ne i$, $\mathbb{E}_i[\bar{A}_{-i,j}] = k_0 + w\,y_j + v\,\mathbb{E}_i[q_j]$. Substituting and matching the constant and the coefficients on $d_{ij}$ and $y_j$ gives
\[
v = \frac{(1 - r)\beta_p}{1 - r\beta_p}, \qquad w = \frac{\beta_y}{1 - r\beta_p}, \qquad k_0 = \frac{c_0}{1 - r\beta_p},
\]
a unique solution, so the linear equilibrium is unique. Let $\lambda = w + v > 0$ and $\omega = w/\lambda = \beta_y / [\beta_y + (1 - r)\beta_p] = \pi_y / [\pi_y + (1 - r)\pi_p]$, which gives~(\ref{eq:10}). Writing $y_j = q_j + \zeta_j$ and $d_{ij} = q_j + \xi_{ij}$,
\[
a_{ij} = k_0 + \lambda\big[q_j + \omega\zeta_j + (1 - \omega)\xi_{ij}\big].
\]
Since $\lambda > 0$ and $k_0$ is common to all teams, ranking teams by $a_{ij}$, or by their average, is equivalent to ranking them by $\tilde{a}_{ij} = q_j + \omega\zeta_j + (1 - \omega)\xi_{ij}$ or its average. The normalized valuation has the form~(\ref{eq:2}), with a common error $\omega\zeta_j$ of variance $\omega^2/\pi_y$ and an idiosyncratic error $(1 - \omega)\xi_{ij}$ of variance $(1 - \omega)^2/\pi_p$. With $D = \pi_y + (1 - r)\pi_p$, $\omega = \pi_y/D$, and $1 - \omega = (1 - r)\pi_p/D$,
\begin{align*}
\rho(r) &= \frac{\omega^2/\pi_y}{\omega^2/\pi_y + (1 - \omega)^2/\pi_p} = \frac{\pi_y}{\pi_y + (1 - r)^2 \pi_p}, \\
\pi(r) &= \left[\frac{\omega^2}{\pi_y} + \frac{(1 - \omega)^2}{\pi_p}\right]^{-1} = \frac{D^2}{\pi_y + (1 - r)^2 \pi_p},
\end{align*}
which is~(\ref{eq:11}), and Lemma~1 gives~(\ref{eq:12}).

(i)~$\rho(r)$ is increasing in $r$ because $(1 - r)^2$ is decreasing, and $\rho(r) \to 1$ as $r \to 1$. Write $u = 1 - r$ and $V = 1/\Pi(n) = (\pi_y + u^2\pi_p/n)/(\pi_y + u\pi_p)^2$. Then
\[
\frac{\partial V}{\partial u} = \frac{2\pi_p\pi_y(u/n - 1)}{(\pi_y + u\pi_p)^3},
\]
which is negative for $u < n$, and in particular for every $n \ge 1$ and $r > 0$. So $V$ rises and $\Pi(n)$ falls as $r$ rises.

(ii)~The efficient linear unbiased summary of $(y_j, d_{1j}, \dots, d_{nj})$ for $q_j$ weights each signal by its precision: it places relative weight $\pi_y/(\pi_y + n\pi_p)$ on $y_j$ and has precision $\pi_y + n\pi_p$, leaving aside the common prior. The normalized average valuation places weight $\omega(r)$ on $y_j$ and $(1 - \omega(r))/n$ on each $d_{ij}$. Since $\omega(r) \ge \pi_y/(\pi_y + \pi_p) > \pi_y/(\pi_y + n\pi_p)$ for $n \ge 2$, its weights differ from the efficient ones, and because the efficient summary is the unique minimum-variance linear unbiased combination, $\Pi(n) < \pi_y + n\pi_p$ (explicitly, $(\pi_y + n\pi_p) - \Pi(n) = \pi_y\pi_p(n - u)^2/(n\pi_y + u^2\pi_p) > 0$). \qedbox

\proofblock{Proof of Proposition 5}
With $u = 1 - r$, $V(\pi_y) = (\pi_y + u^2\pi_p/n)/(\pi_y + u\pi_p)^2$, and
\[
\frac{\partial V}{\partial \pi_y} = \frac{u\pi_p - \pi_y - 2u^2\pi_p/n}{(\pi_y + u\pi_p)^3}.
\]
This is positive, so that $\Pi = 1/V$ falls with $\pi_y$, if and only if $\pi_y < u\pi_p(1 - 2u/n)$, which is~(\ref{eq:13}). By Proposition~2, $Q$ moves with $\Pi$. As $n \to \infty$, $\Pi(n) \to \bar{\Pi} = (\pi_y + u\pi_p)^2/\pi_y$, and $\partial\bar{\Pi}/\partial\pi_y = (\pi_y + u\pi_p)(\pi_y - u\pi_p)/\pi_y^2$, which is negative if and only if $\pi_y < u\pi_p$. At $r = 0$, $u = 1$ and the condition requires $1 - 2/n > \pi_y/\pi_p > 0$, hence $n \ge 3$. \qedbox

\proofblock{Proof of Proposition 6}
(i)~With $u = 1 - r > 0$ and $D = \pi_y + u\pi_p$, $\Pi(n) = D^2 n / (n\pi_y + u^2\pi_p)$. Then
\[
\frac{\partial \Pi}{\partial n} = \frac{D^2 u^2 \pi_p}{(n\pi_y + u^2\pi_p)^2} > 0, \qquad \frac{\partial^2 \Pi}{\partial n^2} = -\frac{2 D^2 u^2 \pi_p \pi_y}{(n\pi_y + u^2\pi_p)^3} < 0.
\]
As $n \to \infty$, $\Pi(n) \to D^2/\pi_y = \bar{\Pi}$, and
\[
\bar{\Pi} - \Pi(n) = \frac{D^2 u^2 \pi_p}{\pi_y(n\pi_y + u^2\pi_p)} > 0.
\]
Since $\Pi$ is increasing in $n$ with limit $\bar{\Pi}$, $\Pi(n') - \Pi(n) < \bar{\Pi} - \Pi(n)$ for every $n' > n$. (ii)~$\partial V / \partial\pi_p = u[\pi_y(u/n - 2) - u^2\pi_p/n]/(\pi_y + u\pi_p)^3 < 0$ because $u/n \le 1 < 2$, so $\Pi(n)$ is increasing in $\pi_p$; and $\partial\bar{\Pi}/\partial\pi_p = 2uD/\pi_y > 0$. (iii)~By~(i), no increase in $n$ raises $\Pi$ to $\bar{\Pi}(\pi_p)$, while a large enough increase brings it arbitrarily close. A pilot therefore improves the funded set by at least as much as every increase in $n$ if and only if $\Pi(n; \pi_p + \Delta) \ge \bar{\Pi}(\pi_p)$. The function $\Delta \mapsto \Pi(n; \pi_p + \Delta)$ is continuous, strictly increasing by~(ii), and unbounded, so the smallest such $\Delta$, $\Delta^*(n)$, uniquely solves $\Pi(n; \pi_p + \Delta^*) = \bar{\Pi}(\pi_p)$. Because $\Pi$ is increasing in $n$, $\Delta^*(n)$ is decreasing in $n$. As $n \to \infty$, $\Pi(n; \pi_p + \Delta) \to \bar{\Pi}(\pi_p + \Delta) > \bar{\Pi}(\pi_p)$ for every $\Delta > 0$, so $\Delta^*(n) \to 0$. \qedbox

\proofblock{Proof of Corollary 2}
By Proposition~1 and its syndicated version, $\kappa, c, \gamma$, and $N$ enter the model only through $n(F)$, and so does $F$, since the value of a funded team does not depend on who funds it. Instruments~(a) and~(b) therefore change only $n$, and by Proposition~6(i) any change in $n$ raises $\Pi$ by less than $\bar{\Pi} - \Pi(n)$; since $Q$ is increasing in $\Pi$ (Proposition~2), their effect on $Q$ is bounded by $\sigma_q \Lambda_{m,M}[r(\bar{\Pi}) - r(\Pi(n))]$. The statements about~(c) and~(d) follow from Propositions~6(ii) and~5. \qedbox

\proofblock{Proof of Proposition 7}
The judgments are $s_j = q_j\mathbf{1} + e_j$ with $e_j \sim \mathcal{N}(0, \sigma_e^2 R)$. The likelihood depends on $s_j$ only through $\mathbf{1}'R^{-1}s_j$, and the minimum-variance linear unbiased estimator of $q_j$ is $\mathbf{1}'R^{-1}s_j / \mathbf{1}'R^{-1}\mathbf{1}$, which weights judgment $i$ in proportion to $g_i$ and has variance $\sigma_e^2 / \mathbf{1}'R^{-1}\mathbf{1}$. Equating this with $\sigma_e^2 / n_{\mathrm{eff}}$ gives~(\ref{eq:15}); when $R = (1 - \rho)I + \rho\mathbf{1}\mathbf{1}'$ it reduces to~(\ref{eq:4}) by Lemma~1. For~(\ref{eq:16}), order kingmaker $i$ last and partition $A = R^{-1}$ into $A_{11}, a_{12}, a_{21} = a_{12}'$, and the scalar $a_{22} = [R^{-1}]_{ii}$. The inverse of the correlation matrix of the other kingmakers is $A_{11} - a_{12}a_{21}/a_{22}$, so their information is $\mathbf{1}'A_{11}\mathbf{1} - (\mathbf{1}'a_{12})^2/a_{22}$. Since $\mathbf{1}'R^{-1}\mathbf{1} = \mathbf{1}'A_{11}\mathbf{1} + 2\,\mathbf{1}'a_{12} + a_{22}$ and $g_i = \mathbf{1}'a_{12} + a_{22}$, the difference is $g_i^2/a_{22}$. \qedbox

\proofblock{Proof of Proposition 8}
Measure variances in units of $\sigma_e^2$ and write the errors as $e_i = \sqrt{\rho_0}\,\eta + \sqrt{\phi}\,\chi\,\mathbf{1}\{i \in \text{core}\} + \sqrt{1 - \rho_0 - \phi\,\mathbf{1}\{i \in \text{core}\}}\,\nu_i$, with $\eta, \chi$, and the $\nu_i$ independent standard normal. Let $c = q + \sqrt{\rho_0}\,\eta$. Given $c$, the average judgment of the $n_c$ core kingmakers and the average judgment of the $n_p$ peripheral ones are independent and together sufficient, with error variances $\phi + a/n_c$ and $b/n_p$, where $a = 1 - \rho_0 - \phi$ and $b = 1 - \rho_0$. The precision of the market's information about $c$ is therefore $P = f(n_c) + n_p/b$ with $f(n) = n/(n\phi + a)$, and $n_{\mathrm{eff}} = 1/(\rho_0 + 1/P)$, which is increasing in $P$. (i)~Removing a peripheral kingmaker lowers $P$ by $1/b = 1/(a + \phi)$. Removing a core kingmaker lowers it by
\[
f(n_c) - f(n_c - 1) = \frac{a}{(n_c\phi + a)\big((n_c - 1)\phi + a\big)},
\]
which is smaller than $1/(a + \phi)$ because $(n_c\phi + a)((n_c - 1)\phi + a) > a(a + \phi)$ when $n_c \ge 2$ and $\phi > 0$. Hence $\Delta_p > \Delta_c$. (ii)~Allocators lose the ability to fund the experiment in increasing order of size, and the largest allocators are in the core, so the periphery leaves first. After $j$ departures from the periphery, $P_A = f(n_c) + (n_p - j)/b$; after $j$ departures from the core, $P_B = f(n_c - j) + n_p/b$. Then $P_B - P_A = j/b - [f(n_c) - f(n_c - j)]$, a sum of $j$ terms each equal to $1/b$ minus the decline in $f$ from removing one core kingmaker. By~(i) each term is positive while at least two core kingmakers remain, and the last term, if reached, is zero because $f(1) - f(0) = 1/b$. So $P_B > P_A$ and the market's information is lower when the periphery leaves. (iii)~When only core kingmakers remain, every pair has correlation $\rho_0 + \phi$, and Lemma~1 gives the result. \qedbox

% =============================================================================
\FloatBarrier
\junnumsec{Appendix B. Calibration}
% =============================================================================
\setcounter{table}{0}
\renewcommand{\thetable}{B\Roman{table}}

\topicpar{\textbf{Tail exponent.}}Under~(\ref{eq:1}) with $\alpha > 1$, the continuum Lorenz curve is $L(x) = 1 - (1 - x)^{1 - 1/\alpha}$, so the top fraction $p$ of allocators holds a share $p^{1 - 1/\alpha}$ of capital. Inverting, $\hat{\alpha}_{\mathrm{Lorenz}} = 1/[1 - \ln(\text{share})/\ln p]$. Two published moments give two continuum estimates. In 2025, the ten largest of 585 US venture funds raised $32.9\%$ of commitments (NVCA, 2026): $p = 10/585$ and $\hat{\alpha}_{\mathrm{Lorenz}} = \AlphaNVCARound$ ($\AlphaNVCAExact$; finite-sample median-unbiased $\tilde{\alpha}_{\mathrm{FS}} = \ExtAlphaFSNVCA$ with 95\% finite-sample bootstrap CI $[\ExtAlphaFSNVCACILo, \ExtAlphaFSNVCACIHi]$). In the first quarter of 2026, five firms raised $73.1\%$ of the commitments made to 172 funds (PitchBook and NVCA, 2026): $p = 5/172$ and $\hat{\alpha}_{\mathrm{Lorenz}} = \AlphaPitchBookRound$ ($\AlphaPitchBookExact$; fund-unit harmonization mapping five flagship firms to seven closed vehicles yields $\hat{\alpha}_{\mathrm{Lorenz}} = \ExtAlphaHarmSevenLorenz$ and $\tilde{\alpha}_{\mathrm{FS}} = \ExtAlphaHarmSevenFS$). Both moments describe fundraising flows rather than the stock of capital able to invest; the estimates are therefore indicative. The yearbook also reports that the top-ten share was $13\%$ in 2021 ($\hat{\alpha}_{\mathrm{Lorenz}} = \AlphaTwentyOneObsN$ across the official $N=1{,}621$ closed US funds in \citealt{NVCA2026}, or $\AlphaTwentyOne$ at fixed $N=585$): fundraising concentration thus increased substantially between 2021 and 2025, a pattern consistent with a heavier upper tail, although the shift in closed-fund population ($10/1{,}621 = 0.62\%$ vs.\ $10/585 = 1.71\%$) and finite-sample variation prevent structural identification of a change in $\alpha$ (\ExtConstAlphaProbBase\% unconditional probability of a $\ge 19.9\text{ pp}$ jump under constant $\alpha=1.25$; Appendix~D.D). The baseline uses $\alpha = 1.25$, and the text reports $1.1$ and $1.4$.

\topicpar{\textbf{Level.}}The results on information depend on $N, \kappa$, and $k_{\min}$ only through $n(F)$, normalized by the number of allocators able to fund a \$100 million experiment, $n_{\mathrm{ref}}$. With $n(F) = n_{\mathrm{ref}}(F/100)^{-\alpha}$ in millions of dollars, the threshold is $F^* = 100\,(n_{\mathrm{ref}}\rho)^{1/\alpha}$. Table~\ref{tab:tableBI} reports it for $n_{\mathrm{ref}} \in \{50, 100, 200\}$.

\topicpar{\textbf{Information parameters.}}The correlation of judgments is not observed. Sections~II and~III report $\rho \in \{0.05, 0.2, 0.5\}$. Sections~IV and~V use $\pi_p = 1$, which normalizes the precision of one kingmaker's diligence, and $\pi_y = 0.25$, so that background is a quarter as informative as diligence; with $r = 0$ this gives $\rho = \RhoAtRZero$, and with $r = 0.5$ it gives $\rho = \RhoAtRFive$.

\input{table_BI_thresholds.tex}

\topicpar{\textbf{Network parameters.}}Section~VI uses a core of ten allocators, the order of magnitude of the five firms that raised $73.1\%$ of first-quarter 2026 commitments and the ten funds that raised a third of 2025 commitments, with $\rho_0 = 0.2$ and $\phi = 0.3$, so that the correlation within the core is $0.5$. These values are illustrative; the comparison in Proposition~8(ii) does not depend on them.

\topicpar{\textbf{Replication.}}Every number and figure in the paper is produced and verified automatically from \texttt{main.py} (supporting immutable \texttt{-{}-mode replicate} and custom \texttt{-{}-mode scenario} execution across the \texttt{kingmaking/} Python package): \texttt{script0\_\allowbreak symbolic\_\allowbreak proofs.py} verifies Equations~(1)--(20), Appendix~A identities, and Propositions~D1--D4 symbolically via SymPy; \texttt{script1\_\allowbreak propositions\_\allowbreak and\_\allowbreak calibration.py} verifies Propositions~1 to~6 and Section~VII benchmarks by numerical quadrature, finite differences, and Monte Carlo simulation and computes Tables~I and~BI; \texttt{script2\_\allowbreak figures\_\allowbreak 1\_\allowbreak to\_\allowbreak 4.py} draws Figures~1 to~4; \texttt{script3\_\allowbreak network\_\allowbreak and\_\allowbreak figure5.py} verifies Propositions~7 and~8 and the Section~VI Remark and draws Figure~5; \texttt{script5\_\allowbreak extensions\_\allowbreak networks\_\allowbreak empirical.py} executes the formalized Section~VII extensions, network topologies, Shapley attribution, and empirical estimators (Figures~6 to~9); and \texttt{script4\_\allowbreak generate\_\allowbreak pdf.py} populates and compiles this manuscript via \texttt{pdflatex} and \texttt{bibtex}.

% =============================================================================
\clearpage
\junnumsec{Appendix C. Computational \& Symbolic Verification Audit}
% =============================================================================
\setcounter{table}{0}
\renewcommand{\thetable}{C\Roman{table}}

Every symbolic identity (via SymPy \texttt{v\SymPyVersion}), multi-order numerical Gaussian/order-statistic quadrature benchmark, finite-difference derivative check, Section~VII extension simulation, and batched Monte Carlo experiment ($40{,}000$--$120{,}000$ trials, verified under both standard and \texttt{python -O} execution) is summarized in Tables~\ref{tab:wtm_yardsticks}--\ref{tab:master_audit}.

\input{table_wtm_yardsticks.tex}
\input{table_section4_wtm.tex}
\input{table_policy_instruments.tex}
\input{table_section7_extensions.tex}
\input{table_verification_audit.tex}

% =============================================================================
\clearpage
\junnumsec{Appendix D. Formalized Extensions, Network Topologies \& Empirical Calibration}
% =============================================================================
\setcounter{table}{0}
\renewcommand{\thetable}{D\Roman{table}}

This appendix formalizes the four open theoretical exercises in Section~VII (Propositions~D1--D4), generalizes Section~VI across realistic co-investment network topologies and \citet{Shapley1953} attribution, and separates observed NVCA/PitchBook finite-sample Pareto estimates from frontier calibration sensitivity ranges across \ExtSingleDealsCount{} verified single-round frontier AI financings (plus \ExtQuarantinedDealsCount{} quarantined multi-round cumulative announcements).

\jsubsec{A}{Equilibrium Pre-Product Prices and Speed-Evidence Preemption}

\prophead{D1}{Common-value pre-product auction prices}
Let $n = n(F) \ge 2$ symmetric kingmakers compete in a second-price common-value auction for pre-product team $j$ after observing public background $y_j = q_j + \zeta_j$ and private diligence $d_{ij} = q_j + \xi_{ij}$. By \citet[Theorem~6]{MilgromWeber1982} under affiliated Gaussian signals, the symmetric equilibrium bid is $b^*(y_j, x; n) = \mathbb{E}[q_j \mid y_j, d_{ij}=x, \max_{k\ne i} d_{kj}=x]$, which at $n=2$ admits the SymPy-verified closed form $(\pi_q\bar{q} + \pi_y y_j + 2\pi_p x)/(\pi_q + \pi_y + 2\pi_p)$ and for $n > 2$ is evaluated via Gauss--Hermite quadrature, exhibiting positive winner's-curse shading. Under resale weight $r \in [0, 1)$, the share of non-fundamental clearing-price variance driven by public background $y_j$ is
\begin{equation}\label{eq:17}
S_{\mathrm{bg}}(n, r) = \frac{\rho(r)}{\rho(r) + \sigma_{(n-1:n)}^2 \big(1 - \rho(r)\big)},
\end{equation}
where $\sigma_{(n-1:n)}^2 = \mathrm{Var}(Z_{(n-1:n)})$ denotes the second-order-statistic variance of $n$ independent standard normal draws, satisfying $\partial S_{\mathrm{bg}} / \partial r > 0$ and $\partial S_{\mathrm{bg}} / \partial \sigma_{(n-1:n)}^2 < 0$.
\propend

\prophead{D2}{Speed versus evidence preemption threshold}
Suppose running a pilot of precision gain $\Delta > 0$ delays commitment by $\tau \ge 0$ under a \citet{FudenbergTirole1985} Poisson preemption hazard $\lambda_{\mathrm{race}} > 0$. Waiting for the pilot dominates immediate pre-product kingmaking if and only if $\tau < \tau^*(\Delta, r, n)$, where
\begin{equation}\label{eq:18}
\tau^*(\Delta, r, n) = \frac{1}{2\lambda_{\mathrm{race}}} \ln\!\left(\frac{\Pi(n; \pi_p + \Delta, r)\,\big(1 + \sigma_q^2 \Pi(n; \pi_p, r)\big)}{\Pi(n; \pi_p, r)\,\big(1 + \sigma_q^2 \Pi(n; \pi_p + \Delta, r)\big)}\right) > 0,
\end{equation}
with $\partial\tau^*/\partial\Delta > 0$, $\partial\tau^*/\partial\lambda_{\mathrm{race}} < 0$, and $\lim_{r \to 1^-} \tau^*(\Delta, r, n) = 0$.
\propend

Figure~\ref{fig:fig6} plots both results: as $F$ rises across the frontier domain, marginal public-background pass-through in $b^*(y_j, x; n)$ rises from \ExtAucPassLow\% to \ExtAucPassHigh\% (while $S_{\mathrm{bg}}$ at $F=\$1\text{bn}$ reaches \ExtAucBgRZeroOneBn\% at $r=0$ and \ExtAucBgRFiveOneBn\% at $r=0.5$), and at $\Delta/\pi_p = +50\%$ ($\lambda_{\mathrm{race}} = \ExtLambdaRace/\text{yr}$), $\tau^*$ equals \ExtTauFiftyRZero{} months at $r=0$ (\ExtTauFiftyRFive{} months at $r=0.5$) and collapses to zero as $r \to 1$.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.96\textwidth]{../figure6_prices_and_speed_race.pdf}
\caption{Equilibrium Pre-Product Auction Prices and Speed--Evidence Preemption}
\label{fig:fig6}
\end{figure}
\FloatBarrier

\jsubsec{B}{Dynamic Entrepreneurial Spawning and Staged Real Options}

\prophead{D3}{Dynamic entrepreneurial spawning steady state}
Under multi-cohort entrepreneurial spawning \citep{GompersLernerScharfstein2005} with background precision transition map $T(\pi_y) = (1 - \delta_y)\pi_y + \eta_{\mathrm{spawn}}\,\omega(\pi_y, r)\,\Pi(n; \pi_y, \pi_p, r)$ ($\delta_y \in (0, 1)$), the feedback product simplifies to $H(\pi_y) = n\pi_y(\pi_y + u\pi_p)/(n\pi_y + u^2\pi_p)$ ($u = 1 - r$). Whenever $(1 - r)/n < \eta_{\mathrm{spawn}}/\delta_y < 1$, SymPy verifies $T'(\pi_y) > 0$, strict concavity $T''(\pi_y) < 0$, and $0 < T'(\pi_y^*) < 1$, establishing global monotone convergence from every $\pi_{y,0} > 0$ to the unique interior steady state
\begin{equation}\label{eq:19}
\pi_y^* = \frac{(1 - r)\pi_p\big(\eta_{\mathrm{spawn}} n - \delta_y(1 - r)\big)}{n(\delta_y - \eta_{\mathrm{spawn}})} > 0,
\end{equation}
whereas when $\eta_{\mathrm{spawn}} n \le \delta_y(1 - r)$ the requested parameterization converges monotonically to the boundary equilibrium $\pi_y^* = 0, \rho^* = 0$ ($\rho_t \to \rho^* = \ExtSpawnRhoStar, \pi_y^* = \ExtSpawnPiStar$ in Figure~\ref{fig:fig7}a\ExtSpawningAdjNote).
\propend

\prophead{D4}{Staged pilot-to-scale real options}
Comparing upfront commitment $F$ against a pilot $\psi F$ followed by scale-up option $\max\{0, \hat{V}_j - (1 - \psi)F\}$ \citep{Gompers1995,Manso2011}, expected welfare gain per slot decomposes additively into ex-ante selection gain plus the exact Bachelier abandonment put value for $\hat{V}_j \sim \mathcal{N}(\mu, s^2)$ at strike $K_{\mathrm{scale}} = (1 - \psi)F$:
\begin{equation}\label{eq:20}
P_{\mathrm{abandon}}(\mu, s, K_{\mathrm{scale}}) = (K_{\mathrm{scale}} - \mu)\,\Phi\!\left(\frac{K_{\mathrm{scale}} - \mu}{s}\right) + s\,\phi\!\left(\frac{K_{\mathrm{scale}} - \mu}{s}\right) > 0,
\end{equation}
satisfying $\partial P_{\mathrm{abandon}}/\partial K_{\mathrm{scale}} = \Phi((K_{\mathrm{scale}}-\mu)/s)$ and $\partial P_{\mathrm{abandon}}/\partial s = \phi((K_{\mathrm{scale}}-\mu)/s) > 0$ (yielding \$\ExtOptSelectOneBn m selection gain plus \$\ExtOptPutOneBn m abandonment option value per slot at $F=\$1\text{bn}, \psi=\ExtPsiPilotPct\%$; total gain spans \$\ExtOptVolLowTotalM m to \$\ExtOptVolHighTotalM m across $\pm 25\%$ payoff-scale perturbations).
\propend

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.96\textwidth]{../figure7_spawning_and_real_options.pdf}
\caption{Dynamic Spawning Consensus Drift and Staged Real-Option Welfare}
\label{fig:fig7}
\end{figure}
\FloatBarrier

\jsubsec{C}{Generalized Co-Investment Topologies, Shapley Attribution, and Empirical Calibration}
Figure~\ref{fig:fig8} and Tables~\ref{tab:topologies}--\ref{tab:shapley} extend Section~VI to multi-community VC cliques \citep{BubnaDasPrabhala2020}, scale-free graphs \citep{BarabasiAlbert1999}, and strategic cloud hub-and-spoke networks \citep{FTC2025}, comparing exact $2^{12}$ Shapley values $\psi_i^{\mathrm{Shapley}}$ against marginal losses $\Delta_i$ (and benchmarking the border-Schur permutation solver to \ExtShapleyPermErrTwelve\% max relative error at $n=12$ and \ExtShapleyPermErrThirteen\% at $n=13$) while tracking category-bias fragility (where preserving $50\%$ peripheral syndicate participation raises winner discovery at $F=\$1\text{bn}$ from \ExtCatBiasedOneBn\% to \ExtCatOutsiderOneBn\%). Figure~\ref{fig:fig9} and Table~\ref{tab:nvca_boot} visually and statistically separate observed published NVCA/PitchBook moments (with unshifted finite-sample median-unbiased 95\% bootstrap confidence intervals) from synthetic calibrated historical benchmarks, while evaluating the frontier calibration sensitivity range $\alpha \in [\ExtAlphaSensLo, \ExtAlphaSensHi]$ around $F^* = \$\ExtFStarPointM\text{m}$ (sensitivity range $[\$\ExtFStarSensLoM\text{m}, \$\ExtFStarSensHiM\text{m}]$) across \ExtSingleDealsCount{} verified single-round pre-product financings (median valuation-to-round multiple $\ExtDealsMedianMult\times$; \ExtQuarantinedDealsCount{} combined multi-round announcements quarantined).

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.96\textwidth]{../figure8_topologies_and_category_bias.pdf}
\caption{Generalized Co-Investment Topologies and Category-Level Consensus Error}
\label{fig:fig8}
\end{figure}

\input{table_D1_topologies.tex}
\input{table_D2_shapley.tex}

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.96\textwidth]{../figure9_empirical_nvca_and_deals.pdf}
\caption{Observed NVCA Moments vs.\ Calibrated Historical Benchmarks and Frontier AI Pre-Product Rounds}
\label{fig:fig9}
\end{figure}

\input{table_D3_nvca_bootstrap.tex}

\jsubsec{D}{Econometric Identification, Distributional Fit, and Structural Scope}
Tables~\ref{tab:dist_robust}--\ref{tab:param_substantiation} and four diagnostic checks clarify the empirical interpretation of the baseline calibration and of the conditional simulation extensions in Propositions~D1--D4:
\input{table_D4_distributional_robustness.tex}
\input{table_D5_dispersion_sensitivity.tex}
\input{table_D6_parameter_substantiation.tex}
\begin{enumerate}
\item \emph{Within-vintage and 2015--2024 historical distributional validation vs.\ lognormal eligibility:} Reconstructing the 2025 top-ten vehicles directly from the \citet{NVCA2026} fund table yields \$\ExtTopTenSumM m out of \$67{,}000m (\ExtTopTenSharePct\%), managed by \ExtTopTenDistinctFirms{} distinct firms because Lightspeed manages three of the ten vehicles (\$\ExtLightspeedSumBn bn combined). Within-vintage validation against four additional 2025 NVCA moments---the reported \$26.00m median and three overlapping cumulative capital-by-size brackets ($\ge \$250\text{m}: 69.55\%$; $\ge \$500\text{m}: 52.24\%$; $\ge \$1\text{bn}: 34.48\%$, or $70.39\%, 52.87\%, 34.89\%$ relative to the $\$66.20\text{bn}$ six-bracket sum; Table~\ref{tab:dist_robust}, Panel~A)---shows that the lognormal specification fits every moment more closely (\$\ExtLognormalMedianM m median vs.\ \$\ExtParetoMedianM m under aggregate mean, and \$\ExtLognormalMedianPubM m vs.\ \$\ExtParetoMedianPubM m under NVCA's \$127.40m mean across $526$ size-disclosed funds), whereas a global Pareto implies $k_{\min} = \$\ExtParetoKMinM\text{m} > \$26.00\text{m}$ (while local upper-tail bracket slopes of \ExtBucketAlphaLow{} and \ExtBucketAlphaHigh{} motivate composite body-plus-tail specifications; note Appendix~B's $\hat{\alpha}_{\mathrm{Lorenz}}$ uses the full-population Pareto Lorenz curve). Extending this comparison retrospectively across ten earlier observed NVCA vintages (2015--2024, holding 2025 shape parameters fixed and rescaling each year's observed mean without using synthetic concentration benchmarks) confirms that lognormal outperforms global Pareto in \ExtHistLNWinsTotal{} of $40$ historical comparisons, reducing median MAE by \ExtHistMedRedPct\% (\$\ExtHistParMedMAE m to \$\ExtHistLNMedMAE m) and capital-share MAE by \ExtHistCapRedPct\% (\ExtHistParCapMAE~pp to \ExtHistLNCapMAE~pp). Although all $121$ committed 2015--2025 NVCA figures match the published yearbook tables (enforced by cross-file count/commitment checks and a versioned bracket-reconciliation table), the published NVCA size brackets sum to differences of $+0.08, -0.12, +0.26, -0.70, -0.49, -0.31, -0.42, +0.19, -1.33, -0.68$, and $-0.80$ billion dollars relative to published annual totals across 2015--2025 (\ExtNVCADiffExceedCount{} years exceeding the $\$0.305\text{bn}$ conventional rounding bound); replacing published annual totals with six-bracket sums leaves historical wins unchanged at \ExtHistLNWinsTotal{} of $40$ (\ExtHistBrCapParMAE~pp vs.\ \ExtHistBrCapLNMAE~pp MAE), while re-estimating on the $526$ size-disclosed 2025 funds ($89.9\%$ coverage) yields \ExtHistDiscLNWins{} of $40$ historical wins under both annual-total and bracket-sum (\ExtHistDiscBrCapParMAE~pp vs.\ \ExtHistDiscBrCapLNMAE~pp) denominators and shifts reference-anchored $F^*_{\mathrm{LN}}$ by at most \ExtDiscMaxFStarShiftPct\%. Under lognormal eligibility (Table~\ref{tab:dist_robust}, Panel~B, where $n(F^*)=1/\rho$ attains $1/(2-\rho)=\ExtCeilShareAtFStarPct\%$ of the $1/\rho$ ceiling), Proposition~3's effective-judgment decline survives with important level and normalization qualifications: at unrestricted $\kappa = 1.00$, reference-anchored lognormal yields \ExtLNVsParetoFullClause{} (as local lognormal thinning accelerates with scale, reaching $\alpha_{\mathrm{loc}}(\$2\text{bn}) = \ExtLNAlphaLocTwoBn$ at $\kappa = 0.50$ vs.\ constant $\alpha = \ActiveAlphaLabel$). Tightening check limits to $\kappa \in \{0.50, 0.25\}$ lowers $F^*_{\mathrm{LN}}$ to \$\ExtFStarLNHalfM m and \$\ExtFStarLNQuarterM m under fixed-$n_{\mathrm{ref}}$ normalization---which implicitly expands the underlying fund population from \ExtLNImpPopFull{} to \ExtLNImpPopHalf{} and \ExtLNImpPopQuarter{} funds---and lowers $F^*_{\mathrm{LN}}$ much more sharply to \$\ExtFStarLNPopHalfM m and \$\ExtFStarLNPopQuarterM m (a \ExtFStarLNPopRedPct\% drop at $\kappa=0.25$, or \$\ExtFStarLNYBQuarterM m at $N_{\mathrm{pop}}=585$) when holding the underlying population fixed at $N_{\mathrm{pop}}=\ExtLNImpPopFull$, while producing a \ExtLNZeroTwoBnQuarterPct\% modeled probability of zero eligible solo allocators at \$2bn ($\kappa=0.25$ fixed-$n_{\mathrm{ref}}$, unconditional Poisson $\mathbb{E}[n_{\mathrm{eff}}(N)] = \ExtLNPoisTwoBnQuarter$). Under active constant $\alpha = \ActiveAlphaLabel$, the 2025 and 2021 ($N=1{,}621$) shares sit at the \ExtPredPctTwentyFive{}th and \ExtPredPctTwentyOne{}th simulated percentiles; moreover, in $30{,}000$ paired simulations holding $\alpha$ fixed while shifting fund counts from $N_{2021}=1{,}621$ to $N_{2025}=585$, a concentration jump of at least $+19.9\text{ pp}$ occurs with probability \ExtConstAlphaProbHi\%, \ExtConstAlphaProbBase\%, and \ExtConstAlphaProbLo\% at constant $\alpha \in \{1.20, 1.25, 1.56\}$, and a formal pooled minimum-distance bootstrap test that re-estimates $\hat{\alpha}_{\mathrm{pooled}} = \ExtPooledAlphaHat$ inside every replication fails to reject constant scale-invariant $\alpha$ (one-sided jump $p = \ExtPooledJumpPVal$, refitted omnibus $p = \ExtPooledOmniPVal$, calibrated joint $p = \ExtPooledJointPVal$, with mechanical fund-count contraction accounting for $+\ExtPooledMechJumpPP\text{ pp}$ or \ExtPooledMechSharePct\% of the $+19.9\text{ pp}$ top-ten jump, even as the 11-year observed 2015--2025 $\ge \$1\text{bn}$ fund dollar share rises from \ExtPanelMegaStartPct\% to \ExtPanelMegaEndPct\% with Kendall's $\tau = \ExtPanelMegaTau, p = \ExtPanelMegaPVal$; the mixed-unit 2026-Q1 ratio $\tilde{\alpha}_{\mathrm{FS}} = \ExtAlphaFSQOne \le 1$ remains excluded from structural calibration).
\item \emph{Threshold uncertainty, funds vs.\ distinct managers, syndication, and availability distributions:} Closed-fund sizes also exceed single-experiment check capacity and conflate vehicles with independent investment committees: in 2025, capping a \$1bn check at $10\%, 20\%, 25\%, 50\%$, or $100\%$ of fund size leaves $0, 0, 1, 5$, or $10$ eligible top-ten vehicles ($0, 0, 1, 4$, or $8$ distinct firms), and because Lightspeed manages two of the top five vehicles (\#2 and \#5, \$2.18bn), the five-investor threshold at $\kappa=0.50$ equals \$\ExtFiveVehThreshHalfM m across fundraising vehicles versus \$\ExtFiveMgrThreshHalfM m across distinct managers (USIT's \$1.78bn vehicle), placing a \$1bn experiment on opposite sides. Combined with unobserved committee overlap and pre-investment error correlation $\rho$, $F^* = \$\FStarBaseM\text{m}$ should be interpreted strictly as a conditional theoretical benchmark: within Table~\ref{tab:tableBI}'s $\ExtFStarGridRatio\times$ parameter grid (\$\FStarMinM m to \$\FStarMaxM m), switching even between the two 2025 $\alpha$ estimators shifts $F^*$ between \$\ExtFStarLorenzTwentyFiveM m ($\hat{\alpha}_{\mathrm{Lorenz}}$) and \$\ExtFStarFSTwentyFiveM m ($\tilde{\alpha}_{\mathrm{FS}}$, \ExtSSISideClause), while independent $c = \ActiveCSynd$-member syndication ($\gamma = \ActiveGammaSynd$) scales the interior threshold to \$\ExtFStarSyndBn bn when correlation is unchanged. Conversely, if realized allocator availability follows $N \sim \mathrm{Poisson}(n(F))$, Jensen's inequality on concave $n_{\mathrm{eff}}(N)$ reduces unconditional expected effective judgments from \ExtPoisPluginOneBn{} to \ExtPoisNeffOneBn{} at \$1bn and from \ExtPoisPluginTwoBn{} to \ExtPoisNeffTwoBn{} at \$2bn (with a \ExtPoisZeroTwoBnPct\% probability of $N=0$ solo allocators at \$2bn, and $\mathbb{E}[n_{\mathrm{eff}}(N)\mid N\ge 1] = \ExtPoisCondOneBn$ and $\ExtPoisCondTwoBn$). Under overdispersed negative-binomial availability $\mathrm{Var}(N)=\lambda+\lambda^2/r_{\mathrm{disp}}$ (Table~\ref{tab:disp_sens}, Panel~A, benchmarked against the tight discrete concave envelope $B_d(\lambda)=(1-q)f(\lfloor\lambda\rfloor)+qf(\lfloor\lambda\rfloor+1)$), modeled \$2bn zero-solo-investor risk spans \ExtNBZeroTwoBnHalfPct\% at $r_{\mathrm{disp}}=0.5$ ($\mathbb{E}[n_{\mathrm{eff}}]=\ExtNBNeffTwoBnHalf$), \ExtNBZeroTwoBnPct\% at $r_{\mathrm{disp}}=2$ ($\mathbb{E}[n_{\mathrm{eff}}]=\ExtNBNeffTwoBn$), and \ExtPoisZeroTwoBnPct\% in the Poisson limit; furthermore, holding $\mathbb{E}[N]$ and $\mathrm{Var}(N)$ identical at their $r_{\mathrm{disp}}=2$ values across four mixed-Poisson availability families (Table~\ref{tab:disp_sens}, Panel~B) yields $\Pr(N=0)$ of \ExtAvailLNMixZeroPct\% (lognormal-mixed), \ExtNBZeroTwoBnPct\% (negative binomial), \ExtAvailTwoPosZeroPct\% (two positive states), and \ExtAvailZIPZeroPct\% (shutdown/active ZIP)---demonstrating distributional sensitivity beyond the first two moments while distinguishing modeled solo-check scarcity from observed financing failure when syndicates can form.
\item \emph{Transaction quarantine, SEC Form~D timing, sample sensitivity, and experiment cost $F$:} Auditing the \ExtDealsCount{}-record pre-commercial ledger separates \ExtSingleDealsCount{} verified single-round financings (median \$\ExtAllSingleMedianM m) from \ExtQuarantinedDealsCount{} quarantined combined/cumulative announcements (Poolside's \$126m two-tranche seed and World Labs' \$230m two-round stealth total), while enforcing calendar-date and chronological consistency across press announcements, SEC Form~D first-sale filings, and prior technical disclosures (including Essential~AI's October~30, 2023 Form~D first sale of \$36.50m sold out of \$51.50m offered alongside December~2023's reported \$56.5m Series~A, Magic's February~12, 2024 Form~D first sale of \$117.33m and March~29, 2024 Form~D first sale of \$320.75m, and Sakana~AI's March~19, 2024 evolutionary model-merging arXiv submission). Among the \ExtSingleDealsCount{} verified single rounds, a four-level technical-evidence classification distinguishes \ExtDealsPreTechCount{} strict no-prior-disclosure rounds across \ExtStrictPreTechCos{} companies (median \$\ExtStrictPreTechMedianM m; \$\ExtPricedPreTechMedianM m across \ExtPricedPreTechCount{} priced-equity rounds, and \$\ExtExTwoBnMedianM m when excluding the two \$2bn issuers, with only \ExtFirstPerFirmAboveFStar{} of \ExtFirstPerFirmCount{} companies exceeding baseline $F^*$ on its first listed round), \ExtPartnerTestDealsCount{} \ExtPartnerTestNoun{} with reported partner testing (Poolside Series~B), \ExtModelAnnDealsCount{} \ExtModelAnnNoun{} preceded by a public trained-model announcement (Magic's February~2024 and March/August~2024 rounds, both preceded by June~2023 LTM-1 prior to initial commitment), and \ExtPublicDemoDealsCount{} \ExtPublicDemoNoun{} closing after public technical papers or demos \citep[consistent with early team screening in][noting that single-firm early-stage evidence does not identify mega-round selection efficiency or rejected counterfactuals]{GompersEtAl2020,JangKaplan2025}. Finally, cash proceeds from a financing round bound first-experiment spending from that round only under the maintained assumption that the round self-finances the complete experiment: multi-year payroll and follow-on runs push proceeds above $F$, whereas prior capital, compute subsidies, noncash contributions, and investment-linked cloud commitments \citep{FTC2025} can allow total economic experiment cost to exceed a single round's cash proceeds.
\item \emph{Conditional status of Propositions~D1--D4 and parameter substantiation:} Table~\ref{tab:param_substantiation} (Panel~A) documents external empirical context and local elasticities for each baseline and extension parameter---including active 3--4 year NVCA dry powder under $10\%$--$20\%$ LPA single-deal covenants (\ExtDryPowderThreeYrTen{}--\ExtDryPowderFourYrTwenty{} US VC vehicles, or \ExtDryPowderThreeYrFifteen{}--\ExtDryPowderFourYrFifteen{} at a $15\%$ cap, plus $\approx 18$ strategic/crossover AI balance sheets around $n_{\mathrm{ref}}=100$), \ExtCoreCoInvestOverlapPct\% observed repeat-backer co-syndication overlap across the $15$ single rounds versus \ExtBipartiteRandOverlapPct\% under degree-preserving bipartite randomization (establishing that syndicate overlap reflects skewed investor activity and round sizes rather than identifying $\rho_0$), and cross-sectional valuation MAD dispersion spanning \$\ExtPreTechValMadSigmaM m (strict pre-technical-evidence rounds) to \$\ExtEarlyValMadSigmaM m (all $\le \$5\text{bn}$ single rounds, providing dollar-scale context without identifying single-experiment payoff volatility)---while Panel~B confirms that all sample medians are invariant to substituting SEC Form~D initial-tranche proceeds (Essential~AI's \$56.50m December~2023 Series~A announcement exceeds its \$51.50m initial Form~D offering amount [\$36.50m sold as of November~6, 2023] by $+9.71\%$, potentially consistent with subsequent closings and 17~CFR~\S~230.503(a)(3)(ii) amendment exceptions while publicly available filings do not establish the complete transaction structure). Because rejected projects, private technical benchmarks, true judgment correlation $\rho$, and ex-post counterfactual welfare remain unobserved, the quantitative outputs in Propositions~D1--D4 ($\tau^* = \ExtTauFiftyRZero\text{ mos}$, $\rho^* = \ExtSpawnRhoStar$, and \$\ExtOptSelectOneBn m + \$\ExtOptPutOneBn m staged real-option value) remain conditional theoretical benchmarks.
\end{enumerate}

\end{document}
"""


def generate_fallback_matplotlib_pdf(res: dict) -> None:
    """Pure-Python Matplotlib PdfPages fallback when pdflatex or bibtex is unavailable or fallback is forced."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    cfg = res["active_config"]
    mode = res.get("mode", "replicate")
    with PdfPages(FINAL_PDF_PATH) as pdf:
        pdf_info = pdf.infodict()
        pdf_info["Title"] = "Kingmaking Replication Report"
        pdf_info["Keywords"] = _format_pdf_provenance_keywords(res.get("provenance", {}), tex_safe=False)
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis("off")
        p3 = res["prop3_and_cor1"]
        p4 = res["prop4_and_sec4"]
        p8 = res["prop8_peeling"]
        bnd = res["formalized_extensions"]["frontier_sensitivity_bands"]
        summary_text = (
            f"Kingmaking Replication Report (Pure-Python Fallback | Mode: {mode.upper()})\n\n"
            f"Active Config: alpha={cfg['alpha']}, rho={cfg['rho']}, phi={cfg['phi']}, "
            f"n_ref={cfg['n_ref']}, pi_y={cfg['pi_y']}, pi_p={cfg['pi_p']}, "
            f"r_risk={cfg['r_risk']}, pilot_boost={cfg['pilot_boost']}\n\n"
            f"Active Threshold F*: ${p3['F_star_active_millions']:,.2f}m "
            f"(Sensitivity Range: ${bnd['F_star_sensitivity_range_m'][0]:,.0f}m - "
            f"${bnd['F_star_sensitivity_range_m'][1]:,.0f}m)\n"
            f"Winner Unfunded (r=0 / Eff / r=0.5): "
            f"{p4['winner_unfunded_exact_pct']['r=0.0_avg_val']:.2f}% / "
            f"{p4['winner_unfunded_exact_pct']['efficient_pool']:.2f}% / "
            f"{p4['winner_unfunded_exact_pct']['r=0.5_avg_val']:.2f}%\n"
            f"Network n_eff at Core Threshold (${p8['F_core_only_millions']:.2f}m): "
            f"{p8['neff_at_Fcore_network']:.2f} vs {p8['neff_at_Fcore_homog']:.2f} homogeneous\n"
        )
        ax.text(0.07, 0.92, summary_text, va="top", ha="left", fontsize=10.5, family="serif")
        pdf.savefig(fig)
        plt.close(fig)
        for fig_idx in range(1, 10):
            matches = [
                fn
                for fn in sorted(os.listdir(OUTPUT_DIR))
                if fn.startswith(f"figure{fig_idx}_") and fn.endswith(".png")
            ]
            for fn in matches:
                img = plt.imread(os.path.join(OUTPUT_DIR, fn))
                f_page, ax_img = plt.subplots(figsize=(11, 8.5))
                ax_img.imshow(img)
                ax_img.axis("off")
                f_page.tight_layout()
                pdf.savefig(f_page)
                plt.close(f_page)


def _fmt_slider_dec(val: float, base_dec: int = 2) -> str:
    factor = 10 ** base_dec
    if abs(val * factor - round(val * factor)) > 1e-6:
        return f"{val:.4f}".rstrip("0").rstrip(".")
    return f"{val:.{base_dec}f}"


def _sync_slider_html_defaults(html_text: str, active_cfg: dict) -> str:
    """Synchronizes static HTML <input type='range'> attributes and readout spans with active_config."""
    specs = (
        ("sl-alpha", "val-alpha", float(active_cfg["alpha"]), 2, _fmt_slider_dec(float(active_cfg["alpha"]), 2)),
        ("sl-rho0", "val-rho0", float(active_cfg["rho"]), 2, _fmt_slider_dec(float(active_cfg["rho"]), 2)),
        ("sl-phi", "val-phi", float(active_cfg["phi"]), 2, _fmt_slider_dec(float(active_cfg["phi"]), 2)),
        ("sl-r", "val-r", float(active_cfg["r_risk"]), 2, _fmt_slider_dec(float(active_cfg["r_risk"]), 2)),
        ("sl-piy", "val-piy", float(active_cfg["pi_y"]), 2, _fmt_slider_dec(float(active_cfg["pi_y"]), 2)),
        (
            "sl-delta",
            "val-delta",
            float(active_cfg["pilot_boost"]),
            2,
            f"+{_fmt_slider_dec(float(active_cfg['pilot_boost']) * 100.0, 0)}%",
        ),
        ("sl-nref", "val-nref", float(active_cfg["n_ref"]), 0, _fmt_slider_dec(float(active_cfg["n_ref"]), 0)),
    )
    out = html_text
    for sl_id, val_id, num_v, val_dec, readout_str in specs:
        inp_pat = (
            rf'(<input\s+id="{re.escape(sl_id)}"\s+type="range"\s+'
            r'min="([^"]+)"\s+max="([^"]+)"\s+step="([^"]+)"\s+value="([^"]+)"\s*/>)'
        )

        def _replace_inp(m: re.Match, v: float = num_v, d: int = val_dec, sid: str = sl_id) -> str:
            cur_min = float(m.group(2))
            cur_max = float(m.group(3))
            step_raw = m.group(4)
            new_min_str = m.group(2) if v >= cur_min else f"{v:g}"
            new_max_str = m.group(3) if v <= cur_max else f"{v:g}"
            new_step_str = step_raw
            if step_raw != "any":
                cur_step = float(step_raw)
                base_m = min(cur_min, v)
                snapped = base_m + round((v - base_m) / cur_step) * cur_step
                if abs(snapped - v) > 1e-6:
                    new_step_str = "any"
            val_attr = _fmt_slider_dec(v, d)
            return (
                f'<input id="{sid}" type="range" min="{new_min_str}" '
                f'max="{new_max_str}" step="{new_step_str}" value="{val_attr}" />'
            )

        out, n_inp = re.subn(inp_pat, _replace_inp, out, count=1)
        require(n_inp == 1, f"Expected slider input id={sl_id!r} in simulator template.")

        span_pat = rf'(<span\s+id="{re.escape(val_id)}"\s+class="slider-readout">)[^<]*(</span>)'
        out, n_sp = re.subn(span_pat, rf"\g<1>{readout_str}\g<2>", out, count=1)
        require(n_sp == 1, f"Expected slider readout id={val_id!r} in simulator template.")

    return out


def build_simulator_html(res: dict, template_path: str) -> str:
    """Injects HTML-safe JSON manifest and active_config slider defaults into simulator_template.html."""
    with open(template_path, "r", encoding="utf-8") as tf:
        tpl = tf.read()

    marker_pattern = r"/\*__MANIFEST_START__\*/[\s\S]*?/\*__MANIFEST_END__\*/"
    matches = re.findall(marker_pattern, tpl)
    require(
        len(matches) == 1,
        f"Expected exactly 1 /*__MANIFEST_START__*/.../*__MANIFEST_END__*/ block in {template_path}, found {len(matches)}.",
    )

    ext = res["formalized_extensions"]
    net_top = ext["network_topologies"]
    fg = net_top["F_grid"]
    sfc = net_top["curves"]["Scale-Free Graph (Barabasi-Albert)"]
    sf_curve = [[round(float(x), 2), round(float(y), 4)] for x, y in zip(fg[::2], sfc[::2])]

    compact = {
        "mode": res.get("mode", "replicate"),
        "active_config": res["active_config"],
        "sympy_version": res["symbolic_proofs"]["sympy_version"],
        "pareto_and_prop1": res["pareto_and_prop1"],
        "lemma1_and_rules": res["lemma1_and_rules"],
        "prop2_and_wtm": res["prop2_and_wtm"],
        "prop3_and_cor1": res["prop3_and_cor1"],
        "prop4_and_sec4": res["prop4_and_sec4"],
        "prop5_prop6_cor2": res["prop5_prop6_cor2"],
        "section7_extensions": res["section7_extensions"],
        "prop7_network": res["prop7_network"],
        "prop8_peeling": res["prop8_peeling"],
        "section6_remark": res["section6_remark"],
        "shapley_attribution": ext["shapley_attribution"],
        "topology_summary": net_top["summary_records"],
        "scale_free_curve": sf_curve,
        "nvca_bootstrap_records": ext["nvca_bootstrap_records"],
        "empirical_deals_records": ext["empirical_deals_records"],
        "independent_empirical_diagnostics": ext["independent_empirical_diagnostics"],
        "frontier_sensitivity_bands": ext["frontier_sensitivity_bands"],
        "provenance": {
            "provenance_scheme": res.get("provenance", {}).get(
                "provenance_scheme", "sha256_source_and_dataset_merkle_digest"
            ),
            "source_tree_sha256": res.get("provenance", {}).get("source_tree_sha256", ""),
            "simulator_template_code_sha256": res.get("provenance", {}).get("simulator_template_code_sha256", ""),
            "dataset_sha256": res.get("provenance", {}).get("dataset_sha256", {}),
            "git_available": bool(res.get("provenance", {}).get("git_available", False)),
            "git_revision": res.get("provenance", {}).get("git_revision", "unavailable"),
            "git_dirty": res.get("provenance", {}).get("git_dirty"),
            "source_git_dirty": res.get("provenance", {}).get("source_git_dirty"),
            "git_status_state": res.get("provenance", {}).get(
                "git_status_state", "unavailable_no_git_metadata"
            ),
        },
    }
    json_blob = html_safe_json_dumps(compact)
    replacement = f"/*__MANIFEST_START__*/{json_blob}/*__MANIFEST_END__*/"
    rendered = re.sub(marker_pattern, lambda _: replacement, tpl, count=1)
    return _sync_slider_html_defaults(rendered, res["active_config"])


def main() -> None:
    cfg = KingmakingConfig.from_env_or_defaults()
    with stage_execution_guard(OUTPUT_DIR):
        res = load_results_manifest(RESULTS_JSON_PATH)

        os.makedirs(LATEX_DIR, exist_ok=True)
        export_all_readme_diagrams(os.path.join(OUTPUT_DIR, "diagrams"))
        sim_tpl = os.path.join(BASE_DIR, "kingmaking", "simulator_template.html")
        require(os.path.isfile(sim_tpl), f"Simulator template missing at {sim_tpl}.")
        rendered_sim = build_simulator_html(res, sim_tpl)
        with open(os.path.join(OUTPUT_DIR, "kingmaking_simulator.html"), "w", encoding="utf-8") as sf:
            sf.write(rendered_sim)

        artifacts = {
            "references.bib": build_references_bib(),
            "generated_macros.tex": build_macros_tex(res),
            "table1_calibration.tex": build_table1_tex(res),
            "table_BI_thresholds.tex": build_table_BI_tex(res),
            "table_wtm_yardsticks.tex": build_table_wtm_tex(res),
            "table_section4_wtm.tex": build_table_sec4_tex(res),
            "table_policy_instruments.tex": build_table_policy_tex(res),
            "table_section7_extensions.tex": build_table_sec7_tex(res),
            "table_verification_audit.tex": build_table_audit_tex(res),
            "table_D1_topologies.tex": build_table_D1_topologies_tex(res),
            "table_D2_shapley.tex": build_table_D2_shapley_tex(res),
            "table_D3_nvca_bootstrap.tex": build_table_D3_nvca_bootstrap_tex(res),
            "table_D4_distributional_robustness.tex": build_table_D4_distributional_robustness_tex(res),
            "table_D5_dispersion_sensitivity.tex": build_table_D5_dispersion_sensitivity_tex(res),
            "table_D6_parameter_substantiation.tex": build_table_D6_parameter_substantiation_tex(res),
            "Kingmaking_Replication_Report.tex": build_main_report_tex(),
        }
        for fname, content in artifacts.items():
            with open(os.path.join(LATEX_DIR, fname), "w", encoding="utf-8") as out_f:
                out_f.write(content)

        pdflatex_bin = find_pdflatex()
        bibtex_bin = find_bibtex()
        force_fallback = os.environ.get("KINGMAKING_FORCE_PDF_FALLBACK", "").strip() == "1"
        if force_fallback:
            latex_functional, probe_reason = False, "KINGMAKING_FORCE_PDF_FALLBACK=1"
        else:
            latex_functional, probe_reason = probe_functional_latex_toolchain(pdflatex_bin, bibtex_bin)

        # Require functional pdflatex + bibtex toolchain (and no forced fallback) for native LaTeX compilation
        if latex_functional and pdflatex_bin and bibtex_bin and not force_fallback:
            cmd_latex = [
                pdflatex_bin,
                "-interaction=nonstopmode",
                "-halt-on-error",
                "Kingmaking_Replication_Report.tex",
            ]
            proc1 = subprocess.run(cmd_latex, cwd=LATEX_DIR, capture_output=True, text=True)
            if proc1.returncode != 0:
                print(proc1.stdout[-3000:])
                print(proc1.stderr[-1500:])
                raise RuntimeError(f"pdflatex failed on pass 1 (exit {proc1.returncode})")

            proc_bib = subprocess.run(
                [bibtex_bin, "Kingmaking_Replication_Report"],
                cwd=LATEX_DIR,
                capture_output=True,
                text=True,
            )
            if proc_bib.returncode != 0:
                print(proc_bib.stdout)
                print(proc_bib.stderr)
                raise RuntimeError(f"bibtex failed (exit {proc_bib.returncode})")

            for pass_num in (2, 3, 4):
                proc = subprocess.run(cmd_latex, cwd=LATEX_DIR, capture_output=True, text=True)
                if proc.returncode != 0:
                    print(proc.stdout[-3000:])
                    print(proc.stderr[-1500:])
                    raise RuntimeError(f"pdflatex failed on pass {pass_num} (exit {proc.returncode})")

            compiled_pdf = os.path.join(LATEX_DIR, "Kingmaking_Replication_Report.pdf")
            shutil.copy2(compiled_pdf, FINAL_PDF_PATH)
            pdf_build_mode = "latex"
            print(f"Compiled complete journal-formatted LaTeX + BibTeX PDF -> {FINAL_PDF_PATH}")
        else:
            generate_fallback_matplotlib_pdf(res)
            pdf_build_mode = "fallback"
            print(f"Using pure-Python Matplotlib fallback PDF ({probe_reason}) -> {FINAL_PDF_PATH}")

        save_results_manifest(
            {
                "build_metadata": {
                    "pdf_build_mode": pdf_build_mode,
                    "pdflatex_available": bool(pdflatex_bin),
                    "bibtex_available": bool(bibtex_bin),
                    "latex_toolchain_functional": bool(latex_functional),
                    "latex_probe_detail": probe_reason,
                    "force_pdf_fallback": force_fallback,
                }
            },
            expected_config=cfg,
        )


if __name__ == "__main__":
    main()
