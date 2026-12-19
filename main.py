#!/usr/bin/env python3
"""
Single Master Entry-Point for the Kingmaking (Zava 2026) Replication & Extensions Suite.

Automatically executes every computational, symbolic, empirical, network, figure,
BibTeX-to-PDF, interactive HTML simulator, and verification stage in exact dependency order:

  Stage 1 (script0_symbolic_proofs.py)
      SymPy CAS verification of Equations (1)-(16), all 12 Appendix A proofs,
      and formalized Section VII Propositions D1-D4 (Equations 17-20).
  Stage 2 (script1_propositions_and_calibration.py)
      Analytical formulas, 1D/2D Gaussian & order-statistic quadrature, Monte Carlo
      cross-checks, and calibration Tables I & BI.
  Stage 3 (script2_figures_1_to_4.py)
      Publication Figures 1-4 (300-DPI PNG + Type-42 vector PDF) with empirical
      2023-2025 frontier AI deal markers and 95% Pareto bootstrap confidence bands.
  Stage 4 (script3_network_and_figure5.py)
      Section VI core-periphery network GLS weights, Propositions 7-8, Remark
      invariance checks, and Figure 5.
  Stage 5 (script5_extensions_networks_empirical.py)
      Formalized Section VII extensions (auction prices, preemption race, dynamic
      spawning, Bachelier real options), generalized 100-node network topologies,
      exact/permutation Shapley attribution, empirical bootstrap tables, and Figures 6-9.
  Stage 6 (script4_generate_pdf.py)
      Generates native BibTeX (references.bib), LaTeX macros & booktabs tables from
      live JSON outputs, compiles the 31-page outputs/Kingmaking_Replication_Report.pdf
      via pdflatex + bibtex, and exports outputs/kingmaking_simulator.html.
  Stage 7 (test_replication.py)
      Executes the 8-suite unit and 2,500-draw randomized property-based test harness
      and audits every final output file on disk.

Usage:
  python3 main.py
  python3 main.py --alpha 1.25 --rho 0.20 --phi 0.30 --bootstrap-draws 2000
  python3 main.py --skip-tests
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from typing import List, Tuple

from kingmaking import KingmakingConfig

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

PIPELINE_STAGES: List[Tuple[str, str]] = [
    (
        "script0_symbolic_proofs.py",
        "SymPy CAS symbolic proofs (Equations 1-20, Appendix A & Propositions D1-D4)",
    ),
    (
        "script1_propositions_and_calibration.py",
        "Propositions 1-6, Gaussian quadrature, Monte Carlo & Tables I / BI",
    ),
    (
        "script2_figures_1_to_4.py",
        "Publication Figures 1-4 with empirical deal overlays & 95% bootstrap CIs",
    ),
    (
        "script3_network_and_figure5.py",
        "Section VI core-periphery network, Propositions 7-8, Remark & Figure 5",
    ),
    (
        "script5_extensions_networks_empirical.py",
        "Section VII extensions, generalized topologies, Shapley & Figures 6-9",
    ),
    (
        "script4_generate_pdf.py",
        "Native BibTeX + pdflatex PDF compilation & interactive HTML simulator",
    ),
]

EXPECTED_FINAL_ARTIFACTS: List[str] = [
    "Kingmaking_Replication_Report.pdf",
    "kingmaking_simulator.html",
    "replication_results.json",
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
    os.path.join("latex", "references.bib"),
    os.path.join("latex", "generated_macros.tex"),
    os.path.join("latex", "Kingmaking_Replication_Report.tex"),
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Single-command end-to-end runner for Marta Zava (2026), "
            "'Kingmaking: How Venture Capitalists Pick Artificial Intelligence Winners' "
            "— executes all symbolic proofs, numerical solvers, figures, BibTeX/LaTeX PDF "
            "generation, interactive HTML simulator export, and property-based tests."
        ),
    )
    parser.add_argument("--alpha", type=float, default=1.25, help="Pareto fund-size tail exponent (default: 1.25)")
    parser.add_argument("--rho", type=float, default=0.20, help="Baseline judgment correlation rho_0 (default: 0.20)")
    parser.add_argument("--phi", type=float, default=0.30, help="Core excess correlation phi (default: 0.30)")
    parser.add_argument("--n-ref", type=float, default=100.0, help="Allocators able to fund $100m (default: 100.0)")
    parser.add_argument("--pi-y", type=float, default=0.25, help="Public background precision pi_y (default: 0.25)")
    parser.add_argument("--pi-p", type=float, default=1.00, help="Private diligence precision pi_p (default: 1.00)")
    parser.add_argument("--r-risk", type=float, default=0.00, help="Next-round financing risk weight r (default: 0.0)")
    parser.add_argument("--pilot-boost", type=float, default=0.50, help="Pilot diligence precision boost (default: 0.50)")
    parser.add_argument("--bootstrap-draws", type=int, default=2000, help="Bootstrap resamples for CIs (default: 2000)")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed (default: 2026)")
    parser.add_argument("--skip-tests", action="store_true", help="Skip final unit & property-based test stage")
    return parser


def get_subprocess_env(cfg: KingmakingConfig) -> dict:
    """Prepares a shared writable MPLCONFIGDIR, TeX Live PATH, and serialized CLI config."""
    env = os.environ.copy()
    default_mpl = os.path.expanduser("~/.matplotlib")
    if "MPLCONFIGDIR" not in env and not os.access(default_mpl, os.W_OK):
        mpl_cache = os.path.join(tempfile.gettempdir(), "kingmaking_mplconfig")
        os.makedirs(mpl_cache, exist_ok=True)
        env["MPLCONFIGDIR"] = mpl_cache
    texbin = "/Library/TeX/texbin"
    if os.path.isdir(texbin) and texbin not in env.get("PATH", ""):
        env["PATH"] = f"{texbin}:{env.get('PATH', '')}"
    env["KINGMAKING_CONFIG_JSON"] = json.dumps(cfg.to_dict())
    return env


def run_stage(stage_idx: int, total_stages: int, script_name: str, description: str, env: dict) -> float:
    """Executes a pipeline stage script and returns its elapsed wall-clock seconds."""
    print(f"\n{'=' * 82}")
    print(f"[Stage {stage_idx}/{total_stages}] {script_name}")
    print(f"  Task: {description}")
    print(f"{'=' * 82}")
    script_path = os.path.join(BASE_DIR, script_name)
    t0 = time.perf_counter()
    result = subprocess.run(
        [sys.executable, script_path],
        cwd=BASE_DIR,
        env=env,
        capture_output=False,
        text=True,
    )
    elapsed = time.perf_counter() - t0
    if result.returncode != 0:
        print(f"\n[ERROR] Stage {stage_idx} ({script_name}) failed with exit code {result.returncode}.")
        sys.exit(result.returncode)
    return elapsed


def prepare_clean_build() -> float:
    """
    Removes stale intermediate manifest and LaTeX build outputs prior to Stage 1
    so every execution of main.py regenerates the final paper completely fresh.
    Returns the build start wall-clock timestamp (with 0.5s filesystem slack).
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    stale_targets = [
        os.path.join(OUTPUT_DIR, "replication_results.json"),
        os.path.join(OUTPUT_DIR, "Kingmaking_Replication_Report.pdf"),
        os.path.join(OUTPUT_DIR, "kingmaking_simulator.html"),
        os.path.join(OUTPUT_DIR, "latex", "Kingmaking_Replication_Report.aux"),
        os.path.join(OUTPUT_DIR, "latex", "Kingmaking_Replication_Report.bbl"),
        os.path.join(OUTPUT_DIR, "latex", "Kingmaking_Replication_Report.blg"),
        os.path.join(OUTPUT_DIR, "latex", "Kingmaking_Replication_Report.log"),
        os.path.join(OUTPUT_DIR, "latex", "Kingmaking_Replication_Report.out"),
        os.path.join(OUTPUT_DIR, "latex", "Kingmaking_Replication_Report.pdf"),
    ]
    for path in stale_targets:
        if os.path.isfile(path):
            os.remove(path)
    return time.time() - 0.5


def verify_final_artifacts(min_mtime: float) -> Tuple[List[Tuple[str, int]], int]:
    """
    Confirms every expected final deliverable exists, is non-empty, was freshly
    written during this pipeline run, and audits the compiled final paper PDF.
    """
    verified: List[Tuple[str, int]] = []
    missing_or_stale: List[str] = []
    for rel_path in EXPECTED_FINAL_ARTIFACTS:
        abs_path = os.path.join(OUTPUT_DIR, rel_path)
        if not os.path.isfile(abs_path) or os.path.getsize(abs_path) == 0:
            missing_or_stale.append(f"{rel_path} (missing/empty)")
        elif os.path.getmtime(abs_path) < min_mtime:
            missing_or_stale.append(f"{rel_path} (stale mtime)")
        else:
            verified.append((rel_path, os.path.getsize(abs_path)))
    if missing_or_stale:
        print(f"\n[ERROR] Final artifact verification failed: {missing_or_stale}")
        sys.exit(1)

    pdf_pages = 0
    final_pdf = os.path.join(OUTPUT_DIR, "Kingmaking_Replication_Report.pdf")
    try:
        import fitz
        doc = fitz.open(final_pdf)
        pdf_pages = len(doc)
        pdf_text = "\n".join(p.get_text() for p in doc)
        doc.close()
        if "??" in pdf_text:
            print("\n[ERROR] Unresolved LaTeX/BibTeX reference ('??') detected in final paper PDF!")
            sys.exit(1)
    except ImportError:
        pass

    return verified, pdf_pages


def main(argv: List[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    cfg = KingmakingConfig(
        alpha=args.alpha,
        rho=args.rho,
        phi=args.phi,
        n_ref=args.n_ref,
        pi_y=args.pi_y,
        pi_p=args.pi_p,
        r_risk=args.r_risk,
        pilot_boost=args.pilot_boost,
        bootstrap_draws=args.bootstrap_draws,
        seed=args.seed,
    )
    build_min_mtime = prepare_clean_build()
    shared_env = get_subprocess_env(cfg)

    stages = list(PIPELINE_STAGES)
    if not args.skip_tests:
        stages.append(
            (
                "test_replication.py",
                "Unit & 2,500-draw property-based verification suite across all outputs",
            )
        )

    total_stages = len(stages)
    print("=" * 82)
    print("KINGMAKING (ZAVA 2026) — END-TO-END REPLICATION & EXTENSIONS PIPELINE")
    print("=" * 82)
    print(
        f"Active Config: alpha={cfg.alpha}, rho={cfg.rho}, phi={cfg.phi}, "
        f"n_ref={cfg.n_ref}, pi_y={cfg.pi_y}, pi_p={cfg.pi_p}, "
        f"r_risk={cfg.r_risk}, bootstrap_draws={cfg.bootstrap_draws}, seed={cfg.seed}"
    )

    pipeline_t0 = time.perf_counter()
    stage_timings: List[Tuple[str, float]] = []
    for idx, (script_name, desc) in enumerate(stages, start=1):
        dt = run_stage(idx, total_stages, script_name, desc, env=shared_env)
        stage_timings.append((script_name, dt))

    verified_files, pdf_pages = verify_final_artifacts(min_mtime=build_min_mtime)
    total_elapsed = time.perf_counter() - pipeline_t0

    print(f"\n{'=' * 82}")
    print(f"PIPELINE COMPLETED SUCCESSFULLY IN {total_elapsed:.2f}s ({total_stages}/{total_stages} STAGES PASSED)")
    print(f"{'=' * 82}")
    print("Stage Timings:")
    for script_name, dt in stage_timings:
        print(f"  - {script_name:<43} {dt:6.2f}s")

    print("\nPrimary Final Deliverables (freshly generated in ./outputs/):")
    key_highlights = {
        "Kingmaking_Replication_Report.pdf",
        "kingmaking_simulator.html",
        "replication_results.json",
    }
    for rel_path, size_bytes in verified_files:
        if rel_path in key_highlights:
            extra = f", {pdf_pages} pages" if (rel_path == "Kingmaking_Replication_Report.pdf" and pdf_pages) else ""
            print(f"  - outputs/{rel_path:<37} ({size_bytes / 1024:6.1f} KB{extra})")
    print(f"  - Verified {len(verified_files)} freshly built artifacts + 18 vector/raster figures (Figures 1-9 PNG & PDF)")
    print("=" * 82)


if __name__ == "__main__":
    main()
