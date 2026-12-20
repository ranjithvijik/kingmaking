#!/usr/bin/env python3
"""
Single Master Entry-Point for the Kingmaking (Zava 2026) Replication & Extensions Suite.

Supports two explicit execution modes:
  - ``--mode replicate`` (default): Enforces immutable paper baseline parameters so all
    propositions, tables, figures, extensions, and PDF outputs form a strict, unmodified
    replication of Zava (2026). Rejects non-baseline parameter overrides before touching outputs.
  - ``--mode scenario``: Propagates user-specified CLI parameters consistently across
    every computational, empirical, network, figure, PDF, and simulator stage, recording full
    scenario provenance in ``outputs/replication_results.json`` and report headers.

Usage:
  python3 main.py
  python3 main.py --mode scenario --alpha 1.35 --rho 0.25 --phi 0.25 --r-risk 0.20 --pilot-boost 0.60
  python3 main.py --force-pdf-fallback
  python3 main.py --skip-tests
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Tuple

from kingmaking import KingmakingConfig, ValidationError, require
from kingmaking.core import load_results_manifest, save_results_manifest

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
        "Publication Figures 1-4 with empirical deal overlays & frontier sensitivity bands",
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
        "BibTeX + pdflatex PDF compilation (or explicit fallback) & HTML simulator",
    ),
]

FIGURE_STEMS: List[str] = [
    "figure1_kingmaker_set",
    "figure2_what_kingmakers_know",
    "figure3_why_kingmakers_think_alike",
    "figure4_evidence_vs_headcount",
    "figure5_kingmakers_in_network",
    "figure6_prices_and_speed_race",
    "figure7_spawning_and_real_options",
    "figure8_topologies_and_category_bias",
    "figure9_empirical_nvca_and_deals",
]

EXPECTED_FINAL_ARTIFACTS: List[str] = (
    [
        "Kingmaking_Replication_Report.pdf",
        "kingmaking_simulator.html",
        "replication_results.json",
        "table1_calibration.csv",
        "table_BI_thresholds.csv",
        "table_D_frontier_deals_annotated.csv",
        "table_D_nvca_bootstrap_2015_2026.csv",
        "table_D_network_topologies.csv",
        "table_D_shapley_attribution.csv",
    ]
    + [f"{stem}.pdf" for stem in FIGURE_STEMS]
    + [f"{stem}.png" for stem in FIGURE_STEMS]
    + [
        os.path.join("latex", "references.bib"),
        os.path.join("latex", "generated_macros.tex"),
        os.path.join("latex", "Kingmaking_Replication_Report.tex"),
    ]
)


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
    parser.add_argument(
        "--mode",
        choices=("replicate", "scenario"),
        default="replicate",
        help="Execution contract: 'replicate' enforces immutable paper baseline; 'scenario' propagates custom flags.",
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
    parser.add_argument(
        "--force-pdf-fallback",
        action="store_true",
        help="Force pure-Python Matplotlib PDF fallback instead of pdflatex + bibtex.",
    )
    parser.add_argument("--skip-tests", action="store_true", help="Skip final unit & property-based test stage")
    return parser


def get_git_revision() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=BASE_DIR,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def get_subprocess_env(cfg: KingmakingConfig, force_pdf_fallback: bool = False) -> dict:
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
    if force_pdf_fallback:
        env["KINGMAKING_FORCE_PDF_FALLBACK"] = "1"
    else:
        env.pop("KINGMAKING_FORCE_PDF_FALLBACK", None)
    return env


def run_stage(stage_idx: int, total_stages: int, script_name: str, description: str, env: dict) -> float:
    """Executes a pipeline stage script and returns its elapsed wall-clock seconds."""
    print(f"\n{'=' * 82}")
    print(f"[Stage {stage_idx}/{total_stages}] {script_name}")
    print(f"  Task: {description}")
    print(f"{'=' * 82}")
    script_path = os.path.join(BASE_DIR, script_name)
    t0 = time.perf_counter()
    cmd = [sys.executable]
    if not __debug__:
        cmd.append("-O")
    cmd.append(script_path)
    result = subprocess.run(
        cmd,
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


def prepare_clean_build(cfg: KingmakingConfig, force_pdf_fallback: bool = False) -> float:
    """Removes stale intermediate manifest and LaTeX build outputs AFTER config validation."""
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

    min_mtime = time.time() - 0.5
    save_results_manifest({
        "mode": cfg.mode,
        "is_paper_baseline": cfg.is_paper_baseline,
        "active_config": cfg.to_dict(),
        "provenance": {
            "git_revision": get_git_revision(),
            "python_version": platform.python_version(),
            "optimized_bytecode": not __debug__,
            "force_pdf_fallback": bool(force_pdf_fallback),
        },
    })
    return min_mtime


def verify_final_artifacts(min_mtime: float, cfg: KingmakingConfig) -> Tuple[List[Tuple[str, int]], int, str]:
    """Confirms every expected PDF, PNG, CSV, HTML, and JSON deliverable exists, is fresh, and passes PDF audit."""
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

    manifest = load_results_manifest()
    require(
        manifest.get("active_config") == cfg.to_dict(),
        f"Manifest active_config {manifest.get('active_config')} does not match requested config {cfg.to_dict()}.",
    )
    build_meta: Dict[str, object] = manifest.get("build_metadata", {})  # type: ignore[assignment]
    pdf_mode = str(build_meta.get("pdf_build_mode", "unknown"))
    require(
        pdf_mode in ("latex", "fallback"),
        f"Invalid or missing build_metadata.pdf_build_mode in replication_results.json: {pdf_mode!r}",
    )

    if pdf_mode == "latex":
        bbl_path = os.path.join(OUTPUT_DIR, "latex", "Kingmaking_Replication_Report.bbl")
        require(
            os.path.isfile(bbl_path) and os.path.getsize(bbl_path) > 100 and os.path.getmtime(bbl_path) >= min_mtime,
            "Native LaTeX mode reported, but fresh BibTeX .bbl output is missing.",
        )

    try:
        import fitz
    except ImportError as exc:
        raise ValidationError(
            "PyMuPDF ('fitz') is required for PDF integrity verification. Install pinned dependencies via "
            "'pip install -r requirements.txt'."
        ) from exc

    final_pdf = os.path.join(OUTPUT_DIR, "Kingmaking_Replication_Report.pdf")
    doc = fitz.open(final_pdf)
    pdf_pages = len(doc)
    pdf_text = "\n".join(p.get_text() for p in doc)
    doc.close()

    if pdf_mode == "latex":
        require(pdf_pages >= 28, f"Expected >= 28 pages in native LaTeX report, got {pdf_pages}.")
        require("??" not in pdf_text, "Unresolved LaTeX/BibTeX reference ('??') detected in final paper PDF!")
    else:
        require(pdf_pages >= 2, f"Expected >= 2 pages in Matplotlib fallback report, got {pdf_pages}.")
        require("Kingmaking" in pdf_text, "Fallback PDF missing expected 'Kingmaking' title text.")

    return verified, pdf_pages, pdf_mode


def main(argv: List[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    try:
        cfg = KingmakingConfig(
            mode=args.mode,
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
    except ValidationError as exc:
        print(f"[CONFIG ERROR] {exc}", file=sys.stderr)
        sys.exit(2)

    build_min_mtime = prepare_clean_build(cfg, force_pdf_fallback=args.force_pdf_fallback)
    shared_env = get_subprocess_env(cfg, force_pdf_fallback=args.force_pdf_fallback)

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
        f"Mode: {cfg.mode.upper()} | Active Config: alpha={cfg.alpha}, rho={cfg.rho}, phi={cfg.phi}, "
        f"n_ref={cfg.n_ref}, pi_y={cfg.pi_y}, pi_p={cfg.pi_p}, r_risk={cfg.r_risk}, "
        f"pilot_boost={cfg.pilot_boost}, bootstrap_draws={cfg.bootstrap_draws}, seed={cfg.seed}"
    )

    pipeline_t0 = time.perf_counter()
    stage_timings: List[Tuple[str, float]] = []
    for idx, (script_name, desc) in enumerate(stages, start=1):
        dt = run_stage(idx, total_stages, script_name, desc, env=shared_env)
        stage_timings.append((script_name, dt))

    verified_files, pdf_pages, pdf_mode = verify_final_artifacts(min_mtime=build_min_mtime, cfg=cfg)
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
            extra = (
                f", {pdf_pages} pages [{pdf_mode}]"
                if rel_path == "Kingmaking_Replication_Report.pdf"
                else ""
            )
            print(f"  - outputs/{rel_path:<37} ({size_bytes / 1024:6.1f} KB{extra})")
    print(
        f"  - Verified {len(verified_files)} freshly built artifacts "
        f"(including all 9 vector PDFs + 9 raster PNGs for Figures 1-9)"
    )
    print("=" * 82)


if __name__ == "__main__":
    main()
