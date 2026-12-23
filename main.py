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
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import uuid
from typing import Dict, List, Tuple

from kingmaking import KingmakingConfig, ValidationError, require
from kingmaking.core import BUILD_LOCK_FILENAME, advisory_file_lock, load_results_manifest, save_results_manifest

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
    parser.add_argument("--pilot-boost", type=float, default=0.50, help="Fractional pilot precision boost Delta/pi_p (default: 0.50)")
    parser.add_argument("--psi-pilot", type=float, default=0.12, help="Pilot cost share psi in D4 real options (default: 0.12)")
    parser.add_argument("--lambda-race", type=float, default=0.25, help="Annual preemption arrival hazard in D2 (default: 0.25)")
    parser.add_argument("--sigma-v-scale", type=float, default=650.0, help="Payoff scale ($m/sigma_q) in D4 (default: 650.0)")
    parser.add_argument("--sigma-arch", type=float, default=600.0, help="Architectural payoff volatility ($m) in D4 (default: 600.0)")
    parser.add_argument("--delta-y-decay", type=float, default=0.25, help="Cohort pedigree obsolescence rate in D3 (default: 0.25)")
    parser.add_argument("--eta-spawn", type=float, default=0.14, help="Entrepreneurial spawning transmission in D3 (default: 0.14)")
    parser.add_argument("--pi-y0-spawn", type=float, default=0.15, help="Initial cohort pedigree precision in D3 (default: 0.15)")
    parser.add_argument("--theta-cat-bias", type=float, default=1.50, help="Category consensus bias (sigma_q units) (default: 1.50)")
    parser.add_argument("--alt-paradigm-edge", type=float, default=0.35, help="Alternative paradigm mean edge (sigma_q units) (default: 0.35)")
    parser.add_argument("--c-syndicate", type=float, default=5.0, help="Syndicate member count c (default: 5.0)")
    parser.add_argument("--gamma-syndicate", type=float, default=0.70, help="Syndicate ticket deployment fraction gamma (default: 0.70)")
    parser.add_argument("--pi-exec-signal", type=float, default=2.0, help="Pilot execution/architectural signal precision in D4 (default: 2.0)")
    parser.add_argument("--funding-boost-sigma", type=float, default=1.0, help="Ex-post compute boost (sigma_q units) in D3 (default: 1.0)")
    parser.add_argument("--core-bias-loading", type=float, default=1.00, help="Core allocator category-bias loading (default: 1.00)")
    parser.add_argument("--periph-bias-loading", type=float, default=0.15, help="Peripheral allocator category-bias loading (default: 0.15)")
    parser.add_argument("--bootstrap-draws", type=int, default=2000, help="Bootstrap resamples for CIs (default: 2000)")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed (default: 2026)")
    parser.add_argument(
        "--force-pdf-fallback",
        action="store_true",
        help="Force pure-Python Matplotlib PDF fallback instead of pdflatex + bibtex.",
    )
    parser.add_argument("--skip-tests", action="store_true", help="Skip final unit & property-based test stage")
    return parser


CANONICAL_TRACKED_REPO_FILES = [
    "requirements.txt",
    "main.py",
    "run_all.py",
    "script0_symbolic_proofs.py",
    "script1_propositions_and_calibration.py",
    "script2_figures_1_to_4.py",
    "script3_network_and_figure5.py",
    "script4_generate_pdf.py",
    "script5_extensions_networks_empirical.py",
    "test_replication.py",
    "kingmaking/__init__.py",
    "kingmaking/core.py",
    "kingmaking/quadrature.py",
    "kingmaking/networks.py",
    "kingmaking/extensions.py",
    "kingmaking/empirical.py",
    "kingmaking/plotting.py",
    "kingmaking/bibtex_db.py",
    "kingmaking/readme_diagrams.py",
    "kingmaking/simulator_template.html",
    "data/frontier_ai_rounds.csv",
    "data/nvca_observed_moments.csv",
    "data/nvca_synthetic_benchmarks.csv",
    "data/nvca_historical_brackets_2015_2025.csv",
]


def get_git_provenance(
    repo_dir: str = BASE_DIR,
    required_tracked_paths: Optional[List[str]] = None,
) -> dict:
    """
    Queries Git work-tree metadata when running inside a verified repository checkout,
    explicitly distinguishing:
      1. ``unavailable_no_git_metadata``: ``.git`` metadata or ``git`` binary absent.
      2. ``unavailable_unrelated_parent_git_repo``: archive extracted inside a subdirectory
         (including a gitignored subdirectory) of an unrelated parent Git repository.
      3. ``unavailable_untracked_source_tree``: Git repository at ``repo_dir`` does not track
         the expected canonical Kingmaking source/template/dataset files at ``HEAD``.
      4. ``verified_clean_source_checkout`` / ``modified_source_working_tree``: ``repo_dir``
         is the Git top-level root and all canonical files are tracked in ``HEAD``.
    """
    rev = "unavailable"
    git_available = False
    dirty: Optional[bool] = None
    source_dirty: Optional[bool] = None
    git_status_state = "unavailable_no_git_metadata"
    req_files = list(CANONICAL_TRACKED_REPO_FILES if required_tracked_paths is None else required_tracked_paths)
    tracked_source_paths = (
        list(req_files) + ["kingmaking", "data"]
        if required_tracked_paths is None
        else list(req_files)
    )
    try:
        toplevel = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=repo_dir,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if not toplevel:
            git_status_state = "unavailable_no_git_metadata"
        elif os.path.realpath(toplevel) != os.path.realpath(repo_dir):
            git_status_state = "unavailable_unrelated_parent_git_repo"
        else:
            out = subprocess.check_output(
                ["git", "rev-parse", "--short=12", "HEAD"],
                cwd=repo_dir,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            ls_tree = subprocess.check_output(
                ["git", "ls-tree", "-r", "--name-only", "HEAD"],
                cwd=repo_dir,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            tracked_in_head = {
                ln.strip().replace("\\", "/") for ln in ls_tree.splitlines() if ln.strip()
            }
            req_norm = {p.replace("\\", "/") for p in req_files}
            if not out or not req_norm.issubset(tracked_in_head):
                git_status_state = "unavailable_untracked_source_tree"
            else:
                rev = out
                git_available = True
                status = subprocess.check_output(
                    ["git", "status", "--porcelain"],
                    cwd=repo_dir,
                    stderr=subprocess.DEVNULL,
                    text=True,
                ).strip()
                dirty = bool(status)
                src_status = subprocess.check_output(
                    ["git", "status", "--porcelain", "--", *tracked_source_paths],
                    cwd=repo_dir,
                    stderr=subprocess.DEVNULL,
                    text=True,
                ).strip()
                source_dirty = bool(src_status)
                git_status_state = (
                    "verified_clean_source_checkout"
                    if not source_dirty
                    else "modified_source_working_tree"
                )
    except Exception:
        git_available = False
        rev = "unavailable"
        dirty = None
        source_dirty = None
        git_status_state = "unavailable_no_git_metadata"
    return {
        "git_available": git_available,
        "git_revision": rev,
        "git_dirty": dirty,
        "source_git_dirty": source_dirty,
        "git_status_state": git_status_state,
        "provenance_scheme": "sha256_source_and_dataset_merkle_digest",
    }


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_normalized_text_file(path: str) -> str:
    """Computes UTF-8 LF-normalized SHA-256 so cross-OS checkouts share an identical source digest."""
    with open(path, "rb") as f:
        raw = f.read().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def compute_source_code_provenance() -> dict:
    """
    Computes a deterministic archival digest of all repository source files (independent of
    generated ``outputs/`` and invariant to embedded JSON manifest updates in ``simulator_template.html``),
    so published artifacts carry verifiable code provenance even when built prior to ``git commit``.
    """
    rel_paths = [
        "requirements.txt",
        "main.py",
        "run_all.py",
        "script0_symbolic_proofs.py",
        "script1_propositions_and_calibration.py",
        "script2_figures_1_to_4.py",
        "script3_network_and_figure5.py",
        "script4_generate_pdf.py",
        "script5_extensions_networks_empirical.py",
        "test_replication.py",
    ]
    pkg_dir = os.path.join(BASE_DIR, "kingmaking")
    for fn in sorted(os.listdir(pkg_dir)):
        if fn.endswith(".py"):
            rel_paths.append(os.path.join("kingmaking", fn).replace("\\", "/"))
    rel_paths = sorted(rel_paths)

    per_file: Dict[str, str] = {}
    tree_hasher = hashlib.sha256()
    for rp in rel_paths:
        full_p = os.path.join(BASE_DIR, rp)
        if os.path.isfile(full_p):
            digest = _sha256_normalized_text_file(full_p)
            per_file[rp] = digest
            tree_hasher.update(f"{rp}:{digest}\n".encode("utf-8"))

    tpl_path = os.path.join(BASE_DIR, "kingmaking", "simulator_template.html")
    tpl_code_sha = "missing"
    if os.path.isfile(tpl_path):
        with open(tpl_path, "r", encoding="utf-8") as tf:
            tpl_txt = tf.read().replace("\r\n", "\n")
        # Normalize both embedded JSON manifest and synced default slider attributes so template code digest
        # reflects pure UI/JS logic and stays invariant across baseline/scenario builds.
        tpl_norm = re.sub(
            r"/\*__MANIFEST_START__\*/[\s\S]*?/\*__MANIFEST_END__\*/",
            "/*__MANIFEST_START__*//*__MANIFEST_END__*/",
            tpl_txt,
            count=1,
        )
        tpl_norm = re.sub(
            r'(<input\s+id="sl-[^"]+"\s+type="range"\s+)min="[^"]*"\s+max="[^"]*"\s+step="[^"]*"\s+value="[^"]*"',
            r'\1min="" max="" step="" value=""',
            tpl_norm,
        )
        tpl_norm = re.sub(
            r'(<span\s+id="val-[^"]+"\s+class="slider-readout">)[^<]*(</span>)',
            r"\1\2",
            tpl_norm,
        )
        tpl_code_sha = hashlib.sha256(tpl_norm.encode("utf-8")).hexdigest()
        tree_hasher.update(f"kingmaking/simulator_template.html(code):{tpl_code_sha}\n".encode("utf-8"))

    return {
        "source_tree_sha256": tree_hasher.hexdigest(),
        "simulator_template_code_sha256": tpl_code_sha,
        "source_file_sha256": per_file,
    }


def get_environment_provenance() -> dict:
    import matplotlib
    import numpy
    import pandas
    import scipy
    import sympy

    try:
        import fitz
        pymupdf_ver = getattr(fitz, "__version__", "installed")
    except ImportError:
        pymupdf_ver = "missing"

    src_prov = compute_source_code_provenance()
    return {
        "python_version": platform.python_version(),
        "packages": {
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "pandas": pandas.__version__,
            "matplotlib": matplotlib.__version__,
            "sympy": sympy.__version__,
            "PyMuPDF": str(pymupdf_ver),
        },
        "dataset_sha256": {
            "frontier_ai_rounds.csv": _sha256_file(os.path.join(BASE_DIR, "data", "frontier_ai_rounds.csv")),
            "nvca_observed_moments.csv": _sha256_file(os.path.join(BASE_DIR, "data", "nvca_observed_moments.csv")),
            "nvca_synthetic_benchmarks.csv": _sha256_file(
                os.path.join(BASE_DIR, "data", "nvca_synthetic_benchmarks.csv")
            ),
            "nvca_historical_brackets_2015_2025.csv": _sha256_file(
                os.path.join(BASE_DIR, "data", "nvca_historical_brackets_2015_2025.csv")
            ),
        },
        "source_tree_sha256": src_prov["source_tree_sha256"],
        "simulator_template_code_sha256": src_prov["simulator_template_code_sha256"],
        "source_file_sha256": src_prov["source_file_sha256"],
    }


def get_subprocess_env(cfg: KingmakingConfig, run_id: str, force_pdf_fallback: bool = False) -> dict:
    """Prepares a shared writable MPLCONFIGDIR, TeX Live PATH, build lock token, and serialized CLI config."""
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
    env["KINGMAKING_BUILD_LOCK_HELD"] = run_id
    env["KINGMAKING_RUN_ID"] = run_id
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


def prepare_clean_build(cfg: KingmakingConfig, run_id: str, force_pdf_fallback: bool = False) -> float:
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
    git_info = get_git_provenance()
    env_info = get_environment_provenance()
    save_results_manifest(
        {
            "run_id": run_id,
            "config_fingerprint": cfg.fingerprint,
            "mode": cfg.mode,
            "is_paper_baseline": cfg.is_paper_baseline,
            "is_paper_model_params": cfg.is_paper_model_params,
            "is_exact_replication_seed": cfg.is_exact_replication_seed,
            "active_config": cfg.to_dict(),
            "provenance": {
                "run_id": run_id,
                "config_fingerprint": cfg.fingerprint,
                "provenance_scheme": git_info["provenance_scheme"],
                "git_available": git_info["git_available"],
                "git_revision": git_info["git_revision"],
                "git_dirty": git_info["git_dirty"],
                "source_git_dirty": git_info["source_git_dirty"],
                "git_status_state": git_info["git_status_state"],
                "python_version": env_info["python_version"],
                "packages": env_info["packages"],
                "dataset_sha256": env_info["dataset_sha256"],
                "source_tree_sha256": env_info["source_tree_sha256"],
                "simulator_template_code_sha256": env_info["simulator_template_code_sha256"],
                "source_file_sha256": env_info["source_file_sha256"],
                "optimized_bytecode": not __debug__,
                "force_pdf_fallback": bool(force_pdf_fallback),
            },
        },
        expected_config=cfg,
        allow_config_replace=True,
    )
    return min_mtime


def verify_artifact_provenance_integrity(manifest: dict) -> dict:
    """
    Verifies that every SHA-256 source-code and dataset digest recorded in ``manifest['provenance']``
    matches the live repository source files and CSV datasets byte-for-byte, guaranteeing self-verifying
    archival provenance independent of whether artifacts were built prior to ``git commit``.
    """
    prov = manifest.get("provenance", {})
    live_env = get_environment_provenance()
    require(
        prov.get("source_tree_sha256") == live_env["source_tree_sha256"],
        f"Source-tree SHA-256 drift detected: manifest={prov.get('source_tree_sha256')} vs live={live_env['source_tree_sha256']}.",
    )
    require(
        prov.get("simulator_template_code_sha256") == live_env["simulator_template_code_sha256"],
        "Simulator template code SHA-256 drift detected between manifest and kingmaking/simulator_template.html.",
    )
    require(
        prov.get("source_file_sha256") == live_env["source_file_sha256"],
        "Per-file source SHA-256 mismatch between manifest and repository Python files.",
    )
    require(
        prov.get("dataset_sha256") == live_env["dataset_sha256"],
        "Dataset SHA-256 mismatch between manifest and data/*.csv files.",
    )
    return {
        "verified": True,
        "source_tree_sha256": live_env["source_tree_sha256"],
        "n_source_files_verified": len(live_env["source_file_sha256"]) + 1,
        "n_datasets_verified": len(live_env["dataset_sha256"]),
    }


def verify_final_artifacts(min_mtime: float, cfg: KingmakingConfig, run_id: str) -> Tuple[List[Tuple[str, int]], int, str]:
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
    verify_artifact_provenance_integrity(manifest)
    require(
        manifest.get("active_config") == cfg.to_dict(),
        f"Manifest active_config {manifest.get('active_config')} does not match requested config {cfg.to_dict()}.",
    )
    require(
        manifest.get("config_fingerprint") == cfg.fingerprint,
        f"Manifest config_fingerprint {manifest.get('config_fingerprint')} != {cfg.fingerprint}.",
    )
    require(
        manifest.get("run_id") == run_id,
        f"Manifest run_id {manifest.get('run_id')} != expected {run_id}.",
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
    pdf_keywords = str((doc.metadata or {}).get("keywords") or "")
    doc.close()

    if pdf_mode == "latex":
        require(pdf_pages >= 28, f"Expected >= 28 pages in native LaTeX report, got {pdf_pages}.")
        require("??" not in pdf_text, "Unresolved LaTeX/BibTeX reference ('??') detected in final paper PDF!")
    else:
        require(pdf_pages >= 2, f"Expected >= 2 pages in Matplotlib fallback report, got {pdf_pages}.")
        require("Kingmaking" in pdf_text, "Fallback PDF missing expected 'Kingmaking' title text.")

    # Cross-artifact provenance verification across JSON, HTML simulator, and compiled PDF metadata
    prov_m: Dict[str, object] = manifest.get("provenance", {})  # type: ignore[assignment]
    for req_p_key in ("source_tree_sha256", "git_available", "source_git_dirty", "git_status_state"):
        require(
            f"{req_p_key}=" in pdf_keywords,
            f"Compiled PDF metadata missing required provenance token '{req_p_key}=': {pdf_keywords!r}",
        )
    sim_out_path = os.path.join(OUTPUT_DIR, "kingmaking_simulator.html")
    with open(sim_out_path, "r", encoding="utf-8") as sim_f:
        sim_txt = sim_f.read()
    m_match = re.search(r"/\*__MANIFEST_START__\*/([\s\S]*?)/\*__MANIFEST_END__\*/", sim_txt)
    require(m_match is not None, "outputs/kingmaking_simulator.html missing embedded JSON manifest markers.")
    sim_prov = json.loads(m_match.group(1)).get("provenance", {}) if m_match is not None else {}
    for req_p_key in (
        "source_tree_sha256",
        "simulator_template_code_sha256",
        "dataset_sha256",
        "git_available",
        "git_revision",
        "source_git_dirty",
        "git_status_state",
    ):
        require(
            req_p_key in sim_prov,
            f"outputs/kingmaking_simulator.html MANIFEST.provenance missing required field '{req_p_key}'.",
        )
    if min_mtime > 0.0:
        for req_p_key in ("source_tree_sha256", "git_available", "git_revision", "source_git_dirty", "git_status_state"):
            require(
                sim_prov.get(req_p_key) == prov_m.get(req_p_key),
                f"Simulator provenance mismatch on '{req_p_key}': {sim_prov.get(req_p_key)!r} != {prov_m.get(req_p_key)!r}",
            )
        exp_kw_tokens = (
            f"source_tree_sha256={prov_m.get('source_tree_sha256')}",
            f"git_available={'true' if prov_m.get('git_available') else 'false'}",
            f"git_status_state={prov_m.get('git_status_state')}",
        )
        for tok_kw in exp_kw_tokens:
            require(
                tok_kw in pdf_keywords,
                f"Compiled PDF metadata mismatch ({tok_kw!r} not in {pdf_keywords!r}).",
            )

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
            psi_pilot=args.psi_pilot,
            lambda_race=args.lambda_race,
            sigma_V_scale=args.sigma_v_scale,
            sigma_arch=args.sigma_arch,
            delta_y_decay=args.delta_y_decay,
            eta_spawn=args.eta_spawn,
            pi_y0_spawn=args.pi_y0_spawn,
            theta_cat_bias=args.theta_cat_bias,
            alt_paradigm_edge=args.alt_paradigm_edge,
            c_syndicate=args.c_syndicate,
            gamma_syndicate=args.gamma_syndicate,
            pi_exec_signal=args.pi_exec_signal,
            funding_boost_sigma=args.funding_boost_sigma,
            core_bias_loading=args.core_bias_loading,
            periph_bias_loading=args.periph_bias_loading,
            bootstrap_draws=args.bootstrap_draws,
            seed=args.seed,
        )
    except ValidationError as exc:
        print(f"[CONFIG ERROR] {exc}", file=sys.stderr)
        sys.exit(2)

    build_lock_path = os.path.join(OUTPUT_DIR, BUILD_LOCK_FILENAME)
    run_id = uuid.uuid4().hex[:12]
    lock_acquired = False
    try:
        with advisory_file_lock(build_lock_path, blocking=False):
            lock_acquired = True
            build_min_mtime = prepare_clean_build(cfg, run_id=run_id, force_pdf_fallback=args.force_pdf_fallback)
            shared_env = get_subprocess_env(cfg, run_id=run_id, force_pdf_fallback=args.force_pdf_fallback)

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

            verified_files, pdf_pages, pdf_mode = verify_final_artifacts(
                min_mtime=build_min_mtime,
                cfg=cfg,
                run_id=run_id,
            )
            total_elapsed = time.perf_counter() - pipeline_t0
    except ValidationError as exc:
        if not lock_acquired:
            print(f"[CONCURRENCY ERROR] {exc}", file=sys.stderr)
            sys.exit(3)
        print(f"[VERIFICATION ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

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
