"""
Master Parameterized CLI & Runner Script for Kingmaking Paper Replication + Extensions
Executes:
  0. SymPy symbolic proofs (Equations 1-16, Appendix A proofs, Propositions D1-D4)
  1. Numerical proposition verifications, quadrature, Monte Carlo & Tables I, BI
  2. Publication Figures 1-4 (with empirical deal markers & 95% bootstrap CIs)
  3. Section VI network verifications & Figure 5
  4. Formalized Section VII extensions, network topologies, Shapley & Figures 6-9
  5. Native BibTeX + pdflatex automated compilation of Kingmaking_Replication_Report.pdf
  6. Comprehensive unit & property-based parameter-grid test suite

Usage examples:
  python3 run_all.py
  python3 run_all.py --alpha 1.25 --rho 0.20 --r-risk 0.0 --pilot-boost 0.50
  python3 run_all.py --bootstrap-draws 1000 --skip-tests
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

from kingmaking import KingmakingConfig

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run full symbolic, numerical, network, empirical & LaTeX replication of Zava (2026)."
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
    parser.add_argument("--skip-tests", action="store_true", help="Skip final unit/property test execution")
    return parser.parse_args()


def get_subprocess_env(cfg: KingmakingConfig) -> dict:
    """Ensures a shared writable MPLCONFIGDIR, TeX Live PATH, and serialized CLI config."""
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


def run_script(script_name: str, env: dict) -> None:
    print(f"\n{'=' * 78}")
    print(f"Running: {script_name}")
    print(f"{'=' * 78}")
    script_path = os.path.join(BASE_DIR, script_name)
    result = subprocess.run(
        [sys.executable, script_path], cwd=BASE_DIR, env=env, capture_output=False, text=True
    )
    if result.returncode != 0:
        print(f"Error executing {script_name} (exit code {result.returncode})")
        sys.exit(result.returncode)


def main() -> None:
    args = parse_args()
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
    shared_env = get_subprocess_env(cfg)
    print("Starting full replication + formalized extensions pipeline for Zava (November 2026)...")
    print(f"Configuration: alpha={cfg.alpha}, rho={cfg.rho}, phi={cfg.phi}, n_ref={cfg.n_ref}, boot={cfg.bootstrap_draws}")

    run_script("script0_symbolic_proofs.py", env=shared_env)
    run_script("script1_propositions_and_calibration.py", env=shared_env)
    run_script("script2_figures_1_to_4.py", env=shared_env)
    run_script("script3_network_and_figure5.py", env=shared_env)
    run_script("script5_extensions_networks_empirical.py", env=shared_env)
    run_script("script4_generate_pdf.py", env=shared_env)
    if not args.skip_tests:
        run_script("test_replication.py", env=shared_env)

    print(f"\n{'=' * 78}")
    print("Complete replication, extensions, BibTeX PDF compilation & test suite succeeded!")
    print("Outputs in ./outputs/:")
    print("  - Kingmaking_Replication_Report.pdf (Equations 1-20, Appendices A-D, Figures 1-9, BibTeX)")
    print("  - kingmaking_simulator.html (Standalone interactive HTML explorer)")
    print("  - latex/references.bib, generated_macros.tex, table_*.tex")
    print("  - Figures 1-9 (300-DPI PNG + Type-42 vector PDF) and Tables I, BI, D* (CSV)")
    print(f"{'=' * 78}")


if __name__ == "__main__":
    main()
