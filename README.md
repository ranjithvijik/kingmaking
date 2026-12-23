# Kingmaking: Venture Capital AI Winner Selection — Replication & Extensions Suite

Complete symbolic (`SymPy`), numerical, network, empirical, BibTeX-to-PDF, and interactive HTML replication and extension suite for:

> **Marta Zava (November 2026)**, *"Kingmaking: How Venture Capitalists Pick Artificial Intelligence Winners"*, SDA Bocconi School of Management (`JEL: D83, G24, L26, O31, O33`).

---

## Table of Contents

1. [Overview & Core Economic Mechanism](#1-overview--core-economic-mechanism)
2. [Single-Command Quick Start (`main.py` / `run_all.py`)](#2-single-command-quick-start-mainpy--run_allpy)
3. [End-to-End Execution Process Flow](#3-end-to-end-execution-process-flow)
4. [Codebase Architecture & File Interactions](#4-codebase-architecture--file-interactions)
5. [Shared State Bus & Automated Code-to-PDF Sequence](#5-shared-state-bus--automated-code-to-pdf-sequence)
6. [File-by-File Interaction & Dataflow Reference](#6-file-by-file-interaction--dataflow-reference)
7. [Paper-to-Code Mathematical Mapping & Key Results](#7-paper-to-code-mathematical-mapping--key-results)
8. [Kingmaking Interactive Simulator — User Guide & Test Suite](#8-kingmaking-interactive-simulator--user-guide--test-suite)
9. [Complete Repository Layout & Output Catalog](#9-complete-repository-layout--output-catalog)

---

## 1. Overview & Core Economic Mechanism

Frontier artificial intelligence ventures require hundreds of millions to billions of dollars ($F$) before shipping a commercial product (`Section I`). Because venture fund sizes follow a heavy-tailed Pareto law with exponent $\alpha > 1$, raising experiment cost $F$ shrinks the pool of investors able to lead or anchor a round as $n(F) \propto F^{-\alpha}$ (`Proposition 1`). When investors' pre-product judgments share pairwise correlation $\rho > 0$—driven by observable founder pedigree (`Section IV`) and beauty-contest coordination on next-round financing risk $r$ (`Proposition 4`)—the market's **effective independent judgments** satisfy:

$$
n_{\mathrm{eff}}(F) = \frac{n(F)}{1 + (n(F) - 1)\rho} < \frac{1}{\rho}
$$

Once $F$ crosses the critical threshold $F^{\ast}(\alpha, \rho)$, every 1% rise in compute/experiment cost destroys independent market scrutiny at an accelerating rate (`Proposition 3`), concentrating winner selection inside a tightly correlated core of venture and strategic cloud allocators (`Propositions 7–8`). Throughout the report and empirical extensions (`Section VIII`, `Appendix D.D`), $F^{\ast}(\alpha, \rho)$ is interpreted as a **structural model-implied calibration benchmark**—illustrating how heavy-tailed fund sizes interact with correlated pre-product signals—rather than an econometrically identified causal discontinuity in observed deal outcomes, distinguishing gross round proceeds from irreducible experiment cost and solo-check scarcity $\Pr(N=0)$ from syndicated financing feasibility.

### Five Pillars of This Package

1. **Exact Symbolic & Numerical Paper Replication (`Sections I–VIII`, `Appendices A–C`):**
   - `SymPy` computer-algebra derivations of **Equations `(1)`–`(16)`** and all **12 Appendix A proofs** (plus **Equations `(17)`–`(20)` / Propositions `D1–D4`**) to zero algebraic residual ([script0_symbolic_proofs.py](script0_symbolic_proofs.py)).
   - 1D/2D Gauss–Hermite, Gauss–Legendre, and order-statistic quadrature cross-checked against 100,000–200,000 Monte Carlo draws ([kingmaking/quadrature.py](kingmaking/quadrature.py)), replicating **Table I**, **Table BI**, and **Figures 1–5** identically.
2. **Formalized Section VII Theoretical Extensions (`Appendix D`, `Propositions D1–D4`, `Equations 17–20`, `Figures 6–7`):**
   - **Equilibrium Pre-Product Valuations (`Proposition D1`):** $n(F)$-bidder Milgrom–Weber common-value auction quantifying winner's-curse bid shading and public-pedigree price variance share.
   - **Speed vs. Evidence Preemption Race (`Proposition D2`):** Fudenberg–Tirole Poisson preemption hazard yielding the closed-form maximum tolerable pilot duration $\tau^{\ast}(\Delta, r, n)$.
   - **Dynamic Entrepreneurial Spawning (`Proposition D3`):** Multi-cohort pedigree recursion $\pi_{y,t+1}$ converging to closed-form steady state $\pi_y^{\ast}$ alongside $+1\sigma_q$ compute-boost self-fulfilling effects.
   - **Staged Pilot-to-Scale Real Options (`Proposition D4`):** Exact Bachelier abandonment put option decomposition comparing staged $\psi F + (1-\psi)F$ financing against upfront $F$ commitment.
3. **Generalized Co-Investment Topologies, Exact 24-Node Shapley Attribution & Category Bias (`Figure 8`, `Tables DI–DII`):**
   - Evaluates 100-allocator peeling across **Core-Periphery**, **Bubna–Das–Prabhala Multi-Community Cliques**, **Barabási–Albert Scale-Free Graphs**, and **FTC Strategic Cloud Hub-and-Spoke Networks**, comparing exact $2^{n}$ ($n \in \lbrace 10, 12, 13 \rbrace$), exact 25,344-composition 24-node block-symmetry (`exact_symmetric_shapley_neff()`, with Šidák simultaneous 95% family-wise bands and $0.5\times\text{--}1.5\times$ structural $(\rho_0,\phi)$ bands), and adaptive incremental-Schur permutation **Shapley values** $\psi_i^{\mathrm{Shapley}}$ against marginal removal loss $\Delta_i = g_i^2 / [R^{-1}] _ {ii}$ (`Equation 16`).
4. **Empirical Calibration, 2015–2025 Distributional Validation, Availability Envelope & Parameter Substantiation (`Figure 9`, `Tables DIII–DVI`):**
   - Overlays 15 verified single-round 2023–2025 frontier pre-product AI financings (quarantining 2 combined/cumulative multi-round announcements—World Labs' `$230m` stealth total and Poolside's `$126m` combined seed—from single-round statistics and Figures 1, 2, 5, and 9b, applying a mandatory 4-level `technical_evidence_status` with strict calendar-date, composite-key, and chronological consistency validation across press announcements, SEC Form D EDGAR filings [Essential AI Oct 30, 2023 `+9.71%` above its `$51.50m` initial Form D offering, potentially consistent with subsequent closings and 17 CFR § 230.503(a)(3)(ii) exceptions with full initial-close median invariance; Magic Feb 12, 2024 & Mar 29, 2024], Sakana AI `~JPY 30bn` FX conventions [`$214.0m` Bloomberg baseline vs. `$211.61m` Sep 17, 2024 Fed `DEXJPUS = 141.77` spot and `~$200.0m` company blog, preserving full-sample `$220.0m` and strict pre-tech `$166.5m` medians], and prior technical disclosures [Magic June 6, 2023 `LTM-1`; Sakana AI Mar 19, 2024 `arXiv:2403.13187`], separating 10 strict pre-technical-evidence rounds across 8 companies [median `$166.5m`], 1 round with reported private partner testing, 2 rounds following a public trained-model announcement, and 2 pre-commercial rounds following public papers/demos, and withholding mixed-convertible or unresolved valuations) with 17/17 open-access **HTTP 200** RFC-validated `https://` source URLs ([data/frontier_ai_rounds.csv](data/frontier_ai_rounds.csv)), pairs official 2015–2025 NVCA 2026 Yearbook fund counts ($N_{2021}=1,621$, $N_{2025}=585$) and commitment totals with versioned cell-guarded observed moments ([data/nvca_observed_moments.csv](data/nvca_observed_moments.csv)) vs. synthetic historical share benchmarks ([data/nvca_synthetic_benchmarks.csv](data/nvca_synthetic_benchmarks.csv)), excludes the unit-mismatched Q1 2026 firm-over-fund ratio ($\tilde{\alpha} _ {\mathrm{FS}} \le 1$) from structural finite-mean calibration, runs a formal per-draw refitted pooled null test ($H_0\colon \alpha_{2021}=\alpha_{2025}=1.370$, one-sided jump $p=0.136$, refitted omnibus $p=0.245$, calibrated joint $p=0.205$, with mechanical contraction $N\colon 1,621 \to 585$ explaining `33.3%` of the `+19.9 pp` jump) alongside 11-year chronologically sorted `2015–2025` mega-fund dollar concentration trends (funds $\ge$ \$1bn: Kendall's $\tau=0.491, p=0.041$), benchmarks **four parametric families** across all six disjoint 2025 NVCA brackets (`Weibull` $D_{\mathrm{KL}}=0.0053$, `Lognormal` $0.0149$, `Upper-Truncated Pareto` at $K_{\max} =$ \$4.6bn with $D_{\mathrm{KL}}=0.0627$, `Unbounded Pareto` $0.1811$), across all **10 historical `2015–2024` vintages** (`Weibull` lowest mean 6-bracket $D_{\mathrm{KL}}=0.0239$ in `9/10` vintages and capital-share MAE `4.91 pp`, `Upper-Truncated Pareto` lowest median MAE `$3.86m`, and `35 of 40` pairwise Lognormal-vs-Pareto wins in [data/nvca_historical_brackets_2015_2025.csv](data/nvca_historical_brackets_2015_2025.csv)), and in an **out-of-sample `2021 -> 2022–2025` forward forecast** frozen strictly on 2021 moments (`Weibull` lowest median MAE `$4.20m`, capital-share MAE `14.16 pp`, and mean $D_{\mathrm{KL}}=0.1123$ vs. `Lognormal` `$15.63m` / `23.74 pp` / $0.2093$ and `Pareto` `$38.63m` / `37.31 pp` / $0.5116$, with implied 2025 top-10 shares of `19.56%`–`24.80%` vs. `32.90%` actual) plus **exact non-parametric 2025 bounds** (`10–11` single-vintage funds $\ge$ \$1bn, `5` funds $\ge$ \$2bn), compares **fixed-reference** ($F_{\mathrm{LN}}^{\ast} \in$ [\$725m, \$1,288m]) vs. **fixed-population** ($N_{\mathrm{pop}}=445$, $F_{\mathrm{LN}}^{\ast} \in$ [\$322m, \$1,288m]) Lognormal eligibility, evaluates the **tight discrete upper concave envelope** $B_d(\lambda,\rho)=1.8402$ (`17.58%` discrete Jensen gap at `$2bn`) across Poisson, Negative-Binomial, and four moment-matched availability models (`Table DV`), and independently substantiates all 11 economic calibration parameters with exact analytical / domain-aware outcome log-elasticities and a 5,000-draw Curveball degree-preserving bipartite network randomization benchmark (`Table DVI`).
5. **Automated Native BibTeX Code-to-PDF Pipeline, SHA-256 Provenance & Standalone Interactive Simulator:**
   - Compiles the 39-page journal-formatted [outputs/Kingmaking_Replication_Report.pdf](outputs/Kingmaking_Replication_Report.pdf) dynamically from live JSON outputs + 56-entry [outputs/latex/references.bib](outputs/latex/references.bib) without touching the reference [Kingmaking.pdf](Kingmaking.pdf), embeds consistent self-verifying source-tree and dataset SHA-256 digests and Git provenance (`source_tree_sha256`, `git_available`, `source_git_dirty`, `git_status_state`) across `outputs/replication_results.json`, `outputs/kingmaking_simulator.html`, and `outputs/Kingmaking_Replication_Report.pdf` PDF `/Info` metadata, and exports the zero-dependency browser simulator [outputs/kingmaking_simulator.html](outputs/kingmaking_simulator.html).

---

## 2. Single-Command Quick Start (`main.py` / `run_all.py`)

Both **`main.py`** (primary master entry-point) and **`run_all.py`** (backward-compatible CLI alias) execute the **entire 7-stage pipeline** end-to-end—running symbolic proofs, numerical solvers, empirical bootstraps, Figures 1–9, native BibTeX + `pdflatex` PDF compilation, HTML simulator export, and the 32-suite / 2,500-draw verification harness (**`98.6%` `coverage.py` statement coverage** across `6,341 / 6,433` statements in all 17 Python files)—in a single command (`~90s` for Stages 1–6 with `--skip-tests`; `~8–9 min` including the full 32-suite audit).

### Prerequisites

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- **Python:** **Python `3.11–3.12`** for the exact pinned lockfile in [requirements.txt](requirements.txt) (`numpy==1.26.4`, `scipy==1.16.1`, `pandas==2.3.3`, `matplotlib==3.10.6`, `sympy==1.14.0`, `PyMuPDF==1.26.4`; `scipy==1.16.1` requires Python `>=3.11` and `numpy==1.26.4` provides binary wheels up to Python `3.12`). `PyMuPDF` (`fitz`) is explicitly required so PDF page, equation, and citation verification never skips silently.
- **LaTeX (Auto-Detected Dual Build Contract):** When **both** `pdflatex` and `bibtex` are available on `PATH`, `script4_generate_pdf.py` compiles the native journal PDF (`build_metadata.pdf_build_mode = "latex"`). If either binary is absent—or `--force-pdf-fallback` is passed—it records `pdf_build_mode = "fallback"` and renders a pure-Python multi-page Matplotlib PDF verified against mode-appropriate test assertions.

### Run Everything with One Command

```bash
# 1. Immutable paper replication mode (default: enforces Zava 2026 baseline parameters)
python3 main.py

# Equivalent backward-compatible alias (also python -O safe: zero bare asserts)
python3 -O run_all.py

# 2. Custom counterfactual scenario mode (propagates CLI parameters across ALL stages 1-6)
python3 main.py --mode scenario --alpha 1.35 --rho 0.25 --r-risk 0.30 --pilot-boost 0.60

# Open the generated standalone interactive simulator in your default browser (no server required)
open outputs/kingmaking_simulator.html        # macOS (use xdg-open on Linux, start on Windows)
```

### Replication vs. Custom Scenario CLI Options

`main.py` separates **immutable paper replication** (`--mode replicate`, default—which rejects non-baseline model flags up front before touching `outputs/`) from **custom scenario exploration** (`--mode scenario`, which validates all parameter bounds and cross-field constraints such as $\alpha > 1$ and $\rho + \phi < 1$ before propagating `KingmakingConfig` uniformly through Stages 1–6):

```bash
python3 main.py \
  --mode scenario \
  --alpha 1.25 \
  --rho 0.20 \
  --phi 0.30 \
  --n-ref 100.0 \
  --pi-y 0.25 \
  --pi-p 1.00 \
  --r-risk 0.00 \
  --pilot-boost 0.50 \
  --bootstrap-draws 2000 \
  --seed 2026
```

| CLI Flag | Default | Mathematical Symbol & Economic Meaning |
| :--- | :---: | :--- |
| `--mode` | `replicate` | `replicate` enforces immutable paper baseline; `scenario` propagates custom flags across all stages |
| `--alpha` | `1.25` | Pareto fund-size tail exponent $\alpha > 1$ (`Equation 1`; requires `--mode scenario` if $\ne 1.25$) |
| `--rho` | `0.20` | Baseline pairwise correlation $\rho_0 \in (0, 1)$ (`Equation 2`; requires $\rho_0 + \phi < 1$) |
| `--phi` | `0.30` | Excess correlation inside the core VC block $\phi \in [0, 1)$ (`Proposition 8`, $\rho_{\mathrm{core}} = \rho_0 + \phi < 1$) |
| `--n-ref` | `100.0` | Reference headcount $n(F_{\mathrm{ref}}) > 0$ able to anchor $F_{\mathrm{ref}} =$ \$100m |
| `--pi-y` | `0.25` | Public founder background / pedigree signal precision $\pi_y > 0$ (`Section IV`) |
| `--pi-p` | `1.00` | Private investor due-diligence signal precision $\pi_p > 0$ (`Section IV`) |
| `--r-risk` | `0.00` | Weight on next-round beauty-contest valuation $r \in [0, 1)$ (`Equation 10`) |
| `--pilot-boost` | `0.50` | Fractional private precision gain $\Delta / \pi_p > 0$ from cheap technical pilots (`Section V`, `D2`, `D4`) |
| `--psi-pilot` | `0.12` | Pilot cost fraction $\psi \in (0, 1)$ in Proposition D4 staged real options |
| `--lambda-race` | `0.25` | Annual Poisson preemption arrival hazard $\lambda_{\mathrm{race}} > 0$ in Proposition D2 |
| `--sigma-v-scale` | `650.0` | Dollar payoff scale $\sigma_V > 0$ (\$m per $\sigma_q$) in Proposition D4 |
| `--sigma-arch` | `600.0` | Architectural payoff volatility $\sigma_{\mathrm{arch}} > 0$ (\$m) in Proposition D4 |
| `--delta-y-decay` | `0.25` | Inter-cohort pedigree obsolescence rate $\delta_y \in (0, 1)$ in Proposition D3 |
| `--eta-spawn` | `0.14` | Entrepreneurial spawning transmission $\eta_{\mathrm{spawn}} \in (0, \delta_y)$ in Proposition D3 |
| `--pi-y0-spawn` | `0.15` | Initial cohort pedigree precision $\pi_{y,0} > 0$ in Proposition D3 |
| `--theta-cat-bias` | `1.50` | Category-level consensus hype bias $\theta_{\mathrm{cat}} \ge 0$ ($\sigma_q$ units) |
| `--alt-paradigm-edge` | `0.35` | Mean quality edge of alternative paradigm ($\sigma_q$ units) in category-bias simulations |
| `--c-syndicate` | `5.0` | Syndicate member count $c \ge 1$ (`Proposition 1`, `Corollary 2a`, `Figure 1`, PDF & simulator) |
| `--gamma-syndicate` | `0.70` | Syndicate ticket deployment efficiency $\gamma \in (0, 1]$ (`Proposition 1`, `Corollary 2a`) |
| `--pi-exec-signal` | `2.0` | Pilot execution/architectural signal precision in Proposition D4 |
| `--funding-boost-sigma` | `1.0` | Ex-post compute boost ($\sigma_q$ units) in Proposition D3 self-fulfilling dynamics |
| `--core-bias-loading` | `1.00` | Core allocator category-bias loading in Figure 8(b) |
| `--periph-bias-loading` | `0.15` | Peripheral allocator category-bias loading in Figure 8(b) |
| `--bootstrap-draws` | `2000` | Parametric Pareto bootstrap draws $B \ge 50$ for observed-vintage finite-sample 95% CIs |
| `--seed` | `2026` | Non-negative 63-bit RNG seed ($0 \le \text{seed} \le 2^{63}-1$) across all stochastic routines |
| `--force-pdf-fallback` | `False` | Force pure-Python Matplotlib `PdfPages` build (`pdf_build_mode = "fallback"`) even if TeX is installed |
| `--skip-tests` | `False` | Omit Stage 7 (`test_replication.py`) for faster exploratory sweeps |

---

## 3. End-to-End Execution Process Flow

When you run `python3 main.py` (or `python3 run_all.py`), the orchestrator first validates `KingmakingConfig` (bounds, finiteness, $\rho + \phi < 1$, and `--mode` compatibility) **before** running `prepare_clean_build()` (purging any prior `replication_results.json`, stale LaTeX `.aux`/`.bbl`/`.blg`/`.log`/`.out` intermediates, and old PDF/HTML targets so every run builds fresh from scratch, verifying `--show-toplevel` and canonical 24-file `HEAD` tracking in `get_git_provenance()` so `.git`-less archives and unrelated parent Git repositories are never misclassified as clean checkouts, and recording `source_tree_sha256`, `simulator_template_code_sha256`, `source_file_sha256`, `dataset_sha256`, `git_available`, `source_git_dirty`, and `git_status_state`), serializes `KingmakingConfig` into the subprocess environment (`KINGMAKING_CONFIG_JSON`), executes Stages 1 through 7 in strict topological dependency order (preserving `-O` if invoked under optimized Python), and runs `verify_final_artifacts()` (including `verify_artifact_provenance_integrity()` and cross-artifact provenance parity across `replication_results.json`, `kingmaking_simulator.html`, and `Kingmaking_Replication_Report.pdf` `/Info` metadata) across all vector PDFs, raster PNGs, CSVs, JSON provenance, and compiled PDF pages:

![End-to-End 7-Stage Execution & Verification Pipeline](outputs/diagrams/pipeline_process_flow.svg)

<details>
<summary><strong>View editable multicolor Mermaid diagram source</strong></summary>

```mermaid
flowchart TD
    CLI["python3 main.py (or run_all.py)"] --> CLEAN["Clean Build Prep & KingmakingConfig"]
    CLEAN --> S1["Stage 1: script0_symbolic_proofs.py (SymPy Eqs 1-20 & D1-D4)"]
    S1 --> BUS[("Shared State Bus: outputs/replication_results.json")]

    S1 --> S2["Stage 2: script1_propositions_and_calibration.py (Quadrature, MC, Tables I & BI)"]
    S2 --> BUS
    S2 --> CSV1["outputs/table1_calibration.csv & table_BI_thresholds.csv"]

    DATA1[("data/frontier_ai_rounds.csv")] --> S3["Stage 3: script2_figures_1_to_4.py (Figures 1-4 + Sensitivity Band)"]
    S2 --> S3
    S3 --> FIGS14["outputs/figure1..4 (PDF & PNG)"]

    S3 --> S4["Stage 4: script3_network_and_figure5.py (Core-Periphery GLS, Props 7-8, Fig 5)"]
    DATA1 --> S4
    S4 --> BUS
    S4 --> FIG5["outputs/figure5_kingmakers_in_network (PDF & PNG)"]

    S4 --> S5["Stage 5: script5_extensions_networks_empirical.py (Props D1-D4, Shapley, Figs 6-9)"]
    DATA1 --> S5
    DATA2[("data/nvca_observed_moments.csv + nvca_historical_brackets_2015_2025.csv + nvca_synthetic_benchmarks.csv")] --> S5
    S5 --> BUS
    S5 --> FIGS69["outputs/figure6..9 (PDF & PNG) + Table D CSVs"]

    BUS --> S6["Stage 6: script4_generate_pdf.py (LaTeX Macros, BibTeX & HTML Compiler)"]
    FIGS14 --> S6
    FIG5 --> S6
    FIGS69 --> S6
    S6 --> PDF["outputs/Kingmaking_Replication_Report.pdf (39-Page Journal PDF)"]
    S6 --> HTML["outputs/kingmaking_simulator.html (Interactive Simulator)"]

    PDF --> S7["Stage 7: test_replication.py (32 Unit Suites + 2,500-Draw Property Grid)"]
    HTML --> S7
    BUS --> S7

    classDef cli fill:#0f172a,stroke:#0f172a,color:#ffffff,stroke-width:2px;
    classDef prep fill:#eef2ff,stroke:#4338ca,color:#1e1b4b,stroke-width:2px;
    classDef data fill:#ecfdf5,stroke:#059669,color:#064e3b,stroke-width:2px;
    classDef proof fill:#f5f3ff,stroke:#7c3aed,color:#3b0764,stroke-width:2px;
    classDef compute fill:#f0f9ff,stroke:#0072B2,color:#0c4a6e,stroke-width:2px;
    classDef net fill:#faf5ff,stroke:#9333ea,color:#3b0764,stroke-width:2px;
    classDef bus fill:#fffbeb,stroke:#d97706,color:#78350f,stroke-width:2.5px;
    classDef comp fill:#fff7ed,stroke:#D55E00,color:#7c2d12,stroke-width:2px;
    classDef out fill:#fff1f2,stroke:#be123c,color:#881337,stroke-width:2px;
    classDef verify fill:#ecfdf5,stroke:#008B65,color:#064e3b,stroke-width:2px;

    class CLI cli;
    class CLEAN prep;
    class DATA1,DATA2 data;
    class S1 proof;
    class S2,S3,CSV1,FIGS14 compute;
    class S4,S5,FIG5,FIGS69 net;
    class BUS bus;
    class S6 comp;
    class PDF,HTML out;
    class S7 verify;
```

</details>

### Why the Stage Order Matters

1. **`script0` -> `script1` -> `script3` -> `script5`** incrementally populate distinct top-level namespaces inside `outputs/replication_results.json` (`symbolic_proofs`, `pareto_and_prop1`, `prop2_and_wtm`, `prop7_network`, `prop8_peeling`, `formalized_extensions`, etc.) as **strict RFC-8259 JSON** (`allow_nan=False`, missing benchmark CIs serialized as `null`) via cross-platform advisory file locking (`fcntl.flock` on POSIX / `msvcrt.locking` on Windows) + atomic `tempfile.mkstemp` + `os.fsync` + `os.replace` updates in `kingmaking.core.save_results_manifest()`, protected end-to-end by `outputs/.kingmaking_build.lock`.
2. **`script2`, `script3`, and `script5`** render all nine vector PDF figures (`outputs/figure1..9.pdf`) with embedded Type-42 TrueType fonts and STIX math glyphs *before* LaTeX runs.
3. **`script4_generate_pdf.py`** executes *after* all JSON keys and all 9 vector PDF figures exist, translating live numerical values into LaTeX `\newcommand` macros (`generated_macros.tex`) and `booktabs` fragments (`table_*.tex`), writing `references.bib`, and running the 4-pass `pdflatex -> bibtex -> pdflatex -> pdflatex` build.
4. **`test_replication.py`** runs last so it can verify mathematical properties, symbolic proof certificates, CSV schemas, BibTeX resolution (zero `??` references in the compiled PDF), and every generated artifact simultaneously.

---

## 4. Codebase Architecture & File Interactions

The codebase is organized into **three decoupled tiers**:
- **Tier 1 — Orchestration & Verification (`main.py`, `run_all.py`, `test_replication.py`):** CLI configuration, stage sequencing, timing diagnostics, and automated regression/property testing.
- **Tier 2 — Pipeline Stage Scripts (`script0` through `script5`):** Thin, self-contained executable stages corresponding to paper sections and output groups. Each script can be run standalone (`python3 script3_network_and_figure5.py`) or via `main.py`.
- **Tier 3 — Core Domain Package (`kingmaking/`) & Empirical Datasets (`data/`):** Pure, reusable analytical, quadrature, matrix/Shapley, extension, bootstrap, plotting, and BibTeX modules with zero circular dependencies.

![Three-Tier Modular Codebase Architecture](outputs/diagrams/architecture_tiers.svg)

<details>
<summary><strong>View editable multicolor Mermaid diagram source</strong></summary>

```mermaid
flowchart LR
    subgraph Tier1["Tier 1: Entry-Point & Verification"]
        MAIN["main.py"]
        RUNALL["run_all.py"]
        TESTS["test_replication.py"]
        RUNALL --> MAIN
    end

    subgraph Tier2["Tier 2: Pipeline Stage Scripts"]
        SC0["script0_symbolic_proofs.py"]
        SC1["script1_propositions_and_calibration.py"]
        SC2["script2_figures_1_to_4.py"]
        SC3["script3_network_and_figure5.py"]
        SC5["script5_extensions_networks_empirical.py"]
        SC4["script4_generate_pdf.py"]
    end

    subgraph Tier3["Tier 3: kingmaking/ Core Package & data/"]
        CFG["kingmaking/ package config (KingmakingConfig)"]
        CORE["kingmaking/core.py (Props 1-6, Tables I & BI, JSON Bus)"]
        QUAD["kingmaking/quadrature.py (Gauss-Hermite & Order Stats)"]
        NET["kingmaking/networks.py (GLS, 4 Topologies, Shapley)"]
        EXT["kingmaking/extensions.py (Auctions, Race, Spawning, Options)"]
        EMP["kingmaking/empirical.py (Deal/NVCA Guards, Tail Models & Table DVI)"]
        PLOT["kingmaking/plotting.py (STIX Theme & Type-42 PDF Saver)"]
        BIB["kingmaking/bibtex_db.py (56-Entry BibTeX Generator)"]
        DIAG["kingmaking/readme_diagrams.py (Multicolor SVG Generator)"]
        SIMT["kingmaking/simulator_template.html"]
        CSVS[("data/ CSV datasets")]
    end

    MAIN --> SC0
    MAIN --> SC1
    MAIN --> SC2
    MAIN --> SC3
    MAIN --> SC5
    MAIN --> SC4
    MAIN --> TESTS
    MAIN --> CFG

    SC0 --> CORE
    SC1 --> CORE
    SC1 --> QUAD
    SC2 --> CFG
    SC2 --> CORE
    SC2 --> EMP
    SC2 --> PLOT
    SC3 --> CORE
    SC3 --> NET
    SC3 --> EMP
    SC3 --> PLOT
    SC5 --> CFG
    SC5 --> CORE
    SC5 --> NET
    SC5 --> EXT
    SC5 --> EMP
    SC5 --> PLOT
    SC4 --> BIB
    SC4 --> DIAG
    SC4 --> SIMT

    CORE --> QUAD
    EXT --> CORE
    EXT --> QUAD
    EMP --> CORE
    EMP --> CSVS
    TESTS --> CORE
    TESTS --> NET
    TESTS --> EXT
    TESTS --> EMP

    style Tier1 fill:#eef2ff,stroke:#4f46e5,stroke-width:2px,color:#1e1b4b
    style Tier2 fill:#f0f9ff,stroke:#0284c7,stroke-width:2px,color:#0c4a6e
    style Tier3 fill:#ecfdf5,stroke:#059669,stroke-width:2px,color:#064e3b

    classDef t1 fill:#ffffff,stroke:#4338ca,color:#1e1b4b,stroke-width:1.8px;
    classDef t2 fill:#ffffff,stroke:#0284c7,color:#0c4a6e,stroke-width:1.8px;
    classDef t3 fill:#ffffff,stroke:#059669,color:#064e3b,stroke-width:1.8px;
    class MAIN,RUNALL,TESTS t1;
    class SC0,SC1,SC2,SC3,SC5,SC4 t2;
    class CFG,CORE,QUAD,NET,EXT,EMP,PLOT,BIB,DIAG,SIMT,CSVS t3;
```

</details>

### Internal Package Dependency Hierarchy (`kingmaking/`)

Inside `kingmaking/`, dependencies flow strictly bottom-up so lower-level math primitives remain lightweight and fast to import:

```text
Level 0 (No internal imports):
  ├── kingmaking/__init__.py      -> KingmakingConfig dataclass & env deserializer
  ├── kingmaking/quadrature.py    -> 1D/2D Gauss-Hermite, Gauss-Legendre & order-stat integrals
  ├── kingmaking/plotting.py      -> Matplotlib rcParams (STIXGeneral, pdf.fonttype=42) & save_figure()
  └── kingmaking/bibtex_db.py     -> 56 structured BibTeX entries -> outputs/latex/references.bib

Level 1 (Depends only on Level 0):
  ├── kingmaking/core.py          -> Imports quadrature.py; Equations (1)-(15), discrete envelope B_d, PGF availability, Tables I/BI, save_results_manifest()
  └── kingmaking/networks.py      -> Self-contained matrix algebra: GLS weights, exact 24-node & Schur-complement Shapley, 4 topologies

Level 2 (Depends on Level 0 & Level 1):
  ├── kingmaking/extensions.py    -> Imports core.py & quadrature.py; implements Section VII Propositions D1-D4 (Equations 17-20)
  └── kingmaking/empirical.py     -> Imports core.py & reads data/*.csv; cell-guarded NVCA/SEC checks, 4-family tail benchmarks & Table DVI substantiation
```

---

## 5. Shared State Bus & Automated Code-to-PDF Sequence

A central design principle of this repository is **zero hardcoded computed outputs in the compiled PDF report** (with every economic and Section VII structural parameter exposed on `KingmakingConfig` and the CLI). Every calibrated threshold, quadrature integral, Monte Carlo check, symbolic proof status, Shapley share, and finite-sample bootstrap confidence interval in [outputs/Kingmaking_Replication_Report.pdf](outputs/Kingmaking_Replication_Report.pdf) is injected dynamically from Python computations through strict RFC-8259 `outputs/replication_results.json`:

![Shared State Bus & Zero-Hardcoding Code-to-PDF Sequence](outputs/diagrams/code_to_pdf_sequence.svg)

<details>
<summary><strong>View editable multicolor Mermaid diagram source</strong></summary>

```mermaid
sequenceDiagram
    autonumber
    participant Main as main.py
    participant Stages as Math Solvers (script0/1/3/5)
    participant Figs as Figure Engines (script2/3/5)
    participant Bus as outputs/replication_results.json
    participant PDFGen as script4_generate_pdf.py
    participant LaTeX as pdflatex and bibtex
    participant Report as Final PDF and HTML Simulator

    rect rgb(239, 246, 255)
        Note over Main,Bus: Phase 1 - Symbolic, Numerical and Figure Computation
        Main->>Stages: Execute SymPy proofs, quadrature, network and bootstrap solvers
        Stages->>Bus: save_results_manifest(partial_dict) flock + atomic os.replace
        Main->>Figs: Render Figures 1-9 with STIX math and empirical overlays
        Figs-->>PDFGen: Write vector PDFs outputs/figure1..9.pdf
    end

    rect rgb(255, 251, 235)
        Note over Main,PDFGen: Phase 2 - Dynamic LaTeX Macro, Table, BibTeX and Simulator Generation
        Main->>PDFGen: Trigger Stage 6 code-to-PDF and simulator build
        PDFGen->>Bus: Load complete verified computational and symbolic manifest
        PDFGen->>PDFGen: Emit generated_macros.tex, 12 table_*.tex fragments (13 PDF tables) and 56-entry references.bib
        PDFGen->>PDFGen: Inject compact JSON manifest into outputs/kingmaking_simulator.html
    end

    rect rgb(236, 253, 245)
        Note over PDFGen,Report: Phase 3 - 4-Pass Native BibTeX and pdflatex Compilation
        PDFGen->>LaTeX: Pass 1 pdflatex (.aux) and Pass 2 bibtex (.bbl)
        PDFGen->>LaTeX: Passes 3 and 4 pdflatex x2 (resolve citations and cross-refs)
        LaTeX-->>Report: Export 39-page Kingmaking_Replication_Report.pdf and SVG diagrams
    end
```

</details>

---

## 6. File-by-File Interaction & Dataflow Reference

### Root Orchestrators, Stage Scripts & Test Suite

| File | Primary Responsibility | Internal Imports & File Inputs | Generated Outputs & Side Effects |
| :--- | :--- | :--- | :--- |
| [main.py](main.py) | Canonical single-file orchestrator: purges stale intermediates & stamps SHA-256 source/data digests plus root/HEAD-verified Git state (`prepare_clean_build()`, `get_git_provenance()`), parses CLI flags, sets `KINGMAKING_CONFIG_JSON`, runs Stages 1–7, times each stage, and verifies fresh build `mtime`, byte-exact SHA-256 & cross-artifact JSON/HTML/PDF provenance (`verify_artifact_provenance_integrity()`), and clean PDF compilation (`verify_final_artifacts()`) | `kingmaking.KingmakingConfig`, `PyMuPDF (fitz)`; invokes `script0..5` and `test_replication.py` | Guarantees fresh generation of the 39-page `outputs/Kingmaking_Replication_Report.pdf` and all deliverables under `outputs/` |
| [run_all.py](run_all.py) | Backward-compatible CLI entry-point forwarding directly to `main.main()` | `main.main` | Identical to `python3 main.py` |
| [script0_symbolic_proofs.py](script0_symbolic_proofs.py) | `SymPy` algebraic derivation & zero-residual verification of Equations `(1)–(20)`, all 12 Appendix A proofs, and Propositions `D1–D4` | `sympy`, `kingmaking.core.save_results_manifest` | Merges `symbolic_proofs` certificate dictionary into `outputs/replication_results.json` |
| [script1_propositions_and_calibration.py](script1_propositions_and_calibration.py) | Numerical verification of Propositions `1–6`, Lemma `1`, Corollaries `1–2`, quadrature vs. Monte Carlo checks, and baseline calibration tables | `kingmaking.core`, `kingmaking.quadrature` | Writes `outputs/table1_calibration.csv`, `outputs/table_BI_thresholds.csv`; merges 9 result blocks into `outputs/replication_results.json` |
| [script2_figures_1_to_4.py](script2_figures_1_to_4.py) | Generates publication-grade **Figures 1–4** with 2023–2025 AI deal markers and deterministic Frontier Sensitivity Bands | `kingmaking.{KingmakingConfig, core, empirical, plotting}`, `data/frontier_ai_rounds.csv` | Writes `outputs/figure1..4.{png,pdf}` |
| [script3_network_and_figure5.py](script3_network_and_figure5.py) | Verifies Section VI core-periphery GLS weights (`Proposition 7`), network peeling (`Proposition 8`), neighbor-coordination `Remark`, and renders **Figure 5** | `kingmaking.{core, networks, empirical, plotting}`, `data/frontier_ai_rounds.csv` | Writes `outputs/figure5_kingmakers_in_network.{png,pdf}`; merges `prop7_network`, `prop8_peeling`, `section6_remark` into `replication_results.json` |
| [script5_extensions_networks_empirical.py](script5_extensions_networks_empirical.py) | Solves formalized Section VII extensions (`D1–D4`), 4 network topologies, exact/permutation Shapley attribution, category bias, and renders **Figures 6–9** | `kingmaking.{KingmakingConfig, core, networks, extensions, empirical, plotting}`, `data/*.csv` | Writes `outputs/figure6..9.{png,pdf}`, `outputs/table_D_*.csv` (4 CSVs); merges `formalized_extensions` into `replication_results.json` |
| [script4_generate_pdf.py](script4_generate_pdf.py) | Dynamic LaTeX/BibTeX code-to-PDF compiler + standalone HTML simulator exporter (`build_simulator_html()`, `build_table_D4_distributional_robustness_tex()`, embedding matching SHA-256 & Git provenance into HTML `MANIFEST.provenance` and PDF `/Info` `/Keywords` in both native TeX and Matplotlib fallback modes) | `kingmaking.bibtex_db`, `kingmaking/simulator_template.html`, `outputs/replication_results.json`, `outputs/figure1..9.pdf` | Writes `outputs/latex/{references.bib, generated_macros.tex, table_*.tex, *.tex, *.bbl}`, `outputs/Kingmaking_Replication_Report.pdf`, `outputs/kingmaking_simulator.html` |
| [test_replication.py](test_replication.py) | Automated `unittest` suite (**`98.6%` `coverage.py` statement coverage** across all 17 Python files, `14/17` files at `99%–100%`): AST zero-assert & zero-duplicated-constant checks, symbolic proof audit, 2,500-draw randomized property tests, adaptive large-pool ($M \le 10^7$) quadrature/apparent-winner/zero-precision-continuity/exact-24-Shapley/finite-sample CI/availability-envelope/Table-DVI tests, isolated stage/figure/CLI orchestrator tests, live runtime symbol/dataset/coverage-JSON/SVG/math README mutation guards, Node VM custom-scenario & NVCA structural-invariant simulator parity, SHA-256 & Git/archive/parent-repo provenance verification across JSON/HTML/PDF, and dual-mode PDF inspection | `kingmaking.*`, `script0..5`, `main`, `run_all`, `PyMuPDF (fitz)` | Validates 32 comprehensive test methods (including under `python3 -O`) across all modules, CLI orchestrators, README documentation, and compiled artifacts |

### Modular `kingmaking/` Domain Package & `data/` Inputs

| Module / Dataset | Key Functions & Classes | Consumed By |
| :--- | :--- | :--- |
| [kingmaking/__init__.py](kingmaking/__init__.py) | `KingmakingConfig`, `ValidationError`, `require()` (`validate()`, `to_dict()`, `from_env_or_defaults()`) | `main.py`, `script0..5`, `kingmaking/*`, `test_replication.py` |
| [kingmaking/core.py](kingmaking/core.py) | `pareto_alpha_from_top_share()`, `kingmakers_n()`, `effective_judgments()`, `discrete_concave_envelope_neff()`, `poisson_stochastic_neff()`, `negative_binomial_stochastic_neff()`, `compare_moment_matched_availability_models()`, `threshold_F_star()`, `equilibrium_rho()`, `precision_valuation()`, `background_hurts_threshold()`, `required_pilot_delta_closed_form()`, `compute_table_1()`, `compute_table_BI()`, `save_results_manifest()` | `script0`, `script1`, `script2`, `script3`, `script5`, `extensions.py`, `empirical.py`, `test_replication.py` |
| [kingmaking/quadrature.py](kingmaking/quadrature.py) | `exact_lambda_mM()` ($\Lambda_{5,100} = 2.018205$), `exact_prob_winner_funded()`, `exact_expected_max_funded_quality()`, `exact_prob_apparent_ex_post_winner()`, `audit_quadrature_convergence()` | `core.py`, `extensions.py`, `script1`, `test_replication.py` |
| [kingmaking/networks.py](kingmaking/networks.py) | `gls_weights()`, `neff_from_matrix()`, `marginal_info_loss_eq16()`, `build_core_periphery_R()`, `build_multi_community_R()`, `build_scale_free_R()`, `build_strategic_cloud_hub_spoke_R()`, `exact_shapley_neff()`, `exact_symmetric_shapley_neff()`, `permutation_shapley_neff()`, `simulate_category_bias_across_peeling()` | `script3`, `script5`, `test_replication.py` |
| [kingmaking/extensions.py](kingmaking/extensions.py) | `milgrom_weber_pivotal_bid()`, `second_order_stat_standard_normal_moments()`, `simulate_common_value_auction_across_F()`, `critical_pilot_duration_tau_star()`, `simulate_dynamic_spawning_and_self_fulfilling()`, `evaluate_staged_real_options_across_F()` | `script5`, `test_replication.py` |
| [kingmaking/empirical.py](kingmaking/empirical.py) | `load_and_audit_frontier_deals()`, `load_and_validate_nvca_observed_moments()`, `load_and_validate_historical_nvca_brackets()`, `annotate_deals_with_model_metrics()`, `estimate_historical_nvca_trajectory()`, `fit_alternative_2025_fund_distributions()`, `run_formal_pooled_concentration_hypothesis_test()`, `analyze_observed_nvca_concentration_panel_2015_2025()`, `substantiate_economic_calibration_parameters()`, `run_independent_empirical_diagnostics()` | `script1`, `script2`, `script3`, `script4`, `script5`, `test_replication.py` |
| [kingmaking/plotting.py](kingmaking/plotting.py) | `configure_style()` (STIX serif math + Type-42 TrueType vector PDFs), `style_axes()`, `save_figure()`, colorblind-safe Okabe–Ito palette constants | `script2`, `script3`, `script5` |
| [kingmaking/bibtex_db.py](kingmaking/bibtex_db.py) | `build_references_bib()` (56 standards-compliant BibTeX entries) | `script4_generate_pdf.py` |
| [kingmaking/readme_diagrams.py](kingmaking/readme_diagrams.py) | `export_all_readme_diagrams()` (3 multicolor GitHub-safe vector SVG architecture/flow diagrams) | `script4_generate_pdf.py` -> `outputs/diagrams/*.svg` |
| [kingmaking/simulator_template.html](kingmaking/simulator_template.html) | Self-contained white-theme HTML5/CSS/SVG/JS interactive atlas with IEEE-754 endpoint-smoothed adaptive `64/96`-outer × `14/20/24`-inner rank-transition quadrature and `48 × 24` Beta-quantile spectral Legendre quadrature (`< 0.0001 pp` Python parity across $M \le 10^7$, high-precision single-slot regimes, and $\Pi \to 0^+$) plus strict NVCA & deal structural invariant guards, covering all 17 figure panels (`Figures 1–9`), 8 scenarios, and all 14 interactive tables (`Tables I, BI, CI–CV, DI–DVI` + 15 single-round & 2 quarantined AI records) | Injected with live JSON manifest & exported fresh to `outputs/kingmaking_simulator.html` by `script4_generate_pdf.py` |
| [data/frontier_ai_rounds.csv](data/frontier_ai_rounds.csv) | 17 pre-commercial frontier AI financing records (2023–2025: 15 verified `single_round=True` raises + 2 quarantined `single_round=False` combined announcements) with mandatory 4-level `technical_evidence_status`, `date_precision`, versioned SEC Form D EDGAR first-sale / amount-sold reconciliation, prior technical disclosure dates, `instrument_type`, and 17/17 open-access HTTP-200 `https://` URLs | `empirical.py` -> `script2`, `script3`, `script5` |
| [data/nvca_observed_moments.csv](data/nvca_observed_moments.csv) | 3 versioned, cell-guarded empirical NVCA/PitchBook US VC concentration moments (`2021` $N=1,621$, `2025` $N=585$, `2026-Q1` descriptive firm/fund) | `empirical.py` -> `script1`, `script5` |
| [data/nvca_historical_brackets_2015_2025.csv](data/nvca_historical_brackets_2015_2025.csv) | 11 official NVCA 2026 Yearbook annual vintages (`2015–2025`, 121 source-verified numerical cells) of fund counts, total capital, medians, and disclosed size-bracket counts & dollar commitments | `empirical.py` -> `script5` |
| [data/nvca_synthetic_benchmarks.csv](data/nvca_synthetic_benchmarks.csv) | 9 official NVCA 2026 Yearbook annual fund counts & capital totals (`2015–2020`, `2022–2024`) paired with synthetic top-10 concentration benchmarks (no sampling CIs) | `empirical.py` -> `script5` |

---

## 7. Paper-to-Code Mathematical Mapping & Key Results

| Paper Section / Extension | Equations & Propositions | Implementing Module | Verified Headline Output |
| :--- | :--- | :--- | :--- |
| **Sec. II & App. B** (`The Kingmaker Set`) | `Eqs. (1), (3)` · `Prop. 1` · `Table I` | `kingmaking/core.py` | $\alpha_{2025}=1.38$, $\alpha_{\text{Q1 2026}}=1.10$; baseline $\alpha=1.25 \implies n(F) = 5.6$ at \$1bn, $n(F) = 2.4$ at \$2bn (`Figure 1`) |
| **Sec. III** (`What Kingmakers Know`) | `Eqs. (2), (4)–(9)` · `Lemma 1` · `Props. 2–3` · `Cor. 1` · `Table BI` | `kingmaking/core.py`, `kingmaking/quadrature.py` | $\Lambda_{5,100} = 2.018205$; ceiling $n_{\mathrm{eff}} < 1/\rho = 5.0$ at $\rho=0.2$; critical threshold $F^{\ast} =$ \$1,099m (`Figure 2`) |
| **Sec. IV** (`Why Kingmakers Think Alike`) | `Eqs. (10)–(12)` · `Prop. 4` | `kingmaking/core.py` | Beauty-contest tilt $\omega(r) = \pi_y / [\pi_y + (1-r)\pi_p]$ drives $\rho(r) \to 1$ and ranking precision $\Pi(n) \to \pi_y$ as $r \to 1$ (`Figure 3`) |
| **Sec. V** (`Evidence vs. Headcount`) | `Eq. (13)` · `Props. 5–6` · `Cor. 2` | `kingmaking/core.py` | At $n=10$, pilot precision boost $\Delta/\pi_p =$ +29% ($r=0$) or +8% ($r=0.5$) beats $n \to \infty$ (`Figure 4`) |
| **Sec. VI** (`Kingmakers in a Network`) | `Eqs. (14)–(16)` · `Props. 7–8` · `Remark` | `kingmaking/networks.py` | Peripheral removal loss exceeds core ($\Delta_p > \Delta_c$); at $F \approx$ \$631m, network $n_{\mathrm{eff}} = 1.8$ vs. $3.5$ homogeneous (`Figure 5`) |
| **Sec. VII / App. D1** (`Pre-Product Prices`) | `Eq. (17)` · `Prop. D1` | `kingmaking/extensions.py` | Milgrom–Weber pivotal bid shading shrinks as $n(F)$ falls; marginal pedigree pass-through rises from 2.4% to 11.1% ($r=0$), and $S_{\mathrm{bg}}(F) =$ 77.5% at $F =$ \$1bn ($r=0.5$) (`Figure 6a`) |
| **Sec. VII / App. D2** (`Speed vs. Evidence`) | `Eq. (18)` · `Prop. D2` | `kingmaking/extensions.py` | Critical pilot duration $\tau^{\ast} = 1.90\text{ mos}$ at $\Delta/\pi_p =$ +50% ($r=0$) and $3.49\text{ mos}$ ($r=0.5$), collapsing to $0$ as $r \to 1$ (`Figure 6b`) |
| **Sec. VII / App. D3** (`Dynamic Spawning`) | `Eq. (19)` · `Prop. D3` | `kingmaking/extensions.py` | Closed-form pedigree steady state $\pi_y^{\ast} = 1.045$ ($\rho^{\ast} = 0.511$ at $r=0$), amplifying endogenous consensus lock-in (`Figure 7a`) |
| **Sec. VII / App. D4** (`Staged Real Options`) | `Eq. (20)` · `Prop. D4` | `kingmaking/extensions.py` | At $F =$ \$1bn ($\psi=0.12$, $\Delta/\pi_p =$ +50%), staged financing yields \$95.5m selection gain + \$63.4m Bachelier abandonment put value (`Figure 7b`) |
| **App. D5** (`Topologies, Shapley & Bias`) | `Tables DI–DII` · `Figure 8` | `kingmaking/networks.py` | Exact $2^{n}$ ($n \in \lbrace 10, 12, 13 \rbrace$), exact 24-node block-symmetry (`3.723889656`, `24/24` Šidák simultaneous 95% coverage), & adaptive permutation Shapley across 4 graphs; preserving 50% peripheral syndicates raises $F =$ \$1bn wrong-consensus winner survival from 48.3% to 75.2% |
| **App. D6** (`Empirical Estimation, Distributional Benchmarks & Parameter Substantiation`) | `Tables DIII–DVI` · `Figure 9` | `kingmaking/empirical.py` | Official NVCA 2026 Yearbook counts ($N_{2021}=1,621 \implies \hat{\alpha} _ {\mathrm{Lorenz}}=1.67, \tilde{\alpha} _ {\mathrm{FS}}=1.56$; $N_{2025}=585 \implies 1.38 / 1.20$, 10 vehicles = 8 firms); formal per-draw refitted pooled null test ($H_0\colon \alpha_{2021}=\alpha_{2025}=1.37$, one-sided jump $p=0.136$, refitted omnibus $p=0.245$, calibrated joint $p=0.205$, with `33.3%` mechanical fund-count contraction) paired with 11-year chronologically sorted `2015–2025` mega-fund dollar concentration trends (funds $\ge$ \$1bn: Kendall's $\tau=0.49, p=0.041$); 4-family 2025 & `2015–2024` 6-bracket KL divergence (`Weibull` 2025 $0.0053$, 10-yr mean $0.0239$ in `9/10` vintages; `Lognormal` $0.0149$ / $0.0516$; `Upper-Truncated Pareto` [$K_{\max} =$ \$4.6bn] $0.0627$ & lowest 10-yr median MAE `$3.86m`; `Unbounded Pareto` $0.1811$ / $0.2566$), frozen-2021 forward `2022–2025` out-of-sample forecast (`Weibull` `$4.20m` Med MAE / `14.16 pp` Cap MAE / $D_{\mathrm{KL}}=0.1123$, predicted 2025 top-10 shares `19.56%`–`24.80%` vs. `32.90%` actual), & exact non-parametric 2025 bounds (`10–11` funds $\ge$ \$1bn, `5` funds $\ge$ \$2bn); 4 moment-matched availability models & tight discrete concave envelope $B_d(\lambda)=1.8402$ (`17.58%` gap); 17/17 HTTP-200 deal URLs, SEC Rule 503(a)(3)(ii) initial-close & Sakana AI `~JPY 30bn` FX median invariance; and live 11-parameter substantiation (`Table DVI`: `36.0–182.9` US VC / `54–201` total dry-powder vehicles across `10%–20%` LPA caps, Gompers et al. 2020 Table 4 & Jang–Kaplan 2025 `1.29%`/`31.15%` deal funnels, discrete selectivity arc elasticity `-1.29`, 5,000-draw Curveball bipartite randomization showing `21.4%` observed vs. `20.8%` random overlap, and `$219m–$1,034m` valuation MADs) |

---

## 8. Kingmaking Interactive Simulator — User Guide & Test Suite

### Kingmaking Interactive Simulator ([outputs/kingmaking_simulator.html](outputs/kingmaking_simulator.html))

`outputs/kingmaking_simulator.html` is a self-contained, zero-server interactive HTML5/SVG application styled in a pure `#ffffff` white academic theme (`STIX Two Text` / `Palatino` headings, mathematical italics, `Inter` UI controls, and tabular-numeral monospace data). It embeds the latest live JSON output from `outputs/replication_results.json` together with IEEE-754 double-precision endpoint-smoothed adaptive `64/96`-point outer (`64`-point for multi-slot $M \le 500, \Pi \le 25$, promoting automatically to `96`-point outer for single-slot $m=1$, $M > 500$, or $\Pi > 25$) × `14/20`-point Genz (2004) Bivariate Normal ($\gamma \le 5$) / `24`-point upper-tail-safe direct Gauss–Legendre ($\gamma > 5$) quadrature and `48`-outer × `24`-inner Beta-quantile spectral Legendre quadrature (`< 0.0001 pp` parity with Python `scipy` across candidate pools up to $M = 10^7$, high-precision single-slot regimes, apparent ex-post winner selection $G_U(w \mid \tilde{s}) = B(w \mid \tilde{s}) L(w \mid \tilde{s})^{M-m-1}$, and the $\Pi \to 0^+$ continuity limit), and enforces structural economic invariants on embedded NVCA and deal records before rendering (displaying explicit data-unavailable notices rather than substituting unverified fallback values if empirical manifest arrays are absent, malformed, or economically inconsistent).

#### 1. Launching & Refreshing the Simulator

No web server or build step is needed—open the file directly via `file://` in Chrome, Safari, Edge, or Firefox:

```bash
# macOS
open outputs/kingmaking_simulator.html

# Linux
xdg-open outputs/kingmaking_simulator.html

# Windows (PowerShell / CMD)
start outputs/kingmaking_simulator.html
```

Whenever you modify datasets in `data/` or run `python3 main.py` (or `python3 script4_generate_pdf.py` standalone), `outputs/kingmaking_simulator.html` is automatically regenerated with the updated JSON manifest.

#### 2. Step-by-Step Usage Instructions

1. **Load One-Click Economic & Empirical Scenarios (Top Header Strip):**
   Click any of the **8 scenario pills** at the top of the page to snap all 8 sliders to a calibrated regime and read the accompanying economic interpretation banner:
   - **1. Paper Baseline** ($\alpha = 1.25$, \$1bn): Sections II–VI baseline at SSI Seed scale ($F =$ \$1.00bn, just below $F^{\ast} =$ \$1.10bn).
   - **2. 2021 Pre-AI Thin Tail** ($\alpha = 1.67$): Pre-AI boom venture distribution (13.0% top-10 share across official $N=1,621$ US funds, $F =$ \$150m).
   - **3. 2025 NVCA Yearbook** ($\alpha = 1.38$): Calibrated to 2025 US VC fundraising (top 10 of 585 funds = 32.9%, $F =$ \$500m).
   - **4. Q1 2026 Mega-Funds** ($\alpha = 1.10$, \$2bn): Mega-fund wave (5 firms = 73.1% across 172 funds) at \$2.00bn pre-product scale.
   - **5. Beauty-Contest Risk** ($r = 0.50$): Next-round valuation weight $r = 0.50$, doubling endogenous correlation $\rho(r)$ from $0.20$ to $0.50$.
   - **6. Pedigree Trap** ($r = 0.80, \pi_y = 0.50$): High resale risk plus prominent founder pedigree ($\rho(r) \to 0.93$), crowding out private diligence.
   - **7. NAIRR / EuroHPC Pilot** (+75% $\pi_p$): Pre-round public pilot compute lifting ranking precision $\Pi(n)$ above the $n \to \infty$ headcount ceiling.
   - **8. Cloud-Core Frontier** ($\phi = 0.38$, \$1.25bn): Peripheral outsiders peeled away, leaving tightly correlated cloud hyperscalers and core VCs.

2. **Adjust the 8 Real-Time Parameter Sliders & Monitor Live KPIs:**
   - Drag (or focus and use arrow keys on) **Experiment Cost** $F$ (`$100m–$5.00bn`, log scale), **Pareto Tail Exponent** $\alpha$ (`1.05–2.10`), **Baseline Correlation** $\rho_0$ (`0.05–0.60`), **Core Excess Correlation** $\phi$ (`0.00–0.45`), **Next-Round Risk Weight** $r$ (`0.00–0.88`), **Pedigree Precision** $\pi_y$ (`0.05–1.00`), **Pilot Precision Gain** $\Delta/\pi_p$ (`+5%` to `+150%`), and **Normalization** $n_{\mathrm{ref}}$ (`40–220`).
   - All **6 top KPI cards**—Kingmakers $n(F)$, Effective Judgments $n_{\mathrm{eff}}$, Critical Threshold $F^{\ast}$, Market Precision $\Pi(n)$, True Winner Unfunded (%), and Required Pilot $\Delta^{\ast}/\pi_p$ (with critical wait $\tau^{\ast}$)—recompute instantaneously on every slider tick. On narrow/mobile viewports, use **Hide Sliders / Show Sliders** to reclaim vertical screen space.

3. **Navigate the 6 Paper Tabs or Toggle Full-Paper Mode:**
   - Click any of the **6 section tabs** (or focus the tab bar and press `ArrowLeft`, `ArrowRight`, `Home`, or `End`; browser `Cmd/Ctrl+F` text searches also auto-open matching hidden panels):
     1. *Kingmaker Set (`Figs 1–2`, `Tables I & BI`)*
     2. *Beauty Contest & Pilots (`Figs 3–4`, `Tables CII–CIII`)*
     3. *Networks & Shapley (`Figs 5 & 8`, `Tables DI–DII`)*
     4. *Section VII Extensions (`Figs 6–7`, `Table CIV`)*
     5. *Empirical NVCA & AI Deals (`Fig 9`, `Tables DIII–DVI` & 15 Single + 2 Quarantined Deals)*
     6. *Quadrature & Proof Audit (`Tables CI & CV`)*
   - Click **"Expand All 6 Sections"** (top-right of the tab bar) to stack all **17 interactive SVG charts** and **14 live tables** into a single continuous scrollable page; click **"Return to Tabbed View"** to collapse back.

4. **Hover, Click-to-Scrub, and Filter Directly on Charts & Empirical Tables:**
   - **Hover Inspection:** Move your cursor across any chart to display a synchronized vertical crosshair and floating readout tooltip across all active curves (or deal metadata on `Figure 9b`).
   - **Click-to-Set Parameters on Charts:**
     - Click anywhere on cost-axis charts (`Figures 1, 2a, 2b, 5, 6a, 7b, 8a, 8b, 9b`) to set **Experiment Cost** $F$ directly to that point.
     - Click anywhere on `Figures 3(a)` or `3(b)` to set **Next-Round Risk Weight** $r$.
     - Click any year on `Figure 9(a)` to load that vintage's estimated **Pareto Exponent** $\hat{\alpha} _ t$.
   - **Interactive Deal Search & Vintage Selection (Tab 5):**
     - Type in the **"Filter by company, backer, or paradigm..."** search box above the 17-record frontier AI table (e.g., `SSI`, `Nvidia`, `Sequoia`, `World Model`) to filter deals live, and **click any deal row** to set $F$ to that round's dollar size.
     - **Click any row in `Table DIII`** (`2015` through `2026-Q1`, complete with provenance badges distinguishing `Exact NVCA/PB` moments from calibrated historical benchmarks) to load its $\hat{\alpha} _ t$ into the simulator.

### Automated Unit & Property-Based Verification ([test_replication.py](test_replication.py))

Run the test suite standalone (including under Python bytecode optimization `-O` or with `coverage.py`) at any time:

```bash
python3 -m unittest test_replication.py -v
python3 -O -m unittest test_replication.py -v
COVERAGE_FILE=/tmp/kingmaking_cov.sqlite python3 -m coverage run --source=kingmaking,main,run_all,script0_symbolic_proofs,script1_propositions_and_calibration,script2_figures_1_to_4,script3_network_and_figure5,script4_generate_pdf,script5_extensions_networks_empirical -m unittest test_replication && COVERAGE_FILE=/tmp/kingmaking_cov.sqlite python3 -m coverage json -o /tmp/kingmaking_cov.json && COVERAGE_FILE=/tmp/kingmaking_cov.sqlite python3 -m coverage report -m && KINGMAKING_COVERAGE_JSON=/tmp/kingmaking_cov.json python3 -m unittest test_replication.TestKingmakingReplication.test_readme_completeness_links_cli_flags_and_counts_accuracy -v
```

The 32 test suites (**`98.6%` statement coverage** — `6,341 / 6,433` statements across `kingmaking/*`, `main.py`, `run_all.py`, and `script0..5.py`, with every file $\ge$ 96% identically in both Git checkouts and `.git`-less source archives and 14 of 17 files at `99%–100%`; note `coverage.py` measures Python statement execution across the 17 `.py` modules—excluding embedded HTML/JavaScript branch coverage, which is verified separately via Node.js `vm` parity tests, and distinct from empirical economic identification—while `main.get_git_provenance()` verifies `--show-toplevel` and canonical `HEAD` tracking to reject `.git`-less archives and unrelated parent Git repositories, with every branch exercised directly by Suites 29–32) validate:
1. **`test_zero_removable_assert_statements_and_require_under_O`:** Parses the AST of every module and stage script to enforce zero `ast.Assert` nodes and verifies `require()` raises `ValidationError` even under `python3 -O`.
2. **`test_config_validation_mode_separation_and_scenario_propagation`:** Tests finiteness, domain bounds, cross-field constraints ($\rho + \phi < 1$), `--mode replicate` rejection of non-baseline flags, and custom `--mode scenario` propagation.
3. **`test_atomic_manifest_and_corrupt_json_rejection`:** Confirms lock-safe atomic `save_results_manifest()` preserves existing keys and raises `ValidationError` on corrupt JSON rather than silently resetting state.
4. **`test_mixed_scalar_and_array_broadcasting`:** Verifies mixed scalar/array NumPy broadcasting across all public analytical functions in `core.py` without `TypeError`.
5. **`test_symbolic_proofs_equations_1_to_20_and_D1_to_D4`:** Re-runs `SymPy` symbolic derivations for Equations `(1)–(20)`, Appendix A, and Propositions `D1–D4` (including global monotone concavity stability of $\pi_y^{\ast}$).
6. **`test_property_based_randomized_parameter_grids`:** Draws **2,500 randomized parameter tuples** $(\alpha, \rho, n, F, r, \pi_y, \pi_p, \Delta, \phi)$ to verify Proposition 1–8 bounds, elasticity sign flips at $F^{\ast}$, beauty-contest inefficiency $\Pi(n) < \bar{\Pi} < \pi_y + n\pi_p$, Equation `(13)` sign transitions, closed-form $\Delta^{\ast}(n)$, and $\Delta_p > \Delta_c$.
7. **`test_appendix_b_pareto_calibration_and_tables`:** Cell-by-cell regression tests against published **Table I** and **Table BI**.
8. **`test_quadrature_convergence_and_propositions_4_to_8`:** Audits multi-order quadrature, composite-grid, tail-cutoff, and zero-precision continuity convergence across $M \in \lbrace 20, 100, 500, 1000, 10000 \rbrace$, funding proportions $m/M \in \lbrace 0.05, 0.25, 0.50 \rbrace$, and $\Pi \in \lbrace 10^{-20}, 0.05, 1.0, 4.5, 50.0 \rbrace$, plus Section IV–VI benchmarks (`29%`, `8%`, `1.8` vs. `3.5`).
9. **`test_formalized_section7_extensions_D1_to_D4`:** Closed-form $n=2$ Milgrom–Weber pivotal tie identity, non-negative $n \ge 3$ winner's-curse shading $\mathrm{WC} _ {\mathrm{piv}}(F) \ge 0$, monotone rising public-background pass-through (`2.4% -> 11.1%`), preemption threshold $\tau^{\ast}$ collapse as $r \to 1$, 10-decimal fixed-point convergence to $\pi_y^{\ast}$, and Bachelier put positivity.
10. **`test_networks_matrix_validation_forced_shapley_and_odd_M`:** Matrix boundary validation (`ValidationError` on invalid/singular correlation matrices and non-row-stochastic neighbor graphs), SPD and high-correlation (`rho0 >= 0.94..0.98`) checks across all four topologies, forced permutation-Shapley accuracy against exact $2^{10}$, $2^{12}$, and $2^{13}$ Shapley values, odd-`M` handling, and exact $F =$ \$1bn outsider-syndicate counterfactuals.
11. **`test_empirical_finite_sample_unbiased_pareto_and_sensitivity_separation`:** Strict deal schema, single-round quarantine (`15` verified single rounds + `2` quarantined multi-round announcements), mandatory 4-level `technical_evidence_status` (`10` strict pre-tech across `8` companies with `$166.5m` median, `1` partner testing, `2` public model announcements, `2` public demo/paper), `date_precision`, `instrument_type`, calendar-date/chronology validation, and RFC-validated `https://` `source_url` checks, official NVCA 2026 Yearbook 2015–2025 fund counts ($N_{2021}=1,621$), simulation-based finite-sample median recovery $\mathrm{Median} _ {R=1500}[S_{k,N}(\tilde{\alpha} _ {\mathrm{FS}})] = S_{\mathrm{obs}}$, unclipped adaptive bootstrap inversion, and 4-moment Global Pareto vs. Lognormal vs. conditional/unconditional Poisson availability diagnostics.
12. **`test_html_safe_script_serialization_and_dual_pdf_build_contract`:** Confirms HTML `<script>` injection escaping (`html_safe_json_dumps`), pure-Python Matplotlib `fallback` PDF build contract, native `latex` `.bib`/`.bbl` compilation, **zero** BibTeX `.blg` warnings, **zero** LaTeX `Overfull \hbox` warnings, zero unresolved `??` citations, and presence of all PDF/PNG figures and Equations `(1)–(20)` inside `outputs/Kingmaking_Replication_Report.pdf`.
13–26. **`test_round3_extreme_boundary_scenarios_and_python_js_parity`–`test_round16_independent_audit_fixes` (14 multi-round audit & empirical validation suites):** Verifies extreme boundary scenarios ($r \to 1$, tiny precisions, $\alpha \to 1$), Eq. (11) category-bias parity, baseline D1–D4 regression locks, custom $\alpha=1.375$ unrounded lookups, custom syndication ($c=3, \gamma=0.5$) & $\pi_p=2$ HTML simulator (`+113.6%` relative pilot gain, `n_S = 9.3`) and PDF macro consistency, isolated baseline test fixtures plus active-manifest parity across all scenario builds, full hidden-parameter reset on preset clicks (`+56.8%` on Paper Baseline after custom `pi_p=2`), exact sub-`$100m` (`$25m`, `$56.5m` displayed as `"$56.5m"`, `$70m`) and `$5bn` transaction selection without log-slider quantization, raw $n(F) < 1$ display (`0.75` at `$5bn`), NVCA synthetic/2026-Q1 provenance gating with unrounded `2025` $\hat{\alpha} _ {\mathrm{Lorenz}} = 1.375913$, conditional 3-branch SSI `$1bn` threshold interpretation, strict calendar-date (`2024-02-31` rejected), composite-key, `valuation > amount`, and SEC Form D EDGAR filing checks (plus Essential AI 17 CFR § 230.503(a)(3)(ii) initial-tranche invariance without unverified Reg S attribution), 60-point numerical-derivative parity (`<1e-8`) of floored vs. continuous Lognormal elasticities, fixed-reference vs. fixed-population Lognormal sensitivity (`$322m` vs. `$725m` at $\kappa=0.25$, `None` when nonexistent), 4-denominator & 4-family 2015–2024 historical NVCA validation (`Weibull` `9/10` 6-bracket KL wins, `Upper-Truncated Pareto` `$3.86m` Med MAE, `35/40` and `36/40` Lognormal-vs-Pareto wins), non-parametric 2025 accounting bounds (`10–11` funds $\ge$ \$1bn, `5` funds $\ge$ \$2bn), per-draw refitted pooled null hypothesis test ($p_{\mathrm{jump}}=0.136, p_{\mathrm{omni,refit}}=0.245, p_{\mathrm{joint}}=0.205$) & row-order-invariant 11-year `2015–2025` mega-fund concentration trend ($p=0.041$), versioned cell-by-cell NVCA observed-moments & 121-cell Yearbook guards + AST zero-duplicated-constant enforcement, exact 25,344-composition 24-node Shapley benchmark (`3.723889656`, `23/24` pointwise & `24/24` Šidák simultaneous 95% coverage), tight discrete upper concave envelope $B_d(\lambda) = 1.840169$ (`17.58%` discrete Jensen gap), 16-pt extreme-mean Poisson quadrature (`<1e-13` JS/Python parity at `lam=1e12`), 4 moment-matched availability distributions, live slider-reactive `Table DVI` with `M_candidates`-scaled discrete selectivity arc elasticity (`-1.2867` baseline, `-2.0523` at $\pi_p=2$), `None`/`N/A` non-stationary spawning bounds ($\eta \ge \delta_y$), 5,000-draw Curveball degree-preserving bipartite network randomization, self-verifying `source_tree_sha256` & `source_git_dirty` provenance, and manifest-synced IEEE-754 JS precision.
27. **`test_full_module_and_stage_coverage_and_edge_branches`:** Exercises environment deserialization, non-blocking lock contention, empty/singleton correlation matrices, extreme PGF limits, BibTeX/SVG/plotting builders, all 14 LaTeX table builders, isolated `script0..5` figure/stage `main()` runners, and `main.py` / `run_all.py` CLI exit codes (`0`, `1`, `2`, `3`) to maintain near-100% statement coverage across the entire repository.
28. **`test_readme_completeness_links_cli_flags_and_counts_accuracy`:** Programmatically verifies that every relative file/image link and Markdown `#anchor` in `README.md` resolves cleanly, all 65 documented Python functions and classes in Section 6 resolve at runtime via `importlib`, all 254 inline/display LaTeX math and currency spans satisfy CommonMark/GitHub/KaTeX rendering invariants, every CLI flag on `main.build_arg_parser()` is documented, all 3 saved `outputs/diagrams/*.svg` files match live generators and PDF page counts byte-for-byte, every LaTeX `\cite*` key in `script4_generate_pdf.py` exists in `bibtex_db.py` (`56` entries), and live dataset, exact `coverage.py` covered/total statement counts, 17-module inventory, `14/17` ($\ge$ 99%) module count, and PDF page counts match `README.md`.
29. **`test_round17_independent_audit_fixes`:** Verifies exact analytical and domain-aware Table DVI log-elasticities near open/closed parameter boundaries (`alpha=1.01`, `rho=0.99`, `psi_pilot=0.99`, `r_risk=0.98`), exact analytical Weibull/Lognormal/Pareto/Truncated-Pareto inverse-survival thresholds down to sub-`$1m` (`$6,561` at `n_ref=1, rho=0.22`), Python/JavaScript half-up funded-project rounding parity (`M=25, 10% -> 3/25 = 12.0%, 15.33%` unfunded), the frozen-2021 out-of-sample `2022–2025` forward distribution validation, Jang & Kaplan (2025, NBER WP 33483) and Gompers et al. (2020, Table 4) bibliographic accuracy, Sakana AI `~JPY 30bn` 3-convention FX invariance, `.git`-less archive vs. verified clean Git checkout provenance states, and negative mutation rejection across `README.md` and saved SVGs.
30. **`test_round18_independent_audit_fixes`:** Verifies adaptive `64/96`-point outer × `14/20`-point Genz Bivariate Normal / `24`-point direct Gauss–Legendre JavaScript quadrature parity (`< 0.0001 pp` max difference vs. Python `exact_prob_winner_funded` across a 67-case extreme parameter grid including `r=0.98, alpha=1.01` at `m=5` and `m=10`), rejection of unrelated parent Git repositories (including gitignored archive subdirectories) and incomplete `HEAD` trees in `main.get_git_provenance()` via disposable Git fixtures (eliminating `.git`-less archive coverage drift), `None`/`N/A` reporting of infeasible core-correlation sensitivity bounds ($\rho_0 + \phi \ge 1$), end-to-end custom CSV/DataFrame propagation across nested distribution helpers, dynamic 0/1/2/3/4-family threshold prose in PDF and simulator tables, cross-artifact provenance parity across JSON, HTML, and PDF `/Info` metadata, and negative README mutations for nonexistent symbol names and tampered coverage statement counts.
31. **`test_round19_independent_audit_fixes`:** Verifies Beta-quantile & spectral Legendre `exact_expected_max_funded_quality()` across large pools up to $M = 10{,}000$ and $m = 5{,}000$ at $\Pi = 0.05$ (`3.8008 > 3.6776` random selection, conditional density conservation, automatic grid refinement, and $\Pi \to 0^+$ / $\Pi \to \infty$ limits), independent Owen's-$T$ bivariate-normal reference integration and $\Pi = 10^{-20}$ zero-precision continuity (`5.000000%`) across Python and Node.js JavaScript, explicit missing/malformed manifest data-unavailable rendering in `kingmaking_simulator.html` (zero obsolete `585` / `2.01` / `$445m` fallback values), and negative mutations rejecting `17/17` ($\ge$ 99%) module inflation, missing `KINGMAKING_COVERAGE_JSON` paths, incomplete coverage-JSON module inventories, and deleted Section 6 symbols or math spans.
32. **`test_round20_independent_audit_fixes`:** Verifies exact apparent ex-post winner selection $G_U(w \mid \tilde{s}) = B(w \mid \tilde{s}) L(w \mid \tilde{s})^{M-m-1}$ across Python `exact_prob_apparent_ex_post_winner()` and JavaScript `exactMaxFundedAndApparentWin()` (enforcing the zero-boost identity `42.9899% == 42.9899%`, positive-boost accuracy `99.9192%` and `90.5396%` against independent numerical integration and Monte Carlo draws, single-unfunded boundary $m = M - 1$, and dynamic zero-boost Table CIV / LaTeX narrative), survival-branch inverse-normal precision and monotonicity across extreme pools ($M = 10^6, m = 1$ at $\Pi \in \lbrace 25.0, 25.001, 100.0 \rbrace$ and $M = 10^7, m = 1, \Pi = 10^6 \to$ `99.7012%`), high-precision single-slot browser–Python parity (`< 1e-6 pp` across $\Pi \in \lbrace 3{,}000, 10{,}000, 10^6 \rbrace$), rejection of economically inconsistent NVCA manifest mutations (duplicate periods, incomplete series, altered `2021` $N=585$ fund count, impossible top-$k$ share $s_k < k/N$, reversed CIs, and un-excluded firm-level rows), and multi-level expected-maximum refinement on economic bound violations ($M = 10^6, m = 999{,}999, \Pi = 0.05 \to 4.862897486$).

---

## 9. Complete Repository Layout & Output Catalog

```text
kingmaking/
├── Kingmaking.pdf                                    # Reference manuscript (read-only, never modified)
├── main.py                                           # Single master CLI entry-point (runs all 7 stages)
├── run_all.py                                        # Backward-compatible CLI alias forwarding to main.py
├── README.md                                         # Architecture, process flows & usage documentation
├── requirements.txt                                  # Pinned Python scientific & PDF inspection dependencies
├── kingmaking/                                       # Modular core domain package
│   ├── __init__.py                                   # KingmakingConfig dataclass & JSON env loader
│   ├── core.py                                       # Propositions 1-6, Tables I & BI, JSON manifest bus
│   ├── quadrature.py                                 # 1D/2D Gauss-Hermite, Gauss-Legendre & order stats
│   ├── networks.py                                   # GLS weights, 4 graph topologies, exact-24/perm Shapley
│   ├── extensions.py                                 # Formalized Section VII solvers (Propositions D1-D4)
│   ├── empirical.py                                  # Deal/NVCA cell guards, 4-family tail benchmarks & Table DVI
│   ├── plotting.py                                   # STIX serif math + Type-42 vector PDF Matplotlib style
│   ├── bibtex_db.py                                  # 56-entry native BibTeX database builder
│   ├── readme_diagrams.py                            # Multicolor vector SVG diagram generator for README.md
│   └── simulator_template.html                       # Zero-dependency interactive HTML simulator template
├── data/
│   ├── frontier_ai_rounds.csv                        # 17 frontier AI records (15 single rounds + 2 quarantined multi-round)
│   ├── nvca_observed_moments.csv                     # 3 published empirical NVCA/PitchBook VC moments
│   ├── nvca_historical_brackets_2015_2025.csv        # 11 official NVCA 2026 Yearbook annual medians & capital-size brackets
│   └── nvca_synthetic_benchmarks.csv                 # 9 synthetic historical VC concentration benchmarks
├── script0_symbolic_proofs.py                        # Stage 1: SymPy proofs (Equations 1-20 & D1-D4)
├── script1_propositions_and_calibration.py           # Stage 2: Propositions 1-6, quadrature, MC, Tables I/BI
├── script2_figures_1_to_4.py                         # Stage 3: Publication Figures 1-4 + empirical overlays
├── script3_network_and_figure5.py                    # Stage 4: Core-periphery network, Props 7-8 & Figure 5
├── script5_extensions_networks_empirical.py          # Stage 5: Extensions D1-D4, topologies, Shapley, Figs 6-9
├── script4_generate_pdf.py                           # Stage 6: BibTeX + pdflatex PDF & HTML simulator build
├── test_replication.py                               # Stage 7: 32-suite (98.6% cov) unit + 2,500-draw property test harness
└── outputs/
    ├── Kingmaking_Replication_Report.pdf             # Compiled 39-page journal-formatted PDF report
    ├── kingmaking_simulator.html                     # Standalone interactive HTML explorer
    ├── replication_results.json                      # Master computational & symbolic verification manifest
    ├── figure1_kingmaker_set.{pdf,png}               # Fig 1: Pareto kingmaker headcount n(F) + AI deals
    ├── figure2_what_kingmakers_know.{pdf,png}        # Fig 2: Effective judgments n_eff(F), |eps(F)| & sensitivity band
    ├── figure3_why_kingmakers_think_alike.{pdf,png}  # Fig 3: Beauty-contest correlation rho(r) & unused info
    ├── figure4_evidence_vs_headcount.{pdf,png}       # Fig 4: Technical pilot boost vs. adding allocators
    ├── figure5_kingmakers_in_network.{pdf,png}       # Fig 5: Core-periphery network peeling + deal overlays
    ├── figure6_prices_and_speed_race.{pdf,png}       # Fig 6: Common-value auction prices & preemption tau*
    ├── figure7_spawning_and_real_options.{pdf,png}   # Fig 7: Dynamic pedigree spawning & Bachelier real options
    ├── figure8_topologies_and_category_bias.{pdf,png}# Fig 8: 4 network topologies & wrong-consensus survival
    ├── figure9_empirical_nvca_and_deals.{pdf,png}    # Fig 9: Observed vs. benchmark NVCA alpha_t & F* bands
    ├── table1_calibration.csv                        # Table I: Calibrated n(F), n_eff(F), F* across alpha, rho
    ├── table_BI_thresholds.csv                       # Table BI: Critical cost threshold F* ($m) grid
    ├── table_D_frontier_deals_annotated.csv          # 17 frontier AI records annotated with model metrics, quarantine & URLs
    ├── table_D_network_topologies.csv                # Peeling comparison across 4 co-investment topologies
    ├── table_D_shapley_attribution.csv               # Exact Shapley vs. marginal removal loss Delta_i
    ├── table_D_nvca_bootstrap_2015_2026.csv          # Lorenz & finite-sample alpha_t + observed 95% CIs
    ├── diagrams/                                     # Multicolor vector SVG architecture & flow diagrams
    │   ├── pipeline_process_flow.svg                 # End-to-end 7-stage execution & verification flow
    │   ├── architecture_tiers.svg                    # Three-tier modular codebase dependency graph
    │   └── code_to_pdf_sequence.svg                  # Shared JSON bus & 4-pass code-to-PDF sequence
    └── latex/
        ├── Kingmaking_Replication_Report.tex         # Master LaTeX manuscript source
        ├── Kingmaking_Replication_Report.bbl         # Compiled BibTeX bibliography
        ├── references.bib                            # 56-entry BibTeX database
        ├── generated_macros.tex                      # Auto-populated \newcommand numerical macros
        └── table_*.tex                               # 12 auto-generated booktabs fragments (+ inline Table I = 13 PDF tables)
```
