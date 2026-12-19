# Kingmaking: Venture Capital AI Winner Selection — Complete Replication & Extensions

Computational, symbolic (SymPy), empirical, network, and interactive replication and extension package for:

> **Marta Zava (November 2026)**, *"Kingmaking: How Venture Capitalists Pick Artificial Intelligence Winners"*, SDA Bocconi School of Management.

---

## Key Capabilities

1. **Complete Symbolic & Numerical Paper Replication (`Sections I–VIII`, `Appendices A–C`):**
   - **SymPy Symbolic Proofs ([script0_symbolic_proofs.py](file:///Users/ranjith/Downloads/kingmaking/script0_symbolic_proofs.py)):** Algebraically derives and verifies Equations `(1)`–`(16)`, all 12 Appendix A proofs (`Propositions 1–8`, `Lemma 1`, `Corollaries 1–2`, Winner-takes-most yardsticks, Lorenz inversion), and formalized Section VII extension `Propositions D1–D4` (`Equations 17–20`) to zero symbolic residual.
   - **Exact Quadrature & Monte Carlo ([kingmaking/quadrature.py](file:///Users/ranjith/Downloads/kingmaking/kingmaking/quadrature.py), [script1_propositions_and_calibration.py](file:///Users/ranjith/Downloads/kingmaking/script1_propositions_and_calibration.py)):** Evaluates $\Lambda_{m,M}$ (`2.018205` for $m=5, M=100$), $\Pr(\text{winner funded})$, and $\mathbb{E}[\max_{j\in\text{funded}} q_j]$ via 1D/2D Gauss–Hermite, Gauss–Legendre, and order-statistic quadrature cross-checked against 100,000–200,000 Monte Carlo trials, replicating `Table I` and `Table BI` cell for cell.
2. **Formalized Section VII Theoretical Extensions ([kingmaking/extensions.py](file:///Users/ranjith/Downloads/kingmaking/kingmaking/extensions.py), `Appendix D`, `Figures 6–7`):**
   - **Equilibrium Pre-Product Valuations (`Proposition D1`):** $n(F)$-bidder second-price common-value auction with correlated signals (Milgrom and Weber, 1982), quantifying winner's-curse bid shading and public background variance share $S_{\mathrm{bg}}(n(F), r)$.
   - **Speed vs. Evidence Preemption Race (`Proposition D2`):** Fudenberg–Tirole Poisson preemption hazard yielding the closed-form critical pilot duration $\tau^*(\Delta, r, n)$ (`1.90` months at $r=0$, `3.49` months at $r=0.5$ for $\Delta/\pi_p = +50\%$, collapsing to `0` as $r \to 1$).
   - **Dynamic Entrepreneurial Spawning & Self-Fulfilling Consensus (`Proposition D3`):** Multi-cohort pedigree precision law $\pi_{y,t+1}$ with exact closed-form steady state $\pi_y^*$ (`1.045`, $\rho^* = 0.511$ at $r=0$) and $+1\sigma_q$ compute-boost ex-post divergence.
   - **Staged Pilot-to-Scale Real Options (`Proposition D4`):** Additive welfare decomposition into ex-ante selection gain plus exact Bachelier abandonment put option value at strike $(1-\psi)F$.
3. **Generalized Co-Investment Networks, Shapley Attribution & Category Bias ([kingmaking/networks.py](file:///Users/ranjith/Downloads/kingmaking/kingmaking/networks.py), `Figure 8`, `Tables DI–DII`):**
   - Evaluates peeling across **Core-Periphery** (Proposition 8), **Multi-Community VC Cliques** (Bubna, Das, and Prabhala, 2020), **Scale-Free Preferential Attachment Graphs** (Barabási and Albert, 1999), and **Strategic Cloud Hub-and-Spoke Networks** (FTC, 2025).
   - Compares exact $2^{12}$ and incremental-Schur permutation **Shapley information values** $\psi_i^{\mathrm{Shapley}}$ against marginal removal losses $\Delta_i = g_i^2/[R^{-1}]_{ii}$ (Equation 16), and simulates heterogeneous category-level consensus error (*When the consensus is wrong*).
4. **Empirical Calibration & Bootstrap Uncertainty ([kingmaking/empirical.py](file:///Users/ranjith/Downloads/kingmaking/kingmaking/empirical.py), `Figure 9`, `Table DIII`):**
   - Structured deal dataset ([data/frontier_ai_rounds.csv](file:///Users/ranjith/Downloads/kingmaking/data/frontier_ai_rounds.csv)) of 16 frontier pre-product AI rounds (2023–2025) overlaid onto `Figures 1, 2, 5, 9`.
   - Multi-year NVCA fundraising concentration series ([data/nvca_concentration_2015_2026.csv](file:///Users/ranjith/Downloads/kingmaking/data/nvca_concentration_2015_2026.csv)) with $B=2,000$ parametric Pareto bootstrap confidence intervals on $\hat{\alpha}_t$, $F^*$ (`$1,099m`, 95% CI `[$603m, $1,608m]`), and $n_{\mathrm{eff}}(F)$.
5. **Native BibTeX Code-to-PDF Pipeline & Standalone Interactive Simulator:**
   - [script4_generate_pdf.py](file:///Users/ranjith/Downloads/kingmaking/script4_generate_pdf.py) exports [outputs/latex/references.bib](file:///Users/ranjith/Downloads/kingmaking/outputs/latex/references.bib) (52 entries), runs `pdflatex -> bibtex -> pdflatex -> pdflatex`, and compiles the 31-page journal-formatted [outputs/Kingmaking_Replication_Report.pdf](file:///Users/ranjith/Downloads/kingmaking/outputs/Kingmaking_Replication_Report.pdf) without modifying the reference [Kingmaking.pdf](file:///Users/ranjith/Downloads/kingmaking/Kingmaking.pdf).
   - [outputs/kingmaking_simulator.html](file:///Users/ranjith/Downloads/kingmaking/outputs/kingmaking_simulator.html) provides a zero-dependency interactive HTML explorer with live client-side Gauss–Hermite quadrature, 8 sliders, scenario presets, and 4 tabbed panels.

---

## Project Architecture

```text
kingmaking/
├── Kingmaking.pdf                            # Original reference manuscript (untouched)
├── run_all.py                                # Parameterized CLI runner for full pipeline + tests
├── kingmaking/                               # Modular core Python package
│   ├── __init__.py                           # KingmakingConfig dataclass & environment loader
│   ├── core.py                               # Analytical formulas (Propositions 1-6, Tables I & BI)
│   ├── quadrature.py                         # 1D/2D Gaussian & order-statistic quadrature
│   ├── networks.py                           # Topologies, GLS, exact/perm Shapley & category bias
│   ├── extensions.py                         # Formalized Section VII solvers (Propositions D1-D4)
│   ├── empirical.py                          # Deal dataset audit & 2015-2026 Pareto bootstrap CIs
│   ├── plotting.py                           # STIX serif + Type-42 vector PDF Matplotlib theme
│   └── bibtex_db.py                          # Native BibTeX bibliography generator (52 entries)
├── data/
│   ├── frontier_ai_rounds.csv                # 16 frontier pre-product AI rounds (2023-2025)
│   └── nvca_concentration_2015_2026.csv      # Multi-year NVCA/PitchBook concentration series
├── script0_symbolic_proofs.py                # SymPy verification of Eqs (1)-(20) & all proofs
├── script1_propositions_and_calibration.py   # Numerical/MC verifications & baseline JSON export
├── script2_figures_1_to_4.py                 # Generates Figures 1-4 (with deal overlays & 95% CIs)
├── script3_network_and_figure5.py            # Section VI verifications & Figure 5
├── script5_extensions_networks_empirical.py  # Runs extensions, topologies, Shapley & Figures 6-9
├── script4_generate_pdf.py                   # Generates BibTeX + LaTeX macros/tables & compiles PDF
├── test_replication.py                       # Unit + 2,500-draw property-based parameter-grid tests
└── outputs/
    ├── Kingmaking_Replication_Report.pdf     # Auto-populated 31-page journal-formatted PDF report
    ├── kingmaking_simulator.html             # Standalone interactive HTML explorer
    ├── replication_results.json              # Master computational & symbolic verification manifest
    ├── figure1..9.{png,pdf}                  # 300-DPI PNG + Type-42 vector PDF figures
    ├── table*.csv                            # Exported calibration, deal, topology & Shapley tables
    └── latex/                                # Generated references.bib, macros & booktabs .tex files
```

---

## Quick Start & CLI Usage

Run the complete end-to-end symbolic, numerical, empirical, BibTeX PDF, and property-based test pipeline:

```bash
python3 run_all.py
```

Run with custom model parameters via the CLI:

```bash
python3 run_all.py --alpha 1.15 --rho 0.25 --phi 0.30 --n-ref 100 --bootstrap-draws 2000
```

Run the unit and 2,500-draw property-based test suite directly:

```bash
python3 -m unittest test_replication.py -v
```
