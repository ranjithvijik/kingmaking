"""
Generates publication-grade, multicolor, GitHub-safe vector SVG architecture and
process-flow diagrams for README.md (outputs/diagrams/*.svg).

Design constraints for 100% reliable rendering inside GitHub's <img> CSP sandbox:
  - Pure native SVG 1.1 primitives (<rect>, <path>, <line>, <circle>, <polygon>, <text>).
  - Explicit <polygon> arrowheads (no SVG 2 orient="auto-start-reverse" marker quirks).
  - Zero <script>, zero <foreignObject>, and zero external @import / webfont URLs.
  - Explicit solid #ffffff background canvas so diagrams render crisply in both
    GitHub Light Mode and GitHub Dark Mode without contrast loss.
  - Validated via xml.etree.ElementTree.fromstring() on every build.
"""

import math
import os
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_escape

FONT_SANS = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
FONT_SERIF = "'STIX Two Text', 'Palatino Linotype', Palatino, Georgia, serif"
FONT_MONO = "'JetBrains Mono', 'SF Mono', Menlo, Monaco, Consolas, monospace"


def _card(
    x: float,
    y: float,
    w: float,
    h: float,
    accent: str,
    fill: str,
    badge: str,
    title: str,
    lines: list[str],
    title_mono: bool = False,
    title_size: float | None = None,
) -> str:
    """Renders a rounded card with subtle drop shadow, left color accent, pill badge, and text lines."""
    parts = [
        f'<rect x="{x + 2}" y="{y + 3}" width="{w}" height="{h}" rx="10" fill="#0f172a" fill-opacity="0.055"/>',
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{accent}" stroke-width="1.6"/>',
        f'<rect x="{x}" y="{y}" width="6" height="{h}" rx="3" fill="{accent}"/>',
    ]
    cur_y = y + 21
    if badge:
        bw = max(56, len(badge) * 6.3 + 16)
        parts.append(
            f'<rect x="{x + 14}" y="{y + 9}" width="{bw:.1f}" height="17" rx="8.5" fill="{accent}" fill-opacity="0.14"/>'
        )
        parts.append(
            f'<text x="{x + 14 + bw / 2:.1f}" y="{y + 21}" text-anchor="middle" '
            f'font-family="{FONT_SANS}" font-size="9.8" font-weight="700" fill="{accent}">{xml_escape(badge)}</text>'
        )
        cur_y = y + 41

    t_font = FONT_MONO if title_mono else FONT_SANS
    if title_size is None:
        t_size = 11.1 if (title_mono and len(title) >= 34) else (11.6 if title_mono else 12.4)
    else:
        t_size = title_size
    parts.append(
        f'<text x="{x + 14}" y="{cur_y}" font-family="{t_font}" font-size="{t_size}" '
        f'font-weight="700" fill="#0f172a">{xml_escape(title)}</text>'
    )
    line_y = cur_y + 16
    for ln in lines:
        parts.append(
            f'<text x="{x + 14}" y="{line_y}" font-family="{FONT_SANS}" font-size="10.6" '
            f'fill="#334155">{xml_escape(ln)}</text>'
        )
        line_y += 14.5
    return "\n  ".join(parts)


def _poly_arrow(pts: list[tuple[float, float]], color: str, dashed: bool = False, width: float = 1.9) -> str:
    """Draws a multi-segment polyline ending with a crisp filled triangle arrowhead at pts[-1]."""
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    ang = math.atan2(y2 - y1, x2 - x1)
    head_len = 8.2
    head_half = 4.2
    # Shorten line tip slightly so stroke doesn't poke through triangle apex
    sx2 = x2 - 2.5 * math.cos(ang)
    sy2 = y2 - 2.5 * math.sin(ang)
    adj_pts = list(pts[:-1]) + [(sx2, sy2)]
    d = " ".join(f"{'M' if i == 0 else 'L'} {px:.1f} {py:.1f}" for i, (px, py) in enumerate(adj_pts))
    dash_attr = ' stroke-dasharray="5,3"' if dashed else ""

    bx = x2 - head_len * math.cos(ang)
    by = y2 - head_len * math.sin(ang)
    lx = bx - head_half * math.sin(ang)
    ly = by + head_half * math.cos(ang)
    rx = bx + head_half * math.sin(ang)
    ry = by - head_half * math.cos(ang)

    return (
        f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
        f'stroke-linejoin="round" stroke-linecap="round"{dash_attr}/>\n  '
        f'<polygon points="{x2:.1f},{y2:.1f} {lx:.1f},{ly:.1f} {rx:.1f},{ry:.1f}" fill="{color}"/>'
    )


def build_pipeline_process_flow_svg() -> str:
    """Diagram 1: End-to-End 7-Stage Execution Process Flow."""
    W, H = 1100, 748
    colors = {
        "indigo": "#4338ca",
        "violet": "#7c3aed",
        "blue": "#0072B2",
        "sky": "#0284c7",
        "teal": "#0d9488",
        "emerald": "#059669",
        "amber": "#d97706",
        "purple": "#9333ea",
        "vermilion": "#D55E00",
        "crimson": "#be123c",
    }

    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        f'aria-label="Kingmaking End-to-End 7-Stage Execution Process Flow">',
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>',
        # Header banner (82px tall so legend sits cleanly on top-right above subtitle)
        f'<rect x="2" y="2" width="{W - 4}" height="78" rx="13" fill="#f8fafc"/>',
        f'<line x1="1" y1="80" x2="{W - 1}" y2="80" stroke="#e2e8f0" stroke-width="1.2"/>',
        f'<text x="28" y="30" font-family="{FONT_SERIF}" font-size="17.5" font-weight="700" fill="#0f172a">'
        'End-to-End 7-Stage Execution Pipeline (main.py)</text>',
        f'<text x="28" y="52" font-family="{FONT_SANS}" font-size="11.5" fill="#475569">'
        'Clean-room rebuild from SymPy proofs, quadrature, networks &amp; empirical bootstraps to compiled 31-page PDF and interactive HTML simulator</text>',
    ]

    # Legend pills cleanly aligned top-right (starting around x=520..1074, zero overlap with title ending at x~445)
    legend = [
        ("Orchestrator", "#4338ca"),
        ("Empirical CSVs", "#059669"),
        ("Compute & Figures", "#0072B2"),
        ("JSON State Bus", "#d97706"),
        ("Deliverables", "#be123c"),
        ("Verification", "#0d9488"),
    ]
    lx = W - 24
    for lbl, col in reversed(legend):
        pw = len(lbl) * 6.0 + 22
        lx -= pw
        p.append(f'<rect x="{lx:.1f}" y="14" width="{pw:.1f}" height="20" rx="10" fill="{col}" fill-opacity="0.12" stroke="{col}" stroke-width="1"/>')
        p.append(f'<circle cx="{lx + 9:.1f}" cy="24" r="3.5" fill="{col}"/>')
        p.append(f'<text x="{lx + 17:.1f}" y="27.5" font-family="{FONT_SANS}" font-size="9.8" font-weight="600" fill="#0f172a">{xml_escape(lbl)}</text>')
        lx -= 6

    # 3-column grid: w = 318, cols at x = 34, 391, 748 (total right = 1066, leaving right margin channel x=1082)
    # Row 1 (y = 98): CLI -> Clean Build Prep | Empirical CSVs
    p.append(_card(
        34, 98, 318, 80, "#0f172a", "#f8fafc",
        "ENTRY POINT", "python3 main.py  (or run_all.py)",
        ["Parses CLI flags (--alpha, --rho, --phi, --r-risk, ...)", "Single-command 7-stage master pipeline (~67s)"],
        title_mono=True,
    ))
    p.append(_card(
        391, 98, 318, 80, "#4338ca", "#eef2ff",
        "CLEAN BUILD PREP", "prepare_clean_build() & Config",
        ["Purges stale JSON, .aux/.bbl/.log & old PDF/HTML", "Exports KINGMAKING_CONFIG_JSON to all stages"],
        title_mono=False,
    ))
    p.append(_card(
        748, 98, 318, 80, "#059669", "#ecfdf5",
        "EMPIRICAL INPUTS", "data/ Verified CSV Datasets",
        ["frontier_ai_rounds.csv (16 pre-product AI deals)", "nvca_concentration_2015_2026.csv (12 VC vintages)"],
        title_mono=False,
    ))

    # Row 2 (y = 214): Stage 1 -> Stage 2 -> Stage 3
    p.append(_card(
        34, 214, 318, 94, "#7c3aed", "#f5f3ff",
        "STAGE 1 · SYMPY CAS", "script0_symbolic_proofs.py",
        ["Proves Equations (1)-(20) & 12 Appendix A proofs", "Verifies Propositions D1-D4 to 0 symbolic residual"],
        title_mono=True,
    ))
    p.append(_card(
        391, 214, 318, 94, "#0072B2", "#f0f9ff",
        "STAGE 2 · CORE & QUADRATURE", "script1_propositions_and_calibration.py",
        ["Propositions 1-6, Gauss-Hermite/Legendre & 100k MC", "Exports Table I & Table BI calibration CSVs"],
        title_mono=True,
    ))
    p.append(_card(
        748, 214, 318, 94, "#0284c7", "#f0f9ff",
        "STAGE 3 · CORE FIGURES", "script2_figures_1_to_4.py",
        ["Renders vector Type-42 PDF & PNG Figures 1-4", "Overlays frontier AI deals & 95% bootstrap CIs"],
        title_mono=True,
    ))

    # Row 3 (y = 348): Stage 4 | Shared JSON Bus | Stage 5
    p.append(_card(
        34, 348, 318, 94, "#0d9488", "#f0fdfa",
        "STAGE 4 · CORE-PERIPHERY", "script3_network_and_figure5.py",
        ["GLS precision weights, Schur removal loss Eq. (16)", "Propositions 7-8 & Figure 5 network peeling"],
        title_mono=True,
    ))
    p.append(
        '<rect x="387" y="344" width="326" height="102" rx="13" fill="#fffbeb" stroke="#d97706" stroke-width="2.2" stroke-dasharray="6,3"/>'
    )
    p.append(_card(
        394, 350, 312, 90, "#d97706", "#fffbeb",
        "SHARED STATE BUS", "outputs/replication_results.json",
        ["Atomic JSON merge via save_results_manifest()", "Single source of truth for PDF macros & HTML"],
        title_mono=True,
    ))
    p.append(_card(
        748, 348, 318, 94, "#9333ea", "#faf5ff",
        "STAGE 5 · EXTENSIONS & SHAPLEY", "script5_extensions_networks_empirical.py",
        ["Props D1-D4, 4 network graphs & exact 2^12 Shapley", "B=2,000 NVCA bootstrap, Figures 6-9 & Table D CSVs"],
        title_mono=True,
    ))

    # Row 4 (y = 486): Stage 6 -> PDF Report + HTML Simulator
    p.append(_card(
        34, 486, 350, 96, "#D55E00", "#fff7ed",
        "STAGE 6 · LATEX/BIBTEX & HTML COMPILER", "script4_generate_pdf.py",
        ["Emits generated_macros.tex, 11 booktabs tables & 52-ref .bib", "Runs 4-pass pdflatex + bibtex & injects live HTML JSON"],
        title_mono=True,
    ))
    p.append(_card(
        424, 486, 306, 96, "#be123c", "#fff1f2",
        "FINAL PAPER REPORT", "Kingmaking_Replication_Report.pdf",
        ["31-page journal-formatted PDF (0 TeX/BibTeX warnings)", "Embeds vector Figures 1-9 & all 11 auto-built tables"],
        title_mono=True,
    ))
    p.append(_card(
        760, 486, 306, 96, "#0369a1", "#e0f2fe",
        "INTERACTIVE SIMULATOR", "kingmaking_simulator.html",
        ["Pure-white browser simulator (runs offline via file://)", "All 17 interactive SVG charts, 8 scenarios & 11 tables"],
        title_mono=True,
    ))

    # Row 5 (y = 626): Stage 7 Verification Bar
    p.append(_card(
        130, 626, 840, 94, "#008B65", "#ecfdf5",
        "STAGE 7 · AUTOMATED VERIFICATION & FRESHNESS AUDIT", "test_replication.py  +  verify_final_artifacts()",
        [
            "8 unittest suites: re-verifies SymPy proofs, Table I/BI cell parity, 2,500 randomized property-based parameter draws, SPD matrices & Shapley sum",
            "Inspects compiled 31-page PDF via PyMuPDF (zero '??' citations, Eqs. 1-20, Figs. 1-9) and confirms fresh build mtime across all 21 deliverables",
        ],
        title_mono=True,
    ))

    # Explicit <polygon> arrowheads on every connector
    arrows = [
        ([(352, 138), (390, 138)], "indigo", False),
        ([(550, 178), (550, 196), (193, 196), (193, 213)], "violet", False),
        ([(352, 261), (390, 261)], "blue", False),
        ([(709, 261), (747, 261)], "sky", False),
        ([(907, 178), (907, 213)], "emerald", False),
        ([(1066, 138), (1084, 138), (1084, 395), (1067, 395)], "emerald", True),
        ([(193, 308), (193, 326), (470, 326), (470, 343)], "amber", True),
        ([(550, 308), (550, 343)], "amber", True),
        ([(352, 395), (386, 395)], "amber", True),
        ([(748, 395), (714, 395)], "amber", True),
        ([(907, 308), (907, 333), (120, 333), (120, 347)], "teal", False),
        ([(550, 446), (550, 464), (195, 464), (195, 485)], "vermilion", False),
        ([(907, 442), (907, 471), (265, 471), (265, 485)], "purple", True),
        ([(384, 534), (423, 534)], "crimson", False),
        ([(384, 554), (404, 554), (404, 602), (913, 602), (913, 583)], "sky", False),
        ([(209, 582), (209, 625)], "emerald", False),
        ([(577, 582), (577, 625)], "emerald", False),
        ([(880, 582), (880, 625)], "emerald", False),
    ]
    for pts, col_key, dashed in arrows:
        p.append(_poly_arrow(pts, colors[col_key], dashed=dashed))

    p.append("</svg>\n")
    svg = "\n  ".join(p)
    ET.fromstring(svg)
    return svg


def build_architecture_tiers_svg() -> str:
    """Diagram 2: Three-Tier Modular Codebase Architecture & File Interactions."""
    W, H = 1100, 585
    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        f'aria-label="Three-Tier Modular Codebase Architecture">',
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'<rect x="2" y="2" width="{W - 4}" height="56" rx="13" fill="#f8fafc"/>',
        f'<line x1="1" y1="58" x2="{W - 1}" y2="58" stroke="#e2e8f0" stroke-width="1.2"/>',
        f'<text x="28" y="27" font-family="{FONT_SERIF}" font-size="17.5" font-weight="700" fill="#0f172a">'
        'Three-Tier Modular Codebase Architecture &amp; Package Dependency Graph</text>',
        f'<text x="28" y="46" font-family="{FONT_SANS}" font-size="11.5" fill="#475569">'
        'Strict top-down decoupling: CLI Orchestration (Tier 1)  →  Stage Executables (Tier 2)  →  Reusable Domain Modules &amp; Datasets (Tier 3)</text>',
    ]

    # TIER 1 CONTAINER (y = 72, h = 110)
    p.append(f'<rect x="24" y="72" width="{W - 48}" height="110" rx="12" fill="#eef2ff" fill-opacity="0.65" stroke="#6366f1" stroke-width="1.5"/>')
    p.append(f'<text x="40" y="91" font-family="{FONT_SANS}" font-size="11" font-weight="700" fill="#3730a3">TIER 1 — ORCHESTRATION, CLI ENTRY-POINTS &amp; AUTOMATED VERIFICATION</text>')

    p.append(_card(40, 100, 312, 70, "#4338ca", "#ffffff", "", "main.py", [
        "Master 7-stage runner, CLI parser & mtime verifier",
    ], title_mono=True))
    p.append(_card(394, 100, 312, 70, "#6366f1", "#ffffff", "", "run_all.py", [
        "Backward-compatible CLI alias forwarding to main.py",
    ], title_mono=True))
    p.append(_card(748, 100, 312, 70, "#008B65", "#ffffff", "", "test_replication.py", [
        "8 unittest suites + 2,500-draw property-based tests",
    ], title_mono=True))
    p.append(_poly_arrow([(394, 135), (353, 135)], "#4338ca"))

    # Inter-tier connectors 1 -> 2
    p.append(_poly_arrow([(196, 182), (196, 213)], "#4338ca"))
    p.append(_poly_arrow([(550, 182), (550, 213)], "#4338ca"))
    p.append(_poly_arrow([(904, 182), (904, 213)], "#059669", dashed=True))
    p.append('<rect x="248" y="188" width="256" height="19" rx="9.5" fill="#eef2ff" stroke="#c7d2fe" stroke-width="1"/>')
    p.append(f'<text x="376" y="201" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.8" font-weight="600" fill="#3730a3">KINGMAKING_CONFIG_JSON subprocesses</text>')

    # TIER 2 CONTAINER (y = 214, h = 114)
    p.append(f'<rect x="24" y="214" width="{W - 48}" height="114" rx="12" fill="#f0f9ff" fill-opacity="0.75" stroke="#0284c7" stroke-width="1.5"/>')
    p.append(f'<text x="40" y="233" font-family="{FONT_SANS}" font-size="11" font-weight="700" fill="#075985">TIER 2 — SELF-CONTAINED PIPELINE STAGE SCRIPTS (EXECUTABLE STANDALONE OR VIA MAIN.PY)</text>')

    t2_cards = [
        ("script0_symbolic", "SymPy Proofs (Eqs 1-20)", "#7c3aed"),
        ("script1_props_cal", "Props 1-6, Quad & Tables", "#0072B2"),
        ("script2_figs_1_4", "Vector Figures 1-4 & CIs", "#0284c7"),
        ("script3_net_fig5", "Props 7-8 & Figure 5", "#0d9488"),
        ("script5_extensions", "D1-D4, Shapley, Figs 6-9", "#9333ea"),
        ("script4_gen_pdf", "BibTeX PDF & Simulator", "#D55E00"),
    ]
    for idx, (nm, desc, col) in enumerate(t2_cards):
        cx = 40 + idx * 171
        p.append(_card(cx, 243, 162, 72, col, "#ffffff", f"STAGE {idx + 1}", nm, [desc], title_mono=True, title_size=11.2))

    # Inter-tier connectors 2 -> 3
    for idx in range(6):
        cx = 40 + idx * 171 + 81
        p.append(_poly_arrow([(cx, 328), (cx, 361)], "#0284c7"))
    p.append('<rect x="380" y="335" width="340" height="19" rx="9.5" fill="#ecfdf5" stroke="#a7f3d0" stroke-width="1"/>')
    p.append(f'<text x="550" y="348" text-anchor="middle" font-family="{FONT_SANS}" font-size="10" font-weight="600" fill="#065f46">Direct Python package imports &amp; validated CSV / template reads</text>')

    # TIER 3 CONTAINER (y = 362, h = 200)
    p.append(f'<rect x="24" y="362" width="{W - 48}" height="200" rx="12" fill="#ecfdf5" fill-opacity="0.5" stroke="#059669" stroke-width="1.5"/>')
    p.append(f'<text x="40" y="381" font-family="{FONT_SANS}" font-size="11" font-weight="700" fill="#065f46">TIER 3 — MODULAR DOMAIN PACKAGE (kingmaking/) &amp; VERIFIED EMPIRICAL DATASETS (data/)</text>')

    row_a = [
        ("kingmaking/__init__.py", "KingmakingConfig dataclass", "#475569"),
        ("kingmaking/core.py", "Props 1-6, Tables I/BI, Bus", "#0072B2"),
        ("kingmaking/quadrature.py", "Gauss-Hermite & Order Stats", "#0284c7"),
        ("kingmaking/networks.py", "GLS, 4 Topologies, Shapley", "#0d9488"),
        ("kingmaking/extensions.py", "Auctions, Race, Spawn, Put", "#9333ea"),
    ]
    row_b = [
        ("kingmaking/empirical.py", "Deal Audit & 2k Bootstrap", "#059669"),
        ("kingmaking/plotting.py", "STIX Math & Type-42 PDF", "#0369a1"),
        ("kingmaking/bibtex_db.py", "52-Entry BibTeX Builder", "#b45309"),
        ("simulator_template.html", "17-Chart / 11-Table UI", "#D55E00"),
        ("data/*.csv", "16 AI Deals & 12 Vintages", "#15803d"),
    ]
    for idx, (nm, desc, col) in enumerate(row_a):
        cx = 40 + idx * 206
        p.append(_card(cx, 392, 196, 72, col, "#ffffff", "", nm, [desc], title_mono=True, title_size=11.0))
    for idx, (nm, desc, col) in enumerate(row_b):
        cx = 40 + idx * 206
        p.append(_card(cx, 476, 196, 72, col, "#ffffff", "", nm, [desc], title_mono=True, title_size=11.0))

    p.append("</svg>\n")
    svg = "\n  ".join(p)
    ET.fromstring(svg)
    return svg


def build_code_to_pdf_sequence_svg() -> str:
    """Diagram 3: Shared State Bus & Automated 4-Pass Code-to-PDF / Simulator Sequence."""
    W, H = 1100, 646
    colors = {
        "navy": "#0f172a",
        "violet": "#7c3aed",
        "teal": "#0d9488",
        "amber": "#d97706",
        "vermilion": "#D55E00",
        "emerald": "#059669",
    }
    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        f'aria-label="Automated Code-to-PDF and Interactive Simulator Sequence Diagram">',
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'<rect x="2" y="2" width="{W - 4}" height="56" rx="13" fill="#f8fafc"/>',
        f'<line x1="1" y1="58" x2="{W - 1}" y2="58" stroke="#e2e8f0" stroke-width="1.2"/>',
        f'<text x="28" y="27" font-family="{FONT_SERIF}" font-size="17.5" font-weight="700" fill="#0f172a">'
        'Shared State Bus &amp; Zero-Hardcoding Code-to-PDF / Simulator Sequence</text>',
        f'<text x="28" y="46" font-family="{FONT_SANS}" font-size="11.5" fill="#475569">'
        'Every macro, table cell, citation, vector figure, and interactive HTML dataset flows dynamically through outputs/replication_results.json</text>',
    ]

    actors = [
        ("main.py", "Orchestrator", 104, "#0f172a", "#f8fafc"),
        ("script0/1/3/5", "Math Solvers", 282, "#7c3aed", "#f5f3ff"),
        ("script2/3/5", "Figure Engines", 460, "#0d9488", "#f0fdfa"),
        ("results.json", "JSON State Bus", 638, "#d97706", "#fffbeb"),
        ("script4_pdf", "TeX & HTML Gen", 816, "#D55E00", "#fff7ed"),
        ("pdflatex+bibtex", "TeX Toolchain", 994, "#059669", "#ecfdf5"),
    ]

    # Phase background bands with generous top padding so message #1/#5/#9 never touch headings
    phases = [
        (128, 156, "#eff6ff", "#bfdbfe", "#1e40af", "PHASE 1 — SYMBOLIC, NUMERICAL & FIGURE COMPUTATION"),
        (296, 166, "#fffbeb", "#fde68a", "#92400e", "PHASE 2 — DYNAMIC LATEX MACRO, TABLE, BIBTEX & SIMULATOR GENERATION"),
        (474, 150, "#ecfdf5", "#a7f3d0", "#065f46", "PHASE 3 — 4-PASS NATIVE BIBTEX + PDFLATEX COMPILATION & AUDIT"),
    ]
    for py, ph, bg, brd, tcol, lbl in phases:
        p.append(f'<rect x="24" y="{py}" width="{W - 48}" height="{ph}" rx="10" fill="{bg}" fill-opacity="0.65" stroke="{brd}" stroke-width="1.2"/>')
        p.append(f'<text x="38" y="{py + 19}" font-family="{FONT_SANS}" font-size="10.2" font-weight="700" fill="{tcol}">{xml_escape(lbl)}</text>')

    # Lifelines & Actor Header Boxes
    for name, sub, cx, col, bg in actors:
        p.append(f'<line x1="{cx}" y1="116" x2="{cx}" y2="626" stroke="{col}" stroke-width="1.3" stroke-dasharray="4,4" stroke-opacity="0.45"/>')
        p.append(f'<rect x="{cx - 74}" y="70" width="148" height="46" rx="8" fill="{bg}" stroke="{col}" stroke-width="1.7"/>')
        p.append(f'<text x="{cx}" y="90" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.4" font-weight="700" fill="#0f172a">{xml_escape(name)}</text>')
        p.append(f'<text x="{cx}" y="106" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.2" font-weight="600" fill="{col}">{xml_escape(sub)}</text>')

    # Sequence messages: (step_num, x1, x2, y, color_key, label, dashed)
    msgs = [
        (1, 104, 282, 174, "violet", "Execute SymPy proofs, quadrature, network & bootstrap solvers", False),
        (2, 282, 638, 207, "amber", "save_results_manifest(partial_dict)  [atomic read-merge-write]", False),
        (3, 104, 460, 240, "teal", "Render publication Figures 1-9 with STIX math & deal overlays", False),
        (4, 460, 816, 272, "teal", "Write Type-42 vector PDFs & PNGs  (outputs/figure1..9.pdf)", True),

        (5, 104, 816, 342, "vermilion", "Trigger Stage 6 automated code-to-PDF & HTML simulator build", False),
        (6, 638, 816, 376, "amber", "Load verified computational, symbolic, Shapley & empirical JSON", True),
        (7, 816, 816, 412, "vermilion", "Emit generated_macros.tex, 11 booktabs tables & 52-entry references.bib", False),
        (8, 816, 816, 448, "vermilion", "Inject compact JSON manifest -> outputs/kingmaking_simulator.html", False),

        (9, 816, 994, 520, "emerald", "Pass 1: pdflatex (.aux)  ->  Pass 2: bibtex (compile .bib -> .bbl)", False),
        (10, 816, 994, 558, "emerald", "Passes 3 & 4: pdflatex x2  (resolve citations, equations & refs)", False),
        (11, 994, 104, 598, "emerald", "Deliver 31-page Kingmaking_Replication_Report.pdf -> Stage 7 PyMuPDF audit", True),
    ]

    for num, x1, x2, y, col_key, lbl, dashed in msgs:
        col = colors[col_key]
        bw = len(lbl) * 5.7 + 34
        if x1 == x2:
            p.append(_poly_arrow([(x1, y - 5), (x1 + 38, y - 5), (x1 + 38, y + 11), (x1 + 2, y + 11)], col, dashed=dashed))
            bx = max(38.0, x1 - 14 - bw)
        else:
            p.append(_poly_arrow([(x1, y), (x2, y)], col, dashed=dashed))
            mid = (x1 + x2) / 2
            # Clamp bx strictly inside [38, W - 38 - bw] so no label ever clips left or right!
            bx = min(W - 38.0 - bw, max(38.0, mid - bw / 2))

        p.append(f'<rect x="{bx:.1f}" y="{y - 19}" width="{bw:.1f}" height="16" rx="4" fill="#ffffff" fill-opacity="0.94"/>')
        p.append(f'<circle cx="{bx + 10:.1f}" cy="{y - 11}" r="7.5" fill="{col}"/>')
        p.append(f'<text x="{bx + 10:.1f}" y="{y - 7.5}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.2" font-weight="700" fill="#ffffff">{num}</text>')
        p.append(f'<text x="{bx + 23:.1f}" y="{y - 7}" font-family="{FONT_SANS}" font-size="10.5" font-weight="600" fill="#0f172a">{xml_escape(lbl)}</text>')

    p.append("</svg>\n")
    svg = "\n  ".join(p)
    ET.fromstring(svg)
    return svg


def export_all_readme_diagrams(diagrams_dir: str) -> list[str]:
    """Writes all 3 multicolor SVG diagrams to outputs/diagrams/ and returns their paths."""
    os.makedirs(diagrams_dir, exist_ok=True)
    mapping = {
        "pipeline_process_flow.svg": build_pipeline_process_flow_svg(),
        "architecture_tiers.svg": build_architecture_tiers_svg(),
        "code_to_pdf_sequence.svg": build_code_to_pdf_sequence_svg(),
    }
    written = []
    for fname, content in mapping.items():
        out_path = os.path.join(diagrams_dir, fname)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(content)
        written.append(out_path)
    return written


if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = export_all_readme_diagrams(os.path.join(base, "outputs", "diagrams"))
    for pth in out:
        print("Generated SVG diagram:", pth)
