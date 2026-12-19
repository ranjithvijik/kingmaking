"""
Script 2: Generating Publication-Grade Figures 1 to 4 (with Empirical Deal Overlays
          and 95% Parametric Bootstrap Confidence Bands)
Paper: "Kingmaking: How Venture Capitalists Pick Artificial Intelligence Winners"
       Marta Zava (SDA Bocconi School of Management, November 2026)

Replicates Figures 1, 2, 3, and 4 with STIX serif math typography, TrueType
Type-42 vector PDF embedding, exact domains, shared axes, ceiling asymptotes,
threshold F* markers, empirical 2023-2025 frontier AI deal markers, and 95%
bootstrap confidence intervals around F* and n_eff(F).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, FormatStrFormatter

from kingmaking import KingmakingConfig
from kingmaking.core import (
    OUTPUT_DIR,
    ceiling_precision,
    effective_judgments,
    elasticity_effective_judgments,
    equilibrium_rho,
    kingmakers_n,
    precision_valuation,
    threshold_F_star,
)
from kingmaking.empirical import (
    estimate_historical_nvca_trajectory,
    load_and_audit_frontier_deals,
)
from kingmaking.plotting import (
    COL_BLUE,
    COL_DARK,
    COL_GRAY,
    COL_GREEN,
    COL_VERMILION,
    LS_DASHDOT,
    LS_DASHED,
    LS_DOTTED,
    LS_SOLID,
    configure_style,
    save_figure,
    style_axes,
)


def _featured_deal_points():
    """Returns curated deduplicated landmark round sizes (F, short_label) for axis overlays."""
    deals_df, _ = load_and_audit_frontier_deals()
    # Select distinct round sizes across featured pre-product landmarks
    landmarks = [
        (113.0, "Mistral (€105m)"),
        (230.0, "World Labs ($230m)"),
        (500.0, "Poolside ($500m)"),
        (1000.0, "SSI ($1bn)"),
        (2000.0, "SSI / TML ($2bn)"),
    ]
    # Cross-check against CSV presence
    csv_amounts = set(np.round(deals_df["amount_usd_millions"].to_numpy(dtype=float), 1))
    for amt, _ in landmarks:
        assert round(amt, 1) in csv_amounts
    return deals_df, landmarks


def generate_figure1(show_overlays: bool = True):
    """Figure 1 (p. 11): The Kingmaker Set (with landmark 2023-2025 AI deal markers)."""
    F = np.geomspace(100.0, 5000.0, 600)

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    style_axes(ax)

    ax.axvspan(105.0, 2000.0, color="#EFEFEF", alpha=1.0, zorder=0)
    ax.text(
        np.sqrt(105.0 * 2000.0), 330.0,
        "Range of pre-product rounds,\n2023 to 2025",
        ha="center", va="center", fontsize=9.3, color="#444444", zorder=4,
    )

    specs = [
        (1.10, COL_BLUE, LS_SOLID, 2.0, r"$\alpha = 1.1$"),
        (1.25, COL_VERMILION, LS_DASHED, 2.0, r"$\alpha = 1.25$"),
        (1.40, COL_GREEN, LS_DOTTED, 2.2, r"$\alpha = 1.4$"),
    ]
    for alpha, color, ls, lw, lbl in specs:
        n_vals = kingmakers_n(F, alpha=alpha, n_ref=100.0)
        ax.plot(F, n_vals, linestyle=ls, color=color, linewidth=lw, label=lbl, zorder=3)
        ax.text(
            5160.0, n_vals[-1], lbl,
            va="center", ha="left", fontsize=9.0, color="#222222", clip_on=False,
        )

    n_syn = kingmakers_n(F, alpha=1.25, n_ref=100.0, c=5.0, gamma=0.7)
    ax.plot(
        F, n_syn, linestyle=LS_DASHDOT, color=COL_GRAY, linewidth=1.9,
        label=r"Syndicates of five, $\alpha = 1.25$", zorder=3,
    )
    ax.text(
        5160.0, n_syn[-1], "Syndicates",
        va="center", ha="left", fontsize=9.0, color="#333333", clip_on=False,
    )

    if show_overlays:
        deals_df, landmarks = _featured_deal_points()
        all_F = deals_df["amount_usd_millions"].to_numpy(dtype=float)
        in_dom = all_F[(all_F >= 100.0) & (all_F <= 5000.0)]
        ax.scatter(
            in_dom,
            kingmakers_n(in_dom, alpha=1.25, n_ref=100.0),
            marker="D",
            s=22,
            facecolor="white",
            edgecolor=COL_VERMILION,
            linewidth=1.1,
            zorder=5,
            label="Observed neolab rounds (2023–25)",
        )
        offsets = [
            (1.03, 1.38, "left"),
            (1.04, 1.42, "left"),
            (1.04, 1.42, "left"),
            (1.04, 1.45, "left"),
            (0.96, 0.62, "right"),
        ]
        for (amt, lbl), (fx, fy, ha_align) in zip(landmarks, offsets):
            n_pt = kingmakers_n(amt, alpha=1.25, n_ref=100.0)
            ax.annotate(
                lbl,
                xy=(amt, n_pt),
                xytext=(amt * fx, n_pt * fy),
                fontsize=7.8,
                color=COL_DARK,
                ha=ha_align,
                va="center",
                arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.65},
                zorder=6,
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(100.0, 5000.0)
    ax.set_ylim(0.35, 620.0)

    xticks = [100, 200, 500, 1000, 2000, 5000]
    ax.xaxis.set_major_locator(FixedLocator(xticks))
    ax.xaxis.set_major_formatter(FixedFormatter(["100", "200", "500", "1,000", "2,000", "5,000"]))
    yticks = [1, 3, 10, 30, 100, 300]
    ax.yaxis.set_major_locator(FixedLocator(yticks))
    ax.yaxis.set_major_formatter(FixedFormatter(["1", "3", "10", "30", "100", "300"]))
    ax.minorticks_off()

    ax.set_xlabel(r"Cost of the first informative experiment, $F$ (\$ millions, log scale)")
    ax.set_ylabel(r"Allocators able to fund it, $n(F)$ (log scale)")
    ax.legend(loc="lower left", frameon=False, handlelength=2.4, fontsize=8.6)

    fig.tight_layout()
    save_figure(fig, "figure1_kingmaker_set")


def generate_figure2(show_overlays: bool = True):
    """Figure 2 (p. 14): What the Kingmakers Know (with 95% bootstrap CI & deal markers)."""
    F = np.geomspace(100.0, 5000.0, 600)
    alpha = 1.25
    n_F = kingmakers_n(F, alpha=alpha, n_ref=100.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    style_axes(ax1)
    style_axes(ax2)

    if show_overlays:
        cfg = KingmakingConfig.from_env_or_defaults()
        _, bands = estimate_historical_nvca_trajectory(n_boot=cfg.bootstrap_draws, seed=cfg.seed)
        F_b = np.asarray(bands["F_grid"], dtype=float)
        ax1.fill_between(
            F_b,
            bands["neff_rho02_ci95_lo"],
            bands["neff_rho02_ci95_hi"],
            color=COL_VERMILION,
            alpha=0.14,
            zorder=1,
            label=r"95% bootstrap CI ($\rho = 0.2$)",
        )
        ax2.fill_between(
            F_b,
            bands["elast_rho02_ci95_lo"],
            bands["elast_rho02_ci95_hi"],
            color=COL_VERMILION,
            alpha=0.14,
            zorder=1,
        )
        fstar_lo, fstar_hi = bands["F_star_rho02_ci95_m"]
        ax1.axvspan(fstar_lo, fstar_hi, color=COL_VERMILION, alpha=0.06, zorder=0)
        ax2.axvspan(fstar_lo, fstar_hi, color=COL_VERMILION, alpha=0.06, zorder=0)

    specs = [
        (0.05, COL_BLUE, LS_SOLID, 2.0),
        (0.20, COL_VERMILION, LS_DASHED, 2.0),
        (0.50, COL_GREEN, LS_DOTTED, 2.2),
    ]

    for rho, col, ls, lw in specs:
        n_eff = effective_judgments(n_F, rho)
        elast = np.abs(elasticity_effective_judgments(n_F, rho, alpha=alpha))
        ceiling = 1.0 / rho
        F_star = threshold_F_star(alpha, rho, n_ref=100.0)
        n_star = kingmakers_n(F_star, alpha=alpha, n_ref=100.0)
        neff_star = effective_judgments(n_star, rho)
        elast_star = abs(elasticity_effective_judgments(n_star, rho, alpha=alpha))

        ax1.plot(F, n_eff, linestyle=ls, color=col, linewidth=lw, label=rf"$\rho = {rho}$", zorder=3)
        ax1.axhline(ceiling, color=col, linestyle=LS_DOTTED, linewidth=1.05, alpha=0.8, zorder=2)
        ax1.plot(F_star, neff_star, "o", color=col, markersize=5.0, zorder=5)

        ax2.plot(F, elast, linestyle=ls, color=col, linewidth=lw, zorder=3)
        ax2.plot(F_star, elast_star, "o", color=col, markersize=5.0, zorder=5)

    if show_overlays:
        deals_df, _ = _featured_deal_points()
        deal_F = deals_df["amount_usd_millions"].to_numpy(dtype=float)
        deal_F = deal_F[(deal_F >= 100.0) & (deal_F <= 5000.0)]
        deal_n = kingmakers_n(deal_F, alpha=alpha, n_ref=100.0)
        ax1.scatter(
            deal_F,
            effective_judgments(deal_n, 0.20),
            marker="D",
            s=18,
            facecolor="white",
            edgecolor=COL_VERMILION,
            linewidth=1.0,
            zorder=4,
        )
        ax2.scatter(
            deal_F,
            np.abs(elasticity_effective_judgments(deal_n, 0.20, alpha=alpha)),
            marker="D",
            s=18,
            facecolor="white",
            edgecolor=COL_VERMILION,
            linewidth=1.0,
            zorder=4,
        )

    ax1.text(460.0, 18.4, r"dotted lines: ceilings $1/\rho$", fontsize=8.9, color="#555555", zorder=4)
    ax2.axhline(alpha, color=COL_GRAY, linestyle=LS_DOTTED, linewidth=1.1, zorder=2)
    ax2.text(112.0, alpha + 0.035, r"tail exponent $\alpha$", fontsize=8.9, color="#555555", zorder=4)

    xticks = [100, 300, 1000, 3000]
    xtick_lbls = ["100", "300", "1,000", "3,000"]
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xlim(100.0, 5000.0)
        ax.xaxis.set_major_locator(FixedLocator(xticks))
        ax.xaxis.set_major_formatter(FixedFormatter(xtick_lbls))
        ax.minorticks_off()
        ax.set_xlabel(r"$F$ (\$ millions, log scale)")

    ax1.set_ylim(0.0, 21.5)
    ax1.set_yticks([0, 5, 10, 15, 20])
    ax1.set_ylabel(r"Effective independent judgments, $n_{\mathrm{eff}}$")
    ax1.set_title("(a) What the kingmakers know", loc="left", pad=8)
    ax1.legend(loc="center right", frameon=False, handlelength=2.3, fontsize=8.5)

    ax2.set_ylim(0.0, 1.38)
    ax2.set_yticks([0.00, 0.25, 0.50, 0.75, 1.00, 1.25])
    ax2.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax2.set_ylabel(r"Information lost per 1% rise in $F$, $|\varepsilon(F)|$")
    ax2.set_title(r"(b) Information lost as $F$ rises", loc="left", pad=8)

    fig.tight_layout(w_pad=2.2)
    save_figure(fig, "figure2_what_kingmakers_know")


def generate_figure3():
    """Figure 3 (p. 18): Why Kingmakers Think Alike."""
    r = np.linspace(0.0, 1.0, 500)
    pi_p = 1.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3))
    style_axes(ax1)
    style_axes(ax2)

    ratio_specs = [
        (0.10, COL_BLUE, LS_SOLID, 2.0, r"$\pi_y / \pi_p = 0.1$"),
        (0.25, COL_VERMILION, LS_DASHED, 2.0, r"$\pi_y / \pi_p = 0.25$"),
        (0.50, COL_GREEN, LS_DOTTED, 2.2, r"$\pi_y / \pi_p = 0.5$"),
    ]
    for ratio, col, ls, lw, lbl in ratio_specs:
        rho_vals = equilibrium_rho(ratio * pi_p, pi_p, r)
        ax1.plot(r, rho_vals, linestyle=ls, color=col, linewidth=lw, label=lbl, zorder=3)

    ax1.set_xlim(0.0, 1.015)
    ax1.set_ylim(0.0, 1.04)
    ax1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax1.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax1.set_xlabel(r"Weight on the next round's valuation, $r$")
    ax1.set_ylabel(r"Correlation of judgments, $\rho(r)$")
    ax1.set_title("(a) Financing risk makes kingmakers agree", loc="left", pad=8)
    ax1.legend(loc="upper left", frameon=False, handlelength=2.5)

    pi_y = 0.25
    n = 10
    Pi_n = precision_valuation(n, pi_y, pi_p, r)
    ceil_r = ceiling_precision(pi_y, pi_p, r)
    eff_pool = np.full_like(r, pi_y + n * pi_p)

    ax2.plot(r, eff_pool, linestyle=LS_DASHDOT, color=COL_GRAY, linewidth=1.85, label="Efficient pooling", zorder=3)
    ax2.plot(r, ceil_r, linestyle=LS_DASHED, color=COL_VERMILION, linewidth=2.0, label=r"Ceiling, $n \to \infty$", zorder=3)
    ax2.plot(r, Pi_n, linestyle=LS_SOLID, color=COL_BLUE, linewidth=2.0, label="Average valuation, $n = 10$", zorder=4)

    ax2.set_xlim(0.0, 1.015)
    ax2.set_ylim(0.0, 10.9)
    ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax2.set_yticks([0, 2, 4, 6, 8, 10])
    ax2.set_xlabel(r"Weight on the next round's valuation, $r$")
    ax2.set_ylabel(r"Precision of the market's ranking, $\Pi$")
    ax2.set_title("(b) ...and leaves information unused", loc="left", pad=8)
    ax2.legend(loc="center right", frameon=False, handlelength=2.5)

    fig.tight_layout(w_pad=2.2)
    save_figure(fig, "figure3_why_kingmakers_think_alike")


def generate_figure4():
    """Figure 4 (p. 20): Evidence Versus Headcount (shared y-axis across r=0 and r=0.5)."""
    n = np.linspace(1.0, 60.0, 400)
    pi_y_base, pi_p_base = 0.25, 1.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3), sharey=True)
    style_axes(ax1)
    style_axes(ax2)

    scenarios = [
        (pi_y_base, pi_p_base, COL_BLUE, LS_SOLID, 2.0, "Baseline"),
        (pi_y_base, 1.5 * pi_p_base, COL_VERMILION, LS_DASHED, 2.0, r"Pilot evidence ($\pi_p$ +50%)"),
        (2.0 * pi_y_base, pi_p_base, COL_GREEN, LS_DOTTED, 2.2, r"More precise background ($\pi_y \times 2$)"),
    ]

    for ax, r_val, title in [
        (ax1, 0.0, r"(a) No financing risk, $r = 0$"),
        (ax2, 0.5, r"(b) Financing risk, $r = 0.5$"),
    ]:
        for pi_y, pi_p, col, ls, lw, lbl in scenarios:
            Pi_curve = precision_valuation(n, pi_y, pi_p, r_val)
            ceil_val = ceiling_precision(pi_y, pi_p, r_val)
            ax.plot(n, Pi_curve, linestyle=ls, color=col, linewidth=lw, label=lbl, zorder=3)
            ax.axhline(ceil_val, color=col, linestyle=LS_DOTTED, linewidth=1.05, alpha=0.8, zorder=2)

        ax.set_xlim(1.0, 60.0)
        ax.set_xticks([10, 20, 30, 40, 50, 60])
        ax.set_xlabel(r"Number of kingmakers, $n$")
        ax.set_title(title, loc="left", pad=8)

    ax1.set_ylim(0.0, 13.5)
    ax1.set_yticks([0.0, 2.5, 5.0, 7.5, 10.0, 12.5])
    ax1.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax1.set_ylabel(r"Precision of the market's ranking, $\Pi(n)$")

    ax2.legend(loc="upper right", frameon=False, handlelength=2.5)
    ax2.text(58.5, 9.0, r"dotted lines: ceilings as $n \to \infty$", ha="right", fontsize=9.0, color="#555555")

    fig.tight_layout(w_pad=1.8)
    save_figure(fig, "figure4_evidence_vs_headcount")


def main():
    configure_style()
    generate_figure1(show_overlays=True)
    generate_figure2(show_overlays=True)
    generate_figure3()
    generate_figure4()
    print(f"Figures 1 to 4 (PNG + Type-42 PDF with empirical overlays & 95% CIs) generated in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
