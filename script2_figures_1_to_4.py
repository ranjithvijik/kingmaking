"""
Script 2: Generating Publication-Grade Figures 1 to 4 (with Empirical Deal Overlays
          and Frontier Calibration Sensitivity Bands)
Paper: "Kingmaking: How Venture Capitalists Pick Artificial Intelligence Winners"
       Marta Zava (SDA Bocconi School of Management, November 2026)

Ingests ``KingmakingConfig.from_env_or_defaults()`` so every figure honors active parameters
consistently, and labels the Figure 2 envelope honestly as the Frontier Calibration Sensitivity Band.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, FormatStrFormatter

from kingmaking import KingmakingConfig, require
from kingmaking.core import (
    OUTPUT_DIR,
    ceiling_precision,
    effective_judgments,
    elasticity_effective_judgments,
    equilibrium_rho,
    kingmakers_n,
    precision_valuation,
    stage_execution_guard,
    threshold_F_star,
)
from kingmaking.empirical import (
    compute_frontier_sensitivity_band,
    load_and_audit_frontier_deals,
)
from kingmaking.plotting import (
    COL_AMBER,
    COL_BLUE,
    COL_DARK,
    COL_GRAY,
    COL_GREEN,
    COL_PURPLE,
    COL_VERMILION,
    LS_DASHDOT,
    LS_DASHED,
    LS_DOTTED,
    LS_SOLID,
    configure_style,
    save_figure,
    style_axes,
)


def _featured_deal_points(deals_csv_path: str | None = None):
    """Returns curated deduplicated landmark round sizes (F, short_label) present in the deals dataset."""
    deals_df, deals_audit = (
        load_and_audit_frontier_deals()
        if deals_csv_path is None
        else load_and_audit_frontier_deals(csv_path=deals_csv_path)
    )
    canonical_landmarks = [
        (113.0, "Mistral (€105m)"),
        (300.0, "Periodic ($300m)"),
        (500.0, "Poolside ($500m)"),
        (1000.0, "SSI ($1bn)"),
        (2000.0, "SSI / TML ($2bn)"),
    ]
    single_deals_df = deals_df[deals_df["single_round"]].copy()
    csv_amounts = set(np.round(single_deals_df["amount_usd_millions"].to_numpy(dtype=float), 1))
    landmarks = [(amt, lbl) for amt, lbl in canonical_landmarks if round(amt, 1) in csv_amounts]
    if not landmarks:
        feat_df = (
            single_deals_df[single_deals_df["overlay_featured"]]
            if "overlay_featured" in single_deals_df.columns
            else single_deals_df
        )
        if len(feat_df) == 0:
            feat_df = single_deals_df
        seen_amts: set[float] = set()
        for _, row in feat_df.sort_values("amount_usd_millions").iterrows():
            amt_val = float(row["amount_usd_millions"])
            amt_r = round(amt_val, 1)
            if amt_r not in seen_amts:
                seen_amts.add(amt_r)
                comp = str(row.get("company", "Deal")).split()[0]
                landmarks.append((amt_val, f"{comp} (${amt_r:g}m)"))
    return deals_df, deals_audit, landmarks


def generate_figure1(cfg: KingmakingConfig, show_overlays: bool = True) -> None:
    """Figure 1 (p. 11): The Kingmaker Set (with landmark 2023-2025 AI deal markers)."""
    F_min = float(cfg.F_ref)
    F_max = max(5000.0, 5.0 * F_min)
    F = np.geomspace(F_min, F_max, 600)
    deals_df, deals_audit, landmarks = _featured_deal_points()

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    style_axes(ax)

    span_lo = max(F_min, float(deals_audit["cited_round_size_min_m"]))
    span_hi = min(F_max, float(deals_audit["cited_round_size_max_m"]))
    if span_hi > span_lo:
        ax.axvspan(span_lo, span_hi, color="#EFEFEF", alpha=1.0, zorder=0)
        ax.text(
            np.sqrt(span_lo * span_hi),
            max(330.0, 3.3 * cfg.n_ref),
            "Range of pre-product rounds,\n2023 to 2025",
            ha="center",
            va="center",
            fontsize=9.3,
            color="#444444",
            zorder=4,
        )

    specs = [
        (1.10, COL_BLUE, LS_SOLID, 2.0, r"$\alpha = 1.1$"),
        (1.25, COL_VERMILION, LS_DASHED, 2.0, r"$\alpha = 1.25$"),
        (1.40, COL_GREEN, LS_DOTTED, 2.2, r"$\alpha = 1.4$"),
    ]
    if not any(abs(cfg.alpha - s[0]) < 1e-9 for s in specs):
        specs.append((cfg.alpha, COL_PURPLE, LS_SOLID, 2.2, rf"Active $\alpha = {cfg.alpha:.2f}$"))

    for alpha_val, color, ls, lw, lbl in specs:
        n_vals = kingmakers_n(F, alpha=alpha_val, n_ref=cfg.n_ref, F_ref=cfg.F_ref)
        ax.plot(F, n_vals, linestyle=ls, color=color, linewidth=lw, label=lbl, zorder=3)
        ax.text(
            F_max * 1.032,
            float(n_vals[-1]),
            lbl,
            va="center",
            ha="left",
            fontsize=8.8,
            color="#222222",
            clip_on=False,
        )

    n_syn = kingmakers_n(
        F, alpha=cfg.alpha, n_ref=cfg.n_ref, F_ref=cfg.F_ref, c=cfg.c_syndicate, gamma=cfg.gamma_syndicate
    )
    syn_lbl = (
        rf"Syndicates of five, $\alpha = {cfg.alpha:g}$"
        if (abs(cfg.c_syndicate - 5.0) < 1e-9 and abs(cfg.gamma_syndicate - 0.70) < 1e-9)
        else rf"Syndicates ($c={cfg.c_syndicate:g}, \gamma={cfg.gamma_syndicate:g}$), $\alpha = {cfg.alpha:g}$"
    )
    ax.plot(
        F,
        n_syn,
        linestyle=LS_DASHDOT,
        color=COL_GRAY,
        linewidth=1.9,
        label=syn_lbl,
        zorder=3,
    )
    ax.text(
        F_max * 1.032,
        float(n_syn[-1]),
        "Syndicates",
        va="center",
        ha="left",
        fontsize=8.8,
        color="#333333",
        clip_on=False,
    )

    if show_overlays:
        single_deals_df = deals_df[deals_df["single_round"]]
        all_F = single_deals_df["amount_usd_millions"].to_numpy(dtype=float)
        in_dom = all_F[(all_F >= F_min) & (all_F <= F_max)]
        ax.scatter(
            in_dom,
            kingmakers_n(in_dom, alpha=cfg.alpha, n_ref=cfg.n_ref, F_ref=cfg.F_ref),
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
            if F_min <= amt <= F_max:
                n_pt = float(kingmakers_n(amt, alpha=cfg.alpha, n_ref=cfg.n_ref, F_ref=cfg.F_ref))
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
    ax.set_xlim(F_min, F_max)
    ax.set_ylim(0.35, max(620.0, 6.2 * cfg.n_ref))

    xticks = [100, 200, 500, 1000, 2000, 5000]
    ax.xaxis.set_major_locator(FixedLocator(xticks))
    ax.xaxis.set_major_formatter(FixedFormatter(["100", "200", "500", "1,000", "2,000", "5,000"]))
    yticks = [1, 3, 10, 30, 100, 300]
    ax.yaxis.set_major_locator(FixedLocator(yticks))
    ax.yaxis.set_major_formatter(FixedFormatter(["1", "3", "10", "30", "100", "300"]))
    ax.minorticks_off()

    ax.set_xlabel(r"Cost of the first informative experiment, $F$ (\$ millions, log scale)")
    ax.set_ylabel(r"Allocators able to fund it, $n(F)$ (log scale)")
    ax.legend(loc="lower left", frameon=False, handlelength=2.4, fontsize=8.4)

    fig.tight_layout()
    save_figure(fig, "figure1_kingmaker_set")


def generate_figure2(cfg: KingmakingConfig, show_overlays: bool = True) -> None:
    """Figure 2 (p. 14): What the Kingmakers Know (with Frontier Calibration Sensitivity Band & deal markers)."""
    F_min = float(cfg.F_ref)
    F_max = max(5000.0, 5.0 * F_min)
    F = np.geomspace(F_min, F_max, 600)
    alpha = cfg.alpha
    n_F = kingmakers_n(F, alpha=alpha, n_ref=cfg.n_ref, F_ref=cfg.F_ref)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    style_axes(ax1)
    style_axes(ax2)

    if show_overlays:
        bands = compute_frontier_sensitivity_band(
            rho=cfg.rho,
            n_ref=cfg.n_ref,
            F_ref=cfg.F_ref,
            baseline_alpha=cfg.alpha,
        )
        F_b = np.asarray(bands["F_grid"], dtype=float)
        a_lo, a_hi = bands["alpha_sensitivity_range"]
        ax1.fill_between(
            F_b,
            bands["neff_sens_lo"],
            bands["neff_sens_hi"],
            color=COL_VERMILION,
            alpha=0.14,
            zorder=1,
            label=rf"Sensitivity ($\alpha \in [{a_lo:.2f}, {a_hi:.2f}]$)",
        )
        ax2.fill_between(
            F_b,
            bands["elast_sens_lo"],
            bands["elast_sens_hi"],
            color=COL_VERMILION,
            alpha=0.14,
            zorder=1,
        )
        fstar_lo, fstar_hi = bands["F_star_sensitivity_range_m"]
        ax1.axvspan(fstar_lo, fstar_hi, color=COL_VERMILION, alpha=0.06, zorder=0)
        ax2.axvspan(fstar_lo, fstar_hi, color=COL_VERMILION, alpha=0.06, zorder=0)

    specs = [
        (0.05, COL_BLUE, LS_SOLID, 2.0),
        (0.20, COL_VERMILION, LS_DASHED, 2.0),
        (0.50, COL_GREEN, LS_DOTTED, 2.2),
    ]
    if not any(abs(cfg.rho - s[0]) < 1e-9 for s in specs):
        specs.append((cfg.rho, COL_PURPLE, LS_SOLID, 2.2))

    max_ceil = 20.0
    for rho_val, col, ls, lw in specs:
        n_eff = effective_judgments(n_F, rho_val)
        elast = np.abs(elasticity_effective_judgments(n_F, rho_val, alpha=alpha))
        ceiling = 1.0 / rho_val
        max_ceil = max(max_ceil, min(ceiling, 35.0))
        F_star = float(threshold_F_star(alpha, rho_val, n_ref=cfg.n_ref, F_ref=cfg.F_ref))
        n_star = float(kingmakers_n(F_star, alpha=alpha, n_ref=cfg.n_ref, F_ref=cfg.F_ref))
        neff_star = float(effective_judgments(n_star, rho_val))
        elast_star = abs(float(elasticity_effective_judgments(n_star, rho_val, alpha=alpha)))

        ax1.plot(F, n_eff, linestyle=ls, color=col, linewidth=lw, label=rf"$\rho = {rho_val:g}$", zorder=3)
        ax1.axhline(ceiling, color=col, linestyle=LS_DOTTED, linewidth=1.05, alpha=0.8, zorder=2)
        if F_min <= F_star <= F_max:
            ax1.plot(F_star, neff_star, "o", color=col, markersize=5.0, zorder=5)
            ax2.plot(F_star, elast_star, "o", color=col, markersize=5.0, zorder=5)

        ax2.plot(F, elast, linestyle=ls, color=col, linewidth=lw, zorder=3)

    if show_overlays:
        deals_df, _, _ = _featured_deal_points()
        deal_F = deals_df.loc[deals_df["single_round"], "amount_usd_millions"].to_numpy(dtype=float)
        deal_F = deal_F[(deal_F >= F_min) & (deal_F <= F_max)]
        deal_n = kingmakers_n(deal_F, alpha=alpha, n_ref=cfg.n_ref, F_ref=cfg.F_ref)
        ax1.scatter(
            deal_F,
            effective_judgments(deal_n, cfg.rho),
            marker="D",
            s=18,
            facecolor="white",
            edgecolor=COL_VERMILION,
            linewidth=1.0,
            zorder=4,
        )
        ax2.scatter(
            deal_F,
            np.abs(elasticity_effective_judgments(deal_n, cfg.rho, alpha=alpha)),
            marker="D",
            s=18,
            facecolor="white",
            edgecolor=COL_VERMILION,
            linewidth=1.0,
            zorder=4,
        )

    ax1.text(460.0, max_ceil * 0.92, r"dotted lines: ceilings $1/\rho$", fontsize=8.9, color="#555555", zorder=4)
    ax2.axhline(alpha, color=COL_GRAY, linestyle=LS_DOTTED, linewidth=1.1, zorder=2)
    ax2.text(F_min * 1.12, alpha + 0.035, r"tail exponent $\alpha$", fontsize=8.9, color="#555555", zorder=4)

    xticks = [100, 300, 1000, 3000]
    xtick_lbls = ["100", "300", "1,000", "3,000"]
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xlim(F_min, F_max)
        ax.xaxis.set_major_locator(FixedLocator(xticks))
        ax.xaxis.set_major_formatter(FixedFormatter(xtick_lbls))
        ax.minorticks_off()
        ax.set_xlabel(r"$F$ (\$ millions, log scale)")

    ax1.set_ylim(0.0, max(21.5, max_ceil * 1.075))
    if cfg.is_paper_model_params:
        ax1.set_yticks([0, 5, 10, 15, 20])
    ax1.set_ylabel(r"Effective independent judgments, $n_{\mathrm{eff}}$")
    ax1.set_title("(a) What the kingmakers know", loc="left", pad=8)
    ax1.legend(loc="center right", frameon=False, handlelength=2.2, fontsize=8.2)

    ax2.set_ylim(0.0, max(1.38, alpha * 1.12))
    if cfg.is_paper_model_params:
        ax2.set_yticks([0.00, 0.25, 0.50, 0.75, 1.00, 1.25])
    ax2.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax2.set_ylabel(r"Information lost per 1% rise in $F$, $|\varepsilon(F)|$")
    ax2.set_title(r"(b) Information lost as $F$ rises", loc="left", pad=8)

    fig.tight_layout(w_pad=2.2)
    save_figure(fig, "figure2_what_kingmakers_know")


def generate_figure3(cfg: KingmakingConfig) -> None:
    """Figure 3 (p. 18): Why Kingmakers Think Alike."""
    r = np.linspace(0.0, 1.0, 500)
    pi_p = cfg.pi_p
    pi_y = cfg.pi_y
    n = int(cfg.n_core)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3))
    style_axes(ax1)
    style_axes(ax2)

    ratio_specs = [
        (0.10, COL_BLUE, LS_SOLID, 2.0, r"$\pi_y / \pi_p = 0.1$"),
        (0.25, COL_VERMILION, LS_DASHED, 2.0, r"$\pi_y / \pi_p = 0.25$"),
        (0.50, COL_GREEN, LS_DOTTED, 2.2, r"$\pi_y / \pi_p = 0.5$"),
    ]
    active_ratio = pi_y / pi_p
    if not any(abs(active_ratio - s[0]) < 1e-9 for s in ratio_specs):
        ratio_specs.append((active_ratio, COL_PURPLE, LS_SOLID, 2.2, rf"Active $\pi_y / \pi_p = {active_ratio:.2f}$"))

    for ratio, col, ls, lw, lbl in ratio_specs:
        rho_vals = equilibrium_rho(ratio * pi_p, pi_p, r)
        ax1.plot(r, rho_vals, linestyle=ls, color=col, linewidth=lw, label=lbl, zorder=3)

    if not cfg.is_paper_model_params and cfg.r_risk > 0.0:
        ax1.axvline(cfg.r_risk, color=COL_AMBER, linestyle=LS_DOTTED, linewidth=1.2, zorder=2)

    ax1.set_xlim(0.0, 1.015)
    ax1.set_ylim(0.0, 1.04)
    ax1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax1.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax1.set_xlabel(r"Weight on the next round's valuation, $r$")
    ax1.set_ylabel(r"Correlation of judgments, $\rho(r)$")
    ax1.set_title("(a) Financing risk makes kingmakers agree", loc="left", pad=8)
    ax1.legend(loc="upper left", frameon=False, handlelength=2.5, fontsize=8.5)

    Pi_n = precision_valuation(n, pi_y, pi_p, r)
    ceil_r = ceiling_precision(pi_y, pi_p, r)
    eff_val = pi_y + n * pi_p
    eff_pool = np.full_like(r, eff_val)

    ax2.plot(r, eff_pool, linestyle=LS_DASHDOT, color=COL_GRAY, linewidth=1.85, label="Efficient pooling", zorder=3)
    ax2.plot(r, ceil_r, linestyle=LS_DASHED, color=COL_VERMILION, linewidth=2.0, label=r"Ceiling, $n \to \infty$", zorder=3)
    ax2.plot(r, Pi_n, linestyle=LS_SOLID, color=COL_BLUE, linewidth=2.0, label=rf"Average valuation, $n = {n}$", zorder=4)
    if not cfg.is_paper_model_params and cfg.r_risk > 0.0:
        ax2.axvline(cfg.r_risk, color=COL_AMBER, linestyle=LS_DOTTED, linewidth=1.2, label=rf"Active $r = {cfg.r_risk:g}$", zorder=2)

    y_top = max(10.9, float(max(eff_val, np.max(ceil_r))) * 1.06)
    ax2.set_xlim(0.0, 1.015)
    ax2.set_ylim(0.0, y_top)
    ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    if cfg.is_paper_model_params:
        ax2.set_yticks([0, 2, 4, 6, 8, 10])
    ax2.set_xlabel(r"Weight on the next round's valuation, $r$")
    ax2.set_ylabel(r"Precision of the market's ranking, $\Pi$")
    ax2.set_title("(b) ...and leaves information unused", loc="left", pad=8)
    ax2.legend(loc="center right", frameon=False, handlelength=2.5, fontsize=8.5)

    fig.tight_layout(w_pad=2.2)
    save_figure(fig, "figure3_why_kingmakers_think_alike")


def generate_figure4(cfg: KingmakingConfig) -> None:
    """Figure 4 (p. 20): Evidence Versus Headcount."""
    n = np.linspace(1.0, max(60.0, float(cfg.n_core) * 2.0), 400)
    pi_y_base, pi_p_base = cfg.pi_y, cfg.pi_p
    pilot_mult = 1.0 + cfg.pilot_boost
    pilot_lbl = rf"Pilot evidence ($\pi_p$ +{cfg.pilot_boost * 100.0:.0f}%)"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3), sharey=True)
    style_axes(ax1)
    style_axes(ax2)

    scenarios = [
        (pi_y_base, pi_p_base, COL_BLUE, LS_SOLID, 2.0, "Baseline"),
        (pi_y_base, pilot_mult * pi_p_base, COL_VERMILION, LS_DASHED, 2.0, pilot_lbl),
        (2.0 * pi_y_base, pi_p_base, COL_GREEN, LS_DOTTED, 2.2, r"More precise background ($\pi_y \times 2$)"),
    ]

    r_left = 0.0
    r_right = 0.5 if (cfg.is_paper_model_params or abs(cfg.r_risk) < 1e-9) else cfg.r_risk
    right_title = (
        r"(b) Financing risk, $r = 0.5$"
        if abs(r_right - 0.5) < 1e-9
        else rf"(b) Active financing risk, $r = {r_right:g}$"
    )

    y_max = 13.5
    for ax, r_val, title in [
        (ax1, r_left, r"(a) No financing risk, $r = 0$"),
        (ax2, r_right, right_title),
    ]:
        for pi_y, pi_p, col, ls, lw, lbl in scenarios:
            Pi_curve = precision_valuation(n, pi_y, pi_p, r_val)
            ceil_val = float(ceiling_precision(pi_y, pi_p, r_val))
            y_max = max(y_max, ceil_val * 1.10)
            ax.plot(n, Pi_curve, linestyle=ls, color=col, linewidth=lw, label=lbl, zorder=3)
            ax.axhline(ceil_val, color=col, linestyle=LS_DOTTED, linewidth=1.05, alpha=0.8, zorder=2)

        ax.set_xlim(1.0, float(n[-1]))
        if cfg.is_paper_model_params:
            ax.set_xticks([10, 20, 30, 40, 50, 60])
        ax.set_xlabel(r"Number of kingmakers, $n$")
        ax.set_title(title, loc="left", pad=8)

    ax1.set_ylim(0.0, y_max)
    if cfg.is_paper_model_params:
        ax1.set_yticks([0.0, 2.5, 5.0, 7.5, 10.0, 12.5])
    ax1.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax1.set_ylabel(r"Precision of the market's ranking, $\Pi(n)$")

    ax2.legend(loc="upper right", frameon=False, handlelength=2.5, fontsize=8.5)
    ax2.text(float(n[-1]) * 0.975, y_max * 0.67, r"dotted lines: ceilings as $n \to \infty$", ha="right", fontsize=9.0, color="#555555")

    fig.tight_layout(w_pad=1.8)
    save_figure(fig, "figure4_evidence_vs_headcount")


def main() -> None:
    cfg = KingmakingConfig.from_env_or_defaults()
    with stage_execution_guard(OUTPUT_DIR):
        configure_style()
        generate_figure1(cfg, show_overlays=True)
        generate_figure2(cfg, show_overlays=True)
        generate_figure3(cfg)
        generate_figure4(cfg)
        print(f"Figures 1 to 4 (PNG + Type-42 PDF, mode={cfg.mode}) generated in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
