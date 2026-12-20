"""
Empirical Calibration, Deal-Level Frontier AI Dataset Validation, Finite-Sample
Median-Unbiased Pareto Estimation, Firm/Fund Unit Harmonization, and Frontier
Calibration Sensitivity Ranges (2015-2026).

Statistical design principles:
  1. Continuum vs. Finite-Sample Estimators: Reports both Zava (2026) Appendix B's
     continuum Lorenz inversion alpha_lorenz = 1 / [1 - ln(S)/ln(p)] AND the exact
     finite-sample median-unbiased minimum-distance estimator alpha_fs_hat satisfying
     Median[S_{k,N}(alpha_fs_hat)] = S_obs, so simulated N-fund draws at alpha_fs_hat
     reproduce the observed top-k share without downward finite-sample bias.
  2. Genuine Unshifted Parametric Bootstrap: Confidence intervals are computed ONLY
     for observed published moments (is_observed == True) by drawing B samples of size N
     from Pareto(alpha_fs_hat) and applying the exact same finite-sample inverse mapping
     without any ad-hoc centering or clipping shift. Synthetic historical benchmark rows
     (calibrated_historical_benchmark) never receive sampling confidence intervals.
  3. Frontier Calibration Sensitivity Band: Separates cross-vintage calibration range
     (alpha in [1.10, 1.40], dynamically evaluated at active rho and n_ref) from
     single-vintage sampling confidence intervals, and harmonizes Q1 2026's 5-firms /
     172-funds numerator/denominator units across k_funds in {5, 6, 7, 8, 10}.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy import optimize

from kingmaking import require
from kingmaking.core import (
    effective_judgments,
    elasticity_effective_judgments,
    kingmakers_n,
    pareto_alpha_from_top_share,
    threshold_F_star,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DEALS_CSV_PATH = os.path.join(DATA_DIR, "frontier_ai_rounds.csv")
NVCA_CSV_PATH = os.path.join(DATA_DIR, "nvca_concentration_2015_2026.csv")


def load_and_audit_frontier_deals(csv_path: str = DEALS_CSV_PATH) -> tuple[pd.DataFrame, dict]:
    """
    Loads data/frontier_ai_rounds.csv, validates schema and primary source URLs,
    audits missing/NULL values, and creates a non-destructive valuation_missing
    indicator column so all pre-product deals are retained for round-size F calibration.
    """
    df = pd.read_csv(csv_path)
    required_cols = {
        "deal_id",
        "company",
        "round_type",
        "date",
        "amount_usd_millions",
        "valuation_usd_millions",
        "category",
        "pre_product",
        "cited_in_paper",
        "lead_or_key_backers",
        "overlay_featured",
        "data_provenance",
        "source_url",
    }
    missing_cols = required_cols - set(df.columns)
    require(not missing_cols, f"Missing required columns in frontier_ai_rounds.csv: {sorted(missing_cols)}")

    null_counts = df.isna().sum().to_dict()
    require(
        int(null_counts["amount_usd_millions"]) == 0,
        "Critical target amount_usd_millions contains unexpected NULLs.",
    )
    require(
        bool((df["amount_usd_millions"] > 0.0).all()),
        "All deal round amounts must be strictly positive.",
    )
    require(
        int(null_counts["source_url"]) == 0
        and bool(df["source_url"].astype(str).str.startswith("https://").all()),
        "Every deal in frontier_ai_rounds.csv must carry a valid https:// source_url.",
    )

    df["valuation_missing"] = df["valuation_usd_millions"].isna().astype(int)
    df["valuation_to_round_multiple"] = np.where(
        df["valuation_missing"] == 0,
        df["valuation_usd_millions"] / df["amount_usd_millions"],
        np.nan,
    )

    audit_summary = {
        "n_deals": int(len(df)),
        "n_cited_in_paper": int(df["cited_in_paper"].sum()),
        "n_overlay_featured": int(df["overlay_featured"].sum()),
        "n_verified_source_urls": int(df["source_url"].notna().sum()),
        "null_counts_by_column": {k: int(v) for k, v in null_counts.items()},
        "missing_handling_policy": (
            "Retained all rows; added valuation_missing binary indicator for undisclosed "
            "post-money valuations without imputing synthetic prices."
        ),
        "round_size_min_m": float(df["amount_usd_millions"].min()),
        "round_size_median_m": float(df["amount_usd_millions"].median()),
        "round_size_max_m": float(df["amount_usd_millions"].max()),
        "median_valuation_multiple": float(np.nanmedian(df["valuation_to_round_multiple"])),
    }
    return df, audit_summary


def _prepare_exp_order_stats(u_draws: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Transforms common uniforms U in (0, 1] into standard exponentials E = -ln(U),
    pre-extracting row maxima (for overflow-free exponentiation at any alpha > 1)
    and the exact top-k columns (invariant across all alpha > 0 by monotonicity of exp(E/alpha)).
    """
    e_all = -np.log(u_draws)
    e_max = np.max(e_all, axis=1, keepdims=True)
    e_shifted = e_all - e_max
    top_shifted = np.partition(e_shifted, -int(top_k), axis=1)[:, -int(top_k):]
    return e_shifted, top_shifted


def _top_k_shares_from_shifted_exp(e_shifted: np.ndarray, top_shifted: np.ndarray, alpha: float) -> np.ndarray:
    """Overflow-free evaluation of sample top-k Pareto share sum_{top k} K / sum_all K."""
    inv_a = 1.0 / float(alpha)
    num = np.sum(np.exp(top_shifted * inv_a), axis=1)
    den = np.sum(np.exp(e_shifted * inv_a), axis=1)
    return num / den


def finite_sample_median_unbiased_pareto_alpha(
    total_funds: int,
    top_k: int,
    observed_top_share: float,
    n_mc: int = 1500,
    seed: int = 2026,
    prepared_crn: tuple[np.ndarray, np.ndarray] | None = None,
) -> float:
    """
    Solves for the finite-sample median-unbiased Pareto exponent alpha_fs_hat > 0 at which
    the median top-k capital share across N = total_funds i.i.d. Pareto(alpha_fs_hat) draws
    equals observed_top_share:
        Median[ S_{k,N}(alpha_fs_hat) ] == observed_top_share.

    Unlike continuum Lorenz inversion (which algebraically forces alpha > 1 even when a
    finite sample exhibits super-Zipf concentration), finite-sample order statistics are
    well-defined for all alpha > 0, eliminating boundary truncation and matching S_obs.
    """
    require(1 <= top_k < total_funds, f"Require 1 <= top_k < total_funds, got k={top_k}, N={total_funds}.")
    p = float(top_k) / float(total_funds)
    require(p < observed_top_share < 1.0, f"Require p < share < 1, got share={observed_top_share}, p={p}.")

    if prepared_crn is None:
        rng = np.random.default_rng(seed)
        u_crn = rng.uniform(low=1e-12, high=1.0, size=(int(n_mc), int(total_funds)))
        e_shifted, top_shifted = _prepare_exp_order_stats(u_crn, top_k)
    else:
        e_shifted, top_shifted = prepared_crn

    alpha_min = 0.15
    alpha_max = 12.0

    def obj(a: float) -> float:
        return float(np.median(_top_k_shares_from_shifted_exp(e_shifted, top_shifted, a)) - observed_top_share)

    val_lo = obj(alpha_min)
    require(val_lo >= 0.0, f"Observed share {observed_top_share} exceeds simulated median even at alpha={alpha_min}.")
    val_hi = obj(alpha_max)
    while val_hi >= 0.0 and alpha_max < 60.0:
        alpha_max *= 2.0
        val_hi = obj(alpha_max)
    require(val_hi <= 0.0, f"Observed share {observed_top_share} below simulated median even at alpha={alpha_max}.")
    return float(optimize.brentq(obj, alpha_min, alpha_max, xtol=1e-5, rtol=1e-5))


def bootstrap_pareto_alpha_ci(
    total_funds: int,
    top_k: int,
    observed_top_share: float,
    n_boot: int = 2000,
    seed: int = 2026,
    compute_ci: bool = True,
) -> dict:
    """
    Computes both:
      - ``alpha_lorenz``: Continuum Lorenz inversion 1 / [1 - ln(S)/ln(p)] (Appendix B).
      - ``alpha_hat`` (``alpha_fs_unbiased``): Finite-sample median-unbiased Pareto exponent
        whose simulated N-fund median top-k share matches ``observed_top_share``.

    When ``compute_ci=True``, runs an unshifted parametric bootstrap around ``alpha_fs_unbiased``:
      1. Draws ``n_boot`` independent samples of size ``total_funds`` from ``Pareto(alpha_fs_unbiased)``.
      2. Applies the exact same monotone finite-sample median-unbiased inverse mapping to each
         simulated share ``S*_b`` (without centering shifts or artificial clipping).
    """
    p = float(top_k) / float(total_funds)
    alpha_lorenz = pareto_alpha_from_top_share(p, observed_top_share)

    crn_rng = np.random.default_rng(seed)
    n_crn = 1500 if compute_ci else 800
    u_crn = crn_rng.uniform(low=1e-12, high=1.0, size=(n_crn, int(total_funds)))
    prepared = _prepare_exp_order_stats(u_crn, top_k)
    e_shifted, top_shifted = prepared

    alpha_fs = finite_sample_median_unbiased_pareto_alpha(
        total_funds=total_funds,
        top_k=top_k,
        observed_top_share=observed_top_share,
        prepared_crn=prepared,
    )
    sim_median_at_fs = float(np.median(_top_k_shares_from_shifted_exp(e_shifted, top_shifted, alpha_fs)))
    sim_median_at_lorenz = float(np.median(_top_k_shares_from_shifted_exp(e_shifted, top_shifted, alpha_lorenz)))

    if not compute_ci:
        return {
            "p_fraction": p,
            "observed_share": float(observed_top_share),
            "alpha_lorenz": float(alpha_lorenz),
            "alpha_hat": float(alpha_fs),
            "alpha_fs_unbiased": float(alpha_fs),
            "sim_median_share_at_fs": sim_median_at_fs,
            "sim_median_share_at_lorenz": sim_median_at_lorenz,
            "alpha_se": None,
            "alpha_ci95_lo": None,
            "alpha_ci95_hi": None,
            "boot_samples": np.array([], dtype=float),
        }

    # Build monotone lookup curve S_median(alpha) on pre-extracted order statistics over log(alpha)
    log_a_grid = np.linspace(np.log(0.20), np.log(12.0), 72)
    alpha_grid = np.exp(log_a_grid)
    med_shares_grid = np.array(
        [float(np.median(_top_k_shares_from_shifted_exp(e_shifted, top_shifted, a))) for a in alpha_grid],
        dtype=float,
    )
    med_shares_asc = np.maximum.accumulate(med_shares_grid[::-1])
    log_a_for_asc = log_a_grid[::-1]

    # Independent bootstrap stream (distinct from u_crn) drawn at true finite-sample point estimate alpha_fs
    boot_rng = np.random.default_rng(seed + 104729)
    u_boot = boot_rng.uniform(low=1e-12, high=1.0, size=(int(n_boot), int(total_funds)))
    e_boot, top_boot = _prepare_exp_order_stats(u_boot, top_k)
    sim_shares_boot = _top_k_shares_from_shifted_exp(e_boot, top_boot, alpha_fs)

    # Invert S*_b -> alpha*_b via the unshifted monotone finite-sample median-share map
    log_a_boot = np.interp(
        np.clip(sim_shares_boot, med_shares_asc[0], med_shares_asc[-1]),
        med_shares_asc,
        log_a_for_asc,
    )
    alpha_boot_samples = np.exp(log_a_boot)

    ci_lo, ci_hi = np.percentile(alpha_boot_samples, [2.5, 97.5])
    se_alpha = float(np.std(alpha_boot_samples, ddof=1))

    return {
        "p_fraction": p,
        "observed_share": float(observed_top_share),
        "alpha_lorenz": float(alpha_lorenz),
        "alpha_hat": float(alpha_fs),
        "alpha_fs_unbiased": float(alpha_fs),
        "sim_median_share_at_fs": sim_median_at_fs,
        "sim_median_share_at_lorenz": sim_median_at_lorenz,
        "alpha_se": se_alpha,
        "alpha_ci95_lo": float(ci_lo),
        "alpha_ci95_hi": float(ci_hi),
        "boot_samples": alpha_boot_samples,
    }


def estimate_historical_nvca_trajectory(
    csv_path: str = NVCA_CSV_PATH,
    rho: float = 0.20,
    n_ref: float = 100.0,
    F_ref: float = 100.0,
    baseline_alpha: float = 1.25,
    n_boot: int = 2000,
    seed: int = 2026,
) -> tuple[pd.DataFrame, dict]:
    """
    Loads data/nvca_concentration_2015_2026.csv, separates observed published NVCA/PitchBook
    moments from synthetic calibrated historical benchmarks, computes finite-sample
    median-unbiased and continuum Lorenz exponents, performs Q1 2026 firm-to-fund unit
    harmonization, and constructs the deterministic Frontier Calibration Sensitivity Band.
    """
    df = pd.read_csv(csv_path)
    require(not bool(df.isna().any().any()), "Unexpected NULL values in nvca_concentration_2015_2026.csv.")

    records = []
    observed_vintage_cis = {}

    for idx, row in df.iterrows():
        provenance = str(row["data_provenance"])
        is_obs = bool(row["is_observed"]) if "is_observed" in df.columns else (
            provenance != "calibrated_historical_benchmark"
        )
        b_res = bootstrap_pareto_alpha_ci(
            total_funds=int(row["total_funds"]),
            top_k=int(row["top_k_count"]),
            observed_top_share=float(row["top_k_capital_share"]),
            n_boot=n_boot,
            seed=seed + int(idx) * 31,
            compute_ci=is_obs,
        )
        fstar_lorenz = float(threshold_F_star(b_res["alpha_lorenz"], rho=rho, n_ref=n_ref, F_ref=F_ref))
        fstar_fs = float(threshold_F_star(b_res["alpha_fs_unbiased"], rho=rho, n_ref=n_ref, F_ref=F_ref))

        if is_obs and b_res["boot_samples"].size > 0:
            fstar_samples = float(F_ref) * ((float(n_ref) * float(rho)) ** (1.0 / b_res["boot_samples"]))
            # Note: smaller alpha -> larger F*, so 2.5th/97.5th percentiles of F* map cleanly
            fstar_lo, fstar_hi = np.percentile(fstar_samples, [2.5, 97.5])
            fstar_lo_f: float | None = float(fstar_lo)
            fstar_hi_f: float | None = float(fstar_hi)
            observed_vintage_cis[str(row["period"])] = {
                "total_funds": int(row["total_funds"]),
                "top_k_count": int(row["top_k_count"]),
                "unit_type": str(row.get("unit_type", "funds")),
                "observed_top_share": float(row["top_k_capital_share"]),
                "alpha_lorenz": b_res["alpha_lorenz"],
                "alpha_fs_unbiased": b_res["alpha_fs_unbiased"],
                "sim_median_share_at_fs": b_res["sim_median_share_at_fs"],
                "sim_median_share_at_lorenz": b_res["sim_median_share_at_lorenz"],
                "alpha_ci95": [float(b_res["alpha_ci95_lo"]), float(b_res["alpha_ci95_hi"])],
                "F_star_fs_m": fstar_fs,
                "F_star_lorenz_m": fstar_lorenz,
                "F_star_ci95_m": [float(fstar_lo), float(fstar_hi)],
            }
        else:
            fstar_lo_f = np.nan
            fstar_hi_f = np.nan

        records.append({
            "period": str(row["period"]),
            "year_numeric": float(row["year_numeric"]),
            "total_funds": int(row["total_funds"]),
            "top_k_count": int(row["top_k_count"]),
            "unit_type": str(row.get("unit_type", "funds")),
            "is_observed": is_obs,
            "top_k_capital_share": float(row["top_k_capital_share"]),
            "total_commitments_usd_bn": float(row["total_commitments_usd_bn"]),
            "data_provenance": provenance,
            "alpha_lorenz": b_res["alpha_lorenz"],
            "alpha_hat": b_res["alpha_fs_unbiased"],
            "alpha_fs_unbiased": b_res["alpha_fs_unbiased"],
            "sim_median_share_at_fs": b_res["sim_median_share_at_fs"],
            "alpha_se": np.nan if b_res["alpha_se"] is None else float(b_res["alpha_se"]),
            "alpha_ci95_lo": np.nan if b_res["alpha_ci95_lo"] is None else float(b_res["alpha_ci95_lo"]),
            "alpha_ci95_hi": np.nan if b_res["alpha_ci95_hi"] is None else float(b_res["alpha_ci95_hi"]),
            "F_star_lorenz_m": fstar_lorenz,
            "F_star_hat_m": fstar_fs,
            "F_star_ci95_lo_m": fstar_lo_f,
            "F_star_ci95_hi_m": fstar_hi_f,
        })

    traj_df = pd.DataFrame(records)

    # Firm-to-fund unit harmonization sensitivity for Q1 2026 (5 flagship firms closing k_funds in 172 funds)
    q1_harmonization = []
    for k_equiv in (5, 6, 7, 8, 10):
        h_res = bootstrap_pareto_alpha_ci(
            total_funds=172,
            top_k=k_equiv,
            observed_top_share=0.731,
            n_boot=max(400, n_boot // 2),
            seed=seed + 700 + k_equiv,
            compute_ci=(k_equiv in (5, 7)),
        )
        q1_harmonization.append({
            "assumed_funds_for_5_firms": k_equiv,
            "funds_per_firm_ratio": round(k_equiv / 5.0, 2),
            "p_fund_fraction": float(k_equiv / 172.0),
            "alpha_lorenz": h_res["alpha_lorenz"],
            "alpha_fs_unbiased": h_res["alpha_fs_unbiased"],
            "F_star_lorenz_m": float(threshold_F_star(h_res["alpha_lorenz"], rho=rho, n_ref=n_ref, F_ref=F_ref)),
            "F_star_fs_m": float(threshold_F_star(h_res["alpha_fs_unbiased"], rho=rho, n_ref=n_ref, F_ref=F_ref)),
            "alpha_ci95": (
                [float(h_res["alpha_ci95_lo"]), float(h_res["alpha_ci95_hi"])]
                if h_res["alpha_ci95_lo"] is not None
                else None
            ),
        })

    # Also document 2021 Appendix B fixed-N=585 reference vs N=730 actual NVCA Yearbook fund count
    ref_2021_fixed585_lorenz = pareto_alpha_from_top_share(10.0 / 585.0, 0.130)

    # Deterministic Frontier Calibration Sensitivity Band (NO mixed-vintage bootstrap shifting/clipping)
    if abs(float(baseline_alpha) - 1.25) < 1e-9:
        alpha_sens_lo, alpha_sens_hi = 1.10, 1.40
        band_definition = (
            "Published Appendix B / Table I frontier calibration range alpha in [1.10, 1.40] "
            "(spanning Q1 2026 Lorenz alpha=1.10 and 2025 Lorenz alpha=1.38 around baseline 1.25)"
        )
    else:
        alpha_sens_lo = max(1.03, float(baseline_alpha) - 0.15)
        alpha_sens_hi = float(baseline_alpha) + 0.15
        band_definition = (
            f"Scenario calibration sensitivity range alpha in [{alpha_sens_lo:.2f}, {alpha_sens_hi:.2f}] "
            f"(+/-0.15 around active scenario alpha={baseline_alpha:.2f})"
        )

    F_grid = np.geomspace(float(F_ref), 5000.0, 200)
    alpha_band_grid = np.linspace(alpha_sens_lo, alpha_sens_hi, 61)
    n_F_band = float(n_ref) * ((F_grid[None, :] / float(F_ref)) ** (-alpha_band_grid[:, None]))
    neff_band = effective_judgments(n_F_band, rho)
    elast_band = np.abs(elasticity_effective_judgments(n_F_band, rho, alpha=alpha_band_grid[:, None]))

    fstar_at_hi_alpha = float(threshold_F_star(alpha_sens_hi, rho=rho, n_ref=n_ref, F_ref=F_ref))
    fstar_at_lo_alpha = float(threshold_F_star(alpha_sens_lo, rho=rho, n_ref=n_ref, F_ref=F_ref))
    fstar_lo_bound = min(fstar_at_hi_alpha, fstar_at_lo_alpha)
    fstar_hi_bound = max(fstar_at_hi_alpha, fstar_at_lo_alpha)
    fstar_point = float(threshold_F_star(baseline_alpha, rho=rho, n_ref=n_ref, F_ref=F_ref))

    sensitivity_and_uncertainty = {
        "band_type": "frontier_calibration_sensitivity_range",
        "band_definition": band_definition,
        "evaluated_at_rho": float(rho),
        "evaluated_at_n_ref": float(n_ref),
        "evaluated_at_F_ref": float(F_ref),
        "alpha_point": float(baseline_alpha),
        "alpha_sensitivity_range": [float(alpha_sens_lo), float(alpha_sens_hi)],
        "F_star_point_m": fstar_point,
        "F_star_sensitivity_range_m": [float(fstar_lo_bound), float(fstar_hi_bound)],
        "F_grid": F_grid.tolist(),
        "n_F_sens_lo": np.min(n_F_band, axis=0).tolist(),
        "n_F_sens_hi": np.max(n_F_band, axis=0).tolist(),
        "neff_sens_lo": np.min(neff_band, axis=0).tolist(),
        "neff_sens_hi": np.max(neff_band, axis=0).tolist(),
        "elast_sens_lo": np.min(elast_band, axis=0).tolist(),
        "elast_sens_hi": np.max(elast_band, axis=0).tolist(),
        "observed_vintage_bootstrap_cis": observed_vintage_cis,
        "q1_2026_unit_harmonization": q1_harmonization,
        "note_2021_fixed_N585_lorenz_alpha": float(ref_2021_fixed585_lorenz),
    }
    return traj_df, sensitivity_and_uncertainty


def annotate_deals_with_model_metrics(
    deals_df: pd.DataFrame,
    alpha: float = 1.25,
    rho: float = 0.20,
    n_ref: float = 100.0,
    F_ref: float = 100.0,
) -> pd.DataFrame:
    """Computes model-implied kingmakers n(F), effective judgments n_eff(F), and |eps(F)| per deal."""
    out = deals_df.copy()
    F_arr = out["amount_usd_millions"].to_numpy(dtype=float)
    n_arr = np.asarray(kingmakers_n(F_arr, alpha=alpha, n_ref=n_ref, F_ref=F_ref), dtype=float)
    neff_arr = np.asarray(effective_judgments(n_arr, rho=rho), dtype=float)
    elast_arr = np.abs(np.asarray(elasticity_effective_judgments(n_arr, rho=rho, alpha=alpha), dtype=float))
    F_star = float(threshold_F_star(alpha, rho, n_ref=n_ref, F_ref=F_ref))

    out["implied_n_kingmakers"] = n_arr
    out["implied_n_eff"] = neff_arr
    out["share_of_ceiling_pct"] = (neff_arr * rho) * 100.0
    out["abs_elasticity_eps"] = elast_arr
    out["above_F_star"] = F_arr >= F_star
    return out
