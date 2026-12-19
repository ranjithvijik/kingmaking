"""
Empirical Calibration, Deal-Level Frontier AI Dataset Validation, and
Parametric Pareto Bootstrap Uncertainty Quantification (2015-2026).

Follows disciplined statistical analysis practices:
  - Explicit schema validation and missing/NULL value audit (keeping rows with
    undisclosed post-money valuations via an explicit indicator rather than dropping).
  - Parametric Pareto order-statistic bootstrap (B = 2,000 resamples) to quantify
    finite-sample bias and 95% percentile confidence intervals for alpha_t, F*,
    n(F), n_eff(F), and |epsilon(F)|.
"""

import os
import numpy as np
import pandas as pd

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
    Loads data/frontier_ai_rounds.csv, validates schema, audits missing/NULL values,
    and creates a non-destructive valuation_missing indicator column so all pre-product
    deals are retained for round-size F calibration.
    """
    df = pd.read_csv(csv_path)
    required_cols = {
        "deal_id", "company", "round_type", "date", "amount_usd_millions",
        "valuation_usd_millions", "category", "pre_product", "cited_in_paper",
        "lead_or_key_backers", "overlay_featured",
    }
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns in frontier_ai_rounds.csv: {missing_cols}")

    null_counts = df.isna().sum().to_dict()
    if int(null_counts["amount_usd_millions"]) > 0:
        raise ValueError("Critical target amount_usd_millions contains unexpected NULLs.")

    # Retain all rows; represent undisclosed valuations explicitly without artificial imputation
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


def bootstrap_pareto_alpha_ci(
    total_funds: int,
    top_k: int,
    observed_top_share: float,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict:
    """
    Computes point estimate alpha_hat from the Lorenz top-share identity and
    runs a parametric Pareto bootstrap (drawing total_funds i.i.d. Pareto(alpha_hat)
    random variables per replicate) to compute finite-sample top-share dispersion
    and 95% confidence intervals for alpha.

    Note: For finite N and heavy tails (alpha near 1.1-1.4), the empirical sample
    top-k share S_N = sum_{i=1}^k K_(N-i+1) / sum_{i=1}^N K_i underestimates the
    population Lorenz share p^(1 - 1/alpha), so we use pivot/percentile bootstrap
    centered on alpha_hat via pivotal log-ratio reflection (clipped to alpha > 1.02).
    """
    p = float(top_k) / float(total_funds)
    alpha_hat = pareto_alpha_from_top_share(p, observed_top_share)

    rng = np.random.default_rng(seed)
    # Vectorized Pareto draws: K = U^(-1/alpha_hat) with k_min = 1
    u = rng.uniform(low=1e-12, high=1.0, size=(n_boot, total_funds))
    k_draws = u ** (-1.0 / alpha_hat)
    top_k_vals = np.partition(k_draws, -top_k, axis=1)[:, -top_k:]
    sim_shares = np.sum(top_k_vals, axis=1) / np.sum(k_draws, axis=1)
    sim_shares = np.clip(sim_shares, p + 1e-6, 1.0 - 1e-6)

    alpha_boot_raw = 1.0 / (1.0 - np.log(sim_shares) / np.log(p))
    # Bias-corrected pivotal bootstrap in log(alpha - 1) space to respect alpha > 1 strictly
    psi_hat = np.log(alpha_hat - 1.0)
    psi_boot = np.log(np.maximum(alpha_boot_raw - 1.0, 1e-4))
    psi_bias = float(np.median(psi_boot) - psi_hat)
    psi_bc = psi_boot - psi_bias
    alpha_bc_samples = 1.0 + np.exp(psi_bc)

    ci_lo, ci_hi = np.percentile(alpha_bc_samples, [2.5, 97.5])
    se_alpha = float(np.std(alpha_bc_samples, ddof=1))

    return {
        "p_fraction": p,
        "observed_share": float(observed_top_share),
        "alpha_hat": float(alpha_hat),
        "alpha_se": se_alpha,
        "alpha_ci95_lo": float(ci_lo),
        "alpha_ci95_hi": float(ci_hi),
        "boot_samples": alpha_bc_samples,
    }


def estimate_historical_nvca_trajectory(
    csv_path: str = NVCA_CSV_PATH, n_boot: int = 2000, seed: int = 2026
) -> tuple[pd.DataFrame, dict]:
    """
    Loads data/nvca_concentration_2015_2026.csv, checks for missing values,
    and estimates alpha_t + 95% bootstrap confidence intervals for every period
    from 2015 through Q1 2026, propagating uncertainty into F*(t) at rho = 0.2.
    """
    df = pd.read_csv(csv_path)
    if df.isna().any().any():
        raise ValueError("Unexpected NULL values in nvca_concentration_2015_2026.csv")

    records = []
    frontier_boot_pools = []
    for idx, row in df.iterrows():
        b_res = bootstrap_pareto_alpha_ci(
            total_funds=int(row["total_funds"]),
            top_k=int(row["top_k_count"]),
            observed_top_share=float(row["top_k_capital_share"]),
            n_boot=n_boot,
            seed=seed + idx * 17,
        )
        fstar_samples = 100.0 * ((100.0 * 0.20) ** (1.0 / b_res["boot_samples"]))
        fstar_lo, fstar_hi = np.percentile(fstar_samples, [2.5, 97.5])
        fstar_hat = threshold_F_star(b_res["alpha_hat"], rho=0.20, n_ref=100.0)

        if str(row["period"]) in ("2024", "2025", "2026-Q1"):
            frontier_boot_pools.append(b_res["boot_samples"])

        records.append({
            "period": str(row["period"]),
            "year_numeric": float(row["year_numeric"]),
            "total_funds": int(row["total_funds"]),
            "top_k_count": int(row["top_k_count"]),
            "top_k_capital_share": float(row["top_k_capital_share"]),
            "total_commitments_usd_bn": float(row["total_commitments_usd_bn"]),
            "data_provenance": str(row.get("data_provenance", "calibrated_historical_benchmark")),
            "alpha_hat": b_res["alpha_hat"],
            "alpha_se": b_res["alpha_se"],
            "alpha_ci95_lo": b_res["alpha_ci95_lo"],
            "alpha_ci95_hi": b_res["alpha_ci95_hi"],
            "F_star_hat_m": fstar_hat,
            "F_star_ci95_lo_m": float(fstar_lo),
            "F_star_ci95_hi_m": float(fstar_hi),
        })

    traj_df = pd.DataFrame(records)

    # Pooled frontier-era (2025 + Q1 2026 centered around baseline alpha = 1.25) uncertainty band
    rng = np.random.default_rng(seed + 999)
    b_2025 = bootstrap_pareto_alpha_ci(585, 10, 0.329, n_boot=n_boot, seed=seed + 101)["boot_samples"]
    b_2026 = bootstrap_pareto_alpha_ci(172, 5, 0.731, n_boot=n_boot, seed=seed + 202)["boot_samples"]
    # Equal-weighted mixture of the two published frontier moments plus sampling noise
    mix_mask = rng.uniform(size=n_boot) < 0.5
    alpha_frontier_draws = np.where(mix_mask, b_2025, b_2026)
    # Re-center median at baseline 1.25 while preserving empirical dispersion across 2025-2026 moments
    alpha_centered_draws = np.clip(
        alpha_frontier_draws - np.median(alpha_frontier_draws) + 1.25,
        1.03,
        1.85,
    )

    F_grid = np.geomspace(100.0, 5000.0, 200)
    n_F_draws = 100.0 * ((F_grid[None, :] / 100.0) ** (-alpha_centered_draws[:, None]))
    neff_draws_rho02 = effective_judgments(n_F_draws, 0.20)
    elast_draws_rho02 = np.abs(elasticity_effective_judgments(n_F_draws, 0.20, alpha=alpha_centered_draws[:, None]))
    fstar_frontier_draws = 100.0 * ((100.0 * 0.20) ** (1.0 / alpha_centered_draws))

    uncertainty_bands = {
        "alpha_frontier_median": float(np.median(alpha_centered_draws)),
        "alpha_frontier_ci95": [
            float(np.percentile(alpha_centered_draws, 2.5)),
            float(np.percentile(alpha_centered_draws, 97.5)),
        ],
        "F_star_rho02_point_m": threshold_F_star(1.25, 0.20, n_ref=100.0),
        "F_star_rho02_ci95_m": [
            float(np.percentile(fstar_frontier_draws, 2.5)),
            float(np.percentile(fstar_frontier_draws, 97.5)),
        ],
        "F_grid": F_grid.tolist(),
        "n_F_ci95_lo": np.percentile(n_F_draws, 2.5, axis=0).tolist(),
        "n_F_ci95_hi": np.percentile(n_F_draws, 97.5, axis=0).tolist(),
        "neff_rho02_ci95_lo": np.percentile(neff_draws_rho02, 2.5, axis=0).tolist(),
        "neff_rho02_ci95_hi": np.percentile(neff_draws_rho02, 97.5, axis=0).tolist(),
        "elast_rho02_ci95_lo": np.percentile(elast_draws_rho02, 2.5, axis=0).tolist(),
        "elast_rho02_ci95_hi": np.percentile(elast_draws_rho02, 97.5, axis=0).tolist(),
    }
    return traj_df, uncertainty_bands


def annotate_deals_with_model_metrics(
    deals_df: pd.DataFrame, alpha: float = 1.25, rho: float = 0.20, n_ref: float = 100.0
) -> pd.DataFrame:
    """Computes model-implied kingmakers n(F), effective judgments n_eff(F), and |eps(F)| per deal."""
    out = deals_df.copy()
    F_arr = out["amount_usd_millions"].to_numpy(dtype=float)
    n_arr = kingmakers_n(F_arr, alpha=alpha, n_ref=n_ref)
    neff_arr = effective_judgments(n_arr, rho=rho)
    elast_arr = np.abs(elasticity_effective_judgments(n_arr, rho=rho, alpha=alpha))
    F_star = threshold_F_star(alpha, rho, n_ref=n_ref)

    out["implied_n_kingmakers"] = n_arr
    out["implied_n_eff"] = neff_arr
    out["share_of_ceiling_pct"] = (neff_arr * rho) * 100.0
    out["abs_elasticity_eps"] = elast_arr
    out["above_F_star"] = F_arr >= F_star
    return out
