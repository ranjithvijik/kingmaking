"""
Empirical Calibration, Deal-Level Frontier AI Dataset Validation, Simulation-Based
Finite-Sample Median-Unbiased Pareto Estimation, Firm/Fund Unit Harmonization, and
Frontier Calibration Sensitivity Ranges (2015-2026).

Statistical design principles:
  1. Continuum vs. Simulation-Based Finite-Sample Estimators: Reports both Zava (2026)
     Appendix B's continuum Lorenz inversion alpha_lorenz = 1 / [1 - ln(S)/ln(p)] AND the
     simulation-based finite-sample median-unbiased minimum-distance estimator alpha_fs_hat
     solving Median_{R=1500}[S_{k,N}(alpha_fs_hat)] = S_obs on fixed common random numbers,
     eliminating the downward finite-sample bias of continuum Lorenz inversion.
  2. Grid-Untruncated Parametric Bootstrap with Endpoint Diagnostics: Confidence intervals
     are computed ONLY for observed published moments (is_observed == True) by drawing B
     samples of size N from Pareto(alpha_fs_hat) and inverting each simulated share via a
     180-node monotone grid with adaptive Brent root-solving for out-of-grid tail draws,
     while tracking any open-interval (p, 1) numerical endpoint adjustments and solver
     bracket hits explicitly. Synthetic historical benchmark rows carry no sampling CIs.
  3. Explicit Theoretical Domain Separation (alpha > 1): Zava (2026) Equation (1) and
     Proposition 3 require alpha > 1 (finite mean fund size). Whenever finite-sample
     alpha_fs_hat <= 1 (infinite-mean Pareto regime) or bootstrap intervals cross alpha = 1,
     within_theoretical_domain / ci_within_theoretical_domain flag out-of-domain values and
     separate model-valid threshold_F_star() estimates from algebraic power-law continuations.
  4. Frontier Calibration Sensitivity Band: Separates cross-vintage calibration range
     (alpha in [1.10, 1.40], dynamically evaluated at active rho and n_ref) from
     single-vintage sampling confidence intervals, and harmonizes Q1 2026's 5-firms /
     172-funds numerator/denominator units across k_funds in {5, 6, 7, 8, 10}.
"""

from __future__ import annotations

import calendar
import datetime
import math
import os
import re
from urllib.parse import urlsplit
import numpy as np
import pandas as pd
from scipy import optimize, stats

from kingmaking import require
from kingmaking.core import (
    effective_judgments,
    elasticity_effective_judgments,
    kingmakers_n,
    negative_binomial_stochastic_neff,
    normalize_for_strict_json,
    pareto_alpha_from_top_share,
    poisson_stochastic_neff,
    threshold_F_star,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DEALS_CSV_PATH = os.path.join(DATA_DIR, "frontier_ai_rounds.csv")
NVCA_OBSERVED_CSV_PATH = os.path.join(DATA_DIR, "nvca_observed_moments.csv")
NVCA_BENCHMARKS_CSV_PATH = os.path.join(DATA_DIR, "nvca_synthetic_benchmarks.csv")
NVCA_HISTORICAL_BRACKETS_CSV_PATH = os.path.join(DATA_DIR, "nvca_historical_brackets_2015_2025.csv")
NVCA_CSV_PATH = NVCA_OBSERVED_CSV_PATH

# Versioned published source-reconciliation table for 2026 NVCA Yearbook p. 16 (six one-decimal size
# brackets) minus Public Statistical Tables p. 24 (two-decimal annual aggregate commitments, $bn).
# Seven years (2018-2021, 2023-2025) exceed the $0.305bn conventional rounding bound (6*0.05 + 0.005).
NVCA_2026_YEARBOOK_PUBLISHED_BRACKET_DIFFS_BN: dict[int, float] = {
    2015: 0.08,
    2016: -0.12,
    2017: 0.26,
    2018: -0.70,
    2019: -0.49,
    2020: -0.31,
    2021: -0.42,
    2022: 0.19,
    2023: -1.33,
    2024: -0.68,
    2025: -0.80,
}
NVCA_CONVENTIONAL_ROUNDING_BOUND_BN = 0.305

_ISO_YEAR_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
_ISO_FULL_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DNS_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
_DNS_TLD_RE = re.compile(r"^[A-Za-z]{2,63}$")


def _parse_iso_calendar_date(val: object) -> datetime.date | None:
    """Strictly parses a 10-character ISO YYYY-MM-DD calendar date (rejecting impossible dates like 2024-02-31)."""
    if not isinstance(val, str) or not _ISO_FULL_DATE_RE.match(val):
        return None
    try:
        dt = datetime.date.fromisoformat(val)
    except ValueError:
        return None
    if not (1990 <= dt.year <= 2100):
        return None
    return dt


def _parse_iso_year_month_end(val: object) -> datetime.date | None:
    """Strictly parses ISO YYYY-MM and returns the last calendar day of that month."""
    if not isinstance(val, str) or not _ISO_YEAR_MONTH_RE.match(val):
        return None
    yr_s, mo_s = val.split("-")
    yr, mo = int(yr_s), int(mo_s)
    if not (1990 <= yr <= 2100):
        return None
    last_day = calendar.monthrange(yr, mo)[1]
    return datetime.date(yr, mo, last_day)


def _is_sec_edgar_https_url(val: object) -> bool:
    """Validates that an SEC filing URL is a well-formed https:// URL hosted on sec.gov."""
    if not _is_valid_https_source_url(val):
        return False
    host = (urlsplit(str(val)).hostname or "").lower()
    return host == "sec.gov" or host.endswith(".sec.gov")


def _is_valid_https_source_url(val: object) -> bool:
    """Validates well-formed https:// URL structure (RFC-compliant multi-label DNS host, valid port, no whitespace)."""
    if not isinstance(val, str) or not val:
        return False
    if any(ch.isspace() or ord(ch) < 33 or ch in ('"', "<", ">", "`") for ch in val):
        return False
    try:
        parsed = urlsplit(val)
        _ = parsed.port
    except ValueError:
        return False
    if parsed.scheme != "https" or not parsed.netloc:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    host = parsed.hostname
    if not host or "." not in host or len(host) > 253:
        return False
    labels = host.split(".")
    if len(labels) < 2:
        return False
    if not all(_DNS_LABEL_RE.match(lbl) for lbl in labels):
        return False
    if not _DNS_TLD_RE.match(labels[-1]):
        return False
    return True


def _parse_strict_bool(val, field_name: str = "boolean") -> bool:
    """Safely parses boolean values from CSV/DataFrame cells (rejecting Python ``bool('False') == True``)."""
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s == "true":
            return True
        if s == "false":
            return False
    raise ValueError(f"Invalid boolean literal {val!r} in column '{field_name}'.")


def dataframe_to_strict_json_records(df: pd.DataFrame) -> list[dict]:
    """Converts a DataFrame into strict RFC-8259 JSON-ready records (turning all NaN/NA into None)."""
    obj_df = df.astype(object)
    raw_records = obj_df.where(pd.notna(df), None).to_dict(orient="records")
    cleaned: list[dict] = []
    for row in raw_records:
        clean_row = {}
        for k, v in row.items():
            if v is None:
                clean_row[str(k)] = None
            elif isinstance(v, (float, np.floating)) and math.isnan(float(v)):
                clean_row[str(k)] = None
            else:
                clean_row[str(k)] = v
        cleaned.append(normalize_for_strict_json(clean_row, path="dataframe_row"))
    return cleaned


def load_and_audit_frontier_deals(csv_path: str = DEALS_CSV_PATH) -> tuple[pd.DataFrame, dict]:
    """
    Loads data/frontier_ai_rounds.csv, enforces strict schema invariants (unique deal IDs,
    ISO YYYY-MM dates, finite positive amounts, post-money valuation >= round size when
    disclosed, boolean pre-product scope rule, and non-empty https:// source URLs), and
    creates a non-destructive valuation_missing indicator column.
    """
    df = pd.read_csv(csv_path)
    required_cols = {
        "deal_id",
        "company",
        "round_type",
        "date",
        "date_precision",
        "sec_first_sale_date",
        "sec_form_d_sold_usd_millions",
        "sec_filing_url",
        "prior_technical_disclosure_date",
        "prior_technical_evidence_url",
        "amount_usd_millions",
        "valuation_usd_millions",
        "category",
        "instrument_type",
        "pre_product",
        "pre_technical_evidence",
        "technical_evidence_status",
        "single_round",
        "cited_in_paper",
        "lead_or_key_backers",
        "overlay_featured",
        "data_provenance",
        "source_url",
    }
    missing_cols = required_cols - set(df.columns)
    require(not missing_cols, f"Missing required columns in frontier_ai_rounds.csv: {sorted(missing_cols)}")
    require(len(df) >= 1, "frontier_ai_rounds.csv cannot be empty.")

    # 1. Unique positive exact-integer deal IDs (rejecting floats like 1.5, booleans, strings, or <= 0)
    require(
        int(df["deal_id"].isna().sum()) == 0
        and not pd.api.types.is_bool_dtype(df["deal_id"])
        and pd.api.types.is_integer_dtype(df["deal_id"])
        and bool((df["deal_id"] >= 1).all())
        and bool(df["deal_id"].is_unique),
        "deal_id column in frontier_ai_rounds.csv must contain non-null, strictly positive, unique exact integers.",
    )

    # 2. ISO YYYY-MM calendar month & mandatory date_precision validation
    dates_ok = df["date"].notna() & df["date"].map(lambda v: _parse_iso_year_month_end(str(v)) is not None)
    require(bool(dates_ok.all()), "Every deal date must match a valid ISO YYYY-MM calendar month.")
    allowed_date_prec = {"close_month", "announcement_month"}
    require(
        int(df["date_precision"].isna().sum()) == 0
        and set(df["date_precision"].astype(str)).issubset(allowed_date_prec),
        f"date_precision must belong to {sorted(allowed_date_prec)}.",
    )

    # 3. Mandatory boolean & categorical transaction classification columns (no silent fallback if removed)
    for bcol in ("pre_product", "pre_technical_evidence", "single_round", "cited_in_paper", "overlay_featured"):
        require(
            int(df[bcol].isna().sum()) == 0 and pd.api.types.is_bool_dtype(df[bcol]),
            f"Column '{bcol}' in frontier_ai_rounds.csv must be strict boolean with no NULLs.",
        )
    require(
        bool(df["pre_product"].all()),
        "Pre-product dataset scope rule violated: every row in frontier_ai_rounds.csv must have pre_product=True.",
    )
    require(
        bool(df["single_round"].any()),
        "At least one row in frontier_ai_rounds.csv must be a verified single round (single_round=True).",
    )
    require(
        not bool((df["cited_in_paper"] & (~df["single_round"])).any()),
        "All paper-cited rounds must be verified single rounds (single_round=True).",
    )

    allowed_evidence_status = {
        "none_disclosed_pre_round",
        "partner_or_private_testing_reported",
        "public_model_announcement_pre_round",
        "public_demo_or_paper_pre_round",
    }
    require(
        int(df["technical_evidence_status"].isna().sum()) == 0
        and set(df["technical_evidence_status"].astype(str)).issubset(allowed_evidence_status),
        f"technical_evidence_status must belong to {sorted(allowed_evidence_status)}.",
    )
    require(
        bool(((df["technical_evidence_status"].astype(str) == "none_disclosed_pre_round") == df["pre_technical_evidence"]).all()),
        "pre_technical_evidence must equal (technical_evidence_status == 'none_disclosed_pre_round') on every row.",
    )

    allowed_instruments = {"priced_equity", "mixed_equity_convertible", "multi_close_equity"}
    require(
        int(df["instrument_type"].isna().sum()) == 0
        and set(df["instrument_type"].astype(str)).issubset(allowed_instruments),
        f"instrument_type must belong to {sorted(allowed_instruments)}.",
    )
    conv_mask = df["instrument_type"].astype(str) == "mixed_equity_convertible"
    if bool(conv_mask.any()):
        require(
            bool(df.loc[conv_mask, "valuation_usd_millions"].isna().all()),
            "Mixed equity + convertible packages cannot carry a uniform priced-equity post-money valuation.",
        )
    quarantined_mask = ~df["single_round"]
    if bool(quarantined_mask.any()):
        require(
            bool(df.loc[quarantined_mask, "valuation_usd_millions"].isna().all()),
            "Quarantined combined/multi-round rows (single_round=False) must withhold single-round post-money valuation.",
        )

    # 4. Finite positive round amounts & coherent post-money valuations when disclosed
    null_counts = df.isna().sum().to_dict()
    require(
        int(null_counts["amount_usd_millions"]) == 0,
        "Critical target amount_usd_millions contains unexpected NULLs.",
    )
    amts = df["amount_usd_millions"].to_numpy(dtype=float)
    require(
        bool(np.all(np.isfinite(amts)) and np.all(amts > 0.0)),
        "All deal round amounts must be finite and strictly positive.",
    )

    disclosed_mask = df["valuation_usd_millions"].notna()
    if bool(disclosed_mask.any()):
        vals = df.loc[disclosed_mask, "valuation_usd_millions"].to_numpy(dtype=float)
        sub_amts = df.loc[disclosed_mask, "amount_usd_millions"].to_numpy(dtype=float)
        require(
            bool(np.all(np.isfinite(vals)) and np.all(vals >= sub_amts)),
            "Disclosed post-money valuations must be finite and >= round amount raised.",
        )

    # 5. Structurally validated https:// source URL, calendar-date parsing, cross-field provenance & chronology
    urls_valid = df["source_url"].notna() & df["source_url"].map(_is_valid_https_source_url)
    require(
        int(null_counts["source_url"]) == 0 and bool(urls_valid.all()),
        "Every deal in frontier_ai_rounds.csv must carry a well-formed https:// source_url with a valid domain host.",
    )
    sec_sold_present = df["sec_form_d_sold_usd_millions"].dropna().to_numpy(dtype=float)
    if sec_sold_present.size > 0:
        require(
            bool(np.all(np.isfinite(sec_sold_present)) and np.all(sec_sold_present > 0.0)),
            "Non-null values in 'sec_form_d_sold_usd_millions' must be finite and > 0.",
        )

    for row_idx, row in df.iterrows():
        deal_tag = f"deal_id={row['deal_id']} ({row['company']})"
        round_month_end = _parse_iso_year_month_end(str(row["date"]))
        require(round_month_end is not None, f"Invalid ISO YYYY-MM date on {deal_tag}: {row['date']!r}.")

        raw_sec_dt = None if pd.isna(row["sec_first_sale_date"]) else str(row["sec_first_sale_date"]).strip()
        raw_sec_url = None if pd.isna(row["sec_filing_url"]) else str(row["sec_filing_url"]).strip()
        has_sec_dt = bool(raw_sec_dt)
        has_sec_url = bool(raw_sec_url)
        has_sec_amt = bool(pd.notna(row["sec_form_d_sold_usd_millions"]))

        if has_sec_dt or has_sec_url or has_sec_amt:
            require(
                has_sec_dt and has_sec_url,
                f"SEC provenance incomplete on {deal_tag}: sec_first_sale_date and sec_filing_url must both be present whenever any SEC Form D field is populated.",
            )
            require(
                _is_sec_edgar_https_url(raw_sec_url),
                f"sec_filing_url on {deal_tag} must be a valid https:// URL hosted on sec.gov, got {raw_sec_url!r}.",
            )
            sec_dt = _parse_iso_calendar_date(raw_sec_dt)
            require(
                sec_dt is not None,
                f"Invalid calendar date in sec_first_sale_date on {deal_tag}: {raw_sec_dt!r}.",
            )
            require(
                sec_dt <= round_month_end,
                f"Chronology violation on {deal_tag}: sec_first_sale_date ({sec_dt}) occurs after recorded round month ({row['date']}).",
            )
        else:
            sec_dt = None

        raw_tech_dt = (
            None if pd.isna(row["prior_technical_disclosure_date"]) else str(row["prior_technical_disclosure_date"]).strip()
        )
        raw_tech_url = (
            None if pd.isna(row["prior_technical_evidence_url"]) else str(row["prior_technical_evidence_url"]).strip()
        )
        has_tech_dt = bool(raw_tech_dt)
        has_tech_url = bool(raw_tech_url)
        is_pre_tech = bool(row["pre_technical_evidence"])

        require(
            has_tech_dt == has_tech_url,
            f"Technical-evidence provenance mismatch on {deal_tag}: prior_technical_disclosure_date and prior_technical_evidence_url must either both be present or both be empty.",
        )
        require(
            (not is_pre_tech) == has_tech_dt,
            f"Technical-evidence classification mismatch on {deal_tag}: pre_technical_evidence={is_pre_tech} conflicts with presence of prior_technical_disclosure_date ({raw_tech_dt!r}).",
        )
        if has_tech_dt:
            tech_dt = _parse_iso_calendar_date(raw_tech_dt)
            require(
                tech_dt is not None,
                f"Invalid calendar date in prior_technical_disclosure_date on {deal_tag}: {raw_tech_dt!r}.",
            )
            require(
                _is_valid_https_source_url(raw_tech_url),
                f"Invalid https:// URL in prior_technical_evidence_url on {deal_tag}: {raw_tech_url!r}.",
            )
            require(
                tech_dt <= round_month_end,
                f"Chronology violation on {deal_tag}: prior_technical_disclosure_date ({tech_dt}) occurs after recorded round month ({row['date']}).",
            )
            if sec_dt is not None:
                require(
                    tech_dt <= sec_dt,
                    f"Chronology violation on {deal_tag}: prior_technical_disclosure_date ({tech_dt}) must not postdate sec_first_sale_date ({sec_dt}).",
                )

    df["valuation_missing"] = df["valuation_usd_millions"].isna().astype(int)
    df["valuation_to_round_multiple"] = np.where(
        df["valuation_missing"] == 0,
        df["valuation_usd_millions"] / df["amount_usd_millions"],
        np.nan,
    )

    cited_df = df[df["cited_in_paper"]]
    cited_min = float(cited_df["amount_usd_millions"].min()) if len(cited_df) > 0 else float(amts.min())
    cited_max = float(cited_df["amount_usd_millions"].max()) if len(cited_df) > 0 else float(amts.max())

    single_df = df[df["single_round"]].sort_values(["date", "deal_id"]).copy()
    single_amts = single_df["amount_usd_millions"].to_numpy(dtype=float)
    strict_pre_df = single_df[single_df["pre_technical_evidence"]].copy()
    priced_pre_df = strict_pre_df[strict_pre_df["instrument_type"].astype(str) == "priced_equity"].copy()
    first_per_firm_df = single_df.drop_duplicates("company", keep="first").copy()
    first_pre_per_firm_df = strict_pre_df.drop_duplicates("company", keep="first").copy()
    two_bn_firms = set(strict_pre_df.loc[strict_pre_df["amount_usd_millions"] >= 2000.0, "company"].astype(str))
    ex_two_bn_df = strict_pre_df[~strict_pre_df["company"].astype(str).isin(two_bn_firms)].copy()

    fstar_paper_ref = float(threshold_F_star(1.25, 0.20, n_ref=100.0, F_ref=100.0))

    def _subset_stats(sub: pd.DataFrame) -> dict:
        s_amts = sub["amount_usd_millions"].to_numpy(dtype=float)
        return {
            "n_transactions": int(len(sub)),
            "n_companies": int(sub["company"].nunique()),
            "median_usd_m": float(np.median(s_amts)) if s_amts.size > 0 else float("nan"),
            "n_above_paper_F_star": int(np.sum(s_amts >= fstar_paper_ref)),
        }

    sample_robustness = {
        "verified_single_rounds": _subset_stats(single_df),
        "strict_no_prior_technical_disclosure": _subset_stats(strict_pre_df),
        "priced_equity_no_prior_disclosure": _subset_stats(priced_pre_df),
        "first_listed_single_round_per_company": _subset_stats(first_per_firm_df),
        "first_listed_no_prior_disclosure_per_company": _subset_stats(first_pre_per_firm_df),
        "strict_no_disclosure_excluding_2bn_firms": _subset_stats(ex_two_bn_df),
    }

    n_single = int(len(single_df))
    n_quarantined = int(len(df) - n_single)
    n_single_pre_tech = int(single_df["pre_technical_evidence"].sum())
    n_single_partner_test = int(
        (single_df["technical_evidence_status"].astype(str) == "partner_or_private_testing_reported").sum()
    )
    n_single_model_ann = int(
        (single_df["technical_evidence_status"].astype(str) == "public_model_announcement_pre_round").sum()
    )
    n_single_public_demo = int(
        (single_df["technical_evidence_status"].astype(str) == "public_demo_or_paper_pre_round").sum()
    )
    audit_summary = {
        "n_deals": int(len(df)),
        "n_verified_single_rounds": n_single,
        "n_quarantined_multi_round": n_quarantined,
        "n_sec_form_d_corroborated": int(df["sec_filing_url"].notna().sum()),
        "n_distinct_companies_single_round": int(single_df["company"].nunique()),
        "n_distinct_companies_strict_pre_tech": int(strict_pre_df["company"].nunique()),
        "n_cited_in_paper": int(df["cited_in_paper"].sum()),
        "n_overlay_featured": int(single_df["overlay_featured"].sum()),
        "n_pre_technical_evidence": n_single_pre_tech,
        "n_with_partner_or_private_testing": n_single_partner_test,
        "n_with_public_model_announcement": n_single_model_ann,
        "n_with_public_demo_or_paper": n_single_public_demo,
        "n_with_prior_technical_evidence": n_single_partner_test + n_single_model_ann + n_single_public_demo,
        "n_disclosed_priced_valuations": int((single_df["valuation_missing"] == 0).sum()),
        "n_present_https_source_urls": int(df["source_url"].notna().sum()),
        "sample_restriction_robustness": sample_robustness,
        "pre_product_classification_rule": (
            "Records pre-commercial frontier AI financings with mandatory single_round, instrument_type, "
            "date_precision, SEC Form D first-sale / amount-sold fields, prior technical disclosure dates, "
            "and 4-level technical_evidence_status; combined multi-tranche announcements (single_round=False) "
            "are quarantined from single-round summary estimates."
        ),
        "measurement_caveat_round_vs_experiment_cost": (
            "Cash proceeds from a single round bound first-experiment cash spending from that financing only "
            "under the maintained assumption that the round self-finances the entire experiment: multi-year "
            "payroll and follow-on training runs push proceeds above F, whereas prior cash reserves, compute "
            "subsidies, noncash infrastructure contributions, and investment-linked cloud commitments (FTC 2025) "
            "can allow total economic experiment cost to exceed cash round proceeds."
        ),
        "null_counts_by_column": {k: int(v) for k, v in null_counts.items()},
        "missing_handling_policy": (
            "Quarantined combined announcements (single_round=False) and withheld unresolved or "
            "mixed-convertible valuations via valuation_missing=1 without imputing synthetic prices."
        ),
        "round_size_min_m": float(np.min(single_amts)),
        "round_size_median_m": float(np.median(single_amts)),
        "strict_pre_tech_round_size_median_m": (
            float(strict_pre_df["amount_usd_millions"].median()) if len(strict_pre_df) > 0 else float("nan")
        ),
        "round_size_max_m": float(np.max(single_amts)),
        "cited_round_size_min_m": cited_min,
        "cited_round_size_max_m": cited_max,
        "median_valuation_multiple": float(np.nanmedian(single_df["valuation_to_round_multiple"])),
    }
    return df, audit_summary


def _prepare_exp_order_stats(u_draws: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Transforms common uniforms U in (0, 1] into standard exponentials E = -ln(U),
    pre-extracting row maxima (for overflow-free exponentiation at any alpha > 0)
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


def _solve_fs_alpha_for_share(
    e_shifted: np.ndarray,
    top_shifted: np.ndarray,
    target_share: float,
    allow_bracket_boundary_fallback: bool = False,
) -> tuple[float, bool]:
    """Internal Brent solver returning (alpha_solution, hit_bracket_limit)."""

    def obj(a: float) -> float:
        return float(np.median(_top_k_shares_from_shifted_exp(e_shifted, top_shifted, a)) - target_share)

    alpha_min = 0.05
    val_lo = obj(alpha_min)
    while val_lo < 0.0 and alpha_min > 1e-4:
        alpha_min *= 0.5
        val_lo = obj(alpha_min)
    if val_lo < 0.0:
        if allow_bracket_boundary_fallback:
            return float(alpha_min), True
        require(False, f"Observed share {target_share} exceeds simulated median even at alpha={alpha_min}.")

    alpha_max = 16.0
    val_hi = obj(alpha_max)
    while val_hi > 0.0 and alpha_max < 256.0:
        alpha_max *= 2.0
        val_hi = obj(alpha_max)
    if val_hi > 0.0:
        if allow_bracket_boundary_fallback:
            return float(alpha_max), True
        require(False, f"Observed share {target_share} below simulated median even at alpha={alpha_max}.")

    return float(optimize.brentq(obj, alpha_min, alpha_max, xtol=1e-5, rtol=1e-5)), False


def finite_sample_median_unbiased_pareto_alpha(
    total_funds: int,
    top_k: int,
    observed_top_share: float,
    n_mc: int = 1500,
    seed: int = 2026,
    prepared_crn: tuple[np.ndarray, np.ndarray] | None = None,
) -> float:
    """
    Solves for the simulation-based finite-sample median-unbiased Pareto exponent
    alpha_fs_hat > 0 at which the simulated median top-k capital share across n_mc
    common-random-number samples of size N = total_funds matches observed_top_share:
        Median_{n_mc}[ S_{k,N}(alpha_fs_hat) ] == observed_top_share.

    Adaptively widens the Brent root-finding bracket across [1e-4, 256].
    """
    require(1 <= top_k < total_funds, f"Require 1 <= top_k < total_funds, got k={top_k}, N={total_funds}.")
    p = float(top_k) / float(total_funds)
    require(
        math.isfinite(float(observed_top_share)) and p < observed_top_share < 1.0,
        f"Require p < share < 1, got share={observed_top_share}, p={p}.",
    )

    if prepared_crn is None:
        rng = np.random.default_rng(seed)
        u_crn = rng.uniform(low=1e-12, high=1.0, size=(int(n_mc), int(total_funds)))
        e_shifted, top_shifted = _prepare_exp_order_stats(u_crn, top_k)
    else:
        e_shifted, top_shifted = prepared_crn

    sol, _ = _solve_fs_alpha_for_share(
        e_shifted,
        top_shifted,
        float(observed_top_share),
        allow_bracket_boundary_fallback=False,
    )
    return sol


def bootstrap_pareto_alpha_ci(
    total_funds: int,
    top_k: int,
    observed_top_share: float,
    n_boot: int = 2000,
    seed: int = 2026,
    compute_ci: bool = True,
    direct_root_solve: bool = False,
) -> dict:
    """
    Computes both:
      - ``alpha_lorenz``: Continuum Lorenz inversion 1 / [1 - ln(S)/ln(p)] (Appendix B).
      - ``alpha_hat`` (``alpha_fs_unbiased``): Simulation-based finite-sample median-unbiased
        Pareto exponent whose simulated N-fund median top-k share matches ``observed_top_share``.

    When ``compute_ci=True``, runs an unshifted, grid-untruncated parametric bootstrap around ``alpha_fs``:
      1. Draws ``n_boot`` independent samples of size ``total_funds`` from ``Pareto(alpha_fs)``.
      2. Inverts each simulated share ``S*_b`` using a 180-node monotone log-alpha lookup curve
         over ``[0.04, 30.0]`` and solves ``brentq`` directly for any out-of-grid tail draws,
         accurately counting any open-interval ``(p, 1)`` numerical endpoint adjustments
         (``n_endpoint_epsilon_adjusted``) and solver bracket hits (``n_bracket_limit_hits``).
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
            "within_theoretical_domain": bool(alpha_fs > 1.0),
            "sim_median_share_at_fs": sim_median_at_fs,
            "sim_median_share_at_lorenz": sim_median_at_lorenz,
            "alpha_se": None,
            "alpha_ci95_lo": None,
            "alpha_ci95_hi": None,
            "ci_within_theoretical_domain": None,
            "share_boot_draws_within_domain": None,
            "n_out_of_grid_root_solved": 0,
            "n_endpoint_epsilon_adjusted": 0,
            "n_bracket_limit_hits": 0,
            "n_clipped_boundary_draws": 0,
            "boot_samples": np.array([], dtype=float),
        }

    # Independent bootstrap stream (distinct from u_crn) drawn at finite-sample point estimate alpha_fs
    boot_rng = np.random.default_rng(seed + 104729)
    u_boot = boot_rng.uniform(low=1e-12, high=1.0, size=(int(n_boot), int(total_funds)))
    e_boot, top_boot = _prepare_exp_order_stats(u_boot, top_k)
    sim_shares_boot = _top_k_shares_from_shifted_exp(e_boot, top_boot, alpha_fs)

    eps_open = 1e-9
    lo_open = p + eps_open
    hi_open = 1.0 - eps_open
    n_endpoint_adjusted = 0
    n_bracket_hits = 0

    if direct_root_solve:
        alpha_boot_samples = np.empty_like(sim_shares_boot)
        for idx_b, raw_s in enumerate(sim_shares_boot):
            s_f = float(raw_s)
            if s_f <= lo_open or s_f >= hi_open:
                n_endpoint_adjusted += 1
                s_f = min(max(s_f, lo_open), hi_open)
            sol_b, hit_b = _solve_fs_alpha_for_share(
                e_shifted, top_shifted, s_f, allow_bracket_boundary_fallback=True
            )
            if hit_b:
                n_bracket_hits += 1
            alpha_boot_samples[idx_b] = sol_b
        n_out_of_grid = int(len(sim_shares_boot))
    else:
        log_a_grid = np.linspace(np.log(0.04), np.log(30.0), 180)
        alpha_grid = np.exp(log_a_grid)
        med_shares_grid = np.array(
            [float(np.median(_top_k_shares_from_shifted_exp(e_shifted, top_shifted, a))) for a in alpha_grid],
            dtype=float,
        )
        med_shares_asc = np.maximum.accumulate(med_shares_grid[::-1])
        log_a_for_asc = log_a_grid[::-1]

        # Exclude boundary saturation plateaus and deduplicate any interior ties so xp is strictly increasing
        interior_mask = (med_shares_asc > med_shares_asc[0] + 1e-7) & (
            med_shares_asc < med_shares_asc[-1] - 1e-7
        )
        if int(np.sum(interior_mask)) >= 2:
            sub_shares = med_shares_asc[interior_mask]
            sub_log_a = log_a_for_asc[interior_mask]
            uniq_shares, inv_idx = np.unique(sub_shares, return_inverse=True)
            knot_counts = np.bincount(inv_idx).astype(float)
            uniq_log_a = np.bincount(inv_idx, weights=sub_log_a) / knot_counts
        else:
            uniq_shares = np.array([], dtype=float)
            uniq_log_a = np.array([], dtype=float)

        alpha_boot_samples = np.empty_like(sim_shares_boot)
        if uniq_shares.size >= 2:
            require(
                bool(np.all(np.diff(uniq_shares) > 0.0)),
                "Bootstrap lookup share knots must be strictly increasing before interpolation.",
            )
            in_grid = (sim_shares_boot >= uniq_shares[0]) & (sim_shares_boot <= uniq_shares[-1])
            if bool(np.any(in_grid)):
                alpha_boot_samples[in_grid] = np.exp(
                    np.interp(sim_shares_boot[in_grid], uniq_shares, uniq_log_a)
                )
        else:
            in_grid = np.zeros(sim_shares_boot.shape, dtype=bool)
        out_indices = np.flatnonzero(~in_grid)
        n_out_of_grid = int(out_indices.size)
        for o_idx in out_indices:
            s_draw = float(sim_shares_boot[o_idx])
            if s_draw <= lo_open or s_draw >= hi_open:
                n_endpoint_adjusted += 1
                s_draw = min(max(s_draw, lo_open), hi_open)
            sol_b, hit_b = _solve_fs_alpha_for_share(
                e_shifted, top_shifted, s_draw, allow_bracket_boundary_fallback=True
            )
            if hit_b:
                n_bracket_hits += 1
            alpha_boot_samples[o_idx] = sol_b

    ci_lo, ci_hi = np.percentile(alpha_boot_samples, [2.5, 97.5])
    se_alpha = float(np.std(alpha_boot_samples, ddof=1))
    n_total_boundary_mod = int(n_endpoint_adjusted + n_bracket_hits)

    return {
        "p_fraction": p,
        "observed_share": float(observed_top_share),
        "alpha_lorenz": float(alpha_lorenz),
        "alpha_hat": float(alpha_fs),
        "alpha_fs_unbiased": float(alpha_fs),
        "within_theoretical_domain": bool(alpha_fs > 1.0),
        "sim_median_share_at_fs": sim_median_at_fs,
        "sim_median_share_at_lorenz": sim_median_at_lorenz,
        "alpha_se": se_alpha,
        "alpha_ci95_lo": float(ci_lo),
        "alpha_ci95_hi": float(ci_hi),
        "ci_within_theoretical_domain": bool(float(ci_lo) > 1.0),
        "share_boot_draws_within_domain": float(np.mean(alpha_boot_samples > 1.0)),
        "n_out_of_grid_root_solved": n_out_of_grid,
        "n_endpoint_epsilon_adjusted": int(n_endpoint_adjusted),
        "n_bracket_limit_hits": int(n_bracket_hits),
        "n_clipped_boundary_draws": n_total_boundary_mod,
        "boot_samples": alpha_boot_samples,
    }


def compute_frontier_sensitivity_band(
    rho: float = 0.20,
    n_ref: float = 100.0,
    F_ref: float = 100.0,
    baseline_alpha: float = 1.25,
) -> dict:
    """
    Fast, purely deterministic Frontier Calibration Sensitivity Band around active ``baseline_alpha > 1``.
    Guarantees ``1.0 < alpha_sens_lo < baseline_alpha < alpha_sens_hi`` across every valid scenario
    exponent ``baseline_alpha > 1.0`` (including ``1.0 < baseline_alpha < 1.03``), without running
    the 2,000-draw NVCA historical bootstrap.
    """
    b_alpha = float(baseline_alpha)
    require(math.isfinite(b_alpha) and b_alpha > 1.0, f"baseline_alpha must satisfy alpha > 1, got {baseline_alpha}.")

    if abs(b_alpha - 1.25) < 1e-9:
        alpha_sens_lo, alpha_sens_hi = 1.10, 1.40
        is_symmetric = True
        band_definition = (
            "Published Appendix B / Table I frontier calibration range alpha in [1.10, 1.40] "
            "(spanning Q1 2026 Lorenz alpha=1.10 and 2025 Lorenz alpha=1.38 around baseline 1.25)"
        )
    else:
        raw_lo = b_alpha - 0.15
        if raw_lo > 1.005:
            alpha_sens_lo = raw_lo
            is_symmetric = True
            band_definition = (
                f"Scenario calibration sensitivity range alpha in [{alpha_sens_lo:.4g}, {b_alpha + 0.15:.4g}] "
                f"(+/-0.15 around active scenario alpha={b_alpha:.4g})"
            )
        else:
            alpha_sens_lo = 1.0 + 0.5 * (b_alpha - 1.0)
            is_symmetric = False
            band_definition = (
                f"Asymmetric scenario calibration sensitivity range alpha in "
                f"[{alpha_sens_lo:.4g}, {b_alpha + 0.15:.4g}] (bounded above theoretical finite-mean "
                f"limit alpha > 1 around active scenario alpha={b_alpha:.4g})"
            )
        alpha_sens_hi = b_alpha + 0.15

    F_grid = np.geomspace(float(F_ref), 5000.0, 200)
    alpha_band_grid = np.linspace(alpha_sens_lo, alpha_sens_hi, 61)
    n_F_band = float(n_ref) * ((F_grid[None, :] / float(F_ref)) ** (-alpha_band_grid[:, None]))
    neff_band = effective_judgments(n_F_band, rho)
    elast_band = np.abs(elasticity_effective_judgments(n_F_band, rho, alpha=alpha_band_grid[:, None]))

    fstar_at_hi_alpha = float(threshold_F_star(alpha_sens_hi, rho=rho, n_ref=n_ref, F_ref=F_ref))
    fstar_at_lo_alpha = float(threshold_F_star(alpha_sens_lo, rho=rho, n_ref=n_ref, F_ref=F_ref))
    fstar_lo_bound = min(fstar_at_hi_alpha, fstar_at_lo_alpha)
    fstar_hi_bound = max(fstar_at_hi_alpha, fstar_at_lo_alpha)
    fstar_point = float(threshold_F_star(b_alpha, rho=rho, n_ref=n_ref, F_ref=F_ref))

    return {
        "band_type": "frontier_calibration_sensitivity_range",
        "band_definition": band_definition,
        "is_symmetric_alpha_band": is_symmetric,
        "evaluated_at_rho": float(rho),
        "evaluated_at_n_ref": float(n_ref),
        "evaluated_at_F_ref": float(F_ref),
        "alpha_point": b_alpha,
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
    }


def estimate_historical_nvca_trajectory(
    csv_path: str | None = None,
    rho: float = 0.20,
    n_ref: float = 100.0,
    F_ref: float = 100.0,
    baseline_alpha: float = 1.25,
    n_boot: int = 2000,
    seed: int = 2026,
    benchmarks_csv_path: str | None = NVCA_BENCHMARKS_CSV_PATH,
    include_synthetic_benchmarks: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Loads observed published NVCA/PitchBook moments from ``data/nvca_observed_moments.csv``
    and (optionally) synthetic historical calibration benchmarks from the separate file
    ``data/nvca_synthetic_benchmarks.csv``, validates strict schema invariants, computes
    simulation-based finite-sample median-unbiased and continuum Lorenz exponents, performs
    CSV-driven Q1 2026 firm-to-fund unit harmonization, and constructs the deterministic
    Frontier Calibration Sensitivity Band.
    """
    if csv_path is not None:
        df = pd.read_csv(csv_path)
    else:
        obs_df_in = pd.read_csv(NVCA_OBSERVED_CSV_PATH)
        obs_flags = [_parse_strict_bool(v, "is_observed") for v in obs_df_in["is_observed"]]
        require(all(obs_flags), "Every row in nvca_observed_moments.csv must have is_observed=True.")
        if include_synthetic_benchmarks and benchmarks_csv_path is not None and os.path.isfile(benchmarks_csv_path):
            bench_df_in = pd.read_csv(benchmarks_csv_path)
            bench_flags = [_parse_strict_bool(v, "is_observed") for v in bench_df_in["is_observed"]]
            require(not any(bench_flags), "Every row in nvca_synthetic_benchmarks.csv must have is_observed=False.")
            require(
                bool((bench_df_in["data_provenance"] == "calibrated_historical_benchmark").all()),
                "Every row in nvca_synthetic_benchmarks.csv must have data_provenance='calibrated_historical_benchmark'.",
            )
            df = pd.concat([obs_df_in, bench_df_in], ignore_index=True).sort_values("year_numeric").reset_index(drop=True)
        else:
            df = obs_df_in.sort_values("year_numeric").reset_index(drop=True)

    require(not bool(df.isna().any().any()), "Unexpected NULL values in NVCA concentration inputs.")
    require(bool(df["period"].is_unique), "Duplicate period found in NVCA concentration inputs.")
    require(
        not pd.api.types.is_bool_dtype(df["top_k_count"])
        and not pd.api.types.is_bool_dtype(df["total_funds"])
        and pd.api.types.is_integer_dtype(df["top_k_count"])
        and pd.api.types.is_integer_dtype(df["total_funds"])
        and bool((df["top_k_count"] >= 1).all() and (df["top_k_count"] < df["total_funds"]).all()),
        "Invalid top_k_count / total_funds exact integer counts in NVCA concentration inputs.",
    )
    p_series = df["top_k_count"].astype(float) / df["total_funds"].astype(float)
    require(
        bool((df["top_k_capital_share"] > p_series).all() and (df["top_k_capital_share"] < 1.0).all()),
        "top_k_capital_share must satisfy k/N < share < 1 on every NVCA vintage row.",
    )

    # Cross-file reconciliation: verify annual fund-level rows against nvca_historical_brackets_2015_2025.csv
    if csv_path is None and os.path.isfile(NVCA_HISTORICAL_BRACKETS_CSV_PATH):
        bdf_ref = load_and_validate_historical_nvca_brackets(
            NVCA_HISTORICAL_BRACKETS_CSV_PATH,
            cross_check_nvca_tables=False,
        )
        ref_by_yr = {int(r["year"]): r for _, r in bdf_ref.iterrows()}
        for _, r_row in df[df["unit_type"].astype(str) == "funds"].iterrows():
            p_str = str(r_row["period"])
            require(p_str.isdigit(), f"Annual fund-level NVCA period must be an integer year, got {p_str!r}.")
            yr_i = int(p_str)
            require(yr_i in ref_by_yr, f"Annual NVCA year {yr_i} missing from historical brackets reference.")
            ref_r = ref_by_yr[yr_i]
            require(
                int(r_row["total_funds"]) == int(ref_r["total_funds"]),
                f"Cross-file NVCA fund-count mismatch in {yr_i}: {int(r_row['total_funds'])} vs {int(ref_r['total_funds'])}.",
            )
            require(
                abs(float(r_row["total_commitments_usd_bn"]) - float(ref_r["total_commitments_usd_bn"])) <= 1e-9,
                f"Cross-file NVCA commitment mismatch in {yr_i}: "
                f"{float(r_row['total_commitments_usd_bn'])} vs {float(ref_r['total_commitments_usd_bn'])}.",
            )

    records = []
    observed_vintage_cis = {}

    for idx, row in df.iterrows():
        provenance = str(row["data_provenance"])
        if "is_observed" in df.columns:
            try:
                is_obs = _parse_strict_bool(row["is_observed"], "is_observed")
            except ValueError as exc:
                require(False, str(exc))
                is_obs = False
        else:
            is_obs = provenance != "calibrated_historical_benchmark"
        b_res = bootstrap_pareto_alpha_ci(
            total_funds=int(row["total_funds"]),
            top_k=int(row["top_k_count"]),
            observed_top_share=float(row["top_k_capital_share"]),
            n_boot=n_boot,
            seed=seed + int(idx) * 31,
            compute_ci=is_obs,
        )
        fstar_lorenz = float(threshold_F_star(b_res["alpha_lorenz"], rho=rho, n_ref=n_ref, F_ref=F_ref))
        alpha_fs_val = float(b_res["alpha_fs_unbiased"])
        in_domain = bool(alpha_fs_val > 1.0)
        fstar_extrap = float(F_ref) * ((float(n_ref) * float(rho)) ** (1.0 / alpha_fs_val))
        fstar_model_valid = (
            float(threshold_F_star(alpha_fs_val, rho=rho, n_ref=n_ref, F_ref=F_ref)) if in_domain else np.nan
        )

        if is_obs and b_res["boot_samples"].size > 0:
            ci_in_domain = bool(b_res["ci_within_theoretical_domain"])
            fstar_extrap_samples = float(F_ref) * ((float(n_ref) * float(rho)) ** (1.0 / b_res["boot_samples"]))
            ext_lo, ext_hi = np.percentile(fstar_extrap_samples, [2.5, 97.5])
            if ci_in_domain:
                fstar_lo_f: float = float(threshold_F_star(float(b_res["alpha_ci95_hi"]), rho=rho, n_ref=n_ref, F_ref=F_ref))
                fstar_hi_f: float = float(threshold_F_star(float(b_res["alpha_ci95_lo"]), rho=rho, n_ref=n_ref, F_ref=F_ref))
                model_valid_ci: list[float] | None = [fstar_lo_f, fstar_hi_f]
            else:
                fstar_lo_f = np.nan
                fstar_hi_f = np.nan
                model_valid_ci = None

            observed_vintage_cis[str(row["period"])] = {
                "total_funds": int(row["total_funds"]),
                "top_k_count": int(row["top_k_count"]),
                "unit_type": str(row.get("unit_type", "funds")),
                "observed_top_share": float(row["top_k_capital_share"]),
                "alpha_lorenz": b_res["alpha_lorenz"],
                "alpha_fs_unbiased": alpha_fs_val,
                "within_theoretical_domain": in_domain,
                "ci_within_theoretical_domain": ci_in_domain,
                "share_boot_draws_within_domain": b_res["share_boot_draws_within_domain"],
                "sim_median_share_at_fs": b_res["sim_median_share_at_fs"],
                "sim_median_share_at_lorenz": b_res["sim_median_share_at_lorenz"],
                "alpha_ci95": [float(b_res["alpha_ci95_lo"]), float(b_res["alpha_ci95_hi"])],
                "n_out_of_grid_root_solved": int(b_res["n_out_of_grid_root_solved"]),
                "n_endpoint_epsilon_adjusted": int(b_res["n_endpoint_epsilon_adjusted"]),
                "n_bracket_limit_hits": int(b_res["n_bracket_limit_hits"]),
                "n_clipped_boundary_draws": int(b_res["n_clipped_boundary_draws"]),
                "F_star_fs_m": None if not in_domain else float(fstar_model_valid),
                "F_star_algebraic_extrapolation_m": fstar_extrap,
                "F_star_lorenz_m": fstar_lorenz,
                "F_star_ci95_m": model_valid_ci,
                "F_star_extrapolated_ci95_m": [float(ext_lo), float(ext_hi)],
            }
        else:
            ci_in_domain = False
            fstar_lo_f = np.nan
            fstar_hi_f = np.nan

        unit_type_str = str(row.get("unit_type", "funds"))
        excluded_from_structural = bool((not is_obs) or (unit_type_str != "funds") or (not in_domain))
        records.append({
            "period": str(row["period"]),
            "year_numeric": float(row["year_numeric"]),
            "total_funds": int(row["total_funds"]),
            "top_k_count": int(row["top_k_count"]),
            "unit_type": unit_type_str,
            "is_observed": is_obs,
            "excluded_from_structural_calibration": excluded_from_structural,
            "top_k_capital_share": float(row["top_k_capital_share"]),
            "total_commitments_usd_bn": float(row["total_commitments_usd_bn"]),
            "data_provenance": provenance,
            "alpha_lorenz": b_res["alpha_lorenz"],
            "alpha_hat": alpha_fs_val,
            "alpha_fs_unbiased": alpha_fs_val,
            "within_theoretical_domain": in_domain,
            "ci_within_theoretical_domain": (ci_in_domain if is_obs else None),
            "sim_median_share_at_fs": b_res["sim_median_share_at_fs"],
            "alpha_se": np.nan if b_res["alpha_se"] is None else float(b_res["alpha_se"]),
            "alpha_ci95_lo": np.nan if b_res["alpha_ci95_lo"] is None else float(b_res["alpha_ci95_lo"]),
            "alpha_ci95_hi": np.nan if b_res["alpha_ci95_hi"] is None else float(b_res["alpha_ci95_hi"]),
            "F_star_lorenz_m": fstar_lorenz,
            "F_star_hat_m": fstar_model_valid,
            "F_star_extrapolated_m": fstar_extrap,
            "F_star_ci95_lo_m": fstar_lo_f,
            "F_star_ci95_hi_m": fstar_hi_f,
        })

    traj_df = pd.DataFrame(records)

    # Firm-to-fund unit harmonization sensitivity for Q1 2026 (read directly from CSV row rather than hardcoded)
    q1_matches = df[df["period"] == "2026-Q1"]
    q1_harmonization = []
    if len(q1_matches) > 0:
        q1_row_src = q1_matches.iloc[0]
        q1_tot_funds = int(q1_row_src["total_funds"])
        q1_base_firms = int(q1_row_src["top_k_count"])
        q1_obs_share = float(q1_row_src["top_k_capital_share"])
        for k_equiv in (q1_base_firms, q1_base_firms + 1, q1_base_firms + 2, q1_base_firms + 3, 2 * q1_base_firms):
            if k_equiv >= q1_tot_funds:
                continue
            h_res = bootstrap_pareto_alpha_ci(
                total_funds=q1_tot_funds,
                top_k=k_equiv,
                observed_top_share=q1_obs_share,
                n_boot=max(400, n_boot // 2),
                seed=seed + 700 + k_equiv,
                compute_ci=(k_equiv in (q1_base_firms, q1_base_firms + 2)),
            )
            h_alpha_fs = float(h_res["alpha_fs_unbiased"])
            h_in_dom = bool(h_alpha_fs > 1.0)
            q1_harmonization.append({
                "assumed_funds_for_5_firms": k_equiv,
                "funds_per_firm_ratio": round(k_equiv / float(q1_base_firms), 2),
                "p_fund_fraction": float(k_equiv / float(q1_tot_funds)),
                "alpha_lorenz": h_res["alpha_lorenz"],
                "alpha_fs_unbiased": h_alpha_fs,
                "within_theoretical_domain": h_in_dom,
                "F_star_lorenz_m": float(threshold_F_star(h_res["alpha_lorenz"], rho=rho, n_ref=n_ref, F_ref=F_ref)),
                "F_star_fs_m": (
                    float(threshold_F_star(h_alpha_fs, rho=rho, n_ref=n_ref, F_ref=F_ref)) if h_in_dom else None
                ),
                "F_star_algebraic_extrapolation_m": float(F_ref) * ((float(n_ref) * float(rho)) ** (1.0 / h_alpha_fs)),
                "alpha_ci95": (
                    [float(h_res["alpha_ci95_lo"]), float(h_res["alpha_ci95_hi"])]
                    if h_res["alpha_ci95_lo"] is not None
                    else None
                ),
            })

    # Also document 2021 Appendix B fixed-N=585 reference vs N=1,621 official NVCA 2026 Yearbook fund count
    ref_2021_fixed585_lorenz = pareto_alpha_from_top_share(10.0 / 585.0, 0.130)
    ref_2021_official1621_lorenz = pareto_alpha_from_top_share(10.0 / 1621.0, 0.130)

    sensitivity_and_uncertainty = compute_frontier_sensitivity_band(
        rho=rho,
        n_ref=n_ref,
        F_ref=F_ref,
        baseline_alpha=baseline_alpha,
    )
    sensitivity_and_uncertainty["observed_vintage_bootstrap_cis"] = observed_vintage_cis
    sensitivity_and_uncertainty["q1_2026_unit_harmonization"] = q1_harmonization
    sensitivity_and_uncertainty["note_2021_fixed_N585_lorenz_alpha"] = float(ref_2021_fixed585_lorenz)
    sensitivity_and_uncertainty["note_2021_official_N1621_lorenz_alpha"] = float(ref_2021_official1621_lorenz)
    return traj_df, sensitivity_and_uncertainty


def lognormal_kingmakers_n(
    F: float | np.ndarray,
    mu_log_m: float,
    sigma_log: float,
    kappa: float = 1.0,
    n_ref: float = 100.0,
    F_ref: float = 100.0,
) -> float | np.ndarray:
    """
    Lognormal allocator eligibility count n_LN(F; kappa) anchored at n_LN(F_ref; kappa) = n_ref:
        n_LN(F; kappa) = n_ref * [1 - Phi((ln(F/kappa) - mu_log_m)/sigma_log)]
                               / [1 - Phi((ln(F_ref/kappa) - mu_log_m)/sigma_log)]
    where an experiment of cost F requires fund size K >= F / kappa.
    """
    require(
        math.isfinite(float(mu_log_m))
        and math.isfinite(float(sigma_log))
        and float(sigma_log) > 0.0
        and math.isfinite(float(kappa))
        and 0.0 < float(kappa) <= 1.0
        and math.isfinite(float(n_ref))
        and float(n_ref) > 0.0
        and math.isfinite(float(F_ref))
        and float(F_ref) > 0.0,
        "Invalid parameters in lognormal_kingmakers_n.",
    )
    F_arr = np.asarray(F, dtype=float)
    require(bool(np.all(np.isfinite(F_arr)) and np.all(F_arr > 0.0)), "F must be finite and > 0 in lognormal_kingmakers_n.")
    sf_ref = float(stats.norm.sf((math.log(float(F_ref) / float(kappa)) - float(mu_log_m)) / float(sigma_log)))
    require(sf_ref > 0.0, "Reference survival probability under lognormal specification underflowed to 0.")
    z_F = (np.log(F_arr / float(kappa)) - float(mu_log_m)) / float(sigma_log)
    out = float(n_ref) * (stats.norm.sf(z_F) / sf_ref)
    return float(out) if np.ndim(F) == 0 else out


def lognormal_local_elasticity_alpha(
    F: float | np.ndarray,
    mu_log_m: float,
    sigma_log: float,
    kappa: float = 1.0,
) -> float | np.ndarray:
    """
    Local upper-tail thinning elasticity alpha_loc(F; kappa) = -d ln n_LN(F; kappa) / d ln F
        = phi(z) / [sigma_log * (1 - Phi(z))],   z = (ln(F/kappa) - mu_log_m) / sigma_log.
    """
    require(
        math.isfinite(float(mu_log_m))
        and math.isfinite(float(sigma_log))
        and float(sigma_log) > 0.0
        and math.isfinite(float(kappa))
        and 0.0 < float(kappa) <= 1.0,
        "Invalid parameters in lognormal_local_elasticity_alpha.",
    )
    F_arr = np.asarray(F, dtype=float)
    require(bool(np.all(np.isfinite(F_arr)) and np.all(F_arr > 0.0)), "F must be finite and > 0.")
    z_F = (np.log(F_arr / float(kappa)) - float(mu_log_m)) / float(sigma_log)
    sf_F = np.maximum(stats.norm.sf(z_F), 1e-300)
    out = stats.norm.pdf(z_F) / (float(sigma_log) * sf_F)
    return float(out) if np.ndim(F) == 0 else out


def lognormal_threshold_F_star(
    mu_log_m: float,
    sigma_log: float,
    rho: float = 0.20,
    kappa: float = 1.0,
    n_ref: float = 100.0,
    F_ref: float = 100.0,
) -> float | None:
    """
    Distribution-free Proposition 3 critical threshold F*_LN solving n_LN(F*_LN; kappa) * rho = 1
    (i.e. n_LN(F*_LN; kappa) = 1 / rho, where effective judgments equal 1 / [rho * (2 - rho)] and
    attain a fraction 1 / (2 - rho) of the 1 / rho information ceiling — e.g. 55.56% at rho = 0.20):
        F*_LN(kappa) = kappa * exp(mu_log_m + sigma_log * Phi^{-1}(1 - sf_ref / (n_ref * rho))).
    Returns ``None`` when no positive threshold crossing exists (i.e. when sf_ref / (n_ref * rho) >= 1,
    meaning the implied total population is at or below 1 / rho even as F -> 0+).
    """
    require(
        math.isfinite(float(mu_log_m))
        and math.isfinite(float(sigma_log))
        and float(sigma_log) > 0.0
        and math.isfinite(float(rho))
        and 0.0 < float(rho) < 1.0
        and math.isfinite(float(kappa))
        and 0.0 < float(kappa) <= 1.0
        and math.isfinite(float(n_ref))
        and float(n_ref) > 0.0
        and math.isfinite(float(F_ref))
        and float(F_ref) > 0.0,
        "Invalid parameters in lognormal_threshold_F_star.",
    )
    sf_ref = float(stats.norm.sf((math.log(float(F_ref) / float(kappa)) - float(mu_log_m)) / float(sigma_log)))
    target_sf = sf_ref / (float(n_ref) * float(rho))
    if target_sf >= 1.0:
        return None
    z_star = float(stats.norm.isf(target_sf))
    return float(kappa) * math.exp(float(mu_log_m) + float(sigma_log) * z_star)


def lognormal_fixed_pop_kingmakers_n(
    F: float | np.ndarray,
    mu_log_m: float,
    sigma_log: float,
    n_population: float,
    kappa: float = 1.0,
) -> float | np.ndarray:
    """
    Fixed-population lognormal allocator eligibility count:
        n_LN_pop(F; kappa, N_pop) = N_pop * [1 - Phi((ln(F/kappa) - mu_log_m) / sigma_log)],
    isolating the effect of maximum single-experiment check allocation kappa in (0, 1] while
    holding the underlying investor population N_pop constant.
    """
    require(
        math.isfinite(float(mu_log_m))
        and math.isfinite(float(sigma_log))
        and float(sigma_log) > 0.0
        and math.isfinite(float(n_population))
        and float(n_population) > 0.0
        and math.isfinite(float(kappa))
        and 0.0 < float(kappa) <= 1.0,
        "Invalid parameters in lognormal_fixed_pop_kingmakers_n.",
    )
    F_arr = np.asarray(F, dtype=float)
    require(
        bool(np.all(np.isfinite(F_arr)) and np.all(F_arr > 0.0)),
        "F must be finite and > 0 in lognormal_fixed_pop_kingmakers_n.",
    )
    z_F = (np.log(F_arr / float(kappa)) - float(mu_log_m)) / float(sigma_log)
    out = float(n_population) * stats.norm.sf(z_F)
    return float(out) if np.ndim(F) == 0 else out


def lognormal_fixed_pop_threshold_F_star(
    mu_log_m: float,
    sigma_log: float,
    n_population: float,
    rho: float = 0.20,
    kappa: float = 1.0,
) -> float | None:
    """
    Fixed-population Proposition 3 critical threshold solving n_LN_pop(F*; kappa, N_pop) * rho = 1:
        F*_LN_pop(kappa; N_pop) = kappa * exp(mu_log_m + sigma_log * Phi^{-1}(1 - 1 / (N_pop * rho))).
    Returns ``None`` when N_pop * rho <= 1 (no positive threshold crossing exists).
    """
    require(
        math.isfinite(float(mu_log_m))
        and math.isfinite(float(sigma_log))
        and float(sigma_log) > 0.0
        and math.isfinite(float(n_population))
        and float(n_population) > 0.0
        and math.isfinite(float(rho))
        and 0.0 < float(rho) < 1.0
        and math.isfinite(float(kappa))
        and 0.0 < float(kappa) <= 1.0,
        "Invalid parameters in lognormal_fixed_pop_threshold_F_star.",
    )
    target_sf = 1.0 / (float(n_population) * float(rho))
    if target_sf >= 1.0:
        return None
    z_star = float(stats.norm.isf(target_sf))
    return float(kappa) * math.exp(float(mu_log_m) + float(sigma_log) * z_star)


def _compute_lognormal_point_metrics(
    fv: float,
    n_ln_raw: float,
    alpha_loc: float,
    rho: float,
) -> dict:
    """
    Computes floored and Poisson effective judgments, zero-investor probability Pr(N=0) = exp(-n_raw),
    and separates continuous algebraic elasticity from the floored effective-judgment elasticity
    (which equals 0.0 whenever the n >= 1 floor binds, and None at the exact n == 1 kink).
    """
    n_ln_floored = max(1.0, float(n_ln_raw))
    neff_ln_floored = float(effective_judgments(n_ln_floored, rho))
    pois_ln = poisson_stochastic_neff(max(1e-15, float(n_ln_raw)), rho)
    prob_zero_pct = float(100.0 * math.exp(-float(n_ln_raw)))

    denom_raw = 1.0 + (float(n_ln_raw) - 1.0) * float(rho)
    elast_continuous: float | None = (
        float(float(alpha_loc) * (1.0 - float(rho)) / denom_raw) if denom_raw > 1e-12 else None
    )
    if float(n_ln_raw) < 1.0 - 1e-12:
        elast_floored: float | None = 0.0
    elif float(n_ln_raw) > 1.0 + 1e-12:
        elast_floored = elast_continuous
    else:
        elast_floored = None

    return {
        "F_millions": float(fv),
        "n_kingmakers_raw": float(n_ln_raw),
        "floor_binds_n_lt_1": bool(float(n_ln_raw) < 1.0 - 1e-12),
        "prob_zero_allocators_pct": prob_zero_pct,
        "n_eff_floored_ge1": neff_ln_floored,
        "n_eff_poisson_expected": float(pois_ln["poisson_expected_neff"]),
        "n_eff_poisson_conditional_ge1": float(pois_ln["poisson_conditional_neff_ge1"]),
        "local_thinning_alpha": float(alpha_loc),
        "abs_elasticity_eps": elast_floored,
        "abs_elasticity_eps_floored": elast_floored,
        "abs_elasticity_eps_continuous": elast_continuous,
    }


def load_and_validate_historical_nvca_brackets(
    brackets_csv_path: str = NVCA_HISTORICAL_BRACKETS_CSV_PATH,
    observed_csv_path: str = NVCA_OBSERVED_CSV_PATH,
    benchmarks_csv_path: str = NVCA_BENCHMARKS_CSV_PATH,
    cross_check_nvca_tables: bool = True,
    enforce_versioned_published_diffs: bool = True,
) -> pd.DataFrame:
    """
    Loads ``data/nvca_historical_brackets_2015_2025.csv`` and enforces strict economic,
    integer-type, contiguous-year, disclosed-coverage, versioned source-reconciliation,
    and cross-file accounting invariants:
      1. Unique and complete contiguous annual coverage 2015..2025 (11 integer years).
      2. Positive exact-integer fund counts with 1 <= disclosed_size_fund_count <= total_funds.
      3. Strictly positive finite total commitments, medians, and averages (average >= median > 0).
      4. Nonnegative finite size-bucket capital amounts, each bounded by aggregate commitments,
         whose six-bucket sum matches ``NVCA_2026_YEARBOOK_PUBLISHED_BRACKET_DIFFS_BN`` within
         $0.015bn (rejecting any newly introduced bracket discrepancy beyond documented NVCA differences).
      5. Consistency between disclosed_size_fund_count * reported_average_fund_size_usd_m / 1000
         and reported aggregate commitments within exact published $0.1m-average rounding bounds.
      6. Cross-file reconciliation of every annual ``total_funds`` and ``total_commitments_usd_bn``
         against ``nvca_observed_moments.csv`` (2021, 2025) and ``nvca_synthetic_benchmarks.csv``
         (2015-2020, 2022-2024).
    """
    require(os.path.isfile(brackets_csv_path), f"Missing historical NVCA brackets CSV: {brackets_csv_path}")
    raw_bdf = pd.read_csv(brackets_csv_path)
    req_cols = {
        "year",
        "total_funds",
        "total_commitments_usd_bn",
        "disclosed_size_fund_count",
        "reported_median_fund_size_usd_m",
        "reported_average_fund_size_usd_m",
        "cap_lt_50m_usd_bn",
        "cap_50m_100m_usd_bn",
        "cap_100m_250m_usd_bn",
        "cap_250m_500m_usd_bn",
        "cap_500m_1bn_usd_bn",
        "cap_ge_1bn_usd_bn",
    }
    require(req_cols.issubset(set(raw_bdf.columns)), "Missing columns in nvca_historical_brackets_2015_2025.csv.")
    require(
        not bool(raw_bdf[list(req_cols)].isna().any().any()),
        "Unexpected NULLs in nvca_historical_brackets_2015_2025.csv.",
    )

    for int_col in ("year", "total_funds", "disclosed_size_fund_count"):
        require(
            not pd.api.types.is_bool_dtype(raw_bdf[int_col]) and pd.api.types.is_integer_dtype(raw_bdf[int_col]),
            f"Column '{int_col}' in nvca_historical_brackets_2015_2025.csv must be exact integer dtype.",
        )

    require(bool(raw_bdf["year"].is_unique), "Duplicate year detected in nvca_historical_brackets_2015_2025.csv.")
    bdf = raw_bdf.sort_values("year").reset_index(drop=True)
    expected_years = list(range(2015, 2026))
    require(
        bdf["year"].astype(int).tolist() == expected_years,
        f"nvca_historical_brackets_2015_2025.csv must cover contiguous years {expected_years}, got {bdf['year'].tolist()}.",
    )

    tot_funds = bdf["total_funds"].to_numpy(dtype=int)
    disc_funds = bdf["disclosed_size_fund_count"].to_numpy(dtype=int)
    require(
        bool(np.all(tot_funds >= 1) and np.all(disc_funds >= 1) and np.all(disc_funds <= tot_funds)),
        "Require 1 <= disclosed_size_fund_count <= total_funds on every historical NVCA row.",
    )

    tot_bn_arr = bdf["total_commitments_usd_bn"].to_numpy(dtype=float)
    med_m_arr = bdf["reported_median_fund_size_usd_m"].to_numpy(dtype=float)
    avg_m_arr = bdf["reported_average_fund_size_usd_m"].to_numpy(dtype=float)
    require(
        bool(
            np.all(np.isfinite(tot_bn_arr))
            and np.all(tot_bn_arr > 0.0)
            and np.all(np.isfinite(med_m_arr))
            and np.all(med_m_arr > 0.0)
            and np.all(np.isfinite(avg_m_arr))
            and np.all(avg_m_arr >= med_m_arr)
        ),
        "Total commitments, median fund size, and average fund size must be finite and strictly positive (with average >= median).",
    )

    bracket_cols = [
        "cap_lt_50m_usd_bn",
        "cap_50m_100m_usd_bn",
        "cap_100m_250m_usd_bn",
        "cap_250m_500m_usd_bn",
        "cap_500m_1bn_usd_bn",
        "cap_ge_1bn_usd_bn",
    ]
    br_mat = bdf[bracket_cols].to_numpy(dtype=float)
    require(
        bool(np.all(np.isfinite(br_mat)) and np.all(br_mat >= 0.0)),
        "All NVCA size-bracket capital amounts must be finite and nonnegative.",
    )
    require(
        bool(np.all(br_mat <= (tot_bn_arr[:, None] + 0.06))),
        "Individual NVCA size-bracket capital cannot exceed total annual commitments.",
    )
    br_sums = np.sum(br_mat, axis=1)
    if enforce_versioned_published_diffs:
        for idx, yr in enumerate(expected_years):
            exp_diff = float(NVCA_2026_YEARBOOK_PUBLISHED_BRACKET_DIFFS_BN[yr])
            act_diff = float(br_sums[idx] - tot_bn_arr[idx])
            require(
                abs(act_diff - exp_diff) <= 0.015,
                f"NVCA bracket-sum reconciliation failure in {yr}: sum(brackets)-total = {act_diff:+.3f}bn "
                f"deviates from documented NVCA 2026 Yearbook discrepancy {exp_diff:+.2f}bn beyond $0.015bn.",
            )
    else:
        require(
            bool(np.all(np.abs(br_sums - tot_bn_arr) <= NVCA_CONVENTIONAL_ROUNDING_BOUND_BN)),
            "Sum of the six NVCA size brackets exceeds conventional rounding bound ($0.305bn).",
        )

    implied_disc_tot_bn = (disc_funds.astype(float) * avg_m_arr) / 1000.0
    avg_round_tol_bn = 0.05 * (disc_funds.astype(float) / 1000.0) + 0.015
    require(
        bool(np.all(np.abs(implied_disc_tot_bn - tot_bn_arr) <= avg_round_tol_bn)),
        "disclosed_size_fund_count * reported_average_fund_size_usd_m / 1000 fails exact rounding reconciliation with total_commitments_usd_bn.",
    )

    if cross_check_nvca_tables:
        require(
            os.path.isfile(observed_csv_path) and os.path.isfile(benchmarks_csv_path),
            "Cross-file NVCA reconciliation requires both nvca_observed_moments.csv and nvca_synthetic_benchmarks.csv.",
        )
        obs_df = pd.read_csv(observed_csv_path)
        ben_df = pd.read_csv(benchmarks_csv_path)
        ann_obs = obs_df[obs_df["unit_type"].astype(str) == "funds"].copy()
        ann_ben = ben_df[ben_df["unit_type"].astype(str) == "funds"].copy()
        comb_ann = pd.concat([ann_obs, ann_ben], ignore_index=True)
        require(
            all(str(p).isdigit() for p in comb_ann["period"]),
            "Annual fund-level NVCA rows must have integer year periods.",
        )
        comb_ann["year_int"] = comb_ann["period"].astype(int)
        require(
            bool(comb_ann["year_int"].is_unique),
            "Duplicate annual year across nvca_observed_moments.csv and nvca_synthetic_benchmarks.csv.",
        )
        comb_ann = comb_ann.sort_values("year_int").reset_index(drop=True)
        require(
            comb_ann["year_int"].tolist() == expected_years,
            f"Combined NVCA annual fund tables must cover {expected_years}, got {comb_ann['year_int'].tolist()}.",
        )
        for idx, yr in enumerate(expected_years):
            c_row = comb_ann.iloc[idx]
            require(
                int(bdf.loc[idx, "total_funds"]) == int(c_row["total_funds"]),
                f"Cross-file NVCA total_funds mismatch in {yr}: brackets CSV has {int(bdf.loc[idx, 'total_funds'])} "
                f"vs {int(c_row['total_funds'])} in trajectory CSVs.",
            )
            require(
                abs(float(bdf.loc[idx, "total_commitments_usd_bn"]) - float(c_row["total_commitments_usd_bn"])) <= 1e-9,
                f"Cross-file NVCA total_commitments_usd_bn mismatch in {yr}: brackets CSV has "
                f"{float(bdf.loc[idx, 'total_commitments_usd_bn'])} vs {float(c_row['total_commitments_usd_bn'])}.",
            )
    return bdf


def evaluate_historical_nvca_distributions_2015_2024(
    alpha_2025_shape: float,
    sigma_2025_lognormal: float,
    brackets_csv_path: str = NVCA_HISTORICAL_BRACKETS_CSV_PATH,
    use_disclosed_fund_denominator: bool = False,
    capital_denominator: str = "annual_total",
) -> dict:
    """
    Retrospective 2015-2024 historical validation across 10 observed NVCA Yearbook fundraising vintages
    (40 published empirical moments: 10 annual fund medians + 30 cumulative capital-size bracket shares),
    holding each distribution's shape parameter fixed at its 2025 calibration (alpha_2025, sigma_2025)
    and rescaling each vintage's mean using observed aggregate capital raised divided by closed fund count
    (or ``disclosed_size_fund_count`` when ``use_disclosed_fund_denominator=True``).
    Supports both ``capital_denominator='annual_total'`` (published annual commitments) and
    ``capital_denominator='bracket_sum'`` (sum of the six published size brackets).
    Uses exclusively published NVCA 2026 Yearbook statistics (zero synthetic concentration benchmarks).
    """
    require(
        capital_denominator in ("annual_total", "bracket_sum"),
        f"capital_denominator must be 'annual_total' or 'bracket_sum', got {capital_denominator!r}.",
    )
    bdf = load_and_validate_historical_nvca_brackets(brackets_csv_path)
    hist_df = bdf[bdf["year"] <= 2024].copy()
    require(len(hist_df) == 10, f"Expected 10 historical vintages (2015-2024), found {len(hist_df)}.")

    bracket_cols = [
        "cap_lt_50m_usd_bn",
        "cap_50m_100m_usd_bn",
        "cap_100m_250m_usd_bn",
        "cap_250m_500m_usd_bn",
        "cap_500m_1bn_usd_bn",
        "cap_ge_1bn_usd_bn",
    ]
    vintage_rows = []
    par_med_errs, ln_med_errs = [], []
    par_cap_errs, ln_cap_errs = [], []
    ln_med_wins, par_med_wins = 0, 0
    ln_cap_wins, par_cap_wins = 0, 0
    denom_col = "disclosed_size_fund_count" if use_disclosed_fund_denominator else "total_funds"

    for _, r in hist_df.iterrows():
        yr = int(r["year"])
        n_f = int(r["total_funds"])
        n_denom = int(r[denom_col])
        tot_bn = float(r["total_commitments_usd_bn"])
        bsum_bn = float(sum(float(r[c]) for c in bracket_cols))
        cap_denom_bn = tot_bn if capital_denominator == "annual_total" else bsum_bn
        obs_med = float(r["reported_median_fund_size_usd_m"])
        mu_m = (tot_bn * 1000.0) / float(n_denom)

        kmin_m = mu_m * (1.0 - 1.0 / float(alpha_2025_shape))
        par_med = float(kmin_m * (2.0 ** (1.0 / float(alpha_2025_shape))))
        ln_med = float(mu_m * math.exp(-0.5 * (float(sigma_2025_lognormal) ** 2)))
        mu_ln = math.log(ln_med)

        pe_m = abs(par_med - obs_med)
        le_m = abs(ln_med - obs_med)
        par_med_errs.append(pe_m)
        ln_med_errs.append(le_m)
        if le_m < pe_m:
            ln_med_wins += 1
        elif pe_m < le_m:
            par_med_wins += 1

        c250_bn = float(r["cap_250m_500m_usd_bn"] + r["cap_500m_1bn_usd_bn"] + r["cap_ge_1bn_usd_bn"])
        c500_bn = float(r["cap_500m_1bn_usd_bn"] + r["cap_ge_1bn_usd_bn"])
        c1000_bn = float(r["cap_ge_1bn_usd_bn"])
        obs_shares = {
            250: 100.0 * c250_bn / cap_denom_bn,
            500: 100.0 * c500_bn / cap_denom_bn,
            1000: 100.0 * c1000_bn / cap_denom_bn,
        }
        br_preds = {}
        for cutoff, obs_sh in obs_shares.items():
            p_sh = float(100.0 * ((kmin_m / float(cutoff)) ** (float(alpha_2025_shape) - 1.0)))
            l_sh = float(
                100.0
                * stats.norm.cdf(
                    (mu_ln + float(sigma_2025_lognormal) ** 2 - math.log(float(cutoff)))
                    / float(sigma_2025_lognormal)
                )
            )
            pe_s = abs(p_sh - obs_sh)
            le_s = abs(l_sh - obs_sh)
            par_cap_errs.append(pe_s)
            ln_cap_errs.append(le_s)
            if le_s < pe_s:
                ln_cap_wins += 1
            elif pe_s < le_s:
                par_cap_wins += 1
            br_preds[f"ge_{cutoff}m"] = {
                "observed_pct": obs_sh,
                "pareto_pred_pct": p_sh,
                "lognormal_pred_pct": l_sh,
            }

        vintage_rows.append({
            "year": yr,
            "total_funds": n_f,
            "total_commitments_usd_bn": tot_bn,
            "bracket_sum_usd_bn": bsum_bn,
            "bracket_minus_total_usd_bn": bsum_bn - tot_bn,
            "disclosed_size_fund_count": int(r["disclosed_size_fund_count"]),
            "aggregate_mean_usd_m": mu_m,
            "observed_median_usd_m": obs_med,
            "pareto_pred_median_usd_m": par_med,
            "lognormal_pred_median_usd_m": ln_med,
            "brackets": br_preds,
        })

    par_med_mae = float(np.mean(par_med_errs))
    ln_med_mae = float(np.mean(ln_med_errs))
    par_cap_mae = float(np.mean(par_cap_errs))
    ln_cap_mae = float(np.mean(ln_cap_errs))

    return {
        "evaluation_type": "retrospective_2015_2024_observed_nvca_yearbook_moments",
        "mean_denominator_basis": "disclosed_size_fund_count" if use_disclosed_fund_denominator else "total_funds",
        "capital_share_denominator_basis": capital_denominator,
        "uses_synthetic_concentration_benchmarks": False,
        "n_historical_vintages": len(vintage_rows),
        "n_total_moment_comparisons": int(len(par_med_errs) + len(par_cap_errs)),
        "pareto_median_mae_usd_m": par_med_mae,
        "lognormal_median_mae_usd_m": ln_med_mae,
        "median_mae_reduction_pct": float((1.0 - ln_med_mae / par_med_mae) * 100.0),
        "pareto_better_median_count": int(par_med_wins),
        "lognormal_better_median_count": int(ln_med_wins),
        "pareto_capital_share_mae_pp": par_cap_mae,
        "lognormal_capital_share_mae_pp": ln_cap_mae,
        "capital_share_mae_reduction_pct": float((1.0 - ln_cap_mae / par_cap_mae) * 100.0),
        "pareto_better_capital_share_count": int(par_cap_wins),
        "lognormal_better_capital_share_count": int(ln_cap_wins),
        "lognormal_better_total_count": int(ln_med_wins + ln_cap_wins),
        "vintages": vintage_rows,
    }


def run_independent_empirical_diagnostics(
    alpha_baseline: float = 1.25,
    rho: float = 0.20,
    n_ref: float = 100.0,
    F_ref: float = 100.0,
    c_synd: float = 5.0,
    gamma_synd: float = 0.70,
    n_pred_sims: int = 20000,
    seed: int = 2026,
    observed_csv_path: str = NVCA_OBSERVED_CSV_PATH,
) -> dict:
    """
    Runs four econometric and structural robustness diagnostics evaluating the
    maintained assumptions of the calibrated theoretical model against official
    2026 NVCA Yearbook statistical tables (reading annual fund moments directly
    from ``nvca_observed_moments.csv``):
      1. Official 2025 NVCA top-10 fund reconstruction & multi-fund firm audit
         (10 funds = $22,063.68m / $67,000m = 32.93%, managed by 8 distinct firms
         because Lightspeed manages 3 of the 10 vehicles).
      2. Fitted 2025 Full Pareto vs. Lognormal median comparison against NVCA's
         published $26.0m median (under both aggregate-derived mean $114.53m and
         published disclosed-sample mean $127.40m), alongside descriptive local
         upper-tail slope diagnostics across NVCA's $250m/$500m/$1bn size brackets
         (noting explicitly that truncated Pareto and double Pareto-lognormal
         models are not estimated by maximum likelihood from aggregate tables).
      3. Active-alpha cross-vintage predictive distribution check (20,000 simulated
         fund populations per observed annual fund vintage read from the CSV).
      4. Stochastic Poisson allocator availability — both unconditional E[n_eff(N)]
         and conditional on successful financing eligibility E[n_eff(N) | N >= 1] —
         together with syndicated threshold scaling F*_synd = c * gamma * F* and
         Table BI's 34-fold parameter uncertainty grid ($192m to $6,579m).
    """
    obs_nvca_df = pd.read_csv(observed_csv_path)
    annual_funds_df = obs_nvca_df[obs_nvca_df["unit_type"].astype(str) == "funds"].sort_values("year_numeric")
    require(len(annual_funds_df) >= 1, "Expected at least one annual fund-level row in nvca_observed_moments.csv.")
    row_2025_matches = annual_funds_df[annual_funds_df["period"].astype(str) == "2025"]
    require(len(row_2025_matches) == 1, "Expected exact '2025' annual fund row in nvca_observed_moments.csv.")
    row_2025 = row_2025_matches.iloc[0]

    # 1. Official 2025 NVCA Yearbook Top-10 Funds Table reconstruction
    nvca_2025_top10_funds = [
        {"fund": "Founders Fund Growth III", "firm": "Founders Fund", "size_usd_m": 4600.00},
        {"fund": "Lightspeed Opportunity Fund III", "firm": "Lightspeed Venture Partners", "size_usd_m": 3282.52},
        {"fund": "Greenoaks 6", "firm": "Greenoaks", "size_usd_m": 2500.00},
        {"fund": "Cosmic - Bet 4", "firm": "Cosmic", "size_usd_m": 2379.00},
        {"fund": "Lightspeed Venture Partners XV", "firm": "Lightspeed Venture Partners", "size_usd_m": 2180.00},
        {"fund": "US Innovative Technology Fund", "firm": "USIT", "size_usd_m": 1777.65},
        {"fund": "Lightspeed Venture Partners Select VI", "firm": "Lightspeed Venture Partners", "size_usd_m": 1744.51},
        {"fund": "Frazier Life Sciences XII", "firm": "Frazier Life Sciences", "size_usd_m": 1300.00},
        {"fund": "TCG Crossover Fund III", "firm": "TCG Crossover", "size_usd_m": 1300.00},
        {"fund": "Emergence Capital Partners VII", "firm": "Emergence Capital", "size_usd_m": 1000.00},
    ]
    top10_sum_m = float(sum(item["size_usd_m"] for item in nvca_2025_top10_funds))
    total_2025_cap_m = float(row_2025["total_commitments_usd_bn"]) * 1000.0
    total_2025_funds = int(row_2025["total_funds"])
    top_k_2025 = int(row_2025["top_k_count"])
    s_2025 = float(row_2025["top_k_capital_share"])
    distinct_firms_in_top10 = len({item["firm"] for item in nvca_2025_top10_funds})
    lightspeed_sum_m = float(
        sum(item["size_usd_m"] for item in nvca_2025_top10_funds if item["firm"] == "Lightspeed Venture Partners")
    )
    top10_check_capacity_1bn = []
    for kappa_chk in (0.10, 0.20, 0.25, 0.50, 1.00):
        elig_items = [it for it in nvca_2025_top10_funds if float(it["size_usd_m"]) * kappa_chk >= 1000.0 - 1e-9]
        top10_check_capacity_1bn.append({
            "max_deal_allocation_share_kappa": float(kappa_chk),
            "required_fund_size_for_1bn_m": float(1000.0 / kappa_chk),
            "eligible_top10_vehicles": int(len(elig_items)),
            "eligible_top10_distinct_firms": int(len({it["firm"] for it in elig_items})),
        })

    # 2. Fitted Full Pareto vs. Lognormal 4-moment comparison (median + 3 out-of-sample 2025 NVCA capital brackets)
    nvca_official_median_m = 26.00
    nvca_aggregate_mean_m = total_2025_cap_m / float(total_2025_funds)
    nvca_reported_disclosed_mean_m = 127.40
    p_2025 = float(top_k_2025) / float(total_2025_funds)
    alpha_2025_lorenz = float(pareto_alpha_from_top_share(p_2025, s_2025))

    pareto_kmin_agg_m = nvca_aggregate_mean_m * (1.0 - 1.0 / alpha_2025_lorenz)
    pareto_median_agg_m = float(pareto_kmin_agg_m * (2.0 ** (1.0 / alpha_2025_lorenz)))
    pareto_kmin_pub_m = nvca_reported_disclosed_mean_m * (1.0 - 1.0 / alpha_2025_lorenz)
    pareto_median_pub_m = float(pareto_kmin_pub_m * (2.0 ** (1.0 / alpha_2025_lorenz)))

    lognormal_sigma = float(stats.norm.ppf(s_2025) - stats.norm.ppf(p_2025))
    lognormal_median_agg_m = float(nvca_aggregate_mean_m * math.exp(-0.5 * (lognormal_sigma ** 2)))
    lognormal_median_pub_m = float(nvca_reported_disclosed_mean_m * math.exp(-0.5 * (lognormal_sigma ** 2)))
    mu_log_agg = float(math.log(lognormal_median_agg_m))
    mu_log_pub = float(math.log(lognormal_median_pub_m))

    # Out-of-sample 2025 NVCA Yearbook capital-by-size brackets: [$250m,$500m)=$11.6B, [$500m,$1B)=$11.9B, >=$1B=$23.1B
    obs_bracket_totals_bn = {250.0: 46.6, 500.0: 35.0, 1000.0: 23.1}
    bracket_moment_rows = []
    par_abs_errs_pp = []
    ln_abs_errs_pp = []
    for cutoff_m, cap_bn in obs_bracket_totals_bn.items():
        obs_pct = (cap_bn / (total_2025_cap_m / 1000.0)) * 100.0
        par_agg_pct = float(((pareto_kmin_agg_m / cutoff_m) ** (alpha_2025_lorenz - 1.0)) * 100.0)
        par_pub_pct = float(((pareto_kmin_pub_m / cutoff_m) ** (alpha_2025_lorenz - 1.0)) * 100.0)
        ln_agg_pct = float(stats.norm.cdf((mu_log_agg + lognormal_sigma ** 2 - math.log(cutoff_m)) / lognormal_sigma) * 100.0)
        ln_pub_pct = float(stats.norm.cdf((mu_log_pub + lognormal_sigma ** 2 - math.log(cutoff_m)) / lognormal_sigma) * 100.0)
        par_abs_errs_pp.append(abs(par_agg_pct - obs_pct))
        ln_abs_errs_pp.append(abs(ln_agg_pct - obs_pct))
        bracket_moment_rows.append({
            "threshold_usd_m": float(cutoff_m),
            "observed_capital_usd_bn": float(cap_bn),
            "observed_share_pct": float(obs_pct),
            "pareto_pred_share_agg_mean_pct": par_agg_pct,
            "lognormal_pred_share_agg_mean_pct": ln_agg_pct,
            "pareto_pred_share_pub_mean_pct": par_pub_pct,
            "lognormal_pred_share_pub_mean_pct": ln_pub_pct,
        })

    # Descriptive local upper-tail bracket slopes from NVCA 2026 Yearbook p. 16 ($46.6B >= $250m, $35.0B >= $500m, $23.1B >= $1bn)
    alpha_bucket_250_500 = float(1.0 + math.log(46.6 / 35.0) / math.log(2.0))
    alpha_bucket_500_1000 = float(1.0 + math.log(35.0 / 23.1) / math.log(2.0))
    within_vintage_4mom = {
        "validation_scope": "within_vintage_2025_additional_overlapping_moments",
        "capital_brackets": bracket_moment_rows,
        "pareto_bracket_mae_pp": float(np.mean(par_abs_errs_pp)),
        "lognormal_bracket_mae_pp": float(np.mean(ln_abs_errs_pp)),
        "lognormal_dominates_all_four_moments": bool(
            abs(lognormal_median_agg_m - nvca_official_median_m) < abs(pareto_median_agg_m - nvca_official_median_m)
            and all(
                abs(r["lognormal_pred_share_agg_mean_pct"] - r["observed_share_pct"])
                < abs(r["pareto_pred_share_agg_mean_pct"] - r["observed_share_pct"])
                for r in bracket_moment_rows
            )
        ),
    }
    hist_2015_2024 = evaluate_historical_nvca_distributions_2015_2024(
        alpha_2025_shape=alpha_2025_lorenz,
        sigma_2025_lognormal=lognormal_sigma,
        use_disclosed_fund_denominator=False,
        capital_denominator="annual_total",
    )
    hist_2015_2024_br_cap = evaluate_historical_nvca_distributions_2015_2024(
        alpha_2025_shape=alpha_2025_lorenz,
        sigma_2025_lognormal=lognormal_sigma,
        use_disclosed_fund_denominator=False,
        capital_denominator="bracket_sum",
    )

    # Disclosed-fund denominator sensitivity (N_2025_disclosed = 526 size-reported vehicles out of 585 closed funds)
    bdf_all = load_and_validate_historical_nvca_brackets()
    disclosed_2025_funds = int(bdf_all.loc[bdf_all["year"] == 2025, "disclosed_size_fund_count"].iloc[0])
    p_2025_disc = float(top_k_2025) / float(disclosed_2025_funds)
    alpha_2025_disc = float(pareto_alpha_from_top_share(p_2025_disc, s_2025))
    sigma_ln_disc = float(stats.norm.ppf(s_2025) - stats.norm.ppf(p_2025_disc))
    mean_2025_disc_m = total_2025_cap_m / float(disclosed_2025_funds)
    median_ln_disc_m = float(mean_2025_disc_m * math.exp(-0.5 * (sigma_ln_disc ** 2)))
    mu_log_disc = float(math.log(median_ln_disc_m))
    hist_2015_2024_disc = evaluate_historical_nvca_distributions_2015_2024(
        alpha_2025_shape=alpha_2025_disc,
        sigma_2025_lognormal=sigma_ln_disc,
        use_disclosed_fund_denominator=True,
        capital_denominator="annual_total",
    )
    hist_2015_2024_disc_br_cap = evaluate_historical_nvca_distributions_2015_2024(
        alpha_2025_shape=alpha_2025_disc,
        sigma_2025_lognormal=sigma_ln_disc,
        use_disclosed_fund_denominator=True,
        capital_denominator="bracket_sum",
    )

    # Published NVCA 2026 Yearbook bracket-sum vs. annual-total reconciliation audit across 2015-2025
    br_cols_all = [
        "cap_lt_50m_usd_bn",
        "cap_50m_100m_usd_bn",
        "cap_100m_250m_usd_bn",
        "cap_250m_500m_usd_bn",
        "cap_500m_1bn_usd_bn",
        "cap_ge_1bn_usd_bn",
    ]
    nvca_reconciliation_rows = []
    years_exceeding_rounding = []
    for _, br_r in bdf_all.iterrows():
        yr_i = int(br_r["year"])
        tot_i = float(br_r["total_commitments_usd_bn"])
        bsum_i = float(sum(float(br_r[c]) for c in br_cols_all))
        diff_i = float(round(bsum_i - tot_i, 4))
        exc_i = bool(abs(diff_i) > NVCA_CONVENTIONAL_ROUNDING_BOUND_BN + 1e-9)
        if exc_i:
            years_exceeding_rounding.append(yr_i)
        nvca_reconciliation_rows.append({
            "year": yr_i,
            "published_annual_total_usd_bn": tot_i,
            "sum_of_six_brackets_usd_bn": float(round(bsum_i, 4)),
            "bracket_minus_total_usd_bn": diff_i,
            "exceeds_0p305bn_rounding_bound": exc_i,
        })
    bsum_2025_bn = float(next(x["sum_of_six_brackets_usd_bn"] for x in nvca_reconciliation_rows if x["year"] == 2025))
    nvca_source_reconciliation_audit = {
        "conventional_rounding_bound_usd_bn": NVCA_CONVENTIONAL_ROUNDING_BOUND_BN,
        "n_years_evaluated": len(nvca_reconciliation_rows),
        "n_years_exceeding_rounding_bound": len(years_exceeding_rounding),
        "years_exceeding_rounding_bound": years_exceeding_rounding,
        "annual_reconciliation": nvca_reconciliation_rows,
        "shares_2025_under_bracket_sum_66p20bn": {
            "ge_250m_pct": float(100.0 * 46.6 / bsum_2025_bn),
            "ge_500m_pct": float(100.0 * 35.0 / bsum_2025_bn),
            "ge_1000m_pct": float(100.0 * 23.1 / bsum_2025_bn),
        },
        "four_denominator_historical_2015_2024_matrix": {
            "all_funds_annual_capital": {
                "pareto_cap_mae_pp": hist_2015_2024["pareto_capital_share_mae_pp"],
                "lognormal_cap_mae_pp": hist_2015_2024["lognormal_capital_share_mae_pp"],
                "lognormal_cap_wins": hist_2015_2024["lognormal_better_capital_share_count"],
                "lognormal_med_wins": hist_2015_2024["lognormal_better_median_count"],
                "lognormal_total_wins": hist_2015_2024["lognormal_better_total_count"],
            },
            "all_funds_bracket_capital": {
                "pareto_cap_mae_pp": hist_2015_2024_br_cap["pareto_capital_share_mae_pp"],
                "lognormal_cap_mae_pp": hist_2015_2024_br_cap["lognormal_capital_share_mae_pp"],
                "lognormal_cap_wins": hist_2015_2024_br_cap["lognormal_better_capital_share_count"],
                "lognormal_med_wins": hist_2015_2024_br_cap["lognormal_better_median_count"],
                "lognormal_total_wins": hist_2015_2024_br_cap["lognormal_better_total_count"],
            },
            "disclosed_funds_annual_capital": {
                "pareto_cap_mae_pp": hist_2015_2024_disc["pareto_capital_share_mae_pp"],
                "lognormal_cap_mae_pp": hist_2015_2024_disc["lognormal_capital_share_mae_pp"],
                "lognormal_cap_wins": hist_2015_2024_disc["lognormal_better_capital_share_count"],
                "lognormal_med_wins": hist_2015_2024_disc["lognormal_better_median_count"],
                "lognormal_total_wins": hist_2015_2024_disc["lognormal_better_total_count"],
            },
            "disclosed_funds_bracket_capital": {
                "pareto_cap_mae_pp": hist_2015_2024_disc_br_cap["pareto_capital_share_mae_pp"],
                "lognormal_cap_mae_pp": hist_2015_2024_disc_br_cap["lognormal_capital_share_mae_pp"],
                "lognormal_cap_wins": hist_2015_2024_disc_br_cap["lognormal_better_capital_share_count"],
                "lognormal_med_wins": hist_2015_2024_disc_br_cap["lognormal_better_median_count"],
                "lognormal_total_wins": hist_2015_2024_disc_br_cap["lognormal_better_total_count"],
            },
        },
    }
    disc_thresh_cmp = {}
    disc_rel_diffs_pct = []
    for kv in (1.00, 0.50, 0.25):
        fs_all = lognormal_threshold_F_star(mu_log_agg, lognormal_sigma, rho=rho, kappa=kv, n_ref=n_ref, F_ref=F_ref)
        fs_dsc = lognormal_threshold_F_star(mu_log_disc, sigma_ln_disc, rho=rho, kappa=kv, n_ref=n_ref, F_ref=F_ref)
        rel_pct = (
            float((fs_dsc / fs_all - 1.0) * 100.0)
            if (fs_all is not None and fs_dsc is not None and fs_all > 0.0)
            else None
        )
        if rel_pct is not None:
            disc_rel_diffs_pct.append(abs(rel_pct))
        disc_thresh_cmp[f"kappa_{kv:.2f}"] = {
            "F_star_total_funds_585_m": fs_all,
            "F_star_disclosed_funds_526_m": fs_dsc,
            "rel_diff_pct": rel_pct,
        }
    disclosed_denom_sensitivity = {
        "total_2025_funds": total_2025_funds,
        "disclosed_2025_funds": disclosed_2025_funds,
        "undisclosed_2025_funds": int(total_2025_funds - disclosed_2025_funds),
        "disclosure_coverage_pct": float(100.0 * disclosed_2025_funds / total_2025_funds),
        "top10_fraction_disclosed": p_2025_disc,
        "aggregate_over_disclosed_mean_usd_m": mean_2025_disc_m,
        "alpha_lorenz_disclosed": alpha_2025_disc,
        "sigma_lognormal_disclosed": sigma_ln_disc,
        "mu_log_m_disclosed": mu_log_disc,
        "historical_2015_2024_disclosed_basis": hist_2015_2024_disc,
        "threshold_comparison_by_kappa": disc_thresh_cmp,
        "max_abs_threshold_rel_diff_pct": float(max(disc_rel_diffs_pct)) if disc_rel_diffs_pct else None,
    }

    distribution_comparison = {
        "nvca_2025_official_median_m": nvca_official_median_m,
        "nvca_2025_aggregate_mean_m": nvca_aggregate_mean_m,
        "nvca_2025_disclosed_sample_mean_m": nvca_reported_disclosed_mean_m,
        "nvca_2025_disclosed_size_fund_count": 526,
        "fitted_models_evaluated": ["full_pareto", "lognormal"],
        "unfitted_candidate_families_requiring_microdata": ["truncated_pareto", "double_pareto_lognormal", "generalized_pareto"],
        "full_pareto": {
            "alpha_lorenz": alpha_2025_lorenz,
            "k_min_m": pareto_kmin_agg_m,
            "k_min_published_mean_basis_m": pareto_kmin_pub_m,
            "k_min_exceeds_observed_median": bool(pareto_kmin_agg_m > nvca_official_median_m),
            "implied_median_m": pareto_median_agg_m,
            "implied_median_published_mean_basis_m": pareto_median_pub_m,
            "median_rel_error_pct": (pareto_median_agg_m / nvca_official_median_m - 1.0) * 100.0,
            "median_published_basis_rel_error_pct": (pareto_median_pub_m / nvca_official_median_m - 1.0) * 100.0,
        },
        "lognormal": {
            "sigma": lognormal_sigma,
            "mu_log_m": mu_log_agg,
            "mu_log_published_mean_basis_m": mu_log_pub,
            "implied_median_m": lognormal_median_agg_m,
            "implied_median_published_mean_basis_m": lognormal_median_pub_m,
            "median_rel_error_pct": (lognormal_median_agg_m / nvca_official_median_m - 1.0) * 100.0,
            "median_published_basis_rel_error_pct": (lognormal_median_pub_m / nvca_official_median_m - 1.0) * 100.0,
        },
        "within_vintage_four_moment_validation": within_vintage_4mom,
        "four_moment_out_of_sample_comparison": within_vintage_4mom,
        "historical_2015_2024_validation": hist_2015_2024,
        "historical_2015_2024_bracket_capital_validation": hist_2015_2024_br_cap,
        "disclosed_fund_denominator_sensitivity": disclosed_denom_sensitivity,
        "nvca_source_reconciliation_audit": nvca_source_reconciliation_audit,
        "upper_tail_bucket_slopes_2025": {
            "is_formal_distribution_fit": False,
            "capital_ge_250m_usd_bn": 46.6,
            "capital_ge_500m_usd_bn": 35.0,
            "capital_ge_1000m_usd_bn": 23.1,
            "local_alpha_250_to_500m": alpha_bucket_250_500,
            "local_alpha_500_to_1000m": alpha_bucket_500_1000,
            "interpretation": (
                "Within-vintage validation against four additional 2025 NVCA moments ($26.0m median and "
                "overlapping capital shares >= $250m, >= $500m, >= $1bn) and retrospective validation across "
                "10 earlier NVCA vintages (2015-2024, 35 of 40 moments) favor Lognormal over a global Pareto "
                "(whose 2025 k_min = $31.29m exceeds the observed $26.0m median). Under Lognormal eligibility, "
                "Proposition 3's effective-judgment decline survives across check-size limits kappa."
            ),
        },
    }

    # 2b. Lognormal eligibility: BOTH fixed-reference (n_LN(F_ref)=n_ref) AND fixed-population counterfactuals
    eval_F_points = (100.0, 300.0, 1000.0, 2000.0)
    ceil_share_fstar_pct = float(100.0 / (2.0 - float(rho)))
    lognormal_specs: dict[str, object] = {}
    for kappa_val in (1.00, 0.50, 0.25):
        key_k = f"kappa_{kappa_val:.2f}"
        sf_ref_k = float(stats.norm.sf((math.log(float(F_ref) / float(kappa_val)) - mu_log_agg) / lognormal_sigma))
        implied_pop_k = float(float(n_ref) / sf_ref_k)
        fstar_ln_k = lognormal_threshold_F_star(
            mu_log_agg, lognormal_sigma, rho=rho, kappa=kappa_val, n_ref=n_ref, F_ref=F_ref
        )
        by_F = {}
        for fv in eval_F_points:
            n_ln_raw = float(
                lognormal_kingmakers_n(fv, mu_log_agg, lognormal_sigma, kappa=kappa_val, n_ref=n_ref, F_ref=F_ref)
            )
            alpha_loc = float(lognormal_local_elasticity_alpha(fv, mu_log_agg, lognormal_sigma, kappa=kappa_val))
            f_key = f"${int(fv)}m" if fv < 1000.0 else f"${int(fv // 1000)}bn"
            by_F[f_key] = _compute_lognormal_point_metrics(fv, n_ln_raw, alpha_loc, rho)
        lognormal_specs[key_k] = {
            "normalization": "fixed_reference_eligibility_at_F_ref",
            "kappa": float(kappa_val),
            "implied_investor_population": implied_pop_k,
            "threshold_exists": bool(fstar_ln_k is not None),
            "threshold_status": "interior_crossing" if fstar_ln_k is not None else "no_positive_crossing",
            "ceiling_share_at_F_star_pct": ceil_share_fstar_pct if fstar_ln_k is not None else None,
            "F_star_solo_millions": float(fstar_ln_k) if fstar_ln_k is not None else None,
            "F_star_syndicate_active_millions": (
                float(c_synd * gamma_synd * fstar_ln_k) if fstar_ln_k is not None else None
            ),
            "by_round_size": by_F,
        }

    # Fixed underlying investor population counterfactuals isolating check-size limits kappa from population expansion
    pop_kappa1 = float(lognormal_specs["kappa_1.00"]["implied_investor_population"])  # ~445.0 at n_ref=100
    fixed_pop_benchmarks = {}
    for pop_tag, pop_val in (
        ("pop_calibrated_at_kappa1", pop_kappa1),
        ("pop_nvca_2025_funds_585", float(total_2025_funds)),
    ):
        pop_entry: dict[str, object] = {"fixed_investor_population": float(pop_val), "by_kappa": {}}
        by_k_dict: dict[str, dict] = {}
        for kappa_val in (1.00, 0.50, 0.25):
            key_k = f"kappa_{kappa_val:.2f}"
            fs_pop = lognormal_fixed_pop_threshold_F_star(
                mu_log_agg, lognormal_sigma, n_population=pop_val, rho=rho, kappa=kappa_val
            )
            by_f_pop = {}
            for fv in eval_F_points:
                n_pop_raw = float(
                    lognormal_fixed_pop_kingmakers_n(
                        fv, mu_log_agg, lognormal_sigma, n_population=pop_val, kappa=kappa_val
                    )
                )
                alpha_loc = float(lognormal_local_elasticity_alpha(fv, mu_log_agg, lognormal_sigma, kappa=kappa_val))
                f_key = f"${int(fv)}m" if fv < 1000.0 else f"${int(fv // 1000)}bn"
                by_f_pop[f_key] = _compute_lognormal_point_metrics(fv, n_pop_raw, alpha_loc, rho)
            ref_fstar = lognormal_specs[key_k]["F_star_solo_millions"]
            red_vs_ref_pct = (
                float((1.0 - fs_pop / ref_fstar) * 100.0)
                if (fs_pop is not None and ref_fstar is not None and ref_fstar > 0.0)
                else None
            )
            by_k_dict[key_k] = {
                "kappa": float(kappa_val),
                "fixed_investor_population": float(pop_val),
                "threshold_exists": bool(fs_pop is not None),
                "threshold_status": "interior_crossing" if fs_pop is not None else "no_positive_crossing",
                "ceiling_share_at_F_star_pct": ceil_share_fstar_pct if fs_pop is not None else None,
                "F_star_solo_millions": float(fs_pop) if fs_pop is not None else None,
                "F_star_syndicate_active_millions": (
                    float(c_synd * gamma_synd * fs_pop) if fs_pop is not None else None
                ),
                "reduction_vs_fixed_ref_pct": red_vs_ref_pct,
                "by_round_size": by_f_pop,
            }
        pop_entry["by_kappa"] = by_k_dict
        fixed_pop_benchmarks[pop_tag] = pop_entry
    lognormal_specs["fixed_population_counterfactuals"] = fixed_pop_benchmarks

    # 3. Active-alpha cross-vintage predictive check derived directly from annual fund rows in nvca_observed_moments.csv
    predictive_checks = {}
    batch_sz = 500
    for _, r_ann in annual_funds_df.iterrows():
        label = str(r_ann["period"])
        N_v = int(r_ann["total_funds"])
        k_v = int(r_ann["top_k_count"])
        s_obs = float(r_ann["top_k_capital_share"])
        rng_p = np.random.default_rng(int(seed) + N_v)
        shares_sim = np.empty(int(n_pred_sims), dtype=float)
        done = 0
        while done < int(n_pred_sims):
            cur = min(batch_sz, int(n_pred_sims) - done)
            draws = rng_p.pareto(float(alpha_baseline), size=(cur, N_v)) + 1.0
            top_sum = np.sum(np.partition(draws, N_v - k_v, axis=1)[:, -k_v:], axis=1)
            shares_sim[done:done + cur] = top_sum / np.sum(draws, axis=1)
            done += cur
        q025, q500, q975 = np.quantile(shares_sim, [0.025, 0.50, 0.975])
        predictive_checks[label] = {
            "evaluated_at_alpha": float(alpha_baseline),
            "total_funds": N_v,
            "top_k": k_v,
            "observed_share": s_obs,
            "sim_median_share_at_active_alpha": float(q500),
            "sim_95pct_interval_at_active_alpha": [float(q025), float(q975)],
            "empirical_cdf_at_observed": float(np.mean(shares_sim <= s_obs)),
        }

    # 4. Stochastic Poisson & overdispersed Negative-Binomial allocator availability & syndicated thresholds
    poisson_by_F = {}
    negbin_by_F = {}
    for lbl, F_val in (("$300m", 300.0), ("$1bn", 1000.0), ("$2bn", 2000.0)):
        mean_n_F = float(kingmakers_n(F_val, alpha=alpha_baseline, n_ref=n_ref, F_ref=F_ref))
        poisson_by_F[lbl] = poisson_stochastic_neff(mean_n_F, rho)
        negbin_by_F[lbl] = negative_binomial_stochastic_neff(mean_n_F, rho, dispersion_r=2.0)
    ln_q25_2bn_n = float(lognormal_specs["kappa_0.25"]["by_round_size"]["$2bn"]["n_kingmakers_raw"])
    negbin_by_F["lognormal_kappa025_at_2bn"] = negative_binomial_stochastic_neff(
        max(1e-15, ln_q25_2bn_n), rho, dispersion_r=2.0
    )

    # Dispersion sensitivity grid at F = $2bn across r_disp in {0.5, 1.0, 2.0, 5.0, 20.0} + Poisson limit
    mean_n_2bn_par = float(kingmakers_n(2000.0, alpha=alpha_baseline, n_ref=n_ref, F_ref=F_ref))
    mean_n_2bn_ln_q25 = max(1e-15, ln_q25_2bn_n)
    disp_grid_values = (0.5, 1.0, 2.0, 5.0, 20.0)
    disp_sens_rows = []
    for r_d in disp_grid_values:
        nb_par_d = negative_binomial_stochastic_neff(mean_n_2bn_par, rho, dispersion_r=r_d)
        nb_ln_d = negative_binomial_stochastic_neff(mean_n_2bn_ln_q25, rho, dispersion_r=r_d)
        disp_sens_rows.append({
            "dispersion_label": f"r = {r_d:g}" + (" (baseline)" if abs(r_d - 2.0) < 1e-12 else ""),
            "dispersion_r": float(r_d),
            "is_poisson_limit": False,
            "pareto_mean_n": mean_n_2bn_par,
            "pareto_var_to_mean": float(nb_par_d["variance_to_mean_ratio"]),
            "pareto_prob_zero_pct": float(nb_par_d["prob_zero_allocators_pct"]),
            "pareto_expected_neff": float(nb_par_d["negbin_expected_neff"]),
            "pareto_conditional_neff_ge1": float(nb_par_d["negbin_conditional_neff_ge1"]),
            "pareto_jensen_reduction_pct": float(nb_par_d["jensen_reduction_pct"]),
            "ln_kappa025_mean_n": ln_q25_2bn_n,
            "ln_kappa025_prob_zero_pct": float(nb_ln_d["prob_zero_allocators_pct"]),
            "ln_kappa025_expected_neff": float(nb_ln_d["negbin_expected_neff"]),
            "ln_kappa025_conditional_neff_ge1": float(nb_ln_d["negbin_conditional_neff_ge1"]),
        })
    pois_par_2b = poisson_by_F["$2bn"]
    pois_ln_2b = poisson_stochastic_neff(mean_n_2bn_ln_q25, rho)
    disp_sens_rows.append({
        "dispersion_label": "Poisson limit (r -> inf)",
        "dispersion_r": None,
        "is_poisson_limit": True,
        "pareto_mean_n": mean_n_2bn_par,
        "pareto_var_to_mean": 1.0,
        "pareto_prob_zero_pct": float(pois_par_2b["prob_zero_allocators_pct"]),
        "pareto_expected_neff": float(pois_par_2b["poisson_expected_neff"]),
        "pareto_conditional_neff_ge1": float(pois_par_2b["poisson_conditional_neff_ge1"]),
        "pareto_jensen_reduction_pct": float(pois_par_2b["jensen_reduction_pct"]),
        "ln_kappa025_mean_n": ln_q25_2bn_n,
        "ln_kappa025_prob_zero_pct": float(pois_ln_2b["prob_zero_allocators_pct"]),
        "ln_kappa025_expected_neff": float(pois_ln_2b["poisson_expected_neff"]),
        "ln_kappa025_conditional_neff_ge1": float(pois_ln_2b["poisson_conditional_neff_ge1"]),
    })
    negbin_by_F["dispersion_sensitivity_at_2bn"] = {
        "F_millions": 2000.0,
        "evaluated_at_alpha": float(alpha_baseline),
        "evaluated_at_rho": float(rho),
        "rows": disp_sens_rows,
        "economic_distinction_note": (
            "Pr(N = 0) measures the modeled probability that zero single funds can write a solo $2bn check "
            "at the given mean eligibility and LP liquidity dispersion r_disp; it is not an empirically "
            "observed probability of financing failure when multi-fund syndication or strategic cloud "
            "co-investment remains feasible."
        ),
    }

    fstar_base = float(threshold_F_star(alpha_baseline, rho, n_ref=n_ref, F_ref=F_ref))
    fstar_synd = float(c_synd * gamma_synd * fstar_base)
    fstar_grid_lo = float(threshold_F_star(1.40, 0.05, n_ref=50.0, F_ref=F_ref))
    fstar_grid_hi = float(threshold_F_star(1.10, 0.50, n_ref=200.0, F_ref=F_ref))
    alpha_2025_fs = float(
        finite_sample_median_unbiased_pareto_alpha(
            total_2025_funds, top_k_2025, s_2025, n_mc=1500, seed=int(seed) + 10 * 31
        )
    )
    fstar_2025_lorenz = float(threshold_F_star(alpha_2025_lorenz, rho, n_ref=n_ref, F_ref=F_ref))
    fstar_2025_fs = float(threshold_F_star(alpha_2025_fs, rho, n_ref=n_ref, F_ref=F_ref))
    ssi_seed_m = 1000.0
    ssi_switches = bool((ssi_seed_m >= fstar_2025_lorenz) != (ssi_seed_m >= fstar_2025_fs))
    if ssi_switches:
        ssi_2025_regime = "switches_sides"
    elif fstar_2025_lorenz > ssi_seed_m and fstar_2025_fs > ssi_seed_m:
        ssi_2025_regime = "both_thresholds_above_ssi_1bn"
    else:
        ssi_2025_regime = "both_thresholds_at_or_below_ssi_1bn"

    # 54-combination threshold sensitivity grid across (alpha estimator, rho, n_ref, solo vs syndicated capacity)
    grid_54_cases = []
    for a_tag, a_v in (
        ("active_alpha", float(alpha_baseline)),
        ("nvca_2025_lorenz", float(alpha_2025_lorenz)),
        ("nvca_2025_finite_sample", float(alpha_2025_fs)),
    ):
        for r_v in (0.10, 0.20, 0.40):
            for n_v in (50.0, 100.0, 200.0):
                for cap_mult in (1.0, float(c_synd * gamma_synd)):
                    f_th = float(cap_mult * threshold_F_star(a_v, r_v, n_ref=n_v, F_ref=F_ref))
                    grid_54_cases.append({
                        "alpha_source": a_tag,
                        "alpha": a_v,
                        "rho": r_v,
                        "n_ref": n_v,
                        "capacity_multiplier": cap_mult,
                        "threshold_usd_m": f_th,
                    })

    return {
        "evaluated_at_alpha": float(alpha_baseline),
        "nvca_2025_top10_reconstruction": {
            "top10_sum_usd_m": top10_sum_m,
            "total_2025_commitments_usd_m": total_2025_cap_m,
            "reconstructed_top10_share": top10_sum_m / total_2025_cap_m,
            "published_top10_share": s_2025,
            "n_vehicles": top_k_2025,
            "n_distinct_firms": distinct_firms_in_top10,
            "lightspeed_vehicles_in_top10": 3,
            "lightspeed_combined_usd_m": lightspeed_sum_m,
            "top10_check_capacity_at_1bn": top10_check_capacity_1bn,
            "funds": nvca_2025_top10_funds,
        },
        "distribution_comparison_2025": distribution_comparison,
        "lognormal_eligibility_robustness": lognormal_specs,
        "fixed_alpha_predictive_checks": predictive_checks,
        "poisson_stochastic_availability": poisson_by_F,
        "negative_binomial_overdispersed_availability": negbin_by_F,
        "threshold_identification_and_syndication": {
            "F_star_solo_millions": fstar_base,
            "F_star_2025_lorenz_millions": fstar_2025_lorenz,
            "F_star_2025_fs_millions": fstar_2025_fs,
            "ssi_1bn_2025_estimator_switches_sides": ssi_switches,
            "ssi_1bn_2025_estimator_regime": ssi_2025_regime,
            "c_syndicate_evaluated": float(c_synd),
            "gamma_syndicate_evaluated": float(gamma_synd),
            "F_star_syndicate_active_millions": fstar_synd,
            "F_star_syndicate_c5_gamma07_millions": float(5.0 * 0.70 * fstar_base),
            "syndicate_scale_factor": float(c_synd * gamma_synd),
            "table_BI_full_grid_min_millions": fstar_grid_lo,
            "table_BI_full_grid_max_millions": fstar_grid_hi,
            "table_BI_max_to_min_ratio": fstar_grid_hi / fstar_grid_lo,
            "n_sensitivity_grid_cases": len(grid_54_cases),
            "sensitivity_grid_min_millions": float(min(x["threshold_usd_m"] for x in grid_54_cases)),
            "sensitivity_grid_max_millions": float(max(x["threshold_usd_m"] for x in grid_54_cases)),
            "sensitivity_grid_54_cases": grid_54_cases,
        },
    }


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
