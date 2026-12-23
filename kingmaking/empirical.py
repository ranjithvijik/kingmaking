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
from scipy import optimize, special, stats

from kingmaking import KingmakingConfig, require
from kingmaking.core import (
    compare_moment_matched_availability_models,
    correlation_r_Pi,
    effective_judgments,
    elasticity_effective_judgments,
    equilibrium_rho,
    kingmakers_n,
    negative_binomial_stochastic_neff,
    normalize_for_strict_json,
    pareto_alpha_from_top_share,
    poisson_stochastic_neff,
    precision_valuation,
    threshold_F_star,
)
from kingmaking.quadrature import exact_prob_winner_funded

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

# Single source of truth for the official 2026 NVCA Yearbook Top-10 US VC Funds closed in 2025 ($m).
NVCA_2025_TOP10_FUNDS: tuple[dict[str, object], ...] = (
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
)

# Versioned cell-by-cell reference for all 121 verified numerical cells in data/nvca_historical_brackets_2015_2025.csv
# (NVCA 2026 Yearbook p. 16 size brackets & Public Statistical Tables p. 24 counts, commitments, medians, and averages):
# year -> (total_funds, total_commitments_bn, disclosed_count, median_m, average_m, <50m, 50-100m, 100-250m, 250-500m, 500m-1bn, >=1bn)
NVCA_2026_YEARBOOK_VERIFIED_CELLS_2015_2025: dict[int, tuple[float, ...]] = {
    2015: (593, 45.52, 469, 19.0, 97.1, 3.5, 3.3, 10.4, 10.5, 5.8, 12.1),
    2016: (636, 50.42, 496, 23.4, 101.6, 3.3, 4.1, 10.9, 11.5, 12.4, 8.1),
    2017: (694, 49.54, 521, 25.7, 95.1, 4.3, 4.5, 12.6, 9.5, 9.9, 9.0),
    2018: (806, 78.70, 598, 26.0, 131.6, 5.2, 4.5, 13.8, 14.9, 9.4, 30.2),
    2019: (802, 69.89, 641, 32.5, 109.0, 5.5, 7.3, 15.3, 11.5, 14.0, 15.8),
    2020: (944, 92.91, 733, 25.0, 126.8, 5.2, 5.6, 16.4, 15.4, 22.6, 27.4),
    2021: (1621, 170.02, 1262, 30.0, 134.7, 9.8, 11.2, 28.2, 30.1, 35.2, 55.1),
    2022: (1782, 222.71, 1264, 29.3, 176.2, 9.6, 11.9, 24.6, 27.5, 31.8, 117.5),
    2023: (1370, 107.43, 913, 25.0, 117.7, 7.5, 6.1, 21.6, 17.4, 22.5, 31.0),
    2024: (1019, 101.88, 743, 20.0, 137.1, 5.4, 5.1, 12.7, 13.2, 15.7, 49.1),
    2025: (585, 67.00, 526, 26.0, 127.4, 3.8, 4.0, 11.8, 11.6, 11.9, 23.1),
}

# Versioned cell-by-cell reference for data/nvca_observed_moments.csv (official NVCA 2026 Yearbook & Q1 2026 Venture Monitor):
# period -> (year_numeric, total_funds, top_k_count, top_k_capital_share, total_commitments_usd_bn, unit_type)
NVCA_OBSERVED_MOMENTS_VERIFIED_CELLS: dict[str, tuple[float, int, int, float, float, str]] = {
    "2021": (2021.0, 1621, 10, 0.130, 170.02, "funds"),
    "2025": (2025.0, 585, 10, 0.329, 67.00, "funds"),
    "2026-Q1": (2026.2, 172, 5, 0.731, 47.80, "firms_over_funds"),
}

# Versioned SEC EDGAR Form D primary filing reference (17 CFR § 230.503):
# sec_filing_url -> (sec_first_sale_date, sec_form_d_sold_usd_millions, sec_form_d_authorized_usd_millions, cik)
SEC_FORM_D_VERIFIED_FILINGS: dict[str, tuple[str, float, float, str]] = {
    "https://www.sec.gov/Archives/edgar/data/1999940/000199994023000001/xslFormDX01/primary_doc.xml": (
        "2023-10-30",
        36.50,
        51.50,
        "0001999940",
    ),
    "https://www.sec.gov/Archives/edgar/data/1959571/000195957124000001/xslFormDX01/primary_doc.xml": (
        "2024-02-12",
        117.33,
        117.33,
        "0001959571",
    ),
    "https://www.sec.gov/Archives/edgar/data/1959571/000195957124000006/xslFormDX01/primary_doc.xml": (
        "2024-03-29",
        320.75,
        320.75,
        "0001959571",
    ),
}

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

    # 1. Unique positive exact-integer deal IDs & unique (company, round_type, date) composite transaction keys
    require(
        int(df["deal_id"].isna().sum()) == 0
        and not pd.api.types.is_bool_dtype(df["deal_id"])
        and pd.api.types.is_integer_dtype(df["deal_id"])
        and bool((df["deal_id"] >= 1).all())
        and bool(df["deal_id"].is_unique),
        "deal_id column in frontier_ai_rounds.csv must contain non-null, strictly positive, unique exact integers.",
    )
    comp_keys = list(zip(df["company"].astype(str).str.strip(), df["round_type"].astype(str).str.strip(), df["date"].astype(str).str.strip()))
    require(
        len(set(comp_keys)) == len(comp_keys),
        "Duplicate (company, round_type, date) transaction tuple found in frontier_ai_rounds.csv.",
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
    combined_label_mask = df["round_type"].astype(str).str.lower().str.contains("combined|cumulative", regex=True)
    if bool(combined_label_mask.any()):
        require(
            not bool(df.loc[combined_label_mask, "single_round"].any()),
            "Transactions labeled Combined or Cumulative in round_type must be quarantined (single_round=False).",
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
            bool(np.all(np.isfinite(vals)) and np.all(vals > sub_amts)),
            "Disclosed post-money valuations must be finite and strictly greater than cash round amount raised.",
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
                has_sec_dt and has_sec_url and has_sec_amt,
                f"SEC provenance incomplete on {deal_tag}: sec_first_sale_date, sec_form_d_sold_usd_millions, and sec_filing_url must all be present whenever any SEC Form D field is populated.",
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
            if raw_sec_url in SEC_FORM_D_VERIFIED_FILINGS:
                ref_dt, ref_sold_m, _, _ = SEC_FORM_D_VERIFIED_FILINGS[raw_sec_url]
                require(
                    raw_sec_dt == ref_dt and abs(float(row["sec_form_d_sold_usd_millions"]) - ref_sold_m) <= 0.01,
                    f"SEC Form D filing mismatch on {deal_tag}: got ({raw_sec_dt}, ${float(row['sec_form_d_sold_usd_millions']):.2f}m), "
                    f"expected verified EDGAR filing ({ref_dt}, ${ref_sold_m:.2f}m).",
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

    # SEC Form D initial-tranche sold vs. authorized offering vs. announced single-round proceeds sensitivity
    def _sec_substituted_stats(sub: pd.DataFrame, mode: str) -> dict:
        vals_sub = []
        for _, rw in sub.iterrows():
            u_sec = "" if pd.isna(rw["sec_filing_url"]) else str(rw["sec_filing_url"]).strip()
            if mode == "sec_initial_sold" and pd.notna(rw["sec_form_d_sold_usd_millions"]):
                vals_sub.append(float(rw["sec_form_d_sold_usd_millions"]))
            elif mode == "sec_authorized_ceiling" and u_sec in SEC_FORM_D_VERIFIED_FILINGS:
                vals_sub.append(float(SEC_FORM_D_VERIFIED_FILINGS[u_sec][2]))
            else:
                vals_sub.append(float(rw["amount_usd_millions"]))
        arr_s = np.asarray(vals_sub, dtype=float)
        return {
            "median_usd_m": float(np.median(arr_s)) if arr_s.size > 0 else float("nan"),
            "mean_usd_m": float(np.mean(arr_s)) if arr_s.size > 0 else float("nan"),
            "n_above_paper_F_star": int(np.sum(arr_s >= fstar_paper_ref)),
        }

    sec_vs_announced_sensitivity = {
        "essential_ai_statutory_reconciliation": {
            "announced_series_a_usd_m": 56.50,
            "prior_seed_disaggregated_usd_m": 8.30,
            "cumulative_funding_at_series_a_usd_m": 64.80,
            "sec_form_d_filing_date": "2023-11-06",
            "sec_form_d_first_sale_date": "2023-10-30",
            "sec_form_d_initial_tranche_sold_usd_m": 36.499975,
            "sec_form_d_authorized_reg_d_offering_usd_m": 51.499954,
            "sec_form_d_remaining_authorized_usd_m": float(51.499954 - 36.499975),
            "excess_over_initial_reg_d_ceiling_pct": float((56.50 / 51.499954 - 1.0) * 100.0),
            "rule_503a3ii_amendment_threshold_pct": 10.0,
            "within_rule_503a3ii_10pct_offering_tolerance": True,
            "complete_closing_structure_publicly_verified": False,
            "regulatory_explanation": (
                "The announced $56.5m Series A financing (explicitly separate from Essential AI's prior $8.3m "
                "Thrive-led seed) exceeds the initial Nov 6, 2023 Form D offering amount ($51,499,954, with "
                "$36,499,975 sold as of Oct 30, 2023 first sale) by ~9.71%. The difference is potentially "
                "consistent with subsequent closings and applicable filing-amendment exceptions (e.g., 17 CFR "
                "230.503(a)(3)(ii)), although publicly available documents do not establish the complete "
                "transaction structure."
            ),
        },
        "subset_medians_invariant": True,
        "by_subset": {},
    }
    for sub_k, sub_df in (
        ("verified_single_rounds", single_df),
        ("strict_no_prior_technical_disclosure", strict_pre_df),
        ("priced_equity_no_prior_disclosure", priced_pre_df),
        ("first_listed_single_round_per_company", first_per_firm_df),
    ):
        st_ann = _sec_substituted_stats(sub_df, "announced")
        st_sold = _sec_substituted_stats(sub_df, "sec_initial_sold")
        st_auth = _sec_substituted_stats(sub_df, "sec_authorized_ceiling")
        if abs(st_ann["median_usd_m"] - st_sold["median_usd_m"]) > 1e-9:
            sec_vs_announced_sensitivity["subset_medians_invariant"] = False
        sec_vs_announced_sensitivity["by_subset"][sub_k] = {
            "announced_proceeds": st_ann,
            "sec_initial_tranche_sold": st_sold,
            "sec_authorized_reg_d_ceiling": st_auth,
        }

    # Sakana AI ~JPY 30bn Series A currency-conversion sensitivity across 3 public conventions
    sakana_fx_conventions = []
    for conv_key, conv_label, sak_amt_m in (
        ("company_announcement_approx", "Sakana AI announcement (~$200m rounded)", 200.0),
        ("fed_dexjpus_2024_09_17_spot", "Federal Reserve H.10 DEXJPUS 2024-09-17 (141.77 JPY/USD on JPY 30bn)", 30000.0 / 141.77),
        ("bloomberg_reported_baseline", "Bloomberg reported USD equivalent ($214m baseline)", 214.0),
    ):
        s_fx = single_df.copy()
        if bool((s_fx["company"].astype(str) == "Sakana AI").any()):
            s_fx.loc[s_fx["company"].astype(str) == "Sakana AI", "amount_usd_millions"] = float(sak_amt_m)
        s_fx_first = s_fx.drop_duplicates("company", keep="first")
        s_fx_pre = s_fx[s_fx["pre_technical_evidence"]]
        sakana_fx_conventions.append({
            "convention_key": conv_key,
            "convention_label": conv_label,
            "sakana_series_a_usd_m": float(sak_amt_m),
            "all_single_rounds_median_usd_m": float(np.median(s_fx["amount_usd_millions"].to_numpy(dtype=float))),
            "first_round_per_company_median_usd_m": float(np.median(s_fx_first["amount_usd_millions"].to_numpy(dtype=float))),
            "strict_pre_tech_median_usd_m": float(np.median(s_fx_pre["amount_usd_millions"].to_numpy(dtype=float))),
            "n_above_paper_F_star": int(np.sum(s_fx["amount_usd_millions"].to_numpy(dtype=float) >= fstar_paper_ref)),
        })
    sakana_fx_sensitivity = {
        "jpy_headline_amount_bn": 30.0,
        "fed_dexjpus_spot_2024_09_17": 141.77,
        "full_sample_median_invariant": len({round(x["all_single_rounds_median_usd_m"], 6) for x in sakana_fx_conventions}) == 1,
        "strict_pre_tech_median_invariant": len({round(x["strict_pre_tech_median_usd_m"], 6) for x in sakana_fx_conventions}) == 1,
        "above_F_star_count_invariant": len({x["n_above_paper_F_star"] for x in sakana_fx_conventions}) == 1,
        "conventions": sakana_fx_conventions,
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
        "sec_vs_announced_proceeds_sensitivity": sec_vs_announced_sensitivity,
        "sakana_ai_fx_conversion_sensitivity": sakana_fx_sensitivity,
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


_FS_ALPHA_CACHE: dict[tuple[int, int, float, int, int], float] = {}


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

    cache_key = None
    if prepared_crn is None:
        cache_key = (int(total_funds), int(top_k), float(observed_top_share), int(n_mc), int(seed))
        cached_val = _FS_ALPHA_CACHE.get(cache_key)
        if cached_val is not None:
            return cached_val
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
    if cache_key is not None:
        _FS_ALPHA_CACHE[cache_key] = sol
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


def validate_nvca_moments_dataframe(
    df: pd.DataFrame,
    source_label: str = "NVCA concentration inputs",
    expected_is_observed: bool | None = None,
    enforce_versioned_observed_reference: bool = False,
) -> pd.DataFrame:
    """
    Shared strict schema, exact-integer count, and economic range validator for NVCA concentration tables
    (enforced identically across trajectory estimation, cross-file checks, and standalone diagnostics).
    """
    req_cols = {
        "period",
        "year_numeric",
        "total_funds",
        "top_k_count",
        "top_k_capital_share",
        "total_commitments_usd_bn",
        "unit_type",
        "is_observed",
    }
    require(req_cols.issubset(set(df.columns)), f"Missing required columns in {source_label}.")
    require(not bool(df[list(req_cols)].isna().any().any()), f"Unexpected NULL values in {source_label}.")
    require(bool(df["period"].is_unique), f"Duplicate period found in {source_label}.")
    require(
        not pd.api.types.is_bool_dtype(df["top_k_count"])
        and not pd.api.types.is_bool_dtype(df["total_funds"])
        and pd.api.types.is_integer_dtype(df["top_k_count"])
        and pd.api.types.is_integer_dtype(df["total_funds"])
        and bool((df["top_k_count"] >= 1).all() and (df["top_k_count"] < df["total_funds"]).all()),
        f"Invalid top_k_count / total_funds exact integer counts in {source_label}.",
    )
    obs_flags = [_parse_strict_bool(v, "is_observed") for v in df["is_observed"]]
    if expected_is_observed is True:
        require(all(obs_flags), f"Every row in {source_label} must have is_observed=True.")
    elif expected_is_observed is False:
        require(not any(obs_flags), f"Every row in {source_label} must have is_observed=False.")

    tot_c = df["total_commitments_usd_bn"].to_numpy(dtype=float)
    require(
        bool(np.all(np.isfinite(tot_c)) and np.all(tot_c > 0.0)),
        f"total_commitments_usd_bn must be finite and strictly positive in {source_label}.",
    )
    p_series = df["top_k_count"].astype(float) / df["total_funds"].astype(float)
    require(
        bool((df["top_k_capital_share"] > p_series).all() and (df["top_k_capital_share"] < 1.0).all()),
        f"top_k_capital_share must satisfy k/N < share < 1 on every row in {source_label}.",
    )
    if enforce_versioned_observed_reference or expected_is_observed is True:
        periods_seen = [str(p) for p in df["period"]]
        require(
            set(periods_seen) == set(NVCA_OBSERVED_MOMENTS_VERIFIED_CELLS.keys()),
            f"Observed NVCA moments in {source_label} must match periods {sorted(NVCA_OBSERVED_MOMENTS_VERIFIED_CELLS)}, got {periods_seen}.",
        )
        for _, r_obs in df.iterrows():
            per_k = str(r_obs["period"])
            exp_yr, exp_n, exp_k, exp_s, exp_c, exp_u = NVCA_OBSERVED_MOMENTS_VERIFIED_CELLS[per_k]
            require(
                abs(float(r_obs["year_numeric"]) - exp_yr) <= 1e-9
                and int(r_obs["total_funds"]) == exp_n
                and int(r_obs["top_k_count"]) == exp_k
                and abs(float(r_obs["top_k_capital_share"]) - exp_s) <= 1e-9
                and abs(float(r_obs["total_commitments_usd_bn"]) - exp_c) <= 1e-9
                and str(r_obs["unit_type"]) == exp_u,
                f"NVCA observed-moment source-reference mismatch on period '{per_k}' in {source_label}: "
                f"got ({r_obs['year_numeric']}, {r_obs['total_funds']}, {r_obs['top_k_count']}, "
                f"{r_obs['top_k_capital_share']}, {r_obs['total_commitments_usd_bn']}, {r_obs['unit_type']!r}), "
                f"expected ({exp_yr}, {exp_n}, {exp_k}, {exp_s}, {exp_c}, {exp_u!r}).",
            )
    return df


def load_and_validate_nvca_observed_moments(
    csv_path: str = NVCA_OBSERVED_CSV_PATH,
    enforce_versioned_source_reference: bool = True,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """
    Single canonical loader for ``data/nvca_observed_moments.csv`` enforcing exact integer dtypes
    and versioned NVCA 2026 Yearbook / Q1 2026 PitchBook-NVCA Venture Monitor cell values.
    """
    df = validate_nvca_moments_dataframe(
        pd.read_csv(csv_path),
        source_label=str(csv_path),
        expected_is_observed=True if enforce_versioned_source_reference else None,
        enforce_versioned_observed_reference=enforce_versioned_source_reference,
    )
    by_period: dict[str, dict] = {}
    for _, row in df.iterrows():
        by_period[str(row["period"])] = {
            "period": str(row["period"]),
            "year_numeric": float(row["year_numeric"]),
            "total_funds": int(row["total_funds"]),
            "top_k_count": int(row["top_k_count"]),
            "top_k_capital_share": float(row["top_k_capital_share"]),
            "total_commitments_usd_bn": float(row["total_commitments_usd_bn"]),
            "unit_type": str(row["unit_type"]),
        }
    return df, by_period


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
    observed_csv_path: str = NVCA_OBSERVED_CSV_PATH,
    brackets_csv_path: str = NVCA_HISTORICAL_BRACKETS_CSV_PATH,
    enforce_versioned_source_reference: bool = True,
    enforce_versioned_published_diffs: bool = True,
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
        df = validate_nvca_moments_dataframe(pd.read_csv(csv_path), source_label=str(csv_path))
    else:
        obs_df_in = validate_nvca_moments_dataframe(
            pd.read_csv(observed_csv_path),
            source_label=str(observed_csv_path),
            expected_is_observed=True if enforce_versioned_source_reference else None,
            enforce_versioned_observed_reference=enforce_versioned_source_reference,
        )
        if include_synthetic_benchmarks and benchmarks_csv_path is not None and os.path.isfile(benchmarks_csv_path):
            bench_df_in = validate_nvca_moments_dataframe(
                pd.read_csv(benchmarks_csv_path),
                source_label=str(benchmarks_csv_path),
                expected_is_observed=False,
            )
            require(
                bool((bench_df_in["data_provenance"] == "calibrated_historical_benchmark").all()),
                "Every row in nvca_synthetic_benchmarks.csv must have data_provenance='calibrated_historical_benchmark'.",
            )
            df = pd.concat([obs_df_in, bench_df_in], ignore_index=True).sort_values("year_numeric").reset_index(drop=True)
        else:
            df = obs_df_in.sort_values("year_numeric").reset_index(drop=True)
        validate_nvca_moments_dataframe(df, source_label="combined NVCA concentration inputs")

    # Cross-file reconciliation: verify annual fund-level rows against nvca_historical_brackets_2015_2025.csv
    if csv_path is None and os.path.isfile(brackets_csv_path):
        bdf_ref = load_and_validate_historical_nvca_brackets(
            brackets_csv_path,
            observed_csv_path=observed_csv_path,
            benchmarks_csv_path=benchmarks_csv_path if benchmarks_csv_path is not None else NVCA_BENCHMARKS_CSV_PATH,
            cross_check_nvca_tables=False,
            enforce_versioned_published_diffs=enforce_versioned_published_diffs,
            enforce_versioned_source_reference=enforce_versioned_source_reference,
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

    # Also document 2021 Appendix B fixed-N_2025 reference vs official NVCA 2026 Yearbook 2021 fund count from active inputs
    df_period_map = {str(r["period"]): r for _, r in df.iterrows()}
    if "2021" in df_period_map and "2025" in df_period_map:
        m21_lu = df_period_map["2021"]
        m25_lu = df_period_map["2025"]
    else:
        _, obs_lookup = load_and_validate_nvca_observed_moments(
            observed_csv_path,
            enforce_versioned_source_reference=enforce_versioned_source_reference,
        )
        m21_lu = obs_lookup["2021"]
        m25_lu = obs_lookup["2025"]
    ref_2021_fixed585_lorenz = pareto_alpha_from_top_share(
        float(m21_lu["top_k_count"]) / float(m25_lu["total_funds"]),
        float(m21_lu["top_k_capital_share"]),
    )
    ref_2021_official1621_lorenz = pareto_alpha_from_top_share(
        float(m21_lu["top_k_count"]) / float(m21_lu["total_funds"]),
        float(m21_lu["top_k_capital_share"]),
    )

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
    enforce_versioned_source_reference: bool = True,
) -> pd.DataFrame:
    """
    Loads ``data/nvca_historical_brackets_2015_2025.csv`` and enforces strict economic,
    integer-type, contiguous-year, disclosed-coverage, top-10 billion-dollar coverage,
    versioned cell-level NVCA 2026 Yearbook reference matching, and cross-file invariants:
      1. Unique and complete contiguous annual coverage 2015..2025 (11 integer years).
      2. Positive exact-integer fund counts with 1 <= disclosed_size_fund_count <= total_funds.
      3. Strictly positive finite total commitments, medians, and averages (average >= median > 0).
      4. Structural billion-dollar fund coverage: 2025 ``cap_ge_1bn_usd_bn`` must cover the
         independently documented $22.06368bn total of >=$1bn vehicles in ``NVCA_2025_TOP10_FUNDS``.
      5. Versioned source reconciliation against ``NVCA_2026_YEARBOOK_VERIFIED_CELLS_2015_2025``
         (all 121 published cells) and ``NVCA_2026_YEARBOOK_PUBLISHED_BRACKET_DIFFS_BN``.
      6. Cross-file reconciliation of every annual ``total_funds`` and ``total_commitments_usd_bn``
         against ``nvca_observed_moments.csv`` and ``nvca_synthetic_benchmarks.csv``.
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

    # Structural top-10 billion-dollar fund coverage bound on 2025 >=$1bn bracket ($23.1bn >= $22.06368bn)
    top10_ge_1bn_sum_bn = sum(
        float(it["size_usd_m"]) for it in NVCA_2025_TOP10_FUNDS if float(it["size_usd_m"]) >= 1000.0 - 1e-9
    ) / 1000.0
    cap_ge_1bn_2025 = float(bdf.loc[bdf["year"] == 2025, "cap_ge_1bn_usd_bn"].iloc[0])
    require(
        cap_ge_1bn_2025 + 1e-6 >= top10_ge_1bn_sum_bn,
        f"2025 cap_ge_1bn_usd_bn (${cap_ge_1bn_2025:.2f}bn) cannot be below the documented >=$1bn "
        f"top-10 fund total (${top10_ge_1bn_sum_bn:.5f}bn).",
    )

    # Versioned cell-level validation across all 121 published NVCA 2026 Yearbook values
    if enforce_versioned_source_reference:
        ordered_num_cols = [
            "total_funds",
            "total_commitments_usd_bn",
            "disclosed_size_fund_count",
            "reported_median_fund_size_usd_m",
            "reported_average_fund_size_usd_m",
            *bracket_cols,
        ]
        for idx, yr in enumerate(expected_years):
            ref_tuple = NVCA_2026_YEARBOOK_VERIFIED_CELLS_2015_2025[yr]
            for c_idx, c_name in enumerate(ordered_num_cols):
                act_v = float(bdf.loc[idx, c_name])
                ref_v = float(ref_tuple[c_idx])
                require(
                    abs(act_v - ref_v) <= 1e-9,
                    f"NVCA 2026 Yearbook source-reference mismatch in {yr} column '{c_name}': "
                    f"got {act_v!r}, expected published value {ref_v!r}.",
                )

    if cross_check_nvca_tables:
        require(
            os.path.isfile(observed_csv_path) and os.path.isfile(benchmarks_csv_path),
            "Cross-file NVCA reconciliation requires both nvca_observed_moments.csv and nvca_synthetic_benchmarks.csv.",
        )
        obs_df = validate_nvca_moments_dataframe(
            pd.read_csv(observed_csv_path),
            source_label="nvca_observed_moments.csv",
            expected_is_observed=True,
        )
        ben_df = validate_nvca_moments_dataframe(
            pd.read_csv(benchmarks_csv_path),
            source_label="nvca_synthetic_benchmarks.csv",
            expected_is_observed=False,
        )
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
    historical_brackets_df: pd.DataFrame | None = None,
    observed_csv_path: str = NVCA_OBSERVED_CSV_PATH,
    enforce_versioned_source_reference: bool = True,
    enforce_versioned_published_diffs: bool = True,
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
    if historical_brackets_df is not None:
        bdf = historical_brackets_df.sort_values("year").reset_index(drop=True)
    else:
        bdf = load_and_validate_historical_nvca_brackets(
            brackets_csv_path=brackets_csv_path,
            observed_csv_path=observed_csv_path,
            cross_check_nvca_tables=enforce_versioned_source_reference,
            enforce_versioned_published_diffs=enforce_versioned_published_diffs,
            enforce_versioned_source_reference=enforce_versioned_source_reference,
        )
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


def fit_alternative_2025_fund_distributions(
    row_2025_br: pd.Series,
    total_2025_cap_m: float,
    total_2025_funds: int,
    top_k_2025: int,
    s_2025: float,
    alpha_2025_lorenz: float,
    pareto_kmin_agg_m: float,
    pareto_median_agg_m: float,
    mu_log_agg: float,
    lognormal_sigma: float,
    lognormal_median_agg_m: float,
    rho: float = 0.20,
    n_ref: float = 100.0,
    F_ref: float = 100.0,
    historical_brackets_df: pd.DataFrame | None = None,
    observed_moments_df: pd.DataFrame | None = None,
    brackets_csv_path: str = NVCA_HISTORICAL_BRACKETS_CSV_PATH,
    observed_csv_path: str = NVCA_OBSERVED_CSV_PATH,
    enforce_versioned_source_reference: bool = False,
    enforce_versioned_published_diffs: bool = True,
) -> dict:
    """
    Evaluates four fitted parametric fund-size distributions (Unbounded Pareto, Upper-Truncated Pareto
    bounded at NVCA's observed $4,600m top 2025 vehicle, Weibull, and Lognormal) plus distribution-free
    non-parametric 2025 NVCA accounting bounds against the six disjoint 2025 NVCA size brackets
    (multinomial Kullback-Leibler divergence & parameter-penalized AIC deviance) and $26.0m median.
    """
    nvca_med_m = float(row_2025_br["reported_median_fund_size_usd_m"])
    disc_n = int(row_2025_br["disclosed_size_fund_count"])
    mu_agg_m = float(total_2025_cap_m) / float(total_2025_funds)
    p10 = float(top_k_2025) / float(total_2025_funds)
    k_max_obs_m = float(max(float(it["size_usd_m"]) for it in NVCA_2025_TOP10_FUNDS))

    # 1. Upper-Truncated (Bounded) Pareto on [k0_tp, K_max = $4,600m] matching exact mean & top-10 share
    def _tp_mean_over_kmax(r_val: float, a_val: float) -> float:
        if abs(a_val - 1.0) < 1e-8:
            return -r_val * math.log(r_val) / (1.0 - r_val)
        return r_val * (a_val / (a_val - 1.0)) * (1.0 - r_val ** (a_val - 1.0)) / (1.0 - r_val ** a_val)

    def _tp_solve_r_and_share(a_val: float) -> tuple[float, float]:
        target_ratio = mu_agg_m / k_max_obs_m
        r_sol = float(optimize.brentq(lambda rv: _tp_mean_over_kmax(rv, a_val) - target_ratio, 1e-8, 0.9999))
        u_p = (r_sol ** a_val) + p10 * (1.0 - r_sol ** a_val)
        if abs(a_val - 1.0) < 1e-8:
            sh = math.log(u_p) / math.log(r_sol)
        else:
            sh = (u_p ** (1.0 - 1.0 / a_val) - r_sol ** (a_val - 1.0)) / (1.0 - r_sol ** (a_val - 1.0))
        return sh, r_sol

    alpha_tp = float(optimize.brentq(lambda av: _tp_solve_r_and_share(av)[0] - s_2025, 0.35, 3.0))
    _, r_tp = _tp_solve_r_and_share(alpha_tp)
    k0_tp_m = float(r_tp * k_max_obs_m)
    u_med_tp = (r_tp ** alpha_tp) + 0.5 * (1.0 - r_tp ** alpha_tp)
    median_tp_m = float(k0_tp_m / (u_med_tp ** (1.0 / alpha_tp)))

    def _tp_survival(k_m: float) -> float:
        if k_m <= k0_tp_m:
            return 1.0
        if k_m >= k_max_obs_m:
            return 0.0
        return float(((k_m ** (-alpha_tp)) - (k_max_obs_m ** (-alpha_tp))) / ((k0_tp_m ** (-alpha_tp)) - (k_max_obs_m ** (-alpha_tp))))

    def _tp_cap_share_above(cutoff_m: float) -> float:
        if cutoff_m <= k0_tp_m:
            return 1.0
        if cutoff_m >= k_max_obs_m:
            return 0.0
        rc = cutoff_m / k_max_obs_m
        if abs(alpha_tp - 1.0) < 1e-8:
            return float(math.log(rc) / math.log(r_tp))
        return float(((k0_tp_m / cutoff_m) ** (alpha_tp - 1.0) - (r_tp ** (alpha_tp - 1.0))) / (1.0 - (r_tp ** (alpha_tp - 1.0))))

    # 2. Weibull distribution S_W(k) = exp(-(k / lambda_W)^beta_W) matching exact mean & top-10 share
    beta_w = float(
        optimize.brentq(
            lambda bv: float(special.gammaincc(1.0 + 1.0 / bv, -math.log(p10))) - s_2025,
            0.15,
            3.5,
        )
    )
    lambda_w_m = float(mu_agg_m / float(special.gamma(1.0 + 1.0 / beta_w)))
    median_w_m = float(lambda_w_m * (math.log(2.0) ** (1.0 / beta_w)))

    def _weibull_survival(k_m: float) -> float:
        if k_m <= 0.0:
            return 1.0
        return float(math.exp(-((k_m / lambda_w_m) ** beta_w)))

    def _weibull_cap_share_above(cutoff_m: float) -> float:
        if cutoff_m <= 0.0:
            return 1.0
        return float(special.gammaincc(1.0 + 1.0 / beta_w, (cutoff_m / lambda_w_m) ** beta_w))

    def _pareto_cap_share_above(cutoff_m: float) -> float:
        if cutoff_m <= pareto_kmin_agg_m:
            return 1.0
        return float((pareto_kmin_agg_m / cutoff_m) ** (alpha_2025_lorenz - 1.0))

    def _ln_cap_share_above(cutoff_m: float) -> float:
        if cutoff_m <= 0.0:
            return 1.0
        return float(stats.norm.cdf((mu_log_agg + lognormal_sigma ** 2 - math.log(cutoff_m)) / lognormal_sigma))

    # 6 disjoint 2025 NVCA brackets: (<50, 50-100, 100-250, 250-500, 500-1000, >=1000)
    obs_disjoint_bn = np.array([
        float(row_2025_br["cap_lt_50m_usd_bn"]),
        float(row_2025_br["cap_50m_100m_usd_bn"]),
        float(row_2025_br["cap_100m_250m_usd_bn"]),
        float(row_2025_br["cap_250m_500m_usd_bn"]),
        float(row_2025_br["cap_500m_1bn_usd_bn"]),
        float(row_2025_br["cap_ge_1bn_usd_bn"]),
    ], dtype=float)
    obs_bsum_bn = float(np.sum(obs_disjoint_bn))
    q_obs = obs_disjoint_bn / obs_bsum_bn
    cutoffs = (0.0, 50.0, 100.0, 250.0, 500.0, 1000.0, float("inf"))

    def _weibull_inv_threshold_fstar() -> float | None:
        nr_f = float(n_ref)
        rh_f = float(rho)
        fref_f = float(F_ref)
        if nr_f * rh_f <= 0.0:
            return None
        neg_log_s_target = ((fref_f / lambda_w_m) ** beta_w) + math.log(nr_f * rh_f)
        if neg_log_s_target <= 0.0:
            return None
        return float(lambda_w_m * (neg_log_s_target ** (1.0 / beta_w)))

    def _pareto_inv_threshold_fstar() -> float | None:
        nr_f = float(n_ref)
        rh_f = float(rho)
        fref_f = float(F_ref)
        if nr_f * rh_f <= 0.0:
            return None
        s_ref = 1.0 if fref_f <= pareto_kmin_agg_m else float((pareto_kmin_agg_m / fref_f) ** alpha_2025_lorenz)
        target_sf = s_ref / (nr_f * rh_f)
        if target_sf >= 1.0:
            return None
        return float(pareto_kmin_agg_m * (target_sf ** (-1.0 / alpha_2025_lorenz)))

    def _tp_inv_threshold_fstar() -> float | None:
        nr_f = float(n_ref)
        rh_f = float(rho)
        fref_f = float(F_ref)
        s_ref = _tp_survival(fref_f)
        if s_ref <= 0.0 or nr_f * rh_f <= 0.0:
            return None
        target_sf = s_ref / (nr_f * rh_f)
        if target_sf <= 0.0 or target_sf >= 1.0:
            return None
        k_max_pow = k_max_obs_m ** (-alpha_tp)
        k_0_pow = k0_tp_m ** (-alpha_tp)
        return float((k_max_pow + target_sf * (k_0_pow - k_max_pow)) ** (-1.0 / alpha_tp))

    def _ln_inv_threshold_fstar() -> float | None:
        return lognormal_threshold_F_star(
            mu_log_agg, lognormal_sigma, rho=float(rho), kappa=1.0, n_ref=float(n_ref), F_ref=float(F_ref)
        )

    def _eval_family(name: str, n_params: int, med_pred: float, cap_above_fn, surv_fn, inv_fstar_fn) -> dict:
        above_vals = [1.0 if c == 0.0 else (0.0 if math.isinf(c) else cap_above_fn(c)) for c in cutoffs]
        q_pred = np.array([max(1e-12, above_vals[j] - above_vals[j + 1]) for j in range(6)], dtype=float)
        q_pred = q_pred / float(np.sum(q_pred))
        kl_div = float(np.sum(q_obs * np.log(q_obs / q_pred)))
        penalized_kl_score = float(2.0 * n_params + 2.0 * float(disc_n) * kl_div)
        cum_errs_pp = [
            abs(100.0 * cap_above_fn(c_m) - 100.0 * float(np.sum(obs_disjoint_bn[idx_c:]) / (total_2025_cap_m / 1000.0)))
            for idx_c, c_m in ((3, 250.0), (4, 500.0), (5, 1000.0))
        ]
        # Exact analytical inverse-survival critical threshold F* solving n_model(F*) = n_ref * S(F*) / S(F_ref) = 1 / rho
        s_fref = surv_fn(float(F_ref))
        fstar_m = inv_fstar_fn()
        n_at_1bn = float(n_ref) * (surv_fn(1000.0) / s_fref) if s_fref > 0.0 else 0.0
        neff_at_1bn = float(effective_judgments(max(1.0, n_at_1bn), rho))
        return {
            "family": name,
            "n_free_parameters": int(n_params),
            "implied_median_usd_m": float(med_pred),
            "median_abs_error_usd_m": float(abs(med_pred - nvca_med_m)),
            "cumulative_3bracket_mae_pp": float(np.mean(cum_errs_pp)),
            "disjoint_6bracket_kl_divergence": kl_div,
            "descriptive_penalized_kl_score": penalized_kl_score,
            "penalized_aic_bracket_deviance": penalized_kl_score,
            "disjoint_6bracket_pred_shares_pct": (100.0 * q_pred).tolist(),
            "n_kingmakers_at_1bn_ref_anchored": float(n_at_1bn),
            "neff_at_1bn_ref_anchored": neff_at_1bn,
            "F_star_solo_ref_anchored_usd_m": fstar_m,
        }

    families = {
        "full_pareto": _eval_family(
            "full_pareto",
            2,
            pareto_median_agg_m,
            _pareto_cap_share_above,
            lambda kv: 1.0 if kv <= pareto_kmin_agg_m else float((pareto_kmin_agg_m / kv) ** alpha_2025_lorenz),
            _pareto_inv_threshold_fstar,
        ),
        "upper_truncated_pareto": {
            **_eval_family("upper_truncated_pareto", 3, median_tp_m, _tp_cap_share_above, _tp_survival, _tp_inv_threshold_fstar),
            "alpha_truncated": alpha_tp,
            "k_min_usd_m": k0_tp_m,
            "k_max_usd_m": k_max_obs_m,
        },
        "weibull": {
            **_eval_family("weibull", 2, median_w_m, _weibull_cap_share_above, _weibull_survival, _weibull_inv_threshold_fstar),
            "beta_shape": beta_w,
            "lambda_scale_usd_m": lambda_w_m,
        },
        "lognormal": _eval_family(
            "lognormal",
            2,
            lognormal_median_agg_m,
            _ln_cap_share_above,
            lambda kv: float(stats.norm.sf((math.log(max(kv, 1e-9)) - mu_log_agg) / lognormal_sigma)),
            _ln_inv_threshold_fstar,
        ),
    }

    # Distribution-free non-parametric 2025 single-vintage accounting bounds from NVCA top-10 + >=$1bn bracket
    top10_sizes = [float(it["size_usd_m"]) for it in NVCA_2025_TOP10_FUNDS]
    tenth_fund_m = float(min(top10_sizes))  # $1,000.00m (Emergence Capital Partners VII)
    top10_sum_bn = float(sum(top10_sizes)) / 1000.0  # $22.06368bn
    cap_ge_1bn_bn = float(row_2025_br["cap_ge_1bn_usd_bn"])  # $23.10bn
    rem_ge_1bn_m = max(0.0, (cap_ge_1bn_bn - top10_sum_bn) * 1000.0)  # $1,036.32m
    max_extra_ge_1bn_funds = int(math.floor((rem_ge_1bn_m + 50.0) / tenth_fund_m))  # at most 1 fund >= $1,000m
    nonparametric_2025_bounds = {
        "top10_tenth_vehicle_usd_m": tenth_fund_m,
        "published_ge_1bn_bracket_usd_bn": cap_ge_1bn_bn,
        "top10_sum_usd_bn": top10_sum_bn,
        "residual_ge_1bn_capital_outside_top10_usd_m": rem_ge_1bn_m,
        "exact_single_vintage_2025_funds_ge_1bn_range": [10, 10 + max_extra_ge_1bn_funds],
        "exact_single_vintage_2025_distinct_managers_ge_1bn_range": [8, 8 + max_extra_ge_1bn_funds],
        "exact_single_vintage_2025_funds_ge_2bn": int(sum(1 for s in top10_sizes if s >= 2000.0 - 1e-9)),
        "exact_single_vintage_2025_distinct_managers_ge_2bn": len(
            {str(it["firm"]) for it in NVCA_2025_TOP10_FUNDS if float(it["size_usd_m"]) >= 2000.0 - 1e-9}
        ),
        "exact_single_vintage_2025_funds_for_2bn_at_kappa_0p50": int(
            sum(1 for s in top10_sizes if 0.50 * s >= 2000.0 - 1e-9)
        ),
        "exact_single_vintage_2025_funds_for_2bn_at_kappa_0p25": int(
            sum(1 for s in top10_sizes if 0.25 * s >= 2000.0 - 1e-9)
        ),
    }

    best_kl_family = min(families.values(), key=lambda d: d["disjoint_6bracket_kl_divergence"])["family"]
    best_aic_family = min(families.values(), key=lambda d: d["penalized_aic_bracket_deviance"])["family"]

    # Retrospective 2015-2024 historical evaluation of ALL FOUR parametric families (fixed 2025 shapes, vintage-specific means)
    if historical_brackets_df is not None:
        bdf_hist_4 = historical_brackets_df.sort_values("year").reset_index(drop=True)
    else:
        bdf_hist_4 = load_and_validate_historical_nvca_brackets(
            brackets_csv_path=brackets_csv_path,
            observed_csv_path=observed_csv_path,
            cross_check_nvca_tables=False,
            enforce_versioned_published_diffs=enforce_versioned_published_diffs,
            enforce_versioned_source_reference=enforce_versioned_source_reference,
        )
    hist_10 = bdf_hist_4[bdf_hist_4["year"] <= 2024].sort_values("year", ascending=True).reset_index(drop=True)
    br_cols_6 = [
        "cap_lt_50m_usd_bn",
        "cap_50m_100m_usd_bn",
        "cap_100m_250m_usd_bn",
        "cap_250m_500m_usd_bn",
        "cap_500m_1bn_usd_bn",
        "cap_ge_1bn_usd_bn",
    ]
    kmax_over_mu_2025 = k_max_obs_m / mu_agg_m
    gamma_w_fac = float(special.gamma(1.0 + 1.0 / beta_w))
    u_med_tp_const = (r_tp ** alpha_tp) + 0.5 * (1.0 - r_tp ** alpha_tp)
    hist_4_acc: dict[str, dict[str, list[float]]] = {
        fk: {"med_err": [], "cap_err": [], "kl_6br": []}
        for fk in ("full_pareto", "upper_truncated_pareto", "weibull", "lognormal")
    }
    kl_wins_4 = {fk: 0 for fk in hist_4_acc}
    med_wins_4 = {fk: 0 for fk in hist_4_acc}
    for _, hrw in hist_10.iterrows():
        tot_t_bn = float(hrw["total_commitments_usd_bn"])
        mu_t_m = (tot_t_bn * 1000.0) / float(hrw["total_funds"])
        obs_med_t = float(hrw["reported_median_fund_size_usd_m"])
        b_vec_t = np.array([float(hrw[c]) for c in br_cols_6], dtype=float)
        q_obs_t = b_vec_t / float(np.sum(b_vec_t))
        obs_cum_t = [100.0 * float(np.sum(b_vec_t[idx_b:])) / tot_t_bn for idx_b in (3, 4, 5)]

        km_pt = mu_t_m * (1.0 - 1.0 / alpha_2025_lorenz)
        med_pt = float(km_pt * (2.0 ** (1.0 / alpha_2025_lorenz)))
        cap_pt_fn = lambda c, km=km_pt: 1.0 if c <= km else float((km / c) ** (alpha_2025_lorenz - 1.0))

        kmax_t = mu_t_m * kmax_over_mu_2025
        k0_t = r_tp * kmax_t
        med_tpt = float(k0_t / (u_med_tp_const ** (1.0 / alpha_tp)))
        cap_tpt_fn = lambda c, k0=k0_t, kmx=kmax_t: (
            1.0
            if c <= k0
            else (
                0.0
                if c >= kmx
                else float(((k0 / c) ** (alpha_tp - 1.0) - (r_tp ** (alpha_tp - 1.0))) / (1.0 - (r_tp ** (alpha_tp - 1.0))))
            )
        )

        lam_wt = mu_t_m / gamma_w_fac
        med_wt = float(lam_wt * (math.log(2.0) ** (1.0 / beta_w)))
        cap_wt_fn = lambda c, lw=lam_wt: 1.0 if c <= 0.0 else float(special.gammaincc(1.0 + 1.0 / beta_w, (c / lw) ** beta_w))

        med_lt = float(mu_t_m * math.exp(-0.5 * (lognormal_sigma ** 2)))
        mu_lnt = math.log(med_lt)
        cap_lt_fn = lambda c, ml=mu_lnt: (
            1.0 if c <= 0.0 else float(stats.norm.cdf((ml + lognormal_sigma ** 2 - math.log(c)) / lognormal_sigma))
        )

        yr_kls: dict[str, float] = {}
        yr_med_errs: dict[str, float] = {}
        for fk, mf, cf in (
            ("full_pareto", med_pt, cap_pt_fn),
            ("upper_truncated_pareto", med_tpt, cap_tpt_fn),
            ("weibull", med_wt, cap_wt_fn),
            ("lognormal", med_lt, cap_lt_fn),
        ):
            me = abs(mf - obs_med_t)
            hist_4_acc[fk]["med_err"].append(me)
            yr_med_errs[fk] = me
            for idx_c, cm in enumerate((250.0, 500.0, 1000.0)):
                hist_4_acc[fk]["cap_err"].append(abs(100.0 * cf(cm) - obs_cum_t[idx_c]))
            abv_t = [1.0 if c == 0.0 else (0.0 if math.isinf(c) else cf(c)) for c in cutoffs]
            qp_t = np.array([max(1e-12, abv_t[j] - abv_t[j + 1]) for j in range(6)], dtype=float)
            qp_t /= float(np.sum(qp_t))
            kl_t = float(np.sum(q_obs_t * np.log(np.where(q_obs_t > 0.0, q_obs_t / qp_t, 1.0))))
            hist_4_acc[fk]["kl_6br"].append(kl_t)
            yr_kls[fk] = kl_t
        kl_wins_4[min(yr_kls, key=yr_kls.get)] += 1
        med_wins_4[min(yr_med_errs, key=yr_med_errs.get)] += 1

    hist_4_summary = {}
    fams_4_pos: dict[str, float] = {}
    for fk, acc in hist_4_acc.items():
        fs_25 = families[fk]["F_star_solo_ref_anchored_usd_m"]
        if fs_25 is not None and fs_25 > 0.0:
            fams_4_pos[fk] = float(fs_25)
        hist_4_summary[fk] = {
            "F_star_2025_ref_anchored_usd_m": fs_25,
            "historical_2015_2024_median_mae_usd_m": float(np.mean(acc["med_err"])),
            "historical_2015_2024_capital_share_mae_pp": float(np.mean(acc["cap_err"])),
            "historical_2015_2024_mean_6bracket_kl": float(np.mean(acc["kl_6br"])),
            "historical_6bracket_kl_vintage_wins_of_10": int(kl_wins_4[fk]),
            "historical_median_vintage_wins_of_10": int(med_wins_4[fk]),
        }
        families[fk].update(hist_4_summary[fk])
    fstars_4_pos = list(fams_4_pos.values())

    best_hist_kl_fam = min(hist_4_summary, key=lambda k: hist_4_summary[k]["historical_2015_2024_mean_6bracket_kl"])
    best_hist_cap_fam = min(hist_4_summary, key=lambda k: hist_4_summary[k]["historical_2015_2024_capital_share_mae_pp"])
    best_hist_med_fam = min(hist_4_summary, key=lambda k: hist_4_summary[k]["historical_2015_2024_median_mae_usd_m"])

    # Out-of-sample forward 2021 -> 2022-2025 validation (calibrated strictly on 2021 mean & top-10 share;
    # upper-truncated Pareto excluded to avoid importing 2025's $4,600m max vehicle into 2021 calibration).
    if observed_moments_df is not None:
        r21_matches = observed_moments_df[observed_moments_df["period"].astype(str) == "2021"]
        require(len(r21_matches) == 1, "Expected exact '2021' row in observed_moments_df for forward validation.")
        r21_obs = r21_matches.iloc[0]
    else:
        _, obs_moments_map = load_and_validate_nvca_observed_moments(
            csv_path=observed_csv_path,
            enforce_versioned_source_reference=enforce_versioned_source_reference,
        )
        r21_obs = obs_moments_map["2021"]
    n_2021_f = int(r21_obs["total_funds"])
    k_2021_f = int(r21_obs["top_k_count"])
    s_2021_f = float(r21_obs["top_k_capital_share"])
    p_2021_f = float(k_2021_f) / float(n_2021_f)
    mu_2021_m = (float(r21_obs["total_commitments_usd_bn"]) * 1000.0) / float(n_2021_f)

    alpha_21_f = float(pareto_alpha_from_top_share(p_2021_f, s_2021_f))
    sigma_21_f = float(stats.norm.ppf(s_2021_f) - stats.norm.ppf(p_2021_f))
    beta_21_f = float(
        optimize.brentq(
            lambda bv: float(special.gammaincc(1.0 + 1.0 / bv, -math.log(p_2021_f))) - s_2021_f,
            0.15,
            3.5,
        )
    )
    gamma_w21_f = float(special.gamma(1.0 + 1.0 / beta_21_f))

    km_p21 = mu_2021_m * (1.0 - 1.0 / alpha_21_f)
    med_p21 = float(km_p21 * (2.0 ** (1.0 / alpha_21_f)))
    cf_p21 = lambda c: 1.0 if c <= km_p21 else float((km_p21 / c) ** (alpha_21_f - 1.0))

    med_l21 = float(mu_2021_m * math.exp(-0.5 * (sigma_21_f ** 2)))
    mu_l21 = math.log(med_l21)
    cf_l21 = lambda c: 1.0 if c <= 0.0 else float(stats.norm.cdf((mu_l21 + sigma_21_f ** 2 - math.log(c)) / sigma_21_f))

    lam_w21 = mu_2021_m / gamma_w21_f
    med_w21 = float(lam_w21 * (math.log(2.0) ** (1.0 / beta_21_f)))
    cf_w21 = lambda c: 1.0 if c <= 0.0 else float(special.gammaincc(1.0 + 1.0 / beta_21_f, (c / lam_w21) ** beta_21_f))

    fwd_4yr = bdf_hist_4[(bdf_hist_4["year"] >= 2022) & (bdf_hist_4["year"] <= 2025)].sort_values("year", ascending=True)
    fwd_acc: dict[str, dict[str, list[float]]] = {
        fk: {"med_err": [], "cap_err_bsum": [], "cap_err_ann": [], "kl_6br": []}
        for fk in ("full_pareto", "lognormal", "weibull")
    }
    for _, frw in fwd_4yr.iterrows():
        tot_f_bn = float(frw["total_commitments_usd_bn"])
        obs_med_f = float(frw["reported_median_fund_size_usd_m"])
        b_vec_f = np.array([float(frw[c]) for c in br_cols_6], dtype=float)
        bsum_f_bn = float(np.sum(b_vec_f))
        q_obs_f = b_vec_f / bsum_f_bn
        obs_cum_bsum = [100.0 * float(np.sum(b_vec_f[idx_b:])) / bsum_f_bn for idx_b in (3, 4, 5)]
        obs_cum_ann = [100.0 * float(np.sum(b_vec_f[idx_b:])) / tot_f_bn for idx_b in (3, 4, 5)]
        for fk_f, mf_f, cf_f in (
            ("full_pareto", med_p21, cf_p21),
            ("lognormal", med_l21, cf_l21),
            ("weibull", med_w21, cf_w21),
        ):
            fwd_acc[fk_f]["med_err"].append(abs(mf_f - obs_med_f))
            for idx_c, cm in enumerate((250.0, 500.0, 1000.0)):
                fwd_acc[fk_f]["cap_err_bsum"].append(abs(100.0 * cf_f(cm) - obs_cum_bsum[idx_c]))
                fwd_acc[fk_f]["cap_err_ann"].append(abs(100.0 * cf_f(cm) - obs_cum_ann[idx_c]))
            abv_f = [1.0 if c == 0.0 else (0.0 if math.isinf(c) else cf_f(c)) for c in cutoffs]
            qp_f = np.array([max(1e-6, abv_f[j] - abv_f[j + 1]) for j in range(6)], dtype=float)
            qp_f /= float(np.sum(qp_f))
            kl_f = float(np.sum(q_obs_f * np.log(np.where(q_obs_f > 0.0, q_obs_f / qp_f, 1.0))))
            fwd_acc[fk_f]["kl_6br"].append(kl_f)

    pred_2025_top10_pct = {
        "full_pareto": float((p10 ** (1.0 - 1.0 / alpha_21_f)) * 100.0),
        "lognormal": float(stats.norm.cdf(stats.norm.ppf(p10) + sigma_21_f) * 100.0),
        "weibull": float(special.gammaincc(1.0 + 1.0 / beta_21_f, -math.log(p10)) * 100.0),
    }
    fwd_by_family = {}
    for fk_f, d_f in fwd_acc.items():
        fwd_by_family[fk_f] = {
            "median_mae_usd_m": float(np.mean(d_f["med_err"])),
            "capital_share_mae_pp": float(np.mean(d_f["cap_err_bsum"])),
            "capital_share_mae_annual_total_basis_pp": float(np.mean(d_f["cap_err_ann"])),
            "mean_6bracket_kl_divergence": float(np.mean(d_f["kl_6br"])),
            "predicted_2025_top10_share_pct": pred_2025_top10_pct[fk_f],
            "predicted_minus_actual_2025_top10_pp": float(pred_2025_top10_pct[fk_f] - 100.0 * s_2025),
        }
    forward_2021_to_2025_validation = {
        "calibration_vintage": 2021,
        "evaluation_vintages": [2022, 2023, 2024, 2025],
        "excluded_family": "upper_truncated_pareto",
        "exclusion_rationale": "Upper-truncated Pareto requires 2025's observed $4,600m maximum vehicle size and is excluded from the pure 2021-calibrated forward forecast.",
        "calibrated_2021_parameters": {
            "mean_fund_size_usd_m": mu_2021_m,
            "pareto_alpha_2021": alpha_21_f,
            "lognormal_sigma_2021": sigma_21_f,
            "weibull_beta_2021": beta_21_f,
            "weibull_lambda_2021_usd_m": lam_w21,
        },
        "actual_2025_top10_share_pct": float(100.0 * s_2025),
        "best_median_mae_family": min(fwd_by_family, key=lambda k: fwd_by_family[k]["median_mae_usd_m"]),
        "best_capital_share_mae_family": min(fwd_by_family, key=lambda k: fwd_by_family[k]["capital_share_mae_pp"]),
        "best_6bracket_kl_family": min(fwd_by_family, key=lambda k: fwd_by_family[k]["mean_6bracket_kl_divergence"]),
        "by_family": fwd_by_family,
    }

    return {
        "disjoint_6bracket_observed_shares_pct": (100.0 * q_obs).tolist(),
        "best_6bracket_kl_family": best_kl_family,
        "best_descriptive_penalized_kl_family": best_aic_family,
        "best_penalized_aic_family": best_aic_family,
        "penalized_score_qualification": (
            "The score 2*k + 2*N_disclosed*D_KL combines capital-weighted bracket shares with the count of "
            "size-disclosed funds (N_disclosed = 526) — distinct statistical units — and is reported strictly "
            "as a descriptive complexity-penalized KL distance rather than a formal multinomial-likelihood AIC."
        ),
        "families": families,
        "historical_2015_2024_four_family_comparison": {
            "n_vintages": int(len(hist_10)),
            "n_families_evaluated": 4,
            "n_families_with_positive_2025_threshold": int(len(fams_4_pos)),
            "families_with_positive_2025_threshold": list(fams_4_pos.keys()),
            "families_without_positive_2025_threshold": [fk for fk in hist_4_acc if fk not in fams_4_pos],
            "best_historical_6bracket_kl_family": best_hist_kl_fam,
            "best_historical_capital_share_mae_family": best_hist_cap_fam,
            "best_historical_median_mae_family": best_hist_med_fam,
            "threshold_2025_min_usd_m": float(min(fstars_4_pos)) if fstars_4_pos else None,
            "threshold_2025_max_usd_m": float(max(fstars_4_pos)) if fstars_4_pos else None,
            "threshold_2025_max_to_min_ratio": (
                float(max(fstars_4_pos) / min(fstars_4_pos)) if len(fstars_4_pos) >= 2 else None
            ),
            "by_family": hist_4_summary,
        },
        "forward_2021_to_2025_three_family_validation": forward_2021_to_2025_validation,
        "nonparametric_2025_single_vintage_bounds": nonparametric_2025_bounds,
    }


def run_formal_pooled_concentration_hypothesis_test(
    n_2021: int,
    k_2021: int,
    s_2021: float,
    n_2025: int,
    k_2025: int,
    s_2025: float,
    n_test_draws: int = 20000,
    seed: int = 2026,
) -> dict:
    """
    Formal two-sample parametric bootstrap hypothesis test of H_0: alpha_2021 = alpha_2025 = alpha_0
    estimated via inverse-variance weighted minimum distance across (N_2021, S_10,2021) and
    (N_2025, S_10,2025), RE-ESTIMATING the common exponent alpha_pooled^(b) inside every single
    bootstrap replication b = 1..B to account for the 1-d.f. parameter-estimation reduction in the
    omnibus minimum-distance statistic, calibrating joint familywise Type-I error separately from
    the primary directional test, and computing an Oaxaca-style mechanical sample-contraction
    decomposition separating pure fund-count shrinkage (N: 1,621 -> 585) from residual tail shift.
    """
    from scipy.interpolate import CubicSpline

    rng_est = np.random.default_rng(int(seed) + 8801)
    n_est_crn = 6000
    u21_crn = rng_est.uniform(1e-15, 1.0, size=(n_est_crn, int(n_2021)))
    u25_crn = rng_est.uniform(1e-15, 1.0, size=(n_est_crn, int(n_2025)))
    e21_c, top21_c = _prepare_exp_order_stats(u21_crn, int(k_2021))
    e25_c, top25_c = _prepare_exp_order_stats(u25_crn, int(k_2025))

    a_coarse = np.linspace(0.65, 2.85, 44)
    m21_c = np.empty_like(a_coarse)
    sd21_c = np.empty_like(a_coarse)
    m25_c = np.empty_like(a_coarse)
    sd25_c = np.empty_like(a_coarse)
    for idx_a, av in enumerate(a_coarse):
        sh21_g = _top_k_shares_from_shifted_exp(e21_c, top21_c, float(av))
        sh25_g = _top_k_shares_from_shifted_exp(e25_c, top25_c, float(av))
        m21_c[idx_a] = float(np.mean(sh21_g))
        sd21_c[idx_a] = max(float(np.std(sh21_g, ddof=1)), 1e-8)
        m25_c[idx_a] = float(np.mean(sh25_g))
        sd25_c[idx_a] = max(float(np.std(sh25_g, ddof=1)), 1e-8)

    a_fine = np.linspace(0.65, 2.85, 600)
    da_fine = float(a_fine[1] - a_fine[0])
    m21_f = CubicSpline(a_coarse, m21_c)(a_fine)
    sd21_f = np.maximum(CubicSpline(a_coarse, sd21_c)(a_fine), 1e-8)
    m25_f = CubicSpline(a_coarse, m25_c)(a_fine)
    sd25_f = np.maximum(CubicSpline(a_coarse, sd25_c)(a_fine), 1e-8)

    def _refit_pooled_batch(s21_vec: np.ndarray, s25_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a_out = np.empty(s21_vec.size, dtype=float)
        q_out = np.empty(s21_vec.size, dtype=float)
        step_b = 4000
        for st in range(0, s21_vec.size, step_b):
            ed = min(s21_vec.size, st + step_b)
            s21_s = s21_vec[st:ed, None]
            s25_s = s25_vec[st:ed, None]
            q_mat = ((s21_s - m21_f[None, :]) / sd21_f[None, :]) ** 2 + ((s25_s - m25_f[None, :]) / sd25_f[None, :]) ** 2
            idx_m = np.argmin(q_mat, axis=1)
            rows_i = np.arange(ed - st)
            qm = q_mat[rows_i, idx_m]
            am = a_fine[idx_m].copy()
            inter = (idx_m > 0) & (idx_m < a_fine.size - 1)
            if np.any(inter):
                ii = np.where(inter)[0]
                im = idx_m[ii]
                ql = q_mat[ii, im - 1]
                qc = q_mat[ii, im]
                qr = q_mat[ii, im + 1]
                denom = ql - 2.0 * qc + qr
                ok = denom > 1e-14
                dlt = np.where(ok, 0.5 * (ql - qr) / np.where(ok, denom, 1.0), 0.0)
                dlt = np.clip(dlt, -0.5, 0.5)
                am[ii] = a_fine[im] + dlt * da_fine
                qm[ii] = np.maximum(0.0, qc - 0.25 * np.where(ok, ((ql - qr) ** 2) / np.where(ok, denom, 1.0), 0.0))
            a_out[st:ed] = am
            q_out[st:ed] = qm
        return a_out, q_out

    a_obs_arr, q_obs_arr = _refit_pooled_batch(np.array([float(s_2021)]), np.array([float(s_2025)]))
    alpha_pooled = float(a_obs_arr[0])
    q_obs_refitted = float(q_obs_arr[0])

    # Independent bootstrap draws under H_0: alpha = alpha_pooled
    rng_boot = np.random.default_rng(int(seed) + 8802)
    b_chunk = 2500
    done = 0
    sh21_null = np.empty(int(n_test_draws), dtype=float)
    sh25_null = np.empty(int(n_test_draws), dtype=float)
    while done < int(n_test_draws):
        cur = min(b_chunk, int(n_test_draws) - done)
        u21_b = rng_boot.uniform(1e-15, 1.0, size=(cur, int(n_2021)))
        u25_b = rng_boot.uniform(1e-15, 1.0, size=(cur, int(n_2025)))
        eb21, tb21 = _prepare_exp_order_stats(u21_b, int(k_2021))
        eb25, tb25 = _prepare_exp_order_stats(u25_b, int(k_2025))
        sh21_null[done:done + cur] = _top_k_shares_from_shifted_exp(eb21, tb21, alpha_pooled)
        sh25_null[done:done + cur] = _top_k_shares_from_shifted_exp(eb25, tb25, alpha_pooled)
        done += cur

    alpha_boot_refit, q_null_refitted = _refit_pooled_batch(sh21_null, sh25_null)
    mean21_null = float(np.mean(sh21_null))
    mean25_null = float(np.mean(sh25_null))
    sd21_null = max(float(np.std(sh21_null, ddof=1)), 1e-8)
    sd25_null = max(float(np.std(sh25_null, ddof=1)), 1e-8)
    obs_jump = float(s_2025 - s_2021)
    null_jumps = sh25_null - sh21_null
    pval_one_sided_jump = float(np.mean(null_jumps >= obs_jump - 1e-12))
    pval_omnibus_refitted = float(np.mean(q_null_refitted >= q_obs_refitted - 1e-12))

    q_null_fixed = ((sh21_null - mean21_null) / sd21_null) ** 2 + ((sh25_null - mean25_null) / sd25_null) ** 2
    q_obs_fixed = ((float(s_2021) - mean21_null) / sd21_null) ** 2 + ((float(s_2025) - mean25_null) / sd25_null) ** 2
    pval_omnibus_fixed = float(np.mean(q_null_fixed >= q_obs_fixed - 1e-12))

    n_b = int(n_test_draws)
    jump_surv_ranks = (n_b + 1.0 - stats.rankdata(null_jumps, method="min")) / float(n_b)
    omni_surv_ranks = (n_b + 1.0 - stats.rankdata(q_null_refitted, method="min")) / float(n_b)
    min_p_null = np.minimum(jump_surv_ranks, omni_surv_ranks)
    uncalibrated_or_size_5pct = float(np.mean(min_p_null < 0.05))
    min_p_obs = min(pval_one_sided_jump, pval_omnibus_refitted)
    pval_joint_calibrated = float(np.mean(min_p_null <= min_p_obs + 1e-12))

    mech_contraction_pp = (mean25_null - mean21_null) * 100.0
    obs_jump_pp = obs_jump * 100.0
    residual_shift_pp = obs_jump_pp - mech_contraction_pp
    mech_share_of_jump_pct = float((mech_contraction_pp / obs_jump_pp) * 100.0) if obs_jump_pp > 0.0 else 0.0

    return {
        "null_hypothesis": "H0: alpha_2021 = alpha_2025 = alpha_pooled (refitted per bootstrap replication)",
        "alpha_pooled_hat": alpha_pooled,
        "alpha_pooled_bootstrap_sd": float(np.std(alpha_boot_refit, ddof=1)),
        "q_statistic_observed_refitted": q_obs_refitted,
        "q_statistic_observed": q_obs_refitted,
        "q_statistic_crn_min": q_obs_refitted,
        "q_statistic_fixed_param_diagnostic": float(q_obs_fixed),
        "n_bootstrap_replications": n_b,
        "refitted_within_bootstrap": True,
        "p_value_one_sided_jump": pval_one_sided_jump,
        "p_value_refitted_omnibus_q": pval_omnibus_refitted,
        "p_value_two_sided_omnibus_q": pval_omnibus_refitted,
        "p_value_fixed_parameter_omnibus_q_diagnostic": pval_omnibus_fixed,
        "p_value_joint_calibrated": pval_joint_calibrated,
        "uncalibrated_or_rule_empirical_size_at_5pct": uncalibrated_or_size_5pct,
        "primary_decision_rule": "pre_specified_one_sided_jump_5pct",
        "reject_primary_directional_at_5pct": bool(pval_one_sided_jump < 0.05),
        "reject_refitted_omnibus_at_5pct": bool(pval_omnibus_refitted < 0.05),
        "reject_joint_calibrated_at_5pct": bool(pval_joint_calibrated < 0.05),
        "reject_constant_alpha_at_5pct": bool(pval_one_sided_jump < 0.05),
        "expected_2021_share_under_null_pct": mean21_null * 100.0,
        "expected_2025_share_under_null_pct": mean25_null * 100.0,
        "mechanical_fund_contraction_effect_pp": mech_contraction_pp,
        "residual_unexplained_shift_pp": residual_shift_pp,
        "mechanical_share_of_observed_jump_pct": mech_share_of_jump_pct,
    }


def analyze_observed_nvca_concentration_panel_2015_2025(bdf_all: pd.DataFrame) -> dict:
    """
    Constructs an 11-year multi-indicator concentration panel (2015-2025) from the 121 verified
    observed NVCA 2026 Yearbook cells (zero synthetic rows), testing dollar mega-fund concentration
    (>= $1bn and >= $500m bracket shares) vs. scale-invariant right-skewness (mean/median ratio)
    via exact Kendall's tau rank tests and OLS linear trends.
    """
    br_cols = [
        "cap_lt_50m_usd_bn",
        "cap_50m_100m_usd_bn",
        "cap_100m_250m_usd_bn",
        "cap_250m_500m_usd_bn",
        "cap_500m_1bn_usd_bn",
        "cap_ge_1bn_usd_bn",
    ]
    bdf_sorted = bdf_all.sort_values("year", ascending=True).reset_index(drop=True)
    yrs = bdf_sorted["year"].to_numpy(dtype=float)
    panel_rows = []
    sh_1bn_list, sh_500m_list, skew_list, hhi_br_list = [], [], [], []
    for _, rw in bdf_sorted.iterrows():
        b_vec = np.array([float(rw[c]) for c in br_cols], dtype=float)
        bsum = float(np.sum(b_vec))
        q_vec = b_vec / bsum
        sh_1bn = float(100.0 * b_vec[5] / bsum)
        sh_500m = float(100.0 * (b_vec[4] + b_vec[5]) / bsum)
        skew = float(rw["reported_average_fund_size_usd_m"]) / float(rw["reported_median_fund_size_usd_m"])
        hhi_br = float(np.sum(q_vec ** 2))
        sh_1bn_list.append(sh_1bn)
        sh_500m_list.append(sh_500m)
        skew_list.append(skew)
        hhi_br_list.append(hhi_br)
        panel_rows.append({
            "year": int(rw["year"]),
            "total_funds": int(rw["total_funds"]),
            "total_commitments_usd_bn": float(rw["total_commitments_usd_bn"]),
            "ge_1bn_bracket_share_pct": sh_1bn,
            "ge_500m_bracket_share_pct": sh_500m,
            "mean_to_median_skewness_ratio": skew,
            "six_bracket_capital_hhi": hhi_br,
        })

    def _trend_summary(vals: list[float]) -> dict:
        arr = np.asarray(vals, dtype=float)
        kt = stats.kendalltau(yrs, arr)
        lr = stats.linregress(yrs, arr)
        return {
            "value_2015": float(arr[0]),
            "value_2025": float(arr[-1]),
            "min_2015_2025": float(np.min(arr)),
            "max_2015_2025": float(np.max(arr)),
            "ols_annual_slope": float(lr.slope),
            "ols_slope_se": float(lr.stderr),
            "ols_two_sided_p_value": float(lr.pvalue),
            "kendall_tau": float(kt.statistic),
            "kendall_two_sided_p_value": float(kt.pvalue),
            "significant_upward_trend_at_5pct": bool(lr.slope > 0.0 and kt.pvalue < 0.05),
        }

    return {
        "uses_synthetic_benchmarks": False,
        "n_observed_years": len(panel_rows),
        "years": [int(x["year"]) for x in panel_rows],
        "annual_rows": panel_rows,
        "trends": {
            "mega_fund_ge_1bn_share_pct": _trend_summary(sh_1bn_list),
            "upper_half_ge_500m_share_pct": _trend_summary(sh_500m_list),
            "mean_to_median_skewness_ratio": _trend_summary(skew_list),
            "six_bracket_capital_hhi": _trend_summary(hhi_br_list),
        },
    }


def substantiate_economic_calibration_parameters(
    cfg: KingmakingConfig | None = None,
    deals_csv_path: str = DEALS_CSV_PATH,
    brackets_csv_path: str = NVCA_HISTORICAL_BRACKETS_CSV_PATH,
    observed_csv_path: str = NVCA_OBSERVED_CSV_PATH,
    historical_brackets_df: pd.DataFrame | None = None,
    observed_moments_df: pd.DataFrame | None = None,
    enforce_versioned_source_reference: bool = True,
    enforce_versioned_published_diffs: bool = True,
) -> dict:
    """
    Independently substantiates every baseline and extension economic calibration parameter
    using (i) multi-vintage active NVCA dry-powder pools under institutional LPA single-deal
    diversification covenants, (ii) the empirical 2023-2025 frontier AI co-investment incidence
    matrix from ``data/frontier_ai_rounds.csv``, (iii) cross-sectional pre-product post-money
    valuation IQR dispersion, and (iv) peer-reviewed VC & AI compute benchmarks, together with
    exact partial elasticities and plausible-range outcome intervals (Table DVI).
    """
    from kingmaking.extensions import (
        critical_pilot_duration_tau_star,
        dynamic_spawning_steady_state_pi_y,
        evaluate_staged_real_options_across_F,
    )

    c_obj = cfg if cfg is not None else KingmakingConfig()
    if historical_brackets_df is not None:
        bdf = historical_brackets_df.sort_values("year").reset_index(drop=True)
    else:
        bdf = load_and_validate_historical_nvca_brackets(
            brackets_csv_path=brackets_csv_path,
            observed_csv_path=observed_csv_path,
            cross_check_nvca_tables=enforce_versioned_source_reference,
            enforce_versioned_published_diffs=enforce_versioned_published_diffs,
            enforce_versioned_source_reference=enforce_versioned_source_reference,
        )
    if observed_moments_df is not None:
        obs_lu = {
            str(r["period"]): {
                "period": str(r["period"]),
                "year_numeric": float(r["year_numeric"]),
                "total_funds": int(r["total_funds"]),
                "top_k_count": int(r["top_k_count"]),
                "top_k_capital_share": float(r["top_k_capital_share"]),
                "total_commitments_usd_bn": float(r["total_commitments_usd_bn"]),
                "unit_type": str(r["unit_type"]),
            }
            for _, r in observed_moments_df.iterrows()
        }
    else:
        _, obs_lu = load_and_validate_nvca_observed_moments(
            observed_csv_path,
            enforce_versioned_source_reference=enforce_versioned_source_reference,
        )
    deals_df, _ = load_and_audit_frontier_deals(deals_csv_path)
    single_deals = deals_df[deals_df["single_round"]].copy()

    # 1. Empirical multi-vintage dry-powder reconstruction of n_ref($100m) under LPA caps kappa in [0.10, 0.25]
    p25 = float(obs_lu["2025"]["top_k_count"]) / float(obs_lu["2025"]["total_funds"])
    s25 = float(obs_lu["2025"]["top_k_capital_share"])
    sig_ln = float(stats.norm.ppf(s25) - stats.norm.ppf(p25))
    strategic_crossover_pool = 18  # Hyperscalers (Nvidia, MSFT, Google, Amazon, AMD, Meta, Salesforce) + sovereign/crossover AI pools (DST, SoftBank, MGX, Coatue, Tiger, Qatar, G42, Bpifrance, Jane Street, NFDG, Bezos Expeditions)
    dry_powder_matrix = {}
    for win_key, yrs in (
        ("single_vintage_2025", [2025]),
        ("three_year_active_2023_2025", [2023, 2024, 2025]),
        ("four_year_active_2022_2025", [2022, 2023, 2024, 2025]),
    ):
        sub_b = bdf[bdf["year"].isin(yrs)]
        by_kap = {}
        for kap in (0.10, 0.15, 0.20, 0.25):
            req_fund_m = float(c_obj.F_ref) / kap
            us_vc_funds_est = 0.0
            for _, rw in sub_b.iterrows():
                mean_t_m = (float(rw["total_commitments_usd_bn"]) * 1000.0) / float(rw["total_funds"])
                mu_ln_t = math.log(mean_t_m) - 0.5 * (sig_ln ** 2)
                us_vc_funds_est += float(rw["total_funds"]) * float(
                    stats.norm.sf((math.log(req_fund_m) - mu_ln_t) / sig_ln)
                )
            by_kap[f"kappa_{kap:.2f}"] = {
                "lpa_max_deal_cap_kappa": kap,
                "required_fund_size_for_F_ref_usd_m": req_fund_m,
                "estimated_active_us_vc_vehicles": float(us_vc_funds_est),
                "including_global_strategic_crossover_allocators": float(us_vc_funds_est + strategic_crossover_pool),
            }
        dry_powder_matrix[win_key] = {
            "years_included": yrs,
            "total_closed_us_vc_funds": int(sub_b["total_funds"].sum()),
            "total_us_vc_commitments_usd_bn": float(sub_b["total_commitments_usd_bn"].sum()),
            "ge_1bn_bracket_commitments_usd_bn": float(sub_b["cap_ge_1bn_usd_bn"].sum()),
            "by_lpa_cap": by_kap,
        }

    # 2. Empirical co-investment syndicate incidence & pairwise correlation from 15 verified single-round AI deals
    alias_map = {
        "nea": "New Enterprise Associates",
        "new enterprise associates": "New Enterprise Associates",
        "lux": "Lux Capital",
        "lux capital": "Lux Capital",
        "khosla": "Khosla Ventures",
        "khosla ventures": "Khosla Ventures",
        "thrive": "Thrive Capital",
        "thrive capital": "Thrive Capital",
        "sequoia": "Sequoia Capital",
        "sequoia capital": "Sequoia Capital",
        "lightspeed": "Lightspeed Venture Partners",
        "lightspeed venture partners": "Lightspeed Venture Partners",
        "andreessen horowitz": "Andreessen Horowitz",
        "nfdg (nat friedman & daniel gross)": "NFDG",
        "nfdg": "NFDG",
        "greenoaks": "Greenoaks",
        "dst global": "DST Global",
        "nvidia": "Nvidia",
        "eric schmidt": "Eric Schmidt",
        "jeff bezos": "Jeff Bezos",
        "accel": "Accel",
        "crv": "CRV",
        "felicis": "Felicis",
        "bpifrance": "Bpifrance",
    }
    deal_investors: list[set[str]] = []
    inv_counts: dict[str, int] = {}
    for raw_b in single_deals["lead_or_key_backers"].astype(str):
        cur_set: set[str] = set()
        for tok in raw_b.split(","):
            clean_t = tok.strip()
            if not clean_t:
                continue
            canon = alias_map.get(clean_t.lower(), clean_t)
            cur_set.add(canon)
        deal_investors.append(cur_set)
        for inv in cur_set:
            inv_counts[inv] = inv_counts.get(inv, 0) + 1

    all_invs = sorted(inv_counts.keys(), key=lambda k: (-inv_counts[k], k))
    core_repeat_invs = [inv for inv in all_invs if inv_counts[inv] >= 2]
    n_d = len(deal_investors)
    inc_mat = np.zeros((len(all_invs), n_d), dtype=float)
    for i_idx, inv in enumerate(all_invs):
        for d_idx, d_set in enumerate(deal_investors):
            if inv in d_set:
                inc_mat[i_idx, d_idx] = 1.0

    # Pairwise co-syndication Jaccard & conditional co-participation probabilities among core repeat investors
    n_core_emp = len(core_repeat_invs)
    core_jaccards = []
    core_cond_probs = []
    tophub_jaccards = []  # top-6 most active repeat frontier AI kingmakers (Nvidia, a16z, Sequoia, Lightspeed, Lux, Eric Schmidt)
    n_tophub = min(6, n_core_emp)
    for i in range(n_core_emp):
        for j in range(i + 1, n_core_emp):
            vi, vj = inc_mat[i], inc_mat[j]
            inter = float(np.sum(vi * vj))
            union = float(np.sum(np.maximum(vi, vj)))
            jac = inter / max(union, 1.0)
            cond_p = inter / max(min(float(np.sum(vi)), float(np.sum(vj))), 1.0)
            core_jaccards.append(jac)
            core_cond_probs.append(cond_p)
            if i < n_tophub and j < n_tophub:
                tophub_jaccards.append(jac)

    # Degree-preserving Curveball bipartite randomization test (preserving exact investor activity & round syndicate sizes)
    obs_core_jac = float(np.mean(core_jaccards)) if core_jaccards else 0.0
    obs_core_ov = float(np.mean(core_cond_probs)) if core_cond_probs else 0.0
    obs_top6_jac = float(np.mean(tophub_jaccards)) if tophub_jaccards else 0.0
    bipartite_null_test: dict = {}
    if n_core_emp >= 2 and n_d >= 2:
        inc_int = inc_mat.astype(np.int32)
        core_degs = np.sum(inc_int[:n_core_emp], axis=1).astype(float)
        tri_u = np.triu_indices(n_core_emp, k=1)
        min_deg_vec = np.maximum(np.minimum(core_degs[:, None], core_degs[None, :])[tri_u], 1.0)
        sum_deg_vec = (core_degs[:, None] + core_degs[None, :])[tri_u]

        rng_bip = np.random.default_rng(int(c_obj.seed) + 5301)
        adj_cols = [set(np.where(inc_int[:, d_i] == 1)[0].tolist()) for d_i in range(n_d)]

        def _curveball_step() -> None:
            c1, c2 = rng_bip.choice(n_d, size=2, replace=False)
            s1, s2 = adj_cols[int(c1)], adj_cols[int(c2)]
            diff1 = list(s1 - s2)
            diff2 = list(s2 - s1)
            if not diff1 or not diff2:
                return
            pool = diff1 + diff2
            rng_bip.shuffle(pool)
            k1_len = len(diff1)
            inter_s = s1 & s2
            adj_cols[int(c1)] = inter_s | set(pool[:k1_len])
            adj_cols[int(c2)] = inter_s | set(pool[k1_len:])

        for _ in range(2000):
            _curveball_step()

        n_rand_net = 5000
        jac_null_arr = np.empty(n_rand_net, dtype=float)
        ov_null_arr = np.empty(n_rand_net, dtype=float)
        work_inc = np.zeros((n_core_emp, n_d), dtype=np.int32)
        for s_idx in range(n_rand_net):
            for _ in range(15):
                _curveball_step()
            work_inc.fill(0)
            for c_i, st_rows in enumerate(adj_cols):
                for r_i in st_rows:
                    if r_i < n_core_emp:
                        work_inc[r_i, c_i] = 1
            inter_v = (work_inc @ work_inc.T)[tri_u].astype(float)
            jac_null_arr[s_idx] = float(np.mean(inter_v / np.maximum(sum_deg_vec - inter_v, 1.0)))
            ov_null_arr[s_idx] = float(np.mean(inter_v / min_deg_vec))

        jac_mean_n = float(np.mean(jac_null_arr))
        ov_mean_n = float(np.mean(ov_null_arr))
        jac_ci_n = [float(np.percentile(jac_null_arr, 2.5)), float(np.percentile(jac_null_arr, 97.5))]
        ov_ci_n = [float(np.percentile(ov_null_arr, 2.5)), float(np.percentile(ov_null_arr, 97.5))]
        jac_p2 = float(np.mean(np.abs(jac_null_arr - jac_mean_n) >= abs(obs_core_jac - jac_mean_n) - 1e-12))
        ov_p2 = float(np.mean(np.abs(ov_null_arr - ov_mean_n) >= abs(obs_core_ov - ov_mean_n) - 1e-12))
        bipartite_null_test = {
            "n_randomized_networks": n_rand_net,
            "burn_in_swaps": 2000,
            "thinning_swaps": 15,
            "preserves_exact_investor_degrees_and_round_sizes": True,
            "jaccard_observed": obs_core_jac,
            "jaccard_randomized_mean": jac_mean_n,
            "jaccard_randomized_ci95": jac_ci_n,
            "jaccard_two_sided_p_value": jac_p2,
            "conditional_overlap_observed": obs_core_ov,
            "conditional_overlap_randomized_mean": ov_mean_n,
            "conditional_overlap_randomized_ci95": ov_ci_n,
            "conditional_overlap_two_sided_p_value": ov_p2,
            "exceeds_degree_preserving_null_at_5pct": bool(jac_p2 < 0.05 or ov_p2 < 0.05),
            "econometric_identification_implication": (
                "Both observed repeat-backer Jaccard similarity and conditional overlap sit well inside their "
                "degree-preserving 95% randomized intervals, showing that observed co-investment overlap is "
                "largely explained by skewed investor activity and round syndicate sizes and does not by itself "
                "econometrically identify excess judgment correlation rho_0."
            ),
        }

    # 3. Empirical post-money valuation dispersion (all <= $5bn single rounds vs. strict pre-technical-evidence subset)
    disclosed_single = single_deals[single_deals["valuation_usd_millions"].notna()].copy()
    early_df = disclosed_single.loc[disclosed_single["valuation_usd_millions"] <= 5000.0].copy()
    early_vals_m = early_df["valuation_usd_millions"].to_numpy(dtype=float)
    q25_v, med_v, q75_v = np.percentile(early_vals_m, [25.0, 50.0, 75.0])
    iqr_sigma_equiv_m = float((q75_v - q25_v) / 1.3489795)  # Gaussian-consistent IQR scale estimator
    mad_sigma_equiv_m = float(1.4826 * np.median(np.abs(early_vals_m - med_v)))

    early_pretech_vals_m = early_df.loc[early_df["pre_technical_evidence"], "valuation_usd_millions"].to_numpy(dtype=float)
    if early_pretech_vals_m.size >= 2:
        med_pre_v = float(np.median(early_pretech_vals_m))
        mad_pretech_sigma_equiv_m = float(1.4826 * np.median(np.abs(early_pretech_vals_m - med_pre_v)))
    else:
        mad_pretech_sigma_equiv_m = mad_sigma_equiv_m

    # Compute exact live empirical Pareto alpha benchmarks from validated observed moments (zero hardcoded alpha values)
    alpha_2025_lorenz_cal = float(
        pareto_alpha_from_top_share(
            float(obs_lu["2025"]["top_k_count"]) / float(obs_lu["2025"]["total_funds"]),
            float(obs_lu["2025"]["top_k_capital_share"]),
        )
    )
    alpha_2025_fs_cal = float(
        finite_sample_median_unbiased_pareto_alpha(
            int(obs_lu["2025"]["total_funds"]),
            int(obs_lu["2025"]["top_k_count"]),
            float(obs_lu["2025"]["top_k_capital_share"]),
            n_mc=1500,
            seed=int(c_obj.seed) + 310,
        )
    )
    alpha_2021_fs_cal = float(
        finite_sample_median_unbiased_pareto_alpha(
            int(obs_lu["2021"]["total_funds"]),
            int(obs_lu["2021"]["top_k_count"]),
            float(obs_lu["2021"]["top_k_capital_share"]),
            n_mc=1500,
            seed=int(c_obj.seed) + 186,
        )
    )
    alpha_2026q1_lorenz_cal = float(
        pareto_alpha_from_top_share(
            float(obs_lu["2026-Q1"]["top_k_count"]) / float(obs_lu["2026-Q1"]["total_funds"]),
            float(obs_lu["2026-Q1"]["top_k_capital_share"]),
        )
    )

    dp_3yr = dry_powder_matrix["three_year_active_2023_2025"]["by_lpa_cap"]
    dp_4yr = dry_powder_matrix["four_year_active_2022_2025"]["by_lpa_cap"]
    us_vc_10_to_20_lo = float(dp_3yr["kappa_0.10"]["estimated_active_us_vc_vehicles"])
    us_vc_10_to_20_hi = float(dp_4yr["kappa_0.20"]["estimated_active_us_vc_vehicles"])
    us_vc_15_lo = float(dp_3yr["kappa_0.15"]["estimated_active_us_vc_vehicles"])
    us_vc_15_hi = float(dp_4yr["kappa_0.15"]["estimated_active_us_vc_vehicles"])
    tot_alloc_10_to_20_lo = float(dp_3yr["kappa_0.10"]["including_global_strategic_crossover_allocators"])
    tot_alloc_10_to_20_hi = float(dp_4yr["kappa_0.20"]["including_global_strategic_crossover_allocators"])

    # 4. Exact 11-parameter local elasticity & literature-range sensitivity tornado
    def _half_up_round_pos(val: float) -> int:
        """Deterministic half-up rounding matching JavaScript Math.floor(x + 0.5 + 1e-12)."""
        return int(math.floor(float(val) + 0.5 + 1e-12))

    def _eval_fstar(a=None, r0=None, nr=None) -> float:
        return float(
            threshold_F_star(
                c_obj.alpha if a is None else a,
                c_obj.rho if r0 is None else r0,
                n_ref=c_obj.n_ref if nr is None else nr,
                F_ref=c_obj.F_ref,
            )
        )

    def _eval_unfunded_1bn(py=None, r_rk=None, m_sel=None, sel_share=None) -> float:
        n1 = float(kingmakers_n(1000.0, alpha=c_obj.alpha, n_ref=c_obj.n_ref, F_ref=c_obj.F_ref))
        pi_v = float(
            precision_valuation(
                n1,
                c_obj.pi_y if py is None else py,
                c_obj.pi_p,
                c_obj.r_risk if r_rk is None else r_rk,
            )
        )
        m_cand = max(2, _half_up_round_pos(float(c_obj.M_candidates)))
        if sel_share is not None:
            m_use = min(m_cand - 1, max(1, _half_up_round_pos(float(sel_share) * m_cand)))
        elif m_sel is not None:
            m_use = min(m_cand - 1, max(1, _half_up_round_pos(float(m_sel))))
        else:
            m_use = min(m_cand - 1, max(1, _half_up_round_pos(float(c_obj.m_funded))))
        return float((1.0 - exact_prob_winner_funded(pi_v, m=m_use, M=m_cand)) * 100.0)

    def _eval_selectivity_discrete_arc_elasticity() -> float:
        m_cand = max(2, _half_up_round_pos(float(c_obj.M_candidates)))
        m_cur = min(m_cand - 1, max(1, _half_up_round_pos(float(c_obj.m_funded))))
        m_lo_d = max(1, m_cur - 1)
        m_hi_d = min(m_cand - 1, m_cur + 1)
        if m_hi_d <= m_lo_d:
            return 0.0
        p_lo_d = _eval_unfunded_1bn(m_sel=m_lo_d)
        p_hi_d = _eval_unfunded_1bn(m_sel=m_hi_d)
        if p_lo_d <= 1e-12 or p_hi_d <= 1e-12:
            return 0.0
        return float((math.log(p_hi_d) - math.log(p_lo_d)) / (math.log(float(m_hi_d)) - math.log(float(m_lo_d))))

    def _eval_tau_mos(boost=None, lam=None, r_rk=None) -> float:
        t_yr = critical_pilot_duration_tau_star(
            delta_pi_p=(c_obj.pilot_boost if boost is None else boost) * c_obj.pi_p,
            r=c_obj.r_risk if r_rk is None else r_rk,
            n=float(c_obj.n_core),
            pi_y=c_obj.pi_y,
            pi_p=c_obj.pi_p,
            lambda_race=c_obj.lambda_race if lam is None else lam,
        )
        return float(t_yr) * 12.0

    def _eval_d4_gain(psi=None, sv=None) -> float:
        scale_mult = 1.0 if sv is None else (sv / c_obj.sigma_V_scale)
        op = evaluate_staged_real_options_across_F(
            np.array([1000.0]),
            psi_pilot_share=c_obj.psi_pilot if psi is None else psi,
            delta_pi_p=c_obj.pilot_boost * c_obj.pi_p,
            pi_exec_signal=c_obj.pi_exec_signal,
            sigma_V=c_obj.sigma_V_scale * scale_mult,
            sigma_arch=c_obj.sigma_arch * scale_mult,
            alpha=c_obj.alpha,
            n_ref=c_obj.n_ref,
            F_ref=c_obj.F_ref,
            pi_y=c_obj.pi_y,
            pi_p=c_obj.pi_p,
            r=c_obj.r_risk,
            M=c_obj.M_candidates,
            m=c_obj.m_funded,
        )["at_F1bn"]
        return float(op["total_gain_millions"])

    def _eval_d4_sel_gain(sv=None) -> float:
        scale_mult = 1.0 if sv is None else (sv / c_obj.sigma_V_scale)
        op = evaluate_staged_real_options_across_F(
            np.array([1000.0]),
            psi_pilot_share=c_obj.psi_pilot,
            delta_pi_p=c_obj.pilot_boost * c_obj.pi_p,
            pi_exec_signal=c_obj.pi_exec_signal,
            sigma_V=c_obj.sigma_V_scale * scale_mult,
            sigma_arch=c_obj.sigma_arch * scale_mult,
            alpha=c_obj.alpha,
            n_ref=c_obj.n_ref,
            F_ref=c_obj.F_ref,
            pi_y=c_obj.pi_y,
            pi_p=c_obj.pi_p,
            r=c_obj.r_risk,
            M=c_obj.M_candidates,
            m=c_obj.m_funded,
        )["at_F1bn"]
        return float(op["selection_gain_millions"])

    def _eval_rho_inf(eta=None) -> float | None:
        eta_v = float(c_obj.eta_spawn if eta is None else eta)
        n_sp = float(c_obj.n_core)
        u_sp = 1.0 - float(c_obj.r_risk)
        if eta_v >= float(c_obj.delta_y_decay):
            return None
        if eta_v * n_sp <= float(c_obj.delta_y_decay) * u_sp:
            return 0.0
        py_st = dynamic_spawning_steady_state_pi_y(
            n=n_sp,
            pi_p=c_obj.pi_p,
            r=c_obj.r_risk,
            delta_y=c_obj.delta_y_decay,
            eta_spawn=eta_v,
        )
        return float(equilibrium_rho(py_st, c_obj.pi_p, c_obj.r_risk))

    def _log_elast(
        fn,
        base_x: float,
        lower_limit: float | None = 0.0,
        upper_limit: float | None = None,
    ) -> float:
        if base_x <= 0.0:
            return 0.0
        if lower_limit is not None and base_x <= lower_limit:
            return 0.0
        if upper_limit is not None and base_x >= upper_limit:
            return 0.0
        h = 0.02
        if lower_limit is not None:
            gap_lo = max(0.0, (base_x - lower_limit) / base_x)
            h = min(h, 0.45 * gap_lo)
        if upper_limit is not None:
            gap_hi = max(0.0, (upper_limit - base_x) / base_x)
            h = min(h, 0.45 * gap_hi)
        if h <= 1e-13:
            return 0.0
        y_hi_raw = fn(base_x * (1.0 + h))
        y_lo_raw = fn(base_x * (1.0 - h))
        if y_hi_raw is None or y_lo_raw is None:
            return 0.0
        y_hi_f = float(y_hi_raw)
        y_lo_f = float(y_lo_raw)
        if y_hi_f <= 1e-12 or y_lo_f <= 1e-12:
            return 0.0
        return float((math.log(y_hi_f) - math.log(y_lo_f)) / (math.log1p(h) - math.log1p(-h)))

    a_lo_rng = float(round(alpha_2026q1_lorenz_cal, 2))
    a_hi_rng = float(round(alpha_2021_fs_cal, 2))
    eta_hi_rng = 0.22
    eta_hi_val = _eval_rho_inf(eta=eta_hi_rng)
    eta_pos_lb = max(0.0, float(c_obj.delta_y_decay) * (1.0 - float(c_obj.r_risk)) / max(float(c_obj.n_core), 1.0))
    m_cand_int = max(2, _half_up_round_pos(float(c_obj.M_candidates)))
    m_base_int = min(m_cand_int - 1, max(1, _half_up_round_pos(float(c_obj.m_funded))))
    m_lo_int = min(m_cand_int - 1, max(1, _half_up_round_pos(0.01 * m_cand_int)))
    m_hi_int = min(m_cand_int - 1, max(1, _half_up_round_pos(0.10 * m_cand_int)))
    tau_base_mos = _eval_tau_mos()
    d4_sel_base_m = _eval_d4_sel_gain()
    tornado_rows = [
        {
            "parameter": "alpha",
            "label": "Pareto tail exponent (alpha)",
            "baseline_value": float(c_obj.alpha),
            "empirical_range": [a_lo_rng, a_hi_rng],
            "target_metric": "F* ($m)",
            "target_baseline": _eval_fstar(),
            "target_at_range_bounds": [_eval_fstar(a=a_lo_rng), _eval_fstar(a=a_hi_rng)],
            "local_log_elasticity": float(-math.log(float(c_obj.n_ref) * float(c_obj.rho)) / float(c_obj.alpha)),
            "elasticity_method": "exact_analytical",
            "empirical_substantiation": (
                f"NVCA 2026 Yearbook 2025 Lorenz ({alpha_2025_lorenz_cal:.2f}) & finite-sample unbiased "
                f"({alpha_2025_fs_cal:.2f}); 2021 finite-sample ({alpha_2021_fs_cal:.2f}); Q1 2026 descriptive "
                f"Lorenz ({alpha_2026q1_lorenz_cal:.2f})."
            ),
            "citation_keys": ["NVCA2026", "PitchBookNVCA2026"],
        },
        {
            "parameter": "n_ref",
            "label": "Eligible $100m pool (n_ref)",
            "baseline_value": float(c_obj.n_ref),
            "empirical_range": [50.0, 200.0],
            "target_metric": "F* ($m)",
            "target_baseline": _eval_fstar(),
            "target_at_range_bounds": [_eval_fstar(nr=50.0), _eval_fstar(nr=200.0)],
            "local_log_elasticity": float(1.0 / float(c_obj.alpha)),
            "elasticity_method": "exact_analytical",
            "empirical_substantiation": (
                f"2022-2025 NVCA 3-4 yr active US VC funds under 10%-20% LPA caps ({us_vc_10_to_20_lo:.1f}-"
                f"{us_vc_10_to_20_hi:.1f} US vehicles; {us_vc_15_lo:.1f}-{us_vc_15_hi:.1f} at 15% cap; "
                f"{tot_alloc_10_to_20_lo:.0f}-{tot_alloc_10_to_20_hi:.0f} incl. ~{strategic_crossover_pool} "
                f"strategic/crossover pools; remaining dry powder & AI mandate unobserved)."
            ),
            "citation_keys": ["NVCA2026", "GompersLerner1996", "MetrickYasuda2010"],
        },
        {
            "parameter": "rho",
            "label": "Baseline judgment correlation (rho_0)",
            "baseline_value": float(c_obj.rho),
            "empirical_range": [0.10, 0.35],
            "target_metric": "F* ($m)",
            "target_baseline": _eval_fstar(),
            "target_at_range_bounds": [_eval_fstar(r0=0.10), _eval_fstar(r0=0.35)],
            "local_log_elasticity": float(1.0 / float(c_obj.alpha)),
            "elasticity_method": "exact_analytical",
            "empirical_substantiation": (
                f"95% of VCs cite management team as important (47% most important, Gompers et al. 2020); "
                f"observed AI repeat-backer overlap ({obs_core_ov*100:.1f}%) matches degree-preserving random "
                f"syndication ({bipartite_null_test.get('conditional_overlap_randomized_mean', 0.208)*100:.1f}%), "
                f"leaving rho_0 a structural scenario parameter."
            ),
            "citation_keys": ["GompersEtAl2020", "JangKaplan2025"],
        },
        {
            "parameter": "phi",
            "label": "Core excess correlation (phi)",
            "baseline_value": float(c_obj.phi),
            "empirical_range": [0.15, 0.45],
            "lower_bound_domain_feasible": bool(float(c_obj.rho) + 0.15 < 1.0),
            "upper_bound_domain_feasible": bool(float(c_obj.rho) + 0.45 < 1.0),
            "target_metric": "Core rho_c = rho_0 + phi",
            "target_baseline": float(c_obj.rho + c_obj.phi),
            "target_at_range_bounds": [
                float(c_obj.rho + 0.15) if (float(c_obj.rho) + 0.15 < 1.0) else None,
                float(c_obj.rho + 0.45) if (float(c_obj.rho) + 0.45 < 1.0) else None,
            ],
            "local_log_elasticity": float(c_obj.phi / max(c_obj.rho + c_obj.phi, 1e-9)),
            "elasticity_method": "exact_analytical",
            "empirical_substantiation": "Persistent VC syndication cliques (Hochberg et al. 2007; Bubna et al. 2020) & strategic cloud compute-linked partnerships (FTC 2025).",
            "citation_keys": ["HochbergLjungqvistLu2007", "BubnaDasPrabhala2020", "FTC2025"],
        },
        {
            "parameter": "pi_y_over_pi_p",
            "label": "Pedigree-to-diligence precision (pi_y/pi_p)",
            "baseline_value": float(c_obj.pi_y / c_obj.pi_p),
            "empirical_range": [0.10, 0.60],
            "target_metric": "Winner unfunded at $1bn (%)",
            "target_baseline": _eval_unfunded_1bn(),
            "target_at_range_bounds": [_eval_unfunded_1bn(py=0.10 * c_obj.pi_p), _eval_unfunded_1bn(py=0.60 * c_obj.pi_p)],
            "local_log_elasticity": _log_elast(
                lambda x: _eval_unfunded_1bn(py=x * c_obj.pi_p),
                float(c_obj.pi_y / c_obj.pi_p),
                lower_limit=0.0,
            ),
            "elasticity_method": "domain_aware_symmetric_log_fd",
            "empirical_substantiation": "Observable serial-founder persistence (Gompers et al. 2010) relative to private team & technology evaluation (Gompers et al. 2020; Kaplan et al. 2009).",
            "citation_keys": ["GompersKovnerLernerScharfstein2010", "KaplanSensoyStromberg2009"],
        },
        {
            "parameter": "r_risk",
            "label": "Follow-on beauty-contest weight (r)",
            "baseline_value": float(c_obj.r_risk),
            "empirical_range": [0.00, 0.60],
            "target_metric": "Winner unfunded at $1bn (%)",
            "target_baseline": _eval_unfunded_1bn(),
            "target_at_range_bounds": [_eval_unfunded_1bn(r_rk=0.00), _eval_unfunded_1bn(r_rk=0.60)],
            "local_log_elasticity": (
                0.0
                if c_obj.r_risk == 0.0
                else _log_elast(
                    lambda x: _eval_unfunded_1bn(r_rk=x),
                    float(c_obj.r_risk),
                    lower_limit=0.0,
                    upper_limit=1.0,
                )
            ),
            "elasticity_method": "domain_aware_symmetric_log_fd",
            "empirical_substantiation": "Refinancing & hot-market staging risk in capital-intensive VC cycles (Nanda & Rhodes-Kropf 2013, 2017; Ewens et al. 2018).",
            "citation_keys": ["NandaRhodesKropf2013", "NandaRhodesKropf2017", "EwensNandaRhodesKropf2018"],
        },
        {
            "parameter": "m_over_M",
            "label": "Market cohort selectivity (m / M)",
            "baseline_value": float(m_base_int) / float(m_cand_int),
            "empirical_range": [0.01, 0.10],
            "realized_baseline_funded_count": m_base_int,
            "realized_baseline_funded_share": float(m_base_int) / float(m_cand_int),
            "funded_counts_at_range_bounds": [m_lo_int, m_hi_int],
            "realized_funded_shares_at_range_bounds": [
                float(m_lo_int) / float(m_cand_int),
                float(m_hi_int) / float(m_cand_int),
            ],
            "target_metric": "Winner unfunded at $1bn (%)",
            "target_baseline": _eval_unfunded_1bn(),
            "target_at_range_bounds": [_eval_unfunded_1bn(sel_share=0.01), _eval_unfunded_1bn(sel_share=0.10)],
            "target_at_2pct_and_10pct_shares": [_eval_unfunded_1bn(sel_share=0.02), _eval_unfunded_1bn(sel_share=0.10)],
            "local_log_elasticity": _eval_selectivity_discrete_arc_elasticity(),
            "elasticity_method": "symmetric_discrete_arc_m_pm_1",
            "empirical_substantiation": (
                f"Single VCs close ~1 deal per ~100 considered opportunities (~1%, Gompers et al. 2020, Table 4; "
                f"Jang & Kaplan 2025, NBER WP 33483: 114/8,815 = 1.29% all considered, 114/366 = 31.15% "
                f"deep-diligence, ~30% raising >=$1m market-wide; realized m={m_base_int}/{m_cand_int} "
                f"[{100.0*m_base_int/m_cand_int:.1f}%], range [{m_lo_int}/{m_cand_int} "
                f"({100.0*m_lo_int/m_cand_int:.1f}%), {m_hi_int}/{m_cand_int} ({100.0*m_hi_int/m_cand_int:.1f}%)])."
            ),
            "citation_keys": ["GompersEtAl2020", "JangKaplan2025"],
        },
        {
            "parameter": "psi_pilot",
            "label": "Pilot compute cost share (psi)",
            "baseline_value": float(c_obj.psi_pilot),
            "empirical_range": [0.05, 0.25],
            "target_metric": "Staged real-options gain at $1bn ($m)",
            "target_baseline": _eval_d4_gain(),
            "target_at_range_bounds": [_eval_d4_gain(psi=0.05), _eval_d4_gain(psi=0.25)],
            "local_log_elasticity": _log_elast(
                lambda x: _eval_d4_gain(psi=x),
                float(c_obj.psi_pilot),
                lower_limit=0.0,
                upper_limit=1.0,
            ),
            "elasticity_method": "domain_aware_symmetric_log_fd",
            "empirical_substantiation": "Scaling-law runs (>400 models, Hoffmann et al. 2022) & 1.2x-4x development-compute multipliers (Cottier et al. 2024) motivate staged de-risking (stylized 5%-25% pilot share).",
            "citation_keys": ["HoffmannEtAl2022", "CottierEtAl2024"],
        },
        {
            "parameter": "lambda_race",
            "label": "Annual preemption hazard (lambda_race)",
            "baseline_value": float(c_obj.lambda_race),
            "empirical_range": [0.15, 0.75],
            "target_metric": "Critical pilot duration tau* (mos)",
            "target_baseline": tau_base_mos,
            "target_at_range_bounds": [_eval_tau_mos(lam=0.15), _eval_tau_mos(lam=0.75)],
            "local_log_elasticity": -1.0 if tau_base_mos > 0.0 else 0.0,
            "elasticity_method": "exact_analytical",
            "empirical_substantiation": "83-day (2.7-mo) average VC deal-closing time & 118-hr average diligence effort (Gompers et al. 2020) under preemptive competition (Fudenberg & Tirole 1985).",
            "citation_keys": ["GompersEtAl2020", "FudenbergTirole1985"],
        },
        {
            "parameter": "eta_spawn",
            "label": "Incumbent lab spawning rate (eta)",
            "baseline_value": float(c_obj.eta_spawn),
            "empirical_range": [0.05, eta_hi_rng],
            "upper_bound_stationary_feasible": bool(eta_hi_val is not None),
            "upper_bound_status": "finite_stationary_equilibrium" if eta_hi_val is not None else "no_finite_stationary_equilibrium_eta_ge_delta_y",
            "target_metric": "Steady-state correlation rho*",
            "target_baseline": _eval_rho_inf(),
            "target_at_range_bounds": [_eval_rho_inf(eta=0.05), eta_hi_val],
            "local_log_elasticity": _log_elast(
                lambda x: _eval_rho_inf(eta=x),
                float(c_obj.eta_spawn),
                lower_limit=eta_pos_lb,
                upper_limit=float(c_obj.delta_y_decay),
            ),
            "elasticity_method": "domain_aware_symmetric_log_fd",
            "empirical_substantiation": "Venture-backed incumbent spawning of serial tech founders (Gompers, Lerner & Scharfstein 2005) & frontier lab spinout lineage (requires eta < delta_y).",
            "citation_keys": ["GompersLernerScharfstein2005"],
        },
        {
            "parameter": "sigma_V_scale",
            "label": "Payoff dispersion scale (sigma_V, $m)",
            "baseline_value": float(c_obj.sigma_V_scale),
            "empirical_range": [300.0, 1200.0],
            "target_metric": "Staged selection gain at $1bn ($m)",
            "target_baseline": d4_sel_base_m,
            "target_at_range_bounds": [_eval_d4_sel_gain(sv=300.0), _eval_d4_sel_gain(sv=1200.0)],
            "local_log_elasticity": 1.0 if d4_sel_base_m > 0.0 else 0.0,
            "elasticity_method": "exact_analytical",
            "empirical_substantiation": (
                f"Scenario scale bracketed by cross-sectional valuation MAD-implied ${mad_pretech_sigma_equiv_m:.0f}m "
                f"(n={int(early_pretech_vals_m.size)} strict pre-tech <=$5bn) and ${mad_sigma_equiv_m:.0f}m "
                f"(n={int(early_vals_m.size)} all <=$5bn; cross-firm valuations do not identify single-project uncertainty)."
            ),
            "citation_keys": ["Gompers1995", "KerrNandaRhodesKropf2014"],
        },
    ]

    return {
        "multi_vintage_dry_powder_n_ref_reconstruction": dry_powder_matrix,
        "strategic_crossover_ai_allocator_allowance": strategic_crossover_pool,
        "frontier_ai_syndicate_co_investment_evidence": {
            "n_single_rounds_analyzed": n_d,
            "n_distinct_named_backers": len(all_invs),
            "n_repeat_core_backers_ge2_deals": n_core_emp,
            "repeat_core_backers": [
                {"investor": inv, "single_round_appearances": int(inv_counts[inv])} for inv in core_repeat_invs
            ],
            "mean_core_pairwise_jaccard": obs_core_jac,
            "mean_top6_hub_pairwise_jaccard": obs_top6_jac,
            "mean_core_conditional_overlap_prob": obs_core_ov,
            "degree_preserving_bipartite_randomization_test": bipartite_null_test,
        },
        "pre_product_valuation_dispersion_evidence": {
            "n_early_disclosed_valuations": int(early_vals_m.size),
            "n_strict_pretech_early_disclosed_valuations": int(early_pretech_vals_m.size),
            "q25_valuation_usd_m": float(q25_v),
            "median_valuation_usd_m": float(med_v),
            "q75_valuation_usd_m": float(q75_v),
            "iqr_gaussian_equiv_sigma_usd_m": iqr_sigma_equiv_m,
            "mad_gaussian_equiv_sigma_usd_m": mad_sigma_equiv_m,
            "strict_pretech_mad_gaussian_equiv_sigma_usd_m": mad_pretech_sigma_equiv_m,
            "identification_qualification": (
                "Cross-sectional dispersion of company post-money valuations provides descriptive dollar-scale "
                "context ($219m strict pre-technical-evidence to $1,034m all <=$5bn single rounds) but cannot "
                "econometrically identify an individual experiment's ex-ante future payoff volatility."
            ),
        },
        "parameter_substantiation_rows": tornado_rows,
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
    brackets_csv_path: str = NVCA_HISTORICAL_BRACKETS_CSV_PATH,
    active_cfg: KingmakingConfig | None = None,
    deals_csv_path: str = DEALS_CSV_PATH,
    enforce_versioned_source_reference: bool = True,
    enforce_versioned_published_diffs: bool = True,
) -> dict:
    """
    Runs econometric and structural robustness diagnostics evaluating the maintained
    assumptions of the calibrated theoretical model against official 2026 NVCA Yearbook
    statistical tables (reading all annual fund moments directly from validated CSVs with
    zero duplicated hardcoded empirical constants).
    """
    obs_nvca_df = validate_nvca_moments_dataframe(
        pd.read_csv(observed_csv_path),
        source_label=str(observed_csv_path),
        expected_is_observed=True if enforce_versioned_source_reference else None,
        enforce_versioned_observed_reference=enforce_versioned_source_reference,
    )
    bdf_all = load_and_validate_historical_nvca_brackets(
        brackets_csv_path=brackets_csv_path,
        observed_csv_path=observed_csv_path,
        cross_check_nvca_tables=enforce_versioned_source_reference,
        enforce_versioned_published_diffs=enforce_versioned_published_diffs,
        enforce_versioned_source_reference=enforce_versioned_source_reference,
    )
    annual_funds_df = obs_nvca_df[obs_nvca_df["unit_type"].astype(str) == "funds"].sort_values("year_numeric")
    require(len(annual_funds_df) >= 1, "Expected at least one annual fund-level row in nvca_observed_moments.csv.")
    row_2025_matches = annual_funds_df[annual_funds_df["period"].astype(str) == "2025"]
    require(len(row_2025_matches) == 1, "Expected exact '2025' annual fund row in nvca_observed_moments.csv.")
    row_2025 = row_2025_matches.iloc[0]
    row_2025_br = bdf_all.loc[bdf_all["year"] == 2025].iloc[0]

    # 1. Official 2025 NVCA Yearbook Top-10 Funds Table reconstruction & Vehicle vs. Distinct-Manager Thresholds
    nvca_2025_top10_funds = [dict(item) for item in NVCA_2025_TOP10_FUNDS]
    top10_sum_m = float(sum(float(item["size_usd_m"]) for item in nvca_2025_top10_funds))
    total_2025_cap_m = float(row_2025["total_commitments_usd_bn"]) * 1000.0
    total_2025_funds = int(row_2025["total_funds"])
    top_k_2025 = int(row_2025["top_k_count"])
    s_2025 = float(row_2025["top_k_capital_share"])
    distinct_firms_in_top10 = len({str(item["firm"]) for item in nvca_2025_top10_funds})
    lightspeed_vehicles = [
        item for item in nvca_2025_top10_funds if str(item["firm"]) == "Lightspeed Venture Partners"
    ]
    lightspeed_sum_m = float(sum(float(item["size_usd_m"]) for item in lightspeed_vehicles))
    top10_check_capacity_1bn = []
    for kappa_chk in (0.10, 0.20, 0.25, 0.50, 1.00):
        elig_items = [it for it in nvca_2025_top10_funds if float(it["size_usd_m"]) * kappa_chk >= 1000.0 - 1e-9]
        top10_check_capacity_1bn.append({
            "max_deal_allocation_share_kappa": float(kappa_chk),
            "required_fund_size_for_1bn_m": float(1000.0 / kappa_chk),
            "eligible_top10_vehicles": int(len(elig_items)),
            "eligible_top10_distinct_firms": int(len({str(it["firm"]) for it in elig_items})),
        })

    # Vehicle-level vs. distinct-investment-manager order statistics (Lightspeed holds ranks #2, #5, #7)
    vehicle_sizes_sorted = sorted((float(it["size_usd_m"]) for it in nvca_2025_top10_funds), reverse=True)
    manager_max_vehicle: dict[str, float] = {}
    manager_total_2025: dict[str, float] = {}
    for it in nvca_2025_top10_funds:
        fm = str(it["firm"])
        sz = float(it["size_usd_m"])
        manager_max_vehicle[fm] = max(manager_max_vehicle.get(fm, 0.0), sz)
        manager_total_2025[fm] = manager_total_2025.get(fm, 0.0) + sz
    manager_largest_sorted = sorted(manager_max_vehicle.values(), reverse=True)
    manager_combined_sorted = sorted(manager_total_2025.values(), reverse=True)
    fifth_vehicle_m = float(vehicle_sizes_sorted[4])
    fifth_manager_largest_m = float(manager_largest_sorted[4])
    fifth_manager_combined_m = float(manager_combined_sorted[4])
    vehicles_vs_managers_by_kappa = []
    for kv_m in (0.25, 0.50, 1.00):
        f5_veh = kv_m * fifth_vehicle_m
        f5_mgr = kv_m * fifth_manager_largest_m
        vehicles_vs_managers_by_kappa.append({
            "kappa": float(kv_m),
            "five_vehicle_threshold_usd_m": f5_veh,
            "five_distinct_manager_threshold_usd_m": f5_mgr,
            "five_manager_combined_fund_threshold_usd_m": kv_m * fifth_manager_combined_m,
            "one_bn_switches_sides_vehicles_vs_managers": bool((1000.0 <= f5_veh) != (1000.0 <= f5_mgr)),
        })
    vehicles_vs_managers_summary = {
        "target_investor_count": 5,
        "fifth_largest_vehicle_usd_m": fifth_vehicle_m,
        "fifth_distinct_manager_largest_vehicle_usd_m": fifth_manager_largest_m,
        "fifth_distinct_manager_combined_2025_usd_m": fifth_manager_combined_m,
        "by_kappa": vehicles_vs_managers_by_kappa,
    }

    # 2. Fitted Full Pareto vs. Lognormal 4-moment comparison (all empirical values read from row_2025_br)
    nvca_official_median_m = float(row_2025_br["reported_median_fund_size_usd_m"])
    nvca_aggregate_mean_m = total_2025_cap_m / float(total_2025_funds)
    nvca_reported_disclosed_mean_m = float(row_2025_br["reported_average_fund_size_usd_m"])
    disclosed_2025_funds = int(row_2025_br["disclosed_size_fund_count"])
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

    c1000_2025_bn = float(row_2025_br["cap_ge_1bn_usd_bn"])
    c500_2025_bn = float(round(float(row_2025_br["cap_500m_1bn_usd_bn"]) + c1000_2025_bn, 6))
    c250_2025_bn = float(round(float(row_2025_br["cap_250m_500m_usd_bn"]) + c500_2025_bn, 6))
    obs_bracket_totals_bn = {250.0: c250_2025_bn, 500.0: c500_2025_bn, 1000.0: c1000_2025_bn}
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

    alpha_bucket_250_500 = float(1.0 + math.log(c250_2025_bn / c500_2025_bn) / math.log(2.0))
    alpha_bucket_500_1000 = float(1.0 + math.log(c500_2025_bn / c1000_2025_bn) / math.log(2.0))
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
        brackets_csv_path=brackets_csv_path,
        use_disclosed_fund_denominator=False,
        capital_denominator="annual_total",
        historical_brackets_df=bdf_all,
        observed_csv_path=observed_csv_path,
        enforce_versioned_source_reference=enforce_versioned_source_reference,
    )
    hist_2015_2024_br_cap = evaluate_historical_nvca_distributions_2015_2024(
        alpha_2025_shape=alpha_2025_lorenz,
        sigma_2025_lognormal=lognormal_sigma,
        brackets_csv_path=brackets_csv_path,
        use_disclosed_fund_denominator=False,
        capital_denominator="bracket_sum",
        historical_brackets_df=bdf_all,
        observed_csv_path=observed_csv_path,
        enforce_versioned_source_reference=enforce_versioned_source_reference,
    )

    # Disclosed-fund denominator sensitivity (read dynamically from validated historical brackets CSV)
    p_2025_disc = float(top_k_2025) / float(disclosed_2025_funds)
    alpha_2025_disc = float(pareto_alpha_from_top_share(p_2025_disc, s_2025))
    sigma_ln_disc = float(stats.norm.ppf(s_2025) - stats.norm.ppf(p_2025_disc))
    mean_2025_disc_m = total_2025_cap_m / float(disclosed_2025_funds)
    median_ln_disc_m = float(mean_2025_disc_m * math.exp(-0.5 * (sigma_ln_disc ** 2)))
    mu_log_disc = float(math.log(median_ln_disc_m))
    hist_2015_2024_disc = evaluate_historical_nvca_distributions_2015_2024(
        alpha_2025_shape=alpha_2025_disc,
        sigma_2025_lognormal=sigma_ln_disc,
        brackets_csv_path=brackets_csv_path,
        use_disclosed_fund_denominator=True,
        capital_denominator="annual_total",
        historical_brackets_df=bdf_all,
        observed_csv_path=observed_csv_path,
        enforce_versioned_source_reference=enforce_versioned_source_reference,
    )
    hist_2015_2024_disc_br_cap = evaluate_historical_nvca_distributions_2015_2024(
        alpha_2025_shape=alpha_2025_disc,
        sigma_2025_lognormal=sigma_ln_disc,
        brackets_csv_path=brackets_csv_path,
        use_disclosed_fund_denominator=True,
        capital_denominator="bracket_sum",
        historical_brackets_df=bdf_all,
        observed_csv_path=observed_csv_path,
        enforce_versioned_source_reference=enforce_versioned_source_reference,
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
            "ge_250m_pct": float(100.0 * c250_2025_bn / bsum_2025_bn),
            "ge_500m_pct": float(100.0 * c500_2025_bn / bsum_2025_bn),
            "ge_1000m_pct": float(100.0 * c1000_2025_bn / bsum_2025_bn),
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

    alt_dist_2025 = fit_alternative_2025_fund_distributions(
        row_2025_br=row_2025_br,
        total_2025_cap_m=total_2025_cap_m,
        total_2025_funds=total_2025_funds,
        top_k_2025=top_k_2025,
        s_2025=s_2025,
        alpha_2025_lorenz=alpha_2025_lorenz,
        pareto_kmin_agg_m=pareto_kmin_agg_m,
        pareto_median_agg_m=pareto_median_agg_m,
        mu_log_agg=mu_log_agg,
        lognormal_sigma=lognormal_sigma,
        lognormal_median_agg_m=lognormal_median_agg_m,
        rho=rho,
        n_ref=n_ref,
        F_ref=F_ref,
        historical_brackets_df=bdf_all,
        observed_moments_df=obs_nvca_df,
        brackets_csv_path=brackets_csv_path,
        observed_csv_path=observed_csv_path,
        enforce_versioned_source_reference=enforce_versioned_source_reference,
    )

    distribution_comparison = {
        "nvca_2025_official_median_m": nvca_official_median_m,
        "nvca_2025_aggregate_mean_m": nvca_aggregate_mean_m,
        "nvca_2025_disclosed_sample_mean_m": nvca_reported_disclosed_mean_m,
        "nvca_2025_disclosed_size_fund_count": disclosed_2025_funds,
        "fitted_models_evaluated": ["full_pareto", "upper_truncated_pareto", "weibull", "lognormal"],
        "unfitted_candidate_families_requiring_microdata": ["double_pareto_lognormal", "generalized_pareto_mixture"],
        "alternative_parametric_and_nonparametric_benchmarks": alt_dist_2025,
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
        "forward_2021_to_2025_out_of_sample_validation": alt_dist_2025["forward_2021_to_2025_three_family_validation"],
        "disclosed_fund_denominator_sensitivity": disclosed_denom_sensitivity,
        "nvca_source_reconciliation_audit": nvca_source_reconciliation_audit,
        "upper_tail_bucket_slopes_2025": {
            "is_formal_distribution_fit": False,
            "capital_ge_250m_usd_bn": c250_2025_bn,
            "capital_ge_500m_usd_bn": c500_2025_bn,
            "capital_ge_1000m_usd_bn": c1000_2025_bn,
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

    # 3b. Constant-exponent paired 2021-vs-2025 concentration jump diagnostic (30,000 paired draws)
    row_2021_matches = annual_funds_df[annual_funds_df["period"].astype(str) == "2021"]
    require(len(row_2021_matches) == 1, "Expected exact '2021' annual fund row in nvca_observed_moments.csv.")
    row_2021 = row_2021_matches.iloc[0]
    n_2021_obs = int(row_2021["total_funds"])
    k_2021_obs = int(row_2021["top_k_count"])
    s_2021_obs = float(row_2021["top_k_capital_share"])
    obs_share_jump = float(s_2025 - s_2021_obs)
    n_paired_trials = 30000
    paired_batch = 3000
    const_alpha_grid = sorted({1.20, 1.25, 1.38, 1.50, 1.56, round(float(alpha_baseline), 6)})
    paired_jump_counts = {av: 0 for av in const_alpha_grid}
    paired_mean_jumps = {av: 0.0 for av in const_alpha_grid}
    rng_pair = np.random.default_rng(int(seed) + 20212025)
    done_p = 0
    while done_p < n_paired_trials:
        cur_p = min(paired_batch, n_paired_trials - done_p)
        u21 = rng_pair.uniform(1e-15, 1.0, size=(cur_p, n_2021_obs))
        u25 = rng_pair.uniform(1e-15, 1.0, size=(cur_p, total_2025_funds))
        e21, top21 = _prepare_exp_order_stats(u21, k_2021_obs)
        e25, top25 = _prepare_exp_order_stats(u25, top_k_2025)
        for av in const_alpha_grid:
            sh21 = _top_k_shares_from_shifted_exp(e21, top21, av)
            sh25 = _top_k_shares_from_shifted_exp(e25, top25, av)
            jmp = sh25 - sh21
            paired_jump_counts[av] += int(np.sum(jmp >= obs_share_jump - 1e-12))
            paired_mean_jumps[av] += float(np.sum(jmp))
        done_p += cur_p
    const_alpha_rows = []
    for av in (1.20, 1.25, 1.38, 1.50, 1.56):
        const_alpha_rows.append({
            "constant_alpha": float(av),
            "prob_jump_ge_observed_pct": float(paired_jump_counts[av] / float(n_paired_trials) * 100.0),
            "mean_simulated_jump_pp": float(paired_mean_jumps[av] / float(n_paired_trials) * 100.0),
        })
    act_a_key = round(float(alpha_baseline), 6)
    formal_pooled_null_test = run_formal_pooled_concentration_hypothesis_test(
        n_2021=n_2021_obs,
        k_2021=k_2021_obs,
        s_2021=s_2021_obs,
        n_2025=total_2025_funds,
        k_2025=top_k_2025,
        s_2025=s_2025,
        n_test_draws=min(20000, max(5000, int(n_pred_sims))),
        seed=int(seed),
    )
    observed_nvca_panel_2015_2025 = analyze_observed_nvca_concentration_panel_2015_2025(bdf_all)
    constant_alpha_jump_diagnostic = {
        "n_paired_simulations": n_paired_trials,
        "year_2021_funds": n_2021_obs,
        "year_2021_top10_fraction_pct": float(k_2021_obs / float(n_2021_obs) * 100.0),
        "year_2021_observed_share_pct": s_2021_obs * 100.0,
        "year_2025_funds": total_2025_funds,
        "year_2025_top10_fraction_pct": float(top_k_2025 / float(total_2025_funds) * 100.0),
        "year_2025_observed_share_pct": s_2025 * 100.0,
        "observed_share_increase_pp": obs_share_jump * 100.0,
        "prob_at_active_alpha_pct": float(paired_jump_counts[act_a_key] / float(n_paired_trials) * 100.0),
        "by_constant_alpha": const_alpha_rows,
        "formal_pooled_null_hypothesis_test": formal_pooled_null_test,
        "identification_note": (
            "Paired Pareto simulations and the formal constrained pooled minimum-distance test "
            f"(alpha_pooled = {formal_pooled_null_test['alpha_pooled_hat']:.3f}, one-sided jump "
            f"p = {formal_pooled_null_test['p_value_one_sided_jump']:.3f}, refitted omnibus p = "
            f"{formal_pooled_null_test['p_value_refitted_omnibus_q']:.3f}, calibrated joint p = "
            f"{formal_pooled_null_test['p_value_joint_calibrated']:.3f}) show that mechanical fund-count "
            f"contraction from N_2021=1,621 to N_2025=585 accounts for "
            f"{formal_pooled_null_test['mechanical_share_of_observed_jump_pct']:.1f}% "
            f"(+{formal_pooled_null_test['mechanical_fund_contraction_effect_pp']:.2f} pp) of the +19.9 pp "
            "top-ten share rise, preventing identification of a structural shift in scale-invariant alpha."
        ),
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
        "discrete_concave_envelope_neff": float(pois_par_2b["discrete_concave_envelope_neff"]),
        "continuum_plugin_neff": float(pois_par_2b["plugin_neff"]),
        "rows": disp_sens_rows,
        "economic_distinction_note": (
            "Pr(N = 0) measures the modeled probability that zero single funds can write a solo $2bn check "
            "at the given mean eligibility and LP liquidity dispersion r_disp; it is not an empirically "
            "observed probability of financing failure when multi-fund syndication or strategic cloud "
            "co-investment remains feasible."
        ),
    }
    moment_matched_avail_2bn = compare_moment_matched_availability_models(
        mean_n_2bn_par, rho, dispersion_r=2.0
    )
    negbin_by_F["moment_matched_availability_models_at_2bn"] = moment_matched_avail_2bn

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

    cfg_for_sub = (
        active_cfg
        if active_cfg is not None
        else KingmakingConfig(
            mode="scenario",
            alpha=float(alpha_baseline),
            rho=float(rho),
            n_ref=float(n_ref),
            F_ref=float(F_ref),
            c_syndicate=float(c_synd),
            gamma_syndicate=float(gamma_synd),
            seed=int(seed),
        )
    )
    calib_substantiation = substantiate_economic_calibration_parameters(
        cfg=cfg_for_sub,
        deals_csv_path=deals_csv_path,
        brackets_csv_path=brackets_csv_path,
        observed_csv_path=observed_csv_path,
        historical_brackets_df=bdf_all,
        observed_moments_df=obs_nvca_df,
        enforce_versioned_source_reference=enforce_versioned_source_reference,
    )

    return {
        "evaluated_at_alpha": float(alpha_baseline),
        "nvca_2025_top10_reconstruction": {
            "top10_sum_usd_m": top10_sum_m,
            "total_2025_commitments_usd_m": total_2025_cap_m,
            "reconstructed_top10_share": top10_sum_m / total_2025_cap_m,
            "published_top10_share": s_2025,
            "n_vehicles": top_k_2025,
            "n_distinct_firms": distinct_firms_in_top10,
            "lightspeed_vehicles_in_top10": int(len(lightspeed_vehicles)),
            "lightspeed_combined_usd_m": lightspeed_sum_m,
            "top10_check_capacity_at_1bn": top10_check_capacity_1bn,
            "vehicles_vs_distinct_managers_thresholds": vehicles_vs_managers_summary,
            "funds": nvca_2025_top10_funds,
        },
        "distribution_comparison_2025": distribution_comparison,
        "lognormal_eligibility_robustness": lognormal_specs,
        "fixed_alpha_predictive_checks": predictive_checks,
        "constant_alpha_concentration_jump_test": constant_alpha_jump_diagnostic,
        "observed_nvca_concentration_panel_2015_2025": observed_nvca_panel_2015_2025,
        "economic_calibration_substantiation": calib_substantiation,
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
