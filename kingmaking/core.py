"""
Core Analytical Equations, Calibration Schedules, and Equilibrium Solvers
for Sections I-V and Appendices A-B of Zava (2026).
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import List, Optional

import numpy as np
import pandas as pd
from scipy import optimize

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from kingmaking import ValidationError, require
from kingmaking.quadrature import exact_lambda_mM

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
RESULTS_JSON_PATH = os.path.join(OUTPUT_DIR, "replication_results.json")


def _scalar_or_array(res: np.ndarray):
    """Returns a Python float for 0-dimensional broadcast results, otherwise a NumPy ndarray."""
    arr = np.asarray(res, dtype=float)
    return float(arr) if arr.ndim == 0 else arr


def load_results_manifest(json_path: str = RESULTS_JSON_PATH) -> dict:
    """Loads and validates the structured JSON manifest, failing explicitly on corruption."""
    require(os.path.isfile(json_path), f"Results manifest not found at {json_path}.")
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Corrupt JSON in results manifest {json_path}: {exc}") from exc
    require(isinstance(data, dict), f"Results manifest {json_path} root must be a JSON object.")
    return data


def save_results_manifest(payload: dict, json_path: str = RESULTS_JSON_PATH) -> None:
    """Atomically and lock-safely merges structured stage outputs into replication_results.json.

    Uses an exclusive advisory lockfile alongside ``tempfile.NamedTemporaryFile`` + ``os.fsync``
    + ``os.replace`` in the target directory. Never silently discards a corrupted manifest.
    """
    require(isinstance(payload, dict), "Manifest payload must be a dictionary.")
    target_dir = os.path.dirname(os.path.abspath(json_path))
    os.makedirs(target_dir, exist_ok=True)
    lock_path = f"{json_path}.lock"

    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        if fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            existing: dict = {}
            if os.path.isfile(json_path):
                try:
                    with open(json_path, "r", encoding="utf-8") as f:
                        loaded = json.load(f)
                except json.JSONDecodeError as exc:
                    raise ValidationError(
                        f"Existing manifest at {json_path} contains malformed JSON; refusing to overwrite: {exc}"
                    ) from exc
                require(
                    isinstance(loaded, dict),
                    f"Existing manifest at {json_path} must contain a JSON object, got {type(loaded).__name__}.",
                )
                existing = loaded

            merged = dict(existing)
            merged.update(payload)

            fd, tmp_path = tempfile.mkstemp(
                prefix=".tmp_replication_results_",
                suffix=".json",
                dir=target_dir,
                text=True,
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                    json.dump(merged, tmp_file, indent=2)
                    tmp_file.write("\n")
                    tmp_file.flush()
                    os.fsync(tmp_file.fileno())
                os.replace(tmp_path, json_path)
            except Exception:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
                raise
        finally:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def pareto_lorenz_top_share(p, alpha):
    """Appendix B: Under Pr(K > k) = (k_min/k)^alpha, continuum top fraction p holds share p^(1 - 1/alpha)."""
    p_arr = np.asarray(p, dtype=float)
    a_arr = np.asarray(alpha, dtype=float)
    return _scalar_or_array(p_arr ** (1.0 - 1.0 / a_arr))


def pareto_alpha_from_top_share(p: float, share: float) -> float:
    """Appendix B: Inverting continuum share = p^(1 - 1/alpha) gives alpha = 1 / [1 - ln(share)/ln(p)]."""
    require(0.0 < p < 1.0, f"Top fraction p must lie in (0, 1), got {p}.")
    require(p < share < 1.0, f"Top share must satisfy p < share < 1 for Pareto tail, got share={share}, p={p}.")
    return float(1.0 / (1.0 - np.log(share) / np.log(p)))


def kingmakers_exact(F, N, kappa, k_min, alpha, c=1.0, gamma=1.0):
    """Proposition 1, Equation (3): Expected number of allocators able to fund F."""
    F_arr = np.asarray(F, dtype=float)
    N_arr = np.asarray(N, dtype=float)
    kap_arr = np.asarray(kappa, dtype=float)
    kmin_arr = np.asarray(k_min, dtype=float)
    a_arr = np.asarray(alpha, dtype=float)
    c_arr = np.asarray(c, dtype=float)
    g_arr = np.asarray(gamma, dtype=float)
    effective_threshold = kap_arr * c_arr * g_arr * kmin_arr
    prob = np.minimum(1.0, (effective_threshold / F_arr) ** a_arr)
    return _scalar_or_array(N_arr * prob)


def kingmakers_n(F, alpha=1.25, n_ref=100.0, F_ref=100.0, c=1.0, gamma=1.0):
    """Normalized interior kingmaker schedule: n(F) = (c*gamma)^alpha * n_ref * (F/F_ref)^(-alpha)."""
    F_arr = np.asarray(F, dtype=float)
    a_arr = np.asarray(alpha, dtype=float)
    nref_arr = np.asarray(n_ref, dtype=float)
    Fref_arr = np.asarray(F_ref, dtype=float)
    c_arr = np.asarray(c, dtype=float)
    g_arr = np.asarray(gamma, dtype=float)
    res = ((c_arr * g_arr) ** a_arr) * nref_arr * (F_arr / Fref_arr) ** (-a_arr)
    return _scalar_or_array(res)


def effective_judgments(n, rho):
    """Lemma 1, Equation (4): n_eff(n, rho) = n / [1 + (n - 1)*rho] <= 1/rho."""
    n_arr = np.asarray(n, dtype=float)
    rho_arr = np.asarray(rho, dtype=float)
    res = n_arr / (1.0 + (n_arr - 1.0) * rho_arr)
    return _scalar_or_array(res)


def correlation_r_Pi(Pi, sigma_q=1.0):
    """Proposition 2, Equation (5): r(Pi) = sqrt(sigma_q^2 Pi / (1 + sigma_q^2 Pi))."""
    Pi_arr = np.asarray(Pi, dtype=float)
    sq_arr = (np.asarray(sigma_q, dtype=float) ** 2) * Pi_arr
    res = np.sqrt(sq_arr / (1.0 + sq_arr))
    return _scalar_or_array(res)


def expected_funded_quality(Pi, m=5, M=100, q_bar=0.0, sigma_q=1.0, lambda_mM=None):
    """Proposition 2, Equation (5): Expected average quality Q of the m funded teams."""
    if lambda_mM is None:
        lambda_mM = exact_lambda_mM(m, M)
    q_arr = np.asarray(q_bar, dtype=float)
    sig_arr = np.asarray(sigma_q, dtype=float)
    res = q_arr + sig_arr * lambda_mM * np.asarray(correlation_r_Pi(Pi, sigma_q=sig_arr), dtype=float)
    return _scalar_or_array(res)


def elasticity_effective_judgments(n, rho, alpha=1.25):
    """Proposition 3, Equation (6): Elasticity d ln(n_eff) / d ln(F)."""
    n_arr = np.asarray(n, dtype=float)
    rho_arr = np.asarray(rho, dtype=float)
    a_arr = np.asarray(alpha, dtype=float)
    res = -a_arr * (1.0 - rho_arr) / (1.0 + (n_arr - 1.0) * rho_arr)
    return _scalar_or_array(res)


def elasticity_selection_gain(n, rho, pi=1.0, sigma_q=1.0, alpha=1.25):
    """Proposition 3: Elasticity of selection gain Q - q_bar with respect to F."""
    eps = np.asarray(elasticity_effective_judgments(n, rho, alpha=alpha), dtype=float)
    Pi = np.asarray(pi, dtype=float) * np.asarray(effective_judgments(n, rho), dtype=float)
    sig_sq = np.asarray(sigma_q, dtype=float) ** 2
    return _scalar_or_array(eps / (2.0 * (1.0 + sig_sq * Pi)))


def threshold_F_star(alpha, rho, n_ref=100.0, F_ref=100.0):
    """Proposition 3(iii), Equation (7): Threshold F* where n(F*) = 1 / rho."""
    a_arr = np.asarray(alpha, dtype=float)
    rho_arr = np.asarray(rho, dtype=float)
    nref_arr = np.asarray(n_ref, dtype=float)
    Fref_arr = np.asarray(F_ref, dtype=float)
    return _scalar_or_array(Fref_arr * (nref_arr * rho_arr) ** (1.0 / a_arr))


def required_precision_ratio_few_vs_many(n_C, n_D, rho):
    """Corollary 1, Equation (8): Minimum ratio pi_C / pi_D for n_C to beat n_D."""
    nC_arr = np.asarray(n_C, dtype=float)
    nD_arr = np.asarray(n_D, dtype=float)
    rho_arr = np.asarray(rho, dtype=float)
    res = (nD_arr / nC_arr) * (1.0 + (nC_arr - 1.0) * rho_arr) / (1.0 + (nD_arr - 1.0) * rho_arr)
    return _scalar_or_array(res)


def beauty_contest_weight(pi_y, pi_p, r):
    """Proposition 4, Equation (10): Equilibrium relative weight omega(r) on background y_j."""
    py = np.asarray(pi_y, dtype=float)
    pp = np.asarray(pi_p, dtype=float)
    r_arr = np.asarray(r, dtype=float)
    res = py / (py + (1.0 - r_arr) * pp)
    return _scalar_or_array(res)


def beauty_contest_linear_coeffs(pi_y, pi_p, r, q_bar=0.0, sigma_q=1.0) -> dict:
    """Proof of Proposition 4 (Appendix A): Exact linear strategy coefficients."""
    pi_q = 1.0 / (sigma_q ** 2)
    Pi_0 = pi_q + pi_y + pi_p
    beta_y = pi_y / Pi_0
    beta_p = pi_p / Pi_0
    c_0 = pi_q * q_bar / Pi_0

    denom = 1.0 - r * beta_p
    v = (1.0 - r) * beta_p / denom
    w = beta_y / denom
    k_0 = c_0 / denom
    lam = w + v
    omega = w / lam
    return {
        "k_0": float(k_0),
        "w": float(w),
        "v": float(v),
        "lambda": float(lam),
        "omega": float(omega),
    }


def equilibrium_rho(pi_y, pi_p, r):
    """Proposition 4, Equation (11): Equilibrium correlation rho(r) of valuations."""
    u = 1.0 - np.asarray(r, dtype=float)
    py = np.asarray(pi_y, dtype=float)
    pp = np.asarray(pi_p, dtype=float)
    res = py / (py + (u ** 2) * pp)
    return _scalar_or_array(res)


def equilibrium_individual_precision(pi_y, pi_p, r):
    """Proposition 4, Equation (11): Individual valuation precision pi(r)."""
    u = 1.0 - np.asarray(r, dtype=float)
    py = np.asarray(pi_y, dtype=float)
    pp = np.asarray(pi_p, dtype=float)
    res = ((py + u * pp) ** 2) / (py + (u ** 2) * pp)
    return _scalar_or_array(res)


def precision_valuation(n, pi_y, pi_p, r):
    """Proposition 4, Equation (12): Precision Pi(n) of the average valuation of n kingmakers."""
    n_arr = np.asarray(n, dtype=float)
    u = 1.0 - np.asarray(r, dtype=float)
    py = np.asarray(pi_y, dtype=float)
    pp = np.asarray(pi_p, dtype=float)
    numerator = n_arr * (py + u * pp) ** 2
    denominator = n_arr * py + (u ** 2) * pp
    return _scalar_or_array(numerator / denominator)


def efficient_pooling_precision(n, pi_y, pi_p):
    """Proposition 4(ii): Precision pi_y + n * pi_p of efficient signal pooling."""
    n_arr = np.asarray(n, dtype=float)
    py = np.asarray(pi_y, dtype=float)
    pp = np.asarray(pi_p, dtype=float)
    return _scalar_or_array(py + n_arr * pp)


def background_hurts_threshold(n, pi_p, r):
    """Proposition 5, Equation (13): Threshold on pi_y below which sharper background lowers Pi(n)."""
    n_arr = np.asarray(n, dtype=float)
    pp = np.asarray(pi_p, dtype=float)
    u = 1.0 - np.asarray(r, dtype=float)
    return _scalar_or_array(u * pp * (1.0 - 2.0 * u / n_arr))


def ceiling_precision(pi_y, pi_p, r):
    """Proposition 6, Equation (14): Asymptotic precision ceiling Pi_bar as n -> infinity."""
    u = 1.0 - np.asarray(r, dtype=float)
    py = np.asarray(pi_y, dtype=float)
    pp = np.asarray(pi_p, dtype=float)
    return _scalar_or_array(((py + u * pp) ** 2) / py)


def headcount_gain_bound(n, pi_y, pi_p, r):
    """Proposition 6(i): Exact gap Pi_bar - Pi(n) bounding any increase in kingmaker count."""
    n_arr = np.asarray(n, dtype=float)
    py = np.asarray(pi_y, dtype=float)
    pp = np.asarray(pi_p, dtype=float)
    u = 1.0 - np.asarray(r, dtype=float)
    D = py + u * pp
    return _scalar_or_array((D ** 2) * (u ** 2) * pp / (py * (n_arr * py + (u ** 2) * pp)))


def required_pilot_delta_closed_form(n, pi_y, pi_p, r) -> float:
    """Proposition 6(iii): Exact closed-form solution Delta*(n) to Pi(n; pi_p + Delta*) = Pi_bar(pi_p)."""
    u = 1.0 - float(r)
    Pi_bar_0 = float(ceiling_precision(pi_y, pi_p, r))
    A = float(n) * (u ** 2)
    B = u * (2.0 * float(n) * float(pi_y) - u * Pi_bar_0)
    C = float(n) * float(pi_y) * (float(pi_y) - Pi_bar_0)
    disc = B ** 2 - 4.0 * A * C
    require(disc >= 0.0, f"Negative discriminant in required_pilot_delta_closed_form: {disc}")
    P_star = (-B + np.sqrt(disc)) / (2.0 * A)
    return float(P_star - float(pi_p))


def required_pilot_delta(n, pi_y, pi_p, r) -> float:
    """Proposition 6(iii): Numerical Brent root solver cross-checked against closed form."""
    target = float(ceiling_precision(pi_y, pi_p, r))

    def obj(delta: float) -> float:
        return float(precision_valuation(n, pi_y, pi_p + delta, r)) - target

    hi = max(1.0, float(pi_p))
    while obj(hi) < 0.0:
        hi *= 2.0
    root_num = float(optimize.brentq(obj, 0.0, hi, xtol=1e-14))
    root_cf = required_pilot_delta_closed_form(n, pi_y, pi_p, r)
    require(
        bool(np.isclose(root_num, root_cf, rtol=1e-11, atol=1e-13)),
        f"Pilot Delta* root mismatch: numerical={root_num:.15g} vs closed_form={root_cf:.15g}",
    )
    return root_cf


def compute_table_1(
    n_ref: float = 100.0,
    rho: float = 0.2,
    F_ref: float = 100.0,
    extra_alpha: Optional[float] = None,
) -> pd.DataFrame:
    """Replicates Table I (p. 15): The Kingmaker Set and What It Knows at Observed Round Sizes."""
    F_vals = [100.0, 300.0, 1000.0, 2000.0]
    alphas: List[float] = [1.10, 1.25, 1.40]
    if extra_alpha is not None and not any(abs(float(extra_alpha) - a) < 1e-9 for a in alphas):
        alphas = sorted(alphas + [float(extra_alpha)])
    ceiling = 1.0 / rho

    rows = []
    for alpha in alphas:
        F_star = float(threshold_F_star(alpha, rho, n_ref=n_ref, F_ref=F_ref))
        n_vals = [float(kingmakers_n(F, alpha=alpha, n_ref=n_ref, F_ref=F_ref)) for F in F_vals]
        neff_vals = [float(effective_judgments(n, rho)) for n in n_vals]
        share_vals = [neff / ceiling for neff in neff_vals]
        elast_vals = [abs(float(elasticity_effective_judgments(n, rho, alpha))) for n in n_vals]

        rows.append({
            "alpha": f"{alpha:.2f}",
            "Metric": "Kingmakers, n(F)",
            "$100m": f"{n_vals[0]:.1f}",
            "$300m": f"{n_vals[1]:.1f}",
            "$1bn": f"{n_vals[2]:.1f}",
            "$2bn": f"{n_vals[3]:.1f}",
            "Threshold F*": f"${F_star / 1000.0:.2f}bn",
        })
        rows.append({
            "alpha": "",
            "Metric": "Effective judgments, n_eff",
            "$100m": f"{neff_vals[0]:.2f}",
            "$300m": f"{neff_vals[1]:.2f}",
            "$1bn": f"{neff_vals[2]:.2f}",
            "$2bn": f"{neff_vals[3]:.2f}",
            "Threshold F*": "",
        })
        rows.append({
            "alpha": "",
            "Metric": "Share of ceiling, rho * n_eff",
            "$100m": f"{share_vals[0]:.2f}",
            "$300m": f"{share_vals[1]:.2f}",
            "$1bn": f"{share_vals[2]:.2f}",
            "$2bn": f"{share_vals[3]:.2f}",
            "Threshold F*": "",
        })
        rows.append({
            "alpha": "",
            "Metric": "Elasticity, |e(F)|",
            "$100m": f"{elast_vals[0]:.2f}",
            "$300m": f"{elast_vals[1]:.2f}",
            "$1bn": f"{elast_vals[2]:.2f}",
            "$2bn": f"{elast_vals[3]:.2f}",
            "Threshold F*": "",
        })
    return pd.DataFrame(rows)


def compute_table_BI(F_ref: float = 100.0) -> pd.DataFrame:
    """Replicates Table BI (p. 40): The Threshold F* Under Alternative Calibrations ($ millions)."""
    nref_vals = [50, 100, 200]
    rhos = [0.05, 0.2, 0.5]
    alphas = [1.10, 1.25, 1.40]

    data = []
    for nref in nref_vals:
        for rho in rhos:
            row = {"n_ref": nref, "rho": rho}
            for alpha in alphas:
                f_star = float(threshold_F_star(alpha, rho, n_ref=nref, F_ref=F_ref))
                row[f"alpha={alpha:.2f}"] = int(round(f_star))
            data.append(row)
    return pd.DataFrame(data)
