"""
Core Analytical Equations, Calibration Schedules, and Equilibrium Solvers
for Sections I-V and Appendices A-B of Zava (2026).
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
import tempfile
from typing import Any, Iterator, List, Optional

import numpy as np
import pandas as pd
from scipy import optimize

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - POSIX systems
    msvcrt = None  # type: ignore[assignment]

from kingmaking import ValidationError, require
from kingmaking.quadrature import exact_lambda_mM

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
RESULTS_JSON_PATH = os.path.join(OUTPUT_DIR, "replication_results.json")


def _scalar_or_array(res: np.ndarray):
    """Returns a Python float for 0-dimensional broadcast results, otherwise a NumPy ndarray."""
    arr = np.asarray(res, dtype=float)
    return float(arr) if arr.ndim == 0 else arr


def _as_finite_float_array(val: Any, name: str) -> np.ndarray:
    """Converts scalar/array input to float64 ndarray and requires every entry to be finite."""
    arr = np.asarray(val, dtype=float)
    require(arr.size > 0, f"Parameter '{name}' cannot be an empty array.")
    require(bool(np.all(np.isfinite(arr))), f"Parameter '{name}' must be finite, got {val!r}.")
    return arr


def _require_gt(arr: np.ndarray, bound: float, name: str) -> None:
    require(bool(np.all(arr > bound)), f"Parameter '{name}' must satisfy {name} > {bound:g}, got {arr!r}.")


def _require_ge(arr: np.ndarray, bound: float, name: str) -> None:
    require(bool(np.all(arr >= bound)), f"Parameter '{name}' must satisfy {name} >= {bound:g}, got {arr!r}.")


def _require_lt(arr: np.ndarray, bound: float, name: str) -> None:
    require(bool(np.all(arr < bound)), f"Parameter '{name}' must satisfy {name} < {bound:g}, got {arr!r}.")


def _require_le(arr: np.ndarray, bound: float, name: str) -> None:
    require(bool(np.all(arr <= bound)), f"Parameter '{name}' must satisfy {name} <= {bound:g}, got {arr!r}.")


@contextmanager
def advisory_file_lock(lock_path: str, blocking: bool = True) -> Iterator[None]:
    """Cross-platform exclusive advisory file lock (POSIX ``fcntl.flock`` / Windows ``msvcrt.locking``)."""
    os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
    with open(lock_path, "a+b") as lock_file:
        if fcntl is not None:
            flags = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                fcntl.flock(lock_file.fileno(), flags)
            except BlockingIOError as exc:
                raise ValidationError(
                    f"Another Kingmaking build or writer currently holds lock {lock_path}."
                ) from exc
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        elif msvcrt is not None:  # pragma: no cover - Windows locking
            lock_file.seek(0, os.SEEK_END)
            if lock_file.tell() == 0:
                lock_file.write(b"\x00")
                lock_file.flush()
            lock_file.seek(0)
            mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
            try:
                msvcrt.locking(lock_file.fileno(), mode, 1)
            except OSError as exc:
                raise ValidationError(
                    f"Another Kingmaking build or writer currently holds lock {lock_path}."
                ) from exc
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:  # pragma: no cover
            yield


def normalize_for_strict_json(obj: Any, path: str = "root") -> Any:
    """Recursively normalizes NumPy scalars/arrays to Python primitives and rejects NaN/Infinity."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        require(
            math.isfinite(fval),
            f"Strict RFC-8259 JSON forbids non-finite float {fval!r} at '{path}' (use None/null for missing values).",
        )
        return fval
    if isinstance(obj, np.ndarray):
        return [normalize_for_strict_json(v, f"{path}[{i}]") for i, v in enumerate(obj.tolist())]
    if isinstance(obj, (list, tuple)):
        return [normalize_for_strict_json(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, dict):
        out: dict = {}
        for k, v in obj.items():
            ks = str(k)
            out[ks] = normalize_for_strict_json(v, f"{path}.{ks}")
        return out
    raise ValidationError(f"Unsupported non-JSON-serializable type {type(obj).__name__} at '{path}'.")


def _reject_nonstandard_json_constant(token: str) -> Any:
    raise ValidationError(f"Invalid non-RFC-8259 JSON constant {token!r} encountered while loading manifest.")


def load_results_manifest(json_path: str = RESULTS_JSON_PATH) -> dict:
    """Loads and validates the structured JSON manifest, failing on corruption or NaN/Infinity tokens."""
    require(os.path.isfile(json_path), f"Results manifest not found at {json_path}.")
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f, parse_constant=_reject_nonstandard_json_constant)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Corrupt JSON in results manifest {json_path}: {exc}") from exc
    require(isinstance(data, dict), f"Results manifest {json_path} root must be a JSON object.")
    return data


def save_results_manifest(payload: dict, json_path: str = RESULTS_JSON_PATH) -> None:
    """Atomically merges structured stage outputs into replication_results.json as strict RFC-8259 JSON.

    Acquires an exclusive advisory lockfile (POSIX ``fcntl`` / Windows ``msvcrt``), validates that no
    ``NaN`` or ``Infinity`` tokens exist anywhere in the merged payload (``allow_nan=False``), writes to
    a sibling temporary file with ``os.fsync``, and atomically replaces the target via ``os.replace``.
    """
    require(isinstance(payload, dict), "Manifest payload must be a dictionary.")
    clean_payload = normalize_for_strict_json(payload, path="payload")
    target_dir = os.path.dirname(os.path.abspath(json_path))
    os.makedirs(target_dir, exist_ok=True)
    lock_path = f"{json_path}.lock"

    with advisory_file_lock(lock_path, blocking=True):
        existing: dict = {}
        if os.path.isfile(json_path):
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f, parse_constant=_reject_nonstandard_json_constant)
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
        merged.update(clean_payload)

        fd, tmp_path = tempfile.mkstemp(
            prefix=".tmp_replication_results_",
            suffix=".json",
            dir=target_dir,
            text=True,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                json.dump(merged, tmp_file, indent=2, allow_nan=False)
                tmp_file.write("\n")
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            if os.name == "posix":
                os.chmod(tmp_path, 0o644)
            os.replace(tmp_path, json_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise


def pareto_lorenz_top_share(p, alpha):
    """Appendix B: Under Pr(K > k) = (k_min/k)^alpha, continuum top fraction p holds share p^(1 - 1/alpha)."""
    p_arr = _as_finite_float_array(p, "p")
    a_arr = _as_finite_float_array(alpha, "alpha")
    _require_gt(p_arr, 0.0, "p")
    _require_le(p_arr, 1.0, "p")
    _require_gt(a_arr, 1.0, "alpha")
    return _scalar_or_array(p_arr ** (1.0 - 1.0 / a_arr))


def pareto_alpha_from_top_share(p: float, share: float) -> float:
    """Appendix B: Inverting continuum share = p^(1 - 1/alpha) gives alpha = 1 / [1 - ln(share)/ln(p)]."""
    require(math.isfinite(float(p)) and math.isfinite(float(share)), "p and share must be finite.")
    require(0.0 < p < 1.0, f"Top fraction p must lie in (0, 1), got {p}.")
    require(p < share < 1.0, f"Top share must satisfy p < share < 1 for Pareto tail, got share={share}, p={p}.")
    return float(1.0 / (1.0 - np.log(share) / np.log(p)))


def kingmakers_exact(F, N, kappa, k_min, alpha, c=1.0, gamma=1.0):
    """Proposition 1, Equation (3): Expected number of allocators able to fund F."""
    F_arr = _as_finite_float_array(F, "F")
    N_arr = _as_finite_float_array(N, "N")
    kap_arr = _as_finite_float_array(kappa, "kappa")
    kmin_arr = _as_finite_float_array(k_min, "k_min")
    a_arr = _as_finite_float_array(alpha, "alpha")
    c_arr = _as_finite_float_array(c, "c")
    g_arr = _as_finite_float_array(gamma, "gamma")
    _require_gt(F_arr, 0.0, "F")
    _require_gt(N_arr, 0.0, "N")
    _require_gt(kap_arr, 0.0, "kappa")
    _require_le(kap_arr, 1.0, "kappa")
    _require_gt(kmin_arr, 0.0, "k_min")
    _require_gt(a_arr, 1.0, "alpha")
    _require_gt(c_arr, 0.0, "c")
    _require_gt(g_arr, 0.0, "gamma")
    _require_le(g_arr, 1.0, "gamma")
    effective_threshold = kap_arr * c_arr * g_arr * kmin_arr
    prob = np.minimum(1.0, (effective_threshold / F_arr) ** a_arr)
    return _scalar_or_array(N_arr * prob)


def kingmakers_n(F, alpha=1.25, n_ref=100.0, F_ref=100.0, c=1.0, gamma=1.0):
    """Normalized interior kingmaker schedule: n(F) = (c*gamma)^alpha * n_ref * (F/F_ref)^(-alpha)."""
    F_arr = _as_finite_float_array(F, "F")
    a_arr = _as_finite_float_array(alpha, "alpha")
    nref_arr = _as_finite_float_array(n_ref, "n_ref")
    Fref_arr = _as_finite_float_array(F_ref, "F_ref")
    c_arr = _as_finite_float_array(c, "c")
    g_arr = _as_finite_float_array(gamma, "gamma")
    _require_gt(F_arr, 0.0, "F")
    _require_gt(a_arr, 1.0, "alpha")
    _require_gt(nref_arr, 0.0, "n_ref")
    _require_gt(Fref_arr, 0.0, "F_ref")
    _require_gt(c_arr, 0.0, "c")
    _require_gt(g_arr, 0.0, "gamma")
    _require_le(g_arr, 1.0, "gamma")
    res = ((c_arr * g_arr) ** a_arr) * nref_arr * (F_arr / Fref_arr) ** (-a_arr)
    return _scalar_or_array(res)


def effective_judgments(n, rho):
    """Lemma 1, Equation (4): n_eff(n, rho) = n / [1 + (n - 1)*rho].

    Note: Lemma 1 is derived for integer allocator counts n >= 1 (where n_eff <= 1/rho).
    On continuous Pareto schedules n(F) where extreme F yields 0 < n(F) < 1, this function
    evaluates the smooth rational continuation n / [1 + (n - 1)*rho] > 0 (since 1 + (n - 1)*rho > 1 - rho > 0
    whenever rho < 1).
    """
    n_arr = _as_finite_float_array(n, "n")
    rho_arr = _as_finite_float_array(rho, "rho")
    _require_gt(n_arr, 0.0, "n")
    _require_ge(rho_arr, 0.0, "rho")
    _require_le(rho_arr, 1.0, "rho")
    denom = 1.0 + (n_arr - 1.0) * rho_arr
    require(bool(np.all(denom > 0.0)), "Denominator 1 + (n - 1)*rho must be strictly positive.")
    return _scalar_or_array(n_arr / denom)


def correlation_r_Pi(Pi, sigma_q=1.0):
    """Proposition 2, Equation (5): r(Pi) = sqrt(sigma_q^2 Pi / (1 + sigma_q^2 Pi))."""
    Pi_arr = _as_finite_float_array(Pi, "Pi")
    sig_arr = _as_finite_float_array(sigma_q, "sigma_q")
    _require_ge(Pi_arr, 0.0, "Pi")
    _require_gt(sig_arr, 0.0, "sigma_q")
    sq_arr = (sig_arr ** 2) * Pi_arr
    res = np.sqrt(sq_arr / (1.0 + sq_arr))
    return _scalar_or_array(res)


def expected_funded_quality(Pi, m=5, M=100, q_bar=0.0, sigma_q=1.0, lambda_mM=None):
    """Proposition 2, Equation (5): Expected average quality Q of the m funded teams."""
    q_arr = _as_finite_float_array(q_bar, "q_bar")
    sig_arr = _as_finite_float_array(sigma_q, "sigma_q")
    _require_gt(sig_arr, 0.0, "sigma_q")
    if lambda_mM is None:
        lambda_mM = exact_lambda_mM(m, M)
    else:
        require(math.isfinite(float(lambda_mM)) and float(lambda_mM) >= 0.0, f"Invalid lambda_mM={lambda_mM!r}.")
    res = q_arr + sig_arr * lambda_mM * np.asarray(correlation_r_Pi(Pi, sigma_q=sig_arr), dtype=float)
    return _scalar_or_array(res)


def elasticity_effective_judgments(n, rho, alpha=1.25):
    """Proposition 3, Equation (6): Elasticity d ln(n_eff) / d ln(F)."""
    n_arr = _as_finite_float_array(n, "n")
    rho_arr = _as_finite_float_array(rho, "rho")
    a_arr = _as_finite_float_array(alpha, "alpha")
    _require_gt(n_arr, 0.0, "n")
    _require_ge(rho_arr, 0.0, "rho")
    _require_le(rho_arr, 1.0, "rho")
    _require_gt(a_arr, 1.0, "alpha")
    denom = 1.0 + (n_arr - 1.0) * rho_arr
    require(bool(np.all(denom > 0.0)), "Denominator 1 + (n - 1)*rho must be strictly positive.")
    res = -a_arr * (1.0 - rho_arr) / denom
    return _scalar_or_array(res)


def elasticity_selection_gain(n, rho, pi=1.0, sigma_q=1.0, alpha=1.25):
    """Proposition 3: Elasticity of selection gain Q - q_bar with respect to F."""
    pi_arr = _as_finite_float_array(pi, "pi")
    sig_arr = _as_finite_float_array(sigma_q, "sigma_q")
    _require_gt(pi_arr, 0.0, "pi")
    _require_gt(sig_arr, 0.0, "sigma_q")
    eps = np.asarray(elasticity_effective_judgments(n, rho, alpha=alpha), dtype=float)
    Pi = pi_arr * np.asarray(effective_judgments(n, rho), dtype=float)
    sig_sq = sig_arr ** 2
    return _scalar_or_array(eps / (2.0 * (1.0 + sig_sq * Pi)))


def threshold_F_star(alpha, rho, n_ref=100.0, F_ref=100.0):
    """Proposition 3(iii), Equation (7): Threshold F* where n(F*) = 1 / rho."""
    a_arr = _as_finite_float_array(alpha, "alpha")
    rho_arr = _as_finite_float_array(rho, "rho")
    nref_arr = _as_finite_float_array(n_ref, "n_ref")
    Fref_arr = _as_finite_float_array(F_ref, "F_ref")
    _require_gt(a_arr, 1.0, "alpha")
    _require_gt(rho_arr, 0.0, "rho")
    _require_le(rho_arr, 1.0, "rho")
    _require_gt(nref_arr, 0.0, "n_ref")
    _require_gt(Fref_arr, 0.0, "F_ref")
    return _scalar_or_array(Fref_arr * (nref_arr * rho_arr) ** (1.0 / a_arr))


def required_precision_ratio_few_vs_many(n_C, n_D, rho):
    """Corollary 1, Equation (8): Minimum ratio pi_C / pi_D for n_C to beat n_D."""
    nC_arr = _as_finite_float_array(n_C, "n_C")
    nD_arr = _as_finite_float_array(n_D, "n_D")
    rho_arr = _as_finite_float_array(rho, "rho")
    _require_gt(nC_arr, 0.0, "n_C")
    _require_gt(nD_arr, 0.0, "n_D")
    _require_ge(rho_arr, 0.0, "rho")
    _require_le(rho_arr, 1.0, "rho")
    denom = 1.0 + (nD_arr - 1.0) * rho_arr
    require(bool(np.all(denom > 0.0)), "Denominator 1 + (n_D - 1)*rho must be strictly positive.")
    res = (nD_arr / nC_arr) * (1.0 + (nC_arr - 1.0) * rho_arr) / denom
    return _scalar_or_array(res)


def beauty_contest_weight(pi_y, pi_p, r):
    """Proposition 4, Equation (10): Equilibrium relative weight omega(r) on background y_j."""
    py = _as_finite_float_array(pi_y, "pi_y")
    pp = _as_finite_float_array(pi_p, "pi_p")
    r_arr = _as_finite_float_array(r, "r")
    _require_gt(py, 0.0, "pi_y")
    _require_gt(pp, 0.0, "pi_p")
    _require_ge(r_arr, 0.0, "r")
    _require_le(r_arr, 1.0, "r")
    res = py / (py + (1.0 - r_arr) * pp)
    return _scalar_or_array(res)


def beauty_contest_linear_coeffs(pi_y, pi_p, r, q_bar=0.0, sigma_q=1.0) -> dict:
    """Proof of Proposition 4 (Appendix A): Exact linear strategy coefficients."""
    py = float(_as_finite_float_array(pi_y, "pi_y"))
    pp = float(_as_finite_float_array(pi_p, "pi_p"))
    rv = float(_as_finite_float_array(r, "r"))
    qb = float(_as_finite_float_array(q_bar, "q_bar"))
    sq = float(_as_finite_float_array(sigma_q, "sigma_q"))
    require(py > 0.0 and pp > 0.0 and sq > 0.0, "Precisions pi_y, pi_p and sigma_q must be > 0.")
    require(0.0 <= rv < 1.0, f"Financing risk r must satisfy 0 <= r < 1, got {rv}.")

    pi_q = 1.0 / (sq ** 2)
    Pi_0 = pi_q + py + pp
    beta_y = py / Pi_0
    beta_p = pp / Pi_0
    c_0 = pi_q * qb / Pi_0

    denom = 1.0 - rv * beta_p
    v = (1.0 - rv) * beta_p / denom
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
    py = _as_finite_float_array(pi_y, "pi_y")
    pp = _as_finite_float_array(pi_p, "pi_p")
    r_arr = _as_finite_float_array(r, "r")
    _require_gt(py, 0.0, "pi_y")
    _require_gt(pp, 0.0, "pi_p")
    _require_ge(r_arr, 0.0, "r")
    _require_le(r_arr, 1.0, "r")
    u = 1.0 - r_arr
    res = py / (py + (u ** 2) * pp)
    return _scalar_or_array(res)


def equilibrium_individual_precision(pi_y, pi_p, r):
    """Proposition 4, Equation (11): Individual valuation precision pi(r)."""
    py = _as_finite_float_array(pi_y, "pi_y")
    pp = _as_finite_float_array(pi_p, "pi_p")
    r_arr = _as_finite_float_array(r, "r")
    _require_gt(py, 0.0, "pi_y")
    _require_gt(pp, 0.0, "pi_p")
    _require_ge(r_arr, 0.0, "r")
    _require_le(r_arr, 1.0, "r")
    u = 1.0 - r_arr
    res = ((py + u * pp) ** 2) / (py + (u ** 2) * pp)
    return _scalar_or_array(res)


def precision_valuation(n, pi_y, pi_p, r):
    """Proposition 4, Equation (12): Precision Pi(n) of the average valuation of n kingmakers."""
    n_arr = _as_finite_float_array(n, "n")
    py = _as_finite_float_array(pi_y, "pi_y")
    pp = _as_finite_float_array(pi_p, "pi_p")
    r_arr = _as_finite_float_array(r, "r")
    _require_gt(n_arr, 0.0, "n")
    _require_gt(py, 0.0, "pi_y")
    _require_gt(pp, 0.0, "pi_p")
    _require_ge(r_arr, 0.0, "r")
    _require_le(r_arr, 1.0, "r")
    u = 1.0 - r_arr
    numerator = n_arr * (py + u * pp) ** 2
    denominator = n_arr * py + (u ** 2) * pp
    return _scalar_or_array(numerator / denominator)


def efficient_pooling_precision(n, pi_y, pi_p):
    """Proposition 4(ii): Precision pi_y + n * pi_p of efficient signal pooling."""
    n_arr = _as_finite_float_array(n, "n")
    py = _as_finite_float_array(pi_y, "pi_y")
    pp = _as_finite_float_array(pi_p, "pi_p")
    _require_gt(n_arr, 0.0, "n")
    _require_gt(py, 0.0, "pi_y")
    _require_gt(pp, 0.0, "pi_p")
    return _scalar_or_array(py + n_arr * pp)


def background_hurts_threshold(n, pi_p, r):
    """Proposition 5, Equation (13): Threshold on pi_y below which sharper background lowers Pi(n)."""
    n_arr = _as_finite_float_array(n, "n")
    pp = _as_finite_float_array(pi_p, "pi_p")
    r_arr = _as_finite_float_array(r, "r")
    _require_gt(n_arr, 0.0, "n")
    _require_gt(pp, 0.0, "pi_p")
    _require_ge(r_arr, 0.0, "r")
    _require_le(r_arr, 1.0, "r")
    u = 1.0 - r_arr
    return _scalar_or_array(u * pp * (1.0 - 2.0 * u / n_arr))


def ceiling_precision(pi_y, pi_p, r):
    """Proposition 6, Equation (14): Asymptotic precision ceiling Pi_bar as n -> infinity."""
    py = _as_finite_float_array(pi_y, "pi_y")
    pp = _as_finite_float_array(pi_p, "pi_p")
    r_arr = _as_finite_float_array(r, "r")
    _require_gt(py, 0.0, "pi_y")
    _require_gt(pp, 0.0, "pi_p")
    _require_ge(r_arr, 0.0, "r")
    _require_le(r_arr, 1.0, "r")
    u = 1.0 - r_arr
    return _scalar_or_array(((py + u * pp) ** 2) / py)


def headcount_gain_bound(n, pi_y, pi_p, r):
    """Proposition 6(i): Exact gap Pi_bar - Pi(n) bounding any increase in kingmaker count."""
    n_arr = _as_finite_float_array(n, "n")
    py = _as_finite_float_array(pi_y, "pi_y")
    pp = _as_finite_float_array(pi_p, "pi_p")
    r_arr = _as_finite_float_array(r, "r")
    _require_gt(n_arr, 0.0, "n")
    _require_gt(py, 0.0, "pi_y")
    _require_gt(pp, 0.0, "pi_p")
    _require_ge(r_arr, 0.0, "r")
    _require_le(r_arr, 1.0, "r")
    u = 1.0 - r_arr
    D = py + u * pp
    return _scalar_or_array((D ** 2) * (u ** 2) * pp / (py * (n_arr * py + (u ** 2) * pp)))


def required_pilot_delta_closed_form(n, pi_y, pi_p, r) -> float:
    """Proposition 6(iii): Exact closed-form solution Delta*(n) to Pi(n; pi_p + Delta*) = Pi_bar(pi_p)."""
    nv = float(_as_finite_float_array(n, "n"))
    py = float(_as_finite_float_array(pi_y, "pi_y"))
    pp = float(_as_finite_float_array(pi_p, "pi_p"))
    rv = float(_as_finite_float_array(r, "r"))
    require(nv > 0.0 and py > 0.0 and pp > 0.0, "n, pi_y, and pi_p must be strictly positive.")
    require(0.0 <= rv < 1.0, f"Proposition 6 requires 0 <= r < 1, got r={rv}.")
    u = 1.0 - rv
    Pi_bar_0 = float(ceiling_precision(py, pp, rv))
    A = nv * (u ** 2)
    B = u * (2.0 * nv * py - u * Pi_bar_0)
    C = nv * py * (py - Pi_bar_0)
    disc = B ** 2 - 4.0 * A * C
    require(disc >= 0.0, f"Negative discriminant in required_pilot_delta_closed_form: {disc}")
    P_star = (-B + np.sqrt(disc)) / (2.0 * A)
    return float(P_star - pp)


def required_pilot_delta(n, pi_y, pi_p, r) -> float:
    """Proposition 6(iii): Numerical Brent root solver cross-checked against closed form."""
    root_cf = required_pilot_delta_closed_form(n, pi_y, pi_p, r)
    target = float(ceiling_precision(pi_y, pi_p, r))

    def obj(delta: float) -> float:
        return float(precision_valuation(n, pi_y, float(pi_p) + delta, r)) - target

    hi = max(1.0, float(pi_p), root_cf * 1.5)
    while obj(hi) < 0.0:
        hi *= 2.0
    root_num = float(optimize.brentq(obj, 0.0, hi, xtol=1e-14))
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
