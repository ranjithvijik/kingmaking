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
from scipy import integrate, optimize, stats

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - POSIX systems
    msvcrt = None  # type: ignore[assignment]

from kingmaking import KingmakingConfig, ValidationError, require
from kingmaking.quadrature import exact_lambda_mM

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
RESULTS_JSON_PATH = os.path.join(OUTPUT_DIR, "replication_results.json")
BUILD_LOCK_FILENAME = ".kingmaking_build.lock"


def _scalar_or_array(res: np.ndarray):
    """Returns a finite Python float for 0-D broadcast results, otherwise a finite NumPy ndarray."""
    arr = np.asarray(res, dtype=float)
    require(
        bool(np.all(np.isfinite(arr))),
        "Analytical evaluation overflowed or produced a non-finite IEEE-754 float64 value.",
    )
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


@contextmanager
def stage_execution_guard(output_dir: str = OUTPUT_DIR) -> Iterator[None]:
    """Protects standalone stage executions with the whole-build lock while allowing orchestrated children."""
    if os.environ.get("KINGMAKING_BUILD_LOCK_HELD", "").strip():
        yield
        return
    lock_path = os.path.join(output_dir, BUILD_LOCK_FILENAME)
    with advisory_file_lock(lock_path, blocking=False):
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
        if obj.ndim == 0:
            return normalize_for_strict_json(obj.item(), path=path)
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


def _parse_finite_json_float(num_str: str) -> float:
    val = float(num_str)
    require(
        math.isfinite(val),
        f"JSON numeric literal {num_str!r} overflowed IEEE-754 float64 to non-finite value {val!r}.",
    )
    return val


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict:
    out: dict = {}
    for k, v in pairs:
        require(k not in out, f"Duplicate JSON object key {k!r} encountered while loading manifest.")
        out[k] = v
    return out


def strict_json_loads(raw_text: str, source_label: str = "json") -> Any:
    """Parses strict RFC-8259 JSON rejecting NaN/Infinity tokens, overflowed floats (1e999), and duplicate keys."""
    try:
        parsed = json.loads(
            raw_text,
            parse_constant=_reject_nonstandard_json_constant,
            parse_float=_parse_finite_json_float,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Corrupt JSON in {source_label}: {exc}") from exc
    return normalize_for_strict_json(parsed, path=source_label)


def load_results_manifest(json_path: str = RESULTS_JSON_PATH) -> dict:
    """Loads and validates the structured JSON manifest, failing on corruption, duplicates, or non-finite values."""
    require(os.path.isfile(json_path), f"Results manifest not found at {json_path}.")
    with open(json_path, "r", encoding="utf-8") as f:
        raw_text = f.read()
    data = strict_json_loads(raw_text, source_label=json_path)
    require(isinstance(data, dict), f"Results manifest {json_path} root must be a JSON object.")
    return data


def save_results_manifest(
    payload: dict,
    json_path: str = RESULTS_JSON_PATH,
    expected_config: Optional[KingmakingConfig] = None,
    allow_config_replace: bool = False,
) -> None:
    """Atomically merges structured stage outputs into replication_results.json as strict RFC-8259 JSON.

    Acquires an exclusive advisory lockfile (POSIX ``fcntl`` / Windows ``msvcrt``), enforces matching
    ``config_fingerprint`` and ``run_id`` across merged stages so standalone runs under different
    scenarios cannot silently produce mixed-configuration manifests, validates finiteness across both
    existing and incoming values, writes via ``os.fsync``, and atomically swaps via ``os.replace``.
    """
    require(isinstance(payload, dict), "Manifest payload must be a dictionary.")
    clean_payload = normalize_for_strict_json(payload, path="payload")

    is_default_manifest = os.path.abspath(json_path) == os.path.abspath(RESULTS_JSON_PATH)
    incoming_fp: Optional[str] = None
    if expected_config is not None:
        incoming_fp = expected_config.fingerprint
    elif isinstance(clean_payload.get("config_fingerprint"), str):
        incoming_fp = str(clean_payload["config_fingerprint"])
    elif isinstance(clean_payload.get("active_config"), dict):
        incoming_fp = KingmakingConfig(**clean_payload["active_config"]).fingerprint
    elif is_default_manifest:
        incoming_fp = KingmakingConfig.from_env_or_defaults().fingerprint

    if "run_id" in clean_payload and clean_payload["run_id"]:
        incoming_run_id = str(clean_payload["run_id"]).strip()
    elif is_default_manifest:
        incoming_run_id = os.environ.get("KINGMAKING_RUN_ID", "").strip()
    else:
        incoming_run_id = ""

    target_dir = os.path.dirname(os.path.abspath(json_path))
    os.makedirs(target_dir, exist_ok=True)
    lock_path = f"{json_path}.lock"

    with advisory_file_lock(lock_path, blocking=True):
        existing: dict = {}
        if os.path.isfile(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                raw_existing = f.read()
            loaded = strict_json_loads(raw_existing, source_label=json_path)
            require(
                isinstance(loaded, dict),
                f"Existing manifest at {json_path} must contain a JSON object, got {type(loaded).__name__}.",
            )
            existing = loaded

        existing_fp = existing.get("config_fingerprint")
        if existing_fp is None and isinstance(existing.get("active_config"), dict):
            existing_fp = KingmakingConfig(**existing["active_config"]).fingerprint

        if not allow_config_replace and existing_fp and incoming_fp and existing_fp != incoming_fp:
            raise ValidationError(
                f"Refusing to merge stage results with config_fingerprint={incoming_fp!r} into existing "
                f"manifest with config_fingerprint={existing_fp!r} ({json_path}). Run 'python3 main.py' "
                "for a clean consistent scenario build."
            )

        existing_run_id = str(existing.get("run_id") or "").strip()
        if not allow_config_replace and existing_run_id and incoming_run_id and existing_run_id != incoming_run_id:
            raise ValidationError(
                f"Refusing to merge stage results from run_id={incoming_run_id!r} into existing manifest "
                f"from run_id={existing_run_id!r} ({json_path})."
            )

        merged = dict(existing)
        merged.update(clean_payload)
        if incoming_fp is not None:
            merged["config_fingerprint"] = incoming_fp
        if incoming_run_id:
            merged["run_id"] = incoming_run_id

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
    """Proposition 2, Equation (5): r(Pi) = sqrt(sigma_q^2 Pi / (1 + sigma_q^2 Pi)).

    Evaluated via overflow-free algebraic scaling across the entire IEEE-754 float64 range.
    """
    Pi_arr = _as_finite_float_array(Pi, "Pi")
    sig_arr = _as_finite_float_array(sigma_q, "sigma_q")
    _require_ge(Pi_arr, 0.0, "Pi")
    _require_gt(sig_arr, 0.0, "sigma_q")
    x = sig_arr * np.sqrt(Pi_arr)
    small_x = np.where(x <= 1.0, x, 1.0)
    large_x = np.where(x > 1.0, x, 1.0)
    inv_x = 1.0 / large_x
    res = np.where(
        x <= 1.0,
        small_x / np.sqrt(1.0 + small_x * small_x),
        1.0 / np.sqrt(1.0 + inv_x * inv_x),
    )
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


_GH64_X, _GH64_W = np.polynomial.hermite.hermgauss(64)
_GH64_Z = math.sqrt(2.0) * _GH64_X
_GH64_PROB = _GH64_W / math.sqrt(math.pi)


def discrete_concave_envelope_neff(mean_n: float, rho: float) -> float:
    """
    Exact tight discrete upper concave envelope B_d(lambda, rho) = sup_{N in Z_{>=0}, E[N]=lambda} E[n_eff(N, rho)].
    Since f(0) = 0 and f(k) = k / (1 + (k - 1)*rho) for integer k >= 1 has strictly decreasing increments
    f(k + 1) - f(k), the tight discrete upper bound at mean lambda = j + q (j = floor(lambda), q in [0, 1))
    is the adjacent-integer linear interpolant (1 - q)*f(j) + q*f(j + 1), attained by the two-point
    distribution supported on {j, j + 1}.
    """
    lam = float(_as_finite_float_array(mean_n, "mean_n"))
    rv = float(_as_finite_float_array(rho, "rho"))
    require(lam >= 0.0, f"mean_n must be >= 0, got {lam}.")
    require(0.0 <= rv <= 1.0, f"rho must lie in [0, 1], got {rv}.")
    if lam == 0.0 or rv == 0.0:
        return lam
    if lam < 1.0:
        return lam
    if lam >= 1e15:
        return float(effective_judgments(lam, rv))
    j_f = math.floor(lam)
    q_f = lam - j_f
    fj = j_f / (1.0 + (j_f - 1.0) * rv)
    fjp1 = (j_f + 1.0) / (1.0 + j_f * rv)
    return float((1.0 - q_f) * fj + q_f * fjp1)


def _geometric_pgf_s_edges(scales: tuple[float, ...], s_max: float = 80.0) -> list[float]:
    """
    Constructs a gap-free geometric quadrature mesh in s in [0, s_max] anchored at the smallest
    characteristic decay scale of the scaled PGF integrand, preventing cross-decade precision loss
    for extreme means (e.g. mean_n = 10^12).
    """
    pos_scales = [sc for sc in scales if sc > 0.0 and math.isfinite(sc)]
    min_sc = min(pos_scales) if pos_scales else 1.0
    pts_set: set[float] = {sc for sc in pos_scales if 0.0 < sc < s_max}
    cur = max(1e-300, min(min_sc * 0.25, 1e-6))
    while cur < s_max:
        pts_set.add(cur)
        cur *= 4.0
    return [0.0] + sorted(pts_set) + [s_max]


def poisson_stochastic_neff(mean_n: float, rho: float) -> dict:
    """
    Evaluates expected effective judgments E_{N ~ Poisson(mean_n)}[n_eff(N, rho)]
    with n_eff(0, rho) = 0, quantifying both:
      - the tight discrete Jensen gap relative to B_d(mean_n, rho) = (1 - q)*f(j) + q*f(j + 1)
        (where j = floor(mean_n), q = mean_n - j), and
      - the gap relative to the continuum plug-in upper bound min(mean_n, n_eff(mean_n, rho)),
    together with Pr(N = 0) = exp(-mean_n).
    """
    lam = float(_as_finite_float_array(mean_n, "mean_n"))
    rv = float(_as_finite_float_array(rho, "rho"))
    require(lam > 0.0, f"mean_n must be > 0, got {lam}.")
    require(0.0 <= rv <= 1.0, f"rho must lie in [0, 1], got {rv}.")

    continuum_plugin = float(effective_judgments(lam, rv))
    plugin = lam if lam < 1.0 else continuum_plugin
    disc_env = discrete_concave_envelope_neff(lam, rv)
    prob_zero = float(math.exp(-lam))
    prob_ge1 = float(-math.expm1(-lam))

    if rv == 0.0:
        exp_neff = lam
        disc_jensen_rel = 0.0
        plugin_jensen_rel = 0.0
        if lam < 1e-3:
            term = 1.0
            pge1_over_lam_exp = 1.0
            for k_int in range(2, 35):
                term *= lam / float(k_int)
                pge1_over_lam_exp += term
                if term < 1e-18 * pge1_over_lam_exp:
                    break
            cond_neff_ge1 = float(max(1.0, math.exp(lam) / pge1_over_lam_exp))
        else:
            cond_neff_ge1 = float(lam / prob_ge1) if prob_ge1 > 0.0 else 1.0
    elif rv == 1.0:
        if lam < 1e-3:
            ratio_k = math.exp(-lam)
            pge1_over_lam = ratio_k
            deficit_over_lam = 0.0
            for k_int in range(2, 35):
                kf = float(k_int)
                ratio_k *= lam / kf
                pge1_over_lam += ratio_k
                deficit_over_lam += ratio_k * (kf - 1.0)
                if ratio_k * kf < 1e-18 * max(deficit_over_lam, 1e-300):
                    break
            exp_neff = float(lam * pge1_over_lam)
            disc_jensen_rel = float(max(0.0, deficit_over_lam))
            plugin_jensen_rel = disc_jensen_rel
        else:
            exp_neff = prob_ge1
            disc_jensen_rel = float(max(0.0, (disc_env - exp_neff) / disc_env))
            plugin_jensen_rel = float(max(0.0, (plugin - exp_neff) / plugin))
        cond_neff_ge1 = 1.0
    elif lam < 1e-3:
        # Exact underflow-free ratio series ratio_k = Pr(N=k) / lam down to lam ~ 1e-300
        ratio_k = math.exp(-lam)
        neff_over_lam = ratio_k
        pge1_over_lam = ratio_k
        deficit_over_lam = 0.0
        for k_int in range(2, 40):
            kf = float(k_int)
            ratio_k *= lam / kf
            pge1_over_lam += ratio_k
            neff_k = kf / (1.0 + (kf - 1.0) * rv)
            neff_over_lam += ratio_k * neff_k
            deficit_over_lam += ratio_k * (kf * (kf - 1.0) * rv / (1.0 + (kf - 1.0) * rv))
            if ratio_k * kf < 1e-18 * neff_over_lam:
                break
        exp_neff = float(lam * neff_over_lam)
        cond_neff_ge1 = float(max(1.0, neff_over_lam / pge1_over_lam))
        disc_jensen_rel = float(max(0.0, deficit_over_lam))
        plugin_jensen_rel = disc_jensen_rel
    elif lam <= 1500.0:
        k_max = max(64, int(math.ceil(lam + 16.0 * math.sqrt(lam) + 40.0)))
        ks = np.arange(1, k_max + 1, dtype=float)
        pmf = stats.poisson.pmf(ks, mu=lam)
        neff_k = ks / (1.0 + (ks - 1.0) * rv)
        exp_neff = float(np.sum(pmf * neff_k))
        cond_neff_ge1 = float(exp_neff / prob_ge1) if prob_ge1 > 0.0 else 1.0
        disc_jensen_rel = float(max(0.0, (disc_env - exp_neff) / disc_env))
        plugin_jensen_rel = float(max(0.0, (plugin - exp_neff) / plugin))
    else:
        # Exact O(1)-memory PGF integral E[n_eff(N)] / lam = int_0^inf exp(-s + lam * expm1(-rho * s)) ds
        def _pois_integrand_scaled(s: float) -> float:
            lv = -s + lam * math.expm1(-rv * s)
            return math.exp(lv) if lv > -745.0 else 0.0

        s_scale = 1.0 / (1.0 + lam * rv)
        edges = _geometric_pgf_s_edges((s_scale,), s_max=80.0)
        val_scaled = sum(
            integrate.quad(_pois_integrand_scaled, a, b, epsabs=0.0, epsrel=1e-13, limit=200)[0]
            for a, b in zip(edges[:-1], edges[1:])
        )
        exp_neff = float(lam * val_scaled)
        cond_neff_ge1 = float(exp_neff / prob_ge1) if prob_ge1 > 0.0 else 1.0
        disc_jensen_rel = float(max(0.0, (disc_env - exp_neff) / disc_env))
        plugin_jensen_rel = float(max(0.0, (plugin - exp_neff) / plugin))

    require(
        cond_neff_ge1 >= 1.0 - 1e-12,
        f"Conditional expectation E[n_eff | N>=1]={cond_neff_ge1} cannot be below n_eff(1)=1.0.",
    )
    require(
        exp_neff <= disc_env * (1.0 + 1e-12) + 1e-300,
        f"Discrete Jensen inequality violated in poisson_stochastic_neff: E[n_eff]={exp_neff} > B_d={disc_env}.",
    )
    require(
        exp_neff <= cond_neff_ge1 * (1.0 + 1e-12),
        f"Conditional expectation E[n_eff | N>=1]={cond_neff_ge1} must be >= unconditional E[n_eff]={exp_neff}.",
    )
    return {
        "mean_n": lam,
        "prob_zero_allocators": prob_zero,
        "prob_zero_allocators_pct": prob_zero * 100.0,
        "plugin_neff": plugin,
        "discrete_concave_envelope_neff": disc_env,
        "continuum_extrapolated_neff": continuum_plugin,
        "poisson_expected_neff": exp_neff,
        "poisson_conditional_neff_ge1": cond_neff_ge1,
        "jensen_reduction_pct": disc_jensen_rel * 100.0,
        "discrete_jensen_reduction_pct": disc_jensen_rel * 100.0,
        "plugin_upper_bound_reduction_pct": plugin_jensen_rel * 100.0,
        "conditional_reduction_pct": (
            float((1.0 - cond_neff_ge1 / plugin) * 100.0) if lam >= 1.0 else None
        ),
    }


def negative_binomial_stochastic_neff(
    mean_n: float,
    rho: float,
    dispersion_r: float = 2.0,
) -> dict:
    """
    Evaluates overdispersed expected effective judgments E_{N ~ NegBin(r_disp, p)}[n_eff(N, rho)]
    with mean E[N] = mean_n and variance Var(N) = mean_n + mean_n^2 / r_disp > mean_n
    (representing correlated investor liquidity / synchronized fundraising cycles), where
    Pr(N = 0) = (r_disp / (r_disp + mean_n))^r_disp > exp(-mean_n).

    Uses exact boundary identities at rho in {0, 1}, an underflow-free normalized ratio series
    for tiny means, and an exact scaled probability-generating-function (PGF) integral
    E[n_eff(N)] = int_0^1 G'(x^rho) dx (via x = exp(-s) on a gap-free geometric s-mesh) across
    all remaining (mean_n, rho, r_disp), reporting both the tight discrete Jensen gap against
    B_d(mean_n, rho) = (1 - q)*f(j) + q*f(j + 1) and the continuum plug-in upper-bound gap.
    """
    lam = float(_as_finite_float_array(mean_n, "mean_n"))
    rv = float(_as_finite_float_array(rho, "rho"))
    r_disp = float(_as_finite_float_array(dispersion_r, "dispersion_r"))
    require(lam > 0.0, f"mean_n must be > 0, got {lam}.")
    require(0.0 <= rv <= 1.0, f"rho must lie in [0, 1], got {rv}.")
    require(r_disp > 0.0, f"dispersion_r must be > 0, got {r_disp}.")

    continuum_plugin = float(effective_judgments(lam, rv))
    plugin = lam if lam < 1.0 else continuum_plugin
    disc_env = discrete_concave_envelope_neff(lam, rv)

    lam_over_r = lam / r_disp
    if lam_over_r > 1e8:
        log_p0 = -r_disp * (math.log(lam_over_r) + math.log1p(1.0 / lam_over_r))
    else:
        log_p0 = -r_disp * math.log1p(lam_over_r)
    prob_zero = float(math.exp(log_p0))
    prob_ge1 = float(-math.expm1(log_p0))
    var_nb = lam * (1.0 + lam_over_r)

    if rv == 0.0:
        exp_neff = lam
        disc_jensen_rel = 0.0
        plugin_jensen_rel = 0.0
        if lam < 1e-4 and lam_over_r < 1e-2:
            q_fail = lam / (r_disp + lam)
            ratio_k = math.exp(-(r_disp + 1.0) * math.log1p(lam_over_r))
            pge1_over_lam = ratio_k
            for k_int in range(2, 60):
                kf = float(k_int)
                ratio_k *= ((kf - 1.0 + r_disp) / kf) * q_fail
                pge1_over_lam += ratio_k
                if ratio_k < 1e-18 * pge1_over_lam:
                    break
            cond_neff_ge1 = float(max(1.0, 1.0 / pge1_over_lam))
        else:
            cond_neff_ge1 = float(lam / prob_ge1) if prob_ge1 > 0.0 else 1.0
    elif rv == 1.0:
        if lam < 1e-4 and lam_over_r < 1e-2:
            q_fail = lam / (r_disp + lam)
            ratio_k = math.exp(-(r_disp + 1.0) * math.log1p(lam_over_r))
            pge1_over_lam = ratio_k
            deficit_over_lam = 0.0
            for k_int in range(2, 60):
                kf = float(k_int)
                ratio_k *= ((kf - 1.0 + r_disp) / kf) * q_fail
                pge1_over_lam += ratio_k
                deficit_over_lam += ratio_k * (kf - 1.0)
                if ratio_k * kf < 1e-18 * max(deficit_over_lam, 1e-300):
                    break
            exp_neff = float(lam * pge1_over_lam)
            disc_jensen_rel = float(max(0.0, deficit_over_lam))
            plugin_jensen_rel = disc_jensen_rel
        else:
            exp_neff = prob_ge1
            disc_jensen_rel = float(max(0.0, (disc_env - exp_neff) / disc_env))
            plugin_jensen_rel = float(max(0.0, (plugin - exp_neff) / plugin))
        cond_neff_ge1 = 1.0
    elif lam < 1e-3 and (lam * (1.0 + 1.0 / r_disp)) < 1e-2:
        q_fail = lam / (r_disp + lam)
        ratio_k = math.exp(-(r_disp + 1.0) * math.log1p(lam_over_r))
        neff_over_lam = ratio_k
        pge1_over_lam = ratio_k
        deficit_over_lam = 0.0
        for k_int in range(2, 60):
            kf = float(k_int)
            ratio_k *= ((kf - 1.0 + r_disp) / kf) * q_fail
            pge1_over_lam += ratio_k
            neff_k = kf / (1.0 + (kf - 1.0) * rv)
            neff_over_lam += ratio_k * neff_k
            deficit_over_lam += ratio_k * (kf * (kf - 1.0) * rv / (1.0 + (kf - 1.0) * rv))
            if ratio_k * kf < 1e-18 * neff_over_lam:
                break
        exp_neff = float(lam * neff_over_lam)
        cond_neff_ge1 = float(max(1.0, neff_over_lam / pge1_over_lam))
        disc_jensen_rel = float(max(0.0, deficit_over_lam))
        plugin_jensen_rel = disc_jensen_rel
    else:
        r_plus_1 = r_disp + 1.0

        def _nb_integrand_scaled(s: float) -> float:
            one_minus_t = -math.expm1(-rv * s)
            x_val = lam_over_r * one_minus_t
            if x_val > 1e8:
                lg = math.log(x_val) + math.log1p(1.0 / x_val)
            else:
                lg = math.log1p(x_val)
            lv = -s - r_plus_1 * lg
            return math.exp(lv) if lv > -745.0 else 0.0

        s_scale1 = 1.0 / (1.0 + lam * rv)
        s_scale2 = r_disp / max(lam * rv, 1e-300)
        edges = _geometric_pgf_s_edges((s_scale1, s_scale2), s_max=80.0)
        val_scaled = sum(
            integrate.quad(_nb_integrand_scaled, a, b, epsabs=0.0, epsrel=1e-13, limit=200)[0]
            for a, b in zip(edges[:-1], edges[1:])
        )
        exp_neff = float(lam * val_scaled)
        cond_neff_ge1 = float(exp_neff / prob_ge1) if prob_ge1 > 0.0 else 1.0
        if lam < 1.0:
            disc_jensen_rel = float(max(0.0, 1.0 - val_scaled))
            plugin_jensen_rel = disc_jensen_rel
        else:
            disc_jensen_rel = float(max(0.0, (disc_env - exp_neff) / disc_env))
            plugin_jensen_rel = float(max(0.0, (plugin - exp_neff) / plugin))

    require(
        cond_neff_ge1 >= 1.0 - 1e-11,
        f"NegBin conditional expectation E[n_eff | N>=1]={cond_neff_ge1} cannot be below 1.0.",
    )
    require(
        exp_neff <= disc_env * (1.0 + 1e-11) + 1e-300,
        f"Discrete Jensen inequality violated in negative_binomial_stochastic_neff: {exp_neff} > {disc_env}.",
    )
    return {
        "mean_n": lam,
        "dispersion_r": r_disp,
        "variance_n": var_nb,
        "variance_to_mean_ratio": 1.0 + lam_over_r,
        "prob_zero_allocators": prob_zero,
        "prob_zero_allocators_pct": prob_zero * 100.0,
        "plugin_neff": plugin,
        "discrete_concave_envelope_neff": disc_env,
        "continuum_extrapolated_neff": continuum_plugin,
        "negbin_expected_neff": float(exp_neff),
        "negbin_conditional_neff_ge1": cond_neff_ge1,
        "jensen_reduction_pct": disc_jensen_rel * 100.0,
        "discrete_jensen_reduction_pct": disc_jensen_rel * 100.0,
        "plugin_upper_bound_reduction_pct": plugin_jensen_rel * 100.0,
    }


def compare_moment_matched_availability_models(
    mean_n: float,
    rho: float,
    dispersion_r: float = 2.0,
) -> dict:
    """
    Evaluates four distinct mixed-Poisson overdispersed investor-availability distributions
    sharing identical first and second moments E[N] = mean_n and Var(N) = mean_n + mean_n^2 / r_disp:
      1. Lognormal-mixed Poisson: Lambda ~ Lognormal(mu_L, sigma_L^2), sigma_L^2 = ln(1 + 1/r_disp).
      2. Negative binomial (Gamma-mixed Poisson): Lambda ~ Gamma(r_disp, mean_n / r_disp).
      3. Two positive availability states: Lambda in {Lambda_L, Lambda_H} subset (0, inf).
      4. Shutdown or active state (Zero-inflated Poisson): Lambda = 0 w.p. 1/(r_disp + 1),
         Lambda = mean_n*(r_disp + 1)/r_disp w.p. r_disp/(r_disp + 1).
    Quantifies distributional sensitivity of Pr(N = 0) and E[n_eff(N)] beyond the first two moments.
    """
    lam = float(_as_finite_float_array(mean_n, "mean_n"))
    rv = float(_as_finite_float_array(rho, "rho"))
    r_disp = float(_as_finite_float_array(dispersion_r, "dispersion_r"))
    require(lam > 0.0, f"mean_n must be > 0, got {lam}.")
    require(0.0 <= rv <= 1.0, f"rho must lie in [0, 1], got {rv}.")
    require(r_disp > 0.0, f"dispersion_r must be > 0, got {r_disp}.")

    target_var = lam * (1.0 + lam / r_disp)
    disc_env = discrete_concave_envelope_neff(lam, rv)

    # 1. Lognormal-mixed Poisson via 64-node Gauss-Hermite quadrature
    sig2_ln = math.log1p(1.0 / r_disp)
    sig_ln = math.sqrt(sig2_ln)
    mu_ln = math.log(lam) - 0.5 * sig2_ln
    lam_nodes = np.exp(mu_ln + sig_ln * _GH64_Z)
    p0_ln = float(np.sum(_GH64_PROB * np.exp(-lam_nodes)))
    neff_ln = float(
        sum(
            float(w_q) * poisson_stochastic_neff(float(l_q), rv)["poisson_expected_neff"]
            for w_q, l_q in zip(_GH64_PROB, lam_nodes)
        )
    )
    cond_ln = float(neff_ln / (1.0 - p0_ln)) if p0_ln < 1.0 else 1.0

    # 2. Negative Binomial (Gamma-mixed Poisson)
    nb_res = negative_binomial_stochastic_neff(lam, rv, dispersion_r=r_disp)
    p0_nb = float(nb_res["prob_zero_allocators"])
    neff_nb = float(nb_res["negbin_expected_neff"])
    cond_nb = float(nb_res["negbin_conditional_neff_ge1"])

    # 3. Two positive availability states (equal weights when r_disp > 1; positive asymmetric when r_disp <= 1)
    if r_disp > 1.0:
        p_low, p_high = 0.5, 0.5
        lam_low = lam * (1.0 - 1.0 / math.sqrt(r_disp))
        lam_high = lam * (1.0 + 1.0 / math.sqrt(r_disp))
    else:
        lam_low = 0.5 * lam
        lam_high = lam * (1.0 + 2.0 / r_disp)
        p_high = r_disp / (r_disp + 4.0)
        p_low = 4.0 / (r_disp + 4.0)
    pois_low = poisson_stochastic_neff(lam_low, rv)
    pois_high = poisson_stochastic_neff(lam_high, rv)
    p0_two_pos = float(p_low * pois_low["prob_zero_allocators"] + p_high * pois_high["prob_zero_allocators"])
    neff_two_pos = float(p_low * pois_low["poisson_expected_neff"] + p_high * pois_high["poisson_expected_neff"])
    cond_two_pos = float(neff_two_pos / (1.0 - p0_two_pos)) if p0_two_pos < 1.0 else 1.0

    # 4. Shutdown or active state (Zero-inflated Poisson)
    p_active = r_disp / (r_disp + 1.0)
    lam_active = lam * (r_disp + 1.0) / r_disp
    pois_act = poisson_stochastic_neff(lam_active, rv)
    p0_zip = float((1.0 - p_active) + p_active * pois_act["prob_zero_allocators"])
    neff_zip = float(p_active * pois_act["poisson_expected_neff"])
    cond_zip = float(neff_zip / (1.0 - p0_zip)) if p0_zip < 1.0 else 1.0

    models = []
    for key_m, label_m, p0_m, ne_m, cn_m in (
        ("lognormal_mixed_poisson", "Lognormal-mixed Poisson", p0_ln, neff_ln, cond_ln),
        ("negative_binomial", "Negative binomial (Gamma-mixed)", p0_nb, neff_nb, cond_nb),
        ("two_positive_states", "Two positive availability states", p0_two_pos, neff_two_pos, cond_two_pos),
        ("shutdown_or_active_zip", "Shutdown or active state (ZIP)", p0_zip, neff_zip, cond_zip),
    ):
        models.append({
            "model_key": key_m,
            "model_label": label_m,
            "mean_n": lam,
            "variance_n": target_var,
            "prob_zero_allocators_pct": p0_m * 100.0,
            "expected_neff": ne_m,
            "conditional_neff_ge1": cn_m,
            "discrete_jensen_reduction_pct": float(max(0.0, (disc_env - ne_m) / disc_env) * 100.0) if disc_env > 0.0 else 0.0,
        })

    p0_vals = [m["prob_zero_allocators_pct"] for m in models]
    ne_vals = [m["expected_neff"] for m in models]
    return {
        "mean_n": lam,
        "variance_n": target_var,
        "dispersion_r": r_disp,
        "discrete_concave_envelope_neff": disc_env,
        "models": models,
        "prob_zero_range_pct": [float(min(p0_vals)), float(max(p0_vals))],
        "prob_zero_spread_pp": float(max(p0_vals) - min(p0_vals)),
        "expected_neff_range": [float(min(ne_vals)), float(max(ne_vals))],
    }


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
    scale = np.maximum(py, pp)
    py_s = py / scale
    pp_s = pp / scale
    res = py_s / (py_s + (u ** 2) * pp_s)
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

        alpha_label = f"{alpha:.2f}" if abs(alpha - round(alpha, 2)) <= 1e-9 else f"{alpha:.12g}"
        rows.append({
            "alpha": alpha_label,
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
