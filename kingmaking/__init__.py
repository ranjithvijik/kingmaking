"""
kingmaking: Computational & Symbolic Replication and Extension Package
for "Kingmaking: How Venture Capitalists Pick Artificial Intelligence Winners"
by Marta Zava (SDA Bocconi School of Management, November 2026).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from typing import Any, Dict


class ValidationError(RuntimeError):
    """Raised when any mathematical, statistical, matrix, or configuration invariant fails.

    Unlike Python's built-in ``assert``, checks routed through :func:`require` execute
    unconditionally even under optimized bytecode execution (``python -O`` / ``PYTHONOPTIMIZE``).
    """


def require(condition: Any, message: str) -> None:
    """Enforces a scientific or structural invariant unconditionally (including under ``python -O``)."""
    if not bool(condition):
        raise ValidationError(message)


PAPER_BASELINE_PARAMS: Dict[str, Any] = {
    "alpha": 1.25,
    "rho": 0.20,
    "phi": 0.30,
    "n_ref": 100.0,
    "F_ref": 100.0,
    "pi_y": 0.25,
    "pi_p": 1.00,
    "r_risk": 0.00,
    "pilot_boost": 0.50,
    "M_candidates": 100,
    "m_funded": 5,
    "n_core": 10,
    # Section VII & Appendix D structural extension parameters
    "psi_pilot": 0.12,
    "lambda_race": 0.25,
    "sigma_V_scale": 650.0,
    "sigma_arch": 600.0,
    "delta_y_decay": 0.25,
    "eta_spawn": 0.14,
    "pi_y0_spawn": 0.15,
    "theta_cat_bias": 1.50,
    "alt_paradigm_edge": 0.35,
    "c_syndicate": 5.0,
    "gamma_syndicate": 0.70,
    "pi_exec_signal": 2.0,
    "funding_boost_sigma": 1.0,
    "core_bias_loading": 1.00,
    "periph_bias_loading": 0.15,
}

PAPER_DEFAULT_BOOTSTRAP_DRAWS: int = 2000
PAPER_DEFAULT_SEED: int = 2026


@dataclass(frozen=True)
class KingmakingConfig:
    """Immutable, domain-validated configuration for paper-replication or custom-scenario runs."""

    mode: str = "replicate"
    alpha: float = 1.25
    rho: float = 0.20
    phi: float = 0.30
    n_ref: float = 100.0
    F_ref: float = 100.0
    pi_y: float = 0.25
    pi_p: float = 1.00
    r_risk: float = 0.00
    pilot_boost: float = 0.50
    M_candidates: int = 100
    m_funded: int = 5
    n_core: int = 10
    psi_pilot: float = 0.12
    lambda_race: float = 0.25
    sigma_V_scale: float = 650.0
    sigma_arch: float = 600.0
    delta_y_decay: float = 0.25
    eta_spawn: float = 0.14
    pi_y0_spawn: float = 0.15
    theta_cat_bias: float = 1.50
    alt_paradigm_edge: float = 0.35
    c_syndicate: float = 5.0
    gamma_syndicate: float = 0.70
    pi_exec_signal: float = 2.0
    funding_boost_sigma: float = 1.0
    core_bias_loading: float = 1.00
    periph_bias_loading: float = 0.15
    bootstrap_draws: int = PAPER_DEFAULT_BOOTSTRAP_DRAWS
    seed: int = PAPER_DEFAULT_SEED

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validates types, finiteness, parameter domains, cross-field constraints, and mode rules."""
        require(
            isinstance(self.mode, str) and self.mode in ("replicate", "scenario"),
            f"Invalid mode {self.mode!r}; expected 'replicate' or 'scenario'.",
        )

        float_fields = (
            "alpha",
            "rho",
            "phi",
            "n_ref",
            "F_ref",
            "pi_y",
            "pi_p",
            "r_risk",
            "pilot_boost",
            "psi_pilot",
            "lambda_race",
            "sigma_V_scale",
            "sigma_arch",
            "delta_y_decay",
            "eta_spawn",
            "pi_y0_spawn",
            "theta_cat_bias",
            "alt_paradigm_edge",
            "c_syndicate",
            "gamma_syndicate",
            "pi_exec_signal",
            "funding_boost_sigma",
            "core_bias_loading",
            "periph_bias_loading",
        )
        for name in float_fields:
            val = getattr(self, name)
            require(
                isinstance(val, (int, float)) and not isinstance(val, bool),
                f"Parameter '{name}' must be a finite real number, got {val!r}.",
            )
            fval = float(val)
            require(math.isfinite(fval), f"Parameter '{name}' must be finite, got {val!r}.")
            object.__setattr__(self, name, fval)

        int_fields = ("M_candidates", "m_funded", "n_core", "bootstrap_draws", "seed")
        for name in int_fields:
            val = getattr(self, name)
            require(
                isinstance(val, int) and not isinstance(val, bool),
                f"Parameter '{name}' must be an integer, got {val!r}.",
            )

        # Core economic domain bounds and cross-field constraints
        require(self.alpha > 1.0, f"Pareto tail exponent alpha must satisfy alpha > 1, got {self.alpha}.")
        require(0.0 < self.rho < 1.0, f"Baseline correlation rho must satisfy 0 < rho < 1, got {self.rho}.")
        require(0.0 <= self.phi < 1.0, f"Core excess correlation phi must satisfy 0 <= phi < 1, got {self.phi}.")
        require(
            self.rho + self.phi < 1.0,
            f"Core correlation rho + phi must be strictly < 1 for positive definiteness, "
            f"got rho={self.rho} + phi={self.phi} = {self.rho + self.phi:.6g}.",
        )
        require(self.n_ref > 0.0, f"Reference headcount n_ref must be > 0, got {self.n_ref}.")
        require(self.F_ref > 0.0, f"Reference ticket size F_ref must be > 0, got {self.F_ref}.")
        require(self.pi_y > 0.0, f"Background precision pi_y must be > 0, got {self.pi_y}.")
        require(self.pi_p > 0.0, f"Private diligence precision pi_p must be > 0, got {self.pi_p}.")
        require(
            0.0 <= self.r_risk < 1.0,
            f"Next-round financing risk weight r_risk must satisfy 0 <= r_risk < 1, got {self.r_risk}.",
        )
        require(self.pilot_boost > 0.0, f"Fractional pilot boost pilot_boost must be > 0, got {self.pilot_boost}.")
        require(self.M_candidates >= 2, f"Candidate pool M_candidates must be >= 2, got {self.M_candidates}.")
        require(
            1 <= self.m_funded < self.M_candidates,
            f"Funded count m_funded must satisfy 1 <= m_funded < M_candidates ({self.M_candidates}), "
            f"got {self.m_funded}.",
        )
        require(self.n_core >= 1, f"Core allocator count n_core must be >= 1, got {self.n_core}.")

        # Extension structural domain bounds
        require(0.0 < self.psi_pilot < 1.0, f"Pilot cost fraction psi_pilot must lie in (0, 1), got {self.psi_pilot}.")
        require(self.lambda_race > 0.0, f"Preemption hazard lambda_race must be > 0, got {self.lambda_race}.")
        require(self.sigma_V_scale > 0.0, f"Payoff scale sigma_V_scale must be > 0, got {self.sigma_V_scale}.")
        require(self.sigma_arch > 0.0, f"Architectural volatility sigma_arch must be > 0, got {self.sigma_arch}.")
        require(
            0.0 < self.delta_y_decay < 1.0,
            f"Spawning obsolescence rate delta_y_decay must lie in (0, 1), got {self.delta_y_decay}.",
        )
        require(
            0.0 < self.eta_spawn < self.delta_y_decay,
            f"Spawning transmission eta_spawn must satisfy 0 < eta_spawn < delta_y_decay ({self.delta_y_decay}), "
            f"got {self.eta_spawn}.",
        )
        require(self.pi_y0_spawn > 0.0, f"Initial spawning precision pi_y0_spawn must be > 0, got {self.pi_y0_spawn}.")
        require(self.theta_cat_bias >= 0.0, f"Category bias theta_cat_bias must be >= 0, got {self.theta_cat_bias}.")
        require(
            self.alt_paradigm_edge >= 0.0,
            f"Alternative paradigm edge alt_paradigm_edge must be >= 0, got {self.alt_paradigm_edge}.",
        )
        require(self.c_syndicate > 0.0, f"Syndicate size c_syndicate must be > 0, got {self.c_syndicate}.")
        require(
            0.0 < self.gamma_syndicate <= 1.0,
            f"Syndicate deployment fraction gamma_syndicate must lie in (0, 1], got {self.gamma_syndicate}.",
        )
        require(
            self.pi_exec_signal > 0.0,
            f"Pilot architectural signal precision pi_exec_signal must be > 0, got {self.pi_exec_signal}.",
        )
        require(
            self.funding_boost_sigma >= 0.0,
            f"Ex-post compute boost funding_boost_sigma must be >= 0, got {self.funding_boost_sigma}.",
        )
        require(
            self.core_bias_loading >= 0.0 and self.periph_bias_loading >= 0.0,
            "Category bias loadings core_bias_loading and periph_bias_loading must be >= 0.",
        )

        # Simulation / RNG bounds (NumPy default_rng requires non-negative integer seed)
        require(
            self.bootstrap_draws >= 50,
            f"bootstrap_draws must be >= 50 for stable quantile estimation, got {self.bootstrap_draws}.",
        )
        require(
            0 <= self.seed <= (1 << 63) - 1,
            f"RNG seed must be a non-negative 63-bit integer (0 <= seed <= 2^63 - 1), got {self.seed}.",
        )

        # Immutable paper-replication guard
        if self.mode == "replicate":
            deviations = []
            for key, base_val in PAPER_BASELINE_PARAMS.items():
                cur_val = getattr(self, key)
                if isinstance(base_val, float):
                    if not math.isclose(cur_val, base_val, rel_tol=0.0, abs_tol=1e-12):
                        deviations.append(f"{key}={cur_val} (paper baseline: {base_val})")
                elif cur_val != base_val:
                    deviations.append(f"{key}={cur_val} (paper baseline: {base_val})")
            require(
                not deviations,
                "Non-baseline economic/structural parameters passed in immutable 'replicate' mode: "
                + ", ".join(deviations)
                + ". Pass '--mode scenario' (or mode='scenario') to run a custom parameter scenario.",
            )

    @property
    def is_paper_model_params(self) -> bool:
        """True iff all economic and structural parameters match Zava (2026) / Appendix D baseline."""
        for key, base_val in PAPER_BASELINE_PARAMS.items():
            cur_val = getattr(self, key)
            if isinstance(base_val, float):
                if not math.isclose(cur_val, base_val, rel_tol=0.0, abs_tol=1e-12):
                    return False
            elif cur_val != base_val:
                return False
        return True

    @property
    def is_exact_replication_seed(self) -> bool:
        """True iff seed and bootstrap_draws match the published replication defaults (2026, 2000)."""
        return self.seed == PAPER_DEFAULT_SEED and self.bootstrap_draws == PAPER_DEFAULT_BOOTSTRAP_DRAWS

    @property
    def is_paper_baseline(self) -> bool:
        """True iff all model parameters AND RNG seed / bootstrap count match paper defaults."""
        return self.is_paper_model_params and self.is_exact_replication_seed

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def fingerprint(self) -> str:
        """Deterministic 16-hex-char SHA-256 fingerprint of all active configuration fields."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def from_env_or_defaults(cls) -> "KingmakingConfig":
        raw = os.environ.get("KINGMAKING_CONFIG_JSON", "").strip()
        if not raw:
            return cls()

        def _reject_const(tok: str) -> Any:
            raise ValidationError(f"Non-RFC-8259 constant {tok!r} in KINGMAKING_CONFIG_JSON.")

        def _finite_float(num_str: str) -> float:
            val = float(num_str)
            require(math.isfinite(val), f"Overflowed float literal {num_str!r} in KINGMAKING_CONFIG_JSON.")
            return val

        try:
            data = json.loads(raw, parse_constant=_reject_const, parse_float=_finite_float)
        except json.JSONDecodeError as exc:
            raise ValidationError(f"Malformed KINGMAKING_CONFIG_JSON environment payload: {exc}") from exc
        require(isinstance(data, dict), "KINGMAKING_CONFIG_JSON must decode to a JSON object.")
        unknown = sorted(set(data.keys()) - set(cls.__dataclass_fields__.keys()))
        require(not unknown, f"Unknown configuration fields in KINGMAKING_CONFIG_JSON: {unknown}")
        return cls(**data)
