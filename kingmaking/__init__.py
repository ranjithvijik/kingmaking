"""
kingmaking: Computational & Symbolic Replication and Extension Package
for "Kingmaking: How Venture Capitalists Pick Artificial Intelligence Winners"
by Marta Zava (SDA Bocconi School of Management, November 2026).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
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
}


@dataclass
class KingmakingConfig:
    """Validated configuration for immutable paper-replication or custom-scenario runs."""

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
    bootstrap_draws: int = 2000
    seed: int = 2026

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
        )
        for name in float_fields:
            val = getattr(self, name)
            require(
                isinstance(val, (int, float)) and not isinstance(val, bool),
                f"Parameter '{name}' must be a finite real number, got {val!r}.",
            )
            fval = float(val)
            require(math.isfinite(fval), f"Parameter '{name}' must be finite, got {val!r}.")
            setattr(self, name, fval)

        int_fields = ("M_candidates", "m_funded", "n_core", "bootstrap_draws", "seed")
        for name in int_fields:
            val = getattr(self, name)
            require(
                isinstance(val, int) and not isinstance(val, bool),
                f"Parameter '{name}' must be an integer, got {val!r}.",
            )

        # Domain bounds and cross-field constraints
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
        require(self.pilot_boost > 0.0, f"Pilot precision boost pilot_boost must be > 0, got {self.pilot_boost}.")
        require(self.M_candidates >= 2, f"Candidate pool M_candidates must be >= 2, got {self.M_candidates}.")
        require(
            1 <= self.m_funded < self.M_candidates,
            f"Funded count m_funded must satisfy 1 <= m_funded < M_candidates ({self.M_candidates}), "
            f"got {self.m_funded}.",
        )
        require(self.n_core >= 1, f"Core allocator count n_core must be >= 1, got {self.n_core}.")
        require(
            self.bootstrap_draws >= 50,
            f"bootstrap_draws must be >= 50 for stable quantile estimation, got {self.bootstrap_draws}.",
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
                "Non-baseline economic parameters passed in immutable 'replicate' mode: "
                + ", ".join(deviations)
                + ". Pass '--mode scenario' (or mode='scenario') to run a custom parameter scenario.",
            )

    @property
    def is_paper_baseline(self) -> bool:
        for key, base_val in PAPER_BASELINE_PARAMS.items():
            cur_val = getattr(self, key)
            if isinstance(base_val, float):
                if not math.isclose(cur_val, base_val, rel_tol=0.0, abs_tol=1e-12):
                    return False
            elif cur_val != base_val:
                return False
        return True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_env_or_defaults(cls) -> "KingmakingConfig":
        raw = os.environ.get("KINGMAKING_CONFIG_JSON", "").strip()
        if not raw:
            return cls()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValidationError(f"Malformed KINGMAKING_CONFIG_JSON environment payload: {exc}") from exc
        require(isinstance(data, dict), "KINGMAKING_CONFIG_JSON must decode to a JSON object.")
        unknown = sorted(set(data.keys()) - set(cls.__dataclass_fields__.keys()))
        require(not unknown, f"Unknown configuration fields in KINGMAKING_CONFIG_JSON: {unknown}")
        return cls(**data)
