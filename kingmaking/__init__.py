"""
kingmaking: Computational & Symbolic Replication and Extension Package
for "Kingmaking: How Venture Capitalists Pick Artificial Intelligence Winners"
by Marta Zava (SDA Bocconi School of Management, November 2026).
"""

from dataclasses import asdict, dataclass
import json
import os


@dataclass
class KingmakingConfig:
    """Parameterized configuration for CLI and programmatic model runs."""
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

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_env_or_defaults(cls) -> "KingmakingConfig":
        raw = os.environ.get("KINGMAKING_CONFIG_JSON", "").strip()
        if not raw:
            return cls()
        data = json.loads(raw)
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)
