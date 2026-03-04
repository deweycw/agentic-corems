"""Uncertainty partition scoring models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ScoringConfig:
    """Tunable weights and thresholds for uncertainty scoring."""

    intrinsic_weights: dict[str, float] = field(default_factory=lambda: {
        "database_completeness": 0.3,
        "chemical_plausibility": 0.4,
        "ion_type_ambiguity": 0.3,
    })

    error_entangled_weights: dict[str, float] = field(default_factory=lambda: {
        "mass_window": 0.3,
        "intensity_tolerance": 0.2,
        "isobaric_ambiguity": 0.3,
        "detection_limit": 0.2,
    })

    sn_threshold: float = 3.0


@dataclass
class IntrinsicUncertaintyScore:
    """Intrinsic uncertainty: the formula itself may be wrong."""

    database_completeness: float = 0.0
    chemical_plausibility: float = 0.0
    ion_type_ambiguity: float = 0.0

    def score(self, config: Optional[ScoringConfig] = None) -> float:
        """Weighted sum in [0, 1]."""
        cfg = config or ScoringConfig()
        w = cfg.intrinsic_weights
        raw = (
            w["database_completeness"] * self.database_completeness
            + w["chemical_plausibility"] * self.chemical_plausibility
            + w["ion_type_ambiguity"] * self.ion_type_ambiguity
        )
        return max(0.0, min(1.0, raw))


@dataclass
class ErrorEntangledUncertaintyScore:
    """Error-entangled uncertainty: analytical noise obscures a correct assignment."""

    mass_window_contribution: float = 0.0
    intensity_tolerance_contribution: float = 0.0
    isobaric_ambiguity: float = 0.0
    detection_limit_contribution: float = 0.0

    def score(self, config: Optional[ScoringConfig] = None) -> float:
        """Weighted sum in [0, 1]."""
        cfg = config or ScoringConfig()
        w = cfg.error_entangled_weights
        raw = (
            w["mass_window"] * self.mass_window_contribution
            + w["intensity_tolerance"] * self.intensity_tolerance_contribution
            + w["isobaric_ambiguity"] * self.isobaric_ambiguity
            + w["detection_limit"] * self.detection_limit_contribution
        )
        return max(0.0, min(1.0, raw))
