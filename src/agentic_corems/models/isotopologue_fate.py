"""Isotopologue fate classification types."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class IsotopologueFate(Enum):
    """Classification of an expected isotopologue's observed status."""

    VALIDATED = "validated"
    MISASSIGNED = "misassigned"
    BELOW_LOD = "below_lod"
    UNEXPLAINED_MISSING = "unexplained_missing"


@dataclass
class IsotopologueFateRecord:
    """Evidence record for one isotopologue's fate classification."""

    fate: IsotopologueFate
    isotopologue_formula: str
    expected_mz: float
    expected_abundance: float
    prob_ratio: float

    # VALIDATED fields
    observed_mz: Optional[float] = None
    observed_abundance: Optional[float] = None

    # MISASSIGNED fields
    assigned_formula: Optional[str] = None

    # BELOW_LOD / UNEXPLAINED_MISSING fields
    noise_threshold: Optional[float] = None
    expected_sn: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "fate": self.fate.value,
            "isotopologue_formula": self.isotopologue_formula,
            "expected_mz": self.expected_mz,
            "expected_abundance": self.expected_abundance,
            "prob_ratio": self.prob_ratio,
            "observed_mz": self.observed_mz,
            "observed_abundance": self.observed_abundance,
            "assigned_formula": self.assigned_formula,
            "noise_threshold": self.noise_threshold,
            "expected_sn": self.expected_sn,
        }
