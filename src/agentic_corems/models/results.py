"""Assignment analysis result container."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from agentic_corems.models.isotopologue_fate import IsotopologueFate, IsotopologueFateRecord
from agentic_corems.models.uncertainty import (
    ErrorEntangledUncertaintyScore,
    IntrinsicUncertaintyScore,
    ScoringConfig,
)


@dataclass
class AssignmentAnalysis:
    """Bundles all uncertainty partition results for one (peak, formula) pair."""

    # Identifiers
    peak_index: int
    formula_index: int
    mz_exp: float
    formula_string: str
    ion_type: str

    # CoreMS scores (carried through for comparison)
    corems_confidence_score: float
    corems_isotopologue_similarity: float
    corems_mz_error_score: Optional[float] = None

    # Partitioned uncertainty scores
    intrinsic: IntrinsicUncertaintyScore = field(default_factory=IntrinsicUncertaintyScore)
    error_entangled: ErrorEntangledUncertaintyScore = field(
        default_factory=ErrorEntangledUncertaintyScore
    )

    # Isotopologue fates
    isotopologue_fates: list[IsotopologueFateRecord] = field(default_factory=list)

    # Config reference for score() calls
    config: Optional[ScoringConfig] = field(default=None, repr=False)

    @property
    def intrinsic_score(self) -> float:
        return self.intrinsic.score(self.config)

    @property
    def error_entangled_score(self) -> float:
        return self.error_entangled.score(self.config)

    @property
    def n_validated(self) -> int:
        return sum(1 for f in self.isotopologue_fates if f.fate == IsotopologueFate.VALIDATED)

    @property
    def n_misassigned(self) -> int:
        return sum(1 for f in self.isotopologue_fates if f.fate == IsotopologueFate.MISASSIGNED)

    @property
    def n_below_lod(self) -> int:
        return sum(1 for f in self.isotopologue_fates if f.fate == IsotopologueFate.BELOW_LOD)

    @property
    def n_unexplained_missing(self) -> int:
        return sum(
            1 for f in self.isotopologue_fates if f.fate == IsotopologueFate.UNEXPLAINED_MISSING
        )

    @property
    def n_total_isotopologues(self) -> int:
        return len(self.isotopologue_fates)

    def to_dict(self) -> dict:
        return {
            "peak_index": self.peak_index,
            "formula_index": self.formula_index,
            "mz_exp": self.mz_exp,
            "formula_string": self.formula_string,
            "ion_type": self.ion_type,
            "corems_confidence_score": self.corems_confidence_score,
            "corems_isotopologue_similarity": self.corems_isotopologue_similarity,
            "corems_mz_error_score": self.corems_mz_error_score,
            "intrinsic_score": self.intrinsic_score,
            "error_entangled_score": self.error_entangled_score,
            "intrinsic_database_completeness": self.intrinsic.database_completeness,
            "intrinsic_chemical_plausibility": self.intrinsic.chemical_plausibility,
            "intrinsic_ion_type_ambiguity": self.intrinsic.ion_type_ambiguity,
            "ee_mass_window": self.error_entangled.mass_window_contribution,
            "ee_intensity_tolerance": self.error_entangled.intensity_tolerance_contribution,
            "ee_isobaric_ambiguity": self.error_entangled.isobaric_ambiguity,
            "ee_detection_limit": self.error_entangled.detection_limit_contribution,
            "n_validated": self.n_validated,
            "n_misassigned": self.n_misassigned,
            "n_below_lod": self.n_below_lod,
            "n_unexplained_missing": self.n_unexplained_missing,
            "n_total_isotopologues": self.n_total_isotopologues,
        }
