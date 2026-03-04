"""Error-entangled uncertainty scorer."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from agentic_corems.models.isotopologue_fate import IsotopologueFate, IsotopologueFateRecord
from agentic_corems.models.uncertainty import ErrorEntangledUncertaintyScore

if TYPE_CHECKING:
    from corems.mass_spectrum.factory.MassSpectrumClasses import MassSpecCentroid
    from corems.molecular_formula.factory.MolecularFormulaFactory import MolecularFormulaBase
    from corems.ms_peak.factory.MSPeakClasses import _MSPeak


def compute_error_entangled_score(
    mass_spectrum: MassSpecCentroid,
    ms_peak: _MSPeak,
    molecular_formula: MolecularFormulaBase,
    isotopologue_fates: list[IsotopologueFateRecord],
) -> ErrorEntangledUncertaintyScore:
    """Compute error-entangled uncertainty score for a formula assignment.

    Error-entangled uncertainty reflects how much analytical noise
    could obscure a correct assignment.
    """
    mass_window = _mass_window_contribution(mass_spectrum, molecular_formula)
    intensity_tol = _intensity_tolerance_contribution(mass_spectrum)
    isobaric = _isobaric_ambiguity(ms_peak)
    detection_limit = _detection_limit_contribution(isotopologue_fates)

    return ErrorEntangledUncertaintyScore(
        mass_window_contribution=mass_window,
        intensity_tolerance_contribution=intensity_tol,
        isobaric_ambiguity=isobaric,
        detection_limit_contribution=detection_limit,
    )


def _mass_window_contribution(mass_spectrum, molecular_formula) -> float:
    """Score based on m/z error relative to tolerance window.

    Blends how close the error is to the window edge with how wide the window is.
    """
    settings = mass_spectrum.molecular_search_settings
    ppm_range = settings.max_ppm_error - settings.min_ppm_error
    half_range = ppm_range / 2.0

    try:
        mz_error = abs(molecular_formula.mz_error)
    except Exception:
        mz_error = 0.0

    # How close is the error to the tolerance edge?
    error_fraction = mz_error / half_range if half_range > 0 else 0.0

    # How wide is the window? (wider = more uncertainty)
    window_width_factor = ppm_range / 20.0

    score = 0.5 * error_fraction + 0.5 * window_width_factor
    return max(0.0, min(1.0, score))


def _intensity_tolerance_contribution(mass_spectrum) -> float:
    """Score based on permissiveness of abundance error tolerance.

    Wider tolerance window = more uncertainty.
    """
    settings = mass_spectrum.molecular_search_settings
    abun_range = settings.max_abun_error - settings.min_abun_error
    # Default is ±100% = range of 200, which maps to 1.0
    score = abun_range / 200.0
    return max(0.0, min(1.0, score))


def _isobaric_ambiguity(ms_peak) -> float:
    """Score based on number of competing candidate formulas.

    log2(n_candidates) / log2(10), so 1 candidate = 0, 10 candidates = 1.
    """
    non_iso_formulas = [
        mf for mf in ms_peak.molecular_formulas if not mf.is_isotopologue
    ]
    n = len(non_iso_formulas)
    if n <= 1:
        return 0.0

    return min(1.0, math.log2(n) / math.log2(10))


def _detection_limit_contribution(isotopologue_fates: list[IsotopologueFateRecord]) -> float:
    """Score based on weighted fraction of missing isotopologues by fate type.

    UNEXPLAINED_MISSING × 1.0 + MISASSIGNED × 0.7 + BELOW_LOD × 0.2
    divided by total expected.
    """
    if not isotopologue_fates:
        return 0.0

    fate_weights = {
        IsotopologueFate.UNEXPLAINED_MISSING: 1.0,
        IsotopologueFate.MISASSIGNED: 0.7,
        IsotopologueFate.BELOW_LOD: 0.2,
        IsotopologueFate.VALIDATED: 0.0,
    }

    total = len(isotopologue_fates)
    weighted_sum = sum(fate_weights.get(f.fate, 0.0) for f in isotopologue_fates)

    return max(0.0, min(1.0, weighted_sum / total))
