"""Top-level orchestrator for uncertainty partitioning analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from agentic_corems.analysis.error_entangled_scorer import compute_error_entangled_score
from agentic_corems.analysis.fate_classifier import classify_isotopologue_fates
from agentic_corems.analysis.intrinsic_scorer import compute_intrinsic_score
from agentic_corems.models.results import AssignmentAnalysis
from agentic_corems.models.uncertainty import ScoringConfig

if TYPE_CHECKING:
    from corems.mass_spectrum.factory.MassSpectrumClasses import MassSpecCentroid


def analyze_mass_spectrum(
    mass_spectrum: MassSpecCentroid,
    config: Optional[ScoringConfig] = None,
) -> list[AssignmentAnalysis]:
    """Run full uncertainty partitioning analysis on all assigned peaks.

    Parameters
    ----------
    mass_spectrum : MassSpecCentroid
        A CoreMS mass spectrum with molecular formula assignments.
    config : ScoringConfig, optional
        Scoring configuration. Uses defaults if None.

    Returns
    -------
    list[AssignmentAnalysis]
        One result per (peak, non-isotopologue formula) pair.
    """
    if config is None:
        config = ScoringConfig()

    results = []

    for ms_peak in mass_spectrum.mspeaks:
        if not ms_peak.is_assigned:
            continue

        for formula_idx, mf in enumerate(ms_peak.molecular_formulas):
            if mf.is_isotopologue:
                continue

            # Classify isotopologue fates
            fates = classify_isotopologue_fates(
                mass_spectrum, mf, ms_peak.index,
                sn_threshold=config.sn_threshold,
            )

            # Compute scores
            intrinsic = compute_intrinsic_score(mass_spectrum, ms_peak, mf)
            error_entangled = compute_error_entangled_score(
                mass_spectrum, ms_peak, mf, fates
            )

            # Extract CoreMS scores safely
            try:
                confidence = mf.confidence_score
            except Exception:
                confidence = 0.0

            try:
                iso_sim = mf.isotopologue_similarity
            except Exception:
                iso_sim = 0.0

            try:
                mz_err_score = mf.mz_error_score
            except Exception:
                mz_err_score = None

            result = AssignmentAnalysis(
                peak_index=ms_peak.index,
                formula_index=formula_idx,
                mz_exp=ms_peak.mz_exp,
                formula_string=mf.string,
                ion_type=mf.ion_type,
                corems_confidence_score=confidence,
                corems_isotopologue_similarity=iso_sim,
                corems_mz_error_score=mz_err_score,
                intrinsic=intrinsic,
                error_entangled=error_entangled,
                isotopologue_fates=fates,
                config=config,
            )
            results.append(result)

    return results
