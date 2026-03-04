"""Observation tools — what the agent sees first."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from agentic_corems.agent.tool_registry import ToolDefinition, registry
from agentic_corems.analysis.analyzer import analyze_mass_spectrum
from agentic_corems.models.uncertainty import ScoringConfig

if TYPE_CHECKING:
    from corems.mass_spectrum.factory.MassSpectrumClasses import MassSpecCentroid


def get_assignment_context(
    mass_spectrum: MassSpecCentroid,
    peak_index: int,
    formula_index: int,
    config: ScoringConfig | None = None,
) -> dict:
    """Return a structured summary of one assignment.

    Includes m/z, formula string, all scores (CoreMS + partitioned),
    ion type, number of candidates, and isotopologue fate summary.
    """
    ms_peak = mass_spectrum.mspeaks[peak_index]
    mf = ms_peak.molecular_formulas[formula_index]

    # Run analysis for this specific assignment
    results = analyze_mass_spectrum(mass_spectrum, config)
    matching = [
        r for r in results
        if r.peak_index == peak_index and r.formula_index == formula_index
    ]

    if not matching:
        return {"error": "No analysis result for this assignment"}

    result = matching[0]

    non_iso_count = sum(1 for f in ms_peak.molecular_formulas if not f.is_isotopologue)

    return {
        "mz_exp": ms_peak.mz_exp,
        "abundance": ms_peak.abundance,
        "signal_to_noise": ms_peak.signal_to_noise,
        "formula_string": result.formula_string,
        "ion_type": result.ion_type,
        "n_candidate_formulas": non_iso_count,
        "corems_confidence_score": result.corems_confidence_score,
        "corems_isotopologue_similarity": result.corems_isotopologue_similarity,
        "intrinsic_score": result.intrinsic_score,
        "error_entangled_score": result.error_entangled_score,
        "intrinsic_components": {
            "database_completeness": result.intrinsic.database_completeness,
            "chemical_plausibility": result.intrinsic.chemical_plausibility,
            "ion_type_ambiguity": result.intrinsic.ion_type_ambiguity,
        },
        "error_entangled_components": {
            "mass_window": result.error_entangled.mass_window_contribution,
            "intensity_tolerance": result.error_entangled.intensity_tolerance_contribution,
            "isobaric_ambiguity": result.error_entangled.isobaric_ambiguity,
            "detection_limit": result.error_entangled.detection_limit_contribution,
        },
        "isotopologue_summary": {
            "n_total": result.n_total_isotopologues,
            "n_validated": result.n_validated,
            "n_misassigned": result.n_misassigned,
            "n_below_lod": result.n_below_lod,
            "n_unexplained_missing": result.n_unexplained_missing,
        },
    }


def get_peak_neighborhood(
    mass_spectrum: MassSpecCentroid,
    target_mz: float,
    window_da: float = 0.5,
) -> list[dict]:
    """Return all peaks within a Dalton window of a target m/z."""
    results = []
    lower = target_mz - window_da
    upper = target_mz + window_da

    # Search across nominal masses in range
    nominal_lower = math.floor(lower)
    nominal_upper = math.floor(upper) + 1

    seen_indices = set()
    for nominal in range(nominal_lower, nominal_upper):
        try:
            first, last = mass_spectrum.get_nominal_mz_first_last_indexes(nominal)
        except Exception:
            continue
        if first == 0 and last == 0:
            continue

        for i in range(first, last):
            peak = mass_spectrum.mspeaks[i]
            if peak.index in seen_indices:
                continue
            if lower <= peak.mz_exp <= upper:
                seen_indices.add(peak.index)
                formulas = []
                for mf in peak.molecular_formulas:
                    formulas.append({
                        "formula": mf.string,
                        "is_isotopologue": mf.is_isotopologue,
                        "ion_type": mf.ion_type,
                    })
                results.append({
                    "peak_index": peak.index,
                    "mz_exp": peak.mz_exp,
                    "abundance": peak.abundance,
                    "signal_to_noise": peak.signal_to_noise,
                    "is_assigned": peak.is_assigned,
                    "formulas": formulas,
                })

    return sorted(results, key=lambda r: r["mz_exp"])


# Register tools
registry.register(ToolDefinition(
    name="get_assignment_context",
    description="Get a structured summary of one formula assignment including partitioned uncertainty scores and isotopologue fate summary.",
    category="observation",
    parameters={
        "peak_index": {"type": "integer", "description": "Index of the peak in mspeaks"},
        "formula_index": {"type": "integer", "description": "Index of the formula on the peak"},
    },
    returns="Dict with m/z, formula, scores, isotopologue summary",
))

registry.register(ToolDefinition(
    name="get_peak_neighborhood",
    description="Get all peaks within a Dalton window of a target m/z, with their formula assignments.",
    category="observation",
    parameters={
        "target_mz": {"type": "number", "description": "Center m/z for the search window"},
        "window_da": {"type": "number", "description": "Half-width in Daltons (default 0.5)", "required": False},
    },
    returns="List of dicts with peak info and formula assignments",
))
