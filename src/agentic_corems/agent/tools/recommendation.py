"""Recommendation tools — parameter impact estimation and reanalysis suggestions."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from agentic_corems.agent.tool_registry import ToolDefinition, registry
from agentic_corems.models.isotopologue_fate import IsotopologueFate

if TYPE_CHECKING:
    from corems.mass_spectrum.factory.MassSpectrumClasses import MassSpecCentroid
    from agentic_corems.models.results import AssignmentAnalysis


# Target elements for triage prioritization
DEFAULT_TRIAGE_ELEMENTS = {"Fe", "U", "Cu", "Zn", "S", "P"}


def estimate_parameter_impact(
    mass_spectrum: MassSpecCentroid,
    peak_index: int,
    formula_index: int,
    param_name: str,
    new_value: float,
) -> dict:
    """Estimate how changing a search parameter would affect an assignment.

    Supports: max_ppm_error, min_ppm_error, max_abun_error, min_abun_error.
    """
    ms_peak = mass_spectrum.mspeaks[peak_index]
    mf = ms_peak.molecular_formulas[formula_index]
    settings = mass_spectrum.molecular_search_settings

    try:
        current_mz_error = abs(mf.mz_error)
    except Exception:
        current_mz_error = 0.0

    result = {
        "peak_index": peak_index,
        "formula": mf.string,
        "param_name": param_name,
        "current_value": getattr(settings, param_name, None),
        "proposed_value": new_value,
    }

    if param_name == "max_ppm_error":
        current_max = settings.max_ppm_error
        would_survive = current_mz_error <= new_value
        # Count how many competing formulas would be eliminated
        eliminated = 0
        surviving = 0
        for other_mf in ms_peak.molecular_formulas:
            if other_mf.is_isotopologue or other_mf is mf:
                continue
            try:
                other_err = abs(other_mf.mz_error)
                if other_err > new_value:
                    eliminated += 1
                else:
                    surviving += 1
            except Exception:
                surviving += 1

        result.update({
            "assignment_survives": would_survive,
            "current_mz_error_ppm": current_mz_error,
            "competitors_eliminated": eliminated,
            "competitors_surviving": surviving,
        })

    elif param_name == "min_ppm_error":
        would_survive = mf.mz_error >= new_value if hasattr(mf, 'mz_error') else True
        result["assignment_survives"] = would_survive

    elif param_name in ("max_abun_error", "min_abun_error"):
        result["note"] = (
            f"Changing {param_name} to {new_value} would affect isotopologue "
            "matching tolerance. Tighter tolerance may improve confidence "
            "but could cause valid isotopologues to be missed."
        )

    else:
        result["error"] = f"Unknown parameter: {param_name}"

    return result


def suggest_reanalysis(
    analysis_result: AssignmentAnalysis,
    triage_elements: set[str] | None = None,
) -> list[dict]:
    """Generate structured reanalysis recommendations based on partitioned uncertainty.

    Examines the uncertainty scores and isotopologue fates to suggest
    specific parameter changes or additional investigations.
    """
    if triage_elements is None:
        triage_elements = DEFAULT_TRIAGE_ELEMENTS

    suggestions = []

    # Check if this formula contains triage elements
    contains_triage = any(
        elem in analysis_result.formula_string
        for elem in triage_elements
    )

    # High intrinsic uncertainty suggestions
    if analysis_result.intrinsic.ion_type_ambiguity > 0.3:
        suggestions.append({
            "action": "investigate_ion_types",
            "rationale": "Multiple ion types assigned to same peak. Verify correct ion type by checking adduct patterns.",
            "priority": "high" if contains_triage else "medium",
        })

    if analysis_result.intrinsic.chemical_plausibility > 0.5:
        suggestions.append({
            "action": "verify_chemical_plausibility",
            "rationale": "Formula has unusual elemental ratios (H/C, O/C, or DBE). Consider alternative assignments.",
            "priority": "high",
        })

    # Error-entangled uncertainty suggestions
    if analysis_result.error_entangled.mass_window_contribution > 0.7:
        suggestions.append({
            "action": "tighten_mass_window",
            "param": "max_ppm_error",
            "suggested_value": 2.0,
            "rationale": "Assignment m/z error is near the tolerance boundary. Tighter window may disambiguate.",
            "priority": "medium",
        })

    if analysis_result.error_entangled.isobaric_ambiguity > 0.5:
        suggestions.append({
            "action": "resolve_isobaric_competition",
            "rationale": "Multiple candidate formulas on this peak. Consider isotopologue pattern matching to disambiguate.",
            "priority": "high" if contains_triage else "medium",
        })

    # Isotopologue fate-based suggestions
    if analysis_result.n_unexplained_missing > 0:
        suggestions.append({
            "action": "investigate_missing_isotopologues",
            "rationale": (
                f"{analysis_result.n_unexplained_missing} expected isotopologue(s) "
                "above detection limit are missing. This may indicate a false assignment."
            ),
            "priority": "high",
        })

    if analysis_result.n_misassigned > 0:
        suggestions.append({
            "action": "check_misassigned_isotopologues",
            "rationale": (
                f"{analysis_result.n_misassigned} isotopologue peak(s) assigned to "
                "different formulas. Review competing assignments."
            ),
            "priority": "medium",
        })

    if analysis_result.error_entangled.detection_limit_contribution > 0.5:
        suggestions.append({
            "action": "increase_signal",
            "rationale": "Many isotopologues near or below detection limit. Consider longer acquisition time or sample concentration.",
            "priority": "low",
        })

    # If no specific suggestions, note that the assignment looks solid
    if not suggestions:
        suggestions.append({
            "action": "none",
            "rationale": "Assignment appears well-supported with no major uncertainty flags.",
            "priority": "info",
        })

    return suggestions


# Register tools
registry.register(ToolDefinition(
    name="estimate_parameter_impact",
    description="Estimate how changing a search parameter (e.g., max_ppm_error) would affect a specific assignment — would it survive? Would competitors be eliminated?",
    category="recommendation",
    parameters={
        "peak_index": {"type": "integer", "description": "Index of the peak"},
        "formula_index": {"type": "integer", "description": "Index of the formula"},
        "param_name": {"type": "string", "description": "Parameter name (e.g., 'max_ppm_error')"},
        "new_value": {"type": "number", "description": "Proposed new parameter value"},
    },
    returns="Dict with survival assessment and competitor impact",
))

registry.register(ToolDefinition(
    name="suggest_reanalysis",
    description="Generate structured reanalysis recommendations based on partitioned uncertainty scores and isotopologue fates.",
    category="recommendation",
    parameters={
        "peak_index": {"type": "integer", "description": "Index of the peak (used to locate the analysis result)"},
        "formula_index": {"type": "integer", "description": "Index of the formula"},
    },
    returns="List of recommendation dicts with action, rationale, and priority",
))
