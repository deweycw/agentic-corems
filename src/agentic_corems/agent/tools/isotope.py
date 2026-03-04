"""Isotope investigation tools."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from agentic_corems.agent.tool_registry import ToolDefinition, registry
from agentic_corems.analysis.fate_classifier import classify_isotopologue_fates

if TYPE_CHECKING:
    from corems.mass_spectrum.factory.MassSpectrumClasses import MassSpecCentroid


def predict_isotope_pattern(
    formula_string: str,
    ion_charge: int,
    mono_abundance: float,
) -> list[dict]:
    """Predict the isotope pattern for a molecular formula.

    Wraps CoreMS's IsoSpecPy-based isotopologue calculation.
    """
    from corems.encapsulation.constant import Labels
    from corems.molecular_formula.factory.MolecularFormulaFactory import MolecularFormula

    mf = MolecularFormula(formula_string, ion_charge, ion_type=Labels.protonated_de_ion)

    # Use a wide dynamic range to get all isotopologues
    min_abundance = mono_abundance * 0.001
    dynamic_range = mono_abundance / min_abundance

    isotopologues = list(mf.isotopologues(min_abundance, mono_abundance, dynamic_range))

    results = []
    # Add monoisotopic
    results.append({
        "mz": mf.mz_calc,
        "abundance": mono_abundance,
        "prob_ratio": 1.0,
        "formula": mf.string,
        "is_monoisotopic": True,
    })

    for iso in isotopologues:
        results.append({
            "mz": iso.mz_calc,
            "abundance": iso.abundance_calc,
            "prob_ratio": iso.prob_ratio,
            "formula": iso.string,
            "is_monoisotopic": False,
        })

    return sorted(results, key=lambda r: r["mz"])


def search_isotopologue(
    mass_spectrum: MassSpecCentroid,
    target_mz: float,
    ppm_tolerance: float = 5.0,
) -> dict | None:
    """Search for a peak near a target m/z within ppm tolerance.

    Returns peak info + any formula assignments, or None if not found.
    """
    nominal_mz = math.floor(target_mz)

    try:
        first, last = mass_spectrum.get_nominal_mz_first_last_indexes(nominal_mz)
    except Exception:
        return None

    if first == 0 and last == 0:
        return None

    best_peak = None
    best_ppm = float("inf")

    for i in range(first, last):
        peak = mass_spectrum.mspeaks[i]
        ppm_error = abs((peak.mz_exp - target_mz) / target_mz * 1e6)
        if ppm_error < ppm_tolerance and ppm_error < best_ppm:
            best_peak = peak
            best_ppm = ppm_error

    if best_peak is None:
        return None

    formulas = []
    for mf in best_peak.molecular_formulas:
        formulas.append({
            "formula": mf.string,
            "is_isotopologue": mf.is_isotopologue,
            "ion_type": mf.ion_type,
        })

    return {
        "peak_index": best_peak.index,
        "mz_exp": best_peak.mz_exp,
        "abundance": best_peak.abundance,
        "signal_to_noise": best_peak.signal_to_noise,
        "ppm_error": best_ppm,
        "formulas": formulas,
    }


def get_isotopologue_fates(
    mass_spectrum: MassSpecCentroid,
    peak_index: int,
    formula_index: int,
    sn_threshold: float = 3.0,
) -> list[dict]:
    """Get isotopologue fate classifications for a formula assignment.

    Wraps classify_isotopologue_fates() and returns fate records as dicts.
    """
    ms_peak = mass_spectrum.mspeaks[peak_index]
    mf = ms_peak.molecular_formulas[formula_index]

    fates = classify_isotopologue_fates(mass_spectrum, mf, peak_index, sn_threshold)
    return [f.to_dict() for f in fates]


# Register tools
registry.register(ToolDefinition(
    name="predict_isotope_pattern",
    description="Predict the isotope pattern for a molecular formula using IsoSpecPy. Returns expected m/z values, abundances, and probability ratios.",
    category="isotope",
    parameters={
        "formula_string": {"type": "string", "description": "Molecular formula string (e.g., 'C10 H17 O4')"},
        "ion_charge": {"type": "integer", "description": "Ion charge (e.g., 1)"},
        "mono_abundance": {"type": "number", "description": "Monoisotopic peak abundance"},
    },
    returns="List of dicts with mz, abundance, prob_ratio, formula",
))

registry.register(ToolDefinition(
    name="search_isotopologue",
    description="Search for a peak near a target m/z within ppm tolerance. Returns peak info and any formula assignments.",
    category="isotope",
    parameters={
        "target_mz": {"type": "number", "description": "Target m/z to search for"},
        "ppm_tolerance": {"type": "number", "description": "PPM tolerance (default 5.0)", "required": False},
    },
    returns="Dict with peak info and formulas, or None",
))

registry.register(ToolDefinition(
    name="get_isotopologue_fates",
    description="Get isotopologue fate classifications (VALIDATED, MISASSIGNED, BELOW_LOD, UNEXPLAINED_MISSING) for a formula assignment.",
    category="isotope",
    parameters={
        "peak_index": {"type": "integer", "description": "Index of the peak in mspeaks"},
        "formula_index": {"type": "integer", "description": "Index of the formula on the peak"},
    },
    returns="List of fate record dicts",
))
