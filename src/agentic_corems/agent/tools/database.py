"""Database tools — formula queries and constraint checking."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from agentic_corems.agent.tool_registry import ToolDefinition, registry

if TYPE_CHECKING:
    from corems.mass_spectrum.factory.MassSpectrumClasses import MassSpecCentroid


def query_alternative_formulas(
    mass_spectrum: MassSpecCentroid,
    target_mz: float,
    ppm_tolerance: float = 5.0,
) -> list[dict]:
    """List all candidate formulas that could match a given m/z within tolerance.

    Searches peaks near the target m/z and returns all assigned formulas.
    """
    nominal_mz = math.floor(target_mz)
    results = []

    # Search this and adjacent nominal masses
    for nom in [nominal_mz - 1, nominal_mz, nominal_mz + 1]:
        try:
            first, last = mass_spectrum.get_nominal_mz_first_last_indexes(nom)
        except Exception:
            continue
        if first == 0 and last == 0:
            continue

        for i in range(first, last):
            peak = mass_spectrum.mspeaks[i]
            ppm_error = abs((peak.mz_exp - target_mz) / target_mz * 1e6)
            if ppm_error > ppm_tolerance:
                continue

            for mf in peak.molecular_formulas:
                if mf.is_isotopologue:
                    continue
                try:
                    mz_err = mf.mz_error
                except Exception:
                    mz_err = None

                results.append({
                    "peak_index": peak.index,
                    "formula": mf.string,
                    "ion_type": mf.ion_type,
                    "mz_calc": mf.mz_calc,
                    "mz_error_ppm": mz_err,
                    "peak_mz_exp": peak.mz_exp,
                    "peak_abundance": peak.abundance,
                })

    return results


def check_element_constraints(
    formula_string: str,
    used_atoms: dict[str, tuple[int, int]],
) -> dict:
    """Check whether a formula's atom counts are within search ranges.

    Reports which atoms are at or near boundaries.
    """
    from corems.molecular_formula.factory.MolecularFormulaFactory import MolecularFormula
    from corems.encapsulation.constant import Labels

    mf = MolecularFormula(formula_string, ion_charge=1, ion_type=Labels.protonated_de_ion)
    formula_dict = mf.to_dict()

    constraints = {}
    all_within = True

    for atom, (min_count, max_count) in used_atoms.items():
        count = formula_dict.get(atom, 0)
        within_range = min_count <= count <= max_count
        range_size = max_count - min_count

        if range_size > 0:
            margin = max(1, range_size * 0.1)
            near_min = count <= min_count + margin and count > 0
            near_max = count >= max_count - margin
        else:
            near_min = False
            near_max = False

        if not within_range:
            all_within = False

        constraints[atom] = {
            "count": count,
            "min": min_count,
            "max": max_count,
            "within_range": within_range,
            "near_min": near_min,
            "near_max": near_max,
        }

    return {
        "formula": formula_string,
        "all_within_range": all_within,
        "constraints": constraints,
    }


# Register tools
registry.register(ToolDefinition(
    name="query_alternative_formulas",
    description="List all candidate formulas assigned to peaks near a given m/z within ppm tolerance.",
    category="database",
    parameters={
        "target_mz": {"type": "number", "description": "Target m/z to search around"},
        "ppm_tolerance": {"type": "number", "description": "PPM tolerance (default 5.0)", "required": False},
    },
    returns="List of dicts with formula, ion type, m/z error info",
))

registry.register(ToolDefinition(
    name="check_element_constraints",
    description="Check whether a formula's atom counts are within the configured search ranges and report boundary proximity.",
    category="database",
    parameters={
        "formula_string": {"type": "string", "description": "Molecular formula string"},
        "used_atoms": {"type": "object", "description": "Dict of atom -> (min, max) count ranges"},
    },
    returns="Dict with constraint check results per atom",
))
