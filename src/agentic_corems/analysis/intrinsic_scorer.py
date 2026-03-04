"""Intrinsic uncertainty scorer."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentic_corems.models.uncertainty import IntrinsicUncertaintyScore

if TYPE_CHECKING:
    from corems.mass_spectrum.factory.MassSpectrumClasses import MassSpecCentroid
    from corems.molecular_formula.factory.MolecularFormulaFactory import MolecularFormulaBase
    from corems.ms_peak.factory.MSPeakClasses import _MSPeak


def compute_intrinsic_score(
    mass_spectrum: MassSpecCentroid,
    ms_peak: _MSPeak,
    molecular_formula: MolecularFormulaBase,
) -> IntrinsicUncertaintyScore:
    """Compute intrinsic uncertainty score for a formula assignment.

    Intrinsic uncertainty reflects whether the formula itself may be wrong,
    independent of measurement noise.
    """
    db_completeness = _database_completeness(mass_spectrum, molecular_formula)
    chem_plausibility = _chemical_plausibility(molecular_formula)
    ion_ambiguity = _ion_type_ambiguity(ms_peak)

    return IntrinsicUncertaintyScore(
        database_completeness=db_completeness,
        chemical_plausibility=chem_plausibility,
        ion_type_ambiguity=ion_ambiguity,
    )


def _database_completeness(mass_spectrum, molecular_formula) -> float:
    """Score based on proximity of atom counts to search range boundaries.

    Higher score = more uncertainty (formula near boundary of search space).
    """
    settings = mass_spectrum.molecular_search_settings
    used_atoms = settings.usedAtoms
    if not used_atoms:
        return 0.0

    formula_dict = molecular_formula.to_dict()
    boundary_penalties = []

    for atom, (min_count, max_count) in used_atoms.items():
        count = formula_dict.get(atom, 0)
        if max_count <= min_count:
            continue

        range_size = max_count - min_count
        if range_size == 0:
            continue

        # Penalize if count is within 10% of either boundary
        margin = max(1, range_size * 0.1)

        if count > 0:
            near_max = max(0, 1 - (max_count - count) / margin)
            near_min = max(0, 1 - (count - min_count) / margin) if count > min_count else 0
            boundary_penalties.append(max(near_max, near_min))

    # Factor in narrowness of ppm window
    ppm_range = settings.max_ppm_error - settings.min_ppm_error
    ppm_narrowness = max(0, 1 - ppm_range / 20)  # 20 ppm = wide enough

    if boundary_penalties:
        boundary_score = sum(boundary_penalties) / len(boundary_penalties)
    else:
        boundary_score = 0.0

    return max(0.0, min(1.0, 0.6 * boundary_score + 0.4 * ppm_narrowness))


def _chemical_plausibility(molecular_formula) -> float:
    """Score based on chemical plausibility rules.

    Penalizes assignments with unusual H/C, O/C, DBE, or aromaticity index.
    Higher score = more uncertainty (less chemically plausible).
    """
    penalties = []

    # H/C ratio check (typical range 0.3 - 2.5)
    try:
        hc = molecular_formula.H_C
        if hc < 0.3:
            penalties.append(min(1.0, (0.3 - hc) / 0.3))
        elif hc > 2.5:
            penalties.append(min(1.0, (hc - 2.5) / 1.0))
        else:
            penalties.append(0.0)
    except Exception:
        penalties.append(0.0)

    # O/C ratio check (typical range 0 - 1.2)
    try:
        oc = molecular_formula.O_C
        if oc > 1.2:
            penalties.append(min(1.0, (oc - 1.2) / 0.5))
        else:
            penalties.append(0.0)
    except Exception:
        penalties.append(0.0)

    # DBE check
    try:
        dbe = molecular_formula.dbe
        if dbe < 0:
            penalties.append(min(1.0, abs(dbe) / 5.0))
        elif dbe > 30:
            penalties.append(min(1.0, (dbe - 30) / 10.0))
        else:
            penalties.append(0.0)
    except Exception:
        penalties.append(0.0)

    # Aromaticity index check
    try:
        ai = molecular_formula.A_I_mod
        if ai is not None and ai > 0.67:
            penalties.append(min(1.0, (ai - 0.67) / 0.33))
        else:
            penalties.append(0.0)
    except Exception:
        penalties.append(0.0)

    return max(0.0, min(1.0, sum(penalties) / len(penalties))) if penalties else 0.0


def _ion_type_ambiguity(ms_peak) -> float:
    """Score based on ion type ambiguity.

    Higher score if multiple ion types are assigned to the same peak.
    """
    non_iso_formulas = [
        mf for mf in ms_peak.molecular_formulas if not mf.is_isotopologue
    ]
    if len(non_iso_formulas) <= 1:
        return 0.0

    ion_types = set()
    for mf in non_iso_formulas:
        try:
            ion_types.add(mf.ion_type)
        except Exception:
            pass

    n_types = len(ion_types)
    if n_types <= 1:
        return 0.0

    # Scale: 2 types = 0.5, 3+ types = 1.0
    return min(1.0, (n_types - 1) / 2.0)
