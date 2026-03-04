"""Isotopologue fate classification."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from agentic_corems.models.isotopologue_fate import IsotopologueFate, IsotopologueFateRecord

if TYPE_CHECKING:
    from corems.mass_spectrum.factory.MassSpectrumClasses import MassSpecCentroid
    from corems.molecular_formula.factory.MolecularFormulaFactory import MolecularFormulaBase


def classify_isotopologue_fates(
    mass_spectrum: MassSpecCentroid,
    molecular_formula: MolecularFormulaBase,
    ms_peak_index: int,
    sn_threshold: float = 3.0,
) -> list[IsotopologueFateRecord]:
    """Classify the fate of each expected isotopologue for a formula assignment.

    Parameters
    ----------
    mass_spectrum : MassSpecCentroid
        The mass spectrum containing all peaks.
    molecular_formula : MolecularFormulaBase
        The assigned molecular formula with expected_isotopologues populated.
    ms_peak_index : int
        Index of the monoisotopic peak in mass_spectrum.mspeaks.
    sn_threshold : float
        S/N threshold for LOD classification (default 3.0).

    Returns
    -------
    list[IsotopologueFateRecord]
        One record per expected isotopologue.
    """
    baseline_noise = mass_spectrum.baseline_noise or 1.0
    records = []

    for iso_mf in molecular_formula.expected_isotopologues:
        record = _classify_single_isotopologue(
            mass_spectrum, iso_mf, baseline_noise, sn_threshold
        )
        records.append(record)

    return records


def _classify_single_isotopologue(mass_spectrum, iso_mf, baseline_noise, sn_threshold):
    """Classify a single expected isotopologue."""
    expected_mz = iso_mf.mz_calc
    expected_abundance = iso_mf.abundance_calc
    prob_ratio = iso_mf.prob_ratio
    iso_formula_str = iso_mf.string

    # Case 1: CoreMS already linked it to a peak
    if iso_mf._mspeak_parent is not None:
        return IsotopologueFateRecord(
            fate=IsotopologueFate.VALIDATED,
            isotopologue_formula=iso_formula_str,
            expected_mz=expected_mz,
            expected_abundance=expected_abundance,
            prob_ratio=prob_ratio,
            observed_mz=iso_mf._mspeak_parent.mz_exp,
            observed_abundance=iso_mf._mspeak_parent.abundance,
        )

    # Case 2: Not linked — search for a peak near expected m/z
    nominal_mz = math.floor(expected_mz)
    found_peak = _find_peak_near_mz(mass_spectrum, nominal_mz, expected_mz)

    if found_peak is not None:
        # Peak exists but was assigned to a different formula
        assigned_formulas = [
            mf.string for mf in found_peak.molecular_formulas
            if not mf.is_isotopologue
        ]
        assigned_str = "; ".join(assigned_formulas) if assigned_formulas else "unassigned"

        return IsotopologueFateRecord(
            fate=IsotopologueFate.MISASSIGNED,
            isotopologue_formula=iso_formula_str,
            expected_mz=expected_mz,
            expected_abundance=expected_abundance,
            prob_ratio=prob_ratio,
            observed_mz=found_peak.mz_exp,
            observed_abundance=found_peak.abundance,
            assigned_formula=assigned_str,
        )

    # Case 3: No peak found — check if it would be below LOD
    expected_sn = expected_abundance / baseline_noise if baseline_noise > 0 else 0.0
    noise_threshold = sn_threshold * baseline_noise

    if expected_sn < sn_threshold:
        fate = IsotopologueFate.BELOW_LOD
    else:
        fate = IsotopologueFate.UNEXPLAINED_MISSING

    return IsotopologueFateRecord(
        fate=fate,
        isotopologue_formula=iso_formula_str,
        expected_mz=expected_mz,
        expected_abundance=expected_abundance,
        prob_ratio=prob_ratio,
        noise_threshold=noise_threshold,
        expected_sn=expected_sn,
    )


def _find_peak_near_mz(mass_spectrum, nominal_mz, target_mz, ppm_tolerance=5.0):
    """Search for a peak near target_mz using the nominal mass index."""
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

    return best_peak
