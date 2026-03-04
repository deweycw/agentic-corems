"""Synthetic CoreMS object fixtures for testing."""

import math

import numpy as np
import pytest

from corems.encapsulation.constant import Labels
from corems.mass_spectrum.input.numpyArray import ms_from_array_centroid
from corems.molecular_formula.factory.MolecularFormulaFactory import (
    MolecularFormula,
    MolecularFormulaIsotopologue,
)


def _make_mass_spectrum(mz_list, abundance_list, polarity=1, baseline_noise=100.0):
    """Create a centroid MassSpecCentroid from arrays."""
    mz = np.array(mz_list, dtype=np.float64)
    abundance = np.array(abundance_list, dtype=np.float64)
    rp = [1e5] * len(mz_list)
    s2n = [a / baseline_noise for a in abundance_list]

    ms = ms_from_array_centroid(
        mz, abundance, rp, s2n, "test_spectrum", polarity=polarity, auto_process=False
    )
    ms.settings.noise_threshold_method = "absolute_abundance"
    ms.settings.noise_threshold_absolute_abundance = 0
    ms.process_mass_spec()

    # Set baseline noise
    ms._baseline_noise = baseline_noise
    ms._baseline_noise_std = baseline_noise * 0.1

    return ms


def _attach_formula(ms_peak, formula_dict, ion_charge, ion_type=Labels.protonated_de_ion):
    """Attach a MolecularFormula to a peak and return it."""
    mf = MolecularFormula(formula_dict, ion_charge, ion_type=ion_type)
    ms_peak.add_molecular_formula(mf)
    return mf


def _attach_isotopologue(
    ms_peak, formula_dict, prob_ratio, mono_abundance, ion_charge,
    mono_peak, mono_formula_index, ion_type=Labels.protonated_de_ion,
):
    """Create and attach an isotopologue formula to a peak."""
    iso = MolecularFormulaIsotopologue(
        formula_dict, prob_ratio, mono_abundance, ion_charge, ion_type=ion_type,
    )
    iso.mspeak_index_mono_isotopic = mono_peak.index
    iso.mono_isotopic_formula_index = mono_formula_index
    ms_peak.add_molecular_formula(iso)
    return iso


def _mz_for(formula_dict, ion_charge, ion_type=Labels.protonated_de_ion):
    """Get the calculated m/z for a monoisotopic formula dict."""
    mf = MolecularFormula(formula_dict, ion_charge, ion_type=ion_type)
    return mf.mz_calc


def _iso_mz_for(formula_dict, prob_ratio, mono_abundance, ion_charge,
                ion_type=Labels.protonated_de_ion):
    """Get the calculated m/z for an isotopologue formula dict."""
    iso = MolecularFormulaIsotopologue(
        formula_dict.copy(), prob_ratio, mono_abundance, ion_charge, ion_type=ion_type,
    )
    return iso.mz_calc


@pytest.fixture
def simple_validated_spectrum():
    """Spectrum with a monoisotopic peak and a validated M+1 isotopologue.

    Peak 0: C10H17O4 [M+H]+ monoisotopic
    Peak 1: C9H17O4 13C1 isotopologue (validated, linked)
    """
    mono_dict = {"C": 10, "H": 17, "O": 4}
    iso_dict = {"C": 9, "H": 17, "O": 4, "13C": 1}
    mono_mz = _mz_for(mono_dict, 1)  # ~202.1200
    iso_mz = _iso_mz_for(iso_dict, 0.11, 10000.0, 1)  # isotopologue m/z
    baseline = 100.0

    ms = _make_mass_spectrum([mono_mz, iso_mz], [10000.0, 1100.0], baseline_noise=baseline)

    # Assign formula to peak 0
    mf = _attach_formula(ms.mspeaks[0], mono_dict, ion_charge=1)

    # Create isotopologue and link to peak 1 (VALIDATED)
    iso = _attach_isotopologue(
        ms.mspeaks[1], iso_dict, prob_ratio=0.11, mono_abundance=10000.0,
        ion_charge=1, mono_peak=ms.mspeaks[0], mono_formula_index=0,
    )

    # Record on parent formula
    mf.expected_isotopologues = [iso]
    mf.mspeak_mf_isotopologues_indexes = [1]

    return ms


@pytest.fixture
def misassigned_spectrum():
    """Spectrum where the M+1 isotopologue peak is assigned to a different formula.

    Peak 0: C15H25O6 [M+H]+ monoisotopic, abundance 10000
    Peak 1: at the 13C isotopologue m/z, but assigned to C14H23NO5 (MISASSIGNED)
    """
    mono_dict = {"C": 15, "H": 25, "O": 6}
    iso_dict = {"C": 14, "H": 25, "O": 6, "13C": 1}
    mono_mz = _mz_for(mono_dict, 1)  # ~302.1724
    iso_mz = _iso_mz_for(iso_dict, 0.16, 10000.0, 1)  # ~302.1685
    baseline = 100.0

    ms = _make_mass_spectrum([mono_mz, iso_mz], [10000.0, 800.0], baseline_noise=baseline)

    # Assign formula to peak 0
    mf = _attach_formula(ms.mspeaks[0], mono_dict, ion_charge=1)

    # Assign a DIFFERENT formula to peak 1 (the isotopologue peak)
    other_dict = {"C": 15, "H": 25, "O": 6}  # same formula for simplicity; key point is iso isn't linked
    _attach_formula(ms.mspeaks[1], {"C": 14, "H": 23, "N": 1, "O": 6}, ion_charge=1)

    # Create expected isotopologue but do NOT link it (_mspeak_parent=None)
    iso = MolecularFormulaIsotopologue(
        iso_dict, prob_ratio=0.16, mono_abundance=10000.0, ion_charge=1,
        ion_type=Labels.protonated_de_ion,
    )
    iso.mspeak_index_mono_isotopic = ms.mspeaks[0].index
    iso.mono_isotopic_formula_index = 0

    mf.expected_isotopologues = [iso]
    mf.mspeak_mf_isotopologues_indexes = []

    return ms


@pytest.fixture
def below_lod_spectrum():
    """Spectrum where expected isotopologue would be below detection limit.

    Peak 0: C20H33O8 [M+H]+ monoisotopic, abundance 500
    No M+1 peak. Expected isotopologue abundance (0.22*500=110) < 3*100=300 noise → BELOW_LOD
    """
    mono_dict = {"C": 20, "H": 33, "O": 8}
    mono_mz = _mz_for(mono_dict, 1)  # ~402.2248
    baseline = 100.0

    ms = _make_mass_spectrum([mono_mz], [500.0], baseline_noise=baseline)

    mf = _attach_formula(ms.mspeaks[0], mono_dict, ion_charge=1)

    iso_dict = {"C": 19, "H": 33, "O": 8, "13C": 1}
    iso = MolecularFormulaIsotopologue(
        iso_dict, prob_ratio=0.22, mono_abundance=500.0, ion_charge=1,
        ion_type=Labels.protonated_de_ion,
    )
    iso.mspeak_index_mono_isotopic = ms.mspeaks[0].index
    iso.mono_isotopic_formula_index = 0

    mf.expected_isotopologues = [iso]
    mf.mspeak_mf_isotopologues_indexes = []

    return ms


@pytest.fixture
def unexplained_missing_spectrum():
    """Spectrum where expected isotopologue should be visible but is absent.

    Peak 0: C25H41O10 [M+H]+ monoisotopic, abundance 50000
    No M+1 peak. Expected abundance (0.27*50000=13500) >> 3*100=300 → UNEXPLAINED_MISSING
    """
    mono_dict = {"C": 25, "H": 41, "O": 10}
    mono_mz = _mz_for(mono_dict, 1)  # ~502.2772
    baseline = 100.0

    ms = _make_mass_spectrum([mono_mz], [50000.0], baseline_noise=baseline)

    mf = _attach_formula(ms.mspeaks[0], mono_dict, ion_charge=1)

    iso_dict = {"C": 24, "H": 41, "O": 10, "13C": 1}
    iso = MolecularFormulaIsotopologue(
        iso_dict, prob_ratio=0.27, mono_abundance=50000.0, ion_charge=1,
        ion_type=Labels.protonated_de_ion,
    )
    iso.mspeak_index_mono_isotopic = ms.mspeaks[0].index
    iso.mono_isotopic_formula_index = 0

    mf.expected_isotopologues = [iso]
    mf.mspeak_mf_isotopologues_indexes = []

    return ms


@pytest.fixture
def multi_assignment_spectrum():
    """Spectrum with multiple formula assignments and mixed isotopologue fates.

    Peak 0: m/z ~244.13 (f1: C12H19O5 [M+H]+, f2: C13H18O4 [M]+.)
    Peak 1: m/z ~244.127 (validated isotopologue of f1: C11H19O5 13C1)
    Peak 2: m/z ~245.130 (assigned to C11H17NO4, misassigned for f1's M+2 iso)
    """
    f1_dict = {"C": 12, "H": 19, "O": 5}
    f2_dict = {"C": 13, "H": 18, "O": 4}
    iso1_dict = {"C": 11, "H": 19, "O": 5, "13C": 1}
    iso2_dict = {"C": 10, "H": 19, "O": 5, "13C": 2}
    other_dict = {"C": 11, "H": 17, "N": 1, "O": 4}

    f1_mz = _mz_for(f1_dict, 1)        # ~244.1305
    iso1_mz = _iso_mz_for(iso1_dict, 0.13, 20000.0, 1)  # isotopologue m/z
    iso2_mz = _iso_mz_for(iso2_dict, 0.008, 20000.0, 1)  # isotopologue m/z
    baseline = 50.0

    ms = _make_mass_spectrum(
        [iso1_mz, f1_mz, iso2_mz],  # sorted by m/z
        [2000.0, 20000.0, 100.0],
        baseline_noise=baseline,
    )

    # Find peaks by proximity to target m/z
    peaks = sorted(ms.mspeaks, key=lambda p: p.mz_exp)
    # peaks[0] ~ iso1_mz, peaks[1] ~ f1_mz, peaks[2] ~ iso2_mz
    mono_peak = peaks[1]  # the monoisotopic peak
    iso1_peak = peaks[0]  # validated isotopologue peak
    iso2_peak = peaks[2]  # misassigned isotopologue peak

    # First formula on mono peak (protonated)
    mf1 = _attach_formula(mono_peak, f1_dict, ion_charge=1)

    # Second formula on mono peak (radical — ion type ambiguity)
    _attach_formula(mono_peak, f2_dict, ion_charge=1, ion_type=Labels.radical_ion)

    # Validated isotopologue on iso1_peak
    iso1 = _attach_isotopologue(
        iso1_peak, iso1_dict, prob_ratio=0.13, mono_abundance=20000.0,
        ion_charge=1, mono_peak=mono_peak, mono_formula_index=0,
    )

    # Misassigned isotopologue — iso2_peak has a different formula
    _attach_formula(iso2_peak, other_dict, ion_charge=1)

    iso2 = MolecularFormulaIsotopologue(
        iso2_dict, prob_ratio=0.008, mono_abundance=20000.0, ion_charge=1,
        ion_type=Labels.protonated_de_ion,
    )
    iso2.mspeak_index_mono_isotopic = mono_peak.index
    iso2.mono_isotopic_formula_index = 0

    mf1.expected_isotopologues = [iso1, iso2]
    mf1.mspeak_mf_isotopologues_indexes = [iso1_peak.index]

    # Configure search settings for scorer tests
    ms.molecular_search_settings.min_ppm_error = -5
    ms.molecular_search_settings.max_ppm_error = 5
    ms.molecular_search_settings.min_abun_error = -100
    ms.molecular_search_settings.max_abun_error = 100
    ms.molecular_search_settings.isProtonated = True
    ms.molecular_search_settings.isRadical = True
    ms.molecular_search_settings.usedAtoms = {
        "C": (1, 90), "H": (4, 200), "O": (0, 20), "N": (0, 3),
    }

    return ms
