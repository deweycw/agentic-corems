"""Tests for isotopologue fate classification."""

from agentic_corems.analysis.fate_classifier import classify_isotopologue_fates
from agentic_corems.models.isotopologue_fate import IsotopologueFate


class TestFateClassifier:
    def test_validated(self, simple_validated_spectrum):
        ms = simple_validated_spectrum
        mf = ms.mspeaks[0].molecular_formulas[0]
        fates = classify_isotopologue_fates(ms, mf, ms.mspeaks[0].index)

        assert len(fates) == 1
        assert fates[0].fate == IsotopologueFate.VALIDATED
        assert fates[0].observed_mz is not None
        assert fates[0].observed_abundance is not None

    def test_misassigned(self, misassigned_spectrum):
        ms = misassigned_spectrum
        mf = ms.mspeaks[0].molecular_formulas[0]
        fates = classify_isotopologue_fates(ms, mf, ms.mspeaks[0].index)

        assert len(fates) == 1
        assert fates[0].fate == IsotopologueFate.MISASSIGNED
        assert fates[0].assigned_formula is not None
        assert fates[0].observed_mz is not None

    def test_below_lod(self, below_lod_spectrum):
        ms = below_lod_spectrum
        mf = ms.mspeaks[0].molecular_formulas[0]
        fates = classify_isotopologue_fates(ms, mf, ms.mspeaks[0].index)

        assert len(fates) == 1
        assert fates[0].fate == IsotopologueFate.BELOW_LOD
        assert fates[0].expected_sn is not None
        assert fates[0].expected_sn < 3.0
        assert fates[0].noise_threshold is not None

    def test_unexplained_missing(self, unexplained_missing_spectrum):
        ms = unexplained_missing_spectrum
        mf = ms.mspeaks[0].molecular_formulas[0]
        fates = classify_isotopologue_fates(ms, mf, ms.mspeaks[0].index)

        assert len(fates) == 1
        assert fates[0].fate == IsotopologueFate.UNEXPLAINED_MISSING
        assert fates[0].expected_sn is not None
        assert fates[0].expected_sn >= 3.0

    def test_mixed_fates(self, multi_assignment_spectrum):
        ms = multi_assignment_spectrum
        # Mono peak is at index 1 (sorted by m/z)
        mono_peak = ms.mspeaks[1]
        mf = mono_peak.molecular_formulas[0]
        fates = classify_isotopologue_fates(ms, mf, mono_peak.index)

        assert len(fates) == 2
        fate_types = {f.fate for f in fates}
        assert IsotopologueFate.VALIDATED in fate_types

    def test_custom_sn_threshold(self, below_lod_spectrum):
        ms = below_lod_spectrum
        mf = ms.mspeaks[0].molecular_formulas[0]

        # With sn_threshold=1.0, the isotopologue with S/N=1.1 becomes UNEXPLAINED_MISSING
        fates = classify_isotopologue_fates(ms, mf, ms.mspeaks[0].index, sn_threshold=1.0)
        assert fates[0].fate == IsotopologueFate.UNEXPLAINED_MISSING

    def test_to_dict(self, simple_validated_spectrum):
        ms = simple_validated_spectrum
        mf = ms.mspeaks[0].molecular_formulas[0]
        fates = classify_isotopologue_fates(ms, mf, ms.mspeaks[0].index)

        d = fates[0].to_dict()
        assert d["fate"] == "validated"
        assert "expected_mz" in d
        assert "prob_ratio" in d
