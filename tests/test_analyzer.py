"""Tests for the top-level analyzer orchestrator."""

from agentic_corems.analysis.analyzer import analyze_mass_spectrum
from agentic_corems.models.isotopologue_fate import IsotopologueFate
from agentic_corems.models.results import AssignmentAnalysis
from agentic_corems.models.uncertainty import ScoringConfig


class TestAnalyzer:
    def test_returns_results_list(self, simple_validated_spectrum):
        results = analyze_mass_spectrum(simple_validated_spectrum)
        assert isinstance(results, list)
        assert all(isinstance(r, AssignmentAnalysis) for r in results)

    def test_simple_spectrum_one_result(self, simple_validated_spectrum):
        results = analyze_mass_spectrum(simple_validated_spectrum)
        # Only peak 0 has a non-isotopologue formula
        assert len(results) == 1
        assert results[0].n_validated == 1

    def test_misassigned_spectrum(self, misassigned_spectrum):
        results = analyze_mass_spectrum(misassigned_spectrum)
        # Peak 0 and peak 1 each have non-iso formulas
        mono_result = [r for r in results if r.peak_index == 0][0]
        assert mono_result.n_misassigned == 1

    def test_below_lod_spectrum(self, below_lod_spectrum):
        results = analyze_mass_spectrum(below_lod_spectrum)
        assert len(results) == 1
        assert results[0].n_below_lod == 1

    def test_unexplained_missing_spectrum(self, unexplained_missing_spectrum):
        results = analyze_mass_spectrum(unexplained_missing_spectrum)
        assert len(results) == 1
        assert results[0].n_unexplained_missing == 1

    def test_multi_assignment(self, multi_assignment_spectrum):
        results = analyze_mass_spectrum(multi_assignment_spectrum)
        # Peak 0 has 2 non-iso formulas, peak 2 has 1 non-iso formula
        assert len(results) >= 2

    def test_scores_in_range(self, multi_assignment_spectrum):
        results = analyze_mass_spectrum(multi_assignment_spectrum)
        for r in results:
            assert 0.0 <= r.intrinsic_score <= 1.0
            assert 0.0 <= r.error_entangled_score <= 1.0

    def test_custom_config(self, simple_validated_spectrum):
        config = ScoringConfig(sn_threshold=1.0)
        results = analyze_mass_spectrum(simple_validated_spectrum, config=config)
        assert len(results) >= 1
        assert results[0].config == config

    def test_to_dict(self, simple_validated_spectrum):
        results = analyze_mass_spectrum(simple_validated_spectrum)
        d = results[0].to_dict()
        assert "mz_exp" in d
        assert "formula_string" in d
        assert "intrinsic_score" in d
        assert "error_entangled_score" in d
        assert "n_validated" in d

    def test_empty_spectrum(self):
        """Test with a spectrum that has no assignments."""
        import numpy as np
        from corems.mass_spectrum.input.numpyArray import ms_from_array_centroid

        mz = np.array([100.0, 200.0])
        abundance = np.array([1000.0, 500.0])
        rp = [1e5, 1e5]
        s2n = [10.0, 5.0]
        ms = ms_from_array_centroid(mz, abundance, rp, s2n, "empty", auto_process=False)
        ms.settings.noise_threshold_method = "absolute_abundance"
        ms.settings.noise_threshold_absolute_abundance = 0
        ms.process_mass_spec()

        results = analyze_mass_spectrum(ms)
        assert results == []
