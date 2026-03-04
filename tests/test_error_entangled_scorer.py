"""Tests for error-entangled uncertainty scorer."""

from agentic_corems.analysis.error_entangled_scorer import compute_error_entangled_score
from agentic_corems.analysis.fate_classifier import classify_isotopologue_fates
from agentic_corems.models.isotopologue_fate import IsotopologueFate, IsotopologueFateRecord
from agentic_corems.models.uncertainty import ErrorEntangledUncertaintyScore, ScoringConfig


class TestErrorEntangledScorer:
    def test_returns_score_type(self, multi_assignment_spectrum):
        ms = multi_assignment_spectrum
        peak = ms.mspeaks[1]  # mono peak with formulas
        mf = peak.molecular_formulas[0]
        fates = classify_isotopologue_fates(ms, mf, peak.index)

        score = compute_error_entangled_score(ms, peak, mf, fates)
        assert isinstance(score, ErrorEntangledUncertaintyScore)

    def test_score_range(self, multi_assignment_spectrum):
        ms = multi_assignment_spectrum
        peak = ms.mspeaks[1]
        mf = peak.molecular_formulas[0]
        fates = classify_isotopologue_fates(ms, mf, peak.index)

        score = compute_error_entangled_score(ms, peak, mf, fates)
        s = score.score()
        assert 0.0 <= s <= 1.0

    def test_isobaric_ambiguity_multi_formula(self, multi_assignment_spectrum):
        ms = multi_assignment_spectrum
        peak = ms.mspeaks[1]  # mono peak with 2 non-iso formulas
        mf = peak.molecular_formulas[0]
        fates = classify_isotopologue_fates(ms, mf, peak.index)

        score = compute_error_entangled_score(ms, peak, mf, fates)
        # Peak has 2 non-isotopologue formulas → ambiguity > 0
        assert score.isobaric_ambiguity > 0

    def test_no_isobaric_ambiguity_single_formula(self, simple_validated_spectrum):
        ms = simple_validated_spectrum
        peak = ms.mspeaks[0]
        mf = peak.molecular_formulas[0]
        fates = classify_isotopologue_fates(ms, mf, peak.index)

        score = compute_error_entangled_score(ms, peak, mf, fates)
        assert score.isobaric_ambiguity == 0.0

    def test_detection_limit_validated(self, simple_validated_spectrum):
        ms = simple_validated_spectrum
        peak = ms.mspeaks[0]
        mf = peak.molecular_formulas[0]
        fates = classify_isotopologue_fates(ms, mf, peak.index)

        score = compute_error_entangled_score(ms, peak, mf, fates)
        # All isotopologues validated → detection_limit_contribution = 0
        assert score.detection_limit_contribution == 0.0

    def test_detection_limit_missing(self, unexplained_missing_spectrum):
        ms = unexplained_missing_spectrum
        peak = ms.mspeaks[0]
        mf = peak.molecular_formulas[0]
        fates = classify_isotopologue_fates(ms, mf, peak.index)

        score = compute_error_entangled_score(ms, peak, mf, fates)
        # Unexplained missing → high detection limit contribution
        assert score.detection_limit_contribution > 0.5

    def test_intensity_tolerance(self, multi_assignment_spectrum):
        ms = multi_assignment_spectrum
        peak = ms.mspeaks[1]
        mf = peak.molecular_formulas[0]
        fates = classify_isotopologue_fates(ms, mf, peak.index)

        score = compute_error_entangled_score(ms, peak, mf, fates)
        # Default ±100% range = 200/200 = 1.0
        assert score.intensity_tolerance_contribution == 1.0

    def test_custom_config(self, multi_assignment_spectrum):
        ms = multi_assignment_spectrum
        peak = ms.mspeaks[1]
        mf = peak.molecular_formulas[0]
        fates = classify_isotopologue_fates(ms, mf, peak.index)

        score = compute_error_entangled_score(ms, peak, mf, fates)

        config = ScoringConfig(
            error_entangled_weights={
                "mass_window": 0.0,
                "intensity_tolerance": 0.0,
                "isobaric_ambiguity": 1.0,
                "detection_limit": 0.0,
            }
        )
        s = score.score(config)
        assert 0.0 <= s <= 1.0
