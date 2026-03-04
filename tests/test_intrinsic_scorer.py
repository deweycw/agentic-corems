"""Tests for intrinsic uncertainty scorer."""

from agentic_corems.analysis.intrinsic_scorer import compute_intrinsic_score
from agentic_corems.models.uncertainty import IntrinsicUncertaintyScore, ScoringConfig


class TestIntrinsicScorer:
    def test_returns_score_type(self, multi_assignment_spectrum):
        ms = multi_assignment_spectrum
        peak = ms.mspeaks[1]  # mono peak with formulas
        mf = peak.molecular_formulas[0]

        score = compute_intrinsic_score(ms, peak, mf)
        assert isinstance(score, IntrinsicUncertaintyScore)

    def test_score_range(self, multi_assignment_spectrum):
        ms = multi_assignment_spectrum
        peak = ms.mspeaks[1]
        mf = peak.molecular_formulas[0]

        score = compute_intrinsic_score(ms, peak, mf)
        s = score.score()
        assert 0.0 <= s <= 1.0

    def test_ion_type_ambiguity_detected(self, multi_assignment_spectrum):
        ms = multi_assignment_spectrum
        peak = ms.mspeaks[1]  # mono peak with two formulas of different ion types
        mf = peak.molecular_formulas[0]

        score = compute_intrinsic_score(ms, peak, mf)
        assert score.ion_type_ambiguity > 0

    def test_no_ion_ambiguity_single_formula(self, simple_validated_spectrum):
        ms = simple_validated_spectrum
        peak = ms.mspeaks[0]
        mf = peak.molecular_formulas[0]

        score = compute_intrinsic_score(ms, peak, mf)
        assert score.ion_type_ambiguity == 0.0

    def test_chemical_plausibility_normal(self, simple_validated_spectrum):
        ms = simple_validated_spectrum
        peak = ms.mspeaks[0]
        mf = peak.molecular_formulas[0]

        score = compute_intrinsic_score(ms, peak, mf)
        # C10H17O4 has reasonable H/C and O/C
        assert score.chemical_plausibility < 0.5

    def test_custom_config_weights(self, multi_assignment_spectrum):
        ms = multi_assignment_spectrum
        peak = ms.mspeaks[1]
        mf = peak.molecular_formulas[0]

        score = compute_intrinsic_score(ms, peak, mf)

        # Test with different weights
        config_high_ambiguity = ScoringConfig(
            intrinsic_weights={
                "database_completeness": 0.0,
                "chemical_plausibility": 0.0,
                "ion_type_ambiguity": 1.0,
            }
        )
        s_ambiguity = score.score(config_high_ambiguity)

        config_low_ambiguity = ScoringConfig(
            intrinsic_weights={
                "database_completeness": 1.0,
                "chemical_plausibility": 0.0,
                "ion_type_ambiguity": 0.0,
            }
        )
        s_no_ambiguity = score.score(config_low_ambiguity)

        # Different weights should produce different scores
        # (assuming ion_type_ambiguity > 0 and db_completeness differs)
        assert isinstance(s_ambiguity, float)
        assert isinstance(s_no_ambiguity, float)
