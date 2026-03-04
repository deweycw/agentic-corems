"""Tests for triage filter logic."""

import pytest

from agentic_corems.agent.triage import TriageConfig, should_triage, triage_assignments
from agentic_corems.models.isotopologue_fate import IsotopologueFate, IsotopologueFateRecord
from agentic_corems.models.results import AssignmentAnalysis
from agentic_corems.models.uncertainty import (
    ErrorEntangledUncertaintyScore,
    IntrinsicUncertaintyScore,
)


def _make_analysis(**overrides) -> AssignmentAnalysis:
    """Create a clean, non-triaged analysis with optional overrides."""
    defaults = {
        "peak_index": 0,
        "formula_index": 0,
        "mz_exp": 300.0,
        "formula_string": "C10 H17 O4",
        "ion_type": "[M+H]+",
        "corems_confidence_score": 0.9,
        "corems_isotopologue_similarity": 0.8,
        "intrinsic": IntrinsicUncertaintyScore(
            database_completeness=0.1,
            chemical_plausibility=0.1,
            ion_type_ambiguity=0.0,
        ),
        "error_entangled": ErrorEntangledUncertaintyScore(
            mass_window_contribution=0.1,
            intensity_tolerance_contribution=0.1,
            isobaric_ambiguity=0.1,
            detection_limit_contribution=0.0,
        ),
        "isotopologue_fates": [
            IsotopologueFateRecord(
                fate=IsotopologueFate.VALIDATED,
                isotopologue_formula="C9 H17 O4 13C1",
                expected_mz=301.0,
                expected_abundance=1100.0,
                prob_ratio=0.11,
                observed_mz=301.0001,
                observed_abundance=1050.0,
            ),
        ],
    }
    defaults.update(overrides)
    return AssignmentAnalysis(**defaults)


class TestShouldTriage:
    """Test individual triage criteria."""

    def test_clean_assignment_not_triaged(self):
        analysis = _make_analysis()
        assert not should_triage(analysis)

    def test_trace_element_triggers_triage(self):
        analysis = _make_analysis(formula_string="C10 H17 O4 Fe1")
        assert should_triage(analysis)

    def test_sulfur_triggers_triage(self):
        analysis = _make_analysis(formula_string="C10 H17 O4 S1")
        assert should_triage(analysis)

    def test_low_confidence_triggers_triage(self):
        analysis = _make_analysis(corems_confidence_score=0.5)
        assert should_triage(analysis)

    def test_poor_isotopologue_similarity_triggers_triage(self):
        analysis = _make_analysis(corems_isotopologue_similarity=0.3)
        assert should_triage(analysis)

    def test_missing_isotopologues_trigger_triage(self):
        """Less than 50% validated out of total isotopologues."""
        fates = [
            IsotopologueFateRecord(
                fate=IsotopologueFate.UNEXPLAINED_MISSING,
                isotopologue_formula="C9 H17 O4 13C1",
                expected_mz=301.0,
                expected_abundance=1100.0,
                prob_ratio=0.11,
                noise_threshold=300.0,
                expected_sn=11.0,
            ),
            IsotopologueFateRecord(
                fate=IsotopologueFate.UNEXPLAINED_MISSING,
                isotopologue_formula="C8 H17 O4 13C2",
                expected_mz=302.0,
                expected_abundance=50.0,
                prob_ratio=0.005,
                noise_threshold=300.0,
                expected_sn=5.0,
            ),
        ]
        analysis = _make_analysis(isotopologue_fates=fates)
        assert should_triage(analysis)

    def test_high_isobaric_ambiguity_triggers_triage(self):
        analysis = _make_analysis(
            error_entangled=ErrorEntangledUncertaintyScore(
                mass_window_contribution=0.1,
                intensity_tolerance_contribution=0.1,
                isobaric_ambiguity=0.7,
                detection_limit_contribution=0.0,
            ),
        )
        assert should_triage(analysis)

    def test_no_isotopologues_skips_fraction_check(self):
        """With 0 isotopologues, fraction check should not trigger."""
        analysis = _make_analysis(
            isotopologue_fates=[],
        )
        assert not should_triage(analysis)

    def test_custom_config_thresholds(self):
        """Custom config with very strict thresholds triggers on normal values."""
        config = TriageConfig(
            triage_elements=set(),  # No element triage
            min_confidence_score=0.99,  # Very strict
            min_isotopologue_similarity=0.99,
            min_isotopologue_found_fraction=0.99,
            isobaric_ambiguity_threshold=0.05,
        )
        analysis = _make_analysis()
        assert should_triage(analysis, config)

    def test_custom_config_relaxed_thresholds(self):
        """Relaxed config doesn't triage a borderline assignment."""
        config = TriageConfig(
            triage_elements=set(),
            min_confidence_score=0.1,
            min_isotopologue_similarity=0.1,
            min_isotopologue_found_fraction=0.0,
            isobaric_ambiguity_threshold=0.99,
        )
        analysis = _make_analysis(
            corems_confidence_score=0.3,
            corems_isotopologue_similarity=0.2,
        )
        assert not should_triage(analysis, config)


class TestTriageAssignments:
    """Test list filtering."""

    def test_filters_list_correctly(self):
        clean = _make_analysis()
        flagged = _make_analysis(formula_string="C10 H17 O4 Fe1")
        low_conf = _make_analysis(corems_confidence_score=0.3)

        result = triage_assignments([clean, flagged, low_conf])
        assert len(result) == 2
        assert flagged in result
        assert low_conf in result
        assert clean not in result

    def test_empty_input(self):
        assert triage_assignments([]) == []

    def test_all_clean(self):
        analyses = [_make_analysis() for _ in range(3)]
        assert triage_assignments(analyses) == []

    def test_all_triaged(self):
        analyses = [_make_analysis(corems_confidence_score=0.1) for _ in range(3)]
        assert len(triage_assignments(analyses)) == 3
