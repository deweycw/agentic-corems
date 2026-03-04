"""Tests for agent tool contracts — verify tools return expected schemas."""

from agentic_corems.agent.tool_registry import registry
from agentic_corems.agent.tools.observation import get_assignment_context, get_peak_neighborhood
from agentic_corems.agent.tools.isotope import (
    get_isotopologue_fates,
    predict_isotope_pattern,
    search_isotopologue,
)
from agentic_corems.agent.tools.database import check_element_constraints, query_alternative_formulas
from agentic_corems.agent.tools.recommendation import (
    estimate_parameter_impact,
    suggest_reanalysis,
)
from agentic_corems.analysis.analyzer import analyze_mass_spectrum


class TestToolRegistry:
    def test_registry_populated(self):
        tools = registry.list_tools()
        assert len(tools) >= 8

    def test_list_by_category(self):
        obs = registry.list_tools("observation")
        iso = registry.list_tools("isotope")
        db = registry.list_tools("database")
        rec = registry.list_tools("recommendation")

        assert len(obs) == 2
        assert len(iso) == 3
        assert len(db) == 2
        assert len(rec) == 2

    def test_get_tool(self):
        tool = registry.get_tool("get_assignment_context")
        assert tool is not None
        assert tool.category == "observation"

    def test_to_schema(self):
        schemas = registry.to_schema()
        assert isinstance(schemas, list)
        assert len(schemas) >= 8
        for schema in schemas:
            assert "name" in schema
            assert "description" in schema
            assert "input_schema" in schema
            assert "properties" in schema["input_schema"]


class TestObservationTools:
    def test_get_assignment_context(self, simple_validated_spectrum):
        ms = simple_validated_spectrum
        result = get_assignment_context(ms, peak_index=0, formula_index=0)

        assert "mz_exp" in result
        assert "formula_string" in result
        assert "intrinsic_score" in result
        assert "error_entangled_score" in result
        assert "isotopologue_summary" in result
        assert result["isotopologue_summary"]["n_validated"] == 1

    def test_get_peak_neighborhood(self, simple_validated_spectrum):
        ms = simple_validated_spectrum
        target = ms.mspeaks[0].mz_exp
        result = get_peak_neighborhood(ms, target, window_da=1.0)

        assert isinstance(result, list)
        assert len(result) >= 1
        assert "mz_exp" in result[0]
        assert "formulas" in result[0]


class TestIsotopeTools:
    def test_predict_isotope_pattern(self):
        result = predict_isotope_pattern("C10 H17 O4", ion_charge=1, mono_abundance=10000.0)

        assert isinstance(result, list)
        assert len(result) >= 2  # mono + at least one isotopologue
        assert result[0]["is_monoisotopic"] or result[-1]["is_monoisotopic"]
        for entry in result:
            assert "mz" in entry
            assert "abundance" in entry
            assert "prob_ratio" in entry

    def test_search_isotopologue_found(self, simple_validated_spectrum):
        ms = simple_validated_spectrum
        target = ms.mspeaks[1].mz_exp  # the isotopologue peak
        result = search_isotopologue(ms, target, ppm_tolerance=5.0)

        assert result is not None
        assert "mz_exp" in result
        assert "formulas" in result

    def test_search_isotopologue_not_found(self, simple_validated_spectrum):
        ms = simple_validated_spectrum
        result = search_isotopologue(ms, target_mz=999.999, ppm_tolerance=1.0)
        assert result is None

    def test_get_isotopologue_fates(self, simple_validated_spectrum):
        ms = simple_validated_spectrum
        result = get_isotopologue_fates(ms, peak_index=0, formula_index=0)

        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0]["fate"] == "validated"


class TestDatabaseTools:
    def test_query_alternative_formulas(self, multi_assignment_spectrum):
        ms = multi_assignment_spectrum
        target = ms.mspeaks[1].mz_exp  # mono peak with 2 formulas
        result = query_alternative_formulas(ms, target, ppm_tolerance=5.0)

        assert isinstance(result, list)
        assert len(result) >= 2  # at least 2 formulas

    def test_check_element_constraints_within(self):
        used_atoms = {"C": (1, 90), "H": (4, 200), "O": (0, 20)}
        result = check_element_constraints("C10 H17 O4", used_atoms)

        assert result["all_within_range"] is True
        assert result["constraints"]["C"]["within_range"] is True

    def test_check_element_constraints_boundary(self):
        used_atoms = {"C": (1, 11), "H": (4, 200), "O": (0, 20)}
        result = check_element_constraints("C10 H17 O4", used_atoms)

        # C=10 is near max=11 (within 10% margin)
        assert result["constraints"]["C"]["near_max"] is True


class TestRecommendationTools:
    def test_estimate_parameter_impact(self, multi_assignment_spectrum):
        ms = multi_assignment_spectrum
        result = estimate_parameter_impact(
            ms, peak_index=1, formula_index=0,
            param_name="max_ppm_error", new_value=2.0,
        )

        assert "assignment_survives" in result
        assert "param_name" in result

    def test_suggest_reanalysis_with_issues(self, multi_assignment_spectrum):
        ms = multi_assignment_spectrum
        results = analyze_mass_spectrum(ms)

        # Find the mono peak result (has ion type ambiguity)
        mono_results = [r for r in results if r.peak_index == 1]
        assert len(mono_results) > 0

        suggestions = suggest_reanalysis(mono_results[0])
        assert isinstance(suggestions, list)
        assert len(suggestions) >= 1
        assert "action" in suggestions[0]
        assert "rationale" in suggestions[0]

    def test_suggest_reanalysis_clean(self, simple_validated_spectrum):
        ms = simple_validated_spectrum
        results = analyze_mass_spectrum(ms)

        suggestions = suggest_reanalysis(results[0])
        assert isinstance(suggestions, list)
        # Clean assignment may still have suggestions or "none" action
        assert all("action" in s for s in suggestions)
