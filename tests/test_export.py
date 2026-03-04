"""Tests for DataFrame export."""

import pandas as pd

from agentic_corems.analysis.analyzer import analyze_mass_spectrum
from agentic_corems.export.dataframe_export import (
    isotopologue_fates_to_dataframe,
    results_to_dataframe,
)


class TestExport:
    def test_results_to_dataframe(self, simple_validated_spectrum):
        results = analyze_mass_spectrum(simple_validated_spectrum)
        df = results_to_dataframe(results)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert "formula_string" in df.columns
        assert "intrinsic_score" in df.columns
        assert "error_entangled_score" in df.columns
        assert "n_validated" in df.columns

    def test_results_empty(self):
        df = results_to_dataframe([])
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0

    def test_isotopologue_fates_dataframe(self, simple_validated_spectrum):
        results = analyze_mass_spectrum(simple_validated_spectrum)
        df = isotopologue_fates_to_dataframe(results)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert "fate" in df.columns
        assert "parent_formula" in df.columns
        assert "expected_mz" in df.columns
        assert df.iloc[0]["fate"] == "validated"

    def test_isotopologue_fates_empty(self):
        df = isotopologue_fates_to_dataframe([])
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0

    def test_multi_assignment_export(self, multi_assignment_spectrum):
        results = analyze_mass_spectrum(multi_assignment_spectrum)
        df = results_to_dataframe(results)
        fates_df = isotopologue_fates_to_dataframe(results)

        # Should have multiple rows
        assert len(df) >= 2
        assert len(fates_df) >= 1
