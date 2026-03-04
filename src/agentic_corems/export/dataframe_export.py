"""Export analysis results to pandas DataFrames."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from agentic_corems.models.results import AssignmentAnalysis


def results_to_dataframe(results: list[AssignmentAnalysis]) -> pd.DataFrame:
    """Export results as one row per (peak, formula) with all scores flattened."""
    if not results:
        return pd.DataFrame()
    return pd.DataFrame([r.to_dict() for r in results])


def isotopologue_fates_to_dataframe(results: list[AssignmentAnalysis]) -> pd.DataFrame:
    """Export results as one row per (formula, isotopologue) with fate details."""
    rows = []
    for r in results:
        for fate in r.isotopologue_fates:
            row = {
                "peak_index": r.peak_index,
                "formula_index": r.formula_index,
                "parent_formula": r.formula_string,
                "parent_mz": r.mz_exp,
            }
            row.update(fate.to_dict())
            rows.append(row)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)
