"""Triage filter — selects assignments for deep agent investigation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from agentic_corems.agent.tools.recommendation import DEFAULT_TRIAGE_ELEMENTS

if TYPE_CHECKING:
    from agentic_corems.models.results import AssignmentAnalysis


# Regex to extract element symbols from a formula string (e.g., "C10 H17 Fe1 O4")
_ELEMENT_RE = re.compile(r"([A-Z][a-z]?)\d*")


@dataclass
class TriageConfig:
    """Thresholds controlling which assignments are sent to the agent."""

    triage_elements: set[str] = field(default_factory=lambda: set(DEFAULT_TRIAGE_ELEMENTS))
    min_confidence_score: float = 0.7
    min_isotopologue_similarity: float = 0.5
    min_isotopologue_found_fraction: float = 0.5
    isobaric_ambiguity_threshold: float = 0.5


def should_triage(analysis: AssignmentAnalysis, config: TriageConfig | None = None) -> bool:
    """Return True if this assignment warrants deep agent investigation.

    Triggers on ANY of:
    - Formula contains a triage element
    - CoreMS confidence score below threshold
    - CoreMS isotopologue similarity below threshold
    - Fraction of validated isotopologues below threshold (when isotopologues exist)
    - Isobaric ambiguity above threshold
    """
    if config is None:
        config = TriageConfig()

    # Trace element check
    elements = set(_ELEMENT_RE.findall(analysis.formula_string))
    if elements & config.triage_elements:
        return True

    # Low confidence
    if analysis.corems_confidence_score < config.min_confidence_score:
        return True

    # Poor isotopologue similarity
    if analysis.corems_isotopologue_similarity < config.min_isotopologue_similarity:
        return True

    # Missing isotopologues
    if analysis.n_total_isotopologues > 0:
        found_fraction = analysis.n_validated / analysis.n_total_isotopologues
        if found_fraction < config.min_isotopologue_found_fraction:
            return True

    # High isobaric competition
    if analysis.error_entangled.isobaric_ambiguity > config.isobaric_ambiguity_threshold:
        return True

    return False


def triage_assignments(
    analyses: list[AssignmentAnalysis],
    config: TriageConfig | None = None,
) -> list[AssignmentAnalysis]:
    """Filter a list of analyses to those that should be investigated by the agent."""
    if config is None:
        config = TriageConfig()
    return [a for a in analyses if should_triage(a, config)]
