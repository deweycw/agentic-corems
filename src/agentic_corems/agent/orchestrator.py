"""Top-level pipeline — orchestrates scoring, triage, and agent investigation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional

from agentic_corems.agent.reasoning_loop import ReasoningConfig, run_reasoning_loop
from agentic_corems.agent.triage import TriageConfig, triage_assignments
from agentic_corems.agent.verdict import AgentVerdict
from agentic_corems.analysis.analyzer import analyze_mass_spectrum
from agentic_corems.models.uncertainty import ScoringConfig

if TYPE_CHECKING:
    from corems.mass_spectrum.factory.MassSpectrumClasses import MassSpecCentroid
    from agentic_corems.models.results import AssignmentAnalysis


@dataclass
class OrchestratorResult:
    """Complete result of an agentic analysis run."""

    all_analyses: list[AssignmentAnalysis] = field(default_factory=list)
    triaged_analyses: list[AssignmentAnalysis] = field(default_factory=list)
    verdicts: list[AgentVerdict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "n_total_assignments": len(self.all_analyses),
            "n_triaged": len(self.triaged_analyses),
            "n_verdicts": len(self.verdicts),
            "verdicts": [v.to_dict() for v in self.verdicts],
        }


def run_agentic_analysis(
    mass_spectrum: MassSpecCentroid,
    scoring_config: Optional[ScoringConfig] = None,
    triage_config: Optional[TriageConfig] = None,
    reasoning_config: Optional[ReasoningConfig] = None,
    client: Optional[Any] = None,
    on_verdict: Optional[Callable[[AgentVerdict], None]] = None,
) -> OrchestratorResult:
    """Run the full agentic analysis pipeline.

    1. Score all assignments deterministically
    2. Triage to select assignments needing investigation
    3. Run the LLM reasoning loop on each triaged assignment
    """
    # Phase 1: deterministic scoring
    all_analyses = analyze_mass_spectrum(mass_spectrum, scoring_config)

    # Phase 2: triage
    triaged = triage_assignments(all_analyses, triage_config)

    # Phase 3: agent investigation
    verdicts = []
    for analysis in triaged:
        verdict = run_reasoning_loop(
            mass_spectrum, analysis, client=client, config=reasoning_config
        )
        verdicts.append(verdict)
        if on_verdict is not None:
            on_verdict(verdict)

    return OrchestratorResult(
        all_analyses=all_analyses,
        triaged_analyses=triaged,
        verdicts=verdicts,
    )
