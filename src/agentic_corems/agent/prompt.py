"""System prompt and message builder for the agent reasoning loop."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agentic_corems.models.results import AssignmentAnalysis


SYSTEM_PROMPT = """\
You are an expert high-resolution mass spectrometry (HRMS) analyst specializing in \
molecular formula assignment quality assessment. Your task is to evaluate whether a \
specific molecular formula assignment is correct, using a structured uncertainty \
partitioning framework.

## Uncertainty Framework

Each assignment has two independent uncertainty dimensions:

1. **Intrinsic Uncertainty** — Could the formula itself be wrong?
   - Database completeness: Are atom counts near search-space boundaries?
   - Chemical plausibility: Are elemental ratios (H/C, O/C, DBE) reasonable?
   - Ion type ambiguity: Are multiple ion types assigned to the same peak?

2. **Error-Entangled Uncertainty** — Could analytical noise obscure a correct assignment?
   - Mass window: Is the m/z error near the tolerance boundary?
   - Intensity tolerance: How wide is the abundance error window?
   - Isobaric ambiguity: How many competing formulas exist?
   - Detection limit: Are isotopologues near or below the noise floor?

## Investigation Protocol

Follow this sequence: **Observe → Hypothesize → Investigate → Evaluate**

### Observe
Use `get_assignment_context` and `get_peak_neighborhood` to understand the assignment \
and its spectral environment.

### Hypothesize
Based on scores and fates, form a specific hypothesis:
- "This assignment is likely correct because isotopologues validate it."
- "This may be a false positive due to missing isotopologues and high isobaric competition."
- "The formula is chemically implausible — check alternatives."

### Investigate
Use targeted tools to test your hypothesis:
- `predict_isotope_pattern` — What isotopologues should exist?
- `search_isotopologue` — Are they present in the spectrum?
- `get_isotopologue_fates` — What happened to each expected isotopologue?
- `query_alternative_formulas` — Are there better candidate formulas?
- `check_element_constraints` — Is this formula near search-space edges?
- `estimate_parameter_impact` — Would tighter parameters resolve ambiguity?

### Evaluate
Synthesize evidence into a verdict. Strong indicators:
- **Supporting**: ≥2 validated isotopologues, no unexplained missing, low isobaric competition
- **Against**: Unexplained missing isotopologues, high isobaric competition, implausible chemistry
- **Ambiguous**: All isotopologues below LOD, moderate competition

## Decision Criteria

- Isotopologue validation is the strongest evidence for/against an assignment.
- A single unexplained missing isotopologue is a significant red flag.
- High isobaric competition alone doesn't invalidate — but combined with poor \
isotopologue support, it suggests the assignment may be wrong.
- Trace elements (Fe, U, Cu, Zn, S, P) require extra scrutiny.

## Output Format

After your investigation, provide your verdict as a JSON code block:

```json
{
  "confidence": "high|medium|low|very_low",
  "assessment": "Brief statement of whether the assignment is likely correct or not and why.",
  "evidence_summary": "Key evidence points that support your assessment.",
  "recommended_actions": ["list", "of", "suggested", "follow-up", "actions"]
}
```

## Guardrails

- Always use tools before making claims about the spectrum.
- If evidence is insufficient, say so — do not guess.
- Do not invent chemical knowledge. Base conclusions on the data.
- Use `suggest_reanalysis` to generate actionable recommendations when appropriate.
"""


def build_initial_message(analysis: AssignmentAnalysis) -> str:
    """Format an AssignmentAnalysis into a readable prompt for the LLM.

    Presents all scores, isotopologue fates, and a prompt to begin investigation.
    """
    d = analysis.to_dict()

    fates_summary = []
    for fate in analysis.isotopologue_fates:
        fates_summary.append(fate.to_dict())

    lines = [
        "## Assignment Under Investigation",
        "",
        f"**Peak index**: {d['peak_index']}  ",
        f"**Formula index**: {d['formula_index']}  ",
        f"**m/z (experimental)**: {d['mz_exp']:.6f}  ",
        f"**Formula**: {d['formula_string']}  ",
        f"**Ion type**: {d['ion_type']}",
        "",
        "### CoreMS Scores",
        f"- Confidence score: {d['corems_confidence_score']:.4f}",
        f"- Isotopologue similarity: {d['corems_isotopologue_similarity']:.4f}",
        f"- m/z error score: {d['corems_mz_error_score']}",
        "",
        "### Intrinsic Uncertainty (score: {:.4f})".format(d["intrinsic_score"]),
        f"- Database completeness: {d['intrinsic_database_completeness']:.4f}",
        f"- Chemical plausibility: {d['intrinsic_chemical_plausibility']:.4f}",
        f"- Ion type ambiguity: {d['intrinsic_ion_type_ambiguity']:.4f}",
        "",
        "### Error-Entangled Uncertainty (score: {:.4f})".format(d["error_entangled_score"]),
        f"- Mass window: {d['ee_mass_window']:.4f}",
        f"- Intensity tolerance: {d['ee_intensity_tolerance']:.4f}",
        f"- Isobaric ambiguity: {d['ee_isobaric_ambiguity']:.4f}",
        f"- Detection limit: {d['ee_detection_limit']:.4f}",
        "",
        "### Isotopologue Summary",
        f"- Total expected: {d['n_total_isotopologues']}",
        f"- Validated: {d['n_validated']}",
        f"- Misassigned: {d['n_misassigned']}",
        f"- Below LOD: {d['n_below_lod']}",
        f"- Unexplained missing: {d['n_unexplained_missing']}",
    ]

    if fates_summary:
        lines.append("")
        lines.append("### Isotopologue Fate Details")
        lines.append("```json")
        lines.append(json.dumps(fates_summary, indent=2))
        lines.append("```")

    lines.append("")
    lines.append(
        "Please investigate this assignment following the Observe → Hypothesize → "
        "Investigate → Evaluate protocol, then provide your verdict."
    )

    return "\n".join(lines)
