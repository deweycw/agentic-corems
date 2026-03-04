# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Agentic AI workflow integrated with **CoreMS** (EMSL's open-source Python framework for HRMS data processing) to partition molecular formula assignment uncertainty in high-resolution mass spectrometry (HRMS). The system distinguishes **intrinsic uncertainty** (the formula is wrong) from **error-entangled uncertainty** (analytical noise obscures a correct assignment) for critical metal identification (Fe, U, Cu, Zn, S, P).

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
```

CoreMS is the primary dependency (local checkout at `~/CoreMS` or `~/Code/CoreMS`): https://github.com/EMSL-Computing/CoreMS

## Planned Architecture

### Core Concepts

- **Uncertainty Partitioning**: Two scores per assignment — Intrinsic Uncertainty Score (database completeness, chemical plausibility, ion type ambiguity) and Error-Entangled Uncertainty Score (mass window, intensity tolerance, isobaric ambiguity, detection limits).
- **Isotopologue Fate Tracking**: For each expected isotopologue, classify as VALIDATED, MISASSIGNED, BELOW_LOD, or UNEXPLAINED_MISSING.
- **Agent Reasoning Loop**: Observe → Hypothesize → Investigate → Evaluate, using specialized tools.

### Agent Tool Categories

- **Observation Tools**: Assignment context and peak neighborhood analysis
- **Isotope Investigation Tools**: Pattern prediction and isotopologue searching
- **Database Tools**: Alternative formula queries and constraint checking
- **Recommendation Tools**: Parameter impact estimation and reanalysis strategies

### Triage Criteria (determines which assignments get deep investigation)

- Trace element assignments (Fe, S, U, Cu, Zn)
- Low confidence scores (<0.7)
- Poor isotopologue similarity (<0.5)
- Missing expected isotopologues (<50% found)
- High isobaric competition (>3 candidate formulas)

### CoreMS Integration Points

- Post-assignment hook in `SearchMolecularFormulas` workflow
- Extension of `MolecularFormula` class with uncertainty partition data
- New `UncertaintyPartition` module
- Export extensions for partition metrics

### Development Phases

1. Deterministic uncertainty metrics and isotopologue fate detection
2. Agent tool library
3. Reasoning loop with LLM integration
4. CoreMS workflow connection with triage strategy
5. Validation on samples with known critical metal content
