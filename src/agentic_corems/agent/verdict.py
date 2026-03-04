"""Verdict data model for agent reasoning loop outputs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class ConfidenceLevel(Enum):
    """Agent confidence in its assessment of a formula assignment."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    VERY_LOW = "very_low"


@dataclass
class ToolCall:
    """Record of a single tool invocation during the reasoning loop."""

    tool_name: str
    arguments: dict[str, Any]
    result: Any


@dataclass
class AgentVerdict:
    """Structured verdict produced by the agent for one assignment."""

    # Identity
    peak_index: int
    formula_index: int
    mz_exp: float
    formula_string: str

    # Verdict
    confidence: ConfidenceLevel
    assessment: str
    evidence_summary: str
    recommended_actions: list[str] = field(default_factory=list)

    # Trace
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning_steps: list[str] = field(default_factory=list)
    model: str = ""
    total_tokens: int = 0

    def to_dict(self) -> dict:
        return {
            "peak_index": self.peak_index,
            "formula_index": self.formula_index,
            "mz_exp": self.mz_exp,
            "formula_string": self.formula_string,
            "confidence": self.confidence.value,
            "assessment": self.assessment,
            "evidence_summary": self.evidence_summary,
            "recommended_actions": self.recommended_actions,
            "tool_calls": [
                {"tool_name": tc.tool_name, "arguments": tc.arguments, "result": tc.result}
                for tc in self.tool_calls
            ],
            "reasoning_steps": self.reasoning_steps,
            "model": self.model,
            "total_tokens": self.total_tokens,
        }


def _extract_json_block(text: str) -> Optional[dict]:
    """Extract the first JSON code block from LLM response text."""
    # Try ```json ... ``` first
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Try raw JSON object
    match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return None


def parse_verdict(
    text: str,
    analysis: Any,
    tool_history: list[ToolCall],
) -> AgentVerdict:
    """Parse an LLM response into an AgentVerdict.

    Extracts a JSON code block with keys: confidence, assessment,
    evidence_summary, recommended_actions. Falls back to VERY_LOW
    confidence with raw text if parsing fails.
    """
    base_kwargs = {
        "peak_index": analysis.peak_index,
        "formula_index": analysis.formula_index,
        "mz_exp": analysis.mz_exp,
        "formula_string": analysis.formula_string,
        "tool_calls": tool_history,
    }

    parsed = _extract_json_block(text)
    if parsed and "confidence" in parsed and "assessment" in parsed:
        try:
            confidence = ConfidenceLevel(parsed["confidence"].lower())
        except (ValueError, AttributeError):
            confidence = ConfidenceLevel.VERY_LOW

        return AgentVerdict(
            **base_kwargs,
            confidence=confidence,
            assessment=parsed.get("assessment", ""),
            evidence_summary=parsed.get("evidence_summary", ""),
            recommended_actions=parsed.get("recommended_actions", []),
        )

    # Fallback: couldn't parse structured verdict
    return AgentVerdict(
        **base_kwargs,
        confidence=ConfidenceLevel.VERY_LOW,
        assessment=text,
        evidence_summary="Failed to parse structured verdict from LLM response.",
        recommended_actions=["manual_review"],
    )
