"""Tests for reasoning loop, verdict parsing, and tool dispatch."""

import json
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pytest

from agentic_corems.agent.verdict import (
    AgentVerdict,
    ConfidenceLevel,
    ToolCall,
    parse_verdict,
)
from agentic_corems.agent.reasoning_loop import (
    ReasoningConfig,
    _build_tool_dispatch,
    _execute_tool,
    run_reasoning_loop,
)
from agentic_corems.models.isotopologue_fate import IsotopologueFate, IsotopologueFateRecord
from agentic_corems.models.results import AssignmentAnalysis
from agentic_corems.models.uncertainty import (
    ErrorEntangledUncertaintyScore,
    IntrinsicUncertaintyScore,
)


def _make_analysis() -> AssignmentAnalysis:
    """Create a minimal AssignmentAnalysis for testing."""
    return AssignmentAnalysis(
        peak_index=1,
        formula_index=0,
        mz_exp=244.1305,
        formula_string="C12 H19 O5",
        ion_type="[M+H]+",
        corems_confidence_score=0.5,
        corems_isotopologue_similarity=0.3,
        intrinsic=IntrinsicUncertaintyScore(0.2, 0.1, 0.5),
        error_entangled=ErrorEntangledUncertaintyScore(0.3, 0.5, 0.6, 0.4),
        isotopologue_fates=[
            IsotopologueFateRecord(
                fate=IsotopologueFate.VALIDATED,
                isotopologue_formula="C11 H19 O5 13C1",
                expected_mz=245.134,
                expected_abundance=2600.0,
                prob_ratio=0.13,
                observed_mz=245.1341,
                observed_abundance=2500.0,
            ),
        ],
    )


# --- Mock Anthropic response helpers ---

@dataclass
class _MockTextBlock:
    type: str = "text"
    text: str = ""


@dataclass
class _MockToolUseBlock:
    type: str = "tool_use"
    id: str = "tool_1"
    name: str = ""
    input: dict = None

    def __post_init__(self):
        if self.input is None:
            self.input = {}


@dataclass
class _MockUsage:
    input_tokens: int = 100
    output_tokens: int = 200


@dataclass
class _MockResponse:
    content: list = None
    stop_reason: str = "end_turn"
    usage: _MockUsage = None

    def __post_init__(self):
        if self.content is None:
            self.content = []
        if self.usage is None:
            self.usage = _MockUsage()


class TestParseVerdict:
    """Test verdict parsing from LLM text."""

    def test_valid_json_block(self):
        text = '''Here is my verdict:

```json
{
  "confidence": "high",
  "assessment": "Assignment is well-supported by isotopologue evidence.",
  "evidence_summary": "2/2 isotopologues validated.",
  "recommended_actions": ["none"]
}
```'''
        analysis = _make_analysis()
        verdict = parse_verdict(text, analysis, [])

        assert verdict.confidence == ConfidenceLevel.HIGH
        assert "well-supported" in verdict.assessment
        assert verdict.peak_index == 1
        assert verdict.formula_string == "C12 H19 O5"

    def test_json_without_fence(self):
        text = '{"confidence": "medium", "assessment": "Moderate support.", "evidence_summary": "1 validated.", "recommended_actions": []}'
        analysis = _make_analysis()
        verdict = parse_verdict(text, analysis, [])

        assert verdict.confidence == ConfidenceLevel.MEDIUM

    def test_malformed_json_fallback(self):
        text = "I think this assignment looks okay but I'm not sure."
        analysis = _make_analysis()
        tool_history = [ToolCall("get_assignment_context", {"peak_index": 1}, {})]
        verdict = parse_verdict(text, analysis, tool_history)

        assert verdict.confidence == ConfidenceLevel.VERY_LOW
        assert "I think this assignment" in verdict.assessment
        assert "manual_review" in verdict.recommended_actions
        assert len(verdict.tool_calls) == 1

    def test_invalid_confidence_level_fallback(self):
        text = '```json\n{"confidence": "super_high", "assessment": "Great!", "evidence_summary": "All good."}\n```'
        analysis = _make_analysis()
        verdict = parse_verdict(text, analysis, [])

        assert verdict.confidence == ConfidenceLevel.VERY_LOW
        assert verdict.assessment == "Great!"

    def test_json_missing_assessment_key(self):
        text = '```json\n{"confidence": "high", "note": "incomplete"}\n```'
        analysis = _make_analysis()
        verdict = parse_verdict(text, analysis, [])

        # Missing "assessment" key → fallback
        assert verdict.confidence == ConfidenceLevel.VERY_LOW


class TestExecuteTool:
    """Test tool dispatch with context injection."""

    def test_ms_tool_injection(self):
        """Tools in _MS_TOOLS get mass_spectrum as first arg."""
        mock_ms = MagicMock()
        analysis = _make_analysis()

        mock_fn = MagicMock(return_value={"result": "ok"})
        dispatch = {"get_peak_neighborhood": mock_fn}

        result = _execute_tool(
            "get_peak_neighborhood",
            {"target_mz": 244.13},
            mock_ms, analysis, dispatch,
        )

        mock_fn.assert_called_once_with(mock_ms, target_mz=244.13)
        assert result == {"result": "ok"}

    def test_suggest_reanalysis_injection(self):
        """suggest_reanalysis receives analysis directly, ignoring LLM args."""
        mock_ms = MagicMock()
        analysis = _make_analysis()

        mock_fn = MagicMock(return_value=[{"action": "none"}])
        dispatch = {"suggest_reanalysis": mock_fn}

        result = _execute_tool(
            "suggest_reanalysis",
            {"peak_index": 99, "formula_index": 99},  # ignored
            mock_ms, analysis, dispatch,
        )

        mock_fn.assert_called_once_with(analysis)

    def test_standalone_tool(self):
        """Standalone tools get only LLM args."""
        mock_ms = MagicMock()
        analysis = _make_analysis()

        mock_fn = MagicMock(return_value=[{"mz": 244.13}])
        dispatch = {"predict_isotope_pattern": mock_fn}

        result = _execute_tool(
            "predict_isotope_pattern",
            {"formula_string": "C12 H19 O5", "ion_charge": 1, "mono_abundance": 20000.0},
            mock_ms, analysis, dispatch,
        )

        mock_fn.assert_called_once_with(
            formula_string="C12 H19 O5", ion_charge=1, mono_abundance=20000.0
        )


class TestBuildToolDispatch:
    """Test that dispatch map contains all expected tools."""

    def test_all_tools_present(self):
        dispatch = _build_tool_dispatch()
        expected = {
            "get_assignment_context",
            "get_peak_neighborhood",
            "predict_isotope_pattern",
            "search_isotopologue",
            "get_isotopologue_fates",
            "query_alternative_formulas",
            "check_element_constraints",
            "estimate_parameter_impact",
            "suggest_reanalysis",
        }
        assert set(dispatch.keys()) == expected

    def test_all_values_callable(self):
        dispatch = _build_tool_dispatch()
        for name, fn in dispatch.items():
            assert callable(fn), f"{name} is not callable"


class TestRunReasoningLoop:
    """Test the full reasoning loop with mock Anthropic client."""

    def test_immediate_verdict_no_tools(self):
        """LLM responds with verdict immediately, no tool calls."""
        verdict_json = json.dumps({
            "confidence": "high",
            "assessment": "Assignment is correct.",
            "evidence_summary": "Strong isotopologue support.",
            "recommended_actions": [],
        })
        response = _MockResponse(
            content=[_MockTextBlock(text=f"```json\n{verdict_json}\n```")],
            stop_reason="end_turn",
        )

        mock_client = MagicMock()
        mock_client.messages.create.return_value = response

        analysis = _make_analysis()
        mock_ms = MagicMock()

        verdict = run_reasoning_loop(mock_ms, analysis, client=mock_client)

        assert verdict.confidence == ConfidenceLevel.HIGH
        assert verdict.assessment == "Assignment is correct."
        assert len(verdict.tool_calls) == 0
        assert mock_client.messages.create.call_count == 1

    def test_tool_call_then_verdict(self):
        """LLM makes one tool call, then provides verdict."""
        # First response: tool call
        tool_response = _MockResponse(
            content=[
                _MockTextBlock(text="Let me check the neighborhood."),
                _MockToolUseBlock(
                    id="call_1",
                    name="predict_isotope_pattern",
                    input={"formula_string": "C12 H19 O5", "ion_charge": 1, "mono_abundance": 20000.0},
                ),
            ],
            stop_reason="tool_use",
        )

        # Second response: verdict
        verdict_json = json.dumps({
            "confidence": "medium",
            "assessment": "Moderate support.",
            "evidence_summary": "Pattern partially matches.",
            "recommended_actions": ["check_alternatives"],
        })
        verdict_response = _MockResponse(
            content=[_MockTextBlock(text=f"```json\n{verdict_json}\n```")],
            stop_reason="end_turn",
        )

        mock_client = MagicMock()
        mock_client.messages.create.side_effect = [tool_response, verdict_response]

        analysis = _make_analysis()
        mock_ms = MagicMock()

        with patch(
            "agentic_corems.agent.reasoning_loop._build_tool_dispatch"
        ) as mock_dispatch:
            mock_fn = MagicMock(return_value=[{"mz": 244.13, "abundance": 20000.0}])
            mock_dispatch.return_value = {"predict_isotope_pattern": mock_fn}

            verdict = run_reasoning_loop(mock_ms, analysis, client=mock_client)

        assert verdict.confidence == ConfidenceLevel.MEDIUM
        assert len(verdict.tool_calls) == 1
        assert verdict.tool_calls[0].tool_name == "predict_isotope_pattern"
        assert mock_client.messages.create.call_count == 2

    def test_max_turns_exhaustion(self):
        """Loop exhausts max_turns and returns fallback verdict."""
        # Always return a tool call (never end_turn)
        tool_response = _MockResponse(
            content=[
                _MockToolUseBlock(
                    id="call_1",
                    name="predict_isotope_pattern",
                    input={"formula_string": "C12 H19 O5", "ion_charge": 1, "mono_abundance": 20000.0},
                ),
            ],
            stop_reason="tool_use",
        )

        mock_client = MagicMock()
        mock_client.messages.create.return_value = tool_response

        analysis = _make_analysis()
        mock_ms = MagicMock()
        config = ReasoningConfig(max_turns=2)

        with patch(
            "agentic_corems.agent.reasoning_loop._build_tool_dispatch"
        ) as mock_dispatch:
            mock_fn = MagicMock(return_value=[{"mz": 244.13}])
            mock_dispatch.return_value = {"predict_isotope_pattern": mock_fn}

            verdict = run_reasoning_loop(
                mock_ms, analysis, client=mock_client, config=config
            )

        assert verdict.confidence == ConfidenceLevel.LOW
        assert "maximum reasoning turns exhausted" in verdict.assessment
        assert len(verdict.tool_calls) == 2
        assert mock_client.messages.create.call_count == 2

    def test_tool_error_handling(self):
        """Tool execution errors are captured and sent back to LLM."""
        # First response: tool call that will fail
        tool_response = _MockResponse(
            content=[
                _MockToolUseBlock(
                    id="call_1",
                    name="get_assignment_context",
                    input={"peak_index": 999, "formula_index": 0},
                ),
            ],
            stop_reason="tool_use",
        )

        # Second response: verdict after error
        verdict_json = json.dumps({
            "confidence": "low",
            "assessment": "Could not retrieve context.",
            "evidence_summary": "Tool error encountered.",
            "recommended_actions": ["manual_review"],
        })
        verdict_response = _MockResponse(
            content=[_MockTextBlock(text=f"```json\n{verdict_json}\n```")],
            stop_reason="end_turn",
        )

        mock_client = MagicMock()
        mock_client.messages.create.side_effect = [tool_response, verdict_response]

        analysis = _make_analysis()
        mock_ms = MagicMock()

        with patch(
            "agentic_corems.agent.reasoning_loop._build_tool_dispatch"
        ) as mock_dispatch:
            mock_fn = MagicMock(side_effect=IndexError("peak index out of range"))
            mock_dispatch.return_value = {"get_assignment_context": mock_fn}

            verdict = run_reasoning_loop(mock_ms, analysis, client=mock_client)

        assert verdict.confidence == ConfidenceLevel.LOW
        assert len(verdict.tool_calls) == 1
        assert "error" in verdict.tool_calls[0].result

    def test_token_tracking(self):
        """Total tokens are accumulated across turns."""
        response = _MockResponse(
            content=[_MockTextBlock(text='```json\n{"confidence": "high", "assessment": "ok", "evidence_summary": "ok"}\n```')],
            stop_reason="end_turn",
            usage=_MockUsage(input_tokens=500, output_tokens=300),
        )

        mock_client = MagicMock()
        mock_client.messages.create.return_value = response

        analysis = _make_analysis()
        mock_ms = MagicMock()

        verdict = run_reasoning_loop(mock_ms, analysis, client=mock_client)
        assert verdict.total_tokens == 800

    def test_missing_anthropic_raises_import_error(self):
        """When anthropic isn't installed and no client provided, gives clear error."""
        analysis = _make_analysis()
        mock_ms = MagicMock()

        with patch.dict("sys.modules", {"anthropic": None}):
            with patch("builtins.__import__", side_effect=ImportError("No module named 'anthropic'")):
                with pytest.raises(ImportError, match="anthropic"):
                    run_reasoning_loop(mock_ms, analysis, client=None)


class TestAgentVerdictToDict:
    """Test verdict serialization."""

    def test_to_dict_round_trip(self):
        verdict = AgentVerdict(
            peak_index=1,
            formula_index=0,
            mz_exp=244.13,
            formula_string="C12 H19 O5",
            confidence=ConfidenceLevel.HIGH,
            assessment="Correct assignment.",
            evidence_summary="Strong support.",
            recommended_actions=["none"],
            tool_calls=[ToolCall("get_assignment_context", {"peak_index": 1}, {"mz": 244.13})],
            reasoning_steps=["Observed assignment context."],
            model="claude-sonnet-4-20250514",
            total_tokens=800,
        )
        d = verdict.to_dict()

        assert d["confidence"] == "high"
        assert d["peak_index"] == 1
        assert len(d["tool_calls"]) == 1
        assert d["tool_calls"][0]["tool_name"] == "get_assignment_context"
        assert d["total_tokens"] == 800
