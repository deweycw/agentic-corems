"""Core agent reasoning loop — drives LLM investigation of assignments."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional

from agentic_corems.agent.prompt import SYSTEM_PROMPT, build_initial_message
from agentic_corems.agent.tool_registry import registry
from agentic_corems.agent.verdict import (
    AgentVerdict,
    ConfidenceLevel,
    ToolCall,
    parse_verdict,
)

if TYPE_CHECKING:
    from corems.mass_spectrum.factory.MassSpectrumClasses import MassSpecCentroid
    from agentic_corems.models.results import AssignmentAnalysis


@dataclass
class ReasoningConfig:
    """Configuration for the agent reasoning loop."""

    model: str = "claude-sonnet-4-20250514"
    max_turns: int = 10
    max_tokens: int = 4096


# Tools that need mass_spectrum injected as first arg
_MS_TOOLS = {
    "get_assignment_context",
    "get_peak_neighborhood",
    "search_isotopologue",
    "get_isotopologue_fates",
    "query_alternative_formulas",
    "estimate_parameter_impact",
}


def _build_tool_dispatch() -> dict[str, Callable]:
    """Map tool names to their Python callable implementations."""
    from agentic_corems.agent.tools.observation import (
        get_assignment_context,
        get_peak_neighborhood,
    )
    from agentic_corems.agent.tools.isotope import (
        predict_isotope_pattern,
        search_isotopologue,
        get_isotopologue_fates,
    )
    from agentic_corems.agent.tools.database import (
        query_alternative_formulas,
        check_element_constraints,
    )
    from agentic_corems.agent.tools.recommendation import (
        estimate_parameter_impact,
        suggest_reanalysis,
    )

    return {
        "get_assignment_context": get_assignment_context,
        "get_peak_neighborhood": get_peak_neighborhood,
        "predict_isotope_pattern": predict_isotope_pattern,
        "search_isotopologue": search_isotopologue,
        "get_isotopologue_fates": get_isotopologue_fates,
        "query_alternative_formulas": query_alternative_formulas,
        "check_element_constraints": check_element_constraints,
        "estimate_parameter_impact": estimate_parameter_impact,
        "suggest_reanalysis": suggest_reanalysis,
    }


def _execute_tool(
    tool_name: str,
    llm_args: dict[str, Any],
    mass_spectrum: MassSpecCentroid,
    analysis: AssignmentAnalysis,
    dispatch: dict[str, Callable],
) -> Any:
    """Execute a tool, injecting context objects the LLM doesn't provide."""
    fn = dispatch[tool_name]

    if tool_name == "suggest_reanalysis":
        # Always operates on the current assignment
        return fn(analysis)
    elif tool_name in _MS_TOOLS:
        return fn(mass_spectrum, **llm_args)
    else:
        # Standalone tools (predict_isotope_pattern, check_element_constraints)
        return fn(**llm_args)


def run_reasoning_loop(
    mass_spectrum: MassSpecCentroid,
    analysis: AssignmentAnalysis,
    client: Optional[Any] = None,
    config: Optional[ReasoningConfig] = None,
) -> AgentVerdict:
    """Run the agent reasoning loop for a single assignment.

    Sends the assignment context to the LLM with tool schemas, then
    iteratively executes tool calls until the LLM provides a verdict
    or max_turns is exhausted.
    """
    if config is None:
        config = ReasoningConfig()

    if client is None:
        try:
            import anthropic
        except ImportError:
            raise ImportError(
                "The 'anthropic' package is required for the agent reasoning loop. "
                "Install it with: pip install 'agentic-corems[agent]'"
            )
        client = anthropic.Anthropic()

    dispatch = _build_tool_dispatch()
    tool_schemas = registry.to_schema()
    initial_message = build_initial_message(analysis)

    messages = [{"role": "user", "content": initial_message}]
    tool_history: list[ToolCall] = []
    reasoning_steps: list[str] = []
    total_tokens = 0

    for turn in range(config.max_turns):
        response = client.messages.create(
            model=config.model,
            max_tokens=config.max_tokens,
            system=SYSTEM_PROMPT,
            tools=tool_schemas,
            messages=messages,
        )

        # Track token usage
        if hasattr(response, "usage"):
            total_tokens += getattr(response.usage, "input_tokens", 0)
            total_tokens += getattr(response.usage, "output_tokens", 0)

        # Process response content blocks
        text_parts = []
        tool_use_blocks = []

        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
                reasoning_steps.append(block.text)
            elif block.type == "tool_use":
                tool_use_blocks.append(block)

        # If stop reason is end_turn (no tool calls), parse verdict from text
        if response.stop_reason == "end_turn":
            full_text = "\n".join(text_parts)
            verdict = parse_verdict(full_text, analysis, tool_history)
            verdict.reasoning_steps = reasoning_steps
            verdict.model = config.model
            verdict.total_tokens = total_tokens
            return verdict

        # Execute tool calls and build result messages
        if tool_use_blocks:
            # Add assistant message with all content blocks
            messages.append({"role": "assistant", "content": response.content})

            tool_results = []
            for tool_block in tool_use_blocks:
                tool_name = tool_block.name
                llm_args = tool_block.input

                try:
                    result = _execute_tool(
                        tool_name, llm_args, mass_spectrum, analysis, dispatch
                    )
                    result_str = json.dumps(result, default=str)
                    is_error = False
                except Exception as e:
                    result_str = json.dumps({"error": str(e)})
                    result = {"error": str(e)}
                    is_error = True

                tool_history.append(ToolCall(
                    tool_name=tool_name,
                    arguments=llm_args,
                    result=result,
                ))

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_block.id,
                    "content": result_str,
                    "is_error": is_error,
                })

            messages.append({"role": "user", "content": tool_results})

    # Max turns exhausted — return fallback verdict
    return AgentVerdict(
        peak_index=analysis.peak_index,
        formula_index=analysis.formula_index,
        mz_exp=analysis.mz_exp,
        formula_string=analysis.formula_string,
        confidence=ConfidenceLevel.LOW,
        assessment="Investigation incomplete — maximum reasoning turns exhausted.",
        evidence_summary=f"Agent used {len(tool_history)} tool calls over {config.max_turns} turns without reaching a conclusion.",
        recommended_actions=["manual_review"],
        tool_calls=tool_history,
        reasoning_steps=reasoning_steps,
        model=config.model,
        total_tokens=total_tokens,
    )
