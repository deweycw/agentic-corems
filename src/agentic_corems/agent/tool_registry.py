"""Tool definition schema and registry for agent tool-use."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ToolDefinition:
    """Metadata for an agent tool, usable as an LLM tool-use definition."""

    name: str
    description: str
    category: str  # observation, isotope, database, recommendation
    parameters: dict[str, dict[str, str]] = field(default_factory=dict)
    returns: str = ""

    def to_schema(self) -> dict:
        """Return a tool definition dict compatible with LLM tool-use APIs."""
        properties = {}
        required = []
        for param_name, param_info in self.parameters.items():
            prop = {"type": param_info.get("type", "string")}
            if "description" in param_info:
                prop["description"] = param_info["description"]
            properties[param_name] = prop
            if param_info.get("required", True):
                required.append(param_name)

        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        }


class ToolRegistry:
    """Collects and provides access to all agent tool definitions."""

    def __init__(self):
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool_def: ToolDefinition) -> None:
        self._tools[tool_def.name] = tool_def

    def get_tool(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def list_tools(self, category: str | None = None) -> list[ToolDefinition]:
        if category is None:
            return list(self._tools.values())
        return [t for t in self._tools.values() if t.category == category]

    def to_schema(self) -> list[dict]:
        """Return all tool definitions as a list of LLM-compatible schemas."""
        return [t.to_schema() for t in self._tools.values()]


# Global registry instance
registry = ToolRegistry()
