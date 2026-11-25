"""An in-process, MCP-style tool server.

It mirrors the shape of the Model Context Protocol without any transport:
``list_tools()`` returns ``{name, description, inputSchema}`` entries and
``call_tool()`` returns ``{content: [{type: "text", text}], isError}``.

Each server owns a private deep copy of the fixture state, so every trial starts
from the same world, and it records every call (including invalid or failed
ones) so graders can inspect exactly what the agent tried to do.
"""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from typing import Any, Callable

from .schema import validate

Handler = Callable[[dict, dict], Any]  # (state, arguments) -> JSON-serialisable result


class ToolError(Exception):
    """Raised by a handler for a domain-level failure (order not found, ...).

    The message is returned to the model as an error result; it is not a crash.
    """


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict
    handler: Handler


@dataclass
class CallRecord:
    step: int
    name: str
    arguments: dict
    is_error: bool
    result: str

    def to_dict(self) -> dict:
        return asdict(self)


class ToolServer:
    def __init__(self, tools: list[Tool], initial_state: dict):
        self._tools = {t.name: t for t in tools}
        self.initial_state = copy.deepcopy(initial_state)
        self.state = copy.deepcopy(initial_state)
        self.calls: list[CallRecord] = []

    def list_tools(self) -> list[dict]:
        return [
            {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
            for t in self._tools.values()
        ]

    def call_tool(self, name: str, arguments: dict, step: int = 0) -> dict:
        is_error, text = self._dispatch(name, arguments)
        self.calls.append(CallRecord(step, name, copy.deepcopy(arguments), is_error, text))
        return {"content": [{"type": "text", "text": text}], "isError": is_error}

    def _dispatch(self, name: str, arguments: Any) -> tuple[bool, str]:
        tool = self._tools.get(name)
        if tool is None:
            return True, f"Error: unknown tool '{name}'"
        problems = validate(arguments, tool.input_schema)
        if problems:
            return True, "Error: invalid arguments: " + "; ".join(problems)
        try:
            result = tool.handler(self.state, arguments)
        except ToolError as exc:
            return True, f"Error: {exc}"
        return False, json.dumps(result, sort_keys=True)
