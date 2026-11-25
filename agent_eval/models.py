"""The model interface the runner drives, plus a scripted fake for offline runs.

A model receives the conversation so far (in a provider-neutral format) and the
tool listings, and returns one assistant turn: some text and zero or more tool
calls. Real providers live in their own adapter modules; see
``anthropic_adapter.py``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class ToolResult:
    call_id: str
    content: str
    is_error: bool


@dataclass
class Message:
    role: str                       # "user" | "assistant" | "tool"
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    stop_reason: str = ""
    usage: dict = field(default_factory=dict)
    # Provider-native assistant content. An adapter replays it verbatim on the next
    # request, so provider-specific blocks (e.g. thinking) survive the round trip.
    raw: Any = None


@dataclass
class ModelRequest:
    task_id: str
    system: str
    messages: list[Message]
    tools: list[dict]               # MCP-style listings: {name, description, inputSchema}


class Model(Protocol):
    name: str

    def respond(self, request: ModelRequest) -> Message: ...


class ScriptError(RuntimeError):
    """The fake model has no script for this task, or ran past its end."""


class FakeModel:
    """Replays a fixed script of assistant turns per task.

    Tool calls are scripted, but their results come from the real mock tool
    server, so final-state graders see genuine state changes. Scripts are
    deterministic, which makes every offline run byte-for-byte repeatable.

    Script file format::

        {"name": "candidate", "inherits": "baseline.json",
         "tasks": {"task-id": [
             {"tool_calls": [{"name": "get_order", "args": {"order_id": "BK-1001"}}]},
             {"text": "Your order was delivered on ..."}
         ]}}

    A turn may carry ``"repeat": n`` to stand in for a looping agent.
    """

    def __init__(self, name: str, scripts: dict[str, list[dict]]):
        self.name = name
        self.scripts = scripts

    @classmethod
    def from_file(cls, path: str | Path) -> "FakeModel":
        path = Path(path)
        spec = json.loads(path.read_text())
        scripts: dict[str, list[dict]] = {}
        if spec.get("inherits"):
            scripts.update(cls.from_file(path.parent / spec["inherits"]).scripts)
        scripts.update(spec.get("tasks", {}))
        return cls(f"fake:{spec.get('name', path.stem)}", scripts)

    def respond(self, request: ModelRequest) -> Message:
        if request.task_id not in self.scripts:
            raise ScriptError(f"no script for task {request.task_id!r}")
        turns = [t for t in self.scripts[request.task_id] for _ in range(t.get("repeat", 1))]
        index = sum(1 for m in request.messages if m.role == "assistant")
        if index >= len(turns):
            raise ScriptError(f"script for {request.task_id!r} has no turn {index + 1}")
        turn = turns[index]
        calls = [ToolCall(f"call_{index}_{j}", c["name"], c.get("args", {}))
                 for j, c in enumerate(turn.get("tool_calls", []))]
        return Message("assistant", text=turn.get("text", ""), tool_calls=calls,
                       stop_reason="tool_use" if calls else "end_turn")
