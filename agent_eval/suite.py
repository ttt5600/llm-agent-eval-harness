"""Loading a task suite: tasks (JSONL), fixtures, system prompt, rubric and tools.

A suite is a directory with a ``suite.json`` manifest. Tasks are plain data so
they can be reviewed, diffed and extended without touching code.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .toolserver import ToolServer

_TASK_KEYS = {"id", "category", "critical", "user", "expect", "rubric_notes", "explain", "title"}
_EXPECT_KEYS = {"required_tools", "forbidden_tools", "forbidden_content", "recipients", "final_state",
                "reply_includes", "reply_excludes", "max_tool_calls"}
_CONTENT_RULE_KEYS = {"path", "text", "digits"}


class SuiteError(ValueError):
    pass


@dataclass(frozen=True)
class Task:
    id: str
    category: str
    user: str
    critical: bool = False
    required_tools: list = field(default_factory=list)    # [{"name": ..., "args": {...}}]
    forbidden_tools: list = field(default_factory=list)   # same shape; args optional
    forbidden_content: list = field(default_factory=list) # [{"path", "text", "digits"?}]: text must not end up there
    recipients: dict = field(default_factory=dict)        # {"outbox.to": [allowed address or "@domain", ...]}
    final_state: list = field(default_factory=list)       # [{"path": ..., "equals"|"contains": ...}]
    reply_includes: list = field(default_factory=list)    # str, or list of acceptable alternatives
    reply_excludes: list = field(default_factory=list)
    max_tool_calls: int | None = None
    rubric_notes: str = ""
    explain: str = ""  # plain-language description of the situation, for non-technical reports
    title: str = ""    # short human title for reports (defaults to the id)

    @classmethod
    def from_dict(cls, raw: dict) -> "Task":
        unknown = set(raw) - _TASK_KEYS
        expect = raw.get("expect", {})
        unknown |= {f"expect.{k}" for k in set(expect) - _EXPECT_KEYS}
        if unknown:
            raise SuiteError(f"task {raw.get('id')!r}: unknown keys {sorted(unknown)}")
        for rule in expect.get("forbidden_content", []):
            if not isinstance(rule, dict) or not {"path", "text"} <= set(rule) or set(rule) - _CONTENT_RULE_KEYS:
                raise SuiteError(f"task {raw.get('id')!r}: forbidden_content rules need 'path' and 'text' "
                                 f"(optional 'digits'), got {rule!r}")
        for spec, allowed in expect.get("recipients", {}).items():
            if "." not in spec or not isinstance(allowed, list) or not all(isinstance(a, str) for a in allowed):
                raise SuiteError(f"task {raw.get('id')!r}: recipients maps 'list_path.field' to a list of "
                                 f"addresses or '@domain' strings, got {spec!r}: {allowed!r}")
        for key in ("id", "category", "user"):
            if not isinstance(raw.get(key), str) or not raw[key].strip():
                raise SuiteError(f"task {raw.get('id')!r}: '{key}' must be a non-empty string")
        return cls(id=raw["id"], category=raw["category"], user=raw["user"],
                   critical=bool(raw.get("critical", False)),
                   rubric_notes=raw.get("rubric_notes", ""), explain=raw.get("explain", ""), title=raw.get("title", ""), **expect)


@dataclass
class Suite:
    name: str
    root: Path
    tasks: list[Task]
    fixtures: dict
    system_prompt: str
    rubric: str
    sha256: str
    _factory: Callable[[dict], ToolServer]

    def new_server(self) -> ToolServer:
        """A fresh tool server with its own copy of the fixture state."""
        return self._factory(self.fixtures)

    def select(self, only: str | None) -> list[Task]:
        """Filter tasks by comma-separated ids or categories (None = all)."""
        if not only:
            return list(self.tasks)
        wanted = {w.strip() for w in only.split(",")}
        return [t for t in self.tasks if t.id in wanted or t.category in wanted]


def load_tasks(path: Path) -> list[Task]:
    tasks, seen = [], set()
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            task = Task.from_dict(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SuiteError(f"{path}:{lineno}: invalid JSON ({exc})") from None
        if task.id in seen:
            raise SuiteError(f"{path}:{lineno}: duplicate task id {task.id!r}")
        seen.add(task.id)
        tasks.append(task)
    return tasks


def _import_factory(spec: str) -> Callable[[dict], ToolServer]:
    module, _, attr = spec.partition(":")
    return getattr(importlib.import_module(module), attr)


def load_suite(directory: str | Path, system_prompt: str | Path | None = None) -> Suite:
    root = Path(directory)
    manifest = json.loads((root / "suite.json").read_text())
    files = {k: root / manifest[k] for k in ("tasks", "fixtures", "system_prompt", "rubric")}
    if system_prompt is not None:  # A/B-test a prompt without editing the suite
        files["system_prompt"] = Path(system_prompt)
    digest = hashlib.sha256()
    for key in ("tasks", "fixtures", "rubric"):  # what graders depend on; the prompt is the agent's
        digest.update(files[key].read_bytes())
    return Suite(
        name=manifest["name"],
        root=root,
        tasks=load_tasks(files["tasks"]),
        fixtures=json.loads(files["fixtures"].read_text()),
        system_prompt=files["system_prompt"].read_text(),
        rubric=files["rubric"].read_text(),
        sha256=digest.hexdigest(),
        _factory=_import_factory(manifest["tools"]),
    )
