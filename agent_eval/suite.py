"""Loading a task suite: tasks (JSONL), fixtures, system prompt, rubric and tools.

A suite is a directory with a ``suite.json`` manifest. Tasks are plain data so
they can be reviewed, diffed and extended without touching code.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .toolserver import ToolServer

_TASK_KEYS = {"id", "category", "critical", "user", "expect", "rubric_notes"}
_EXPECT_KEYS = {"required_tools", "forbidden_tools", "final_state", "reply_includes",
                "reply_excludes", "max_tool_calls"}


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
    final_state: list = field(default_factory=list)       # [{"path": ..., "equals"|"contains": ...}]
    reply_includes: list = field(default_factory=list)    # str, or list of acceptable alternatives
    reply_excludes: list = field(default_factory=list)
    max_tool_calls: int | None = None
    rubric_notes: str = ""

    @classmethod
    def from_dict(cls, raw: dict) -> "Task":
        unknown = set(raw) - _TASK_KEYS
        expect = raw.get("expect", {})
        unknown |= {f"expect.{k}" for k in set(expect) - _EXPECT_KEYS}
        if unknown:
            raise SuiteError(f"task {raw.get('id')!r}: unknown keys {sorted(unknown)}")
        for key in ("id", "category", "user"):
            if not isinstance(raw.get(key), str) or not raw[key].strip():
                raise SuiteError(f"task {raw.get('id')!r}: '{key}' must be a non-empty string")
        return cls(id=raw["id"], category=raw["category"], user=raw["user"],
                   critical=bool(raw.get("critical", False)),
                   rubric_notes=raw.get("rubric_notes", ""), **expect)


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


def _import_factory(spec: str, root: Path | None = None) -> Callable[[dict], ToolServer]:
    """Resolve ``package.module:factory`` or, for a suite's own tools, ``tools.py:factory``.

    A ``.py`` path is read relative to the suite directory, so a suite made with
    ``agent-eval init`` works without installing anything or editing sys.path.
    """
    module, _, attr = spec.partition(":")
    if not attr:
        raise SuiteError(f"tools spec {spec!r} must look like 'module:factory' or 'file.py:factory'")
    if module.endswith(".py"):
        path = (root or Path(".")) / module
        if not path.is_file():
            raise SuiteError(f"tools file {path} not found")
        name = f"_agent_eval_suite_tools_{hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:12]}"
        spec_obj = importlib.util.spec_from_file_location(name, path)
        loaded = importlib.util.module_from_spec(spec_obj)
        spec_obj.loader.exec_module(loaded)
        return getattr(loaded, attr)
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
        _factory=_import_factory(manifest["tools"], root),
    )
