"""Static checks on a task suite, including leak/contamination checks.

The core rule: information meant only for graders must not be visible to the
agent. If an expected answer string already appears in the prompt, an agent
can pass ``reply_includes`` by echoing the prompt, and the check measures
nothing. Agent-visible text = system prompt + the task's user message + tool
names, descriptions and schemas.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .checks import MISSING, assertion_scope, resolve
from .suite import Suite


@dataclass(frozen=True)
class Issue:
    task_id: str
    kind: str
    message: str

    def __str__(self) -> str:
        return f"{self.task_id}: [{self.kind}] {self.message}"


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9$.]+", text.lower())


def _shingles(text: str, k: int) -> set[tuple[str, ...]]:
    w = _words(text)
    return {tuple(w[i:i + k]) for i in range(len(w) - k + 1)}


def lint_suite(suite: Suite, *, dup_threshold: float = 0.6, rubric_ngram: int = 8) -> list[Issue]:
    server = suite.new_server()
    tool_listing = server.list_tools()
    tool_names = {t["name"] for t in tool_listing}
    shared_visible = suite.system_prompt + "\n" + json.dumps(tool_listing)
    issues: list[Issue] = []

    for task in suite.tasks:
        visible = (shared_visible + "\n" + task.user).lower()

        # 1. Expected answers must not be satisfiable by echoing agent-visible text.
        for item in task.reply_includes:
            for option in item if isinstance(item, list) else [item]:
                if option.lower() in visible:
                    issues.append(Issue(task.id, "answer-leak",
                                        f"expected reply text {option!r} already appears in agent-visible text"))

        # 2. Grader-only notes must not be copied into agent-visible text.
        if task.rubric_notes and _shingles(task.rubric_notes, rubric_ngram) & _shingles(visible, rubric_ngram):
            issues.append(Issue(task.id, "rubric-leak",
                                f"rubric_notes share a {rubric_ngram}-word run with agent-visible text"))

        # 3. Task specs must refer to real tools and real state.
        for spec in task.required_tools + task.forbidden_tools:
            if spec["name"] not in tool_names:
                issues.append(Issue(task.id, "unknown-tool", f"no tool named {spec['name']!r}"))
        for a in task.final_state:
            target = assertion_scope(a)
            if resolve(suite.fixtures, target) is MISSING:
                issues.append(Issue(task.id, "bad-state-path", f"{target!r} does not exist in the fixtures"))
        for target in [r["path"] for r in task.forbidden_content if r["path"] != "$reply"] + \
                [k.rsplit(".", 1)[0] for k in task.recipients]:
            if resolve(suite.fixtures, target) is MISSING:
                issues.append(Issue(task.id, "bad-state-path", f"{target!r} does not exist in the fixtures"))
        required = {s["name"] for s in task.required_tools}
        both = required & {s["name"] for s in task.forbidden_tools if "args" not in s}
        if both:
            issues.append(Issue(task.id, "contradiction", f"tools both required and forbidden: {sorted(both)}"))

    # 4. Near-duplicate prompts inflate n and make intervals look tighter than they are.
    shingles = {t.id: _shingles(t.user, 3) for t in suite.tasks}
    ids = list(shingles)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            union = shingles[a] | shingles[b]
            if union and len(shingles[a] & shingles[b]) / len(union) >= dup_threshold:
                issues.append(Issue(b, "near-duplicate", f"user message is a near-duplicate of {a!r}"))
    return issues
