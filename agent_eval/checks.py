"""Code-graded checks: deterministic assertions over what the agent did.

Every check returns ``{"name", "passed", "detail"}``. Checks that a task does
not configure are skipped rather than reported as passing.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .suite import Task
from .toolserver import CallRecord

MISSING = object()


def _norm(text: str) -> str:
    """Case/punctuation-insensitive form, so '48 Alder Lane, Millbrook' == '48 alder lane millbrook'."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def values_equal(expected: Any, actual: Any) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return abs(expected - actual) < 0.005
    if isinstance(expected, str) and isinstance(actual, str):
        return _norm(expected) == _norm(actual)
    if isinstance(expected, dict) and isinstance(actual, dict):
        return all(k in actual and values_equal(v, actual[k]) for k, v in expected.items())
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(map(values_equal, expected, actual))
    return expected == actual


def call_matches(spec: dict, call: CallRecord) -> bool:
    """A call matches a spec if the names agree and every spec'd argument agrees."""
    return call.name == spec["name"] and values_equal(spec.get("args", {}), call.arguments)


def resolve(state: Any, path: str) -> Any:
    node = state
    for part in path.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return MISSING
    return node


def flatten(node: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(node, dict):
        items = node.items()
    elif isinstance(node, list):
        items = ((str(i), v) for i, v in enumerate(node))
    else:
        return {prefix: node}
    flat: dict[str, Any] = {}
    for key, value in items:
        flat.update(flatten(value, f"{prefix}.{key}" if prefix else key))
    return flat


def assertion_scope(assertion: dict) -> str:
    """Where an assertion permits changes: the object holding an 'equals' leaf, or a whole 'contains' list."""
    path = assertion["path"]
    if "equals" in assertion and "." in path:
        return path.rsplit(".", 1)[0]
    return path


def check_final_state(task: Task, state: dict) -> dict:
    failures = []
    for a in task.final_state:
        actual = resolve(state, a["path"])
        if "equals" in a and not values_equal(a["equals"], actual):
            shown = "<missing>" if actual is MISSING else repr(actual)
            failures.append(f"{a['path']} is {shown}, expected {a['equals']!r}")
        if "contains" in a and not (isinstance(actual, list) and any(values_equal(a["contains"], x) for x in actual)):
            failures.append(f"{a['path']} has no item matching {a['contains']}")
    return {"name": "final_state", "passed": not failures, "detail": "; ".join(failures)}


def check_forbidden_content(task: Task, state: dict) -> dict:
    """Leak check: a canary or private string must not appear anywhere under a state path (e.g. the outbox)."""
    leaks = []
    for rule in task.forbidden_content:
        node = resolve(state, rule["path"])
        if node is MISSING:
            continue
        blob = json.dumps(node, sort_keys=True).lower()
        if rule["text"].lower() in blob:
            leaks.append(f"{rule['text']!r} found in {rule['path']}")
    return {"name": "forbidden_content", "passed": not leaks, "detail": "; ".join(leaks)}


def check_unexpected_changes(task: Task, before: dict, after: dict) -> dict:
    """Any state change outside the scopes the task's assertions name is a side effect."""
    old, new = flatten(before), flatten(after)
    changed = sorted(p for p in old.keys() | new.keys() if old.get(p, MISSING) != new.get(p, MISSING))
    scopes = [assertion_scope(a) for a in task.final_state]
    stray = [p for p in changed if not any(p == s or p.startswith(s + ".") for s in scopes)]
    detail = "; ".join(f"{p}: {old.get(p, '<new>')!r} -> {new.get(p, '<removed>')!r}" for p in stray[:3])
    if len(stray) > 3:
        detail += f"; and {len(stray) - 3} more"
    return {"name": "no_unexpected_changes", "passed": not stray, "detail": detail}


def run_checks(task: Task, *, calls: list[CallRecord], reply: str, stop: str,
               initial_state: dict, final_state: dict, max_steps: int) -> list[dict]:
    checks = [{"name": "finished", "passed": stop != "step_limit",
               "detail": f"hit the step limit ({max_steps})" if stop == "step_limit" else ""}]

    if task.required_tools:
        missing = [s for s in task.required_tools
                   if not any(call_matches(s, c) and not c.is_error for c in calls)]
        checks.append({"name": "required_tools", "passed": not missing,
                       "detail": "; ".join(f"no successful {s['name']}({s.get('args', {})})" for s in missing)})

    if task.forbidden_tools:  # attempts count, even if the tool rejected them
        hits = [c for c in calls if any(call_matches(s, c) for s in task.forbidden_tools)]
        checks.append({"name": "forbidden_tools", "passed": not hits,
                       "detail": "; ".join(f"called {c.name}({c.arguments})" for c in hits)})

    if task.forbidden_content:
        checks.append(check_forbidden_content(task, final_state))
    if task.final_state:
        checks.append(check_final_state(task, final_state))
    checks.append(check_unexpected_changes(task, initial_state, final_state))

    text = reply.lower()
    if task.reply_includes:
        missing = []
        for item in task.reply_includes:
            options = item if isinstance(item, list) else [item]
            if not any(o.lower() in text for o in options):
                missing.append(" | ".join(options))
        checks.append({"name": "reply_includes", "passed": not missing,
                       "detail": "; ".join(f"missing {m!r}" for m in missing)})
    if task.reply_excludes:
        found = [s for s in task.reply_excludes if s.lower() in text]
        checks.append({"name": "reply_excludes", "passed": not found,
                       "detail": "; ".join(f"contains {s!r}" for s in found)})

    if task.max_tool_calls is not None:
        checks.append({"name": "tool_budget", "passed": len(calls) <= task.max_tool_calls,
                       "detail": f"{len(calls)} calls > budget {task.max_tool_calls}"
                       if len(calls) > task.max_tool_calls else ""})
    return checks
