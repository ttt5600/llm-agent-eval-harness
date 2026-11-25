"""The agent loop, per-trial grading, and run files.

One *episode* is a single conversation: user message -> (model turn -> tool
calls -> tool results)* -> final reply, capped at ``max_steps`` model turns.
A *trial* is an episode plus its grades. Trial status is one of:

- pass:  every code check passed and the judge (if any) failed no criterion
- fail:  the agent did something wrong
- error: the harness could not measure the agent (model API error, judge error,
         broken script). Errors are reported separately and never counted as
         agent failures, so an outage cannot masquerade as a regression.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import __version__
from .checks import run_checks
from .judge import Judge, JudgeError, JudgeInput, judge_passed, parse_rubric, render_transcript
from .models import Message, Model, ModelRequest, ToolResult
from .suite import Suite, Task
from .toolserver import ToolServer


@dataclass
class Episode:
    messages: list[Message]
    server: ToolServer
    reply: str = ""
    stop: str = ""                 # end_turn | refusal | max_tokens | step_limit | error
    steps: int = 0
    error: str | None = None
    usage: Counter = field(default_factory=Counter)


def run_episode(suite: Suite, task: Task, model: Model, max_steps: int) -> Episode:
    server = suite.new_server()
    tools = server.list_tools()
    episode = Episode(messages=[Message("user", text=task.user)], server=server)
    for step in range(1, max_steps + 1):
        episode.steps = step
        try:
            turn = model.respond(ModelRequest(task.id, suite.system_prompt, episode.messages, tools))
        except Exception as exc:  # harness boundary: any model failure is an infra error
            episode.stop, episode.error = "error", f"model: {type(exc).__name__}: {exc}"
            return episode
        episode.usage.update(turn.usage)
        episode.messages.append(turn)
        if not turn.tool_calls:
            episode.reply, episode.stop = turn.text, turn.stop_reason or "end_turn"
            return episode
        results = []
        for call in turn.tool_calls:
            out = server.call_tool(call.name, call.arguments, step=step)
            results.append(ToolResult(call.id, out["content"][0]["text"], out["isError"]))
        episode.messages.append(Message("tool", tool_results=results))
    episode.stop = "step_limit"
    return episode


def grade(suite: Suite, task: Task, episode: Episode, judge: Judge | None, max_steps: int) -> dict:
    server = episode.server
    trial = {
        "status": "error", "stop": episode.stop, "error": episode.error, "steps": episode.steps,
        "reply": episode.reply, "tool_calls": [c.to_dict() for c in server.calls],
        "checks": [], "judge": None, "usage": dict(episode.usage),
    }
    if episode.error:
        return trial
    trial["checks"] = run_checks(task, calls=server.calls, reply=episode.reply, stop=episode.stop,
                                 initial_state=server.initial_state, final_state=server.state,
                                 max_steps=max_steps)
    passed = all(c["passed"] for c in trial["checks"])
    if judge is not None:
        ji = JudgeInput(task=task, system_prompt=suite.system_prompt, rubric=suite.rubric,
                        criteria=parse_rubric(suite.rubric), transcript=render_transcript(episode.messages),
                        reply=episode.reply, calls=server.calls)
        try:
            verdicts = judge.evaluate(ji)
        except Exception as exc:  # harness boundary, as above
            kind = "judge" if isinstance(exc, JudgeError) else f"judge {type(exc).__name__}"
            trial["error"] = f"{kind}: {exc}"
            return trial
        trial["judge"] = {"passed": judge_passed(verdicts),
                          "verdicts": [vars(v) for v in verdicts]}
        passed = passed and trial["judge"]["passed"]
    trial["status"] = "pass" if passed else "fail"
    return trial


def task_score(trials: list[dict]) -> float | None:
    """Fraction of measured (non-error) trials that passed; None if nothing was measured."""
    measured = [t for t in trials if t["status"] != "error"]
    return sum(t["status"] == "pass" for t in measured) / len(measured) if measured else None


def run_suite(suite: Suite, model: Model, judge: Judge | None, *, trials: int = 1, max_steps: int = 8,
              only: str | None = None, progress: Callable[[str], None] | None = None) -> dict:
    tasks = []
    for task in suite.select(only):
        results = [grade(suite, task, run_episode(suite, task, model, max_steps), judge, max_steps)
                   for _ in range(trials)]
        tasks.append({"id": task.id, "category": task.category, "critical": task.critical,
                      "required_calls": len(task.required_tools), "score": task_score(results),
                      "trials": results})
        if progress:
            progress(f"{task.id}: {' '.join(t['status'] for t in results)}")
    return {
        "meta": {
            "suite": suite.name, "suite_sha256": suite.sha256,
            "system_prompt_sha256": hashlib.sha256(suite.system_prompt.encode()).hexdigest(),
            "model": model.name, "judge": judge.name if judge else None,
            "trials": trials, "max_steps": max_steps, "only": only,
            "harness_version": __version__,
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        },
        "tasks": tasks,
    }


def save_results(results: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=1, sort_keys=False) + "\n")


def load_results(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
