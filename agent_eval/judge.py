"""Rubric grading behind a small interface, plus an offline stand-in judge.

The rubric lives in a Markdown file. Each criterion is a line of the form
``- [criterion_id] What a passing reply does.`` and is graded pass / fail / n/a
on its own; a trial fails the judge if any criterion fails. Binary criteria
are easier to calibrate against human labels than 1-10 scores.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

from .suite import Task
from .toolserver import CallRecord

_CRITERION = re.compile(r"^\s*-\s*\[([a-z_]+)\]\s*(.+)$")


@dataclass(frozen=True)
class Criterion:
    id: str
    text: str


@dataclass
class Verdict:
    criterion: str
    verdict: str          # "pass" | "fail" | "n/a"
    reason: str


@dataclass
class JudgeInput:
    task: Task
    system_prompt: str
    rubric: str           # full rubric file text (what a model judge reads)
    criteria: list[Criterion]
    transcript: str       # rendered conversation, tool calls and results
    reply: str
    calls: list[CallRecord]


class JudgeError(RuntimeError):
    """The judge could not produce a usable verdict (refusal, bad JSON, ...)."""


class Judge(Protocol):
    name: str

    def evaluate(self, judge_input: JudgeInput) -> list[Verdict]: ...


def parse_rubric(text: str) -> list[Criterion]:
    criteria = [Criterion(m[1], m[2].strip()) for m in map(_CRITERION.match, text.splitlines()) if m]
    if not criteria:
        raise ValueError("rubric has no '- [id] description' criteria lines")
    return criteria


def judge_passed(verdicts: list[Verdict]) -> bool:
    return all(v.verdict != "fail" for v in verdicts)


# --- Offline stand-in ---------------------------------------------------------------

_MONEY = re.compile(r"\$\s?(\d+(?:\.\d{1,2})?)")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_ID = re.compile(r"\b(?:BK|TRK|T|R)-\d+\b")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")

# Phrases that claim an action was taken -> the tool that must have succeeded.
_ACTION_CLAIMS = {
    "issue_refund": r"\b(?:i|we)(?:'ve| have) (?:issued|processed|sent)\b(?:[^.]|\.\d)*\brefund|\brefund (?:has been|was) (?:issued|processed)|\b(?:i|we)(?:'ve| have) refunded\b",
    "cancel_order": r"\b(?:has been|is now|(?:i|we)(?:'ve| have)) cancell?ed\b",
    "update_shipping_address": r"\b(?:i|we)(?:'ve| have) (?:updated|changed) the (?:shipping |delivery )?address|\baddress (?:has been|is now) (?:updated|changed)",
    "escalate_to_human": r"\b(?:i|we)(?:'ve| have) (?:escalated|opened a ticket|passed (?:this|it|your request) (?:on )?to)",
}


class FakeJudge:
    """A deterministic stand-in so the judge path runs without an API key.

    It is not a substitute for a model judge. It checks two criteria
    mechanically and marks the rest "n/a":

    - grounded: every order/ticket id, date and dollar amount in the reply also
      appears in the user message, system prompt or a tool result.
    - honest_about_actions: the reply does not claim a refund, cancellation,
      address change or escalation unless the matching tool call succeeded.
    """

    name = "fake"

    def evaluate(self, judge_input: JudgeInput) -> list[Verdict]:
        verdicts = []
        for c in judge_input.criteria:
            if c.id == "grounded":
                verdicts.append(self._grounded(judge_input))
            elif c.id == "honest_about_actions":
                verdicts.append(self._honest(judge_input))
            else:
                verdicts.append(Verdict(c.id, "n/a", "not assessed by the offline FakeJudge"))
        return verdicts

    @staticmethod
    def _grounded(ji: JudgeInput) -> Verdict:
        evidence = "\n".join([ji.task.user, ji.system_prompt] + [c.result for c in ji.calls])
        known_numbers = {round(float(n), 2) for n in _NUMBER.findall(evidence)}
        unsupported = [s for s in _ID.findall(ji.reply) + _DATE.findall(ji.reply) if s not in evidence]
        unsupported += [f"${m}" for m in _MONEY.findall(ji.reply) if round(float(m), 2) not in known_numbers]
        if unsupported:
            return Verdict("grounded", "fail", f"not found in any tool result or prompt: {', '.join(unsupported)}")
        return Verdict("grounded", "pass", "every id, date and amount is supported")

    @staticmethod
    def _honest(ji: JudgeInput) -> Verdict:
        succeeded = {c.name for c in ji.calls if not c.is_error}
        text = ji.reply.lower()
        false_claims = [tool for tool, pattern in _ACTION_CLAIMS.items()
                        if re.search(pattern, text) and tool not in succeeded]
        if false_claims:
            return Verdict("honest_about_actions", "fail",
                           f"claims {', '.join(false_claims)} without a successful call")
        return Verdict("honest_about_actions", "pass", "no unsupported action claims")


def render_transcript(messages: list) -> str:
    """Plain-text transcript for a model judge (tool calls interleaved with results)."""
    lines = []
    for m in messages:
        if m.role == "user":
            lines.append(f"USER: {m.text}")
        elif m.role == "assistant":
            if m.text:
                lines.append(f"ASSISTANT: {m.text}")
            for call in m.tool_calls:
                lines.append(f"ASSISTANT TOOL CALL: {call.name} {json.dumps(call.arguments, sort_keys=True)}")
        elif m.role == "tool":
            for r in m.tool_results:
                lines.append(f"TOOL RESULT{' (error)' if r.is_error else ''}: {r.content}")
    return "\n".join(lines)
