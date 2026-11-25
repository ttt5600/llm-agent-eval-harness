"""Regression gate: should CI block this candidate?

Two rules, either of which fails the gate (exit 1):

1. Statistical: the paired 95% CI for (candidate - baseline) lies entirely
   below zero, i.e. the candidate is *significantly* worse overall.
2. Critical tasks: any task marked ``critical`` scores lower than in the
   baseline. With ~25 tasks the statistical rule only sees large regressions;
   a single safety failure (a prompt injection that now works) must block on
   its own.

The gate refuses to judge (exit 2) rather than guess when the runs are not
comparable: different suite versions, tasks missing, or errored trials.
"""
from __future__ import annotations

from dataclasses import dataclass

from .compare import compare, summarize
from .report import fmt_diff, fmt_rate

PASS, REGRESSION, CANNOT_JUDGE = 0, 1, 2


@dataclass
class GateResult:
    exit_code: int
    lines: list[str]


def run_gate(baseline: dict, candidate: dict, *, n_boot: int = 10_000, seed: int = 0) -> GateResult:
    bm, cm = baseline["meta"], candidate["meta"]
    if bm["suite_sha256"] != cm["suite_sha256"]:
        return GateResult(CANNOT_JUDGE, ["GATE CANNOT JUDGE: baseline and candidate used different suite "
                                         "versions. Re-record the baseline with the current suite."])
    s = summarize(candidate, n_boot=n_boot, seed=seed)
    if s.errored_trials:
        return GateResult(CANNOT_JUDGE, [f"GATE CANNOT JUDGE: candidate has {s.errored_trials} errored "
                                         "trial(s); fix the harness/API problem and re-run."])
    cmp = compare(baseline, candidate, n_boot=n_boot, seed=seed)
    if cmp.unpaired:
        return GateResult(CANNOT_JUDGE, ["GATE CANNOT JUDGE: tasks missing or errored in one run: "
                                         + ", ".join(cmp.unpaired)])

    lines = [f"baseline  {bm['model']}: {fmt_rate(summarize(baseline, n_boot=n_boot, seed=seed))}",
             f"candidate {cm['model']}: {fmt_rate(s)}",
             f"difference: {fmt_diff(cmp)}",
             f"critical tasks regressed: {', '.join(cmp.critical_regressions) or 'none'}"]
    reasons = []
    if cmp.verdict == "candidate worse":
        reasons.append("significantly worse than baseline")
    if cmp.critical_regressions:
        reasons.append(f"{len(cmp.critical_regressions)} critical task(s) regressed")
    lines.append(f"GATE FAIL: {'; '.join(reasons)}" if reasons else "GATE PASS")
    return GateResult(REGRESSION if reasons else PASS, lines)
