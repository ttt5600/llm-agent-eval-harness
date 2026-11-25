"""Summaries of one run and paired comparisons of two runs."""
from __future__ import annotations

from dataclasses import dataclass

from .stats import Interval, bootstrap_mean, paired_bootstrap_diff, verdict


@dataclass
class Summary:
    pass_rate: Interval | None
    passed: float               # sum of task scores (= tasks passed when trials == 1)
    measured: int               # tasks with at least one non-error trial
    total: int
    errored_trials: int
    mean_tool_calls: float
    mean_required_calls: float


def summarize(results: dict, *, n_boot: int = 10_000, seed: int = 0) -> Summary:
    tasks = results["tasks"]
    scores = [t["score"] for t in tasks if t["score"] is not None]
    trials = [tr for t in tasks for tr in t["trials"]]
    measured = [tr for tr in trials if tr["status"] != "error"]
    return Summary(
        pass_rate=bootstrap_mean(scores, n_boot=n_boot, seed=seed) if scores else None,
        passed=sum(scores), measured=len(scores), total=len(tasks),
        errored_trials=len(trials) - len(measured),
        mean_tool_calls=sum(len(tr["tool_calls"]) for tr in measured) / max(1, len(measured)),
        mean_required_calls=sum(t["required_calls"] for t in tasks) / max(1, len(tasks)),
    )


@dataclass
class Comparison:
    diff: Interval
    verdict: str
    fixed: list[str]            # candidate scored higher than baseline
    broke: list[str]            # candidate scored lower
    critical_regressions: list[str]
    unpaired: list[str]         # missing from one run, or errored in either
    same_suite: bool


def compare(baseline: dict, candidate: dict, *, n_boot: int = 10_000, seed: int = 0) -> Comparison:
    base = {t["id"]: t for t in baseline["tasks"]}
    cand = {t["id"]: t for t in candidate["tasks"]}
    paired = [i for i in cand if i in base and cand[i]["score"] is not None and base[i]["score"] is not None]
    unpaired = sorted((base.keys() | cand.keys()) - set(paired))
    if not paired:
        raise ValueError("the two runs share no measured tasks")
    c = [cand[i]["score"] for i in paired]
    b = [base[i]["score"] for i in paired]
    diff = paired_bootstrap_diff(c, b, n_boot=n_boot, seed=seed)
    return Comparison(
        diff=diff,
        verdict=verdict(diff),
        fixed=[i for i in paired if cand[i]["score"] > base[i]["score"]],
        broke=[i for i in paired if cand[i]["score"] < base[i]["score"]],
        critical_regressions=[i for i in paired
                              if cand[i]["critical"] and cand[i]["score"] < base[i]["score"]],
        unpaired=unpaired,
        same_suite=baseline["meta"]["suite_sha256"] == candidate["meta"]["suite_sha256"],
    )
