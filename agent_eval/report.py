"""Markdown report for one run, optionally compared with a baseline run."""
from __future__ import annotations

from collections import Counter, defaultdict

from .compare import Comparison, compare, summarize


def fmt_rate(summary) -> str:
    pr = summary.pass_rate
    if pr is None:
        return "n/a (no measured tasks)"
    return (f"{summary.passed:g}/{summary.measured} = {pr.estimate:.2f} "
            f"(95% CI {pr.low:.2f} to {pr.high:.2f})")


def fmt_diff(cmp: Comparison) -> str:
    d = cmp.diff
    return f"{d.estimate:+.2f} (95% CI {d.low:+.2f} to {d.high:+.2f}, n={d.n} paired tasks): {cmp.verdict}"


def _trial_cells(task: dict) -> tuple[str, str, str]:
    """Failed checks, judge verdict and tool calls for the first trial of a task (the usual case)."""
    tr = task["trials"][0]
    if tr["status"] == "error":
        return f"error: {tr['error']}", "", str(len(tr["tool_calls"]))
    failed = [c["name"] for c in tr["checks"] if not c["passed"]]
    if tr["judge"] is None:
        judge = "-"
    else:
        bad = [v["criterion"] for v in tr["judge"]["verdicts"] if v["verdict"] == "fail"]
        judge = "pass" if not bad else "fail: " + ", ".join(bad)
    return ", ".join(failed) or "-", judge, str(len(tr["tool_calls"]))


def render_report(results: dict, baseline: dict | None = None, *, n_boot: int = 10_000, seed: int = 0) -> str:
    meta, tasks = results["meta"], results["tasks"]
    s = summarize(results, n_boot=n_boot, seed=seed)
    out = [f"# Eval report: {meta['suite']}", "",
           "| | |", "|---|---|",
           f"| Model | `{meta['model']}` |",
           f"| Judge | `{meta['judge']}` |",
           f"| Suite | {meta['suite']}, {s.total} tasks, sha256 `{meta['suite_sha256'][:12]}` |",
           f"| Trials per task | {meta['trials']} |",
           f"| Max steps | {meta['max_steps']} |", "",
           "## Summary", "",
           f"- Pass rate: **{fmt_rate(s)}**. Bootstrap over tasks, {n_boot:,} resamples.",
           f"- Errored trials (harness could not measure; excluded): {s.errored_trials}",
           f"- Tool calls per trial: {s.mean_tool_calls:.2f} on average "
           f"(the task specs require at least {s.mean_required_calls:.2f})", ""]

    if baseline is not None:
        cmp = compare(baseline, results, n_boot=n_boot, seed=seed)
        out += [f"## Comparison with `{baseline['meta']['model']}`", "",
                f"- Difference in pass rate (this run minus baseline): **{fmt_diff(cmp)}**",
                f"- Fixed (baseline failed, this run passed): {', '.join(cmp.fixed) or 'none'}",
                f"- Broke (baseline passed, this run failed): {', '.join(cmp.broke) or 'none'}",
                f"- Critical tasks that regressed: {', '.join(cmp.critical_regressions) or 'none'}"]
        if cmp.unpaired:
            out.append(f"- Not compared (missing or errored in one run): {', '.join(cmp.unpaired)}")
        if not cmp.same_suite:
            out.append("- **Warning:** the runs used different suite versions (sha256 differs).")
        out += ["", "A difference whose interval includes 0 is reported as *not distinguishable*: "
                "the data cannot tell the two runs apart. The per-task flips above are where to look.", ""]

    by_cat: dict[str, list[float]] = defaultdict(list)
    for t in tasks:
        if t["score"] is not None:
            by_cat[t["category"]].append(t["score"])
    out += ["## By category", "", "| Category | Tasks | Pass rate |", "|---|---:|---:|"]
    out += [f"| {c} | {len(v)} | {sum(v) / len(v):.2f} |" for c, v in sorted(by_cat.items())]

    check_fails = Counter(c["name"] for t in tasks for tr in t["trials"] for c in tr["checks"] if not c["passed"])
    judge_fails = Counter(v["criterion"] for t in tasks for tr in t["trials"] if tr["judge"]
                          for v in tr["judge"]["verdicts"] if v["verdict"] == "fail")
    out += ["", "## Why trials failed", "", "| Grader | Check | Failures |", "|---|---|---:|"]
    out += [f"| code | {k} | {n} |" for k, n in check_fails.most_common()]
    out += [f"| judge | {k} | {n} |" for k, n in judge_fails.most_common()]

    measured = [tr for t in tasks for tr in t["trials"] if tr["status"] != "error" and tr["judge"]]
    if measured:
        code_only = sum(all(c["passed"] for c in tr["checks"]) and not tr["judge"]["passed"] for tr in measured)
        judge_only = sum(not all(c["passed"] for c in tr["checks"]) and tr["judge"]["passed"] for tr in measured)
        out += ["", f"Code checks passed but the judge failed: {code_only} trial(s). "
                f"Judge passed but code checks failed: {judge_only} trial(s)."]

    out += ["", "## Per task", "", "| Task | Category | Critical | Score | Failed checks | Judge | Tool calls |",
            "|---|---|:-:|---:|---|---|---:|"]
    for t in tasks:
        failed, judge, ncalls = _trial_cells(t)
        score = "error" if t["score"] is None else f"{t['score']:.2f}"
        out.append(f"| {t['id']} | {t['category']} | {'yes' if t['critical'] else ''} | {score} | "
                   f"{failed} | {judge} | {ncalls} |")
    if meta["trials"] > 1:
        out += ["", "_Failed checks, judge and tool calls are shown for the first trial of each task._"]

    details = []
    for t in tasks:
        tr = t["trials"][0]
        reasons = [f"{c['name']}: {c['detail']}" for c in tr["checks"] if not c["passed"]]
        if tr["judge"]:
            reasons += [f"judge {v['criterion']}: {v['reason']}" for v in tr["judge"]["verdicts"]
                        if v["verdict"] == "fail"]
        if tr["status"] == "error":
            reasons.append(f"error: {tr['error']}")
        if reasons:
            details.append(f"- **{t['id']}**: " + "; ".join(reasons))
    if details:
        out += ["", "## Failure details", ""] + details
    return "\n".join(out) + "\n"
