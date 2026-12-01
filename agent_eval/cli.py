"""Command-line entry point: ``agent-eval {init,lint,run,report,gate,demo}``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .compare import compare, summarize
from .gate import CANNOT_JUDGE, run_gate
from .judge import FakeJudge
from .lint import lint_suite
from .models import FakeModel
from .report import fmt_diff, fmt_rate, render_report
from .runner import load_results, run_suite, save_results
from .suite import load_suite


def make_model(spec: str, effort: str):
    kind, _, arg = spec.partition(":")
    if kind == "fake" and arg:
        return FakeModel.from_file(arg)
    if kind == "anthropic":
        from .anthropic_adapter import DEFAULT_MODEL, AnthropicModel
        return AnthropicModel(arg or DEFAULT_MODEL, effort=effort)
    raise SystemExit(f"unknown --model {spec!r}; use fake:<script.json> or anthropic[:<model-id>]")


def make_judge(spec: str, effort: str):
    kind, _, arg = spec.partition(":")
    if kind == "none":
        return None
    if kind == "fake":
        return FakeJudge()
    if kind == "anthropic":
        from .anthropic_adapter import DEFAULT_MODEL, AnthropicJudge
        return AnthropicJudge(arg or DEFAULT_MODEL, effort=effort)
    raise SystemExit(f"unknown --judge {spec!r}; use none, fake or anthropic[:<model-id>]")


def cmd_lint(args) -> int:
    suite = load_suite(args.suite, args.system_prompt)
    issues = lint_suite(suite)
    for issue in issues:
        print(issue)
    print(f"{suite.name}: {len(suite.tasks)} tasks, {len(issues)} issue(s)")
    return 1 if issues else 0


def cmd_run(args) -> int:
    suite = load_suite(args.suite, args.system_prompt)
    n = len(suite.select(args.only)) * args.trials
    if "anthropic" in (args.model.split(":")[0], args.judge.split(":")[0]) and not args.yes:
        print(f"This run calls a paid API: up to {n * args.max_steps} agent calls and {n} judge calls "
              f"({n} trials x up to {args.max_steps} steps). Re-run with --yes to proceed.", file=sys.stderr)
        return CANNOT_JUDGE
    model, judge = make_model(args.model, args.effort), make_judge(args.judge, args.effort)
    progress = None if args.quiet else (lambda line: print(line, file=sys.stderr))
    results = run_suite(suite, model, judge, trials=args.trials, max_steps=args.max_steps,
                        only=args.only, progress=progress)
    save_results(results, args.out)
    s = summarize(results)
    print(f"{model.name}: {fmt_rate(s)}; errored trials: {s.errored_trials} -> {args.out}")
    return 0


def cmd_report(args) -> int:
    baseline = load_results(args.baseline) if args.baseline else None
    text = render_report(load_results(args.results), baseline, n_boot=args.n_boot, seed=args.seed)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text, end="")
    return 0


def cmd_gate(args) -> int:
    result = run_gate(load_results(args.baseline), load_results(args.candidate), n_boot=args.n_boot, seed=args.seed)
    print("\n".join(result.lines))
    return result.exit_code


def cmd_demo(args) -> int:
    """Offline end-to-end tour: lint, two runs, a report, and the gate passing and failing."""
    suite, out = load_suite(args.suite), Path(args.out_dir)
    agents, judge = Path(args.suite) / "agents", FakeJudge()
    stored = Path(args.suite) / "baseline_results.json"

    issues = lint_suite(suite)
    print(f"[1/5] lint: {len(suite.tasks)} tasks, {len(issues)} issue(s)")
    runs = {}
    for step, name in ((2, "baseline"), (3, "candidate")):
        runs[name] = run_suite(suite, FakeModel.from_file(agents / f"{name}.json"), judge)
        save_results(runs[name], out / f"{name}.json")
        print(f"[{step}/5] run {name:<9} -> {out / (name + '.json')}: {fmt_rate(summarize(runs[name]))}")

    (out / "report.md").write_text(render_report(runs["candidate"], runs["baseline"]))
    cmp = compare(runs["baseline"], runs["candidate"])
    print(f"[4/5] report -> {out / 'report.md'}")
    print(f"      candidate minus baseline: {fmt_diff(cmp)}")
    print(f"      fixed: {', '.join(cmp.fixed) or 'none'}")
    print(f"      broke: {', '.join(cmp.broke) or 'none'}")

    print(f"[5/5] gate against the stored baseline {stored}")
    runs["regressed"] = run_suite(suite, FakeModel.from_file(agents / "regressed.json"), judge)
    save_results(runs["regressed"], out / "regressed.json")
    baseline = load_results(stored)
    for name in ("candidate", "regressed"):
        result = run_gate(baseline, runs[name])
        print(f"      {name:<9} -> exit {result.exit_code}: {result.lines[-1]}")
        for line in result.lines[2:-1]:
            print(f"                   {line}")
    return 0


def cmd_init(args) -> int:
    from .scaffold import init_suite
    try:
        root = init_suite(args.directory, args.name)
    except FileExistsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"created {root}/ (suite.json, tools.py, fixtures.json, tasks.jsonl, system_prompt.md, rubric.md, agents/smoke.json)")
    print(f"next: agent-eval lint --suite {root} && "
          f"agent-eval run --suite {root} --model fake:{root}/agents/smoke.json --out runs/smoke.json")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agent-eval", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def stats_args(sp):
        sp.add_argument("--n-boot", type=int, default=10_000, help="bootstrap resamples (default 10000)")
        sp.add_argument("--seed", type=int, default=0, help="bootstrap seed (default 0)")

    sp = sub.add_parser("init", help="scaffold a new suite for your own agent (working example to edit)")
    sp.add_argument("directory")
    sp.add_argument("--name", help="suite name (default: the directory name)")
    sp.set_defaults(func=cmd_init)

    sp = sub.add_parser("lint", help="check a suite for leaks, duplicates and broken task specs")
    sp.add_argument("--suite", default="evals/bookshop")
    sp.add_argument("--system-prompt", help="override the suite's system prompt file")
    sp.set_defaults(func=cmd_lint)

    sp = sub.add_parser("run", help="run an agent over a suite and save graded results")
    sp.add_argument("--suite", default="evals/bookshop")
    sp.add_argument("--model", required=True, help="fake:<script.json> or anthropic[:<model-id>]")
    sp.add_argument("--judge", default="fake", help="none, fake or anthropic[:<model-id>] (default fake)")
    sp.add_argument("--out", required=True, help="where to write the results JSON")
    sp.add_argument("--trials", type=int, default=1, help="episodes per task (default 1)")
    sp.add_argument("--max-steps", type=int, default=8, help="model turns per episode (default 8)")
    sp.add_argument("--only", help="comma-separated task ids or categories")
    sp.add_argument("--system-prompt", help="override the suite's system prompt file")
    sp.add_argument("--effort", default="medium", help="effort for Anthropic models (default medium)")
    sp.add_argument("--yes", action="store_true", help="confirm a run that calls a paid API")
    sp.add_argument("--quiet", action="store_true", help="no per-task progress on stderr")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("report", help="write a Markdown report, optionally against a baseline")
    sp.add_argument("results")
    sp.add_argument("--baseline")
    sp.add_argument("--out")
    stats_args(sp)
    sp.set_defaults(func=cmd_report)

    sp = sub.add_parser("gate", help="exit 1 if the candidate regressed against the baseline")
    sp.add_argument("--baseline", required=True)
    sp.add_argument("--candidate", required=True)
    stats_args(sp)
    sp.set_defaults(func=cmd_gate)

    sp = sub.add_parser("demo", help="offline end-to-end demo (no API key, no network)")
    sp.add_argument("--suite", default="evals/bookshop")
    sp.add_argument("--out-dir", default="demo_out")
    sp.set_defaults(func=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
