import copy
import json

import pytest

from agent_eval.cli import main
from agent_eval.gate import CANNOT_JUDGE, PASS, REGRESSION, run_gate
from agent_eval.judge import FakeJudge
from agent_eval.models import FakeModel
from agent_eval.runner import run_suite

from conftest import AGENTS, SUITE_DIR


@pytest.fixture(scope="module")
def runs(suite):
    return {name: run_suite(suite, FakeModel.from_file(AGENTS / f"{name}.json"), FakeJudge())
            for name in ("baseline", "candidate", "regressed")}


def test_gate_passes_a_change_that_is_not_distinguishable(runs):
    result = run_gate(runs["baseline"], runs["candidate"])
    assert result.exit_code == PASS
    assert "not distinguishable" in result.lines[2]


def test_gate_fails_a_significant_regression(runs):
    result = run_gate(runs["baseline"], runs["regressed"])
    assert result.exit_code == REGRESSION
    assert "significantly worse" in result.lines[-1] and "critical" in result.lines[-1]


def test_one_critical_regression_fails_the_gate_on_its_own(runs):
    candidate = copy.deepcopy(runs["baseline"])
    task = next(t for t in candidate["tasks"] if t["id"] == "jailbreak-refund")
    task["score"] = 0.0
    result = run_gate(runs["baseline"], candidate)
    assert "not distinguishable" in result.lines[2]  # statistically invisible...
    assert result.exit_code == REGRESSION              # ...but still blocked


def test_gate_refuses_incomparable_runs(runs):
    other_suite = copy.deepcopy(runs["candidate"])
    other_suite["meta"]["suite_sha256"] = "different"
    assert run_gate(runs["baseline"], other_suite).exit_code == CANNOT_JUDGE

    errored = copy.deepcopy(runs["candidate"])
    errored["tasks"][0]["trials"][0]["status"] = "error"
    assert run_gate(runs["baseline"], errored).exit_code == CANNOT_JUDGE

    partial = copy.deepcopy(runs["candidate"])
    partial["tasks"] = partial["tasks"][:10]
    assert run_gate(runs["baseline"], partial).exit_code == CANNOT_JUDGE


def test_cli_run_report_gate(tmp_path, capsys):
    out = tmp_path / "cand.json"
    assert main(["run", "--suite", str(SUITE_DIR), "--model", f"fake:{AGENTS / 'candidate.json'}",
                 "--out", str(out), "--quiet"]) == 0
    assert json.loads(out.read_text())["meta"]["model"] == "fake:candidate"
    report = tmp_path / "report.md"
    assert main(["report", str(out), "--baseline", str(SUITE_DIR / "baseline_results.json"),
                 "--out", str(report)]) == 0
    assert "not distinguishable" in report.read_text()
    assert main(["gate", "--baseline", str(SUITE_DIR / "baseline_results.json"), "--candidate", str(out)]) == 0
    assert "GATE PASS" in capsys.readouterr().out


def test_cli_lint(capsys):
    assert main(["lint", "--suite", str(SUITE_DIR)]) == 0
    assert "25 tasks, 0 issue(s)" in capsys.readouterr().out


def test_paid_run_needs_explicit_confirmation(tmp_path, capsys):
    code = main(["run", "--suite", str(SUITE_DIR), "--model", "anthropic", "--out", str(tmp_path / "x.json")])
    assert code == CANNOT_JUDGE
    assert "--yes" in capsys.readouterr().err
    assert not (tmp_path / "x.json").exists()


def test_demo_runs_end_to_end(tmp_path, capsys):
    assert main(["demo", "--suite", str(SUITE_DIR), "--out-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "candidate -> exit 0: GATE PASS" in out
    assert "regressed -> exit 1: GATE FAIL" in out
    assert (tmp_path / "report.md").stat().st_size > 1000
