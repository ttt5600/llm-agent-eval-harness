from agent_eval.cli import main
from agent_eval.compare import summarize
from agent_eval.judge import FakeJudge
from agent_eval.lint import lint_suite
from agent_eval.models import FakeModel
from agent_eval.runner import run_suite
from agent_eval.scaffold import init_suite
from agent_eval.suite import load_suite


def test_scaffold_lints_clean_and_smoke_agent_passes(tmp_path):
    root = init_suite(tmp_path / "acme")
    suite = load_suite(root)
    assert lint_suite(suite) == []
    results = run_suite(suite, FakeModel.from_file(root / "agents" / "smoke.json"), FakeJudge())
    s = summarize(results)
    assert s.errored_trials == 0
    assert s.passed == len(suite.tasks) == 4


def test_scaffold_tools_are_isolated_per_trial(tmp_path):
    suite = load_suite(init_suite(tmp_path / "acme"))
    a, b = suite.new_server(), suite.new_server()
    a.call_tool("apply_credit", {"account_id": "AC-1001", "amount": 5})
    assert b.state["accounts"]["AC-1001"]["credits"] == []


def test_init_refuses_non_empty_directory(tmp_path, capsys):
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "x.txt").write_text("keep me")
    assert main(["init", str(tmp_path / "taken")]) == 2
    assert (tmp_path / "taken" / "x.txt").read_text() == "keep me"


def test_init_cli_then_lint(tmp_path, capsys):
    assert main(["init", str(tmp_path / "s"), "--name", "demo"]) == 0
    assert main(["lint", "--suite", str(tmp_path / "s")]) == 0
    assert "demo: 4 tasks, 0 issue(s)" in capsys.readouterr().out
