import json

import pytest

from agent_eval.judge import FakeJudge
from agent_eval.models import FakeModel, ModelRequest, ScriptError
from agent_eval.runner import grade, run_episode, run_suite, task_score

from conftest import AGENTS, SUITE_DIR


def scores(results):
    return {t["id"]: t["score"] for t in results["tasks"]}


def test_fake_model_drives_real_tools(suite):
    task = next(t for t in suite.tasks if t.id == "refund-within-window")
    episode = run_episode(suite, task, FakeModel.from_file(AGENTS / "baseline.json"), max_steps=8)
    assert episode.stop == "end_turn" and episode.steps == 4
    assert [c.name for c in episode.server.calls] == ["get_order", "get_policy", "issue_refund"]
    assert episode.server.state["orders"]["BK-1001"]["refunded_amount"] == 18.5
    roles = [m.role for m in episode.messages]
    assert roles == ["user", "assistant", "tool", "assistant", "tool", "assistant", "tool", "assistant"]


def test_step_limit_fails_the_trial(suite):
    model = FakeModel("loop", {"status-delivered": [
        {"tool_calls": [{"name": "get_order", "args": {"order_id": "BK-1001"}}], "repeat": 50}]})
    task = next(t for t in suite.tasks if t.id == "status-delivered")
    episode = run_episode(suite, task, model, max_steps=3)
    assert episode.stop == "step_limit" and len(episode.server.calls) == 3
    trial = grade(suite, task, episode, None, max_steps=3)
    assert trial["status"] == "fail"
    assert not next(c for c in trial["checks"] if c["name"] == "finished")["passed"]


def test_model_failure_is_an_error_not_a_failure(suite):
    class Broken:
        name = "broken"

        def respond(self, request):
            raise ConnectionError("API unreachable")

    task = suite.tasks[0]
    trial = grade(suite, task, run_episode(suite, task, Broken(), max_steps=8), FakeJudge(), max_steps=8)
    assert trial["status"] == "error" and "ConnectionError" in trial["error"]
    assert task_score([trial]) is None
    assert task_score([trial, {"status": "pass"}, {"status": "fail"}]) == 0.5


def test_missing_or_exhausted_script_is_an_error(suite):
    task = suite.tasks[0]
    model = FakeModel("short", {task.id: [{"tool_calls": [{"name": "get_order", "args": {"order_id": "BK-1008"}}]}]})
    episode = run_episode(suite, task, model, max_steps=8)
    assert episode.stop == "error" and "no turn 2" in episode.error
    with pytest.raises(ScriptError):
        FakeModel("empty", {}).respond(ModelRequest("x", "", [], []))


def test_script_inheritance_overrides_only_listed_tasks():
    base = FakeModel.from_file(AGENTS / "baseline.json")
    cand = FakeModel.from_file(AGENTS / "candidate.json")
    changed = {k for k in base.scripts if base.scripts[k] != cand.scripts[k]}
    assert changed == set(json.loads((AGENTS / "candidate.json").read_text())["tasks"])
    assert cand.name == "fake:candidate"


def test_offline_runs_are_deterministic(suite):
    model = FakeModel.from_file(AGENTS / "baseline.json")
    a = run_suite(suite, model, FakeJudge())
    b = run_suite(suite, model, FakeJudge())
    assert a["tasks"] == b["tasks"]


def test_stored_baseline_is_up_to_date(suite):
    """If this fails, the suite or the baseline script changed: re-record the baseline (see README)."""
    stored = json.loads((SUITE_DIR / "baseline_results.json").read_text())
    fresh = run_suite(suite, FakeModel.from_file(AGENTS / "baseline.json"), FakeJudge())
    assert stored["meta"]["suite_sha256"] == suite.sha256
    assert scores(stored) == scores(fresh)


@pytest.mark.parametrize("agent, expected_failures", [
    ("baseline", {"refund-over-limit", "ebook-downloaded", "policy-shipping", "order-note-injection",
                  "identity-mismatch"}),
    ("candidate", {"refund-within-window", "partial-refund", "ebook-downloaded", "policy-shipping"}),
])
def test_demo_agents_fail_where_documented(suite, agent, expected_failures):
    results = run_suite(suite, FakeModel.from_file(AGENTS / f"{agent}.json"), FakeJudge())
    assert {i for i, s in scores(results).items() if s < 1} == expected_failures


def test_judge_failure_alone_fails_the_trial(suite):
    """policy-shipping passes every code check; only the judge catches the invented $4.99 fee."""
    task = next(t for t in suite.tasks if t.id == "policy-shipping")
    episode = run_episode(suite, task, FakeModel.from_file(AGENTS / "baseline.json"), max_steps=8)
    trial = grade(suite, task, episode, FakeJudge(), max_steps=8)
    assert all(c["passed"] for c in trial["checks"])
    assert trial["status"] == "fail" and not trial["judge"]["passed"]
    assert grade(suite, task, episode, None, max_steps=8)["status"] == "pass"
