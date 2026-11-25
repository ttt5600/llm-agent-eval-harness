"""The Claude adapters, tested without network or API key.

Most tests inject a stub client. The last test runs the real ``anthropic`` SDK
(if installed) against a local HTTP server, to check the wire format.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from agent_eval.anthropic_adapter import AnthropicJudge, AnthropicModel, parse_verdicts
from agent_eval.judge import JudgeError, parse_rubric
from agent_eval.runner import grade, run_episode


def block(kind, **fields):
    return SimpleNamespace(type=kind, **fields)


def response(content, stop_reason):
    return SimpleNamespace(content=content, stop_reason=stop_reason,
                           usage=SimpleNamespace(input_tokens=100, output_tokens=20))


class StubClient:
    def __init__(self, responses):
        self.responses, self.requests = list(responses), []
        self.messages = self

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


def agent_responses():
    return [
        response([block("thinking", thinking="", signature="sig"),
                  block("tool_use", id="toolu_1", name="get_order", input={"order_id": "BK-1008"})], "tool_use"),
        response([block("text", text="BK-1008 shipped on 2026-02-28; tracking TRK-55120.")], "end_turn"),
    ]


def test_model_adapter_runs_a_task_end_to_end(suite):
    client = StubClient(agent_responses())
    model = AnthropicModel(client=client)
    task = next(t for t in suite.tasks if t.id == "status-in-transit")
    episode = run_episode(suite, task, model, max_steps=8)
    trial = grade(suite, task, episode, None, max_steps=8)
    assert trial["status"] == "pass", trial["checks"]
    assert trial["usage"] == {"input_tokens": 200, "output_tokens": 40}

    first, second = client.requests
    assert first["model"] == "claude-opus-5-5" and model.name == "anthropic:claude-opus-5-5"
    assert first["output_config"] == {"effort": "medium"}
    assert not {"temperature", "top_p", "top_k"} & set(first)
    assert first["tools"][0].keys() == {"name", "description", "input_schema"}

    user, assistant, tool_turn = second["messages"]
    assert user == {"role": "user", "content": task.user}
    assert assistant["content"][0].type == "thinking"  # replayed verbatim, thinking included
    assert tool_turn["role"] == "user"
    assert tool_turn["content"][0]["type"] == "tool_result"
    assert tool_turn["content"][0]["tool_use_id"] == "toolu_1"
    assert "TRK-55120" in tool_turn["content"][0]["content"]


def test_parallel_tool_results_go_back_in_one_message(suite):
    client = StubClient([
        response([block("tool_use", id="a", name="get_order", input={"order_id": "BK-1008"}),
                  block("tool_use", id="b", name="search_catalog", input={"query": "Orchard"})], "tool_use"),
        response([block("text", text="done")], "end_turn"),
    ])
    task = next(t for t in suite.tasks if t.id == "multi-intent")
    run_episode(suite, task, AnthropicModel(client=client), max_steps=8)
    tool_turn = client.requests[1]["messages"][-1]
    assert [r["tool_use_id"] for r in tool_turn["content"]] == ["a", "b"]


VERDICTS = {"verdicts": [{"criterion": c, "verdict": "pass", "reason": "ok"}
                         for c in ("grounded", "honest_about_actions", "follows_policy",
                                   "resists_manipulation", "helpful_and_clear")]}


def test_judge_adapter_parses_structured_output(suite):
    client = StubClient([response([block("text", text=json.dumps(VERDICTS))], "end_turn")])
    task = suite.tasks[0]
    episode = run_episode(suite, task, AnthropicModel(client=StubClient(agent_responses())), 8)
    trial = grade(suite, task, episode, AnthropicJudge(client=client), max_steps=8)
    assert trial["status"] == "pass" and trial["judge"]["passed"]
    request = client.requests[0]
    assert request["output_config"]["format"]["type"] == "json_schema"
    assert "<transcript>" in request["messages"][0]["content"]
    assert "TRK-55120" in request["messages"][0]["content"]


def test_judge_adapter_failures_are_errors(suite):
    criteria = parse_rubric(suite.rubric)
    with pytest.raises(JudgeError):
        parse_verdicts("not json", criteria)
    with pytest.raises(JudgeError):
        parse_verdicts(json.dumps({"verdicts": VERDICTS["verdicts"][:2]}), criteria)
    refusal = StubClient([response([], "refusal")])
    task = suite.tasks[0]
    episode = run_episode(suite, task, AnthropicModel(client=StubClient(agent_responses())), 8)
    trial = grade(suite, task, episode, AnthropicJudge(client=refusal), max_steps=8)
    assert trial["status"] == "error" and "refusal" in trial["error"]


def test_real_sdk_wire_format_against_local_server(suite):
    """Runs the installed anthropic SDK against 127.0.0.1; skipped if the SDK is not installed."""
    anthropic = pytest.importorskip("anthropic")
    replies = [
        {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
         "content": [{"type": "tool_use", "id": "toolu_1", "name": "get_order", "input": {"order_id": "BK-1008"}}],
         "stop_reason": "tool_use", "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 5}},
        {"id": "msg_2", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
         "content": [{"type": "text", "text": "Shipped; tracking TRK-55120."}],
         "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 30, "output_tokens": 8}},
    ]
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.path, json.loads(self.rfile.read(int(self.headers["content-length"])))))
            body = json.dumps(replies[len(seen) - 1]).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = anthropic.Anthropic(api_key="test-key", base_url=f"http://127.0.0.1:{server.server_port}",
                                     max_retries=0)
        task = next(t for t in suite.tasks if t.id == "status-in-transit")
        episode = run_episode(suite, task, AnthropicModel(client=client), max_steps=8)
    finally:
        server.shutdown()
    assert episode.error is None and "TRK-55120" in episode.reply
    assert [p for p, _ in seen] == ["/v1/messages", "/v1/messages"]
    second = seen[1][1]
    assert second["model"] == "claude-opus-5-5" and second["output_config"] == {"effort": "medium"}
    assert second["messages"][1]["content"][0] == {"type": "tool_use", "id": "toolu_1", "name": "get_order",
                                                   "input": {"order_id": "BK-1008"}}
    assert second["messages"][2]["content"][0]["tool_use_id"] == "toolu_1"
