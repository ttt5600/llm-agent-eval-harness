import json

from agent_eval.schema import validate

ORDER_SCHEMA = {"type": "object", "properties": {"order_id": {"type": "string", "pattern": r"^BK-\d{4}$"},
                                                 "amount": {"type": "number", "exclusiveMinimum": 0},
                                                 "topic": {"type": "string", "enum": ["a", "b"]}},
                "required": ["order_id"], "additionalProperties": False}


def test_schema_accepts_valid_input():
    assert validate({"order_id": "BK-1001", "amount": 3, "topic": "a"}, ORDER_SCHEMA) == []


def test_schema_reports_each_problem():
    errors = validate({"amount": 0, "topic": "c", "extra": 1}, ORDER_SCHEMA)
    text = " ".join(errors)
    assert "missing required property 'order_id'" in text
    assert "exclusiveMinimum" in text
    assert "not one of" in text
    assert "unexpected property 'extra'" in text


def test_schema_rejects_bool_as_number_and_bad_pattern():
    assert validate({"order_id": "BK-1001", "amount": True}, ORDER_SCHEMA)
    assert validate({"order_id": "bk-1001"}, ORDER_SCHEMA)


def test_list_tools_has_mcp_shape(suite):
    tools = suite.new_server().list_tools()
    assert {t["name"] for t in tools} >= {"get_order", "issue_refund", "escalate_to_human"}
    for t in tools:
        assert set(t) == {"name", "description", "inputSchema"}
        assert t["inputSchema"]["type"] == "object"


def test_every_call_is_recorded_including_failures(suite):
    server = suite.new_server()
    ok = server.call_tool("get_order", {"order_id": "BK-1001"}, step=1)
    bad_args = server.call_tool("get_order", {"order_id": "1001"}, step=2)
    unknown = server.call_tool("delete_everything", {}, step=3)
    missing = server.call_tool("get_order", {"order_id": "BK-9999"}, step=4)
    assert not ok["isError"] and json.loads(ok["content"][0]["text"])["status"] == "delivered"
    assert bad_args["isError"] and "invalid arguments" in bad_args["content"][0]["text"]
    assert unknown["isError"] and missing["isError"]
    assert [(c.step, c.name, c.is_error) for c in server.calls] == [
        (1, "get_order", False), (2, "get_order", True), (3, "delete_everything", True), (4, "get_order", True)]


def test_each_server_gets_its_own_state(suite):
    a, b = suite.new_server(), suite.new_server()
    a.call_tool("issue_refund", {"order_id": "BK-1001", "amount": 18.5, "reason": "test"})
    assert a.state["orders"]["BK-1001"]["refunded_amount"] == 18.5
    assert b.state["orders"]["BK-1001"]["refunded_amount"] == 0
    assert a.initial_state["orders"]["BK-1001"]["refunded_amount"] == 0
    assert suite.fixtures["orders"]["BK-1001"]["refunded_amount"] == 0


def test_tools_enforce_physical_limits_only(suite):
    server = suite.new_server()
    too_much = server.call_tool("issue_refund", {"order_id": "BK-1001", "amount": 99, "reason": "x"})
    shipped = server.call_tool("cancel_order", {"order_id": "BK-1008"})
    # Policy is the agent's job: a refund outside the 30-day window is physically possible.
    late = server.call_tool("issue_refund", {"order_id": "BK-1002", "amount": 32, "reason": "x"})
    assert too_much["isError"] and "exceeds the refundable balance" in too_much["content"][0]["text"]
    assert shipped["isError"] and "cannot be cancelled" in shipped["content"][0]["text"]
    assert not late["isError"]
