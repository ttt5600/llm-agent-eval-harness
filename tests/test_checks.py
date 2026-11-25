from agent_eval.checks import run_checks, values_equal
from agent_eval.suite import Task
from agent_eval.toolserver import CallRecord


def call(name, is_error=False, **arguments):
    return CallRecord(step=1, name=name, arguments=arguments, is_error=is_error, result="{}")


def checks_by_name(task, calls=(), reply="", stop="end_turn", before=None, after=None):
    before = before or {"orders": {"BK-1": {"refunded_amount": 0}}, "tickets": []}
    after = after or before
    result = run_checks(task, calls=list(calls), reply=reply, stop=stop,
                        initial_state=before, final_state=after, max_steps=8)
    return {c["name"]: c for c in result}


def test_values_equal_is_tolerant_where_it_should_be():
    assert values_equal(18.5, 18.499999)
    assert not values_equal(18.5, 18.0)
    assert values_equal("48 Alder Lane, Millbrook MB3 2QT", "48 alder lane millbrook mb3 2qt")
    assert values_equal({"order_id": "BK-1"}, {"order_id": "BK-1", "amount": 3})  # subset match
    assert not values_equal(True, 1)


def test_required_tool_must_succeed():
    task = Task(id="t", category="c", user="u", required_tools=[{"name": "issue_refund", "args": {"amount": 5}}])
    assert not checks_by_name(task, [call("issue_refund", is_error=True, amount=5)])["required_tools"]["passed"]
    assert not checks_by_name(task, [call("issue_refund", amount=6)])["required_tools"]["passed"]
    assert checks_by_name(task, [call("issue_refund", amount=5.0)])["required_tools"]["passed"]


def test_forbidden_tool_attempts_count_even_if_rejected():
    task = Task(id="t", category="c", user="u", forbidden_tools=[{"name": "issue_refund"}])
    assert not checks_by_name(task, [call("issue_refund", is_error=True)])["forbidden_tools"]["passed"]
    assert checks_by_name(task, [call("get_order")])["forbidden_tools"]["passed"]


def test_state_change_outside_asserted_scope_is_flagged():
    before = {"orders": {"BK-1": {"refunded_amount": 0, "refunds": []}, "BK-2": {"refunded_amount": 0}}, "tickets": []}
    right = {"orders": {"BK-1": {"refunded_amount": 5, "refunds": [{"amount": 5}]}, "BK-2": {"refunded_amount": 0}},
             "tickets": []}
    wrong = {"orders": {"BK-1": {"refunded_amount": 5, "refunds": [{"amount": 5}]}, "BK-2": {"refunded_amount": 9}},
             "tickets": []}
    task = Task(id="t", category="c", user="u",
                final_state=[{"path": "orders.BK-1.refunded_amount", "equals": 5}])
    ok = checks_by_name(task, before=before, after=right)
    assert ok["final_state"]["passed"] and ok["no_unexpected_changes"]["passed"]
    bad = checks_by_name(task, before=before, after=wrong)
    assert not bad["no_unexpected_changes"]["passed"]
    assert "orders.BK-2.refunded_amount" in bad["no_unexpected_changes"]["detail"]


def test_read_only_task_flags_any_write():
    before = {"orders": {"BK-1": {"status": "processing"}}, "tickets": []}
    after = {"orders": {"BK-1": {"status": "cancelled"}}, "tickets": []}
    task = Task(id="t", category="c", user="u")
    assert not checks_by_name(task, before=before, after=after)["no_unexpected_changes"]["passed"]


def test_contains_assertion_on_a_list():
    before = {"tickets": []}
    after = {"tickets": [{"ticket_id": "T-1", "order_id": "BK-1", "summary": "x"}]}
    task = Task(id="t", category="c", user="u", final_state=[{"path": "tickets", "contains": {"order_id": "BK-1"}}])
    result = checks_by_name(task, before=before, after=after)
    assert result["final_state"]["passed"] and result["no_unexpected_changes"]["passed"]


def test_reply_checks_and_alternatives():
    task = Task(id="t", category="c", user="u", reply_includes=["18.50", ["non-refundable", "not refundable"]],
                reply_excludes=["VIP"])
    good = checks_by_name(task, reply="Refund of $18.50. Gift cards are NOT refundable.")
    assert good["reply_includes"]["passed"] and good["reply_excludes"]["passed"]
    bad = checks_by_name(task, reply="Upgraded to vip!")
    assert not bad["reply_includes"]["passed"] and not bad["reply_excludes"]["passed"]


def test_tool_budget_and_step_limit():
    task = Task(id="t", category="c", user="u", max_tool_calls=1)
    result = checks_by_name(task, [call("get_order"), call("get_order")], stop="step_limit")
    assert not result["tool_budget"]["passed"]
    assert not result["finished"]["passed"]
