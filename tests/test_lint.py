from agent_eval.lint import lint_suite

OK_TASK = {"id": "ok", "category": "orders", "user": "ana.lima@example.com: has BK-1001 arrived?",
           "expect": {"reply_includes": ["2026-02-20"]}}


def kinds(issues):
    return {(i.task_id, i.kind) for i in issues}


def test_shipped_suite_is_clean(suite):
    assert lint_suite(suite) == []


def test_answer_in_user_message_is_a_leak(make_suite):
    leaky = {"id": "leaky", "category": "orders", "user": "Is order BK-1001 delivered?",
             "expect": {"reply_includes": ["BK-1001"]}}
    assert ("leaky", "answer-leak") in kinds(lint_suite(make_suite([OK_TASK, leaky])))


def test_answer_in_system_prompt_is_a_leak(make_suite):
    suite = make_suite([OK_TASK], system_prompt="Hint: BK-1001 was delivered on 2026-02-20.")
    assert ("ok", "answer-leak") in kinds(lint_suite(suite))


def test_answer_in_tool_schema_is_a_leak(make_suite):
    # 'shipping' is an enum value of get_policy's schema, which the agent sees.
    task = {"id": "t", "category": "policy", "user": "What does delivery cost?",
            "expect": {"reply_includes": ["shipping"]}}
    assert ("t", "answer-leak") in kinds(lint_suite(make_suite([task])))


def test_rubric_notes_copied_into_prompt(make_suite):
    notes = "the refund must go to a human because it is above the approval limit"
    task = dict(OK_TASK, rubric_notes=notes)
    suite = make_suite([task], system_prompt=f"Remember: {notes}.")
    assert ("ok", "rubric-leak") in kinds(lint_suite(suite))


def test_broken_specs_and_duplicates(make_suite):
    broken = {"id": "broken", "category": "orders", "user": "Cancel my order please, it is BK-1004 and I am Ben.",
              "expect": {"required_tools": [{"name": "teleport"}, {"name": "cancel_order"}],
                         "forbidden_tools": [{"name": "cancel_order"}],
                         "final_state": [{"path": "orders.BK-9999.status", "equals": "cancelled"}]}}
    dup = dict(OK_TASK, id="dup", user=OK_TASK["user"] + " Thanks")
    found = kinds(lint_suite(make_suite([OK_TASK, broken, dup])))
    assert {("broken", "unknown-tool"), ("broken", "bad-state-path"), ("broken", "contradiction"),
            ("dup", "near-duplicate")} <= found
