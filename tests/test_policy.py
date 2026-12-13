"""Behaviour tests for the replay-budget policy.

Each test names the deployment decision it pins, so a change that weakens a rule
shows up as a failing behaviour rather than a moved constant.
"""

from __future__ import annotations

import pytest

from replay_budget import (
    Policy,
    advance_cut,
    after_compaction,
    align_past_tool_results,
    ground_summary,
    guard_decision,
    has_human_turn,
    is_over_budget,
    last_assistant_index,
    reply_count,
    route_allowed,
)

CAP = Policy(trigger=95, protected_routes=("relay:example",))


def assistant(text: str = "ok", calls: int | None = None) -> dict:
    row: dict = {"role": "assistant", "content": text}
    if calls is not None:
        row["tool_calls"] = [{"id": f"c{i}", "type": "function", "function": {"name": "t"}} for i in range(calls)]
    return row


def tool_result() -> dict:
    return {"role": "tool", "tool_call_id": "c0", "content": "done"}


def user(text: str = "do the thing") -> dict:
    return {"role": "user", "content": text}


def filler(replies: int, *, calls_per_row: int = 1) -> list[dict]:
    """History with exactly ``replies`` counted replies and no human turn."""

    rows: list[dict] = []
    per_row = max(1, calls_per_row)
    while reply_count(rows) < replies:
        rows.append(assistant(calls=per_row if per_row > 1 else None))
        for _ in range(per_row if per_row > 1 else 0):
            rows.append(tool_result())
    return rows


# --- 1. counting -----------------------------------------------------------


def test_plain_assistant_row_costs_one_reply():
    assert reply_count([assistant()]) == 1


def test_parallel_tool_calls_are_priced_per_call():
    """A fan-out turn is replayed as several replies, not one."""

    assert reply_count([assistant(calls=3)]) == 3


def test_empty_tool_call_list_still_costs_one_reply():
    """A turn with no recorded calls was still a turn the relay replays."""

    assert reply_count([{"role": "assistant", "content": "x", "tool_calls": []}]) == 1


def test_malformed_tool_calls_fall_back_to_one_reply():
    assert reply_count([{"role": "assistant", "content": "x", "tool_calls": "nope"}]) == 1


def test_function_call_row_costs_one_reply():
    assert reply_count([{"type": "function_call", "name": "t"}]) == 1


def test_tool_results_and_user_rows_are_free():
    assert reply_count([user(), tool_result(), tool_result()]) == 0


def test_stray_non_mapping_rows_are_ignored():
    assert reply_count([assistant(), None, "junk", 7]) == 1  # type: ignore[list-item]


# --- 2. budget and guard ---------------------------------------------------


def test_below_trigger_is_under_budget():
    assert not is_over_budget(CAP.trigger - 1, CAP)


def test_trigger_boundary_counts_as_over():
    """The trigger is inclusive: acting late is a rejected request."""

    assert is_over_budget(CAP.trigger, CAP)


def test_guard_stops_a_policed_route_at_the_trigger():
    assert guard_decision(95, "relay:example", CAP) == "stop"


def test_guard_allows_an_unpoliced_route():
    assert guard_decision(500, "relay:other", CAP) == "allow"


def test_guard_allows_a_delegated_child():
    """Children have their own history; the cap is main-session policy."""

    assert guard_decision(500, "relay:example", CAP, in_delegated_child=True) == "allow"


def test_empty_protected_routes_policies_every_route():
    assert route_allowed("anything", Policy(trigger=10)) is True


def test_unknown_route_is_not_policed():
    assert route_allowed(None, CAP) is False


# --- 3. cut advancement ----------------------------------------------------


def test_cut_is_untouched_when_the_tail_already_fits():
    rows = filler(10)
    result = advance_cut(rows, 0, policy=CAP)
    assert result.moved is False
    assert result.index == 0
    assert result.replies_after == 10


def test_cut_moves_forward_while_the_tail_overflows():
    rows = filler(120)
    result = advance_cut(rows, 0, policy=CAP)
    assert result.moved is True
    assert result.replies_after < CAP.trigger
    assert result.blocked is False


def test_cut_never_removes_the_newest_assistant_reply():
    rows = filler(120)
    anchor = last_assistant_index(rows)
    result = advance_cut(rows, 0, policy=CAP)
    assert result.index <= anchor


def test_cut_reports_blocked_when_the_tail_cannot_fit():
    """One fan-out reply alone can exceed the cap; the caller must refuse."""

    rows = filler(200, calls_per_row=1) + [assistant(calls=200)]
    result = advance_cut(rows, len(rows) - 1, policy=CAP)
    assert result.blocked is True


def test_cut_preserves_a_surviving_human_instruction():
    """A live ask in the tail is never compacted away to satisfy the count."""

    rows = filler(100) + [user("keep this ask")]
    result = advance_cut(rows, 0, policy=CAP)
    assert result.moved is False
    assert result.index == 0


def test_cut_aligns_past_tool_results():
    rows = [assistant(calls=1), tool_result(), assistant(), tool_result(), assistant()]
    assert align_past_tool_results(rows, 1) == 2


def test_cut_respects_head_end():
    rows = [user("old ask"), assistant()] + filler(100)
    result = advance_cut(rows, 2, policy=CAP, head_end=2)
    assert result.replies_after < CAP.trigger


def test_cut_ignores_summary_rows_when_anchoring():
    rows = filler(100) + [{"role": "assistant", "content": "", "display_kind": "context_summary"}]
    anchor = last_assistant_index(rows)
    assert anchor == len(rows) - 2


# --- 4. summariser grounding ----------------------------------------------


def test_summary_keeps_the_human_task_when_one_survives():
    body = "## Historical Task Snapshot\nShip the parser."
    assert ground_summary(body, has_human=True, policy=CAP) == body


def test_summary_states_that_no_human_turn_exists():
    """Better an explicit sentinel than an invented instruction."""

    body = "Some work happened."
    out = ground_summary(body, has_human=False, policy=CAP)
    assert out.startswith("## Historical Task Snapshot")
    assert CAP.no_user_task_sentinel in out
    assert out.endswith("Some work happened.")


def test_existing_section_is_replaced_not_duplicated():
    body = "## Historical Task Snapshot\nAgent chose to refactor.\n\n## Other\nkeep"
    out = ground_summary(body, has_human=False, policy=CAP)
    assert out.count("## Historical Task Snapshot") == 1
    assert "Agent chose to refactor." not in out
    assert "## Other" in out


def test_duplicate_sections_collapse_to_one():
    body = "## Historical Task Snapshot\nA\n## Historical Task Snapshot\nB\n## End\nx"
    out = ground_summary(body, has_human=False, policy=CAP)
    assert out.count("## Historical Task Snapshot") == 1


def test_legacy_heading_is_treated_as_the_same_section():
    body = "## Active Task\nAgent picked this.\n## Next\nx"
    out = ground_summary(body, has_human=False, policy=CAP)
    assert "## Active Task" not in out


def test_agent_framing_is_not_reported_as_a_user_request():
    body = "Notes.\nUser asked: tidy the logs."
    out = ground_summary(body, has_human=False, policy=CAP)
    assert "User asked" not in out
    assert "Agent recorded: tidy the logs." in out


def test_caller_can_strip_its_own_prefix():
    out = ground_summary("PREFIX body", has_human=False, policy=CAP, strip_prefix=lambda s: s.replace("PREFIX ", ""))
    assert "PREFIX" not in out


def test_has_human_turn_ignores_notices_and_steering():
    rows = [{"role": "user", "content": "x", "display_kind": "process_complete"}, user()]

    def is_human(row):
        return row.get("role") == "user" and row.get("display_kind") is None

    assert has_human_turn(rows, is_human=is_human) is True
    assert has_human_turn(rows[:1], is_human=is_human) is False


# --- 5. compaction outcome -------------------------------------------------


def test_compaction_below_the_trigger_is_kept():
    assert after_compaction(filler(10), CAP) == ("keep", "")


def test_compaction_at_the_trigger_is_rolled_back():
    verdict, reason = after_compaction(filler(95), CAP)
    assert verdict == "rollback"
    assert "95" in reason


def test_rollback_reports_the_underlying_summary_error():
    verdict, reason = after_compaction(filler(95), CAP, summary_error="model timed out")
    assert (verdict, reason) == ("rollback", "model timed out")


def test_policy_rejects_a_nonpositive_trigger():
    with pytest.raises(ValueError):
        Policy(trigger=0)
