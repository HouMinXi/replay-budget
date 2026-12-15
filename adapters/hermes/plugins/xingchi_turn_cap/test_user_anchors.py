"""Producer-marked notices are evidence; presentation alone never changes authorship."""
import copy
import re
from types import SimpleNamespace

import pytest

from .test_turn_cap import load_plugin

REQUEST = "Continue optimizing the plugin."
NOTICE = "[ASYNC DELEGATION BATCH COMPLETE] Worker finished the audit."


@pytest.fixture
def engine():
    instance = load_plugin().TurnCapEngine(config={"compression": {}})
    instance.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    return instance


def section(summary, heading):
    match = re.search(r"^" + re.escape(heading) + r"\n(.*?)(?=^## |\Z)", summary, re.MULTILINE | re.DOTALL)
    assert match is not None, f"Missing summary section: {heading}"
    return match.group(1)


def quotes(summary):
    from agent.context_compressor import _LEAN_USER_MESSAGES_HEADING

    return [line[2:] for line in section(summary, _LEAN_USER_MESSAGES_HEADING).splitlines()
            if line.startswith("> ")]


@pytest.mark.parametrize("path", ["model", "fallback"])
@pytest.mark.parametrize("producer", ["delegation", "process"])
def test_summary_keeps_notice_as_evidence_not_user_intent(engine, path, producer, monkeypatch):
    from agent.completion_notices.rendering import (
        PROCESS_COMPLETE_DISPLAY_KIND,
        TimelineNotification,
    )
    from persistence.conversation.messages import ConversationMessage

    kind = (TimelineNotification.for_delegation(NOTICE, {}).display_kind
            if producer == "delegation" else PROCESS_COMPLETE_DISPLAY_KIND)
    notice = ConversationMessage(role="user", content=NOTICE, display_kind=kind,
                                 db_persisted=False).as_openai_message()
    rows = [
        {"role": "user", "content": REQUEST},
        {"role": "assistant", "content": "The audit is running."},
        notice,
    ]
    before = copy.deepcopy(rows)
    captured = []

    def summarize(messages, prompt_started_at, data_use=frozenset()):
        captured.extend(copy.deepcopy(messages))
        return "## Goal\nContinue the plugin repair."

    monkeypatch.setattr(engine, "_call_summary_llm", summarize)
    summary = engine._generate_summary(rows) if path == "model" else engine._build_static_fallback_summary(rows)
    assert summary is not None
    assert REQUEST in section(summary, "## Historical Task Snapshot")
    assert NOTICE not in section(summary, "## Historical Task Snapshot")
    assert quotes(summary) == [REQUEST]
    assert rows == before
    if path == "model":
        assert not any(NOTICE in (row.get("content") or "") for row in captured if row["role"] == "user")
        assert any("[SYSTEM]: " + NOTICE in (row.get("content") or "") for row in captured)
    else:
        assert NOTICE not in section(summary, "## Completed Actions")
        assert "SYSTEM: " + NOTICE in section(summary, "## Last Dropped Turns")


@pytest.mark.parametrize("path", ["model", "fallback"])
@pytest.mark.parametrize("older_plain", [False, True])
def test_hidden_rows_keep_native_summary_behavior(engine, path, older_plain, monkeypatch):
    from agent.context_compressor import ContextCompressor
    from gateway.session_display import HIDDEN
    from persistence.conversation.messages import ConversationMessage

    newest = ConversationMessage(role="user", content="Finish the newest hidden instruction.",
                                 display_kind=HIDDEN, db_persisted=False).as_openai_message()
    rows = ([{"role": "user", "content": REQUEST}] if older_plain else []) + [newest]
    before = copy.deepcopy(rows)
    native = ContextCompressor(model="", tail_mode="lean")
    captured = [[], []]
    for instance, calls in ((engine, captured[0]), (native, captured[1])):
        def summarize(messages, prompt_started_at, calls=calls):
            calls.extend(copy.deepcopy(messages))
            return "## Goal\nContinue the task."
        monkeypatch.setattr(instance, "_call_summary_llm", summarize)
    assert engine._summary_rows(rows) == before
    assert engine._summary_rows(engine._summary_rows(rows)) == before
    assert engine._transcript_has_real_user_turn(rows) == native._transcript_has_real_user_turn(rows)
    assert engine._derive_auto_focus_topic(rows) == native._derive_auto_focus_topic(rows)
    assert engine._derive_auto_focus_topic([newest]) is None
    if path == "model":
        actual = engine._generate_summary(rows)
        expected = native._generate_summary(rows)
        assert captured[0] == captured[1]
    else:
        actual = engine._build_static_fallback_summary(rows)
        expected = native._build_static_fallback_summary(rows)
    assert actual == expected
    assert engine._last_summary_error == native._last_summary_error
    assert rows == before


@pytest.mark.parametrize("source", ["human", "heartbeat"])
def test_unmarked_hidden_producers_keep_native_focus(engine, source):
    from agent.completion_notices.rendering import (
        HEARTBEAT_DISPLAY_KIND,
        format_process_notification,
    )
    from agent.context_compressor import ContextCompressor
    from gateway.session_display import HIDDEN, admit_display
    from persistence.conversation.messages import ConversationMessage

    if source == "human":
        kind = admit_display({"display_kind": HIDDEN})["display_v1"]["kind"]
        content = REQUEST
    else:
        kind = HEARTBEAT_DISPLAY_KIND
        content = format_process_notification({"type": "heartbeat", "session_id": "synthetic",
                                               "seq": 1, "elapsed": 60, "interval": 60,
                                               "command": "synthetic-test", "output": "sample"})
    rows = [ConversationMessage(role="user", content=content, display_kind=kind,
                                db_persisted=False).as_openai_message()]
    before = copy.deepcopy(rows)
    assert engine._summary_rows(rows) == before
    assert engine._derive_auto_focus_topic(rows) is None
    assert engine._derive_auto_focus_topic(rows) == ContextCompressor._derive_auto_focus_topic(rows)
    assert engine._transcript_has_real_user_turn(rows) == ContextCompressor._transcript_has_real_user_turn(rows)
    assert rows == before


def test_unknown_display_kind_is_not_notice_provenance(engine):
    from agent.context_compressor import ContextCompressor

    rows = [{"role": "user", "content": REQUEST, "display_kind": "unrecognized-presentation-kind"}]
    before = copy.deepcopy(rows)
    assert engine._summary_rows(rows) == before
    assert engine._transcript_has_real_user_turn(rows) == ContextCompressor._transcript_has_real_user_turn(rows)
    assert engine._derive_auto_focus_topic(rows) == ContextCompressor._derive_auto_focus_topic(rows)
    assert rows == before


@pytest.mark.parametrize("text", [
    "Keep the accepted behavior and finish the plugin repair.",
    "[System: Your previous response was truncated] Inspect this quoted error.",
    "[System: Your previous tool call failed] Inspect this quoted error.",
])
def test_steer_wrapper_and_repeated_projection_preserve_human_source(engine, text, monkeypatch):
    from agent.prompt_builder import steer_user_row

    rows = [steer_user_row(text)]
    before = copy.deepcopy(rows)
    projected = engine._summary_rows(rows)
    assert projected[0]["role"] == "user"
    assert projected[0]["content"] == before[0]["content"]
    assert engine._summary_rows(projected) == projected
    assert engine._transcript_has_real_user_turn(rows)
    monkeypatch.setattr(engine, "_call_summary_llm", lambda *args: "## Goal\nUser asked: inspect the request.")
    summary = engine._generate_summary(rows)
    assert summary is not None
    assert text in section(summary, "## Historical Task Snapshot")
    assert rows == before


@pytest.mark.parametrize("path", ["model", "fallback"])
@pytest.mark.parametrize("notice", [
    {"role": "user", "content": "Worker finished.", "display_kind": "async_delegation_complete"},
    {"role": "user", "content": "Check the current task.", "_pre_verify_synthetic": True},
])
def test_notice_only_window_has_no_user_provenance(engine, path, notice, monkeypatch):
    rows = [notice]
    before = copy.deepcopy(rows)
    captured = []

    def summarize(messages, prompt_started_at, data_use=frozenset()):
        captured.extend(copy.deepcopy(messages))
        return "## Historical Task Snapshot\nNone. This session contains no user-authored turns.\n\n## Goal\nRetain evidence."

    monkeypatch.setattr(engine, "_call_summary_llm", summarize)
    assert not engine._transcript_has_real_user_turn(rows)
    summary = engine._generate_summary(rows) if path == "model" else engine._build_static_fallback_summary(rows)
    assert summary is not None
    assert "> " not in summary
    assert notice["content"] in summary if path == "fallback" else any(
        "[SYSTEM]: " + notice["content"] in (row.get("content") or "") for row in captured)
    assert rows == before


def test_untyped_prefix_is_not_newly_reclassified(engine, monkeypatch):
    from agent.context_compressor import ContextCompressor

    rows = [{"role": "user", "content": "[System: Your previous response was truncated] Inspect this quoted error."}]
    before = copy.deepcopy(rows)
    assert engine._summary_rows(rows) == before
    assert engine._transcript_has_real_user_turn(rows) == ContextCompressor._transcript_has_real_user_turn(rows)
    monkeypatch.setattr(engine, "_call_summary_llm", lambda *args: "## Goal\nUser asked: inspect the quoted error.")
    assert engine._generate_summary(rows) is not None
    assert rows == before


def test_projection_keeps_multimodal_user_tool_pair_and_steer_intact(engine):
    from agent.prompt_builder import steer_user_row

    steer = steer_user_row(REQUEST)
    steer["content"] = [{"type": "text", "text": steer["content"]},
                        {"type": "image_url", "image_url": {"url": "https://synthetic.example/image.png"}}]
    rows = [
        {"role": "user", "content": [{"type": "text", "text": REQUEST}]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "audit-1", "type": "function", "function": {"name": "audit", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "audit-1", "content": NOTICE},
        steer,
        {"role": "user", "content": NOTICE, "display_kind": "async_delegation_complete"},
    ]
    before = copy.deepcopy(rows)
    projected = engine._summary_rows(rows)
    assert len(projected) == len(rows)
    assert projected[:3] == before[:3]
    assert projected[3]["content"] == before[3]["content"]
    assert projected[-1]["role"] == "system"
    assert projected[-1]["content"] == NOTICE
    assert engine._summary_rows(projected) == projected
    assert rows == before


def test_provenance_probe_retains_native_non_dictionary_tolerance(engine):
    assert engine._transcript_has_real_user_turn([None, {"role": "user", "content": REQUEST}])


@pytest.mark.parametrize("tail_mode", ["lean", "legacy"])
@pytest.mark.parametrize("kind", [None, "hidden"])
def test_real_compaction_preserves_live_tail_and_human_task(tail_mode, kind, monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    instance = plugin.TurnCapEngine(config={"compression": {"tail_mode": tail_mode}})
    instance.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    rows = [{"role": "system", "content": "Keep the user's task."},
            {"role": "user", "content": "Inspect the plugin."},
            {"role": "assistant", "content": "Starting the inspection."},
            {"role": "user", "content": "Check the baseline first."},
            {"role": "assistant", "content": "The baseline is recorded."}]
    rows += [{"role": "user", "content": REQUEST, **({"display_kind": kind} if kind else {})}]
    for index in range(plugin.TRIGGER + 5):
        rows += [{"role": "assistant", "content": f"Audit step {index}."},
                 {"role": "user", "content": NOTICE, "display_kind": "async_delegation_complete"}]
    rows += [{"role": "user", "content": "Continue the latest task."}]
    before = copy.deepcopy(rows)
    calls = []

    def summarize(**kwargs):
        calls.append(copy.deepcopy(kwargs))
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="## Goal\nKeep the task and continue.", refusal=None), finish_reason="stop")])

    monkeypatch.setattr(native, "call_llm", summarize)
    result = instance.compress(rows, current_tokens=2500)
    assert len(calls) == 1
    assert rows == before
    assert result[-1]["content"] == before[-1]["content"]
    assert instance.compression_count == 1
    assert not instance._last_compress_aborted
    assert plugin.reply_count(result) < plugin.TRIGGER
    summary = next(row["content"] for row in result if native.ContextCompressor._is_context_summary_message(row))
    assert REQUEST in section(summary, "## Historical Task Snapshot")
    assert NOTICE not in section(summary, "## Historical Task Snapshot")
    if tail_mode == "lean":
        assert quotes(summary) == [REQUEST]