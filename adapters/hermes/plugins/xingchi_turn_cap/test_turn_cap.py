"""History-scoped cap: a request is priced from its payload, never lifetime API calls."""

import copy
import importlib.util
import json
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest


def load_plugin():
    path = Path(__file__).parent / "__init__.py"
    assert path.is_file(), "The turn-cap context engine has not been implemented"
    spec = importlib.util.spec_from_file_location("cap_under_test_" + uuid.uuid4().hex, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def native_plugin_manager(monkeypatch):
    from hermes_cli.plugins import _reset_plugin_managers_for_tests, get_plugin_manager

    monkeypatch.setenv("HERMES_HOME", str(Path(__file__).parents[2]))
    _reset_plugin_managers_for_tests()

    def discover():
        manager = get_plugin_manager()
        manager.discover_and_load()
        return manager

    try:
        yield discover
    finally:
        _reset_plugin_managers_for_tests()


def history(n):
    rows = [{"role": "system", "content": "Keep the user's task."}]
    for i in range(n):
        rows.extend([
            {"role": "user", "content": f"Question {i}"},
            {"role": "assistant", "content": f"Answer {i}"},
        ])
    return [*rows, {"role": "user", "content": "Continue the task."}]


def test_preflight_counts_replayed_history_not_successful_requests():
    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    engine.select_context(history(94))
    assert not engine.should_compress(100)
    engine.select_context(history(95))
    assert engine.should_compress(100)
    assert not engine.should_defer_preflight_to_real_usage(100)
    # Retrying the same wire history consumes no additional history slots.
    for _ in range(10):
        engine.select_context(history(94))
        assert not engine.should_compress(100)


def test_unrelated_route_keeps_native_token_policy():
    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("another-model", 500_000, provider="custom:my-omni")
    engine.select_context(history(120))
    assert not engine.should_compress(100)
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    engine.select_context(history(120))
    assert engine.should_compress(100)


def test_count_prices_tool_calls_conservatively_and_ignores_results():
    plugin = load_plugin()
    calls = [{"id": f"call-{i}", "function": {"name": "ping", "arguments": "{}"}}
             for i in range(3)]
    rows = [{"role": "assistant", "content": None, "tool_calls": calls},
            {"role": "tool", "content": "done", "tool_call_id": "call-0"}]
    assert plugin.reply_count(rows) == 3
    assert plugin.reply_count(history(2)) == 2


@pytest.mark.parametrize("tool_calls, expected", [([], 1), (None, 1), ({"id": "not-a-list"}, 1),
                                                     ([{}, {}, {}], 3)])
def test_history_rows_with_empty_or_invalid_tool_lists(tool_calls, expected):
    plugin = load_plugin()
    row = {"role": "assistant", "content": "Text alongside calls.", "tool_calls": tool_calls}
    assert plugin.reply_count([row, {"role": "tool", "content": "Result"}]) == expected
    assert plugin.reply_count([{"role": "assistant", "type": "function_call", "content": "Call"}]) == 1


def test_native_summary_is_used_for_short_but_numerous_turns(monkeypatch):
    from agent.context_compressor import ContextCompressor

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    rows = history(100)
    before = copy.deepcopy(rows)
    calls = []
    def summarize(self, messages, focus_topic=None, memory_context="", bypass_cooldown=False):
        calls.append(messages)
        return "## Task\nContinue the task.\n## Progress\nEarlier diagnostic replies were completed."
    monkeypatch.setattr(ContextCompressor, "_generate_summary", summarize)
    compacted = engine.compress(rows, current_tokens=2500)
    assert calls, "Native summary generation must not be skipped just because history is short in tokens"
    assert 0 < plugin.reply_count(compacted) < 95
    assert compacted[-1]["content"] == "Continue the task."
    assert rows == before


def test_due_automatic_retry_preserves_native_failure_cooldown(monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    calls = []
    def timed_out(**kwargs):
        calls.append(kwargs)
        raise TimeoutError("Synthetic summary timeout")
    monkeypatch.setattr(native, "call_llm", timed_out)
    rows = history(100)
    before = copy.deepcopy(rows)
    assert engine.compress(rows, current_tokens=2500) is rows
    cooldown = engine._summary_failure_cooldown_until
    assert cooldown > plugin.time.monotonic()
    initial_calls = len(calls)
    assert initial_calls == 1
    assert engine.compress(rows, current_tokens=2500) is rows
    assert len(calls) == initial_calls
    assert engine._summary_failure_cooldown_until == cooldown
    assert rows == before
    assert engine.compression_count == 0
    # A manual /compress remains an explicit retry, unlike an ordinary turn.
    engine.compress(rows, current_tokens=2500, force=True)
    assert len(calls) == initial_calls + 1


def test_transient_summary_stall_retries_once_on_same_auxiliary_route(monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    engine.summary_model = "agnes-compress"
    calls = []
    response = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="## Goal\nContinue after the retry.", refusal=None),
        finish_reason="stop",
    )])

    def stalled_once(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise TimeoutError("Auxiliary chat stream stalled: no new output for 300.0s (300.0s elapsed, timed out)")
        return response

    sleeps = []
    monkeypatch.setattr(native, "call_llm", stalled_once)
    monkeypatch.setattr("time.sleep", lambda seconds: sleeps.append(seconds))
    compacted = engine.compress(history(100), current_tokens=2500)

    assert len(calls) == 2
    assert calls[0]["messages"] == calls[1]["messages"]
    assert calls[0]["main_runtime"] == calls[1]["main_runtime"]
    assert sleeps == [2.0]
    assert engine.summary_model == "agnes-compress"
    assert 0 < plugin.reply_count(compacted) < 95


def test_retry_reissues_pinned_summary_route(monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    engine.summary_model = "a-different-summary-model"
    required = frozenset({"synthetic-requirement"})
    calls = []
    response = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="## Goal\nPinned route preserved.", refusal=None),
        finish_reason="stop",
    )])

    def stalled_once(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise TimeoutError("Auxiliary chat stream stalled: no new output for 300.0s (300.0s elapsed, timed out)")
        return response

    route = {
        "provider": "custom:my-omni", "model": "agnes-compress",
        "base_url": "https://summary.invalid/v1", "api_key": "synthetic", "timeout": 30,
    }
    monkeypatch.setattr(native, "call_llm", stalled_once)
    monkeypatch.setattr(native, "data_use_requirement", lambda _rows: required)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    with native.pin_summary_route(route):
        compacted = engine.compress(history(100), current_tokens=2500)
        assert native._SUMMARY_ROUTE_PIN.get() is None
    assert len(calls) == 2
    assert [call.get("provider") for call in calls] == ["custom:my-omni"] * 2
    assert [call.get("model") for call in calls] == ["agnes-compress"] * 2
    assert [call.get("base_url") for call in calls] == ["https://summary.invalid/v1"] * 2
    assert [call.get("api_key") for call in calls] == ["synthetic"] * 2
    assert [call.get("timeout") for call in calls] == [30] * 2
    assert [call.get("data_use") for call in calls] == [required] * 2
    assert 0 < plugin.reply_count(compacted) < 95


def test_retry_uses_fresh_prompt_timestamp(monkeypatch):
    import time as time_module

    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    timestamps = []

    def parent_call(self, messages, prompt_started_at, data_use=frozenset()):
        timestamps.append(prompt_started_at)
        if len(timestamps) == 1:
            raise TimeoutError("Auxiliary chat stream stalled: no new output for 300.0s (300.0s elapsed, timed out)")
        return "## Goal\nFresh timing."

    real_sleep = time_module.sleep
    sleep_started = []

    def pause(_seconds):
        sleep_started.append(time_module.monotonic())
        real_sleep(0.01)

    monkeypatch.setattr(native.ContextCompressor, "_call_summary_llm", parent_call)
    monkeypatch.setattr("time.sleep", pause)
    engine.compress(history(100), current_tokens=2500)
    assert len(timestamps) == 2
    assert timestamps[1] > timestamps[0]
    assert sleep_started
    assert timestamps[0] <= sleep_started[0] <= timestamps[1]


def test_retry_preserves_summary_data_use(monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    data_uses = []

    def parent_call(self, messages, prompt_started_at, data_use=frozenset()):
        data_uses.append(data_use)
        if len(data_uses) == 1:
            raise TimeoutError("Auxiliary chat stream stalled: no new output for 300.0s (300.0s elapsed, timed out)")
        return "## Goal\nPreserve the data-use requirement."

    required = frozenset({"synthetic-requirement"})
    monkeypatch.setattr(native.ContextCompressor, "_call_summary_llm", parent_call)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    result = engine._call_summary_llm(
        [{"role": "user", "content": "Summarize."}], 0.0, required,
    )
    assert result == "## Goal\nPreserve the data-use requirement."
    assert data_uses == [required, required]


def test_repeated_stream_stall_is_capped_at_two_attempts(monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    calls = []

    def always_stalled(**kwargs):
        calls.append(kwargs)
        raise TimeoutError("Auxiliary chat stream stalled: no new output for 300.0s (300.0s elapsed, timed out)")

    monkeypatch.setattr(native, "call_llm", always_stalled)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    rows = history(100)
    before = copy.deepcopy(rows)
    assert engine.compress(rows, current_tokens=2500) is rows
    assert len(calls) == 2
    assert engine._summary_failure_cooldown_until > plugin.time.monotonic()
    assert rows == before


def test_first_token_timeout_is_left_to_native_retry_policy(monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    calls = []

    def no_progress(**kwargs):
        calls.append(kwargs)
        raise TimeoutError("Auxiliary chat stream stalled: no new output for 60.0s (no-progress timeout)")

    monkeypatch.setattr(native, "call_llm", no_progress)
    rows = history(100)
    before = copy.deepcopy(rows)
    assert engine.compress(rows, current_tokens=2500) is rows
    assert len(calls) == 1
    assert rows == before


def test_unprotected_route_keeps_native_stall_handling(monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("another-model", 500_000, provider="custom:my-omni")
    engine.summary_model = "agnes-compress"
    calls = []

    def always_stalled(**kwargs):
        calls.append(kwargs)
        raise TimeoutError("Auxiliary chat stream stalled: no new output for 300.0s (300.0s elapsed, timed out)")

    monkeypatch.setattr(native, "call_llm", always_stalled)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    engine.compress(history(100), current_tokens=2500)
    assert len(calls) == 2
    assert engine._summary_model_fallen_back is True


def test_fast_upstream_status_is_left_to_native_retry_policy(monkeypatch):
    import httpx
    import openai
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    calls = []
    response = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="## Goal\nContinue after the retry.", refusal=None),
        finish_reason="stop",
    )])

    def unavailable_once(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            request = httpx.Request("POST", "https://summary.invalid/v1/chat/completions")
            raise openai.APIStatusError(
                "temporary upstream failure", response=httpx.Response(502, request=request), body=None,
            )
        return response

    monkeypatch.setattr(native, "call_llm", unavailable_once)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    rows = history(100)
    before = copy.deepcopy(rows)
    assert engine.compress(rows, current_tokens=2500) is rows
    assert len(calls) == 1
    assert rows == before


def test_summary_access_failure_does_not_retry(monkeypatch):
    import httpx
    import openai
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    calls = []

    def denied(**kwargs):
        calls.append(kwargs)
        request = httpx.Request("POST", "https://summary.invalid/v1/chat/completions")
        raise openai.APIStatusError(
            "insufficient dedicated balance", response=httpx.Response(403, request=request), body=None,
        )

    monkeypatch.setattr(native, "call_llm", denied)
    rows = history(100)
    before = copy.deepcopy(rows)
    assert engine.compress(rows, current_tokens=2500) is rows
    assert len(calls) == 1
    assert rows == before


@pytest.mark.parametrize("content,finish_reason", [("", "stop"), ("## Goal\nPartial", "length")])
def test_unusable_summary_content_does_not_retry(monkeypatch, content, finish_reason):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    calls = []
    response = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content, refusal=None), finish_reason=finish_reason,
    )])
    monkeypatch.setattr(native, "call_llm", lambda **kwargs: calls.append(kwargs) or response)
    rows = history(100)
    before = copy.deepcopy(rows)
    assert engine.compress(rows, current_tokens=2500) is rows
    assert len(calls) == 1
    assert rows == before


@pytest.mark.parametrize("guard", ["_summary_failure_cooldown_until", "_structural_no_op_backoff_until"])
def test_due_automatic_backoff_precedes_history_copy(guard, monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    monkeypatch.setattr(native, "call_llm", lambda **kwargs: None)
    until = plugin.time.monotonic() + 60
    setattr(engine, guard, until)
    copies = []
    original_copy = copy.deepcopy
    adapter = sys.modules[type(engine).__module__]
    monkeypatch.setattr(adapter, "copy", SimpleNamespace(
        deepcopy=lambda value: copies.append(value) or original_copy(value),
    ))
    rows = history(100)
    assert engine.compress(rows, current_tokens=2500) is rows
    assert copies == []
    assert getattr(engine, guard) == until
    assert engine._last_compress_aborted
    assert not engine._last_compression_made_progress


def test_due_count_pressure_still_summarizes_after_token_ineffectiveness(monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    engine._ineffective_compression_count = 1
    calls = []
    response = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="## Goal\nContinue the task.", refusal=None), finish_reason="stop",
    )])
    monkeypatch.setattr(native, "call_llm", lambda **kwargs: calls.append(kwargs) or response)
    assert plugin.reply_count(engine.compress(history(100), current_tokens=2500)) < 95
    assert len(calls) == 1


def test_summary_failure_does_not_discard_history(monkeypatch):
    from agent.context_compressor import ContextCompressor

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    rows = history(100)
    before = copy.deepcopy(rows)
    def unavailable(*args, **kwargs):
        return None
    monkeypatch.setattr(ContextCompressor, "_generate_summary", unavailable)
    assert engine.compress(rows, current_tokens=2500) == before
    assert rows == before


def test_child_instances_do_not_share_history_state():
    plugin = load_plugin()
    parent = plugin.TurnCapEngine(config={"compression": {}})
    child = parent.clone_for_agent()
    assert parent is not child
    for engine in (parent, child):
        engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda pair: pair[0].select_context(history(pair[1])), [(parent, 95), (child, 2)]))
    assert parent.should_compress(100)
    assert not child.should_compress(100)
    assert parent.get_status()["xingchi_history_replies"] == 95
    assert child.get_status()["xingchi_history_replies"] == 2


def test_dispatch_guard_stops_without_calling_provider():
    plugin = load_plugin()
    calls = []
    response = plugin.guard_execution(
        {"messages": history(100)}, lambda request: calls.append(request),
        model="openai-api-pool", provider="custom:my-omni", api_mode="chat_completions",
    )
    assert calls == []
    assert response.choices[0].message.content.startswith("Xingchi history limit")
    assert response.choices[0].finish_reason == "stop"


def test_dispatch_guard_preserves_unrelated_request():
    plugin = load_plugin()
    request = {"messages": history(100)}
    expected = object()
    seen = []
    def provider(req):
        seen.append(req)
        return expected
    assert plugin.guard_execution(request, provider, model="other", provider="my-omni") is expected
    assert seen == [request]


def test_summary_failure_never_retries_slow_main_model(monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    engine.summary_model = "agnes-intl"
    summary_calls = []
    monkeypatch.setattr(native, "call_llm", lambda **kwargs: summary_calls.append(kwargs))
    assert engine._on_summary_failure(RuntimeError("empty content"), history(100), None, "") is None
    assert summary_calls == []


def test_summary_dispatch_defers_to_native_task_configuration():
    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    kwargs = {"task": "compression", "main_runtime": {
        "provider": "custom:my-omni", "model": "openai-api-pool",
    }}
    expected = copy.deepcopy(kwargs)
    engine._apply_summary_route(kwargs)
    assert kwargs == expected


def test_responses_guard_normalizes_in_real_transport():
    from agent.transports.codex import ResponsesApiTransport

    plugin = load_plugin()
    blocked = plugin.guard_execution(
        {"input": history(100)}, lambda request: pytest.fail("provider called"),
        model="openai-api-pool", provider="custom:my-omni", api_mode="codex_responses",
    )
    result = ResponsesApiTransport().normalize_response(blocked)
    assert isinstance(result.content, str)
    assert "No upstream request" in result.content
    assert not result.tool_calls


@pytest.mark.parametrize("api_mode", ["chat_completions", "codex_responses", "anthropic_messages"])
@pytest.mark.parametrize("malformed", [False, True])
def test_local_stop_matches_the_real_transport(api_mode, malformed, native_plugin_manager):
    from agent.transports import get_transport
    from hermes_cli.middleware import run_llm_execution_middleware

    native_plugin_manager()
    request = {"input" if api_mode == "codex_responses" else "messages":
               ["not a message"] if malformed else history(95)}
    before = copy.deepcopy(request)
    sent = []
    response = run_llm_execution_middleware(
        request, lambda payload: sent.append(payload) or None,
        model="openai-api-pool", provider="custom:my-omni", api_mode=api_mode,
    )
    assert sent == []
    assert request == before
    transport = get_transport(api_mode)
    assert transport is not None
    assert transport.validate_response(response)
    normalized = transport.normalize_response(response)
    assert normalized.finish_reason == "stop"
    assert not normalized.tool_calls
    assert "No upstream request was sent" in normalized.content
    assert ("malformed history" if malformed else "history limit") in normalized.content
    if api_mode == "anthropic_messages":
        assert response.role == "assistant"
        assert response.usage.input_tokens == response.usage.output_tokens == 0


def test_guard_dispatches_below_trigger():
    plugin = load_plugin()
    calls = []
    request = {"messages": history(94)}
    assert plugin.guard_execution(request, lambda req: calls.append(req) or "sent",
                                  model="openai-api-pool", provider="custom:my-omni") == "sent"
    assert calls == [request]


def test_summary_does_not_copy_main_credentials_into_task_route():
    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni",
                        base_url="https://relay.example/v1", api_key=lambda: "synthetic")
    kwargs = {}
    engine._apply_summary_route(kwargs)
    assert kwargs == {}


@pytest.mark.parametrize("trigger", [94, 96])
def test_visible_limit_messages_follow_trigger(trigger, monkeypatch):
    from agent.context_compressor import ContextCompressor

    plugin = load_plugin()
    # One source feeds both halves: the guard banner and the engine read the policy
    # object, so a test that moves the number moves both.
    policy = plugin.Policy(trigger=trigger, headings=plugin.BUDGET.headings,
                           no_user_task_sentinel=plugin.BUDGET.no_user_task_sentinel)
    monkeypatch.setattr(plugin, "BUDGET", policy)
    engine = plugin.TurnCapEngine(config={"compression": {}}, policy=policy)
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    calls = [{"id": f"limit-{i}", "type": "function",
              "function": {"name": "ping", "arguments": "{}"}} for i in range(100)]
    rows = history(100) + [{"role": "assistant", "content": None, "tool_calls": calls}]
    rows += [{"role": "tool", "tool_call_id": call["id"], "content": "OK"} for call in calls]
    monkeypatch.setattr(ContextCompressor, "_generate_summary", lambda *a, **k: "## Goal\nContinue the task.")
    assert engine.compress(rows, current_tokens=2500) is rows
    assert engine.get_status()["xingchi_trigger"] == trigger
    assert f"{trigger} replies" in engine._last_summary_error
    response = plugin.guard_execution({"messages": rows}, lambda request: "sent",
                                      model="openai-api-pool", provider="custom:my-omni")
    assert f"{trigger} replies" in response.choices[0].message.content


@pytest.mark.parametrize("api_mode", ["chat_completions", "codex_responses"])
def test_local_notice_explains_its_persisted_reply_cost(api_mode):
    from agent.transports.codex import ResponsesApiTransport
    from agent.turn_finalizer import _close_transcript_tail

    plugin = load_plugin()
    rows = history(100)
    response = plugin.guard_execution({"input" if api_mode == "codex_responses" else "messages": rows},
                                      lambda request: "sent", model="openai-api-pool",
                                      provider="custom:my-omni", api_mode=api_mode)
    text = ResponsesApiTransport().normalize_response(response).content if api_mode == "codex_responses" else response.choices[0].message.content
    assert isinstance(text, str)
    before = plugin.reply_count(rows)
    _close_transcript_tail(SimpleNamespace(), rows, text, False, False)
    assert plugin.reply_count(rows) == before + 1
    assert rows[-1]["content"] == text
    assert rows[-1]["role"] == "assistant"
    assert not rows[-1].get("tool_calls")
    assert response.id == "local-history-limit"
    assert response.model == "openai-api-pool"
    assert "local notice" in text and "one replayed reply" in text
    assert "No upstream request" in text
    usage_fields = ("input_tokens", "output_tokens") if api_mode == "codex_responses" else (
        "prompt_tokens", "completion_tokens")
    assert tuple(getattr(response.usage, name) for name in (*usage_fields, "total_tokens")) == (0, 0, 0)


def test_status_updates_after_compaction_and_turn_completion(monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    engine.bind_session_state(session_id="synthetic-counter")
    engine.select_context(history(100))
    summary = "## Goal\nContinue the task."
    monkeypatch.setattr(native, "call_llm", lambda **kwargs: SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=summary, refusal=None), finish_reason="stop",
    )]))
    compacted = engine.compress(history(100), current_tokens=2500)
    assert summary in engine._previous_summary
    assert any(summary in row.get("content", "")
               for row in compacted if isinstance(row.get("content"), str))
    assert engine.get_status()["xingchi_history_replies"] == plugin.reply_count(compacted)
    completed = compacted + [{"role": "assistant", "content": "Done"}]
    engine.on_turn_complete(completed)
    assert engine.get_status()["xingchi_history_replies"] == plugin.reply_count(completed)
    engine.on_session_reset()
    assert engine.get_status()["xingchi_history_replies"] == 0


@pytest.mark.parametrize("summary_provider,summary_model", [
    ("custom:my-omni", "agnes-compress"),
    ("custom:another-relay", "arbitrary-summary-v2"),
])
def test_pinned_route_keeps_its_timeout_without_main_credentials(summary_provider, summary_model, monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni",
                        base_url="https://relay.example/v1", api_key=lambda: "synthetic-main")
    calls = []
    response = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="## Goal\nContinue the task.", refusal=None), finish_reason="stop",
    )])
    monkeypatch.setattr(native, "call_llm", lambda **kwargs: calls.append(kwargs) or response)
    with native.pin_summary_route({"provider": summary_provider, "model": summary_model, "timeout": 23}):
        result = engine.compress(history(100), current_tokens=2500)
    assert plugin.reply_count(result) < 95
    assert len(calls) == 1
    assert calls[0]["model"] == summary_model
    assert calls[0]["timeout"] == 23
    assert "api_key" not in calls[0] and "base_url" not in calls[0]
    assert calls[0]["provider"] == summary_provider
    assert calls[0]["main_runtime"]["model"] == "openai-api-pool"


def test_deterministic_pin_preserves_history_without_summary_call(monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    calls = []
    monkeypatch.setattr(native, "call_llm", lambda **kwargs: calls.append(kwargs))
    rows = history(100)
    before = copy.deepcopy(rows)
    with native.pin_summary_route(native.DETERMINISTIC_SUMMARY_ROUTE):
        assert engine.compress(rows, current_tokens=2500) is rows
    assert rows == before
    assert calls == []
    assert engine.compression_count == 0


@pytest.mark.parametrize("auxiliary_yaml", [
    "auxiliary: null", "auxiliary: [invalid]",
    "auxiliary: {compression: null}", "auxiliary: {compression: [invalid]}",
], ids=["parent-null", "parent-list", "slot-null", "slot-list"])
def test_malformed_summary_config_does_not_invent_a_route(auxiliary_yaml, tmp_path, monkeypatch):
    from agent import context_compressor as native

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(auxiliary_yaml + "\n", encoding="utf-8")
    plugin = load_plugin()
    engine = plugin.TurnCapEngine()
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    routes = []

    def summarize(**kwargs):
        routes.append((kwargs.get("provider"), kwargs.get("model")))
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="## Goal\nContinue the task.", refusal=None), finish_reason="stop",
        )])

    monkeypatch.setattr(native, "call_llm", summarize)
    result = engine.compress(history(100), current_tokens=2500)
    assert routes == [(None, None)]
    assert plugin.reply_count(result) < 95
    assert engine.compression_count == 1


def test_configured_summary_wire_through_native_plugin_loading(native_plugin_manager, monkeypatch, tmp_path):
    import httpx
    import yaml_fixture as yaml
    from agent import auxiliary_client
    from agent.agent_init import _select_context_engine
    from openai import OpenAI

    manager = native_plugin_manager()
    assert manager._context_engine is not None
    engine = _select_context_engine({"context": {"engine": "xingchi-turn-cap"}})
    assert engine is not None
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni",
                        base_url="https://main.example/v1", api_key="synthetic-main")
    requests, routes = [], []

    def respond(request):
        requests.append((str(request.url), json.loads(request.content)))
        chunk = {
            "id": "synthetic-summary", "object": "chat.completion.chunk", "created": 1,
            "model": "synthetic-summary", "choices": [{"index": 0, "finish_reason": "stop",
            "delta": {"role": "assistant", "content": "## Goal\nContinue the task."}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        }
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n")

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        client = OpenAI(api_key="synthetic-summary", base_url="https://summary.example/v1", http_client=transport)

        def acquire_client(provider, model=None, **kwargs):
            routes.append((provider, model, kwargs.get("base_url"), kwargs.get("api_key")))
            return client, model

        monkeypatch.setattr(auxiliary_client, "_get_cached_client", acquire_client)
        for provider, model in [("custom:my-omni", "agnes-compress"),
                                ("custom:another-relay", "arbitrary-summary-v2")]:
            settings = {"auxiliary": {"compression": {
                "provider": provider, "model": model,
                "api_key": "synthetic-summary", "reasoning_effort": "none", "timeout": 601,
                "extra_body": {"max_tokens": 65535},
            }}}
            (tmp_path / "config.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
            result = engine.compress(history(100), current_tokens=2500, force=True)
            assert load_plugin().reply_count(result) < 95
            assert result[-1]["content"] == "Continue the task."
            assert routes[-1] == (provider, model, None, "synthetic-summary")
            assert requests[-1][0] == "https://summary.example/v1/chat/completions"
            assert requests[-1][1]["model"] == model
            assert requests[-1][1].get("reasoning_effort") == "none"
            assert requests[-1][1]["max_tokens"] == 65535
    assert len(requests) == len(routes) == 2
    assert engine.compression_count == 2


def test_explicit_pin_retains_native_precedence():
    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    kwargs = {}
    pin = {"provider": "custom:another-relay", "model": "arbitrary-summary-v2"}
    engine._apply_summary_route(kwargs, pin)
    assert kwargs == pin


def test_unrelated_model_retains_summary_route(monkeypatch):
    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("other", 500_000, provider="custom:my-omni")
    engine.summary_model = "existing-summary"
    kwargs = {}
    engine._apply_summary_route(kwargs)
    assert kwargs == {"model": "existing-summary"}


def test_engine_loads_through_actual_plugin_manager(native_plugin_manager):
    import yaml_fixture as yaml

    directory = Path(__file__).parent
    manifest = yaml.safe_load((directory / "plugin.yaml").read_text())
    assert {key: manifest[key] for key in ("name", "version", "requires_hermes", "provides_hooks", "provides_tools")} == {
        "name": "xingchi-turn-cap", "version": "0.1.0", "requires_hermes": ">=0.23.5",
        "provides_hooks": [], "provides_tools": [],
    }
    manager = native_plugin_manager()
    loaded = manager._plugins["xingchi-turn-cap"]
    assert loaded.enabled and loaded.error is None
    assert manager._context_engine is not None
    assert manager._context_engine.name == "xingchi-turn-cap"
    assert len(manager._middleware["llm_execution"]) == 1
    assert "plugin.xingchi-turn-cap.status" in manager._plugin_rpc_methods


def test_plugin_context_engine_registry_and_status_share_runtime_instance(monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(Path(__file__).parents[2]))
    from agent.agent_init import _select_context_engine
    from hermes_cli.plugins import _reset_plugin_managers_for_tests, get_plugin_manager

    from plugins import context_engine as context_engine_loader

    # The selected name differs from the Python directory, so discovery cannot
    # create a second engine even if its source-scanning heuristic changes.
    _reset_plugin_managers_for_tests()
    try:
        assert context_engine_loader.find_engine_dir("xingchi-turn-cap") is None
        assert context_engine_loader.load_context_engine("xingchi-turn-cap") is None

        manager = get_plugin_manager()
        manager.discover_and_load()
        plugin_engine = manager._context_engine
        assert plugin_engine is not None
        selected = _select_context_engine({"context": {"engine": "xingchi-turn-cap"}})

        assert selected is not None
        assert selected is not plugin_engine
        assert selected._registry is plugin_engine._registry
        selected.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
        selected.bind_session_state(session_id="integration-session")
        selected.select_context(history(17))
        status_handler = manager._plugin_rpc_methods["plugin.xingchi-turn-cap.status"]
        status = status_handler({}, session_id="integration-session")
        assert status["xingchi_history_replies"] == 17
        assert status["xingchi_trigger"] == 95
        assert status["xingchi_active"] is True
    finally:
        _reset_plugin_managers_for_tests()


@pytest.mark.parametrize("parallel_calls", [95, 100])
def test_oversized_native_result_preserves_history_and_summary_state(parallel_calls, monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    engine._previous_summary = "Earlier verified checkpoint."
    calls = [{"id": f"parallel-{i}", "type": "function", "function": {
        "name": "ping", "arguments": "{}"}} for i in range(parallel_calls)]
    rows = history(100)[:-1] + [
        {"role": "user", "content": "Inspect the parallel results, then continue."},
        {"role": "assistant", "content": None, "tool_calls": calls},
        *({"role": "tool", "tool_call_id": call["id"], "content": "OK"} for call in calls),
    ]
    before = copy.deepcopy(rows)
    old_count = engine.compression_count
    old_summary = engine._previous_summary
    old_provenance = engine._summary_has_user_turn
    old_tail_budget = engine.tail_token_budget
    micro_state = {
        "_micro_compact_cursor": 37,
        "_micro_compact_rolling_summary": "Earlier rolling checkpoint.",
        "_micro_compact_consecutive_failures": 2,
        "_micro_compact_last_failure_cursor": 31,
    }
    for field, value in micro_state.items():
        setattr(engine, field, value)
    summaries = []
    def summarize(**kwargs):
        summaries.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="## Goal\nInspect the parallel results and continue.",
                                    reasoning_content=None, refusal=None),
            finish_reason="stop",
        )])
    monkeypatch.setattr(native, "call_llm", summarize)
    result = engine.compress(rows, current_tokens=20000)
    assert summaries, "The real native summary path must run before result validation"
    assert result == before, "An oversized compaction candidate must not replace the original history"
    assert rows == before
    assert engine.compression_count == old_count
    assert engine._previous_summary == old_summary
    assert engine._summary_has_user_turn == old_provenance
    assert not engine._last_compression_made_progress
    assert engine.tail_token_budget == old_tail_budget
    assert {field: getattr(engine, field) for field in micro_state} == micro_state
    dispatched = []
    blocked = plugin.guard_execution({"messages": result}, lambda request: dispatched.append(request),
                                     model="openai-api-pool", provider="custom:my-omni")
    assert dispatched == []
    assert "No upstream request" in blocked.choices[0].message.content


@pytest.mark.parametrize("summary", [None, "", "   "])
def test_empty_summary_preserves_original_history(summary, monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    rows = history(100)
    before = copy.deepcopy(rows)
    response = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=summary, reasoning_content=None, refusal=None),
        finish_reason="stop",
    )])
    engine._previous_summary = "Earlier checkpoint."
    old_provenance = engine._summary_has_user_turn
    monkeypatch.setattr(native, "call_llm", lambda **kwargs: response)
    assert engine.compress(rows, current_tokens=2500) == before
    assert rows == before
    assert engine.compression_count == 0
    assert engine._previous_summary == "Earlier checkpoint."
    assert engine._summary_has_user_turn == old_provenance
    assert not engine._last_compression_made_progress


def test_summary_exception_keeps_history_and_blocks_dispatch(monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    rows = history(100)
    before = copy.deepcopy(rows)
    def unavailable(**kwargs):
        raise RuntimeError("Synthetic summary service unavailable")
    monkeypatch.setattr(native, "call_llm", unavailable)
    result = engine.compress(rows, current_tokens=2500)
    assert result == before
    assert rows == before
    assert engine.compression_count == 0
    assert not engine._last_compression_made_progress
    dispatched = []
    blocked = plugin.guard_execution({"messages": result}, lambda request: dispatched.append(request),
                                     model="openai-api-pool", provider="custom:my-omni")
    assert dispatched == []
    assert "No upstream request" in blocked.choices[0].message.content


def test_native_noop_keeps_history_and_blocks_dispatch():
    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {"protect_first_n": 1000}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    rows = history(100)
    before = copy.deepcopy(rows)
    assert engine.compress(rows, current_tokens=2500) == before
    assert rows == before
    assert engine.compression_count == 0
    assert not engine._last_compression_made_progress
    dispatched = []
    blocked = plugin.guard_execution({"messages": rows}, lambda request: dispatched.append(request),
                                     model="openai-api-pool", provider="custom:my-omni")
    assert dispatched == []
    assert "No upstream request" in blocked.choices[0].message.content


def test_latest_user_content_survives_native_tail_metadata(monkeypatch):
    from agent.context_compressor import ContextCompressor

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {"target_ratio": 0.1, "protect_last_n": 10}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    rows = history(100)
    rows[-1]["content"] = "Answer code only. Do not run commands or change any system settings."
    before = copy.deepcopy(rows)
    monkeypatch.setattr(ContextCompressor, "_generate_summary", lambda *a, **k: "## Goal\nKeep all user constraints.")
    result = engine.compress(rows, current_tokens=20000)
    assert result[-1]["role"] == before[-1]["role"]
    assert result[-1]["content"] == before[-1]["content"]
    assert rows == before


@pytest.mark.parametrize("model", ["openai-api-pool", "Gemini-4"])
@pytest.mark.parametrize("count", [94, 95, 100])
@pytest.mark.parametrize("api_mode", ["chat_completions", "codex_responses"])
def test_actual_middleware_stops_only_protected_oversized_requests(model, count, api_mode, native_plugin_manager):
    from hermes_cli.middleware import run_llm_execution_middleware

    manager = native_plugin_manager()
    assert manager._plugins["xingchi-turn-cap"].enabled
    calls = []
    payload = {"input" if api_mode == "codex_responses" else "messages": history(count)}
    response = run_llm_execution_middleware(
        payload, lambda request: calls.append(request) or "upstream",
        model=model, provider="custom:my-omni", api_mode=api_mode,
    )
    if count < 95:
        assert response == "upstream"
        assert calls == [payload]
    else:
        assert calls == []
        text = response.output[0].content[0].text if api_mode == "codex_responses" else response.choices[0].message.content
        assert "No upstream request" in text


@pytest.mark.parametrize("api_mode", ["chat_completions", "codex_responses"])
@pytest.mark.parametrize("model,expected_blocked", [
    ("openai-api-pool", True),
    ("Gemini-4", True),
    ("another-model", False),
])
@pytest.mark.parametrize("malformed", [None, [None], ["invalid row"], 95])
def test_malformed_history_cannot_bypass_the_real_guard(api_mode, model, expected_blocked, malformed, native_plugin_manager):
    from hermes_cli.middleware import run_llm_execution_middleware

    native_plugin_manager()
    rows = history(95) + [None] if malformed == 95 else malformed
    before = copy.deepcopy(rows)
    payload = {"input" if api_mode == "codex_responses" else "messages": rows}
    calls = []
    response = run_llm_execution_middleware(
        payload, lambda request: calls.append(request) or "upstream",
        model=model, provider="custom:my-omni", api_mode=api_mode,
    )
    assert rows == before
    if expected_blocked:
        assert calls == []
        text = response.output[0].content[0].text if api_mode == "codex_responses" else response.choices[0].message.content
        assert "malformed history" in text
        assert "No upstream request was sent" in text
        assert response.usage.total_tokens == 0
    else:
        assert response == "upstream"
        assert calls == [payload]


def test_session_status_events_reach_only_the_bound_session(tmp_path, monkeypatch):
    from hermes_cli import plugin_rpc
    from hermes_cli.plugins import PluginManager
    from hermes_cli.plugins_manifest import parse_manifest_file

    directory = Path(__file__).parent
    manifest = parse_manifest_file(directory / "plugin.yaml", directory, "user", "")
    assert manifest is not None
    delivered = []
    monkeypatch.setattr(plugin_rpc, "emit_plugin_session_event", lambda *args: delivered.append(args) or True)
    manager = PluginManager(scope_key=str(tmp_path))
    manager._load_plugin(manifest)
    engine = manager._context_engine
    assert engine is not None
    engine = engine.clone_for_agent()
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    engine.bind_session_state(session_id="session-a")
    engine.select_context(history(17))
    assert len(delivered) == 2
    assert all(row[:3] == ("xingchi-turn-cap", "session-a", "status") for row in delivered)
    plugin_id, session_id, event, payload = delivered[-1]
    assert (plugin_id, session_id, event) == ("xingchi-turn-cap", "session-a", "status")
    assert payload["xingchi_history_replies"] == 17
    assert payload["xingchi_trigger"] == 95
    assert payload["xingchi_active"] is True
    handler = manager._plugin_rpc_methods["plugin.xingchi-turn-cap.status"]
    unbound = handler({}, session_id="session-b")
    assert unbound["available"] is False
    assert unbound["session_bound"] is False
    assert unbound["compactor_available"] is True
    assert "xingchi_history_replies" not in unbound
    assert json.loads(json.dumps(handler({}, session_id="session-a")))["xingchi_history_replies"] == 17
