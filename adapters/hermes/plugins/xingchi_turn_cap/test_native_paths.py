"""Native host seams and failure behavior for the turn-cap engine."""
import copy
import logging
from types import SimpleNamespace

import pytest

from .test_turn_cap import history, load_plugin


def response():
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="## Goal\nContinue the task.", refusal=None),
        finish_reason="stop",
    )])


@pytest.mark.parametrize("model", ["openai-api-pool", "Gemini-4", "offical-claude", "opus-omniroute", "onmi-gemini3.6"])
@pytest.mark.parametrize("replies", [94, 95])
def test_named_custom_runtime_keeps_preflight_and_dispatch_protected(model, replies, monkeypatch):
    from hermes_cli import config as configuration
    from hermes_cli import runtime_provider as runtime
    from hermes_cli.runtime_provider_custom import _resolve_named_custom_runtime

    config = {"providers": {"my-omni": {
        "base_url": "https://synthetic.example/v1",
        "models": [model],
    }}}
    monkeypatch.setattr(runtime, "load_config", lambda: copy.deepcopy(config))
    monkeypatch.setattr(configuration, "load_config_readonly", lambda: copy.deepcopy(config))
    route = _resolve_named_custom_runtime(
        requested_provider="custom:my-omni", explicit_api_key="synthetic-only",
        target_model=model, config=config,
    )
    assert route["provider"] == "custom"
    assert route["requested_provider"] == "custom:my-omni"
    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}, **config})
    engine.update_model(route["model"], 500_000, base_url=route["base_url"], provider=route["provider"])
    rows = history(replies)
    assert engine.should_compress_preflight(rows) is (replies == 95)
    assert engine.abort_on_summary_failure
    assert engine.get_status()["xingchi_active"]
    sent = []
    result = plugin.guard_execution(
        {"messages": rows}, lambda request: sent.append(request) or "sent",
        model=route["model"], provider=route["provider"], base_url=route["base_url"],
    )
    if replies == 95:
        assert sent == [], "Resolved custom provider bypassed the final dispatch guard"
        assert "No upstream request" in result.choices[0].message.content
    else:
        assert len(sent) == 1 and result == "sent"


@pytest.mark.parametrize("model", ["openai-api-pool", "Gemini-4", "offical-claude", "opus-omniroute", "onmi-gemini3.6"])
@pytest.mark.parametrize("endpoint", ["https://other.example/v1", "https://synthetic.example/elsewhere"])
def test_resolved_custom_other_endpoint_is_not_protected(model, endpoint, monkeypatch):
    from hermes_cli import config as configuration

    config = {"providers": {
        "my-omni": {"base_url": "https://synthetic.example/v1", "models": [model]},
        "another-relay": {"base_url": endpoint, "models": [model]},
    }}
    monkeypatch.setattr(configuration, "load_config_readonly", lambda: copy.deepcopy(config))
    plugin = load_plugin()
    assert not plugin.protected_route(model, "custom", endpoint)
    engine = plugin.TurnCapEngine(config=config)
    engine.update_model(model, 500_000, base_url=endpoint, provider="custom")
    assert not engine.should_compress_preflight(history(95))
    assert not engine.abort_on_summary_failure
    sent = []
    assert plugin.guard_execution(
        {"messages": history(95)}, lambda request: sent.append(request) or "sent",
        model=model, provider="custom", base_url=endpoint,
    ) == "sent"
    assert len(sent) == 1


@pytest.mark.parametrize("failure", ["config", "helper"])
def test_bound_route_identity_keeps_guard_active_during_config_lookup_failure(failure, monkeypatch):
    from hermes_cli import config as configuration
    from hermes_cli import middleware, runtime_provider_custom
    from hermes_cli import plugins as plugin_host

    failures_seen = []

    def unavailable(*args, **kwargs):
        failures_seen.append(failure)
        raise RuntimeError("synthetic-sensitive-diagnostic")

    config = {"compression": {}, "providers": {
        "my-omni": {
            "base_url": "https://synthetic.example/v1", "models": ["openai-api-pool"],
        },
        "another-relay": {
            "base_url": "https://other.example/v1", "models": ["openai-api-pool"],
        },
    }}
    plugin = load_plugin()
    registry = plugin.StatusRegistry()
    target = plugin.TurnCapEngine(config=config, registry=registry)
    target.update_model("openai-api-pool", 500_000, base_url="https://synthetic.example/v1", provider="custom")
    target.bind_session_state(session_id="synthetic-target-route")
    other = target.clone_for_agent()
    other.update_model("openai-api-pool", 500_000, base_url="https://other.example/v1", provider="custom")
    other.bind_session_state(session_id="synthetic-other-route")
    if failure == "config":
        monkeypatch.setattr(configuration, "load_config_readonly", unavailable)
    else:
        monkeypatch.setattr(configuration, "load_config_readonly", dict)
        monkeypatch.setattr(runtime_provider_custom, "routed_custom_identity", unavailable)
    assert not plugin.protected_route("openai-api-pool", "custom", "https://synthetic.example/v1")
    assert failures_seen == [failure]
    guard = registry.guard_execution
    hook_failures = []
    monkeypatch.setattr(plugin_host, "_delivery_manager", lambda: SimpleNamespace(
        _middleware={"llm_execution": [guard]},
        _report_hook_failure=lambda *args, **kwargs: hook_failures.append((args, kwargs)),
    ))
    sent = []
    result = middleware.run_llm_execution_middleware(
        {"messages": history(95)}, lambda request: sent.append(request) or "sent",
        model="openai-api-pool", provider="custom", base_url="https://synthetic.example/v1",
        api_mode="chat_completions", session_id="synthetic-target-route",
    )
    assert sent == [], "The bound target route lost its final dispatch guard"
    assert "No upstream request" in result.choices[0].message.content
    sent_other = []
    assert middleware.run_llm_execution_middleware(
        {"messages": history(95)}, lambda request: sent_other.append(request) or "sent",
        model="openai-api-pool", provider="custom", base_url="https://other.example/v1",
        api_mode="chat_completions", session_id="synthetic-other-route",
    ) == "sent"
    assert len(sent_other) == 1
    assert hook_failures == []


def test_responses_function_calls_count_but_outputs_do_not():
    plugin = load_plugin()
    rows = [
        {"type": "function_call", "call_id": "synthetic-1", "name": "ping", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "synthetic-1", "output": "OK"},
        {"type": "function_call", "call_id": "synthetic-2", "name": "ping", "arguments": "{}"},
        {"role": "assistant", "content": "Done."},
    ]
    assert plugin.reply_count(rows) == 3


def test_status_emitter_failure_keeps_rpc_available(caplog):
    plugin = load_plugin()
    events = []

    def emit(session_id, kind, status):
        events.append((session_id, kind, status))
        if len(events) == 1:
            raise RuntimeError("Synthetic delivery failure")

    registry = plugin.StatusRegistry(emit)
    engine = plugin.TurnCapEngine(config={"compression": {}}, registry=registry)
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    with caplog.at_level(logging.DEBUG, logger=plugin.__name__):
        engine.bind_session_state(session_id="synthetic-emitter-gap")
    assert "Turn-cap status delivery failed" in caplog.text
    engine.select_context(history(3))
    assert registry.status(session_id="synthetic-emitter-gap")["xingchi_history_replies"] == 3
    assert len(events) == 2
    assert events[0][:2] == ("synthetic-emitter-gap", "status")
    assert events[0][2]["xingchi_history_replies"] == 0
    assert events[0][2]["xingchi_active"] is True
    assert events[-1][2]["xingchi_history_replies"] == 3


@pytest.mark.parametrize("model", ["openai-api-pool", "Gemini-4", "offical-claude", "opus-omniroute", "onmi-gemini3.6"])
@pytest.mark.parametrize("replies", [94, 95])
def test_native_host_invokes_count_preflight_below_token_threshold(model, replies, monkeypatch):
    from agent import context_compressor as native
    from agent.turn_context_compaction import (
        CompactionOutcome,
        _engine_preflight_maintenance,
    )

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model(model, 500_000, provider="custom:my-omni")
    calls = []
    monkeypatch.setattr(native, "call_llm", lambda **kwargs: calls.append(kwargs) or response())
    rows = history(replies)
    before = copy.deepcopy(rows)
    out = CompactionOutcome(rows, "Keep task", None, len(rows) - 1)
    dispatched = []

    def compress(messages, system_message, **kwargs):
        assert kwargs.get("approx_tokens") == 2500
        dispatched.append(kwargs)
        return engine.compress(messages, current_tokens=kwargs["approx_tokens"]), system_message

    agent = SimpleNamespace(_compress_context=compress, _empty_content_retries=2)
    assert engine.get_status()["xingchi_history_replies"] == 0
    assert 2500 < engine.threshold_tokens
    _engine_preflight_maintenance(agent, out, engine, 2500, "Keep task", "synthetic-task")
    assert rows == before
    if replies == 94:
        assert dispatched == [] and calls == []
        assert not out.compressed
        assert out.messages is rows
        assert engine.get_status()["xingchi_history_replies"] == 94
    else:
        assert len(dispatched) == 1 and len(calls) == 1
        assert dispatched[0]["trigger"] == "engine_preflight"
        assert out.compressed and not out.blocked
        assert plugin.reply_count(out.messages) < 95
        assert any("## Goal\nContinue the task." in row.get("content", "")
                   for row in out.messages if isinstance(row.get("content"), str))
        assert out.messages[-1]["content"] == "Continue the task."
        assert agent._empty_content_retries == 0


@pytest.mark.parametrize("provider", ["custom:my-omni", "custom"])
@pytest.mark.parametrize("replies", [94, 95])
def test_full_host_preflight_uses_real_compression_facade(provider, replies, monkeypatch):
    from agent import context_compressor as native
    from agent.compression_facade import CompressionFacadeMixin
    from agent.turn_context_compaction import CompactionOutcome, _preflight_compression
    from tools.todo_tool import TodoStore

    class Agent(CompressionFacadeMixin):
        def _conversation_root_id(self):
            return "synthetic-preflight"

        def _emit_status(self, message):
            self.statuses.append(message)

        def _emit_warning(self, message):
            self.warnings.append(message)

    plugin = load_plugin()
    base_url = "https://synthetic.example/v1"
    config = {"compression": {}, "providers": {"my-omni": {
        "base_url": base_url, "models": ["openai-api-pool"],
    }}}
    engine = plugin.TurnCapEngine(config=config)
    engine.update_model("openai-api-pool", 500_000, base_url=base_url, provider=provider)
    agent = Agent()
    agent.__dict__.update(
        context_compressor=engine, compression_enabled=True, compression_in_place=True,
        _compression_feasibility_checked=True, _retain_seeded_system_prompt=True,
        _cached_system_prompt="Keep task", _session_db=None, persistence=None,
        _memory_manager=None, session_id="synthetic-preflight", model="openai-api-pool",
        provider=provider, api_mode="chat_completions", base_url=base_url,
        tools=[], log_prefix="", quiet_mode=True, _empty_content_retries=2,
        statuses=[], warnings=[], _todo_store=TodoStore(),
    )
    calls = []
    monkeypatch.setattr(native, "call_llm", lambda **kwargs: calls.append(kwargs) or response())
    rows = history(replies)
    before = copy.deepcopy(rows)
    out = CompactionOutcome(rows, "Keep task", None, len(rows) - 1)
    _preflight_compression(agent, out, "Keep task", "Continue the task.", "synthetic-preflight")
    assert rows == before
    assert not out.blocked
    if replies == 94:
        assert calls == []
        assert out.messages is rows
        assert not out.compressed
    else:
        assert len(calls) == 1
        assert out.compressed
        assert plugin.reply_count(out.messages) < 95
        assert any("## Goal\nContinue the task." in row.get("content", "")
                   for row in out.messages if isinstance(row.get("content"), str))
        assert out.messages[-1]["content"] == "Continue the task."
        assert engine.compression_count == 1
        assert agent._empty_content_retries == 0
        assert agent.warnings == []


@pytest.mark.parametrize("model", ["openai-api-pool", "unrelated-model"])
def test_below_reply_cap_native_compression_keeps_content_and_updates_status(model, monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    events = []
    registry = plugin.StatusRegistry(lambda *args: events.append(args))
    engine = plugin.TurnCapEngine(config={"compression": {}}, registry=registry)
    engine.update_model(model, 500_000, provider="custom:my-omni")
    engine.bind_session_state(session_id="synthetic-native-gap")
    engine.select_context(history(1))
    engine.tail_token_budget = 200
    calls = []
    monkeypatch.setattr(native, "call_llm", lambda **kwargs: calls.append(kwargs) or response())
    rows = history(30)
    before = copy.deepcopy(rows)
    result = engine.compress(rows, current_tokens=12500, force=True)
    assert len(calls) == 1
    assert len(result) < len(rows)
    assert result[-1]["content"] == "Continue the task."
    assert rows == before
    assert engine.compression_count == 1
    assert registry.status(session_id="synthetic-native-gap")["xingchi_history_replies"] == plugin.reply_count(result)
    assert events[-1][2]["xingchi_history_replies"] == plugin.reply_count(result)
    assert events[-1][2]["xingchi_history_replies"] != 1


def test_unprotected_summary_failure_preserves_native_main_fallback(monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("unrelated-model", 500_000, provider="custom:my-omni",
                        base_url="https://synthetic.example/v1", api_key="synthetic-only")
    engine.summary_model = "synthetic-unrelated-summary"
    calls = []
    markers = []

    def summary(**kwargs):
        calls.append(kwargs)
        markers.append(engine._summary_model_fallen_back)
        return response()

    monkeypatch.setattr(native, "call_llm", summary)
    result = engine._on_summary_failure(RuntimeError("empty content"), history(20), None, "")
    assert isinstance(result, str) and "Continue the task." in result
    assert len(calls) == 1
    assert markers == [True]
    assert not engine._summary_model_fallen_back
    assert engine.summary_model == ""
    runtime = calls[0]["main_runtime"]
    assert runtime["model"] == "unrelated-model"
    assert runtime["provider"] == "custom:my-omni"
    assert runtime["base_url"] == "https://synthetic.example/v1"
    assert runtime["api_key"] == "synthetic-only"
