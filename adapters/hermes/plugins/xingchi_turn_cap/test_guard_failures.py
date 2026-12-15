"""Keep dispatch protection observable when optional host services fail."""
import copy
import importlib
import logging
from types import SimpleNamespace

import pytest

from .test_turn_cap import history, load_plugin


@pytest.mark.parametrize("failure", ["config", "helper", "unmapped"])
@pytest.mark.parametrize("api_mode", ["chat_completions", "codex_responses", "anthropic_messages"])
@pytest.mark.parametrize("replies", [94, 95])
def test_unbound_unknown_route_does_not_send_over_limit(failure, api_mode, replies, monkeypatch, caplog):
    from agent.transports import get_transport
    from hermes_cli import config, middleware, plugins, runtime_provider_custom

    def unavailable(*args, **kwargs):
        raise OSError("synthetic-sensitive-diagnostic")

    monkeypatch.setattr(config, "load_config_readonly", unavailable if failure == "config" else dict)
    if failure == "helper":
        monkeypatch.setattr(runtime_provider_custom, "routed_custom_identity", unavailable)
    plugin = load_plugin()
    registry = plugin.StatusRegistry()
    hook_failures = []
    monkeypatch.setattr(plugins, "_delivery_manager", lambda: SimpleNamespace(
        _middleware={"llm_execution": [registry.guard_execution]},
        _report_hook_failure=lambda *args, **kwargs: hook_failures.append(args),
    ))
    payload = {"input" if api_mode == "codex_responses" else "messages": history(replies)}
    before = copy.deepcopy(payload)
    sends = []
    with caplog.at_level(logging.WARNING, logger=plugin.__name__):
        result = middleware.run_llm_execution_middleware(
            payload, lambda request: sends.append(request) or "sent",
            model="openai-api-pool", provider="custom", base_url="https://synthetic.example/v1",
            session_id="unbound-session", api_mode=api_mode,
        )
    assert payload == before
    assert hook_failures == []
    assert "synthetic-sensitive-diagnostic" not in caplog.text
    if replies == 94:
        assert sends == [payload] and result == "sent"
    else:
        assert sends == [], "An unresolved target identity must not disable the final history guard"
        transport = get_transport(api_mode)
        assert transport is not None
        normalized = transport.normalize_response(result)
        assert "route identity" in normalized.content
        assert "No upstream request was sent" in normalized.content


@pytest.mark.parametrize("provider,model", [
    ("custom:another-relay", "openai-api-pool"),
    ("custom", "another-model"),
])
def test_known_other_route_stays_usable_during_lookup_failure(provider, model, monkeypatch):
    from hermes_cli import config

    def unavailable():
        raise OSError("synthetic config failure")

    monkeypatch.setattr(config, "load_config_readonly", unavailable)
    plugin = load_plugin()
    sends = []
    payload = {"messages": history(95)}
    result = plugin.StatusRegistry().guard_execution(
        payload, lambda request: sends.append(request) or "sent",
        provider=provider, model=model, base_url="https://other.example/v1",
    )
    assert result == "sent" and sends == [payload]


def test_unbound_status_separates_registered_guard_from_session_engine(monkeypatch):
    from hermes_cli import config

    monkeypatch.setattr(config, "load_config_readonly", lambda: {"compression": {}})
    plugin = load_plugin()
    engines, guards, handlers = [], [], []
    plugin.register(SimpleNamespace(
        register_middleware=lambda kind, callback: guards.append(callback),
        register_context_engine=engines.append,
        register_rpc=lambda name, callback: handlers.append(callback),
    ))
    status = handlers[0]({}, session_id="not-resident")
    assert status["available"] is False
    assert status["session_bound"] is False
    assert status["compactor_available"] is True
    assert "status_rpc_error" not in status
    assert len(guards) == len(engines) == 1
    bound = engines[0].clone_for_agent()
    bound.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    bound.bind_session_state(session_id="resident")
    resident = handlers[0]({}, session_id="resident")
    assert resident["available"] is resident["session_bound"] is True
    assert resident["xingchi_active"] is True
    assert "xingchi_history_replies" not in handlers[0]({}, session_id="not-resident")


@pytest.mark.parametrize("rpc_failure", [ValueError, RuntimeError])
def test_status_registration_failure_does_not_drop_compactor_or_guard(rpc_failure, monkeypatch, caplog):
    from hermes_cli import config

    monkeypatch.setattr(config, "load_config_readonly", lambda: {"compression": {}})
    plugin = load_plugin()
    engines, guards = [], []

    def refuse_status(*args):
        raise rpc_failure("synthetic-sensitive-diagnostic")

    with caplog.at_level(logging.WARNING, logger=plugin.__name__):
        plugin.register(SimpleNamespace(
            register_middleware=lambda kind, callback: guards.append(callback),
            register_context_engine=engines.append,
            register_rpc=refuse_status,
        ))
    assert len(engines) == len(guards) == 1
    registry = guards[0].__self__
    status = registry.status(session_id="not-resident")
    assert status["available"] is False
    assert status["compactor_available"] is True
    assert status["status_rpc_error"] == rpc_failure.__name__
    assert "synthetic-sensitive-diagnostic" not in caplog.text
    sends = []
    blocked = guards[0]({"messages": history(95)}, lambda request: sends.append(request),
                        model="openai-api-pool", provider="custom:my-omni")
    assert sends == []
    assert "No upstream request" in blocked.choices[0].message.content


@pytest.mark.parametrize("replies", [94, 95])
@pytest.mark.parametrize("failure", ["helper", "missing-url"])
def test_bound_unknown_route_does_not_become_known_unprotected(replies, failure, monkeypatch):
    from hermes_cli import runtime_provider_custom

    def unavailable(*args, **kwargs):
        raise OSError("synthetic-sensitive-diagnostic")

    monkeypatch.setattr(runtime_provider_custom, "routed_custom_identity", unavailable)
    plugin = load_plugin()
    registry = plugin.StatusRegistry()
    engine = plugin.TurnCapEngine(config={"compression": {}}, registry=registry)
    endpoint = "" if failure == "missing-url" else "https://synthetic.example/v1"
    engine.update_model("openai-api-pool", 500_000, base_url=endpoint, provider="custom")
    engine.bind_session_state(session_id="unresolved-resident")
    sends = []
    payload = {"messages": history(replies)}
    result = registry.guard_execution(
        payload, lambda request: sends.append(request) or "sent", model="openai-api-pool",
        provider="custom", base_url=endpoint, session_id="unresolved-resident",
    )
    assert len(sends) == (1 if replies == 94 else 0)
    if replies == 94:
        assert result == "sent"
    else:
        assert "route identity" in result.choices[0].message.content


def test_missing_status_registration_keeps_the_compactor():
    plugin = load_plugin()
    engines, guards = [], []
    plugin.register(SimpleNamespace(
        register_context_engine=engines.append,
        register_middleware=lambda name, callback: guards.append(callback),
    ))
    registry = guards[0].__self__
    status = registry.status(session_id="not-resident")
    assert len(engines) == len(guards) == 1
    assert status["compactor_available"] is True
    assert status["status_rpc_error"] == "Unavailable"


def test_responses_local_usage_has_native_fields():
    from agent.transports.codex import ResponsesApiTransport

    plugin = load_plugin()
    sends = []
    result = plugin.guard_execution(
        {"input": history(95)}, lambda request: sends.append(request),
        model="openai-api-pool", provider="custom:my-omni", api_mode="codex_responses",
    )
    assert sends == []
    assert (result.usage.input_tokens, result.usage.output_tokens, result.usage.total_tokens) == (0, 0, 0)
    assert not hasattr(result.usage, "prompt_tokens")
    assert ResponsesApiTransport().normalize_response(result).finish_reason == "stop"


def test_bound_unknown_route_keeps_compaction_and_stop_consistent(monkeypatch):
    plugin = load_plugin()
    compactor = importlib.import_module("._compactor", plugin.__name__)
    monkeypatch.setattr(compactor, "protected_route", lambda *args: None)
    registry = plugin.StatusRegistry()
    engine = compactor.TurnCapEngine(config={"compression": {}}, registry=registry)
    engine.update_model("openai-api-pool", 500_000, provider="custom", base_url="")
    engine.bind_session_state(session_id="joint")
    assert engine._route_is_protected is None
    assert engine._protected() is True
    assert engine.should_compress_preflight(history(95)) is True
    assert engine.abort_on_summary_failure is True
    assert engine.get_status()["xingchi_active"] is True

    def requery(*args):
        raise AssertionError("bound route identity must not be resolved again")

    monkeypatch.setattr(plugin, "protected_route", requery)
    sends = []
    response = registry.guard_execution(
        {"messages": history(95)}, sends.append, model="openai-api-pool", provider="custom",
        base_url="", session_id="joint",
    )
    assert sends == []
    assert response.id == "local-history-limit"
    assert "route identity" in response.choices[0].message.content
    assert "adds one replayed reply" in response.choices[0].message.content
    status = registry.status(session_id="joint")
    assert status["available"] is True
    assert status["session_bound"] is True
    assert status["xingchi_active"] is True


def test_delegated_child_unknown_route_keeps_native_path(monkeypatch):
    from agent.delegation_context import delegated_child_context

    plugin = load_plugin()
    compactor = importlib.import_module("._compactor", plugin.__name__)
    monkeypatch.setattr(compactor, "protected_route", lambda *args: None)
    registry = plugin.StatusRegistry()
    engine = compactor.TurnCapEngine(config={"compression": {}}, registry=registry)
    engine.update_model("openai-api-pool", 500_000, provider="custom", base_url="")
    engine.bind_session_state(session_id="child")
    with delegated_child_context():
        assert engine._guard_active() is False
        sends = []
        response = registry.guard_execution(
            {"messages": history(95)}, sends.append, model="openai-api-pool", provider="custom",
            base_url="", session_id="child",
        )
    assert response is None
    assert len(sends) == 1


@pytest.mark.parametrize("bad_request", [None, {"messages": "not-a-list"}])
def test_malformed_unknown_route_returns_specific_local_stop(bad_request):
    plugin = load_plugin()
    sends = []
    response = plugin.guard_execution(bad_request, sends.append, _route_is_protected=None)
    assert sends == []
    assert response.id == "local-history-limit"
    assert "malformed history" in response.choices[0].message.content


@pytest.mark.parametrize("route", [False, 0, ""])
def test_falsey_unprotected_route_still_passes(route):
    plugin = load_plugin()
    sends = []
    response = plugin.guard_execution(
        {"messages": history(95)}, sends.append, _route_is_protected=route,
    )
    assert response is None
    assert len(sends) == 1


def test_anthropic_unknown_route_stop_has_native_fields():
    plugin = load_plugin()
    response = plugin.guard_execution(
        {"messages": history(95)}, lambda request: None, api_mode="anthropic_messages",
        _route_is_protected=None,
    )
    assert response.id == "local-history-limit"
    assert response.stop_reason == "end_turn"
    assert response.usage.input_tokens == response.usage.output_tokens == 0
    assert "route identity" in response.content[0].text
