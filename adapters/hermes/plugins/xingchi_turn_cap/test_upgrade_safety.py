"""The approved route is exact; other routes retain the host behavior."""
import builtins
from types import SimpleNamespace

import pytest

from .test_turn_cap import history, load_plugin, native_plugin_manager

__all__ = ["native_plugin_manager"]


@pytest.mark.parametrize("model, provider, expected", [
    ("openai-api-pool", "custom:my-omni", True),
    ("openai-api-pool", "my-omni", False),
    ("openai-api-pool", "custom:another-relay", False),
    ("Gemini-4", "custom:my-omni", True),
    ("Gemini-4", "custom:another-relay", False),
    ("offical-claude", "custom:my-omni", True),
    ("offical-claude", "my-omni", False),
    ("offical-claude", "custom:another-relay", False),
    ("opus-omniroute", "custom:my-omni", True),
    ("opus-omniroute", "my-omni", False),
    ("opus-omniroute", "custom:another-relay", False),
    ("onmi-gemini3.6", "custom:my-omni", True),
    ("onmi-gemini3.6", "my-omni", False),
    ("onmi-gemini3.6", "custom:another-relay", False),
    ("opencode-go", "custom:my-omni", False),
    ("other", "custom:my-omni", False),
    ("xingchi/gpt", "custom:my-omni", False),
    ("openai-compatible-responses-xingchi/gpt", "custom:my-omni", False),
    ("gpt", "openai-compatible-responses-xingchi", False),
    ("openai-api-pool-extra", "custom:my-omni", False),
    ("openai-api-pool", "", False),
])
def test_only_the_approved_exact_route_has_count_pressure(model, provider, expected):
    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model(model, 500_000, provider=provider)
    rows = history(95)
    assert plugin.protected_route(model, provider) is expected
    assert engine.should_compress_preflight(rows) is expected
    assert engine.get_status()["xingchi_active"] is expected
    calls = []
    result = plugin.guard_execution(
        {"messages": rows}, lambda request: calls.append(request) or "sent",
        model=model, provider=provider,
    )
    assert len(calls) == (0 if expected else 1)
    if expected:
        assert "No upstream request" in result.choices[0].message.content
    else:
        assert result == "sent"


@pytest.mark.parametrize("model", ["offical-claude", "opus-omniroute", "onmi-gemini3.6"])
@pytest.mark.parametrize("identity, expected", [
    ("custom:my-omni", True),
    ("custom:another-relay", False),
    ("", None),
])
def test_custom_identity_is_resolved(monkeypatch, model, identity, expected):
    from hermes_cli import runtime_provider_custom

    monkeypatch.setattr(
        runtime_provider_custom, "routed_custom_identity",
        lambda base_url, model, config: identity,
    )
    plugin = load_plugin()
    assert plugin.protected_route(
        model, "custom", base_url="https://synthetic.example/v1", config={},
    ) is expected


@pytest.mark.parametrize("model", ["offical-claude", "opus-omniroute", "onmi-gemini3.6"])
def test_below_cap_keeps_native_dispatch(model):
    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model(model, 500_000, provider="custom:my-omni")
    rows = history(94)
    assert engine.should_compress_preflight(rows) is False
    assert engine.get_status()["xingchi_active"] is True
    calls = []
    result = plugin.guard_execution(
        {"messages": rows}, lambda request: calls.append(request) or "sent",
        model=model, provider="custom:my-omni",
    )
    assert result == "sent"
    assert len(calls) == 1


@pytest.mark.parametrize("drift", [
    "missing_module", "missing_method", "changed_signature", "generation_reader",
    "snapshot_field", "snapshot_attribute", "threshold_signature", "summary_success", "cooldown_clear",
    "sanitizer_missing", "sanitizer_signature", "summary_generate", "summary_fallback",
    "summary_provenance", "summary_focus", "scaffold_flags", "summary_call", "summary_route_pin",
    # The plugin hands the host's heading and sentinel text to the policy, so these
    # constants still gate compaction: a rename must degrade, not summarise with a
    # stale heading the host can no longer recognise.
    "task_heading", "no_user_sentinel", "legacy_heading",
    "snapshot_grounding",
    "tail_cut", "summary_prefix",
])
def test_compactor_upgrade_drift_keeps_real_dispatch_guard(drift, monkeypatch, native_plugin_manager):
    from agent import context_compressor as native
    from hermes_cli import config as configuration
    from hermes_cli import middleware

    monkeypatch.setattr(configuration, "load_config_readonly", lambda: {"compression": {}})
    import_failures = []
    if drift == "missing_module":
        original = builtins.__import__

        def changed_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "agent.conversation_compression" and "_snapshot_compressor_attempt_state" in fromlist:
                import_failures.append(name)
                raise ImportError("synthetic removed compaction helper", name=name)
            return original(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", changed_import)
    elif drift == "missing_method":
        monkeypatch.delattr(native.ContextCompressor, "_finalize_compressed")
    elif drift == "summary_success":
        monkeypatch.delattr(native.ContextCompressor, "_record_summary_success")
    elif drift == "cooldown_clear":
        monkeypatch.delattr(native.ContextCompressor, "_clear_compression_failure_cooldown")
    elif drift == "sanitizer_missing":
        monkeypatch.delattr(native.ContextCompressor, "_sanitize_tool_pairs")
    elif drift == "sanitizer_signature":
        monkeypatch.setattr(native.ContextCompressor, "_sanitize_tool_pairs", lambda self, *, new_required: [])
    elif drift == "scaffold_flags":
        from agent import conversation_compression_scaffolding as scaffold

        monkeypatch.setattr(scaffold, "has_scaffolding_flag", lambda *, new_required: None)
    elif drift in {"summary_generate", "summary_fallback", "summary_provenance", "summary_focus"}:
        method = {
            "summary_generate": "_generate_summary",
            "summary_fallback": "_build_static_fallback_summary",
            "summary_provenance": "_transcript_has_real_user_turn",
            "summary_focus": "_derive_auto_focus_topic",
        }[drift]
        monkeypatch.setattr(native.ContextCompressor, method, lambda *, new_required: None)
    elif drift in {"task_heading", "no_user_sentinel", "legacy_heading"}:
        module = native if drift != "legacy_heading" else __import__(
            "session_rules.turns", fromlist=["turns"]
        )
        monkeypatch.delattr(
            module,
            {
                "task_heading": "HISTORICAL_TASK_HEADING",
                "no_user_sentinel": "_NO_USER_TASK_SENTINEL",
                "legacy_heading": "_LEGACY_ACTIVE_TASK_HEADING",
            }[drift],
        )
    elif drift in {"snapshot_grounding", "tail_cut", "summary_prefix"}:
        method = {
            "snapshot_grounding": "_ground_historical_task_snapshot",
            "tail_cut": "_find_tail_cut_by_tokens",
            "summary_prefix": "_strip_summary_prefix",
        }[drift]
        monkeypatch.setattr(native.ContextCompressor, method, lambda *, new_required: None)
    elif drift == "summary_call":
        monkeypatch.setattr(native.ContextCompressor, "_call_summary_llm", lambda *, new_required: None)
    elif drift == "summary_route_pin":
        monkeypatch.setattr(native, "pin_summary_route", lambda route, *, new_required: None)
    elif drift == "changed_signature":
        monkeypatch.setattr(native.ContextCompressor, "compress", lambda self, *, new_required: [])
    elif drift == "threshold_signature":
        from agent import agent_init

        monkeypatch.setattr(agent_init, "_compression_threshold", lambda *, new_required: 0.5)
    elif drift == "generation_reader":
        from agent import conversation_compression

        monkeypatch.setattr(conversation_compression, "_COMPRESSOR_ATTEMPT_GENERATION", SimpleNamespace(get=None))
    elif drift == "snapshot_field":
        from agent import conversation_compression

        fields = conversation_compression._COMPRESSOR_ATTEMPT_STATE_FIELDS
        monkeypatch.setattr(conversation_compression, "_COMPRESSOR_ATTEMPT_STATE_FIELDS",
                            tuple(field for field in fields if field != "_previous_summary"))
    else:
        original_init = native.ContextCompressor.__init__

        def changed_init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            del self._previous_summary

        monkeypatch.setattr(native.ContextCompressor, "__init__", changed_init)
    try:
        plugin = load_plugin()
    except ImportError:
        pytest.fail("Native import drift removed the independent dispatch guard")
    engines, callbacks, methods = [], [], []
    ctx = SimpleNamespace(
        register_context_engine=engines.append,
        register_middleware=lambda kind, fn: callbacks.append(fn),
        register_rpc=lambda *args: methods.append(args),
    )
    plugin.register(ctx)
    if drift == "missing_module":
        assert import_failures == ["agent.conversation_compression"]
    assert len(callbacks) == 1
    assert engines == []
    assert len(methods) == 1
    status = methods[0][1]({}, session_id="upgrade-probe")
    assert status["compactor_available"] is False
    assert status["available"] is False
    assert status["dispatch_guard_available"] is True
    manager = native_plugin_manager()
    assert len(manager._middleware["llm_execution"]) == 1
    calls = []
    rows = history(95)
    result = middleware.run_llm_execution_middleware(
        {"messages": rows}, lambda request: calls.append(request) or "sent",
        model="openai-api-pool", provider="custom:my-omni", api_mode="chat_completions",
    )
    assert calls == []
    assert "No upstream request" in result.choices[0].message.content
    assert middleware.run_llm_execution_middleware(
        {"messages": history(94)}, lambda request: calls.append(request) or "sent",
        model="openai-api-pool", provider="custom:my-omni", api_mode="chat_completions",
    ) == "sent"
    assert len(calls) == 1
    loaded = manager._plugins["xingchi-turn-cap"]
    assert loaded.enabled and loaded.error is None
    assert manager._context_engine is None
    assert len(manager._middleware["llm_execution"]) == 1
    assert manager._plugin_rpc_methods["plugin.xingchi-turn-cap.status"](
        {}, session_id="upgrade-probe",
    )["compactor_available"] is False

@pytest.mark.parametrize("initialization_error", [ValueError, OSError])
def test_adapter_initialization_failure_leaves_guard_enabled(initialization_error, monkeypatch):
    from hermes_cli import config as configuration

    plugin = load_plugin()

    def unreadable_config():
        raise initialization_error("synthetic config load failure")

    monkeypatch.setattr(configuration, "load_config_readonly", unreadable_config)
    engines, callbacks, methods = [], [], []
    plugin.register(SimpleNamespace(
        register_context_engine=engines.append,
        register_middleware=lambda kind, fn: callbacks.append(fn),
        register_rpc=lambda *args: methods.append(args),
    ))
    assert engines == [] and len(callbacks) == 1
    assert methods[0][1]({}, session_id="synthetic-config")["compatibility_error"] == initialization_error.__name__
    calls = []
    result = callbacks[0]({"messages": history(95)}, lambda request: calls.append(request),
                          model="openai-api-pool", provider="custom:my-omni")
    assert calls == []
    assert "No upstream request" in result.choices[0].message.content


def test_summary_routing_inherits_the_host_implementation():
    from agent.context_compressor import ContextCompressor

    plugin = load_plugin()
    assert plugin.TurnCapEngine._apply_summary_route is ContextCompressor._apply_summary_route


def test_initialization_diagnostic_names_the_site_without_echoing_exception(monkeypatch, caplog):
    from hermes_cli import config as configuration

    plugin = load_plugin()

    def unreadable_config():
        raise OSError("synthetic-sensitive-value-must-not-be-logged")

    monkeypatch.setattr(configuration, "load_config_readonly", unreadable_config)
    methods = []
    plugin.register(SimpleNamespace(
        register_context_engine=lambda engine: None,
        register_middleware=lambda *args: None,
        register_rpc=lambda *args: methods.append(args),
    ))
    state = methods[0][1]({}, session_id="synthetic-diagnostic")
    function_name, separator, line = state["compatibility_site"].partition(":")
    assert function_name == "unreadable_config" and separator == ":"
    assert int(line) == unreadable_config.__code__.co_firstlineno + 1
    assert "adapter initialization failed" in caplog.text
    assert "compatibility change" not in caplog.text
    assert "synthetic-sensitive-value-must-not-be-logged" not in str(state) + caplog.text


def test_entrypoint_does_not_invent_unknown_exports():
    plugin = load_plugin()
    assert plugin.__getattr__("TurnCapEngine").__name__ == "TurnCapEngine"
    for name in ("nonexistent_export", "TRIGGER", "ContextCompressor", "config", "registry"):
        with pytest.raises(AttributeError, match=name):
            plugin.__getattr__(name)