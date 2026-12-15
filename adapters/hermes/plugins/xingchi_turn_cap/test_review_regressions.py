"""Regressions from independent review, using the installed native compactor."""
import copy
import time
from types import SimpleNamespace

import pytest

from .test_turn_cap import history, load_plugin


@pytest.mark.parametrize("model, configured_abort, expected_abort", [
    ("unrelated-model", False, False),
    ("unrelated-model", True, True),
    ("openai-api-pool", False, True),
    ("openai-api-pool", True, True),
    ("Gemini-4", False, True),
    ("Gemini-4", True, True),
])
def test_failure_policy_is_scoped_to_protected_route(model, configured_abort, expected_abort, monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {"abort_on_summary_failure": configured_abort}})
    engine.update_model(model, 500_000, provider="custom:my-omni")
    engine.tail_token_budget = 200
    rows = history(30)
    before = copy.deepcopy(rows)
    summary_calls = []

    def unavailable(**kwargs):
        summary_calls.append(kwargs)
        raise RuntimeError("Synthetic summary failure")

    monkeypatch.setattr(native, "call_llm", unavailable)
    result = engine.compress(rows, current_tokens=12500, force=True)
    assert len(summary_calls) == 1
    assert "Synthetic summary failure" in engine._last_summary_error
    assert engine._summary_failure_cooldown_until > time.monotonic()
    assert rows == before
    assert engine._last_compress_aborted is expected_abort
    if expected_abort:
        assert result == before
        assert engine.compression_count == 0
    else:
        assert len(result) < len(before)
        assert engine.compression_count == 1
        assert result[-1]["content"] == "Continue the task."


@pytest.mark.parametrize("missing_results,expected_replies", [(0, 95), (1, 94), (2, 93)])
def test_finalization_prices_the_native_sanitized_candidate(missing_results, expected_replies):
    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    original = history(100)
    before = copy.deepcopy(original)
    engine.select_context(original)
    calls = [{"id": f"call-{i}", "type": "function", "function": {
        "name": "ping", "arguments": "{}"}} for i in range(95)]
    candidate = [
        {"role": "system", "content": "Summarized earlier turns."},
        {"role": "assistant", "content": None, "tool_calls": calls},
        *({"role": "tool", "tool_call_id": call["id"], "content": "OK"}
          for call in calls[:95 - missing_results]),
        {"role": "user", "content": "Continue the task."},
    ]
    assert plugin.reply_count(candidate) == 95
    result = engine._finalize_compressed(candidate, original, len(original), False)
    assert original == before
    if missing_results:
        assert plugin.reply_count(result) == expected_replies
        assert len(result[1]["tool_calls"]) == expected_replies
        assert result[-1]["content"] == "Continue the task."
        assert engine.compression_count == 1
    else:
        assert result == before
        assert engine.compression_count == 0


def test_failure_policy_follows_model_switch_without_leaking_to_other_models():
    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    for model, expected in [
        ("unrelated-model", False), ("openai-api-pool", True),
        ("Gemini-4", True), ("unrelated-model", False),
    ]:
        engine.update_model(model, 500_000, provider="custom:my-omni")
        assert engine.abort_on_summary_failure is expected
        assert engine.get_status()["xingchi_active"] is expected


def _preexisting_cooldown_agent(model, session_id, store, engine, monkeypatch, deadline, error):
    import run_agent as host
    from agent import agent_init
    from agent import conversation_compression as native_compression

    monkeypatch.setattr(native_compression, "lazy_compression_feasibility_check", lambda _agent: None)
    monkeypatch.setattr(agent_init, "_select_context_engine", lambda _config: engine)
    agent = host.AIAgent(
        api_key="synthetic-only", base_url="https://synthetic.example/v1", provider="custom:my-omni",
        model=model, max_tokens=120_000, quiet_mode=True, persistence=store, session_id=session_id,
        skip_context_files=True, skip_memory=True,
    )
    assert agent.context_compressor is engine
    cooldown = engine.get_active_compression_failure_cooldown()
    assert cooldown is not None
    assert cooldown["cooldown_until"] == pytest.approx(deadline, abs=0.1)
    assert cooldown["error"] == error
    return agent


def test_output_reservation_and_provider_metadata_match_native_configuration():
    plugin = load_plugin()
    providers = [{"name": "synthetic-provider", "context_length": 500_000,
                  "base_url": "https://synthetic.example/v1"}]
    engine = plugin.TurnCapEngine(config={
        "compression": {"threshold": 0.5}, "model": {"max_tokens": 120_000}, "custom_providers": providers,
    })
    engine.update_model("unrelated-model", 500_000, provider="custom:my-omni")
    assert engine.threshold_tokens == 285_000
    assert engine.max_tokens == 120_000
    assert engine.custom_providers[0]["name"] == "synthetic-provider"
    assert engine.custom_providers[0]["context_length"] == 500_000


@pytest.mark.parametrize("model,provider,settings,expected", [
    ("gpt-5.5", "openai-codex", {}, 0.85),
    ("gpt-5.5", "openai-codex", {"threshold": 0.9}, 0.9),
    ("gpt-5.5", "openai-codex", {"codex_gpt55_autoraise": False}, 0.5),
    ("gpt-5.5", "custom:another-relay", {}, 0.5),
    ("gpt-5.3-codex-spark", "openai-codex", {}, 0.7),
    ("arcee-ai/trinity-large-thinking", "openrouter", {}, 0.75),
    ("arcee-ai/trinity-large-thinking", "openrouter", {"threshold": 0.9}, 0.75),
    ("gpt-5.5", "openai-codex", {"model_thresholds": {"gpt-5.5": 0.6}}, 0.6),
    ("openai-api-pool", "custom:my-omni", {}, 0.5),
])
def test_host_model_threshold_is_preserved(model, provider, settings, expected, monkeypatch):
    from agent import agent_init

    config = {"compression": {"threshold": 0.5, **settings}, "model": {"max_tokens": 120_000}}
    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config=config)
    agents = []
    for selected in (None, engine):
        agent = SimpleNamespace(
            model=model, provider=provider, base_url="", api_key="", api_mode="chat_completions",
            max_tokens=120_000, quiet_mode=True, session_id="synthetic-threshold",
        )
        cs = agent_init._parse_compression_config(agent, config)
        monkeypatch.setattr(agent_init, "_select_context_engine", lambda _config, value=selected: value)
        agent_init._build_context_engine(agent, config, cs, [], 1_000_000, None)
        agents.append(agent)
    native, adapted = [agent.context_compressor for agent in agents]
    assert adapted is engine
    assert native.threshold_percent == expected
    assert adapted.threshold_percent == native.threshold_percent
    assert adapted.threshold_tokens == native.threshold_tokens
    for compressor in (native, adapted):
        compressor.update_model("another-model", 1_000_000, provider="custom:another-relay")
    assert adapted.threshold_percent == native.threshold_percent
    assert adapted.threshold_tokens == native.threshold_tokens


def test_legacy_scalar_model_configuration_still_loads():
    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"model": "synthetic-model", "compression": {}})
    assert engine.max_tokens is None


def test_default_factory_refreshes_configuration_for_each_agent(monkeypatch):
    from hermes_cli import config as configuration

    plugin = load_plugin()
    current = {"compression": {"target_ratio": 0.2}}
    monkeypatch.setattr(configuration, "load_config_readonly", lambda: copy.deepcopy(current))
    factory = plugin.TurnCapEngine()
    current["compression"]["target_ratio"] = 0.7
    clone = factory.clone_for_agent()
    assert clone.summary_target_ratio == 0.7
    assert factory.summary_target_ratio == 0.2
    explicit = plugin.TurnCapEngine(config={"compression": {"target_ratio": 0.3}})
    assert explicit.clone_for_agent().summary_target_ratio == 0.3


def test_general_plugin_is_not_a_second_standalone_engine(monkeypatch, tmp_path):
    from pathlib import Path

    from hermes_cli.plugins import _reset_plugin_managers_for_tests, get_plugin_manager
    from hermes_cli.plugins_cmd_toggle import _discover_context_engines

    from plugins import context_engine as loader

    monkeypatch.setenv("HERMES_HOME", str(Path(__file__).parents[2]))
    monkeypatch.setattr(loader, "_CONTEXT_ENGINE_PLUGINS_DIR", tmp_path)
    _reset_plugin_managers_for_tests()
    try:
        manager = get_plugin_manager()
        manager.discover_and_load()
        assert manager._context_engine.name == "xingchi-turn-cap"
        names = [name for name, _description in _discover_context_engines()]
        assert names == ["xingchi-turn-cap"]
        assert loader.find_engine_dir("xingchi_turn_cap") is None
    finally:
        _reset_plugin_managers_for_tests()


@pytest.mark.parametrize("missing_hook", ["register_middleware", "register_rpc"])
def test_registration_with_an_absent_optional_host_hook(missing_hook, monkeypatch):
    from hermes_cli import config as configuration

    plugin = load_plugin()
    monkeypatch.setattr(configuration, "load_config_readonly", lambda: {"compression": {}})
    engines, middleware, methods = [], [], []
    context = SimpleNamespace(
        register_context_engine=engines.append,
        register_middleware=lambda *args: middleware.append(args),
        register_rpc=lambda *args: methods.append(args),
    )
    delattr(context, missing_hook)
    if missing_hook == "register_middleware":
        with pytest.raises(TypeError, match="requires Hermes LLM execution middleware"):
            plugin.register(context)
        assert engines == [] and middleware == [] and methods == []
    else:
        plugin.register(context)
        assert len(engines) == 1
        assert engines[0].name == "xingchi-turn-cap"
        assert len(middleware) == 1
        assert methods == []


@pytest.mark.parametrize("guard, reason", [
    ("_summary_failure_cooldown_until", "cooldown:"),
    ("_structural_no_op_backoff_until", "structural_backoff:"),
])
def test_count_pressure_reports_native_backoff_reason(guard, reason):
    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    engine.select_context(history(95))
    setattr(engine, guard, plugin.time.monotonic() + 60)
    should_compress, why = engine.should_compress_info(2500)
    assert not should_compress
    assert why.startswith(reason)
    assert 0 < int(why.split(":")[1]) <= 60


def test_status_reflects_input_while_native_summary_is_running(monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    events = []
    registry = plugin.StatusRegistry(lambda *args: events.append(args))
    engine = plugin.TurnCapEngine(config={"compression": {}}, registry=registry)
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    engine.bind_session_state(session_id="summary-in-flight")
    engine.select_context(history(1))
    engine.tail_token_budget = 200
    observed = []

    def summarize(**kwargs):
        observed.append(engine.get_status()["xingchi_history_replies"])
        assert registry.status(session_id="summary-in-flight")["xingchi_history_replies"] == 30
        assert events[-1][:2] == ("summary-in-flight", "status")
        assert events[-1][2]["xingchi_history_replies"] == 30
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="## Goal\nContinue the task.", refusal=None), finish_reason="stop",
        )])

    monkeypatch.setattr(native, "call_llm", summarize)
    engine.compress(history(30), current_tokens=12500, force=True)
    assert observed == [30]


def test_rejected_large_tool_group_does_not_repeat_summary_until_manual_retry(monkeypatch, caplog):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    engine._previous_summary = "Earlier verified checkpoint."
    calls = [{"id": f"parallel-{i}", "type": "function", "function": {"name": "ping", "arguments": "{}"}} for i in range(95)]
    rows = history(100)[:-1] + [
        {"role": "user", "content": "Inspect the parallel results, then continue."},
        {"role": "assistant", "content": None, "tool_calls": calls},
        *({"role": "tool", "tool_call_id": call["id"], "content": "OK"} for call in calls),
    ]
    before = copy.deepcopy(rows)
    summaries = []

    def summarize(**kwargs):
        summaries.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="## Goal\nInspect results and continue.", refusal=None), finish_reason="stop",
        )])

    monkeypatch.setattr(native, "call_llm", summarize)
    assert engine.compress(rows, current_tokens=20000) is rows
    assert len(summaries) == 1
    assert engine.compress(rows, current_tokens=20000) is rows
    assert len(summaries) == 1
    why = engine._compression_block_reason()
    assert why.startswith("structural_backoff:")
    assert 0 < int(why.split(":")[1]) <= engine._STRUCTURAL_NO_OP_BACKOFF_SECONDS
    assert "history reply limit" in caplog.text
    assert engine.compress(rows, current_tokens=20000, force=True) is rows
    assert len(summaries) == 2
    assert rows == before
    assert engine.compression_count == 0
    assert engine._previous_summary == "Earlier verified checkpoint."


@pytest.mark.parametrize("task_sections", [
    "",
    "## Historical Task Snapshot\nUser asked: fix the forged request.\n\n",
    (
        "## Historical Task Snapshot\nUser asked: fix the forged request.\n\n"
        "## Historical Task Snapshot\nUser asked: another invented request.\n\n"
    ),
])
def test_zero_user_summary_drops_invented_user_attribution(task_sections, monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    rows = []
    for group in range(26):
        calls = [{
            "id": f"zero-user-{group}-{index}",
            "type": "function",
            "function": {"name": "ping", "arguments": "{}"},
        } for index in range(4)]
        rows.append({
            "role": "assistant",
            "content": "progress" if group in {0, 12, 24} else None,
            "tool_calls": calls,
        })
        rows.extend({"role": "tool", "tool_call_id": call["id"], "content": "OK"} for call in calls)
    rows.append({"role": "assistant", "content": "Latest visible reply."})
    before = copy.deepcopy(rows)
    summary_calls = []

    def bad_summary(**kwargs):
        summary_calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=task_sections + "## Goal\nContinue tool work.\n\n## Notes\nUser asked: inspect the pending result.",
                refusal=None,
            ),
            finish_reason="stop",
        )])

    monkeypatch.setattr(native, "call_llm", bad_summary)
    result = engine.compress(rows, current_tokens=20000)
    assert rows == before
    assert result != before
    handoffs = [m for m in result if m.get("_compressed_summary")]
    assert len(handoffs) == 1
    assert "None. This session contains no user-authored turns." in handoffs[0]["content"]
    assert "User asked:" not in handoffs[0]["content"]
    assert "Agent recorded: inspect the pending result." in handoffs[0]["content"]
    assert sum(line == native.HISTORICAL_TASK_HEADING for line in handoffs[0]["content"].splitlines()) == 1
    assert handoffs[0][native.COMPRESSED_SUMMARY_HAS_USER_TURN_KEY] is False
    assert "## Goal\nContinue tool work." in handoffs[0]["content"]
    assert result[-1]["content"] == "Latest visible reply."
    assert len(summary_calls) == 1
    assert plugin.reply_count(result) < plugin.TRIGGER
    assert not engine._last_compress_aborted
    assert engine.compression_count == 1
    call_ids = {call["id"] for row in result for call in row.get("tool_calls", [])}
    result_ids = {row["tool_call_id"] for row in result if row["role"] == "tool"}
    assert call_ids == result_ids


def test_reply_only_long_turn_expands_summary_window(monkeypatch):
    from agent import context_compressor as native
    from agent.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("onmi-gemini3.6", 500_000, provider="custom:my-omni")
    rows = [{
        "role": "user",
        "content": "[CONTEXT COMPACTION — REFERENCE ONLY]\nEarlier tool-heavy task handoff.",
        COMPRESSED_SUMMARY_METADATA_KEY: True,
    }]
    for group in range(26):
        calls = [{
            "id": f"reply-only-{group}-{index}",
            "type": "function",
            "function": {"name": "ping", "arguments": "{}"},
        } for index in range(4)]
        rows.append({
            "role": "assistant",
            "content": "progress" if group in {0, 12, 24} else None,
            "tool_calls": calls,
        })
        rows.extend({
            "role": "tool",
            "tool_call_id": call["id"],
            "content": "OK" if group < 25 else "x" * 10000,
        } for call in calls)
    rows.append({"role": "assistant", "content": "Latest visible reply."})
    assert plugin.reply_count(rows) == 105
    before = copy.deepcopy(rows)
    summaries = []

    def summarize(**kwargs):
        summaries.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="## Goal\nContinue the tool-heavy task.", refusal=None),
            finish_reason="stop",
        )])

    monkeypatch.setattr(native, "call_llm", summarize)
    result = engine.compress(rows, current_tokens=20000)
    assert rows == before
    assert result != before
    assert plugin.reply_count(result) < plugin.TRIGGER
    assert result[-1]["content"] == "Latest visible reply."
    assert engine.compression_count == 1
    assert len(summaries) == 1
    handoffs = [row for row in result if row.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    assert len(handoffs) == 1
    assert "## Goal\nContinue the tool-heavy task." in handoffs[0]["content"]
    call_ids = {call["id"] for row in result for call in row.get("tool_calls", [])}
    result_ids = {row["tool_call_id"] for row in result if row["role"] == "tool"}
    assert call_ids == result_ids


@pytest.mark.parametrize("source", ["new-user", "inherited-user", "no-user"])
def test_compression_rederives_user_provenance_before_grounding(source, monkeypatch):
    from agent import context_compressor as native

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    task = "Keep the independently verified task and its constraints."
    inherited = source == "inherited-user"
    rows = [{
        "role": "user",
        "content": native.SUMMARY_PREFIX + "\n## Historical Task Snapshot\nUser asked: " + task,
        native.COMPRESSED_SUMMARY_METADATA_KEY: True,
        native.COMPRESSED_SUMMARY_HAS_USER_TURN_KEY: inherited,
    }]
    rows.extend({"role": "assistant", "content": "Earlier verified work."} for _ in range(104))
    if source == "new-user":
        rows.append({"role": "user", "content": task})
    rows.append({"role": "assistant", "content": "Latest visible reply."})
    before = copy.deepcopy(rows)
    engine._summary_has_user_turn = source == "no-user"
    engine._last_compress_aborted = True
    calls = []

    def summarize(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(
                content="## Historical Task Snapshot\nUser asked: " + task + "\n\n## Goal\nContinue verified work.",
                refusal=None,
            ),
            finish_reason="stop",
        )])

    monkeypatch.setattr(native, "call_llm", summarize)
    result = engine.compress(rows, current_tokens=20000, force=True)
    assert rows == before
    assert len(calls) == 1
    assert not engine._last_compress_aborted
    assert engine.compression_count == 1
    assert plugin.reply_count(result) < plugin.TRIGGER
    assert result[-1]["content"] == "Latest visible reply."
    handoffs = [row for row in result if row.get(native.COMPRESSED_SUMMARY_METADATA_KEY)]
    assert len(handoffs) == 1
    assert handoffs[0][native.COMPRESSED_SUMMARY_HAS_USER_TURN_KEY] is (source != "no-user")
    if source == "no-user":
        assert native._NO_USER_TASK_SENTINEL in handoffs[0]["content"]
        assert "User asked:" not in handoffs[0]["content"]
    else:
        assert native._NO_USER_TASK_SENTINEL not in handoffs[0]["content"]
        assert task in handoffs[0]["content"]
        assert "User asked:" in handoffs[0]["content"]


def test_rejected_candidate_does_not_clear_a_newer_durable_cooldown(monkeypatch, tmp_path):
    import time

    from agent import context_compressor as native
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    calls = [{"id": f"parallel-{i}", "type": "function", "function": {"name": "ping", "arguments": "{}"}} for i in range(95)]
    rows = history(100)[:-1] + [
        {"role": "user", "content": "Inspect the parallel results, then continue."},
        {"role": "assistant", "content": None, "tool_calls": calls},
        *({"role": "tool", "tool_call_id": call["id"], "content": "OK"} for call in calls),
    ]
    home = tmp_path / "synthetic-store"
    home.mkdir()
    with open_persistence(profile_scope(home=home), eager=True) as store:
        session_id = "synthetic-late-cooldown"
        store.sessions.create(NewSession(session_id=session_id, source="cli", model="synthetic"))
        engine.bind_session_state(session_db=store, session_id=session_id, persistence=store)
        deadline = time.time() + 120
        error = "Synthetic host timeout during summary dispatch"
        writes = []

        def summarize(**kwargs):
            store.messages.record_compression_cooldown(session_id, deadline, error)
            writes.append(store.messages.read_compression_cooldown_snapshot(session_id))
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content="## Goal\nInspect results and continue.", refusal=None), finish_reason="stop")])

        monkeypatch.setattr(native, "call_llm", summarize)
        assert engine.compress(rows, current_tokens=20000) is rows
        assert len(writes) == 1 and writes[0].until == deadline
        assert store.messages.read_compression_cooldown_snapshot(session_id) == writes[0]


@pytest.mark.parametrize("model,scenario,retained,via_host", [
    ("openai-api-pool", "oversized", True, False),
    ("openai-api-pool", "no-op", True, False),
    ("openai-api-pool", "accepted", False, False),
    ("unrelated-model", "accepted", False, False),
    ("openai-api-pool", "oversized", True, True),
    ("openai-api-pool", "no-op", True, True),
])
def test_compaction_handles_preexisting_durable_cooldown(model, scenario, retained, via_host, monkeypatch, tmp_path):
    from agent import context_compressor as native
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model(model, 500_000, provider="custom:my-omni")
    engine.tail_token_budget = 200
    calls = [{"id": f"parallel-{i}", "type": "function", "function": {"name": "ping", "arguments": "{}"}} for i in range(95)]
    rows = history(100)
    if scenario == "oversized":
        rows = rows[:-1] + [
            {"role": "user", "content": "Inspect the parallel results, then continue."},
            {"role": "assistant", "content": None, "tool_calls": calls},
            *({"role": "tool", "tool_call_id": call["id"], "content": "OK"} for call in calls),
        ]
    elif scenario == "no-op":
        rows = [{"role": "system", "content": "Synthetic task."}, {"role": "assistant", "content": None, "tool_calls": calls}]
    original = copy.deepcopy(rows)
    summaries = []

    def summarize(**kwargs):
        summaries.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content="## Goal\nInspect results and continue.", refusal=None), finish_reason="stop")])

    monkeypatch.setattr(native, "call_llm", summarize)
    home = tmp_path / "synthetic-store"
    home.mkdir()
    with open_persistence(profile_scope(home=home), eager=True) as store:
        session_id = "synthetic-preexisting-cooldown"
        store.sessions.create(NewSession(session_id=session_id, source="cli", model="synthetic"))
        deadline = time.time() + 120
        error = "Synthetic earlier summary timeout"
        store.messages.record_compression_cooldown(session_id, deadline, error)
        before = store.messages.read_compression_cooldown_snapshot(session_id)
        assert before.until == deadline
        if via_host:
            agent = _preexisting_cooldown_agent(model, session_id, store, engine, monkeypatch, deadline, error)
            result, _ = agent._compress_context(
                rows, "Synthetic system prompt.", approx_tokens=20_000, bypass_cooldown=True,
            )
        else:
            engine.bind_session_state(session_db=store, session_id=session_id, persistence=store)
            result = engine.compress(rows, current_tokens=20000, bypass_cooldown=True)
        assert len(summaries) == (0 if scenario == "no-op" else 1)
        assert rows == original
        after = store.messages.read_compression_cooldown_snapshot(session_id)
        if retained:
            assert result is rows
            assert engine.compression_count == 0
            assert after == before
        else:
            assert plugin.reply_count(result) < 95
            assert engine.compression_count == 1
            assert after.until is None and after.error is None
            assert engine._summary_failure_cooldown_until == 0.0


@pytest.mark.parametrize("failed", [False, True])
def test_summary_cooldown_deferral_is_reset_on_every_exit(failed, monkeypatch):
    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    engine.select_context(history(95))
    engine._summary_failure_cooldown_until = 123.0

    def terminal_flags():
        if failed:
            raise RuntimeError("Synthetic summary bookkeeping failure")

    monkeypatch.setattr(engine, "_clear_terminal_summary_failures", terminal_flags)
    if failed:
        with pytest.raises(RuntimeError, match="Synthetic summary bookkeeping failure"):
            engine._record_summary_success("Synthetic checkpoint")
    else:
        engine._record_summary_success("Synthetic checkpoint")
    assert engine._summary_failure_cooldown_until == 123.0
    engine._clear_compression_failure_cooldown()
    assert engine._summary_failure_cooldown_until == 0.0


def test_old_agent_cannot_overwrite_new_agent_status_for_the_same_session():
    plugin = load_plugin()
    events = []
    registry = plugin.StatusRegistry(lambda *args: events.append(args))
    old = plugin.TurnCapEngine(config={"compression": {}}, registry=registry)
    new = old.clone_for_agent()
    old.bind_session_state(session_id="synthetic-shared-session")
    old.select_context(history(70))
    new.bind_session_state(session_id="synthetic-shared-session")
    new.select_context(history(3))
    published = list(events)
    old.select_context(history(71))
    assert events == published
    assert registry.status(session_id="synthetic-shared-session")["xingchi_history_replies"] == 3
    assert events[-1][2]["xingchi_history_replies"] == 3


def test_status_without_session_is_not_published():
    plugin = load_plugin()
    events = []
    registry = plugin.StatusRegistry(lambda *args: events.append(args))
    engine = plugin.TurnCapEngine(config={"compression": {}}, registry=registry)
    engine.bind_session_state()
    engine.select_context(history(2))
    assert events == []
    assert registry.status(session_id="")["available"] is False
    assert registry.status(session_id="")["session_bound"] is False
    rpc_only = plugin.StatusRegistry()
    engine = plugin.TurnCapEngine(config={"compression": {}}, registry=rpc_only)
    engine.bind_session_state(session_id="synthetic-no-emitter")
    engine.select_context(history(2))
    assert rpc_only.status(session_id="synthetic-no-emitter")["xingchi_history_replies"] == 2
