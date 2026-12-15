"""The second Xingchi combination uses the existing history-limit policy."""
import copy

import pytest

from .test_turn_cap import history, load_plugin


@pytest.mark.parametrize("model", ["openai-api-pool", "Gemini-4"])
@pytest.mark.parametrize("replies", [94, 95])
def test_named_xingchi_routes_share_preflight_and_dispatch(model, replies):
    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model(model, 500_000, provider="custom:my-omni")
    rows = history(replies)
    before = copy.deepcopy(rows)
    sent = []
    result = plugin.guard_execution(
        {"input": rows}, lambda request: sent.append(request) or "sent",
        model=model, provider="custom:my-omni", api_mode="codex_responses",
    )
    assert len(sent) == (1 if replies == 94 else 0)
    assert engine.should_compress_preflight(rows) is (replies == 95)
    assert engine.abort_on_summary_failure is True
    if replies == 95:
        from agent.transports.codex import ResponsesApiTransport

        normalized = ResponsesApiTransport().normalize_response(result)
        assert isinstance(normalized.content, str)
        assert "No upstream request was sent" in normalized.content
        assert not normalized.tool_calls
    else:
        assert result == "sent"
    assert rows == before


@pytest.mark.parametrize("provider", ["openrouter", "custom:another-relay"])
def test_gemini_name_does_not_protect_another_provider(provider):
    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("Gemini-4", 500_000, provider=provider)
    request = {"messages": history(100)}
    before = copy.deepcopy(request)
    assert not engine.should_compress_preflight(request["messages"])
    assert not engine.abort_on_summary_failure
    sent = []
    assert plugin.guard_execution(
        request, lambda value: sent.append(copy.deepcopy(value)) or "sent",
        model="Gemini-4", provider=provider,
    ) == "sent"
    assert sent == [before]
    assert request == before


@pytest.mark.parametrize("model", ["openai-api-pool", "Gemini-4"])
def test_delegated_child_keeps_native_compaction(model):
    """A sub-agent is not a main session: the reply limit and its dispatch stop do not apply."""
    from agent.delegation_context import delegated_child_context

    plugin = load_plugin()
    with delegated_child_context("child-summary"):
        engine = plugin.TurnCapEngine(config={"compression": {}})
        engine.update_model(model, 500_000, provider="custom:my-omni")
        rows = history(100)
        assert not engine.should_compress_preflight(rows)
        assert engine.abort_on_summary_failure is False
        sent = []
        assert plugin.guard_execution(
            {"messages": rows}, lambda value: sent.append(value) or "sent",
            model=model, provider="custom:my-omni",
        ) == "sent"
        assert len(sent) == 1


@pytest.mark.parametrize("model", ["openai-api-pool", "Gemini-4"])
def test_delegated_child_keeps_native_stall_retry_boundary(model, monkeypatch):
    """The extra same-route stall retry is main-session policy too."""
    from agent import context_compressor as native
    from agent.delegation_context import delegated_child_context

    plugin = load_plugin()
    with delegated_child_context("child-stall"):
        engine = plugin.TurnCapEngine(config={"compression": {}})
        engine.update_model(model, 500_000, provider="custom:my-omni")
        engine.summary_model = "agnes-compress"
        calls = []

        def always_stalled(**kwargs):
            calls.append(kwargs)
            raise TimeoutError(
                "Auxiliary chat stream stalled: no new output for 300.0s "
                "(300.0s elapsed, timed out)"
            )

        monkeypatch.setattr(native, "call_llm", always_stalled)
        monkeypatch.setattr("time.sleep", lambda seconds: None)
        engine.compress(history(100), current_tokens=2500)

    # Native summary fallback reaches the main model once; no plugin extra attempt.
    assert len(calls) == 2
    assert engine._summary_model_fallen_back is True


@pytest.mark.parametrize("model", ["openai-api-pool", "Gemini-4"])
def test_child_scope_is_read_at_call_time(model):
    """Scope is decided per call, not frozen when the engine binds its route."""
    from agent.delegation_context import delegated_child_context

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model(model, 500_000, provider="custom:my-omni")
    rows = history(100)
    assert engine.should_compress_preflight(rows)
    with delegated_child_context("child-summary"):
        assert not engine.should_compress_preflight(rows)
    assert engine.should_compress_preflight(rows)


@pytest.mark.parametrize("replies", [95, 100])
def test_gemini_summary_failure_preserves_history_and_stops_dispatch(monkeypatch, replies):
    from agent.context_compressor import ContextCompressor

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("Gemini-4", 500_000, provider="custom:my-omni")
    rows = history(replies)
    before = copy.deepcopy(rows)
    summaries = []

    def fail_summary(self, messages, *args, **kwargs):
        summaries.append(messages)

    monkeypatch.setattr(ContextCompressor, "_generate_summary", fail_summary)
    result = engine.compress(rows, current_tokens=2500)
    assert len(summaries) == 1
    assert result == before
    assert rows == before
    sent = []
    response = plugin.guard_execution(
        {"messages": result}, lambda value: sent.append(value) or "sent",
        model="Gemini-4", provider="custom:my-omni",
    )
    assert sent == []
    assert "No upstream request was sent" in response.choices[0].message.content


@pytest.mark.parametrize("replies", [95, 100])
def test_gemini_native_summary_reduces_replayed_history(monkeypatch, replies):
    from agent.context_compressor import ContextCompressor

    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("Gemini-4", 500_000, provider="custom:my-omni")
    rows = history(replies)
    before = copy.deepcopy(rows)
    summaries = []

    def summarize(self, messages, *args, **kwargs):
        summaries.append(messages)
        return "## Goal\nContinue the task.\n## Progress\nEarlier replies completed."

    assert engine.should_compress_preflight(rows)
    monkeypatch.setattr(ContextCompressor, "_generate_summary", summarize)
    compacted = engine.compress(rows, current_tokens=2500)
    assert len(summaries) == 1
    assert 0 < plugin.reply_count(compacted) < 95
    assert compacted[-1]["content"] == "Continue the task."
    assert rows == before
    request = {"messages": compacted}
    expected = copy.deepcopy(request)
    sent = []
    assert plugin.guard_execution(
        request, lambda value: sent.append(copy.deepcopy(value)) or "sent",
        model="Gemini-4", provider="custom:my-omni",
    ) == "sent"
    assert sent == [expected]
    assert request == expected


@pytest.mark.parametrize("model", ["Gemini-4-extra", "gemini-4", "Gemini"])
def test_similar_gemini_names_keep_native_behavior(model):
    plugin = load_plugin()
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model(model, 500_000, provider="custom:my-omni")
    assert not engine.should_compress_preflight(history(100))
    request = {"messages": history(100)}
    before = copy.deepcopy(request)
    assert not engine.abort_on_summary_failure
    sent = []
    assert plugin.guard_execution(
        request, lambda value: sent.append(copy.deepcopy(value)) or "sent",
        model=model, provider="custom:my-omni",
    ) == "sent"
    assert sent == [before]
    assert request == before