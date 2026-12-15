"""Wiring tests for the replay-budget seam.

An independent review found that deleting two of the four host arguments the
engine hands to ``advance_cut`` left the whole suite green, even though both
change behaviour: without ``head_end`` an old ask in the protected head looks
alive, and without the host's own human predicate a steering note counts as a
user instruction. These tests fail when that wiring is dropped.
"""

import collections
import importlib
import os
import pathlib
import sys
from types import SimpleNamespace

import pytest

from .test_turn_cap import history, load_plugin


def _compactor_module(plugin):
    return importlib.import_module(plugin.__name__ + "._compactor")


def _spy_cut(monkeypatch, compactor, seen):
    def spy(rows, index, *, policy, head_end, is_human, is_summary):
        seen.update(policy=policy, head_end=head_end, is_human=is_human, is_summary=is_summary)
        return SimpleNamespace(index=index, moved=False, replies_after=0, blocked=False)

    monkeypatch.setattr(compactor, "advance_cut", spy)


def _engine(plugin, monkeypatch, rows):
    monkeypatch.setattr(
        "agent.context_compressor.ContextCompressor._generate_summary",
        lambda *a, **k: "## Goal\nContinue the task.",
    )
    engine = plugin.TurnCapEngine(config={"compression": {}})
    engine.update_model("openai-api-pool", 500_000, provider="custom:my-omni")
    engine.on_turn_complete(rows)
    return engine


def test_engine_passes_head_end_and_host_predicates_to_the_policy(monkeypatch):
    plugin = load_plugin()
    compactor = _compactor_module(plugin)
    seen = {}
    _spy_cut(monkeypatch, compactor, seen)

    rows = history(100)
    engine = _engine(plugin, monkeypatch, rows)
    engine._find_tail_cut_by_tokens(rows, 3)

    assert seen["head_end"] == 3, "the protected head must bound the human scan"
    assert seen["policy"] is engine._policy
    # Pin what the predicates must answer, not which object they are: a wrapper with
    # the same behaviour is fine, and an identity check would reject it for no reason.
    assert seen["is_human"]({"role": "user", "content": "do it"}) is True
    assert seen["is_human"]({"role": "user", "content": ""}) is False
    summary = {"role": "assistant", "content": "## Goal\nContinue.", "_compressed_summary": True}
    assert seen["is_summary"](summary) is True
    assert seen["is_summary"]({"role": "assistant", "content": "a real reply"}) is False


def test_human_predicate_follows_the_host_row_rules(monkeypatch):
    """The host's vocabulary decides; a guess would misprice empty echoes and rows."""

    plugin = load_plugin()
    engine = _engine(plugin, monkeypatch, history(100))
    predicate = engine._is_human_row

    assert predicate({"role": "user", "content": "do it"}) is True
    assert predicate({"role": "user", "content": ""}) is False, "an empty echo is not an instruction"
    assert predicate({"role": "assistant", "content": "ok"}) is False


def test_summary_predicate_recognises_a_compacted_summary(monkeypatch):
    plugin = load_plugin()
    engine = _engine(plugin, monkeypatch, history(100))

    summary = {"role": "assistant", "content": "## Goal\nContinue.", "_compressed_summary": True}
    assert engine._is_context_summary_message(summary) is True
    assert engine._is_context_summary_message({"role": "assistant", "content": "a real reply"}) is False


def test_policy_library_parity():
    """The degraded counter must price rows exactly like the library."""

    plugin = load_plugin()
    rows = [
        {"role": "assistant", "content": "one"},
        {"role": "assistant", "content": "two", "tool_calls": [{"id": "a"}, {"id": "b"}]},
        {"role": "assistant", "content": "empty", "tool_calls": []},
        {"role": "assistant", "content": "bad", "tool_calls": "nope"},
        {"type": "function_call", "name": "t"},
        {"role": "tool", "tool_call_id": "a", "content": "done"},
        {"role": "user", "content": "ask"},
        collections.UserDict({"role": "assistant", "content": "mapped"}),
        None,
        "junk",
    ]

    assert plugin._fallback_reply_count(rows) == plugin.reply_count(rows) == 7


def test_policy_carries_the_host_heading_and_sentinel():
    """The host parses its own heading back out of a summary, so it owns the text."""

    from agent.context_compressor import _NO_USER_TASK_SENTINEL, HISTORICAL_TASK_HEADING
    from session_rules.turns import _LEGACY_ACTIVE_TASK_HEADING

    plugin = load_plugin()
    assert plugin.BUDGET is not None
    assert plugin.BUDGET.trigger == plugin.TRIGGER
    assert plugin.BUDGET.headings == (HISTORICAL_TASK_HEADING, _LEGACY_ACTIVE_TASK_HEADING)
    assert plugin.BUDGET.no_user_task_sentinel == _NO_USER_TASK_SENTINEL


def test_degraded_mode_keeps_the_stop_and_drops_compaction():
    """Run the degraded branch for real: block the package, then guard a 95-row history.

    A healthy-process assertion cannot prove this, because the branch that matters
    only exists when the import fails.
    """

    import subprocess
    import textwrap

    plugin_path = pathlib.Path(__file__).with_name("__init__.py")
    script = textwrap.dedent(
        f"""
        import importlib.abc, importlib.util, sys
        from types import SimpleNamespace

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == "replay_budget" or name.startswith("replay_budget."):
                    raise ModuleNotFoundError("blocked")
                return None

        sys.meta_path.insert(0, Blocker())
        spec = importlib.util.spec_from_file_location("probe_deg", {str(plugin_path)!r})
        plugin = importlib.util.module_from_spec(spec)
        sys.modules["probe_deg"] = plugin
        spec.loader.exec_module(plugin)

        assert plugin.POLICY_LIBRARY_AVAILABLE is False, "package should look missing"
        assert plugin.POLICY_READY is False, "compaction must stay off"
        assert plugin.POLICY_UNAVAILABLE_REASON == "PolicyLibraryUnavailable"
        assert plugin.BUDGET.trigger == plugin.TRIGGER, "the stop still needs a budget"

        rows = [{{"role": "assistant", "content": f"r{{i}}"}} for i in range(95)]
        calls = []
        response = plugin.guard_execution(
            {{"messages": rows}}, lambda request: calls.append(request) or "sent",
            model="openai-api-pool", provider="custom:my-omni",
        )
        assert calls == [], "no upstream request may leave"
        assert response.id == "local-history-limit"
        assert "95 replies" in response.choices[0].message.content

        engines = []
        ctx = SimpleNamespace(
            register_context_engine=engines.append,
            register_middleware=lambda kind, fn: None,
            register_rpc=lambda *a: None,
        )
        plugin.register(ctx)
        assert engines == [], "compaction must not register without the policy"
        print("DEGRADED OK")
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={
            "HERMES_HOME": str(pathlib.Path(__file__).parents[2]),
            "HERMES_DISABLE_LAZY_INSTALLS": "1",
            "PYTHONPATH": str(pathlib.Path(__file__).parents[2] / "hermes-agent"),
            "PATH": os.environ.get("PATH", ""),
        },
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert "DEGRADED OK" in completed.stdout


def test_budget_takes_the_host_text_rather_than_a_copy_of_it():
    """Rename the host constants first, then load the plugin.

    Comparing against the host's current values proves nothing when the plugin has
    the same text hardcoded; only a renamed host tells the two apart.
    """

    import subprocess
    import textwrap

    plugin_path = pathlib.Path(__file__).with_name("__init__.py")
    script = textwrap.dedent(
        f"""
        import importlib.util, sys
        import agent.context_compressor as host
        from session_rules import turns

        host.HISTORICAL_TASK_HEADING = "## Renamed Snapshot"
        turns._LEGACY_ACTIVE_TASK_HEADING = "## Renamed Active"
        host._NO_USER_TASK_SENTINEL = "sentinel-renamed"

        spec = importlib.util.spec_from_file_location("probe_bind", {str(plugin_path)!r})
        plugin = importlib.util.module_from_spec(spec)
        sys.modules["probe_bind"] = plugin
        spec.loader.exec_module(plugin)

        assert plugin.POLICY_READY is True, plugin.POLICY_UNAVAILABLE_REASON
        assert plugin.BUDGET.headings == ("## Renamed Snapshot", "## Renamed Active"), plugin.BUDGET.headings
        assert plugin.BUDGET.no_user_task_sentinel == "sentinel-renamed"
        print("BOUND TO HOST")
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={
            "HERMES_HOME": str(pathlib.Path(__file__).parents[2]),
            "HERMES_DISABLE_LAZY_INSTALLS": "1",
            "PYTHONPATH": str(pathlib.Path(__file__).parents[2] / "hermes-agent"),
            "PATH": os.environ.get("PATH", ""),
        },
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert "BOUND TO HOST" in completed.stdout


def test_install_probe_asks_the_interpreter(monkeypatch):
    """The dependency probe must report importability, not a directory listing."""

    import importlib.util as util

    install_path = pathlib.Path(__file__).with_name("install.py")
    spec = importlib.util.spec_from_file_location("probe_install", install_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    monkeypatch.setattr(util, "find_spec", lambda name: object())
    assert module.policy_library_present("/nonexistent") is True

    monkeypatch.setattr(util, "find_spec", lambda name: None)
    assert module.policy_library_present("/nonexistent") is False

    def boom(name):
        raise ImportError("broken install")

    monkeypatch.setattr(util, "find_spec", boom)
    assert module.policy_library_present("/nonexistent") is False


def _run_child(lines, timeout=120):
    """Run a child script built from a list of lines in a fresh interpreter.

    The cases below must not inherit this process's imports (the plugin decides
    what to import at module load), and building source line by line keeps the
    embedded fixture text out of the test file's own quoting.
    """

    import subprocess

    here = pathlib.Path(__file__).parent
    source = "\n".join(
        str(line)
        .replace("@PLUGIN@", str(here / "__init__.py"))
        .replace("@DRIFT_LIB@", str(here / "_fixtures" / "drift_lib"))
        for line in lines
    )
    completed = subprocess.run(
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        env={
            "HERMES_HOME": str(here.parents[1]),
            "HERMES_DISABLE_LAZY_INSTALLS": "1",
            "PYTHONPATH": str(here.parents[1] / "hermes-agent"),
            "PATH": os.environ.get("PATH", ""),
            "HOME": os.environ.get("HOME", ""),
        },
        timeout=timeout,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    return completed.stdout


def _load_plugin_lines(tag):
    return [
        "import importlib.util, sys",
        "spec = importlib.util.spec_from_file_location(%r, '@PLUGIN@')" % tag,
        "plugin = importlib.util.module_from_spec(spec)",
        "sys.modules[%r] = plugin" % tag,
        "spec.loader.exec_module(plugin)",
    ]


_STOP_CHECK = [
    "rows = [dict(role='assistant', content='r%d' % i) for i in range(95)]",
    "calls = []",
    "response = plugin.guard_execution(",
    "    dict(messages=rows), lambda request: calls.append(request) or 'sent',",
    "    model='openai-api-pool', provider='custom:my-omni',",
    ")",
    "assert calls == [], 'no upstream request may leave'",
    "assert response.id == 'local-history-limit'",
]


def test_library_signature_drift_names_the_contract_not_the_missing_package():
    """A moved Policy signature is a different repair from a missing package.

    Both degrade the same way, so only the reported name tells an operator which
    one to fix; an assertion on behaviour alone cannot see the difference.
    """

    out = _run_child(
        ["import sys", "sys.path.insert(0, '@DRIFT_LIB@')"]
        + _load_plugin_lines("probe_drift_lib")
        + [
            "assert plugin.POLICY_LIBRARY_AVAILABLE is True, 'the package itself is fine here'",
            "assert plugin.POLICY_READY is False",
            "reason = plugin.POLICY_UNAVAILABLE_REASON",
            "assert reason.startswith('PolicyContractDrift: '), reason",
            "assert 'PolicyLibraryUnavailable' not in reason",
        ]
        + _STOP_CHECK
        + ["print('DRIFT NAMED')"]
    )
    assert "DRIFT NAMED" in out


def test_host_text_drift_is_not_reported_as_a_missing_package():
    """Same rule from the other side: a moved host constant must not blame the library."""

    out = _run_child(
        [
            "import agent.context_compressor as host",
            "del host.HISTORICAL_TASK_HEADING",
        ]
        + _load_plugin_lines("probe_drift_host")
        + [
            "assert plugin.POLICY_LIBRARY_AVAILABLE is True, 'the package is importable here'",
            "assert plugin.POLICY_READY is False",
            "assert plugin.POLICY_UNAVAILABLE_REASON.startswith('PolicyContractDrift: '), "
            "plugin.POLICY_UNAVAILABLE_REASON",
        ]
        + _STOP_CHECK
        + ["print('HOST DRIFT NAMED')"]
    )
    assert "HOST DRIFT NAMED" in out


def test_engine_rejects_a_policy_object_it_cannot_read(monkeypatch):
    """A wrong object must fail at construction, not later inside a summary call."""

    plugin = load_plugin()
    engine_cls = plugin.TurnCapEngine
    with pytest.raises(TypeError):
        engine_cls(config={"compression": {}}, policy=object())


def test_incompatible_library_is_not_reported_as_uninstalled():
    """A package that is installed but lost the names we import needs an upgrade, not a pip install.

    The two failures raise different exception types; collapsing them sends the
    operator to the wrong repair.
    """

    out = _run_child(
        [
            "import pathlib, sys, tempfile",
            "stub = pathlib.Path(tempfile.mkdtemp()) / 'replay_budget'",
            "stub.mkdir()",
            "(stub / '__init__.py').write_text('TRIGGER = 95' + chr(10), encoding='utf-8')",
            "sys.path.insert(0, str(stub.parent))",
        ]
        + _load_plugin_lines("probe_lib_api_gone")
        + [
            "assert plugin.POLICY_LIBRARY_AVAILABLE is False",
            "assert plugin.POLICY_READY is False",
            "assert plugin.POLICY_UNAVAILABLE_REASON.startswith('PolicyContractDrift: '), "
            "plugin.POLICY_UNAVAILABLE_REASON",
        ]
        + _STOP_CHECK
        + ["print('INCOMPATIBLE NAMED')"]
    )
    assert "INCOMPATIBLE NAMED" in out
