"""Exercise installation against synthetic files without changing a real profile."""
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml_fixture as yaml


def installer():
    path = Path(__file__).with_name("install.py")
    spec = importlib.util.spec_from_file_location("xingchi_installer_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def home(tmp_path):
    root = tmp_path / "profile"
    root.mkdir()
    (root / "config.yaml").write_text(
        "model: {default: unchanged}\nplugins: {enabled: [existing]}\n"
        "context: {engine: compressor}\nother: {keep: yes}\n"
    )
    return root


def cli_for(home, calls):
    def cli(*args):
        calls.append(args)
        path = home / "config.yaml"
        config = yaml.safe_load(path.read_text())
        if args[:2] == ("plugins", "enable"):
            config["plugins"]["enabled"] = sorted(set(config["plugins"]["enabled"]) | {args[2]})
            config["plugins"]["disabled"] = [name for name in config["plugins"].get("disabled", [])
                                                   if name not in {"xingchi_turn_cap", "xingchi-turn-cap"}]
        if args[:3] == ("config", "set", "context.engine"):
            config["context"]["engine"] = args[3]
        path.write_text(yaml.safe_dump(config))
    return cli


def test_install_preserves_other_settings_and_keeps_backup(home):
    module = installer()
    before = (home / "config.yaml").read_bytes()
    calls = []
    receipt = module.install(home, cli_for(home, calls))
    after = yaml.safe_load((home / "config.yaml").read_text())
    assert after["model"] == {"default": "unchanged"}
    assert after["other"] == {"keep": True}
    assert after["context"]["engine"] == "xingchi-turn-cap"
    assert after["plugins"]["enabled"] == ["existing", "xingchi-turn-cap"]
    target = home / "plugins/xingchi_turn_cap"
    assert sorted(p.name for p in target.iterdir()) == ["__init__.py", "_compactor.py", "plugin.yaml"]
    for name in module.FILES:
        assert (target / name).read_bytes() == Path(__file__).with_name(name).read_bytes()
    assert (Path(receipt["backup"]) / "config.yaml").read_bytes() == before
    assert ("plugins", "enable", "xingchi-turn-cap", "--no-allow-tool-override") in calls
    after_bytes = (home / "config.yaml").read_bytes()
    second = []
    receipt2 = module.install(home, cli_for(home, second))
    assert receipt2 == {"installed": True, "backup": None, "changed": False}
    assert (home / "config.yaml").read_bytes() == after_bytes
    assert second == []


def test_conflicting_plugin_is_refused_before_any_config_change(home):
    module = installer()
    target = home / "plugins/xingchi_turn_cap"
    target.mkdir(parents=True)
    (target / "__init__.py").write_text("different code")
    before = (home / "config.yaml").read_bytes()
    with pytest.raises(RuntimeError, match="different"):
        module.install(home, lambda *args: pytest.fail("CLI must not run"))
    assert (home / "config.yaml").read_bytes() == before
    assert (target / "__init__.py").read_text() == "different code"
    assert not (home / "backups").exists()


@pytest.mark.parametrize("failure_type", [OSError, KeyboardInterrupt])
@pytest.mark.parametrize("completed_writes", [1, 2, 3])
def test_interrupted_payload_write_leaves_no_partial_plugin(home, monkeypatch, failure_type, completed_writes):
    module = installer()
    before = (home / "config.yaml").read_bytes()
    target = home / "plugins/xingchi_turn_cap"
    real_write = Path.write_bytes
    writes = []
    calls = []

    def interrupted(path, data):
        result = real_write(path, data)
        if path.is_relative_to(home) and path.name in module.FILES:
            writes.append(path)
            if len(writes) == completed_writes:
                raise failure_type("Synthetic payload write interruption")
        return result

    with monkeypatch.context() as injected:
        injected.setattr(Path, "write_bytes", interrupted)
        with pytest.raises(failure_type, match="Synthetic payload write interruption"):
            module.install(home, cli_for(home, calls))
    assert len(writes) == completed_writes
    assert calls == []
    assert not target.exists()
    assert (home / "config.yaml").read_bytes() == before
    assert not any(home.glob(".xingchi-turn-cap-*"))
    receipt = module.install(home, cli_for(home, calls))
    assert receipt["installed"] and receipt["changed"]
    assert {name: (target / name).read_bytes() for name in module.FILES} == {
        name: Path(__file__).with_name(name).read_bytes() for name in module.FILES
    }


def test_backup_is_private_before_its_first_write(home, monkeypatch):
    module = installer()
    original = Path.write_bytes
    observed = []
    opened = []
    original_open = os.open

    def inspect_open(path, flags, mode=0o777, **kwargs):
        if Path(path).name == "config.yaml" and "backups" in Path(path).parts:
            opened.append((flags, mode))
        return original_open(path, flags, mode, **kwargs)

    def inspect_write(path, data):
        if path.name == "config.yaml" and "backups" in path.parts:
            observed.append(path.exists() and path.stat().st_mode & 0o777 == 0o600
                            and path.parent.stat().st_mode & 0o777 == 0o700)
        return original(path, data)

    monkeypatch.setattr(Path, "write_bytes", inspect_write)
    monkeypatch.setattr(os, "open", inspect_open)
    module.install(home, cli_for(home, []))
    assert observed == [True]
    assert opened == [(os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)]


def test_disabled_plugin_is_reenabled_and_cli_failure_is_not_success(home):
    module = installer()
    (home / "config.yaml").write_text(
        "plugins: {enabled: [xingchi-turn-cap], disabled: [xingchi-turn-cap]}\n"
        "context: {engine: xingchi-turn-cap}\n"
    )
    before = (home / "config.yaml").read_bytes()

    def fail(*args):
        raise RuntimeError("synthetic CLI refusal")
    with pytest.raises(RuntimeError, match="CLI refusal"):
        module.install(home, fail)
    backups = list((home / "backups").iterdir())
    assert len(backups) == 1
    assert (backups[0] / "config.yaml").read_bytes() == before


@pytest.mark.parametrize("disabled_name", ["xingchi-turn-cap", "xingchi_turn_cap"])
def test_disabled_plugin_is_successfully_reenabled(home, disabled_name):
    module = installer()
    module.install(home, cli_for(home, []))
    config_path = home / "config.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["plugins"]["disabled"] = [disabled_name]
    config_path.write_text(yaml.safe_dump(config))
    before = config_path.read_bytes()
    calls = []
    receipt = module.install(home, cli_for(home, calls))
    observed = yaml.safe_load(config_path.read_text())
    assert calls == [("plugins", "enable", "xingchi-turn-cap", "--no-allow-tool-override")]
    assert receipt["installed"] and receipt["changed"]
    assert (Path(receipt["backup"]) / "config.yaml").read_bytes() == before
    assert observed["plugins"]["enabled"] == ["existing", "xingchi-turn-cap"]
    assert observed["plugins"]["disabled"] == []
    assert observed["context"]["engine"] == "xingchi-turn-cap"


def test_early_failure_diagnostic_does_not_claim_a_backup(home, monkeypatch, capsys):
    from pm import install as pm_install

    monkeypatch.setattr(pm_install, "venv_is_current", lambda: True)
    module = installer()
    (home / "config.yaml").unlink()
    monkeypatch.setattr(sys, "argv", ["install.py", "--home", str(home)])
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 1
    assert not (home / "backups").exists()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "Installation incomplete (FileNotFoundError). See the backup path printed above, "
        "if any, and Hermes output.\n"
    )


@pytest.mark.parametrize("text", ["plugins: []\n", "plugins: {enabled: nope}\n", "context: []\n", "[]\n"])
def test_malformed_config_is_refused_before_writes(home, text):
    module = installer()
    (home / "config.yaml").write_text(text)
    before = (home / "config.yaml").read_bytes()
    with pytest.raises((RuntimeError, ValueError, TypeError), match="mapping|list"):
        module.install(home, lambda *args: pytest.fail("CLI must not run"))
    assert (home / "config.yaml").read_bytes() == before
    assert not (home / "plugins").exists()
    assert not (home / "backups").exists()


def test_linked_target_is_refused(home, tmp_path):
    module = installer()
    target = home / "plugins/xingchi_turn_cap"
    target.parent.mkdir()
    outside = tmp_path / "outside"
    shutil.copytree(Path(__file__).parent, outside)
    target.symlink_to(outside, target_is_directory=True)
    before = {name: (outside / name).read_bytes() for name in module.FILES}
    config_before = (home / "config.yaml").read_bytes()
    with pytest.raises(RuntimeError, match="link"):
        module.install(home, lambda *args: pytest.fail("CLI must not run"))
    assert target.is_symlink()
    assert {name: (outside / name).read_bytes() for name in module.FILES} == before
    assert (home / "config.yaml").read_bytes() == config_before
    assert not (home / "backups").exists()


@pytest.mark.parametrize("engine", [None, "compressor", "xingchi-turn-cap"])
def test_entry_refuses_stale_dependencies_before_any_profile_write(home, monkeypatch, engine):
    from hermes_constants import get_hermes_home
    from pm import client
    from pm import install as pm_install

    module = installer()
    if engine is not None:
        module.install(home, cli_for(home, []))
        config_path = home / "config.yaml"
        config = yaml.safe_load(config_path.read_text())
        config["context"]["engine"] = engine
        config_path.write_text(yaml.safe_dump(config))
    before = {str(path.relative_to(home)): path.read_bytes()
              for path in home.rglob("*") if path.is_file()}
    inspected = []
    synced = []

    def stale():
        inspected.append(get_hermes_home())
        return False

    monkeypatch.setattr(pm_install, "venv_is_current", stale)
    monkeypatch.setattr(client, "sync_venv", lambda **kwargs: synced.append(kwargs))
    monkeypatch.setattr(sys, "argv", ["install.py", "--home", str(home)])
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 1
    assert inspected == [home.resolve()]
    assert synced == []
    assert {str(path.relative_to(home)): path.read_bytes()
            for path in home.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("previous_policy", [None, "0"])
@pytest.mark.parametrize("refused", [False, True])
def test_default_entry_uses_native_commands_without_launcher(home, monkeypatch, previous_policy, refused):
    from hermes_cli import config
    from hermes_constants import get_hermes_home
    from pm import client
    from pm import install as pm_install

    monkeypatch.setattr(pm_install, "venv_is_current", lambda: True)
    if previous_policy is None:
        monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    else:
        monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", previous_policy)
    previous_home = get_hermes_home()
    module = installer()
    calls = []
    apply = cli_for(home, calls)
    monkeypatch.setattr(sys, "argv", ["install.py", "--home", str(home)])

    def admission(*, explicit, plugins):
        assert explicit is False
        assert os.environ["HERMES_DISABLE_LAZY_INSTALLS"] == "1"
        assert plugins.data["home"] == str(home.resolve())
        assert "xingchi-turn-cap" in plugins.data["enabled"]
        assert not {"xingchi_turn_cap", "xingchi-turn-cap"}.intersection(plugins.data["disabled"])
        assert get_hermes_home() == home.resolve()
        if refused:
            raise RuntimeError("synthetic admission refusal")
        apply("plugins", "enable", "xingchi-turn-cap", "--no-allow-tool-override")

    monkeypatch.setattr(client, "sync_venv", admission)
    monkeypatch.setattr(config, "set_config_value", lambda key, value: apply("config", "set", key, value))
    launched = []

    def reject_launcher(*args, **kwargs):
        launched.append(args)
        raise AssertionError("Installer must not invoke the dependency launcher")

    monkeypatch.setattr(subprocess, "run", reject_launcher)
    if refused:
        with pytest.raises(SystemExit) as exc:
            module.main()
        assert exc.value.code == 1
    else:
        module.main()
    restored_policy = os.environ.get("HERMES_DISABLE_LAZY_INSTALLS")
    assert restored_policy == previous_policy
    assert get_hermes_home() == previous_home
    assert launched == []
    expected_calls = [
        ("plugins", "enable", "xingchi-turn-cap", "--no-allow-tool-override"),
        ("config", "set", "context.engine", "xingchi-turn-cap"),
    ]
    assert calls == ([] if refused else expected_calls)
