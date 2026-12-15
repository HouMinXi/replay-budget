"""Install this release using the local Hermes CLI; never restarts services."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError


def policy_library_present(home):
    """Report whether this runtime can actually import the policy package.

    Asking the interpreter beats inspecting a site-packages directory: an editable
    install leaves only metadata and a .pth file there, so a directory scan reports
    success while the source tree it points at is gone.
    """

    from importlib.util import find_spec

    try:
        return find_spec("replay_budget") is not None
    except (ImportError, ValueError):
        return False


def read_yaml(data):
    return YAML(typ="safe").load(data)


FILES = ("__init__.py", "_compactor.py", "plugin.yaml")
NAME = "xingchi-turn-cap"
DIRECTORY = "xingchi_turn_cap"


def selections(config):
    if not isinstance(config, dict):
        raise TypeError("Configuration must be a mapping")
    plugins, context = config.get("plugins", {}), config.get("context", {})
    if not isinstance(plugins, dict) or not isinstance(context, dict):
        raise TypeError("plugins and context must be mappings")
    for key in ("enabled", "disabled"):
        if key in plugins and not isinstance(plugins[key], list):
            raise TypeError(f"plugins.{key} must be a list")
    return plugins, context


def install(home, cli):
    home = Path(home).expanduser().resolve()
    config_path = home / "config.yaml"
    before = config_path.read_bytes()
    config = read_yaml(before)
    plugins, context = selections(config)
    if context.get("engine", "compressor") not in ("compressor", NAME):
        raise RuntimeError("Another context engine is selected; no changes made")
    source = Path(__file__).resolve().parent
    payload = {name: (source / name).read_bytes() for name in FILES}
    target = home / "plugins" / DIRECTORY
    if target.parent.is_symlink() or target.is_symlink():
        raise RuntimeError("Refusing a linked plugin destination")
    present = target.exists()
    if present and (not target.is_dir() or any(
        (target / name).is_symlink() or not (target / name).is_file()
        or (target / name).read_bytes() != data for name, data in payload.items()
    )):
        raise RuntimeError("A different plugin already exists; no files overwritten")
    names = {NAME, DIRECTORY}
    enabled = bool(names.intersection(plugins.get("enabled", [])))
    disabled = bool(names.intersection(plugins.get("disabled", [])))
    if present and enabled and not disabled and context.get("engine") == NAME:
        return {"installed": True, "backup": None, "changed": False}
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    backup = home / "backups" / ("xingchi-turn-cap-" + stamp)
    backup.mkdir(parents=True, mode=0o700)
    descriptor = os.open(backup / "config.yaml", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(descriptor)
    (backup / "config.yaml").write_bytes(before)
    print(f"Configuration backup: {backup / 'config.yaml'}", flush=True)
    if not present:
        target.parent.mkdir(parents=True, exist_ok=True)
        # Publish only a complete payload; an interrupted write stays outside discovery.
        with TemporaryDirectory(prefix=".xingchi-turn-cap-", dir=home) as staging:
            prepared = Path(staging) / DIRECTORY
            prepared.mkdir()
            for name, data in payload.items():
                (prepared / name).write_bytes(data)
            prepared.rename(target)
    if not enabled or disabled:
        cli("plugins", "enable", NAME, "--no-allow-tool-override")
    if context.get("engine") != NAME:
        cli("config", "set", "context.engine", NAME)
    observed = read_yaml(config_path.read_bytes())
    active_plugins, active_context = selections(observed)
    if (not names.intersection(active_plugins.get("enabled", []))
            or names.intersection(active_plugins.get("disabled", []))
            or active_context.get("engine") != NAME):
        raise RuntimeError("Hermes did not save the requested selections; backup retained")
    return {"installed": True, "backup": str(backup), "changed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=Path(os.environ.get("HERMES_HOME", "~/.hermes")))
    args = parser.parse_args()
    home = args.home.expanduser().resolve()
    from hermes_cli.config import set_config_value
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from pm.client import sync_venv
    from pm.install import venv_is_current
    from pm.plugin_inputs import Selection

    def cli(*arguments):
        if arguments == ("plugins", "enable", NAME, "--no-allow-tool-override"):
            current = read_yaml((home / "config.yaml").read_bytes())
            plugins, _ = selections(current)
            sync_venv(explicit=False, plugins=Selection({
                "home": str(home),
                "enabled": sorted(set(plugins.get("enabled", [])) | {NAME}),
                "disabled": sorted(set(plugins.get("disabled", [])) - {NAME, DIRECTORY}),
                "settled": [NAME],
            }))
        elif arguments == ("config", "set", "context.engine", NAME):
            set_config_value("context.engine", NAME)
        else:
            raise ValueError("Unsupported installation operation")

    token = set_hermes_home_override(home)
    previous_policy = os.environ.get("HERMES_DISABLE_LAZY_INSTALLS")
    os.environ["HERMES_DISABLE_LAZY_INSTALLS"] = "1"
    try:
        if not venv_is_current():
            raise RuntimeError("Hermes dependency environment is not current; no profile changes made")
        result = install(home, cli)
    except (OSError, RuntimeError, TypeError, ValueError, YAMLError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Installation incomplete ({type(exc).__name__}). See the backup path printed above, if any, and Hermes output.\n")
    finally:
        reset_hermes_home_override(token)
        if previous_policy is None:
            os.environ.pop("HERMES_DISABLE_LAZY_INSTALLS", None)
        else:
            os.environ["HERMES_DISABLE_LAZY_INSTALLS"] = previous_policy
    print(json.dumps(result))
    print("Saved for new agents. Existing agents keep their context engine; no service was restarted.")
    if not policy_library_present(home):
        print(
            "WARNING: replay-budget is not importable by the Hermes runtime. The dispatch stop "
            "stays active on its built-in counting rule, but compaction is disabled until the "
            "package is installed into that environment."
        )


if __name__ == "__main__":
    main()
