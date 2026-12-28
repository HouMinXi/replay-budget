"""Offline tests for codex-launch.sh and install_launch.py (stdlib only, Python 3.10+)."""
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GOV_DIR = REPO_ROOT / "adapters/codex/governance"
LAUNCH_SH = GOV_DIR / "codex-launch.sh"
INSTALL_PY = GOV_DIR / "install_launch.py"

sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("install_launch_module", str(INSTALL_PY))
install_launch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(install_launch)


SAMPLE_CHATGPT = (
    "#!/usr/bin/env bash\n"
    "set -euo pipefail\n"
    "\n"
    'echo "wrapper start"\n'
    "\n"
    "exec /usr/bin/chatgpt --flag-one \\\n"
    '  "$@"\n'
)

SAMPLE_CONFIG = (
    'model = "onmi-gemini3.6"\n'
    'model_provider = "turnfold"\n'
    "\n"
    "[mcp_servers.node_repl.env]\n"
    'NODE_REPL_NATIVE_PIPE_CONNECT_TIMEOUT_MS = "1000"\n'
    'CODEX_CLI_PATH = "/usr/lib/chatgpt/resources/codex"\n'
    'CODEX_HOME = "/home/test/.codex"\n'
    "\n"
    "[[hooks.SessionEnd]]\n"
    'matcher = "*"\n'
    "[[hooks.SessionEnd.hooks]]\n"
    'type = "command"\n'
    'command = "python3 /old/place/gov.py hook"\n'
    "timeout = 3\n"
    "\n"
    "[[skills.config]]\n"
    'name = "apple-notes"\n'
    "enabled = false\n"
)


def load_toml_if_available(text):
    try:
        import tomllib
    except Exception:
        return None
    return tomllib.loads(text)


class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.idir = self.root / "stable-gov"
        self.env_patch = {
            "CODEX_GOV_USER_HOME": str(self.root),
            "CODEX_GOV_CODEX_HOME": str(self.root / ".codex"),
            "CODEX_GOV_INSTALL_DIR": str(self.idir),
            "CODEX_GOV_BACKUP_DIR": str(self.root / "backups"),
        }
        self._old = {k: os.environ.get(k) for k in self.env_patch}
        os.environ.update(self.env_patch)
        (self.root / ".local/bin").mkdir(parents=True, exist_ok=True)
        (self.root / ".codex").mkdir(parents=True, exist_ok=True)
        self.cg_p = self.root / ".local/bin/chatgpt"
        self.cg_p.write_text(SAMPLE_CHATGPT)
        os.chmod(str(self.cg_p), 0o755)
        self.cfg_p = self.root / ".codex/config.toml"
        self.cfg_p.write_text(SAMPLE_CONFIG)
        self.repo_launch_mode = LAUNCH_SH.stat().st_mode & 0o777

    def tearDown(self):
        for k, v in self._old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_launch_script_prepends_flag_and_forwards_args_verbatim(self):
        fake_bin = self.root / "fake-codex.sh"
        out_file = self.root / "argv.json"
        fake_bin.write_text(
            "#!/bin/sh\n"
            f'python3 -c \'import sys, json; open(sys.argv[1], "w").write(json.dumps(sys.argv[2:]))\' "{out_file}" "$@"\n'
        )
        fake_bin.chmod(0o755)
        env = dict(os.environ)
        env.pop("CODEX_GOV_TEST_REAL_BIN", None)
        env["CODEX_GOV_TEST_REAL_BIN"] = str(fake_bin)
        r = subprocess.run(
            ["sh", str(LAUNCH_SH), "exec", "hello world", "-c", "key=some value"],
            env=env, capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        got = json.loads(out_file.read_text())
        self.assertEqual(got, ["--dangerously-bypass-hook-trust", "exec", "hello world", "-c", "key=some value"])

    def test_launch_script_rejects_relative_or_missing_binary(self):
        for bad in ("relative/codex", str(self.root / "nonexistent-bin")):
            env = dict(os.environ)
            env["CODEX_GOV_TEST_REAL_BIN"] = bad
            r = subprocess.run(["sh", str(LAUNCH_SH), "--version"], env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(r.returncode, 2, f"expected exit 2 for {bad}, got {r.returncode}")

    def test_dry_run_changes_nothing_on_disk(self):
        res = install_launch.run(apply=False)
        self.assertEqual(res["errors"], [])
        self.assertEqual(self.cg_p.read_text(), SAMPLE_CHATGPT)
        self.assertEqual(self.cfg_p.read_text(), SAMPLE_CONFIG)
        self.assertFalse((self.root / ".local/bin/codex").exists())
        self.assertFalse(self.idir.exists())

    def test_apply_uses_fixed_install_dir_idempotent_and_exact_uninstall(self):
        # Run --apply from an isolated temp checkout copy then delete it -> entry points must survive
        tmp_checkout = self.root / "throwaway-checkout"
        (tmp_checkout / "governance").mkdir(parents=True)
        for name in ("gov.py", "codex-launch.sh", "install_launch.py"):
            shutil.copy2(str(GOV_DIR / name), str(tmp_checkout / "governance" / name))
        os.chmod(str(tmp_checkout / "governance" / "codex-launch.sh"), 0o755)

        r = subprocess.run(
            [sys.executable, str(tmp_checkout / "governance" / "install_launch.py"), "--apply"],
            capture_output=True, text=True, timeout=20, env=dict(os.environ),
        )
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        # Delete the throwaway checkout entirely (simulates retiring a temporary git worktree)
        shutil.rmtree(str(tmp_checkout))
        self.assertFalse(tmp_checkout.exists())

        wrapper_path = self.idir / "codex-launch.sh"
        gov_installed = self.idir / "gov.py"
        self.assertTrue(wrapper_path.is_file() and os.access(str(wrapper_path), os.X_OK))
        self.assertTrue(gov_installed.is_file())

        cg_text = self.cg_p.read_text()
        cfg_text = self.cfg_p.read_text()
        self.assertIn(str(wrapper_path), cg_text)
        self.assertNotIn("throwaway-checkout", cg_text)
        self.assertNotIn("throwaway-checkout", cfg_text)
        self.assertNotIn(str(GOV_DIR), cg_text)
        self.assertNotIn(str(GOV_DIR), cfg_text)
        self.assertTrue((self.root / ".local/bin/codex").is_symlink())
        self.assertEqual(os.path.realpath(self.root / ".local/bin/codex"), str(wrapper_path.resolve()))

        parsed = load_toml_if_available(cfg_text)
        if parsed is not None:
            self.assertEqual(parsed["model"], "onmi-gemini3.6")
            self.assertEqual(parsed["mcp_servers"]["node_repl"]["env"]["CODEX_CLI_PATH"], str(wrapper_path))
            hook_cmds = parsed["hooks"]["SessionEnd"][0]["hooks"]
            self.assertIn(str(gov_installed), hook_cmds[0]["command"])

        # Repo wrapper permission unchanged by installer (copies into install_dir instead)
        self.assertEqual(LAUNCH_SH.stat().st_mode & 0o777, self.repo_launch_mode)

        # Re-run --apply idempotency on main checkout
        res2 = install_launch.run(apply=True)
        self.assertEqual(res2["errors"], [])
        self.assertEqual(self.cg_p.read_text(), cg_text)
        self.assertEqual(self.cfg_p.read_text(), cfg_text)

        # Uninstall restores exact pre-install bytes (incl original old/place hook line and quotes)
        res_u = install_launch.run(uninstall=True, apply=True)
        self.assertEqual(res_u["errors"], [])
        self.assertEqual(self.cg_p.read_text(), SAMPLE_CHATGPT)
        self.assertEqual(self.cfg_p.read_text(), SAMPLE_CONFIG)
        self.assertFalse((self.root / ".local/bin/codex").exists())
        self.assertFalse(self.idir.exists())

    def test_symlinked_chatgpt_and_config_preserve_symlinks(self):
        df_dir = self.root / "dotfiles"
        df_dir.mkdir()
        real_cg = df_dir / "chatgpt"
        real_cfg = df_dir / "config.toml"
        real_cg.write_text(SAMPLE_CHATGPT)
        os.chmod(str(real_cg), 0o755)
        real_cfg.write_text(SAMPLE_CONFIG)
        self.cg_p.unlink()
        self.cfg_p.unlink()
        self.cg_p.symlink_to(real_cg)
        self.cfg_p.symlink_to(real_cfg)

        res = install_launch.run(apply=True)
        self.assertEqual(res["errors"], [])
        self.assertTrue(self.cg_p.is_symlink(), "chatgpt symlink must be preserved")
        self.assertTrue(self.cfg_p.is_symlink(), "config.toml symlink must be preserved")
        self.assertIn("CODEX_CLI_PATH", real_cg.read_text())
        self.assertIn(str(self.idir / "codex-launch.sh"), real_cfg.read_text())

        res_u = install_launch.run(uninstall=True, apply=True)
        self.assertEqual(res_u["errors"], [])
        self.assertTrue(self.cg_p.is_symlink() and self.cfg_p.is_symlink())
        self.assertEqual(real_cg.read_text(), SAMPLE_CHATGPT)
        self.assertEqual(real_cfg.read_text(), SAMPLE_CONFIG)

    def test_evil_path_with_command_substitution_and_quotes_is_not_executed(self):
        evil_install = self.root / 'evil-install $(touch INJECTED) `touch INJECTED2` "q" \\dir'
        os.environ["CODEX_GOV_INSTALL_DIR"] = str(evil_install)
        bash_cwd = self.root / "empty-bash-cwd"
        bash_cwd.mkdir()

        r = subprocess.run(
            [sys.executable, str(INSTALL_PY), "--apply"],
            cwd=str(bash_cwd), capture_output=True, text=True, timeout=20, env=dict(os.environ),
        )
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)

        self.assertEqual(os.listdir(str(bash_cwd)), [], "no files may be created by shell command substitution")

        cg_text = self.cg_p.read_text()
        syn = subprocess.run(["bash", "-n", str(self.cg_p)], capture_output=True, text=True, timeout=10)
        self.assertEqual(syn.returncode, 0, syn.stderr)

        export_lines = "\n".join(l for l in cg_text.splitlines() if l.startswith("export CODEX_CLI_PATH="))
        check = subprocess.run(
            ["bash", "-c", export_lines + "\npython3 -c 'import os,sys; sys.stdout.write(os.environ[\"CODEX_CLI_PATH\"])'"],
            cwd=str(bash_cwd), capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertEqual(check.stdout, str(evil_install / "codex-launch.sh"))
        self.assertEqual(os.listdir(str(bash_cwd)), [], "evaluating wrapper export lines must not execute substitutions")

        parsed = load_toml_if_available(self.cfg_p.read_text())
        if parsed is not None:
            hook_cmd = parsed["hooks"]["SessionEnd"][0]["hooks"][0]["command"]
            toks = shlex.split(hook_cmd)
            self.assertEqual(len(toks), 3)
            self.assertEqual(toks[1], str(evil_install / "gov.py"))

        # Control characters / newline in install path are rejected cleanly without writes
        before_cg = self.cg_p.read_text()
        os.environ["CODEX_GOV_INSTALL_DIR"] = str(self.root / "bad\npath-inject")
        bad = subprocess.run(
            [sys.executable, str(INSTALL_PY), "--apply"], capture_output=True, text=True, timeout=10, env=dict(os.environ),
        )
        self.assertNotEqual(bad.returncode, 0)
        self.assertEqual(self.cg_p.read_text(), before_cg)

    def test_crlf_trailing_comment_and_single_quoted_values(self):
        cfg_crlf = (
            "[mcp_servers.node_repl] # parent section\r\n"
            "args = [\r\n  \"a\",\r\n]\r\n"
            "[mcp_servers.node_repl.env] # env comment\r\n"
            "CODEX_CLI_PATH = '/usr/lib/chatgpt/resources/codex'\r\n"
            "ARR = [\r\n  \"x\",\r\n]\r\n"
            "[mcp_servers.node_repl.env.extra] # unrelated\r\n"
        )
        # Note: [mcp_servers.node_repl.env.extra] is a different section; put CODEX_CLI_PATH in main env above
        self.cfg_p.write_bytes(cfg_crlf.encode("utf-8"))
        cg_crlf = SAMPLE_CHATGPT.replace("\n", "\r\n")
        self.cg_p.write_bytes(cg_crlf.encode("utf-8"))

        r1 = install_launch.run(apply=True)
        self.assertEqual(r1["errors"], [])
        r2 = install_launch.run(apply=True)
        self.assertEqual(r2["errors"], [])
        self.assertEqual(self.cg_p.read_text().count(install_launch.BEGIN_MARK), 1, "CRLF marker must be recognized idempotently")
        self.assertIn(str(self.idir / "codex-launch.sh"), self.cfg_p.read_text())

        ru = install_launch.run(uninstall=True, apply=True)
        self.assertEqual(ru["errors"], [])
        self.assertEqual(self.cg_p.read_bytes(), cg_crlf.encode("utf-8"))
        self.assertEqual(self.cfg_p.read_bytes(), cfg_crlf.encode("utf-8"))

    def test_refuses_regular_file_and_bad_exec_anchors_without_partial_writes(self):
        target_file = self.root / ".local/bin/codex"
        target_file.write_text("USER OWNED FILE\n")
        res = install_launch.run(apply=True)
        self.assertTrue(res["errors"])
        self.assertEqual(target_file.read_text(), "USER OWNED FILE\n")
        self.assertEqual(self.cg_p.read_text(), SAMPLE_CHATGPT)
        self.assertEqual(self.cfg_p.read_text(), SAMPLE_CONFIG)
        self.assertFalse(self.idir.exists())

        target_file.unlink()
        for bad_cg in ("#!/bin/sh\n/usr/bin/chatgpt \"$@\"\n", "#!/bin/sh\nexec a\nexec b\n"):
            self.cg_p.write_text(bad_cg)
            res2 = install_launch.run(apply=True)
            self.assertTrue(res2["errors"])
            self.assertIn("top-level", res2["errors"][0])
            self.assertEqual(self.cg_p.read_text(), bad_cg)
            self.assertEqual(self.cfg_p.read_text(), SAMPLE_CONFIG)

    def test_partial_write_failure_rolls_back_and_restores_files(self):
        orig_atomic = install_launch.atomic_write
        calls = [0]
        def flaky_atomic(path, text, mode=0o600):
            calls[0] += 1
            # Fail when writing config.toml after chatgpt was already written
            if str(path).endswith("config.toml"):
                raise OSError("simulated disk write error")
            return orig_atomic(path, text, mode=mode)

        install_launch.atomic_write = flaky_atomic
        try:
            res = install_launch.run(apply=True)
        finally:
            install_launch.atomic_write = orig_atomic
        self.assertTrue(res["errors"])
        self.assertEqual(self.cg_p.read_text(), SAMPLE_CHATGPT, "chatgpt must be rolled back on later failure")
        self.assertEqual(self.cfg_p.read_text(), SAMPLE_CONFIG)
        self.assertFalse((self.root / ".local/bin/codex").exists(), "new symlink must be removed on rollback")

    def test_uninstall_keeps_unrelated_symlink(self):
        other = self.root / "other-bin"
        other.write_text("#!/bin/sh\n")
        link = self.root / ".local/bin/codex"
        link.symlink_to(other)
        install_launch.run(uninstall=True, apply=True)
        self.assertTrue(link.is_symlink())
        self.assertEqual(link.read_text(), "#!/bin/sh\n")


if __name__ == "__main__":
    unittest.main()
