"""Offline unit tests for adapters/codex/governance/gov.py (stdlib only, Python 3.10+)."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GOV_PATH = REPO_ROOT / "adapters/codex/governance/gov.py"

sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("codex_gov_module", str(GOV_PATH))
gov = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gov)


class GovTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ch = self.root / "codex-home"
        (self.ch / "sessions").mkdir(parents=True)
        (self.ch / "config.toml").write_text("project_doc_max_bytes = 131072\nmodel = 'm'\n")
        self.sd = self.root / "state"
        self.env_patch = {
            "CODEX_GOV_CODEX_HOME": str(self.ch),
            "CODEX_GOV_STATE_DIR": str(self.sd),
            "CODEX_GOV_DB_PATH": str(self.root / "state_5.sqlite"),
            "CODEX_GOV_HOME_AGENTS": str(self.root / "no-home" / "AGENTS.md"),
        }
        self._old_env = {k: os.environ.get(k) for k in self.env_patch}
        os.environ.update(self.env_patch)

    def tearDown(self):
        for k, v in self._old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def make_rollout(self, name="r1.jsonl"):
        sdir = self.ch / "sessions" / "2026" / "12" / "28"
        sdir.mkdir(parents=True, exist_ok=True)
        p = sdir / name
        fake_secret = "sk-" + "SECRETKEY1234567890"
        items = [
            {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "remember " + fake_secret}]}},
            {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "\u4e0d\u5bf9\uff0c\u522b\u8fd9\u6837\u5199\uff0c\u91cd\u65b0\u6539\u4e00\u4e0b\u903b\u8f91"}]}},
            {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "c1", "output": "Error: failed password=" + ("pass" * 5) + " Traceback (most recent call last)"}},
        ]
        p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8")
        return p, fake_secret

    def test_redact_extended_secret_formats(self):
        samples = [
            "AKIA" + "Z9" * 8,
            "ASIA" + "Q" * 16,
            "AIza" + "a" * 35,
            "gho_" + "x" * 24,
            "github_pat_" + "a1_" * 10,
            "glpat-" + "Ab12_-" * 4,
            "xoxb-" + "1234567890-abcdef",
            "eyJ" + "a" * 15 + "." + "b" * 15 + "." + "c" * 15,
            ("-" * 5) + "BEGIN RSA PRIVATE KEY" + ("-" * 5) + "\nsecretbody\n" + ("-" * 5) + "END RSA PRIVATE KEY" + ("-" * 5),
            "\u5bc6\u7801\u662fSecretPwd99",
            "\u53e3\u4ee4\uff1aAnotherPwd88",
            "Bearer tok_" + "z" * 20,
        ]
        for s in samples:
            out = gov.redact("before [" + s + "] after")
            # check the sensitive core is gone
            self.assertNotIn(s[:16], out, f"prefix leaked for sample type {s[:6]!r}: {out}")
            if "secretbody" in s:
                self.assertNotIn("secretbody", out)
            self.assertIn("<redacted>", out, f"not redacted: {out}")

    def test_rollout_extraction_redacts_secrets(self):
        p, secret = self.make_rollout()
        items = gov.extract_items_from_rollout(p)
        self.assertEqual(len(items), 2)
        blob = json.dumps(items, ensure_ascii=False)
        self.assertNotIn(secret, blob)
        self.assertNotIn("passpass", blob)
        self.assertIn("<redacted>", blob)

    def test_hook_sessionend_single_call_via_stdin(self):
        p, secret = self.make_rollout()
        old_stdin = sys.stdin
        buf = io.StringIO()
        try:
            sys.stdin = io.StringIO(json.dumps({
                "hook_event_name": "SessionEnd", "session_id": "s1", "transcript_path": str(p),
            }))
            with contextlib.redirect_stdout(buf):
                rc = gov.cmd_hook(None)
        finally:
            sys.stdin = old_stdin
        self.assertEqual(rc, 0)
        self.assertEqual(buf.getvalue(), "")

        ev_p = self.sd / "events.jsonl"
        self.assertEqual(os.stat(ev_p).st_mode & 0o777, 0o600)
        self.assertEqual(os.stat(self.sd / "events.jsonl.lock").st_mode & 0o777, 0o600)
        lines = ev_p.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0])["event"], "SessionEnd")

        cand_dir = self.ch / "skill-candidates"
        self.assertEqual(os.stat(cand_dir).st_mode & 0o777, 0o700)
        files = list(cand_dir.glob("*.md"))
        self.assertEqual(len(files), 1)
        self.assertEqual(os.stat(files[0]).st_mode & 0o777, 0o600)
        self.assertIn("user_correction", files[0].read_text(encoding="utf-8"))
        self.assertNotIn(secret, files[0].read_text(encoding="utf-8"))
        self.assertFalse((self.ch / "skills").exists())
        self.assertFalse(list(cand_dir.glob(".tmp-*")) or list(cand_dir.glob(".cand-*")))

    def test_concurrent_threads_pure_handler_and_real_multiprocess_hooks(self):
        # Part A: pure in-process threads without touching global sys.stdin/sys.stdout
        errs = []
        def worker(i):
            try:
                gov._handle_hook_data({"hook_event_name": "PostCompact", "session_id": f"th-{i}"})
            except Exception as e:
                errs.append(e)
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errs, [])
        ev_p = self.sd / "events.jsonl"
        lines = ev_p.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 8)
        for ln in lines:
            self.assertEqual(json.loads(ln)["event"], "PostCompact")

        # Part B: real separate OS processes invoking `gov.py hook` via stdin pipes
        procs = []
        for i in range(4):
            payload = json.dumps({"hook_event_name": "SubagentStop", "session_id": f"proc-{i}"}).encode()
            p = subprocess.Popen(
                [sys.executable, "-B", str(GOV_PATH), "hook"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env={k: v for k, v in os.environ.items()},
            )
            procs.append((i, p, payload))
        for i, p, payload in procs:
            out, err = p.communicate(input=payload, timeout=20)
            self.assertEqual(p.returncode, 0, err)
            self.assertEqual(out, b"")
        lines = ev_p.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 12)
        events = [json.loads(ln) for ln in lines]
        sids = {e.get("session_id") for e in events}
        for i in range(4):
            self.assertIn(f"proc-{i}", sids)

    def test_candidate_symlink_target_and_non_gov_file_not_touched(self):

        p, _ = self.make_rollout("symlink-test.jsonl")
        outside = self.root / "outside-important.md"
        outside_body = gov.GOV_MARKER + "\nDO NOT MODIFY EXTERNAL FILE\n"
        outside.write_text(outside_body, encoding="utf-8")

        digest = hashlib.sha256(p.name.encode("utf-8")).hexdigest()[:10]
        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        cand_dir = self.ch / "skill-candidates"
        cand_dir.mkdir(parents=True, exist_ok=True)
        target = cand_dir / f"{day}-{digest}-candidates.md"
        target.symlink_to(outside)

        gov._handle_hook_data({"hook_event_name": "SessionEnd", "transcript_path": str(p)})
        self.assertTrue(target.is_symlink(), "symlink must remain a symlink")
        self.assertEqual(outside.read_text(encoding="utf-8"), outside_body)
        self.assertFalse(list(cand_dir.glob(".cand-*")))

    def test_non_gov_existing_candidate_file_preserved(self):
        p, _ = self.make_rollout("plain-user-file.jsonl")
        digest = hashlib.sha256(p.name.encode("utf-8")).hexdigest()[:10]
        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        cand_dir = self.ch / "skill-candidates"
        cand_dir.mkdir(parents=True)
        target = cand_dir / f"{day}-{digest}-candidates.md"
        target.write_text("USER PERSONAL NOTE\n", encoding="utf-8")
        gov._handle_hook_data({"hook_event_name": "SessionEnd", "transcript_path": str(p)})
        self.assertEqual(target.read_text(encoding="utf-8"), "USER PERSONAL NOTE\n")

    def test_rotation_keeps_whole_utf8_json_lines_under_lock(self):
        old_max = gov.MAX_EVENTS_LOG_BYTES
        gov.MAX_EVENTS_LOG_BYTES = 1500
        try:
            for i in range(30):
                gov.append_event({"event": "Test", "idx": i, "note": "\u4e2d\u6587\u8def\u5f84\u6d4b\u8bd5" * 5})
            raw = (self.sd / "events.jsonl").read_bytes()
            self.assertLess(len(raw), 1500, "rotated log must be smaller than max")
            lines = raw.decode("utf-8").splitlines()
            for ln in lines:
                obj = json.loads(ln)
                self.assertEqual(obj["event"], "Test")
            self.assertIn("\u4e2d\u6587", lines[0])
            self.assertEqual(os.stat(self.sd / "events.jsonl").st_mode & 0o777, 0o600)
        finally:
            gov.MAX_EVENTS_LOG_BYTES = old_max

    def test_hook_refuses_transcript_outside_sessions_dir(self):
        outside = self.root / "outside.jsonl"
        outside.write_text(json.dumps({"type": "message", "role": "user", "content": "wrong: read me"}) + "\n")
        gov._handle_hook_data({"hook_event_name": "SessionEnd", "transcript_path": str(outside)})
        self.assertFalse((self.ch / "skill-candidates").exists())

    def test_hook_bad_input_still_exits_zero_and_prints_nothing(self):
        for bad in ("{{{ not json", "", "[1, 2, 3]"):
            old_stdin = sys.stdin
            try:
                sys.stdin = io.StringIO(bad)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = gov.cmd_hook(None)
            finally:
                sys.stdin = old_stdin
            self.assertEqual(rc, 0)
            self.assertEqual(buf.getvalue(), "")

    def test_subagent_audit_dry_run_and_missing_columns_or_null_ts_protection(self):
        db = Path(self.env_patch["CODEX_GOV_DB_PATH"])
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE threads (id TEXT PRIMARY KEY, created_at INTEGER, archived_at INTEGER)")
        con.execute("CREATE TABLE thread_spawn_edges (parent_thread_id TEXT, child_thread_id TEXT)")
        old = int(time.time()) - 5 * 86400
        con.executemany("INSERT INTO threads VALUES (?,?,?)", [
            ("t_old", old, None),
            ("t_null_ts", None, None),
            ("t_already_arch", old, old),
        ])
        con.executemany("INSERT INTO thread_spawn_edges VALUES (?,?)", [
            ("p1", "t_old"), ("p2", "t_null_ts"), ("p3", "t_already_arch"),
        ])
        con.commit()
        con.close()
        before_bytes = db.read_bytes()

        archived_ids = []
        orig_rpc = gov.run_app_server_rpc
        def fake_rpc(calls, timeout_s=30, init_timeout_s=10):
            res = {}
            for rid, method, params in calls:
                self.assertEqual(method, "thread/archive")
                archived_ids.append(params["threadId"])
                res[rid] = {"result": {}}
            return res

        gov.run_app_server_rpc = fake_rpc
        try:
            class DryArgs:
                older_than_hours = 24.0
                apply = False
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = gov.cmd_subagent_audit(DryArgs())
            self.assertEqual(rc, 0)
            self.assertEqual(archived_ids, [])
            self.assertEqual(db.read_bytes(), before_bytes)

            class ApplyArgs(DryArgs):
                apply = True
            with contextlib.redirect_stdout(io.StringIO()):
                gov.cmd_subagent_audit(ApplyArgs())
            self.assertEqual(archived_ids, ["t_old"], "only known old unarchived thread may be archived")
        finally:
            gov.run_app_server_rpc = orig_rpc

        # Missing archive/timestamp columns -> unavailable and zero archive calls
        db2 = self.root / "missing-cols.sqlite"
        con2 = sqlite3.connect(db2)
        con2.execute("CREATE TABLE threads (id TEXT PRIMARY KEY)")
        con2.execute("CREATE TABLE thread_spawn_edges (parent_thread_id TEXT, child_thread_id TEXT)")
        con2.execute("INSERT INTO thread_spawn_edges VALUES ('p', 'c1')")
        con2.commit()
        con2.close()
        os.environ["CODEX_GOV_DB_PATH"] = str(db2)
        archived_ids.clear()
        gov.run_app_server_rpc = fake_rpc
        try:
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = gov.cmd_subagent_audit(ApplyArgs())
        finally:
            gov.run_app_server_rpc = orig_rpc
        self.assertEqual(rc2, 0)
        self.assertFalse(json.loads(buf2.getvalue())["available"])
        self.assertEqual(archived_ids, [])

    def test_main_error_output_is_clean_json_and_init_timeout_fails_fast(self):
        orig_rpc = gov.run_app_server_rpc
        gov.run_app_server_rpc = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("upstream rpc failed"))
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = gov.main(["skills-audit"])
        finally:
            gov.run_app_server_rpc = orig_rpc
        self.assertEqual(rc, 1)
        obj = json.loads(buf.getvalue())
        self.assertFalse(obj["ok"])
        self.assertIn("upstream rpc failed", obj["error"])

        prev_bin = os.environ.get("CODEX_GOV_CODEX_BIN")
        os.environ["CODEX_GOV_CODEX_BIN"] = "/bin/sleep"
        try:
            t0 = time.time()
            with self.assertRaises(RuntimeError) as cm_exit:
                gov.run_app_server_rpc([(1, "skills/list", {})], timeout_s=2, init_timeout_s=5)
            self.assertIn("exited during initialize", str(cm_exit.exception))
            self.assertLess(time.time() - t0, 4.0)

            fake_idle = self.root / "fake-idle-app-server.py"
            fake_idle.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(30)\n")
            os.chmod(str(fake_idle), 0o755)
            os.environ["CODEX_GOV_CODEX_BIN"] = str(fake_idle)
            t1 = time.time()
            with self.assertRaises(RuntimeError) as cm:
                gov.run_app_server_rpc([(1, "skills/list", {})], timeout_s=2, init_timeout_s=0.4)
            dt = time.time() - t1
            self.assertIn("initialize timeout", str(cm.exception))
            self.assertLess(dt, 5.0, "init timeout must abort promptly")
        finally:
            if prev_bin is None:
                os.environ.pop("CODEX_GOV_CODEX_BIN", None)
            else:
                os.environ["CODEX_GOV_CODEX_BIN"] = prev_bin

    def test_skills_audit_with_mocked_rpc(self):
        orig_rpc = gov.run_app_server_rpc
        gov.run_app_server_rpc = lambda calls, timeout_s=20: {
            100: {"result": {"data": [{"skills": [
                {"name": "a", "description": "desc", "enabled": True},
                {"name": "b", "description": "longer description", "enabled": False},
            ]}]}}
        }
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = gov.cmd_skills_audit(None)
        finally:
            gov.run_app_server_rpc = orig_rpc
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["ok"])
        self.assertEqual(out["enabled_skills"], 1)
        self.assertEqual(out["disabled_skills"], 1)

    def test_rules_audit_hermetic_without_home_agents(self):
        shared = "Always verify with real command output before claiming completion in every delivery step without exception."
        (self.ch / "AGENTS.md").write_text("# global\n\n" + shared + "\n")
        proj = self.root / "repo"
        proj.mkdir()
        (proj / ".git").mkdir()
        (proj / "AGENTS.md").write_text("# proj\n\n" + shared + "\n")

        class Args:
            cwd = str(proj)
            strict = False

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = gov.cmd_rules_audit(Args())
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["project_doc_max_bytes_config"], 131072)
        self.assertGreaterEqual(out["cross_file_duplicate_paragraphs"], 1)
        self.assertEqual(len(out["files"]), 2, "must not read real ~/.AGENTS.md when env override set")

        class StrictArgs(Args):
            strict = True

        with contextlib.redirect_stdout(io.StringIO()):
            rc2 = gov.cmd_rules_audit(StrictArgs())
        self.assertEqual(rc2, 1)


if __name__ == "__main__":
    unittest.main()
