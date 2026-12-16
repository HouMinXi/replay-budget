#!/usr/bin/env python3
"""Convert Hermes sessions JSONL exports into OpenCode's opencode.db (v1 or v2 schema).

Safety properties (verified against the live schema):
  * Only INSERT new session/message/part rows; existing sessions are never modified.
  * The tool result is merged only into the tool part we inserted ourselves.
  * Idempotent: a session whose hermes_id is already present is skipped, never duplicated.
  * A WAL-aware, integrity-checked snapshot is taken before any write and kept only on success.
  * --dry-run previews against the real (read-only) db; real writes require --yes.
  * A mapping table hermes_import_map records hermes_id -> ses_id for later tooling.
"""
import argparse
import json
import os
import random
import sqlite3
import string
import time
from pathlib import Path

ALPHABET = string.digits + string.ascii_letters


def new_id(prefix: str) -> str:
    # OpenCode's own id shape: <prefix>_ + 12-hex time prefix + 14 base62 tail (sortable, unique).
    stamp = format(int(time.time() * 1000), "x").zfill(12)
    tail = "".join(random.choice(ALPHABET) for _ in range(14))
    return f"{prefix}_{stamp}{tail}"


def ms(seconds) -> int:
    try:
        return int(float(seconds) * 1000)
    except (TypeError, ValueError):
        return int(time.time() * 1000)


def parse_arguments(raw):
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {"_raw": raw}


def detect_schema(db: sqlite3.Connection) -> str:
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "session_v2" in tables:
        return "v2"
    if "session" in tables:
        # v1 is schema-invalid in this converter (missing required fields, tool messages, wrong field names).
        # Both z66 and yinhe are on v2 now; refuse to ship a broken v1 branch.
        raise SystemExit("v1 opencode schema is not supported by this converter (only v2/session_v2 is verified)")
    raise SystemExit("Unrecognised opencode schema: no session/session_v2 table")


def already_imported(db, schema: str, hermes_id: str):
    # Exact match on the mapping table. If the session was deleted but the map row remains,
    # drop the stale map row and re-import (the map is a pointer, not a tombstone).
    try:
        row = db.execute("SELECT ses_id FROM hermes_import_map WHERE hermes_id=?", (hermes_id,)).fetchone()
        if row is not None:
            alive = db.execute("SELECT 1 FROM session_v2 WHERE id=?", (row[0],)).fetchone()
            if alive is not None:
                return row
            db.execute("DELETE FROM hermes_import_map WHERE hermes_id=?", (hermes_id,))
            return None
    except sqlite3.OperationalError:
        pass
    # Map table missing on a fresh db: fall back to an exact metadata match.
    table = "session_v2" if schema == "v2" else "session"
    return db.execute(
        f"SELECT id FROM {table} WHERE metadata=?", (json.dumps({"hermes_id": hermes_id}),)
    ).fetchone()


def convert_session(session: dict, project_id: str, db: sqlite3.Connection, schema: str, dry_run: bool):
    if already_imported(db, schema, session["id"]):
        print(f"skip (already imported): {session['id']}")
        return None

    sid = new_id("ses")
    created = ms(session.get("started_at") or time.time())
    updated = ms(session.get("last_activity_at") or session.get("started_at") or time.time())
    title = session.get("title") or session.get("display_name") or session["id"]
    model = session.get("model") or "unknown"
    cwd = session.get("cwd") or "/"
    metadata = json.dumps({"hermes_id": session["id"]})
    version_row = db.execute(
        f"SELECT version FROM {'session_v2' if schema == 'v2' else 'session'} WHERE version NOT LIKE 'hermes%' ORDER BY time_created DESC LIMIT 1"
    ).fetchone()
    version = (version_row[0] if version_row else None) or "1.0.0"

    # Resolve a real project for the target directory; fall back to any existing project.
    project = db.execute("SELECT id FROM project WHERE worktree=? OR id=?", (cwd, project_id)).fetchone()
    if project is None:
        project = db.execute("SELECT id FROM project ORDER BY time_created DESC LIMIT 1").fetchone()
    resolved_project = project[0] if project else project_id
    # The model column holds a JSON object, not a bare model name.
    # providerID must be a provider OpenCode actually has configured (not the source harness).
    provider = os.environ.get("HERMES_IMPORT_PROVIDER", "oneapi")
    model_json = json.dumps({"id": model, "providerID": provider, "variant": "default"})

    if not dry_run:
        if schema == "v2":
            db.execute(
                "INSERT INTO session_v2 (id, project_id, slug, directory, path, title, version, metadata, time_created, time_updated, model, idle_outcome)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (sid, resolved_project, sid, cwd, cwd, title, version, metadata, created, updated, model_json, "succeeded"),
            )
        else:
            db.execute(
                "INSERT INTO session (id, project_id, slug, directory, title, version, metadata, time_created, time_updated, model)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (sid, resolved_project, sid, cwd, title, version, metadata, created, updated, model_json),
            )
        # event_sequence is the durable event cursor OpenCode uses to allocate the next seq.
        # It must equal the max seq we wrote, or the next user message collides with our rows.
        db.execute("INSERT OR IGNORE INTO event_sequence (aggregate_id, seq) VALUES (?, 0)", (sid,))
        db.execute("INSERT OR REPLACE INTO hermes_import_map (hermes_id, ses_id) VALUES (?,?)", (session["id"], sid))

    pending = {}  # call_id -> (message_id, part_id_or_ordinal, part_data)
    for index, msg in enumerate(session.get("messages", [])):
        mid = new_id("msg")
        ts = ms(msg.get("timestamp") or created)
        role = msg.get("role")
        content = msg.get("content")
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")

        if not dry_run:
            if schema == "v2":
                # OpenCode stores tool results in the assistant message's tool part (state.content),
                # NOT as a separate 'tool' message. Skip creating a session_message for role='tool'.
                if role == "tool":
                    mdata = None
                elif role == "assistant":
                    # Text lives in the text session_part, not inline in data.content
                    # (OpenCode's history.withParts concatenates parts + inline, so both = duplicate).
                    mdata = {"time": {"created": ts, "firstToken": ts, "streamed": ts, "completed": ts},
                             "agent": "build",
                             "model": {"id": model, "providerID": provider, "variant": "default"},
                             "content": [],
                             "finish": ("tool-calls" if msg.get("tool_calls") else "stop"),
                             "rawFinish": ("tool-calls" if msg.get("tool_calls") else "stop"), "cost": 0,
                             "tokens": {"input": msg.get("token_count") or 0, "output": 0, "reasoning": 0,
                                        "cache": {"read": 0, "write": 0}}}
                else:  # user
                    mdata = {"time": {"created": ts}, "text": content or "", "files": []}
                if mdata is not None:
                    db.execute(
                        "INSERT INTO session_message (id, session_id, type, seq, time_created, time_updated, data)"
                        " VALUES (?,?,?,?,?,?,?)",
                        (mid, sid, role, index + 1, ts, ts, json.dumps(mdata, ensure_ascii=False)),
                    )
            else:
                mdata = {"role": role, "time": {"created": ts}, "model": {"providerID": "hermes", "modelID": model}}
                db.execute(
                    "INSERT INTO message (id, session_id, time_created, time_updated, data) VALUES (?,?,?,?,?)",
                    (mid, sid, ts, ts, json.dumps(mdata, ensure_ascii=False)),
                )

        ordinal = [0]

        def add_part(part_data, ptype, call_id=None):
            if dry_run:
                return None
            if schema == "v2":
                db.execute(
                    "INSERT INTO session_part (message_id, session_id, ordinal, type, call_id, time_created, time_updated, data)"
                    " VALUES (?,?,?,?,?,?,?,?)",
                    (mid, sid, ordinal[0], ptype, call_id, ts, ts, json.dumps(part_data, ensure_ascii=False)),
                )
                pid = ordinal[0]
            else:
                pid = new_id("prt")
                db.execute(
                    "INSERT INTO part (id, message_id, session_id, time_created, time_updated, data) VALUES (?,?,?,?,?,?)",
                    (pid, mid, sid, ts, ts, json.dumps(part_data, ensure_ascii=False)),
                )
            ordinal[0] += 1
            return pid

        if content and role == "assistant":
            add_part({"type": "text", "text": content}, "text")
        if reasoning:
            add_part({"type": "reasoning", "text": reasoning, "time": {"created": ts, "completed": ts}}, "reasoning")

        for call in msg.get("tool_calls") or []:
            fn = call.get("function", {})
            call_id = call.get("call_id") or call.get("id")
            # Hermes multi-tool wrappers use function.name="tool_call" with input.calls=[{name,arguments}].
            # OpenCode's decoder expects a single tool with a real name and an arguments object.
            name = fn.get("name")
            args = parse_arguments(fn.get("arguments"))
            if name == "tool_call" and isinstance(args, dict) and args.get("calls"):
                inner = args["calls"][0]
                name = inner.get("name", name)
                args = inner.get("arguments", {})
            if schema == "v2":
                part = {"type": "tool", "id": call_id, "name": name, "executed": False,
                        "time": {"created": ts, "ran": ts, "completed": ts},
                        "state": {"status": "completed", "input": args, "content": [], "metadata": {}}}
            else:
                part = {"type": "tool", "tool": name, "callID": call_id,
                        "state": {"status": "completed", "input": args}}
            pid = add_part(part, "tool", call_id)
            if call_id:
                pending[call_id] = (mid, pid, part)

        if role == "tool" and msg.get("tool_call_id") in pending and not dry_run:
            mid2, pid2, part = pending.pop(msg["tool_call_id"])
            if schema == "v2":
                part["state"]["content"] = [{"type": "text", "text": content or ""}]
                db.execute("UPDATE session_part SET data=? WHERE message_id=? AND ordinal=?",
                           (json.dumps(part, ensure_ascii=False), mid2, pid2))
            else:
                part["state"]["output"] = content
                db.execute("UPDATE part SET data=? WHERE id=?", (json.dumps(part, ensure_ascii=False), pid2))
    if not dry_run and schema == "v2":
        # A tool call with no captured result is still running, not completed.
        # Do NOT fabricate a result: OpenCode's decoder only accepts non-empty content for completed.
        # Also REMOVE time.completed: JSON null still fails OpenCode's decoder; the key must be absent.
        db.execute(
            "UPDATE session_part SET data=json_remove(json_set(data, '$.state.status', 'running'), '$.time.completed')"
            " WHERE session_id=? AND type='tool' AND json_extract(data, '$.state.status')='completed'"
            " AND json_array_length(json_extract(data, '$.state.content'))=0", (sid,))
    if not dry_run:
        # Set the event cursor to the max seq we actually wrote (OpenCode's own import uses 1..N).
        max_seq = db.execute(
            "SELECT COALESCE(MAX(seq), 0) FROM session_message WHERE session_id=?" if schema == "v2"
            else "SELECT COALESCE(MAX(rowid), 0) FROM message WHERE session_id=?", (sid,)).fetchone()[0]
        db.execute("UPDATE event_sequence SET seq=? WHERE aggregate_id=?", (max_seq, sid))
    return sid


def snapshot(db_path: str) -> str:
    """WAL-aware snapshot to a unique file, then verify it opens and passes integrity_check."""
    target = f"{db_path}.bak-hermes-import-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    if os.path.exists(target):
        raise SystemExit(f"backup target already exists: {target}")
    src = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    dst = sqlite3.connect(target)
    try:
        src.backup(dst)
        dst.commit()
    finally:
        dst.close()
        src.close()
    check = sqlite3.connect(target)
    verdict = check.execute("PRAGMA integrity_check").fetchone()[0]
    check.close()
    if verdict != "ok":
        raise SystemExit(f"backup failed integrity_check: {verdict}")
    # Match the source db's restrictive permissions instead of the default 0644.
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass
    return target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--db", default=str(Path.home() / ".local/share/opencode/opencode.db"))
    ap.add_argument("--project-id", default="global")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true", help="confirm writing into opencode.db")
    ap.add_argument("--verify", action="store_true", help="read back each imported session after commit")
    args = ap.parse_args()
    if not args.dry_run and not args.yes:
        raise SystemExit("Refusing to write without --yes (use --dry-run to inspect first)")

    schema = detect_schema(sqlite3.connect(f"file:{args.db}?mode=ro", uri=True))
    print(f"schema: {schema}")

    backup = None
    db = None
    if not args.dry_run:
        backup = snapshot(args.db)
        print(f"backup: {backup}")
        db = sqlite3.connect(args.db)
        db.execute("PRAGMA busy_timeout=10000")
        db.execute("CREATE TABLE IF NOT EXISTS hermes_import_map (hermes_id TEXT PRIMARY KEY, ses_id TEXT)")
        schema = detect_schema(db)
    else:
        # dry-run still needs a read-only handle for the idempotency check and the version lookup.
        db = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)

    imported = []
    try:
        for line in Path(args.export).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            session = json.loads(line)
            sid = convert_session(session, args.project_id, db, schema, args.dry_run)
            if sid:
                imported.append((session["id"], sid, session.get("message_count")))
        if db:
            db.commit()
    except Exception:
        if backup and os.path.exists(backup):
            os.remove(backup)
        raise
    finally:
        if db:
            db.close()

    for hermes_id, sid, count in imported:
        print(f"{hermes_id} -> {sid} ({count} messages)")

    if args.verify and not args.dry_run:
        # Read-back check: every imported session must be readable with its messages and parts.
        check = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
        bad = []
        for hermes_id, sid, _ in imported:
            table = "session_v2" if schema == "v2" else "session"
            row = check.execute(f"SELECT id FROM {table} WHERE id=?", (sid,)).fetchone()
            if not row:
                bad.append((sid, "session missing"))
                continue
            mcount = check.execute(
                "SELECT count(*) FROM session_message WHERE session_id=?" if schema == "v2"
                else "SELECT count(*) FROM message WHERE session_id=?", (sid,)).fetchone()[0]
            if mcount == 0:
                bad.append((sid, "no messages"))
        check.close()
        if bad:
            raise SystemExit(f"verification failed for: {bad}")
        print(f"verify: {len(imported)} sessions read back OK")


if __name__ == "__main__":
    main()
