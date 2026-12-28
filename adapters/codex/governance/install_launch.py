#!/usr/bin/env python3
"""Install and wire Codex governance launchers into a fixed stable directory.

Dry-run by default; pass --apply to write changes and --uninstall to revert them.

Behavior:
- Copies gov.py and codex-launch.sh from this checkout into a fixed install
  directory (~/.local/lib/codex-governance by default, CODEX_GOV_INSTALL_DIR for
  tests), so every entry point points to permanent paths that do not disappear
  when git worktrees are deleted.
- Symlink ~/.local/bin/codex -> installed codex-launch.sh (refuses to overwrite a
  non-symlink regular file).
- Updates ~/.local/bin/chatgpt with one idempotent marker block exporting
  CODEX_CLI_PATH via shlex.quote (Codex desktop Electron honors CODEX_CLI_PATH).
- Updates ~/.codex/config.toml [mcp_servers.node_repl.env] CODEX_CLI_PATH and
  existing gov.py hook commands using valid TOML string escaping. Follows symlinks
  on chatgpt/config.toml so dotfiles symlinks are preserved.
- On first --apply, snapshots pre-install files into a unique backup directory
  recorded in <install_dir>/install-state.json; later --apply runs never overwrite
  that original snapshot. --uninstall --apply restores those exact files.
"""
import argparse
import json
import os
import re
import secrets
import shlex
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

BEGIN_MARK = "# >>> codex-hook-launch (managed by install_launch.py) >>>"
END_MARK = "# <<< codex-hook-launch <<<"
TOML_VAL_RE = r'("(?:\\.|[^"\\])*"|\'[^\']*\')'
SECTION_RE = re.compile(r"^\s*(\[\[?[^\[\]]+\]\]?)\s*(?:#.*)?$")


def user_home():
    raw = os.environ.get("CODEX_GOV_USER_HOME")
    return Path(raw).resolve() if raw else Path.home()


def codex_home():
    raw = os.environ.get("CODEX_GOV_CODEX_HOME")
    return Path(raw).resolve() if raw else user_home() / ".codex"


def install_dir():
    raw = os.environ.get("CODEX_GOV_INSTALL_DIR")
    return Path(raw).resolve() if raw else user_home() / ".local/lib/codex-governance"


def backup_root():
    raw = os.environ.get("CODEX_GOV_BACKUP_DIR")
    return Path(raw).resolve() if raw else user_home() / ".local/share/codex-config-backups"


def _check_path_chars(s):
    for ch in s:
        if ord(ch) < 32 or ord(ch) == 127:
            raise ValueError("path contains control characters")
    return s


def _toml_str(s):
    return json.dumps(_check_path_chars(s), ensure_ascii=True)


def _parse_toml_str(token):
    t = token.strip()
    try:
        if t.startswith('"'):
            v = json.loads(t)
            return v if isinstance(v, str) else None
        if t.startswith("'"):
            return t[1:-1]
    except Exception:
        return None
    return None


def paths():
    src_dir = Path(__file__).resolve().parent
    idir = install_dir()
    home = user_home()
    wrapper = idir / "codex-launch.sh"
    _check_path_chars(str(wrapper))
    _check_path_chars(str(idir / "gov.py"))
    return {
        "src_gov": src_dir / "gov.py",
        "src_wrapper": src_dir / "codex-launch.sh",
        "install_dir": idir,
        "installed_gov": idir / "gov.py",
        "wrapper": wrapper,
        "manifest": idir / "install-state.json",
        "local_bin": home / ".local/bin",
        "codex_link": home / ".local/bin/codex",
        "chatgpt_launcher": home / ".local/bin/chatgpt",
        "config_toml": codex_home() / "config.toml",
    }


def _write_fd_text(fd, text, mode):
    try:
        f = os.fdopen(fd, "w", encoding="utf-8")
    except Exception:
        os.close(fd)
        raise
    with f:
        os.fchmod(f.fileno(), mode)
        f.write(text)


def atomic_write(path, text, mode=0o600):
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=str(path.parent))
    try:
        _write_fd_text(fd, text, mode)
        os.replace(tmp, str(path))
    finally:
        if os.path.lexists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def render_chatgpt_block(wrapper):
    w = _check_path_chars(str(wrapper))
    return (
        BEGIN_MARK + "\n\n"
        f"export CODEX_CLI_PATH={shlex.quote(w)}\n"
        + END_MARK + "\n"
    )


def update_chatgpt_text(text, wrapper, uninstall=False):
    out = []
    inside = False
    for ln in text.splitlines(True):
        bare = ln.rstrip("\r\n")
        if bare == BEGIN_MARK:
            if inside:
                raise RuntimeError("chatgpt wrapper has nested marker blocks")
            inside = True
            continue
        if inside and bare == END_MARK:
            inside = False
            continue
        if inside:
            continue
        out.append(ln)
    if inside:
        raise RuntimeError("chatgpt wrapper has unterminated marker block")

    if uninstall:
        return "".join(out)

    exec_indices = [i for i, ln in enumerate(out) if re.match(r"^exec\s+\S", ln.rstrip("\r\n"))]
    if len(exec_indices) != 1:
        raise RuntimeError(
            f"chatgpt wrapper must have exactly 1 top-level `exec ` line, found {len(exec_indices)}"
        )
    idx = exec_indices[0]
    return "".join(out[:idx] + [render_chatgpt_block(wrapper)] + out[idx:])


def _replace_config_line(ln, key, new_value_str):
    eol = "\r\n" if ln.endswith("\r\n") else "\n"
    m = re.match(rf"^(\s*){re.escape(key)}\s*=\s*{TOML_VAL_RE}(\s*(?:#.*)?)$", ln.rstrip("\r\n"))
    if not m:
        return None
    indent, _, suffix = m.group(1), m.group(2), m.group(3)
    return f"{indent}{key} = {new_value_str}{suffix}{eol}"


def update_config_text(text, wrapper, gov_py, uninstall=False):
    lines = text.splitlines(True)
    out = []
    section = None
    seen_cli_path_in_env = False
    new_cli_line = f"CODEX_CLI_PATH = {_toml_str(str(wrapper))}\n"
    changed_kinds = []

    def flush_env_missing_if_needed():
        if not uninstall and section == "[mcp_servers.node_repl.env]" and not seen_cli_path_in_env:
            out.append(new_cli_line)
            changed_kinds.append("codex_cli_path_added")

    for ln in lines:
        stripped = ln.rstrip("\r\n").strip()
        m_sec = SECTION_RE.match(ln.rstrip("\r\n"))
        if m_sec:
            flush_env_missing_if_needed()
            section = m_sec.group(1)
            seen_cli_path_in_env = False
        if section == "[mcp_servers.node_repl.env]" and not uninstall:
            rep = _replace_config_line(ln, "CODEX_CLI_PATH", _toml_str(str(wrapper)))
            if rep is not None:
                seen_cli_path_in_env = True
                out.append(rep)
                changed_kinds.append("codex_cli_path")
                continue

        if section and (section.startswith("[[hooks.") or section.startswith("[hooks")):
            m_cmd = re.match(rf"^(\s*command\s*=\s*)({TOML_VAL_RE})(\s*(?:#.*)?)$", ln.rstrip("\r\n"))
            if m_cmd:
                val = _parse_toml_str(m_cmd.group(2))
                if val and _is_gov_hook_cmd(val):
                    cmd_sh = "python3 " + shlex.quote(str(gov_py)) + " hook"
                    rep = _replace_config_line(ln, "command", _toml_str(cmd_sh))
                    out.append(rep)
                    changed_kinds.append("hook_cmd")
                    continue
        out.append(ln)

    flush_env_missing_if_needed()
    return "".join(out), sorted(set(changed_kinds))


def _is_gov_hook_cmd(val):
    try:
        toks = shlex.split(val, posix=True)
    except ValueError:
        return False
    return (
        len(toks) == 3
        and toks[0] in ("python3", "python")
        and toks[1].endswith("gov.py")
        and toks[2] == "hook"
    )


def _update_symlink(link_path, target):
    tmp_link = link_path.with_name(f".{link_path.name}.{secrets.token_hex(8)}.tmp")
    try:
        os.symlink(str(target), str(tmp_link))
        os.replace(str(tmp_link), str(link_path))
    finally:
        if os.path.lexists(tmp_link):
            try:
                os.unlink(tmp_link)
            except OSError:
                pass


def _read_exact_text(path):
    return Path(path).read_bytes().decode("utf-8")


def _file_info(path):
    info = {"exists": path.exists(), "mode": 0o600, "text": None}
    if info["exists"]:
        st = path.stat()
        info["mode"] = st.st_mode & 0o777
        info["text"] = _read_exact_text(path)
    return info


def _restore_file(real_path, info):
    if info["exists"]:
        atomic_write(real_path, info["text"], mode=info["mode"])
    elif os.path.lexists(str(real_path)):
        os.unlink(str(real_path))


def _manifest_state(p):
    mp = p["manifest"]
    if mp.exists():
        data = json.loads(mp.read_text(encoding="utf-8"))
        if data.get("version") != 1:
            raise RuntimeError("unsupported install-state.json version")
        return data
    return None


def run(uninstall=False, apply=False):
    p = paths()
    wrapper = p["wrapper"]
    if not p["src_wrapper"].exists() or not p["src_gov"].exists():
        raise RuntimeError("source gov.py and codex-launch.sh must be alongside install_launch.py")

    wrapper_real = str(p["wrapper"].resolve())
    result = {"mode": "apply" if apply else "dry-run", "uninstall": uninstall, "actions": [], "errors": []}
    cl = p["codex_link"]

    cg = p["chatgpt_launcher"]
    cfg = p["config_toml"]
    cg_info = _file_info(cg) if cg.is_file() else {"exists": False, "mode": 0o755, "text": None}
    cfg_info = _file_info(cfg) if cfg.is_file() else {"exists": False, "mode": 0o600, "text": None}

    # Plan symlink action
    link_mode = "none"
    link_target = None
    prev_symlink = os.readlink(str(cl)) if cl.is_symlink() else None
    manifest = _manifest_state(p)

    if uninstall:
        if manifest is not None:
            if manifest.get("had_codex_symlink") and manifest.get("previous_codex_target"):
                link_mode, link_target = "set", manifest["previous_codex_target"]
                result["actions"].append("restore previous codex symlink target")
            elif cl.is_symlink() and os.path.realpath(str(cl)) == wrapper_real:
                link_mode = "remove"
                result["actions"].append("remove installed codex symlink")
        else:
            if cl.is_symlink() and os.path.realpath(str(cl)) == wrapper_real:
                link_mode = "remove"
                result["actions"].append("remove installed codex symlink")
            elif cl.is_symlink():
                result["actions"].append("keep unrelated codex symlink")
        if cl.exists() and not cl.is_symlink() and link_mode != "none":
            result["errors"].append(f"refusing to remove non-symlink {cl}")
    else:
        if cl.is_symlink():
            if os.path.realpath(str(cl)) == wrapper_real:
                result["actions"].append(f"symlink already correct {cl}")
            else:
                link_mode = "set"
                result["actions"].append(f"retarget symlink {cl}")
        elif cl.exists():
            result["errors"].append(f"refusing to overwrite non-symlink file {cl}")
        else:
            link_mode = "set"
            result["actions"].append(f"create symlink {cl} -> {wrapper_real}")

    # Plan chatgpt and config text changes
    new_cg_text = None
    cg_real = Path(os.path.realpath(str(cg)))
    if cg_info["exists"] and (not uninstall or manifest is None):
        try:
            new_cg_text = update_chatgpt_text(cg_info["text"], wrapper, uninstall=uninstall)
        except Exception as e:
            result["errors"].append(f"{cg}: {e}")
        if not uninstall and new_cg_text is not None and new_cg_text != cg_info["text"]:
            result["actions"].append("update chatgpt wrapper marker block")

    new_cfg_text = None
    cfg_real = Path(os.path.realpath(str(cfg)))
    if cfg_info["exists"]:
        new_cfg_text, kinds = update_config_text(
            cfg_info["text"], wrapper, p["installed_gov"], uninstall=uninstall,
        )
        if not uninstall and new_cfg_text != cfg_info["text"]:
            result["actions"].append(f"update config.toml ({', '.join(kinds)})")

    if result["errors"]:
        return result

    if not apply:
        return result

    try:
        if uninstall:
            if manifest is not None:
                bd = Path(manifest["backup_dir"])
                if manifest.get("had_chatgpt"):
                    btxt = _read_exact_text(bd / "chatgpt")
                    atomic_write(cg_real, btxt, mode=manifest.get("chatgpt_mode", 0o755))
                elif cg_real.exists():
                    cg_real.unlink()
                if manifest.get("had_config"):
                    cftxt = _read_exact_text(bd / "config.toml")
                    atomic_write(cfg_real, cftxt, mode=manifest.get("config_mode", 0o600))
                elif cfg_real.exists():
                    cfg_real.unlink()
            elif new_cg_text is not None and new_cg_text != cg_info["text"]:
                atomic_write(cg_real, new_cg_text, mode=cg_info["mode"])

            if link_mode == "set":
                _update_symlink(cl, link_target)
            elif link_mode == "remove" and cl.is_symlink():
                cl.unlink()

            if manifest is not None:
                for f in (p["installed_gov"], p["wrapper"], p["manifest"]):
                    if f.is_file():
                        f.unlink()
                try:
                    p["install_dir"].rmdir()
                except OSError:
                    pass
            return result

        # Install path
        idir = p["install_dir"]
        idir.mkdir(parents=True, exist_ok=True)
        os.chmod(str(idir), 0o755)
        p["local_bin"].mkdir(parents=True, exist_ok=True)

        if manifest is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            bd = backup_root() / f"pre-install-{stamp}"
            bd.mkdir(parents=True, exist_ok=False)
            if cg_info["exists"]:
                shutil.copy2(str(cg_real), str(bd / "chatgpt"))
            if cfg_info["exists"]:
                shutil.copy2(str(cfg_real), str(bd / "config.toml"))
            manifest = {
                "version": 1,
                "backup_dir": str(bd),
                "had_chatgpt": cg_info["exists"],
                "had_config": cfg_info["exists"],
                "chatgpt_mode": cg_info["mode"],
                "config_mode": cfg_info["mode"],
                "had_codex_symlink": cl.is_symlink(),
                "previous_codex_target": prev_symlink,
            }

        orig_cl_state = {"is_link": cl.is_symlink(), "target": prev_symlink}
        try:
            atomic_write(p["installed_gov"], _read_exact_text(p["src_gov"]), mode=0o755)
            atomic_write(p["wrapper"], _read_exact_text(p["src_wrapper"]), mode=0o755)
            atomic_write(p["manifest"], json.dumps(manifest, indent=2) + "\n", mode=0o600)

            if link_mode == "set":
                _update_symlink(cl, str(wrapper.resolve()))
            if new_cg_text is not None and new_cg_text != cg_info["text"]:
                atomic_write(cg_real, new_cg_text, mode=cg_info["mode"])
            if new_cfg_text is not None and new_cfg_text != cfg_info["text"]:
                atomic_write(cfg_real, new_cfg_text, mode=cfg_info["mode"])
        except Exception as apply_err:
            # Roll back each item independently so one failing restore cannot skip the others.
            rollback_errs = []

            def _rb(label, fn):
                try:
                    fn()
                except Exception as rexc:
                    rollback_errs.append(f"{label}: {rexc}")

            _rb("restore chatgpt", lambda: _restore_file(cg_real, cg_info))
            _rb("restore config.toml", lambda: _restore_file(cfg_real, cfg_info))

            def _rb_link():
                if orig_cl_state["is_link"] and orig_cl_state["target"]:
                    _update_symlink(cl, orig_cl_state["target"])
                elif not orig_cl_state["is_link"] and cl.is_symlink():
                    cl.unlink()

            _rb("restore codex symlink", _rb_link)
            msg = f"apply failed: {apply_err}"
            if rollback_errs:
                msg += "; rollback errors: " + "; ".join(rollback_errs)
            result["errors"].append(msg)
            return result
        return result
    except Exception as e:
        result["errors"].append(f"apply failed: {e}")
        return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true", help="write changes (default is dry-run)")
    ap.add_argument("--uninstall", action="store_true", help="restore pre-install state")
    args = ap.parse_args(argv)
    try:
        res = run(uninstall=args.uninstall, apply=args.apply)
    except Exception as e:
        print(json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False))
        return 2
    res["ok"] = len(res["errors"]) == 0
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
