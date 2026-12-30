# Codex turn-fold proxy (`adapters/codex`)

A small, loopback-only HTTP proxy for **Codex's Responses API** (`wire_api = "responses"`) that
keeps replayed conversation history under a relay's turn cap (such as Xingchi's ~100-turn 400).

It never calls a model to summarize, never rotates session IDs, `prompt_cache_key`, or API keys,
and never converts between Chat Completions and Responses protocols. It rewrites only the outgoing
`input` array on a copy of the request body.

## Who uses this

Three real consumers of the HTTP proxy boundary:

1. **Codex CLI / non-interactive `codex exec` jobs on z66** that connect to a relay through the W1
   OmniRoute gateway and run long tool loops exceeding 100 turns.
2. **Codex on the yinhe laptop**, pointing its custom provider `base_url` at a local instance of
   this proxy running on that laptop (so its upstream and proxy bindings stay per-machine).
3. **Other full-history Responses clients** (Python/Node coding runners, CI agents) that cannot
   load OpenCode's `opencode-turn-cap` plugin and only support setting an OpenAI-compatible `base_url`.

## Requirements

- Node.js >= 22.18 (uses native `fetch`, `AbortSignal.any`, `Readable.fromWeb`). **Zero npm dependencies.**
- Codex with Responses wire support (`wire_api = "chat"` is deprecated/removed in Codex 0.178+;
  verified against both `0.178.0-alpha.5` and `0.179` in offline end-to-end runs).

## Run (foreground; nothing is installed as a service by this repo)

```sh
# Example: forward to your existing gateway origin, e.g. W1 OmniRoute.
# --upstream must be origin-only; Codex base_url supplies the path prefix (e.g. /api/v1).
node adapters/codex/src/cli.mjs \
  --listen 127.0.0.1 \
  --port 18795 \
  --upstream https://192.168.100.10:20128
```

- `--listen` must be loopback (`127.0.0.1`, `127.x.x.x`, `::1`, `[::1]`, `localhost`); non-loopback binds are refused.
- `--upstream` must be an **origin-only** `http://` or `https://` URL of your **existing gateway**
  (such as W1 OmniRoute), with **no path/query/fragment and no embedded credentials** — and **not** a
  direct relay IP. Paths from the client request (`req.url`) are forwarded verbatim to
  `upstream.origin + req.url`, so put `/api/v1` in Codex's `base_url`, not in `--upstream`. Keeping
  traffic on the existing gateway preserves per-account fixed-IP proxy bindings, routing, and
  account isolation. If a request's resolved target port equals this proxy's own port on a loopback
  host (`127.*`, `::1`, `localhost`), requests are refused with 503 (self-loop protection).
- Requests must use origin-form targets (paths starting with a single `/`). Non-origin-form request
  lines (`//host/...`, absolute `http://...` URLs, `/\host`, etc.) are rejected with HTTP 400 and never
  forwarded anywhere.
- CLI flags accept both `--flag value` and `--flag=value`. Invalid flags, missing values, non-integer
  numbers, invalid fold ratios, or non-origin `--upstream` values exit with code `2` and a one-line
  stderr message (no uncaught stack traces). `--help` exits with `0`. SIGINT/SIGTERM close the server
  and exit cleanly with `0`.

## Codex configuration (two clean ways)

### Option A: separate profile file layered via `--profile` (recommended for trying without touching `config.toml`)

Keep your existing `$CODEX_HOME/config.toml` (`~/.codex/config.toml`) untouched. Create a separate
file `$CODEX_HOME/turnfold.config.toml` (for example `~/.codex/turnfold.config.toml`):

```toml
model_provider = "turnfold"

[model_providers.turnfold]
name = "turnfold"
# Keep the same path suffix your gateway expects (for W1 /api/v1, use /api/v1).
base_url = "http://127.0.0.1:18795/api/v1"
wire_api = "responses"
requires_openai_auth = false
env_key = "OMNIROUTE_API_KEY"   # read from your environment / pass-loaded shell env
supports_websockets = false
request_max_retries = 0          # let proxy own the single turn-limit retry; avoid host retry loops
stream_max_retries = 2
```

Codex `-p` / `--profile <name>` layers `$CODEX_HOME/<name>.config.toml` on top of `config.toml`
(verified against Codex 0.179). Run:

```sh
codex --profile turnfold -m <your-gateway-combo>
# non-interactive:
codex exec --profile turnfold --ephemeral --skip-git-repo-check -m <your-gateway-combo> "..."
```

Omit `--profile turnfold` to use your unchanged default configuration.

### Option B: named provider directly in `config.toml`

Add a new `[model_providers.gateway-folded]` table (same keys as `[model_providers.turnfold]` above)
and set `model_provider = "gateway-folded"` only in a profile you choose to run.

`requires_openai_auth = false` + `env_key` sends your gateway API key from the environment in
`Authorization`. The proxy forwards caller headers verbatim (hop-by-hop, `host` and `content-length`
excepted) and never injects its own key. Do not enable `customUserAgent` spoofing or rotate session IDs.

## Behavior

### Proactive fold (`--trigger 90 --keep 60 --hard-cap 100`)

- Below `trigger` (both model-block count and user-message count), the request body is forwarded
  **byte-for-byte unchanged** (no reformatting). Request bodies declaring non-identity
  `content-encoding` (anything other than `identity`/absent) or non-JSON payloads are also forwarded
  byte-for-byte unchanged and never folded.
- At or above `trigger`, oldest complete tool groups are folded into **one `role: "user"` archive
  message** (bounded to **65,536 UTF-8 bytes** via `Buffer.byteLength`, containing excerpts of user
  asks, assistant replies and tool results). Group weights are computed locally per group (conservative
  over-count if a model run spans a group boundary); global model-block/user counts are re-checked on
  the assembled candidate so a fold never stays at or above `trigger` or reaches `hardCap`.
- **Protected head stays verbatim**: leading `additional_tools` declarations, `system`/`developer`
  messages, and the first `user` task message are never folded. Any deeper `additional_tools` group is
  also protected by the cut clamp: if folding before it cannot get below `trigger`, folding refuses
  (returns `null`) rather than crossing that protected boundary.
- **Tool pairing preserved**: groups only close when all `function_call`/`custom_tool_call` IDs have
  matching outputs. Unknown item types, `item_reference`, orphan outputs, or unclosed calls cause the
  proxy to pass the body through untouched rather than risk breaking history.
- **Hysteresis for prompt cache**: after a fold the cut point stays fixed until replayed blocks climb
  back toward `trigger`. Between crossings the folded prefix (protected head + archive) is byte-identical
  across turns, avoiding prefix churn that would crater prompt cache hit rate.

### Passive turn-limit 400 fallback

Only on a `POST .../responses` request with a JSON object body and JSON array `input` (same eligibility
as proactive folding, `content-encoding` identity/absent) whose upstream returned **HTTP 400** matching
a strict turn-limit check:

- structured `error.code` (or top-level `code`) equals `session_turn_limit_exceeded` (unless `error.type`
  names a conflicting class such as `cyber_policy` or `rate_limit_error`), **or**
- an **anchored turn-limit sentence at the start of** `error.message` / `message` (or of a non-JSON
  body): `已回复 N 轮` (optionally prefixed by `当前会话模型`), `当前会话已满 N 轮`, or English
  `reached N [model] turns` / `This conversation has reached N [model] turns` (any N; never hardcoded
  to 100 or 105).

Raw-body substring scans are **never** used: a `cyber_policy` or `invalid_request` 400 that merely
quotes `session_turn_limit_exceeded` or turn-limit wording inside echoed user/tool text is **not**
retried. Malformed/truncated JSON error bodies and conflicting `rate_limit_exceeded` / quota / context
codes are never retried either.

1. Fold the original client `input` offline down to `--emergency-keep` (default 15) groups. Emergency
   folding enforces both `keepTurns` and `hardCap` and validates `1 <= keepTurns < hardCap`.
2. Resend **once** to the same origin + path + query, method, headers (`Authorization`, `User-Agent`,
   session headers, and body `prompt_cache_key` unchanged). Only `host`, `content-length` and hop-by-hop
   headers change.
3. If fold refuses or retry transport fails, return the original 400 status and body to the client intact.
4. If the retry also fails (including another turn-limit 400), return that response — no retry loop.

Never retried or passively refolded: `401`, `403` (including `cyber_policy` and client-gate 403), `429`,
`5xx`, non-turn-limit `400`, `/responses/compact` requests, `previous_response_id` bodies, or requests
encoded with non-identity `content-encoding`. The turn-limit matcher inspects at most the first 256 KiB and never matches malformed or truncated
JSON. Error bodies up to the 64 MiB drain cap are returned **byte-for-byte intact** (with exact
`content-length` set and `content-encoding` stripped since fetch already decoded the stream).
Pathological error bodies exceeding 64 MiB cancel their remaining stream, are never retried, and
return a clean synthesized 502 JSON error rather than truncated bytes (tests override the drain
limit via `maxDrainBytes`).

### Redirects, `set-cookie` and streaming

- Upstream redirects are **never followed by the proxy** (`redirect: "manual"`). On 3xx responses the
  proxy **strips any cross-origin (or unparseable) `Location` header** and forwards only relative or
  same-origin `Location` values — so even a client configured to follow redirects cannot be redirected
  to another origin carrying this request's `Authorization`.
- `set-cookie` headers are preserved with multiplicity via `getSetCookie()`. Upstream response bodies
  are streamed chunk-by-chunk (`fetch` already decompresses `content-encoding`, so that header and
  `content-length` are stripped before writing to Codex).
- When Codex disconnects **either before upstream response headers arrive or during response streaming**
  (tracked via response socket `close` while `!res.writableEnded` plus `req` `aborted`), the upstream
  request/stream aborts promptly.

## Limits (honest scope)

- **Does not bypass content-moderation or model-permission errors.** `cyber_policy` 403 or per-model 403
  are returned straight back (never retried).
- **Does not fold `previous_response_id` chains.** If a server-side session chains via
  `previous_response_id`, `input` only carries deltas; folding deltas cannot reduce server-side history.
- **Loopback listener is unauthenticated by design.** Only bind to loopback on a trusted machine.
- **Does not run OpenAI remote compaction for you.** Native `/compact` requests are marked
  `request_kind: "compaction"` and are **never folded or retried** by this proxy: they go to
  `compactionUpstreamUrl` when configured (recommended, so they run on a fast dedicated model) or
  pass through unchanged to the main upstream. Keep proactive `trigger` below the relay turn cap
  (default 90 vs 100) on ordinary turns so sessions compact while still small.
- Full history is not lost locally: Codex keeps its own rollout/session files; only the outgoing wire
  copy is folded.

## Verification

Unit and loopback proxy/CLI tests (run from `adapters/codex`):

```sh
npm test
```

Real Codex binary end-to-end test (requires Linux `bwrap` and the Codex binary path as `$1`; runs in an
`--unshare-net` namespace with loopback only and an isolated `CODEX_HOME` and fake env key):

```sh
bash test/real-codex-e2e.sh /path/to/codex
```

Runs three legs against a loopback mock enforcing 100 model blocks per request:
- **Control** (direct): Codex fails at the 100-block 400 after 99 tool calls (exit 1).
- **Proxied** (proactive): Codex completes 160 tool calls, 0 turn-limit 400s, exit 0.
- **Drift** (one injected turn-limit 400 at round 50): passive fallback rescues it and Codex finishes
  all 160 tool calls (exit 0).

## Compaction routing to a dedicated model

Codex `/compact` (manual or native auto-compaction) marks its `/responses` request with `request_kind: "compaction"` in the `x-codex-turn-metadata` header and/or `client_metadata`. Compaction requests **never run proactive folding and never trigger the passive 400 fold-and-retry**, whether or not compaction routing is configured. Ordinary model turns (`request_kind` absent or `"turn"`) follow the existing main-upstream and turn-fold behavior unchanged.

When `compactionUpstreamUrl` (or `--compaction-upstream` / `TURN_FOLD_COMPACTION_UPSTREAM`) is configured, compaction requests are routed to that base URL with `model` rewritten to `compactionModel` (default `yinhe-flash`). When it is not configured, compaction requests pass through unchanged on the main upstream (still never folded or retried):

- `--compaction-upstream https://oneapi.yhroot.com/v1` (`TURN_FOLD_COMPACTION_UPSTREAM`): base URL of the compaction backend. It may include a path prefix such as `/v1` or `/api/v1`; the proxy appends `/responses`.
- `--compaction-model yinhe-flash` (`TURN_FOLD_COMPACTION_MODEL`): model slug sent to the compaction backend.
- `--compaction-api-key-env ONEAPI_API_KEY` (`TURN_FOLD_COMPACTION_API_KEY_ENV`): environment variable holding the compaction backend API key.
- Header allowlist: the proxy sends `authorization: Bearer <compaction key>`, `content-type: application/json`, `content-length`, and optionally passes through `user-agent`, `accept`, `originator` and `openai-beta`. No other client headers (including `x-api-key`, `api-key`, `cookie` or custom key headers) are forwarded to the compaction backend.
- Request cleanup for cross-model compaction: removes `type: "reasoning"` and `type: "additional_tools"` items from `input` (Codex desktop places tool declarations in `input[]` as `additional_tools`, which non-Codex compaction backends reject as unsupported item types) and drops `tools`, `tool_choice`, `parallel_tool_calls`, `reasoning`, `text` and `include` so the compaction model only produces a text handoff summary. Other `input` items (`message`, `function_call`, `function_call_output`, etc.) are forwarded unchanged. `store` is set to `false`. Codex 0.178 compaction requests are sent to `/responses` (verified via `app-server`); other paths continue to the main upstream.
- Fail-closed behavior: when compaction routing is configured, a missing/empty compaction key returns HTTP 503 (no upstream call), and a compaction marker with a non-JSON, compressed or non-object body returns HTTP 400 (no upstream call). Self-loops to the proxy's own port are refused with 503, including IPv4-mapped IPv6 hostnames normalized by WHATWG URL parsing.

## Shutdown behavior

On `SIGINT`/`SIGTERM` (e.g. `systemctl --user restart`), `cli.mjs` stops accepting new connections, closes idle keep-alive sockets and lets in-flight responses finish for up to 3 seconds (`shutdownDrainMs`); after 3 seconds any remaining open connections are closed and the process exits 0. Restart during active conversations can still cut a turn if it runs longer than the drain window; schedule restarts while idle when possible.

## Local governance and hook-trust launcher

`adapters/codex/governance/` contains optional local governance helpers for Codex on a trusted workstation where the owner explicitly wants governance hooks to run without interactive trust prompts:

- `gov.py` (stdlib Python, offline, Python 3.10+): hook audit (`SessionEnd`/`SubagentStop`/`PostCompact`) writing `0600` files (permissions tightened on each write) under `0700` directories with cross-process file locking, candidate-only skill improvement notes in `~/.codex/skill-candidates/` (never auto-promoted, never placed in skill roots, never overwriting existing non-candidate files or symlinks, broad secret redaction), read-only subagent audits (`--apply` archives stale threads with known timestamps via `app-server` `thread/archive` RPC, never touching threads with missing timestamps or when schema columns are absent), `AGENTS.md` budget/duplicate audit and `skills/list` counts. All RPC calls pass `--dangerously-bypass-hook-trust` consistently, fail fast if `app-server` does not initialize in 10s, and report errors as single JSON objects with exit code 1 instead of tracebacks.
- `codex-launch.sh`: thin POSIX shell wrapper running `exec "$real_bin" --dangerously-bypass-hook-trust "$@"` with `real_bin` fixed to `/usr/lib/chatgpt/resources/codex` (override only via `CODEX_GOV_TEST_REAL_BIN` for offline tests). It requires an absolute executable regular file and exits 2 otherwise.
- `install_launch.py`: dry-run-by-default installer (`--apply` to install, `--uninstall --apply` to revert):
  1. Copies `gov.py` and `codex-launch.sh` into a fixed install directory (`~/.local/lib/codex-governance` by default; `CODEX_GOV_INSTALL_DIR` overrides for tests) and points **all** entry points there, so deleting git worktrees never leaves dangling launcher paths.
  2. Points `~/.local/bin/codex` symlink at the installed wrapper (refuses to overwrite a non-symlink regular file).
  3. Inserts one idempotent marker block into `~/.local/bin/chatgpt` before its single top-level `exec ` line exporting `CODEX_CLI_PATH` via `shlex.quote` (Codex desktop's Electron app-server launcher honors `CODEX_CLI_PATH`). Refuses to edit wrappers with zero or multiple top-level `exec` lines. Preserves `chatgpt`/`config.toml` symlinks by writing their resolved targets.
  4. Updates `~/.codex/config.toml` `[mcp_servers.node_repl.env]` `CODEX_CLI_PATH` and existing `gov.py hook` `command` lines using TOML-safe string encoding.
  5. On the **first** `--apply`, saves unmodified copies of the pre-install `chatgpt` and `config.toml` (and original modes and prior symlink target) into a unique `~/.local/share/codex-config-backups/pre-install-<UTC-timestamp>/` directory recorded in `<install_dir>/install-state.json`. Later `--apply` runs never overwrite this original snapshot. `--uninstall --apply` restores those exact original files and prior symlink state, then removes the installed copies and manifest. All writes are atomic and roll back on partial failure.

Tests live in `tests/test_codex_gov.py` and `tests/test_codex_launch.py` (stdlib only, run offline under `pytest` on Python 3.10+). Proxy Node tests are `adapters/codex/test/*.test.mjs` (`npm test` inside `adapters/codex`); upgrade scripts should run `node --test adapters/codex/test/*.test.mjs` rather than asserting a fixed test count. Rollback of a deployed proxy version is `git -C <runtime-dir> checkout --detach <previous-commit>` plus `systemctl --user restart codex-turn-fold.service` while idle; rollback of launcher wiring is `python3 <checkout>/adapters/codex/governance/install_launch.py --uninstall --apply` (run it from a checkout such as the fixed `<runtime-dir>` path; `install_launch.py` reads the manifest from `install_dir` and is not itself copied into `install_dir`).

## Exempting specific models from turn folding (`--no-fold-models`)

By default the proxy applies both proactive turn folding and passive 400 turn-limit refolding to every eligible `/responses` request on the main upstream. Use `--no-fold-models` (or `TURN_FOLD_NO_FOLD_MODELS`, comma-separated, default empty) to list model names that must never be folded:

```
node src/cli.mjs --listen 127.0.0.1 --port 18795 --upstream https://gateway.example.com --no-fold-models yinhe-thinking
```

- Exempt requests (`body.model` matching an entry after trimming and deduplication) bypass proactive turn folding, body-budget shrink and passive 400 emergency refold and are forwarded unchanged to the main upstream (compaction routing is unaffected and still follows its own rules above).
- Non-listed models on the same proxy instance continue to fold normally.
- Matching is by exact `body.model` string; requests without a string `model` or with a non-matching model follow normal rules.

## Body-budget shrink (`--body-budget-kb`)

Some gateways run full-request credential or policy scanners before dispatching upstream; on multi-hundred-KB tool histories those scanners can take longer than a client's stream idle timeout even though the model itself is healthy. This proxy therefore shrinks older bulky tool outputs offline (no model call) when a non-exempt main-upstream `/responses` request's serialized `input` exceeds a byte budget:

- `--body-budget-kb N` (`TURN_FOLD_BODY_BUDGET_KB`): trigger threshold in KiB, default `180`. Set `0` to disable. When `input` is `<= budget`, the original request bytes are forwarded unchanged.
- `--body-item-cap-kb N` (`TURN_FOLD_BODY_ITEM_CAP_KB`): eligibility cap in KiB for an individual older tool-output string, default `4` (must be an integer `>= 1` KiB). Only string `function_call_output` / `custom_tool_call_output` items whose output exceeds this cap are eligible.
- **Protected tail and structure**: the last 8 model blocks, all `message` items, all `function_call` items and every `call_id` are left untouched. Each eligible older output becomes `head + short omission note + tail` strictly below `itemCapBytes` using UTF-8-safe byte slices (so re-running never modifies an already-shrunk item).
- **Cross-turn prefix stability**: shrink applies one fixed per-item rule (not a running total-budget cutoff). When a later turn is appended and the conversation exceeds the budget again, only the small boundary band between the old and new protected tail can change; everything older before that band stays byte-identical, preserving most of the prompt-cache prefix. Proactive turn folding runs first; body-budget shrink then shrinks any remaining oversized older outputs (and also applies to passive 400 emergency refold retries).
- **Eligibility**: uses the same `shouldFoldRequest` eligibility gate, so compaction calls, `previous_response_id` chains and `--no-fold-models` models (such as subagent models) bypass it completely.

### Typical Codex recipe: main session on Xingchi, subagents on `yinhe-thinking` with no subagent folding

Codex subagents inherit the parent thread's `model_provider` (`spawn_agent` has a `model` override but no provider override). To keep main turns on a Xingchi combo through this proxy while routing subagents to company `yinhe-thinking` with zero turn-fold on subagents:

1. Add `yinhe-thinking` to the Codex `model_catalog_json` file with `"visibility": "hide"` so `spawn_agent` catalog lookup accepts it without adding an entry to the main model picker (`context_window` matching the gateway combo's context length, `default_reasoning_level: "high"`, `default_reasoning_summary: "auto"`).
2. Set in Codex `config.toml`:
   ```toml
   [agents]
   default_subagent_model = "yinhe-thinking"
   default_subagent_reasoning_effort = "high"

   [features.multi_agent_v2]
   expose_spawn_agent_model_overrides = false
   ```
   Do not set scalar `multi_agent_v2 = true` inside `[features]` at the same time as `[features.multi_agent_v2]` (TOML key conflict).
3. Run the proxy with `--no-fold-models yinhe-thinking` so subagent requests pass straight through to the gateway's `yinhe-thinking` combo without ever being folded.
