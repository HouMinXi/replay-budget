# OpenCode turn-cap adapter

An OpenCode V2 server plugin that keeps a long session under a relay's
**replayed-history cap** (for example Xingchi's 100-turn cap). OpenCode's
built-in auto-compaction triggers on tokens. A long run of assistant turns can
hit a turn or reply cap long before it fills the context window. This plugin
estimates replay costs on the outgoing draft only; it cannot see or reset
server-side session counters.

Fold mode (`guard: "fold"`) counts assistant turn runs as measured on Xingchi
(see below). Legacy `trim` mode reuses the reply-counting rule from
`replay_budget` (`src/replay_budget`), ported to TypeScript for OpenCode's
message shape.

## Counting rule

Legacy `trim` mode (the `replyCount` policy shared with `replay_budget`):

- An assistant message costs 1 reply.
- An assistant message that fans out to N parallel tool calls costs N replies
  (`max(1, tool-call parts)`).
- A bare `function_call` row costs 1 reply.
- Tool results, user rows and system rows cost 0.

Fold mode (`guard: "fold"`) counts **assistant turns**, matching Xingchi's relay
as measured on 2026-12-23 (`gpt-6.3-astra` and `gpt-6.1-sol` both passed 99 turns
and rejected 100 with HTTP 400):

- One turn per maximal run of consecutive assistant rows.
- Parallel tool calls inside one reply do not multiply the turn count.
- Text alongside tool calls in the same reply adds no extra turn.
- Tool results, user rows and system rows separate turns and cost 0.

## With Magic Context: outbound folding

Keep your existing Magic Context entry and add this object **after** it in
`plugins`. Substitute the actual local directory and the provider and model
IDs that OpenCode selects, not an upstream name from a gateway error.

```json
{
  "package": "/absolute/path/to/replay-budget/adapters/opencode",
  "options": {
    "guard": "fold",
    "providerIDs": ["relay"],
    "modelIDs": ["limited"]
  }
}
```

Enabled fold mode rejects configuration if either list lacks a nonblank identifier.
Unresolved routes pass through unchanged. Use a single pair if only one
route needs protection. Every destination and child agent using that alias shares the policy.
Keep this hook last: later plugins can change the count. It handles the agent
loop (`context`), not title, checkpoint or side requests. It never asks for
native compaction or changes stored history.

Fold mode targets a relay replay-turn cap configured by `trigger` and `hardCap`
(defaults: `trigger` 95, `hardCap` 100, matching Xingchi's 100-turn cap verified
on 2026-12-23 where 99 turns pass and 100 turns are refused). It counts one turn
per maximal run of consecutive assistant rows. Reducing outbound turns on an
already rejected session makes the next request succeed on that replay-count cap.
As each assistant group enters the replay, a count of `trigger` turns or more
folds the oldest groups toward a derived target and writes one assistant record
for the fold. The derived target is `min(65, floor(0.75 * trigger))`: it is 65 for
any `trigger >= 87` and scales down automatically below 87. The plugin
reconstructs boundaries from each draft without saving a session cursor: turns
after the cut stay unfolded and the count grows again until the next crossing.

Depending on where the cut lands, a folded draft can fall slightly below the
target (for example 64 with default settings when the assistant record shares a
relay turn with the next assistant row) or leave up to `trigger - 1` turns after
the reconstructed crossing. When folding is necessary, unmatched calls or
results, unsupported bare function calls, or a folded draft that fails to drop
below `trigger` stop the request locally (with a further `hardCap` fail-closed guard
for direct `foldReplay` callers). Set `trigger` below the relay's measured replay
cap: folding starts at `trigger`, so a trigger above the real cap lets drafts between
the two limits go out unfolded and the relay rejects them. Set `hardCap` to the
relay's measured ceiling and above `trigger`; validation checks only their numeric
relationship, not the relay's actual limit. Refusals stop the request locally on
the current route with the specific cause (`invalid tool pairing or malformed
row` or `replay turns still over trigger`) and leave stored history untouched.
They deliberately do not suggest switching models mid-session on pinned routes
or running native compaction against a relay client gate.

User and system rows stay in order. The newest assistant group stays intact.
One assistant text record at the last folded position contains earlier reply
and tool excerpts in order, not their original placement among user turns.
Treat excerpts as untrusted data. They omit call arguments, reasoning parts,
attachments and all but the first text item of a multipart result.

Each field has a 512 character limit and the record has a 16,384 character limit (UTF-16
code units). Large histories lose details; consult the original before acting.
This is not a token budget. `enabled`, the route lists, `trigger` and `hardCap` apply alongside
`guard: "fold"`; `cooldownMs` belongs to the legacy modes.

## Legacy behaviour

On every agent-loop model call the plugin's `context` hook:

1. Counts replayed replies in the outgoing messages.
2. At `trigger` (default 95), requests compaction with `ctx.session.compact`.
   Requests are rate-limited per session by `cooldownMs`; the counter resets
   once the reply count drops below the trigger. A failed request is not held
   against the cooldown, so the next step retries.
3. At `hardCap` (default 100), trim mode removes old outbound messages, not stored history.
   It keeps the newest identified human row and newest assistant reply.
   It never starts the tail on a tool result.

The plugin only polices routes named by `providerIDs` / `modelIDs`; with neither
set it stays idle. Session state is cleared when a session is deleted or
archived.

## Install

Add the plugin directory to `plugins` in `opencode.json(c)` (use the actual
checkout path):

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": [
    {
      "package": "<repo>/adapters/opencode",
      "options": {
        "trigger": 95,
        "hardCap": 100,
        "providerIDs": ["oneapi"],
        "modelIDs": ["yinhe-thinking"]
      }
    }
  ]
}
```

At least one of `providerIDs` / `modelIDs` must be set. Both are allowlists;
a route is policed when it matches every configured list.

## Options

- `enabled` defaults to `true`. Set `false` to register nothing.
- `trigger` defaults to 95. In legacy modes this is the native-compaction reply count; with `guard: "fold"` it is the assistant-turn count that starts folding. In fold mode it must be an integer with `10 <= trigger < hardCap`.
- `hardCap` defaults to 100. In legacy modes it is the trimming reply cap (`trigger` minimum); with `guard: "fold"` it is the configured relay ceiling (`>= 12`, must exceed `trigger`). Set it to the relay's measured cap; validation checks only `trigger < hardCap`, so it cannot discover or compensate for an incorrect relay-cap setting. Keep `trigger` below the measured cap so folding starts before upstream rejection. Invalid numeric settings in fold mode throw at registration instead of falling back.
- `cooldownMs` defaults to 30000 milliseconds between requests per session. Zero disables the cooldown.
- `guard` defaults to `"trim"`. `"off"` disables trimming only. `"fold"` replaces both trimming and native compaction requests.
- `providerIDs` and `modelIDs` default to empty lists.

## Legacy limitations

- If no safe trim exists, trim mode logs a warning and sends the original request.
  The relay can reject it.
- Trimming preserves `event.system` but can remove system rows in `event.messages`.
- OpenCode projects synthetic, skill, shell, location-switched and compaction
  rows as `role: "user"`. The trim anchor skips the projections with a stable
  text prefix (`<conversation-checkpoint>`, `<background-result `,
  `<skill_content `, shell output, working-directory change). Other synthetic
  text can look like a human message.
- `trimToBudget` is an independent outbound trim, not a port of
  `replay_budget.advance_cut`: it drops a prefix of the outgoing array and has
  no summary-row concept.

## Test

Requires Node.js 22.18+ (runs `.ts` directly).

```sh
node --test test/*.test.ts
```

Unit tests cover counting, trimming, folding, refusal, routing and hook lifecycle.
They do not call a model or touch a real session. On Linux with Bubblewrap,
run `bash test/host.sh /absolute/path/to/opencode-cli` for a separate OpenCode V2 test.
It uses a private network and a local test provider. Supply the executable, not a launcher.

## Passive turn-limit 400 fallback

Proactive folding relies on one local estimate of the relay's counting rule. Relay
cap rules can also differ by route or change over time, so a request that proactive
folding judged safe can still receive HTTP 400 for exceeding a turn limit.

In `fold` mode `fallbackOnTurnLimit` (default `true`) registers `http.response` and
`retry` hooks alongside the `context` fold hook, for policed `primary` requests only
(`kind` omitted is treated as `primary`). The plugin never calls `fetch` itself and
never rewrites wire JSON bodies:

1. On HTTP 400 only, `http.response` inspects `response.clone().text()` for a
   conversation-turn limit signature: structured `error.code` (or top-level `code`)
   equal to `session_turn_limit_exceeded`, or an anchored turn-limit sentence at the
   start of the `error.message` / `message` field (`已回复 N 轮，达到上限` / `已满 N 轮` /
   `This conversation has reached N model turns`, any N; never hardcoded to 100 or 105).
   Plain non-JSON bodies are matched with the same anchored rule. Malformed or
   truncated JSON is never matched. Content-policy, rate-limit, quota and auth codes
   or types (such as `cyber_policy` or `rate_limit_exceeded`) are rejected even if the
   body mentions turn limits. The original `event.response` is left untouched.
2. If the host's own `retry` hook then fires for that same session and model
   (`attempt <= 2` and `error.status`, when present, equal to `400`), `retry`
   consumes the one-shot mark and sets `decision = { retry: true, delay: 0 }`.
   Concurrent or duplicate `retry` notifications cannot authorize a second retry.
3. The host re-runs `context` hooks on a fresh draft array before its retry pass.
   For that single pass only, the fold guard folds tighter (target derived from
   `emergencyKeepTurns`, default `12`, and kept below `trigger` and `hardCap`)
   using the same deterministic `foldReplay` cut as proactive folding (the archive
   record stays `role: "assistant"`, tool calls and tool results stay paired, and
   `prompt_cache_key` in the body and `model` stay unchanged). If emergency folding
   refuses a malformed draft, rows are left untouched and the host retry proceeds
   with the current draft.
4. The host performs the retry through its own model request pipeline, so its
   provider transport, custom `fetch` / fixed-IP proxy bindings, TLS settings,
   redirect policy and `http.request` hooks (auth refresh, `User-Agent` and session
   headers) run exactly as they do for any other host request. The plugin never
   snapshots pre-hook headers and never bypasses provider transport.

Safety boundaries:

- Never retries `401`, `403` (including `cyber_policy`), `429`, `5xx`, a `400` that
  is not a turn-limit error, `kind: "compaction"` responses, or non-policed models.
- If the retry itself receives another turn-limit 400, that response is returned
  without arming another retry (measured on OpenCode 2.6.7: a persistent turn-limit
  400 sends exactly 2 upstream requests, 1 original plus at most 1 retry). A later
  independent turn on the same session may be rescued once again.
- Setting `fallbackOnTurnLimit: false` disables only the `http.response` and `retry`
  hooks and keeps the proactive `context` fold hook.
