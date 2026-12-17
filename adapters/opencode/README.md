# OpenCode turn-cap adapter

An OpenCode V2 server plugin that keeps a long session under a relay's
**replayed-reply cap** (for example Xingchi's 100 assistant replies). OpenCode's
built-in auto-compaction triggers on tokens, which can stay far below the
window while the reply count hits the cap; this plugin counts replies the way
the relay does and compacts before the cap.

It reuses the counting rule from `replay_budget` (`src/replay_budget`), ported
to TypeScript for OpenCode's message shape.

## Counting rule

- An assistant message costs 1 reply.
- An assistant message that fans out to N parallel tool calls costs N replies
  (`max(1, tool-call parts)`).
- A bare `function_call` row costs 1 reply.
- Tool results, user rows and system rows cost 0.

## Behaviour

On every agent-loop model call the plugin's `context` hook:

1. Counts replayed replies in the outgoing messages.
2. At `trigger` (default 95), requests compaction with `ctx.session.compact`.
   Requests are rate-limited per session by `cooldownMs`; the counter resets
   once the reply count drops below the trigger. A failed request is not held
   against the cooldown, so the next step retries.
3. At `hardCap` (default 100), if compaction has not reduced the count yet,
   trims the oldest outbound messages so the request still fits. Only the
   outgoing request is changed; persisted history is untouched. A trim never
   drops the newest human user row or the newest assistant reply, and never
   starts the tail on a tool result. If no safe trim exists, the request is
   left unchanged and a warning is logged.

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

| Option | Default | Meaning |
| --- | --- | --- |
| `enabled` | `true` | Set `false` to register nothing. |
| `trigger` | `95` | Reply count at which compaction is requested. |
| `hardCap` | `100` | Reply count at which the outbound guard trims messages. Clamped up to `trigger`. |
| `cooldownMs` | `30000` | Minimum gap between compaction requests for one session; `0` disables the cooldown. |
| `guard` | `"trim"` | `"off"` disables the outbound trim guard. |
| `providerIDs` | `[]` | Only police these providers. |
| `modelIDs` | `[]` | Only police these models. |

## Limitations

- When the trim is `blocked` (for example the newest user instruction is too old
  to keep under the cap), the plugin cannot refuse the request from the
  `context` hook; it logs a warning and the request is sent as-is, so the relay
  may reject it.
- The main system prompt lives in `event.system` and is never trimmed.
  `role: "system"` rows inside `event.messages` are treated as old history and
  may be trimmed.
- OpenCode projects synthetic, skill, shell, location-switched and compaction
  rows as `role: "user"`. The trim anchor skips the projections with a stable
  text prefix (`<conversation-checkpoint>`, `<background-result `,
  `<skill_content `, shell output, working-directory change); arbitrary
  synthetic text cannot be told apart from a human message.
- `trimToBudget` is an independent outbound trim, not a port of
  `replay_budget.advance_cut`: it drops a prefix of the outgoing array and has
  no summary-row concept.

## Test

Requires Node.js 22.18+ (runs `.ts` directly).

```sh
node --test test/*.test.ts
```

Unit tests cover the counting rule, trigger boundary, trimming, option parsing,
and the hook behaviour with a fake plugin context. They do not call a model or
touch a real session.
