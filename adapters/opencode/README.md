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
   once the reply count drops below the trigger.
3. At `hardCap` (default 100), if compaction has not reduced the count yet,
   trims the oldest outbound messages so the request still fits. Only the
   outgoing request is changed; persisted history is untouched. A trim never
   drops the newest user instruction or the newest assistant reply, and never
   starts the tail on a tool result. If no safe trim exists, the request is
   left unchanged and a warning is logged.

## Install

Add the plugin directory to `plugins` in `opencode.json(c)`:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": [
    {
      "package": "/home/houminxi/code/replay-budget/adapters/opencode",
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

`providerIDs` / `modelIDs` are optional allowlists; leaving both empty polices
every route.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `enabled` | `true` | Set `false` to register nothing. |
| `trigger` | `95` | Reply count at which compaction is requested. |
| `hardCap` | `100` | Reply count at which the outbound guard trims messages. |
| `cooldownMs` | `30000` | Minimum gap between compaction requests for one session. |
| `guard` | `"trim"` | `"off"` disables the outbound trim guard. |
| `providerIDs` | `[]` | Only police these providers (empty = all). |
| `modelIDs` | `[]` | Only police these models (empty = all). |

## Test

```sh
node --test test/*.test.ts
```

Unit tests cover the counting rule, trigger boundary, trimming, option parsing,
and the hook behaviour with a fake plugin context. They do not call a model or
touch a real session.
