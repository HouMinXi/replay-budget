# Design

## The mismatch this exists for

Two limits get confused:

| Limit | Measured by | Enforced by |
|---|---|---|
| Context window | tokens in the request | the model provider |
| Replayed-history cap | assistant turns in the request | the relay |

A client that only knows the token limit can be far inside the window and still
be refused. The failure is worse than a full context: the context window degrades
gradually, while the replay cap is a cliff — the request that crosses it returns
nothing, and the session stalls with its history intact and no way forward.

Compaction is the only lever the client has. So the policy has to answer: *how do
we compact so that the replayed count fits, without losing the thing the user is
waiting for?*

## The decisions

### 1. Count the way the relay counts

Scope: the fan-out rule below is the reply-counting rule used by `replay_budget`
and the OpenCode adapter's legacy `trim` mode. The OpenCode adapter's
`guard: "fold"` mode (`adapters/opencode`) instead counts consecutive assistant
runs, matching Xingchi's relay as measured on 2026-12-23 (99 turns pass, 100
are refused; parallel tool calls inside one reply count as one turn).

```
assistant row            -> 1 reply
assistant + N tool_calls -> N replies
function_call row        -> 1 reply
tool result row          -> 0
user row                 -> 0
```

The fan-out rule is the non-obvious one. One turn that calls eight tools replays
as eight replies; a session that looks like 12 turns to the user may be 40 to the
relay. Pricing it as one undercounts by exactly the conversations that hit the
cap first — long tool-driven sessions.

### 2. Trigger below the cap

`trigger = 95` against a 100-turn cap. The margin is not politeness: compaction
needs a turn to run, and the request that has already crossed the cap cannot be
sent at all, so acting at the cap is acting too late.

### 3. Move the cut until the tail fits

A host computes a cut from a token budget. That cut is blind to reply counts:

- It may leave a tail of many tiny replies that fits any token budget and still
  exceeds the cap.
- It may retain the newest reply and everything after it, which cannot be cut.

So `advance_cut` walks the cut forward one tool group at a time while the tail
still overflows, with two hard stops:

- **Never past the newest assistant reply.** Cutting it away means answering
  without the model's own last turn.
- **Stop when a human instruction lives in the tail.** Compacting away the ask to
  satisfy the count trades a rejected request for a useless one.

When both stops are reached and the tail still overflows, the result is
`blocked` — the caller must refuse the request rather than send it.

Cutting forward must land between groups, not inside one: a call without its
results is an orphan the summary cannot describe, so the boundary skips tool rows.

### 4. Keep the human's task

Summaries are written by a model that sometimes narrates agent-initiated work as
if the user asked for it. Two consequences:

- A summary with no human turn at all leaves the next window with no instruction
  to resume, so the agent either stalls or invents one.
- A line reading `User asked: tidy the logs.` becomes an instruction on the next
  turn, even though no human ever said it.

The policy handles both: when no human turn survives, the historical-task section
states that explicitly (one section, not a duplicated one), and agent-side
framing is rewritten to `Agent recorded:`.

Hosts pass their own `is_human` predicate, because what marks a synthetic row
(steering notes, completion notices, injected handoffs) is host-specific.

### 5. Refuse a compaction that did not fit

A summariser can return a result that still counts over the trigger: the summary
itself is a reply, the tail was too large, or the model returned something
useless. Sending it wastes a turn and usually lands on the same refusal.

So the caller checks the result and rolls back to the original rows, keeping the
underlying error for the operator instead of overwriting it with a generic one.
Rollback is cheap; a half-written summary replacing real history is not.

### 6. Route policing stays in the host

The budget belongs to an endpoint, not to the session, but "should this request be
policed" has three answers, not two: police it, leave it alone, or the identity is
not resolved yet. The safe answer for the third case differs per host, so the
decision stays where that default is known. This package takes a route decision
already made.

## Integration contract

A host adapter supplies:

| Input | Why it is the host's job |
|---|---|
| Token-based cut index | Only the host knows its context window and message shapes |
| Summary call | Only the host can reach its model and its compression route |
| `is_human` predicate | Only the host can identify its own synthetic rows |
| `is_summary` predicate | Only the host can identify its own summary rows |
| Heading and sentinel text | The host parses its own heading back out of a summary |
| Route decision | Only the host knows which provider a request will use |

The adapter keeps: the middleware or hook that can short-circuit a request, the
session binding, and the status surface. None of that belongs here.

## Failure semantics

| Situation | Result |
|---|---|
| Tail fits after cut | proceed |
| Tail fits only after moving the cut | proceed with the moved cut |
| Tail cannot fit without dropping the newest reply | `blocked`, refuse locally |
| Summary returned, still over trigger | `rollback`, keep original rows, report reason |
| No human turn in the summary range | summary carries the explicit sentinel |

## What this deliberately does not do

- It does not summarise. Summary quality is the host's model and prompt.
- It does not manage sessions, storage, or status reporting.
- It does not guess a route from a model name; the adapter resolves identity and
  passes it in.

## Provenance

Extracted from a host integration that has been running against a capped relay.
The adapter stays in that host; this repository is the part worth carrying to the
next one.
