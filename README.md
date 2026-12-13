# replay-budget

Policy for a specific failure mode: a model relay that refuses a conversation once
it has replayed too many assistant turns, while the client only knows how to
compact by token budget.

Those two limits are not the same. A long run of short replies with parallel tool
calls can sit far under the context window and still be rejected, because each
fan-out turn replays as several replies. Token-based compaction happily reports
"plenty of room left" right up to the refusal.

This package holds the parts of the fix that are not tied to any one host:
counting replayed replies, moving a compaction cut until the retained history
fits, keeping the human's task across the summary, and refusing a compaction
result that did not actually fit.

It does not call models, open sessions, or import a harness. Every function is
pure over a list of message dicts. What counts as a human instruction, what marks
a summary row, and the heading text that carries the task are all supplied by the
caller: those are host vocabulary, and a library that guesses them is wrong on the
next host.

Route policing stays host-side. A host usually needs three answers (police this
route, leave it alone, identity unresolved) and the safe default differs per host,
so the decision belongs where that default is known.

Callers should keep a fallback for the counting rule. This package is the source
of truth for the policy, but a host whose only protection is the stop must not
lose that stop because an optional dependency is missing.

## Install

```sh
pip install -e .          # library only
pip install -e '.[dev]'   # with pytest
```

Python 3.10+.

## Use

```python
from replay_budget import Policy, advance_cut, after_compaction, is_over_budget, reply_count

policy = Policy(trigger=95, headings=("## Task",), no_user_task_sentinel="(none)")

replies = reply_count(messages)
if is_over_budget(replies, policy):
    ...  # refuse locally instead of sending a request the relay will reject

# Hosts compute a token-based cut; this walks it forward until the tail fits.
# The host supplies what counts as a human turn and as a summary row: both are
# host vocabulary, and guessing them would misprice steering notes and notices.
cut = advance_cut(
    messages, host_token_cut, policy=policy, head_end=head_end,
    is_human=host_is_human, is_summary=host_is_summary,
)
if cut.blocked:
    ...  # even the newest reply cannot fit; do not send

# After summarising messages[cut:], check the result is usable.
verdict, reason = after_compaction(compacted, policy)
if verdict == "rollback":
    ...  # keep the original rows; the summary did not reduce the count
```

## The six decisions

1. **Count the way the relay counts.** One assistant reply, or one per parallel
   tool call. A bare `function_call` row is one. Tool results are not replies.
2. **Trigger below the cap.** `trigger` defaults to 95 against a 100-turn cap so
   there is a turn of headroom to compact.
3. **Move the cut until the tail fits.** A token cut can leave the tail over the
   reply budget; walk it forward a tool group at a time, never past the newest
   assistant reply, and report `blocked` when even that is not enough.
4. **Keep the human's task.** Heading and sentinel come from the host because the
   host parses its own heading back out of the summary; the package never keeps a
   second copy of that text.  When no human turn survives the summarised range,
   say so explicitly rather than letting the summariser invent a request, and
   rewrite "User asked:" framing produced for agent-initiated work.
5. **Refuse a compaction that did not fit.** If the result still meets the
   trigger, roll back to the original rows and report why.
6. **Police only the routes that impose the cap.** Delegated children inherit
   neither the budget nor the stop.

Hosts supply three things: their token-based cut, their summary call, and (when
their rows carry scaffolding markers) a predicate for what counts as a human turn.

## Testing

```sh
PYTHONPATH=src python -m pytest
```

The suite names each deployment decision it pins, so weakening a rule shows up as
a failing behaviour instead of a moved constant.

## Status

Extracted from a working host integration. The Hermes adapter that this came from
stays where it is; this repository is the host-independent core.

## License

MIT.
