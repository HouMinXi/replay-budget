# replay-budget

Some relays limit assistant replies in a request, not just tokens. One short
reply with eight parallel tool calls can cost eight turns. A client that checks
only tokens can hit the reply limit with most of its context window free.

The Python library counts replies and moves the compaction boundary to fit the
budget. It keeps the task in the summary and rejects results that still exceed
the budget. It works on message dictionaries without calling a model or
opening a session.

The host identifies human instructions, summary markers and task headings.
It decides which routes need protection and what to do with unknown routes.
Keep a fallback counter if a missing dependency can disable the local stop.

## Install

For OpenCode V2, see the [turn-cap plugin](adapters/opencode/README.md).
It runs independently of the Python package. Its counting rules differ by guard
mode: the Python policy above and OpenCode's legacy `trim` guard count parallel
tool calls individually, while OpenCode's `fold` guard counts relay turn runs as
measured on Xingchi on 2026-12-23 (parallel tool calls inside one assistant reply
stay inside one turn; 99 turns pass and 100 are refused).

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

## Python policy and host integration

1. **Count the way the relay counts.** One assistant reply, or one per parallel
   tool call. A bare `function_call` row is one. Tool results are not replies.
2. **Trigger below the cap.** `trigger` defaults to 95 against a 100-turn cap so
   there is a turn of headroom to compact.
3. **Move the cut until the tail fits.** Keep the original cut if a human turn survives from `head_end` onward.
   Otherwise advance one tool group at a time.
   Stop at the newest assistant reply. Report `blocked` if the tail still exceeds the budget.
4. **Keep the human's task.** The host supplies its own heading and sentinel.
   If the range contains no human turn, say so. Correct any summary that
   attributes the agent's own work to the user.
5. **Refuse a compaction that did not fit.** If the result still meets the
   trigger, roll back to the original rows and report why.
6. **Police only the routes that impose the cap.** Delegated children inherit
   neither the budget nor the stop.

Hosts supply the token cut, summary call, headings and sentinel.
Pass both `is_human` and `is_summary` to `advance_cut`.

## Testing

```sh
PYTHONPATH=src python -m pytest
```

The suite names each deployment decision it pins, so weakening a rule shows up as
a failing behaviour instead of a moved constant.

## Status

The Python core lives in `src/replay_budget`. See `adapters/` for the
Hermes and OpenCode integrations.

## License

[License terms](LICENSE).
