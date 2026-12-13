"""The replay-budget decisions, as pure functions over message rows.

Six decisions, in the order a host needs them:

1. ``reply_count`` — price the history the way the relay does.
2. ``is_over_budget`` / ``guard_decision`` — decide whether a request may go out.
3. ``advance_cut`` — move a compaction cut until the retained history fits.
4. ``has_human_turn`` / ``ground_summary`` — keep the human's task through the
   summary, and stop the agent's own words from reading as a user instruction.
5. ``after_compaction`` — refuse a compaction result that did not actually fit.
6. ``route_allowed`` — only police the endpoints that impose the cap.

Every function takes rows and returns values; nothing here calls a model, opens a
session, or imports a host.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from .rows import (
    Row,
    SummaryPredicate,
    align_past_tool_results,
    default_is_human_turn,
    is_summary_row,
    row_has_text,
    tool_call_count,
)

HumanPredicate = Callable[[Row], bool]


@dataclass(frozen=True)
class Policy:
    """Everything a deployment decides; the algorithm decides nothing on its own.

    ``trigger`` sits one or more turns below the relay's hard cap so the guard
    acts while a request can still be salvaged: compaction needs a turn of
    headroom, and a request that has already crossed the cap cannot be sent at
    all.
    """

    trigger: int = 95
    protected_routes: tuple[str, ...] = ()
    headings: tuple[str, ...] = ("## Historical Task Snapshot", "## Active Task")
    no_user_task_sentinel: str = "None. This session contains no user-authored turns."
    provenance_rewrites: tuple[tuple[str, str], ...] = (
        (r"\bUser\s+asked\s*:", "Agent recorded:"),
    )

    def __post_init__(self) -> None:
        if self.trigger <= 0:
            raise ValueError("trigger must be positive")
        if not self.headings:
            raise ValueError("headings must name at least one summary section")

    @property
    def section_pattern(self) -> re.Pattern[str]:
        """Matches one historical-task section, from its heading to the next heading."""

        headings = "|".join(re.escape(heading) for heading in self.headings)
        return re.compile(rf"(?ms)^(?:{headings})\s*\n.*?(?=^## |\Z)")


@dataclass(frozen=True)
class CutResult:
    """Outcome of moving a compaction cut.

    ``index`` is where the caller should cut. ``blocked`` means the history cannot
    fit without dropping the newest assistant reply, so a caller that respects the
    cap must refuse the request instead of sending it.
    """

    index: int
    moved: bool
    replies_after: int
    blocked: bool


def reply_count(rows: Sequence[Row]) -> int:
    """Count replayed replies the way a relay-side cap counts them.

    An assistant row costs one reply, or one per parallel tool call when it fans
    out. A bare ``function_call`` row costs one. Tool results are not replies.
    """

    total = 0
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        if row.get("role") == "assistant":
            total += tool_call_count(row)
        elif row.get("type") == "function_call":
            total += 1
    return total


def is_over_budget(replies: int, policy: Policy) -> bool:
    """True when ``replies`` has reached the trigger."""

    return replies >= policy.trigger


def last_assistant_index(
    rows: Sequence[Row],
    head_end: int = 0,
    *,
    is_summary: SummaryPredicate | None = None,
) -> int:
    """Index of the newest reply that must never be cut away, or -1.

    Prefers a text-bearing reply; falls back to the newest non-summary assistant
    row so a tool-only tail still has an anchor. Skip past this index and the
    model would answer without its own last turn.
    """

    fallback = -1
    for index in range(len(rows) - 1, head_end - 1, -1):
        row = rows[index]
        if not isinstance(row, Mapping) or row.get("role") != "assistant":
            continue
        if is_summary_row(row, is_summary):
            continue
        if fallback < 0:
            fallback = index
        if row_has_text(row):
            return index
    return fallback


def has_human_turn(
    rows: Sequence[Row],
    head_end: int = 0,
    *,
    is_human: HumanPredicate | None = None,
) -> bool:
    """True when a real human instruction survives at or after ``head_end``."""

    predicate = is_human or default_is_human_turn
    return any(predicate(row) for row in rows[head_end:] if isinstance(row, Mapping))


def advance_cut(
    rows: Sequence[Row],
    cut_index: int,
    *,
    policy: Policy,
    head_end: int = 0,
    is_human: HumanPredicate | None = None,
    is_summary: SummaryPredicate | None = None,
) -> CutResult:
    """Move ``cut_index`` forward until the retained tail fits the trigger.

    A token-budget cut knows nothing about reply counts: a long run of small
    replies fits any token tail and still exceeds the cap. When the tail still
    overflows and no human instruction is left in it, walk the cut forward one
    tool group at a time. Stop before the newest assistant reply, and report
    ``blocked`` when even that is not enough — the caller must then refuse rather
    than send a request that will be rejected upstream.
    """

    rows = [row if isinstance(row, Mapping) else {} for row in rows]
    cut = max(0, min(cut_index, len(rows)))
    before = cut
    replies = reply_count(rows[cut:])
    if not is_over_budget(replies, policy) or has_human_turn(rows, head_end, is_human=is_human):
        return CutResult(index=cut, moved=False, replies_after=replies, blocked=False)

    anchor = last_assistant_index(rows, head_end, is_summary=is_summary)
    while cut < anchor and is_over_budget(reply_count(rows[cut:]), policy):
        next_cut = align_past_tool_results(rows, cut + 1)
        if next_cut > anchor:
            break
        cut = next_cut

    replies = reply_count(rows[cut:])
    blocked = is_over_budget(replies, policy) and cut >= anchor
    return CutResult(index=cut, moved=cut != before, replies_after=replies, blocked=blocked)


def ground_summary(
    summary: str,
    *,
    has_human: bool,
    policy: Policy,
    strip_prefix: Callable[[str], str] | None = None,
) -> str:
    """Normalise the historical-task section of a summary.

    When no human turn survives in the summarised range, the section must say so
    rather than borrow the agent's own framing: a summariser that writes "User
    asked: ..." for agent-initiated work invents an instruction on the next turn.
    Delete duplicates of the section, insert one truthful replacement, and rewrite
    provenance phrases that claim a user ask.
    """

    if has_human:
        return summary

    body = strip_prefix(summary) if strip_prefix else (summary or "")
    body = body.strip()

    heading = policy.headings[0]
    replacement = f"{heading}\n{policy.no_user_task_sentinel}\n\n"
    pattern = policy.section_pattern
    if pattern.search(body):
        seen = {"count": 0}

        def collapse(_match: re.Match[str]) -> str:
            seen["count"] += 1
            return replacement if seen["count"] == 1 else ""

        body = pattern.sub(collapse, body)
    else:
        body = replacement + body

    for pattern_text, replacement_text in policy.provenance_rewrites:
        body = re.sub(pattern_text, replacement_text, body, flags=re.IGNORECASE)
    return body.strip()


def after_compaction(
    rows: Sequence[Row],
    policy: Policy,
    *,
    summary_error: str | None = None,
) -> tuple[str, str]:
    """Judge a compaction result: ``("keep", "")`` or ``("rollback", reason)``.

    A summary that leaves the history at or above the trigger has not solved the
    problem it was run for. Rolling back keeps the original rows so the next
    attempt starts from real data instead of a half-written summary.
    """

    replies = reply_count(rows)
    if is_over_budget(replies, policy):
        reason = summary_error or (
            f"Compaction retained at least {policy.trigger} replies; history preserved."
        )
        return "rollback", reason
    return "keep", ""


def route_allowed(route: str | None, policy: Policy) -> bool:
    """True when this endpoint imposes the replayed-history cap.

    An empty ``protected_routes`` means every route is policed, which suits a
    deployment whose only provider has the cap. Otherwise the route must match one
    of the configured identities exactly.
    """

    if not policy.protected_routes:
        return True
    return bool(route) and route in policy.protected_routes


def guard_decision(
    replies: int,
    route: str | None,
    policy: Policy,
    *,
    in_delegated_child: bool = False,
) -> str:
    """``"allow"`` or ``"stop"`` for one outgoing request.

    The cap is main-session policy. A delegated child inherits neither the budget
    nor the stop: it has its own session and its own history, and stopping it would
    silently truncate work the parent is waiting on.
    """

    if in_delegated_child:
        return "allow"
    if not route_allowed(route, policy):
        return "allow"
    return "stop" if is_over_budget(replies, policy) else "allow"
