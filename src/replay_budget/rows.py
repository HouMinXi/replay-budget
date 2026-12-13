"""Row predicates shared by the policy.

A message row is a plain ``dict``. The policy reads only the fields every host we
have seen writes: ``role``, ``type``, ``tool_calls``, ``content`` and whatever the
caller passes as summary markers. Nothing here imports a host.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Mapping

Row = Mapping[str, Any]
SummaryPredicate = Callable[[Row], bool]


def is_tool_row(row: Row) -> bool:
    """True for a tool result row."""

    return row.get("role") == "tool"


def tool_call_count(row: Row) -> int:
    """Number of parallel calls issued by one assistant row.

    A row with a well-formed ``tool_calls`` list is priced at that length, so a
    single turn that fans out to eight tools is eight replayed replies, which is
    how relay-side counters see it. An empty list and a malformed value both
    price at one: the turn still happened and the relay still replays it.
    """

    calls = row.get("tool_calls")
    return max(1, len(calls)) if isinstance(calls, list) else 1


def align_past_tool_results(rows: list[Row], index: int) -> int:
    """Move a cut forward past tool results whose parent call would be summarised.

    Splitting a call from its results leaves orphaned rows that a summary cannot
    account for.
    """

    while index < len(rows) and is_tool_row(rows[index]):
        index += 1
    return index


def _content_has_text(content: Any) -> bool:
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, (list, tuple)):
        for part in content:
            if not isinstance(part, Mapping):
                continue
            text = part.get("text") or part.get("content")
            if isinstance(text, str) and text.strip():
                return True
    return False


def row_has_text(row: Row) -> bool:
    """True when the row carries any non-empty text, including multimodal parts."""

    return _content_has_text(row.get("content"))


def default_is_human_turn(row: Row) -> bool:
    """A user row that is a real instruction rather than replay scaffolding.

    Hosts that mark synthetic rows (steering notes, completion notices, injected
    handoffs) should pass their own predicate; this default keeps the common case
    honest: a user role with visible text and no scaffolding marker.
    """

    if row.get("role") != "user":
        return False
    if row.get("display_kind") in {"async_delegation_complete", "process_complete", "steer"}:
        return False
    return row_has_text(row)


def iter_rows(rows: Iterable[Any]) -> Iterable[Row]:
    """Yield only dict-like rows; tolerate stray values in a history list."""

    for row in rows:
        if isinstance(row, Mapping):
            yield row


default_is_summary_row: SummaryPredicate = lambda row: bool(  # noqa: E731 - tiny predicate
    row.get("display_kind") == "context_summary" or row.get("is_context_summary") is True
)


def is_summary_row(row: Row, predicate: SummaryPredicate | None = None) -> bool:
    """True when the row is a compaction summary rather than a live reply."""

    return (predicate or default_is_summary_row)(row)
