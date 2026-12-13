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


def is_summary_row(row: Row, predicate: SummaryPredicate) -> bool:
    """True when the row is a compaction summary rather than a live reply.

    The marker is host vocabulary (a display kind, a flag, a role twist), so the
    caller supplies it; this package deliberately does not guess.
    """

    return bool(predicate(row))
