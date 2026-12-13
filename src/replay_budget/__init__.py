"""Host-agnostic policy for hosts that bill or reject by replayed conversation.

Some model relays do not limit a session by tokens. They limit it by how many
assistant turns are replayed in the request history, and they refuse the request
once that number passes a cap. A host that only compacts by token budget can sit
far under its context window and still be rejected, because a long run of small
replies costs few tokens and many turns.

This package holds the part of such a guard that does not depend on any host:
counting replayed turns, moving a compaction cut until the remaining history
fits, keeping the human's task through the summary, and deciding whether a
compaction result may be used at all. Hosts supply their own token-based cut and
their own summary call; everything here is a pure function over message rows.
"""

from .policy import (
    CutResult,
    Policy,
    advance_cut,
    after_compaction,
    guard_decision,
    ground_summary,
    has_human_turn,
    is_over_budget,
    last_assistant_index,
    reply_count,
    route_allowed,
)
from .rows import align_past_tool_results, is_summary_row, is_tool_row

__all__ = [
    "CutResult",
    "Policy",
    "advance_cut",
    "after_compaction",
    "align_past_tool_results",
    "guard_decision",
    "ground_summary",
    "has_human_turn",
    "is_over_budget",
    "is_summary_row",
    "is_tool_row",
    "last_assistant_index",
    "reply_count",
    "route_allowed",
]

__version__ = "0.1.0"
