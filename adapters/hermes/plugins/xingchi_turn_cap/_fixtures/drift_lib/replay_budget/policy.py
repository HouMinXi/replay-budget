"""Renamed Policy keywords: what a library contract change looks like from the host."""


class Policy:
    def __init__(self, trigger=95, task_heading="x", sentinel="y"):
        self.trigger = trigger


def reply_count(rows):
    total = 0
    for row in rows:
        if isinstance(row, dict) and row.get("role") == "assistant":
            total += 1
    return total


def is_over_budget(replies, policy=None):
    return replies >= 95


def advance_cut(*args, **kwargs):
    raise AssertionError("unused in this fixture")


def after_compaction(*args, **kwargs):
    raise AssertionError("unused in this fixture")


def ground_summary(*args, **kwargs):
    raise AssertionError("unused in this fixture")
