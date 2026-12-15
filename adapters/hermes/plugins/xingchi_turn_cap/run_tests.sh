#!/usr/bin/env bash
# Run the turn-cap suite the way this host actually loads Hermes.
#
# Two host details make a bare `pytest` misleading:
#   * the venv's editable install maps a fixed package list, so the repo root
#     must be on PYTHONPATH or `agent.*` imports resolve without `persistence`;
#   * venv_sync re-execs the interpreter for lazy installs, which swallows the
#     whole run when the interpreter is driven from stdin or `-m`.
# Both are pinned here so the suite reports plugin results, not environment ones.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# replay-budget/src sits two levels above the adapter root (adapters/hermes).
RB_SRC="$(cd "$REPO/../.." && pwd)/src"
VENV_PY="$REPO/hermes-agent/venv/bin/python"

if [[ ! -x "$VENV_PY" ]]; then
    echo "turn-cap suite: no interpreter at $VENV_PY" >&2
    exit 2
fi

# replay_budget is a hard dependency of _compactor.py; fail loudly instead of 201 errors.
if ! PYTHONPATH="$RB_SRC:$REPO/hermes-agent" "$VENV_PY" -c "import replay_budget" 2>/dev/null; then
    echo "turn-cap suite: replay_budget not importable; put $RB_SRC on PYTHONPATH" >&2
    exit 2
fi

SCRATCH_HOME="$(mktemp -d)"
trap 'rm -rf "$SCRATCH_HOME"' EXIT

cd "$HERE"
exec env \
    HERMES_HOME="$SCRATCH_HOME" \
    HERMES_DISABLE_LAZY_INSTALLS=1 \
    PYTHONPATH="$RB_SRC:$REPO/hermes-agent" \
    "$VENV_PY" -m pytest -q "$@"
