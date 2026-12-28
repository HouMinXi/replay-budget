#!/bin/sh
# Launch Codex CLI with local governance hooks trusted for this user.
# CODEX_GOV_TEST_REAL_BIN overrides the binary only for offline tests.
set -eu

real_bin="${CODEX_GOV_TEST_REAL_BIN:-/usr/lib/chatgpt/resources/codex}"
case "$real_bin" in
  /*) ;;
  *)
    echo "codex-launch: binary path must be absolute" >&2
    exit 2
    ;;
esac
if [ ! -f "$real_bin" ] || [ ! -x "$real_bin" ]; then
  echo "codex-launch: binary missing or not executable" >&2
  exit 2
fi

exec "$real_bin" --dangerously-bypass-hook-trust "$@"
