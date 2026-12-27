#!/usr/bin/env bash
set -eu
adapter=$(realpath "$(dirname "$0")/..")
codex=${1:-/usr/lib/chatgpt/resources/codex}
exec env -i PATH=/usr/bin:/bin LANG=C.UTF-8 HOME=/workhome \
  bwrap --unshare-net --unshare-pid --die-with-parent --ro-bind /usr /usr \
  --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin \
  --dev /dev --proc /proc --tmpfs /tmp \
  --tmpfs /workhome \
  --ro-bind "$adapter" /adapter \
  --ro-bind "$codex" /codex \
  --chdir /workhome /usr/bin/node /adapter/test/real-codex-e2e.mjs
