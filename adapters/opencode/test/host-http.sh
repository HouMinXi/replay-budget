#!/usr/bin/env bash
set -eu
adapter=$(realpath "$(dirname "$0")/..")
cli=$(realpath "${1:?Supply the OpenCode V2 executable}")
node=$(realpath "$(command -v node)")
exec env -i PATH=/usr/bin:/bin HOME=/tmp/home TEST_KEY=local-test-key LANG=C.UTF-8 \
  bwrap --unshare-net --unshare-pid --die-with-parent --ro-bind /usr /usr \
  --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin \
  --dev /dev --proc /proc --tmpfs /tmp --ro-bind "$adapter" /adapter \
  --ro-bind "$cli" /bin-opencode --ro-bind "$node" /bin-node \
  --chdir /tmp /bin-node /adapter/test/host-http.mjs
