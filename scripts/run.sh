#!/usr/bin/env bash
# Default host-side entrypoint: automatic runtime selection, then one-session validation.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${NODE_RANK:?Set NODE_RANK (0 or 1)}"
: "${HEAD_ADDR:?Set private head address}"
: "${QUALIFY_ID:?Set same unique ID on all nodes}"
for arg in "$@"; do
  if [[ "$arg" == --kernel-only ]]; then export KERNEL_ONLY=1; fi
done
exec scripts/container.sh scripts/qualify.sh "$@"
