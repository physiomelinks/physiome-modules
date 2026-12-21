#!/bin/bash
# Prints REQUIREMENTS with its libcuflynx line replaced by the one in FREEZE (pip freeze of the cached
# setup), which names the exact commit; REQUIREMENTS unchanged when FREEZE has no git libcuflynx.
#   bash ci/pin_libcuflynx.sh cached.txt requirements.txt > fresh-requirements.txt
# setup_check.sh uses it so its fresh install takes the commit in this run's cache key: libcuflynx's
# branch can move while the run waits for a runner, and that is not a difference in the setup.
set -euo pipefail
pinned=$(grep -E '^libcuflynx @ git\+' "$1" || true)
if [ -n "$pinned" ]; then
  awk -v pinned="$pinned" '/^libcuflynx @ git\+/ {print pinned; next} {print}' "$2"
else
  cat "$2"
fi
