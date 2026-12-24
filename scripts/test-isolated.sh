#!/usr/bin/env bash
# Runs each relic-render test in a process of its own, four at a time, so a crash in the graphics
# driver fails one test instead of hiding the rest of its binary. Doc-tests are not included.
#
#   scripts/test-isolated.sh [cargo test arguments, e.g. --features compute --test taa]
set -euo pipefail
cd "$(dirname "$0")/../crates/relic-render"

run_one() {
  local out status=0 start=$SECONDS
  out=$("$1" --exact "$2" 2>&1) || status=$?
  if [ $((SECONDS - start)) -ge 20 ]; then
    printf 'slow (%s s) %s %s\n' $((SECONDS - start)) "$(basename "$1")" "$2"
  fi
  if [ "$status" -ne 0 ]; then
    printf 'FAILED (exit %s) %s %s\n%s\n' "$status" "$(basename "$1")" "$2" "$out"
    return 1
  fi
}
export -f run_one

bins=$(cargo test -p relic-render "$@" --no-run --message-format=json |
  jq -r 'select(.executable != null and .profile.test) | .executable')
tests=$(for bin in $bins; do
  "$bin" --list --format terse | sed -n "s|^\(.*\): test\$|$bin \1|p"
done)
echo "running $(wc -l <<<"$tests") tests, one process each"
xargs -P 4 -L 1 bash -c 'run_one "$1" "$2"' _ <<<"$tests"
echo "all passed"
