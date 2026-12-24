#!/usr/bin/env bash
# Runs each relic-render test in a process of its own, four at a time. Tests that share a process
# crash on Linux: the Vulkan loader is not safe against one thread creating an instance while
# another names an object. Doc-tests are not included.
#
#   scripts/test-isolated.sh [cargo test arguments, e.g. --features compute --test taa]
#
#   SHARD=2/3            run only the second third of the tests
#   EXCEPTIONS=<file>    do not fail for the tests listed there (scripts/lavapipe-exceptions.txt)
set -euo pipefail
cd "$(dirname "$0")/.."

export exceptions=""
if [ -n "${EXCEPTIONS:-}" ]; then
  exceptions=$(grep -v '^#' "$EXCEPTIONS")
fi
cd crates/relic-render

run_one() {
  local binary out exception status=0 start=$SECONDS
  binary=$(basename "$1")
  binary=${binary%-*}
  exception=$(awk -v b="$binary" -v t="$2" '$1 == b && $2 == t' <<<"$exceptions")
  if [[ $exception == "$binary $2 skip "* ]]; then
    printf 'skipped: %s\n' "$exception"
    return
  fi
  out=$("$1" --exact "$2" 2>&1) || status=$?
  if [ $((SECONDS - start)) -ge 20 ]; then
    printf 'slow (%s s): %s %s\n' $((SECONDS - start)) "$binary" "$2"
  fi
  if [ "$status" -eq 0 ]; then
    [ -z "$exception" ] || printf 'passed, though listed: %s\n' "$exception"
  # 101 is a failed assertion. A crash is never expected.
  elif [ -n "$exception" ] && [ "$status" -eq 101 ]; then
    printf 'expected failure: %s\n%s\n' "$exception" "$(grep -A1 'panicked at' <<<"$out")"
  else
    printf 'FAILED (exit %s): %s %s\n%s\n' "$status" "$binary" "$2" "$out"
    return 1
  fi
}
export -f run_one

shard=${SHARD:-1/1}
bins=$(cargo test -p relic-render "$@" --no-run --message-format=json |
  jq -r 'select(.executable != null and .profile.test) | .executable')
tests=$(for bin in $bins; do
  "$bin" --list --format terse | sed -n "s|^\(.*\): test\$|$bin \1|p"
done | awk -v i="${shard%/*}" -v n="${shard#*/}" 'NR % n == i % n')
if [ -z "$tests" ]; then
  echo "no tests to run"
  exit 1
fi
echo "running $(wc -l <<<"$tests") tests, one process each (shard $shard)"
xargs -P 4 -L 1 bash -c 'run_one "$1" "$2"' _ <<<"$tests"
echo "no unexpected failures"
