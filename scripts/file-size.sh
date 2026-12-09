#!/usr/bin/env bash
# Checks Rust file sizes across crates/ and examples/ (pure POSIX bash + awk).
# Counts non-test lines per .rs file (inline #[cfg(test)] items excluded; test files measured separately):
#   warn  > 800 non-test lines
#   error > 1500 non-test lines unless listed in scripts/file-size-exceptions.txt ("<path> <ceiling>")
#   warn  > 1000 lines in a test-only file or inline #[cfg(test)] module
# Ceilings in scripts/file-size-exceptions.txt only ratchet down; missing exception targets fail.
# Usage: scripts/file-size.sh [--warn-only] [--update-exceptions [--allow-raise]]
set -euo pipefail

cd "$(dirname "$0")/.."

SOFT=800
HARD=1500
TESTCAP=1000
EXC="scripts/file-size-exceptions.txt"
warn_only=0
update=0
raise=0

for a in "$@"; do
  case "$a" in
    --warn-only) warn_only=1 ;;
    --update-exceptions) update=1 ;;
    --allow-raise) raise=1 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

measure() {
  git ls-files -z --cached --others --exclude-standard 'crates/*.rs' 'examples/*.rs' \
    | while IFS= read -r -d '' f; do
        if [ -f "$f" ]; then
          printf '%s\0' "$f"
        fi
      done \
    | xargs -0 awk '
      function reset() { prod = 0; test = 0; st = 0; depth = 0; maxtest = 0; cur = 0 }
      function braces(s,   t, o, c) {
        gsub(/\\./, "", s); gsub(/"[^"]*"/, "", s); gsub(/\047.\047/, "", s)
        sub(/\/\/.*/, "", s)
        t = s; o = gsub(/\{/, "", t); t = s; c = gsub(/\}/, "", t)
        return o - c
      }
      function flush() {
        if (name != "") {
          if (cur > maxtest) maxtest = cur
          printf "%s %d %d %d\n", name, prod, test, maxtest
        }
      }
      FNR == 1 {
        flush(); reset(); name = FILENAME
        testfile = (FILENAME ~ /(^|\/)tests?\.rs$/ || FILENAME ~ /_tests\.rs$/ || FILENAME ~ /(^|\/)tests\//)
      }
      {
        if (testfile) { test++; cur++; next }
        if (st == 0) {
          if ($0 ~ /^[ \t]*#\[cfg\(test\)\]/ || $0 ~ /^[ \t]*#\[cfg\(all\(test[ ,)]/) {
            st = 1; cur = 1; test++; next
          }
          prod++; next
        }
        test++; cur++
        if (st == 1) {
          if ($0 ~ /^[ \t]*#\[/) next
          d = braces($0)
          if (d > 0 || $0 ~ /\{/) { depth = d; st = (depth > 0) ? 2 : 0 }
          else if ($0 ~ /;[ \t]*$/) st = 0
          if (st == 0) { if (cur > maxtest) maxtest = cur; cur = 0 }
          next
        }
        depth += braces($0)
        if (depth <= 0) { st = 0; if (cur > maxtest) maxtest = cur; cur = 0 }
      }
      END { flush() }'
}

rows=$(measure)
ceil_of() {
  if [ -f "$EXC" ]; then
    awk -v p="$1" '!/^[ \t]*(#|$)/ && $1 == p { print $2; exit }' "$EXC"
  fi
}

errors=0
warns=0
oversoft=0
overhard=0
out=$(mktemp)
trap 'rm -f "$out"' EXIT
ann() { [ "${GITHUB_ACTIONS:-}" = true ] && echo "::$1 file=$2::$3" || true; }

# Validate every entry in scripts/file-size-exceptions.txt before checking measured files.
if [ -f "$EXC" ] && [ "$update" -eq 0 ]; then
  seen_paths=""
  line_no=0
  while IFS= read -r raw_line || [ -n "$raw_line" ]; do
    line_no=$((line_no + 1))
    case "$raw_line" in
      ""|\#*) continue ;;
    esac
    epath=$(awk '{ print $1 }' <<< "$raw_line")
    eceil=$(awk '{ print $2 }' <<< "$raw_line")
    extra=$(awk '{ print $3 }' <<< "$raw_line")
    if [ -z "$epath" ] || [ -z "$eceil" ] || [ -n "$extra" ] || ! [[ "$eceil" =~ ^[0-9]+$ ]]; then
      errors=$((errors + 1))
      printf '     0  %-6s %s:%d (malformed exception entry)\n' "ERROR" "$EXC" "$line_no" >> "$out"
      continue
    fi
    if grep -Fqx "$epath" <<< "$seen_paths"; then
      errors=$((errors + 1))
      printf '     0  %-6s %s (duplicate exception entry)\n' "ERROR" "$epath" >> "$out"
      continue
    fi
    seen_paths="${seen_paths}${epath}"$'\n'
    if [ ! -f "$epath" ]; then
      errors=$((errors + 1))
      printf '     0  %-6s %s (missing file in %s)\n' "ERROR" "$epath" "$EXC" >> "$out"
      ann error "$EXC" "exception entry points to missing file: $epath"
    fi
  done < "$EXC"
fi

while read -r p prod test maxtest; do
  [ -n "$p" ] || continue
  if [ "$prod" -eq 0 ] && [ "$test" -gt 0 ] && [ "$maxtest" -eq "$test" ] && [ "$test" -gt "$TESTCAP" ]; then
    warns=$((warns + 1))
    printf '%6d  %-6s %s\n' "$test" "tests" "$p" >> "$out"
    ann warning "$p" "test file has $test lines (limit $TESTCAP)"
    continue
  fi
  if [ "$maxtest" -gt "$TESTCAP" ]; then
    warns=$((warns + 1))
    printf '%6d  %-6s %s\n' "$maxtest" "tests" "$p" >> "$out"
    ann warning "$p" "inline test module has $maxtest lines (limit $TESTCAP)"
  fi
  [ "$prod" -gt "$SOFT" ] || continue
  oversoft=$((oversoft + 1))
  if [ "$prod" -gt "$HARD" ]; then
    overhard=$((overhard + 1))
    limit=$(ceil_of "$p")
    limit=${limit:-$HARD}
    if [ "$prod" -gt "$limit" ]; then
      errors=$((errors + 1))
      printf '%6d  %-6s %s (limit %d)\n' "$prod" "ERROR" "$p" "$limit" >> "$out"
      ann error "$p" "$prod non-test lines, limit $limit; split a submodule out before adding more"
    else
      warns=$((warns + 1))
      printf '%6d  %-6s %s (exception, ceiling %d)\n' "$prod" "warn" "$p" "$limit" >> "$out"
      ann warning "$p" "$prod non-test lines (exception ceiling $limit, soft limit $SOFT)"
    fi
  else
    warns=$((warns + 1))
    printf '%6d  %-6s %s\n' "$prod" "warn" "$p" >> "$out"
    ann warning "$p" "$prod non-test lines (soft limit $SOFT)"
  fi
done <<< "$rows"

if [ "$update" -eq 1 ]; then
  tmp=$(mktemp)
  {
    echo "# <path> <ceiling>: non-test line ceilings for files above $HARD. Ceilings only go down."
    echo "# Refresh with scripts/file-size.sh --update-exceptions."
    while read -r p prod _ _; do
      [ -n "$p" ] || continue
      [ "$prod" -gt "$HARD" ] || continue
      old=$(ceil_of "$p")
      if [ -z "$old" ]; then
        if [ "$raise" -eq 1 ]; then
          echo "$p $prod"
        else
          echo "not listing new oversized file $p ($prod); use --allow-raise" >&2
        fi
      elif [ "$prod" -gt "$old" ] && [ "$raise" -eq 0 ]; then
        echo "$p $old"
      else
        echo "$p $prod"
      fi
    done <<< "$rows" | sort
  } > "$tmp"
  mv "$tmp" "$EXC"
  echo "wrote $EXC ($(grep -vc '^#' "$EXC" || true) entries)"
  exit 0
fi

sort -rn "$out"
echo "over $SOFT: $oversoft, over $HARD: $overhard, errors: $errors, warnings: $warns"

[ "$warn_only" -eq 1 ] && exit 0
[ "$errors" -eq 0 ]
