#!/usr/bin/env bash
# Public-repo hygiene check (pure POSIX bash + awk + grep).
# Fails if tracked files, untracked files, or staged/unstaged diffs leak local machine paths,
# tailnet hostnames, or session artifacts.
set -euo pipefail

cd "$(dirname "$0")/.."

# Bracketed characters keep the regex identical to the forbidden patterns without self-matching.
re='[/]Users[/]|[/]private[/]var[/]|[.]ts[.]net|ses_[A-Za-z0-9]{20}'

tmp_raw=$(mktemp)
tmp_hits=$(mktemp)
trap 'rm -f "$tmp_raw" "$tmp_hits"' EXIT

failures=0

# 1. Scan tracked files via git grep.
rc=0
git grep -nI -E -- "$re" -- > "$tmp_raw" || rc=$?
if [ "$rc" -gt 1 ]; then
  echo "check-hygiene: git grep failed with status $rc" >&2
  exit "$rc"
fi
if [ -s "$tmp_raw" ]; then
  awk '{ check = $0; gsub(/host[.]example[.]ts[.]net/, "", check); print check }' "$tmp_raw" \
    | grep -E -- "$re" > "$tmp_hits" || true
  if [ -s "$tmp_hits" ]; then
    echo "Public-repo hygiene check found disallowed patterns in tracked files:" >&2
    cat "$tmp_hits" >&2
    failures=$((failures + 1))
  fi
fi

# 2. Scan staged + unstaged diff against HEAD.
: > "$tmp_hits"
rc=0
git -c core.quotepath=false diff --no-color --no-ext-diff --src-prefix=a/ --dst-prefix=b/ -U0 HEAD -- \
  | awk '
      /^\+\+\+ b\// {
        file = substr($0, 7)
        sub(/\r$/, "", file)
        sub(/\t$/, "", file)
        next
      }
      /^@@ / {
        if (match($0, /\+[0-9]+/)) {
          line = substr($0, RSTART + 1, RLENGTH - 1) + 0
        }
        next
      }
      /^\+/ && !/^\+\+\+/ {
        body = substr($0, 2)
        sub(/\r$/, "", body)
        check = body
        gsub(/host[.]example[.]ts[.]net/, "", check)
        printf "%s:%d: %s\n", file, line, check
        line++
      }
    ' \
  | grep -E -- "$re" > "$tmp_hits" || rc=$?
if [ "$rc" -gt 1 ]; then
  echo "check-hygiene: diff scan failed with status $rc" >&2
  exit "$rc"
fi
if [ -s "$tmp_hits" ]; then
  echo "Public-repo hygiene check found disallowed patterns in git diff HEAD:" >&2
  cat "$tmp_hits" >&2
  failures=$((failures + 1))
fi

# 3. Scan untracked non-ignored files in working tree.
: > "$tmp_raw"
: > "$tmp_hits"
while IFS= read -r -d '' uf; do
  if [ -f "$uf" ]; then
    grep -nIH -E -- "$re" "$uf" >> "$tmp_raw" || true
  fi
done < <(git ls-files -z --others --exclude-standard)

if [ -s "$tmp_raw" ]; then
  awk '{ check = $0; gsub(/host[.]example[.]ts[.]net/, "", check); print check }' "$tmp_raw" \
    | grep -E -- "$re" > "$tmp_hits" || true
  if [ -s "$tmp_hits" ]; then
    echo "Public-repo hygiene check found disallowed patterns in untracked files:" >&2
    cat "$tmp_hits" >&2
    failures=$((failures + 1))
  fi
fi

[ "$failures" -eq 0 ]
