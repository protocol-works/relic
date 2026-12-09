#!/usr/bin/env bash
# Verifies every Rune git dependency and [patch.crates-io] entry across
# crates/relic-rune/Cargo.toml and examples/rune-embed/Cargo.toml shares one identical
# (git URL, rev), matches examples/rune-embed/Cargo.lock, and produces zero
# `Patch ... was not used` warnings under `cargo check --offline`.
set -euo pipefail

cd "$(dirname "$0")/.."

M1="crates/relic-rune/Cargo.toml"
M2="examples/rune-embed/Cargo.toml"
LOCK="examples/rune-embed/Cargo.lock"

for f in "$M1" "$M2" "$LOCK"; do
  if [ ! -f "$f" ]; then
    echo "check-rune-pins: missing required file $f" >&2
    exit 1
  fi
done

pins_tmp=$(mktemp)
out_tmp=$(mktemp)
trap 'rm -f "$pins_tmp" "$out_tmp"' EXIT

extract_manifest_pins() {
  local manifest="$1"
  awk -v file="$manifest" '
    function norm_url(u) {
      sub(/\/+$/, "", u)
      sub(/\.git$/, "", u)
      return u
    }
    {
      line = $0
      sub(/#.*/, "", line)
      if (line ~ /^[ \t]*\[/) {
        sec = line
        gsub(/^[ \t]*\[|\][ \t]*$/, "", sec)
        next
      }
      if (line !~ /=/) next
      key = line
      sub(/[ \t]*=.*/, "", key)
      gsub(/^[ \t"]+|[ \t"]+$/, "", key)

      has_git = match(line, /git[ \t]*=[ \t]*"[^"]*"/)
      is_rune_name = (key == "rune" || key == "rune-ui" || key ~ /^rune[-_]/)
      is_patch = (sec == "patch.crates-io")
      if (!has_git && !is_rune_name && !is_patch) next

      url = ""
      if (match(line, /git[ \t]*=[ \t]*"[^"]*"/)) {
        url = substr(line, RSTART, RLENGTH)
        sub(/^git[ \t]*=[ \t]*"/, "", url)
        sub(/"$/, "", url)
        url = norm_url(url)
      }
      rev = ""
      if (match(line, /rev[ \t]*=[ \t]*"[^"]*"/)) {
        rev = substr(line, RSTART, RLENGTH)
        sub(/^rev[ \t]*=[ \t]*"/, "", rev)
        sub(/"$/, "", rev)
      }
      printf "%s:%d\t%s\t%s\t%s\t%s\n", file, FNR, sec, key, url, rev
    }
  ' "$manifest"
}

extract_manifest_pins "$M1" > "$pins_tmp"
extract_manifest_pins "$M2" >> "$pins_tmp"

errors=0
m1_count=0
m2_count=0
m2_patch_count=0

while IFS=$'\t' read -r loc sec key url rev; do
  [ -n "$loc" ] || continue
  case "$loc" in
    "$M1":*) m1_count=$((m1_count + 1)) ;;
    "$M2":*)
      m2_count=$((m2_count + 1))
      if [ "$sec" = "patch.crates-io" ]; then
        m2_patch_count=$((m2_patch_count + 1))
      fi
      ;;
  esac
  if [ -z "$url" ]; then
    echo "check-rune-pins: $loc ($sec.$key) is missing git = \"...\"" >&2
    errors=$((errors + 1))
  fi
  if [ -z "$rev" ]; then
    echo "check-rune-pins: $loc ($sec.$key) is missing an explicit rev = \"...\"" >&2
    errors=$((errors + 1))
  fi
done < "$pins_tmp"

if [ "$m1_count" -eq 0 ]; then
  echo "check-rune-pins: no Rune git dependency found in $M1" >&2
  errors=$((errors + 1))
fi
if [ "$m2_count" -eq 0 ] || [ "$m2_patch_count" -eq 0 ]; then
  echo "check-rune-pins: $M2 must declare both rune and [patch.crates-io] git pins" >&2
  errors=$((errors + 1))
fi

distinct_pins=$(awk -F'\t' '$4 != "" && $5 != "" { print $4 " @ " $5 }' "$pins_tmp" | sort -u)
pin_count=$(grep -c . <<< "$distinct_pins" || true)
if [ "$pin_count" -ne 1 ]; then
  echo "check-rune-pins: Rune git URL / rev mismatch across manifests (expected 1 shared pin, found $pin_count):" >&2
  awk -F'\t' '{ printf "  %s (%s.%s): git = %s, rev = %s\n", $1, $2, $3, $4, $5 }' "$pins_tmp" >&2
  errors=$((errors + 1))
fi

expected_url=$(awk -F'\t' 'NR == 1 { print $4 }' "$pins_tmp")
expected_rev=$(awk -F'\t' 'NR == 1 { print $5 }' "$pins_tmp")

# Verify Cargo.lock resolves every package from the Rune git URL to the exact pinned rev.
if [ -n "$expected_url" ] && [ -n "$expected_rev" ]; then
  lock_mismatches=$(awk -v want_url="$expected_url" -v want_rev="$expected_rev" '
    function norm_url(u) {
      sub(/\?.*/, "", u)
      sub(/\/+$/, "", u)
      sub(/\.git$/, "", u)
      return u
    }
    /^name = "/ {
      pkg = $0
      sub(/^name = "/, "", pkg)
      sub(/"$/, "", pkg)
    }
    /^source = "git\+/ {
      src = $0
      sub(/^source = "git\+/, "", src)
      sub(/"$/, "", src)
      hash = src
      sub(/^[^#]*#/, "", hash)
      raw_url = src
      sub(/#.*/, "", raw_url)
      u = norm_url(raw_url)
      if (u == want_url || pkg == "rune" || pkg ~ /^rune[-_]/) {
        seen++
        if (u != want_url || index(hash, want_rev) != 1) {
          printf "  %s: %s#%s (expected %s#%s)\n", pkg, u, hash, want_url, want_rev
        }
      }
    }
    END {
      if (seen == 0) {
        print "  no locked Rune git packages found"
      }
    }
  ' "$LOCK")
  if [ -n "$lock_mismatches" ]; then
    echo "check-rune-pins: $LOCK disagrees with manifest Rune pin:" >&2
    printf '%s\n' "$lock_mismatches" >&2
    errors=$((errors + 1))
  fi
fi

if [ "$errors" -ne 0 ]; then
  exit 1
fi

rc=0
CARGO_TERM_COLOR=never cargo check --offline --manifest-path "$M2" > "$out_tmp" 2>&1 || rc=$?
if [ "$rc" -ne 0 ]; then
  cat "$out_tmp" >&2
  echo "check-rune-pins: cargo check --offline --manifest-path $M2 failed (exit $rc)" >&2
  exit "$rc"
fi

if grep -Eiq 'patch .* was not used' "$out_tmp"; then
  cat "$out_tmp" >&2
  echo "check-rune-pins: unused [patch.crates-io] warning detected" >&2
  exit 1
fi

echo "Rune pins agree ($expected_url @ $expected_rev)"
