#!/usr/bin/env bash
# Verifies every Rune git dependency across crates/relic-render/Cargo.toml,
# crates/relic-rune/Cargo.toml, examples/rune-embed/Cargo.toml, and crates/relic-xr/Cargo.toml
# shares one identical (git URL, rev), matches Cargo.lock, examples/rune-embed/Cargo.lock, and
# crates/relic-xr/Cargo.lock, and produces zero
# `Patch ... was not used` warnings under `cargo check --offline`.
set -euo pipefail

cd "$(dirname "$0")/.."

M0="crates/relic-render/Cargo.toml"
M1="crates/relic-rune/Cargo.toml"
M2="examples/rune-embed/Cargo.toml"
M3="crates/relic-xr/Cargo.toml"
LOCK_ROOT="Cargo.lock"
LOCK_EMBED="examples/rune-embed/Cargo.lock"
LOCK_XR="crates/relic-xr/Cargo.lock"

for f in "$M0" "$M1" "$M2" "$M3" "$LOCK_ROOT" "$LOCK_EMBED" "$LOCK_XR"; do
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

extract_manifest_pins "$M0" > "$pins_tmp"
extract_manifest_pins "$M1" >> "$pins_tmp"
extract_manifest_pins "$M2" >> "$pins_tmp"
extract_manifest_pins "$M3" >> "$pins_tmp"

errors=0
m0_count=0
m1_count=0
m2_count=0
m3_count=0

while IFS=$'\t' read -r loc sec key url rev; do
  [ -n "$loc" ] || continue
  case "$loc" in
    "$M0":*) m0_count=$((m0_count + 1)) ;;
    "$M1":*) m1_count=$((m1_count + 1)) ;;
    "$M2":*) m2_count=$((m2_count + 1)) ;;
    "$M3":*) m3_count=$((m3_count + 1)) ;;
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

for pair in "$M0:$m0_count" "$M1:$m1_count" "$M2:$m2_count" "$M3:$m3_count"; do
  manifest="${pair%%:*}"
  count="${pair##*:}"
  if [ "$count" -eq 0 ]; then
    echo "check-rune-pins: no Rune git dependency found in $manifest" >&2
    errors=$((errors + 1))
  fi
done

distinct_pins=$(awk -F'\t' '$4 != "" && $5 != "" { print $4 " @ " $5 }' "$pins_tmp" | sort -u)
pin_count=$(grep -c . <<< "$distinct_pins" || true)
if [ "$pin_count" -ne 1 ]; then
  echo "check-rune-pins: Rune git URL / rev mismatch across manifests (expected 1 shared pin, found $pin_count):" >&2
  awk -F'\t' '{ printf "  %s (%s.%s): git = %s, rev = %s\n", $1, $2, $3, $4, $5 }' "$pins_tmp" >&2
  errors=$((errors + 1))
fi

expected_url=$(awk -F'\t' 'NR == 1 { print $4 }' "$pins_tmp")
expected_rev=$(awk -F'\t' 'NR == 1 { print $5 }' "$pins_tmp")

check_lockfile() {
  local lock="$1"
  local lock_mismatches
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
      if (u == want_url || pkg == "rune" || pkg ~ /^rune[-_]/ || pkg == "procwatch") {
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
  ' "$lock")
  if [ -n "$lock_mismatches" ]; then
    echo "check-rune-pins: $lock disagrees with manifest Rune pin:" >&2
    printf '%s\n' "$lock_mismatches" >&2
    errors=$((errors + 1))
  fi
}

if [ -n "$expected_url" ] && [ -n "$expected_rev" ]; then
  check_lockfile "$LOCK_ROOT"
  check_lockfile "$LOCK_EMBED"
  check_lockfile "$LOCK_XR"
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
