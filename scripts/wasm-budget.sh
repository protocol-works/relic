#!/usr/bin/env bash
# Measures `relic-render` wasm32-unknown-unknown --release code size (`default` vs
# `--no-default-features`) in raw and gzip bytes, reports linked `.wasm` size when
# `examples/rune-embed` has been built for the web, and runs quick timing/stats unit tests.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

usage() {
    cat <<'EOF'
Usage: scripts/wasm-budget.sh [--skip-tests] [--help]

Builds `relic-render` for `wasm32-unknown-unknown --release` with default features
and with `--no-default-features`, reporting `.rlib` raw and gzip sizes (plus any
linked `.wasm` artifact under `examples/rune-embed` or `target/wasm32-unknown-unknown`),
and runs a quick unit-test verification of GPU/CPU timing instrumentation.

Options:
  --skip-tests   Skip the quick `cargo test -p relic-render --lib` verification
  -h, --help     Show this help message and exit
EOF
}

SKIP_TESTS=0
for arg in "$@"; do
    case "$arg" in
        -h|--help)
            usage
            exit 0
            ;;
        --skip-tests)
            SKIP_TESTS=1
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            usage >&2
            exit 2
            ;;
    esac
done

report_size() {
    local label="$1"
    local path="$2"
    local raw gzip_bytes
    raw="$(wc -c < "$path" | tr -d '[:space:]')"
    gzip_bytes="$(gzip -c "$path" | wc -c | tr -d '[:space:]')"
    printf "%-42s | %10s B (%6.1f KiB) | %10s B (%6.1f KiB) gz\n" \
        "$label" \
        "$raw" "$(awk "BEGIN { printf \"%.1f\", $raw / 1024 }")" \
        "$gzip_bytes" "$(awk "BEGIN { printf \"%.1f\", $gzip_bytes / 1024 }")"
}

build_rlib() {
    local label="$1"
    local target_dir="$2"
    shift 2
    CARGO_TARGET_DIR="$target_dir" cargo build -p relic-render --lib \
        --target wasm32-unknown-unknown --release "$@" >/dev/null
    local rlib="$target_dir/wasm32-unknown-unknown/release/librelic_render.rlib"
    if [[ ! -f "$rlib" ]]; then
        echo "Expected artifact not found: $rlib" >&2
        exit 1
    fi
    report_size "$label" "$rlib"
}

echo "=== Relic WASM Size & Pipeline Budget ==="
printf "%-42s | %-23s | %-26s\n" "Artifact" "Raw size" "Gzip size"
printf "%-42s-+-%-23s-+-%-26s\n" \
    "------------------------------------------" \
    "-----------------------" \
    "--------------------------"

build_rlib "relic-render.rlib (default)" "$ROOT/target/wasm-budget-default"
build_rlib "relic-render.rlib (--no-default-features)" "$ROOT/target/wasm-budget-slim" --no-default-features

# Report linked .wasm if already built (e.g. via `scripts/web-build.sh`).
for wasm_candidate in \
    "$ROOT/target/web/rune-embed_bg.wasm" \
    "$ROOT/examples/rune-embed/target/wasm32-unknown-unknown/release/rune-embed.wasm" \
    "$ROOT/target/wasm32-unknown-unknown/release/rune_embed.wasm"
do
    if [[ -f "$wasm_candidate" ]]; then
        report_size "linked $(basename "$wasm_candidate")" "$wasm_candidate"
    fi
done

if [[ "$SKIP_TESTS" -eq 0 ]]; then
    echo ""
    echo "=== Quick Instrumentation Unit-Test Verification ==="
    cargo test -p relic-render --lib timing::tests -- --quiet
    cargo test -p relic-render --lib renderer::stats::tests -- --quiet
fi
