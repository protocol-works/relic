#!/usr/bin/env bash
# Run the full repo verification suite (guardrails, root workspace default + compute,
# and excluded relic-rune + rune-embed packages). Must pass before opening a pull request.
set -euo pipefail

cd "$(dirname "$0")/.."

step() {
    local name="$1"
    shift
    echo "==> ${name}"
    "$@"
    echo "✓ ${name}"
}

step "file-size" ./scripts/file-size.sh
step "hygiene" ./scripts/check-hygiene.sh
step "rune-pins" ./scripts/check-rune-pins.sh

step "fmt" cargo fmt --all --check
step "fmt-relic-rune" env CARGO_NET_OFFLINE=true cargo fmt --manifest-path crates/relic-rune/Cargo.toml --check
step "fmt-rune-embed" env CARGO_NET_OFFLINE=true cargo fmt --manifest-path examples/rune-embed/Cargo.toml --check

step "clippy" cargo clippy --workspace --all-targets -- -D warnings
step "test" cargo test --workspace
step "doc" env RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

step "clippy-compute" cargo clippy -p relic-render -p relic -p relic-example-demo --features compute --all-targets -- -D warnings
step "test-compute" cargo test -p relic-render -p relic -p relic-example-demo --features compute
step "doc-compute" env RUSTDOCFLAGS="-D warnings" cargo doc -p relic-render -p relic --features compute --no-deps

step "clippy-image" cargo clippy -p relic-image -p relic --features relic/image --all-targets -- -D warnings
step "test-image" cargo test -p relic-image
step "clippy-ktx2" cargo clippy -p relic-image -p relic --features relic/ktx2 --all-targets -- -D warnings
step "test-ktx2" cargo test -p relic-image --features ktx2
step "clippy-webp" cargo clippy -p relic-image -p relic --features relic/webp --all-targets -- -D warnings
step "test-webp" cargo test -p relic-image --features webp
step "doc-image-formats" env RUSTDOCFLAGS="-D warnings" cargo doc -p relic-image -p relic --features relic/ktx2,relic/webp --no-deps

step "clippy-rune" cargo clippy --offline --manifest-path examples/rune-embed/Cargo.toml -p relic-rune -p relic-example-rune-embed --features relic-rune/compute --all-targets -- -D warnings
step "test-rune" cargo test --offline --manifest-path examples/rune-embed/Cargo.toml -p relic-rune -p relic-example-rune-embed
step "doc-rune" env RUSTDOCFLAGS="-D warnings" cargo doc --offline --manifest-path examples/rune-embed/Cargo.toml -p relic-rune -p relic-example-rune-embed --no-deps

echo "✓ all checks passed"
