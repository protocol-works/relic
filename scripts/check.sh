#!/usr/bin/env bash
# Run the same checks as CI. Must pass before opening a pull request.
set -euo pipefail

cd "$(dirname "$0")/.."

step() {
    local name="$1"
    shift
    echo "==> ${name}"
    "$@"
    echo "✓ ${name}"
}

step "fmt" cargo fmt --all --check
step "clippy" cargo clippy --workspace --all-targets -- -D warnings
step "test" cargo test --workspace
step "doc" env RUSTDOCFLAGS=-Dwarnings cargo doc --workspace --no-deps
step "clippy-compute" cargo clippy -p relic-render -p relic -p relic-example-demo --features compute --all-targets -- -D warnings
step "test-compute" cargo test -p relic-render -p relic -p relic-example-demo --features compute
step "doc-compute" env RUSTDOCFLAGS=-Dwarnings cargo doc -p relic-render -p relic --features compute --no-deps

echo "✓ all checks passed"
