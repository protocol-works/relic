# Relic workspace recipes (`just --list` to browse)

set shell := ["bash", "-euo", "pipefail", "-c"]

# List available recipes
default:
    @just --list

# Run the full local CI gate (fmt, clippy, test, doc)
check: fmt-check clippy test doc

# Format all crates
fmt:
    cargo fmt --all

# Check formatting without modifying files
fmt-check:
    cargo fmt --all --check

# Run Clippy across all targets with warnings denied
clippy:
    cargo clippy --workspace --all-targets -- -D warnings

# Run all workspace unit, GPU smoke, and doc tests
test:
    cargo test --workspace

# Run tests matching FILTER
test-one FILTER:
    cargo test --workspace {{FILTER}}

# Build rustdoc with warnings denied
doc:
    RUSTDOCFLAGS=-Dwarnings cargo doc --workspace --no-deps

# Render the minimal obelisk example to out/hello.png
hello *ARGS:
    cargo run -p relic-example-hello -- {{ARGS}}

# Render the gold RELIC hero sculpture to out/hero.png
hero *ARGS:
    cargo run -p relic-example-hero -- {{ARGS}}

# Render the gold RELIC hero sculpture with scattered tiles
hero-scatter:
    cargo run -p relic-example-hero -- --scatter

# Clean build artifacts
clean:
    cargo clean
