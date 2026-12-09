# Common commands for developing and running Relic.

default: demo

# Launch the interactive 60-120fps 3D demo window (with opt-in WebGPU compute enabled)
demo *ARGS:
    cargo run -p relic-example-demo --features compute --release -- {{ARGS}}

# Render the headless 6-material studio showcase PNG
hello *ARGS:
    cargo run -p relic-example-hello --release -- {{ARGS}}

# Render the headless procedural curve/shape/sweep geometry gallery PNG (`--font Font.ttf` adds 3D text)
geometry *ARGS:
    cargo run -p relic-example-geometry --release -- {{ARGS}}

# Render the headless 3D metallic gold RELIC sculpture PNG
hero *ARGS:
    cargo run -p relic-example-hero --release -- {{ARGS}}

# Run the standalone zero-copy Rune UI embedding example
rune-embed *ARGS:
    cargo run --manifest-path examples/rune-embed/Cargo.toml --release -- {{ARGS}}

# Run the full CI verification suite (fmt, clippy, test, doc)
check:
    ./scripts/check.sh

# Run workspace tests
test *ARGS:
    cargo test --workspace {{ARGS}}
