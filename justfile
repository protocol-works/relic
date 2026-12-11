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

# Build the Rune studio for the browser (WebGPU), serve it locally and open it (`PORT=9000 just run-web --dev`)
run-web *FLAGS:
    #!/usr/bin/env bash
    set -euo pipefail
    ./scripts/web-build.sh examples/rune-embed/target/web {{FLAGS}}
    port=${PORT:-8000}
    url="http://localhost:$port"
    python3 -m http.server "$port" --bind 127.0.0.1 -d examples/rune-embed/target/web >/dev/null 2>&1 &
    server=$!
    trap 'kill "$server" 2>/dev/null || true' EXIT
    sleep 1
    if ! kill -0 "$server" 2>/dev/null; then
        echo "run-web: could not serve on port $port (already in use?); try PORT=9000 just run-web" >&2
        exit 1
    fi
    echo "run-web: serving $url (Ctrl-C to stop)"
    if command -v open >/dev/null; then open "$url"; elif command -v xdg-open >/dev/null; then xdg-open "$url"; fi
    wait "$server"

# Build the Rune studio as a static WebGPU site only (examples/rune-embed/target/web by default)
build-web *ARGS:
    ./scripts/web-build.sh {{ARGS}}

# Run the full CI verification suite (fmt, clippy, test, doc)
check:
    ./scripts/check.sh

# Run workspace tests
test *ARGS:
    cargo test --workspace {{ARGS}}
