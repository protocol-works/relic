#!/usr/bin/env bash
# Builds the Relic × Rune studio (`examples/rune-embed`) for the browser: a static folder holding
# `index.html`, `app.js` and `app_bg.wasm` that any HTTPS host (GitHub Pages) can serve as-is.
#
# usage: scripts/web-build.sh [OUT_DIR] [RUNE_WEB_BUILD_FLAGS...]
#   OUT_DIR defaults to examples/rune-embed/target/web. Extra flags (`--dev`, `--opt`, `--names`)
#   pass straight through to Rune's own `scripts/web-build.sh`, taken from the pinned Rune checkout
#   so the build recipe always matches the Rune revision this repository depends on.
#
# needs: `rustup target add wasm32-unknown-unknown`, the `wasm-bindgen-cli` version in
# examples/rune-embed/Cargo.lock, and Python 3.11+ (`python3`, or a `python3.11`..`python3.14` on PATH).
set -euo pipefail

cd "$(dirname "$0")/.."
root=$PWD
manifest=examples/rune-embed/Cargo.toml
package=relic-example-rune-embed

out=examples/rune-embed/target/web
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then
  out=$1
  shift
fi
case "$out" in
  /*) ;;
  *) out="$root/$out" ;;
esac

# Rune's script calls `python3` and needs 3.11+ (tomllib). When the first `python3` on PATH is
# older (macOS ships 3.9), put a newer interpreter that is installed in front of it for this run.
if ! python3 -c 'import tomllib' 2>/dev/null; then
  for candidate in python3.14 python3.13 python3.12 python3.11; do
    if command -v "$candidate" >/dev/null && "$candidate" -c 'import tomllib' 2>/dev/null; then
      shim=$(mktemp -d)
      trap 'rm -rf "$shim"' EXIT
      ln -s "$(command -v "$candidate")" "$shim/python3"
      PATH="$shim:$PATH"
      break
    fi
  done
fi
if ! python3 -c 'import tomllib' 2>/dev/null; then
  echo "web-build: needs Python 3.11 or newer (found $(python3 --version 2>&1)); install one or put it first on PATH" >&2
  exit 2
fi
if ! rustup target list --installed 2>/dev/null | grep -qx wasm32-unknown-unknown; then
  echo "web-build: run 'rustup target add wasm32-unknown-unknown' first" >&2
  exit 2
fi

# Rune's build script lives beside the `rune` crate cargo already fetched for the pinned rev.
rune_manifest=$(cargo metadata --manifest-path "$manifest" --format-version 1 | python3 -c '
import json, sys
packages = json.load(sys.stdin)["packages"]
print(next(p["manifest_path"] for p in packages if p["name"] == "rune"))
')
rune_root=$(cd "$(dirname "$rune_manifest")/../.." && pwd)
rune_build="$rune_root/scripts/web-build.sh"
if [ ! -f "$rune_build" ]; then
  echo "web-build: the pinned Rune checkout has no scripts/web-build.sh ($rune_build)" >&2
  exit 1
fi

# Rune's script resolves the package from the current workspace, and `rune-embed` is its own.
# Enable WebAssembly 128-bit SIMD across `glam`, `relic-core`, `relic-physics`, and `relic-image`
# (supported by every browser shipping WebGPU). Keep Rune's default `opt-level=s` (rather than
# forcing `--size` / `opt-level=z`, which disables LLVM loop vectorization and hurts per-frame 3D
# performance) while enabling fat LTO and `panic=abort` for smaller release bundles.
is_dev=0
for arg in "$@"; do
  if [ "$arg" = "--dev" ]; then
    is_dev=1
    break
  fi
done
(
  cd examples/rune-embed
  export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-C target-feature=+simd128"
  if [ "$is_dev" -eq 0 ]; then
    export CARGO_PROFILE_RELEASE_LTO="${CARGO_PROFILE_RELEASE_LTO:-fat}"
    export CARGO_PROFILE_RELEASE_PANIC="${CARGO_PROFILE_RELEASE_PANIC:-abort}"
  fi
  bash "$rune_build" "$package" --out "$out" --no-html "$@"
)

# Safari rejects a whole module over one relaxed SIMD instruction, even in code that never runs. The
# compiler lists the features it used in the module's `target_features` section.
if grep -aq relaxed-simd "$out/app_bg.wasm"; then
  echo "web-build: app_bg.wasm contains relaxed SIMD, which Safari cannot load; a dependency enables it" >&2
  echo "web-build: look for it with: cargo tree --target wasm32-unknown-unknown -e features -i pulp" >&2
  exit 1
fi

# The page is ours: it checks for WebGPU before fetching the wasm and explains a missing GPU.
cp examples/rune-embed/web/index.html "$out/index.html"
# GitHub Pages runs Jekyll unless told otherwise; none of these files need it.
touch "$out/.nojekyll"
echo "web-build: static site ready in $out"
