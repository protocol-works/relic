# relic

The facade crate for [Relic](https://github.com/protocol-works/relic) — a small, portable,
embeddable 3D engine on `wgpu` + `glam`. Re-exports `relic-core` (as `relic::core`),
`relic-render` (`relic::render`), and `relic-physics` (`relic::physics`), plus a `prelude`:

```rust
use relic::prelude::*;
```

See the [project README](../../README.md). Licensed under MIT OR Apache-2.0.
