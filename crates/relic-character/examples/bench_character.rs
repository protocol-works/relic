//! Repeatable timing of character synthesis.
//!
//! ```bash
//! cargo run -p relic-character --example bench_character --release
//! ```

use std::time::Instant;

use relic_character::{
    CreatureBlueprint, GeneratedCharacter, HumanoidBodyParams, build_creature, build_humanoid,
};

const RUNS: usize = 15;

fn bench(name: &str, build: impl Fn() -> GeneratedCharacter) {
    let mut times = Vec::with_capacity(RUNS);
    let mut size = (0, 0);
    for _ in 0..RUNS {
        let start = Instant::now();
        let character = build();
        times.push(start.elapsed().as_secs_f64() * 1e3);
        size = (
            character.total_vertex_count(),
            character.total_triangle_count(),
        );
    }
    times.sort_by(f64::total_cmp);
    println!(
        "{name:<18} median {:>7.2} ms   p90 {:>7.2} ms   {} verts, {} tris",
        times[RUNS / 2],
        times[RUNS * 9 / 10],
        size.0,
        size.1
    );
}

fn main() {
    let person = HumanoidBodyParams::new();
    bench("humanoid", || build_humanoid(&person));
    bench("humanoid coarse", || {
        build_humanoid(&person.with_voxel_size(0.030))
    });
    let hound = CreatureBlueprint::quadruped_hound();
    bench("quadruped_hound", || build_creature(&hound));
}
