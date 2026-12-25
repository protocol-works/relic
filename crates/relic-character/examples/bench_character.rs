//! Repeatable timing of character synthesis, with the phases of a humanoid build and checksums of
//! the result that show whether a change kept it bit-exact.
//!
//! ```bash
//! cargo run -p relic-character --example bench_character --release
//! cargo run -p relic-character --example bench_character --release -- --runs=5
//! ```

use std::time::Instant;

use relic_character::{
    CreatureBlueprint, GeneratedCharacter, HumanoidBodyParams, HumanoidBuildTimings,
    build_creature, build_humanoid, build_humanoid_timed,
};
use relic_core::{SkinnedMesh, Texture2D};

const RUNS: usize = 15;

/// FNV-1a over 32-bit words.
struct Checksum(u64);

impl Checksum {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn word(&mut self, word: u32) {
        self.0 = (self.0 ^ u64::from(word)).wrapping_mul(0x0100_0000_01b3);
    }

    fn mesh(&mut self, mesh: &SkinnedMesh) {
        for v in &mesh.base_mesh.vertices {
            for f in v.pos.iter().chain(&v.normal).chain(&v.uv) {
                self.word(f.to_bits());
            }
        }
        for &i in &mesh.base_mesh.indices {
            self.word(u32::from(i));
        }
        for joint in mesh.joints.iter().flatten() {
            self.word(u32::from(*joint));
        }
        for weight in mesh.weights.iter().flatten() {
            self.word(weight.to_bits());
        }
    }

    fn texture(&mut self, texture: Option<&Texture2D>) {
        for &byte in texture.map_or(&[][..], Texture2D::rgba) {
            self.word(u32::from(byte));
        }
    }
}

/// Checksums of the meshes and of the painted maps of `character`.
fn checksums(character: &GeneratedCharacter) -> (u64, u64) {
    let (mut meshes, mut maps) = (Checksum::new(), Checksum::new());
    meshes.mesh(&character.body_mesh);
    for mesh in &character.accent_meshes {
        meshes.mesh(mesh);
    }
    for m in std::iter::once(&character.body_maps).chain(&character.accent_maps) {
        maps.texture(m.color.as_ref());
        maps.texture(m.normal.as_ref());
        maps.texture(m.occlusion_roughness.as_ref());
    }
    (meshes.0, maps.0)
}

fn median(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn bench(name: &str, runs: usize, build: impl Fn() -> GeneratedCharacter) {
    let mut times = Vec::with_capacity(runs);
    let mut last = None;
    for _ in 0..runs {
        let start = Instant::now();
        let character = build();
        times.push(start.elapsed().as_secs_f64() * 1e3);
        last = Some(character);
    }
    let Some(character) = last else { return };
    times.sort_by(f64::total_cmp);
    let (meshes, maps) = checksums(&character);
    println!(
        "{name:<18} median {:>7.2} ms   min {:>7.2} ms   p90 {:>7.2} ms   {} verts, {} tris   meshes={meshes:016x} maps={maps:016x}",
        times[runs / 2],
        times[0],
        times[runs * 9 / 10],
        character.total_vertex_count(),
        character.total_triangle_count(),
    );
}

/// A phase name and how to read it.
type Phase = (&'static str, fn(&HumanoidBuildTimings) -> f64);

const PHASES: [Phase; 8] = [
    ("body surface", |t| t.body_surface_ms),
    ("head surface", |t| t.head_surface_ms),
    ("neck seam", |t| t.seam_ms),
    ("skin weights", |t| t.skin_weights_ms),
    ("surface detail", |t| t.surface_detail_ms),
    ("· paint skin", |t| t.paint_skin_ms),
    ("· hair", |t| t.hair_ms),
    ("· garments", |t| t.garments_ms),
];

fn main() {
    let runs = std::env::args()
        .find_map(|arg| arg.strip_prefix("--runs=")?.parse().ok())
        .unwrap_or(RUNS)
        .max(1);
    let person = HumanoidBodyParams::new();
    bench("humanoid", runs, || build_humanoid(&person));
    let timings: Vec<_> = (0..runs).map(|_| build_humanoid_timed(&person).1).collect();
    for (name, phase) in PHASES {
        let ms = median(timings.iter().map(phase).collect());
        println!("   {name:<15} median {ms:>7.2} ms");
    }
    bench("humanoid coarse", runs, || {
        build_humanoid(&person.with_voxel_size(0.030))
    });
    bench("humanoid random 7", runs, || {
        build_humanoid(&HumanoidBodyParams::random(7))
    });
    for (name, creature) in [
        ("quadruped_hound", CreatureBlueprint::quadruped_hound()),
        ("hexapod_stalker", CreatureBlueprint::hexapod_stalker()),
    ] {
        bench(name, runs, || build_creature(&creature));
    }
}
