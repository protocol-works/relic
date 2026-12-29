//! GPU tests of which surfaces temporal anti-aliasing drops the history of while something in the scene
//! moves: neither cutouts nor films that stand still, and all of those that would leave a trail.
//!
//! Skips (passes) when no GPU adapter is available, e.g. on CI runners or in sandboxes.

#![forbid(unsafe_code)]

mod taa_support;

use relic_core::glam::{Mat4, Quat, Vec3};
use relic_core::{
    BlendMode, BoxGeometry, InstancedMesh, Mesh, NodeId, PerspectiveCamera, PlaneGeometry, Scene,
    StandardMaterial, Texture2D, TextureId,
};
use relic_render::GpuContext;
use taa_support::*;

/// The middle of the picture, away from [`mover`].
fn middle() -> (std::ops::Range<u32>, std::ops::Range<u32>) {
    (W / 4..W / 4 * 3, H / 4..H / 4 * 3)
}

/// Turns a plane that lies on the ground to face the eye.
fn upright() -> Quat {
    Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)
}

/// A small box in the corner of the picture, for something to move.
fn mover(scene: &mut Scene) -> NodeId {
    scene.add_mesh(
        Mesh::new(
            BoxGeometry::cube(0.2),
            StandardMaterial::emissive_hex(0xffffff, 0.5),
        )
        .with_xyz(-1.8, 1.2, 0.0),
    )
}

fn move_it(scene: &mut Scene, node: NodeId, step: u32) {
    if let Some(t) = scene.transform_mut(node) {
        t.position.x = -1.8 + 0.01 * step as f32;
    }
}

/// `count` times `count` leaves with gaps of their own size between them, on an otherwise clear texture.
fn foliage(scene: &mut Scene, count: u32) -> TextureId {
    let side = count * 8;
    let texels = (0..side * side).flat_map(|i| {
        let leaf = [i % side, i / side].map(|at| (at / 4).is_multiple_of(2)) == [true; 2];
        [255, 255, 255, if leaf { 255 } else { 0 }]
    });
    scene.add_texture(Texture2D::from_rgba8(
        side,
        side,
        texels.collect::<Vec<u8>>(),
    ))
}

/// The leaves of [`foliage`] on a sheet of `size` as a small sheet each, which is solid.
fn solid_leaves(count: u32, size: f32, paint: StandardMaterial, turn: Quat) -> InstancedMesh {
    let step = size / count as f32;
    let at = (0..count * count).map(|i| {
        let place = |k: u32| (k as f32 + 0.25) * step - size / 2.0;
        let at = Vec3::new(place(i % count), -place(i / count), 0.0);
        Mat4::from_rotation_translation(turn * upright(), turn * at)
    });
    InstancedMesh::from_matrices(PlaneGeometry::new(step * 0.5, step * 0.5), paint, at)
}

/// The same leaves twice: cut out of one sheet, and as a small sheet each, which is solid.
#[test]
fn cutouts_that_stand_still_are_as_steady_as_solid_meshes_while_something_moves() {
    let Some(gpu) = gpu() else { return };
    let turn = Quat::from_rotation_z(0.11);
    let paint = StandardMaterial::emissive_hex(0xffffff, 0.6);
    let of = |cutout: bool, instanced: bool| {
        let mut scene = Scene::new().with_background(0x101010);
        let sheet = PlaneGeometry::new(2.4, 2.4);
        let cut = paint
            .with_albedo_map(foliage(&mut scene, 24))
            .with_alpha_cutoff(0.5);
        if !cutout {
            scene.add_instanced_mesh(solid_leaves(24, 2.4, paint, turn));
        } else if instanced {
            let at = [Mat4::from_quat(turn * upright())];
            scene.add_instanced_mesh(InstancedMesh::from_matrices(sheet, cut, at));
        } else {
            scene.add_mesh(Mesh::new(sheet, cut).with_rotation(turn * upright()));
        }
        let node = mover(&mut scene);
        unrest(&gpu, scene, &camera(), middle(), |s, step| {
            move_it(s, node, step)
        })
        .0
    };
    let [one, many, solid] = [(true, false), (true, true), (false, true)].map(|(c, i)| of(c, i));
    eprintln!("leaves cut out {one:.4}, instanced {many:.4}, solid {solid:.4}");
    assert!(solid > 0.001, "there is something to steady: {solid}");
    for cutout in [one, many] {
        assert!(cutout < 1.1 * solid, "{cutout} against {solid}");
    }
}

fn slide(scene: &mut Scene, node: NodeId, step: u32) {
    if let Some(t) = scene.transform_mut(node) {
        t.position.x = -1.0 + step as f32 * 0.2;
    }
}

/// How far a running view of [`wall`] with one thing `add`ed to it is from supersampled frames without
/// any history, as means over eight frames, each after `edit` changed it: where the thing is, and
/// where it was in the last frame and is no more.
fn off_truth(
    gpu: &GpuContext,
    add: impl Fn(&mut Scene) -> NodeId,
    edit: impl Fn(&mut Scene, NodeId, u32),
) -> (f32, f32) {
    let cam = camera();
    let mut scene = wall();
    let node = add(&mut scene);
    let mut rig = Box::new(Rig::new(gpu, W, H, 1));
    let mut fine = Box::new(Rig::new(gpu, W * SS, H * SS, 1));
    let mut truth = |scene: &Scene| fine.render(scene, &cam, bare()).downsample(SS);
    edit(&mut scene, node, 0);
    rig.converge(&scene, &cam, taa());
    scene.graph_mut().set_visible(node, false);
    let backdrop = truth(&scene);
    scene.graph_mut().set_visible(node, true);
    let covers = |frame: &Frame| -> Vec<bool> {
        std::iter::zip(&frame.rgb, &backdrop.rgb)
            .map(|(a, b)| (0..3).any(|c| (a[c] - b[c]).abs() > 0.02))
            .collect()
    };
    let mut before = covers(&truth(&scene));
    let (mut on, mut left) = ([0.0_f32, 1e-6], [0.0_f32, 1e-6]);
    for step in 1..=8 {
        edit(&mut scene, node, step);
        let shown = rig.render(&scene, &cam, taa());
        let truth = truth(&scene);
        let now = covers(&truth);
        for i in 0..W * H {
            let sum = match (now[i as usize], before[i as usize]) {
                (true, _) => &mut on,
                (false, true) => &mut left,
                (false, false) => continue,
            };
            sum[0] += (shown.luma(i % W, i / W) - truth.luma(i % W, i / W)).abs();
            sum[1] += 1.0;
        }
        before = now;
    }
    (on[0] / on[1], left[0] / left[1])
}

/// Motion vectors carry a cutout, but smear what shows between its leaves: it keeps its mark.
#[test]
fn a_cutout_that_moves_leaves_less_of_a_trail_than_solid_leaves() {
    let Some(gpu) = gpu() else { return };
    let paint = StandardMaterial::from_hex(0xffa040);
    let cut = |scene: &mut Scene| {
        let paint = paint
            .with_albedo_map(foliage(scene, 10))
            .with_alpha_cutoff(0.5);
        let sheet = PlaneGeometry::new(1.4, 1.4);
        scene.add_mesh(Mesh::new(sheet, paint).with_rotation(upright()))
    };
    let solid = |s: &mut Scene| s.add_instanced_mesh(solid_leaves(10, 1.4, paint, Quat::IDENTITY));
    let cutout = off_truth(&gpu, cut, slide);
    let solid = off_truth(&gpu, solid, slide);
    eprintln!("moving leaves cut out {cutout:.4?}, solid {solid:.4?}");
    assert!(cutout.0 < 0.8 * solid.0, "{cutout:?} against {solid:?}");
    assert!(cutout.1 < 0.7 * solid.1, "{cutout:?} against {solid:?}");
}

/// A see-through layer that writes no depth; `patches` gives it a pattern of its own.
fn film(scene: &mut Scene, size: f32, opacity: f32, patches: bool) -> Mesh {
    let mut paint = StandardMaterial::from_hex(0xffa040)
        .with_opacity(opacity)
        .with_blend_mode(BlendMode::Alpha)
        .with_depth_write(false);
    if patches {
        paint = paint.with_albedo_map(foliage(scene, 24));
    }
    Mesh::new(PlaneGeometry::new(size, size), paint).with_rotation(upright())
}

/// Thin bright posts before a dark wall.
fn fence() -> Scene {
    let mut scene = Scene::new().with_background(0x808080);
    let paint = |hex| StandardMaterial::emissive_hex(hex, 0.6);
    scene.add_mesh(
        Mesh::new(BoxGeometry::new(8.0, 6.0, 0.1), paint(0x101010)).with_xyz(0.0, 0.0, -0.8),
    );
    for k in -20..=20 {
        let post = BoxGeometry::new(0.02, 3.0, 0.02);
        let slant = Quat::from_rotation_z(0.05);
        scene.add_mesh(
            Mesh::new(post, paint(0xffffff))
                .with_xyz(k as f32 * 0.12, 0.0, -0.7)
                .with_rotation(slant),
        );
    }
    scene
}

#[test]
fn a_still_film_leaves_the_history_of_what_stands_still_behind_it() {
    let Some(gpu) = gpu() else { return };
    let of = |opacity: Option<f32>| {
        let mut scene = fence();
        if let Some(opacity) = opacity {
            let film = film(&mut scene, 2.4, opacity, false).with_xyz(0.0, 0.0, -0.65);
            scene.add_mesh(film);
        }
        let node = mover(&mut scene);
        unrest(&gpu, scene, &camera(), middle(), |s, step| {
            move_it(s, node, step)
        })
        .0
    };
    let [thin, bare] = [Some(0.05), None].map(of);
    eprintln!("behind a still film {thin:.4}, without it {bare:.4}");
    assert!(bare > 0.001, "there is something to steady: {bare}");
    assert!(thin < 1.05 * bare, "{thin} against {bare}");
}

#[test]
fn what_moves_behind_a_still_film_leaves_no_trail() {
    let Some(gpu) = gpu() else { return };
    let behind = |patches: bool| {
        let add = |scene: &mut Scene| {
            let film = film(scene, 2.4, 0.5, patches).with_xyz(0.0, 0.0, 0.6);
            scene.add_mesh(film);
            let paint = StandardMaterial::from_hex(0x3060ff).with_roughness(0.8);
            scene.add_mesh(Mesh::new(BoxGeometry::cube(0.5), paint))
        };
        off_truth(&gpu, add, slide)
    };
    let [plain, patched] = [false, true].map(behind);
    eprintln!("a box behind a plain film {plain:.4?}, behind a patched one {patched:.4?}");
    // Without any mark it is 0.0107 and 0.0080, and 0.053 and 0.026.
    assert!(plain.0 < 0.009 && plain.1 < 0.0065, "{plain:?}");
    assert!(patched.0 < 0.04 && patched.1 < 0.0235, "{patched:?}");
}

/// A film as a mesh of its own, or as an instance.
fn add_film(scene: &mut Scene, instanced: bool) -> NodeId {
    let film = film(scene, 1.0, 0.8, false);
    if !instanced {
        return scene.add_mesh(film);
    }
    let at = [Mat4::from_quat(upright())];
    let sheet = PlaneGeometry::new(1.0, 1.0);
    scene.add_instanced_mesh(InstancedMesh::from_matrices(sheet, film.material, at))
}

/// A film without motion vectors that moves or fades is marked wherever it is.
#[test]
fn a_film_that_changes_leaves_no_trail() {
    let Some(gpu) = gpu() else { return };
    let fade = |scene: &mut Scene, node: NodeId, step: u32| {
        if let Some(mesh) = scene.mesh_mut(node) {
            mesh.material.opacity = 0.9 - 0.1 * step as f32;
        }
    };
    let moves = off_truth(&gpu, |s| add_film(s, false), slide);
    let instance = off_truth(&gpu, |s| add_film(s, true), slide);
    let fades = off_truth(&gpu, |s| add_film(s, false), fade);
    eprintln!(
        "a film that moves {moves:.4?}, as an instance {instance:.4?}, that fades {fades:.4?}"
    );
    for (on, left) in [moves, instance] {
        assert!(on < 0.009 && left < 0.024, "{on} on it, {left} behind it");
    }
    assert!(fades.0 < 0.013, "{fades:?}");
}

/// How far a view is from supersampled frames without any history where a film stood still until
/// `change` came over it, in each of the four frames from then on. Something else moves all along.
fn left_behind(
    gpu: &GpuContext,
    add: impl Fn(&mut Scene) -> NodeId,
    change: impl Fn(&mut Scene, NodeId),
) -> [f32; 4] {
    let cam = camera();
    let mut scene = wall();
    let node = mover(&mut scene);
    let film = add(&mut scene);
    let mut rig = Box::new(Rig::new(gpu, W, H, 1));
    let mut fine = Box::new(Rig::new(gpu, W * SS, H * SS, 1));
    rig.converge(&scene, &cam, taa());
    for step in 1..=12 {
        move_it(&mut scene, node, step);
        rig.render(&scene, &cam, taa());
    }
    change(&mut scene, film);
    std::array::from_fn(|k| {
        move_it(&mut scene, node, 13 + k as u32);
        let shown = rig.render(&scene, &cam, taa());
        let truth = fine.render(&scene, &cam, bare()).downsample(SS);
        // The film covers a third of the picture's height, in its middle.
        let (columns, rows) = (W / 2 - 18..W / 2 + 18, H / 2 - 18..H / 2 + 18);
        let all = columns.flat_map(|x| rows.clone().map(move |y| (x, y)));
        let off = all.map(|(x, y)| (shown.luma(x, y) - truth.luma(x, y)).abs());
        off.sum::<f32>() / (36.0 * 36.0)
    })
}

#[test]
fn a_still_film_that_goes_leaves_nothing_behind() {
    let Some(gpu) = gpu() else { return };
    let hide = |scene: &mut Scene, film: NodeId| {
        scene.graph_mut().set_visible(film, false);
    };
    let jump = |scene: &mut Scene, film: NodeId| {
        if let Some(t) = scene.transform_mut(film) {
            t.position.x = 1.3;
        }
    };
    let sheet = |scene: &mut Scene| {
        let paint = StandardMaterial::from_hex(0xffa040)
            .with_albedo_map(foliage(scene, 10))
            .with_alpha_cutoff(0.5);
        scene.add_mesh(Mesh::new(PlaneGeometry::new(1.0, 1.0), paint).with_rotation(upright()))
    };
    let solid = |s: &mut Scene| {
        let paint = StandardMaterial::from_hex(0xffa040);
        s.add_instanced_mesh(solid_leaves(10, 1.0, paint, Quat::IDENTITY))
    };
    let off = |add: &dyn Fn(&mut Scene) -> NodeId| {
        [left_behind(&gpu, add, hide), left_behind(&gpu, add, jump)]
    };
    let film = off(&|s| add_film(s, false));
    let [_, instance] = off(&|s| add_film(s, true));
    eprintln!("left by a film {film:.4?}, by an instance that jumps {instance:.4?}");
    for frames in [film[0], film[1], instance] {
        assert!(frames.iter().all(|&off| off < 0.008), "{frames:?}");
    }
    // Cutouts have motion vectors, as solid meshes do.
    let (cutout, solid) = (off(&sheet), off(&solid));
    eprintln!("left by a cutout {cutout:.4?}, by solid leaves {solid:.4?}");
    for (cutout, solid) in std::iter::zip(cutout.as_flattened(), solid.as_flattened()) {
        assert!(*cutout < 1.1 * solid, "{cutout} against {solid}");
    }
}

/// How far a view with a patched film is from supersampled frames without any history while the eye
/// moves sideways, as the worst mean over the middle of the picture.
fn smear(gpu: &GpuContext, film_at: f32) -> f32 {
    let mut scene = wall();
    let film = film(&mut scene, 2.6, 0.5, true).with_xyz(0.0, 0.0, film_at);
    scene.add_mesh(film);
    let cam = |step: u32| {
        let x = -0.4 + step as f32 * 0.05;
        PerspectiveCamera::new(0.7, W as f32 / H as f32, 0.1, 30.0)
            .look_at(Vec3::new(x, 0.0, 4.0), Vec3::new(x, 0.0, 0.0))
            .into_camera()
    };
    let mut rig = Box::new(Rig::new(gpu, W, H, 1));
    let mut fine = Box::new(Rig::new(gpu, W * SS, H * SS, 1));
    rig.converge(&scene, &cam(0), taa());
    (1..=12).fold(0.0_f32, |worst, step| {
        let shown = rig.render(&scene, &cam(step), taa());
        let truth = fine.render(&scene, &cam(step), bare()).downsample(SS);
        let (columns, rows) = middle();
        let mut sum = 0.0;
        for x in columns.clone() {
            for y in rows.clone() {
                sum += (shown.luma(x, y) - truth.luma(x, y)).abs();
            }
        }
        worst.max(sum / (columns.len() * rows.len()) as f32)
    })
}

/// A film has no depth of its own, so TAA follows what is behind it: the pattern on a pane far before
/// that would smear, and one that lies on it goes along.
#[test]
fn a_film_is_marked_as_far_as_the_moving_eye_parts_it_from_what_it_shows() {
    let Some(gpu) = gpu() else { return };
    let (pane, dust) = (smear(&gpu, 0.5), smear(&gpu, -0.745));
    eprintln!("a pane before the wall {pane:.4}, dust on it {dust:.4}");
    // Without any mark the pane smears by 0.043; marked in full, dust flickers by 0.031.
    assert!(pane < 0.033, "{pane}");
    assert!(dust < 0.025, "{dust}");
}

/// Leaves that bend towards the eye are nearer than their mesh at rest, and marked all the same.
#[cfg(feature = "foliage-wind")]
#[test]
fn a_cutout_that_sways_towards_the_eye_is_marked_where_it_is() {
    let Some(gpu) = gpu() else { return };
    let add = |scene: &mut Scene| {
        scene.wind = relic_core::WindConfig::new()
            .with_direction(Vec3::Z)
            .with_strength(1.0);
        let paint = StandardMaterial::from_hex(0xffa040)
            .with_albedo_map(foliage(scene, 2))
            .with_alpha_cutoff(0.5)
            .with_wind_sway(1.0);
        // It bends above its middle.
        scene.add_mesh(Mesh::new(BoxGeometry::new(1.6, 2.4, 0.01), paint))
    };
    let sways = off_truth(&gpu, add, |s, _, step| s.time = 4.0 + step as f32 * 0.02);
    eprintln!("leaves that sway towards the eye {sways:.4?}");
    // Marked where the mesh is at rest, it leaves 0.064.
    assert!(sways.1 < 0.053, "{sways:?}");
}
