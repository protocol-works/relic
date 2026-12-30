//! Collection, retained static GPU buffer tracking, and per-frame upload of the line, sprite, and
//! point instances rendered by [`Renderer`].
//!
//! When `scene.lines()` (without dynamic wireframe mesh overlays) or `scene.points()` have not
//! changed since their GPU buffers were last populated (`scene.primitives_revision()`, entry
//! draw settings, node world transforms, visibility, and resolved point textures all match),
//! [`RetainedPrims`] skips CPU vertex/instance transformation and `StagingBelt` buffer re-uploads,
//! updating only the camera and fog uniform blocks.

use glam::Mat4;
use relic_core::{BlendMode, Camera, Fog, LineEntry, PointsEntry, Scene};

use crate::context::TargetFormats;
use crate::irradiance_volume::LitFrameBindings;
use crate::line::{LinePass, LineVertex};
use crate::points::{PointInstance, PointsPass};
use crate::sprite::SpritePass;

use super::pipeline_key::line_blend;
use super::{LineDraw, PrimDraw, Renderer};

#[derive(Debug, Default)]
struct RetainedLines {
    valid: bool,
    recorded_this_view: bool,
    active_this_view: bool,
    scene_id: u64,
    primitives_revision: u64,
    formats_generation: u64,
    entries: Vec<(LineEntry, bool, Mat4)>,
    opaque_draws: Vec<LineDraw>,
    transparent_draws: Vec<LineDraw>,
    segment_count: u32,
}

#[derive(Debug, Default)]
struct RetainedPoints {
    valid: bool,
    recorded_this_view: bool,
    active_this_view: bool,
    scene_id: u64,
    primitives_revision: u64,
    formats_generation: u64,
    entries: Vec<(PointsEntry, bool, Mat4, Option<u64>)>,
    draws: Vec<PrimDraw>,
    point_count: u32,
}

/// Retained static GPU vertex/instance buffer tracker for [`Scene::lines`] and [`Scene::points`].
#[derive(Debug, Default)]
pub(super) struct RetainedPrims {
    lines: RetainedLines,
    points: RetainedPoints,
    resolved_point_tex: Vec<Option<u64>>,
}

impl RetainedPrims {
    #[inline]
    pub(super) fn begin_view(&mut self) {
        self.lines.recorded_this_view = false;
        self.lines.active_this_view = false;
        self.points.recorded_this_view = false;
        self.points.active_this_view = false;
        self.resolved_point_tex.clear();
    }

    #[inline]
    pub(super) fn invalidate(&mut self) {
        self.lines.valid = false;
        self.lines.recorded_this_view = false;
        self.lines.active_this_view = false;
        self.points.valid = false;
        self.points.recorded_this_view = false;
        self.points.active_this_view = false;
    }

    #[inline]
    pub(super) fn active_line_segments(&self, dynamic_vert_len: usize) -> u32 {
        if self.lines.active_this_view {
            self.lines.segment_count
        } else {
            (dynamic_vert_len / 2) as u32
        }
    }

    #[inline]
    pub(super) fn active_point_count(&self, dynamic_point_len: usize) -> u32 {
        if self.points.active_this_view {
            self.points.point_count
        } else {
            dynamic_point_len as u32
        }
    }
}

impl Renderer {
    /// Collects [`Scene::lines`] into [`Self::line_verts`] and line draw lists, or reuses the
    /// already-uploaded [`LinePass`] vertex buffer when all line segments and node transforms are
    /// unchanged and no wireframe meshes were emitted earlier in the view.
    pub(super) fn collect_scene_lines(
        &mut self,
        scene: &Scene,
        worlds: &[Mat4],
        visible_nodes: &[bool],
    ) {
        let entries = scene.lines();
        if entries.is_empty() {
            return;
        }
        let wireframes_emitted = !self.line_verts.is_empty();
        #[cfg(feature = "wide-lines")]
        let any_wide = entries
            .iter()
            .any(|e| e.width > 0.0 && visible_nodes.get(e.node.index()).copied().unwrap_or(false));
        #[cfg(not(feature = "wide-lines"))]
        let any_wide = false;

        let can_retain = !wireframes_emitted && !any_wide;
        let scene_id = scene.id();
        let prim_rev = scene.primitives_revision();
        let fmt_gen = self.formats_generation;

        if can_retain
            && self.lines.is_some()
            && self.retained_prims.lines.valid
            && self.retained_prims.lines.scene_id == scene_id
            && self.retained_prims.lines.primitives_revision == prim_rev
            && self.retained_prims.lines.formats_generation == fmt_gen
            && self.retained_prims.lines.entries.len() == entries.len()
        {
            let all_match =
                self.retained_prims
                    .lines
                    .entries
                    .iter()
                    .zip(entries)
                    .all(|(cached, entry)| {
                        let vis = visible_nodes
                            .get(entry.node.index())
                            .copied()
                            .unwrap_or(false);
                        if cached.1 != vis {
                            return false;
                        }
                        if !vis {
                            return true;
                        }
                        let world = worlds
                            .get(entry.node.index())
                            .copied()
                            .unwrap_or(Mat4::IDENTITY);
                        cached.2 == world && cached.0 == entry.draw_settings()
                    });
            if all_match {
                self.opaque_line_draws
                    .extend_from_slice(&self.retained_prims.lines.opaque_draws);
                self.transparent_line_draws
                    .extend_from_slice(&self.retained_prims.lines.transparent_draws);
                self.retained_prims.lines.active_this_view = true;
                return;
            }
        }

        if can_retain {
            let total_verts: usize = entries
                .iter()
                .filter(|e| visible_nodes.get(e.node.index()).copied().unwrap_or(false))
                .map(|e| e.vertices.len())
                .sum();
            self.line_verts.reserve(total_verts);
        }

        for entry in entries {
            if !visible_nodes
                .get(entry.node.index())
                .copied()
                .unwrap_or(false)
            {
                continue;
            }
            let world = worlds
                .get(entry.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            #[cfg(feature = "wide-lines")]
            if entry.width > 0.0 {
                self.wide_lines
                    .push_entry(world, entry, line_blend(entry.blend_mode));
                continue;
            }
            let start = self.line_verts.len() as u32;
            if world == Mat4::IDENTITY {
                self.line_verts.extend(
                    entry
                        .vertices
                        .iter()
                        .map(|v| LineVertex::new(v.pos, v.color)),
                );
            } else {
                self.line_verts.extend(
                    entry
                        .vertices
                        .iter()
                        .map(|v| LineVertex::new(world.transform_point3(v.pos), v.color)),
                );
            }
            let end = self.line_verts.len() as u32;
            Self::push_line_draw(
                &mut self.opaque_line_draws,
                &mut self.transparent_line_draws,
                start..end,
                line_blend(entry.blend_mode),
                entry.depth_write,
            );
        }

        if can_retain {
            let rl = &mut self.retained_prims.lines;
            rl.valid = false;
            rl.recorded_this_view = !self.line_verts.is_empty();
            rl.scene_id = scene_id;
            rl.primitives_revision = prim_rev;
            rl.formats_generation = fmt_gen;
            rl.entries.clear();
            rl.entries.reserve(entries.len());
            for entry in entries {
                let vis = visible_nodes
                    .get(entry.node.index())
                    .copied()
                    .unwrap_or(false);
                let world = if vis {
                    worlds
                        .get(entry.node.index())
                        .copied()
                        .unwrap_or(Mat4::IDENTITY)
                } else {
                    Mat4::IDENTITY
                };
                rl.entries.push((entry.draw_settings(), vis, world));
            }
            rl.opaque_draws.clear();
            rl.opaque_draws.extend_from_slice(&self.opaque_line_draws);
            rl.transparent_draws.clear();
            rl.transparent_draws
                .extend_from_slice(&self.transparent_line_draws);
            rl.segment_count = (self.line_verts.len() / 2) as u32;
        } else {
            self.retained_prims.lines.valid = false;
        }
    }

    /// Collects [`Scene::points`] into [`Self::point_instances`] and [`Self::points_draws`], or
    /// reuses the already-uploaded [`PointsPass`] instance buffer when all point clouds, node
    /// transforms, materials, and bound textures are unchanged.
    pub(super) fn collect_scene_points(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        worlds: &[Mat4],
        visible_nodes: &[bool],
        frame: u64,
    ) {
        let entries = scene.points();
        if entries.is_empty() {
            return;
        }
        let mut resolved_tex = std::mem::take(&mut self.retained_prims.resolved_point_tex);
        resolved_tex.clear();
        resolved_tex.reserve(entries.len());
        for entry in entries {
            let vis = visible_nodes
                .get(entry.node.index())
                .copied()
                .unwrap_or(false);
            let tex = if vis && !entry.positions.is_empty() {
                let t = self
                    .textures
                    .resolve(device, queue, scene, entry.material.texture, frame);
                if let Some(key) = t {
                    self.ensure_prim_bind_group(device, key, false, frame);
                    self.textures.record_demand(key, f32::INFINITY, frame);
                }
                t
            } else {
                None
            };
            resolved_tex.push(tex);
        }

        let scene_id = scene.id();
        let prim_rev = scene.primitives_revision();
        let fmt_gen = self.formats_generation;
        if self.points.is_some()
            && self.retained_prims.points.valid
            && self.retained_prims.points.scene_id == scene_id
            && self.retained_prims.points.primitives_revision == prim_rev
            && self.retained_prims.points.formats_generation == fmt_gen
            && self.retained_prims.points.entries.len() == entries.len()
        {
            let all_match = self
                .retained_prims
                .points
                .entries
                .iter()
                .zip(entries.iter().zip(&resolved_tex))
                .all(|(cached, (entry, &tex))| {
                    let vis = visible_nodes
                        .get(entry.node.index())
                        .copied()
                        .unwrap_or(false);
                    if cached.1 != vis {
                        return false;
                    }
                    if !vis {
                        return true;
                    }
                    let world = worlds
                        .get(entry.node.index())
                        .copied()
                        .unwrap_or(Mat4::IDENTITY);
                    cached.2 == world && cached.3 == tex && cached.0 == entry.draw_settings()
                });
            if all_match {
                self.points_draws
                    .extend_from_slice(&self.retained_prims.points.draws);
                self.retained_prims.points.active_this_view = true;
                self.retained_prims.resolved_point_tex = resolved_tex;
                return;
            }
        }

        let total_pts: usize = entries
            .iter()
            .filter(|e| visible_nodes.get(e.node.index()).copied().unwrap_or(false))
            .map(|e| e.positions.len())
            .sum();
        self.point_instances.reserve(total_pts);

        for (entry, &tex) in entries.iter().zip(&resolved_tex) {
            if !visible_nodes
                .get(entry.node.index())
                .copied()
                .unwrap_or(false)
                || entry.positions.is_empty()
            {
                continue;
            }
            let world = worlds
                .get(entry.node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let is_identity = world == Mat4::IDENTITY;
            let scale = if is_identity {
                1.0
            } else {
                world.to_scale_rotation_translation().0.abs().max_element()
            };
            let mat = entry.material;
            let start = self.point_instances.len() as u32;
            let uniform_attrs = entry.sizes.is_empty() && entry.colors.is_empty();
            if uniform_attrs {
                let color = [mat.color[0], mat.color[1], mat.color[2], mat.opacity];
                let signed_size = if mat.size_attenuation {
                    (mat.size * scale).max(0.0)
                } else {
                    -mat.size.abs()
                };
                if is_identity {
                    self.point_instances.extend(
                        entry
                            .positions
                            .iter()
                            .map(|&p| PointInstance::new(p, signed_size, color)),
                    );
                } else {
                    self.point_instances
                        .extend(entry.positions.iter().map(|&p| {
                            PointInstance::new(world.transform_point3(p), signed_size, color)
                        }));
                }
            } else {
                for (i, &p) in entry.positions.iter().enumerate() {
                    let size_mul = entry.sizes.get(i).copied().unwrap_or(1.0);
                    let c = entry.colors.get(i).copied().unwrap_or([1.0; 4]);
                    let color = [
                        mat.color[0] * c[0],
                        mat.color[1] * c[1],
                        mat.color[2] * c[2],
                        mat.opacity * c[3],
                    ];
                    let pos = if is_identity {
                        p
                    } else {
                        world.transform_point3(p)
                    };
                    self.point_instances.push(if mat.size_attenuation {
                        PointInstance::world(pos, mat.size * size_mul * scale, color)
                    } else {
                        PointInstance::screen_px(pos, mat.size * size_mul, color)
                    });
                }
            }
            let end = self.point_instances.len() as u32;
            if start == end {
                continue;
            }
            let draw = PrimDraw {
                range: start..end,
                tex,
                additive: mat.blend_mode == BlendMode::Additive,
                depth_write: mat.depth_write,
                probe_lit: mat.probe_light,
            };
            match self.points_draws.last_mut() {
                Some(last)
                    if last.range.end == start
                        && last.tex == draw.tex
                        && last.additive == draw.additive
                        && last.depth_write == draw.depth_write
                        && last.probe_lit == draw.probe_lit =>
                {
                    last.range.end = end;
                }
                _ => self.points_draws.push(draw),
            }
        }

        let rp = &mut self.retained_prims.points;
        rp.valid = false;
        rp.recorded_this_view = !self.point_instances.is_empty();
        rp.scene_id = scene_id;
        rp.primitives_revision = prim_rev;
        rp.formats_generation = fmt_gen;
        rp.entries.clear();
        rp.entries.reserve(entries.len());
        for (entry, &tex) in entries.iter().zip(&resolved_tex) {
            let vis = visible_nodes
                .get(entry.node.index())
                .copied()
                .unwrap_or(false);
            let world = if vis {
                worlds
                    .get(entry.node.index())
                    .copied()
                    .unwrap_or(Mat4::IDENTITY)
            } else {
                Mat4::IDENTITY
            };
            rp.entries.push((entry.draw_settings(), vis, world, tex));
        }
        rp.draws.clear();
        rp.draws.extend_from_slice(&self.points_draws);
        rp.point_count = self.point_instances.len() as u32;
        self.retained_prims.resolved_point_tex = resolved_tex;
    }

    /// Uploads this frame's lines, sprites and points, creating each pass on first use, and
    /// points the three passes and the main view's mirrors at the probe volume of `lit`.
    pub(super) fn upload_prims(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: Option<&mut wgpu::CommandEncoder>,
        camera: &Camera,
        right_camera: Option<&Camera>,
        formats: TargetFormats,
        fog: Option<Fog>,
        lit: &LitFrameBindings,
    ) {
        let mut uploader =
            crate::upload::BufferUploader::new(&mut self.staging_belt, encoder, queue);
        let volume = lit.irradiance.as_ref();
        let tint_fog = lit.tints_fog();
        self.offscreen
            .set_mirror_probe_light(device, &mut uploader, lit);

        if self.retained_prims.lines.active_this_view {
            if let Some(lines) = &mut self.lines {
                lines.upload_uniforms_only(&mut uploader, camera, fog);
                lines.set_probe_light(device, &mut uploader, volume, tint_fog);
            }
        } else if !self.line_verts.is_empty() {
            let lines = self.lines.get_or_insert_with(|| {
                LinePass::with_hook(device, formats, 4096, self.color_hook.as_ref())
            });
            lines.ensure_capacity(device, self.line_verts.len());
            lines.upload_with(&mut uploader, camera, fog, &self.line_verts);
            lines.set_probe_light(device, &mut uploader, volume, tint_fog);
            self.retained_prims.lines.valid = self.retained_prims.lines.recorded_this_view;
        } else if let Some(lines) = &mut self.lines {
            lines.upload_with(&mut uploader, camera, fog, &[]);
            lines.set_probe_light(device, &mut uploader, volume, tint_fog);
            self.retained_prims.lines.valid = false;
        }

        if !self.sprite_instances.is_empty() {
            let sprites = self.sprites.get_or_insert_with(|| {
                SpritePass::with_hook(device, formats, 256, self.color_hook.as_ref())
            });
            sprites.ensure_capacity(device, self.sprite_instances.len());
            sprites.upload_with(&mut uploader, camera, fog, &self.sprite_instances);
            sprites.set_probe_light(device, &mut uploader, volume, tint_fog);
        } else if let Some(sprites) = &mut self.sprites {
            sprites.upload_with(&mut uploader, camera, fog, &[]);
            sprites.set_probe_light(device, &mut uploader, volume, tint_fog);
        }

        // Constant-size points measure pixels of the image shown, which while TAA upscales the
        // main view is the output, not the smaller target the scene renders into.
        let point_viewport = match self.lit_frame.upscaled_output {
            Some(output) if self.offscreen.pass.is_none() => output,
            _ => self.viewport,
        };
        #[cfg(feature = "wide-lines")]
        self.wide_lines.upload_with(
            device,
            &mut uploader,
            camera,
            (
                point_viewport[0].max(1.0) as u32,
                point_viewport[1].max(1.0) as u32,
            ),
            formats,
            fog,
            self.color_hook.as_ref(),
        );
        if self.retained_prims.points.active_this_view {
            if let Some(points) = &mut self.points {
                points.upload_uniforms_only(
                    &mut uploader,
                    camera,
                    right_camera,
                    point_viewport,
                    fog,
                );
                points.set_probe_light(device, &mut uploader, volume, tint_fog);
            }
        } else if !self.point_instances.is_empty() {
            let mv = self.multiview_mask;
            let points = self.points.get_or_insert_with(|| {
                PointsPass::new_with_multiview(device, formats, 1024, mv, self.color_hook.as_ref())
            });
            points.ensure_capacity(device, self.point_instances.len());
            points.upload_with_right(
                &mut uploader,
                camera,
                right_camera,
                point_viewport,
                fog,
                &self.point_instances,
            );
            points.set_probe_light(device, &mut uploader, volume, tint_fog);
            self.retained_prims.points.valid = self.retained_prims.points.recorded_this_view;
        } else if let Some(points) = &mut self.points {
            points.upload_with_right(
                &mut uploader,
                camera,
                right_camera,
                point_viewport,
                fog,
                &[],
            );
            points.set_probe_light(device, &mut uploader, volume, tint_fog);
            self.retained_prims.points.valid = false;
        }
    }
}
