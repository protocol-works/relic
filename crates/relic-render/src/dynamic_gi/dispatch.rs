//! Compute dispatch, scene depth/color capture, and fullscreen/debug-probe render encoding for
//! [`super::DynamicGiPass`].

use glam::{Mat3, Quat, Vec3};
#[cfg(feature = "compute")]
use relic_core::MAX_DYNAMIC_GI_RAYS_PER_PROBE;

use super::DynamicGiPass;
#[cfg(feature = "compute")]
use super::{GpuGiProxy, resources::ComputeResources};
use crate::target::OffscreenTarget;
use crate::timing::PassTimer;
#[cfg(feature = "compute")]
use crate::timing::sub_compute_pass_writes;

impl DynamicGiPass {
    #[cfg(feature = "compute")]
    pub(super) fn prepare_compute_buffers(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> bool {
        let Some(comp) = &mut self.compute else {
            return false;
        };
        let Some(atlases) = &self.atlases else {
            return false;
        };

        let proxies = self.extractor.proxies();
        let mut gdf_rebuilt = false;
        if proxies.len() > comp.proxy_capacity {
            let new_cap = proxies.len().next_power_of_two().max(64);
            comp.proxy_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-ddgi-proxy-buf"),
                size: (new_cap * std::mem::size_of::<GpuGiProxy>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            comp.proxy_capacity = new_cap;
            comp.gdf.invalidate_build_bg();
            comp.bind_groups = None;
            gdf_rebuilt = true;
        }
        let quad_count = proxies
            .iter()
            .filter(|p| (1.5..2.5).contains(&p.shape_params[3]))
            .count();
        if comp
            .gdf
            .ensure_caps(device, comp.proxy_capacity, quad_count)
            || gdf_rebuilt
        {
            comp.bind_groups = None;
        }
        if !proxies.is_empty() {
            queue.write_buffer(&comp.proxy_buf, 0, bytemuck::cast_slice(proxies));
        }

        let max_total_rays = atlases.probe_count * MAX_DYNAMIC_GI_RAYS_PER_PROBE;
        if comp
            .ray_buf
            .as_ref()
            .is_none_or(|(cap, _)| *cap < max_total_rays)
        {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("relic-ddgi-ray-results-buf"),
                size: u64::from(max_total_rays.max(64)) * 16,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            comp.ray_buf = Some((max_total_rays.max(64), buf));
            comp.bind_groups = None;
        }

        if comp.bind_groups.is_none()
            && let Some((_, ray_buf)) = &comp.ray_buf
        {
            let relocate_bgs = std::array::from_fn(|dst| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-ddgi-relocate-bg"),
                    layout: &comp.relocate_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: comp.proxy_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&atlases.state_view[dst]),
                        },
                    ],
                })
            });
            let sc_bgs = std::array::from_fn(|dst| {
                let prev = 1 - dst;
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-ddgi-sc-bg"),
                    layout: &comp.gdf.sc_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: comp.proxy_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&atlases.irr_view[prev]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&atlases.mom_view[prev]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(&atlases.state_view[prev]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(&comp.gdf.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: comp.gdf.surface_cache_buf[prev].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: comp.gdf.surface_cache_buf[dst].as_entire_binding(),
                        },
                    ],
                })
            });
            let trace_bgs = std::array::from_fn(|dst| {
                let prev = 1 - dst;
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-ddgi-trace-bg"),
                    layout: &comp.trace_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: comp.proxy_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: ray_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&atlases.irr_view[prev]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(&atlases.mom_view[prev]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(&atlases.state_view[dst]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: wgpu::BindingResource::TextureView(&atlases.state_view[prev]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: wgpu::BindingResource::TextureView(&comp.gdf.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: comp.gdf.owner_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: comp.gdf.surface_cache_buf[dst].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 11,
                            resource: comp.gdf.quad_buf.as_entire_binding(),
                        },
                    ],
                })
            });
            let update_bgs = std::array::from_fn(|dst| {
                let prev = 1 - dst;
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-ddgi-update-bg"),
                    layout: &comp.update_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: ray_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&atlases.irr_view[prev]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&atlases.mom_view[prev]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(&atlases.irr_view[dst]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(&atlases.mom_view[dst]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: wgpu::BindingResource::TextureView(&atlases.state_view[dst]),
                        },
                    ],
                })
            });
            comp.bind_groups = Some((relocate_bgs, sc_bgs, trace_bgs, update_bgs));
        }
        true
    }

    /// Records GPU compute probe raytracing and octahedral irradiance + Chebyshev moments updates
    /// onto `encoder` ahead of the opaque scene pass.
    pub(crate) fn encode_probe_update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        belt: &mut crate::upload::StagingBelt,
        timer: Option<&PassTimer>,
    ) {
        #[cfg(not(feature = "compute"))]
        {
            let _ = (device, queue, encoder, belt, timer);
        }
        #[cfg(feature = "compute")]
        {
            let _ = device;
            let Some(cfg) = self.pending_config else {
                return;
            };
            let (Some(comp), Some(atlases)) = (&mut self.compute, &mut self.atlases) else {
                return;
            };
            // Always apply pending incremental GDF dirty-region updates before tracing.
            comp.gdf
                .encode_build_if_dirty(device, encoder, &comp.proxy_buf, timer);
            let Some((relocate_bgs, sc_bgs, trace_bgs, update_bgs)) = &comp.bind_groups else {
                return;
            };

            let total_rays = atlases.probe_count * cfg.rays_per_probe;
            let relocate_groups = atlases.probe_count.div_ceil(64);
            let sc_groups = (self.pending_uniforms.counts[1]
                * super::gdf::SC_CARDS_PER_PROXY as u32)
                .div_ceil(64);
            let trace_groups = total_rays.div_ceil(64);
            let probe_groups = atlases.probe_count;

            if self.pending_cold_start {
                // Deterministic 3-bounce stratified cold-start bootstrap (`dst0 -> dst1 -> dst0`,
                // 3 distinct R3 rotations = 192 effective rays/probe) so Frame 0 immediately
                // reaches smooth multi-bounce steady state with bit-exact replay.
                let dst0 = 1 - atlases.active_slot;
                let dst1 = 1 - dst0;
                let base_frame = self.frame_counter;
                let set_rot = |u: &mut super::DynamicGiUniforms, f: u32| {
                    let r = frame_ray_rotation(f);
                    u.rot_row0 = [r[0].x, r[0].y, r[0].z, u.rot_row0[3]];
                    u.rot_row1 = [r[1].x, r[1].y, r[1].z, u.rot_row1[3]];
                    u.rot_row2 = [r[2].x, r[2].y, r[2].z, u.rot_row2[3]];
                };

                let mut u_boot = self.pending_uniforms;
                u_boot.grid_min_hysteresis[3] = 0.0;
                u_boot.prev_grid_min_valid[3] = 0.0;
                set_rot(&mut u_boot, base_frame);
                crate::upload::write_buffer_maybe_belt(
                    queue,
                    encoder,
                    Some(belt),
                    &self.uniform_buf,
                    0,
                    bytemuck::bytes_of(&u_boot),
                );
                Self::dispatch_relocate(encoder, comp, &relocate_bgs[dst0], relocate_groups, timer);
                encoder.copy_texture_to_texture(
                    atlases.state_tex[dst0].as_image_copy(),
                    atlases.state_tex[dst1].as_image_copy(),
                    wgpu::Extent3d {
                        width: atlases.state_size[0],
                        height: atlases.state_size[1],
                        depth_or_array_layers: 1,
                    },
                );
                Self::dispatch_one_iteration(
                    encoder,
                    comp,
                    &sc_bgs[dst0],
                    &trace_bgs[dst0],
                    &update_bgs[dst0],
                    sc_groups,
                    trace_groups,
                    probe_groups,
                    timer,
                );

                u_boot.prev_grid_min_valid = [
                    u_boot.grid_min_hysteresis[0],
                    u_boot.grid_min_hysteresis[1],
                    u_boot.grid_min_hysteresis[2],
                    1.0,
                ];
                u_boot.grid_min_hysteresis[3] = 0.50;
                set_rot(&mut u_boot, base_frame.wrapping_add(17));
                crate::upload::write_buffer_maybe_belt(
                    queue,
                    encoder,
                    Some(belt),
                    &self.uniform_buf,
                    0,
                    bytemuck::bytes_of(&u_boot),
                );
                Self::dispatch_one_iteration(
                    encoder,
                    comp,
                    &sc_bgs[dst1],
                    &trace_bgs[dst1],
                    &update_bgs[dst1],
                    sc_groups,
                    trace_groups,
                    probe_groups,
                    timer,
                );

                u_boot.grid_min_hysteresis[3] = 0.58;
                set_rot(&mut u_boot, base_frame.wrapping_add(37));
                crate::upload::write_buffer_maybe_belt(
                    queue,
                    encoder,
                    Some(belt),
                    &self.uniform_buf,
                    0,
                    bytemuck::bytes_of(&u_boot),
                );
                Self::dispatch_one_iteration(
                    encoder,
                    comp,
                    &sc_bgs[dst0],
                    &trace_bgs[dst0],
                    &update_bgs[dst0],
                    sc_groups,
                    trace_groups,
                    probe_groups,
                    timer,
                );

                crate::upload::write_buffer_maybe_belt(
                    queue,
                    encoder,
                    Some(belt),
                    &self.uniform_buf,
                    0,
                    bytemuck::bytes_of(&self.pending_uniforms),
                );
                atlases.active_slot = dst0;
                atlases.history_valid = true;
                atlases.prev_grid_min = Vec3::new(
                    self.pending_uniforms.grid_min_hysteresis[0],
                    self.pending_uniforms.grid_min_hysteresis[1],
                    self.pending_uniforms.grid_min_hysteresis[2],
                );
                self.pending_cold_start = false;
            } else if atlases.settle_frames_remaining > 0 {
                atlases.settle_frames_remaining -= 1;
                let dst = 1 - atlases.active_slot;
                crate::upload::write_buffer_maybe_belt(
                    queue,
                    encoder,
                    Some(belt),
                    &self.uniform_buf,
                    0,
                    bytemuck::bytes_of(&self.pending_uniforms),
                );
                Self::dispatch_relocate(encoder, comp, &relocate_bgs[dst], relocate_groups, timer);
                Self::dispatch_one_iteration(
                    encoder,
                    comp,
                    &sc_bgs[dst],
                    &trace_bgs[dst],
                    &update_bgs[dst],
                    sc_groups,
                    trace_groups,
                    probe_groups,
                    timer,
                );
                atlases.active_slot = dst;
                atlases.history_valid = true;
                atlases.prev_grid_min = Vec3::new(
                    self.pending_uniforms.grid_min_hysteresis[0],
                    self.pending_uniforms.grid_min_hysteresis[1],
                    self.pending_uniforms.grid_min_hysteresis[2],
                );
            } else {
                // Static converged scene: upload camera/view composite uniforms only (0 compute ms).
                crate::upload::write_buffer_maybe_belt(
                    queue,
                    encoder,
                    Some(belt),
                    &self.uniform_buf,
                    0,
                    bytemuck::bytes_of(&self.pending_uniforms),
                );
            }
        }
    }

    #[cfg(feature = "compute")]
    fn dispatch_relocate(
        encoder: &mut wgpu::CommandEncoder,
        comp: &ComputeResources,
        relocate_bg: &wgpu::BindGroup,
        relocate_groups: u32,
        timer: Option<&PassTimer>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("relic-ddgi-relocate-pass"),
            timestamp_writes: sub_compute_pass_writes(timer, "dynamic gi", "ddgi:relocate"),
        });
        pass.set_pipeline(&comp.relocate_pipeline);
        pass.set_bind_group(0, relocate_bg, &[]);
        pass.dispatch_workgroups(relocate_groups, 1, 1);
    }

    #[cfg(feature = "compute")]
    fn dispatch_one_iteration(
        encoder: &mut wgpu::CommandEncoder,
        comp: &ComputeResources,
        sc_bg: &wgpu::BindGroup,
        trace_bg: &wgpu::BindGroup,
        update_bg: &wgpu::BindGroup,
        sc_groups: u32,
        trace_groups: u32,
        probe_groups: u32,
        timer: Option<&PassTimer>,
    ) {
        if sc_groups > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("relic-ddgi-surface-cache-pass"),
                timestamp_writes: sub_compute_pass_writes(
                    timer,
                    "dynamic gi",
                    "ddgi:surface_cache",
                ),
            });
            pass.set_pipeline(&comp.gdf.sc_pipeline);
            pass.set_bind_group(0, sc_bg, &[]);
            pass.dispatch_workgroups(sc_groups, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("relic-ddgi-trace-pass"),
                timestamp_writes: sub_compute_pass_writes(timer, "dynamic gi", "ddgi:trace"),
            });
            pass.set_pipeline(&comp.trace_pipeline);
            pass.set_bind_group(0, trace_bg, &[]);
            pass.dispatch_workgroups(trace_groups, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("relic-ddgi-update-irr-pass"),
                timestamp_writes: sub_compute_pass_writes(timer, "dynamic gi", "ddgi:irradiance"),
            });
            pass.set_pipeline(&comp.update_irr_pipeline);
            pass.set_bind_group(0, update_bg, &[]);
            pass.dispatch_workgroups(probe_groups, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("relic-ddgi-update-mom-pass"),
                timestamp_writes: sub_compute_pass_writes(timer, "dynamic gi", "ddgi:moments"),
            });
            pass.set_pipeline(&comp.update_mom_pipeline);
            pass.set_bind_group(0, update_bg, &[]);
            pass.dispatch_workgroups(probe_groups, 1, 1);
        }
    }

    /// Captures single-sample copies of `target`'s opaque depth and resolved opaque color between
    /// the opaque render pass and the continuation load pass.
    pub(crate) fn capture_scene(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenTarget,
    ) {
        if !self.has_draws() {
            return;
        }
        if self.active_composite {
            self.depth_copy.capture(device, encoder, target);
            if let Some((size, fmt, dst_tex, _)) = &self.color_copy
                && (target.width(), target.height()) == *size
                && target.formats().color == *fmt
            {
                encoder.copy_texture_to_texture(
                    target.resolve_texture().as_image_copy(),
                    dst_tex.as_image_copy(),
                    wgpu::Extent3d {
                        width: size.0,
                        height: size.1,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
    }

    /// Runs the 2-stage screen-space radiance probe gather (bent-normal contact GI + 3D GDF DFAO)
    /// and depth/normal-aware spatial-temporal bilateral à-trous filter into `ss_targets`.
    pub(crate) fn encode_gather_and_filter(
        &mut self,
        _device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if !self.active_composite {
            return;
        }
        let (Some(gather_bgs), Some(filter_bgs), Some(atlases), Some(ss)) = (
            &self.gather_bgs,
            &self.filter_bgs,
            &self.atlases,
            &mut self.ss_targets,
        ) else {
            return;
        };
        let dst_hist = ss.hist_slot;
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-ddgi-ss-gather"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &ss.raw_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &ss.gbuf_view[dst_hist],
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.0,
                                g: 0.0,
                                b: 0.0,
                                a: -1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.gather_pipeline);
            pass.set_bind_group(0, &gather_bgs[atlases.active_slot], &[]);
            pass.draw(0..3, 0..1);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relic-ddgi-ss-filter"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &ss.hist_view[dst_hist],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.filter_pipeline);
            pass.set_bind_group(0, &filter_bgs[dst_hist], &[]);
            pass.draw(0..3, 0..1);
        }
        ss.hist_valid = true;
    }

    /// Draws the fullscreen trilinear Chebyshev-weighted indirect diffuse composite into `pass`.
    pub(crate) fn draw_composite(&self, pass: &mut wgpu::RenderPass<'_>) {
        if !self.active_composite {
            return;
        }
        let (Some(bgs), Some(atlases), Some(ss)) =
            (&self.render_bgs, &self.atlases, &self.ss_targets)
        else {
            return;
        };
        let bg_idx = atlases.active_slot * 2 + ss.hist_slot;
        pass.set_pipeline(&self.composite_pipeline);
        pass.set_bind_group(0, &bgs[bg_idx], &[]);
        pass.draw(0..3, 0..1);
    }

    /// Draws hardware-instanced 3D debug probe spheres into `pass` when `debug_probes` is enabled.
    pub(crate) fn draw_debug_probes(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.active_debug_probes == 0 {
            return;
        }
        let (Some(bgs), Some(atlases), Some(ss)) =
            (&self.render_bgs, &self.atlases, &self.ss_targets)
        else {
            return;
        };
        let bg_idx = atlases.active_slot * 2 + ss.hist_slot;
        pass.set_pipeline(&self.debug_pipeline);
        pass.set_bind_group(0, &bgs[bg_idx], &[]);
        pass.set_vertex_buffer(0, self.debug_sphere.vertex_buf.slice(..));
        pass.set_index_buffer(
            self.debug_sphere.index_buf.slice(..),
            wgpu::IndexFormat::Uint16,
        );
        pass.draw_indexed(
            0..self.debug_sphere.index_count,
            0,
            0..self.active_debug_probes,
        );
    }
}

/// Generates a deterministic low-discrepancy `3 × 3` orthonormal rotation matrix from `frame`
/// using the 3D plastic/R3 quasi-random sequence (`0` clocks, `0` global RNG).
pub(super) fn frame_ray_rotation(frame: u32) -> [Vec3; 3] {
    if frame == 0 {
        return [Vec3::X, Vec3::Y, Vec3::Z];
    }
    let f = (frame % 64) as f32;
    let u1 = (f * 0.754_877_7).fract();
    let u2 = (f * 0.569_840_3).fract();
    let u3 = (f * 0.430_159_7).fract();
    let s1 = (1.0 - u1).sqrt();
    let s2 = u1.sqrt();
    let tau = std::f32::consts::TAU;
    let q = Quat::from_xyzw(
        s1 * (tau * u2).sin(),
        s1 * (tau * u2).cos(),
        s2 * (tau * u3).sin(),
        s2 * (tau * u3).cos(),
    )
    .normalize();
    let m = Mat3::from_quat(q);
    [
        Vec3::new(m.x_axis.x, m.y_axis.x, m.z_axis.x),
        Vec3::new(m.x_axis.y, m.y_axis.y, m.z_axis.y),
        Vec3::new(m.x_axis.z, m.y_axis.z, m.z_axis.z),
    ]
}
