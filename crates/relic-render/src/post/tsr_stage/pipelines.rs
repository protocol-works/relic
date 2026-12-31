//! Pipeline construction, lazy `RCAS` / fade-backdrop target allocation, and GPU pass encoding for
//! [`TsrStage`].

use super::*;
use crate::context::uniform_entry;
use crate::post::HDR_COLOR_FORMAT;
use crate::post::stage::{
    StageCx, buffer_entry, depth_entry, fullscreen_pass, fullscreen_pipeline, fullscreen_shader,
    sampler_entry, view_entry,
};
use crate::post::tsr_wgsl::{TSR_ACCUMULATE_WGSL, TSR_RCAS_WGSL};
use crate::texture::sampled_texture_entry;

impl TsrStage {
    pub(super) fn current_output_view(&self, fallback: &wgpu::TextureView) -> wgpu::TextureView {
        let Some(t) = &self.targets else {
            return fallback.clone();
        };
        if self.last_used_rcas
            && let Some(rcas) = &t.rcas_output
        {
            return rcas.view.clone();
        }
        t.frames[self.tail_slot & 1].view.clone()
    }

    pub(super) fn ensure_rcas_for(
        &mut self,
        device: &wgpu::Device,
        hist_slot: usize,
        need_backdrop: bool,
    ) {
        let (Some(pipe), Some(t)) = (&self.pipelines, &mut self.targets) else {
            return;
        };
        if t.rcas_output.is_none() {
            t.rcas_output = Some(Target::new(
                device,
                "relic-tsr-rcas-out",
                t.output,
                t.out_format,
                wgpu::TextureUsages::empty(),
            ));
        }
        if need_backdrop && t.backdrop.is_none() {
            self.rcas_bind_groups = [None, None];
            t.backdrop = Some(Target::new(
                device,
                "relic-tsr-backdrop",
                t.output,
                HDR_COLOR_FORMAT,
                wgpu::TextureUsages::COPY_DST,
            ));
        }
        let slot = hist_slot & 1;
        if self.rcas_bind_groups[slot].is_none() {
            let backdrop_view = t
                .backdrop
                .as_ref()
                .map_or(&t.dummy_backdrop.view, |b| &b.view);
            self.rcas_bind_groups[slot] =
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-tsr-rcas-bg"),
                    layout: &pipe.rcas_bgl,
                    entries: &[
                        buffer_entry(0, &self.ubo),
                        view_entry(3, &t.frames[slot].view),
                        view_entry(7, backdrop_view),
                    ],
                }));
        }
    }

    pub(in crate::post) fn encode(
        &mut self,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        belt: Option<&mut crate::upload::StagingBelt>,
    ) {
        let Some(plan) = self.plan.take() else {
            return;
        };
        let (Some(pipe), Some(t)) = (&self.pipelines, &self.targets) else {
            return;
        };
        crate::upload::write_buffer_maybe_belt(
            cx.queue,
            encoder,
            belt,
            &self.ubo,
            0,
            bytemuck::bytes_of(&plan.uniforms),
        );
        if let (Some(src_slot), Some(backdrop)) = (plan.capture_src, &t.backdrop) {
            encoder.copy_texture_to_texture(
                t.frames[src_slot].texture.as_image_copy(),
                backdrop.texture.as_image_copy(),
                wgpu::Extent3d {
                    width: t.output.0,
                    height: t.output.1,
                    depth_or_array_layers: 1,
                },
            );
        }
        if plan.run_accumulate
            && let Some((_, accum_bg)) =
                self.accum_bind_groups[plan.src_hist_slot][plan.curr_md_slot].as_ref()
        {
            fullscreen_pass(
                encoder,
                "relic-tsr-accumulate-pass",
                &t.frames[plan.resolve_dst].view,
                &pipe.accum_pipeline,
                accum_bg,
                cx.sub_timestamps("tsr resolve", "tsr:accumulate"),
            );
        }
        if plan.run_rcas
            && let (Some(rcas_dst), Some(rcas_bg)) = (
                t.rcas_output.as_ref(),
                self.rcas_bind_groups[plan.resolve_dst & 1].as_ref(),
            )
        {
            fullscreen_pass(
                encoder,
                "relic-tsr-rcas-pass",
                &rcas_dst.view,
                &pipe.rcas_pipeline,
                rcas_bg,
                cx.sub_timestamps("tsr resolve", "tsr:rcas"),
            );
        }
    }

    pub(super) fn build_pipelines(
        device: &wgpu::Device,
        msaa: bool,
        out_format: wgpu::TextureFormat,
    ) -> TsrPipelines {
        let accum_shader = fullscreen_shader(
            device,
            "relic-tsr-accumulate-shader",
            Some(msaa),
            TSR_ACCUMULATE_WGSL,
        );
        let accum_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-tsr-accum-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                depth_entry(1, msaa),
                sampled_texture_entry(2),
                sampled_texture_entry(3),
                sampler_entry(4),
                sampled_texture_entry(5),
                depth_entry(6, false),
                sampled_texture_entry(8),
                sampled_texture_entry(9),
                wgpu::BindGroupLayoutEntry {
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    ..sampler_entry(10)
                },
                depth_entry(11, false),
            ],
        });
        let accum_pipeline = fullscreen_pipeline(
            device,
            "relic-tsr-accumulate-pipeline",
            &accum_bgl,
            &accum_shader,
            "fs_tsr_accumulate",
            HDR_COLOR_FORMAT,
        );

        let rcas_shader = fullscreen_shader(device, "relic-tsr-rcas-shader", None, TSR_RCAS_WGSL);
        let rcas_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relic-tsr-rcas-bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                sampled_texture_entry(3),
                sampled_texture_entry(7),
            ],
        });
        let rcas_pipeline = fullscreen_pipeline(
            device,
            "relic-tsr-rcas-pipeline",
            &rcas_bgl,
            &rcas_shader,
            "fs_tsr_rcas",
            out_format,
        );
        TsrPipelines {
            msaa,
            out_format,
            accum_bgl,
            accum_pipeline,
            rcas_bgl,
            rcas_pipeline,
        }
    }
}
