//! A project's own full-screen passes in the HDR chain of an [`EffectComposer`]:
//! [`RenderPassHook`].

use std::any::Any;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};

use relic_core::Camera;
use wgpu::util::DeviceExt;

use super::EffectComposer;
use super::stage::{Attachment, StageCx, depth_entry, sampler_bind, sampler_entry, view_entry};
use crate::texture::sampled_texture_entry;
use crate::timing::pass_writes;

/// Bits of [`super::chain`]'s mask of running stages, per [`RenderPassStage`].
const STAGE_BITS: [u16; 2] = [1 << 11, 1 << 12];

/// Where in the HDR chain a [`RenderPassHook`] runs.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RenderPassStage {
    /// After every effect in the scene (occlusion, aerial perspective, clouds, reflections, light
    /// shafts, fog, rain, depth of field) and before temporal anti-aliasing. Colour and depth have
    /// the same size and jitter, so this is the place to rebuild world positions.
    BeforeTaa,
    /// After temporal anti-aliasing and before bloom, lens flares and tone mapping. While TAA
    /// upscales, the colour is larger than the depth. The depth still has the frame's jitter.
    BeforeBloom,
}

/// What a [`RenderPassHook`] makes its pipelines for.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct RenderPassSetup<'a> {
    /// Format of the picture that the pass writes, which has one sample per pixel.
    pub color_format: wgpu::TextureFormat,
    /// Samples of the scene's depth: with `1` it is a `texture_depth_2d`, with more a
    /// `texture_depth_multisampled_2d`.
    pub depth_samples: u32,
    /// Layout of `@group(0)`, visible to the fragment stage: `0` the colour (a filterable
    /// `texture_2d<f32>`), `1` the scene's depth, `2` a linear sampler that clamps to the edge.
    /// [`RenderPassFrame::begin`] sets the group; the pass's own data goes into `@group(1)`.
    pub input_layout: &'a wgpu::BindGroupLayout,
}

/// A project's own pass over the whole HDR picture.
///
/// It can do what a [`crate::ColorHook`] cannot: read other pixels and the depth, and add light.
/// It does not run without an [`EffectComposer`], and it sees one depth per pixel: a surface that
/// writes none (glass, particles) has the depth of what is behind it.
///
/// # Example
///
/// ```no_run
/// use relic_render::{
///     EffectComposer, RenderPassFrame, RenderPassHook, RenderPassSetup, RenderPassStage,
/// };
///
/// /// Shows the picture upside down.
/// #[derive(Default)]
/// struct Flip {
///     pipeline: Option<wgpu::RenderPipeline>,
/// }
///
/// const FLIP: &str = "
/// @group(0) @binding(0) var color: texture_2d<f32>;
/// @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
///     return vec4<f32>(f32(i / 2u) * 4.0 - 1.0, f32(i % 2u) * 4.0 - 1.0, 0.0, 1.0);
/// }
/// @fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
///     let px = vec2<u32>(at.xy);
///     return textureLoad(color, vec2<u32>(px.x, textureDimensions(color).y - 1u - px.y), 0);
/// }";
///
/// impl RenderPassHook for Flip {
///     fn label(&self) -> &'static str {
///         "flip"
///     }
///     fn build(&mut self, device: &wgpu::Device, setup: &RenderPassSetup<'_>) {
///         let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
///             label: Some("flip"),
///             source: wgpu::ShaderSource::Wgsl(FLIP.into()),
///         });
///         let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
///             label: Some("flip"),
///             bind_group_layouts: &[Some(setup.input_layout)],
///             immediate_size: 0,
///         });
///         self.pipeline = Some(device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
///             label: Some("flip"),
///             layout: Some(&layout),
///             vertex: wgpu::VertexState {
///                 module: &module,
///                 entry_point: Some("vs"),
///                 compilation_options: Default::default(),
///                 buffers: &[],
///             },
///             fragment: Some(wgpu::FragmentState {
///                 module: &module,
///                 entry_point: Some("fs"),
///                 compilation_options: Default::default(),
///                 targets: &[Some(setup.color_format.into())],
///             }),
///             primitive: Default::default(),
///             depth_stencil: None,
///             multisample: Default::default(),
///             multiview_mask: None,
///             cache: None,
///         }));
///     }
///     fn encode(&mut self, frame: &mut RenderPassFrame<'_>) {
///         if let Some(pipeline) = &self.pipeline {
///             let mut pass = frame.begin();
///             pass.set_pipeline(pipeline);
///             pass.draw(0..3, 0..1);
///         }
///     }
///     fn reads_depth(&self) -> bool {
///         false
///     }
/// }
///
/// fn install(composer: &mut EffectComposer) {
///     composer.add_render_pass(RenderPassStage::BeforeBloom, Flip::default());
/// }
/// ```
pub trait RenderPassHook: Any + wgpu::WasmNotSendSync {
    /// Debug label of the pass and its name in the GPU timings.
    fn label(&self) -> &'static str;

    /// Makes the pipelines: during warm-up or before the pass first runs, and again whenever the
    /// setup changes.
    fn build(&mut self, device: &wgpu::Device, setup: &RenderPassSetup<'_>);

    /// Records the pass, every frame. It must write the whole output: what is in there otherwise
    /// is undefined.
    fn encode(&mut self, frame: &mut RenderPassFrame<'_>);

    /// `false` skips the pass.
    fn active(&self) -> bool {
        true
    }

    /// `false` lets the GPU discard the scene's depth if nothing else reads it. What the pass
    /// finds in it is then undefined.
    fn reads_depth(&self) -> bool {
        true
    }
}

/// Names a pass of [`EffectComposer::add_render_pass`]. No two passes have the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RenderPassId(usize);

impl RenderPassId {
    fn next() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// One frame of a [`RenderPassHook`].
pub struct RenderPassFrame<'a> {
    cx: &'a StageCx<'a>,
    encoder: &'a mut wgpu::CommandEncoder,
    belt: Option<&'a mut crate::upload::StagingBelt>,
    label: &'static str,
    input: &'a wgpu::BindGroup,
    output: &'a Attachment,
}

impl fmt::Debug for RenderPassFrame<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RenderPassFrame")
            .field("label", &self.label)
            .field("size", &self.size())
            .field("depth_size", &self.depth_size())
            .finish_non_exhaustive()
    }
}

impl RenderPassFrame<'_> {
    /// The device that the frame is drawn on.
    pub fn device(&self) -> &wgpu::Device {
        self.cx.device
    }

    /// The queue that the frame is submitted to. What it writes arrives before the whole frame:
    /// see [`Self::write_buffer`].
    pub fn queue(&self) -> &wgpu::Queue {
        self.cx.queue
    }

    /// The frame's encoder, for passes that need more than [`Self::begin`].
    pub fn encoder(&mut self) -> &mut wgpu::CommandEncoder {
        self.encoder
    }

    /// The picture to write, in [`RenderPassSetup::color_format`].
    pub fn output(&self) -> &wgpu::TextureView {
        &self.output.view
    }

    /// Width and height of the colour and of the output in pixels.
    pub fn size(&self) -> (u32, u32) {
        (self.output.width, self.output.height)
    }

    /// Width and height of the depth in pixels: smaller than [`Self::size`] after TAA has
    /// upscaled.
    pub fn depth_size(&self) -> (u32, u32) {
        (self.cx.width, self.cx.height)
    }

    /// The camera that the scene and its depth were drawn with, jitter included.
    pub fn camera(&self) -> &Camera {
        self.cx.camera
    }

    /// The bind group for [`RenderPassSetup::input_layout`].
    pub fn input(&self) -> &wgpu::BindGroup {
        self.input
    }

    /// Writes `data` at `offset` of `buffer`, which needs [`wgpu::BufferUsages::COPY_DST`], at
    /// this point of the frame: a pass that runs once per eye can use one buffer. Offset and
    /// length must be multiples of [`wgpu::COPY_BUFFER_ALIGNMENT`].
    pub fn write_buffer(&mut self, buffer: &wgpu::Buffer, offset: u64, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if let Some(belt) = self.belt.as_deref_mut() {
            crate::upload::BufferUploader::from_belt(belt, self.encoder, self.cx.queue)
                .write_buffer(buffer, offset, data);
            return;
        }
        let staging = self
            .cx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(self.label),
                contents: data,
                usage: wgpu::BufferUsages::COPY_SRC,
            });
        self.encoder
            .copy_buffer_to_buffer(&staging, 0, buffer, offset, data.len() as u64);
    }

    /// Begins the pass over the output, cleared to black, timed and with [`Self::input`] as
    /// `@group(0)`. Three vertices that cover the screen are all it takes.
    pub fn begin(&mut self) -> wgpu::RenderPass<'_> {
        let mut pass = self.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(self.label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.output.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: pass_writes(self.cx.timer, self.label),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, self.input, &[]);
        pass
    }
}

/// The input bind group of one pass, and what it was made from.
#[derive(Debug)]
struct Input {
    color: wgpu::TextureView,
    depth: wgpu::TextureView,
    group: wgpu::BindGroup,
}

struct Entry {
    id: RenderPassId,
    stage: RenderPassStage,
    pass: Box<dyn RenderPassHook>,
    /// Colour format and depth samples of the last [`RenderPassHook::build`].
    built: Option<(wgpu::TextureFormat, u32)>,
    /// Whether the pass runs this frame.
    runs: bool,
    input: Option<Input>,
}

impl fmt::Debug for Entry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Entry")
            .field("id", &self.id)
            .field("stage", &self.stage)
            .field("label", &self.pass.label())
            .field("built", &self.built)
            .field("runs", &self.runs)
            .finish_non_exhaustive()
    }
}

fn depth_samples(msaa: bool) -> u32 {
    if msaa { 4 } else { 1 }
}

impl Entry {
    fn is_built_for(&self, format: wgpu::TextureFormat, msaa: bool) -> bool {
        self.built == Some((format, depth_samples(msaa)))
    }

    fn build(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        msaa: bool,
        layout: &wgpu::BindGroupLayout,
    ) {
        let setup = RenderPassSetup {
            color_format: format,
            depth_samples: depth_samples(msaa),
            input_layout: layout,
        };
        self.pass.build(device, &setup);
        self.built = Some((format, setup.depth_samples));
    }
}

/// The passes that a project added, in order, with the targets they write.
#[derive(Debug, Default)]
pub(crate) struct RenderPasses {
    entries: Vec<Entry>,
    /// Whether a pass that ran was removed since the last frame.
    removed: bool,
    /// The input layout for a depth without and with several samples.
    layouts: [Option<wgpu::BindGroupLayout>; 2],
    /// Per stage, what its passes write in turn, so that none reads what it writes. The input of
    /// the first is never written: a held TAA frame uses it again.
    targets: [[Option<Attachment>; 2]; 2],
}

fn input_layout(
    layouts: &mut [Option<wgpu::BindGroupLayout>; 2],
    device: &wgpu::Device,
    msaa: bool,
) -> wgpu::BindGroupLayout {
    layouts[usize::from(msaa)]
        .get_or_insert_with(|| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("relic-render-pass-input-bgl"),
                entries: &[
                    sampled_texture_entry(0),
                    depth_entry(1, msaa),
                    sampler_entry(2),
                ],
            })
        })
        .clone()
}

impl RenderPasses {
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn add(
        &mut self,
        stage: RenderPassStage,
        pass: Box<dyn RenderPassHook>,
    ) -> RenderPassId {
        let id = RenderPassId::next();
        self.entries.push(Entry {
            id,
            stage,
            pass,
            built: None,
            runs: false,
            input: None,
        });
        id
    }

    /// Takes out a pass, and says where it ran.
    pub(crate) fn remove(
        &mut self,
        id: RenderPassId,
    ) -> Option<(RenderPassStage, Box<dyn RenderPassHook>)> {
        let index = self.entries.iter().position(|entry| entry.id == id)?;
        let entry = self.entries.remove(index);
        self.removed |= entry.runs;
        Some((entry.stage, entry.pass))
    }

    pub(crate) fn get<P: RenderPassHook>(&self, id: RenderPassId) -> Option<&P> {
        let entry = self.entries.iter().find(|entry| entry.id == id)?;
        let pass: &dyn Any = &*entry.pass;
        pass.downcast_ref()
    }

    pub(crate) fn get_mut<P: RenderPassHook>(
        &mut self,
        id: RenderPassId,
    ) -> Option<(RenderPassStage, &mut P)> {
        let entry = self.entries.iter_mut().find(|entry| entry.id == id)?;
        let pass: &mut dyn Any = &mut *entry.pass;
        Some((entry.stage, pass.downcast_mut()?))
    }

    pub(super) fn any_active(&self) -> bool {
        self.entries.iter().any(|entry| entry.pass.active())
    }

    pub(super) fn read_depth(&self) -> bool {
        self.entries
            .iter()
            .any(|entry| entry.pass.active() && entry.pass.reads_depth())
    }

    /// Estimated GPU bytes of the targets.
    pub(super) fn bytes(&self) -> u64 {
        let targets = self.targets.iter().flatten().flatten();
        targets.map(Attachment::bytes).sum()
    }

    /// Frees the targets and lets go of the views it reads. The passes stay built.
    pub(super) fn release(&mut self) {
        self.targets = Default::default();
        for entry in &mut self.entries {
            entry.input = None;
        }
    }

    fn runs(&self, stage: RenderPassStage) -> bool {
        self.entries.iter().any(|e| e.runs && e.stage == stage)
    }

    /// Makes the pipelines of at most `max` passes that have none for this format and these
    /// samples, active or not. Returns how many it built and how many are left.
    pub(super) fn warm(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        msaa: bool,
        max: usize,
    ) -> (usize, usize) {
        let (mut built, mut left) = (0, 0);
        for entry in &mut self.entries {
            if entry.is_built_for(format, msaa) {
                continue;
            }
            if built < max {
                let layout = input_layout(&mut self.layouts, device, msaa);
                entry.build(device, format, msaa, &layout);
                built += 1;
            } else {
                left += 1;
            }
        }
        (built, left)
    }

    /// Makes everything that the running passes of `stage` need to read `color`, and returns what
    /// the last of them writes, or `color` if none runs.
    pub(super) fn prepare(
        &mut self,
        stage: RenderPassStage,
        cx: &StageCx<'_>,
        color: wgpu::TextureView,
    ) -> wgpu::TextureView {
        let (width, height) = match stage {
            RenderPassStage::BeforeTaa => (cx.width, cx.height),
            RenderPassStage::BeforeBloom => cx.taa_output,
        };
        let size = (width.max(1), height.max(1));
        let format = cx.hdr_format;
        let targets = &mut self.targets[stage as usize];
        let mut color = color;
        let running = self.entries.iter_mut().filter(|entry| entry.runs);
        for (index, entry) in running.filter(|entry| entry.stage == stage).enumerate() {
            let layout = input_layout(&mut self.layouts, cx.device, cx.msaa);
            if !entry.is_built_for(format, cx.msaa) {
                entry.build(cx.device, format, cx.msaa, &layout);
            }
            let fits = |input: &Input| input.color == color && input.depth == *cx.depth;
            if !entry.input.as_ref().is_some_and(fits) {
                let group = cx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("relic-render-pass-input-bg"),
                    layout: &layout,
                    entries: &[
                        view_entry(0, &color),
                        view_entry(1, cx.depth),
                        sampler_bind(2, cx.sampler),
                    ],
                });
                entry.input = Some(Input {
                    color,
                    depth: cx.depth.clone(),
                    group,
                });
            }
            let target = &mut targets[index % 2];
            let old = target.take();
            let old = old.filter(|t| (t.width, t.height) == size && t.format == format);
            let label = "relic-render-pass-color";
            let new =
                old.unwrap_or_else(|| Attachment::new(cx.device, label, size.0, size.1, format));
            color = target.insert(new).view.clone();
        }
        color
    }

    /// Records the running passes of `stage`, as [`Self::prepare`] set them up.
    pub(super) fn encode(
        &mut self,
        stage: RenderPassStage,
        cx: &StageCx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        mut belt: Option<&mut crate::upload::StagingBelt>,
    ) {
        let targets = &self.targets[stage as usize];
        let running = self.entries.iter_mut().filter(|entry| entry.runs);
        for (index, entry) in running.filter(|entry| entry.stage == stage).enumerate() {
            let (Some(input), Some(output)) = (&entry.input, &targets[index % 2]) else {
                continue;
            };
            entry.pass.encode(&mut RenderPassFrame {
                cx,
                encoder: &mut *encoder,
                belt: belt.as_deref_mut(),
                label: entry.pass.label(),
                input: &input.group,
                output,
            });
        }
    }
}

impl EffectComposer {
    /// Adds a pass of your own. Passes of one stage run in the order they were added.
    ///
    /// The composer keeps it through every change of its size, samples and settings. For a
    /// `StereoComposer`, add one to `left` and one to `right`.
    pub fn add_render_pass(
        &mut self,
        stage: RenderPassStage,
        pass: impl RenderPassHook,
    ) -> RenderPassId {
        self.note_render_pass_change(stage);
        self.lazy.passes.add(stage, Box::new(pass))
    }

    /// Takes out the pass that [`Self::add_render_pass`] named `id`.
    pub fn remove_render_pass(&mut self, id: RenderPassId) -> Option<Box<dyn RenderPassHook>> {
        let (stage, pass) = self.lazy.passes.remove(id)?;
        self.note_render_pass_change(stage);
        Some(pass)
    }

    /// The pass named `id`, if there is one and it is a `P`.
    pub fn render_pass<P: RenderPassHook>(&self, id: RenderPassId) -> Option<&P> {
        self.lazy.passes.get(id)
    }

    /// The pass named `id`, to change it. For a [`RenderPassStage::BeforeTaa`] pass this restarts
    /// the settling of temporal anti-aliasing, so do not call it on frames in which nothing
    /// changes.
    pub fn render_pass_mut<P: RenderPassHook>(&mut self, id: RenderPassId) -> Option<&mut P> {
        let (stage, _) = self.lazy.passes.get_mut::<P>(id)?;
        self.note_render_pass_change(stage);
        Some(self.lazy.passes.get_mut(id)?.1)
    }

    /// TAA has accumulated what a pass before it draws.
    fn note_render_pass_change(&mut self, stage: RenderPassStage) {
        if stage == RenderPassStage::BeforeTaa {
            self.note_taa_content_changed();
        }
    }

    /// Settles which passes run this frame, and returns the bits of their stages.
    pub(super) fn refresh_render_passes(&mut self) -> u16 {
        let passes = &mut self.lazy.passes;
        let mut changed = std::mem::take(&mut passes.removed);
        let mut before_taa = false;
        for entry in &mut passes.entries {
            let runs = entry.pass.active();
            if std::mem::replace(&mut entry.runs, runs) != runs {
                changed = true;
                before_taa |= entry.stage == RenderPassStage::BeforeTaa;
                entry.input = None;
            }
        }
        let mut bits = 0;
        for stage in [RenderPassStage::BeforeTaa, RenderPassStage::BeforeBloom] {
            if passes.runs(stage) {
                bits |= STAGE_BITS[stage as usize];
            }
        }
        if changed {
            // The next `prepare` allocates what the passes that are left write.
            passes.targets = Default::default();
            self.lazy.dirty = true;
        }
        if before_taa {
            self.note_taa_content_changed();
        }
        bits
    }

    pub(crate) fn render_passes(&self) -> &RenderPasses {
        &self.lazy.passes
    }

    /// Takes the passes out of a composer that is about to be dropped.
    pub(crate) fn take_render_passes(&mut self) -> RenderPasses {
        let mut passes = std::mem::take(&mut self.lazy.passes);
        passes.release();
        passes
    }

    /// Hands a new composer the passes of an earlier one.
    pub(crate) fn set_render_passes(&mut self, passes: RenderPasses) {
        self.lazy.passes = passes;
        self.lazy.dirty = true;
    }
}
