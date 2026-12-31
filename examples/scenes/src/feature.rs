//! Feature scene registry: small single-topic scenes that hosts list, run, and build a control
//! panel for without knowing them individually.
//!
//! A feature scene is one module implementing [`FeatureScene`] plus one [`FeatureEntry`] line in
//! [`FEATURES`]. It describes itself with a [`FeatureInfo`] (menu title, a short explanation, and
//! its camera framing) and declares its controls as data ([`Control`]), so a host can render a
//! panel and route input back through [`FeatureScene::apply`] with no per-scene UI code.

mod aerial_gtso;
mod area_lights;
mod audio_pulse;
mod baked_light;
mod batching;
mod bindless_mdi;
mod biome_scatter;
mod camera_rigs;
mod character_lab;
mod character_rig;
mod character_shading;
mod cine_sequencer;
mod cloud_godrays;
mod destruction;
mod dispersion_decals;
mod dust_motes;
mod dynamic_bounce;
mod dynamic_gi;
mod fine_detail;
mod froxel_fog;
mod geometry;
mod gltf_export;
mod gpu_driven_world;
mod grass_meadow;
mod instancing;
mod light_shafts;
mod living_water;
mod lumen_reflections;
mod meshlet_instanced;
mod meshlet_lod;
mod multilayer_pbr;
mod nanite_visbuf;
mod navmesh_crowd;
mod neon_crt;
mod pbr_papers;
mod prefab_editor;
mod primitives;
mod ragdoll_physics;
mod rain_storm;
mod reflections;
mod restir_many_lights;
mod sdf_shadows;
mod sky_clouds;
mod snow_trails;
mod spatial_audio;
mod spectral_caustics;
mod spectral_materials;
mod splats;
mod stage;
mod stereo_xr;
mod subsurface_sss;
mod surface_detail;
mod surface_weathering;
mod terrain_cdlod;
mod text;
mod tsr_upscale;
mod vbgi_atmosphere;
mod velvet_strand;
mod vfx_particles;
mod virtual_shadows;
mod virtual_terrain;
mod water_buoyancy;
mod wboit_impostors;
mod weather_director;
mod wet_reflections;
mod world_partition;

use std::path::Path;

use relic_core::glam::Mat4;
use relic_core::{Camera, Font, GaussianSplatCloud, Ray, Scene, XrStereoViews};

use crate::perf::CameraPreset;

pub use aerial_gtso::AerialGtso;
pub use area_lights::AreaLights;
pub use audio_pulse::{AudioPulse, SynthPattern};
pub use baked_light::BakedLight;
pub use batching::Batching;
pub use bindless_mdi::{BindlessMdiGallery, GalleryLayout};
pub use biome_scatter::BiomeScatterVista;
pub use camera_rigs::{CameraRigs, RigKind};
pub use character_lab::{CharacterArchetype, CharacterLab};
pub use character_rig::CharacterRig;
pub use character_shading::{CharacterIrisPreset, CharacterShading};
pub use cine_sequencer::{CineSequencerScene, CineViewMode};
pub use cloud_godrays::CloudGodRaysSanctuary;
pub use destruction::{DestructionMaterial, VoronoiDestruction};
pub use dispersion_decals::DispersionDecals;
pub use dust_motes::DustMotesAtrium;
pub use dynamic_bounce::DynamicBounce;
pub use dynamic_gi::DynamicWorldGi;
pub use fine_detail::FineDetail;
pub use froxel_fog::FroxelFogHall;
pub use geometry::ProceduralGeometry;
pub use gltf_export::GltfRoundTrip;
pub use gpu_driven_world::{GpuDrivenWorld, PropDensity};
pub use grass_meadow::GrassMeadow;
pub use instancing::Instancing;
pub use light_shafts::LightShaftHall;
pub use living_water::LivingWater;
pub use lumen_reflections::LumenReflections;
pub use meshlet_instanced::MeshletInstancedGarden;
pub use meshlet_lod::MeshletLod;
pub use multilayer_pbr::MultilayerPbrCourtyard;
pub use nanite_visbuf::NaniteVisbufCourtyard;
pub use navmesh_crowd::{CrowdScenario, NavMeshCrowd};
pub use neon_crt::NeonCrt;
pub use pbr_papers::PbrPapers;
pub use prefab_editor::{PrefabEditor, PrefabMaterialPreset};
pub use primitives::Primitives;
pub use ragdoll_physics::{RagdollDemoMode, RagdollPhysics};
pub use rain_storm::RainStorm;
pub use reflections::Reflections;
pub use restir_many_lights::RestirManyLights;
pub use sdf_shadows::SdfShadowsPavilion;
pub use sky_clouds::SkyClouds;
pub use snow_trails::SnowTrailsCourtyard;
pub use spatial_audio::SpatialAudioGallery;
pub use spectral_caustics::SpectralCausticsAtelier;
pub use spectral_materials::SpectralMaterials;
pub use splats::GaussianSplats;
pub use stereo_xr::StereoXr;
pub use subsurface_sss::SubsurfaceSss;
pub use surface_detail::SurfaceDetail;
pub use surface_weathering::SurfaceWeatheringShowcase;
pub use terrain_cdlod::TerrainCdlod;
pub use text::Typography;
pub use tsr_upscale::{FeatureTsr, FeatureTsrPreset, TsrUpscaleAtrium};
pub use vbgi_atmosphere::VbgiAtmosphere;
pub use velvet_strand::VelvetStrand;
pub use vfx_particles::VfxParticlesCourtyard;
pub use virtual_shadows::VirtualShadowColonnade;
pub use virtual_terrain::VirtualTerrain;
pub use water_buoyancy::WaterBuoyancyHarbor;
pub use wboit_impostors::WboitImpostorPavilion;
pub use weather_director::WeatherDirectorShowcase;
pub use wet_reflections::WetReflections;
pub use world_partition::{PartitionCameraView, WorldPartitionShowcase};

/// Static description of a feature scene, shown in menus and the info panel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureInfo {
    /// Kebab-case name used on the command line (`--scene <id>`).
    pub id: &'static str,
    /// Short menu label.
    pub title: &'static str,
    /// Two or three sentences on what the scene demonstrates.
    pub summary: &'static str,
    /// Background clear color as `0xRRGGBB` sRGB hex.
    pub background_hex: u32,
    /// Full-bleed home camera (see [`CameraPreset::beside_hud`] for the framing next to panels).
    pub home: CameraPreset,
}

/// One registered feature scene: its description and how to build it.
#[derive(Clone, Copy, Debug)]
pub struct FeatureEntry {
    /// Menu and framing metadata.
    pub info: FeatureInfo,
    /// Builds the scene in its initial state.
    pub build: fn() -> Box<dyn FeatureScene>,
}

/// Every feature scene, in menu order. Add a scene by appending its entry here.
pub const FEATURES: &[FeatureEntry] = &[
    FeatureEntry {
        info: Primitives::INFO,
        build: || Box::new(Primitives::new()),
    },
    FeatureEntry {
        info: ProceduralGeometry::INFO,
        build: || Box::new(ProceduralGeometry::new()),
    },
    FeatureEntry {
        info: Typography::INFO,
        build: || Box::new(Typography::new()),
    },
    FeatureEntry {
        info: GltfRoundTrip::INFO,
        build: || Box::new(GltfRoundTrip::new()),
    },
    FeatureEntry {
        info: GaussianSplats::INFO,
        build: || Box::new(GaussianSplats::new()),
    },
    FeatureEntry {
        info: CameraRigs::INFO,
        build: || Box::new(CameraRigs::new()),
    },
    FeatureEntry {
        info: AreaLights::INFO,
        build: || Box::new(AreaLights::new()),
    },
    FeatureEntry {
        info: Reflections::INFO,
        build: || Box::new(Reflections::new()),
    },
    FeatureEntry {
        info: Instancing::INFO,
        build: || Box::new(Instancing::new()),
    },
    FeatureEntry {
        info: Batching::INFO,
        build: || Box::new(Batching::new()),
    },
    FeatureEntry {
        info: LightShaftHall::INFO,
        build: || Box::new(LightShaftHall::new()),
    },
    FeatureEntry {
        info: BakedLight::INFO,
        build: || Box::new(BakedLight::new()),
    },
    FeatureEntry {
        info: FineDetail::INFO,
        build: || Box::new(FineDetail::new()),
    },
    FeatureEntry {
        info: SurfaceDetail::INFO,
        build: || Box::new(SurfaceDetail::new()),
    },
    FeatureEntry {
        info: PbrPapers::INFO,
        build: || Box::new(PbrPapers::new()),
    },
    FeatureEntry {
        info: VbgiAtmosphere::INFO,
        build: || Box::new(VbgiAtmosphere::new()),
    },
    FeatureEntry {
        info: NeonCrt::INFO,
        build: || Box::new(NeonCrt::new()),
    },
    FeatureEntry {
        info: LivingWater::INFO,
        build: || Box::new(LivingWater::new()),
    },
    FeatureEntry {
        info: WetReflections::INFO,
        build: || Box::new(WetReflections::new()),
    },
    FeatureEntry {
        info: StereoXr::INFO,
        build: || Box::new(StereoXr::new()),
    },
    FeatureEntry {
        info: SkyClouds::INFO,
        build: || Box::new(SkyClouds::new()),
    },
    FeatureEntry {
        info: AudioPulse::INFO,
        build: || Box::new(AudioPulse::new()),
    },
    FeatureEntry {
        info: TerrainCdlod::INFO,
        build: || Box::new(TerrainCdlod::new()),
    },
    FeatureEntry {
        info: GrassMeadow::INFO,
        build: || Box::new(GrassMeadow::new()),
    },
    FeatureEntry {
        info: AerialGtso::INFO,
        build: || Box::new(AerialGtso::new()),
    },
    FeatureEntry {
        info: DispersionDecals::INFO,
        build: || Box::new(DispersionDecals::new()),
    },
    FeatureEntry {
        info: SubsurfaceSss::INFO,
        build: || Box::new(SubsurfaceSss::new()),
    },
    FeatureEntry {
        info: RainStorm::INFO,
        build: || Box::new(RainStorm::new()),
    },
    FeatureEntry {
        info: DynamicBounce::INFO,
        build: || Box::new(DynamicBounce::new()),
    },
    FeatureEntry {
        info: DustMotesAtrium::INFO,
        build: || Box::new(DustMotesAtrium::new()),
    },
    FeatureEntry {
        info: FroxelFogHall::INFO,
        build: || Box::new(FroxelFogHall::new()),
    },
    FeatureEntry {
        info: DynamicWorldGi::INFO,
        build: || Box::new(DynamicWorldGi::new()),
    },
    FeatureEntry {
        info: VelvetStrand::INFO,
        build: || Box::new(VelvetStrand::new()),
    },
    FeatureEntry {
        info: CharacterRig::INFO,
        build: || Box::new(CharacterRig::new()),
    },
    FeatureEntry {
        info: CharacterLab::INFO,
        build: || Box::new(CharacterLab::new()),
    },
    FeatureEntry {
        info: MeshletLod::INFO,
        build: || Box::new(MeshletLod::new()),
    },
    FeatureEntry {
        info: VirtualShadowColonnade::INFO,
        build: || Box::new(VirtualShadowColonnade::new()),
    },
    FeatureEntry {
        info: MeshletInstancedGarden::INFO,
        build: || Box::new(MeshletInstancedGarden::new()),
    },
    FeatureEntry {
        info: SurfaceWeatheringShowcase::INFO,
        build: || Box::new(SurfaceWeatheringShowcase::new()),
    },
    FeatureEntry {
        info: RestirManyLights::INFO,
        build: || Box::new(RestirManyLights::new()),
    },
    FeatureEntry {
        info: SpectralMaterials::INFO,
        build: || Box::new(SpectralMaterials::new()),
    },
    FeatureEntry {
        info: SpectralCausticsAtelier::INFO,
        build: || Box::new(SpectralCausticsAtelier::new()),
    },
    FeatureEntry {
        info: CloudGodRaysSanctuary::INFO,
        build: || Box::new(CloudGodRaysSanctuary::new()),
    },
    FeatureEntry {
        info: MultilayerPbrCourtyard::INFO,
        build: || Box::new(MultilayerPbrCourtyard::new()),
    },
    FeatureEntry {
        info: NavMeshCrowd::INFO,
        build: || Box::new(NavMeshCrowd::new()),
    },
    FeatureEntry {
        info: VfxParticlesCourtyard::INFO,
        build: || Box::new(VfxParticlesCourtyard::new()),
    },
    FeatureEntry {
        info: WboitImpostorPavilion::INFO,
        build: || Box::new(WboitImpostorPavilion::new()),
    },
    FeatureEntry {
        info: RagdollPhysics::INFO,
        build: || Box::new(RagdollPhysics::new()),
    },
    FeatureEntry {
        info: SpatialAudioGallery::INFO,
        build: || Box::new(SpatialAudioGallery::new()),
    },
    FeatureEntry {
        info: BindlessMdiGallery::INFO,
        build: || Box::new(BindlessMdiGallery::new()),
    },
    FeatureEntry {
        info: GpuDrivenWorld::INFO,
        build: || Box::new(GpuDrivenWorld::new()),
    },
    FeatureEntry {
        info: WorldPartitionShowcase::INFO,
        build: || Box::new(WorldPartitionShowcase::new()),
    },
    FeatureEntry {
        info: VirtualTerrain::INFO,
        build: || Box::new(VirtualTerrain::new()),
    },
    FeatureEntry {
        info: CineSequencerScene::INFO,
        build: || Box::new(CineSequencerScene::new()),
    },
    FeatureEntry {
        info: VoronoiDestruction::INFO,
        build: || Box::new(VoronoiDestruction::new()),
    },
    FeatureEntry {
        info: TsrUpscaleAtrium::INFO,
        build: || Box::new(TsrUpscaleAtrium::new()),
    },
    FeatureEntry {
        info: BiomeScatterVista::INFO,
        build: || Box::new(BiomeScatterVista::new()),
    },
    FeatureEntry {
        info: SnowTrailsCourtyard::INFO,
        build: || Box::new(SnowTrailsCourtyard::new()),
    },
    FeatureEntry {
        info: SdfShadowsPavilion::INFO,
        build: || Box::new(SdfShadowsPavilion::new()),
    },
    FeatureEntry {
        info: LumenReflections::INFO,
        build: || Box::new(LumenReflections::new()),
    },
    FeatureEntry {
        info: NaniteVisbufCourtyard::INFO,
        build: || Box::new(NaniteVisbufCourtyard::new()),
    },
    FeatureEntry {
        info: CharacterShading::INFO,
        build: || Box::new(CharacterShading::new()),
    },
    FeatureEntry {
        info: WaterBuoyancyHarbor::INFO,
        build: || Box::new(WaterBuoyancyHarbor::new()),
    },
    FeatureEntry {
        info: WeatherDirectorShowcase::INFO,
        build: || Box::new(WeatherDirectorShowcase::new()),
    },
    FeatureEntry {
        info: PrefabEditor::INFO,
        build: || Box::new(PrefabEditor::new()),
    },
];

/// Index of a feature scene in [`FEATURES`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FeatureId(u8);

impl FeatureId {
    /// The id for position `index` in [`FEATURES`], or `None` past its end.
    pub const fn new(index: usize) -> Option<Self> {
        if index < FEATURES.len() && index <= u8::MAX as usize {
            Some(Self(index as u8))
        } else {
            None
        }
    }

    /// Position in [`FEATURES`].
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// The scene's static description.
    pub const fn info(self) -> &'static FeatureInfo {
        &FEATURES[self.0 as usize].info
    }

    /// Every registered id, in menu order.
    pub fn all() -> impl Iterator<Item = Self> {
        (0..FEATURES.len()).filter_map(Self::new)
    }

    /// Looks a scene up by its [`FeatureInfo::id`] (case-insensitive).
    pub fn parse(name: &str) -> Option<Self> {
        let name = name.trim();
        Self::all().find(|id| id.info().id.eq_ignore_ascii_case(name))
    }
}

/// What kind of input a [`Control`] takes, with its current value.
#[derive(Clone, Debug, PartialEq)]
pub enum ControlKind {
    /// A continuous value in `min..=max`.
    Slider {
        /// Current value.
        value: f32,
        /// Lowest value.
        min: f32,
        /// Highest value.
        max: f32,
    },
    /// An on / off switch.
    Toggle {
        /// Whether it is on.
        on: bool,
    },
    /// One of a few named options.
    Choice {
        /// Option labels.
        options: &'static [&'static str],
        /// Index of the selected option.
        selected: usize,
    },
    /// A momentary button.
    Action,
    /// A single line of text the user can edit.
    Text {
        /// Current text.
        value: String,
        /// Most characters the field accepts.
        max_len: usize,
    },
    /// A button that asks the user for a file and sends it back as [`ControlInput::File`].
    OpenFile {
        /// Accepted file extensions, without the dot.
        extensions: &'static [&'static str],
    },
    /// A button that saves the file from [`FeatureScene::export`] wherever the user chooses.
    SaveFile,
}

/// One control a feature scene exposes, declared as data for the host to render.
#[derive(Clone, Debug, PartialEq)]
pub struct Control {
    /// Stable name passed back to [`FeatureScene::apply`] (kebab-case, unique per scene).
    pub id: &'static str,
    /// Display label.
    pub label: &'static str,
    /// One short line saying what the control does (may be empty). `rune-embed` shows it under
    /// toggles and choices and as the placeholder of a text field; sliders and buttons are drawn
    /// without it.
    pub hint: &'static str,
    /// Input kind and current value.
    pub kind: ControlKind,
}

impl Control {
    /// A slider at `value` within `min..=max`.
    pub const fn slider(
        id: &'static str,
        label: &'static str,
        value: f32,
        min: f32,
        max: f32,
    ) -> Self {
        Self {
            id,
            label,
            hint: "",
            kind: ControlKind::Slider { value, min, max },
        }
    }

    /// An on / off switch.
    pub const fn toggle(id: &'static str, label: &'static str, on: bool) -> Self {
        Self {
            id,
            label,
            hint: "",
            kind: ControlKind::Toggle { on },
        }
    }

    /// A choice between `options`, with `selected` active.
    pub const fn choice(
        id: &'static str,
        label: &'static str,
        options: &'static [&'static str],
        selected: usize,
    ) -> Self {
        Self {
            id,
            label,
            hint: "",
            kind: ControlKind::Choice { options, selected },
        }
    }

    /// Adds a one-line explanation. `rune-embed` shows it for toggles, choices and text fields.
    #[must_use]
    pub const fn with_hint(mut self, hint: &'static str) -> Self {
        self.hint = hint;
        self
    }

    /// A momentary button.
    pub const fn action(id: &'static str, label: &'static str) -> Self {
        Self {
            id,
            label,
            hint: "",
            kind: ControlKind::Action,
        }
    }

    /// A one-line text field holding `value`, taking at most `max_len` characters.
    pub fn text(
        id: &'static str,
        label: &'static str,
        value: impl Into<String>,
        max_len: usize,
    ) -> Self {
        Self {
            id,
            label,
            hint: "",
            kind: ControlKind::Text {
                value: value.into(),
                max_len,
            },
        }
    }

    /// A button that opens a file with one of `extensions` and sends it to the scene.
    pub const fn open_file(
        id: &'static str,
        label: &'static str,
        extensions: &'static [&'static str],
    ) -> Self {
        Self {
            id,
            label,
            hint: "",
            kind: ControlKind::OpenFile { extensions },
        }
    }

    /// A button that saves [`FeatureScene::export`]'s file.
    pub const fn save_file(id: &'static str, label: &'static str) -> Self {
        Self {
            id,
            label,
            hint: "",
            kind: ControlKind::SaveFile,
        }
    }
}

/// A new value for a [`Control`], sent by the host when the user operates it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ControlInput<'a> {
    /// A slider moved to this value (hosts send values inside the declared range).
    Slider(f32),
    /// A toggle was set on or off.
    Toggle(bool),
    /// A choice selected the option at this index.
    Choice(usize),
    /// An action button was pressed.
    Action,
    /// A text field now holds this text.
    Text(&'a str),
    /// The user picked this file for an [`ControlKind::OpenFile`] control. The scene reads it,
    /// so files that refer to others next to them still load.
    File(&'a Path),
}

/// A file a scene hands to the host to save (see [`FeatureScene::export`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileExport {
    /// Suggested file name, extension included.
    pub file_name: String,
    /// The file's contents.
    pub bytes: Vec<u8>,
}

/// A labeled figure a feature scene reports next to its controls (triangle counts, file sizes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Readout {
    /// What the figure is.
    pub label: &'static str,
    /// The figure, already formatted.
    pub value: String,
}

impl Readout {
    /// A readout of `value` under `label`.
    pub fn new(label: &'static str, value: impl Into<String>) -> Self {
        Self {
            label,
            value: value.into(),
        }
    }
}

/// What the host running a feature scene provides, passed once to [`FeatureScene::configure`].
#[derive(Clone, Copy, Default)]
pub struct HostSetup<'a> {
    /// The host shows a scene menu and control panel, so scenes that own their camera should
    /// frame themselves with [`CameraPreset::beside_hud`].
    pub hud: bool,
    /// The host draws [`FeatureScene::splats`] with a Gaussian splat pass. When `false`, scenes
    /// fall back to something the plain scene renderer can show.
    pub draws_splats: bool,
    /// A font for lettering, if the host found one (the repository ships none).
    pub font: Option<&'a Font>,
}

impl std::fmt::Debug for HostSetup<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostSetup")
            .field("hud", &self.hud)
            .field("draws_splats", &self.draws_splats)
            .field("font", &self.font.is_some())
            .finish()
    }
}

/// Font files tried by [`find_system_font`], in order.
const SYSTEM_FONTS: [&str; 8] = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "C:\\Windows\\Fonts\\arialbd.ttf",
    "C:\\Windows\\Fonts\\arial.ttf",
];

/// Loads the first of a few common system fonts that exists, for hosts that were not given one.
/// Reads a file, so call it at startup. Returns `None` on machines with none of the candidates.
pub fn find_system_font() -> Option<Font> {
    SYSTEM_FONTS
        .iter()
        .find_map(|path| relic_core::load_font_from_path(path).ok())
}

/// A viewport gesture, offered to the scene before the host applies it to its own orbit camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gesture {
    /// A rotate drag of `(dx, dy)` pixels.
    Orbit {
        /// Horizontal pixels, positive to the right.
        dx: f32,
        /// Vertical pixels, positive downward.
        dy: f32,
    },
    /// A pan drag of `(dx, dy)` pixels.
    Pan {
        /// Horizontal pixels, positive to the right.
        dx: f32,
        /// Vertical pixels, positive downward.
        dy: f32,
        /// Viewport height in pixels, for converting the drag to world units.
        viewport_height: f32,
    },
    /// A wheel zoom by `factor` (`< 1` moves in).
    Zoom {
        /// Distance multiplier.
        factor: f32,
    },
    /// Return to the home framing. The host always resets its own camera as well.
    Home,
}

/// A Gaussian splat cloud the host should draw on top of [`FeatureScene::scene`].
#[derive(Clone, Copy, Debug)]
pub struct SplatLayer<'a> {
    /// The splats, in the layer's local space.
    pub cloud: &'a GaussianSplatCloud,
    /// Local-to-world transform.
    pub transform: Mat4,
    /// Changes whenever `cloud` does, so the host knows to upload it again.
    pub revision: u64,
}

/// Volumetric light shafts a scene asks its host to draw (see [`FeatureScene::light_shafts`]):
/// a uniform haze lit by the scene's shadow-casting and gobo-projecting lights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightShafts {
    /// Brightness multiplier of the scattered light.
    pub intensity: f32,
    /// Fraction of light the haze scatters per world unit.
    pub density: f32,
    /// Longest distance marched along a view ray, in world units.
    pub max_distance: f32,
    /// Forward-scattering bias in `-0.95..=0.95`; `0.0` scatters evenly.
    pub anisotropy: f32,
    /// Optional world-space room/portal AABB `(min, max)` clipping the volumetric raymarch.
    pub bounds: Option<([f32; 3], [f32; 3])>,
}

/// Tone mapping operator a feature scene asks its host to use (see
/// [`FeatureScene::tone_mapping`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureToneMapping {
    /// ACES filmic tone mapping.
    Aces,
    /// Blender-style AgX filmic tone mapping.
    AgX,
    /// Khronos PBR Neutral tone mapping.
    PbrNeutral,
    /// Reinhard tone mapping.
    Reinhard,
    /// Linear pass-through without tone mapping.
    None,
}

/// Visibility-bitmask SSGI settings a feature scene asks its host to apply (see
/// [`FeatureScene::vbgi`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureVbgi {
    /// Whether Visibility-Bitmask SSGI is enabled on top of SSAO.
    pub enabled: bool,
    /// Indirect diffuse color-bounce strength.
    pub gi_intensity: f32,
    /// World-space horizon-search radius.
    pub radius: f32,
}

/// Ambient occlusion, octahedral bent-normal IBL steering, and Jiménez GTSO settings a feature
/// scene asks its host to apply (see [`FeatureScene::ssao`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureSsao {
    /// Whether SSAO executes.
    pub enabled: bool,
    /// View-space hemisphere sampling radius in world units.
    pub radius: f32,
    /// Ambient occlusion contrast multiplier.
    pub intensity: f32,
    /// Whether compact octahedral bent normals, Jiménez GTSO, and bent-normal IBL steering run.
    pub bent_normals: bool,
    /// Strength (`0.0..=1.0`) of Jiménez GTSO and bent-normal IBL steering.
    pub specular_occlusion: f32,
}

/// Froxel volumetric fog settings a feature scene asks its host to apply (see
/// [`FeatureScene::froxel_fog`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureFroxelFog {
    /// Base volumetric density per world unit.
    pub density: f32,
    /// Henyey-Greenstein forward-scattering anisotropy in `-0.95..=0.95`.
    pub anisotropy: f32,
    /// Maximum distance of the froxel volume in world units.
    pub max_distance: f32,
    /// Linear RGB scattering tint.
    pub color: [f32; 3],
}

/// Opt-in cinematic display post-processing settings a feature scene asks its host to apply (see
/// [`FeatureScene::cinematic`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureCinematic {
    /// Radial RGB chromatic aberration offset in UV units at the screen edge (`0.0..=0.05`).
    pub chromatic_aberration: f32,
    /// Horizontal CRT scanline modulation depth in `0.0..=1.0`.
    pub scanline_intensity: f32,
    /// Scanline frequency multiplier relative to viewport pixel rows (`0.1..=4.0`).
    pub scanline_density: f32,
    /// RGB aperture-grille phosphor triad modulation in `0.0..=1.0`.
    pub phosphor_grid: f32,
    /// Subtle CRT barrel glass curvature in `0.0..=0.5`.
    pub crt_curvature: f32,
    /// Camera / velocity motion blur shutter strength in `0.0..=2.0`.
    pub motion_blur: f32,
}

/// Stochastic screen-space reflection settings a feature scene asks its host to apply (see
/// [`FeatureScene::ssr`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureSsr {
    /// Reflection blend multiplier (`0.0` disables SSR).
    pub intensity: f32,
    /// Maximum world-space raymarch distance.
    pub max_distance: f32,
    /// Roughness cutoff above which rays fade out (`0.04..=1.0`).
    pub max_roughness: f32,
    /// Whether temporal reprojection and variance neighborhood clamping are enabled.
    pub temporal: bool,
}

/// Physical thin-lens depth-of-field bokeh settings a feature scene asks its host to apply (see
/// [`FeatureScene::bokeh`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureBokeh {
    /// Focus plane distance in world units (meters).
    pub focus_distance: f32,
    /// Lens focal length in millimeters.
    pub focal_length_mm: f32,
    /// Lens aperture f-number (`f/N`; smaller values blur more).
    pub aperture_fstop: f32,
    /// Maximum blur radius as a fraction of viewport height.
    pub max_blur: f32,
}

/// World-Space SDF + Surface Radiance Cache specular reflection settings a feature scene asks its
/// host to apply (see [`FeatureScene::sdf_reflections`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureSdfReflections {
    /// Whether World-Space SDF reflections are enabled.
    pub enabled: bool,
    /// Specular reflection radiance multiplier.
    pub intensity: f32,
    /// Maximum world-space sphere-trace distance in metres.
    pub max_distance: f32,
    /// Maximum sphere-tracing step budget per ray.
    pub max_steps: u32,
    /// Perceptual roughness cutoff (`0.02..=1.0`).
    pub roughness_cutoff: f32,
    /// Sky / horizon fallback radiance multiplier on SDF miss.
    pub sky_fallback: f32,
}

/// Opt-in screen-space anamorphic lens flare & chromatic ghosts settings a feature scene asks
/// its host to apply (see [`FeatureScene::lens_flare`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureLensFlare {
    /// Whether lens flare is enabled.
    pub enabled: bool,
    /// Additive HDR composite intensity multiplier.
    pub intensity: f32,
    /// Linear HDR luminance threshold above which bright highlights generate flare ghosts.
    pub threshold: f32,
    /// Number of mirrored chromatic ghosts (`0..=8`).
    pub ghost_count: u32,
    /// Spacing between successive mirrored ghosts.
    pub ghost_dispersal: f32,
    /// Normalized radial diffraction halo width (`0.0..=1.0`).
    pub halo_width: f32,
    /// Horizontal anamorphic streak strength (`0.0..=2.0`).
    pub anamorphic_stretch: f32,
    /// Spectral RGB chromatic dispersal strength (`0.0..=12.0`).
    pub chromatic_distortion: f32,
}

/// Opt-in separable screen-space subsurface scattering settings a feature scene asks its host
/// to apply (see [`FeatureScene::subsurface`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureSubsurface {
    /// Whether screen-space subsurface scattering is enabled.
    pub enabled: bool,
    /// Scatter blend strength in `0.0..=1.0`.
    pub strength: f32,
    /// World-space scatter width / radius in meters.
    pub radius: f32,
    /// Linear RGB Burley diffusion falloff tint.
    pub falloff: [f32; 3],
    /// Relative linear-depth discontinuity threshold rejecting silhouette bleed.
    pub depth_threshold: f32,
}

/// Opt-in single-pass HDR rain streaks & world-space dynamic wetness ripples settings a feature
/// scene asks its host to apply (see [`FeatureScene::rain`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureRain {
    /// Whether the rain & wetness stage is enabled.
    pub enabled: bool,
    /// Overall rain intensity (`0.0..=2.0`).
    pub intensity: f32,
    /// Horizontal wind slant (`-1.0..=1.0`).
    pub wind_slant: f32,
    /// Ripple expansion speed multiplier (`0.2..=3.0`).
    pub ripple_speed: f32,
    /// Surface wetness strength (`0.0..=1.0`).
    pub wetness: f32,
    /// Parallax rain streak opacity (`0.0..=1.5`).
    pub streak_opacity: f32,
    /// Deterministic animation time in seconds.
    pub time: f32,
}

/// Opt-in real-time 1-bounce flashlight & spotlight virtual point light GI settings a feature
/// scene asks its host to evaluate (see [`FeatureScene::dynamic_bounce`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureDynamicBounce {
    /// Whether 1-bounce VPL injection is enabled.
    pub enabled: bool,
    /// Indirect bounce strength multiplier (`0.0..=4.0`).
    pub bounce_strength: f32,
    /// Cutoff radius of each virtual bounce point light in world units.
    pub bounce_range: f32,
    /// Cone rays traced per spotlight (`1..=9`).
    pub rays_per_light: u32,
    /// World-space offset lifting VPLs along the hit surface normal (`>= 0.01`).
    pub normal_offset: f32,
    /// Exponential temporal smoothing rate in `1/s` (`0.0` = instant).
    pub temporal_damping: f32,
}

/// Unified GPU-driven frustum + Hi-Z occlusion + LOD culling settings a feature scene asks its
/// host renderer's `bindless_opaque` pass to apply (see [`FeatureScene::gpu_driven_bindless`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureGpuDrivenBindless {
    /// Whether 6-plane camera frustum culling is active.
    pub frustum_cull: bool,
    /// Whether conservative `HiZPyramid` max-depth occlusion culling is active.
    pub hiz_occlusion: bool,
    /// Distance thresholds `[d1, d2, d3]` separating `LOD 0..=3`.
    pub lod_distances: [f32; 3],
    /// Whether the cull camera and `HiZPyramid` depth snapshot are frozen.
    pub freeze_cull_camera: bool,
    /// Optional explicit frozen cull camera pose.
    pub frozen_camera: Option<Camera>,
}

/// Desktop / single-viewport display layout for a stereoscopic feature scene
/// (see [`FeatureScene::stereo`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FeatureStereoMode {
    /// Left eye on the left half of the viewport, right eye on the right half.
    #[default]
    SideBySide,
    /// Dubois least-squares Red-Cyan 3D anaglyph composite across the full viewport.
    RedCyanAnaglyph,
    /// Full-viewport left-eye asymmetric off-axis frustum preview.
    LeftEye,
    /// Full-viewport right-eye asymmetric off-axis frustum preview.
    RightEye,
}

/// Stereoscopic left/right XR views and display mode a feature scene asks its host to render
/// with single-pass shared shadows and lighting (see [`FeatureScene::stereo`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureStereo {
    /// Left and right eye 6-DoF poses, asymmetric `XrFov` frusta, and clip planes.
    pub views: XrStereoViews,
    /// Single-viewport composite mode for desktop / web preview.
    pub mode: FeatureStereoMode,
}

/// An anti-aliasing mode a scene asks its host for (see [`FeatureScene::anti_aliasing`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AntiAliasing {
    /// No post-process anti-aliasing (MSAA, if the host uses it, still applies).
    Off,
    /// Fast approximate anti-aliasing.
    Fxaa,
    /// Subpixel morphological anti-aliasing.
    Smaa,
    /// Temporal anti-aliasing: jittered frames accumulated until they converge.
    Taa,
}

/// How much a host can afford to draw: its quality preset, as far as a scene's own content
/// (how many instances, how many particles) is concerned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Detail {
    /// A phone or an integrated GPU.
    Low,
    /// A laptop.
    Balanced,
    /// A desktop GPU: the scene as authored.
    High,
}

/// A single-topic showcase scene a host can run generically.
///
/// Implementations are GPU- and UI-free and deterministic: all motion comes from the `dt` passed
/// to [`Self::step`].
pub trait FeatureScene {
    /// The scene to render.
    fn scene(&self) -> &Scene;

    /// Advances animation by `dt` seconds. Called only while the scene is shown.
    fn step(&mut self, dt: f32) {
        let _ = dt;
    }

    /// Whether the scene is still moving. Hosts stop redrawing once this is `false` and the
    /// camera has settled, so return `true` only while something visibly changes.
    fn is_animating(&self) -> bool {
        false
    }

    /// Sizes the scene's own content for what the host can afford. A scene that scales with
    /// `detail` changes its defaults only: a value the user picked through a control stays.
    /// Scenes are built for [`Detail::High`].
    fn set_detail(&mut self, detail: Detail) {
        let _ = detail;
    }

    /// The scene's controls with their current values, in display order.
    fn controls(&self) -> Vec<Control> {
        Vec::new()
    }

    /// Applies `input` to the control named `control`. Unknown names, mismatched input kinds,
    /// non-finite slider values and choice indices past the last option are ignored; slider
    /// values outside the declared range are clamped to it.
    fn apply(&mut self, control: &str, input: ControlInput<'_>) {
        let _ = (control, input);
    }

    /// The file a [`ControlKind::SaveFile`] control named `control` saves right now, or `None`
    /// when there is nothing to save. Hosts call it when the button is pressed, not per frame.
    fn export(&self, control: &str) -> Option<FileExport> {
        let _ = control;
        None
    }

    /// Figures to show next to the controls.
    fn readouts(&self) -> Vec<Readout> {
        Vec::new()
    }

    /// One line on the outcome of the last file action (what was imported, or why it failed),
    /// shown with the controls.
    fn status(&self) -> Option<String> {
        None
    }

    /// Whether the last file a control was handed could not be used (the reason is in
    /// [`Self::status`]). A host running unattended treats this as a failed run.
    fn file_failed(&self) -> bool {
        false
    }

    /// Tells the scene what its host provides. Called after construction, and again if what the
    /// host provides changes (a host whose splat pass fails falls back to the point preview);
    /// may build meshes and textures, so hosts never call it per frame.
    fn configure(&mut self, host: &HostSetup<'_>) {
        let _ = host;
    }

    /// The scene's own camera for a viewport of `aspect`, or `None` to use the host's orbit
    /// camera framed by [`FeatureInfo::home`].
    fn camera(&self, aspect: f32) -> Option<Camera> {
        let _ = aspect;
        None
    }

    /// Offers a viewport gesture to the scene. Returns `true` if the scene consumed it; on
    /// `false` the host applies it to its own camera.
    fn gesture(&mut self, gesture: Gesture) -> bool {
        let _ = gesture;
        false
    }

    /// Tells the scene what the pointer is over: `ray` runs from the camera through the pointer,
    /// or is `None` once the pointer has left the viewport. Returns `true` if the scene changed
    /// and should be drawn again. Hosts without a pointer never call it.
    fn hover(&mut self, ray: Option<&Ray>) -> bool {
        let _ = ray;
        false
    }

    /// Offers a click along `ray` to the scene. Returns `true` if the scene used it.
    fn click(&mut self, ray: &Ray) -> bool {
        let _ = ray;
        false
    }

    /// Offers the start of a pointer drag along `ray` to a scene-owned 3D gizmo.
    /// Returns `true` if a gizmo handle claimed the drag (suppressing viewport camera orbit).
    fn begin_drag(&mut self, ray: &Ray) -> bool {
        let _ = ray;
        false
    }

    /// Updates an active scene-owned 3D gizmo drag along `ray`. Returns `true` if handled.
    fn update_drag(&mut self, ray: &Ray) -> bool {
        let _ = ray;
        false
    }

    /// Finishes an active scene-owned 3D gizmo drag. Returns `true` if a drag ended.
    fn end_drag(&mut self) -> bool {
        false
    }

    /// Offers a key press (`"w"`, `"a"`, `"s"`, `"d"`, `"ArrowUp"`, `"ArrowDown"`, `"ArrowLeft"`,
    /// `"ArrowRight"`, `" "`) to the scene when no text field is focused. Returns `true` if the
    /// scene consumed it.
    fn key(&mut self, key: &str) -> bool {
        let _ = key;
        false
    }

    /// The light shafts the host should draw over the scene right now, if any. Hosts without a
    /// light-shaft pass ignore it and show the scene without them.
    fn light_shafts(&self) -> Option<LightShafts> {
        None
    }

    /// The anti-aliasing mode the host should use right now, or `None` for the host's own
    /// choice. Hosts without post-processing ignore it.
    fn anti_aliasing(&self) -> Option<AntiAliasing> {
        None
    }

    /// Temporal Super-Resolution (`TSR`) preset and `RCAS` sharpness the host should apply right
    /// now, or `None` to leave TSR disabled.
    fn tsr(&self) -> Option<FeatureTsr> {
        None
    }

    /// The tone mapping operator the host should use right now, or `None` for the host's default.
    fn tone_mapping(&self) -> Option<FeatureToneMapping> {
        None
    }

    /// Visibility-bitmask SSGI parameters the host should apply right now, or `None` to keep the
    /// host's default SSAO settings.
    fn vbgi(&self) -> Option<FeatureVbgi> {
        None
    }

    /// Ambient occlusion, octahedral bent-normal, and Jiménez GTSO parameters the host should
    /// apply right now, or `None` to keep the host's default SSAO settings.
    fn ssao(&self) -> Option<FeatureSsao> {
        None
    }

    /// Froxel volumetric fog parameters the host should apply right now, if any.
    fn froxel_fog(&self) -> Option<FeatureFroxelFog> {
        None
    }

    /// Cinematic display post-processing parameters the host should apply right now, if any.
    fn cinematic(&self) -> Option<FeatureCinematic> {
        None
    }

    /// Screen-space reflection parameters the host should apply right now, if any.
    fn ssr(&self) -> Option<FeatureSsr> {
        None
    }

    /// Physical thin-lens depth-of-field bokeh parameters the host should apply right now, if any.
    fn bokeh(&self) -> Option<FeatureBokeh> {
        None
    }

    /// World-Space SDF + Surface Radiance Cache reflection parameters the host should apply right
    /// now, if any.
    fn sdf_reflections(&self) -> Option<FeatureSdfReflections> {
        None
    }

    /// Screen-space anamorphic lens flare parameters the host should apply right now, if any.
    fn lens_flare(&self) -> Option<FeatureLensFlare> {
        None
    }

    /// Separable screen-space subsurface scattering parameters the host should apply right now,
    /// if any.
    fn subsurface(&self) -> Option<FeatureSubsurface> {
        None
    }

    /// Single-pass HDR rain streaks & world-space wetness parameters the host should apply right
    /// now, if any.
    fn rain(&self) -> Option<FeatureRain> {
        None
    }

    /// Real-time 1-bounce flashlight & spotlight GI parameters the host should evaluate right
    /// now, if any.
    fn dynamic_bounce(&self) -> Option<FeatureDynamicBounce> {
        None
    }

    /// Unified GPU-driven frustum + Hi-Z occlusion + LOD culling parameters the host should
    /// apply to its `bindless_opaque` multi-draw indirect pass right now, if any.
    fn gpu_driven_bindless(&self) -> Option<FeatureGpuDrivenBindless> {
        None
    }

    /// A splat cloud for the host to draw over the scene, if there is one right now.
    fn splats(&self) -> Option<SplatLayer<'_>> {
        None
    }

    /// Stereoscopic left/right XR views and composite mode the host should render with single-pass
    /// shared shadows and lighting, or `None` for standard monocular rendering.
    ///
    /// Hosts without stereo rendering support fall back cleanly to [`Self::camera`].
    fn stereo(&self, aspect: f32) -> Option<FeatureStereo> {
        let _ = aspect;
        None
    }
}

/// Every registered feature scene, built once and indexed by [`FeatureId`].
pub struct FeatureDeck {
    scenes: Vec<Box<dyn FeatureScene>>,
}

impl Default for FeatureDeck {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for FeatureDeck {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FeatureDeck")
            .field("scenes", &self.scenes.len())
            .finish()
    }
}

impl FeatureDeck {
    /// Builds every scene in [`FEATURES`] for a host that provides nothing beyond rendering
    /// [`FeatureScene::scene`].
    pub fn new() -> Self {
        Self::for_host(&HostSetup::default())
    }

    /// Like [`Self::new`], with lettering set in [`find_system_font`]'s font when there is one.
    pub fn with_system_font() -> Self {
        let font = find_system_font();
        Self::for_host(&HostSetup {
            font: font.as_ref(),
            ..HostSetup::default()
        })
    }

    /// Builds every scene in [`FEATURES`] and configures each for `host`.
    pub fn for_host(host: &HostSetup<'_>) -> Self {
        Self {
            scenes: FEATURES
                .iter()
                .map(|entry| {
                    let mut scene = (entry.build)();
                    scene.configure(host);
                    scene
                })
                .collect(),
        }
    }

    /// The scene registered under `id`.
    pub fn get(&self, id: FeatureId) -> &dyn FeatureScene {
        self.scenes[id.index()].as_ref()
    }

    /// The scene registered under `id`, mutably.
    pub fn get_mut(&mut self, id: FeatureId) -> &mut dyn FeatureScene {
        self.scenes[id.index()].as_mut()
    }

    /// Sizes every scene for `detail` (see [`FeatureScene::set_detail`]).
    pub fn set_detail(&mut self, detail: Detail) {
        for scene in &mut self.scenes {
            scene.set_detail(detail);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn registry_ids_are_unique_kebab_case_and_round_trip_through_parse() {
        let mut seen = HashSet::new();
        for id in FeatureId::all() {
            let info = id.info();
            assert!(seen.insert(info.id), "duplicate feature id {}", info.id);
            assert!(
                !info.id.is_empty()
                    && info
                        .id
                        .chars()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-'),
                "{} is not kebab-case",
                info.id
            );
            assert!(!info.title.is_empty() && !info.summary.is_empty());
            assert_eq!(FeatureId::parse(info.id), Some(id));
            assert_eq!(FeatureId::parse(&info.id.to_ascii_uppercase()), Some(id));
        }
        assert_eq!(seen.len(), FEATURES.len());
        assert_eq!(FeatureId::new(FEATURES.len()), None);
        assert_eq!(FeatureId::parse("no-such-scene"), None);
    }

    #[test]
    fn every_scene_builds_and_declares_unique_controls_that_report_their_value() {
        let mut deck = FeatureDeck::new();
        for id in FeatureId::all() {
            let title = id.info().title;
            let controls = deck.get(id).controls();
            let names: HashSet<_> = controls.iter().map(|c| c.id).collect();
            assert_eq!(names.len(), controls.len(), "{title}: duplicate control id");

            for control in &controls {
                let input = match control.kind {
                    ControlKind::Slider { min, max, .. } => ControlInput::Slider((min + max) * 0.5),
                    ControlKind::Toggle { on } => ControlInput::Toggle(!on),
                    ControlKind::Choice { options, selected } => {
                        ControlInput::Choice((selected + 1) % options.len())
                    }
                    ControlKind::Action => ControlInput::Action,
                    ControlKind::Text { .. } => ControlInput::Text("Ab 1"),
                    // File controls are exercised by the scenes that declare them.
                    ControlKind::OpenFile { .. } | ControlKind::SaveFile => continue,
                };
                deck.get_mut(id).apply(control.id, input);
                let after = deck.get(id).controls();
                let now = after
                    .iter()
                    .find(|c| c.id == control.id)
                    .unwrap_or_else(|| panic!("{title}: control {} vanished", control.id));
                match (&now.kind, input) {
                    (ControlKind::Slider { value, .. }, ControlInput::Slider(sent)) => {
                        assert!(
                            (value - sent).abs() < 1e-4,
                            "{title}: {} ignored",
                            control.id
                        );
                    }
                    (ControlKind::Toggle { on }, ControlInput::Toggle(sent)) => {
                        assert_eq!(*on, sent, "{title}: {} ignored", control.id);
                    }
                    (ControlKind::Choice { selected, .. }, ControlInput::Choice(sent)) => {
                        assert_eq!(*selected, sent, "{title}: {} ignored", control.id);
                    }
                    (ControlKind::Action, ControlInput::Action) => {}
                    (ControlKind::Text { value, .. }, ControlInput::Text(sent)) => {
                        assert_eq!(value, sent, "{title}: {} ignored", control.id);
                    }
                    (kind, _) => panic!("{title}: {} changed kind to {kind:?}", control.id),
                }
            }
        }
    }

    /// A host draws controls straight from the declaration, so a scene must not declare one the
    /// host cannot draw: an empty or inverted slider range, a value outside it, a choice with no
    /// options.
    #[test]
    fn every_declared_control_is_well_formed() {
        let deck = FeatureDeck::new();
        for id in FeatureId::all() {
            let title = id.info().title;
            for control in deck.get(id).controls() {
                let name = control.id;
                assert!(!name.is_empty() && !control.label.is_empty(), "{title}");
                match control.kind {
                    ControlKind::Slider { value, min, max } => {
                        assert!(
                            value.is_finite() && min.is_finite() && max.is_finite(),
                            "{title}: {name} has a non-finite value or range"
                        );
                        assert!(min < max, "{title}: {name} has an empty or inverted range");
                        assert!(
                            (min..=max).contains(&value),
                            "{title}: {name} starts at {value}, outside {min}..={max}"
                        );
                    }
                    ControlKind::Choice { options, selected } => {
                        assert!(!options.is_empty(), "{title}: {name} has no options");
                        assert!(
                            selected < options.len(),
                            "{title}: {name} selects option {selected} of {}",
                            options.len()
                        );
                    }
                    ControlKind::Text { ref value, max_len } => {
                        assert!(max_len > 0, "{title}: {name} accepts no text");
                        assert!(
                            value.chars().count() <= max_len,
                            "{title}: {name} starts longer than its limit"
                        );
                    }
                    ControlKind::OpenFile { extensions } => {
                        assert!(
                            !extensions.is_empty(),
                            "{title}: {name} accepts no file type"
                        );
                        for extension in extensions {
                            assert!(
                                !extension.is_empty()
                                    && extension.chars().all(|c| c.is_ascii_alphanumeric()),
                                "{title}: {name} lists '{extension}', not a bare extension"
                            );
                        }
                    }
                    ControlKind::Toggle { .. } | ControlKind::Action | ControlKind::SaveFile => {}
                }
            }
        }
    }

    /// The `apply` contract for input a host did not sanitize: sliders clamp to their declared
    /// range, and non-finite values and choices past the last option change nothing.
    #[test]
    fn out_of_range_and_non_finite_inputs_never_leave_the_declared_range() {
        let mut deck = FeatureDeck::new();
        for id in FeatureId::all() {
            let title = id.info().title;
            for control in deck.get(id).controls() {
                let name = control.id;
                match control.kind {
                    ControlKind::Slider { min, max, .. } => {
                        for (sent, expected) in [(min - 1.0, min), (max + 1.0, max)] {
                            deck.get_mut(id).apply(name, ControlInput::Slider(sent));
                            assert_eq!(
                                slider_value(&deck, id, name),
                                expected,
                                "{title}: {name} did not clamp {sent}"
                            );
                        }
                        for sent in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                            deck.get_mut(id).apply(name, ControlInput::Slider(sent));
                            assert_eq!(
                                slider_value(&deck, id, name),
                                max,
                                "{title}: {name} accepted {sent}"
                            );
                        }
                    }
                    ControlKind::Choice { options, .. } => {
                        let before = deck.get(id).controls();
                        deck.get_mut(id)
                            .apply(name, ControlInput::Choice(options.len()));
                        deck.get_mut(id)
                            .apply(name, ControlInput::Choice(usize::MAX));
                        assert_eq!(deck.get(id).controls(), before, "{title}: {name}");
                    }
                    ControlKind::Toggle { .. }
                    | ControlKind::Action
                    | ControlKind::Text { .. }
                    | ControlKind::OpenFile { .. }
                    | ControlKind::SaveFile => {}
                }
            }
        }
    }

    /// Text and file controls take whatever the user types or picks: text stays one line within
    /// the declared limit, and a path that cannot be read changes nothing but the status.
    #[test]
    fn hostile_text_and_unreadable_files_leave_every_scene_well_formed() {
        let mut deck = FeatureDeck::new();
        let long = "x".repeat(10_000);
        for id in FeatureId::all() {
            let title = id.info().title;
            for control in deck.get(id).controls() {
                let name = control.id;
                match control.kind {
                    ControlKind::Text { max_len, .. } => {
                        for sent in [
                            long.as_str(),
                            "a\nb\u{0}c\td",
                            "\u{1F600}\u{301}\u{5d0}",
                            "",
                        ] {
                            deck.get_mut(id).apply(name, ControlInput::Text(sent));
                            let now = deck.get(id).controls();
                            let Some(ControlKind::Text { value, .. }) =
                                now.iter().find(|c| c.id == name).map(|c| &c.kind)
                            else {
                                panic!("{title}: {name} is no longer a text field");
                            };
                            assert!(value.chars().count() <= max_len, "{title}: {name}");
                            assert!(
                                !value.chars().any(char::is_control),
                                "{title}: {name} kept a control character from {sent:?}"
                            );
                        }
                    }
                    ControlKind::OpenFile { .. } => {
                        let before = deck.get(id).controls();
                        let meshes = deck.get(id).scene().meshes().len();
                        for path in ["", "no/such/file.bin", "."] {
                            deck.get_mut(id)
                                .apply(name, ControlInput::File(std::path::Path::new(path)));
                            assert!(deck.get(id).status().is_some(), "{title}: {name} is silent");
                        }
                        assert_eq!(deck.get(id).controls(), before, "{title}: {name}");
                        assert_eq!(deck.get(id).scene().meshes().len(), meshes);
                    }
                    ControlKind::SaveFile => {
                        assert!(
                            deck.get(id).export("no-such-control").is_none(),
                            "{title}: exports for a control it does not have"
                        );
                    }
                    _ => {}
                }
            }
        }
    }

    #[test]
    fn the_system_font_deck_sets_its_lettering_in_the_font_it_finds() {
        let found = find_system_font().is_some();
        let deck = FeatureDeck::with_system_font();
        let id = FeatureId::parse("text").expect("text is registered");
        let font = deck
            .get(id)
            .readouts()
            .into_iter()
            .find(|readout| readout.label == "Font")
            .expect("the Text scene reports its font");
        assert_eq!(font.value != "None", found);
    }

    /// Every transform a scene shows stays finite whatever time step a host passes.
    #[test]
    fn a_non_finite_or_negative_time_step_never_reaches_a_transform() {
        // A host that draws splats and has a font, so every scene shows all it can animate.
        let font = find_system_font();
        let mut deck = FeatureDeck::for_host(&HostSetup {
            draws_splats: true,
            font: font.as_ref(),
            ..HostSetup::default()
        });
        for id in FeatureId::all() {
            let title = id.info().title;
            // Switch every animation on.
            for control in deck.get(id).controls() {
                if matches!(control.kind, ControlKind::Toggle { .. }) {
                    deck.get_mut(id)
                        .apply(control.id, ControlInput::Toggle(true));
                }
            }
            for dt in [0.1, f32::INFINITY, f32::NAN, f32::NEG_INFINITY, -1.0, 0.1] {
                deck.get_mut(id).step(dt);
                let feature = deck.get(id);
                let scene = feature.scene();
                for mesh in scene.meshes() {
                    assert!(
                        scene.world_matrix(mesh.node).is_finite(),
                        "{title}: a mesh transform is not finite after step({dt})"
                    );
                }
                if let Some(layer) = feature.splats() {
                    assert!(
                        layer.transform.is_finite(),
                        "{title}: splats after step({dt})"
                    );
                }
            }
        }
    }

    fn slider_value(deck: &FeatureDeck, id: FeatureId, name: &str) -> f32 {
        deck.get(id)
            .controls()
            .into_iter()
            .find_map(|c| match c.kind {
                ControlKind::Slider { value, .. } if c.id == name => Some(value),
                _ => None,
            })
            .unwrap_or_else(|| panic!("no slider {name}"))
    }

    #[test]
    fn unknown_controls_and_mismatched_inputs_leave_a_scene_unchanged() {
        let mut deck = FeatureDeck::new();
        for id in FeatureId::all() {
            let before = deck.get(id).controls();
            deck.get_mut(id)
                .apply("no-such-control", ControlInput::Action);
            for control in &before {
                let wrong = match control.kind {
                    ControlKind::Slider { .. } => ControlInput::Choice(0),
                    _ => ControlInput::Slider(0.5),
                };
                deck.get_mut(id).apply(control.id, wrong);
            }
            assert_eq!(deck.get(id).controls(), before, "{}", id.info().title);
        }
    }
}
