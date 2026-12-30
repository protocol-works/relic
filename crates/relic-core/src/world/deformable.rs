//! Deformable snow, wet-sand, and soft-mud heightfield attachment on [`Scene`].

use super::Scene;
use crate::deformable::{DeformImprint, DeformableSurfaceField};

impl Scene {
    /// Attaches a [`DeformableSurfaceField`] to this scene.
    #[must_use]
    pub fn with_deformable_surface(mut self, surface: DeformableSurfaceField) -> Self {
        self.deformable_surface = Some(surface);
        self
    }

    /// Sets or clears (`None`) the scene's [`DeformableSurfaceField`].
    pub fn set_deformable_surface(&mut self, surface: Option<DeformableSurfaceField>) {
        self.deformable_surface = surface;
    }

    /// Active [`DeformableSurfaceField`], if configured on this scene.
    #[inline]
    pub fn deformable_surface(&self) -> Option<&DeformableSurfaceField> {
        self.deformable_surface.as_ref()
    }

    /// Mutable access to the scene's [`DeformableSurfaceField`], if configured.
    #[inline]
    pub fn deformable_surface_mut(&mut self) -> Option<&mut DeformableSurfaceField> {
        self.deformable_surface.as_mut()
    }

    /// Stamps `imprint` into [`Self::deformable_surface`] when present, returning `true` if any
    /// texel changed.
    #[inline]
    pub fn stamp_deformable_imprint(&mut self, imprint: DeformImprint) -> bool {
        self.deformable_surface
            .as_mut()
            .is_some_and(|field| field.stamp_imprint(imprint))
    }

    /// Advances exponential snowfall / wind-fill recovery on [`Self::deformable_surface`] by `dt`
    /// seconds when present.
    #[inline]
    pub fn step_deformable_surface(&mut self, dt: f32) {
        if let Some(field) = &mut self.deformable_surface {
            field.step(dt);
        }
    }
}
