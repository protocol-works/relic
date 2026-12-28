//! Dynamic light lists of a [`Scene`]: extra directional, point, spot, and LTC area lights
//! ([`RectAreaLight`], [`DiscAreaLight`], and [`TubeAreaLight`]).

use super::Scene;
use crate::area_light::{DiscAreaLight, RectAreaLight, TubeAreaLight};
use crate::material::{DirectionalLight, PointLight, SpotLight};

impl Scene {
    /// Appends an additional [`DirectionalLight`] (beyond [`Self::directional_light`]) and returns
    /// its slice index.
    pub fn add_directional_light(&mut self, light: DirectionalLight) -> usize {
        let idx = self.extra_directional_lights.len();
        self.extra_directional_lights.push(light);
        idx
    }

    /// Additional directional lights added via [`Self::add_directional_light`].
    pub fn extra_directional_lights(&self) -> &[DirectionalLight] {
        &self.extra_directional_lights
    }

    /// Mutable slice of additional directional lights.
    pub fn extra_directional_lights_mut(&mut self) -> &mut [DirectionalLight] {
        &mut self.extra_directional_lights
    }

    /// Appends a [`PointLight`] and returns its index in [`Self::point_lights`].
    pub fn add_point_light(&mut self, light: PointLight) -> usize {
        let idx = self.point_lights.len();
        self.point_lights.push(light);
        idx
    }

    /// Registered point lights.
    pub fn point_lights(&self) -> &[PointLight] {
        &self.point_lights
    }

    /// Mutable access to registered point lights for per-frame animation.
    pub fn point_lights_mut(&mut self) -> &mut [PointLight] {
        &mut self.point_lights
    }

    /// Appends a [`SpotLight`] and returns its index in [`Self::spot_lights`].
    pub fn add_spot_light(&mut self, light: SpotLight) -> usize {
        let idx = self.spot_lights.len();
        self.spot_lights.push(light);
        idx
    }

    /// Registered spotlights.
    pub fn spot_lights(&self) -> &[SpotLight] {
        &self.spot_lights
    }

    /// Mutable access to registered spotlights for per-frame animation.
    pub fn spot_lights_mut(&mut self) -> &mut [SpotLight] {
        &mut self.spot_lights
    }

    /// Appends a [`RectAreaLight`] and returns its index in [`Self::rect_area_lights`].
    pub fn add_rect_area_light(&mut self, light: RectAreaLight) -> usize {
        let idx = self.rect_area_lights.len();
        self.rect_area_lights.push(light);
        idx
    }

    /// Registered rectangular area lights.
    pub fn rect_area_lights(&self) -> &[RectAreaLight] {
        &self.rect_area_lights
    }

    /// Mutable access to registered rectangular area lights for per-frame animation.
    pub fn rect_area_lights_mut(&mut self) -> &mut [RectAreaLight] {
        &mut self.rect_area_lights
    }

    /// Appends a [`DiscAreaLight`] and returns its index in [`Self::disc_area_lights`].
    pub fn add_disc_area_light(&mut self, light: DiscAreaLight) -> usize {
        let idx = self.disc_area_lights.len();
        self.disc_area_lights.push(light);
        idx
    }

    /// Registered circular disc area lights.
    pub fn disc_area_lights(&self) -> &[DiscAreaLight] {
        &self.disc_area_lights
    }

    /// Mutable access to registered circular disc area lights for per-frame animation.
    pub fn disc_area_lights_mut(&mut self) -> &mut [DiscAreaLight] {
        &mut self.disc_area_lights
    }

    /// Appends a [`TubeAreaLight`] and returns its index in [`Self::tube_area_lights`].
    pub fn add_tube_area_light(&mut self, light: TubeAreaLight) -> usize {
        let idx = self.tube_area_lights.len();
        self.tube_area_lights.push(light);
        idx
    }

    /// Registered capsule / tube area lights.
    pub fn tube_area_lights(&self) -> &[TubeAreaLight] {
        &self.tube_area_lights
    }

    /// Mutable access to registered capsule / tube area lights for per-frame animation.
    pub fn tube_area_lights_mut(&mut self) -> &mut [TubeAreaLight] {
        &mut self.tube_area_lights
    }

    /// Clears all dynamic extra directional, point, spot, and area lights (keeping
    /// [`Self::ambient_light`], [`Self::hemisphere_light`], and primary
    /// [`Self::directional_light`]).
    pub fn clear_extra_lights(&mut self) {
        self.extra_directional_lights.clear();
        self.point_lights.clear();
        #[cfg(feature = "dynamic-bounce")]
        self.dynamic_bounce_lights.clear();
        self.spot_lights.clear();
        self.rect_area_lights.clear();
        self.disc_area_lights.clear();
        self.tube_area_lights.clear();
    }
}
