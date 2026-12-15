//! The GPU timer an [`EffectComposer`] writes its passes' timestamps through while a
//! [`crate::Renderer`] with timings on draws through it ([`crate::Renderer::set_gpu_timings`]).

use super::EffectComposer;
use crate::timing::{PassTimer, pass_writes};

impl EffectComposer {
    /// Sets the timer of the frame being drawn, or `None` while timings are off.
    pub(crate) fn set_pass_timer(&mut self, timer: Option<PassTimer>) {
        self.pass_timer = timer;
    }

    /// The timer of the frame being drawn, for stages that record passes of their own.
    pub(super) fn pass_timer(&self) -> Option<&PassTimer> {
        self.pass_timer.as_ref()
    }

    /// Timestamp writes for a pass named `name`, or `None` outside a timed frame.
    pub(super) fn timestamps(
        &self,
        name: &'static str,
    ) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        pass_writes(self.pass_timer(), name)
    }
}
