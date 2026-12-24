//! Renderer-agnostic, zero-allocation debug gizmo callback trait.
//!
//! Implement [`DebugSink`] to forward geometry to the host in the pose's model space.
//! Use [`NoopDebugSink`] during replay to skip visualization. The host owns any buffering
//! and must reserve its own capacity to keep drawing allocation-free.

use glam::Vec3;

use crate::skeleton::Radians;

/// Zero-allocation debug drawing sink implemented by visual sandboxes (`wgpu`) or engine
/// gizmo bridges (e.g. `bevy_gizmos`).
pub trait DebugSink {
    /// Per-step or per-chain optimization hint. Returning false lets solvers skip
    /// geometry preparation. Solvers may cache the hint across a batch of draws,
    /// so sinks with strict budgets should also enforce them in the draw methods.
    #[inline]
    fn is_enabled(&self) -> bool {
        true
    }

    /// Draw a segment between two model-space points using normalized RGBA components.
    fn draw_line(&mut self, start: Vec3, end: Vec3, rgba: [f32; 4]);
    /// Mark a model-space center with a sphere of the given radius in scene units.
    fn draw_sphere(&mut self, center: Vec3, radius: f32, rgba: [f32; 4]);
    /// Sweep a sphere between the two cap centers, using the same units as the pose.
    fn draw_capsule(&mut self, head: Vec3, tail: Vec3, radius: f32, rgba: [f32; 4]);
    /// Draw an angular bound about `axis` with a half-angle in radians and axial length in scene
    /// units.
    fn draw_cone(
        &mut self,
        apex: Vec3,
        axis: Vec3,
        half_angle: Radians,
        length: f32,
        rgba: [f32; 4],
    );
}

/// Zero-cost no-op sink compiled away completely when debug visualization is disabled.
#[derive(Copy, Clone, Debug, Default)]
pub struct NoopDebugSink;

impl DebugSink for NoopDebugSink {
    #[inline]
    fn is_enabled(&self) -> bool {
        false
    }

    #[inline]
    fn draw_line(&mut self, _start: Vec3, _end: Vec3, _rgba: [f32; 4]) {}
    #[inline]
    fn draw_sphere(&mut self, _center: Vec3, _radius: f32, _rgba: [f32; 4]) {}
    #[inline]
    fn draw_capsule(&mut self, _head: Vec3, _tail: Vec3, _radius: f32, _rgba: [f32; 4]) {}
    #[inline]
    fn draw_cone(
        &mut self,
        _apex: Vec3,
        _axis: Vec3,
        _half_angle: Radians,
        _length: f32,
        _rgba: [f32; 4],
    ) {
    }
}
