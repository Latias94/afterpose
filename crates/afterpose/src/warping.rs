//! Stateless adjustments to freshly sampled locomotion and traversal clips.
//!
//! Warp the character root first, then turn the pelvis and read the new ankle
//! positions for stride warping. Apply foot locks last so a planted foot keeps
//! its world anchor. All positions and velocities share the world frame of FK.
//! Angles follow positive quaternion rotation about the specified up axis.
//!
//! # Land a climb at a ledge
//!
//! Cache the authored landing frame once. Each sample comes from the original
//! clip, including the root's vertical arc.
//!
//! ```
//! use afterpose::{CoordSystem, Radians, Transform, warping::*};
//! use glam::Vec3;
//!
//! let end = Transform::from_translation(Vec3::new(0.0, 1.0, -1.0));
//! let ledge = Vec3::new(0.4, 1.2, -1.0);
//! let config = MotionWarpConfig {
//!     window: MotionWarpWindow { start: 0.2, end: 0.8 },
//!     authored_end: end,
//!     target: MotionWarpTarget { position_ws: ledge, yaw: Radians::ZERO },
//! };
//! let landing = warp_root_transform(CoordSystem::default(), &config, 0.8, end).unwrap();
//! assert_eq!(landing.translation, ledge);
//! ```

use core::f32::consts::PI;
use glam::Vec3;

use crate::math::*;
use crate::{BoneId, CoordSystem, Pose, Radians, Skeleton, Transform};

fn smoothstep(t: f32) -> f32 {
    let t = clamp(t, 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn horizontal(v: Vec3, up: Vec3) -> Vec3 {
    // Normalizing an oblique up vector can change its last bits. Reject
    // near-parallel residuals before they can be normalized into a heading.
    let [v, up] = [v, up].map(|v| v.to_array().map(f64::from));
    let vertical = dot_wide(v, up) / dot_wide(up, up);
    let h = core::array::from_fn(|i| v[i] - up[i] * vertical);
    let sq = dot_wide(h, h);
    if sq <= f64::from(EPS_SQ) || sq <= 1e-10 * dot_wide(v, v) {
        Vec3::ZERO
    } else {
        Vec3::from_array(h.map(|x| x as f32))
    }
}

fn yaw_between(from: Vec3, to: Vec3, up: Vec3) -> f32 {
    let sine = vec3_dot(up, vec3_cross(from, to));
    let cosine = vec3_dot(from, to);
    // The rear seam must not depend on the sign of a rounded zero.
    if cosine < 0.0 && abs(sine) <= EPS {
        PI
    } else {
        atan2(sine, cosine)
    }
}

/// Pelvis turn and optional spine compensation on a rigid chain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrientationWarpConfig<'a> {
    /// Lower-body pivot. All descendants inherit its turn.
    pub pelvis: BoneId,
    /// Strict descendants in ascending order from pelvis toward head. Each
    /// cancels an equal share of the turn. Intermediate joints may be omitted.
    pub spine: &'a [BoneId],
    /// Maximum absolute turn before weighting, clamped to `[0, PI]`.
    pub max_yaw: Radians,
}

/// Directions measured before applying this tick's warp.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OrientationWarpInput {
    /// Travel direction of the authored clip in world space.
    pub forward_ws: Vec3,
    /// Desired world velocity in units per second. Vertical motion is ignored.
    pub velocity_ws: Vec3,
    /// Blend parameter, eased from zero to one with a cubic smoothstep.
    pub alpha: f32,
}

/// Turn the pelvis toward travel about character up, keeping the final spine
/// joint's world orientation fixed. An empty spine leaves the turn uncompensated.
/// Parent frames must be rigid or uniformly scaled, including reflections.
/// Returns the applied signed yaw. Invalid chains, stationary samples and
/// unusable directions return zero without changing local transforms.
pub fn solve_orientation_warp(
    skeleton: &Skeleton,
    pose: &mut Pose,
    config: &OrientationWarpConfig<'_>,
    input: &OrientationWarpInput,
) -> Radians {
    let Some(up) = vec3_normalize_checked(mat3a_mul_vec3(
        pose.root().matrix3,
        skeleton.coord_system().up,
    )) else {
        return Radians::ZERO;
    };
    let (Some(from), Some(to)) = (
        vec3_normalize_checked(horizontal(input.forward_ws, up)),
        vec3_normalize_checked(horizontal(input.velocity_ws, up)),
    ) else {
        return Radians::ZERO;
    };
    let limit = clamp(config.max_yaw.get(), 0.0, PI);
    let yaw = clamp(yaw_between(from, to, up), -limit, limit) * smoothstep(input.alpha);
    if yaw == 0.0 || skeleton.len() != pose.len() || config.pelvis.index() >= pose.len() {
        return Radians::ZERO;
    }
    let mut previous = config.pelvis;
    for &bone in config.spine {
        if bone == previous || !skeleton.is_in_subtree(previous, bone) {
            return Radians::ZERO;
        }
        previous = bone;
    }

    // Walk upward so every parent frame is still the original FK sample.
    // Rotations about the same world axis commute, even on a bent spine.
    let counter = -yaw / config.spine.len().max(1) as f32;
    for bone in config.spine.iter().rev().copied().chain([config.pelvis]) {
        let parent = match skeleton.parent(bone) {
            Some(p) => pose.model_lazy(skeleton, p),
            None => pose.root(),
        };
        let axis = local_axial_vector(parent.matrix3, up);
        let angle = if bone == config.pelvis { yaw } else { counter };
        let turn = quat_from_axis_angle(axis, angle);
        let rotation = quat_normalize(quat_mul(turn, pose.local(bone).rotation));
        pose.set_local_rotation(skeleton, bone, rotation);
    }
    Radians::from_radians(yaw)
}

/// Speed ratio limits and optional vertical reach budget.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StrideWarpConfig {
    /// Minimum nonnegative stride multiplier.
    pub min_scale: f32,
    /// Upper bound on the multiplier before blending.
    pub max_scale: f32,
    /// Maximum pelvis lowering in world units. Zero disables compensation.
    pub max_pelvis_drop: f32,
}

impl Default for StrideWarpConfig {
    fn default() -> Self {
        Self {
            min_scale: 0.0,
            max_scale: 2.0,
            max_pelvis_drop: 0.0,
        }
    }
}

/// One biped sample after heading adjustment and before foot locking.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StrideWarpInput {
    /// Pelvis or root position. Use the pelvis for height compensation.
    pub pivot_ws: Vec3,
    /// Animated ankle positions, in leg order.
    pub ankle_targets_ws: [Vec3; 2],
    /// Desired travel velocity in world units per second.
    pub velocity_ws: Vec3,
    /// Horizontal clip speed at the current playback rate, in the same units.
    pub authored_speed: f32,
    /// Eased influence from zero to one.
    pub alpha: f32,
}

/// Goals for [`crate::ik::TwoBoneIkParams`] or unlocked [`crate::foot_ik::LegPlan`]s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrideWarpOutput {
    /// Effective stride multiplier after blending.
    pub scale: f32,
    /// World targets with the original heights and lateral spacing.
    pub ankle_targets_ws: [Vec3; 2],
    /// Add to [`crate::foot_ik::FootPlantingPlan::pelvis_world_shift`] before leg IK.
    pub pelvis_world_shift: Vec3,
}

/// Scale only the displacement along horizontal travel. For a lengthened
/// stride, lower the pelvis by the larger of the two drops needed to preserve
/// the original pivot-to-ankle distances, subject to the configured budget.
/// Returns `None` on invalid data. A missing heading or near-zero clip speed
/// leaves the targets unchanged.
pub fn solve_stride_warp(
    coord: CoordSystem,
    config: &StrideWarpConfig,
    input: &StrideWarpInput,
) -> Option<StrideWarpOutput> {
    let up = vec3_normalize_checked(coord.up)?;
    if !input.pivot_ws.is_finite()
        || !input.velocity_ws.is_finite()
        || !input.ankle_targets_ws.iter().all(|p| p.is_finite())
        || !input.authored_speed.is_finite()
        || input.authored_speed < 0.0
        || !input.alpha.is_finite()
        || !config.min_scale.is_finite()
        || !config.max_scale.is_finite()
        || config.min_scale < 0.0
        || config.max_scale < config.min_scale
        || !config.max_pelvis_drop.is_finite()
        || config.max_pelvis_drop < 0.0
    {
        return None;
    }
    let mut out = StrideWarpOutput {
        scale: 1.0,
        ankle_targets_ws: input.ankle_targets_ws,
        pelvis_world_shift: Vec3::ZERO,
    };
    let velocity = horizontal(input.velocity_ws, up);
    let speed = vec3_length(velocity);
    if !velocity.is_finite() || !speed.is_finite() {
        return None;
    }
    if speed <= EPS || input.authored_speed <= EPS {
        return Some(out);
    }
    let direction = vec3_normalize_checked(velocity)?;
    let ratio = (speed / input.authored_speed).clamp(config.min_scale, config.max_scale);
    let weight = smoothstep(input.alpha);
    out.scale = (1.0 - weight) + ratio * weight;
    if out.scale == 1.0 {
        return Some(out);
    }
    let mut drop = 0.0_f32;
    for ankle in &mut out.ankle_targets_ws {
        let offset = *ankle - input.pivot_ws;
        let along = vec3_dot(offset, direction);
        *ankle += direction * (along * (out.scale - 1.0));
        if !ankle.is_finite() {
            return None;
        }
        if config.max_pelvis_drop > 0.0 && out.scale > 1.0 {
            let height = -vec3_dot(offset, up);
            let extended = along * out.scale;
            let remaining = height * height + along * along - extended * extended;
            drop = drop.max(height - sqrt(remaining));
        }
    }
    out.pelvis_world_shift = -up * drop.min(config.max_pelvis_drop);
    Some(out)
}

/// Absolute world goal at the sync point.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MotionWarpTarget {
    /// Desired position in world units.
    pub position_ws: Vec3,
    /// Heading from [`CoordSystem::forward`] about [`CoordSystem::up`].
    pub yaw: Radians,
}

/// Clip times in seconds, or normalized phase when using the default `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MotionWarpWindow {
    /// First instant of the correction, with zero influence.
    pub start: f32,
    /// Sync point, strictly after `start`.
    pub end: f32,
}

impl Default for MotionWarpWindow {
    fn default() -> Self {
        Self {
            start: 0.0,
            end: 1.0,
        }
    }
}

/// Fixed inputs for a traversal. Keep these unchanged throughout the window.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MotionWarpConfig {
    /// Time range over which the correction eases in.
    pub window: MotionWarpWindow,
    /// Unwarped world root sampled at `window.end`.
    pub authored_end: Transform,
    /// World-space landing goal.
    pub target: MotionWarpTarget,
}

impl MotionWarpConfig {
    fn phase(&self, time: f32) -> Option<f32> {
        let MotionWarpWindow { start, end } = self.window;
        if !time.is_finite() || !start.is_finite() || !end.is_finite() || end <= start {
            return None;
        }
        // Widen before subtracting so even opposite finite extremes work.
        let fraction = (f64::from(time) - f64::from(start)) / (f64::from(end) - f64::from(start));
        Some(smoothstep(fraction.clamp(0.0, 1.0) as f32))
    }

    fn translate(&self, sample: Vec3, phase: f64) -> Vec3 {
        Vec3::from_array(core::array::from_fn(|i| {
            let end = f64::from(self.authored_end.translation[i]);
            let goal = f64::from(self.target.position_ws[i]);
            let sample = f64::from(sample[i]);
            // Preserve the exact sync point even if the goal is tiny relative to the end.
            if phase == 1.0 && sample == end {
                goal as f32
            } else {
                (sample + (goal - end) * phase) as f32
            }
        }))
    }

    fn correction(&self, coord: CoordSystem) -> Option<(Vec3, f32)> {
        let up = vec3_normalize_checked(coord.up)?;
        let forward = vec3_normalize_checked(horizontal(coord.forward, up))?;
        let end = self.authored_end.validate_finite_unit()?;
        if !self.target.position_ws.is_finite() || !self.target.yaw.get().is_finite() {
            return None;
        }
        let heading = horizontal(quat_mul_vec3(end.rotation, forward), up);
        // A vertical forward has no heading. Use the endpoint's twist instead.
        let from = vec3_normalize_checked(heading).unwrap_or_else(|| {
            let (_, twist) = swing_twist_decompose(end.rotation, up);
            quat_mul_vec3(twist, forward)
        });
        let to = quat_mul_vec3(quat_from_axis_angle(up, self.target.yaw.get()), forward);
        Some((up, yaw_between(from, to, up)))
    }
}

/// Apply a smooth, additive world correction to an unwarped sample. This
/// preserves the authored detail and never divides by remaining travel, even
/// for a stationary clip. The correction is held after the window. Scale and
/// tilt are preserved. Invalid times, transforms or goals return `None`.
pub fn warp_root_transform(
    coord: CoordSystem,
    config: &MotionWarpConfig,
    time: f32,
    authored: Transform,
) -> Option<Transform> {
    let mut root = authored.validate_finite_unit()?;
    let phase = config.phase(time)?;
    let (up, yaw) = config.correction(coord)?;
    if phase > 0.0 {
        root.translation = config.translate(root.translation, f64::from(phase));
        root.rotation = quat_normalize(quat_mul(
            quat_from_axis_angle(up, yaw * phase),
            root.rotation,
        ));
    }
    root.is_finite().then_some(root)
}

/// Warp one world-space delta between two clip times. Add translation and
/// **left** multiply rotation onto the previous warped root. Pass through the
/// authored scale factor. Splitting an interval gives the same motion up to
/// rounding, including when pitch and yaw do not commute. Invalid inputs or
/// an unrepresentable result return `None`.
pub fn warp_root_motion_delta(
    coord: CoordSystem,
    config: &MotionWarpConfig,
    from_time: f32,
    to_time: f32,
    authored_delta: Transform,
) -> Option<Transform> {
    let mut delta = authored_delta.validate_finite_unit()?;
    let a = config.phase(from_time)?;
    let b = config.phase(to_time)?;
    let (up, yaw) = config.correction(coord)?;
    if a != b {
        delta.translation = config.translate(delta.translation, f64::from(b) - f64::from(a));
    }
    // (C_b Q_b) (C_a Q_a)^-1 = C_b (Q_b Q_a^-1) C_a^-1.
    let before = quat_from_axis_angle(up, -yaw * a);
    let after = quat_from_axis_angle(up, yaw * b);
    delta.rotation = quat_normalize(quat_mul(after, quat_mul(delta.rotation, before)));
    delta.is_finite().then_some(delta)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ik::tests::chain;
    use glam::Quat;

    #[test]
    fn rear_seam_is_positive_clamped_and_eased() {
        let rig = chain(Vec3::Y);
        let mut pose = Pose::from_rest(&rig);
        let config = OrientationWarpConfig {
            pelvis: BoneId(0),
            spine: &[BoneId(1), BoneId(2)],
            max_yaw: Radians::from_radians(1.0),
        };
        let input = OrientationWarpInput {
            forward_ws: Vec3::NEG_Z,
            velocity_ws: Vec3::Z,
            alpha: 0.25,
        };
        let yaw = solve_orientation_warp(&rig, &mut pose, &config, &input);
        assert_eq!(yaw.get(), 0.15625);
        for (i, expected) in [yaw.get(), yaw.get() * 0.5, 0.0].into_iter().enumerate() {
            let model = pose.model_lazy(&rig, BoneId(i as u16));
            let rotation = extract_rotation_or_identity(model.matrix3);
            assert!(quat_angle_between(rotation, quat_from_axis_angle(Vec3::Y, expected)) < EPS);
        }
    }

    #[test]
    fn invalid_chains_and_missing_heading_do_not_edit_the_pose() {
        let rig = chain(Vec3::Y);
        let mut pose = Pose::from_rest(&rig);
        let config = OrientationWarpConfig {
            pelvis: BoneId(0),
            spine: &[],
            max_yaw: Radians::from_radians(PI),
        };
        let mut input = OrientationWarpInput {
            forward_ws: Vec3::NEG_Z,
            velocity_ws: Vec3::ZERO,
            alpha: 1.0,
        };
        for velocity in [Vec3::ZERO, Vec3::Y, Vec3::NAN, Vec3::INFINITY] {
            input.velocity_ws = velocity;
            assert_eq!(
                solve_orientation_warp(&rig, &mut pose, &config, &input),
                Radians::ZERO
            );
        }
        input.velocity_ws = Vec3::X;
        for spine in [
            [BoneId(1), BoneId::NONE],
            [BoneId(2), BoneId(1)],
            [BoneId(1); 2],
        ] {
            let config = OrientationWarpConfig {
                spine: &spine,
                ..config
            };
            assert_eq!(
                solve_orientation_warp(&rig, &mut pose, &config, &input),
                Radians::ZERO
            );
        }
        assert!(!pose.has_dirty_locals());
    }

    #[test]
    fn stride_preserves_reach_or_respects_drop_budget() {
        let mut input = StrideWarpInput {
            pivot_ws: Vec3::Y,
            ankle_targets_ws: [Vec3::new(-0.2, 0.0, 0.4), Vec3::new(0.2, 0.0, -0.1)],
            velocity_ws: Vec3::Z * 2.0 + Vec3::Y,
            authored_speed: 1.0,
            alpha: 1.0,
        };
        let mut config = StrideWarpConfig {
            max_pelvis_drop: 1.0,
            ..Default::default()
        };
        let solve = |cfg: &StrideWarpConfig, sample: &StrideWarpInput| {
            solve_stride_warp(CoordSystem::RH_Y_UP, cfg, sample).unwrap()
        };
        let out = solve(&config, &input);
        let before = vec3_length(input.ankle_targets_ws[0] - input.pivot_ws);
        let after = vec3_length(out.ankle_targets_ws[0] - input.pivot_ws - out.pelvis_world_shift);
        assert!(abs(before - after) < EPS);
        config.max_pelvis_drop = 0.01;
        assert_eq!(solve(&config, &input).pelvis_world_shift, -Vec3::Y * 0.01);
        input.velocity_ws = Vec3::ZERO;
        assert_eq!(
            solve(&config, &input).ankle_targets_ws,
            input.ankle_targets_ws
        );
        input.velocity_ws = Vec3::X;
        input.authored_speed = EPS;
        assert_eq!(solve(&config, &input).scale, 1.0);
    }

    fn traversal() -> MotionWarpConfig {
        MotionWarpConfig {
            window: MotionWarpWindow {
                start: 2.0,
                end: 4.0,
            },
            authored_end: Transform::IDENTITY,
            target: MotionWarpTarget {
                position_ws: Vec3::X * 4.0,
                yaw: Radians::from_radians(PI),
            },
        }
    }

    #[test]
    fn stationary_clip_eases_in_and_holds_the_target() {
        let coord = CoordSystem::LH_Z_UP;
        let config = traversal();
        for (time, x) in [
            (1.0, 0.0),
            (2.0, 0.0),
            (2.5, 0.625),
            (3.0, 2.0),
            (4.0, 4.0),
            (7.0, 4.0),
        ] {
            let root = warp_root_transform(coord, &config, time, Transform::IDENTITY).unwrap();
            let delta =
                warp_root_motion_delta(coord, &config, 1.0, time, Transform::IDENTITY).unwrap();
            assert_eq!(root.translation, Vec3::X * x);
            assert_eq!(root.translation, delta.translation);
            assert!(quat_angle_between(root.rotation, delta.rotation) < EPS);
            assert!(
                quat_angle_between(root.rotation, quat_from_axis_angle(Vec3::Z, x * PI / 4.0))
                    < EPS
            );
        }
        for (a, b) in [(2.0, 2.001), (3.999, 4.0)] {
            let delta = warp_root_motion_delta(coord, &config, a, b, Transform::IDENTITY).unwrap();
            assert!(vec3_length(delta.translation) < 5e-6);
            assert!(quat_angle_between(delta.rotation, Quat::IDENTITY) < 5e-6);
        }
    }

    #[test]
    fn invalid_window_and_nonfinite_samples_are_rejected() {
        let coord = CoordSystem::default();
        let mut config = traversal();
        config.window.end = config.window.start;
        assert!(warp_root_transform(coord, &config, 2.0, Transform::IDENTITY).is_none());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            config = traversal();
            assert!(
                warp_root_motion_delta(coord, &config, bad, 2.0, Transform::IDENTITY).is_none()
            );
            config.target.yaw = Radians::from_radians(bad);
            assert!(warp_root_transform(coord, &config, 4.0, Transform::IDENTITY).is_none());
            config = traversal();
            config.authored_end.translation.x = bad;
            assert!(
                warp_root_motion_delta(coord, &config, 2.0, 4.0, Transform::IDENTITY).is_none()
            );
        }
    }
}
