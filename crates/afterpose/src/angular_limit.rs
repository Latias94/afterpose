//! Limit the change in local rotation between simulation ticks.
//!
//! Run this after IK and constraints, before display-only springs. The first sample seeds
//! [`AngularVelocityState`]. Save it with the other Tier 1 histories, or reset it when
//! teleporting. For rest-relative angle bounds within one pose, see [`crate::JointLimit`].
//!
//! ```
//! use afterpose::{BoneId, Pose, SkeletonBuilder, Transform, angular_limit::*};
//! use afterpose::math::{quat_angle_between, quat_from_axis_angle};
//! use glam::{Quat, Vec3};
//!
//! let mut builder = SkeletonBuilder::new(Default::default());
//! builder.add_bone(None, Transform::IDENTITY);
//! let (rig, _) = builder.build()?;
//! let mut pose = Pose::from_rest(&rig);
//! let mut history = AngularVelocityState::new(&rig);
//! let config = AngularVelocityConfig { max_angular_velocity: 1.0, ..Default::default() };
//! step_angular_velocity_limit(&rig, &mut pose, &config, &mut history, 0.1);
//! pose.set_local_rotation(&rig, BoneId(0), quat_from_axis_angle(Vec3::Y, 1.0));
//! step_angular_velocity_limit(&rig, &mut pose, &config, &mut history, 0.1);
//! let angle = quat_angle_between(Quat::IDENTITY, pose.local(BoneId(0)).rotation);
//! assert!((angle - 0.1).abs() < 1e-5);
//! # Ok::<(), afterpose::SkeletonError>(())
//! ```

use alloc::boxed::Box;
use alloc::vec;
use glam::Quat;

use crate::math::{
    quat_angle_between, quat_from_axis_angle, quat_mul, quat_normalize, quat_to_scaled_axis,
    vec3_length,
};
use crate::{BoneId, Pose, Skeleton};

/// Per-frame angular speed policy in parent space.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AngularVelocityConfig {
    /// Maximum radians per second. Nonpositive values and NaN hold the previous rotation.
    pub max_angular_velocity: f32,
    /// An empty list selects all bones. Invalid indices are ignored.
    pub bones: Box<[BoneId]>,
    /// Apply the limit to the complement of a nonempty list.
    pub exclude: bool,
}

impl Default for AngularVelocityConfig {
    fn default() -> Self {
        Self {
            max_angular_velocity: f32::MAX,
            bones: Box::default(),
            exclude: false,
        }
    }
}

/// Reusable rollback state holding the last emitted rotation for each bone.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "AngularSnapshot"))]
#[doc(alias = "rollback")]
pub struct AngularVelocityState {
    previous: Box<[Quat]>,
    // Reusable membership bits keep unsorted include/exclude lists linear.
    #[cfg_attr(feature = "serde", serde(skip))]
    selected: Box<[u64]>,
    initialized: bool,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct AngularSnapshot {
    previous: Box<[Quat]>,
    initialized: bool,
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
impl TryFrom<AngularSnapshot> for AngularVelocityState {
    type Error = &'static str;

    fn try_from(snapshot: AngularSnapshot) -> Result<Self, Self::Error> {
        let n = snapshot.previous.len();
        if n >= u16::MAX as usize
            || snapshot
                .previous
                .iter()
                .any(|&q| !q.is_finite() || (crate::math::quat_length_sq(q) - 1.0).abs() > 1e-4)
        {
            return Err("invalid angular velocity history");
        }
        Ok(Self {
            previous: snapshot.previous,
            initialized: snapshot.initialized,
            selected: vec![0; n.div_ceil(64)].into_boxed_slice(),
        })
    }
}

impl AngularVelocityState {
    /// Allocate history once. The first step captures the incoming pose as-is.
    pub fn new(skeleton: &Skeleton) -> Self {
        Self {
            previous: vec![Quat::IDENTITY; skeleton.len()].into_boxed_slice(),
            selected: vec![0; skeleton.len().div_ceil(64)].into_boxed_slice(),
            initialized: false,
        }
    }

    /// Restore a snapshot in place. Panics if the bone counts differ.
    pub fn copy_from(&mut self, snapshot: &Self) {
        let words = self.previous.len().div_ceil(64);
        assert_eq!(self.previous.len(), snapshot.previous.len());
        assert_eq!(self.selected.len(), words);
        assert_eq!(snapshot.selected.len(), words);
        self.previous.copy_from_slice(&snapshot.previous);
        self.selected.fill(0);
        self.initialized = snapshot.initialized;
    }

    /// Discard history before a discontinuity such as a teleport.
    pub fn reset(&mut self) {
        self.initialized = false;
        self.previous.fill(Quat::IDENTITY);
        self.selected.fill(0);
    }
}

fn limited_rotation(prev: Quat, target: Quat, max_angle: f32) -> Quat {
    if max_angle == 0.0 {
        return prev;
    }
    let r = quat_to_scaled_axis(quat_mul(target, prev.conjugate()));
    let length = vec3_length(r);
    if length == 0.0 {
        return prev;
    }
    let axis = r / length;
    let candidate = |step| quat_normalize(quat_mul(quat_from_axis_angle(axis, step), prev));
    let full = candidate(max_angle);
    let actual = quat_angle_between(prev, full);
    if actual <= max_angle {
        return full;
    }
    // The final product can round above the ceiling for several adjacent steps.
    // Keep a verified lower bound while bisecting down to f32 precision.
    let (mut lo, mut hi) = (0.0, max_angle);
    let mut best = prev;
    // Most overshoots are only a few ulps. Probe near the ceiling first.
    let probe = max_angle - (actual - max_angle) - 2.0 * f32::EPSILON;
    if probe > 0.0 {
        let q = candidate(probe);
        if quat_angle_between(prev, q) <= max_angle {
            lo = probe;
            best = q;
        } else {
            hi = probe;
        }
    }
    for _ in 0..24 {
        let step = (lo + hi) * 0.5;
        if step == lo || step == hi {
            break;
        }
        let q = candidate(step);
        if quat_angle_between(prev, q) <= max_angle {
            best = q;
            lo = step;
        } else {
            hi = step;
        }
    }
    best
}

/// Clamp each selected joint to `max_angular_velocity * dt` radians along the
/// shortest arc. After capture, nonpositive or non-finite `dt` in seconds leaves
/// both history and pose intact.
/// Unselected joints track the input so changes in selection never use stale data.
///
/// # Panics
/// The skeleton, pose and state must have matching bone counts.
pub fn step_angular_velocity_limit(
    skeleton: &Skeleton,
    pose: &mut Pose,
    config: &AngularVelocityConfig,
    state: &mut AngularVelocityState,
    dt: f32,
) {
    assert_eq!(skeleton.len(), pose.len());
    assert_eq!(state.previous.len(), pose.len());
    if !state.initialized {
        for (prev, local) in state.previous.iter_mut().zip(pose.locals()) {
            *prev = local.rotation;
        }
        state.initialized = true;
        return;
    }
    if !dt.is_finite() || dt <= 0.0 {
        return;
    }
    let max_angle = config.max_angular_velocity.max(0.0) * dt;
    for &bone in &config.bones {
        let i = bone.index();
        if i < pose.len() {
            state.selected[i / 64] |= 1 << (i % 64);
        }
    }
    for (i, prev) in state.previous.iter_mut().enumerate() {
        let bone = BoneId(i as u16);
        let mut q = pose.local(bone).rotation;
        let listed = state.selected[i / 64] & (1 << (i % 64)) != 0;
        if config.bones.is_empty() || listed != config.exclude {
            let angle = quat_angle_between(*prev, q);
            if angle > max_angle {
                q = limited_rotation(*prev, q, max_angle);
                pose.set_local_rotation(skeleton, bone, q);
            }
        }
        *prev = q;
    }
    state.selected.fill(0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::quat_from_axis_angle;
    use crate::{CoordSystem, SkeletonBuilder, Transform};
    use core::f32::consts::PI;
    use glam::{Affine3A, Vec3};

    #[test]
    fn rounded_ceiling_makes_progress_and_converges() {
        let mut q = Quat::from_xyzw(0.0, 0.0, 0.323_522_7, 0.946_220_46);
        for _ in 0..7 {
            let distance = quat_angle_between(q, Quat::IDENTITY);
            let next = if distance <= 0.1 {
                Quat::IDENTITY
            } else {
                limited_rotation(q, Quat::IDENTITY, 0.1)
            };
            let step = quat_angle_between(q, next);
            assert!(step <= 0.1 && step > distance.min(0.1) - 1e-6);
            q = next;
        }
        assert_eq!(q, Quat::IDENTITY);
    }

    #[test]
    fn subnormal_half_turn_uses_the_same_step_direction_as_zero() {
        let target = Quat::from_xyzw(1., 0., 0., -5e-7);
        assert!(limited_rotation(Quat::IDENTITY, target, 0.1).x < 0.);
        for s in [1e-20, 0.0, -0.0] {
            let prev = Quat::from_xyzw(1.0, 0.0, 0.0, s);
            let target = Quat::from_xyzw(0.0, 1.0, 0.0, -s);
            assert!(limited_rotation(prev, target, 0.1).y > 0.0);
        }
    }

    fn rig() -> (Skeleton, AngularVelocityState, AngularVelocityConfig) {
        let mut b = SkeletonBuilder::new(CoordSystem::default());
        b.add_bone(None, Transform::IDENTITY);
        b.add_bone(Some(0), Transform::IDENTITY);
        let s = b.build().unwrap().0;
        let state = AngularVelocityState::new(&s);
        (
            s,
            state,
            AngularVelocityConfig {
                max_angular_velocity: 2.0,
                ..Default::default()
            },
        )
    }

    #[test]
    fn half_turn_advances_from_each_limited_output_and_replays() {
        let (s, mut state, cfg) = rig();
        let mut pose = Pose::from_rest(&s);
        let dt = 0.05;
        step_angular_velocity_limit(&s, &mut pose, &cfg, &mut state, dt);
        assert_eq!(pose.dirty_locals_iter().count(), 0);
        let snapshot = state.clone();
        let target = Transform::from_rotation(quat_from_axis_angle(Vec3::Z, PI));
        let mut prev = Quat::IDENTITY;
        for i in 1..=32 {
            pose.reset_from_locals(Affine3A::IDENTITY, &[target; 2])
                .unwrap();
            step_angular_velocity_limit(&s, &mut pose, &cfg, &mut state, dt);
            let q = pose.local(BoneId(0)).rotation;
            assert!(quat_angle_between(prev, q) <= 0.100001);
            assert!(
                (quat_angle_between(Quat::IDENTITY, q) - (i as f32 * 0.1).min(PI)).abs() < 1e-5
            );
            assert_eq!(pose.is_local_dirty(BoneId(1)), i < 32);
            prev = q;
        }
        state.copy_from(&snapshot);
        assert_eq!(state, snapshot);
        step_angular_velocity_limit(&s, &mut pose, &cfg, &mut state, dt);
        assert!(
            (quat_angle_between(Quat::IDENTITY, pose.local(BoneId(0)).rotation) - 0.1).abs() < 1e-6
        );
    }

    #[test]
    fn filters_track_unselected_bones_and_reset_captures_new_baseline() {
        let (s, mut state, mut cfg) = rig();
        let mut pose = Pose::from_rest(&s);
        step_angular_velocity_limit(&s, &mut pose, &cfg, &mut state, 0.1);
        let q = quat_from_axis_angle(Vec3::X, 1.0);
        let target = Transform::from_rotation(q);
        pose.reset_from_locals(Affine3A::IDENTITY, &[target; 2])
            .unwrap();
        let before = state.clone();
        for dt in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            step_angular_velocity_limit(&s, &mut pose, &cfg, &mut state, dt);
            assert_eq!(state, before);
            assert_eq!(pose.locals(), &[target; 2]);
        }
        cfg.bones = Box::new([BoneId(0)]);
        pose.refresh_all(&s);
        step_angular_velocity_limit(&s, &mut pose, &cfg, &mut state, 0.1);
        assert!(pose.is_local_dirty(BoneId(0)) && pose.is_model_dirty(BoneId(1)));
        assert_eq!(pose.local(BoneId(1)), target);
        cfg.exclude = true;
        pose.reset_to_rest(&s, Affine3A::IDENTITY).unwrap();
        step_angular_velocity_limit(&s, &mut pose, &cfg, &mut state, 0.1);
        assert!(!pose.is_local_dirty(BoneId(0)));
        assert!((quat_angle_between(q, pose.local(BoneId(1)).rotation) - 0.2).abs() < 1e-6);
        state.reset();
        pose.reset_to_rest(&s, Affine3A::IDENTITY).unwrap();
        step_angular_velocity_limit(&s, &mut pose, &cfg, &mut state, 0.1);
        assert_eq!(pose.locals(), s.rest_locals());
    }

    #[test]
    fn small_angles_obey_the_exact_speed_ceiling() {
        let (s, mut state, mut cfg) = rig();
        let mut pose = Pose::from_rest(&s);
        cfg.max_angular_velocity = 0.045;
        for prev in [Quat::IDENTITY, quat_from_axis_angle(Vec3::Y, 1.3)] {
            for angle in [0.059, 0.055, 0.05] {
                state.reset();
                pose.set_local_rotation(&s, BoneId(0), prev);
                step_angular_velocity_limit(&s, &mut pose, &cfg, &mut state, 1.0);
                let target = quat_mul(quat_from_axis_angle(Vec3::X, angle), prev);
                pose.set_local_rotation(&s, BoneId(0), target);
                step_angular_velocity_limit(&s, &mut pose, &cfg, &mut state, 1.0);
                let actual = quat_angle_between(prev, pose.local(BoneId(0)).rotation);
                assert!(
                    actual <= cfg.max_angular_velocity && actual > 0.044999,
                    "{actual}"
                );
            }
        }
    }

    #[test]
    fn invalid_scratch_length_cannot_partially_restore_history() {
        extern crate std;
        let (_, mut state, _) = rig();
        let original = state.clone();
        let mut invalid = original.clone();
        invalid.previous[0] = quat_from_axis_angle(Vec3::Z, 1.0);
        invalid.selected = Box::default();
        let result =
            std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| state.copy_from(&invalid)));
        assert!(result.is_err());
        assert_eq!(state, original);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn snapshot_rebuilds_scratch_and_rejects_invalid_history() {
        let dto = |q| AngularSnapshot {
            previous: vec![q; 65].into_boxed_slice(),
            initialized: true,
        };
        let state = AngularVelocityState::try_from(dto(Quat::IDENTITY)).unwrap();
        assert_eq!(&*state.selected, &[0, 0]);
        assert!(AngularVelocityState::try_from(dto(Quat::from_xyzw(0.0, 0.0, 0.0, 0.0))).is_err());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn deserializer_rejects_injected_selection_bits() {
        use serde::Deserialize;
        use serde::de::value::{Error, MapDeserializer};

        let map = MapDeserializer::<_, Error>::new([("selected", 0_u64)].into_iter());
        let error = AngularVelocityState::deserialize(map).unwrap_err();
        assert!(alloc::string::ToString::to_string(&error).contains("selected"));
    }
}
