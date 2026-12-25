//! Animation-side impact response and recovery from an external ragdoll.
//!
//! For small impacts, queue angular kicks with [`apply_hit_impulse`] and call
//! [`step_hit_reaction`] once per tick on fresh animation locals. Save the state
//! for rollback. For simulated falls, the host physics engine owns rigid bodies,
//! motors and contacts. Supply bone frames with body-to-bone offsets removed.
//! Keep [`Pose::root`] fixed across capture and recovery. Skeleton roots carry
//! the displacement relative to that frame, so the inertializer can smooth it.
//!
//! # Recover from a fall
//!
//! ```
//! use afterpose::{Pose, SkeletonBuilder, Transform, hit_reaction::*, inertialize::*};
//! use glam::Vec3;
//!
//! let mut builder = SkeletonBuilder::new(Default::default());
//! builder.add_bone(None, Transform::IDENTITY);
//! let (rig, _) = builder.build().unwrap();
//! let mut pose = Pose::from_rest(&rig);
//! let mut snapshot = RagdollSnapshot::new(&rig);
//! let config = InertializerConfig::default();
//! let mut history = InertializerState::new(&rig, config.mode);
//!
//! let bodies = [Some(Transform::from_translation(Vec3::X))];
//! assert!(capture_ragdoll_world_poses(&rig, &mut pose, &bodies, &mut snapshot));
//! handoff_ragdoll_to_inertializer(&snapshot, None, &mut history).unwrap();
//! let mut get_up = [Transform::IDENTITY];
//! history.trigger_transition(&config, &get_up, None, None);
//! history.update_locals(&config, &mut get_up, None, 0.0);
//! assert_eq!(get_up[0].translation, Vec3::X);
//! ```

use alloc::boxed::Box;
use alloc::vec;
use core::f32::consts::PI;
use glam::Vec3;

use crate::ik::end_effector_rotation;
use crate::inertialize::{InertializerState, SeedPoseError};
use crate::math::*;
use crate::spring_damper::decay_spring_damper_exact_quat_lie;
use crate::{BoneId, JointVelocity, Pose, Radians, Skeleton, Transform};

/// Local recoil limits and propagation by distance from the impact bone.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HitReactionConfig {
    /// Parent first, then grandparent and so on. Missing weights are zero.
    pub ancestor_weights: Box<[f32]>,
    /// Children first, then grandchildren, shared by all branches at each depth.
    pub descendant_weights: Box<[f32]>,
    /// Maximum offset per joint in radians, clamped to `[0, PI]`.
    pub max_angle: Radians,
    /// Critical spring half-life in seconds. Zero clears recoil on the next tick.
    pub halflife: f32,
}

impl Default for HitReactionConfig {
    fn default() -> Self {
        Self {
            ancestor_weights: Box::new([0.5, 0.25]),
            descendant_weights: Box::new([0.25]),
            max_angle: Radians::from_degrees(30.0),
            halflife: 0.1,
        }
    }
}

/// Instantaneous change in angular velocity, already scaled by inverse inertia.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HitImpulse {
    /// Impact joint, which receives the full impulse.
    pub bone: BoneId,
    /// World-space angular kick in radians per second.
    pub angular_velocity_ws: Vec3,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Recoil {
    offset: Vec3,
    rate: Vec3,
}

/// Tier 1 history of parent-frame rotation vectors and their derivatives.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "HitReactionSnapshot"))]
#[doc(alias = "rollback")]
pub struct HitReactionState {
    joints: Box<[Recoil]>,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct HitReactionSnapshot {
    joints: Box<[Recoil]>,
}

#[cfg(feature = "serde")]
impl TryFrom<HitReactionSnapshot> for HitReactionState {
    type Error = &'static str;

    fn try_from(snapshot: HitReactionSnapshot) -> Result<Self, Self::Error> {
        let joints = snapshot.joints;
        if joints.len() > u16::MAX as usize
            || joints
                .iter()
                .any(|j| !j.offset.is_finite() || !j.rate.is_finite())
        {
            return Err("invalid hit reaction history");
        }
        Ok(Self { joints })
    }
}

impl HitReactionState {
    /// Allocate a resting spring for each bone in DFS order.
    pub fn new(skeleton: &Skeleton) -> Self {
        Self {
            joints: vec![Recoil::default(); skeleton.len()].into_boxed_slice(),
        }
    }

    /// Clear all impulses and offsets without reallocating.
    pub fn reset(&mut self) {
        self.joints.fill(Recoil::default());
    }

    /// Restore an equal-sized history in place. Panics on bone count mismatch.
    pub fn copy_from(&mut self, snapshot: &Self) {
        self.joints.copy_from_slice(&snapshot.joints);
    }

    /// Whether any joint still has a displacement or velocity.
    pub fn is_active(&self) -> bool {
        self.joints.iter().any(|joint| *joint != Recoil::default())
    }
}

/// Queue a kick without editing any local transform. The current pose supplies
/// each parent frame. Parents must be rigid or uniformly scaled, including
/// reflections. Weights clamp to `[0, 1]` and non-finite weights are zero.
/// Returns `false` on incompatible buffers, invalid bone or non-finite impulse.
pub fn apply_hit_impulse(
    skeleton: &Skeleton,
    pose: &mut Pose,
    config: &HitReactionConfig,
    state: &mut HitReactionState,
    impulse: HitImpulse,
) -> bool {
    let hit = impulse.bone;
    if state.joints.len() != skeleton.len()
        || pose.len() != skeleton.len()
        || hit.index() >= skeleton.len()
        || !impulse.angular_velocity_ws.is_finite()
    {
        return false;
    }
    let mut kick = |bone: BoneId, weight: f32| {
        let weight = clamp(weight, 0.0, 1.0);
        if weight == 0.0 {
            return;
        }
        let parent = match skeleton.parent(bone) {
            Some(p) => pose.model_lazy(skeleton, p),
            None => pose.root(),
        };
        let omega = local_axial_vector(parent.matrix3, impulse.angular_velocity_ws * weight);
        let joint = &mut state.joints[bone.index()];
        let rate = joint.rate + so3_left_jacobian_inv(joint.offset, omega);
        if rate.is_finite() {
            joint.rate = rate;
        }
    };
    kick(hit, 1.0);
    let mut ancestor = hit;
    for &weight in &config.ancestor_weights {
        let Some(parent) = skeleton.parent(ancestor) else {
            break;
        };
        kick(parent, weight);
        ancestor = parent;
    }

    // Follow the DFS path, popping back to the next sibling's parent. Skip
    // deeper subtrees entirely once the last falloff level has been applied.
    let mut parent = hit;
    let mut level = 0;
    let mut i = hit.index() + 1;
    while !config.descendant_weights.is_empty() && i < skeleton.subtree_end(hit) {
        let bone = BoneId(i as u16);
        while i >= skeleton.subtree_end(parent) {
            parent = skeleton.parents()[parent.index()];
            level -= 1;
        }
        kick(bone, config.descendant_weights[level]);
        if level + 1 == config.descendant_weights.len() {
            i = skeleton.subtree_end(bone);
        } else {
            parent = bone;
            level += 1;
            i += 1;
        }
    }
    true
}

/// Advance the critical springs and prepend their offsets to fresh local
/// rotations. Zero `dt` evaluates without advancing. Invalid times, non-finite
/// limits or incompatible buffers return `false` without editing pose or history.
pub fn step_hit_reaction(
    skeleton: &Skeleton,
    pose: &mut Pose,
    config: &HitReactionConfig,
    state: &mut HitReactionState,
    dt: f32,
) -> bool {
    if pose.len() != skeleton.len()
        || state.joints.len() != skeleton.len()
        || !dt.is_finite()
        || dt < 0.0
        || !config.halflife.is_finite()
        || config.halflife < 0.0
        || !config.max_angle.get().is_finite()
    {
        return false;
    }
    let limit = clamp(config.max_angle.get(), 0.0, PI);
    for (i, joint) in state.joints.iter_mut().enumerate() {
        if *joint == Recoil::default() {
            continue;
        }
        if limit == 0.0 {
            if dt > 0.0 {
                *joint = Recoil::default();
            }
            continue;
        }
        let (mut offset, mut rate) =
            decay_spring_damper_exact_quat_lie(joint.offset, joint.rate, config.halflife, dt);
        let length = vec3_length(offset);
        if length > limit {
            let axis = vec3_normalize(offset);
            offset = axis * limit;
            if dt > 0.0 {
                // The outward speed can exceed f32::MAX even for a finite rate.
                let [axis, v] = [axis, rate].map(|v| v.to_array().map(f64::from));
                let outward = dot_wide(v, axis).max(0.0) / dot_wide(axis, axis);
                let bound = f64::from(f32::MAX);
                rate = Vec3::from_array(core::array::from_fn(|i| {
                    (v[i] - axis[i] * outward).clamp(-bound, bound) as f32
                }));
            }
        }
        if dt > 0.0 {
            *joint = Recoil { offset, rate };
        }
        if offset != Vec3::ZERO {
            let bone = BoneId(i as u16);
            let q = quat_mul(quat_from_scaled_axis(offset), pose.local(bone).rotation);
            pose.set_local_rotation(skeleton, bone, quat_normalize(q));
        }
    }
    true
}

/// Reusable local pose for a blend or inertialized get-up. Unmapped bones keep
/// their animation sample for a full-pose handoff and are skipped during blending.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "RagdollData"))]
pub struct RagdollSnapshot {
    locals: Box<[Transform]>,
    mapped: Box<[bool]>,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RagdollData {
    locals: Box<[Transform]>,
    mapped: Box<[bool]>,
}

#[cfg(feature = "serde")]
impl TryFrom<RagdollData> for RagdollSnapshot {
    type Error = &'static str;

    fn try_from(data: RagdollData) -> Result<Self, Self::Error> {
        let RagdollData { locals, mapped } = data;
        if locals.len() != mapped.len() || !valid_locals(&locals) {
            return Err("invalid ragdoll snapshot");
        }
        Ok(Self { locals, mapped })
    }
}

fn valid_locals(locals: &[Transform]) -> bool {
    locals.len() <= u16::MAX as usize
        && locals
            .iter()
            .all(|t| t.is_finite() && abs(quat_length_sq(t.rotation) - 1.0) <= 1e-4)
}

impl RagdollSnapshot {
    /// Allocate both buffers once, initialized to the rig's rest locals.
    pub fn new(skeleton: &Skeleton) -> Self {
        Self {
            locals: skeleton.rest_locals().into(),
            mapped: vec![false; skeleton.len()].into_boxed_slice(),
        }
    }

    /// Captured parent-relative transforms, including fallback animation locals.
    pub fn locals(&self) -> &[Transform] {
        &self.locals
    }

    fn fits(&self, pose: &Pose) -> bool {
        self.locals.len() == pose.len() && self.mapped.len() == pose.len()
    }
}

/// Capture a pose already converted to local space. `None` selects all bones
/// for blending. Out-of-range subset entries are ignored. A buffer mismatch or
/// invalid local returns `false` without replacing the previous snapshot.
pub fn capture_ragdoll_local_poses(
    pose: &Pose,
    subset: Option<&[BoneId]>,
    snapshot: &mut RagdollSnapshot,
) -> bool {
    if !snapshot.fits(pose) || !valid_locals(pose.locals()) {
        return false;
    }
    snapshot.locals.copy_from_slice(pose.locals());
    snapshot.mapped.fill(subset.is_none());
    if let Some(bones) = subset {
        for bone in bones {
            if let Some(slot) = snapshot.mapped.get_mut(bone.index()) {
                *slot = true;
            }
        }
    }
    true
}

/// Overlay world bone frames on a fresh animation pose and capture the result.
/// `world` is indexed by DFS bone ID. Use `None` for a missing body or omit a
/// trailing range. Invalid frames and singular parents are skipped. Top-level
/// mapped ragdoll roots (either skeleton roots or mapped bodies with no mapped
/// ancestor, such as a pelvis under an unmapped root bone) also receive
/// translation relative to their parent frame. Child lengths under mapped
/// ancestors and all scales remain authored. Returns `false` if the base pose
/// or buffer sizes are invalid.
pub fn capture_ragdoll_world_poses(
    skeleton: &Skeleton,
    pose: &mut Pose,
    world: &[Option<Transform>],
    snapshot: &mut RagdollSnapshot,
) -> bool {
    if skeleton.len() != pose.len()
        || !pose.root().is_finite()
        || !capture_ragdoll_local_poses(pose, Some(&[]), snapshot)
    {
        return false;
    }
    // DFS subtrees are contiguous. Keep the outermost mapped interval even
    // when a shorter nested interval ends before the next sibling.
    let mut mapped_subtree_end = 0;
    for (i, body) in world.iter().take(skeleton.len()).enumerate() {
        let Some(body) = body.filter(|t| t.is_finite()) else {
            continue;
        };
        let bone = BoneId(i as u16);
        let parent = match skeleton.parent(bone) {
            Some(p) => pose.model_lazy(skeleton, p),
            None => pose.root(),
        };
        let has_mapped_ancestor = i < mapped_subtree_end;
        let mut local = pose.local(bone);
        if !has_mapped_ancestor {
            let Some(inv) = try_invert_mat3a(parent.matrix3) else {
                continue;
            };
            local.translation =
                mat3a_mul_vec3(inv, body.translation - Vec3::from(parent.translation));
        }
        let Some(rotation) = end_effector_rotation(parent, local, body.rotation, 1.0) else {
            continue;
        };
        local.rotation = rotation;
        if has_mapped_ancestor {
            // Only strict ancestors have been refreshed since the first mapping.
            pose.set_local_in_dirty_subtree(bone, local);
        } else {
            pose.set_local(skeleton, bone, local);
        }
        snapshot.locals[i] = local;
        snapshot.mapped[i] = true;
        mapped_subtree_end = mapped_subtree_end.max(skeleton.subtree_end(bone));
    }
    true
}

/// Blend selected ragdoll locals toward a freshly sampled animation pose.
/// `alpha` is recovery progress, eased with smoothstep. Zero restores the
/// snapshot and one leaves the animation untouched. Incompatible buffers or
/// non-finite progress return `false` without editing the pose.
pub fn blend_ragdoll_to_pose(
    skeleton: &Skeleton,
    pose: &mut Pose,
    snapshot: &RagdollSnapshot,
    alpha: f32,
) -> bool {
    if skeleton.len() != pose.len() || !snapshot.fits(pose) || !alpha.is_finite() {
        return false;
    }
    let t = clamp(alpha, 0.0, 1.0);
    if t == 1.0 {
        return true;
    }
    let weight = t * t * (3.0 - 2.0 * t);
    for (i, &mapped) in snapshot.mapped.iter().enumerate() {
        if mapped {
            let bone = BoneId(i as u16);
            let from = snapshot.locals[i];
            let local = if t == 0.0 {
                from
            } else {
                from.lerp(pose.local(bone), weight)
            };
            pose.set_local(skeleton, bone, local);
        }
    }
    true
}

/// Seed the complete outgoing sample, optionally with parent-frame linear and
/// angular velocities in DFS order. Omitted velocities mean rest. Next call
/// [`InertializerState::trigger_transition`] with the get-up clip's initial
/// sample and velocities for a velocity-continuous spring transition.
/// Rejected samples leave the history unchanged.
pub fn handoff_ragdoll_to_inertializer(
    snapshot: &RagdollSnapshot,
    velocities: Option<&[JointVelocity]>,
    state: &mut InertializerState,
) -> Result<(), SeedPoseError> {
    state.try_seed_current_pose(&snapshot.locals, velocities)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ik::tests::{chain, near, rig};
    use crate::inertialize::TransitionMode;
    use glam::{Affine3A, Quat};

    #[cfg(feature = "serde")]
    #[test]
    fn snapshot_conversion_rejects_invalid_buffers_and_nonfinite_history() {
        let data = |local| RagdollData {
            locals: Box::new([local]),
            mapped: Box::new([false]),
        };
        for local in [
            Transform::from_rotation(Quat::from_array([0.; 4])),
            Transform::from_rotation(Quat::IDENTITY * 1.1),
            Transform::from_translation(Vec3::NAN),
            Transform::from_scale(Vec3::INFINITY),
        ] {
            assert!(RagdollSnapshot::try_from(data(local)).is_err());
        }
        let mut mismatch = data(Transform::IDENTITY);
        mismatch.mapped = Box::new([]);
        assert!(RagdollSnapshot::try_from(mismatch).is_err());
        for (offset, rate) in [(Vec3::NAN, Vec3::ZERO), (Vec3::ZERO, Vec3::NAN)] {
            let snapshot = HitReactionSnapshot {
                joints: Box::new([Recoil { offset, rate }]),
            };
            assert!(HitReactionState::try_from(snapshot).is_err());
        }
        for n in [u16::MAX as usize, u16::MAX as usize + 1] {
            let ragdoll = RagdollData {
                locals: vec![Transform::IDENTITY; n].into_boxed_slice(),
                mapped: vec![false; n].into_boxed_slice(),
            };
            let hits = HitReactionSnapshot {
                joints: vec![Recoil::default(); n].into_boxed_slice(),
            };
            assert_eq!(
                RagdollSnapshot::try_from(ragdoll).is_ok(),
                n == u16::MAX as usize
            );
            assert_eq!(
                HitReactionState::try_from(hits).is_ok(),
                n == u16::MAX as usize
            );
        }
    }

    #[test]
    fn zero_time_clamps_display_only() {
        let rig = chain(Vec3::X);
        let mut pose = Pose::from_rest(&rig);
        let mut state = HitReactionState::new(&rig);
        state.joints[0] = Recoil {
            offset: Vec3::Z * 0.4,
            rate: Vec3::new(-0., 1., 3.),
        };
        let bits = |r: &Recoil| [r.offset, r.rate].map(|v| v.to_array().map(f32::to_bits));
        let saved = state.clone();
        for limit in [0.0, 0.1, 0.4] {
            pose.reset_to_rest(&rig, Affine3A::IDENTITY).unwrap();
            let config = HitReactionConfig {
                max_angle: Radians(limit),
                ..Default::default()
            };
            assert!(step_hit_reaction(&rig, &mut pose, &config, &mut state, 0.0));
            assert!(
                state
                    .joints
                    .iter()
                    .map(bits)
                    .eq(saved.joints.iter().map(bits))
            );
            assert_eq!(
                pose.local(BoneId(0)).rotation,
                quat_normalize(quat_from_scaled_axis(Vec3::Z * limit))
            );
        }
    }

    #[test]
    fn invalid_world_root_leaves_previous_capture_and_pose_untouched() {
        let rig = chain(Vec3::Y);
        let mut pose = Pose::from_rest(&rig);
        let mut snapshot = RagdollSnapshot::new(&rig);
        let world = [Some(Transform::from_translation(Vec3::X))];
        assert!(capture_ragdoll_world_poses(
            &rig,
            &mut pose,
            &world,
            &mut snapshot
        ));
        let saved = snapshot.clone();
        for root in [
            Affine3A::from_translation(Vec3::NAN),
            Affine3A::from_scale(Vec3::NAN),
        ] {
            pose.reset_to_rest(&rig, root).unwrap();
            assert!(!capture_ragdoll_world_poses(
                &rig,
                &mut pose,
                &world,
                &mut snapshot
            ));
            assert_eq!(snapshot, saved);
            assert_eq!(
                pose.root().to_cols_array().map(f32::to_bits),
                root.to_cols_array().map(f32::to_bits)
            );
            assert_eq!(pose.locals(), rig.rest_locals());
            assert!(!pose.has_dirty_locals());
            assert!(pose.is_model_dirty(BoneId(0)));
        }
    }

    #[test]
    fn world_capture_skips_a_finite_local_that_overflows_fk() {
        let rig = chain(Vec3::Y);
        let mut pose = Pose::from_rest(&rig);
        let parent = Affine3A::from_scale_rotation_translation(
            Vec3::splat(2.),
            quat_from_axis_angle(Vec3::Z, PI / 8.),
            Vec3::ZERO,
        );
        pose.set_root(parent);
        let body = Transform::new(
            Vec3::new(3.2e38, 3.2e38, 0.),
            quat_from_axis_angle(Vec3::X, 1.),
            Vec3::ONE,
        );
        let local = mat3a_mul_vec3(try_invert_mat3a(parent.matrix3).unwrap(), body.translation);
        assert!(local.is_finite());
        assert!(!(parent * Transform::from_translation(local).to_affine3a()).is_finite());
        for i in [0, 1] {
            let mut snapshot = RagdollSnapshot::new(&rig);
            let mut world = [None; 2];
            world[i] = Some(body);
            assert!(capture_ragdoll_world_poses(
                &rig,
                &mut pose,
                &world,
                &mut snapshot
            ));
            assert_eq!(snapshot, RagdollSnapshot::new(&rig));
            assert_eq!(pose.locals(), rig.rest_locals());
            assert!(!pose.has_dirty_locals());
            assert!(pose.model_lazy(&rig, BoneId(i as u16)).is_finite());
        }
    }

    #[test]
    fn nested_mappings_keep_siblings_in_the_outer_interval() {
        let rig = rig(&[
            (None, Vec3::ZERO),
            (Some(0), Vec3::Y),
            (Some(0), Vec3::X),
            (None, Vec3::ZERO),
        ]);
        let mut pose = Pose::from_rest(&rig);
        let mut snapshot = RagdollSnapshot::new(&rig);
        let world = [Some(Transform::from_translation(Vec3::Z)); 4];
        assert!(capture_ragdoll_world_poses(
            &rig,
            &mut pose,
            &world,
            &mut snapshot
        ));
        assert_eq!(pose.local(BoneId(2)).translation, Vec3::X);
        assert_eq!(pose.local(BoneId(3)).translation, Vec3::Z);
        assert_eq!(
            Vec3::from(pose.model_lazy(&rig, BoneId(2)).translation),
            Vec3::X + Vec3::Z
        );
    }

    #[test]
    fn impulse_visits_only_ancestors_and_descendants_at_configured_depths() {
        let skeleton = rig(&[
            (None, Vec3::ZERO),
            (Some(0), Vec3::Y),
            (Some(1), Vec3::Y),
            (Some(2), Vec3::Y),
            (Some(3), Vec3::Y),
            (Some(1), Vec3::X),
            (Some(5), Vec3::X),
            (Some(0), Vec3::Z),
        ]);
        let mut pose = Pose::from_rest(&skeleton);
        let frame = quat_from_axis_angle(Vec3::Z, 0.7);
        pose.set_root(Affine3A::from_quat(frame));
        let mut state = HitReactionState::new(&skeleton);
        let config = HitReactionConfig {
            ancestor_weights: Box::new([0.6]),
            descendant_weights: Box::new([0.4, 0.2]),
            ..Default::default()
        };
        let impulse = HitImpulse {
            bone: BoneId(1),
            angular_velocity_ws: quat_mul_vec3(frame, Vec3::X),
        };
        assert!(apply_hit_impulse(
            &skeleton, &mut pose, &config, &mut state, impulse
        ));
        assert!(!pose.has_dirty_locals());
        for (joint, weight) in state
            .joints
            .iter()
            .zip([0.6, 1.0, 0.4, 0.2, 0.0, 0.4, 0.2, 0.0])
        {
            near(joint.rate, Vec3::X * weight);
        }
    }

    #[test]
    fn recoil_clamps_then_settles_to_exact_rest() {
        let rig = chain(Vec3::Y);
        let mut pose = Pose::from_rest(&rig);
        let config = HitReactionConfig::default();
        let mut state = HitReactionState::new(&rig);
        let impulse = HitImpulse {
            bone: BoneId(1),
            angular_velocity_ws: Vec3::Z * 500.0,
        };
        assert!(apply_hit_impulse(
            &rig, &mut pose, &config, &mut state, impulse
        ));
        let mut previous = PI;
        for i in 0..180 {
            pose.reset_to_rest(&rig, Affine3A::IDENTITY).unwrap();
            assert!(step_hit_reaction(
                &rig,
                &mut pose,
                &config,
                &mut state,
                1.0 / 60.0
            ));
            let angle = quat_angle_between(Quat::IDENTITY, pose.local(BoneId(1)).rotation);
            if i == 0 {
                assert!(abs(angle - config.max_angle.get()) < EPS);
            }
            assert!(angle <= previous);
            previous = angle;
        }
        assert!(!state.is_active());
        assert_eq!(state, HitReactionState::new(&rig));
        assert_eq!(pose.locals(), rig.rest_locals());
    }

    #[test]
    fn invalid_impulses_and_steps_leave_history_alone() {
        let rig = chain(Vec3::X);
        let mut pose = Pose::from_rest(&rig);
        let config = HitReactionConfig::default();
        let mut state = HitReactionState::new(&rig);
        let mut impulse = HitImpulse {
            bone: BoneId::NONE,
            angular_velocity_ws: Vec3::X,
        };
        assert!(!apply_hit_impulse(
            &rig, &mut pose, &config, &mut state, impulse
        ));
        impulse.bone = BoneId(1);
        assert!(apply_hit_impulse(
            &rig, &mut pose, &config, &mut state, impulse
        ));
        let saved = state.clone();
        for bad in [f32::NAN, f32::INFINITY] {
            impulse.angular_velocity_ws.y = bad;
            assert!(!apply_hit_impulse(
                &rig, &mut pose, &config, &mut state, impulse
            ));
            assert!(!step_hit_reaction(
                &rig, &mut pose, &config, &mut state, bad
            ));
            assert_eq!(state, saved);
            assert!(!pose.has_dirty_locals());
        }
    }

    #[test]
    fn world_capture_uses_updated_ancestors_across_unmapped_bones() {
        let rig = chain(Vec3::Y);
        let mut pose = Pose::from_rest(&rig);
        let frame =
            Affine3A::from_rotation_translation(quat_from_axis_angle(Vec3::X, 0.4), Vec3::Z);
        pose.set_root(frame);
        let root = Transform::new(Vec3::X, quat_from_axis_angle(Vec3::Z, 0.6), Vec3::ONE);
        let tip = Transform::from_rotation(quat_from_axis_angle(Vec3::Y, -0.9));
        let mut snapshot = RagdollSnapshot::new(&rig);
        assert!(capture_ragdoll_world_poses(
            &rig,
            &mut pose,
            &[Some(root), None, Some(tip)],
            &mut snapshot
        ));
        assert_eq!(pose.root(), frame);
        assert_eq!(pose.local(BoneId(1)), rig.rest_local(BoneId(1)));
        assert_eq!(pose.local(BoneId(2)).translation, Vec3::Y);
        let world = pose.model_lazy(&rig, BoneId(0));
        near(world.translation.into(), root.translation);
        assert!(
            quat_angle_between(extract_rotation_or_identity(world.matrix3), root.rotation) < EPS
        );
        let world = pose.model_lazy(&rig, BoneId(2));
        assert!(
            quat_angle_between(extract_rotation_or_identity(world.matrix3), tip.rotation) < EPS
        );
        assert_eq!(snapshot.locals(), pose.locals());
        let missing = Some(Transform::from_translation(Vec3::NAN));
        assert!(capture_ragdoll_world_poses(
            &rig,
            &mut pose,
            &[missing],
            &mut snapshot
        ));
        assert_eq!(&*snapshot.mapped, &[false; 3]);
    }

    #[test]
    fn world_capture_translates_mapped_pelvis_under_unmapped_root() {
        let rig = chain(Vec3::Y);
        let mut pose = Pose::from_rest(&rig);
        let mut snapshot = RagdollSnapshot::new(&rig);
        let fallen_pelvis = Transform::new(
            Vec3::new(2.5, 0.3, -1.2),
            quat_from_axis_angle(Vec3::X, 1.1),
            Vec3::ONE,
        );
        let chest = Transform::from_rotation(quat_from_axis_angle(Vec3::Y, -0.5));
        assert!(capture_ragdoll_world_poses(
            &rig,
            &mut pose,
            &[None, Some(fallen_pelvis), Some(chest)],
            &mut snapshot
        ));
        let pelvis_world = pose.model_lazy(&rig, BoneId(1));
        near(pelvis_world.translation.into(), fallen_pelvis.translation);
        assert!(
            quat_angle_between(
                extract_rotation_or_identity(pelvis_world.matrix3),
                fallen_pelvis.rotation
            ) < EPS
        );
        // Mapped child under mapped pelvis preserves its authored segment length.
        assert_eq!(pose.local(BoneId(2)).translation, Vec3::Y);
    }

    #[test]
    fn local_subset_blends_only_selected_bones_and_rejects_invalid_history() {
        let rig = chain(Vec3::Y);
        let mut pose = Pose::from_rest(&rig);
        let mut snapshot = RagdollSnapshot::new(&rig);
        let q = quat_from_axis_angle(Vec3::Y, 1.0);
        pose.set_local(
            &rig,
            BoneId(0),
            Transform::new(Vec3::X, q, Vec3::splat(2.0)),
        );
        pose.set_local_rotation(&rig, BoneId(1), q);
        assert!(capture_ragdoll_local_poses(
            &pose,
            Some(&[BoneId(0), BoneId::NONE]),
            &mut snapshot
        ));
        pose.reset_to_rest(&rig, Affine3A::IDENTITY).unwrap();
        assert!(blend_ragdoll_to_pose(&rig, &mut pose, &snapshot, 0.5));
        let mid = pose.local(BoneId(0));
        near(mid.translation, Vec3::X * 0.5);
        near(mid.scale, Vec3::splat(1.5));
        assert!(abs(quat_angle_between(mid.rotation, q) - 0.5) < EPS);
        assert_eq!(pose.local(BoneId(1)), rig.rest_local(BoneId(1)));
        assert!(blend_ragdoll_to_pose(&rig, &mut pose, &snapshot, 0.0));
        assert_eq!(pose.local(BoneId(0)), snapshot.locals()[0]);
        let saved = snapshot.clone();
        pose.set_local_translation(&rig, BoneId(0), Vec3::NAN);
        assert!(!capture_ragdoll_local_poses(&pose, None, &mut snapshot));
        assert_eq!(snapshot, saved);
        let mut state = InertializerState::new(&rig, TransitionMode::Spring);
        let before = state.clone();
        assert!(matches!(
            handoff_ragdoll_to_inertializer(&snapshot, Some(&[]), &mut state),
            Err(SeedPoseError::VelocityCountMismatch { .. })
        ));
        assert_eq!(state, before);
    }
}
