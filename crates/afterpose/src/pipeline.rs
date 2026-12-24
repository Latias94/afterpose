//! Allocation-free frame orchestration. Stages can own state or borrow it in
//! closures. Keep simulation state outside the frame for rollback.
//!
//! # One frame
//!
//! ```
//! use afterpose::{BoneId, CoordSystem, NoopDebugSink, Pose, RaycastFn, RaycastHit,
//!                 SkeletonBuilder, Transform};
//! use afterpose::angular_limit::*;
//! use afterpose::constraint::*;
//! use afterpose::foot_ik::*;
//! use afterpose::ik::*;
//! use afterpose::inertialize::*;
//! use afterpose::pipeline::PosePipeline;
//! use afterpose::spring_bone::*;
//! use glam::{Affine3A, Vec3};
//!
//! // Build the rig and allocate persistent state once.
//! let mut b = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
//! b.add_bone(None, Transform::IDENTITY);
//! b.add_bone(Some(0), Transform::from_translation(Vec3::Y));
//! for x in [-0.13, 0.13] {
//!     let hip = b.add_bone(Some(1), Transform::from_translation(Vec3::X * x));
//!     let knee = b.add_bone(Some(hip), Transform::from_translation(Vec3::new(0., -0.46, -0.15)));
//!     b.add_bone(Some(knee), Transform::from_translation(Vec3::new(0., -0.46, 0.15)));
//! }
//! b.add_bone(Some(1), Transform::from_translation(Vec3::Y * 0.7));
//! let (s, _) = b.build().unwrap();
//! let mut pose = Pose::from_rest(&s);
//! let smoothing = InertializerConfig::default();
//! let mut history = InertializerState::new(&s, smoothing.mode);
//! let feet = FootPlantingConfig {
//!     pelvis: BoneId(1),
//!     legs: [2, 5].map(|i| LegConfig { hip: BoneId(i), knee: BoneId(i+1),
//!         ankle: BoneId(i+2), ..Default::default() }),
//!     ..Default::default()
//! };
//! let mut locks = FootPlantingState::default();
//! let constraints = NodeConstraintPlan::build(&s, &[]).unwrap();
//! let springs = SpringRigBuilder::new(&s).build().unwrap();
//! let mut particles = SpringRigState::new(&springs);
//! let limits = AngularVelocityConfig {
//!     bones: springs.chains().iter().flat_map(|c| c.nodes.iter().filter_map(|n| n.bone)).collect(),
//!     exclude: true,
//!     ..Default::default()
//! };
//! let mut angular = AngularVelocityState::new(&s);
//! let floor = RaycastFn(|o: Vec3, dir: Vec3, max: f32| {
//!     let t = -o.y / dir.y;
//!     (0.0..=max).contains(&t).then_some(RaycastHit {
//!         distance: t, point: o + dir*t, normal: Vec3::Y, carrier_id: None,
//!     })
//! });
//!
//! // Gather new local samples. Stage 1 inertializes before the full FK pass.
//! let mut frame = PosePipeline::new(&s, &mut pose, 1.0/60.0);
//! frame.gather(Affine3A::IDENTITY, s.rest_locals()).unwrap();
//! frame.stage(|_, p, dt| history.update(&smoothing, p, None, dt));
//! frame.refresh_models();
//!
//! // Stage 2. Both feet share the same pre-IK sample.
//! let plan = frame.stage(|s, p, dt| probe_foot_planting(s, p, &feet, &mut locks,
//!     &floor, [Some(true); 2], dt, &mut NoopDebugSink));
//! // Stage 3. Adjust the pelvis before either leg changes the pose.
//! frame.stage(|s, p, _| {
//!     apply_foot_planting_pelvis(s, p, &feet, &plan);
//!     let limbs = [0, 1].map(|i| LimbEffector { root: feet.legs[i].hip,
//!         target: plan.legs[i].ankle_target_ws, weight: plan.legs[i].weight, soft_reach: 0.95 });
//!     apply_pelvis_pre_pull_and_slope_bend(s, p, &FullBodyPrePullParams {
//!         pelvis: feet.pelvis, effectors: &limbs, max_drop: 0.05,
//!         max_horizontal_shift: 0.02, spine_bend: None,
//!     });
//! });
//! // Stage 4. Solve legs and any upper limbs.
//! frame.stage(|s, p, _| solve_foot_planting_legs(s, p, &feet, &plan, &mut NoopDebugSink));
//! // Stage 5. Apply head aim and node constraints.
//! frame.stage(|s, p, _| apply_aim_ik_chain(s, p,
//!     &[AimChainJoint { bone: BoneId(8), weight: 1.0 }], &AimIkParams {
//!         forward: Vec3::NEG_Z, up: Vec3::Y, offset: Vec3::ZERO,
//!         target: Vec3::new(0.3, 1.6, -2.0), pole_vector: Vec3::Y,
//!         twist_angle: afterpose::Radians::ZERO, weight: 1.0, offset_fallback: OffsetFallback::Strict,
//!     }));
//! frame.stage(|s, p, _| apply_node_constraints(s, p, &constraints));
//! // Stage 6. Limit simulation bones on every tick, excluding spring bones.
//! frame.stage(|s, p, dt| step_angular_velocity_limit(s, p, &limits, &mut angular, dt));
//! // Stage 7. Skip springs on intermediate replay ticks.
//! let display_frame = true;
//! if display_frame {
//!     frame.stage(|s, p, dt| step_spring_bones(s, p, &springs, &mut particles,
//!         &ExternalForceInput::default(), dt, &mut NoopDebugSink));
//! }
//! let output = frame.finish();
//! assert!(plan.legs.iter().all(|leg| leg.locked));
//! assert!(output.dirty_locals_iter().all(|id| output.local(id).is_finite()));
//! ```

use crate::{
    BoneId, Pose, PoseError, Skeleton, Transform,
    math::{clamp, quat_slerp},
};
use glam::{Affine3A, Vec3};

/// Reusable pose modifier. Each stage owns its partial FK refresh policy.
pub trait PoseStage {
    /// Modify one pose in place for a step of `dt` seconds. Refresh any model transforms the stage
    /// needs to read.
    fn apply(&mut self, skeleton: &Skeleton, pose: &mut Pose, dt: f32);
}

impl<F: FnMut(&Skeleton, &mut Pose, f32)> PoseStage for F {
    fn apply(&mut self, skeleton: &Skeleton, pose: &mut Pose, dt: f32) {
        self(skeleton, pose, dt);
    }
}

/// A borrowed frame, with no stage storage or implicit FK between stages.
#[derive(Debug)]
pub struct PosePipeline<'a> {
    skeleton: &'a Skeleton,
    pose: &'a mut Pose,
    dt: f32,
}

impl<'a> PosePipeline<'a> {
    /// Borrow the frame buffers and forward `dt` in seconds unchanged to each stage.
    ///
    /// # Panics
    ///
    /// Panics if the pose and skeleton bone counts differ.
    pub fn new(skeleton: &'a Skeleton, pose: &'a mut Pose, dt: f32) -> Self {
        assert_eq!(skeleton.len(), pose.len());
        Self { skeleton, pose, dt }
    }

    /// Start a new sample, clearing local writeback flags. A local count mismatch
    /// returns [`PoseError::BoneCountMismatch`] and leaves the previous pose intact.
    pub fn gather(&mut self, root: Affine3A, locals: &[Transform]) -> Result<(), PoseError> {
        self.pose.reset_from_locals(root, locals)
    }

    /// Gather directly from host storage in DFS order without a staging slice.
    pub fn gather_with(&mut self, root: Affine3A, f: impl FnMut(BoneId) -> Transform) {
        self.pose.reset_from_fn(root, f);
    }

    /// Run a reusable modifier by reference.
    #[inline]
    pub fn apply(&mut self, stage: &mut (impl PoseStage + ?Sized)) {
        stage.apply(self.skeleton, self.pose, self.dt);
    }

    /// Run an inline stage and return its output, e.g. a foot planting plan.
    #[inline]
    pub fn stage<T>(&mut self, f: impl FnOnce(&Skeleton, &mut Pose, f32) -> T) -> T {
        f(self.skeleton, self.pose, self.dt)
    }

    /// Synchronize FK after all local-only modifiers.
    pub fn refresh_models(&mut self) {
        self.pose.refresh_all(self.skeleton);
    }

    /// Normalize dirty rotations for local scatter. Skinning via
    /// [`Pose::write_skin_matrices`] will refresh any remaining dirty models.
    pub fn finish(self) -> &'a mut Pose {
        self.pose.finalize_rotations(self.skeleton);
        self.pose
    }
}

// Widen before subtracting. Opposite finite endpoints can span twice f32::MAX.
fn blend_vec3(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    Vec3::from_array(core::array::from_fn(|i| {
        let a = f64::from(a[i]);
        let b = f64::from(b[i]);
        let v = a + (b - a) * f64::from(t);
        v.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32
    }))
}

/// Blend local translation and scale linearly and rotation along the shortest
/// arc. `base_locals` is the caller's snapshot from before the modifier.
/// Only changed bones are written. The character root remains untouched.
/// `influence` is clamped to `[0, 1]`. Non-finite values restore the base locals.
///
/// # Panics
/// Both inputs must match the skeleton's bone count.
pub fn blend_pose_influence(
    skeleton: &Skeleton,
    base_locals: &[Transform],
    modified_pose: &mut Pose,
    influence: f32,
) {
    assert_eq!(base_locals.len(), skeleton.len());
    assert_eq!(modified_pose.len(), skeleton.len());
    let t = clamp(influence, 0.0, 1.0);
    if t == 1.0 {
        return;
    }
    for (i, &base) in base_locals.iter().enumerate() {
        let bone = BoneId(i as u16);
        let modified = modified_pose.local(bone);
        if base != modified {
            let blended = if t == 0.0 {
                base
            } else {
                Transform::new(
                    blend_vec3(base.translation, modified.translation, t),
                    quat_slerp(base.rotation, modified.rotation, t),
                    blend_vec3(base.scale, modified.scale, t),
                )
            };
            modified_pose.set_local(skeleton, bone, blended);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ik::tests::chain, math::quat_from_axis_angle};
    #[test]
    fn extreme_opposite_translations_and_scales_have_finite_midpoints() {
        let s = chain(Vec3::Y);
        let mut base = s.rest_locals().to_vec();
        let mut pose = Pose::from_rest(&s);
        let v = Vec3::new(f32::MAX, f32::MIN, f32::MAX);
        base[0].translation = v;
        base[0].scale = -v;
        pose.set_local(&s, BoneId(0), Transform::new(-v, glam::Quat::IDENTITY, v));
        blend_pose_influence(&s, &base, &mut pose, 0.5);
        assert_eq!(pose.local(BoneId(0)).translation, Vec3::ZERO);
        assert_eq!(pose.local(BoneId(0)).scale, Vec3::ZERO);
    }

    #[test]
    fn stages_blend_native_trs_preserving_root_and_sparse_writes() {
        let s = chain(Vec3::Y);
        let root = Affine3A::from_translation(Vec3::Z);
        let mut pose = Pose::from_rest(&s);
        let joint = BoneId(1);
        let edited = Transform::new(
            Vec3::X,
            quat_from_axis_angle(Vec3::Z, 1.4),
            Vec3::new(-3., 2., 1.),
        );
        let mut modifier = |s: &Skeleton, p: &mut Pose, dt: f32| {
            assert_eq!(dt, 0.1);
            p.set_local(s, joint, edited);
        };
        let mut frame = PosePipeline::new(&s, &mut pose, 0.1);
        frame.gather(root, s.rest_locals()).unwrap();
        frame.refresh_models();
        frame.apply(&mut modifier);
        frame.stage(|s, p, _| {
            blend_pose_influence(s, s.rest_locals(), p, 1.0);
            assert_eq!(p.local(joint), edited);
            blend_pose_influence(s, s.rest_locals(), p, 0.5);
            assert_eq!(p.local(joint), s.rest_local(joint).lerp(edited, 0.5));
            assert!(p.is_model_dirty(BoneId(2)));
            blend_pose_influence(s, s.rest_locals(), p, 0.0);
        });
        let output = frame.finish();
        assert_eq!(output.locals(), s.rest_locals());
        assert_eq!(output.root(), root);
        assert!(output.dirty_locals_iter().eq([joint]));
    }
}
