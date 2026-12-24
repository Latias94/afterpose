use alloc::vec::Vec;
use glam::Affine3A;

use super::{
    HumanoidBone, HumanoidProfile, RetargetError, RetargetMap, check_bone, position, positive,
};
use crate::ik::{SoftenCurve, TwoBoneIkParams, apply_two_bone_ik};
use crate::math::{
    EPS, mat3a_mul_vec3, quat_abs, quat_from_rotation_arc, quat_mul, quat_mul_vec3, quat_normalize,
    try_invert_mat3a, vec3_cross, vec3_dot, vec3_length, vec3_lerp, vec3_normalize_checked,
    vec3_normalize_or,
};
use crate::{BoneId, Pose, Radians, Skeleton, Transform};

/// Anatomical side of a humanoid limb.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum HumanoidSide {
    /// Character's left.
    Left,
    /// Character's right.
    Right,
}

impl HumanoidSide {
    fn arm(self) -> [HumanoidBone; 3] {
        use HumanoidBone::*;
        match self {
            Self::Left => [LeftUpperArm, LeftLowerArm, LeftHand],
            Self::Right => [RightUpperArm, RightLowerArm, RightHand],
        }
    }

    fn leg(self) -> [HumanoidBone; 3] {
        use HumanoidBone::*;
        match self {
            Self::Left => [LeftUpperLeg, LeftLowerLeg, LeftFoot],
            Self::Right => [RightUpperLeg, RightLowerLeg, RightFoot],
        }
    }
}

fn chain(
    profile: &HumanoidProfile,
    slots: [HumanoidBone; 3],
) -> Result<[BoneId; 3], RetargetError> {
    let [a, b, c] = slots.map(|slot| profile.get(slot).ok_or(RetargetError::MissingSlot(slot)));
    Ok([a?, b?, c?])
}

/// Build canonical reference locals by swinging each mapped arm out along its side axis.
/// Map upper arm, lower arm and hand for each participating side. Leave the upper arm
/// slot empty to skip that side. Preserves rest offsets, scales and wrist locals.
pub fn align_arm_rest_pose_to_tpose(
    rig: &Skeleton,
    profile: &HumanoidProfile,
) -> Result<Vec<Transform>, RetargetError> {
    profile.validate(rig)?;
    let mut pose = Pose::from_rest(rig);
    let right = rig.coord_system().right();
    for (side, direction) in [(HumanoidSide::Left, -right), (HumanoidSide::Right, right)] {
        if profile.get(side.arm()[0]).is_none() {
            continue;
        }
        let ids = chain(profile, side.arm())?;
        length(rig, rig.rest_models(), ids)?;
        for [joint, child] in [[ids[0], ids[1]], [ids[1], ids[2]]] {
            let parent = rig
                .parent(joint)
                .map_or(Affine3A::IDENTITY, |p| pose.model_lazy(rig, p));
            let inv =
                try_invert_mat3a(parent.matrix3).ok_or(RetargetError::InvalidTransform(joint))?;
            let segment =
                position(pose.model_lazy(rig, child)) - position(pose.model_lazy(rig, joint));
            let swing = quat_from_rotation_arc(
                mat3a_mul_vec3(inv, segment),
                mat3a_mul_vec3(inv, direction),
            );
            let rotation = quat_abs(quat_normalize(quat_mul(swing, pose.local(joint).rotation)));
            pose.set_local_rotation(rig, joint, rotation);
        }
    }
    Ok(pose.locals().to_vec())
}

/// How to place the target tip before applying reach and softening constraints.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LimbGoalMode {
    /// Add the source hips-to-tip vector, scaled by the reference limb length ratio,
    /// to the current target hips. Requires both hips slots.
    HipsRelativeScaled,
    /// Scale planar model position by the hips ratio. Transfer vertical displacement
    /// from reference tip height in meters along the target up axis.
    GroundContactScaled,
}

/// A pair of two-segment paths. Twist bones may intervene between the three pivots.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RetargetLimbIk {
    /// Source upper arm or thigh.
    pub src_root: BoneId,
    /// Source elbow or knee.
    pub src_mid: BoneId,
    /// Source wrist or ankle.
    pub src_tip: BoneId,
    /// Target upper arm or thigh.
    pub tgt_root: BoneId,
    /// Target elbow or knee.
    pub tgt_mid: BoneId,
    /// Target wrist or ankle.
    pub tgt_tip: BoneId,
    /// IK correction weight in `[0, 1]`. Zero omits this solve.
    pub blend: f32,
    /// Tip placement policy.
    pub goal_mode: LimbGoalMode,
    /// Reach fraction in `[0, 1]` at which softening starts. One disables softening.
    pub soften: f32,
    /// Distance falloff past the softening threshold.
    pub soften_curve: SoftenCurve,
    /// Blend from carrying the bend plane with the aim to favoring the FK mid-joint.
    pub pole_weight: f32,
}

impl RetargetLimbIk {
    /// Full-weight leg with a ground-relative goal and no softening.
    pub fn from_humanoid_leg(
        src: &HumanoidProfile,
        tgt: &HumanoidProfile,
        side: HumanoidSide,
    ) -> Result<Self, RetargetError> {
        Self::from_slots(src, tgt, side.leg(), LimbGoalMode::GroundContactScaled)
    }

    /// Full-weight arm with a hips-relative goal and no softening.
    pub fn from_humanoid_arm(
        src: &HumanoidProfile,
        tgt: &HumanoidProfile,
        side: HumanoidSide,
    ) -> Result<Self, RetargetError> {
        Self::from_slots(src, tgt, side.arm(), LimbGoalMode::HipsRelativeScaled)
    }

    fn from_slots(
        src: &HumanoidProfile,
        tgt: &HumanoidProfile,
        slots: [HumanoidBone; 3],
        goal_mode: LimbGoalMode,
    ) -> Result<Self, RetargetError> {
        let [src_root, src_mid, src_tip] = chain(src, slots)?;
        let [tgt_root, tgt_mid, tgt_tip] = chain(tgt, slots)?;
        Ok(Self {
            src_root,
            src_mid,
            src_tip,
            tgt_root,
            tgt_mid,
            tgt_tip,
            blend: 1.0,
            goal_mode,
            soften: 1.0,
            soften_curve: SoftenCurve::default(),
            pole_weight: 1.0,
        })
    }
}

fn length(rig: &Skeleton, models: &[Affine3A], ids: [BoneId; 3]) -> Result<f32, RetargetError> {
    for id in ids {
        check_bone(rig, id)?;
    }
    let mut total = 0.0;
    for [a, b] in [[ids[0], ids[1]], [ids[1], ids[2]]] {
        let distance = vec3_length(position(models[b.index()]) - position(models[a.index()]));
        if a >= b || !rig.is_in_subtree(a, b) || distance <= EPS || !distance.is_finite() {
            return Err(RetargetError::InvalidChain(ids[0]));
        }
        total += distance;
    }
    positive(total)
}

#[derive(Clone, Debug)]
enum Goal {
    Hips {
        src: BoneId,
        tgt: BoneId,
        scale: f32,
    },
    Ground {
        offset: f32,
        scale: f32,
    },
}

#[derive(Clone, Debug)]
pub(super) struct Limb {
    ik: RetargetLimbIk,
    goal: Goal,
}

impl Limb {
    pub(super) fn build(
        ik: RetargetLimbIk,
        src: &Skeleton,
        tgt: &Skeleton,
        source: &[Affine3A],
        target: &[Affine3A],
        hips: Option<(BoneId, BoneId)>,
        ratio: f32,
    ) -> Result<Self, RetargetError> {
        for value in [ik.blend, ik.soften, ik.pole_weight] {
            if !(0.0..=1.0).contains(&value) {
                return Err(RetargetError::InvalidWeight);
            }
        }
        let a = length(src, source, [ik.src_root, ik.src_mid, ik.src_tip])?;
        let b = length(tgt, target, [ik.tgt_root, ik.tgt_mid, ik.tgt_tip])?;
        let goal = match ik.goal_mode {
            LimbGoalMode::HipsRelativeScaled => {
                let (src, tgt) = hips.ok_or(RetargetError::MissingSlot(HumanoidBone::Hips))?;
                Goal::Hips {
                    src,
                    tgt,
                    scale: positive(b / a)?,
                }
            }
            LimbGoalMode::GroundContactScaled => {
                let offset = vec3_dot(position(target[ik.tgt_tip.index()]), tgt.coord_system().up)
                    - vec3_dot(position(source[ik.src_tip.index()]), src.coord_system().up);
                Goal::Ground {
                    offset,
                    scale: ratio,
                }
            }
        };
        Ok(Self { ik, goal })
    }

    pub(super) fn solve(
        &self,
        map: &RetargetMap<'_>,
        source: &[Affine3A],
        pose: &mut Pose,
    ) -> Result<(), RetargetError> {
        let ik = self.ik;
        let coord = map.tgt.coord_system();
        let src_tip = position(source[ik.src_tip.index()]);
        let target = match self.goal {
            Goal::Hips { src, tgt, scale } => {
                let offset = src_tip - position(source[src.index()]);
                position(pose.model_lazy(map.tgt, tgt)) + map.basis.vector(offset) * scale
            }
            Goal::Ground { offset, scale } => {
                let p = map.basis.vector(src_tip);
                let height = vec3_dot(p, coord.up);
                (p - coord.up * height) * scale + coord.up * (height + offset)
            }
        };
        if !target.is_finite() {
            return Err(RetargetError::InvalidTransform(ik.src_tip));
        }
        let start = position(pose.model_lazy(map.tgt, ik.tgt_root));
        let mid = pose.model_lazy(map.tgt, ik.tgt_mid);
        let end = position(pose.model_lazy(map.tgt, ik.tgt_tip));
        let upper = position(mid) - start;
        let axis = vec3_normalize_or(end - start, vec3_normalize_or(upper, coord.up));
        let project = |v| v - axis * vec3_dot(axis, v);
        // A straight limb has no intrinsic bend plane. Prefer knees forward and
        // elbows back, with an up-axis fallback when pointing along forward.
        let fallback = match self.goal {
            Goal::Ground { .. } => coord.forward,
            Goal::Hips { .. } => -coord.forward,
        };
        let pole = vec3_normalize_checked(project(upper))
            .or_else(|| vec3_normalize_checked(project(fallback)))
            .unwrap_or_else(|| vec3_normalize_or(project(coord.up), coord.right()));
        let normal = vec3_cross(pole, axis);
        let inverse =
            try_invert_mat3a(mid.matrix3).ok_or(RetargetError::InvalidTransform(ik.tgt_mid))?;
        let mid_axis = mat3a_mul_vec3(inverse, normal) * pose.local(ik.tgt_mid).scale;
        let aim = quat_from_rotation_arc(axis, target - start);
        let pole_vector = vec3_lerp(quat_mul_vec3(aim, pole), pole, ik.pole_weight);
        apply_two_bone_ik(
            map.tgt,
            pose,
            &TwoBoneIkParams {
                start: ik.tgt_root,
                mid: ik.tgt_mid,
                end: ik.tgt_tip,
                target,
                mid_axis,
                pole_vector,
                soften: ik.soften,
                soften_curve: ik.soften_curve,
                weight: ik.blend,
                twist_angle: Radians::ZERO,
            },
        );
        Ok(())
    }
}
