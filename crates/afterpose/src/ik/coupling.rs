//! Low-cost torso adjustments before solving individual limbs. All distances,
//! targets and normals use the same model space as the pose's FK matrices.

use super::{arc, norm, parent_model, position, wide_cross, wide_dot};
use crate::math::*;
use crate::{BoneId, JointLimit, Pose, Radians, Skeleton};
use glam::{Quat, Vec3};

/// Reach demand used to move the torso before solving the limb itself.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LimbEffector {
    /// Shoulder or hip from which the limb reaches.
    pub root: BoneId,
    /// Desired hand or foot position in model space.
    pub target: Vec3,
    /// Distance at which to start pulling the body toward the effector.
    pub soft_reach: f32,
    /// Influence clamped to `[0, 1]`. Zero disables this effector.
    pub weight: f32,
}

/// Distribute a slope correction along the spine after moving the pelvis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpineBend<'a> {
    /// Pelvis to neck order. The requested bend is split evenly.
    pub joints: &'a [BoneId],
    /// Unit support normal in model space, typically from the foot probes.
    pub ground_normal: Vec3,
    /// Maximum total bend in radians before weighting.
    pub max_angle: Radians,
    /// Fraction of the capped bend to apply, clamped to `[0, 1]`.
    pub weight: f32,
}

/// Translation budgets and optional slope response shared by all active limbs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FullBodyPrePullParams<'a> {
    /// Common ancestor whose local translation absorbs the combined reach demand.
    pub pelvis: BoneId,
    /// Simultaneous limb goals. Only roots in the pelvis subtree contribute.
    pub effectors: &'a [LimbEffector],
    /// Maximum vertical displacement in either direction.
    pub max_drop: f32,
    /// Maximum translation perpendicular to character up, in model units.
    pub max_horizontal_shift: f32,
    /// Optional follow-up pitch adjustment along the spine.
    pub spine_bend: Option<SpineBend<'a>>,
}

/// Recruit a collarbone as a hand approaches its soft reach distance.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ClavicleReach {
    /// Joint above the upper arm to rotate within its rest cone.
    pub clavicle: BoneId,
    /// The effector root is the upper arm, below the clavicle.
    pub hand: LimbEffector,
    /// Fraction of soft reach where the clavicle starts contributing.
    pub start_fraction: f32,
    /// Cone around the clavicle's rest direction.
    pub max_angle: Radians,
}

/// Chest rotation and per-arm reach adjustments to apply before arm IK.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UpperBodyCouplingParams<'a> {
    /// Torso joint to yaw about character up.
    pub upper_chest: BoneId,
    /// Hand goals and collarbone limits contributing to chest torque.
    pub arms: &'a [ClavicleReach],
    /// Fraction of the requested yaw, clamped to `[0, 1]` before limiting.
    pub yaw_weight: f32,
    /// Maximum absolute chest yaw in radians.
    pub max_yaw: Radians,
}

fn character_axes(skeleton: &Skeleton, pose: &Pose) -> (Vec3, Vec3) {
    let coord = skeleton.coord_system();
    let root = pose.root().matrix3;
    let up = vec3_normalize_or(mat3a_mul_vec3(root, coord.up), coord.up);
    let forward = mat3a_mul_vec3(root, coord.forward);
    let forward = vec3_normalize_or_zero(forward - up * vec3_dot(up, forward));
    (up, forward)
}

fn difference(a: Vec3, b: Vec3) -> [f64; 3] {
    core::array::from_fn(|i| f64::from(a[i]) - f64::from(b[i]))
}

fn residual(origin: Vec3, limb: &LimbEffector) -> [f64; 3] {
    let delta = difference(limb.target, origin);
    let distance = sqrt_f64(wide_dot(delta, delta));
    let reach = f64::from(limb.soft_reach.max(0.0));
    if distance <= reach.max(f64::from(EPS)) {
        return [0.; 3];
    }
    delta.map(|v| v * (1.0 - reach / distance))
}

fn rotate_about(skeleton: &Skeleton, pose: &mut Pose, bone: BoneId, axis: Vec3, angle: f32) {
    if angle == 0.0 {
        return;
    }
    // An angular axis is an axial vector. Pull it back with the transpose
    // and reverse orientation for a reflected parent (inverse cofactor).
    let m = parent_model(skeleton, pose, bone).matrix3;
    let det = vec3_dot(
        m.x_axis.into(),
        vec3_cross(m.y_axis.into(), m.z_axis.into()),
    );
    if !det.is_finite() || abs(det) <= EPS_SQ {
        return;
    }
    let local_axis = mat3a_mul_vec3(m.transpose(), axis) * det.signum();
    let q = quat_mul(
        quat_from_axis_angle(local_axis, angle),
        pose.local(bone).rotation,
    );
    pose.set_local_rotation(skeleton, bone, quat_normalize(q));
}

/// Applies the average excess reach, with independent vertical and horizontal
/// budgets. A total weight below one fades the pull toward zero.
pub fn apply_pelvis_pre_pull_and_slope_bend(
    skeleton: &Skeleton,
    pose: &mut Pose,
    params: &FullBodyPrePullParams<'_>,
) {
    let pelvis = params.pelvis;
    if pelvis.index() >= skeleton.len() {
        return;
    }
    let (up, forward) = character_axes(skeleton, pose);
    let mut sum = [0.0; 3];
    let mut total = 0.0_f64;
    for limb in params.effectors {
        let weight = f64::from(clamp(limb.weight, 0.0, 1.0));
        if weight > 0.0 && skeleton.is_in_subtree(pelvis, limb.root) {
            let excess = residual(position(pose.model_lazy(skeleton, limb.root)), limb);
            for (sum, value) in sum.iter_mut().zip(excess) {
                *sum += value * weight;
            }
            total += weight;
        }
    }
    let pull = sum.map(|v| v / total.max(1.0));
    let vertical = up.to_array().map(f64::from);
    let height = wide_dot(pull, vertical) / wide_dot(vertical, vertical);
    let flat = core::array::from_fn(|i| pull[i] - vertical[i] * height);
    let length = sqrt_f64(wide_dot(flat, flat));
    let scale = if length > f64::from(EPS) {
        (f64::from(params.max_horizontal_shift.max(0.0)) / length).min(1.)
    } else {
        0.
    };
    let budget = f64::from(params.max_drop.max(0.0));
    let shift = Vec3::from_array(core::array::from_fn(|i| {
        (vertical[i] * height.clamp(-budget, budget) + flat[i] * scale) as f32
    }));
    if vec3_length_sq(shift) > EPS_SQ {
        if let Some(inv) = try_invert_affine(parent_model(skeleton, pose, pelvis)) {
            let translation = pose.local(pelvis).translation + mat3a_mul_vec3(inv.matrix3, shift);
            if translation.is_finite() {
                pose.set_local_translation(skeleton, pelvis, translation);
            }
        }
    }
    if let Some(bend) = params.spine_bend {
        let normal = vec3_normalize_or(bend.ground_normal, up);
        let slope = atan2(vec3_dot(normal, forward), vec3_dot(normal, up));
        let limit = bend.max_angle.get().max(0.0);
        let angle = clamp(slope, -limit, limit) * clamp(bend.weight, 0.0, 1.0)
            / bend.joints.len().max(1) as f32;
        for &bone in bend.joints {
            if skeleton.is_in_subtree(pelvis, bone) {
                rotate_about(skeleton, pose, bone, vec3_cross(up, forward), angle);
            }
        }
    }
    pose.refresh_subtree(skeleton, pelvis);
}

/// Uses the yaw component of the summed shoulder torques. Dividing by the
/// squared lever arms keeps the angular response independent of avatar size.
pub fn apply_clavicle_reach_and_chest_yaw(
    skeleton: &Skeleton,
    pose: &mut Pose,
    params: &UpperBodyCouplingParams<'_>,
) {
    let chest = params.upper_chest;
    if chest.index() >= skeleton.len() {
        return;
    }
    let coord = skeleton.coord_system();
    let (up, _) = character_axes(skeleton, pose);
    let origin = position(pose.model_lazy(skeleton, chest));
    let active = || {
        params.arms.iter().filter(|arm| {
            arm.hand.weight > 0.0
                && arm.clavicle != chest
                && skeleton.is_in_subtree(chest, arm.clavicle)
                && skeleton.is_in_subtree(arm.clavicle, arm.hand.root)
        })
    };
    let mut torque = 0.0;
    let mut inertia = 0.0;
    for arm in active() {
        let shoulder = position(pose.model_lazy(skeleton, arm.hand.root));
        let moment = wide_cross(up.to_array().map(f64::from), difference(shoulder, origin));
        torque += wide_dot(moment, residual(shoulder, &arm.hand))
            * f64::from(clamp(arm.hand.weight, 0., 1.));
        inertia += wide_dot(moment, moment);
    }
    let limit = f64::from(params.max_yaw.get().max(0.0));
    if inertia > f64::from(EPS_SQ) {
        let yaw = torque / inertia * f64::from(clamp(params.yaw_weight, 0., 1.));
        rotate_about(skeleton, pose, chest, up, yaw.clamp(-limit, limit) as f32);
    }
    for arm in active() {
        let bone = arm.clavicle;
        let shoulder = position(pose.model_lazy(skeleton, arm.hand.root));
        let distance = norm(arm.hand.target - shoulder);
        let reach = arm.hand.soft_reach.max(0.0);
        let start = reach * clamp(arm.start_fraction, 0.0, 1.0);
        let amount = if distance >= reach {
            1.0
        } else {
            clamp((distance - start) / (reach - start), 0.0, 1.0)
        };
        if amount == 0.0 {
            continue;
        }
        let pivot = position(pose.model_lazy(skeleton, bone));
        let Some(inv) = try_invert_affine(parent_model(skeleton, pose, bone)) else {
            continue;
        };
        let lever = mat3a_mul_vec3(inv.matrix3, shoulder - pivot);
        let goal = mat3a_mul_vec3(inv.matrix3, arm.hand.target - pivot);
        let current = pose.local(bone).rotation;
        let Some(axis) = vec3_normalize_checked(quat_mul_vec3(current.conjugate(), lever)) else {
            continue;
        };
        let step = quat_slerp(
            Quat::IDENTITY,
            arc(lever, goal, Vec3::Y),
            amount * clamp(arm.hand.weight, 0.0, 1.0),
        );
        let rest = skeleton.rest_local(bone).rotation;
        let delta = quat_mul(rest.conjugate(), quat_mul(step, current));
        let cone = JointLimit::Cone {
            max_angle: arm.max_angle,
            local_frame: Quat::IDENTITY,
        };
        let clamped = cone.clamp_rotation(delta, axis, coord.handedness);
        pose.set_local_rotation(skeleton, bone, quat_normalize(quat_mul(rest, clamped)));
    }
    pose.refresh_subtree(skeleton, chest);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ik::{TwoBoneIkParams, apply_two_bone_ik, tests::*};
    #[test]
    fn pull_and_clavicles_put_both_rifle_grips_in_range() {
        let s = rig(&[
            (None, Vec3::ZERO),
            (Some(0), Vec3::Y),
            (Some(1), Vec3::ZERO),
            (Some(2), Vec3::NEG_X * 0.2),
            (Some(3), Vec3::NEG_Z * 0.35),
            (Some(4), Vec3::NEG_Z * 0.35),
            (Some(1), Vec3::ZERO),
            (Some(6), Vec3::X * 0.2),
            (Some(7), Vec3::NEG_Z * 0.35),
            (Some(8), Vec3::NEG_Z * 0.35),
        ]);
        let mut pose = Pose::from_rest(&s);
        let hands = [
            LimbEffector {
                root: BoneId(3),
                target: Vec3::new(0.03, 1.0, -0.84),
                soft_reach: 0.68,
                weight: 1.0,
            },
            LimbEffector {
                root: BoneId(7),
                target: Vec3::new(0.03, 1.0, -0.79),
                soft_reach: 0.68,
                weight: 1.0,
            },
        ];
        let distance = |p: &mut Pose, h: LimbEffector| {
            vec3_length(position(p.model_lazy(&s, h.root)) - h.target)
        };
        assert!(hands.iter().all(|&h| distance(&mut pose, h) > 0.7));
        apply_pelvis_pre_pull_and_slope_bend(
            &s,
            &mut pose,
            &FullBodyPrePullParams {
                pelvis: BoneId(0),
                effectors: &hands,
                max_drop: 0.1,
                max_horizontal_shift: 0.09,
                spine_bend: None,
            },
        );
        assert!(abs(vec3_length(pose.local(BoneId(0)).translation) - 0.09) < 1e-5);
        assert!(distance(&mut pose, hands[0]) > 0.7);
        let arms = hands.map(|hand| ClavicleReach {
            clavicle: BoneId(hand.root.0 - 1),
            hand,
            start_fraction: 0.8,
            max_angle: Radians(0.65),
        });
        apply_clavicle_reach_and_chest_yaw(
            &s,
            &mut pose,
            &UpperBodyCouplingParams {
                upper_chest: BoneId(1),
                arms: &arms,
                yaw_weight: 0.25,
                max_yaw: Radians(0.08),
            },
        );
        assert!(pose.local(BoneId(1)).rotation.y < 0.0);
        for hand in hands {
            assert!(distance(&mut pose, hand) < 0.7);
            let cfg = TwoBoneIkParams {
                start: hand.root,
                mid: BoneId(hand.root.0 + 1),
                end: BoneId(hand.root.0 + 2),
                target: hand.target,
                pole_vector: Vec3::NEG_Y,
                mid_axis: Vec3::X,
                soften: 1.0,
                twist_angle: Radians::ZERO,
                weight: 1.0,
                soften_curve: crate::ik::SoftenCurve::Rational,
            };
            assert!(apply_two_bone_ik(&s, &mut pose, &cfg));
            near(
                position(pose.model_if_synced(cfg.end).unwrap()),
                hand.target,
            );
        }
    }
    #[test]
    fn slope_and_drop_are_bounded() {
        let s = chain(Vec3::Y);
        let mut pose = Pose::from_rest(&s);
        let bend = SpineBend {
            joints: &[BoneId(1), BoneId(2)],
            ground_normal: Vec3::Y - Vec3::Z,
            max_angle: Radians(0.4),
            weight: 1.0,
        };
        let foot = LimbEffector {
            root: BoneId(0),
            target: Vec3::NEG_Y * 2.0,
            soft_reach: 1.0,
            weight: 1.0,
        };
        apply_pelvis_pre_pull_and_slope_bend(
            &s,
            &mut pose,
            &FullBodyPrePullParams {
                pelvis: BoneId(0),
                effectors: &[foot],
                max_drop: 0.1,
                max_horizontal_shift: 0.0,
                spine_bend: Some(bend),
            },
        );
        near(pose.local(BoneId(0)).translation, Vec3::NEG_Y * 0.1);
        for &bone in bend.joints {
            near(
                quat_to_scaled_axis(pose.local(bone).rotation),
                Vec3::NEG_X * 0.2,
            );
        }
    }

    #[test]
    fn mirrored_torque_and_bend_reduce_model_space_error() {
        for reflection in [Vec3::new(-1.0, 1.0, 1.0), Vec3::new(1.0, 1.0, -1.0)] {
            let s = rig(&[
                (None, Vec3::ZERO),
                (Some(0), Vec3::ZERO),
                (Some(1), Vec3::X),
            ]);
            let mut p = Pose::from_rest(&s);
            p.set_root(glam::Affine3A::from_scale(reflection));
            let shoulder = position(p.model_lazy(&s, BoneId(2)));
            let hand = LimbEffector {
                root: BoneId(2),
                target: shoulder + Vec3::Z,
                soft_reach: 0.5,
                weight: 1.0,
            };
            let arm = ClavicleReach {
                clavicle: BoneId(1),
                hand,
                start_fraction: 0.5,
                max_angle: Radians::ZERO,
            };
            let params = UpperBodyCouplingParams {
                upper_chest: BoneId(0),
                arms: &[arm],
                yaw_weight: 1.0,
                max_yaw: Radians(0.25),
            };
            apply_clavicle_reach_and_chest_yaw(&s, &mut p, &params);
            assert!(vec3_length(position(p.model_lazy(&s, BoneId(2))) - hand.target) < 1.0);
            let mut p = Pose::from_rest(&s);
            p.set_root(glam::Affine3A::from_scale(reflection));
            let bend = SpineBend {
                joints: &[BoneId(1)],
                ground_normal: Vec3::Y - Vec3::Z,
                max_angle: Radians(0.3),
                weight: 1.0,
            };
            apply_pelvis_pre_pull_and_slope_bend(
                &s,
                &mut p,
                &FullBodyPrePullParams {
                    pelvis: BoneId(0),
                    effectors: &[],
                    max_drop: 0.0,
                    max_horizontal_shift: 0.0,
                    spine_bend: Some(bend),
                },
            );
            assert!(mat3a_mul_vec3(p.model_lazy(&s, BoneId(1)).matrix3, Vec3::Y).z < 0.0);
        }
    }

    #[test]
    fn tilted_character_uses_its_own_vertical_for_pull_slope_and_yaw() {
        let s = rig(&[
            (None, Vec3::ZERO),
            (Some(0), Vec3::ZERO),
            (Some(1), Vec3::X),
        ]);
        let mut p = Pose::from_rest(&s);
        p.set_root(glam::Affine3A::from_cols(
            Vec3::X.into(),
            Vec3::Z.into(),
            Vec3::NEG_Y.into(),
            Vec3::ZERO.into(),
        ));
        let hand = LimbEffector {
            root: BoneId(2),
            target: Vec3::X - Vec3::Z,
            soft_reach: 0.,
            weight: 1.,
        };
        apply_pelvis_pre_pull_and_slope_bend(
            &s,
            &mut p,
            &FullBodyPrePullParams {
                pelvis: BoneId(0),
                effectors: &[hand],
                max_drop: 0.2,
                max_horizontal_shift: 0.,
                spine_bend: Some(SpineBend {
                    joints: &[BoneId(1)],
                    ground_normal: Vec3::Z + Vec3::Y,
                    max_angle: Radians(0.3),
                    weight: 1.,
                }),
            },
        );
        near(p.local(BoneId(0)).translation, Vec3::NEG_Y * 0.2);
        near(
            quat_to_scaled_axis(p.local(BoneId(1)).rotation),
            Vec3::NEG_X * 0.3,
        );
        let arm = ClavicleReach {
            clavicle: BoneId(1),
            hand: LimbEffector {
                target: hand.target + Vec3::Y,
                ..hand
            },
            start_fraction: 0.,
            max_angle: Radians::ZERO,
        };
        apply_clavicle_reach_and_chest_yaw(
            &s,
            &mut p,
            &UpperBodyCouplingParams {
                upper_chest: BoneId(0),
                arms: &[arm],
                yaw_weight: 1.,
                max_yaw: Radians(0.2),
            },
        );
        near(
            quat_to_scaled_axis(p.local(BoneId(0)).rotation),
            Vec3::Y * 0.2,
        );
    }

    #[test]
    fn overflowing_f32_residual_sum_saturates_both_budgets() {
        let s = chain(Vec3::Y);
        let mut p = Pose::from_rest(&s);
        let limb = LimbEffector {
            root: BoneId(0),
            target: Vec3::new(2e38, -2e38, 0.),
            soft_reach: 1.,
            weight: 1.,
        };
        apply_pelvis_pre_pull_and_slope_bend(
            &s,
            &mut p,
            &FullBodyPrePullParams {
                pelvis: BoneId(0),
                effectors: &[limb; 2],
                max_drop: 0.1,
                max_horizontal_shift: 0.25,
                spine_bend: None,
            },
        );
        near(p.local(BoneId(0)).translation, Vec3::new(0.25, -0.1, 0.));
    }

    #[test]
    fn extreme_finite_pull_saturates_the_horizontal_budget() {
        let s = chain(Vec3::Y);
        let mut p = Pose::from_rest(&s);
        let limb = LimbEffector {
            root: BoneId(1),
            target: Vec3::X * 2e19,
            soft_reach: 1.0,
            weight: 1.0,
        };
        apply_pelvis_pre_pull_and_slope_bend(
            &s,
            &mut p,
            &FullBodyPrePullParams {
                pelvis: BoneId(0),
                effectors: &[limb],
                max_drop: 0.0,
                max_horizontal_shift: 0.25,
                spine_bend: None,
            },
        );
        near(p.local(BoneId(0)).translation, Vec3::X * 0.25);
    }
}
