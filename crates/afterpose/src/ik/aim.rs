//! Offset-ray aiming with a single final chain refresh.
//!
//! [`solve_aim_ik_raw`] computes a local correction for a single pivot. For a weapon
//! or head mounted on several joints, [`apply_aim_ik_chain`] carries the corrected ray
//! from child to parent. Set [`OffsetFallback::Strict`] when moving the ray origin
//! would invalidate the aim, as with a muzzle offset.

use super::{
    align_plane, arc, correct, point, position, try_invert_affine_fast, weighted_correction,
    wide_cross, wide_dot,
};
use crate::math::*;
use crate::{BoneId, Pose, Radians, Skeleton};
use glam::{Affine3A, Quat, Vec3};

/// How to handle targets too close to intersect the offset ray under rotation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OffsetFallback {
    /// Leave the joint untouched when the forward ray misses the sphere.
    Strict,
    /// Ease from origin aiming to the full offset over the first 25% of
    /// radius beyond the ray's closest approach to the origin.
    #[default]
    FallbackOrigin,
}

/// A joint-local aiming ray and a model-space goal for a single joint or chain.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[doc(alias = "aim")]
pub struct AimIkParams {
    /// Nonzero joint-local direction of the aiming ray.
    pub forward: Vec3,
    /// Local roll reference to align with the pole around the target direction.
    pub up: Vec3,
    /// Ray origin relative to the joint pivot, in local distance units.
    pub offset: Vec3,
    /// Model-space point to aim at.
    pub target: Vec3,
    /// Model-space direction defining the preferred up plane. Parallel poles add no roll.
    pub pole_vector: Vec3,
    /// Additional roll about the target direction in radians.
    pub twist_angle: Radians,
    /// Overall influence clamped to `[0, 1]`. Non-finite weights disable correction.
    pub weight: f32,
    /// Policy for fading or rejecting the offset near the joint pivot.
    pub offset_fallback: OffsetFallback,
}

/// Geometric feasibility and weighted rotation from [`solve_aim_ik_raw`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AimIkResult {
    /// Unit quaternion to postmultiply onto the local rotation, identity on a miss.
    pub correction: Quat,
    /// True if a forward ray was found (including an allowed origin fallback).
    pub reached: bool,
}

const MISS: AimIkResult = AimIkResult {
    correction: Quat::IDENTITY,
    reached: false,
};

/// Solves in joint space. The caller right-multiplies the correction onto the
/// local rotation. For a scaled joint, pre-scale the ray and omit local scale
/// from `joint_model`, as in [`apply_aim_ik_chain`]. A singular frame, unusable
/// direction or strict offset miss yields identity and `reached = false`.
pub fn solve_aim_ik_raw(joint_model: Affine3A, params: &AimIkParams) -> AimIkResult {
    let Some(inv) = try_invert_affine_fast(joint_model) else {
        return MISS;
    };
    solve(joint_model, inv, params)
}

fn solve(model: Affine3A, mut inv: Affine3A, params: &AimIkParams) -> AimIkResult {
    let Some(fwd) = vec3_normalize_checked(params.forward) else {
        return MISS;
    };
    let delta = params.target - position(model);
    let mut target = mat3a_mul_vec3(inv.matrix3, delta);
    // Keep the original forward vector through the cross product. Rounding
    // a unit vector first loses the perpendicular part of long axial offsets.
    let f = params.forward.to_array().map(f64::from);
    let o = params.offset.to_array().map(f64::from);
    let f2 = wide_dot(f, f);
    let cross = wide_cross(f, o);
    let perpendicular_sq = wide_dot(cross, cross) / f2;
    let nearest_sq = if wide_dot(f, o) > 0.0 {
        wide_dot(o, o)
    } else {
        perpendicular_sq
    };
    let radius_sq = |v: Vec3| {
        let v = v.to_array().map(f64::from);
        wide_dot(v, v)
    };
    let mut r2 = radius_sq(target);
    if (r2 - nearest_sq).abs() <= 8.0 * f64::from(EPS) * r2.max(nearest_sq) {
        // A near-orthogonal transpose can move a tangent across the sphere.
        let Some(full) = try_invert_affine(model) else {
            return MISS;
        };
        inv = full;
        target = mat3a_mul_vec3(inv.matrix3, delta);
        r2 = radius_sq(target);
    }
    let Some(axis) = vec3_normalize_checked(target) else {
        return MISS;
    };
    let fade = match params.offset_fallback {
        OffsetFallback::Strict if r2 < nearest_sq => return MISS,
        OffsetFallback::FallbackOrigin if nearest_sq > f64::from(EPS_SQ) => {
            let t = ((sqrt_f64(r2 / nearest_sq) - 1.) * 4.).clamp(0., 1.);
            t * t * (3. - 2. * t)
        }
        _ => 1.,
    };
    // Reconstruct from the perpendicular foot, avoiding cancellation in
    // offset + forward * t. Only its direction is needed for the arc.
    let axial = sqrt_f64((r2 - perpendicular_sq * fade * fade) / f2);
    let perpendicular = wide_cross(cross, f);
    let radius = sqrt_f64(r2);
    let ray_point = if fade == 0. {
        fwd
    } else {
        Vec3::from_array(core::array::from_fn(|i| {
            ((perpendicular[i] * fade / f2 + axial * f[i]) / radius) as f32
        }))
    };
    let aim = arc(ray_point, axis, params.up);
    let up = quat_mul_vec3(aim, params.up);
    let pole = mat3a_mul_vec3(inv.matrix3, params.pole_vector);
    let roll = align_plane(axis, vec3_cross(up, axis), vec3_cross(pole, axis));
    let twist = quat_from_axis_angle(axis, params.twist_angle.get());
    let correction = quat_abs(quat_mul(twist, quat_mul(roll, aim)));
    AimIkResult {
        correction: weighted_correction(correction, clamp(params.weight, 0.0, 1.0)),
        reached: true,
    }
}

/// One participant in a child-to-ancestor aiming sweep.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AimChainJoint {
    /// Joint receiving the ray propagated from the preceding child.
    pub bone: BoneId,
    /// Local share clamped to `[0, 1]` and multiplied by [`AimIkParams::weight`].
    pub weight: f32,
}

/// Propagates a corrected ray up a (possibly sparse) ancestor chain. The
/// return value describes the last joint's geometric solve, before weighting.
#[doc(alias = "aim")]
pub fn apply_aim_ik_chain(
    skeleton: &Skeleton,
    pose: &mut Pose,
    joints_child_to_parent: &[AimChainJoint],
    params: &AimIkParams,
) -> bool {
    let Some(first) = joints_child_to_parent.first() else {
        return false;
    };
    if first.bone.index() >= skeleton.len()
        || joints_child_to_parent
            .windows(2)
            .any(|w| w[1].bone >= w[0].bone || !skeleton.is_in_subtree(w[1].bone, w[0].bone))
    {
        return false;
    }
    // Cleaning the leaf also cleans all its ancestors. Child writes below can
    // only dirty descendants, so every parent model stays valid throughout.
    pose.model_lazy(skeleton, first.bone);
    let mut ray = *params;
    let mut previous = None;
    let mut reached = false;
    for joint in joints_child_to_parent {
        // Strip only this joint's scale from the cached matrix. Right-multiplying
        // the local rotation applies the correction *after* that scale.
        let scale = pose.local(joint.bone).scale;
        if scale.x == 0.0 || scale.y == 0.0 || scale.z == 0.0 {
            reached = false;
            break;
        }
        let mut model = pose.model_if_synced(joint.bone).unwrap();
        model.matrix3.x_axis /= scale.x;
        model.matrix3.y_axis /= scale.y;
        model.matrix3.z_axis /= scale.z;
        // Keep propagated offsets in the exact parent frame.
        let inverse = if previous.is_some() {
            try_invert_affine(model)
        } else {
            try_invert_affine_fast(model)
        };
        let Some(inv) = inverse else {
            reached = false;
            break;
        };
        if let Some(child_model) = previous {
            let child_to_joint: Affine3A = inv * child_model;
            ray.offset = point(child_to_joint, ray.offset);
            ray.forward = mat3a_mul_vec3(child_to_joint.matrix3, ray.forward);
            ray.up = mat3a_mul_vec3(child_to_joint.matrix3, ray.up);
        } else {
            ray.offset *= scale;
            ray.forward *= scale;
            ray.up *= scale;
        }
        ray.forward = vec3_normalize_or_zero(ray.forward);
        ray.weight = clamp(params.weight, 0.0, 1.0) * clamp(joint.weight, 0.0, 1.0);
        let result = solve(model, inv, &ray);
        reached = result.reached;
        correct(skeleton, pose, joint.bone, result.correction);
        ray.offset = quat_mul_vec3(result.correction, ray.offset);
        ray.forward = quat_mul_vec3(result.correction, ray.forward);
        ray.up = quat_mul_vec3(result.correction, ray.up);
        previous = Some(model);
    }
    pose.refresh_subtree(skeleton, joints_child_to_parent.last().unwrap().bone);
    reached
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ik::tests::*;
    fn params() -> AimIkParams {
        AimIkParams {
            forward: Vec3::Z,
            up: Vec3::Y,
            offset: Vec3::X,
            target: Vec3::X * 3.0,
            pole_vector: Vec3::Y,
            twist_angle: Radians::ZERO,
            weight: 1.0,
            offset_fallback: OffsetFallback::default(),
        }
    }
    #[test]
    fn strict_rejects_a_near_tangent_after_large_axial_cancellation() {
        let cfg = AimIkParams {
            forward: Vec3::new(1., 1., 0.),
            offset: Vec3::new(-500., -499., 0.),
            // The rounded decimal 0.7071 lies just inside the tangent radius.
            target: Vec3::X * (7071. / 10000.),
            offset_fallback: OffsetFallback::Strict,
            ..params()
        };
        assert_eq!(solve_aim_ik_raw(Affine3A::IDENTITY, &cfg), MISS);
    }

    #[test]
    fn fallback_aims_at_a_target_beyond_squared_float_range() {
        let cfg = AimIkParams {
            target: Vec3::X * 1e20,
            ..params()
        };
        let hit = solve_aim_ik_raw(Affine3A::IDENTITY, &cfg);
        assert!(hit.reached);
        near(quat_mul_vec3(hit.correction, cfg.forward), Vec3::X);
    }

    #[test]
    fn strict_tangent_uses_full_sheared_inverse() {
        let mut model = Affine3A::IDENTITY;
        model.matrix3.y_axis.x = 1e-6;
        let cfg = AimIkParams {
            forward: Vec3::X,
            offset: Vec3::Z * 5.,
            target: Vec3::new(3., 4., 0.),
            offset_fallback: OffsetFallback::Strict,
            ..params()
        };
        assert_eq!(solve_aim_ik_raw(model, &cfg), MISS);
        assert!(solve_aim_ik_raw(Affine3A::IDENTITY, &cfg).reached);
    }

    #[test]
    fn large_axial_offset_preserves_the_perpendicular_distance() {
        let mut cfg = AimIkParams {
            forward: Vec3::X,
            offset: Vec3::new(-4096., 1., 0.),
            target: Vec3::X * 0.5,
            offset_fallback: OffsetFallback::Strict,
            ..params()
        };
        assert_eq!(solve_aim_ik_raw(Affine3A::IDENTITY, &cfg), MISS);
        cfg.target = Vec3::X;
        let hit = solve_aim_ik_raw(Affine3A::IDENTITY, &cfg);
        assert!(hit.reached);
        near(quat_mul_vec3(hit.correction, Vec3::Y), cfg.target);
    }

    #[test]
    fn offset_intersection_and_inside_sphere() {
        let mut cfg = params();
        let q = solve_aim_ik_raw(Affine3A::IDENTITY, &cfg).correction;
        near(
            quat_mul_vec3(q, cfg.offset + cfg.forward * sqrt(8.0)),
            cfg.target,
        );
        cfg.target = Vec3::X * 0.5;
        let result = solve_aim_ik_raw(Affine3A::IDENTITY, &cfg);
        assert!(result.reached);
        near(quat_mul_vec3(result.correction, cfg.forward), Vec3::X);
        cfg.offset_fallback = OffsetFallback::Strict;
        assert_eq!(solve_aim_ik_raw(Affine3A::IDENTITY, &cfg), MISS);
        cfg.offset = Vec3::Z;
        assert_eq!(solve_aim_ik_raw(Affine3A::IDENTITY, &cfg), MISS);
    }
    #[test]
    fn negative_hemisphere_before_weighting() {
        let cfg = AimIkParams {
            target: Vec3::Z,
            offset: Vec3::ZERO,
            twist_angle: Radians::from_degrees(270.0),
            weight: 0.5,
            ..params()
        };
        let q = solve_aim_ik_raw(Affine3A::IDENTITY, &cfg).correction;
        assert!(q.w > 0.0);
        near(quat_mul_vec3(q, Vec3::X), vec3_normalize(Vec3::X - Vec3::Y));
    }
    #[test]
    fn sparse_scaled_chain_propagates_offset() {
        let s = chain(Vec3::Y);
        let mut p = Pose::from_rest(&s);
        let mut local = p.local(BoneId(1));
        local.scale = Vec3::new(1.4, 0.8, 1.2);
        p.set_local(&s, BoneId(1), local);
        let joints = [
            AimChainJoint {
                bone: BoneId(2),
                weight: 0.25,
            },
            AimChainJoint {
                bone: BoneId(0),
                weight: 1.0,
            },
        ];
        let cfg = AimIkParams {
            target: Vec3::new(4.0, 2.0, 3.0),
            ..params()
        };
        assert!(apply_aim_ik_chain(&s, &mut p, &joints, &cfg));
        let m = p.model_if_synced(BoneId(2)).unwrap();
        near(
            vec3_normalize(mat3a_mul_vec3(m.matrix3, cfg.forward)),
            vec3_normalize(cfg.target - point(m, cfg.offset)),
        );
        assert!(p.is_local_dirty(BoneId(0)) && p.is_local_dirty(BoneId(2)));
    }

    #[test]
    fn fallback_fades_continuously_across_tangent() {
        let mut cfg = params();
        let mut last = None;
        for i in 999..=1251 {
            let radius = i as f32 / 1000.0;
            cfg.target = Vec3::X * radius;
            let result = solve_aim_ik_raw(Affine3A::IDENTITY, &cfg);
            assert!(result.reached);
            if let Some(q) = last {
                assert!(
                    quat_angle_between(q, result.correction) < 0.012,
                    "radius {radius}"
                );
            }
            last = Some(result.correction);
            let strict = solve_aim_ik_raw(
                Affine3A::IDENTITY,
                &AimIkParams {
                    offset_fallback: OffsetFallback::Strict,
                    ..cfg
                },
            );
            assert_eq!(strict.reached, i >= 1000);
            if i <= 1000 {
                near(quat_mul_vec3(result.correction, Vec3::Z), Vec3::X);
            }
            if i == 1000 {
                near(quat_mul_vec3(strict.correction, Vec3::X), Vec3::X);
            }
            if i >= 1250 {
                assert_eq!(strict, result);
            }
        }
    }
}
