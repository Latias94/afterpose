//! Analytic two-segment IK. Intermediate bones retain their animation locals.
//!
//! Use [`apply_two_bone_ik`] when attachments must be synchronized immediately.
//! [`apply_two_bone_ik_range`] defers later descendants, which saves a second refresh
//! when a foot pass still needs to adjust the ankle. The [IK example](super) shows
//! how to choose a pole direction for a straight input chain.

use super::{
    align_plane, arc, correct, is_invertible_affine, norm, position, preview_model, preview_parent,
    try_invert_affine_fast, weighted_correction, wide_cross, wide_dot,
};
use crate::math::*;
use crate::{BoneId, Pose, Radians, Skeleton, Transform};
use glam::{Affine3A, Mat3A, Quat, Vec3};

/// Align `bone` to a world orientation after [`apply_two_bone_ik`], [`super::apply_fabrik`]
/// or [`super::apply_ccd`], for example to place a hand on a grip or a foot on a slope.
/// Blends along the shortest local arc with `weight` clamped to `[0, 1]`. Full weight
/// follows [`extract_rotation_or_identity`]'s convention for non-uniform and mirrored
/// scales. A positive weight invalidates the bone's subtree. Invalid inputs or an
/// unusable parent return `false` without changing the pose or its FK cache.
pub fn apply_end_effector_rotation(
    skeleton: &Skeleton,
    pose: &mut Pose,
    bone: BoneId,
    target_world_rotation: Quat,
    weight: f32,
) -> bool {
    if bone.index() >= skeleton.len()
        || skeleton.len() != pose.len()
        || !weight.is_finite()
        || !target_world_rotation.is_finite()
        || target_world_rotation.to_array() == [0.0; 4]
    {
        return false;
    }
    let weight = weight.clamp(0.0, 1.0);
    if weight == 0.0 {
        return true;
    }
    // Preview the same parent model as lazy FK without clearing dirty bits on failure.
    let parent = preview_parent(skeleton, pose, bone);
    let Some(rotation) =
        end_effector_rotation(parent, pose.local(bone), target_world_rotation, weight)
    else {
        return false;
    };
    pose.set_local_rotation(skeleton, bone, rotation);
    true
}

// Check FK with the complete candidate local before committing either component.
pub(crate) fn end_effector_rotation(
    parent: Affine3A,
    local: Transform,
    target_world_rotation: Quat,
    weight: f32,
) -> Option<Quat> {
    if target_world_rotation.to_array() == [0.0; 4] {
        return None;
    }
    let mut local = local.validate_finite_unit()?;
    let inv = try_invert_affine(parent)?;
    // A nonzero, unnormalized target may be too small to square in f32.
    let target = if quat_length_sq(target_world_rotation) <= EPS_SQ {
        let components = target_world_rotation.to_array();
        let max = components.map(abs).into_iter().fold(0.0, f32::max);
        quat_normalize(Quat::from_array(components.map(|c| c / max)))
    } else {
        quat_normalize(target_world_rotation)
    };
    // Pull back the target basis *before* Gram-Schmidt. For a rigid parent this is
    // inverse(parent_rotation) * target. With shear or unequal scales the inverse
    // preserves the first axis and the first two axes' span. Extraction assigns any
    // reflection to X, so account for the local signs before orthonormalizing.
    let mut basis = inv.matrix3 * Mat3A::from_quat(target);
    for (axis, scale) in [&mut basis.x_axis, &mut basis.y_axis, &mut basis.z_axis]
        .into_iter()
        .zip(local.scale.to_array())
    {
        let magnitude = axis.abs().max_element();
        if scale == 0.0 || !magnitude.is_normal() {
            return None;
        }
        // Very large parent scales otherwise put the inverse below the extraction threshold.
        if magnitude <= EPS {
            *axis /= magnitude;
        }
        if scale < 0.0 {
            *axis = -*axis;
        }
    }
    let desired = strict_rotation(basis)?;
    let current = local.rotation;
    let relative = quat_mul(desired, current.conjugate());
    let delta = quat_abs(relative);
    local.rotation = if weight == 1.0 {
        if relative != delta { -desired } else { desired }
    } else {
        quat_normalize(quat_mul(weighted_correction(delta, weight), current))
    };
    (parent * local.to_affine3a())
        .is_finite()
        .then_some(local.rotation)
}

// Check the relative volume before narrowing the orthogonal frame. This also
// rejects a reflection whose sign is no longer reliable in the pulled-back basis.
fn strict_rotation(basis: Mat3A) -> Option<Quat> {
    let normalize = |v| {
        let len = sqrt_f64(wide_dot(v, v));
        (len > 0.0).then(|| v.map(|x| x / len))
    };
    let [x, y, z] = basis.to_cols_array_2d().map(|c| c.map(f64::from));
    let x = normalize(x)?;
    let y = normalize(y)?;
    let z = normalize(z)?;
    let normal = wide_cross(x, y);
    let volume = wide_dot(normal, z);
    if volume.abs() <= f64::from(EPS) {
        return None;
    }
    // Preserve the original rounding when ordinary Gram-Schmidt is safe.
    if volume.abs() > 1e-3 {
        return Some(extract_rotation_or_identity(basis));
    }
    let y = normalize(wide_cross(normal, x))?;
    let z = normalize(normal)?.map(|c| c * volume.signum());
    let orthogonal = Mat3A::from_cols_array_2d(&[x, y, z].map(|v| v.map(|c| c as f32)));
    Some(extract_rotation_or_identity(orthogonal))
}

/// Distance-compression curve applied beyond [`TwoBoneIkParams::soften`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SoftenCurve {
    /// C¹ rational falloff (`1 - 256 / (alpha + 4)^4`) with unit slope at the threshold.
    #[default]
    Rational,
    /// C¹ exponential falloff (`1 - exp(-alpha)`) with unit slope at the threshold.
    Exponential,
}

/// A three-joint path and the model-space goal for its terminal joint.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[doc(alias = "ik")]
#[doc(alias = "two-bone")]
pub struct TwoBoneIkParams {
    /// Proximal pivot, typically a shoulder or hip.
    pub start: BoneId,
    /// Elbow or knee descending from `start`. Intervening twist bones are allowed.
    pub mid: BoneId,
    /// Wrist or ankle descending from `mid`. Its local rotation is preserved.
    pub end: BoneId,
    /// Desired model-space position of the terminal joint.
    pub target: Vec3,
    /// Model-space direction favoring the side toward which the middle joint bends.
    pub pole_vector: Vec3,
    /// Preferred bend axis in the middle bone's local frame.
    pub mid_axis: Vec3,
    /// Fraction of the total reach at which softening starts. One disables it.
    pub soften: f32,
    /// Additional twist about the start-to-target axis in radians.
    pub twist_angle: Radians,
    /// Influence on both corrections, clamped to `[0, 1]`. Non-finite weights act as zero.
    pub weight: f32,
    /// Falloff curve applied beyond `soften` to avoid full-extension popping.
    pub soften_curve: SoftenCurve,
}

/// Weighted corrections from the analytic solve. A failed solve returns two identities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoBoneIkResult {
    /// Unit rotation to postmultiply onto the proximal local rotation.
    pub start_correction: Quat,
    /// Unit rotation to postmultiply onto the middle local rotation.
    pub mid_correction: Quat,
    /// True for an unsoftened goal inside the reach interval at full weight.
    pub reached: bool,
}

const NO_SOLUTION: TwoBoneIkResult = TwoBoneIkResult {
    start_correction: Quat::IDENTITY,
    mid_correction: Quat::IDENTITY,
    reached: false,
};

fn soften_distance(d: f32, length: f32, soften: f32, curve: SoftenCurve) -> f32 {
    let da = length * clamp(soften, 0.0, 1.0);
    let ds = length - da;
    if d <= da || ds <= EPS || d <= EPS {
        return d;
    }
    let alpha = (d - da) / ds;
    let tail = match curve {
        SoftenCurve::Exponential => exp(-alpha),
        SoftenCurve::Rational => {
            let square = (alpha + 4.0) * (alpha + 4.0);
            256.0 / (square * square)
        }
    };
    da + ds * (1.0 - tail)
}

/// Returns right-multiplicative local corrections. The two segments are treated
/// as rigid in the start frame. Supply the start and mid rotation frames
/// without each joint's own local scale, keeping scale in the FK positions.
/// A singular transform leaves both joints alone.
pub fn solve_two_bone_ik_raw(
    start_model: Affine3A,
    mid_model: Affine3A,
    end_model: Affine3A,
    params: &TwoBoneIkParams,
) -> TwoBoneIkResult {
    solve_in_frame(start_model, mid_model, end_model, params, false).unwrap_or(NO_SOLUTION)
}

// With anisotropic start scale the lower segment traces an ellipse in the
// rotation frame. Its length changes as the elbow bends. Find the extrema on
// the preferred half ellipse and bisect a bracket between them. This bounded
// search is confined to scaled rigs. Rigid chains use the law of cosines.
fn scaled_bend(
    upper: Vec3,
    along: Vec3,
    across: Vec3,
    distance: f32,
    params: &TwoBoneIkParams,
) -> (Vec3, bool) {
    use core::f32::consts::PI;
    let lower = |angle: f32| {
        if angle <= 0.0 {
            return along;
        }
        if angle >= PI {
            return -along;
        }
        let (s, c) = sin_cos(angle);
        along * c + across * s
    };
    let radius = |angle| norm(upper + lower(angle));
    let step = PI / 16.0;
    let mut near = 0.0;
    let mut far = 0.0;
    let mut min = radius(near);
    let mut max = min;
    for i in 1..=16 {
        let angle = step * i as f32;
        let r = radius(angle);
        if r < min {
            min = r;
            near = angle;
        }
        if r > max {
            max = r;
            far = angle;
        }
    }
    let refine = |angle: f32, sign: f32| {
        let mut left = (angle - step).max(0.0);
        let mut right = (angle + step).min(PI);
        for _ in 0..18 {
            let third = (right - left) / 3.0;
            if sign * radius(left + third) < sign * radius(right - third) {
                right -= third;
            } else {
                left += third;
            }
        }
        let refined = (left + right) * 0.5;
        if sign * radius(refined) < sign * radius(angle) {
            refined
        } else {
            angle
        }
    };
    near = refine(near, 1.0);
    far = refine(far, -1.0);
    min = radius(near);
    max = radius(far);
    let d = soften_distance(distance, max, params.soften, params.soften_curve);
    if d >= max {
        return (lower(far), distance == max);
    }
    if d <= min {
        return (lower(near), distance == min);
    }
    for _ in 0..24 {
        let mid = (near + far) * 0.5;
        if radius(mid) < d {
            near = mid;
        } else {
            far = mid;
        }
    }
    (lower((near + far) * 0.5), d == distance)
}

fn solve_in_frame(
    start_model: Affine3A,
    mid_model: Affine3A,
    end_model: Affine3A,
    params: &TwoBoneIkParams,
    anisotropic: bool,
) -> Option<TwoBoneIkResult> {
    let weight = clamp(params.weight, 0.0, 1.0);
    if weight == 0.0 || !is_invertible_affine(end_model) {
        return None;
    }
    let (Some(start_inv), Some(mid_inv)) = (
        try_invert_affine_fast(start_model),
        try_invert_affine_fast(mid_model),
    ) else {
        return None;
    };
    let in_start = |v| mat3a_mul_vec3(start_inv.matrix3, v);
    let upper = in_start(position(mid_model) - position(start_model));
    let lower_model = position(end_model) - position(mid_model);
    let lower = in_start(lower_model);
    let target = in_start(params.target - position(start_model));
    let l1_sq = vec3_length_sq(upper);
    let l2_sq = vec3_length_sq(lower);
    let d_sq = vec3_length_sq(target);
    if l1_sq <= EPS_SQ || l2_sq <= EPS_SQ || !(l1_sq + l2_sq + d_sq).is_finite() {
        return None;
    }
    let (l1, l2, d0) = (sqrt(l1_sq), sqrt(l2_sq), sqrt(d_sq));
    let (min, max) = (abs(l1 - l2), l1 + l2);
    let d = soften_distance(d0, max, params.soften, params.soften_curve);
    let a = upper / l1;
    // Pick the bend plane before solving the law of cosines. Projecting the
    // preferred axis accommodates a pre-rotated middle joint or a twist bone.
    let preferred = in_start(mat3a_mul_vec3(mid_model.matrix3, params.mid_axis));
    let projected = preferred - a * vec3_dot(preferred, a);
    let normal = vec3_normalize_or(
        projected,
        vec3_normalize_or(
            vec3_cross(a, lower),
            quat_mul_vec3(quat_from_rotation_arc(Vec3::X, a), Vec3::Z),
        ),
    );
    let to_mid = |v| mat3a_mul_vec3(mid_inv.matrix3, v);
    let mut reachable = d0 >= min && d0 <= max && d == d0;
    let mut plane_normal = projected;
    let desired = if anisotropic {
        let axis = vec3_normalize(to_mid(position(mid_model) - position(start_model)));
        let local_lower = to_mid(lower_model);
        let side = vec3_normalize_or(
            vec3_cross(params.mid_axis, axis),
            quat_mul_vec3(arc(Vec3::X, axis, Vec3::Y), Vec3::Y),
        );
        let in_frame = |dir| in_start(mat3a_mul_vec3(mid_model.matrix3, dir * norm(local_lower)));
        let across = in_frame(side);
        plane_normal = vec3_cross(upper, across);
        let (bend, hit) = scaled_bend(upper, in_frame(axis), across, d0, params);
        reachable = hit;
        bend
    } else if d >= max {
        a * l2
    } else if d <= min || d0 <= EPS {
        -a * l2
    } else {
        // Factor both differences of squares. Near a full fold the cosine
        // rounds to -1 while the sine still carries the entire endpoint offset.
        let denom = 2.0 * l1 * l2;
        let one_plus_cos = (d - min) * (d + min) / denom;
        let one_minus_cos = (max - d) * (max + d) / denom;
        let sine = sqrt(one_plus_cos * one_minus_cos);
        let cosine = if one_plus_cos < one_minus_cos {
            one_plus_cos - 1.0
        } else {
            1.0 - one_minus_cos
        };
        (a * cosine + vec3_cross(normal, a) * sine) * l2
    };
    let mid = arc(
        to_mid(lower_model),
        to_mid(mat3a_mul_vec3(start_model.matrix3, desired)),
        params.mid_axis,
    );
    let start = if d0 <= EPS {
        // A folded arm has no defined target axis for either roll or twist.
        Quat::IDENTITY
    } else {
        let axis = target / d0;
        let aim = arc(upper + desired, axis, normal);
        // The fallback normal defines a bend even if the input axis is
        // degenerate, but must not impose an arbitrary roll in that case.
        let joint_normal = quat_mul_vec3(aim, plane_normal);
        let ref_normal = vec3_cross(in_start(params.pole_vector), axis);
        let plane = align_plane(axis, joint_normal, ref_normal);
        let twist = quat_from_axis_angle(axis, params.twist_angle.get());
        quat_mul(twist, quat_mul(plane, aim))
    };
    Some(TwoBoneIkResult {
        start_correction: weighted_correction(quat_abs(start), weight),
        mid_correction: weighted_correction(quat_abs(mid), weight),
        reached: weight == 1.0 && reachable,
    })
}

/// Apply the weighted local corrections and refresh the entire start subtree.
/// Returns `true` only for a fully weighted, reachable goal. A softened or partially
/// weighted solve can still move the chain and return `false`. An invalid path
/// returns `false` without writing the pose.
#[doc(alias = "two-bone")]
pub fn apply_two_bone_ik(skeleton: &Skeleton, pose: &mut Pose, params: &TwoBoneIkParams) -> bool {
    apply(skeleton, pose, params, false)
}

/// Only synchronizes the inclusive DFS range from start to end. Useful before
/// a second ankle alignment pass that will invalidate the foot subtree again.
/// Returns the same reach flag as [`apply_two_bone_ik`].
pub fn apply_two_bone_ik_range(
    skeleton: &Skeleton,
    pose: &mut Pose,
    params: &TwoBoneIkParams,
) -> bool {
    apply(skeleton, pose, params, true)
}

fn apply(skeleton: &Skeleton, pose: &mut Pose, params: &TwoBoneIkParams, range: bool) -> bool {
    let (a, b, c) = (params.start, params.mid, params.end);
    if !(a < b
        && b < c
        && c.index() < skeleton.len()
        && skeleton.is_in_subtree(a, b)
        && skeleton.is_in_subtree(b, c))
    {
        return false;
    }
    // Local TRS acts as R * S. Inverting R alone keeps S on the segments,
    // where it belongs when a correction right-multiplies R.
    let mut local = pose.local(a);
    let scale = local.scale.abs();
    local.scale = Vec3::ONE;
    let parent = preview_parent(skeleton, pose, a);
    let frame = parent * local.to_affine3a();
    let mut mid = pose.local(b);
    mid.scale = Vec3::ONE;
    let mid_frame = preview_parent(skeleton, pose, b) * mid.to_affine3a();
    let Some(result) = solve_in_frame(
        frame,
        mid_frame,
        preview_model(skeleton, pose, c),
        params,
        scale.x != scale.y || scale.y != scale.z,
    ) else {
        return false;
    };
    // Reproduce FK on the actual path (including twist bones) before
    // dirtying either joint. A finite tip position can hide a blown column.
    let mut trial = parent;
    for index in a.0..=c.0 {
        let bone = BoneId(index);
        if !skeleton.is_in_subtree(bone, c) {
            continue;
        }
        let mut local = pose.local(bone);
        let correction = if bone == a {
            result.start_correction
        } else if bone == b {
            result.mid_correction
        } else {
            Quat::IDENTITY
        };
        if correction != Quat::IDENTITY {
            local.rotation = quat_normalize(quat_mul(local.rotation, correction));
        }
        trial *= local.to_affine3a();
        if !trial.is_finite() {
            return false;
        }
    }
    correct(skeleton, pose, a, result.start_correction);
    correct(skeleton, pose, b, result.mid_correction);
    if range {
        pose.refresh_range(skeleton, a, c);
    } else {
        pose.refresh_subtree(skeleton, a);
    }
    let tip = position(pose.model_lazy(skeleton, c));
    let error = norm(tip - params.target);
    result.reached
        && error.is_finite()
        && error <= 1.0e-5 * norm(params.target - position(frame)).max(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ik::tests::*;
    #[test]
    fn ill_conditioned_effector_pullback_rejects_without_writing() {
        let s = chain(Vec3::Y);
        let mut pose = Pose::from_rest(&s);
        pose.set_root(Affine3A::from_scale(Vec3::new(1e-9, 1., 1.)));
        let bone = BoneId(0);
        pose.set_local_rotation(&s, bone, quat_from_axis_angle(Vec3::X, 0.3));
        let before = pose.local(bone);
        let cached = pose.model_if_synced(bone);
        assert!(!apply_end_effector_rotation(
            &s,
            &mut pose,
            bone,
            quat_from_axis_angle(Vec3::Z, 0.7),
            1.
        ));
        assert_eq!(pose.local(bone), before);
        assert_eq!(pose.model_if_synced(bone), cached);
    }

    fn params(target: Vec3) -> TwoBoneIkParams {
        TwoBoneIkParams {
            start: BoneId(0),
            mid: BoneId(1),
            end: BoneId(2),
            target,
            pole_vector: Vec3::Y,
            mid_axis: Vec3::Z,
            soften: 1.0,
            twist_angle: Radians::ZERO,
            weight: 1.0,
            soften_curve: SoftenCurve::Rational,
        }
    }
    #[test]
    fn extreme_tip_scale_never_commits_overflowed_fk() {
        let s = chain(Vec3::Y);
        for solve in [apply_two_bone_ik, apply_two_bone_ik_range] {
            // Case 1: subnormal inverse entry (2e38^-1 < MIN_POSITIVE) is rejected up-front.
            // Case 2: normal inverse (2e37^-1 > MIN_POSITIVE) passes invertibility and fails in trial FK under 20x root X scale.
            for (root_x, small, big, expect_invertible) in [
                (2.0_f32, 1e-27_f32, 2e38_f32, false),
                (20.0_f32, 1e-18_f32, 2e37_f32, true),
            ] {
                let mut p = Pose::from_rest(&s);
                p.set_root(Affine3A::from_scale(Vec3::new(root_x, 1., 1.)));
                let mut tip = p.local(BoneId(2));
                tip.scale = Vec3::new(small, big, small);
                p.set_local(&s, BoneId(2), tip);
                let before = p.locals().to_vec();
                let model = preview_model(&s, &p, BoneId(2));
                assert!(p.is_model_dirty(BoneId(2)));
                assert_eq!(is_invertible_affine(model), expect_invertible);
                assert!(!solve(&s, &mut p, &params(Vec3::X * (2.0 * root_x))));
                assert_eq!(p.locals(), before);
                assert!(p.is_model_dirty(BoneId(2)));
                assert_eq!(p.model_lazy(&s, BoneId(2)), model);
            }
        }
    }

    #[test]
    fn overflowing_trial_elbow_translation_does_not_commit() {
        let s = chain(Vec3::Y * 1e8);
        let mut p = Pose::from_rest(&s);
        p.set_root(Affine3A::from_scale_rotation_translation(
            Vec3::new(1e30, 1., 1.),
            Quat::IDENTITY,
            Vec3::X * 3.4e38,
        ));
        let cfg = TwoBoneIkParams {
            pole_vector: Vec3::X * 1e30,
            ..params(Vec3::new(3.4e38, 1e8, 0.))
        };
        let before = p.locals().to_vec();
        assert!(is_invertible_affine(preview_model(&s, &p, cfg.end)));
        assert!(!apply_two_bone_ik(&s, &mut p, &cfg));
        assert_eq!(p.locals(), before);
        assert!(p.is_model_dirty(cfg.mid));
    }

    #[test]
    fn mid_scale_stays_on_the_lower_segment() {
        let s = chain(Vec3::X);
        for scale in [Vec3::new(-1., 1., 1.), Vec3::new(2., 0.5, 1.)] {
            let mut p = Pose::from_rest(&s);
            let mut mid = p.local(BoneId(1));
            mid.scale = scale;
            p.set_local(&s, BoneId(1), mid);
            let cfg = TwoBoneIkParams {
                pole_vector: Vec3::NEG_Y,
                ..params(Vec3::X * sqrt(2.))
            };
            assert!(apply_two_bone_ik(&s, &mut p, &cfg));
            near(position(p.model_if_synced(cfg.end).unwrap()), cfg.target);
        }
    }

    #[test]
    fn reach_and_pole() {
        let s = chain(Vec3::X);
        for target in [
            Vec3::X + Vec3::Z,
            Vec3::NEG_X * 2.0,
            Vec3::Y,
            Vec3::ZERO,
            Vec3::X * 3.0,
        ] {
            let mut p = Pose::from_rest(&s);
            assert_eq!(
                apply_two_bone_ik(&s, &mut p, &params(target)),
                vec3_length(target) <= 2.0
            );
            near(
                position(p.model_if_synced(BoneId(2)).unwrap()),
                if target.x > 2.0 {
                    Vec3::X * 2.0
                } else {
                    target
                },
            );
            if target.z > 0.0 {
                assert!(position(p.model_lazy(&s, BoneId(1))).y > 0.6);
            }
        }
    }
    #[test]
    fn near_fold_and_inner_reach_boundary() {
        let s = chain(Vec3::X);
        let mut pose = Pose::from_rest(&s);
        let target = Vec3::Z * 0.0002;
        assert!(apply_two_bone_ik(&s, &mut pose, &params(target)));
        near(position(pose.model_if_synced(BoneId(2)).unwrap()), target);

        for (a, b) in [(2.0, 1.0), (1.0, 2.0)] {
            let s = rig(&[
                (None, Vec3::ZERO),
                (Some(0), Vec3::X * a),
                (Some(1), Vec3::X * b),
            ]);
            let mut pose = Pose::from_rest(&s);
            assert!(!apply_two_bone_ik(&s, &mut pose, &params(Vec3::Z * 0.5)));
            near(position(pose.model_if_synced(BoneId(2)).unwrap()), Vec3::Z);
        }
    }

    #[test]
    fn singular_zero_length_and_collinear_pole() {
        let i = Affine3A::IDENTITY;
        let a = Affine3A::from_translation(Vec3::X);
        let b = Affine3A::from_translation(Vec3::X * 2.0);
        let mut cfg = params(Vec3::X * 2.0);
        cfg.pole_vector = Vec3::X;
        for (x, y, z) in [
            (i, i, b),
            (i, a, a),
            (Affine3A::ZERO, a, b),
            (i, Affine3A::ZERO, b),
        ] {
            assert_eq!(solve_two_bone_ik_raw(x, y, z, &cfg), NO_SOLUTION);
        }
        assert_eq!(
            solve_two_bone_ik_raw(i, a, b, &cfg).start_correction,
            Quat::IDENTITY
        );
        cfg.pole_vector = Vec3::Z;
        cfg.mid_axis = Vec3::X;
        assert_eq!(
            solve_two_bone_ik_raw(i, a, b, &cfg).start_correction,
            Quat::IDENTITY
        );
    }
    #[test]
    fn soften_has_unit_slope_on_both_sides() {
        for curve in [SoftenCurve::Rational, SoftenCurve::Exponential] {
            let f = |x| soften_distance(x, 2.0, 0.5, curve);
            assert_eq!(f(1.0), 1.0);
            for h in [-0.001, 0.001] {
                assert!(abs((f(1.0 + h) - 1.0) / h - 1.0) < 0.002);
            }
            assert!(f(2.0) < 2.0 && f(2.0) > 1.0);
        }
    }
    #[test]
    fn skips_twist_bone_and_defers_accessories() {
        let s = rig(&[
            (None, Vec3::ZERO),
            (Some(0), Vec3::X * 0.5),
            (Some(1), Vec3::X * 0.5),
            (Some(2), Vec3::X),
            (Some(3), Vec3::X),
        ]);
        let mut p = Pose::from_rest(&s);
        let twist = quat_from_axis_angle(Vec3::X, 0.6);
        p.set_local_rotation(&s, BoneId(1), twist);
        let cfg = TwoBoneIkParams {
            mid: BoneId(2),
            end: BoneId(3),
            ..params(Vec3::ONE)
        };
        assert!(apply_two_bone_ik_range(&s, &mut p, &cfg));
        near(position(p.model_if_synced(cfg.end).unwrap()), cfg.target);
        assert_eq!(p.local(BoneId(1)).rotation, twist);
        assert!(p.is_model_dirty(BoneId(4)));
    }

    #[test]
    fn an_analytic_hit_with_a_distorted_intermediate_segment_is_not_a_fk_hit() {
        let s = rig(&[
            (None, Vec3::ZERO),
            (Some(0), Vec3::X),
            (Some(1), Vec3::ZERO),
            (Some(2), Vec3::X),
        ]);
        let cfg = TwoBoneIkParams {
            mid: BoneId(2),
            end: BoneId(3),
            ..params(Vec3::Z * sqrt(5.0))
        };
        for solve in [apply_two_bone_ik, apply_two_bone_ik_range] {
            let mut p = Pose::from_rest(&s);
            let mut intermediate = p.local(BoneId(1));
            intermediate.scale = Vec3::new(2.0, 1.0, 1.0);
            p.set_local(&s, BoneId(1), intermediate);
            let hit = solve(&s, &mut p, &cfg);
            let tip = position(p.model_if_synced(cfg.end).unwrap());
            assert_eq!(hit, norm(tip - cfg.target) < 1e-4);
        }
    }

    #[test]
    fn start_scale_is_applied_before_the_rotation_correction() {
        for solve in [apply_two_bone_ik, apply_two_bone_ik_range] {
            for (axis, scale, target) in [
                (Vec3::X, Vec3::new(2.0, 1.0, 1.0), Vec3::Y * 4.0),
                (Vec3::X, Vec3::new(2.0, 1.0, 1.0), Vec3::new(1.0, 1.0, 0.5)),
                (Vec3::Y, Vec3::new(2.0, 1.0, 1.0), Vec3::X * 1.5),
                (Vec3::X, Vec3::new(-1.0, 1.0, 1.0), Vec3::Y + Vec3::Z),
            ] {
                let s = chain(axis);
                let mut p = Pose::from_rest(&s);
                p.set_local(&s, BoneId(0), crate::Transform::from_scale(scale));
                assert!(
                    solve(&s, &mut p, &params(target)),
                    "{axis:?} {scale:?} {target:?}"
                );
                near(position(p.model_if_synced(BoneId(2)).unwrap()), target);
            }
        }
    }
}
