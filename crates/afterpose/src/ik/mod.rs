//! Inverse kinematics (IK) with model-space goals and local rotation corrections.
//!
//! Use [`two_bone`] for an elbow or knee, [`fabrik`] for longer or branching chains,
//! and [`ccd`] for a tip-to-root sweep. Apply [`coupling`] before the limb solves so
//! shoulders and hips can contribute to reach. For gaze, [`aim`] follows an offset ray
//! and [`look_at`] adds rest-relative limits and a timed turn through the rear seam.
//!
//! # Bend a two-segment arm
//!
//! Each segment measures one meter. The pole favors an elbow above the line from
//! the shoulder to the wrist.
//!
//! ```
//! use afterpose::{BoneId, Pose, Radians, SkeletonBuilder, Transform};
//! use afterpose::ik::{TwoBoneIkParams, apply_two_bone_ik};
//! use glam::Vec3;
//!
//! let mut builder = SkeletonBuilder::new(Default::default());
//! let arm = builder.add_bone(None, Transform::IDENTITY);
//! let elbow = builder.add_bone(Some(arm), Transform::from_translation(Vec3::X));
//! builder.add_bone(Some(elbow), Transform::from_translation(Vec3::X));
//! let (rig, _) = builder.build()?;
//! let mut pose = Pose::from_rest(&rig);
//! let goal = TwoBoneIkParams {
//!     start: BoneId(0), mid: BoneId(1), end: BoneId(2),
//!     target: Vec3::X + Vec3::Z, pole_vector: Vec3::Y, mid_axis: Vec3::Z,
//!     soften: 1.0, twist_angle: Radians::ZERO, weight: 1.0, use_exponential_soften: false,
//! };
//! assert!(apply_two_bone_ik(&rig, &mut pose, &goal));
//! let wrist = pose.model_lazy(&rig, goal.end);
//! assert!(Vec3::from(wrist.translation).distance(goal.target) < 1e-4);
//! # Ok::<(), afterpose::SkeletonError>(())
//! ```

pub mod aim;
#[doc(alias = "cyclic-coordinate-descent")]
pub mod ccd;
pub mod coupling;
#[doc(alias = "tree-fabrik")]
pub mod fabrik;
#[doc(alias = "look-at")]
pub mod look_at;
#[doc(alias = "two-bone")]
pub mod two_bone;

pub use aim::*;
pub use ccd::*;
pub use coupling::*;
pub use fabrik::*;
pub use look_at::*;
pub use two_bone::*;

use crate::math::*;
use crate::{BoneId, Pose, Skeleton};
use glam::{Affine3A, Quat, Vec3};

#[inline]
pub(crate) fn try_invert_affine_fast(m: Affine3A) -> Option<Affine3A> {
    let [x, y, z] = [m.matrix3.x_axis, m.matrix3.y_axis, m.matrix3.z_axis].map(Vec3::from);
    // The length comparisons also reject non-finite columns. Reflections
    // satisfy the same orthogonality test as proper rotations.
    if abs(vec3_length_sq(x) - 1.0) <= EPS
        && abs(vec3_length_sq(y) - 1.0) <= EPS
        && abs(vec3_length_sq(z) - 1.0) <= EPS
        && abs(vec3_dot(x, y)) <= EPS
        && abs(vec3_dot(x, z)) <= EPS
        && abs(vec3_dot(y, z)) <= EPS
    {
        let t = m.matrix3.transpose();
        let translation = -mat3a_mul_vec3(t, m.translation.into());
        return translation.is_finite().then_some(Affine3A {
            matrix3: t,
            translation: translation.into(),
        });
    }
    try_invert_affine(m)
}

#[inline]
fn is_invertible_affine(m: Affine3A) -> bool {
    // This checks the determinant against EPS_SQ and the entire inverse,
    // including translation, for overflow.
    try_invert_affine(m).is_some()
}

#[inline]
fn weighted_correction(correction: Quat, weight: f32) -> Quat {
    if weight >= 1.0 {
        correction
    } else if weight <= 0.0 {
        Quat::IDENTITY
    } else {
        quat_slerp(Quat::IDENTITY, correction, weight)
    }
}

fn parent_model(skeleton: &Skeleton, pose: &mut Pose, bone: BoneId) -> Affine3A {
    match skeleton.parent(bone) {
        Some(parent) => pose.model_lazy(skeleton, parent),
        None => pose.root(),
    }
}

// Trial solves must leave even the FK dirty bits alone on failure. Start at
// the nearest clean ancestor and skip unrelated DFS subtrees on the way down.
fn preview_model(skeleton: &Skeleton, pose: &Pose, bone: BoneId) -> Affine3A {
    if let Some(clean) = pose.model_if_synced(bone) {
        return clean;
    }
    let mut first = bone;
    let mut model = loop {
        let Some(parent) = skeleton.parent(first) else {
            break pose.root();
        };
        if let Some(clean) = pose.model_if_synced(parent) {
            break clean;
        }
        first = parent;
    };
    let mut i = first.index();
    while i <= bone.index() {
        let next = BoneId(i as u16);
        if skeleton.is_in_subtree(next, bone) {
            model *= pose.local(next).to_affine3a();
            i += 1;
        } else {
            i = skeleton.subtree_end(next);
        }
    }
    model
}

fn preview_parent(skeleton: &Skeleton, pose: &Pose, bone: BoneId) -> Affine3A {
    skeleton
        .parent(bone)
        .map_or_else(|| pose.root(), |p| preview_model(skeleton, pose, p))
}

fn position(model: Affine3A) -> Vec3 {
    model.translation.into()
}

fn point(model: Affine3A, p: Vec3) -> Vec3 {
    position(model) + mat3a_mul_vec3(model.matrix3, p)
}

fn correct(skeleton: &Skeleton, pose: &mut Pose, bone: BoneId, correction: Quat) {
    if correction != Quat::IDENTITY {
        let q = quat_mul(pose.local(bone).rotation, correction);
        pose.set_local_rotation(skeleton, bone, quat_normalize(q));
    }
}

// Scale before squaring extreme inputs. The scalar sqrt guard otherwise
// turns an overflowed squared distance into a spurious exact hit.
fn norm(v: Vec3) -> f32 {
    if !v.is_finite() {
        return f32::INFINITY;
    }
    let m = v.abs().max_element();
    if m > 1.0e19 || (m > 0.0 && m < 1.0e-18) {
        m * vec3_length(v / m)
    } else {
        vec3_length(v)
    }
}

fn wide_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn wide_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(v: Vec3) -> Option<Vec3> {
    let m = v.abs().max_element();
    vec3_normalize_checked(if m > 1.0e19 { v / m } else { v })
}

// Keep sub-milliradian steps even when the dot product rounds to one.
pub(crate) fn arc(from: Vec3, to: Vec3, fallback: Vec3) -> Quat {
    let (Some(a), Some(b)) = (unit(from), unit(to)) else {
        return Quat::IDENTITY;
    };
    let v = vec3_cross(a, b);
    let d = vec3_dot(a, b);
    if d < -0.9999 {
        if vec3_length_sq(v) <= EPS_SQ {
            return quat_from_rotation_arc_with_fallback(a, b, Some(fallback));
        }
        return quat_from_axis_angle(v, atan2(vec3_length(v), d));
    }
    quat_normalize(Quat::from_xyzw(v.x, v.y, v.z, 1.0 + d))
}

// Both normals must be perpendicular to the unit rotation axis.
fn align_plane(axis: Vec3, joint_normal: Vec3, ref_normal: Vec3) -> Quat {
    if vec3_length_sq(ref_normal) <= EPS_SQ || vec3_length_sq(joint_normal) <= EPS_SQ {
        return Quat::IDENTITY;
    }
    let sine = vec3_dot(axis, vec3_cross(joint_normal, ref_normal));
    let cosine = vec3_dot(joint_normal, ref_normal);
    quat_from_axis_angle(axis, atan2(sine, cosine))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{CoordSystem, SkeletonBuilder, Transform};

    pub(crate) fn rig(bones: &[(Option<u16>, Vec3)]) -> Skeleton {
        let mut b = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
        for &(parent, translation) in bones {
            b.add_bone(parent, Transform::from_translation(translation));
        }
        b.build().unwrap().0
    }

    pub(crate) fn chain(axis: Vec3) -> Skeleton {
        rig(&[(None, Vec3::ZERO), (Some(0), axis), (Some(1), axis)])
    }

    #[test]
    fn rigid_inverse_accepts_reflections_and_falls_back_for_distortion() {
        let rotation = quat_from_axis_angle(Vec3::new(0.1, 0.8, 0.5), 0.8);
        for sign in [-1.0, 1.0] {
            let m = Affine3A::from_scale_rotation_translation(
                Vec3::new(sign, 1.0, 1.0),
                rotation,
                Vec3::new(-0.5, 0.25, 1.0),
            );
            let inv = try_invert_affine_fast(m).unwrap();
            assert_eq!(inv.matrix3, m.matrix3.transpose());
            let p = Vec3::new(0.5, -0.2, 0.3);
            assert!(norm(point(inv, point(m, p)) - p) < EPS);
        }
        let mut shear = Affine3A::IDENTITY;
        shear.matrix3.y_axis.x = 2.0 * EPS;
        for m in [
            shear,
            Affine3A::from_scale(Vec3::new(2.0, -1.0, 0.5)),
            Affine3A::ZERO,
            Affine3A::from_translation(Vec3::NAN),
            Affine3A::from_scale(Vec3::splat(f32::MAX)),
        ] {
            assert_eq!(try_invert_affine_fast(m), try_invert_affine(m));
            assert_eq!(is_invertible_affine(m), try_invert_affine(m).is_some());
        }
    }

    #[test]
    fn invertibility_requires_finite_inverse_translation_and_columns() {
        let m = Affine3A::from_scale_rotation_translation(
            Vec3::new(0.5, 1., 1.),
            Quat::IDENTITY,
            Vec3::X * f32::MAX,
        );
        assert!(!is_invertible_affine(m));
        // Well-conditioned extreme scale with normal f32 inverse entries succeeds via wide path,
        // while scale whose inverse overflows f32::MAX (or flushes subnormal) is rejected.
        let m_ok = Affine3A::from_scale(Vec3::new(1e20, 1e20, 1e-10));
        assert!(is_invertible_affine(m_ok));
        let m_overflow = Affine3A::from_scale(Vec3::new(1e20, 1e20, 1e-39));
        assert!(!is_invertible_affine(m_overflow));
    }

    #[track_caller]
    pub(crate) fn near(actual: Vec3, expected: Vec3) {
        assert!(
            vec3_length(actual - expected) < 1e-4,
            "{actual:?} vs {expected:?}"
        );
    }
}
