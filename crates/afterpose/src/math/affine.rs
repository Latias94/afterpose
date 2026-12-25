//! Vector and affine operations with explicit evaluation order.
//!
//! Cross products and inverses use scalar helpers to avoid target-dependent
//! fused multiply-add operations in SIMD backends.

use glam::{Affine3A, Mat3A, Quat, Vec3, Vec3A};

use super::quat::quat_normalize;
use super::scalar::{EPS_SQ, atan2, deadzone, sqrt};

/// Deterministic left-associative 3D dot product: `(a.x*b.x + a.y*b.y) + a.z*b.z`.
#[inline]
pub fn vec3_dot(a: Vec3, b: Vec3) -> f32 {
    (a.x * b.x + a.y * b.y) + a.z * b.z
}

/// Deterministic unfused 3D cross product (avoids NEON `vfmsq_f32` in `Vec3A::cross`).
#[inline]
pub fn vec3_cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        a.y * b.z - b.y * a.z,
        a.z * b.x - b.z * a.x,
        a.x * b.y - b.x * a.y,
    )
}

/// Squared Euclidean norm in input units squared. Large finite components may overflow.
#[inline]
pub fn vec3_length_sq(v: Vec3) -> f32 {
    vec3_dot(v, v)
}

/// Euclidean norm, rescaled on intermediate overflow. Non-finite input yields zero.
#[inline]
pub fn vec3_length(v: Vec3) -> f32 {
    let sq = vec3_length_sq(v);
    if sq.is_infinite() && v.is_finite() {
        let scale = v.abs().max_element();
        return scale * sqrt(vec3_length_sq(v / scale));
    }
    sqrt(sq)
}

/// Normalize by componentwise division. Returns `None` for non-finite input or a
/// squared length at most [`EPS_SQ`].
#[inline]
pub fn vec3_normalize_checked(v: Vec3) -> Option<Vec3> {
    let len_sq = vec3_length_sq(v);
    if len_sq.is_infinite() && v.is_finite() {
        let scaled = v / v.abs().max_element();
        return Some(scaled / sqrt(vec3_length_sq(scaled)));
    }
    if !len_sq.is_finite() || len_sq <= EPS_SQ {
        return None;
    }
    let len = sqrt(len_sq);
    Some(Vec3::new(v.x / len, v.y / len, v.z / len))
}

/// Deterministic normalization falling back to `fallback` if [`vec3_normalize_checked`] fails.
#[inline]
pub fn vec3_normalize_or(v: Vec3, fallback: Vec3) -> Vec3 {
    vec3_normalize_checked(v).unwrap_or(fallback)
}

/// Deterministic normalization falling back to [`Vec3::ZERO`] if [`vec3_normalize_checked`] fails.
#[inline]
pub fn vec3_normalize_or_zero(v: Vec3) -> Vec3 {
    vec3_normalize_checked(v).unwrap_or(Vec3::ZERO)
}

/// Deterministic normalization falling back to [`Vec3::X`] if [`vec3_normalize_checked`] fails.
#[inline]
pub fn vec3_normalize(v: Vec3) -> Vec3 {
    vec3_normalize_checked(v).unwrap_or(Vec3::X)
}

/// Deterministic unfused linear interpolation on `Vec3` with overflow-safe `f64` fallback.
#[inline]
pub fn vec3_lerp(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    #[inline]
    fn lerp_scalar(a: f32, b: f32, t: f32) -> f32 {
        let diff = b - a;
        if diff.is_finite() {
            let res = a + diff * t;
            if res.is_finite() {
                return res;
            }
        }
        (f64::from(a) + (f64::from(b) - f64::from(a)) * f64::from(t))
            .clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32
    }
    if t == 0.0 {
        return a;
    }
    if t == 1.0 {
        return b;
    }
    let (a, b, t) = if t > 0.5 { (b, a, 1.0 - t) } else { (a, b, t) };
    Vec3::new(
        lerp_scalar(a.x, b.x, t),
        lerp_scalar(a.y, b.y, t),
        lerp_scalar(a.z, b.z, t),
    )
}

/// Software deadzone applied componentwise to prevent subnormal decay drift.
#[inline]
pub fn vec3_deadzone(v: Vec3, threshold: f32) -> Vec3 {
    Vec3::new(
        deadzone(v.x, threshold),
        deadzone(v.y, threshold),
        deadzone(v.z, threshold),
    )
}

/// Unsigned angle in `[0, π]` radians. Returns zero if either direction cannot be normalized.
#[inline]
pub fn vec3_angle_between(a: Vec3, b: Vec3) -> f32 {
    let (Some(ua), Some(ub)) = (vec3_normalize_checked(a), vec3_normalize_checked(b)) else {
        return 0.0;
    };
    atan2(vec3_length(vec3_cross(ua, ub)), vec3_dot(ua, ub))
}

/// Deterministic unfused `Mat3A * Vec3`.
#[inline]
pub fn mat3a_mul_vec3(m: Mat3A, v: Vec3) -> Vec3 {
    let x = Vec3::from(m.x_axis);
    let y = Vec3::from(m.y_axis);
    let z = Vec3::from(m.z_axis);
    Vec3::new(
        (x.x * v.x + y.x * v.y) + z.x * v.z,
        (x.y * v.x + y.y * v.y) + z.y * v.z,
        (x.z * v.x + y.z * v.y) + z.z * v.z,
    )
}

/// Deterministic, non-panicking unfused 3x3 matrix inverse using scalar `vec3_cross`.
/// Rejects non-finite or nearly coplanar bases and inverses that lose accuracy
/// when rounded to normal `f32` coefficients.
#[inline]
pub fn try_invert_mat3a(m: Mat3A) -> Option<Mat3A> {
    let c0 = Vec3::from(m.x_axis);
    let c1 = Vec3::from(m.y_axis);
    let c2 = Vec3::from(m.z_axis);
    let tmp0 = vec3_cross(c1, c2);
    let tmp1 = vec3_cross(c2, c0);
    let tmp2 = vec3_cross(c0, c1);
    let det = vec3_dot(c0, tmp0);
    // Compare squared relative volume without square roots on ordinary transforms.
    let norms = [vec3_length_sq(c0), vec3_length_sq(c1), vec3_length_sq(c2)];
    // Relative volume alone misses orthogonal columns at very different scales.
    let lengths_sq = Vec3::from_array(norms);
    if !norms.iter().all(|x| (1e-6..=1e6).contains(x))
        || det * det * lengths_sq.min_element()
            <= 1e-6 * norms[0] * norms[1] * norms[2] * lengths_sq.max_element()
    {
        return invert_wide(c0, c1, c2);
    }
    let r0 = Vec3::new(tmp0.x / det, tmp0.y / det, tmp0.z / det);
    let r1 = Vec3::new(tmp1.x / det, tmp1.y / det, tmp1.z / det);
    let r2 = Vec3::new(tmp2.x / det, tmp2.y / det, tmp2.z / det);
    // Transpose rows (r0, r1, r2) into columns.
    let inv = Mat3A::from_cols(
        Vec3A::new(r0.x, r1.x, r2.x),
        Vec3A::new(r0.y, r1.y, r2.y),
        Vec3A::new(r0.z, r1.z, r2.z),
    );
    if inv.is_finite() { Some(inv) } else { None }
}

pub(super) fn cross_wide([x, y, z]: [f64; 3], [u, v, w]: [f64; 3]) -> [f64; 3] {
    [y * w - z * v, z * u - x * w, x * v - y * u]
}

pub(crate) fn dot_wide([x, y, z]: [f64; 3], [u, v, w]: [f64; 3]) -> f64 {
    x * u + y * v + z * w
}

#[cold]
fn invert_wide(a: Vec3, b: Vec3, c: Vec3) -> Option<Mat3A> {
    let [a, b, c] = [a, b, c].map(|v| v.to_array().map(f64::from));
    let rows = [cross_wide(b, c), cross_wide(c, a), cross_wide(a, b)];
    let det = dot_wide(a, rows[0]);
    let norms = [dot_wide(a, a), dot_wide(b, b), dot_wide(c, c)];
    let min = f64::from(f32::MIN_POSITIVE);
    if norms.iter().any(|&n| n < min * min) {
        return None;
    }
    let volume_sq = norms[0] * norms[1] * norms[2];
    if !det.is_finite() || det * det <= 1e-12 * volume_sq {
        return None;
    }
    // Check the same rounded inverse on IEEE and FTZ hosts. A matrix whose
    // inverse depends on subnormal coefficients cannot be used portably.
    let normal = |x: f64| {
        if x.abs() < f64::from(f32::MIN_POSITIVE) {
            0.0
        } else {
            x as f32
        }
    };
    let inv = Mat3A::from_cols_array_2d(&rows.map(|r| r.map(|x| normal(x / det)))).transpose();
    // Scale disparities can amplify rounding in only one multiplication order.
    let matrix = [a, b, c];
    let inverse = inv.to_cols_array_2d().map(|col| col.map(f64::from));
    for ([x, y, z], rhs) in [(matrix, inverse), (inverse, matrix)] {
        for (j, col) in rhs.into_iter().enumerate() {
            for i in 0..3 {
                let error = dot_wide([x[i], y[i], z[i]], col) - f64::from(i == j);
                if !error.is_finite() || error.abs() > 1e-3 {
                    return None;
                }
            }
        }
    }
    Some(inv)
}

/// Deterministic, non-panicking unfused [`Affine3A`] inverse.
/// Returns `None` if the linear 3x3 submatrix is singular or non-finite.
#[inline]
pub fn try_invert_affine(a: Affine3A) -> Option<Affine3A> {
    let inv_m3 = try_invert_mat3a(a.matrix3)?;
    let t = Vec3::from(a.translation);
    let inv_t = -mat3a_mul_vec3(inv_m3, t);
    if !inv_t.is_finite() {
        return None;
    }
    Some(Affine3A {
        matrix3: inv_m3,
        translation: Vec3A::from(inv_t),
    })
}

/// Safely extracts an orthonormal proper rotation quaternion from `m`, tolerating
/// non-uniform and negative (mirrored) scale without panicking.
///
/// Uses fast Gram-Schmidt on the first two normalized columns. Returns
/// [`Quat::IDENTITY`] if either cannot be normalized or the orthogonalized
/// second axis is unusable. The third axis is reconstructed by a cross product.
/// If the input third column normalizes and points against that cross product,
/// the first axis is flipped and the cross product recomputed. An unusable
/// third column therefore leaves the first two axes unchanged.
#[inline]
pub fn extract_rotation_or_identity(m: Mat3A) -> Quat {
    rotation_and_reflection(m).0
}

/// Pull back a world rotation axis or angular velocity through a rigid or
/// uniformly scaled frame. For an improper frame Q the inverse on axial
/// vectors is det(Q) Q^T. Extraction assigns the reflection to local X.
pub(crate) fn local_axial_vector(m: Mat3A, world: Vec3) -> Vec3 {
    let (frame, reflected) = rotation_and_reflection(m);
    let v = super::quat::quat_mul_vec3(frame.conjugate(), world);
    if reflected {
        Vec3::new(v.x, -v.y, -v.z)
    } else {
        v
    }
}

#[inline]
fn rotation_and_reflection(m: Mat3A) -> (Quat, bool) {
    let mut c0 = vec3_normalize_or_zero(Vec3::from(m.x_axis));
    let c1 = vec3_normalize_or_zero(Vec3::from(m.y_axis));
    let mut c2 = vec3_normalize_or_zero(Vec3::from(m.z_axis));
    if vec3_length_sq(c0) <= EPS_SQ || vec3_length_sq(c1) <= EPS_SQ {
        return (Quat::IDENTITY, false);
    }
    // Re-orthonormalize via deterministic Gram-Schmidt.
    let c1_orth = match vec3_normalize_checked(c1 - c0 * vec3_dot(c1, c0)) {
        Some(v) => v,
        None => return (Quat::IDENTITY, false),
    };
    let expected_c2 = vec3_cross(c0, c1_orth);
    let reflected = vec3_length_sq(c2) > EPS_SQ && vec3_dot(c2, expected_c2) < 0.0;
    if reflected {
        // Reflection detected: negate c0 so basis is right-handed proper rotation.
        c0 = -c0;
        c2 = vec3_cross(c0, c1_orth);
    } else {
        c2 = expected_c2;
    }

    // Shepperd's method on orthonormal columns (c0, c1_orth, c2).
    let m00 = c0.x;
    let m01 = c1_orth.x;
    let m02 = c2.x;
    let m10 = c0.y;
    let m11 = c1_orth.y;
    let m12 = c2.y;
    let m20 = c0.z;
    let m21 = c1_orth.z;
    let m22 = c2.z;

    let trace = (m00 + m11) + m22;
    let q = if trace > 0.0 {
        let s = sqrt(trace + 1.0) * 2.0;
        Quat::from_xyzw((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
    } else if m00 > m11 && m00 > m22 {
        let s = sqrt((1.0 + m00) - m11 - m22) * 2.0;
        Quat::from_xyzw(0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
    } else if m11 > m22 {
        let s = sqrt((1.0 + m11) - m00 - m22) * 2.0;
        Quat::from_xyzw((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
    } else {
        let s = sqrt((1.0 + m22) - m00 - m11) * 2.0;
        Quat::from_xyzw((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
    };
    (quat_normalize(q), reflected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::quat_from_axis_angle;

    #[test]
    fn anisotropic_inverse_verifies_both_products_inside_fast_range() {
        let m = Mat3A::from_cols(
            Vec3A::new(0.001, 0.0011, 0.),
            Vec3A::new(-729., 540., 0.),
            Vec3A::Z,
        );
        assert!(try_invert_mat3a(m).is_none());
        assert!(
            try_invert_affine(Affine3A {
                matrix3: m,
                translation: Vec3A::ZERO
            })
            .is_none()
        );
    }

    #[test]
    fn inverse_rejects_large_left_residual_after_rounding() {
        let m = Mat3A::from_cols(
            Vec3A::new(6e-10, 8e-10, 0.),
            Vec3A::new(-0.8, 0.6, 0.),
            Vec3A::Z,
        );
        assert!(try_invert_mat3a(m).is_none());
    }

    #[test]
    fn relative_determinant_rejects_duplicate_columns_at_any_scale() {
        let a = Vec3A::new(1.0, 2.0, 3.0);
        let singular = Mat3A::from_cols(a, a, Vec3A::new(0.4, 0.5, 0.6));
        assert_eq!(try_invert_mat3a(singular), None);
        assert_eq!(try_invert_mat3a(Mat3A::IDENTITY * f32::MAX), None);
        assert_eq!(
            try_invert_mat3a(Mat3A::IDENTITY * 1e-4),
            Some(Mat3A::IDENTITY * 1e4)
        );
        for scale in [1e-20, 1e20] {
            let inv = try_invert_mat3a(Mat3A::IDENTITY * scale).unwrap();
            assert!((inv.x_axis.x * scale - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn large_norms_lerp_endpoints_and_small_angles() {
        let a = Vec3::X * 1e20;
        assert_eq!(vec3_length(a), 1e20);
        assert_eq!(vec3_normalize_checked(a), Some(Vec3::X));
        assert_eq!(vec3_lerp(a, Vec3::ONE, 1.0), Vec3::ONE);
        assert_eq!(vec3_lerp(Vec3::ONE, a, 0.0), Vec3::ONE);
        assert!((vec3_angle_between(Vec3::Y, Vec3::Y + Vec3::X * 1e-5) - 1e-5).abs() < 1e-9);
    }

    #[test]
    fn vec3_normalize_codex_regression_vector() {
        let v = vec3_normalize(Vec3::new(1.0, 1.0, 3.0));
        let len = sqrt((1.0_f32 * 1.0 + 1.0 * 1.0) + 3.0 * 3.0);
        assert_eq!(v.z.to_bits(), (3.0_f32 / len).to_bits());
    }

    #[test]
    fn try_invert_affine_handles_regular_and_singular_matrices() {
        let q = quat_from_axis_angle(Vec3::new(0.2, 0.9, -0.3), 1.1);
        let a = Affine3A::from_scale_rotation_translation(
            Vec3::new(-2.0, 3.0, 0.5),
            q,
            Vec3::new(1.5, -2.0, 4.0),
        );
        let inv = try_invert_affine(a).expect("invertible");
        let prod = a * inv;
        let p = Vec3::new(0.7, -1.2, 3.3);
        assert!((prod.transform_point3(p) - p).length() < 1e-4);

        let singular = Affine3A::from_scale(Vec3::new(1.0, 0.0, 1.0));
        assert!(try_invert_affine(singular).is_none());
    }

    #[test]
    fn extract_rotation_handles_negative_and_nonuniform_scale() {
        let q = quat_from_axis_angle(Vec3::new(0.4, 0.8, 0.2), 0.9);
        let a = Affine3A::from_scale_rotation_translation(Vec3::new(-1.0, 3.0, 2.0), q, Vec3::ZERO);
        let extracted = extract_rotation_or_identity(a.matrix3);
        assert!(extracted.is_finite());
        assert!((crate::math::quat_length_sq(extracted) - 1.0).abs() < 1e-5);
    }
}
