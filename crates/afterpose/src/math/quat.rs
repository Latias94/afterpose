//! Cross-ISA bit-deterministic quaternion & SO(3) Lie algebra operations.
//!
//! Every primitive avoids platform-divergent FMA, approximate reciprocals, and SIMD
//! horizontal reduction order differences across x86_64 SSE2, x86_64+FMA, aarch64 NEON,
//! and WASM (scalar and `simd128`).

use core::f32::consts::PI;
use glam::{Quat, Vec3};

use super::affine::{
    cross_wide, vec3_cross, vec3_deadzone, vec3_dot, vec3_length, vec3_length_sq, vec3_normalize,
    vec3_normalize_checked,
};
use super::scalar::{EPS, EPS_SQ, abs, acos, atan2, clamp, sin, sin_cos, sqrt, sqrt_f64};

/// Tie-breaking threshold for near-orthogonal quaternion dot products in slerp/hemisphere alignment.
const DOT_TIE_EPS: f32 = f32::EPSILON;
// A stored scalar has no dot-product summation error. Only break ties
// close enough to zero that FTZ noise could affect the hemisphere.
const W_TIE_EPS: f32 = 1e-12;

// For a half-turn the dominant axis is well above the FTZ/DAZ range.
// Equal magnitudes prefer x, then y, then z.
#[inline]
fn dominant_component(q: Quat) -> f32 {
    if abs(q.x) >= abs(q.y) && abs(q.x) >= abs(q.z) {
        q.x
    } else if abs(q.y) >= abs(q.z) {
        q.y
    } else {
        q.z
    }
}

/// Canonicalizes by positive `w`, using a positive dominant axis near a half-turn.
#[inline]
pub fn quat_abs(q: Quat) -> Quat {
    if q.w < -W_TIE_EPS || (abs(q.w) <= W_TIE_EPS && dominant_component(q) < 0.0) {
        Quat::from_xyzw(-q.x, -q.y, -q.z, -q.w)
    } else {
        q
    }
}

/// Deterministic left-associative 4D dot product: `((x0*x1 + y0*y1) + z0*z1) + w0*w1`.
#[inline]
pub fn quat_dot(a: Quat, b: Quat) -> f32 {
    ((a.x * b.x + a.y * b.y) + a.z * b.z) + a.w * b.w
}

/// Deterministic squared norm of a quaternion.
#[inline]
pub fn quat_length_sq(q: Quat) -> f32 {
    quat_dot(q, q)
}

/// Deterministic unit normalization using left-associative norm + componentwise division.
/// Returns [`Quat::IDENTITY`] for non-finite inputs or squared norms at most [`EPS_SQ`].
#[inline]
pub fn quat_normalize(q: Quat) -> Quat {
    let len_sq = quat_length_sq(q);
    if len_sq.is_infinite() && q.is_finite() {
        let m = abs(q.x).max(abs(q.y)).max(abs(q.z)).max(abs(q.w));
        let scaled = Quat::from_xyzw(q.x / m, q.y / m, q.z / m, q.w / m);
        let len = sqrt(quat_length_sq(scaled));
        return Quat::from_xyzw(
            scaled.x / len,
            scaled.y / len,
            scaled.z / len,
            scaled.w / len,
        );
    }
    if !len_sq.is_finite() || len_sq <= EPS_SQ {
        return Quat::IDENTITY;
    }
    let len = sqrt(len_sq);
    Quat::from_xyzw(q.x / len, q.y / len, q.z / len, q.w / len)
}

/// Flushes tiny rotations within `angle_threshold` radians of identity to exact [`Quat::IDENTITY`].
#[inline]
pub fn quat_deadzone_identity(q: Quat, angle_threshold: f32) -> Quat {
    let q = quat_abs(quat_normalize(q));
    let v_len = vec3_length(Vec3::new(q.x, q.y, q.z));
    if 2.0 * atan2(v_len, q.w) < angle_threshold {
        Quat::IDENTITY
    } else {
        q
    }
}

/// Deterministic unfused Hamilton product `a * b`.
#[inline]
pub fn quat_mul(a: Quat, b: Quat) -> Quat {
    Quat::from_xyzw(
        ((a.w * b.x + a.x * b.w) + a.y * b.z) - a.z * b.y,
        ((a.w * b.y - a.x * b.z) + a.y * b.w) + a.z * b.x,
        ((a.w * b.z + a.x * b.y) - a.y * b.x) + a.z * b.w,
        ((a.w * b.w - a.x * b.x) - a.y * b.y) - a.z * b.z,
    )
}

/// Deterministic unfused active vector rotation `q * v` (avoids NEON fused `Vec3A::cross`).
#[inline]
pub fn quat_mul_vec3(q: Quat, v: Vec3) -> Vec3 {
    let u = Vec3::new(q.x, q.y, q.z);
    let t = vec3_cross(u, v) * 2.0;
    let u_cross_t = vec3_cross(u, t);
    let result = Vec3::new(
        (v.x + t.x * q.w) + u_cross_t.x,
        (v.y + t.y * q.w) + u_cross_t.y,
        (v.z + t.z * q.w) + u_cross_t.z,
    );
    if result.is_finite() {
        result
    } else {
        double_cross_wide(u, v, 2.0 * f64::from(q.w), 2.0)
    }
}

// Rotation and both Jacobians have the form v + a (r × v) + b (r × (r × v)).
#[cold]
fn double_cross_wide(r: Vec3, v: Vec3, a: f64, b: f64) -> Vec3 {
    let [r, v] = [r, v].map(|v| v.to_array().map(f64::from));
    let cross = cross_wide(r, v);
    let second = cross_wide(r, cross);
    let limit = f64::from(f32::MAX);
    Vec3::from_array(core::array::from_fn(|i| {
        (v[i] + cross[i] * a + second[i] * b).clamp(-limit, limit) as f32
    }))
}

/// Construct a unit quaternion from an axis and an angle in radians. A non-finite
/// angle or an axis that cannot be normalized yields [`Quat::IDENTITY`].
#[inline]
pub fn quat_from_axis_angle(axis: Vec3, angle: f32) -> Quat {
    if !angle.is_finite() {
        return Quat::IDENTITY;
    }
    let Some(unit_axis) = vec3_normalize_checked(axis) else {
        return Quat::IDENTITY;
    };
    let (s, c) = sin_cos(angle * 0.5);
    quat_normalize(Quat::from_xyzw(
        unit_axis.x * s,
        unit_axis.y * s,
        unit_axis.z * s,
        c,
    ))
}

/// Constructs a rotation about `unit_axis` given `cos(angle)` without `acos`/`sin_cos` calls.
/// Robust even at `cos_angle == -1.0` (180 degrees).
#[inline]
pub fn quat_from_axis_cos_angle(axis: Vec3, cos_angle: f32) -> Quat {
    let Some(unit_axis) = vec3_normalize_checked(axis) else {
        return Quat::IDENTITY;
    };
    let c = clamp(cos_angle, -1.0, 1.0);
    let half_cos = sqrt((1.0 + c) * 0.5);
    let half_sin = sqrt((1.0 - c) * 0.5);
    quat_normalize(Quat::from_xyzw(
        unit_axis.x * half_sin,
        unit_axis.y * half_sin,
        unit_axis.z * half_sin,
        half_cos,
    ))
}

/// Deterministic orthogonal unit vector perpendicular to `v` (never zero for non-zero `v`).
#[inline]
fn deterministic_orthogonal(v: Vec3) -> Vec3 {
    let v = vec3_deadzone(v, f32::MIN_POSITIVE);
    let cand = if abs(v.x) > abs(v.z) {
        Vec3::new(-v.y, v.x, 0.0)
    } else {
        Vec3::new(0.0, -v.z, v.y)
    };
    vec3_normalize(cand)
}

/// Shortest-arc rotation mapping direction `from` onto direction `to`.
/// Uses a deterministic 180-degree orthogonal axis without calling `sin_cos`.
#[inline]
pub fn quat_from_rotation_arc(from: Vec3, to: Vec3) -> Quat {
    quat_from_rotation_arc_with_fallback(from, to, None)
}

/// Shortest-arc rotation mapping direction `from` onto `to`, using `fallback_axis`
/// (projected orthogonal to `from`) when `from` and `to` are antiparallel.
///
/// Uses cross-product magnitude near parallel/antiparallel boundaries so tiny rotations
/// (e.g. `1e-3 rad`) are preserved accurately without a `0.08 deg` deadzone.
#[inline]
pub fn quat_from_rotation_arc_with_fallback(
    from: Vec3,
    to: Vec3,
    fallback_axis: Option<Vec3>,
) -> Quat {
    let (Some(a), Some(b)) = (vec3_normalize_checked(from), vec3_normalize_checked(to)) else {
        return Quat::IDENTITY;
    };
    let d = vec3_dot(a, b);
    let cross = vec3_cross(a, b);
    let cross_sq = vec3_length_sq(cross);
    if d >= 0.0 && cross_sq <= EPS_SQ {
        return Quat::IDENTITY;
    }
    if d < -0.9999 {
        // Widen before normalization. Rounding either direction first can
        // overwhelm the small difference that determines the rotation plane.
        let wide = |v: Vec3| {
            vec3_deadzone(v, f32::MIN_POSITIVE)
                .to_array()
                .map(f64::from)
        };
        let length = |[x, y, z]: [f64; 3]| sqrt_f64(x * x + y * y + z * z);
        let (u, v) = (wide(from), wide(to));
        let normal = cross_wide(u, v);
        let size = length(normal);
        let sine = (size / (length(u) * length(v))) as f32;
        if sine > EPS {
            let axis = Vec3::from_array(normal.map(|x| (x / size) as f32));
            return quat_from_axis_angle(axis, atan2(sine, d));
        }
        let axis = fallback_axis
            .and_then(|fb| {
                vec3_normalize_checked(fb)?;
                let f = wide(fb);
                let n = cross_wide(u, f);
                if length(n) <= f64::from(EPS) * length(u) * length(f) {
                    return None;
                }
                let projected = cross_wide(n, u);
                let len = length(projected);
                Some(Vec3::from_array(projected.map(|x| (x / len) as f32)))
            })
            .unwrap_or_else(|| {
                // A tiny input can become normal after division by a short length.
                let clean = vec3_deadzone(from, f32::MIN_POSITIVE);
                deterministic_orthogonal(vec3_normalize(clean))
            });
        return Quat::from_xyzw(axis.x, axis.y, axis.z, 0.0);
    }
    quat_normalize(Quat::from_xyzw(cross.x, cross.y, cross.z, 1.0 + d))
}

/// Deterministic tie-breaking sign for near-orthogonal quaternion dot products.
#[inline]
fn deterministic_hemisphere_sign(a: Quat, b: Quat, dot: f32) -> f32 {
    let key = if abs(dot) > DOT_TIE_EPS {
        dot
    } else {
        dominant_component(quat_mul(b, a.conjugate()))
    };
    if key < 0.0 { -1.0 } else { 1.0 }
}

/// Shortest-path spherical interpolation with a normalized result. `t` clamps to
/// `[0, 1]` and non-finite values select the normalized start rotation.
#[inline]
pub fn quat_slerp(from: Quat, to: Quat, t: f32) -> Quat {
    let t = clamp(t, 0.0, 1.0);
    if t <= 0.0 {
        return quat_normalize(from);
    }
    if t >= 1.0 {
        return quat_normalize(to);
    }
    let a = quat_normalize(from);
    let mut b = quat_normalize(to);
    let raw_dot = quat_dot(a, b);
    let sign = deterministic_hemisphere_sign(a, b, raw_dot);
    let mut dot = raw_dot * sign;
    if sign < 0.0 {
        b = Quat::from_xyzw(-b.x, -b.y, -b.z, -b.w);
    }
    dot = clamp(dot, -1.0, 1.0);
    if dot > 0.9995 {
        return quat_normalize(Quat::from_xyzw(
            a.x + (b.x - a.x) * t,
            a.y + (b.y - a.y) * t,
            a.z + (b.z - a.z) * t,
            a.w + (b.w - a.w) * t,
        ));
    }
    let theta = acos(dot);
    let sin_theta = sin(theta);
    if abs(sin_theta) <= EPS {
        return a;
    }
    let s0 = sin((1.0 - t) * theta) / sin_theta;
    let s1 = sin(t * theta) / sin_theta;
    quat_normalize(Quat::from_xyzw(
        a.x * s0 + b.x * s1,
        a.y * s0 + b.y * s1,
        a.z * s0 + b.z * s1,
        a.w * s0 + b.w * s1,
    ))
}

/// Hemisphere-tracking spherical interpolation (`DeadBlend` continuity).
///
/// Aligns the relative rotation `to * from^-1` to the same hemisphere as `*prev_delta`
/// and updates `*prev_delta` in place so trajectories crossing 180 degrees never snap.
#[inline]
pub fn quat_slerp_via(from: Quat, to: Quat, t: f32, prev_delta: &mut Quat) -> Quat {
    let t = clamp(t, 0.0, 1.0);
    let a = quat_normalize(from);
    let b = quat_normalize(to);
    let mut rel = quat_normalize(quat_mul(b, a.conjugate()));
    let prev = quat_normalize(*prev_delta);
    let align_dot = quat_dot(rel, prev);
    if deterministic_hemisphere_sign(prev, rel, align_dot) < 0.0 {
        rel = -rel;
    }
    if abs(align_dot) <= DOT_TIE_EPS {
        // Opposite encodings can leave different signed zeros after multiplication.
        rel = Quat::from_array(
            rel.to_array()
                .map(|x| if abs(x) < f32::MIN_POSITIVE { 0.0 } else { x }),
        );
    }
    *prev_delta = rel;

    if t <= 0.0 {
        return a;
    }
    if t >= 1.0 {
        return quat_normalize(quat_mul(rel, a));
    }

    // Interpolate rel^t = exp(t * log_full(rel)), allowing angles > PI when rel.w < 0.
    let v = Vec3::new(rel.x, rel.y, rel.z);
    let v_len = vec3_length(v);
    // At a full turn rel has lost its axis. Use the incoming sample while
    // still publishing the actual delta to callers tracking unwrapped angles.
    let (axis, half_angle) = if rel.w < 0. && v_len <= 1e-7 {
        let previous = Vec3::new(prev.x, prev.y, prev.z);
        let length = vec3_length(previous);
        if length <= 1e-7 {
            return a;
        }
        (previous / length, PI)
    } else if v_len <= 1.0e-7 {
        return a;
    } else {
        (v / v_len, atan2(v_len, rel.w))
    };
    let (s, c) = sin_cos(half_angle * t);
    let step = Quat::from_xyzw(axis.x * s, axis.y * s, axis.z * s, c);
    quat_normalize(quat_mul(step, a))
}

/// Deterministic shortest-path normalized linear interpolation.
#[inline]
pub fn quat_nlerp(from: Quat, to: Quat, t: f32) -> Quat {
    let t = clamp(t, 0.0, 1.0);
    let a = quat_normalize(from);
    let mut b = quat_normalize(to);
    let raw_dot = quat_dot(a, b);
    if deterministic_hemisphere_sign(a, b, raw_dot) < 0.0 {
        b = Quat::from_xyzw(-b.x, -b.y, -b.z, -b.w);
    }
    quat_normalize(Quat::from_xyzw(
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t,
        a.w + (b.w - a.w) * t,
    ))
}

/// Unsigned shortest angular distance in radians `[0, PI]` between two quaternions.
#[inline]
pub fn quat_angle_between(a: Quat, b: Quat) -> f32 {
    let rel = quat_abs(quat_normalize(quat_mul(
        quat_normalize(b),
        quat_normalize(a).conjugate(),
    )));
    let v_len = vec3_length(Vec3::new(rel.x, rel.y, rel.z));
    2.0 * atan2(v_len, abs(rel.w))
}

/// Precision-preserving quaternion logarithm (`half_angle * axis`) using `atan2(len, w)`.
///
/// Unlike `acos(q.w)`, `atan2` maintains full 24-bit `f32` precision for tiny rotations
/// (down to `1e-38`) and smooth behavior near `PI`.
#[inline]
pub fn quat_log(q: Quat) -> Vec3 {
    let q = quat_abs(quat_normalize(q));
    let v = Vec3::new(q.x, q.y, q.z);
    let len = vec3_length(v);
    if len < 1.0e-8 {
        v
    } else {
        let half_angle = atan2(len, q.w);
        let scale = half_angle / len;
        Vec3::new(v.x * scale, v.y * scale, v.z * scale)
    }
}

/// Quaternion exponential mapping `half_angle * axis` -> unit quaternion.
#[inline]
pub fn quat_exp(v: Vec3) -> Quat {
    let half_angle = vec3_length(v);
    if !half_angle.is_finite() {
        if !v.is_finite() {
            return Quat::IDENTITY;
        }
        // Several finite components can yield a norm beyond f32::MAX.
        let [x, y, z] = v.to_array().map(f64::from);
        let angle = sqrt_f64(x * x + y * y + z * z);
        #[cfg(feature = "libm")]
        let (s, c) = (libm::sin(angle), libm::cos(angle));
        #[cfg(all(feature = "std", not(feature = "libm")))]
        let (s, c) = angle.sin_cos();
        let [x, y, z] = [x, y, z].map(|a| (a / angle * s) as f32);
        return quat_normalize(Quat::from_xyzw(x, y, z, c as f32));
    }
    if half_angle < 1.0e-8 {
        quat_normalize(Quat::from_xyzw(v.x, v.y, v.z, 1.0))
    } else {
        let (s, c) = sin_cos(half_angle);
        let xyz = if half_angle > 1e19 {
            (v / half_angle) * s
        } else {
            v * (s / half_angle)
        };
        quat_normalize(Quat::from_xyzw(xyz.x, xyz.y, xyz.z, c))
    }
}

/// Converts a quaternion to its canonical shortest-path scaled angle-axis (`angle * axis`, in `[0, PI]`).
#[inline]
pub fn quat_to_scaled_axis(q: Quat) -> Vec3 {
    quat_log(q) * 2.0
}

/// Converts a scaled angle-axis vector (`angle * axis` in radians) to a unit quaternion.
#[inline]
pub fn quat_from_scaled_axis(v: Vec3) -> Quat {
    quat_exp(v * 0.5)
}

/// Estimate parent-frame angular velocity in rad/s from `curr` to `next` along the
/// shortest arc. A non-finite `dt` or a duration at most [`EPS_SQ`] seconds yields zero.
#[inline]
pub fn quat_differentiate_angular_velocity(next: Quat, curr: Quat, dt: f32) -> Vec3 {
    if !dt.is_finite() || dt <= EPS_SQ {
        return Vec3::ZERO;
    }
    let delta = quat_abs(quat_mul(
        quat_normalize(next),
        quat_normalize(curr).conjugate(),
    ));
    let scaled = quat_to_scaled_axis(delta);
    Vec3::new(scaled.x / dt, scaled.y / dt, scaled.z / dt)
}

/// Integrate parent-frame `vel` in rad/s over `dt` seconds. A negative step runs
/// backward. Zero or non-finite steps return the normalized current rotation.
#[inline]
pub fn quat_integrate_angular_velocity(vel: Vec3, curr: Quat, dt: f32) -> Quat {
    if !dt.is_finite() || dt == 0.0 {
        return quat_normalize(curr);
    }
    let step = quat_from_scaled_axis(vel * dt);
    quat_normalize(quat_mul(step, curr))
}

// Outside the canonical domain split off the parallel component explicitly.
// This avoids both theta^3 overflow and subtracting nearly equal vectors
// to obtain the O(1/theta) transverse response of a large rotation.
#[cold]
fn large_jacobian(r: Vec3, v: Vec3, inverse: bool) -> Vec3 {
    let [r, v] = [r, v].map(|x| x.to_array().map(f64::from));
    let theta = super::scalar::sqrt_f64(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    let axis = r.map(|x| x / theta);
    let projection = axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2];
    let cross = cross_wide(axis, v);
    let perpendicular = cross_wide(cross, axis);
    let half = theta * 0.5;
    #[cfg(feature = "libm")]
    let (s, c) = libm::sincos(half);
    #[cfg(all(feature = "std", not(feature = "libm")))]
    let (s, c) = half.sin_cos();
    let (a, b) = if inverse {
        (if s == 0.0 { 0.0 } else { half * c / s }, -half)
    } else {
        (s * c / half, s * s / half)
    };
    let max = f64::from(f32::MAX);
    Vec3::from_array(core::array::from_fn(|i| {
        (projection * axis[i] + a * perpendicular[i] + b * cross[i]).clamp(-max, max) as f32
    }))
}

/// Applies the SO(3) left Jacobian `J_l(r) * v`, mapping Lie-algebra rate `r_dot` to
/// exact spatial angular velocity `omega` for `q = exp(0.5 * r)`.
#[inline]
pub fn so3_left_jacobian(r: Vec3, v: Vec3) -> Vec3 {
    let theta_sq = vec3_length_sq(r);
    if theta_sq > PI * PI && r.is_finite() {
        return large_jacobian(r, v, false);
    }
    if !theta_sq.is_finite() || theta_sq <= EPS_SQ {
        return v;
    }
    let r_x_v = vec3_cross(r, v);
    let r_x_r_x_v = vec3_cross(r, r_x_v);
    let (a, b) = if theta_sq < 1.0e-4 {
        // Taylor expansion avoids 0/0 cancellation near theta = 0.
        let a = 0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0;
        let b = (1.0 / 6.0) - theta_sq / 120.0 + (theta_sq * theta_sq) / 5040.0;
        (a, b)
    } else {
        let theta = sqrt(theta_sq);
        let (s, c) = sin_cos(theta);
        let a = (1.0 - c) / theta_sq;
        let b = (theta - s) / (theta_sq * theta);
        (a, b)
    };
    let result = Vec3::new(
        (v.x + r_x_v.x * a) + r_x_r_x_v.x * b,
        (v.y + r_x_v.y * a) + r_x_r_x_v.y * b,
        (v.z + r_x_v.z * a) + r_x_r_x_v.z * b,
    );
    if result.is_finite() {
        result
    } else {
        double_cross_wide(r, v, f64::from(a), f64::from(b))
    }
}

/// Applies the inverse SO(3) left Jacobian `J_l(r)^-1 * omega`, mapping exact spatial
/// angular velocity `omega` to Lie-algebra coordinate derivative `r_dot` for `q = exp(0.5 * r)`.
///
/// Uses the half-angle form `1/theta^2 - cos(theta/2) / (2 * theta * sin(theta/2))`, which
/// remains nonsingular and accurate across the entire canonical domain `theta in [0, PI]`.
#[inline]
pub fn so3_left_jacobian_inv(r: Vec3, omega: Vec3) -> Vec3 {
    let theta_sq = vec3_length_sq(r);
    if theta_sq > PI * PI && r.is_finite() {
        return large_jacobian(r, omega, true);
    }
    if !theta_sq.is_finite() || theta_sq <= EPS_SQ {
        return omega;
    }
    let r_x_w = vec3_cross(r, omega);
    let r_x_r_x_w = vec3_cross(r, r_x_w);
    let b = if theta_sq < 1.0e-4 {
        (1.0 / 12.0) + theta_sq / 720.0 + (theta_sq * theta_sq) / 30240.0
    } else {
        let theta = sqrt(theta_sq);
        let (sh, ch) = sin_cos(theta * 0.5);
        if abs(sh) <= EPS {
            1.0 / (theta * theta)
        } else {
            1.0 / (theta * theta) - ch / (2.0 * theta * sh)
        }
    };
    let result = Vec3::new(
        (omega.x - r_x_w.x * 0.5) + r_x_r_x_w.x * b,
        (omega.y - r_x_w.y * 0.5) + r_x_r_x_w.y * b,
        (omega.z - r_x_w.z * 0.5) + r_x_r_x_w.z * b,
    );
    if result.is_finite() {
        result
    } else {
        double_cross_wide(r, omega, -0.5, f64::from(b))
    }
}

/// Decomposes `q` into `(swing, twist)` such that `q == quat_mul(swing, twist)` and `twist`
/// rotates purely around `axis`.
///
/// At the 180-degree pure-swing singularity (`q.w == 0` and `q.xyz ⊥ axis`), the projected
/// twist quaternion has zero norm; this function deterministically falls back to
/// `(quat_normalize(q), Quat::IDENTITY)` with zero NaN.
#[inline]
pub fn swing_twist_decompose(q: Quat, axis: Vec3) -> (Quat, Quat) {
    let q = quat_abs(quat_normalize(q));
    let Some(unit_axis) = vec3_normalize_checked(axis) else {
        return (q, Quat::IDENTITY);
    };
    let v = Vec3::new(q.x, q.y, q.z);
    let proj = unit_axis * vec3_dot(v, unit_axis);
    let twist_raw = Quat::from_xyzw(proj.x, proj.y, proj.z, q.w);
    let twist_len_sq = quat_length_sq(twist_raw);
    if !twist_len_sq.is_finite() || twist_len_sq <= EPS_SQ {
        return (q, Quat::IDENTITY);
    }
    let twist = quat_abs(quat_normalize(twist_raw));
    let swing = quat_normalize(quat_mul(q, twist.conjugate()));
    (swing, twist)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolvable_negative_w_uses_shortest_arc() {
        let q = Quat::from_xyzw(1., 0., 0., -5e-7);
        let r = quat_to_scaled_axis(q);
        assert!(r.x < 0. && vec3_length(r) <= PI);
        assert!(quat_slerp(Quat::IDENTITY, q, 0.5).x < 0.);
    }

    #[test]
    fn full_turn_interpolation_keeps_the_incoming_axis() {
        for to in [-Quat::IDENTITY, Quat::IDENTITY] {
            for angle in [1.99 * PI, 2. * PI - 1e-6] {
                let mut prev = quat_from_axis_angle(Vec3::Y, angle);
                let mid = quat_slerp_via(Quat::IDENTITY, to, 0.5, &mut prev);
                assert!(mid.y > 0.99999 && abs(mid.w) < EPS);
                assert_eq!(prev, -Quat::IDENTITY);
            }
        }
    }

    #[test]
    fn large_jacobians_preserve_axial_and_transverse_components() {
        for theta in [1e14, 1e25] {
            let r = Vec3::X * theta;
            let v = Vec3::X + Vec3::Y;
            let w = so3_left_jacobian(r, v);
            assert_eq!(w.x, 1.);
            assert!(abs(w.y * theta - sin(theta)) < EPS);
            assert!(abs(w.z * theta - (1. - crate::math::cos(theta))) < EPS);
            assert!(vec3_length(so3_left_jacobian_inv(r, w) - v) < 1e-5);
        }
    }

    #[test]
    fn half_turn_ties_ignore_subnormals_signed_zero_and_target_sign() {
        for s in [1e-20_f32, 0.0, -0.0] {
            let a = Quat::from_xyzw(1.0, 0.0, 0.0, s);
            let b = Quat::from_xyzw(0.0, 1.0, 0.0, -s);
            let delta = quat_mul(b, a.conjugate());
            assert_eq!(quat_abs(delta).z, 1.0);
            assert_eq!(quat_abs(delta), quat_abs(-delta));
            let (mut p, mut n) = (Quat::IDENTITY, Quat::IDENTITY);
            assert_eq!(
                quat_slerp_via(a, b, 0.5, &mut p),
                quat_slerp_via(a, -b, 0.5, &mut n)
            );
            assert_eq!(
                p.to_array().map(f32::to_bits),
                n.to_array().map(f32::to_bits)
            );
            assert_eq!(p.z, 1.0);
        }
        // An alignment tie can occur away from identity and with nonzero w.
        let mut p = Quat::from_xyzw(1.0, 0.0, 0.0, 0.0);
        let mut n = p;
        let to = Quat::from_xyzw(EPS * 0.5, 0.0, 0.6, 0.8);
        assert_eq!(
            quat_slerp_via(Quat::IDENTITY, to, 0.25, &mut p),
            quat_slerp_via(Quat::IDENTITY, -to, 0.25, &mut n)
        );
        assert_eq!(p, n);
        assert!(quat_abs(Quat::from_xyzw(-0.1, -0.7, 0.7, 0.0)).y > 0.0);
        assert!(quat_abs(Quat::from_xyzw(-0.7, 0.7, 0.1, 0.0)).x > 0.0);
    }

    #[test]
    fn large_finite_rotations_and_jacobian_products() {
        let q = quat_normalize(Quat::from_xyzw(1e20, 0.0, 0.0, 0.0));
        assert_eq!(q.x, 1.0);
        let size = f32::from_bits(254 << 23);
        let v = Vec3::Y * size;
        assert_eq!(quat_mul_vec3(q, v), -v);
        let r = Vec3::X * PI;
        for f in [so3_left_jacobian, so3_left_jacobian_inv] {
            assert!((f(r, v) / size - f(r, Vec3::Y)).length() < 1e-6);
        }
    }

    #[test]
    fn collinear_fallback_is_replaced_by_a_perpendicular_axis() {
        let a = Vec3::new(1.0, 2.0, 3.0);
        let q = quat_from_rotation_arc_with_fallback(a, -a, Some(10.0 * a));
        assert!((quat_mul_vec3(q, a) + a).length() < 1e-5);
    }

    #[test]
    fn quat_normalize_and_mul_vec3_deterministic_reference_vectors() {
        // Codex P0-1 regression vector: q = (0.1, 0.3, 0.9, 0.3)
        let q = quat_normalize(Quat::from_xyzw(0.1, 0.3, 0.9, 0.3));
        assert!((quat_length_sq(q) - 1.0).abs() < 1e-6);
        // Exact left-associative scalar reference:
        let len_sq = ((0.1_f32 * 0.1 + 0.3 * 0.3) + 0.9 * 0.9) + 0.3 * 0.3;
        let len = sqrt(len_sq);
        assert_eq!(q.x.to_bits(), (0.1_f32 / len).to_bits());
        assert_eq!(q.y.to_bits(), (0.3_f32 / len).to_bits());
        assert_eq!(q.z.to_bits(), (0.9_f32 / len).to_bits());
        assert_eq!(q.w.to_bits(), (0.3_f32 / len).to_bits());

        let v = Vec3::new(1.0, 2.0, 3.0);
        let rotated = quat_mul_vec3(q, v);
        assert!((vec3_length(rotated) - vec3_length(v)).abs() < 1e-5);
    }

    #[test]
    fn quat_log_exp_roundtrip_has_no_small_angle_deadzone() {
        for &angle in &[1e-5_f32, 1e-4, 1e-3, 0.5, 2.5, PI - 1e-3] {
            let axis = vec3_normalize(Vec3::new(0.3, -0.7, 0.6));
            let q = quat_from_axis_angle(axis, angle);
            let scaled = quat_to_scaled_axis(q);
            assert!(
                (vec3_length(scaled) - angle).abs() < 1e-5,
                "angle {angle} lost precision: got {}",
                vec3_length(scaled)
            );
            let q2 = quat_from_scaled_axis(scaled);
            assert!(quat_angle_between(q, q2) < 1e-5);
        }
    }

    #[test]
    fn so3_left_jacobian_matches_codex_counterexample_and_inverts_exactly() {
        let r = Vec3::new(0.0, 0.0, PI * 0.5);
        let r_dot = Vec3::X;
        let omega = so3_left_jacobian(r, r_dot);
        let expected = Vec3::new(2.0 / PI, 2.0 / PI, 0.0);
        assert!((omega - expected).length() < 1e-6);

        let recovered = so3_left_jacobian_inv(r, omega);
        assert!((recovered - r_dot).length() < 1e-6);

        // Also check at theta == PI (nonsingular half-angle formula) and tiny theta.
        for &theta in &[1e-5_f32, 1e-3, 0.7, PI * 0.99, PI] {
            let r_test = vec3_normalize(Vec3::new(1.0, -2.0, 0.5)) * theta;
            let v_test = Vec3::new(-0.4, 1.3, 0.8);
            let w = so3_left_jacobian(r_test, v_test);
            let v_back = so3_left_jacobian_inv(r_test, w);
            assert!(
                (v_back - v_test).length() < 1e-4,
                "failed roundtrip at theta={theta}: {v_back:?} vs {v_test:?}"
            );
        }
    }

    #[test]
    fn swing_twist_handles_180_degree_pure_swing_without_nan() {
        // Pure 180-deg swing about Y when twist axis is X -> zero twist projection.
        let q = Quat::from_xyzw(0.0, 1.0, 0.0, 0.0);
        let (swing, twist) = swing_twist_decompose(q, Vec3::X);
        assert!(swing.is_finite() && twist.is_finite());
        assert_eq!(twist, Quat::IDENTITY);
        assert!(quat_angle_between(quat_mul(swing, twist), q) < 1e-5);

        // Perturbations on both sides of 180-deg remain finite and reconstruct q.
        for &eps in &[-1e-3_f32, 1e-3] {
            let qp = quat_normalize(Quat::from_xyzw(eps, 1.0, 0.0, eps));
            let (s, t) = swing_twist_decompose(qp, Vec3::X);
            assert!(s.is_finite() && t.is_finite());
            assert!(quat_angle_between(quat_mul(s, t), qp) < 1e-4);
        }
    }

    #[test]
    fn quat_slerp_via_tracks_hemisphere_across_240_degrees() {
        let q0 = Quat::IDENTITY;
        let q120 = quat_from_axis_angle(Vec3::Z, 120.0_f32.to_radians());
        let q240 = quat_from_axis_angle(Vec3::Z, 240.0_f32.to_radians());
        let mut prev = Quat::IDENTITY;
        let _ = quat_slerp_via(q0, q120, 0.5, &mut prev);
        let mid = quat_slerp_via(q0, q240, 0.5, &mut prev);
        // Should stay on the +120 deg arc rather than snapping to -60 deg!
        assert!(quat_angle_between(mid, q120) < 1e-4);
    }

    #[test]
    fn half_turn_axis_ignores_subnormal_components() {
        for y in [1., 1e-4] {
            let a = Vec3::new(f32::from_bits(0x007f_ffff), y, 0.);
            assert_eq!(
                quat_from_rotation_arc(a, -a),
                quat_from_rotation_arc(Vec3::Y, -Vec3::Y)
            );
        }
    }

    #[test]
    fn near_half_turn_keeps_the_true_plane_in_math_and_ik() {
        let a = Vec3::new(0.7, -0.6, 0.4);
        let b = -a + Vec3::new(2e-6, 1e-6, 3e-6);
        for q in [quat_from_rotation_arc(a, b), crate::ik::arc(a, b, Vec3::X)] {
            assert!(vec3_length(quat_mul_vec3(q, vec3_normalize(a)) - vec3_normalize(b)) < 1e-6);
        }
    }

    #[test]
    fn huge_exp_keeps_sine_on_the_unit_axis() {
        let diagonal = quat_exp(Vec3::splat(f32::MAX));
        assert!(diagonal.is_finite() && diagonal.x != 0.);
        assert_eq!(diagonal.x, diagonal.y);
        assert_eq!(diagonal.x, diagonal.z);
        let (s, c) = sin_cos(f32::MAX);
        assert_eq!(
            quat_exp(Vec3::X * f32::MAX),
            quat_normalize(Quat::from_xyzw(s, 0., 0., c))
        );
    }

    #[test]
    fn from_rotation_arc_antiparallel_and_zero_are_finite() {
        let q_anti = quat_from_rotation_arc(Vec3::Y, Vec3::NEG_Y);
        assert!(q_anti.is_finite());
        assert!((quat_mul_vec3(q_anti, Vec3::Y) - Vec3::NEG_Y).length() < 1e-5);

        let q_zero = quat_from_rotation_arc(Vec3::ZERO, Vec3::Y);
        assert_eq!(q_zero, Quat::IDENTITY);
    }
}
