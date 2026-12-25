//! Portable scalar, vector and rotation operations for deterministic animation.
//!
//! With `libm` or `deterministic`, scalar transcendental functions use the same software
//! backend on native and WebAssembly targets. Vector products, quaternion interpolation
//! and matrix inverses fix operation order locally, preserving the host's SIMD layout.
//!
//! Use [`vec3_normalize_checked`] when a degenerate direction must reject a solve,
//! [`vec3_normalize_or`] for an explicit fallback and [`quat_normalize`] for a rotation
//! that may safely reset to identity. Rotation vectors use radians. [`quat_log`] and
//! [`quat_exp`] use half the physical angle, while [`quat_to_scaled_axis`] and
//! [`quat_from_scaled_axis`] use the full angle.

mod affine;
mod quat;
mod scalar;

pub(crate) use affine::{dot_wide, local_axial_vector};
pub use affine::{
    extract_rotation_or_identity, mat3a_mul_vec3, try_invert_affine, try_invert_mat3a,
    vec3_angle_between, vec3_cross, vec3_deadzone, vec3_dot, vec3_length, vec3_length_sq,
    vec3_lerp, vec3_normalize, vec3_normalize_checked, vec3_normalize_or, vec3_normalize_or_zero,
};
pub use quat::{
    quat_abs, quat_angle_between, quat_deadzone_identity, quat_differentiate_angular_velocity,
    quat_dot, quat_exp, quat_from_axis_angle, quat_from_axis_cos_angle, quat_from_rotation_arc,
    quat_from_rotation_arc_with_fallback, quat_from_scaled_axis, quat_integrate_angular_velocity,
    quat_length_sq, quat_log, quat_mul, quat_mul_vec3, quat_nlerp, quat_normalize, quat_slerp,
    quat_slerp_via, quat_to_scaled_axis, so3_left_jacobian, so3_left_jacobian_inv,
    swing_twist_decompose,
};
pub use scalar::{
    DEADZONE_EPS, EPS, EPS_SQ, abs, acos, asin, atan, atan2, clamp, cos, deadzone, exp, floor, ln,
    powf, safe_div, sin, sin_cos, sqrt, sqrt_f64, tan,
};
