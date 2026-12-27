//! Unified angular joint limits shared by FABRIK, CCD, and Spring Bone solvers.
//!
//! Unifies VRM 1.0 (`VRMC_springBone_limit-1.0`: Cone, Hinge, Spherical with normative
//! singularities) and `KawaiiPhysics` (asymmetric Hinge, 4-quadrant EllipticalCone using
//! Eberly's `f64` convex Newton solver) plus full Swing-Twist decomposition limits.

use core::f32::consts::{FRAC_PI_2, PI};
use glam::{Quat, Vec3};

use crate::math::{
    EPS, EPS_SQ, abs, atan2, clamp, quat_abs, quat_from_axis_angle,
    quat_from_rotation_arc_with_fallback, quat_mul, quat_mul_vec3, quat_normalize, sin_cos, sqrt,
    sqrt_f64, swing_twist_decompose, vec3_dot, vec3_normalize_checked, vec3_normalize_or,
};
use crate::skeleton::{Handedness, Radians};

/// Swing constraint component used inside [`JointLimit::SwingTwist`].
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SwingLimit {
    /// Leave swing unrestricted while still applying twist bounds.
    None,
    /// Circular cone half-angle in `[0, PI]`.
    Cone {
        /// Maximum deviation from +Y in radians.
        max_angle: Radians,
    },
    /// 4-quadrant asymmetric elliptical cone around canonical `+Y` axis
    /// (angles in `[0, PI]`, X-axis swing `[-min_x, +max_x]`, Z-axis swing `[-min_z, +max_z]`).
    EllipticalCone {
        /// Magnitude of negative swing about X in radians.
        min_x: Radians,
        /// Magnitude of positive swing about X in radians.
        max_x: Radians,
        /// Magnitude of negative swing about Z in radians.
        min_z: Radians,
        /// Magnitude of positive swing about Z in radians.
        max_z: Radians,
    },
}

/// Unified joint angular limit (zero `dyn Trait`, zero heap allocations).
///
/// All limit shapes operate in a canonical limitation frame where `+Y` is the rest forward
/// direction, rotated by `local_frame` relative to the bone's rest axis frame.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum JointLimit {
    /// Allow unrestricted motion on every axis.
    #[default]
    None,
    /// Circular cone around `+Y` with half-angle `max_angle` in `[0, PI]`.
    Cone {
        /// Maximum deviation from +Y in radians.
        max_angle: Radians,
        /// Unit quaternion orienting the limit relative to the aligned rest axis.
        local_frame: Quat,
    },
    /// 1-DOF hinge rotating about local `+X` (motion in YZ plane), with signed angle bounds
    /// `[min_angle, max_angle]` in `[-PI, PI]`.
    Hinge {
        /// Lower signed rotation about the hinge axis in radians.
        min_angle: Radians,
        /// Upper signed rotation about the hinge axis in radians.
        max_angle: Radians,
        /// Unit quaternion orienting the limit relative to the aligned rest axis.
        local_frame: Quat,
    },
    /// 4-quadrant asymmetric elliptical cone (KawaiiPhysics PerAxis + Eberly f64 Newton solver).
    EllipticalCone {
        /// Magnitude of negative swing about X in radians.
        min_x: Radians,
        /// Magnitude of positive swing about X in radians.
        max_x: Radians,
        /// Magnitude of negative swing about Z in radians.
        min_z: Radians,
        /// Magnitude of positive swing about Z in radians.
        max_z: Radians,
        /// Unit quaternion orienting the limit relative to the aligned rest axis.
        local_frame: Quat,
    },
    /// VRM 1.0 `VRMC_springBone_limit` Spherical limit: `pitch` in `[0, PI]` about X,
    /// `yaw` in `[0, PI/2]` about Z.
    Spherical {
        /// Symmetric pitch bound about X, up to π radians.
        max_pitch: Radians,
        /// Symmetric yaw bound about Z, up to π/2 radians.
        max_yaw: Radians,
        /// Unit quaternion orienting the limit relative to the aligned rest axis.
        local_frame: Quat,
    },
    /// Combined Swing + Twist limit for multi-joint IK chains (FABRIK / CCD).
    SwingTwist {
        /// Directional bound on the rotated +Y axis.
        swing: SwingLimit,
        /// Minimum signed twist about +Y in radians.
        min_twist: Radians,
        /// Maximum signed twist about +Y in radians.
        max_twist: Radians,
        /// Unit quaternion orienting the limit relative to the aligned rest axis.
        local_frame: Quat,
    },
}

impl JointLimit {
    /// Whether both swing and twist are unrestricted by this variant.
    #[inline]
    pub fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    // Twist can remain free even when a limit fixes the forward direction.
    pub(crate) fn locks_direction(&self) -> bool {
        match *self {
            Self::Hinge {
                min_angle,
                max_angle,
                ..
            } => min_angle == max_angle,
            Self::Cone { max_angle, .. }
            | Self::SwingTwist {
                swing: SwingLimit::Cone { max_angle },
                ..
            } => max_angle.get() <= 0.,
            Self::Spherical {
                max_pitch, max_yaw, ..
            } => max_pitch.get() <= 0. && max_yaw.get() <= 0.,
            Self::EllipticalCone {
                min_x,
                max_x,
                min_z,
                max_z,
                ..
            }
            | Self::SwingTwist {
                swing:
                    SwingLimit::EllipticalCone {
                        min_x,
                        max_x,
                        min_z,
                        max_z,
                    },
                ..
            } => [min_x, max_x, min_z, max_z].iter().all(|a| a.get() == 0.0),
            _ => false,
        }
    }

    /// Normalized limit orientation, with identity for [`Self::None`] or a degenerate frame.
    #[inline]
    pub fn local_frame(&self) -> Quat {
        match *self {
            Self::None => Quat::IDENTITY,
            Self::Cone { local_frame, .. }
            | Self::Hinge { local_frame, .. }
            | Self::EllipticalCone { local_frame, .. }
            | Self::Spherical { local_frame, .. }
            | Self::SwingTwist { local_frame, .. } => quat_normalize(local_frame),
        }
    }

    /// Builds the normative VRM 1.0 alignment rotation from canonical `+Y` to `bone_axis`.
    /// When `bone_axis == -Y`, uses 180 degrees around `+X` (`Quat::from_xyzw(1, 0, 0, 0)`).
    #[inline]
    pub fn canonical_axis_rotation(bone_axis: Vec3) -> Quat {
        quat_from_rotation_arc_with_fallback(Vec3::Y, bone_axis, Some(Vec3::X))
    }

    /// Clamps a unit direction expressed in the bone's rest frame (where `bone_axis` is forward)
    /// against this limit, returning the clamped unit direction in the same frame.
    pub fn clamp_direction(
        &self,
        dir_in_rest: Vec3,
        bone_axis: Vec3,
        handedness: Handedness,
    ) -> Vec3 {
        let Some(unit_dir) = vec3_normalize_checked(dir_in_rest) else {
            return vec3_normalize_or(bone_axis, Vec3::Y);
        };
        if self.is_none() {
            return unit_dir;
        }
        let frame = quat_mul(Self::canonical_axis_rotation(bone_axis), self.local_frame());
        let local = quat_mul_vec3(frame.conjugate(), unit_dir);
        let clamped_local = match *self {
            Self::None => local,
            Self::Cone { max_angle, .. } => clamp_cone_local(local, max_angle.get()),
            Self::Hinge {
                min_angle,
                max_angle,
                ..
            } => clamp_hinge_local(local, min_angle.get(), max_angle.get(), handedness),
            Self::EllipticalCone {
                min_x,
                max_x,
                min_z,
                max_z,
                ..
            } => clamp_elliptical_local(
                local,
                min_x.get(),
                max_x.get(),
                min_z.get(),
                max_z.get(),
                handedness,
            ),
            Self::Spherical {
                max_pitch, max_yaw, ..
            } => clamp_spherical_local(local, max_pitch.get(), max_yaw.get()),
            Self::SwingTwist { swing, .. } => match swing {
                SwingLimit::None => local,
                SwingLimit::Cone { max_angle } => clamp_cone_local(local, max_angle.get()),
                SwingLimit::EllipticalCone {
                    min_x,
                    max_x,
                    min_z,
                    max_z,
                } => clamp_elliptical_local(
                    local,
                    min_x.get(),
                    max_x.get(),
                    min_z.get(),
                    max_z.get(),
                    handedness,
                ),
            },
        };
        vec3_normalize_or(quat_mul_vec3(frame, clamped_local), unit_dir)
    }

    /// Clamps a full relative local rotation `delta` (relative to the bone's rest rotation)
    /// against both swing and twist components.
    pub fn clamp_rotation(
        &self,
        delta_in_rest: Quat,
        bone_axis: Vec3,
        handedness: Handedness,
    ) -> Quat {
        let delta = quat_abs(quat_normalize(delta_in_rest));
        if self.is_none() {
            return delta;
        }
        let unit_axis = vec3_normalize_or(bone_axis, Vec3::Y);
        if let Self::Hinge {
            min_angle,
            max_angle,
            ..
        } = *self
        {
            // At -Y the direction alone cannot distinguish an X half-turn
            // from a Z half-turn. Rebuild the rotation about the hinge itself.
            let alignment = Self::canonical_axis_rotation(unit_axis);
            let local = self.local_frame();
            let frame = quat_mul(alignment, local);
            let dir = quat_mul_vec3(frame.conjugate(), quat_mul_vec3(delta, unit_axis));
            let angle = hinge_angle(dir, min_angle.get(), max_angle.get(), handedness);
            // Pure roll changes the hinge axis but leaves its zero direction
            // intact. Preserve the direct axis-angle path and its rounding.
            if local.x == 0.0 && local.z == 0.0 {
                return quat_from_axis_angle(quat_mul_vec3(frame, Vec3::X), angle);
            }
            // A tilted frame also defines a new zero direction.
            let bend = quat_from_axis_angle(Vec3::X, angle);
            return quat_normalize(quat_mul(quat_mul(frame, bend), alignment.conjugate()));
        }
        let (swing, twist) = swing_twist_decompose(delta, unit_axis);

        let cur_dir = quat_mul_vec3(swing, unit_axis);
        let clamped_dir = self.clamp_direction(cur_dir, unit_axis, handedness);
        // Preserve untouched swing verbatim to eliminate tiny-angle reconstruction drift.
        let clamped_swing = if crate::math::vec3_length_sq(clamped_dir - cur_dir) <= EPS_SQ {
            swing
        } else {
            quat_from_rotation_arc_with_fallback(unit_axis, clamped_dir, Some(Vec3::X))
        };

        // At a pure half-turn the swing plane already encodes every observable
        // degree of freedom. A minimum twist here would accumulate on every pass.
        if matches!(self, Self::SwingTwist { .. }) && abs(clamped_swing.w) <= EPS {
            return clamped_swing;
        }
        let clamped_twist = match *self {
            Self::SwingTwist {
                min_twist,
                max_twist,
                ..
            } => clamp_twist_about_axis(
                twist,
                unit_axis,
                min_twist.get(),
                max_twist.get(),
                handedness,
            ),
            _ => twist,
        };
        quat_normalize(quat_mul(clamped_swing, clamped_twist))
    }
}

/// VRM 1.0 ConeLimit in canonical `+Y` frame (`-Y` singularity resolves to `+Z`).
#[inline]
fn clamp_cone_local(dir: Vec3, max_angle: f32) -> Vec3 {
    let angle = clamp(max_angle, 0.0, PI);
    let d = vec3_normalize_or(dir, Vec3::Y);
    let horiz_sq = d.x * d.x + d.z * d.z;
    let horizontal = sqrt(horiz_sq);
    if angle >= PI || atan2(horizontal, d.y) <= angle {
        return d;
    }
    if angle == 0.0 {
        return Vec3::Y;
    }
    let (sin_a, cos_a) = sin_cos(angle);
    if horiz_sq <= EPS_SQ {
        // Normative VRM 1.0 singularity (-Y -> +Z boundary).
        return Vec3::new(0.0, cos_a, sin_a);
    }
    let scale = sin_a / horizontal;
    Vec3::new(d.x * scale, cos_a, d.z * scale)
}

/// Unified symmetric/asymmetric 1-DOF Hinge in canonical `+Y` frame, rotating about `+X` (YZ plane).
#[inline]
fn clamp_hinge_local(dir: Vec3, min_angle: f32, max_angle: f32, handedness: Handedness) -> Vec3 {
    let (s, c) = sin_cos(hinge_angle(dir, min_angle, max_angle, handedness));
    Vec3::new(0.0, c, s)
}

fn hinge_angle(dir: Vec3, min_angle: f32, max_angle: f32, handedness: Handedness) -> f32 {
    let sign = handedness.sign();
    let (lo, hi) = if min_angle <= max_angle {
        (clamp(min_angle, -PI, PI), clamp(max_angle, -PI, PI))
    } else {
        (clamp(max_angle, -PI, PI), clamp(min_angle, -PI, PI))
    };
    let proj_sq = dir.y * dir.y + dir.z * dir.z;
    if proj_sq <= EPS_SQ {
        // Normative VRM 1.0 ±X singularity -> +Y clamped to [lo, hi].
        return clamp(0.0, lo, hi) * sign;
    }
    // Signed angle in YZ plane: angle = atan2(z, y) * sign.
    let angle = atan2(dir.z, dir.y) * sign;
    (if dir.y < 0.0
        && abs(dir.z) <= EPS * sqrt(proj_sq)
        && !(lo..=hi).contains(&angle)
        && abs(circular_distance(angle, lo) - circular_distance(angle, hi)) <= EPS
    {
        // Equidistant at -Y: choose the canonical +Z side in either convention.
        if sign > 0.0 { hi } else { lo }
    } else {
        clamp_circular_interval(angle, lo, hi)
    }) * sign
}

/// Clamps `angle` in `[-PI, PI]` to the nearest boundary of `[lo, hi]` along the circle.
#[inline]
fn clamp_circular_interval(angle: f32, lo: f32, hi: f32) -> f32 {
    if angle >= lo && angle <= hi {
        return angle;
    }
    let d_lo = circular_distance(angle, lo);
    let d_hi = circular_distance(angle, hi);
    if d_lo <= d_hi { lo } else { hi }
}

#[inline]
fn circular_distance(a: f32, b: f32) -> f32 {
    let mut d = abs(a - b);
    if d > PI {
        d = 2.0 * PI - d;
    }
    d
}

/// VRM 1.0 `VRMC_springBone_limit` Spherical limit (`pitch` in `[0, PI]`, `yaw` in `[0, PI/2]`).
#[inline]
fn clamp_spherical_local(dir: Vec3, max_pitch: f32, max_yaw: f32) -> Vec3 {
    let d = vec3_normalize_or(dir, Vec3::Y);
    let lim_pitch = clamp(max_pitch, 0.0, PI);
    let lim_yaw = clamp(max_yaw, 0.0, FRAC_PI_2);

    let yz_sq = d.y * d.y + d.z * d.z;
    let pitch = if d.y < 0.0 && d.x * d.x + d.z * d.z <= EPS_SQ {
        PI
    } else if yz_sq <= EPS_SQ {
        0.0
    } else {
        atan2(d.z, d.y)
    };
    let yaw = atan2(d.x, sqrt(yz_sq));

    let cp = clamp(pitch, -lim_pitch, lim_pitch);
    let cy = clamp(yaw, -lim_yaw, lim_yaw);
    let (sp, cosp) = sin_cos(cp);
    let (sy, cosy) = sin_cos(cy);
    Vec3::new(sy, cosy * cosp, cosy * sp)
}

/// 4-quadrant asymmetric elliptical cone around `+Y` using Eberly's `f64` convex Newton solver.
fn clamp_elliptical_local(
    dir: Vec3,
    min_x: f32,
    max_x: f32,
    min_z: f32,
    max_z: f32,
    handedness: Handedness,
) -> Vec3 {
    let d = vec3_normalize_or(dir, Vec3::Y);
    let min_x = clamp(abs(min_x), 0.0, PI);
    let max_x = clamp(abs(max_x), 0.0, PI);
    let min_z = clamp(abs(min_z), 0.0, PI);
    let max_z = clamp(abs(max_z), 0.0, PI);

    // Degenerate 1-DOF hinge fast-paths.
    if min_z <= EPS && max_z <= EPS {
        return clamp_hinge_local(d, -min_x, max_x, handedness);
    }
    if min_x <= EPS && max_x <= EPS {
        // Rotate 90 deg so XY plane maps to YZ plane, hinge-clamp, rotate back.
        let rotated = Vec3::new(d.z, d.y, -d.x);
        let c = clamp_hinge_local(rotated, -min_z, max_z, handedness);
        return Vec3::new(-c.z, c.y, c.x);
    }

    // Decompose swing angle vector `(ax, az)` in tangent plane of +Y:
    // rotation about +X moves +Y toward +Z; rotation about +Z moves +Y toward -X.
    let horiz_sq = d.x * d.x + d.z * d.z;
    let theta = atan2(sqrt(horiz_sq), d.y);
    if theta <= EPS {
        return d;
    }
    let (ax, az) = if horiz_sq <= EPS_SQ {
        // Antiparallel (-Y): pick widest allowed axis deterministically.
        if max_x >= min_x && max_x >= max_z && max_x >= min_z {
            (PI, 0.0)
        } else if min_x >= max_z && min_x >= min_z {
            (-PI, 0.0)
        } else if max_z >= min_z {
            (0.0, PI)
        } else {
            (0.0, -PI)
        }
    } else {
        let inv_h = theta / sqrt(horiz_sq);
        // `ax` corresponds to tilt toward +Z (rotation about X), `az` toward -X (rotation about Z).
        (
            d.z * inv_h * handedness.sign(),
            -d.x * inv_h * handedness.sign(),
        )
    };

    let ext_x = if ax >= 0.0 { max_x } else { min_x };
    let ext_z = if az >= 0.0 { max_z } else { min_z };

    if ext_x <= EPS && ext_z <= EPS {
        return Vec3::Y;
    }
    let (cx, cz) = if ext_x <= EPS {
        (0.0, clamp(az, -ext_z, ext_z))
    } else if ext_z <= EPS {
        (clamp(ax, -ext_x, ext_x), 0.0)
    } else {
        let nx = ax / ext_x;
        let nz = az / ext_z;
        if nx * nx + nz * nz <= 1.0 {
            return d;
        }
        let (px, pz) = closest_point_on_ellipse_f64(
            ext_x as f64,
            ext_z as f64,
            abs(ax) as f64,
            abs(az) as f64,
        );
        (
            if ax < 0.0 { -(px as f32) } else { px as f32 },
            if az < 0.0 { -(pz as f32) } else { pz as f32 },
        )
    };

    // Reconstruct unit direction from clamped tangent angles `(cx, cz)`.
    let new_theta = sqrt(cx * cx + cz * cz);
    if new_theta <= EPS {
        return Vec3::Y;
    }
    let (s, c) = sin_cos(clamp(new_theta, 0.0, PI));
    let scale = s / new_theta;
    let dz = cx * scale * handedness.sign();
    let dx = -cz * scale * handedness.sign();
    vec3_normalize_or(Vec3::new(dx, c, dz), Vec3::Y)
}

/// Eberly's convex Newton root-finder in `f64` for exact closest point on first-quadrant
/// ellipse `(x / e0)^2 + (y / e1)^2 = 1` from `(y0, y1) >= (0, 0)` outside the ellipse.
fn closest_point_on_ellipse_f64(e0: f64, e1: f64, y0: f64, y1: f64) -> (f64, f64) {
    // Normalize so a >= b > 0 by swapping if needed.
    if e0 < e1 {
        let (q1, q0) = closest_point_on_ellipse_sorted(e1, e0, y1, y0);
        return (q0, q1);
    }
    closest_point_on_ellipse_sorted(e0, e1, y0, y1)
}

fn closest_point_on_ellipse_sorted(e0: f64, e1: f64, y0: f64, y1: f64) -> (f64, f64) {
    let z0 = y0 / e0;
    let z1 = y1 / e1;
    let g = z0 * z0 + z1 * z1 - 1.0;
    if g <= 0.0 {
        return (y0, y1);
    }
    // F(t) = sum((ei*yi / (t+ei²))²) - 1 decreases monotonically.
    // At lo one term reaches one (or t=0), at hi both denominators
    // are at least the length of the numerator vector.
    let (a, b) = (e0 * e0, e1 * e1);
    let (u, v) = (e0 * y0, e1 * y1);
    let mut lo = (u - a).max(v - b).max(0.0);
    let mut hi = sqrt_f64(u * u + v * v);
    let mut t = lo;
    let mut previous = f64::INFINITY;
    for _ in 0..64 {
        let (p, q) = (u / (t + a), v / (t + b));
        let f = p * p + q * q - 1.0;
        if f.abs() <= 1e-14 {
            break;
        }
        if f > 0.0 {
            lo = t;
        } else {
            hi = t;
        }
        let next = t + f / (2.0 * (p * p / (t + a) + q * q / (t + b)));
        t = if lo < next && next < hi && f.abs() < previous * 0.75 {
            next
        } else {
            (lo + hi) * 0.5
        };
        previous = f.abs();
    }
    let (p, q) = (u / (t + a), v / (t + b));
    let residual = p * p + q * q;
    let scale = if residual > 1.0 {
        (1.0 - f64::EPSILON) / sqrt_f64(residual)
    } else {
        1.0
    };
    (e0 * p * scale, e1 * q * scale)
}

#[inline]
fn clamp_twist_about_axis(
    twist: Quat,
    unit_axis: Vec3,
    min_twist: f32,
    max_twist: f32,
    handedness: Handedness,
) -> Quat {
    let sign = handedness.sign();
    let (lo, hi) = if min_twist <= max_twist {
        (clamp(min_twist, -PI, PI), clamp(max_twist, -PI, PI))
    } else {
        (clamp(max_twist, -PI, PI), clamp(min_twist, -PI, PI))
    };
    let t = quat_abs(quat_normalize(twist));
    let v = Vec3::new(t.x, t.y, t.z);
    let proj = vec3_dot(v, unit_axis);
    let angle = 2.0 * atan2(proj, t.w) * sign;
    let clamped = clamp_circular_interval(angle, lo, hi) * sign;
    quat_from_axis_angle(unit_axis, clamped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{cos, sin, vec3_length};

    #[test]
    fn rotated_hinge_direction_and_rotation_share_zero_and_axis() {
        let axis = crate::math::vec3_normalize(Vec3::new(1., 2., -1.));
        let hinge = JointLimit::Hinge {
            min_angle: Radians(-0.3),
            max_angle: Radians(1.1),
            local_frame: quat_from_axis_angle(Vec3::new(1., 2., 3.), 0.8),
        };
        for hand in [Handedness::RightHanded, Handedness::LeftHanded] {
            for angle in [-1.7, 0., 0.6, 2.] {
                let q = quat_from_axis_angle(Vec3::Z, angle);
                let clamped = hinge.clamp_rotation(q, axis, hand);
                let dir = hinge.clamp_direction(quat_mul_vec3(q, axis), axis, hand);
                assert!(crate::math::vec3_length(quat_mul_vec3(clamped, axis) - dir) < 2e-6);
                assert!(
                    crate::math::quat_angle_between(
                        clamped,
                        hinge.clamp_rotation(clamped, axis, hand)
                    ) < 2e-6
                );
            }
        }
    }

    #[test]
    fn eccentric_ellipse_projection_is_feasible_closest_and_idempotent() {
        let (x, y) = closest_point_on_ellipse_f64(1.0, 0.001, 0.5, 1.0);
        assert!((x * x + (y / 0.001).powi(2) - 1.0).abs() < 1e-12);
        assert!((x * (1.0 - y) - y * 1e6 * (0.5 - x)).abs() < 1e-9);
        let (a, b) = closest_point_on_ellipse_f64(1.0, 0.001, x, y);
        assert!((a - x).abs() + (b - y).abs() < 1e-12);
    }

    #[test]
    fn hinge_ties_prefer_positive_z_but_keep_the_closest_boundary() {
        for hand in [Handedness::RightHanded, Handedness::LeftHanded] {
            let hinge = |min, max| {
                JointLimit::Hinge {
                    min_angle: Radians::from_degrees(min),
                    max_angle: Radians::from_degrees(max),
                    local_frame: Quat::IDENTITY,
                }
                .clamp_direction(Vec3::NEG_Y, Vec3::Y, hand)
            };
            assert!((hinge(-45.0, 45.0).z - core::f32::consts::FRAC_1_SQRT_2).abs() < EPS);
            assert!(hinge(-60.0, 45.0).z * hand.sign() < -0.86);
            assert!(hinge(-45.0, 60.0).z * hand.sign() > 0.86);
        }
    }

    #[test]
    fn spherical_keeps_resolvable_projection_signs() {
        let clamp = |d| clamp_spherical_local(d, FRAC_PI_2, FRAC_PI_2);
        assert!(clamp(Vec3::new(0.0, -1.0, -0.001)).z < -0.999);
        for x in [-1.0, 1.0] {
            assert!(clamp(Vec3::new(x, 0.0, -0.001)).z < -0.00099);
        }
    }

    #[test]
    fn minimum_twist_does_not_accumulate_on_half_turn_swing() {
        let limit = JointLimit::SwingTwist {
            swing: SwingLimit::None,
            min_twist: Radians::from_degrees(30.0),
            max_twist: Radians::from_degrees(60.0),
            local_frame: Quat::IDENTITY,
        };
        let apply = |q| limit.clamp_rotation(q, Vec3::Y, Handedness::RightHanded);
        let first = apply(Quat::from_xyzw(1.0, 0.0, 0.0, 0.0));
        assert_eq!(apply(first), first);
    }

    #[test]
    fn small_cones_respect_angles_that_round_cosine_to_one() {
        for angle in [0.0002, 0.0003] {
            for d in [Vec3::Z, Vec3::Y + Vec3::Z * 0.00034] {
                let clamped = clamp_cone_local(d, angle);
                assert!((atan2(clamped.z, clamped.y) - angle).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn cone_limit_respects_vrm_normative_singularity() {
        let limit = JointLimit::Cone {
            max_angle: Radians::from_degrees(30.0),
            local_frame: Quat::IDENTITY,
        };
        let clamped = limit.clamp_direction(Vec3::NEG_Y, Vec3::Y, Handedness::RightHanded);
        assert!((clamped.z - sin(30.0_f32.to_radians())).abs() < 1e-5);
        assert!((clamped.y - cos(30.0_f32.to_radians())).abs() < 1e-5);
    }

    #[test]
    fn unrestricted_hinge_rebuilds_wrong_axis_half_turn() {
        let limit = JointLimit::Hinge {
            min_angle: Radians(-PI),
            max_angle: Radians(PI),
            local_frame: Quat::IDENTITY,
        };
        let q = limit.clamp_rotation(
            Quat::from_xyzw(0., 0., 1., 0.),
            Vec3::Y,
            Handedness::RightHanded,
        );
        assert!(abs(q.x) > 0.99999 && abs(q.w) < EPS);
        assert_eq!(quat_mul_vec3(q, Vec3::X), Vec3::X);
    }

    #[test]
    fn hinge_limit_handles_asymmetric_bounds_and_handedness() {
        let limit = JointLimit::Hinge {
            min_angle: Radians::from_degrees(0.0),
            max_angle: Radians::from_degrees(120.0),
            local_frame: Quat::IDENTITY,
        };
        // Negative angle in RH should clamp to 0 (+Y).
        let clamped_neg =
            limit.clamp_direction(Vec3::new(0.0, 0.7, -0.7), Vec3::Y, Handedness::RightHanded);
        assert!((clamped_neg - Vec3::Y).length() < 1e-5);

        // Positive 150 deg should clamp to 120 deg.
        let over = Vec3::new(
            0.0,
            cos(150.0_f32.to_radians()),
            sin(150.0_f32.to_radians()),
        );
        let clamped_pos = limit.clamp_direction(over, Vec3::Y, Handedness::RightHanded);
        let expected = Vec3::new(
            0.0,
            cos(120.0_f32.to_radians()),
            sin(120.0_f32.to_radians()),
        );
        assert!((clamped_pos - expected).length() < 1e-5);
    }

    #[test]
    fn elliptical_cone_projects_onto_exact_ellipse_boundary() {
        let (x, y) = closest_point_on_ellipse_f64(0.8, 0.3, 1.2, 0.9);
        let on_ellipse = (x / 0.8).powi(2) + (y / 0.3).powi(2);
        assert!((on_ellipse - 1.0).abs() < 1e-9);
        // Normal at (x,y) is proportional to (x/e0^2, y/e1^2), must align with (y0-x, y1-y).
        let nx = x / (0.8 * 0.8);
        let ny = y / (0.3 * 0.3);
        let cross = nx * (0.9 - y) - ny * (1.2 - x);
        assert!(cross.abs() < 1e-7);

        let limit = JointLimit::EllipticalCone {
            min_x: Radians::from_degrees(20.0),
            max_x: Radians::from_degrees(60.0),
            min_z: Radians::from_degrees(15.0),
            max_z: Radians::from_degrees(45.0),
            local_frame: Quat::IDENTITY,
        };
        let clamped = limit.clamp_direction(Vec3::NEG_Y, Vec3::Y, Handedness::RightHanded);
        assert!(clamped.is_finite());
        assert!((vec3_length(clamped) - 1.0).abs() < 1e-5);
    }
}
