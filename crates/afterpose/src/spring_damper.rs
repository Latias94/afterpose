//! Closed-form unit-mass dampers and springs. Time is in seconds, frequency in Hz,
//! and angular velocity in parent-frame radians per second. Springs return the
//! updated value and velocity. Nonpositive or nonfinite time steps preserve both.
//!
//! Use [`damper_exact_f32`] for first-order smoothing without velocity history.
//! For a critically damped response, feed both outputs of [`simple_spring_damper_exact_vec3`]
//! back into the next tick. [`general_spring_damper_exact_f32`] also accepts a moving goal.
//! Keep half-lives finite. A nonpositive half-life snaps to the goal on a valid step.

use core::f32::consts::{LN_2, TAU};
use core::ops::{Add, Mul};
use glam::{Quat, Vec3};

use crate::math::{
    DEADZONE_EPS, deadzone, exp, quat_abs, quat_deadzone_identity, quat_from_scaled_axis, quat_mul,
    quat_normalize, quat_slerp, quat_to_scaled_axis, sin_cos, so3_left_jacobian,
    so3_left_jacobian_inv, sqrt, sqrt_f64, vec3_lerp,
};

/// Converts a spring half-life to the coefficient of velocity in the ODE.
#[inline]
pub fn halflife_to_damping(halflife: f32) -> f32 {
    4.0 * LN_2 / halflife
}

/// Inverse of [`halflife_to_damping`].
#[inline]
pub fn damping_to_halflife(damping: f32) -> f32 {
    4.0 * LN_2 / damping
}

/// Converts undamped natural frequency in Hz to stiffness.
#[inline]
pub fn frequency_to_stiffness(freq: f32) -> f32 {
    let w = TAU * freq;
    w * w
}

/// Converts unit-mass stiffness to natural frequency in Hz.
#[inline]
pub fn stiffness_to_frequency(stiff: f32) -> f32 {
    sqrt(stiff) / TAU
}

#[inline]
fn valid_step(dt: f32) -> bool {
    dt > 0.0 && dt.is_finite()
}

#[inline]
fn attenuation(z: f32) -> f32 {
    if z > 40.0 { 0.0 } else { exp(-z) }
}

// Integral of exp(-rate * s) from zero to t and its endpoint value. Avoid
// cancellation on short intervals, including the free-motion limit at rate = 0.
#[inline]
pub(crate) fn decay_factors(rate: f32, t: f32) -> (f32, f32) {
    let z = rate * t;
    let e = attenuation(z);
    let integral = if z < 0.001 {
        t * (1.0 - z * (0.5 - z / 6.0))
    } else {
        (1.0 - e) / rate
    };
    (integral, e)
}

#[inline]
fn damper_weights(halflife: f32, dt: f32) -> (f32, f32) {
    if halflife <= 0.0 {
        return (0.0, 1.0);
    }
    let z = (core::f64::consts::LN_2 * (f64::from(dt) / f64::from(halflife))) as f32;
    let e = attenuation(z);
    // Keep the smaller weight directly. Its complement may round to one.
    let t = if z < 0.001 {
        z * (1.0 - z * (0.5 - z / 6.0))
    } else {
        1.0 - e
    };
    (e, t)
}

#[inline]
fn interpolate(x: f32, goal: f32, e: f32, t: f32) -> f32 {
    let (from, to, weight) = if t < e { (x, goal, t) } else { (goal, x, e) };
    (f64::from(from) + (f64::from(to) - f64::from(from)) * f64::from(weight)) as f32
}

/// Exponentially halves the scalar error every `halflife` seconds.
pub fn damper_exact_f32(x: f32, goal: f32, halflife: f32, dt: f32) -> f32 {
    if !valid_step(dt) {
        return x;
    }
    let (e, t) = damper_weights(halflife, dt);
    deadzone(interpolate(x, goal, e, t), f32::MIN_POSITIVE)
}

/// Exponential vector damping toward a fixed goal.
pub fn damper_exact_vec3(x: Vec3, goal: Vec3, halflife: f32, dt: f32) -> Vec3 {
    if !valid_step(dt) {
        return x;
    }
    let (e, t) = damper_weights(halflife, dt);
    let result = if !(goal - x).is_finite() {
        Vec3::new(
            interpolate(x.x, goal.x, e, t),
            interpolate(x.y, goal.y, e, t),
            interpolate(x.z, goal.z, e, t),
        )
    } else if t < e {
        vec3_lerp(x, goal, t)
    } else {
        vec3_lerp(goal, x, e)
    };
    crate::math::vec3_deadzone(result, f32::MIN_POSITIVE)
}

/// Exponential shortest-arc rotation damping.
pub fn damper_exact_quat(q: Quat, goal: Quat, halflife: f32, dt: f32) -> Quat {
    if !valid_step(dt) {
        return q;
    }
    let (e, t) = damper_weights(halflife, dt);
    if e == 0.0 {
        goal
    } else if t >= 1.0 {
        quat_slerp(goal, q, e)
    } else {
        quat_slerp(q, goal, t)
    }
}

// State transition matrix for (displacement, relative velocity). One set of
// coefficients serves every axis and every channel with the same half-life.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub(crate) struct SpringStep {
    xx: f32,
    xv: f32,
    vx: f32,
    vv: f32,
}

fn narrow(x: f64) -> f32 {
    x.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32
}

impl SpringStep {
    #[cfg(feature = "serde")]
    pub(crate) fn is_finite(self) -> bool {
        [self.xx, self.xv, self.vx, self.vv]
            .iter()
            .all(|x| x.is_finite())
    }

    // Compose clock segments while a cut still awaits its first velocity estimate.
    pub(crate) fn then(self, next: Self) -> Self {
        let (xx, vx) = next.apply_wide(self.xx.into(), self.vx.into());
        let (xv, vv) = next.apply_wide(self.xv.into(), self.vv.into());
        Self {
            xx: narrow(xx),
            xv: narrow(xv),
            vx: narrow(vx),
            vv: narrow(vv),
        }
    }

    const SETTLED: Self = Self {
        xx: 0.0,
        xv: 0.0,
        vx: 0.0,
        vv: 0.0,
    };

    pub(crate) fn decay(halflife: f32, dt: f32) -> Self {
        if halflife <= 0.0 {
            return Self::SETTLED;
        }
        let z = 2.0 * core::f64::consts::LN_2 * (f64::from(dt) / f64::from(halflife));
        Self::critical(z, dt)
    }

    fn critical(z: f64, dt: f32) -> Self {
        if z > 40.0 {
            return Self::SETTLED;
        }
        let z = z as f32;
        let e = exp(-z);
        Self {
            xx: (1.0 + z) * e,
            xv: dt * e,
            vx: narrow(-(f64::from(z) * f64::from(z) * f64::from(e)) / f64::from(dt)),
            vv: (1.0 - z) * e,
        }
    }

    fn general(k: f32, d: f32, dt: f32) -> Self {
        let y = d * 0.5;
        // Widen the discriminant so even very large damping cannot overflow y².
        let disc = f64::from(y) * f64::from(y) - f64::from(k);
        if disc == 0.0 {
            return Self::critical(f64::from(y) * f64::from(dt), dt);
        }
        if disc < 0.0 {
            if y * dt > 40.0 {
                return Self::SETTLED;
            }
            let w = sqrt_f64(-disc);
            let phase = w * f64::from(dt);
            let (s, c) = if phase < 1e6 {
                sin_cos((phase % core::f64::consts::TAU) as f32)
            } else {
                // A rounded TAU loses the entire phase for sufficiently many turns.
                #[cfg(feature = "libm")]
                let (s, c) = (libm::sin(phase), libm::cos(phase));
                #[cfg(all(feature = "std", not(feature = "libm")))]
                let (s, c) = phase.sin_cos();
                (s as f32, c as f32)
            };
            let e = exp(-y * dt);
            let xv = e * (s / w as f32);
            Self {
                xx: e * c + y * xv,
                xv,
                vx: -k * xv,
                vv: e * c - y * xv,
            }
        } else {
            // y - r loses the slow pole for very large damping. Only the slow
            // pole can establish equilibrium, even if the fast one has vanished.
            let r = sqrt_f64(disc) as f32;
            let fast = y + r;
            let slow = k / fast;
            if slow * dt > 40.0 {
                return Self::SETTLED;
            }
            let e = exp(-slow * dt);
            let (integral, relative) = decay_factors(2.0 * r, dt);
            let xv = e * integral;
            Self {
                xx: e + slow * xv,
                xv,
                vx: -k * xv,
                vv: e * relative - slow * xv,
            }
        }
    }

    #[inline]
    fn apply<T: Copy + Mul<f32, Output = T> + Add<Output = T>>(self, x: T, v: T) -> (T, T) {
        (x * self.xx + v * self.xv, x * self.vx + v * self.vv)
    }

    #[inline]
    pub(crate) fn raw_vec3(self, x: Vec3, v: Vec3) -> (Vec3, Vec3) {
        let (mut pos, mut vel) = self.apply(x, v);
        if !pos.is_finite() || !vel.is_finite() {
            for i in 0..3 {
                let (a, b) = self.apply_wide(x[i].into(), v[i].into());
                pos[i] = narrow(a);
                vel[i] = narrow(b);
            }
        }
        (pos, vel)
    }

    fn apply_wide(self, x: f64, v: f64) -> (f64, f64) {
        (
            x * f64::from(self.xx) + v * f64::from(self.xv),
            x * f64::from(self.vx) + v * f64::from(self.vv),
        )
    }

    fn track(self, x: f32, v: f32, goal: f32, goal_v: f32, dt: f32, k: f64) -> (f32, f32) {
        let (u, du) = self.apply(x - goal, v - goal_v);
        let end = goal + goal_v * dt;
        if (end + u).is_finite() && (goal_v + du).is_finite() {
            let (u, du) = flush_pair(u, du, k);
            return (end + u, goal_v + du);
        }
        // Keep relative errors wide until the goal has been added back.
        let [x, v, g, w, t] = [x, v, goal, goal_v, dt].map(f64::from);
        let (u, du) = self.apply_wide(x - g, v - w);
        (narrow(g + w * t + u), narrow(w + du))
    }
}

// Twice the mechanical energy v² + k x² is nonincreasing for d >= 0.
// Bounding it by both eps² and k eps² guarantees that neither component
// can leave the deadzone later, even at a turning point.
#[inline]
fn settled(x: f32, v: f32, k: f64) -> bool {
    if x.abs() >= DEADZONE_EPS || v.abs() >= DEADZONE_EPS {
        return false;
    }
    let x = f64::from(x);
    let v = f64::from(v);
    let eps = f64::from(DEADZONE_EPS);
    v * v + k * x * x < k.min(1.0) * eps * eps
}

#[inline]
fn critical_stiffness(halflife: f32) -> f64 {
    let y = 2.0 * core::f64::consts::LN_2 / f64::from(halflife);
    y * y
}

#[inline]
fn flush_pair(x: f32, v: f32, k: f64) -> (f32, f32) {
    if settled(x, v, k) || !x.is_finite() || !v.is_finite() {
        (deadzone(x, DEADZONE_EPS), deadzone(v, DEADZONE_EPS))
    } else {
        (x, v)
    }
}

fn flush_axes(mut x: Vec3, mut v: Vec3, k: f64) -> (Vec3, Vec3) {
    for i in 0..3 {
        (x[i], v[i]) = flush_pair(x[i], v[i], k);
    }
    (x, v)
}

pub(crate) fn critical_settled(x: Vec3, v: Vec3, halflife: f32) -> bool {
    if x == Vec3::ZERO && v == Vec3::ZERO {
        return true;
    }
    let k = critical_stiffness(halflife);
    (0..3).all(|i| settled(x[i], v[i], k))
}

/// Critical decay toward zero, flushing residual position and velocity.
pub fn decay_spring_damper_exact_f32(x: f32, v: f32, halflife: f32, dt: f32) -> (f32, f32) {
    if !valid_step(dt) {
        return (x, v);
    }
    let step = SpringStep::decay(halflife, dt);
    let (mut pos, mut vel) = step.apply(x, v);
    if !pos.is_finite() || !vel.is_finite() {
        let (a, b) = step.apply_wide(x.into(), v.into());
        (pos, vel) = (narrow(a), narrow(b));
    }
    flush_pair(pos, vel, critical_stiffness(halflife))
}

/// Critical vector decay toward zero.
pub fn decay_spring_damper_exact_vec3(x: Vec3, v: Vec3, halflife: f32, dt: f32) -> (Vec3, Vec3) {
    if !valid_step(dt) {
        return (x, v);
    }
    let (x, v) = SpringStep::decay(halflife, dt).raw_vec3(x, v);
    flush_axes(x, v, critical_stiffness(halflife))
}

/// Critical decay of a scaled axis and its coordinate derivative. Keeping this
/// pair across steps avoids repeated logarithms and branch cuts at half turns.
pub fn decay_spring_damper_exact_quat_lie(
    r: Vec3,
    r_dot: Vec3,
    halflife: f32,
    dt: f32,
) -> (Vec3, Vec3) {
    decay_spring_damper_exact_vec3(r, r_dot, halflife, dt)
}

/// Critical decay to identity with spatial angular velocity on both sides.
///
/// Each call takes the shortest logarithm. Crossing `PI` wraps that branch on
/// the next call and can reverse the restoring torque. For continuous motion
/// across this boundary persist `(r, r_dot)` with [`decay_spring_damper_exact_quat_lie`].
pub fn decay_spring_damper_exact_quat(
    q: Quat,
    omega: Vec3,
    halflife: f32,
    dt: f32,
) -> (Quat, Vec3) {
    if !valid_step(dt) {
        return (q, omega);
    }
    let r = quat_to_scaled_axis(quat_abs(q));
    let r_dot = so3_left_jacobian_inv(r, omega);
    let (r, r_dot) = decay_spring_damper_exact_quat_lie(r, r_dot, halflife, dt);
    let q = quat_abs(quat_from_scaled_axis(r));
    if critical_settled(r, r_dot, halflife) {
        return (quat_deadzone_identity(q, DEADZONE_EPS), Vec3::ZERO);
    }
    (q, so3_left_jacobian(r, r_dot))
}

/// Critically damped scalar spring with a stationary goal.
pub fn simple_spring_damper_exact_f32(
    x: f32,
    v: f32,
    goal: f32,
    halflife: f32,
    dt: f32,
) -> (f32, f32) {
    if !valid_step(dt) {
        return (x, v);
    }
    SpringStep::decay(halflife, dt).track(x, v, goal, 0.0, dt, critical_stiffness(halflife))
}

/// Critically damped vector spring with a stationary goal.
pub fn simple_spring_damper_exact_vec3(
    x: Vec3,
    v: Vec3,
    goal: Vec3,
    halflife: f32,
    dt: f32,
) -> (Vec3, Vec3) {
    if !valid_step(dt) {
        return (x, v);
    }
    let step = SpringStep::decay(halflife, dt);
    let k = critical_stiffness(halflife);
    let mut pos = Vec3::ZERO;
    let mut vel = Vec3::ZERO;
    for i in 0..3 {
        (pos[i], vel[i]) = step.track(x[i], v[i], goal[i], 0.0, dt, k);
    }
    (pos, vel)
}

/// Critically damped rotation toward a stationary goal, in parent space.
pub fn simple_spring_damper_exact_quat(
    q: Quat,
    omega: Vec3,
    goal: Quat,
    halflife: f32,
    dt: f32,
) -> (Quat, Vec3) {
    if !valid_step(dt) {
        return (q, omega);
    }
    let offset = quat_mul(q, goal.conjugate());
    let (offset, omega) = decay_spring_damper_exact_quat(offset, omega, halflife, dt);
    if offset == Quat::IDENTITY {
        (goal, omega)
    } else {
        (quat_normalize(quat_mul(offset, goal)), omega)
    }
}

/// Solves `u'' + damping * u' + stiffness * u = 0` for the tracking error
/// `u(t) = x(t) - (goal + goal_v * t)`. Supply the goal at the start of the
/// interval. Zero stiffness damps only relative velocity. Negative coefficients
/// are treated as zero.
pub fn general_spring_damper_exact_f32(
    x: f32,
    v: f32,
    goal: f32,
    goal_v: f32,
    stiffness: f32,
    damping: f32,
    dt: f32,
) -> (f32, f32) {
    if !valid_step(dt) {
        return (x, v);
    }
    let d = damping.max(0.0);
    if stiffness <= 0.0 {
        let (integral, e) = decay_factors(d, dt);
        let dv = v - goal_v;
        let (pos, vel) = if d == 0.0 {
            (x + v * dt, v)
        } else {
            (x + goal_v * dt + dv * integral, goal_v + dv * e)
        };
        if pos.is_finite() && vel.is_finite() {
            return (pos, vel);
        }
        let [x, v, w, t, i, e] = [x, v, goal_v, dt, integral, e].map(f64::from);
        return (
            narrow(x + w * (t - i) + v * i),
            narrow(w * (1.0 - e) + v * e),
        );
    }
    SpringStep::general(stiffness, d, dt).track(x, v, goal, goal_v, dt, stiffness.into())
}

/// Vector counterpart of [`general_spring_damper_exact_f32`].
pub fn general_spring_damper_exact_vec3(
    x: Vec3,
    v: Vec3,
    goal: Vec3,
    goal_v: Vec3,
    stiffness: f32,
    damping: f32,
    dt: f32,
) -> (Vec3, Vec3) {
    if !valid_step(dt) {
        return (x, v);
    }
    let step = (stiffness > 0.0).then(|| SpringStep::general(stiffness, damping.max(0.0), dt));
    let mut pos = Vec3::ZERO;
    let mut vel = Vec3::ZERO;
    for i in 0..3 {
        (pos[i], vel[i]) = if let Some(step) = step {
            step.track(x[i], v[i], goal[i], goal_v[i], dt, stiffness.into())
        } else {
            general_spring_damper_exact_f32(x[i], v[i], goal[i], goal_v[i], stiffness, damping, dt)
        };
    }
    (pos, vel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{quat_angle_between, quat_from_axis_angle, vec3_length};
    use core::f32::consts::FRAC_PI_2;

    #[track_caller]
    fn near(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-5, "{a} != {b}");
    }

    #[test]
    fn overflowed_scalar_decay_matches_vector_component() {
        let x = f32::MAX;
        let (pos, vel) =
            decay_spring_damper_exact_vec3(Vec3::splat(x), Vec3::splat(-x), 0.34, 0.49);
        assert!(pos.is_finite() && vel.is_finite());
        assert_eq!(
            decay_spring_damper_exact_f32(x, -x, 0.34, 0.49),
            (pos.x, vel.x)
        );
    }

    #[test]
    fn overflowing_relative_errors_recombine_before_narrowing() {
        let m = f32::MAX;
        for (large, unit) in [
            (
                simple_spring_damper_exact_f32(m, 0.0, -m, 1.0, 0.1),
                simple_spring_damper_exact_f32(1.0, 0.0, -1.0, 1.0, 0.1),
            ),
            (
                general_spring_damper_exact_f32(m, 0.0, -m, 0.0, 1.0, 2.0, 0.1),
                general_spring_damper_exact_f32(1.0, 0.0, -1.0, 0.0, 1.0, 2.0, 0.1),
            ),
        ] {
            near(large.0 / m, unit.0);
            near(large.1 / m, unit.1);
        }
        let (x, v) = general_spring_damper_exact_f32(m, -m, -m, m, 0.0, 1.0, 2.0);
        assert!(x.is_finite() && v.is_finite());
    }

    #[test]
    fn conversions_and_first_order_half_lives() {
        near(halflife_to_damping(0.25), 16.0 * LN_2);
        near(damping_to_halflife(halflife_to_damping(2.5)), 2.5);
        near(frequency_to_stiffness(1.0), TAU * TAU);
        near(stiffness_to_frequency(frequency_to_stiffness(3.5)), 3.5);
        near(damper_exact_f32(1.0, 3.0, 0.2, 0.2), 2.0);
        assert_eq!(
            damper_exact_vec3(Vec3::X, Vec3::Y, 0.2, 0.2),
            (Vec3::X + Vec3::Y) * 0.5
        );
        let q = quat_from_axis_angle(Vec3::Y, 1.0);
        near(
            quat_angle_between(q, damper_exact_quat(q, Quat::IDENTITY, 0.2, 0.2)),
            0.5,
        );
    }

    #[test]
    fn invalid_steps_are_bit_preserving_even_when_half_life_would_snap() {
        let x = -0.0_f32;
        let v = f32::from_bits(0x7fc0_1234);
        let q = Quat::from_xyzw(-0.0, 0.0, -0.1, -0.9);
        for dt in [-0.1, 0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for (a, b) in [
                decay_spring_damper_exact_f32(x, v, 0.0, dt),
                simple_spring_damper_exact_f32(x, v, 1.0, 0.0, dt),
                general_spring_damper_exact_f32(x, v, 1.0, 2.0, 4.0, 4.0, dt),
            ] {
                assert_eq!((a.to_bits(), b.to_bits()), (x.to_bits(), v.to_bits()));
            }
            assert_eq!(damper_exact_f32(x, 1.0, -1.0, dt).to_bits(), x.to_bits());
            for result in [
                damper_exact_quat(q, Quat::IDENTITY, 0.0, dt),
                decay_spring_damper_exact_quat(q, Vec3::X, 0.0, dt).0,
                simple_spring_damper_exact_quat(q, Vec3::X, Quat::IDENTITY, 0.0, dt).0,
            ] {
                assert_eq!(
                    result.to_array().map(f32::to_bits),
                    q.to_array().map(f32::to_bits)
                );
            }
            assert_eq!(
                decay_spring_damper_exact_quat_lie(Vec3::X, Vec3::Z, -1.0, dt),
                (Vec3::X, Vec3::Z)
            );
        }
    }

    #[test]
    fn instant_and_long_steps_settle_without_nan_and_tiny_residuals_flush() {
        let goal = quat_from_axis_angle(Vec3::X, 0.7);
        for (h, dt) in [
            (-1.0, 0.1),
            (0.0, 0.1),
            (0.1, 1e6),
            (f32::MIN_POSITIVE, 1e6),
        ] {
            assert_eq!(damper_exact_vec3(Vec3::Y, Vec3::Z, h, dt), Vec3::Z);
            assert_eq!(
                simple_spring_damper_exact_f32(1.0, 12.0, 4.0, h, dt),
                (4.0, 0.0)
            );
            assert_eq!(
                simple_spring_damper_exact_vec3(Vec3::Y, Vec3::X, Vec3::Z, h, dt),
                (Vec3::Z, Vec3::ZERO)
            );
            assert_eq!(
                simple_spring_damper_exact_quat(Quat::IDENTITY, Vec3::Y, goal, h, dt),
                (goal, Vec3::ZERO)
            );
            assert_eq!(
                decay_spring_damper_exact_quat(goal, Vec3::Y, h, dt),
                (Quat::IDENTITY, Vec3::ZERO)
            );
        }
        let tiny = Vec3::splat(1e-8);
        assert_eq!(
            decay_spring_damper_exact_vec3(tiny, tiny, 1.0, 0.01),
            (Vec3::ZERO, Vec3::ZERO)
        );
        assert_eq!(
            decay_spring_damper_exact_f32(1e-8, -1e-8, 1.0, 0.01),
            (0.0, 0.0)
        );
        for d in [1.0, 4.0, 10.0] {
            assert_eq!(
                general_spring_damper_exact_f32(1.0, 12.0, 4.0, 2.0, 4.0, d, 1e6),
                (2_000_004.0, 2.0)
            );
        }
    }

    #[test]
    fn critical_step_partition_and_negative_hemisphere() {
        let q = quat_from_axis_angle(Vec3::Z, FRAC_PI_2);
        let mut spin = (-q, Vec3::X);
        let mut scalar = (1.25, -0.5);
        let mut vector = (Vec3::X, Vec3::Y);
        for _ in 0..4 {
            spin = decay_spring_damper_exact_quat(spin.0, spin.1, 0.2, 1.0 / 120.0);
            scalar = simple_spring_damper_exact_f32(scalar.0, scalar.1, 2.0, 0.2, 1.0 / 120.0);
            vector = simple_spring_damper_exact_vec3(vector.0, vector.1, Vec3::Z, 0.2, 1.0 / 120.0);
        }
        let (rot, w) = decay_spring_damper_exact_quat(q, Vec3::X, 0.2, 1.0 / 30.0);
        assert!(spin.0.w > 0.0 && spin.0.z > 0.0);
        near(quat_angle_between(rot, spin.0), 0.0);
        near(vec3_length(w - spin.1), 0.0);
        let (x, v) = simple_spring_damper_exact_f32(1.25, -0.5, 2.0, 0.2, 1.0 / 30.0);
        near(scalar.0, x);
        near(scalar.1, v);
        let (x, v) = simple_spring_damper_exact_vec3(Vec3::X, Vec3::Y, Vec3::Z, 0.2, 1.0 / 30.0);
        near(vec3_length(vector.0 - x), 0.0);
        near(vec3_length(vector.1 - v), 0.0);
    }

    #[test]
    fn moving_target_partition_in_all_damping_regimes() {
        for (k, d) in [
            (0.0, 0.0),
            (0.0, 3.0),
            (4.0, 1.0),
            (4.0, 4.0),
            (4.0, 8.0),
            (4.0, 1e8),
        ] {
            let (x, v) = general_spring_damper_exact_f32(3.0, 1.0, 0.5, -2.0, k, d, 1.0 / 30.0);
            let mut pair = (Vec3::X * 3.0, Vec3::X);
            for i in 0..4 {
                pair = general_spring_damper_exact_vec3(
                    pair.0,
                    pair.1,
                    Vec3::X * (0.5 - 2.0 * i as f32 / 120.0),
                    Vec3::NEG_X * 2.0,
                    k,
                    d,
                    1.0 / 120.0,
                );
            }
            near(pair.0.x, x);
            near(pair.1.x, v);
            assert_eq!(
                general_spring_damper_exact_f32(1.0, 2.0, 1.0, 2.0, k, d, 0.5),
                (2.0, 2.0)
            );
        }
    }

    #[test]
    fn analytical_reference_cases_keep_the_slow_pole_and_free_motion() {
        let (x, v) = general_spring_damper_exact_f32(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, FRAC_PI_2);
        near(x, 0.0);
        near(v, -1.0);
        let (x, v) = general_spring_damper_exact_f32(1.0, 0.0, 0.0, 0.0, 1e8, 1e8, 1.0);
        near(x, exp(-1.0));
        near(v, -exp(-1.0));
        let (x, v) = general_spring_damper_exact_f32(0.0, 3.0, 100.0, 1.0, 0.0, 2.0, 1.0);
        near(x, 2.0 - exp(-2.0));
        near(v, 1.0 + 2.0 * exp(-2.0));
    }

    #[test]
    fn opposite_extremes_and_long_tails_keep_the_smaller_weight() {
        let max = f32::MAX;
        assert_eq!(damper_exact_f32(max, -max, 1.0, 1.0), 0.0);
        assert_eq!(
            damper_exact_vec3(Vec3::splat(max), Vec3::splat(-max), 1.0, 1.0),
            Vec3::ZERO
        );
        let tail = 1e8 / 67_108_864.0;
        near(damper_exact_f32(1e8, 0.0, 1.0, 26.0), tail);
        near(
            damper_exact_vec3(Vec3::X * 1e8, Vec3::ZERO, 1.0, 26.0).x,
            tail,
        );
        let q = damper_exact_quat(
            quat_from_axis_angle(Vec3::X, 1.0),
            Quat::IDENTITY,
            1.0,
            26.0,
        );
        assert!(q.x > 0.0 && q.x < 1e-8);
    }

    #[test]
    fn huge_half_life_and_interval_have_a_normal_ratio() {
        near(damper_exact_f32(0.0, 1.0, 1e38, 1e38), 0.5);
        let (x, _) = decay_spring_damper_exact_f32(1.0, 0.0, 1e38, 1e38);
        near(x, (1.0 + 2.0 * LN_2) * 0.25);
    }

    #[test]
    fn first_order_flushes_only_subnormal_outputs() {
        let x = Vec3::new(f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 1e-30);
        let out = damper_exact_vec3(x, Vec3::ZERO, 1., 1.);
        assert_eq!(
            out.to_array().map(f32::to_bits),
            [0, 0, 5e-31_f32.to_bits()]
        );
        for i in 0..3 {
            assert_eq!(
                damper_exact_f32(x[i], 0., 1., 1.).to_bits(),
                out[i].to_bits()
            );
        }
    }

    #[test]
    fn undamped_oscillator_preserves_energy_at_huge_phase() {
        for dt in [1e30, f32::MAX] {
            let (x, v) = general_spring_damper_exact_f32(1.0, 0.0, 0.0, 0.0, 16.0, 0.0, dt);
            near(x * x + v * v / 16.0, 1.0);
            let phase = 4.0 * f64::from(dt);
            #[cfg(feature = "libm")]
            let (s, c) = (libm::sin(phase), libm::cos(phase));
            #[cfg(not(feature = "libm"))]
            let (s, c) = phase.sin_cos();
            near(x, c as f32);
            near(v, -4.0 * s as f32);
            let (position, velocity) = general_spring_damper_exact_vec3(
                Vec3::X,
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
                16.,
                0.,
                dt,
            );
            near(position.x, x);
            near(velocity.x, v);
        }
    }

    #[test]
    fn weak_restoring_force_retains_velocity_and_turning_points() {
        for d in [0.0, 0.2] {
            let (x, v) = general_spring_damper_exact_f32(1.0, 0.0, 0.0, 0.0, 1e-6, d, 0.01);
            assert!(x > 0.99 && v < -9e-9 && v > -1.1e-8);
            let (_, vv) = general_spring_damper_exact_vec3(
                Vec3::X,
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
                1e-6,
                d,
                0.01,
            );
            assert_eq!(vv.x, v);
        }
        let (x, v) = decay_spring_damper_exact_f32(5e-7, 0.0, 0.1, 0.01);
        assert!(x > 0.0 && v < 0.0);
        assert!(decay_spring_damper_exact_f32(x, v, 0.1, 0.01).1 < -DEADZONE_EPS);
    }

    #[test]
    fn persistent_lie_coordinates_continue_past_pi() {
        let start = Vec3::Z * 3.1;
        let (r, rd) = decay_spring_damper_exact_quat_lie(start, Vec3::Z * 3.0, 1.0, 0.03);
        assert!(r.z > core::f32::consts::PI);
        let (q, w) =
            decay_spring_damper_exact_quat(quat_from_scaled_axis(start), Vec3::Z * 3.0, 1.0, 0.03);
        assert!(quat_to_scaled_axis(q).z < 0.0);
        near(w.z, rd.z);
        let (next, _) = decay_spring_damper_exact_quat_lie(r, rd, 1.0, 0.03);
        let (direct, _) = decay_spring_damper_exact_quat_lie(start, Vec3::Z * 3.0, 1.0, 0.06);
        near(next.z, direct.z);
    }
}
