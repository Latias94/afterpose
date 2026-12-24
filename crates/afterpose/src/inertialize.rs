//! Local-space clip transitions. Feed fresh animation samples to [`InertializerState::update`]
//! each frame, including frames outside a transition. Trigger a cut with the new clip's
//! time-zero sample, then update with the sample at the end of each time step.
//!
//! [`TransitionMode::Spring`] decays the difference from the incoming pose.
//! [`TransitionMode::DeadBlend`] extrapolates the outgoing pose for a finite blend.
//! Both consume parent-relative transforms in DFS order. Save the state for rollback.
//!
//! ```
//! use afterpose::{SkeletonBuilder, Transform, inertialize::*};
//! use glam::Vec3;
//!
//! let mut builder = SkeletonBuilder::new(Default::default());
//! builder.add_bone(None, Transform::IDENTITY);
//! let (rig, _) = builder.build()?;
//! let config = InertializerConfig::default();
//! let mut history = InertializerState::new(&rig, config.mode);
//! let mut sample = [Transform::IDENTITY];
//! history.update_locals(&config, &mut sample, None, 0.0);
//!
//! // The new clip starts a meter away. Only part of the gap closes in one tick.
//! sample[0] = Transform::from_translation(Vec3::X);
//! history.trigger_transition(&config, &sample, None, None);
//! history.update_locals(&config, &mut sample, None, 1.0 / 60.0);
//! assert!(sample[0].translation.x > 0.0 && sample[0].translation.x < 1.0);
//! # Ok::<(), afterpose::SkeletonError>(())
//! ```

use alloc::boxed::Box;
use alloc::vec;
use core::f32::consts::{LN_2, TAU};
use core::fmt;
use glam::{Quat, Vec3};

use crate::math::{
    DEADZONE_EPS, EPS, clamp, deadzone, floor, quat_abs, quat_differentiate_angular_velocity,
    quat_from_scaled_axis, quat_length_sq, quat_mul, quat_mul_vec3, quat_normalize, quat_slerp,
    quat_slerp_via, quat_to_scaled_axis, so3_left_jacobian, so3_left_jacobian_inv, vec3_deadzone,
    vec3_dot, vec3_length, vec3_lerp,
};
use crate::spring_damper::{SpringStep, critical_settled, decay_factors};
use crate::{BoneId, JointVelocity, Pose, Skeleton, Transform};

/// How to release the outgoing animation after a cut.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TransitionMode {
    /// Critically damped offsets with continuous spatial velocity.
    #[default]
    Spring,
    /// Extrapolate the outgoing motion and smoothly blend into the new clip.
    DeadBlend,
}

/// Per-axis velocity decay and blend timing, in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[doc(alias = "dead-blend")]
pub struct DeadBlendConfig {
    /// Dimensionless multiplier on the estimated time to cover the remaining distance.
    pub halflife_scale: f32,
    /// Minimum velocity half-life in seconds for axes moving toward the destination.
    pub halflife_min: f32,
    /// Upper bound in seconds on each extrapolated velocity half-life.
    pub halflife_max: f32,
    /// Shorter braking time for axes moving away from the destination.
    pub opposing_halflife_min: f32,
    /// Seconds from the cut until the incoming animation has full influence.
    pub blend_duration: f32,
}

impl Default for DeadBlendConfig {
    fn default() -> Self {
        Self {
            halflife_scale: 0.3,
            halflife_min: 0.1,
            halflife_max: 1.0,
            opposing_halflife_min: 0.04,
            blend_duration: 0.25,
        }
    }
}

/// Shared transition policy. Change mode at a clip boundary with `trigger_transition`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct InertializerConfig {
    /// Release policy for the next call to [`InertializerState::trigger_transition`].
    pub mode: TransitionMode,
    /// Spring half-life in seconds.
    pub default_halflife: f32,
    /// DFS bone multipliers. Missing entries default to one.
    pub bone_halflife_scale: Box<[f32]>,
    /// Smooth local scale as well as translation and rotation. Disabled by default.
    pub inertialize_scale: bool,
    /// Extrapolation settings used by [`TransitionMode::DeadBlend`].
    pub dead_blend: DeadBlendConfig,
}

impl Default for InertializerConfig {
    fn default() -> Self {
        Self {
            mode: TransitionMode::Spring,
            default_halflife: 0.1,
            bone_halflife_scale: Box::default(),
            inertialize_scale: false,
            dead_blend: DeadBlendConfig::default(),
        }
    }
}

/// Reasons that a sequence of unsampled ticks cannot be skipped.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum FastForwardError {
    /// Outgoing extrapolation needs every intermediate destination sample.
    UnsupportedForDeadBlend,
    /// No live spring offset is available to advance.
    Inactive,
    /// Step duration was non-finite, nonpositive or changed during an unsampled interval.
    InvalidFixedDt,
    /// The requested skip would overflow a tick counter.
    TickOverflow,
}

impl fmt::Display for FastForwardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::UnsupportedForDeadBlend => "dead blending requires every intermediate sample",
            Self::Inactive => "no active spring transition",
            Self::InvalidFixedDt => "skipped steps must have one finite positive duration",
            Self::TickOverflow => "spring tick counter overflow",
        })
    }
}
impl core::error::Error for FastForwardError {}

/// Reasons that [`InertializerState::try_seed_current_pose`] rejected an external pose.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SeedPoseError {
    /// `locals.len()` did not match the skeleton bone count.
    BoneCountMismatch {
        /// Required number of bones.
        expected: usize,
        /// Length of the supplied `locals` slice.
        actual: usize,
    },
    /// `velocities.len()` did not match the skeleton bone count.
    VelocityCountMismatch {
        /// Required number of bones.
        expected: usize,
        /// Length of the supplied `velocities` slice.
        actual: usize,
    },
    /// A bone transform had non-finite TRS components or a non-unit rotation.
    InvalidTransform {
        /// First DFS bone failing validation.
        bone: BoneId,
    },
    /// A bone velocity had non-finite linear or angular components.
    InvalidVelocity {
        /// First DFS bone failing validation.
        bone: BoneId,
    },
}

impl fmt::Display for SeedPoseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BoneCountMismatch { expected, actual } => {
                write!(f, "bone count mismatch: expected {expected}, got {actual}")
            }
            Self::VelocityCountMismatch { expected, actual } => {
                write!(
                    f,
                    "velocity count mismatch: expected {expected}, got {actual}"
                )
            }
            Self::InvalidTransform { bone } => {
                write!(f, "invalid seed transform at {bone:?}")
            }
            Self::InvalidVelocity { bone } => {
                write!(f, "invalid seed velocity at {bone:?}")
            }
        }
    }
}
impl core::error::Error for SeedPoseError {}

// The angular component holds a spatial rate for samples and a Lie derivative
// for spring offsets. Scale rates always come from local finite differences.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
struct Channels {
    translation: Vec3,
    rotation: Vec3,
    scale: Vec3,
}

// Saturate out-of-range components independently. A NaN from cancellation
// of overflowing products carries no recoverable direction.
#[inline]
fn finite(v: Vec3) -> Vec3 {
    if v.is_finite() {
        return v;
    }
    Vec3::from_array(v.to_array().map(|x| {
        if x.is_nan() {
            0.0
        } else {
            x.clamp(f32::MIN, f32::MAX)
        }
    }))
}

// A finite sample can still produce an unrepresentable difference quotient.
// Reject only the affected component and keep the other axes usable.
fn difference(next: Vec3, prev: Vec3, dt: f32) -> Vec3 {
    let axis = |a: f32, b: f32| {
        let v = ((f64::from(a) - f64::from(b)) / f64::from(dt)) as f32;
        if v.is_finite() { v } else { 0.0 }
    };
    Vec3::new(
        axis(next.x, prev.x),
        axis(next.y, prev.y),
        axis(next.z, prev.z),
    )
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
struct Sample {
    pose: Transform,
    velocity: Channels,
}

impl Sample {
    fn input(
        pose: Transform,
        analytic: Option<JointVelocity>,
        previous: Option<Transform>,
        dt: f32,
    ) -> Self {
        let mut velocity = Channels::default();
        if let Some(v) = analytic {
            velocity.translation = v.linear;
            velocity.rotation = v.angular;
        }
        if let Some(prev) = previous.filter(|_| dt > EPS) {
            if analytic.is_none() {
                velocity.translation = difference(pose.translation, prev.translation, dt);
                velocity.rotation =
                    quat_differentiate_angular_velocity(pose.rotation, prev.rotation, dt);
            }
            velocity.scale = difference(pose.scale, prev.scale, dt);
        }
        Self { pose, velocity }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
struct Offset {
    displacement: Channels,
    derivative: Channels,
}

impl Offset {
    fn between(src: Sample, dst: Sample, scale: bool) -> Self {
        let q = quat_abs(quat_mul(src.pose.rotation, dst.pose.rotation.conjugate()));
        let r = quat_to_scaled_axis(q);
        // For out = offset * dst, omega_out = omega_offset + R_offset * omega_dst.
        let omega = finite(src.velocity.rotation - quat_mul_vec3(q, dst.velocity.rotation));
        Self {
            displacement: Channels {
                translation: finite(src.pose.translation - dst.pose.translation),
                rotation: r,
                scale: if scale {
                    finite(src.pose.scale - dst.pose.scale)
                } else {
                    Vec3::ZERO
                },
            },
            derivative: Channels {
                translation: finite(src.velocity.translation - dst.velocity.translation),
                rotation: so3_left_jacobian_inv(r, omega),
                scale: if scale {
                    finite(src.velocity.scale - dst.velocity.scale)
                } else {
                    Vec3::ZERO
                },
            },
        }
    }

    fn mix(self, new: Self, weight: f32) -> Self {
        if weight >= 1.0 {
            return new;
        }
        let a = self.displacement;
        let b = new.displacement;
        let va = self.derivative;
        let vb = new.derivative;
        let q = quat_slerp(
            quat_from_scaled_axis(a.rotation),
            quat_from_scaled_axis(b.rotation),
            weight,
        );
        let r = quat_to_scaled_axis(quat_abs(q));
        let w = vec3_lerp(
            so3_left_jacobian(a.rotation, va.rotation),
            so3_left_jacobian(b.rotation, vb.rotation),
            weight,
        );
        Self {
            displacement: Channels {
                translation: vec3_lerp(a.translation, b.translation, weight),
                rotation: r,
                scale: vec3_lerp(a.scale, b.scale, weight),
            },
            derivative: Channels {
                translation: vec3_lerp(va.translation, vb.translation, weight),
                rotation: so3_left_jacobian_inv(r, w),
                scale: vec3_lerp(va.scale, vb.scale, weight),
            },
        }
    }

    fn settled(self, halflife: f32) -> bool {
        let x = self.displacement;
        let v = self.derivative;
        critical_settled(x.translation, v.translation, halflife)
            && critical_settled(x.rotation, v.rotation, halflife)
            && critical_settled(x.scale, v.scale, halflife)
    }

    // Suppress an imperceptible pair only on the sampled copy. The seed and
    // all subsequent clock rebases retain the unfiltered solution.
    fn for_output(mut self) -> Self {
        fn filter(x: &mut Vec3, v: &mut Vec3) {
            let quiet = vec3_deadzone(x.abs().max(v.abs()), DEADZONE_EPS);
            for i in 0..3 {
                if quiet[i] == 0.0 {
                    x[i] = 0.0;
                    v[i] = 0.0;
                }
            }
        }
        let x = &mut self.displacement;
        let v = &mut self.derivative;
        filter(&mut x.translation, &mut v.translation);
        filter(&mut x.rotation, &mut v.rotation);
        filter(&mut x.scale, &mut v.scale);
        self
    }

    fn decay(mut self, step: SpringStep, scale: bool) -> Self {
        let x = &mut self.displacement;
        let v = &mut self.derivative;
        (x.translation, v.translation) = step.raw_vec3(x.translation, v.translation);
        if x.rotation != Vec3::ZERO || v.rotation != Vec3::ZERO {
            (x.rotation, v.rotation) = step.raw_vec3(x.rotation, v.rotation);
        }
        if scale {
            (x.scale, v.scale) = step.raw_vec3(x.scale, v.scale);
        } else {
            x.scale = Vec3::ZERO;
            v.scale = Vec3::ZERO;
        }
        self
    }

    fn apply(self, mut dst: Sample, scale: bool) -> Sample {
        let x = self.displacement;
        let v = self.derivative;
        dst.pose.translation = finite(dst.pose.translation + x.translation);
        dst.velocity.translation = finite(dst.velocity.translation + v.translation);
        if x.rotation != Vec3::ZERO || v.rotation != Vec3::ZERO {
            let q = quat_from_scaled_axis(x.rotation);
            dst.pose.rotation = quat_normalize(quat_mul(q, dst.pose.rotation));
            dst.velocity.rotation = finite(
                so3_left_jacobian(x.rotation, v.rotation) + quat_mul_vec3(q, dst.velocity.rotation),
            );
        } else {
            // Include the identity product to preserve the reference signed-zero bits.
            dst.pose.rotation = quat_normalize(quat_mul(Quat::IDENTITY, dst.pose.rotation));
        }
        if scale {
            dst.pose.scale = finite(dst.pose.scale + x.scale);
            dst.velocity.scale = finite(dst.velocity.scale + v.scale);
        }
        dst
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
struct Clock {
    elapsed_ticks: u32,
    fixed_dt: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
enum SpringSeed {
    Ready(Offset),
    // Keep both cut samples intact across zero-time evaluations. One interval
    // of the incoming clip is enough to infer the missing initial velocity.
    Pending {
        cut_src_out: Sample,
        cut_dst_t0: Transform,
        old: Offset,
        weight: f32,
        analytic: Option<JointVelocity>,
        // Sub-epsilon samples and clock changes must not discard the cut.
        elapsed: f32,
        prior_decay: Option<SpringStep>,
    },
}

impl SpringSeed {
    fn resolve(self, velocity: Channels, scale: bool) -> Offset {
        match self {
            Self::Ready(initial) => initial,
            Self::Pending {
                cut_src_out,
                cut_dst_t0,
                old,
                weight,
                analytic,
                prior_decay,
                ..
            } => {
                let mut velocity = velocity;
                if let Some(v) = analytic {
                    velocity.translation = v.linear;
                    velocity.rotation = v.angular;
                }
                let dst = Sample {
                    pose: cut_dst_t0,
                    velocity,
                };
                let seed = old.mix(Offset::between(cut_src_out, dst, scale), weight);
                prior_decay.map_or(seed, |step| seed.decay(step, scale))
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
struct Spring {
    seed: SpringSeed,
    start_tick: u32,
    halflife: f32,
}

// A cache belongs to a single clock, so fixed_dt is constant across hits.
type StepCache = Option<(u32, u32, SpringStep)>;

impl Spring {
    fn at(self, clock: Clock, scale: bool, cached_step: &mut StepCache) -> Offset {
        let ticks = clock.elapsed_ticks.saturating_sub(self.start_tick);
        if ticks == 0 {
            return self.seed.resolve(Channels::default(), scale);
        }
        let key = self.halflife.to_bits();
        let step = match *cached_step {
            Some((h, t, step)) if h == key && t == ticks => step,
            _ => {
                let time = (ticks as f32 * clock.fixed_dt).min(f32::MAX);
                let step = SpringStep::decay(self.halflife, time);
                *cached_step = Some((key, ticks, step));
                step
            }
        };
        self.at_with_step(step, scale)
    }

    fn at_with_step(self, step: SpringStep, scale: bool) -> Offset {
        self.seed
            .resolve(Channels::default(), scale)
            .decay(step, scale)
    }

    fn rebase(&mut self, clock: Clock, scale: bool, cached_step: &mut StepCache) {
        if clock.elapsed_ticks > self.start_tick {
            if let SpringSeed::Pending { prior_decay, .. } = &mut self.seed {
                let time =
                    ((clock.elapsed_ticks - self.start_tick) as f32 * clock.fixed_dt).min(f32::MAX);
                let step = SpringStep::decay(self.halflife, time);
                *prior_decay = Some(prior_decay.map_or(step, |prior| prior.then(step)));
            } else {
                self.seed = SpringSeed::Ready(self.at(clock, scale, cached_step));
            }
        }
        self.start_tick = 0;
    }
}

impl DeadBlendConfig {
    fn halflives(self, diff: Vec3, velocity: Vec3) -> Vec3 {
        let axis = |distance: f32, speed: f32| {
            let distance = deadzone(distance, f32::MIN_POSITIVE);
            let speed = deadzone(speed, f32::MIN_POSITIVE);
            let min = if distance != 0.0
                && speed != 0.0
                && distance.is_sign_negative() != speed.is_sign_negative()
            {
                self.opposing_halflife_min
            } else {
                self.halflife_min
            };
            let projected = if speed < 0.0 { -distance } else { distance };
            clamp(
                self.halflife_scale * projected / speed.abs().max(EPS),
                min,
                self.halflife_max,
            )
            .max(EPS)
        };
        Vec3::new(
            axis(diff.x, velocity.x),
            axis(diff.y, velocity.y),
            axis(diff.z, velocity.z),
        )
    }
}

// Integrated displacement and instantaneous rate of the outgoing trajectory.
fn extrapolate(v: Vec3, halflife: Vec3, t: f32) -> (Vec3, Vec3) {
    if v == Vec3::ZERO {
        return (v, v);
    }
    let mut delta = Vec3::ZERO;
    let mut rate = Vec3::ZERO;
    for i in 0..3 {
        let y = LN_2 / halflife[i].max(EPS);
        let (integral, attenuation) = decay_factors(y, t);
        delta[i] = (v[i] * integral).clamp(f32::MIN, f32::MAX);
        rate[i] = v[i] * attenuation;
    }
    (delta, rate)
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
struct DeadBlend {
    source: Sample,
    halflives: Channels,
    elapsed: f32,
    prev_slerp_delta: Quat,
    last_slerp_axis: Vec3,
    unwrapped_angle: f32,
}

impl DeadBlend {
    fn short_arc(delta: Quat) -> (Vec3, f32, Option<Vec3>) {
        let short = quat_to_scaled_axis(delta);
        let theta = vec3_length(short);
        (short, theta, (theta > EPS).then(|| short / theta))
    }

    fn new(source: Sample, dst: Transform, config: DeadBlendConfig) -> Self {
        let mut delta = Quat::IDENTITY;
        quat_slerp_via(source.pose.rotation, dst.rotation, 0.0, &mut delta);
        let v = source.velocity;
        let (rotation, theta, axis) = Self::short_arc(delta);
        Self {
            source,
            halflives: Channels {
                translation: config.halflives(
                    finite(dst.translation - source.pose.translation),
                    v.translation,
                ),
                rotation: config.halflives(rotation, v.rotation),
                scale: config.halflives(finite(dst.scale - source.pose.scale), v.scale),
            },
            elapsed: 0.0,
            prev_slerp_delta: delta,
            unwrapped_angle: theta,
            last_slerp_axis: axis.unwrap_or(Vec3::ZERO),
        }
    }

    fn sample(&mut self, dst: Sample, alpha: f32, slope: f32, scale: bool) -> Sample {
        let src = self.source;
        let v = src.velocity;
        let mut out = dst;
        let blend = |start: Vec3, speed, half, end, end_v| {
            let (delta, rate) = extrapolate(speed, half, self.elapsed);
            let from = finite(start + delta);
            (
                vec3_lerp(from, end, alpha),
                finite(vec3_lerp(rate, end_v, alpha) + (end - from) * slope),
            )
        };
        (out.pose.translation, out.velocity.translation) = blend(
            src.pose.translation,
            v.translation,
            self.halflives.translation,
            dst.pose.translation,
            dst.velocity.translation,
        );
        if scale {
            (out.pose.scale, out.velocity.scale) = blend(
                src.pose.scale,
                v.scale,
                self.halflives.scale,
                dst.pose.scale,
                dst.velocity.scale,
            );
        }
        let (r, r_dot) = extrapolate(v.rotation, self.halflives.rotation, self.elapsed);
        let from = quat_normalize(quat_mul(quat_from_scaled_axis(r), src.pose.rotation));
        quat_slerp_via(from, dst.pose.rotation, 0.0, &mut self.prev_slerp_delta);
        let delta = self.prev_slerp_delta;
        // Pick the equivalent logarithm nearest the previous unwrapped vector.
        // At exact turns keep the last observed axis until it is resolvable again.
        let (short, theta, axis) = Self::short_arc(delta);
        let axis = axis.unwrap_or(self.last_slerp_axis);
        let previous = vec3_dot(axis, self.last_slerp_axis) * self.unwrapped_angle;
        let turns = floor((previous - theta) / TAU + 0.5);
        let angle = theta + turns * TAU;
        let log = if turns == 0.0 { short } else { axis * angle };
        self.last_slerp_axis = if angle < 0.0 { -axis } else { axis };
        self.unwrapped_angle = angle.abs();
        out.pose.rotation = quat_normalize(quat_mul(quat_from_scaled_axis(log * alpha), from));
        let from_w = so3_left_jacobian(r, r_dot);
        let relative_w = finite(dst.velocity.rotation - quat_mul_vec3(delta, from_w));
        let short_rate = so3_left_jacobian_inv(short, relative_w);
        let log_dot = if turns == 0.0 {
            short_rate
        } else {
            // Extra turns scale only the transverse part of the log derivative.
            // At multiples of 2π only the axial rate is observable.
            let axial = axis * vec3_dot(axis, short_rate);
            if theta < 0.01 {
                axial
            } else {
                axial + (short_rate - axial) * (angle / theta)
            }
        };
        let step = quat_mul(out.pose.rotation, from.conjugate());
        out.velocity.rotation = finite(
            so3_left_jacobian(log * alpha, finite(log_dot * alpha + log * slope))
                + quat_mul_vec3(step, from_w),
        );
        out
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum Transition {
    #[default]
    Inactive,
    Spring(Spring),
    DeadBlend(DeadBlend),
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
struct BoneState {
    // Finite-difference origin. While a spring is pending this stays at the
    // latest clip boundary, independent of the original offset's cut_dst_t0.
    previous: Sample,
    output: Sample,
    transition: Transition,
}

/// Rollback snapshot for a single skeleton. All slices use DFS order. The
/// constructor allocates once, and both transition modes reuse the same storage.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "InertializerSnapshot"))]
#[doc(alias = "inertialization")]
#[doc(alias = "rollback")]
pub struct InertializerState {
    bones: Box<[BoneState]>,
    // A retained DeadBlend on even one masked bone requires sampling every tick.
    mode: TransitionMode,
    clock: Clock,
    active: bool,
    has_prev_input: bool,
    skipped_ticks: u32,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct InertializerSnapshot {
    bones: Box<[BoneState]>,
    mode: TransitionMode,
    clock: Clock,
    active: bool,
    has_prev_input: bool,
    skipped_ticks: u32,
}

#[cfg(feature = "serde")]
mod validation {
    use super::*;
    use crate::math::vec3_length_sq;

    fn unit(q: Quat) -> bool {
        q.is_finite() && (quat_length_sq(q) - 1.0).abs() <= 1e-4
    }

    fn transform(t: Transform) -> bool {
        t.is_finite() && t._pad0.is_finite() && t._pad1.is_finite() && unit(t.rotation)
    }

    impl Channels {
        fn valid(&self) -> bool {
            self.translation.is_finite() && self.rotation.is_finite() && self.scale.is_finite()
        }
    }

    impl Sample {
        pub(super) fn valid(&self) -> bool {
            transform(self.pose) && self.velocity.valid()
        }
    }

    impl Offset {
        fn valid(&self) -> bool {
            self.displacement.valid() && self.derivative.valid()
        }
    }

    impl SpringSeed {
        pub(super) fn valid(&self) -> bool {
            match self {
                Self::Ready(offset) => offset.valid(),
                Self::Pending {
                    cut_src_out,
                    cut_dst_t0,
                    old,
                    weight,
                    analytic,
                    elapsed,
                    prior_decay,
                } => {
                    cut_src_out.valid()
                        && transform(*cut_dst_t0)
                        && old.valid()
                        && *weight > 0.0
                        && *weight <= 1.0
                        // Match update_locals' accumulated f32 time. Recomputing
                        // ticks * fixed_dt can round to the other side of EPS.
                        && (0.0..=EPS).contains(elapsed)
                        && analytic.is_none_or(|v| v.linear.is_finite() && v.angular.is_finite())
                        && prior_decay.is_none_or(SpringStep::is_finite)
                }
            }
        }
    }

    impl DeadBlend {
        pub(super) fn valid(&self) -> bool {
            let h = self.halflives;
            let axis = self.last_slerp_axis;
            let delta = self.prev_slerp_delta;
            let (.., theta, direction) = Self::short_arc(delta);
            let angle = self.unwrapped_angle;
            // The tracked vector must represent the same rotation modulo whole turns.
            // Near identity the previous axis is retained, even across a sign change.
            let signed = direction.map_or(angle, |dir| angle.copysign(vec3_dot(dir, axis)));
            let turns = floor((signed - theta) / TAU + 0.5);
            let expected = theta + turns * TAU;
            self.source.valid()
                && h.valid()
                && [h.translation, h.rotation, h.scale]
                    .iter()
                    .all(|v| v.min_element() > 0.0)
                && self.elapsed.is_finite()
                && self.elapsed >= 0.0
                && unit(delta)
                && self.unwrapped_angle.is_finite()
                && self.unwrapped_angle >= 0.0
                && axis.is_finite()
                && expected.is_finite()
                && (signed - expected).abs() <= 4.0 * f32::EPSILON * angle.max(1.0)
                && ((vec3_length_sq(axis) - 1.0).abs() <= 1e-4
                    && direction.is_none_or(|dir| vec3_dot(axis, dir).abs() >= 1.0 - 1e-4)
                    || (axis == Vec3::ZERO && direction.is_none() && turns == 0.0 && delta.w > 0.0))
        }
    }
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
impl TryFrom<InertializerSnapshot> for InertializerState {
    type Error = &'static str;

    fn try_from(snapshot: InertializerSnapshot) -> Result<Self, Self::Error> {
        let InertializerSnapshot {
            bones,
            mode,
            clock,
            active,
            has_prev_input,
            skipped_ticks,
        } = snapshot;
        if bones.len() >= u16::MAX as usize {
            return Err("too many bones");
        }
        if !clock.fixed_dt.is_finite()
            || clock.fixed_dt < 0.0
            || (clock.elapsed_ticks == 0) != (clock.fixed_dt == 0.0)
            || skipped_ticks > clock.elapsed_ticks
            || (!active && clock != Clock::default())
        {
            return Err("invalid transition clock");
        }
        let last_sample = clock.elapsed_ticks - skipped_ticks;
        let mut has_spring = false;
        let mut has_dead = false;
        for bone in &bones {
            if !bone.previous.valid() || !bone.output.valid() {
                return Err("invalid input or output sample");
            }
            match &bone.transition {
                Transition::Inactive => (),
                Transition::Spring(s) => {
                    has_spring = true;
                    // Consecutive skips can rebase the seed between samples.
                    if !s.halflife.is_finite()
                        || s.start_tick > clock.elapsed_ticks
                        || !s.seed.valid()
                    {
                        return Err("invalid spring seed or origin");
                    }
                    // A sampled tick must be included in the stored elapsed time,
                    // even after a clock rebase or a series of skipped samples.
                    if let SpringSeed::Pending { elapsed, .. } = s.seed {
                        if s.start_tick < last_sample && elapsed < clock.fixed_dt {
                            return Err("missing elapsed time in pending spring");
                        }
                    }
                }
                Transition::DeadBlend(blend) => {
                    has_dead = true;
                    if skipped_ticks != 0 || !blend.valid() {
                        return Err("invalid dead blend history");
                    }
                }
            }
        }
        if active != (has_spring || has_dead)
            || (active && (!has_prev_input || (mode == TransitionMode::DeadBlend) != has_dead))
        {
            return Err("inconsistent transition mode or activity");
        }
        Ok(Self {
            bones,
            mode,
            clock,
            active,
            has_prev_input,
            skipped_ticks,
        })
    }
}

impl InertializerState {
    /// Allocate space for `skeleton.len()` bones. The first update captures the source.
    pub fn new(skeleton: &Skeleton, mode: TransitionMode) -> Self {
        Self {
            bones: vec![BoneState::default(); skeleton.len()].into_boxed_slice(),
            mode,
            clock: Clock::default(),
            active: false,
            has_prev_input: false,
            skipped_ticks: 0,
        }
    }

    /// Restore a snapshot in place. Panics if the bone counts differ.
    pub fn copy_from(&mut self, snapshot: &Self) {
        assert_eq!(self.bones.len(), snapshot.bones.len());
        self.bones.copy_from_slice(&snapshot.bones);
        self.mode = snapshot.mode;
        self.clock = snapshot.clock;
        self.active = snapshot.active;
        self.has_prev_input = snapshot.has_prev_input;
        self.skipped_ticks = snapshot.skipped_ticks;
    }

    /// Drop all motion and input history without releasing storage.
    pub fn reset(&mut self) {
        self.bones.fill(BoneState::default());
        self.clock = Clock::default();
        self.active = false;
        self.has_prev_input = false;
        self.skipped_ticks = 0;
    }

    /// Replace the captured pose and velocity history with an externally driven pose
    /// (such as a ragdoll before blending back into animation) without mutating `locals`
    /// or allocating.
    ///
    /// Clears any active transition and skipped-tick debt so an immediate
    /// [`Self::trigger_transition`] starts from `locals` and optional analytic
    /// `velocities`. Supply DFS-ordered finite translations and scales, finite
    /// rotations with squared norm within `1e-4` of one, and finite parent-frame
    /// linear and angular velocities (units/s and rad/s). Padding is cleared.
    ///
    /// ```
    /// use afterpose::{JointVelocity, SkeletonBuilder, Transform, inertialize::*};
    /// use glam::Vec3;
    ///
    /// let mut builder = SkeletonBuilder::new(Default::default());
    /// builder.add_bone(None, Transform::IDENTITY);
    /// let (rig, _) = builder.build()?;
    /// let config = InertializerConfig::default();
    /// let mut history = InertializerState::new(&rig, config.mode);
    ///
    /// // Resume from a ragdoll pose at x = 2.0 into a get-up clip starting at x = 0.0.
    /// let ragdoll = [Transform::from_translation(Vec3::X * 2.0)];
    /// let velocity = [JointVelocity { linear: Vec3::X, angular: Vec3::ZERO }];
    /// history.seed_current_pose(&ragdoll, Some(&velocity));
    /// let mut getup = [Transform::IDENTITY];
    /// history.trigger_transition(&config, &getup, None, None);
    /// history.update_locals(&config, &mut getup, None, 1.0 / 60.0);
    /// assert!(getup[0].translation.x > 1.5);
    /// # Ok::<(), afterpose::SkeletonError>(())
    /// ```
    ///
    /// # Panics
    ///
    /// Panics before mutating state if `locals` or `velocities` does not match the
    /// skeleton length or fails the component checks above.
    pub fn seed_current_pose(
        &mut self,
        locals: &[Transform],
        velocities: Option<&[JointVelocity]>,
    ) {
        self.try_seed_current_pose(locals, velocities)
            .expect("invalid pose or velocity for inertializer");
    }

    /// Fallible [`Self::seed_current_pose`]. Invalid lengths or components leave
    /// the entire history unchanged. Padding is ignored on input and stored as zero.
    pub fn try_seed_current_pose(
        &mut self,
        locals: &[Transform],
        velocities: Option<&[JointVelocity]>,
    ) -> Result<(), SeedPoseError> {
        let expected = self.bones.len();
        if locals.len() != expected {
            return Err(SeedPoseError::BoneCountMismatch {
                expected,
                actual: locals.len(),
            });
        }
        if let Some(actual) = velocities.map(|v| v.len()).filter(|&n| n != expected) {
            return Err(SeedPoseError::VelocityCountMismatch { expected, actual });
        }
        for (i, t) in locals.iter().enumerate() {
            if !t.is_finite() || (quat_length_sq(t.rotation) - 1.0).abs() > 1e-4 {
                return Err(SeedPoseError::InvalidTransform {
                    bone: BoneId(i as u16),
                });
            }
        }
        if let Some(v) = velocities {
            for (i, rate) in v.iter().enumerate() {
                if !rate.linear.is_finite() || !rate.angular.is_finite() {
                    return Err(SeedPoseError::InvalidVelocity {
                        bone: BoneId(i as u16),
                    });
                }
            }
        }
        for (i, bone) in self.bones.iter_mut().enumerate() {
            let t = locals[i];
            let sample = Sample::input(
                Transform::new(t.translation, t.rotation, t.scale),
                velocities.map(|v| v[i]),
                None,
                0.0,
            );
            bone.previous = sample;
            bone.output = sample;
            bone.transition = Transition::Inactive;
        }
        self.clock = Clock::default();
        self.active = false;
        self.has_prev_input = true;
        self.skipped_ticks = 0;
        Ok(())
    }

    /// Whether any bones are still transitioning at the last sampled frame.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Start a transition from the last output. Zero mask weights retain the
    /// previous transition, and fractional weights mix old and new offsets. Weights
    /// clamp to `[0, 1]` with non-finite values treated as zero.
    /// The destination also seeds the finite-difference history for the new clip.
    /// Without analytic velocities, the first interval longer than `EPS` supplies the
    /// incoming spring velocity. Sample any skipped ticks before making a cut.
    ///
    /// # Panics
    /// All supplied slices must match the skeleton length. A skip must have been sampled.
    pub fn trigger_transition(
        &mut self,
        config: &InertializerConfig,
        dst_locals: &[Transform],
        dst_velocities: Option<&[JointVelocity]>,
        bone_mask: Option<&[f32]>,
    ) {
        assert_eq!(self.skipped_ticks, 0, "sample skipped ticks before a cut");
        let n = self.bones.len();
        assert_eq!(dst_locals.len(), n);
        if let Some(v) = dst_velocities {
            assert_eq!(v.len(), n);
        }
        if let Some(mask) = bone_mask {
            assert_eq!(mask.len(), n);
        }
        let scale = config.inertialize_scale;
        self.active = false;
        let mut dead = false;
        let mut cached_step = None;
        for (i, bone) in self.bones.iter_mut().enumerate() {
            let dst = Sample::input(dst_locals[i], dst_velocities.map(|v| v[i]), None, 0.0);
            let weight = bone_mask.map_or(1.0, |mask| clamp(mask[i], 0.0, 1.0));
            if !self.has_prev_input {
                bone.output = dst;
                bone.transition = Transition::Inactive;
            } else if weight > 0.0 {
                let old = if weight >= 1.0 {
                    Offset::default()
                } else {
                    match bone.transition {
                        Transition::Inactive => Offset::default(),
                        Transition::Spring(s) => s.at(self.clock, scale, &mut cached_step),
                        Transition::DeadBlend(_) => {
                            Offset::between(bone.output, bone.previous, scale)
                        }
                    }
                };
                let pending = SpringSeed::Pending {
                    cut_src_out: bone.output,
                    cut_dst_t0: dst.pose,
                    old,
                    weight,
                    analytic: dst_velocities.map(|v| v[i]),
                    elapsed: 0.0,
                    prior_decay: None,
                };
                bone.transition = match config.mode {
                    TransitionMode::Spring => {
                        // Retain the exact source until time advances, even for analytic cuts.
                        Transition::Spring(Spring {
                            seed: pending,
                            start_tick: self.clock.elapsed_ticks,
                            halflife: config.halflife(i),
                        })
                    }
                    TransitionMode::DeadBlend => {
                        // Weight the change in residual once, at the cut. Applying
                        // the weight to alpha would also shrink the old residual.
                        let source = if weight < 1.0 {
                            pending.resolve(dst.velocity, scale).apply(dst, scale)
                        } else {
                            bone.output
                        };
                        Transition::DeadBlend(DeadBlend::new(source, dst.pose, config.dead_blend))
                    }
                };
            } else if let Transition::Spring(spring) = &mut bone.transition {
                if matches!(spring.seed, SpringSeed::Pending { .. }) {
                    spring.rebase(self.clock, scale, &mut cached_step);
                    spring.start_tick = self.clock.elapsed_ticks;
                    if let SpringSeed::Pending {
                        elapsed, analytic, ..
                    } = &mut spring.seed
                    {
                        *elapsed = 0.0;
                        *analytic = analytic.or_else(|| dst_velocities.map(|v| v[i]));
                    }
                }
            }
            bone.previous = dst;
            dead |= matches!(bone.transition, Transition::DeadBlend(_));
            self.active |= bone.transition != Transition::Inactive;
        }
        self.mode = if dead {
            TransitionMode::DeadBlend
        } else if self.active {
            TransitionMode::Spring
        } else {
            config.mode
        };
        self.has_prev_input = true;
    }

    /// Apply offsets to this tick's freshly sampled pose. Marks all local and model
    /// transforms dirty. Negative or non-finite `dt` in seconds acts as zero.
    ///
    /// # Panics
    ///
    /// Panics if the pose or supplied velocities differ in length from the state.
    pub fn update(
        &mut self,
        config: &InertializerConfig,
        pose: &mut Pose,
        in_velocities: Option<&[JointVelocity]>,
        dt: f32,
    ) {
        pose.mutate_locals_all(|locals| self.update_locals(config, locals, in_velocities, dt));
    }

    /// Apply the current offsets to fresh local samples. A zero step evaluates
    /// the current time and captures inputs without advancing the transition.
    /// `dt` is in seconds. Negative or non-finite values act as zero.
    ///
    /// # Panics
    /// All supplied slices must match the skeleton length.
    pub fn update_locals(
        &mut self,
        config: &InertializerConfig,
        locals: &mut [Transform],
        in_velocities: Option<&[JointVelocity]>,
        dt: f32,
    ) {
        assert_eq!(locals.len(), self.bones.len());
        if let Some(v) = in_velocities {
            assert_eq!(v.len(), locals.len());
        }
        let dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        let old_clock = self.clock;
        let skipped = (self.skipped_ticks as f32 * old_clock.fixed_dt).min(f32::MAX);
        let interval = (skipped + dt).min(f32::MAX);
        let rebase = dt > 0.0 && (old_clock.elapsed_ticks == u32::MAX || old_clock.fixed_dt != dt);
        if self.active && dt > 0.0 {
            if rebase {
                self.clock = Clock {
                    elapsed_ticks: 0,
                    fixed_dt: dt,
                };
            }
            self.clock.elapsed_ticks += 1;
        }
        let scale = config.inertialize_scale;
        self.active = false;
        let mut dead = false;
        let mut cached_step = None;
        let mut rebase_step = None;
        let duration = config.dead_blend.blend_duration;
        let mut cached_blend = None;
        for (i, (bone, local)) in self.bones.iter_mut().zip(locals).enumerate() {
            let analytic = in_velocities.map(|v| v[i]);
            let mut dst = Sample::input(
                *local,
                analytic,
                self.has_prev_input.then_some(bone.previous.pose),
                interval,
            );
            if interval == 0.0 && self.has_prev_input && dst.pose == bone.previous.pose {
                if analytic.is_none() {
                    dst.velocity = bone.previous.velocity;
                } else {
                    dst.velocity.scale = bone.previous.velocity.scale;
                }
            }
            let mut keep_origin = false;
            bone.output = match &mut bone.transition {
                Transition::Inactive => dst,
                Transition::Spring(spring) => {
                    let mut exact_source = None;
                    if let SpringSeed::Pending {
                        cut_src_out,
                        cut_dst_t0,
                        weight,
                        analytic: cut_velocity,
                        elapsed,
                        prior_decay,
                        ..
                    } = &mut spring.seed
                    {
                        *elapsed = (*elapsed + interval).min(f32::MAX);
                        if *elapsed == 0.0
                            && prior_decay.is_none()
                            && *weight == 1.0
                            && bone.previous.pose == *cut_dst_t0
                            && *local == *cut_dst_t0
                        {
                            let mut src = *cut_src_out;
                            if !scale {
                                src.pose.scale = dst.pose.scale;
                                src.velocity.scale = dst.velocity.scale;
                            }
                            exact_source = Some(src);
                        }
                        if *elapsed > EPS || (*elapsed > 0.0 && cut_velocity.is_some() && !scale) {
                            dst =
                                Sample::input(*local, analytic, Some(bone.previous.pose), *elapsed);
                            spring.seed =
                                SpringSeed::Ready(spring.seed.resolve(dst.velocity, scale));
                        } else {
                            keep_origin = true;
                        }
                    }
                    // Resolve the seed before rebasing. This also covers a change
                    // of step size on the first sample after a skip.
                    let halflife = config.halflife(i);
                    if rebase || halflife != spring.halflife {
                        spring.rebase(old_clock, scale, &mut rebase_step);
                        if !rebase {
                            spring.start_tick = old_clock.elapsed_ticks;
                        }
                        spring.halflife = halflife;
                    }
                    if let Some(src) = exact_source {
                        src
                    } else {
                        let offset = spring.at(self.clock, scale, &mut cached_step);
                        if matches!(spring.seed, SpringSeed::Ready(_))
                            && offset.settled(spring.halflife)
                        {
                            bone.transition = Transition::Inactive;
                            dst
                        } else {
                            offset.for_output().apply(dst, scale)
                        }
                    }
                }
                Transition::DeadBlend(blend) => {
                    blend.elapsed = (blend.elapsed + dt).min(f32::MAX);
                    if blend.elapsed < duration {
                        dead = true;
                        let key = blend.elapsed.to_bits();
                        let (alpha, slope) = match cached_blend {
                            Some((t, factors)) if t == key => factors,
                            _ => {
                                let u = blend.elapsed / duration;
                                let alpha = u * u * (3.0 - 2.0 * u);
                                let slope = 6.0 * u * (1.0 - u) / duration;
                                cached_blend = Some((key, (alpha, slope)));
                                (alpha, slope)
                            }
                        };
                        blend.sample(dst, alpha, slope, scale)
                    } else {
                        bone.transition = Transition::Inactive;
                        dst
                    }
                }
            };
            if !keep_origin || dst.pose == bone.previous.pose {
                bone.previous = dst;
            }
            *local = bone.output.pose;
            self.active |= bone.transition != Transition::Inactive;
        }
        self.has_prev_input = true;
        self.skipped_ticks = 0;
        self.mode = if dead {
            TransitionMode::DeadBlend
        } else if self.active {
            TransitionMode::Spring
        } else {
            config.mode
        };
        if !self.active {
            self.clock = Clock::default();
        }
    }

    /// Skip unobserved fixed steps of an uninterrupted spring transition. The
    /// next update evaluates the analytical solution directly from its seed.
    /// Supply a fresh destination sample (and preferably analytic velocities)
    /// before another cut. Use `dt = 0` to sample the end of the skipped interval.
    /// Keep the step duration constant across consecutive skips. Half-life changes
    /// apply at the start of each skipped interval.
    /// Without analytic velocities the next sample uses the average velocity
    /// over the entire gap, including its own `dt`. For accelerated motion or
    /// rotations spanning more than half a turn supply analytic velocities.
    /// A pending cut uses that same estimate as its initial destination rate.
    pub fn fast_forward_spring_ticks(
        &mut self,
        config: &InertializerConfig,
        ticks: u32,
        fixed_dt: f32,
    ) -> Result<(), FastForwardError> {
        if self.mode == TransitionMode::DeadBlend || config.mode == TransitionMode::DeadBlend {
            return Err(FastForwardError::UnsupportedForDeadBlend);
        }
        if !self.active {
            return Err(FastForwardError::Inactive);
        }
        if !fixed_dt.is_finite() || fixed_dt <= 0.0 {
            return Err(FastForwardError::InvalidFixedDt);
        }
        if ticks == 0 {
            return Ok(());
        }
        let reset_clock = self.clock.fixed_dt != fixed_dt;
        if reset_clock && self.skipped_ticks != 0 {
            return Err(FastForwardError::InvalidFixedDt);
        }
        let start = if reset_clock {
            0
        } else {
            self.clock.elapsed_ticks
        };
        let elapsed_ticks = start
            .checked_add(ticks)
            .ok_or(FastForwardError::TickOverflow)?;
        let mut cached_step = None;
        for (i, bone) in self.bones.iter_mut().enumerate() {
            if let Transition::Spring(s) = &mut bone.transition {
                let halflife = config.halflife(i);
                if reset_clock || halflife != s.halflife {
                    s.rebase(self.clock, config.inertialize_scale, &mut cached_step);
                    s.start_tick = start;
                    s.halflife = halflife;
                }
            }
        }
        self.clock = Clock {
            elapsed_ticks,
            fixed_dt,
        };
        self.skipped_ticks += ticks;
        Ok(())
    }
}

impl InertializerConfig {
    fn halflife(&self, i: usize) -> f32 {
        (self.default_halflife * self.bone_halflife_scale.get(i).copied().unwrap_or(1.0))
            .clamp(f32::MIN, f32::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{quat_angle_between, quat_from_axis_angle, quat_integrate_angular_velocity};
    use crate::{BoneId, CoordSystem, SkeletonBuilder};
    use core::f32::consts::{FRAC_PI_2, TAU};

    fn rig(n: usize) -> Skeleton {
        let mut builder = SkeletonBuilder::new(CoordSystem::default());
        for _ in 0..n {
            builder.add_bone(None, Transform::IDENTITY);
        }
        builder.build().unwrap().0
    }

    fn rotation(angle: f32) -> Transform {
        Transform::from_rotation(quat_from_axis_angle(Vec3::Z, angle))
    }

    #[track_caller]
    fn close(a: Vec3, b: Vec3, tolerance: f32) {
        let error = a - b;
        assert!(
            error.is_finite() && vec3_length(error) < tolerance,
            "{a:?} vs {b:?}"
        );
    }

    #[test]
    fn masked_pending_cut_keeps_displacement_but_restarts_velocity_interval() {
        let cfg = InertializerConfig {
            inertialize_scale: true,
            ..Default::default()
        };
        let mut state = InertializerState::new(&rig(1), cfg.mode);
        let source = Transform::from_translation(Vec3::X);
        state.seed_current_pose(&[source], None);
        state.trigger_transition(&cfg, &[Transform::IDENTITY], None, None);
        state.update_locals(&cfg, &mut [Transform::IDENTITY], None, EPS * 0.5);
        let new = Transform::new(100. * Vec3::X, rotation(1.).rotation, Vec3::splat(4.));
        state.trigger_transition(&cfg, &[new], None, Some(&[0.]));
        let mut frame = [new];
        state.update_locals(&cfg, &mut frame, None, 0.01);
        assert_eq!(state.bones[0].previous.velocity, Channels::default());
        assert!((100.9..101.).contains(&frame[0].translation.x));
        assert_eq!(frame[0].scale, new.scale);
        assert!(quat_angle_between(frame[0].rotation, new.rotation) < EPS);
    }

    #[test]
    fn zero_time_preserves_target_rate_and_exact_full_weight_source() {
        let cfg = InertializerConfig::default();
        let mut state = InertializerState::new(&rig(1), cfg.mode);
        let src = Transform::from_translation(Vec3::X);
        let dst = Transform::from_translation(Vec3::splat(1e30));
        let velocity = [JointVelocity {
            linear: Vec3::X,
            angular: Vec3::Z,
        }];
        for rates in [None, Some(velocity.as_slice())] {
            state.seed_current_pose(&[src], Some(&velocity));
            state.update_locals(&cfg, &mut [src], None, 0.);
            assert_eq!(state.bones[0].output.velocity.rotation, Vec3::Z);
            state.trigger_transition(&cfg, &[dst], rates, None);
            let before = state.bones[0].previous;
            for _ in 0..2 {
                let mut frame = [dst];
                state.update_locals(&cfg, &mut frame, None, 0.);
                assert_eq!(frame[0], src);
                assert_eq!(state.bones[0].output.velocity.translation, Vec3::X);
                assert_eq!(state.bones[0].previous, before);
            }
        }
    }

    #[test]
    fn zero_time_resampling_a_running_spring_preserves_all_rates() {
        let cfg = InertializerConfig {
            inertialize_scale: true,
            ..Default::default()
        };
        let mut state = InertializerState::new(&rig(1), cfg.mode);
        state.seed_current_pose(&[Transform::IDENTITY], None);
        state.trigger_transition(&cfg, &[Transform::from_translation(Vec3::X)], None, None);
        let target = Transform::new(Vec3::X * 1.25, rotation(0.2).rotation, Vec3::splat(1.2));
        state.update_locals(&cfg, &mut [target], None, 0.1);
        let before = state.clone();
        state.update_locals(&cfg, &mut [target], None, 0.);
        assert_eq!(state, before);
    }

    #[test]
    fn pose_seed_clears_padding_and_rejects_invalid_last_sample_atomically() {
        extern crate std;
        let mut state = InertializerState::new(&rig(2), TransitionMode::Spring);
        let padded = Transform {
            _pad0: f32::NAN,
            _pad1: 42.,
            ..Transform::IDENTITY
        };
        state.seed_current_pose(&[padded; 2], None);
        assert_eq!(state.bones[0].previous.pose, Transform::IDENTITY);
        assert_eq!(state.bones[0].output.pose, Transform::IDENTITY);
        let before = state.clone();
        let mut input = [Transform::from_translation(Vec3::Z); 2];
        input[1].rotation.w = 2.;
        assert!(
            std::panic::catch_unwind(core::panic::AssertUnwindSafe(
                || state.seed_current_pose(&input, None)
            ))
            .is_err()
        );
        assert_eq!(state, before);
        input[1] = Transform::IDENTITY;
        let mut rates = [JointVelocity::default(); 2];
        rates[1].angular.x = f32::INFINITY;
        assert_eq!(
            state.try_seed_current_pose(&input, Some(&rates)),
            Err(SeedPoseError::InvalidVelocity { bone: BoneId(1) })
        );
        assert_eq!(
            state.try_seed_current_pose(&input[..1], None),
            Err(SeedPoseError::BoneCountMismatch {
                expected: 2,
                actual: 1
            })
        );
        assert_eq!(
            state.try_seed_current_pose(&input, Some(&rates[..1])),
            Err(SeedPoseError::VelocityCountMismatch {
                expected: 2,
                actual: 1
            })
        );
        input[1].rotation.w = 2.0;
        assert_eq!(
            state.try_seed_current_pose(&input, None),
            Err(SeedPoseError::InvalidTransform { bone: BoneId(1) })
        );
        assert_eq!(state, before);
    }

    #[test]
    fn opposing_rate_uses_normal_operand_signs_even_if_product_underflows() {
        let cfg = DeadBlendConfig::default();
        let tiny = f32::from_bits(1);
        let h = cfg.halflives(Vec3::new(1e-25, -tiny, 1e-25), Vec3::new(-1e-25, 1., -tiny));
        assert_eq!(
            h,
            Vec3::new(
                cfg.opposing_halflife_min,
                cfg.halflife_min,
                cfg.halflife_min
            )
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn dead_blend_cut_snapshot_roundtrips_axis_boundary_and_checks_angle() {
        let config = InertializerConfig {
            mode: TransitionMode::DeadBlend,
            ..Default::default()
        };
        // sqrt rounds this vector to EPS even though its square exceeds EPS².
        let v = Vec3::new(EPS, 3.2e-10, 0.);
        assert_eq!(vec3_length(v), EPS);
        assert!(vec3_dot(v, v) > EPS * EPS);
        let boundary = Transform::from_rotation(Quat::from_xyzw(v.x, v.y, v.z, 1.));
        for target in [
            boundary,
            rotation(0.),
            rotation(EPS),
            rotation(1.5 * EPS),
            rotation(2. * EPS),
            rotation(0.75),
        ] {
            let mut state = InertializerState::new(&rig(1), config.mode);
            state.seed_current_pose(&[Transform::IDENTITY], None);
            state.trigger_transition(&config, &[target], None, None);
            let snapshot = || InertializerSnapshot {
                bones: state.bones.clone(),
                mode: state.mode,
                clock: state.clock,
                active: true,
                has_prev_input: true,
                skipped_ticks: 0,
            };
            assert_eq!(InertializerState::try_from(snapshot()).unwrap(), state);
            let mut bad = snapshot();
            let Transition::DeadBlend(ref mut d) = bad.bones[0].transition else {
                unreachable!()
            };
            d.unwrapped_angle += 0.1;
            assert!(InertializerState::try_from(bad).is_err());
        }
    }

    #[test]
    fn half_turn_offsets_and_dead_blends_ignore_subnormal_signs() {
        for s in [1e-20, 0.0, -0.0] {
            let from = Transform::from_rotation(Quat::from_xyzw(1.0, 0.0, 0.0, s));
            let to = Transform::from_rotation(Quat::from_xyzw(0.0, 1.0, 0.0, -s));
            let src = Sample::input(from, None, None, 0.0);
            let dst = Sample::input(to, None, None, 0.0);
            assert!(Offset::between(src, dst, false).displacement.rotation.z > 3.0);
            let mut blend = DeadBlend::new(src, to, DeadBlendConfig::default());
            assert!(blend.sample(dst, 0.5, 0.0, false).pose.rotation.y > 0.0);
        }
    }

    #[test]
    fn zero_rotation_matches_full_product_normalization_bits() {
        for q in [
            Quat::from_xyzw(0.1, 0.3, 0.9, 0.3),
            Quat::from_xyzw(1.0, 2.0, 3.0, 4.0),
            Quat::from_xyzw(-0.0, 0.0, -0.0, 1.0),
            Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
        ] {
            let dst = Sample::input(Transform::from_rotation(q), None, None, 0.0);
            let out = Offset::default().apply(dst, true);
            let reference = quat_normalize(quat_mul(quat_from_scaled_axis(Vec3::ZERO), q));
            assert_eq!(
                out.pose.rotation.to_array().map(f32::to_bits),
                reference.to_array().map(f32::to_bits)
            );
        }
    }

    #[test]
    fn scale_waits_for_differences_without_replacing_analytic_cut_rates() {
        let cfg = InertializerConfig {
            inertialize_scale: true,
            ..Default::default()
        };
        let mut state = InertializerState::new(&rig(1), cfg.mode);
        let mut start = [Transform::IDENTITY];
        state.update_locals(&cfg, &mut start, None, 0.0);
        let v = JointVelocity {
            linear: Vec3::X,
            angular: Vec3::Z,
        };
        state.trigger_transition(&cfg, &start, Some(&[v]), None);
        state.update_locals(&cfg, &mut start, Some(&[v]), 0.0);
        let mut end = [Transform::from_scale(Vec3::splat(1.1))];
        state.update_locals(&cfg, &mut end, Some(&[JointVelocity::default()]), 0.1);
        let Transition::Spring(Spring {
            seed: SpringSeed::Ready(offset),
            ..
        }) = state.bones[0].transition
        else {
            panic!("missing offset")
        };
        close(offset.derivative.scale, -Vec3::ONE, 1e-5);
        assert_eq!(offset.derivative.translation, -Vec3::X);
        assert_eq!(offset.derivative.rotation, -Vec3::Z);
        assert!(end[0].scale.x < 1.09);
    }

    #[test]
    fn pending_cut_accumulates_tiny_intervals_across_clock_changes() {
        let cfg = InertializerConfig::default();
        let mut state = InertializerState::new(&rig(1), cfg.mode);
        state.update_locals(&cfg, &mut [Transform::IDENTITY], None, 0.0);
        state.trigger_transition(&cfg, &[Transform::IDENTITY], None, None);
        for tick in 1..=2 {
            let mut frame = [Transform::from_translation(Vec3::X * (tick as f32 * EPS))];
            state.update_locals(&cfg, &mut frame, None, EPS * 0.5);
            assert!(matches!(
                state.bones[0].transition,
                Transition::Spring(Spring {
                    seed: SpringSeed::Pending { .. },
                    ..
                })
            ));
        }
        let mut frame = [Transform::from_translation(Vec3::X * (4.0 * EPS))];
        state.update_locals(&cfg, &mut frame, None, EPS);
        assert!(matches!(
            state.bones[0].transition,
            Transition::Spring(Spring {
                seed: SpringSeed::Ready(_),
                ..
            })
        ));
        assert_eq!(state.bones[0].previous.velocity.translation, Vec3::X * 2.0);
        assert!(frame[0].translation.x.abs() < 1e-9);
    }

    #[test]
    fn fast_forward_rebases_before_each_half_life_change() {
        for sampled in [false, true] {
            let (mut cfg, mut stepped) = seeded(TransitionMode::Spring);
            let advance = |state: &mut InertializerState, cfg: &InertializerConfig, dt| {
                let mut frame = [Transform::IDENTITY];
                state.update_locals(cfg, &mut frame, None, dt);
                frame
            };
            if sampled {
                advance(&mut stepped, &cfg, 0.1);
            }
            cfg.default_halflife = 1.0;
            let mut skipped = stepped.clone();
            skipped.fast_forward_spring_ticks(&cfg, 1, 0.1).unwrap();
            let reference = advance(&mut stepped, &cfg, 0.1);
            let mut first = skipped.clone();
            assert_eq!(advance(&mut first, &cfg, 0.0), reference);
            assert_eq!(first, stepped);
            cfg.bone_halflife_scale = Box::new([0.5]);
            skipped.fast_forward_spring_ticks(&cfg, 1, 0.1).unwrap();
            assert_eq!(
                advance(&mut skipped, &cfg, 0.0),
                advance(&mut stepped, &cfg, 0.1)
            );
            assert_eq!(skipped, stepped);
        }
    }

    #[test]
    fn dead_blend_unwraps_multiple_turns_in_both_directions() {
        for sign in [-1.0, 1.0] {
            let mut blend = DeadBlend::new(
                Sample::default(),
                Transform::IDENTITY,
                DeadBlendConfig::default(),
            );
            for degrees in [120.0_f32, 240.0, 360.0, 480.0, 600.0, 720.0, 840.0] {
                let angle = sign * degrees.to_radians();
                let dst = Sample::input(rotation(angle), None, None, 0.0);
                let out = blend.sample(dst, 0.5, 1.0, false);
                assert!(
                    quat_angle_between(out.pose.rotation, rotation(angle * 0.5).rotation) < 1e-5,
                    "{degrees}"
                );
                close(out.velocity.rotation, Vec3::Z * angle, 1e-4);
                #[cfg(feature = "serde")]
                assert!(blend.valid());
            }
        }
    }

    #[test]
    fn opposite_finite_extremes_cannot_poison_pose_or_history() {
        let rig = rig(1);
        for mode in [TransitionMode::Spring, TransitionMode::DeadBlend] {
            let cfg = InertializerConfig {
                mode,
                inertialize_scale: true,
                dead_blend: DeadBlendConfig {
                    blend_duration: 10.0,
                    halflife_min: 5.0,
                    opposing_halflife_min: 5.0,
                    halflife_max: 5.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut state = InertializerState::new(&rig, mode);
            let mut pose = Pose::from_rest(&rig);
            let m = Vec3::splat(f32::MAX);
            let src = Transform::new(m, rotation(1.0).rotation, m);
            let dst = Transform::new(-m, Quat::IDENTITY, -m);
            let v = JointVelocity {
                linear: m,
                angular: m,
            };
            state.update_locals(&cfg, &mut [src], Some(&[v]), 0.0);
            state.trigger_transition(
                &cfg,
                &[dst],
                Some(&[JointVelocity {
                    linear: -m,
                    angular: -m,
                }]),
                None,
            );
            for dt in [0.0, 0.01, 2.0] {
                pose.set_local(&rig, BoneId(0), dst);
                state.update(&cfg, &mut pose, Some(&[v]), dt);
                assert!(pose.locals()[0].is_finite());
                for sample in [state.bones[0].previous, state.bones[0].output] {
                    assert!(
                        sample.pose.is_finite()
                            && sample.velocity.translation.is_finite()
                            && sample.velocity.rotation.is_finite()
                            && sample.velocity.scale.is_finite()
                    );
                }
            }
        }
    }

    #[test]
    fn spatial_velocity_from_pose_differences_is_continuous_at_both_cuts() {
        let skeleton = rig(1);
        let config = InertializerConfig {
            default_halflife: 0.4,
            ..Default::default()
        };
        let mut state = InertializerState::new(&skeleton, config.mode);
        let mut pose = Pose::from_rest(&skeleton);
        let bone = BoneId(0);
        let h = 0.001;
        let source = rotation(FRAC_PI_2).rotation;
        let mut frame = |state: &mut InertializerState, q, w, dt| {
            pose.set_local_rotation(&skeleton, bone, q);
            let v = JointVelocity {
                angular: w,
                ..Default::default()
            };
            state.update(&config, &mut pose, Some(&[v]), dt);
            pose.local(bone).rotation
        };
        // Second-order one-sided differences remove the acceleration term.
        let derivative = |a, b, c, dt| {
            2.0 * quat_differentiate_angular_velocity(b, a, dt)
                - quat_differentiate_angular_velocity(c, a, 2.0 * dt)
        };
        let mut history = [Quat::IDENTITY; 3];
        for (i, q) in history.iter_mut().enumerate() {
            let input = quat_integrate_angular_velocity(Vec3::X, source, (i as f32 - 2.0) * h);
            *q = frame(&mut state, input, Vec3::X, h);
        }
        for (base, w) in [
            (Quat::IDENTITY, Vec3::Y * 0.3),
            (
                quat_from_axis_angle(Vec3::Y, 1.8),
                Vec3::new(0.2, -0.6, 0.7),
            ),
        ] {
            let [before2, before, cut] = history;
            let left = -derivative(cut, before, before2, h);
            if base == Quat::IDENTITY {
                close(left, Vec3::X, 1e-3);
            }
            let v = JointVelocity {
                angular: w,
                ..Default::default()
            };
            state.trigger_transition(&config, &[Transform::from_rotation(base)], Some(&[v]), None);
            let at_cut = frame(&mut state, base, w, 0.0);
            assert!(quat_angle_between(cut, at_cut) < 1e-6);
            close(state.bones[0].output.velocity.rotation, left, 1e-3);
            let mut advance = |tick: i32| {
                let q = quat_integrate_angular_velocity(w, base, tick as f32 * h);
                frame(&mut state, q, w, h)
            };
            let right = derivative(at_cut, advance(1), advance(2), h);
            close(left, right, 1e-3);
            for tick in 3..=80 {
                history.rotate_left(1);
                history[2] = advance(tick);
            }
        }
    }

    #[test]
    fn pose_marks_both_dirty_sets_and_never_differences_across_cuts() {
        let skeleton = rig(2);
        let config = InertializerConfig::default();
        let mut state = InertializerState::new(&skeleton, config.mode);
        let mut pose = Pose::from_rest(&skeleton);
        state.update(&config, &mut pose, None, 0.02);
        for id in [BoneId(0), BoneId(1)] {
            assert!(pose.is_local_dirty(id) && pose.is_model_dirty(id));
        }
        assert_eq!(state.bones[0].output.velocity, Channels::default());
        let mut target = [rotation(1.5); 2];
        target[0].translation = Vec3::X * 100.0;
        state.trigger_transition(&config, &target, None, Some(&[0.0, 0.0]));
        state.update_locals(&config, &mut target, None, 0.02);
        assert_eq!(state.bones[0].output.velocity, Channels::default());
        target[0].translation.x += 0.5;
        target[0].rotation = rotation(1.6).rotation;
        state.update_locals(&config, &mut target, None, 0.02);
        close(
            state.bones[0].output.velocity.translation,
            Vec3::X * 25.0,
            1e-5,
        );
        close(state.bones[0].output.velocity.rotation, Vec3::Z * 5.0, 1e-5);
        state.update_locals(&config, &mut [Transform::IDENTITY; 2], None, 0.0);
        assert_eq!(state.bones[0].output.velocity, Channels::default());
        state.reset();
        assert_eq!(state, InertializerState::new(&skeleton, config.mode));
    }

    #[test]
    fn masks_preserve_independent_clocks_and_mix_new_offsets() {
        let skeleton = rig(3);
        let config = InertializerConfig {
            inertialize_scale: true,
            ..Default::default()
        };
        let mut state = InertializerState::new(&skeleton, config.mode);
        let source = Transform::new(Vec3::X, rotation(1.0).rotation, Vec3::splat(2.0));
        state.update_locals(&config, &mut [source; 3], None, 0.01);
        state.trigger_transition(&config, skeleton.rest_locals(), None, None);
        let mut first = [Transform::IDENTITY; 3];
        state.update_locals(&config, &mut first, None, 0.05);
        let mut uninterrupted = state.clone();
        let target = Transform::new(Vec3::Y, rotation(-0.5).rotation, Vec3::splat(3.0));
        let mut next = [Transform::IDENTITY, target, target];
        state.trigger_transition(&config, &next, None, Some(&[0.0, 0.5, 1.0]));
        let mut cut = next;
        state.update_locals(&config, &mut cut, None, 0.0);
        assert_eq!(cut[0], first[0]);
        close(
            cut[1].translation,
            first[1].translation + Vec3::Y * 0.5,
            1e-6,
        );
        close(cut[2].translation, first[2].translation, 1e-6);
        close(cut[2].scale, first[2].scale, 1e-6);
        assert!(quat_angle_between(cut[2].rotation, first[2].rotation) < 1e-6);
        state.update_locals(&config, &mut next, None, 0.05);
        let mut reference = [Transform::IDENTITY; 3];
        uninterrupted.update_locals(&config, &mut reference, None, 0.05);
        assert_eq!(next[0], reference[0]);
        assert_eq!(state.bones[0], uninterrupted.bones[0]);
    }

    #[test]
    fn optional_scale_uses_input_history_even_with_analytic_joint_velocities() {
        let skeleton = rig(2);
        for enabled in [false, true] {
            let config = InertializerConfig {
                inertialize_scale: enabled,
                bone_halflife_scale: Box::new([1.0, 2.0]),
                ..Default::default()
            };
            let mut state = InertializerState::new(&skeleton, config.mode);
            let v = [JointVelocity::default(); 2];
            state.update_locals(&config, &mut [Transform::IDENTITY; 2], Some(&v), 0.1);
            state.update_locals(
                &config,
                &mut [Transform::from_scale(Vec3::splat(2.0)); 2],
                Some(&v),
                0.1,
            );
            state.trigger_transition(&config, skeleton.rest_locals(), Some(&v), None);
            let mut locals = [Transform::IDENTITY; 2];
            state.update_locals(&config, &mut locals, Some(&v), 0.1);
            if enabled {
                let (offset, speed) =
                    crate::spring_damper::decay_spring_damper_exact_f32(1.0, 10.0, 0.1, 0.1);
                close(locals[0].scale, Vec3::splat(1.0 + offset), 1e-6);
                close(
                    state.bones[0].output.velocity.scale,
                    Vec3::splat(speed),
                    1e-6,
                );
                assert!(locals[1].scale.x > locals[0].scale.x);
            } else {
                assert_eq!(locals, [Transform::IDENTITY; 2]);
            }
        }
    }

    fn seeded(mode: TransitionMode) -> (InertializerConfig, InertializerState) {
        let config = InertializerConfig {
            mode,
            ..Default::default()
        };
        let mut state = InertializerState::new(&rig(1), mode);
        let source = Transform::new(Vec3::X, rotation(FRAC_PI_2).rotation, Vec3::ONE);
        let v = JointVelocity {
            linear: Vec3::X * 20.0,
            angular: Vec3::Y,
        };
        state.update_locals(&config, &mut [source], Some(&[v]), 0.0);
        state.trigger_transition(&config, &[Transform::IDENTITY], None, None);
        (config, state)
    }

    #[test]
    fn dead_blend_brakes_high_speed_opposing_axes_and_finishes_exactly() {
        let displacement = |minimum| {
            let (mut cfg, mut state) = seeded(TransitionMode::DeadBlend);
            cfg.dead_blend.opposing_halflife_min = minimum;
            state.trigger_transition(&cfg, &[Transform::IDENTITY], None, None);
            let mut frame = [Transform::IDENTITY];
            state.update_locals(&cfg, &mut frame, None, 0.05);
            let mut end = [Transform::IDENTITY];
            state.update_locals(&cfg, &mut end, None, 0.2);
            assert_eq!(end, [Transform::IDENTITY]);
            assert!(!state.is_active());
            frame[0].translation.x - 1.0
        };
        let tight = displacement(0.04);
        assert!(tight > 0.0 && tight < displacement(0.1) * 0.85);
        let cfg = DeadBlendConfig::default();
        close(
            cfg.halflives(Vec3::new(-1.0, -2.0, 2.0), Vec3::new(20.0, -1.0, 1.0)),
            Vec3::new(0.04, 0.6, 0.6),
            1e-6,
        );
        let (delta, _) = extrapolate(Vec3::Y, Vec3::splat(1e15), 0.1);
        assert_eq!(delta, Vec3::Y * 0.1);
    }

    #[test]
    fn dead_blend_tracks_relative_rotation_beyond_a_half_turn() {
        let cfg = InertializerConfig {
            mode: TransitionMode::DeadBlend,
            ..Default::default()
        };
        let mut state = InertializerState::new(&rig(1), cfg.mode);
        state.update_locals(&cfg, &mut [Transform::IDENTITY], None, 0.0);
        state.trigger_transition(&cfg, &[Transform::IDENTITY], None, None);
        let first = rotation(TAU / 3.0);
        state.update_locals(&cfg, &mut [first], None, 0.0625);
        let mut second = [rotation(TAU * 2.0 / 3.0)];
        state.update_locals(&cfg, &mut second, None, 0.0625);
        assert!(quat_angle_between(second[0].rotation, first.rotation) < 1e-5);
        assert_eq!(
            state.fast_forward_spring_ticks(&cfg, 2, 0.01),
            Err(FastForwardError::UnsupportedForDeadBlend)
        );
    }

    #[test]
    fn retained_dead_blend_blocks_skip_until_its_last_sample() {
        let mut cfg = InertializerConfig {
            mode: TransitionMode::DeadBlend,
            ..Default::default()
        };
        let mut state = InertializerState::new(&rig(2), cfg.mode);
        state.update_locals(&cfg, &mut [rotation(1.0); 2], None, 0.0);
        let dst = [Transform::IDENTITY; 2];
        state.trigger_transition(&cfg, &dst, None, None);
        cfg.mode = TransitionMode::Spring;
        state.trigger_transition(&cfg, &dst, None, Some(&[1.0, 0.0]));
        for _ in 0..2 {
            assert_eq!(
                state.fast_forward_spring_ticks(&cfg, 1, 0.125),
                Err(FastForwardError::UnsupportedForDeadBlend)
            );
            let mut frame = dst;
            state.update_locals(&cfg, &mut frame, None, 0.125);
        }
        assert_eq!(state.fast_forward_spring_ticks(&cfg, 1, 0.125), Ok(()));
    }

    #[test]
    fn shared_steps_match_independent_bones_across_masked_cuts_and_rebases() {
        let scales = [1.0, 1.0, 0.5, 0.5, 1.0];
        let mask = [0.0, 1.0, 1.0, 1.0, 0.0];
        for mode in [TransitionMode::Spring, TransitionMode::DeadBlend] {
            let cfg = InertializerConfig {
                mode,
                bone_halflife_scale: scales.into(),
                ..Default::default()
            };
            let mut batch = InertializerState::new(&rig(5), mode);
            let mut singles = scales.map(|scale| {
                let mut single = cfg.clone();
                single.bone_halflife_scale = [scale].into();
                (single, InertializerState::new(&rig(1), mode))
            });
            for (frame, dt) in [0.0, 0.01, 0.02, 0.02, 0.02, 0.0, 0.01]
                .into_iter()
                .enumerate()
            {
                let mut locals = core::array::from_fn::<_, 5, _>(|i| {
                    let mut t = rotation(frame as f32 * 0.1);
                    t.translation.x = (frame * (i + 1)) as f32;
                    t
                });
                let cut = match frame {
                    1 => Some([1.0; 5]),
                    3 => Some(mask),
                    _ => None,
                };
                if let Some(weights) = cut {
                    batch.trigger_transition(&cfg, &locals, None, Some(&weights));
                }
                for (i, (single, state)) in singles.iter_mut().enumerate() {
                    if let Some(weights) = cut {
                        state.trigger_transition(single, &[locals[i]], None, Some(&[weights[i]]));
                    }
                    state.update_locals(single, &mut [locals[i]], None, dt);
                }
                batch.update_locals(&cfg, &mut locals, None, dt);
                for (bone, (_, state)) in batch.bones.iter().zip(&singles) {
                    assert_eq!(*bone, state.bones[0]);
                }
            }
        }
    }

    #[test]
    fn changing_step_duration_keeps_the_elapsed_motion() {
        let (cfg, mut state) = seeded(TransitionMode::Spring);
        let mut reference = state.clone();
        let mut expected = [Transform::IDENTITY];
        reference.update_locals(&cfg, &mut expected, None, 0.125);
        state.update_locals(&cfg, &mut [Transform::IDENTITY], None, 0.0625);
        state.fast_forward_spring_ticks(&cfg, 3, 0.015625).unwrap();
        let mut actual = [Transform::IDENTITY];
        state.update_locals(&cfg, &mut actual, None, 0.015625);
        close(actual[0].translation, expected[0].translation, 1e-5);
        assert!(quat_angle_between(actual[0].rotation, expected[0].rotation) < 1e-5);
        close(
            state.bones[0].output.velocity.rotation,
            reference.bones[0].output.velocity.rotation,
            1e-5,
        );
    }

    #[test]
    fn rollback_reuses_storage_and_replays_output_bits_in_both_modes() {
        for mode in [TransitionMode::Spring, TransitionMode::DeadBlend] {
            let (config, mut state) = seeded(mode);
            let step = |s: &mut InertializerState, i: usize| {
                let mut t = [rotation(i as f32 * 0.22)];
                t[0].translation.y = i as f32 * 0.031;
                s.update_locals(&config, &mut t, None, 0.01);
                t[0]
            };
            for i in 1..=5 {
                step(&mut state, i);
            }
            let snapshot = state.clone();
            let storage = state.bones.as_ptr();
            let expected: [_; 15] = core::array::from_fn(|i| step(&mut state, i + 6));
            let final_state = state.clone();
            state.reset();
            state.copy_from(&snapshot);
            for (i, original) in expected.iter().enumerate() {
                let replay = step(&mut state, i + 6);
                assert_eq!(
                    replay.rotation.to_array().map(f32::to_bits),
                    original.rotation.to_array().map(f32::to_bits)
                );
                assert_eq!(
                    replay.translation.to_array().map(f32::to_bits),
                    original.translation.to_array().map(f32::to_bits)
                );
            }
            assert_eq!(storage, state.bones.as_ptr());
            assert_eq!(state, final_state);
        }
    }

    #[test]
    fn spring_skip_matches_individual_ticks_and_rejects_invalid_requests() {
        let (cfg, mut skipped) = seeded(TransitionMode::Spring);
        let dt = 1.0 / 120.0;
        let mut reference = skipped.clone();
        let v = [JointVelocity {
            linear: Vec3::Y,
            angular: Vec3::Z,
        }];
        let step = |state: &mut InertializerState, tick: u32, dt: f32| {
            let t = tick as f32 / 120.0;
            let mut input = [Transform::new(Vec3::Y * t, rotation(t).rotation, Vec3::ONE)];
            state.update_locals(&cfg, &mut input, Some(&v), dt);
            input[0]
        };
        for tick in 1..=4 {
            step(&mut reference, tick, dt);
            step(&mut skipped, tick, dt);
        }
        skipped.fast_forward_spring_ticks(&cfg, 10, dt).unwrap();
        skipped.fast_forward_spring_ticks(&cfg, 17, dt).unwrap();
        for tick in 5..31 {
            step(&mut reference, tick, dt);
        }
        assert_eq!(step(&mut reference, 31, dt), step(&mut skipped, 31, 0.0));
        assert_eq!(reference, skipped);
        assert_eq!(
            skipped.fast_forward_spring_ticks(&cfg, 1, 0.0),
            Err(FastForwardError::InvalidFixedDt)
        );
        assert_eq!(
            skipped.fast_forward_spring_ticks(&cfg, u32::MAX, dt),
            Err(FastForwardError::TickOverflow)
        );
        assert_eq!(reference, skipped);
        skipped.reset();
        assert_eq!(
            skipped.fast_forward_spring_ticks(&cfg, 1, dt),
            Err(FastForwardError::Inactive)
        );
    }
    #[test]
    fn subthreshold_displacement_can_restore_velocity_after_two_ticks() {
        let cfg = InertializerConfig::default();
        let mut stepped = InertializerState::new(&rig(1), cfg.mode);
        let mut src = [Transform::from_translation(Vec3::X * 5e-7)];
        let dst = [Transform::IDENTITY];
        stepped.update_locals(&cfg, &mut src, None, 0.0);
        stepped.trigger_transition(&cfg, &dst, None, None);
        let mut skipped = stepped.clone();
        let mut frame = dst;
        stepped.update_locals(&cfg, &mut frame, None, 0.01);
        assert!(stepped.is_active());
        assert_eq!(frame, dst);
        assert_eq!(stepped.bones[0].output.velocity.translation, Vec3::ZERO);
        frame = dst;
        stepped.update_locals(&cfg, &mut frame, None, 0.01);
        let mut end = dst;
        skipped.fast_forward_spring_ticks(&cfg, 2, 0.01).unwrap();
        skipped.update_locals(&cfg, &mut end, None, 0.0);
        assert_eq!(frame, end);
        assert!(skipped.is_active());
        let speed = |s: &InertializerState| s.bones[0].output.velocity.translation.x;
        assert!(speed(&stepped) < -EPS);
        assert_eq!(speed(&stepped).to_bits(), speed(&skipped).to_bits());
        assert_eq!(stepped, skipped);
        for _ in 0..200 {
            frame = dst;
            stepped.update_locals(&cfg, &mut frame, None, 0.01);
        }
        skipped.fast_forward_spring_ticks(&cfg, 200, 0.01).unwrap();
        end = dst;
        skipped.update_locals(&cfg, &mut end, None, 0.0);
        assert!(!stepped.is_active());
        assert_eq!(stepped, skipped);
    }

    #[test]
    fn first_destination_interval_finishes_the_cut_even_after_a_zero_step() {
        let cfg = InertializerConfig {
            inertialize_scale: true,
            ..Default::default()
        };
        let mut state = InertializerState::new(&rig(1), cfg.mode);
        let mut frame = [Transform::IDENTITY];
        state.update_locals(&cfg, &mut frame, None, 0.01);
        state.trigger_transition(&cfg, &frame, None, None);
        state.update_locals(&cfg, &mut frame, None, 0.0);
        assert!(state.is_active());
        frame[0].translation.x = 0.01;
        frame[0].scale.y = 1.01;
        state.update_locals(&cfg, &mut frame, None, 0.01);
        assert!((frame[0].translation.x - 0.0012945).abs() < 1e-7);
        assert!((frame[0].scale.y - 1.0012945).abs() < 2e-7);
    }

    #[test]
    fn inferred_noncollinear_cut_velocity_matches_analytic_seeding() {
        let cfg = InertializerConfig::default();
        let mut inferred = InertializerState::new(&rig(1), cfg.mode);
        let source_v = JointVelocity {
            angular: Vec3::X,
            ..Default::default()
        };
        inferred.update_locals(&cfg, &mut [rotation(FRAC_PI_2)], Some(&[source_v]), 0.01);
        let mut analytic = inferred.clone();
        let dst = [Transform::IDENTITY];
        let v = JointVelocity {
            angular: Vec3::Y * 2.0,
            ..Default::default()
        };
        inferred.trigger_transition(&cfg, &dst, None, None);
        analytic.trigger_transition(&cfg, &dst, Some(&[v]), None);
        let mut a = [Transform::from_rotation(quat_from_scaled_axis(
            v.angular * 0.01,
        ))];
        let mut b = a;
        inferred.update_locals(&cfg, &mut a, None, 0.01);
        analytic.update_locals(&cfg, &mut b, Some(&[v]), 0.01);
        assert!(quat_angle_between(a[0].rotation, b[0].rotation) < 1e-6);
        close(
            inferred.bones[0].output.velocity.rotation,
            analytic.bones[0].output.velocity.rotation,
            1e-5,
        );
    }

    #[test]
    fn finite_differences_guard_overflow_per_axis() {
        let a = Vec3::new(-f32::MAX, 1.0, 0.0);
        let b = Vec3::new(f32::MAX, 2.0, f32::MAX);
        assert_eq!(difference(b, a, 0.5), Vec3::Y * 2.0);
        assert_eq!(difference(b, a, 2.0).x, f32::MAX);
        let cfg = InertializerConfig::default();
        let mut state = InertializerState::new(&rig(1), cfg.mode);
        state.update_locals(&cfg, &mut [Transform::IDENTITY], None, 0.0);
        state.trigger_transition(&cfg, &[Transform::IDENTITY], None, None);
        let mut target = [Transform::from_translation(b)];
        state.update_locals(&cfg, &mut target, None, 0.01);
        assert!(target[0].is_finite());
        assert!(state.bones[0].output.velocity.translation.is_finite());
    }

    #[test]
    fn skipped_moving_inputs_recover_velocity_before_a_second_cut() {
        let cfg = InertializerConfig::default();
        let mut stepped = InertializerState::new(&rig(1), cfg.mode);
        let dt = 0.015625;
        let input = |i: u32| [Transform::from_translation(Vec3::X * (i as f32 * dt))];
        stepped.update_locals(&cfg, &mut input(0), None, dt);
        stepped.trigger_transition(&cfg, &input(0), None, None);
        let mut skipped = stepped.clone();
        for i in 1..=10 {
            stepped.update_locals(&cfg, &mut input(i), None, dt);
        }
        skipped.fast_forward_spring_ticks(&cfg, 4, dt).unwrap();
        let pending = skipped.clone();
        assert_eq!(
            skipped.fast_forward_spring_ticks(&cfg, 1, dt * 2.0),
            Err(FastForwardError::InvalidFixedDt)
        );
        assert_eq!(skipped, pending);
        skipped.update_locals(&cfg, &mut input(4), None, 0.0);
        skipped.fast_forward_spring_ticks(&cfg, 5, dt).unwrap();
        skipped.update_locals(&cfg, &mut input(10), None, dt);
        assert_eq!(skipped, stepped);
        assert_eq!(skipped.bones[0].previous.velocity.translation, Vec3::X);
        for state in [&mut stepped, &mut skipped] {
            state.trigger_transition(&cfg, &input(0), None, None);
            state.update_locals(&cfg, &mut input(0), None, dt);
        }
        assert_eq!(skipped, stepped);
    }

    #[test]
    fn dead_blend_seeds_hemisphere_at_the_cut() {
        let cfg = InertializerConfig {
            mode: TransitionMode::DeadBlend,
            ..Default::default()
        };
        let mut state = InertializerState::new(&rig(1), cfg.mode);
        state.update_locals(&cfg, &mut [Transform::IDENTITY], None, 0.0);
        state.trigger_transition(&cfg, &[rotation(170_f32.to_radians())], None, None);
        let mut frame = [rotation(190_f32.to_radians())];
        state.update_locals(&cfg, &mut frame, None, 0.125);
        assert!(
            quat_angle_between(frame[0].rotation, rotation(95_f32.to_radians()).rotation) < 1e-5
        );
    }

    #[test]
    fn partial_mask_takes_the_short_arc_and_mixes_spatial_rates() {
        let cfg = InertializerConfig::default();
        let mut state = InertializerState::new(&rig(1), cfg.mode);
        let a = 179_f32.to_radians();
        let v = JointVelocity {
            angular: Vec3::X,
            ..Default::default()
        };
        state.update_locals(&cfg, &mut [rotation(a)], Some(&[v]), 0.0);
        state.trigger_transition(
            &cfg,
            &[Transform::IDENTITY],
            Some(&[JointVelocity::default()]),
            None,
        );
        let dst = rotation(2.0 * a);
        let w = JointVelocity {
            angular: Vec3::Y,
            ..Default::default()
        };
        state.trigger_transition(&cfg, &[dst], Some(&[w]), Some(&[0.5]));
        let mut frame = [dst];
        state.update_locals(&cfg, &mut frame, Some(&[w]), 0.0);
        let offset = quat_mul(frame[0].rotation, dst.rotation.conjugate());
        assert!(offset.w.abs() < 1e-5);
        let expected = Vec3::X - quat_mul_vec3(rotation(-a).rotation, Vec3::Y) * 0.5
            + quat_mul_vec3(offset, Vec3::Y);
        close(state.bones[0].output.velocity.rotation, expected, 1e-5);
    }

    #[test]
    fn partial_dead_blend_retrigger_keeps_the_existing_residual_in_either_mode() {
        for mode in [TransitionMode::DeadBlend, TransitionMode::Spring] {
            let (mut cfg, mut state) = seeded(TransitionMode::DeadBlend);
            let mut frame = [Transform::IDENTITY];
            state.update_locals(&cfg, &mut frame, None, 0.0625);
            let before = state.bones[0].output;
            cfg.mode = mode;
            frame = [Transform::IDENTITY];
            state.trigger_transition(&cfg, &frame, None, Some(&[0.5]));
            state.update_locals(&cfg, &mut frame, None, 0.0);
            close(frame[0].translation, before.pose.translation, 1e-6);
            assert!(quat_angle_between(frame[0].rotation, before.pose.rotation) < 1e-6);
            close(
                state.bones[0].output.velocity.rotation,
                before.velocity.rotation,
                1e-5,
            );
            close(
                state.bones[0].output.velocity.translation,
                before.velocity.translation,
                1e-5,
            );
        }
    }

    #[test]
    fn full_turn_uses_the_last_axis_and_keeps_the_rate_bounded() {
        let cfg = InertializerConfig {
            mode: TransitionMode::DeadBlend,
            ..Default::default()
        };
        let mut state = InertializerState::new(&rig(1), cfg.mode);
        state.update_locals(&cfg, &mut [Transform::IDENTITY], None, 0.0);
        state.trigger_transition(&cfg, &[Transform::IDENTITY], None, None);
        for (i, degrees) in [120_f32, 240.0, 360.0, 375.0].into_iter().enumerate() {
            let mut frame = [rotation(degrees.to_radians())];
            let v = JointVelocity {
                angular: Vec3::X + Vec3::Z,
                ..Default::default()
            };
            state.update_locals(&cfg, &mut frame, Some(&[v]), 0.03125);
            let u = (i + 1) as f32 / 8.0;
            let expected = rotation(degrees.to_radians() * (u * u * (3.0 - 2.0 * u)));
            assert!(
                quat_angle_between(frame[0].rotation, expected.rotation) < 1e-5,
                "{degrees}"
            );
            let rate = state.bones[0].output.velocity.rotation;
            assert!(
                rate.is_finite() && vec3_length(rate) < 100.0,
                "{degrees}: {rate:?}"
            );
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn snapshot_rejects_nonfinite_samples_offsets_and_invalid_tracking() {
        fn check(mode: TransitionMode, change: impl FnOnce(&mut BoneState)) {
            let (_, mut state) = seeded(mode);
            change(&mut state.bones[0]);
            let snapshot = InertializerSnapshot {
                bones: state.bones,
                mode,
                clock: state.clock,
                active: true,
                has_prev_input: true,
                skipped_ticks: 0,
            };
            assert!(InertializerState::try_from(snapshot).is_err());
        }
        let bad = Quat::from_xyzw(0.0, 0.0, 0.0, 2.0);
        check(TransitionMode::Spring, |b| b.previous.pose.rotation = bad);
        check(TransitionMode::Spring, |b| {
            b.output.velocity.translation.x = f32::INFINITY
        });
        check(TransitionMode::Spring, |b| {
            b.previous.pose.scale.z = f32::NAN
        });
        for case in 0..7 {
            check(TransitionMode::Spring, |b| {
                let Transition::Spring(s) = &mut b.transition else {
                    unreachable!()
                };
                let SpringSeed::Pending {
                    cut_src_out,
                    cut_dst_t0,
                    old,
                    weight,
                    analytic,
                    elapsed,
                    ..
                } = &mut s.seed
                else {
                    unreachable!()
                };
                match case {
                    0 => cut_src_out.velocity.scale.y = f32::NAN,
                    1 => cut_dst_t0.rotation = bad,
                    2 => old.derivative.rotation.x = f32::INFINITY,
                    3 => *weight = f32::NAN,
                    4 => {
                        *analytic = Some(JointVelocity {
                            angular: Vec3::NAN,
                            ..Default::default()
                        })
                    }
                    5 => *elapsed = f32::INFINITY,
                    _ => {
                        old.displacement.scale.x = f32::NAN;
                        s.seed = SpringSeed::Ready(*old);
                    }
                }
            });
        }
        for case in 0..9 {
            check(TransitionMode::DeadBlend, |b| {
                let Transition::DeadBlend(d) = &mut b.transition else {
                    unreachable!()
                };
                match case {
                    0 => d.halflives.translation.x = 0.0,
                    1 => d.halflives.rotation.z = -1.0,
                    2 => d.halflives.scale.y = f32::INFINITY,
                    3 => d.prev_slerp_delta = bad,
                    4 => d.last_slerp_axis = Vec3::ONE,
                    5 => d.last_slerp_axis = Vec3::NAN,
                    6 => d.source.pose.translation.z = f32::NAN,
                    7 => d.unwrapped_angle = f32::NAN,
                    _ => d.source.velocity.rotation.y = f32::INFINITY,
                }
            });
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn snapshot_validation_rejects_corrupt_activity_mode_and_clock() {
        fn snapshot(mode: TransitionMode) -> InertializerSnapshot {
            let (_, s) = seeded(mode);
            InertializerSnapshot {
                bones: s.bones,
                mode: s.mode,
                clock: s.clock,
                active: s.active,
                has_prev_input: s.has_prev_input,
                skipped_ticks: s.skipped_ticks,
            }
        }
        let spring = || snapshot(TransitionMode::Spring);
        assert!(InertializerState::try_from(spring()).is_ok());
        let mut missing = spring();
        missing.bones = Box::default();
        let mut future_origin = spring();
        if let Transition::Spring(s) = &mut future_origin.bones[0].transition {
            s.start_tick = 1;
        }
        let mut invalid_clock = spring();
        invalid_clock.clock.elapsed_ticks = 1;
        let mut invalid_skip = spring();
        invalid_skip.skipped_ticks = 1;
        let mut hidden = spring();
        hidden.active = false;
        let mut wrong_mode = snapshot(TransitionMode::DeadBlend);
        wrong_mode.mode = TransitionMode::Spring;
        for corrupted in [
            missing,
            future_origin,
            invalid_clock,
            invalid_skip,
            hidden,
            wrong_mode,
        ] {
            assert!(InertializerState::try_from(corrupted).is_err());
        }
    }

    #[test]
    fn mismatched_restore_leaves_all_inertializer_fields_unchanged() {
        extern crate std;
        let (_, mut state) = seeded(TransitionMode::DeadBlend);
        let before = state.clone();
        let other = InertializerState::new(&rig(2), TransitionMode::Spring);
        let result =
            std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| state.copy_from(&other)));
        assert!(result.is_err());
        assert_eq!(state, before);
    }

    #[test]
    fn seed_current_pose_clears_stale_history_and_inherits_velocity() {
        extern crate std;
        let dt = 1.0 / 60.0;
        for mode in [TransitionMode::Spring, TransitionMode::DeadBlend] {
            let config = InertializerConfig {
                mode,
                default_halflife: 0.15,
                ..Default::default()
            };
            let mut state = InertializerState::new(&rig(1), mode);
            let mut old_anim = [Transform::from_translation(Vec3::X * -10.0)];
            state.update_locals(&config, &mut old_anim, None, dt);
            let mut cut_target = [Transform::from_translation(Vec3::X * -5.0)];
            state.trigger_transition(&config, &cut_target, None, None);
            state.update_locals(&config, &mut cut_target, None, dt);
            if mode == TransitionMode::Spring {
                state.fast_forward_spring_ticks(&config, 4, dt).unwrap();
            }

            let ragdoll = [Transform::from_translation(Vec3::X * 2.0)];
            let still_vel = [JointVelocity::default()];
            let moving_vel = [JointVelocity {
                linear: Vec3::X * 6.0,
                angular: Vec3::Y * 4.0,
            }];

            let mut state_still = state.clone();
            state_still.seed_current_pose(&ragdoll, Some(&still_vel));
            assert!(!state_still.is_active());

            state.seed_current_pose(&ragdoll, Some(&moving_vel));
            assert!(!state.is_active());

            #[cfg(feature = "serde")]
            {
                let snap = InertializerSnapshot {
                    bones: state.bones.clone(),
                    mode: state.mode,
                    clock: state.clock,
                    active: state.active,
                    has_prev_input: state.has_prev_input,
                    skipped_ticks: state.skipped_ticks,
                };
                assert!(InertializerState::try_from(snap).is_ok());
            }

            let mut out_still = [Transform::IDENTITY];
            let mut out_moving = [Transform::IDENTITY];
            state_still.trigger_transition(&config, &out_still, None, None);
            state.trigger_transition(&config, &out_moving, None, None);
            assert!(state_still.is_active() && state.is_active());

            state_still.update_locals(&config, &mut out_still, None, dt);
            state.update_locals(&config, &mut out_moving, None, dt);

            // Must blend from the seeded ragdoll pose (+2.0), never the stale pre-ragdoll (-5/-10).
            assert!(
                out_still[0].translation.x > 1.5 && out_still[0].translation.x < 2.0,
                "mode={mode:?} got {}",
                out_still[0].translation.x
            );
            // Positive +X seeded velocity must push the initial trajectory further right than zero velocity.
            assert!(
                out_moving[0].translation.x > out_still[0].translation.x + 0.05,
                "mode={mode:?} moving={} still={}",
                out_moving[0].translation.x,
                out_still[0].translation.x
            );
            // Positive +Y seeded angular velocity must rotate away from identity compared to zero velocity.
            assert!(
                out_moving[0].rotation.y.abs() > out_still[0].rotation.y.abs() + 1e-3,
                "mode={mode:?} moving_q={:?} still_q={:?}",
                out_moving[0].rotation,
                out_still[0].rotation
            );
        }

        // Mismatched lengths panic before mutating state.
        let (_, mut guarded) = seeded(TransitionMode::Spring);
        let before = guarded.clone();
        let bad_locals = [Transform::IDENTITY; 2];
        let bad_vels = [JointVelocity::default(); 2];
        assert!(
            std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
                guarded.seed_current_pose(&bad_locals, None);
            }))
            .is_err()
        );
        assert_eq!(guarded, before);
        assert!(
            std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
                guarded.seed_current_pose(&[Transform::IDENTITY], Some(&bad_vels));
            }))
            .is_err()
        );
        assert_eq!(guarded, before);
    }
}
