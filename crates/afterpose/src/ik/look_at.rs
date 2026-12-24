//! Rest-relative yaw and pitch with independent soft stops and a timed
//! transition through rest when the goal crosses the rear meridian.
//!
//! Keep a separate [`LookAtState`] for each driven joint. A target directly overhead
//! reuses the previous yaw. A target crossing behind the character can turn the joint
//! through rest over [`LookAtConfig::transition_duration`] seconds to avoid a flip.

use super::{parent_model, point};
use crate::math::*;
use crate::{BoneAxis, BoneId, Pose, Radians, Skeleton};
use core::f32::consts::PI;
use glam::{Quat, Vec3};

/// Limits are positive angular magnitudes. The primary axis is the local
/// yaw axis. Positive secondary motion turns forward toward that axis in RH.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[doc(alias = "look-at")]
pub struct LookAtConfig {
    /// Joint whose local rotation will track the target.
    pub bone: BoneId,
    /// Rest-local gaze direction, perpendicular to the primary axis.
    pub forward_axis: BoneAxis,
    /// Rest-local yaw axis, typically the head's up direction.
    pub primary_axis: BoneAxis,
    /// Local offset in the rest orientation of the joint.
    pub origin_offset: Vec3,
    /// Positive yaw stop in radians.
    pub primary_pos: Radians,
    /// Magnitude of the negative yaw stop in radians.
    pub primary_neg: Radians,
    /// Positive pitch stop in radians.
    pub secondary_pos: Radians,
    /// Magnitude of the negative pitch stop in radians.
    pub secondary_neg: Radians,
    /// Fraction of each limit at which damping starts. One gives a hard stop.
    pub damp_threshold: f32,
    /// Seconds to cross through rest, or zero for immediate tracking.
    pub transition_duration: f32,
    /// Blend from animation at zero to the limited gaze at one.
    pub weight: f32,
}

/// Tier 1 history for a single joint, including any active turn through rest.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "LookAtSnapshot"))]
pub struct LookAtState {
    /// Last output after animation weighting, including any flip transition.
    pub previous_rotation: Quat,
    /// Signed target yaw before damping, used to detect crossings at ±π radians.
    pub previous_yaw: Radians,
    /// Seconds left in the turn through rest, zero during ordinary tracking.
    pub transition_remaining: f32,
    /// Local unit rotation captured immediately before the latest rear crossing.
    pub from_rot: Quat,
    /// Whether a valid previous heading exists for seam and hemisphere selection.
    pub initialized: bool,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize, Default)]
#[serde(rename = "LookAtState", deny_unknown_fields)]
struct LookAtSnapshot {
    previous_rotation: Quat,
    previous_yaw: Radians,
    transition_remaining: f32,
    from_rot: Quat,
    initialized: bool,
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
impl TryFrom<LookAtSnapshot> for LookAtState {
    type Error = &'static str;

    fn try_from(s: LookAtSnapshot) -> Result<Self, Self::Error> {
        if !s.previous_yaw.get().is_finite()
            || !s.transition_remaining.is_finite()
            || s.transition_remaining < 0.0
            || (!s.initialized && s.transition_remaining != 0.0)
            || [s.previous_rotation, s.from_rot]
                .into_iter()
                .any(|q| !q.is_finite() || abs(quat_length_sq(q) - 1.0) > 1e-4)
        {
            return Err("invalid look-at transition history");
        }
        Ok(Self {
            previous_rotation: s.previous_rotation,
            previous_yaw: s.previous_yaw,
            transition_remaining: s.transition_remaining,
            from_rot: s.from_rot,
            initialized: s.initialized,
        })
    }
}

impl LookAtState {
    /// Restore the previous heading and transition clock together for rollback.
    pub fn copy_from(&mut self, snapshot: &Self) {
        *self = *snapshot;
    }
    /// Forget the previous heading and cancel any turn through rest.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

// In angular units the Bezier control points are (d,d), (L,L), (PI,L).
// Solve x(t) with the rationalized quadratic root, also valid for linear x.
fn remap_damped(angle: f32, limit: f32, threshold: f32) -> f32 {
    let limit = clamp(abs(limit), 0.0, PI);
    let d = limit * clamp(threshold, 0.0, 1.0);
    if angle <= d {
        return angle;
    }
    if limit == d || angle >= PI {
        return limit;
    }
    let dx = angle - d;
    let span = limit - d;
    let t = dx / (span + sqrt(span * span + (PI - limit - span) * dx));
    d + span * t * (2.0 - t)
}

fn limited(angle: f32, pos: Radians, neg: Radians, threshold: f32) -> f32 {
    if angle < 0.0 {
        -remap_damped(-angle, neg.get(), threshold)
    } else {
        remap_damped(angle, pos.get(), threshold)
    }
}

fn interpolate_via_rest(from: Quat, rest: Quat, to: Quat, t: f32) -> Quat {
    if t < 0.5 {
        quat_slerp(from, rest, 2.0 * t)
    } else {
        quat_slerp(rest, to, 2.0 * t - 1.0)
    }
}

/// Tracks a model-space target. Returns false for coincident targets, invalid
/// axes or a singular parent. Use one independent state per neck/head bone.
#[doc(alias = "look-at")]
pub fn apply_look_at(
    skeleton: &Skeleton,
    pose: &mut Pose,
    config: &LookAtConfig,
    state: &mut LookAtState,
    target: Vec3,
    dt: f32,
) -> bool {
    let bone = config.bone;
    let f = config.forward_axis.as_vec3();
    let u = config.primary_axis.as_vec3();
    if bone.index() >= skeleton.len() || vec3_dot(f, u) != 0.0 {
        return false;
    }
    let Some(inv) = try_invert_affine(parent_model(skeleton, pose, bone)) else {
        return false;
    };
    let rest = skeleton.rest_local(bone).rotation;
    let local = pose.local(bone);
    let (Some(f), Some(u)) = (super::unit(local.scale * f), super::unit(local.scale * u)) else {
        return false;
    };
    let delta = quat_mul_vec3(rest.conjugate(), point(inv, target) - local.translation)
        - local.scale * config.origin_offset;
    let Some(dir) = vec3_normalize_checked(delta) else {
        return false;
    };
    let sign = skeleton.coord_system().handedness.sign();
    let side = vec3_cross(u, f);
    let x = vec3_dot(side, dir);
    let z = vec3_dot(f, dir);
    let yaw = if x * x + z * z <= EPS_SQ {
        state.previous_yaw.get()
    } else if z < 0.0 && abs(x) <= -z * 2.0e-5 {
        // Hold the last side within about 0.0011 degrees of the seam. A
        // first sample on the seam has a fixed sign, even with FTZ enabled.
        if state.initialized && state.previous_yaw.get() < -1e-5 {
            -PI
        } else {
            PI
        }
    } else {
        atan2(x, z) * sign
    };
    // Project onto the *unlimited* horizontal heading. Using the clamped yaw
    // here would amplify pitch as the target moves beyond the side stop.
    let pitch = atan2(vec3_dot(u, dir), sqrt(x * x + z * z)) * sign;
    let yaw_q = quat_from_axis_angle(
        u,
        sign * limited(
            yaw,
            config.primary_pos,
            config.primary_neg,
            config.damp_threshold,
        ),
    );
    let pitch_q = quat_from_axis_angle(
        -side,
        sign * limited(
            pitch,
            config.secondary_pos,
            config.secondary_neg,
            config.damp_threshold,
        ),
    );
    // Anchor both ends of the blend to the rest hemisphere. The animation
    // and the goal can be more than PI apart on the intended path through
    // rest. Selecting a fresh shortest arc there would flip weighted outputs.
    let goal = quat_mul(rest, quat_mul(yaw_q, pitch_q));
    let mut rest_delta = quat_abs(quat_mul(rest, local.rotation.conjugate()));
    let weighted_rest = quat_slerp(local.rotation, rest, config.weight);
    let weighted_goal = quat_slerp_via(local.rotation, goal, config.weight, &mut rest_delta);
    let duration = config.transition_duration.max(0.0);
    if state.initialized && abs(yaw - state.previous_yaw.get()) > PI {
        state.from_rot = state.previous_rotation;
        state.transition_remaining = duration;
    }
    state.transition_remaining = (state.transition_remaining - dt.max(0.0))
        .max(0.0)
        .min(duration);
    let mut rotation = if config.weight <= 0.0 {
        local.rotation
    } else if state.transition_remaining > 0.0 {
        interpolate_via_rest(
            state.from_rot,
            weighted_rest,
            weighted_goal,
            1.0 - state.transition_remaining / duration,
        )
    } else {
        weighted_goal
    };
    if state.initialized && quat_dot(rotation, state.previous_rotation) < 0.0 {
        rotation = -rotation;
    }
    state.previous_rotation = rotation;
    state.previous_yaw = Radians(yaw);
    state.initialized = true;
    if rotation != local.rotation {
        pose.set_local_rotation(skeleton, bone, rotation);
    }
    pose.refresh_subtree(skeleton, bone);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ik::tests::*;
    use crate::{CoordSystem, SkeletonBuilder, Transform};
    fn config() -> LookAtConfig {
        LookAtConfig {
            bone: BoneId(0),
            forward_axis: BoneAxis::PosZ,
            primary_axis: BoneAxis::PosY,
            origin_offset: Vec3::ZERO,
            primary_pos: Radians(PI),
            primary_neg: Radians(PI),
            secondary_pos: Radians(PI),
            secondary_neg: Radians(PI),
            damp_threshold: 1.0,
            transition_duration: 1.0,
            weight: 1.0,
        }
    }
    #[cfg(feature = "serde")]
    #[test]
    fn reject_invalid_look_at_snapshots() {
        use serde::Deserialize;
        use serde::de::value::{Error, MapDeserializer};
        let unknown = MapDeserializer::<_, Error>::new([("unknown", 0u8)].into_iter());
        let err = LookAtState::deserialize(unknown).unwrap_err();
        assert!(alloc::format!("{err}").contains("unknown field"));

        assert_eq!(
            LookAtState::try_from(LookAtSnapshot::default()).unwrap(),
            LookAtState::default()
        );
        for s in [
            LookAtSnapshot {
                previous_yaw: Radians(f32::NAN),
                ..Default::default()
            },
            LookAtSnapshot {
                transition_remaining: f32::INFINITY,
                initialized: true,
                ..Default::default()
            },
            LookAtSnapshot {
                transition_remaining: -0.1,
                initialized: true,
                ..Default::default()
            },
            LookAtSnapshot {
                transition_remaining: 0.1,
                ..Default::default()
            },
            LookAtSnapshot {
                previous_rotation: Quat::NAN,
                ..Default::default()
            },
            LookAtSnapshot {
                from_rot: Quat::IDENTITY * 2.,
                ..Default::default()
            },
        ] {
            assert!(LookAtState::try_from(s).is_err());
        }
    }

    #[test]
    fn reflected_axes_aim_the_fk_forward_and_zero_axes_are_rejected() {
        let s = chain(Vec3::Y);
        for scale in [
            Vec3::new(1., 1., -1.),
            Vec3::new(1., -1., 1.),
            Vec3::new(1., 0., 1.),
            Vec3::new(1., 1., 0.),
        ] {
            let mut p = Pose::from_rest(&s);
            p.set_local(&s, BoneId(0), Transform::from_scale(scale));
            let target = vec3_normalize(Vec3::ONE);
            let ok = apply_look_at(
                &s,
                &mut p,
                &config(),
                &mut LookAtState::default(),
                target,
                0.,
            );
            assert_eq!(ok, scale.y * scale.z != 0.);
            if ok {
                near(
                    mat3a_mul_vec3(p.model_lazy(&s, BoneId(0)).matrix3, Vec3::Z),
                    target,
                );
            }
        }
    }

    #[test]
    fn rear_jitter_does_not_restart_a_transition_and_ftz_has_a_fixed_tie() {
        let s = chain(Vec3::Y);
        let mut p = Pose::from_rest(&s);
        let mut state = LookAtState::default();
        for x in [-1e-25, 0., 1e-25] {
            state.reset();
            assert!(apply_look_at(
                &s,
                &mut p,
                &config(),
                &mut state,
                Vec3::new(x, 0., -1e14),
                0.
            ));
            assert_eq!(state.previous_yaw, Radians(PI));
        }
        apply_look_at(
            &s,
            &mut p,
            &config(),
            &mut state,
            Vec3::new(-0.01, 0., -1.),
            0.,
        );
        assert_eq!(state.transition_remaining, 1.);
        for i in 0..8 {
            let x = sin(Radians::from_degrees(179.999).get()) * if i % 2 == 0 { 1. } else { -1. };
            apply_look_at(
                &s,
                &mut p,
                &config(),
                &mut state,
                Vec3::new(x, 0., -1.),
                0.125,
            );
            assert_eq!(state.previous_yaw, Radians(-PI));
        }
        assert_eq!(state.transition_remaining, 0.);
    }

    #[test]
    fn saturated_yaw_does_not_amplify_pitch() {
        for coord in [CoordSystem::RH_Y_UP_POS_Z, CoordSystem::LH_Y_UP] {
            let mut b = SkeletonBuilder::new(coord);
            b.add_bone(None, Transform::IDENTITY);
            let s = b.build().unwrap().0;
            let mut p = Pose::from_rest(&s);
            let cfg = LookAtConfig {
                primary_pos: Radians(0.3),
                primary_neg: Radians(0.6),
                ..config()
            };
            assert!(apply_look_at(
                &s,
                &mut p,
                &cfg,
                &mut LookAtState::default(),
                Vec3::X + Vec3::Y,
                0.0
            ));
            let out = quat_mul_vec3(p.local(cfg.bone).rotation, Vec3::Z);
            let expected = if coord == CoordSystem::LH_Y_UP {
                0.6
            } else {
                0.3
            };
            near(
                out,
                quat_mul_vec3(
                    quat_from_axis_angle(Vec3::Y, expected),
                    vec3_normalize(Vec3::Z + Vec3::Y),
                ),
            );
        }
    }
    #[test]
    fn bezier_matches_both_tangents() {
        let f = |a| remap_damped(a, 1.0, 0.5);
        assert_eq!(f(0.5), 0.5);
        assert!(abs((f(0.501) - f(0.5)) * 1000.0 - 1.0) < 0.005);
        assert!(abs(f(PI) - f(PI - 0.001)) < 1e-6);
        assert!(f(1.0) < 1.0);
    }
    #[test]
    fn rear_crossing_passes_through_rest_and_replays() {
        let s = chain(Vec3::Y);
        let mut p = Pose::from_rest(&s);
        let mut state = LookAtState::default();
        let target = |deg| {
            quat_mul_vec3(
                quat_from_axis_angle(Vec3::Y, Radians::from_degrees(deg).get()),
                Vec3::Z,
            )
        };
        apply_look_at(&s, &mut p, &config(), &mut state, target(179.0), 0.0);
        apply_look_at(&s, &mut p, &config(), &mut state, target(-179.0), 0.5);
        near(quat_mul_vec3(p.local(BoneId(0)).rotation, Vec3::Z), Vec3::Z);
        let snapshot = state;
        state.reset();
        assert!(!state.initialized);
        state.copy_from(&snapshot);
        apply_look_at(&s, &mut p, &config(), &mut state, target(-179.0), 0.5);
        near(
            quat_mul_vec3(p.local(BoneId(0)).rotation, Vec3::Z),
            target(-179.0),
        );
    }

    #[test]
    fn weighted_rear_crossing_stays_on_one_continuous_arc() {
        let s = chain(Vec3::Y);
        let mut pose = Pose::from_rest(&s);
        let mut state = LookAtState::default();
        let cfg = LookAtConfig {
            weight: 0.5,
            ..config()
        };
        let yaw = |degrees| quat_from_axis_angle(Vec3::Y, Radians::from_degrees(degrees).get());
        let mut previous = 140.0;
        for frame in 0..=34 {
            let input = if frame % 2 == 0 {
                yaw(100.0)
            } else {
                -yaw(100.0)
            };
            pose.set_local_rotation(&s, cfg.bone, input);
            let target = quat_mul_vec3(yaw(if frame == 0 { 179.0 } else { -179.0 }), Vec3::Z);
            let before = state.previous_rotation;
            assert!(apply_look_at(
                &s,
                &mut pose,
                &cfg,
                &mut state,
                target,
                1.0 / 32.0
            ));
            let q = pose.local(cfg.bone).rotation;
            assert_eq!(state.previous_rotation, q);
            assert!(quat_dot(q, before) > 0.0);
            let angle = Radians(quat_to_scaled_axis(q).y).to_degrees();
            assert!(
                angle <= previous + 0.001 && previous - angle < 6.0,
                "frame {frame}: {angle}"
            );
            if frame == 0 {
                assert!(abs(angle - 139.5) < 0.001);
            }
            if frame == 16 {
                assert!(abs(angle - 50.0) < 0.001);
            }
            previous = angle;
        }
        assert!(abs(previous + 39.5) < 0.001);
    }
}
