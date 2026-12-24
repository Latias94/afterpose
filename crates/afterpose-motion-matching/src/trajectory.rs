//! World-space trajectory prediction with root-local ground-plane projection.
//!
//! Advance the live root once per tick. Predict future samples from a copy of that state
//! so changing the order of horizons never changes playback. Pack each projected pair
//! in the corresponding [`crate::FeatureSchema`] channel.
//!
//! ```
//! use afterpose::CoordSystem;
//! use afterpose_motion_matching::trajectory::*;
//! use glam::{Quat, Vec3};
//!
//! let config = TrajectoryPredictorConfig {
//!     coord: CoordSystem::RH_Y_UP, position_halflife: 0.1, rotation_halflife: 0.1,
//!     horizons_sec: Box::new([0.25, 0.5]),
//! };
//! let speed = Vec3::NEG_Z * 2.0;
//! let mut root = TrajectoryPredictorState { velocity: speed, ..Default::default() };
//! root.advance(&config, speed, Quat::IDENTITY, 0.125);
//! let mut samples = [TrajectoryPoint::default(); 2];
//! root.predict_into(&config, speed, Quat::IDENTITY, &mut samples);
//! let (offset, heading) = samples[1].root_local(&root, config.coord);
//! assert_eq!(offset, [0.0, 1.0]);
//! assert_eq!(heading, [0.0, 1.0]);
//! ```

#[cfg(feature = "serde")]
use crate::{MotionError, schema::nonnegative};
use crate::{finite_f32, schema::flush_subnormal};
use afterpose::{
    CoordSystem,
    math::{
        DEADZONE_EPS, EPS, abs, atan2, exp, quat_from_scaled_axis, quat_mul, quat_mul_vec3,
        quat_normalize, quat_to_scaled_axis, so3_left_jacobian, so3_left_jacobian_inv, vec3_cross,
        vec3_dot, vec3_length, vec3_length_sq, vec3_normalize_or,
    },
    spring_damper::decay_spring_damper_exact_quat_lie,
};
use alloc::boxed::Box;
use glam::{Quat, Vec3};

/// Spring response and sampling schedule shared by prediction and live playback.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "ConfigDto"))]
pub struct TrajectoryPredictorConfig {
    /// Orthonormal world basis defining the ground plane and signed right direction.
    pub coord: CoordSystem,
    /// Half-life in seconds for smoothing velocity before integrating position.
    pub position_halflife: f32,
    /// Half-life in seconds for the facing error in rotation-vector coordinates.
    pub rotation_halflife: f32,
    /// Nonnegative prediction times in seconds relative to the same current sample.
    pub horizons_sec: Box<[f32]>,
}

/// Tier 1 state for the character root. Snapshot the entire value alongside [`crate::MatcherState`]
/// to reproduce queries across turns.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "StateDto"))]
#[doc(alias = "TrajectoryPredictor")]
pub struct TrajectoryPredictorState {
    /// Character origin in world coordinates, in meters.
    pub position: Vec3,
    /// World-space linear velocity in meters per second.
    pub velocity: Vec3,
    /// World-space linear acceleration in meters per second squared.
    pub acceleration: Vec3,
    /// Unit quaternion rotating the configured forward direction into world space.
    pub facing: Quat,
    /// Spatial angular velocity in world axes, in radians per second.
    pub angular_velocity: Vec3,
    /// Continuous rotation history. Initialize with `None` for a fresh pose.
    pub rotation_branch: Option<RotationBranch>,
}

/// Scaled axis and coordinate derivative relative to a fixed facing goal.
/// Preserving both avoids taking a new shortest-path log after crossing PI.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct RotationBranch {
    goal: Quat,
    error: Vec3,
    rate: Vec3,
}

fn canonical(q: Quat) -> Quat {
    let sign = if abs(q.w) <= EPS {
        if abs(q.x) >= abs(q.y) && abs(q.x) >= abs(q.z) {
            q.x
        } else if abs(q.y) >= abs(q.z) {
            q.y
        } else {
            q.z
        }
    } else {
        q.w
    };
    if sign < 0.0 { -q } else { q }
}

impl RotationBranch {
    fn new(facing: Quat, omega: Vec3, goal: Quat) -> Self {
        let relative = canonical(quat_normalize(quat_mul(
            quat_normalize(facing),
            goal.conjugate(),
        )));
        // The shortest-path log would undo the chosen axis for a tiny negative w.
        let error = if abs(relative.w) <= EPS {
            let axis = Vec3::new(relative.x, relative.y, relative.z);
            let length = vec3_length(axis);
            axis * (2.0 * atan2(length, relative.w) / length)
        } else {
            quat_to_scaled_axis(relative)
        };
        Self {
            goal,
            error,
            rate: so3_left_jacobian_inv(error, omega),
        }
    }

    fn sample(self) -> Option<(Quat, Vec3)> {
        if !vec3_length_sq(self.error).is_finite() || !self.rate.is_finite() {
            return None;
        }
        let facing = quat_normalize(quat_mul(quat_from_scaled_axis(self.error), self.goal));
        let omega = so3_left_jacobian(self.error, self.rate);
        (facing.is_finite() && omega.is_finite()).then_some((facing, omega))
    }
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfigDto {
    coord: CoordSystem,
    position_halflife: f32,
    rotation_halflife: f32,
    horizons_sec: Box<[f32]>,
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
impl TryFrom<ConfigDto> for TrajectoryPredictorConfig {
    type Error = MotionError;
    fn try_from(dto: ConfigDto) -> Result<Self, Self::Error> {
        let ConfigDto {
            coord,
            position_halflife,
            rotation_halflife,
            horizons_sec,
        } = dto;
        if !nonnegative(position_halflife)
            || !nonnegative(rotation_halflife)
            || horizons_sec.iter().any(|&t| !nonnegative(t))
            || !coord.up.is_finite()
            || !coord.forward.is_finite()
            || abs(vec3_length_sq(coord.up) - 1.0) > 1e-5
            || abs(vec3_length_sq(coord.forward) - 1.0) > 1e-5
            || abs(vec3_dot(coord.up, coord.forward)) > 1e-5
        {
            return Err(MotionError::InvalidConfig);
        }
        Ok(Self {
            coord,
            position_halflife,
            rotation_halflife,
            horizons_sec,
        })
    }
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct StateDto {
    position: Vec3,
    velocity: Vec3,
    acceleration: Vec3,
    facing: Quat,
    angular_velocity: Vec3,
    rotation_branch: Option<RotationBranch>,
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
impl TryFrom<StateDto> for TrajectoryPredictorState {
    type Error = MotionError;
    fn try_from(dto: StateDto) -> Result<Self, Self::Error> {
        let StateDto {
            position,
            velocity,
            acceleration,
            facing,
            angular_velocity,
            rotation_branch,
        } = dto;
        let unit = |q: Quat| q.is_finite() && abs(afterpose::math::quat_length_sq(q) - 1.0) <= 1e-5;
        if !position.is_finite()
            || !velocity.is_finite()
            || !acceleration.is_finite()
            || !angular_velocity.is_finite()
            || !unit(facing)
            || rotation_branch.is_some_and(|b| {
                !unit(b.goal)
                    || canonical(b.goal) != b.goal
                    || b.sample() != Some((facing, angular_velocity))
            })
        {
            return Err(MotionError::InvalidState);
        }
        Ok(Self {
            position,
            velocity,
            acceleration,
            facing,
            angular_velocity,
            rotation_branch,
        })
    }
}

fn ground_forward(facing: Quat, coord: CoordSystem) -> Vec3 {
    let dir = quat_mul_vec3(quat_normalize(facing), coord.forward);
    vec3_normalize_or(dir - coord.up * vec3_dot(dir, coord.up), coord.forward)
}

/// One predicted sample before projection into the current character frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TrajectoryPoint {
    /// Predicted world-space root position in meters.
    pub position: Vec3,
    /// Unit world heading projected onto the ground, falling back to the configured forward axis.
    pub facing_dir: Vec3,
}

impl TrajectoryPoint {
    /// Return (position, direction), each ordered as (right, forward).
    pub fn root_local(
        self,
        root: &TrajectoryPredictorState,
        coord: CoordSystem,
    ) -> ([f32; 2], [f32; 2]) {
        let forward = ground_forward(root.facing, coord);
        let right = vec3_normalize_or(
            vec3_cross(forward, coord.up) * coord.handedness.sign(),
            coord.right(),
        );
        let project = |point: Vec3, origin: Vec3| {
            let x = f64::from(point.x) - f64::from(origin.x);
            let y = f64::from(point.y) - f64::from(origin.y);
            let z = f64::from(point.z) - f64::from(origin.z);
            let dot =
                |v: Vec3| finite_f32(x * f64::from(v.x) + y * f64::from(v.y) + z * f64::from(v.z));
            [dot(right), dot(forward)]
        };
        (
            project(self.position, root.position),
            project(self.facing_dir, Vec3::ZERO),
        )
    }
}

impl TrajectoryPredictorState {
    /// Add a world displacement without changing motion or facing history.
    /// Ignore non-finite displacements and sums outside the representable range.
    pub fn shift_origin(&mut self, delta: Vec3) {
        let shifted = self.position + delta;
        if delta.is_finite() && shifted.is_finite() {
            self.position = shifted;
        }
    }

    /// Restore the entire predictor including the continuous rotation branch.
    pub fn copy_from(&mut self, snapshot: &Self) {
        *self = *snapshot;
    }

    /// Return to the world origin with identity facing, zero rates and no rotation history.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Advance toward constant world-space velocity and facing goals. Nonpositive
    /// half-lives snap to their goals. A nonpositive `dt` in seconds or non-finite
    /// step, goal or half-life leaves the state intact.
    pub fn advance(
        &mut self,
        config: &TrajectoryPredictorConfig,
        goal_velocity: Vec3,
        goal_facing: Quat,
        dt: f32,
    ) {
        let dt = flush_subnormal(dt);
        if dt <= 0.0
            || !dt.is_finite()
            || !goal_velocity.is_finite()
            || !goal_facing.is_finite()
            || !config.position_halflife.is_finite()
            || !config.rotation_halflife.is_finite()
        {
            return;
        }
        self.integrate_velocity(goal_velocity, flush_subnormal(config.position_halflife), dt);
        let goal = canonical(quat_normalize(goal_facing));
        // A caller can also set the public facing and velocity directly.
        let mut branch = self
            .rotation_branch
            .filter(|b| b.goal == goal && b.sample() == Some((self.facing, self.angular_velocity)))
            .unwrap_or_else(|| RotationBranch::new(self.facing, self.angular_velocity, goal));
        if branch.rate.is_finite() {
            (branch.error, branch.rate) = decay_spring_damper_exact_quat_lie(
                branch.error,
                branch.rate,
                flush_subnormal(config.rotation_halflife),
                dt,
            );
            if let Some((facing, omega)) = branch.sample() {
                self.facing = facing;
                self.angular_velocity = omega;
                self.rotation_branch = Some(branch);
                return;
            }
        }
        // An unrepresentable Jacobian or rotation must not poison future ticks.
        self.facing = goal;
        self.angular_velocity = Vec3::ZERO;
        self.rotation_branch = None;
    }

    fn integrate_velocity(&mut self, goal: Vec3, halflife: f32, dt: f32) {
        let t = f64::from(dt);
        let z = if halflife > 0.0 {
            2.0 * core::f64::consts::LN_2 * t / f64::from(halflife)
        } else {
            f64::INFINITY
        };
        let e = if z > 40.0 {
            0.0
        } else {
            f64::from(exp(-z as f32))
        };
        // v(s) = goal + ((v0 - goal)(1 + ys) + a0 s) exp(-ys), z = yt.
        // A = integral_0^1 u exp(-zu) du. P is the integrated goal weight.
        // Evaluate both series directly near free motion, where subtraction
        // would discard the entire contribution of the initial acceleration.
        let (a, p, initial_weight) = if z < 0.5 {
            let mut term = 1.0;
            let mut a = 0.0;
            let mut p = 0.0;
            for k in 0..10 {
                let n = f64::from(k);
                a += term / (n + 2.0);
                p += term / ((n + 2.0) * (n + 3.0));
                term *= -z / (n + 1.0);
            }
            let p = z * z * p;
            (a, p, 1.0 - p)
        } else if z > 40.0 {
            // Keep the finite stopping displacement even when the goal weight
            // rounds to one over a very long prediction horizon.
            (1.0 / (z * z), 1.0 - 2.0 / z, 2.0 / z)
        } else {
            let initial = (2.0 - (2.0 + z) * e) / z;
            ((1.0 - (1.0 + z) * e) / (z * z), 1.0 - initial, initial)
        };
        let (w, dv, da) = if z > 40.0 {
            (1.0, 0.0, 0.0)
        } else {
            (z * z * a, z * z * e / t, (1.0 - z) * e)
        };
        let rate = z / t;
        let stiffness = rate * rate;
        let eps = f64::from(DEADZONE_EPS);
        let envelope = stiffness.min(1.0) * eps * eps;
        for axis in 0..3 {
            let v = f64::from(self.velocity[axis]);
            let acc = f64::from(self.acceleration[axis]);
            let g = f64::from(goal[axis]);
            self.position[axis] = finite_f32(
                f64::from(self.position[axis]) + t * (initial_weight * v + p * g + t * a * acc),
            );
            let velocity = (1.0 - w) * v + w * g + t * e * acc;
            let acceleration = dv * (g - v) + da * acc;
            let error = velocity - g;
            // Twice the spring energy bounds both residuals at all future
            // times. A weak spring can still travel far at tiny acceleration.
            if halflife <= 0.0 || acceleration * acceleration + stiffness * error * error < envelope
            {
                self.velocity[axis] = goal[axis];
                self.acceleration[axis] = 0.0;
            } else {
                self.velocity[axis] = finite_f32(velocity);
                self.acceleration[axis] = finite_f32(acceleration);
            }
        }
    }

    /// Sample every horizon from the same initial state, in caller-specified order.
    /// Zero or invalid horizons sample the current position and projected heading.
    ///
    /// # Panics
    ///
    /// Panics if `out` does not have one slot per configured horizon.
    pub fn predict_into(
        &self,
        config: &TrajectoryPredictorConfig,
        goal_velocity: Vec3,
        goal_facing: Quat,
        out: &mut [TrajectoryPoint],
    ) {
        assert_eq!(out.len(), config.horizons_sec.len());
        for (point, &dt) in out.iter_mut().zip(&config.horizons_sec) {
            let mut sample = *self;
            sample.advance(config, goal_velocity, goal_facing, dt);
            *point = TrajectoryPoint {
                position: sample.position,
                facing_dir: ground_forward(sample.facing, config.coord),
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use afterpose::math::{quat_from_axis_angle, vec3_length};

    fn config() -> TrajectoryPredictorConfig {
        TrajectoryPredictorConfig {
            coord: CoordSystem::LH_Z_UP,
            position_halflife: 0.23,
            rotation_halflife: 0.19,
            horizons_sec: Box::new([0.75, 0.0, 0.125]),
        }
    }

    #[test]
    fn subnormal_steps_and_half_lives_match_zero() {
        let tiny = f32::from_bits(0x007f_ffff);
        let goal = quat_from_axis_angle(Vec3::X, 0.7);
        let mut a = TrajectoryPredictorState::default();
        let mut b = a;
        a.advance(&config(), Vec3::X * 1e30, goal, tiny);
        assert_eq!(a, b);
        let mut cfg = config();
        cfg.position_halflife = tiny;
        cfg.rotation_halflife = tiny;
        a.advance(&cfg, Vec3::X, goal, f32::MIN_POSITIVE);
        cfg.position_halflife = 0.;
        cfg.rotation_halflife = 0.;
        b.advance(&cfg, Vec3::X, goal, f32::MIN_POSITIVE);
        assert_eq!(a, b);
    }

    #[test]
    fn half_turn_ignores_subnormal_axis_noise_and_restores_history() {
        let goal = Quat::from_xyzw(0.0, 0.8660254, -0.5, 0.0);
        let facing = Quat::from_xyzw(0.0, f32::MIN_POSITIVE, 0.0, 1.0);
        for q in [facing, Quat::IDENTITY] {
            assert!(RotationBranch::new(q, Vec3::ZERO, goal).error.y > 0.0);
        }
        assert!(canonical(Quat::from_xyzw(-0.7, 0.7, 0.0, 0.0)).x > 0.0);
        let mut s = TrajectoryPredictorState {
            facing,
            ..Default::default()
        };
        s.advance(&config(), Vec3::X, goal, 0.1);
        let snapshot = s;
        assert!(s.rotation_branch.is_some());
        s.reset();
        assert_eq!(s, TrajectoryPredictorState::default());
        s.copy_from(&snapshot);
        assert_eq!(s, snapshot);
    }

    #[test]
    fn variable_steps_follow_the_analytic_prediction() {
        let cfg = config();
        let initial = TrajectoryPredictorState {
            position: Vec3::Y,
            velocity: Vec3::X,
            acceleration: Vec3::Y * 2.0,
            ..Default::default()
        };
        let goal = Vec3::Y * 3.0;
        let facing = quat_from_axis_angle(Vec3::Z, 1.2);
        let mut points = [TrajectoryPoint::default(); 3];
        initial.predict_into(&cfg, goal, facing, &mut points);
        assert_eq!(
            points[1].root_local(&initial, cfg.coord),
            ([0.0, 0.0], [0.0, 1.0])
        );
        let mut split = initial;
        for dt in [0.01, 0.035, 0.08, 0.25, 0.375] {
            split.advance(&cfg, goal, facing, dt);
        }
        let mut full = initial;
        full.advance(&cfg, goal, facing, 0.75);
        assert_eq!(full.position, points[0].position);
        for delta in [
            split.position - full.position,
            split.velocity - full.velocity,
            split.acceleration - full.acceleration,
            split.angular_velocity - full.angular_velocity,
            quat_mul_vec3(split.facing, cfg.coord.forward) - points[0].facing_dir,
        ] {
            assert!(vec3_length(delta) < 4e-6, "{delta:?}");
        }
        let (p, dir) = points[0].root_local(&initial, cfg.coord);
        assert!(dir[0] > 0.8 && p[0] > p[1]);
    }

    #[test]
    fn long_horizon_retains_stopping_displacement() {
        let mut state = TrajectoryPredictorState {
            velocity: Vec3::X,
            ..Default::default()
        };
        let cfg = config();
        state.advance(&cfg, Vec3::ZERO, Quat::IDENTITY, 1e20);
        assert_eq!(state.velocity, Vec3::ZERO);
        assert_eq!(state.acceleration, Vec3::ZERO);
        let distance = cfg.position_halflife / core::f32::consts::LN_2;
        assert!(vec3_length(state.position - Vec3::X * distance) < 1e-6);
    }

    #[test]
    fn free_motion_limit_and_invalid_steps() {
        let mut cfg = config();
        cfg.position_halflife = 1e30;
        let mut state = TrajectoryPredictorState {
            position: Vec3::Z,
            velocity: Vec3::X,
            acceleration: Vec3::Y,
            ..Default::default()
        };
        let initial = state;
        for dt in [0.0, -0.1, f32::NAN, f32::INFINITY] {
            state.advance(&cfg, Vec3::ZERO, Quat::IDENTITY, dt);
            assert_eq!(state, initial);
        }
        state.advance(&cfg, Vec3::ZERO, Quat::IDENTITY, 0.5);
        assert_eq!(state.position, Vec3::new(0.5, 0.125, 1.0));
        assert_eq!(state.velocity, Vec3::new(1.0, 0.5, 0.0));
        assert_eq!(state.acceleration, Vec3::Y);
        cfg.position_halflife = 0.0;
        state.advance(&cfg, Vec3::Y, Quat::IDENTITY, 1.0);
        assert_eq!(state.position, Vec3::new(0.5, 1.125, 1.0));
        assert_eq!(state.velocity, Vec3::Y);
        assert_eq!(state.acceleration, Vec3::ZERO);
        #[cfg(feature = "serde")]
        assert_eq!(
            state,
            serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap()
        );
    }

    #[test]
    fn continuous_lie_branch_crosses_pi() {
        let mut cfg = config();
        cfg.rotation_halflife = 0.5;
        let mut split = TrajectoryPredictorState {
            facing: quat_from_axis_angle(Vec3::Y, 3.0),
            angular_velocity: 6.0 * Vec3::Y,
            ..Default::default()
        };
        let mut full = split;
        full.advance(&cfg, Vec3::ZERO, Quat::IDENTITY, 0.2);
        split.advance(&cfg, Vec3::ZERO, Quat::IDENTITY, 0.1);
        assert!(split.rotation_branch.unwrap().error.y > core::f32::consts::PI);
        #[cfg(feature = "serde")]
        {
            split = serde_json::from_slice(&serde_json::to_vec(&split).unwrap()).unwrap();
        }
        split.advance(&cfg, Vec3::ZERO, -Quat::IDENTITY, 0.1);
        assert!(vec3_length(split.angular_velocity - full.angular_velocity) < 3e-6);
        assert!(afterpose::math::quat_angle_between(split.facing, full.facing) < 2e-6);
    }

    #[test]
    fn opposite_half_turn_representatives_take_identical_paths() {
        for axis in [Vec3::X, Vec3::NEG_Y, Vec3::Z] {
            for w in [0.0, -5e-7, 5e-7] {
                let goal = Quat::from_xyzw(axis.x, axis.y, axis.z, w);
                let mut a = TrajectoryPredictorState::default();
                let mut b = a;
                for _ in 0..5 {
                    a.advance(&config(), Vec3::ZERO, goal, 0.02);
                    b.advance(&config(), Vec3::ZERO, -goal, 0.02);
                    assert_eq!(a, b);
                    assert!(vec3_dot(a.rotation_branch.unwrap().error, axis.abs()) > 0.0);
                }
            }
        }
    }

    #[test]
    fn pitched_and_rolled_roots_use_a_horizontal_basis() {
        use core::f32::consts::{FRAC_PI_2, FRAC_PI_3};
        for coord in [
            CoordSystem::RH_Y_UP,
            CoordSystem::RH_Y_UP_POS_Z,
            CoordSystem::LH_Y_UP,
            CoordSystem::LH_Z_UP,
        ] {
            let pitch = quat_from_axis_angle(coord.right(), FRAC_PI_3);
            let roll = quat_from_axis_angle(coord.forward, FRAC_PI_3);
            for rotation in [
                pitch,
                roll,
                quat_mul(pitch, roll),
                quat_from_axis_angle(coord.right(), FRAC_PI_2),
            ] {
                let root = TrajectoryPredictorState {
                    facing: Quat::from_xyzw(
                        rotation.x * 2.,
                        rotation.y * 2.,
                        rotation.z * 2.,
                        rotation.w * 2.,
                    ),
                    ..Default::default()
                };
                let point = TrajectoryPoint {
                    position: coord.up * 100.,
                    facing_dir: coord.forward,
                };
                let (position, direction) = point.root_local(&root, coord);
                assert_eq!(position, [0., 0.]);
                assert!(abs(direction[0]) < 1e-6 && abs(direction[1] - 1.) < 1e-6);
                let side = TrajectoryPoint {
                    facing_dir: coord.right(),
                    ..point
                };
                let (_, direction) = side.root_local(&root, coord);
                assert!(abs(direction[0] - 1.) < 1e-6 && abs(direction[1]) < 1e-6);
            }
        }
    }

    #[test]
    fn extreme_finite_displacements_and_angular_rates_remain_finite() {
        let mut root = TrajectoryPredictorState {
            position: Vec3::splat(f32::MIN),
            ..Default::default()
        };
        let point = TrajectoryPoint {
            position: Vec3::splat(f32::MAX),
            facing_dir: Vec3::splat(f32::MAX),
        };
        let (position, dir) = point.root_local(&root, CoordSystem::RH_Y_UP);
        assert_eq!(position, [f32::MAX, f32::MIN]);
        assert_eq!(dir, position);
        root.facing = quat_from_axis_angle(Vec3::X, 2.8);
        root.angular_velocity = Vec3::new(f32::MAX, f32::MIN, f32::MAX);
        root.advance(&config(), Vec3::ZERO, Quat::IDENTITY, 0.1);
        assert!(root.facing.is_finite() && root.angular_velocity.is_finite());
        assert_eq!(root.angular_velocity, Vec3::ZERO);
        assert!(root.rotation_branch.is_none());
    }

    #[test]
    fn deceleration_settles_before_subnormal_values() {
        let mut cfg = config();
        cfg.position_halflife = 0.5;
        let mut state = TrajectoryPredictorState {
            velocity: Vec3::new(1., -2., 0.5),
            ..Default::default()
        };
        for _ in 0..100 {
            state.advance(&cfg, Vec3::ZERO, Quat::IDENTITY, 0.5);
            for v in [state.velocity, state.acceleration] {
                assert!(v.to_array().iter().all(|x| !x.is_subnormal()));
            }
        }
        assert_eq!(state.velocity, Vec3::ZERO);
        assert_eq!(state.acceleration, Vec3::ZERO);
        cfg.position_halflife = 1e30;
        state.acceleration = Vec3::X * 1e-8;
        state.advance(&cfg, Vec3::ZERO, Quat::IDENTITY, 0.5);
        assert_eq!(state.acceleration, Vec3::X * 1e-8);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn trajectory_rejects_invalid_basis_times_and_inconsistent_branch() {
        let cfg = config();
        let image = serde_json::to_value(&cfg).unwrap();
        assert_eq!(cfg, serde_json::from_value(image.clone()).unwrap());
        for path in [
            "/horizons_sec/0",
            "/position_halflife",
            "/rotation_halflife",
            "/coord/up/0",
            "/coord/forward/2",
        ] {
            let mut bad = image.clone();
            *bad.pointer_mut(path).unwrap() = serde_json::json!(-1.0);
            assert!(
                serde_json::from_value::<TrajectoryPredictorConfig>(bad).is_err(),
                "{path}"
            );
        }
        let mut state = TrajectoryPredictorState::default();
        state.advance(&cfg, Vec3::X, quat_from_axis_angle(Vec3::Y, 1.2), 0.1);
        let image = serde_json::to_value(state).unwrap();
        assert_eq!(state, serde_json::from_value(image.clone()).unwrap());
        for path in [
            "/facing/0",
            "/angular_velocity/0",
            "/rotation_branch/goal/1",
            "/rotation_branch/error/2",
            "/rotation_branch/rate/1",
        ] {
            let mut bad = image.clone();
            *bad.pointer_mut(path).unwrap() = serde_json::json!(5.0);
            assert!(
                serde_json::from_value::<TrajectoryPredictorState>(bad).is_err(),
                "{path}"
            );
        }
    }
}
