//! Two-phase biped foot planting. Gather fresh animation locals every tick, then
//! probe after inertialization and before any IK. Keep the plan across torso
//! adjustments. Only the state needs to be saved for rollback.
//!
//! Distances are world units (defaults assume metres), times are seconds. The
//! character root origin defines the animation's ground plane. FK matrices
//! already include [`Pose::root`].
//!
//! A sphere sweep returning [`SphereCastResult::Unsupported`] triggers ankle and optional
//! toe rays. A supported sweep returning [`SphereCastResult::Miss`] starts the fade without
//! retrying. Use [`step_foot_planting`] for a single pass, or keep the [`FootPlantingPlan`]
//! to insert torso coupling between probing and solving.
//!
//! # Plant both feet on a plane
//!
//! ```
//! use afterpose::{BoneId, NoopDebugSink, Pose, RaycastFn, RaycastHit, SkeletonBuilder, Transform};
//! use afterpose::foot_ik::*;
//! use glam::Vec3;
//!
//! let mut builder = SkeletonBuilder::new(Default::default());
//! let root = builder.add_bone(None, Transform::IDENTITY);
//! let pelvis = builder.add_bone(Some(root), Transform::from_translation(Vec3::Y));
//! let legs = [-0.13, 0.13].map(|x| {
//!     let hip = builder.add_bone(Some(pelvis), Transform::from_translation(Vec3::X * x));
//!     let knee = builder.add_bone(Some(hip), Transform::from_translation(Vec3::new(0., -0.46, -0.15)));
//!     let ankle = builder.add_bone(Some(knee), Transform::from_translation(Vec3::new(0., -0.46, 0.15)));
//!     // Each complete leg is inserted in DFS order.
//!     LegConfig { hip: BoneId(hip), knee: BoneId(knee), ankle: BoneId(ankle), ..Default::default() }
//! });
//! let (rig, _) = builder.build()?;
//! let config = FootPlantingConfig { pelvis: BoneId(pelvis), legs, ..Default::default() };
//! let floor = RaycastFn(|origin: Vec3, dir: Vec3, max: f32| {
//!     let distance = -origin.y / dir.y;
//!     (0.0..=max).contains(&distance).then_some(RaycastHit {
//!         distance, point: origin + dir * distance, normal: Vec3::Y, carrier_id: None,
//!     })
//! });
//! let mut pose = Pose::from_rest(&rig);
//! let mut state = FootPlantingState::default();
//! let plan = step_foot_planting(&rig, &mut pose, &config, &mut state, &floor,
//!     [Some(true); 2], 1.0 / 60.0, &mut NoopDebugSink);
//! assert!(plan.legs.iter().all(|leg| leg.hit && leg.locked));
//! # Ok::<(), afterpose::SkeletonError>(())
//! ```

use crate::ik::{
    AimIkParams, OffsetFallback, SoftenCurve, TwoBoneIkParams, apply_two_bone_ik_range,
    solve_aim_ik_raw,
};
use crate::math::*;
use crate::spring_damper::{
    damper_exact_f32, damper_exact_vec3, decay_spring_damper_exact_vec3,
    simple_spring_damper_exact_f32,
};
use crate::{
    BoneId, CarrierId, DebugSink, Pose, Radians, RaycastHit, Skeleton, SpatialQuery,
    SphereCastResult,
};
use glam::{Affine3A, Mat3A, Vec3};

/// One leg in DFS order. Defaults assume Y up, facing -Z. Supply the three
/// joint IDs and adapt the local axes to the rig's bind pose.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default)
)]
pub struct LegConfig {
    /// Upper leg joint below the pelvis, at the start of the IK chain.
    pub hip: BoneId,
    /// Middle joint that bends about `knee_axis`.
    pub knee: BoneId,
    /// End effector whose local rotation aligns the sole to the support plane.
    pub ankle: BoneId,
    /// Optional descendant supplying a second probe when casting rays.
    pub toe: Option<BoneId>,
    /// Local knee hinge axis for the two-bone solve.
    pub knee_axis: Vec3,
    /// Ankle-local direction pointing away from the sole toward the leg.
    pub ankle_up_axis: Vec3,
    /// Animated heading preserved during normal alignment.
    pub ankle_forward_axis: Vec3,
    /// Perpendicular distance between the ankle and sole.
    pub sole_height: f32,
    /// Pelvis-local bend direction used when the animated leg is straight.
    pub knee_pole_local: Vec3,
    /// Fraction of leg length where soft reach begins.
    pub soften: f32,
}

impl Default for LegConfig {
    fn default() -> Self {
        Self {
            hip: BoneId::NONE,
            knee: BoneId::NONE,
            ankle: BoneId::NONE,
            toe: None,
            knee_axis: Vec3::NEG_X,
            ankle_up_axis: Vec3::Y,
            ankle_forward_axis: Vec3::NEG_Z,
            sole_height: 0.08,
            knee_pole_local: Vec3::NEG_Z,
            soften: 0.97,
        }
    }
}

/// A pelvis must have a parent. The skeleton root is never a valid pelvis.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default)
)]
pub struct FootPlantingConfig {
    /// Shared ancestor of both hips. Its local translation absorbs the support shift.
    pub pelvis: BoneId,
    /// Two independent chains in the same order as contact inputs and plan outputs.
    pub legs: [LegConfig; 2],
    /// Distance above each animated probe point at which the downward cast starts.
    pub ray_up_offset: f32,
    /// Maximum travel in meters from the elevated cast origin.
    pub ray_max_distance: f32,
    /// Nonpositive values select rays directly.
    pub sphere_radius: f32,
    /// Half-life in seconds for smoothing vertical pelvis movement.
    pub pelvis_halflife: f32,
    /// Nonnegative downward travel budget in meters.
    pub max_pelvis_drop: f32,
    /// Nonnegative upward travel budget in meters.
    pub max_pelvis_lift: f32,
    /// Maximum tilt from character up, capped at 89 degrees for sole clearance.
    pub max_slope: Radians,
    /// Maximum ankle displacement from a lock before a new contact edge is required.
    pub unlock_radius: f32,
    /// Seconds for spring smoothing of lock acquisition and release.
    pub lock_blend_halflife: f32,
    /// Half-life in seconds for fading IK influence on losing or regaining support.
    pub miss_fade_halflife: f32,
    /// Maximum planar speed and hip-relative lift speed for inferred contact.
    pub speed_lock_threshold: f32,
    /// Maximum animated sole clearance for inferred contact.
    pub height_lock_threshold: f32,
    /// Add the animated sole's height above the root plane during swing.
    pub preserve_swing_clearance: bool,
}

impl Default for FootPlantingConfig {
    fn default() -> Self {
        Self {
            pelvis: BoneId::NONE,
            legs: [LegConfig::default(); 2],
            ray_up_offset: 0.5,
            ray_max_distance: 1.2,
            sphere_radius: 0.08,
            pelvis_halflife: 0.08,
            max_pelvis_drop: 0.35,
            max_pelvis_lift: 0.10,
            max_slope: Radians::from_degrees(35.0),
            unlock_radius: 0.38,
            lock_blend_halflife: 0.06,
            miss_fade_halflife: 0.08,
            speed_lock_threshold: 0.2,
            height_lock_threshold: 0.05,
            preserve_swing_clearance: true,
        }
    }
}

/// One foot's contact history. The anchor uses `carrier_id` and the previous
/// ankle sample uses `candidate_carrier_id`. Spring residuals are world-space.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FootLockState {
    /// Contact retained for hysteresis in the next inferred stance decision.
    pub prev_input_contact: bool,
    /// Whether the previous probe produced a usable support plane.
    pub prev_had_hit: bool,
    /// Set only by an out-of-radius release and cleared by contact loss.
    pub forced_unlock: bool,
    /// Tracking history persists through swing on the same carrier.
    pub candidate_carrier_id: Option<CarrierId>,
    /// Previous animated ankle in the candidate carrier's frame, zero without a carrier.
    pub prev_ankle_local: Vec3,
    /// Previous unlocked ankle goal in world space, used to estimate goal velocity.
    pub prev_free_goal: Vec3,
    /// Last emitted normal and decaying world-space release correction.
    pub normal_ws: Vec3,
    /// Decaying world-space difference between the outgoing and incoming normals.
    pub normal_offset: Vec3,
    /// Whether the ankle currently follows a planted anchor.
    pub locked: bool,
    /// Moving support for the lock. A locked foot with `None` is anchored in world space.
    pub carrier_id: Option<CarrierId>,
    /// Planted ankle point in carrier coordinates, or world coordinates on static ground.
    pub anchor_local: Vec3,
    /// Support normal stored in the anchor frame and transformed by the inverse transpose.
    pub anchor_normal_local: Vec3,
    /// Smoothed ankle target in world space, in meters.
    pub contact_pos: Vec3,
    /// Velocity of the emitted world-space target in meters per second.
    pub contact_vel: Vec3,
    /// World-space displacement still to decay after a change of support or lock.
    pub offset_pos: Vec3,
    /// Rate of change of the residual displacement in meters per second.
    pub offset_vel: Vec3,
    /// Last animated world-space ankle position before any planting correction.
    pub prev_raw_ankle: Vec3,
    /// Signed height of the ankle above its hip along character up, in meters.
    pub prev_hip_rel_height: f32,
    /// Whether a previous sample exists for velocity and contact estimation.
    pub initialized: bool,
}

impl FootLockState {
    /// Rebase world samples by `delta`, preserving carrier-local anchors and residuals.
    /// Overflow releases the lock and clears its history.
    pub fn shift_origin(&mut self, delta: Vec3) {
        if !self.initialized || !delta.is_finite() || delta == Vec3::ZERO {
            return;
        }
        self.prev_free_goal += delta;
        self.contact_pos += delta;
        self.prev_raw_ankle += delta;
        if self.carrier_id.is_none() {
            self.anchor_local += delta;
        }
        if !self.prev_free_goal.is_finite()
            || !self.contact_pos.is_finite()
            || !self.prev_raw_ankle.is_finite()
            || !self.anchor_local.is_finite()
        {
            self.reset();
        }
    }

    /// Restore both the planted anchor and the free-motion history for one foot.
    pub fn copy_from(&mut self, snapshot: &Self) {
        *self = *snapshot;
    }
    /// Release the lock and discard previous samples and spring residuals.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Per-character rollback snapshot. Reset on teleports or rig changes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[doc(alias = "foot-planting")]
#[doc(alias = "rollback")]
pub struct FootPlantingState {
    /// Smoothed displacement along character up in meters, positive for a lift.
    pub pelvis_offset: f32,
    /// Signed vertical speed of the pelvis correction in meters per second.
    pub pelvis_velocity: f32,
    /// Independent contact histories in [`FootPlantingConfig::legs`] order.
    pub foot_locks: [FootLockState; 2],
    /// Smoothed IK weights in `[0, 1]`, including any fade after a miss.
    pub foot_weights: [f32; 2],
}

impl FootPlantingState {
    /// Rebase initialized feet without changing weights or pelvis motion.
    /// Apply the same displacement as [`Pose::shift_origin`] only after checking that
    /// the new root translation is finite. Refresh FK before reading cached models.
    /// If either history overflows, reset both feet and the shared spring together.
    pub fn shift_origin(&mut self, delta: Vec3) {
        for foot in &mut self.foot_locks {
            if foot.initialized {
                foot.shift_origin(delta);
                if !foot.initialized {
                    self.reset();
                    return;
                }
            }
        }
    }

    /// Restore both feet and the shared pelvis spring at the same tick.
    pub fn copy_from(&mut self, snapshot: &Self) {
        *self = *snapshot;
    }
    /// Clear all anchors, blend weights and pelvis motion before a discontinuity.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

impl FootLockState {
    fn valid_snapshot(&self) -> bool {
        let s = self;
        if !s.initialized {
            return *s == Self::default();
        }
        s.prev_hip_rel_height.is_finite()
            && abs(vec3_length_sq(s.normal_ws) - 1.0) <= 1e-4
            && (!s.forced_unlock || (s.prev_input_contact && !s.locked))
            && (s.prev_had_hit || s.candidate_carrier_id.is_none())
            && (s.candidate_carrier_id.is_some() || s.prev_ankle_local == Vec3::ZERO)
            && [
                s.anchor_local,
                s.anchor_normal_local,
                s.contact_pos,
                s.contact_vel,
                s.offset_pos,
                s.offset_vel,
                s.prev_raw_ankle,
                s.prev_free_goal,
                s.prev_ankle_local,
                s.normal_offset,
            ]
            .into_iter()
            .all(Vec3::is_finite)
            && if s.locked {
                s.prev_had_hit
                    && s.carrier_id == s.candidate_carrier_id
                    && s.prev_input_contact
                    && abs(vec3_length_sq(s.anchor_normal_local) - 1.0) <= 1e-4
            } else {
                s.carrier_id.is_none()
            }
    }
}

impl FootPlantingState {
    fn valid_snapshot(&self) -> bool {
        self.pelvis_offset.is_finite()
            && self.pelvis_velocity.is_finite()
            && self
                .foot_weights
                .into_iter()
                .zip(&self.foot_locks)
                .all(|(w, foot)| (0.0..=1.0).contains(&w) && (foot.initialized || w == 0.))
    }
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
mod snapshot {
    use super::*;
    use serde::{Deserialize, Deserializer, de::Error};

    #[derive(Deserialize)]
    #[serde(
        remote = "FootLockState",
        rename = "FootLockState",
        deny_unknown_fields
    )]
    struct LockSnapshot {
        prev_input_contact: bool,
        prev_had_hit: bool,
        forced_unlock: bool,
        candidate_carrier_id: Option<CarrierId>,
        prev_ankle_local: Vec3,
        prev_free_goal: Vec3,
        normal_ws: Vec3,
        normal_offset: Vec3,
        locked: bool,
        carrier_id: Option<CarrierId>,
        anchor_local: Vec3,
        anchor_normal_local: Vec3,
        contact_pos: Vec3,
        contact_vel: Vec3,
        offset_pos: Vec3,
        offset_vel: Vec3,
        prev_raw_ankle: Vec3,
        prev_hip_rel_height: f32,
        initialized: bool,
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
    impl<'de> Deserialize<'de> for FootLockState {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            let s = LockSnapshot::deserialize(d)?;
            if !s.valid_snapshot() {
                return Err(D::Error::custom("invalid foot lock history"));
            }
            Ok(s)
        }
    }

    #[derive(Deserialize)]
    #[serde(
        remote = "FootPlantingState",
        rename = "FootPlantingState",
        deny_unknown_fields
    )]
    struct PlantingSnapshot {
        pelvis_offset: f32,
        pelvis_velocity: f32,
        foot_locks: [FootLockState; 2],
        foot_weights: [f32; 2],
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
    impl<'de> Deserialize<'de> for FootPlantingState {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            let s = PlantingSnapshot::deserialize(d)?;
            if !s.valid_snapshot() {
                return Err(D::Error::custom("invalid foot planting history"));
            }
            Ok(s)
        }
    }

    #[test]
    fn reject_nonfinite_history_invalid_weights_and_inconsistent_locks() {
        let mut state = FootPlantingState::default();
        assert!(state.valid_snapshot());
        state.foot_weights[1] = 0.25;
        assert!(!state.valid_snapshot());
        state.foot_locks[1].initialized = true;
        state.foot_weights[1] = 1.1;
        assert!(!state.valid_snapshot());
        state.reset();
        state.pelvis_velocity = f32::NAN;
        assert!(!state.valid_snapshot());
        let lock = &mut state.foot_locks[0];
        assert!(lock.valid_snapshot());
        lock.offset_pos = Vec3::X;
        assert!(!lock.valid_snapshot());
        lock.reset();
        lock.carrier_id = Some(CarrierId(1));
        assert!(!lock.valid_snapshot());
        lock.initialized = true;
        lock.prev_had_hit = true;
        lock.normal_ws = Vec3::Y;
        lock.candidate_carrier_id = lock.carrier_id;
        lock.prev_input_contact = true;
        lock.locked = true;
        assert!(!lock.valid_snapshot());
        lock.anchor_normal_local = Vec3::Y;
        assert!(lock.valid_snapshot());
        lock.forced_unlock = true;
        assert!(!lock.valid_snapshot());
        lock.forced_unlock = false;
        lock.prev_had_hit = false;
        assert!(!lock.valid_snapshot());
        lock.prev_had_hit = true;
        lock.offset_vel.x = f32::INFINITY;
        assert!(!lock.valid_snapshot());
    }
}

/// A miss may still carry a nonzero weight while the last contact fades out.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LegPlan {
    /// Whether this sample supplied a usable support plane, independent of stance.
    pub hit: bool,
    /// Smoothed world-space point for the two-bone solve, including sole clearance.
    pub ankle_target_ws: Vec3,
    /// World-space slope-limited support direction for ankle alignment.
    pub ground_normal_ws: Vec3,
    /// Influence in `[0, 1]` after fading in or out of contact.
    pub weight: f32,
    /// Whether the target is following a world or carrier anchor.
    pub locked: bool,
    /// Optional world-space toe ray contact used to detect separate stair treads.
    pub toe_hit_ws: Option<Vec3>,
    /// Probe-to-probe span when the toe lies off the support plane.
    pub toe_ground_delta_ws: Vec3,
}

/// Immutable handoff between ground probing, torso coupling and leg IK.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FootPlantingPlan {
    /// Positive down, negative for a lift.
    pub pelvis_drop: f32,
    /// World-space translation to apply before either leg solve.
    pub pelvis_world_shift: Vec3,
    /// Normalized sum of supporting contact normals, falling back to character up.
    pub avg_ground_normal_ws: Vec3,
    /// Per-foot goals sampled together from the pre-IK pose.
    pub legs: [LegPlan; 2],
}

fn position(frame: Affine3A) -> Vec3 {
    frame.translation.into()
}
fn point(frame: Affine3A, p: Vec3) -> Vec3 {
    position(frame) + mat3a_mul_vec3(frame.matrix3, p)
}
fn reject(v: Vec3, unit: Vec3) -> Vec3 {
    v - unit * vec3_dot(v, unit)
}
fn character_up(skeleton: &Skeleton, pose: &Pose) -> Vec3 {
    let up = skeleton.coord_system().up;
    vec3_normalize_or(mat3a_mul_vec3(pose.root().matrix3, up), up)
}

fn slope_normal(up: Vec3, normal: Vec3, limit: Radians) -> Vec3 {
    // Even an unrestricted rig needs a finite sole clearance near vertical walls.
    let angle = clamp(limit.get(), 0.0, Radians::from_degrees(89.0).get());
    let n = vec3_normalize_or(normal, up);
    let (s, c) = sin_cos(angle);
    if vec3_dot(up, n) >= c {
        return n;
    }
    match vec3_normalize_checked(reject(n, up)) {
        Some(tangent) => up * c + tangent * s,
        None => up,
    }
}

impl LegConfig {
    fn valid(&self, skeleton: &Skeleton, pelvis: BoneId) -> bool {
        self.sole_height.is_finite()
            && self.sole_height >= 0.0
            && (0.0..=1.0).contains(&self.soften)
            && [
                self.knee_axis,
                self.ankle_up_axis,
                self.ankle_forward_axis,
                self.knee_pole_local,
            ]
            .into_iter()
            .all(Vec3::is_finite)
            && pelvis < self.hip
            && self.hip < self.knee
            && self.knee < self.ankle
            && self.ankle.index() < skeleton.len()
            && skeleton.is_in_subtree(pelvis, self.hip)
            && skeleton.is_in_subtree(self.hip, self.knee)
            && skeleton.is_in_subtree(self.knee, self.ankle)
            && self
                .toe
                .is_none_or(|t| t > self.ankle && skeleton.is_in_subtree(self.ankle, t))
    }
}

impl FootPlantingConfig {
    /// Both chains must descend from a non-root pelvis and occupy disjoint subtrees.
    /// Distances and times must be finite and nonnegative, except that a
    /// nonpositive sphere radius selects rays. Sole height must fit the probe.
    pub fn is_valid_for(&self, skeleton: &Skeleton) -> bool {
        let [a, b] = &self.legs;
        let span = self
            .ray_max_distance
            .max(self.ray_up_offset)
            .max(self.sphere_radius);
        let max_magnitude = sqrt(f32::MAX);
        self.sphere_radius.is_finite()
            && self.sphere_radius <= max_magnitude
            && [
                self.ray_up_offset,
                self.ray_max_distance,
                self.pelvis_halflife,
                self.max_pelvis_drop,
                self.max_pelvis_lift,
                self.max_slope.get(),
                self.unlock_radius,
                self.lock_blend_halflife,
                self.miss_fade_halflife,
                self.speed_lock_threshold,
                self.height_lock_threshold,
            ]
            .into_iter()
            .all(|v| (0.0..=max_magnitude).contains(&v))
            && self
                .legs
                .iter()
                .all(|leg| leg.sole_height <= span && leg.sole_height / 0.01 <= max_magnitude)
            && skeleton.parent(self.pelvis).is_some()
            && self.legs.iter().all(|leg| leg.valid(skeleton, self.pelvis))
            && !skeleton.is_in_subtree(a.hip, b.hip)
            && !skeleton.is_in_subtree(b.hip, a.hip)
    }
}

#[derive(Clone, Copy)]
struct Sample {
    hip: Vec3,
    start_inv: Mat3A,
    knee: Vec3,
    ankle: Vec3,
    toe: Option<Vec3>,
}

impl Sample {
    fn read(skeleton: &Skeleton, pose: &mut Pose, leg: &LegConfig) -> Option<Self> {
        // Match apply_two_bone_ik_range: hip scale belongs on the segments.
        let parent = pose.model_lazy(skeleton, skeleton.parent(leg.hip)?);
        let mut start = pose.local(leg.hip);
        start.scale = Vec3::ONE;
        let start_inv = try_invert_mat3a((parent * start.to_affine3a()).matrix3)?;
        let mut read = |bone| position(pose.model_lazy(skeleton, bone));
        Some(Self {
            hip: read(leg.hip),
            start_inv,
            knee: read(leg.knee),
            ankle: read(leg.ankle),
            toe: leg.toe.map(&mut read),
        })
    }

    fn support_shift(&self, target: Vec3, up: Vec3, soften: f32) -> f32 {
        // Intersect the world-vertical line with the soft reach sphere in
        // joint space. Its direction need not have unit length after pullback.
        let local = |v| mat3a_mul_vec3(self.start_inv, v);
        let length =
            vec3_length(local(self.knee - self.hip)) + vec3_length(local(self.ankle - self.knee));
        let reach = length * clamp(soften, 0.0, 1.0);
        let delta = local(target - self.hip);
        let vertical = local(up);
        let axis = vec3_normalize_or_zero(vertical);
        let height = sqrt(reach * reach - vec3_length_sq(reject(delta, axis)));
        let limit = safe_div(vec3_dot(delta, axis) + height, vec3_length(vertical), 0.0);
        vec3_dot(target - self.ankle, up).min(limit)
    }
}

const PROBE: [f32; 4] = [0.3, 0.6, 1.0, 1.0];
const HIT: [f32; 4] = [0.2, 1.0, 0.4, 1.0];
const LOCK: [f32; 4] = [1.0, 0.6, 0.1, 1.0];

enum GroundHit {
    Sphere(RaycastHit),
    Ray(RaycastHit),
}

fn probe_ground(
    sample: Sample,
    up: Vec3,
    config: &FootPlantingConfig,
    query: &impl SpatialQuery,
    debug: &mut impl DebugSink,
) -> (Option<GroundHit>, Option<Vec3>) {
    let offset = up * config.ray_up_offset.max(0.0);
    let range = config.ray_max_distance.max(0.0);
    let mut inspect = |origin: Vec3, hit: Option<RaycastHit>| {
        debug.draw_line(origin, origin - up * range, PROBE);
        let mut hit = hit?;
        if !(0.0..=range).contains(&hit.distance) || !hit.point.is_finite() {
            return None;
        }
        hit.normal = vec3_normalize_checked(hit.normal)?;
        debug.draw_sphere(hit.point, 0.015, HIT);
        debug.draw_line(hit.point, hit.point + hit.normal * 0.15, HIT);
        Some(hit)
    };
    let origin = sample.ankle + offset;
    if config.sphere_radius > 0.0 {
        match query.cast_sphere(origin, config.sphere_radius, -up, range) {
            SphereCastResult::Miss => return (inspect(origin, None).map(GroundHit::Sphere), None),
            SphereCastResult::Hit(hit) => {
                return (inspect(origin, Some(hit)).map(GroundHit::Sphere), None);
            }
            SphereCastResult::Unsupported => {}
        }
    }
    // Check both rays before selecting a tread. The toe may start above the
    // ankle and its hit need not be reachable from the ankle's ray origin.
    let mut ray = |origin| {
        inspect(origin, query.cast_ray(origin, -up, range))
            .filter(|hit| (0.0..=range).contains(&vec3_dot(origin - hit.point, up)))
    };
    let ankle = ray(origin);
    let toe = sample.toe.and_then(|p| ray(p + offset));
    let surface = match (ankle, toe) {
        (Some(a), Some(t)) => {
            // Two treads can have identical normals. Check both tangent planes
            // before blending so a step never becomes a fictitious ramp.
            let span = t.point - a.point;
            if a.carrier_id == t.carrier_id
                && abs(vec3_dot(span, a.normal)) <= 0.002
                && abs(vec3_dot(span, t.normal)) <= 0.002
            {
                Some(RaycastHit {
                    normal: vec3_normalize_or(a.normal + t.normal, a.normal),
                    ..a
                })
            } else {
                let higher = if vec3_dot(span, up) > 0.0 { t } else { a };
                Some(RaycastHit {
                    normal: up,
                    ..higher
                })
            }
        }
        _ => ankle.or(toe),
    };
    (surface.map(GroundHit::Ray), toe.map(|t| t.point))
}

impl FootLockState {
    fn infer_contact(
        &self,
        config: &FootPlantingConfig,
        up: Vec3,
        clearance: f32,
        hip_height: f32,
        motion: Vec3,
        dt: f32,
    ) -> bool {
        let hysteresis = if self.prev_input_contact { 1.5 } else { 1.0 };
        let distance = config.speed_lock_threshold.max(0.0) * hysteresis * dt;
        clearance <= config.height_lock_threshold.max(0.0) * hysteresis
            && (!self.initialized
                || dt == 0.0
                || (hip_height - self.prev_hip_rel_height <= distance
                    && vec3_length_sq(reject(motion, up)) <= distance * distance))
    }

    // Free and locked targets share the same frame for the entire tick. On a
    // carrier switch release first, then allow the next sample to acquire.
    fn resolve_lock(
        &mut self,
        surface: &Surface,
        ankle: Vec3,
        input: bool,
        config: &FootPlantingConfig,
    ) -> (Vec3, Vec3) {
        let radius = config.unlock_radius.max(0.0);
        let too_far = |v| vec3_length_sq(v) > radius * radius;
        let free = (surface.goal, surface.normal);
        let was_locked = self.locked;
        if !input {
            self.forced_unlock = false;
        }
        if self.locked && input && surface.valid && self.carrier_id == surface.id() {
            let (p, n) = match &surface.carrier {
                Some(c) => (
                    point(c.world, self.anchor_local),
                    mat3a_mul_vec3(c.local.matrix3.transpose(), self.anchor_normal_local),
                ),
                None => (self.anchor_local, self.anchor_normal_local),
            };
            if !too_far(p - ankle) && !too_far(p - surface.goal) {
                return (p, vec3_normalize_or(n, surface.normal));
            }
            self.forced_unlock = true;
        }
        self.locked = false;
        self.carrier_id = None;
        self.anchor_local = surface.goal;
        self.anchor_normal_local = surface.normal;
        if was_locked
            || !input
            || self.forced_unlock
            || !surface.valid
            || too_far(surface.goal - ankle)
        {
            return free;
        }
        let (anchor, axis) = match &surface.carrier {
            Some(c) => (
                point(c.local, surface.goal),
                mat3a_mul_vec3(c.world.matrix3.transpose(), surface.normal),
            ),
            None => free,
        };
        if let Some(axis) = vec3_normalize_checked(axis).filter(|_| anchor.is_finite()) {
            self.locked = true;
            self.carrier_id = surface.id();
            self.anchor_local = anchor;
            self.anchor_normal_local = axis;
        }
        free
    }

    fn blend_normal(
        &mut self,
        normal: Vec3,
        transition: bool,
        up: Vec3,
        config: &FootPlantingConfig,
        dt: f32,
    ) {
        if transition && self.initialized {
            self.normal_offset = self.normal_ws - normal;
        }
        self.normal_offset = vec3_deadzone(
            damper_exact_vec3(
                self.normal_offset,
                Vec3::ZERO,
                config.lock_blend_halflife.max(0.0),
                dt,
            ),
            DEADZONE_EPS,
        );
        self.normal_ws = slope_normal(up, normal + self.normal_offset, config.max_slope);
    }

    fn clamp_residual(&mut self, radius: f32) {
        if radius <= 0.0 {
            self.offset_pos = Vec3::ZERO;
            self.offset_vel = Vec3::ZERO;
            return;
        }
        let length_sq = vec3_length_sq(self.offset_pos);
        if length_sq >= radius * radius && length_sq > 0.0 {
            // Normalize a scaled vector to avoid overflow on large teleports.
            let scaled = self.offset_pos / self.offset_pos.abs().max_element();
            let radial = vec3_normalize_or_zero(scaled);
            self.offset_pos = radial * radius;
            if vec3_length_sq(self.offset_pos) > radius * radius {
                self.offset_pos *= 1.0 - 2.0 * f32::EPSILON;
            }
            self.offset_vel -= radial * vec3_dot(radial, self.offset_vel).max(0.0);
        }
    }

    fn follow(
        &mut self,
        goal: Vec3,
        displacement: Vec3,
        transition: bool,
        config: &FootPlantingConfig,
        dt: f32,
    ) {
        let velocity = if dt > EPS {
            displacement / dt
        } else {
            Vec3::ZERO
        };
        if transition && self.initialized {
            // The previous output is at t-dt. Rebase both channels against
            // the destination at that same instant, then advance exactly once.
            self.offset_pos = self.contact_pos - (goal - displacement);
            self.offset_vel = self.contact_vel - velocity;
        }
        let radius = config.unlock_radius.max(0.0);
        self.clamp_residual(radius);
        (self.offset_pos, self.offset_vel) = decay_spring_damper_exact_vec3(
            self.offset_pos,
            self.offset_vel,
            config.lock_blend_halflife.max(0.0),
            dt,
        );
        self.clamp_residual(radius);
        self.contact_pos = goal + self.offset_pos;
        self.contact_vel = velocity + self.offset_vel;
    }
}

/// Both transforms come from one observation of the candidate surface.
struct CarrierFrame {
    id: CarrierId,
    world: Affine3A,
    local: Affine3A,
}

impl CarrierFrame {
    fn read(query: &impl SpatialQuery, id: CarrierId) -> Option<Self> {
        let world = query.carrier_transform(id)?;
        Some(Self {
            id,
            world,
            local: try_invert_affine(world)?,
        })
    }
}

struct Surface {
    goal: Vec3,
    normal: Vec3,
    valid: bool,
    carrier: Option<CarrierFrame>,
}

impl Surface {
    fn id(&self) -> Option<CarrierId> {
        self.carrier.as_ref().map(|c| c.id)
    }
}

struct GroundFrame<'a, Q> {
    up: Vec3,
    base: Vec3,
    config: &'a FootPlantingConfig,
    query: &'a Q,
    dt: f32,
}

impl<Q: SpatialQuery> GroundFrame<'_, Q> {
    // Off-axis witnesses define a plane, not the ground height beneath the
    // ankle. Reject grazing planes and intersections beyond either probe end.
    fn axial_height(&self, ankle: Vec3, hit: RaycastHit) -> Option<f32> {
        let cosine = vec3_dot(hit.normal, self.up);
        if cosine <= 1e-3 {
            return None;
        }
        let height = vec3_dot(hit.point - ankle, hit.normal) / cosine;
        let distance = self.config.ray_up_offset - height;
        (0.0..=self.config.ray_max_distance)
            .contains(&distance)
            .then_some(height)
    }

    fn update_leg(
        &self,
        i: usize,
        sample: Sample,
        contact: Option<bool>,
        state: &mut FootPlantingState,
        debug: &mut impl DebugSink,
    ) -> (LegPlan, bool) {
        let Self {
            up,
            base,
            config,
            query,
            dt,
        } = *self;
        let (hit, toe_hit_ws) = probe_ground(sample, up, config, query, debug);
        let projected = hit.and_then(|source| match source {
            GroundHit::Sphere(hit) => self
                .axial_height(sample.ankle, hit)
                .map(|height| (hit, height)),
            GroundHit::Ray(hit) => Some((hit, vec3_dot(hit.point - sample.ankle, up))),
        });
        let hit = projected.map(|(hit, _)| hit);
        let foot = &mut state.foot_locks[i];
        let weight = &mut state.foot_weights[i];
        let ankle = sample.ankle;
        let sole = config.legs[i].sole_height.max(0.0);
        let clearance = (vec3_dot(ankle - base, up) - sole).max(0.0);
        let hip_height = vec3_dot(ankle - sample.hip, up);
        let id = hit.and_then(|surface| surface.carrier_id);
        let carrier = id.and_then(|id| CarrierFrame::read(query, id));
        let candidate = carrier.as_ref().map(|c| c.id);
        let raw_delta = if foot.initialized {
            ankle - foot.prev_raw_ankle
        } else {
            Vec3::ZERO
        };
        let deck_delta = match &carrier {
            Some(c) if candidate == foot.candidate_carrier_id => {
                point(c.world, foot.prev_ankle_local) - foot.prev_raw_ankle
            }
            _ => Vec3::ZERO,
        };
        let input = contact.unwrap_or_else(|| {
            foot.infer_contact(
                config,
                up,
                clearance,
                hip_height,
                raw_delta - deck_delta,
                dt,
            )
        });
        let lift = if config.preserve_swing_clearance && !input {
            clearance
        } else {
            0.0
        };
        let (mut free, normal) = projected.map_or((ankle, up), |(h, height)| {
            let normal = slope_normal(up, h.normal, config.max_slope);
            let offset = height + sole / vec3_dot(normal, up).max(0.01) + lift;
            (ankle + up * offset, normal)
        });
        if !input {
            // Swing clears obstacles but never chases a hole below the foot.
            let minimum = ankle - up * (clearance - lift);
            free += up * vec3_dot(minimum - free, up).max(0.0);
        }
        let surface = Surface {
            goal: free,
            normal,
            valid: hit.is_some() && id == candidate,
            carrier,
        };
        let was_locked = foot.locked;
        let changed_surface =
            foot.prev_had_hit != hit.is_some() || candidate != foot.candidate_carrier_id;
        let (goal, normal) = foot.resolve_lock(&surface, ankle, input, config);
        let transition = was_locked != foot.locked || changed_surface;
        let displacement = if foot.locked {
            if was_locked && !changed_surface {
                goal - (foot.contact_pos - foot.offset_pos)
            } else {
                deck_delta
            }
        } else if changed_surface || !foot.initialized {
            raw_delta
        } else {
            free - foot.prev_free_goal
        };
        foot.follow(goal, displacement, transition, config, dt);
        foot.blend_normal(normal, transition, up, config, dt);
        let target_weight = if hit.is_some() { 1.0 } else { 0.0 };
        let w = if foot.initialized {
            damper_exact_f32(
                *weight,
                target_weight,
                config.miss_fade_halflife.max(0.0),
                dt,
            )
        } else {
            target_weight
        };
        *weight = if 1.0 - w < DEADZONE_EPS {
            1.0
        } else {
            deadzone(w, DEADZONE_EPS)
        };
        foot.prev_input_contact =
            input && (foot.forced_unlock || foot.locked || (surface.valid && id.is_none()));
        foot.prev_had_hit = hit.is_some();
        foot.prev_free_goal = free;
        foot.prev_raw_ankle = ankle;
        foot.candidate_carrier_id = candidate;
        foot.prev_ankle_local = surface
            .carrier
            .map_or(Vec3::ZERO, |c| point(c.local, ankle));
        foot.prev_hip_rel_height = hip_height;
        foot.initialized = true;
        if foot.locked {
            debug.draw_sphere(goal, 0.035, LOCK);
        }
        let toe_ground_delta_ws = hit.zip(toe_hit_ws).map_or(Vec3::ZERO, |(h, toe)| {
            let span = toe - h.point;
            if abs(vec3_dot(span, h.normal)) > 0.002 {
                span
            } else {
                Vec3::ZERO
            }
        });
        (
            LegPlan {
                hit: hit.is_some(),
                ankle_target_ws: foot.contact_pos,
                ground_normal_ws: foot.normal_ws,
                weight: *weight,
                locked: foot.locked,
                toe_hit_ws,
                toe_ground_delta_ws,
            },
            input,
        )
    }
}

/// Sample both legs before applying any changes. `Some` supplies authoritative
/// animation contact. `None` enables the clearance and relative-speed heuristic.
/// Invalid or overlapping chains disable the pass. A nonpositive or nonfinite
/// time step evaluates the current sample without advancing the snapshot.
#[allow(clippy::too_many_arguments)]
pub fn probe_foot_planting(
    skeleton: &Skeleton,
    pose: &mut Pose,
    config: &FootPlantingConfig,
    state: &mut FootPlantingState,
    query: &impl SpatialQuery,
    foot_contacts: [Option<bool>; 2],
    dt: f32,
    debug: &mut impl DebugSink,
) -> FootPlantingPlan {
    let up = character_up(skeleton, pose);
    let mut plan = FootPlantingPlan {
        avg_ground_normal_ws: up,
        ..Default::default()
    };
    if !config.is_valid_for(skeleton)
        || skeleton.len() != pose.len()
        || try_invert_affine(pose.root()).is_none()
    {
        return plan;
    }
    // Stage both feet and the pelvis together. Overflow in derived velocities
    // or carrier coordinates must not poison subsequent rollback snapshots.
    let destination = state;
    let mut state = *destination;
    let dt = if dt.is_finite() && dt > 0. { dt } else { 0. };
    let frame = GroundFrame {
        up,
        base: position(pose.root()),
        config,
        query,
        dt,
    };
    pose.model_lazy(skeleton, config.pelvis);
    let samples = config.legs.map(|leg| Sample::read(skeleton, pose, &leg));
    let mut normals = Vec3::ZERO;
    let mut shift = f32::INFINITY;
    for (i, sample) in samples.into_iter().enumerate() {
        let Some(sample) = sample else {
            continue;
        };
        let (leg, support) = frame.update_leg(i, sample, foot_contacts[i], &mut state, debug);
        plan.legs[i] = leg;
        if leg.hit && support {
            normals += leg.ground_normal_ws;
            shift = shift.min(sample.support_shift(leg.ankle_target_ws, up, config.legs[i].soften));
        }
    }
    let min = -config.max_pelvis_drop.max(0.0);
    let max = config.max_pelvis_lift.max(0.0);
    let goal = if shift.is_finite() {
        clamp(shift, min, max)
    } else {
        0.0
    };
    let (x, v) = simple_spring_damper_exact_f32(
        state.pelvis_offset,
        state.pelvis_velocity,
        goal,
        config.pelvis_halflife.max(0.0),
        dt,
    );
    state.pelvis_offset = clamp(x, min, max);
    state.pelvis_velocity = if x == state.pelvis_offset { v } else { 0.0 };
    if !state.valid_snapshot()
        || !state.foot_locks.iter().all(FootLockState::valid_snapshot)
        || !plan
            .legs
            .iter()
            .all(|leg| leg.toe_ground_delta_ws.is_finite())
    {
        return FootPlantingPlan {
            avg_ground_normal_ws: up,
            ..Default::default()
        };
    }
    if dt > 0.0 {
        *destination = state;
    }
    plan.pelvis_drop = -state.pelvis_offset;
    plan.pelvis_world_shift = up * state.pelvis_offset;
    plan.avg_ground_normal_ws = vec3_normalize_or(normals, up);
    plan
}

/// Translate just the pelvis, leaving character and skeleton roots untouched.
pub fn apply_foot_planting_pelvis(
    skeleton: &Skeleton,
    pose: &mut Pose,
    config: &FootPlantingConfig,
    plan: &FootPlantingPlan,
) {
    let pelvis = config.pelvis;
    let Some(parent) = skeleton.parent(pelvis) else {
        return;
    };
    if pose.len() != skeleton.len() || !config.is_valid_for(skeleton) {
        return;
    }
    if plan.pelvis_world_shift != Vec3::ZERO {
        let Some(inv) = try_invert_mat3a(pose.model_lazy(skeleton, parent).matrix3) else {
            return;
        };
        let local = pose.local(pelvis).translation + mat3a_mul_vec3(inv, plan.pelvis_world_shift);
        if local.is_finite() {
            pose.set_local_translation(skeleton, pelvis, local);
        }
    }
    pose.refresh_subtree(skeleton, pelvis);
}

fn align_ankle(
    skeleton: &Skeleton,
    pose: &mut Pose,
    leg: &LegConfig,
    plan: &LegPlan,
    normal: Vec3,
    heading: Vec3,
) {
    // Aim in the rotation frame, with joint scale applied to the local axes.
    let mut joint = pose.model_lazy(skeleton, leg.ankle);
    let local = pose.local(leg.ankle);
    let scale = local.scale;
    if scale.abs().min_element() <= EPS {
        return;
    }
    joint.matrix3.x_axis /= scale.x;
    joint.matrix3.y_axis /= scale.y;
    joint.matrix3.z_axis /= scale.z;
    let aim = solve_aim_ik_raw(
        joint,
        &AimIkParams {
            forward: leg.ankle_up_axis * scale,
            up: leg.ankle_forward_axis * scale,
            offset: Vec3::ZERO,
            target: position(joint) + normal,
            pole_vector: heading,
            twist_angle: Radians::ZERO,
            weight: plan.weight,
            offset_fallback: OffsetFallback::Strict,
        },
    );
    let q = quat_normalize(quat_mul(local.rotation, aim.correction));
    pose.set_local_rotation(skeleton, leg.ankle, q);
}

fn roll_toe(
    skeleton: &Skeleton,
    pose: &mut Pose,
    leg: &LegConfig,
    plan: &LegPlan,
    normal: Vec3,
    limit: Radians,
) {
    if !plan.locked {
        return;
    }
    let Some(toe) = leg.toe else {
        return;
    };
    // Both directions come from the same pre-IK probes. Reach error must
    // never pitch the toe, even if the ankle misses its goal laterally.
    let span = plan.toe_ground_delta_ws;
    let forward = reject(span, normal);
    if vec3_length_sq(forward) <= EPS_SQ {
        return;
    }
    let parent = skeleton.parent(toe).unwrap();
    let Some(inv) = try_invert_mat3a(pose.model_lazy(skeleton, parent).matrix3) else {
        return;
    };
    let from = mat3a_mul_vec3(inv, forward);
    let to = mat3a_mul_vec3(inv, span);
    let angle = vec3_angle_between(from, to).min(limit.get().max(0.0));
    let pitch = quat_from_axis_angle(vec3_cross(from, to), angle * plan.weight);
    pose.set_local_rotation(
        skeleton,
        toe,
        quat_normalize(quat_mul(pitch, pose.local(toe).rotation)),
    );
}

/// Solve a previously probed plan after any pelvis, spine or torso pre-pull.
/// The final refresh includes toes, shoes and other off-chain descendants.
pub fn solve_foot_planting_legs(
    skeleton: &Skeleton,
    pose: &mut Pose,
    config: &FootPlantingConfig,
    plan: &FootPlantingPlan,
    debug: &mut impl DebugSink,
) {
    if !config.is_valid_for(skeleton) || skeleton.len() != pose.len() {
        return;
    }
    let root = pose.root();
    let Some(inv) = try_invert_affine(root) else {
        return;
    };
    let up = character_up(skeleton, pose);
    let pelvis = pose.model_lazy(skeleton, config.pelvis);
    for (leg, step) in config.legs.iter().zip(&plan.legs) {
        if step.weight <= EPS {
            continue;
        }
        let hip = pose.model_lazy(skeleton, leg.hip);
        let knee = pose.model_lazy(skeleton, leg.knee);
        let ankle = pose.model_lazy(skeleton, leg.ankle);
        let heading = mat3a_mul_vec3(ankle.matrix3, leg.ankle_forward_axis);
        // Determine the knee plane in character space, even under root scale.
        let target = point(inv, step.ankle_target_ws);
        let start = point(inv, position(hip));
        let axis = vec3_normalize_or_zero(target - start);
        let upper = mat3a_mul_vec3(inv.matrix3, position(knee) - position(hip));
        let animated_axis =
            vec3_normalize_or_zero(mat3a_mul_vec3(inv.matrix3, position(ankle) - position(hip)));
        let bend = reject(reject(upper, animated_axis), axis);
        let pole = vec3_normalize_or(
            mat3a_mul_vec3(root.matrix3, bend),
            mat3a_mul_vec3(pelvis.matrix3, leg.knee_pole_local),
        );
        // The range solver consumes root-inclusive FK, so use the original
        // world point here, avoiding a lossy round trip through the root.
        apply_two_bone_ik_range(
            skeleton,
            pose,
            &TwoBoneIkParams {
                start: leg.hip,
                mid: leg.knee,
                end: leg.ankle,
                target: step.ankle_target_ws,
                pole_vector: pole,
                mid_axis: leg.knee_axis,
                soften: leg.soften,
                twist_angle: Radians::ZERO,
                weight: step.weight,
                soften_curve: SoftenCurve::Rational,
            },
        );
        let normal = slope_normal(up, step.ground_normal_ws, config.max_slope);
        align_ankle(skeleton, pose, leg, step, normal, heading);
        roll_toe(skeleton, pose, leg, step, normal, config.max_slope);
        pose.refresh_subtree(skeleton, leg.hip);
        let actual = position(pose.model_lazy(skeleton, leg.ankle));
        debug.draw_line(actual, actual + normal * 0.12, HIT);
    }
}

/// Probe and apply in one call when no intermediate torso coupling is needed.
#[allow(clippy::too_many_arguments)]
#[doc(alias = "foot-planting")]
pub fn step_foot_planting(
    skeleton: &Skeleton,
    pose: &mut Pose,
    config: &FootPlantingConfig,
    state: &mut FootPlantingState,
    query: &impl SpatialQuery,
    foot_contacts: [Option<bool>; 2],
    dt: f32,
    debug: &mut impl DebugSink,
) -> FootPlantingPlan {
    let plan = probe_foot_planting(
        skeleton,
        pose,
        config,
        state,
        query,
        foot_contacts,
        dt,
        debug,
    );
    apply_foot_planting_pelvis(skeleton, pose, config, &plan);
    solve_foot_planting_legs(skeleton, pose, config, &plan, debug);
    plan
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ik::tests::{near, rig};
    use crate::{NoopDebugSink, RaycastFn, RecordedSpatialQuery};
    use alloc::vec;
    use core::cell::Cell;
    use glam::Quat;

    const DT: f32 = 1.0 / 60.0;
    const STANCE: [Option<bool>; 2] = [Some(true); 2];

    fn biped() -> (Skeleton, FootPlantingConfig) {
        let s = rig(&[
            (None, Vec3::ZERO),
            (Some(0), Vec3::Y),
            (Some(1), -Vec3::X * 0.15),
            (Some(2), Vec3::new(0., -0.46, -0.17)),
            (Some(3), Vec3::new(0., -0.46, 0.17)),
            (Some(4), -Vec3::Z * 0.2),
            (Some(4), Vec3::Z * 0.04),
            (Some(1), Vec3::X * 0.15),
            (Some(7), Vec3::new(0., -0.46, -0.17)),
            (Some(8), Vec3::new(0., -0.46, 0.17)),
            (Some(9), -Vec3::Z * 0.2),
            (Some(9), Vec3::Z * 0.04),
        ]);
        let config = FootPlantingConfig {
            pelvis: BoneId(1),
            legs: [2, 7].map(|i| LegConfig {
                hip: BoneId(i),
                knee: BoneId(i + 1),
                ankle: BoneId(i + 2),
                toe: Some(BoneId(i + 3)),
                ..Default::default()
            }),
            ..Default::default()
        };
        (s, config)
    }

    fn plane(p: Vec3, normal: Vec3) -> impl SpatialQuery {
        RaycastFn(move |o: Vec3, d: Vec3, max: f32| {
            let t = vec3_dot(p - o, normal) / vec3_dot(d, normal);
            (0.0..=max).contains(&t).then_some(RaycastHit {
                distance: t,
                point: o + d * t,
                normal,
                carrier_id: None,
            })
        })
    }

    fn step(
        s: &Skeleton,
        pose: &mut Pose,
        cfg: &FootPlantingConfig,
        state: &mut FootPlantingState,
        query: &impl SpatialQuery,
    ) -> FootPlantingPlan {
        pose.reset_to_rest(s, Affine3A::IDENTITY).unwrap();
        step_foot_planting(s, pose, cfg, state, query, STANCE, DT, &mut NoopDebugSink)
    }

    #[test]
    fn slope_settles_both_soles_within_two_mm_and_refreshes_shoes() {
        let (s, cfg) = biped();
        let mut pose = Pose::from_rest(&s);
        let mut state = FootPlantingState::default();
        let normal = quat_mul_vec3(
            quat_from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_6),
            Vec3::Y,
        );
        let floor = plane(Vec3::ZERO, normal);
        let first = step(&s, &mut pose, &cfg, &mut state, &floor);
        assert!(first.pelvis_drop > 0. && first.pelvis_drop < 0.01);
        let mut last = first.pelvis_drop;
        for _ in 0..90 {
            let plan = step(&s, &mut pose, &cfg, &mut state, &floor);
            assert!(plan.pelvis_drop >= last - EPS && plan.pelvis_drop - last < 0.012);
            last = plan.pelvis_drop;
            near(plan.avg_ground_normal_ws, normal);
        }
        assert!(last > 0.07 && last < 0.08);
        assert!(!pose.is_local_dirty(BoneId(0)));
        for leg in &cfg.legs {
            let ankle = pose.model_if_synced(leg.ankle).unwrap();
            let up = mat3a_mul_vec3(ankle.matrix3, leg.ankle_up_axis);
            assert!(abs(vec3_dot(position(ankle), normal) - leg.sole_height) < 0.002);
            near(up, normal);
            assert!(vec3_angle_between(up, Vec3::Y) <= cfg.max_slope.get());
            assert!(pose.model_if_synced(leg.toe.unwrap()).is_some());
            assert!(pose.model_if_synced(BoneId(leg.ankle.0 + 2)).is_some());
        }
    }

    #[test]
    fn cliff_limits_real_hits_and_fades_misses_with_bounded_motion() {
        let (s, mut cfg) = biped();
        let mut pose = Pose::from_rest(&s);
        let mut state = FootPlantingState::default();
        let cliff = RaycastFn(|o: Vec3, d, max| {
            let y = if o.x > 0. { -10. } else { 0. };
            plane(Vec3::Y * y, Vec3::Y).cast_ray(o, d, max)
        });
        step(
            &s,
            &mut pose,
            &cfg,
            &mut state,
            &plane(-0.05 * Vec3::Y, Vec3::Y),
        );
        let mut prev = position(pose.model_if_synced(cfg.legs[1].ankle).unwrap());
        let mut weight = 1.;
        for _ in 0..60 {
            let plan = step(&s, &mut pose, &cfg, &mut state, &cliff);
            assert!(plan.legs[0].hit && !plan.legs[1].hit);
            assert!(plan.legs[1].weight < weight && weight - plan.legs[1].weight < 0.15);
            weight = plan.legs[1].weight;
            let next = position(pose.model_if_synced(cfg.legs[1].ankle).unwrap());
            assert!(next.is_finite() && vec3_length(next - prev) < 0.02);
            prev = next;
            assert!(plan.pelvis_drop <= cfg.max_pelvis_drop);
        }
        assert!(weight < 0.001);
        cfg.ray_max_distance = 12.;
        state.reset();
        for _ in 0..120 {
            let plan = step(&s, &mut pose, &cfg, &mut state, &cliff);
            assert!(plan.legs[1].hit && plan.pelvis_drop <= cfg.max_pelvis_drop);
            assert!(pose.locals().iter().all(|t| t.is_finite()));
        }
        assert!(abs(state.pelvis_offset + cfg.max_pelvis_drop) < 1e-5);
    }

    #[test]
    fn reversal_consumes_contact_until_a_new_edge_and_springs_both_ways() {
        let (s, cfg) = biped();
        let mut pose = Pose::from_rest(&s);
        let mut state = FootPlantingState::default();
        let floor = plane(Vec3::ZERO, Vec3::Y);
        let mut tick = |x, input| {
            pose.reset_to_rest(&s, Affine3A::from_translation(Vec3::X * x))
                .unwrap();
            step_foot_planting(
                &s,
                &mut pose,
                &cfg,
                &mut state,
                &floor,
                [Some(input); 2],
                DT,
                &mut NoopDebugSink,
            )
            .legs[0]
        };
        let initial = tick(0., true);
        assert!(tick(0.379, true).locked);
        let released = tick(0.381, true);
        assert!(!released.locked);
        let dx = released.ankle_target_ws.x - initial.ankle_target_ws.x;
        assert!(dx > 0. && dx < 0.03);
        for _ in 0..50 {
            assert!(!tick(0.35, true).locked);
        }
        let free = tick(0.35, false);
        let locked = tick(0.25, true);
        assert!(locked.locked && !free.locked);
        assert!(abs(locked.ankle_target_ws.x - free.ankle_target_ws.x) < 0.01);
        for _ in 0..60 {
            assert!(tick(0.25, true).locked);
        }
        near(
            tick(0.25, true).ankle_target_ws,
            initial.ankle_target_ws + Vec3::X * 0.25,
        );
    }

    struct Stairs {
        result: SphereCastResult,
        rays: Cell<usize>,
    }
    impl SpatialQuery for Stairs {
        fn cast_ray(&self, o: Vec3, d: Vec3, max: f32) -> Option<RaycastHit> {
            self.rays.set(self.rays.get() + 1);
            let higher = (o.z < -0.1) == (o.x < 0.);
            plane(Vec3::Y * if higher { 0.16 } else { 0. }, Vec3::Y).cast_ray(o, d, max)
        }
        fn cast_sphere(&self, o: Vec3, radius: f32, d: Vec3, max: f32) -> SphereCastResult {
            assert!(abs(o.y - 0.58) < EPS && abs(o.z) < EPS);
            assert_eq!((radius, d, max), (0.08, Vec3::NEG_Y, 1.2));
            self.result
        }
    }

    #[test]
    fn raised_toe_ray_can_hit_a_tread_above_the_ankle_probe_origin() {
        let (s, mut cfg) = biped();
        cfg.ray_up_offset = 0.10;
        cfg.ray_max_distance = 1.2;
        let stairs = RaycastFn(|o: Vec3, d, max| {
            let toe = o.z < -0.1;
            assert!(abs(o.y - if toe { 0.28 } else { 0.18 }) < EPS);
            plane(Vec3::Y * if toe { 0.22 } else { 0. }, Vec3::Y).cast_ray(o, d, max)
        });
        for radius in [0., 0.08] {
            cfg.sphere_radius = radius;
            let mut pose = Pose::from_rest(&s);
            for leg in &cfg.legs {
                pose.set_local_translation(&s, leg.toe.unwrap(), Vec3::new(0., 0.10, -0.2));
            }
            pose.refresh_all(&s);
            let mut state = FootPlantingState::default();
            let plan = step_foot_planting(
                &s,
                &mut pose,
                &cfg,
                &mut state,
                &stairs,
                STANCE,
                DT,
                &mut NoopDebugSink,
            );
            for (leg, lock) in plan.legs.iter().zip(state.foot_locks) {
                assert!(leg.hit && leg.locked);
                assert!(abs(lock.anchor_local.y - 0.30) < EPS);
            }
        }
    }

    #[test]
    fn only_unsupported_sweeps_cast_dual_rays_and_select_the_higher_tread() {
        let (s, cfg) = biped();
        let mut pose = Pose::from_rest(&s);
        let mut state = FootPlantingState::default();
        let mut stairs = Stairs {
            result: SphereCastResult::Miss,
            rays: Cell::new(0),
        };
        let plan = step(&s, &mut pose, &cfg, &mut state, &stairs);
        assert!(plan.legs.iter().all(|leg| !leg.hit && leg.weight == 0.));
        assert_eq!(stairs.rays.get(), 0);
        stairs.result = SphereCastResult::Unsupported;
        let plan = step(&s, &mut pose, &cfg, &mut state, &stairs);
        assert_eq!(stairs.rays.get(), 4);
        for (leg, lock) in plan.legs.iter().zip(state.foot_locks) {
            assert!(leg.hit && leg.locked && leg.toe_hit_ws.is_some());
            near(leg.ground_normal_ws, Vec3::Y);
            assert!(abs(lock.anchor_local.y - 0.24) < EPS);
            assert!((0.08..0.24).contains(&leg.ankle_target_ws.y));
        }
        for _ in 0..60 {
            step(&s, &mut pose, &cfg, &mut state, &stairs);
        }
        for leg in step(&s, &mut pose, &cfg, &mut state, &stairs).legs {
            assert!(abs(leg.ankle_target_ws.y - 0.24) < EPS);
        }
        assert_ne!(
            pose.local(cfg.legs[1].toe.unwrap()).rotation,
            Quat::IDENTITY
        );
        assert_eq!(
            pose.local(cfg.legs[0].toe.unwrap()).rotation,
            Quat::IDENTITY
        );
    }

    fn with_carrier(q: RecordedSpatialQuery, frame: Option<Affine3A>) -> RecordedSpatialQuery {
        let id = q.carriers()[0].0;
        RecordedSpatialQuery::new(
            q.ray_hits.into_vec(),
            q.sphere_hits.into_vec(),
            frame.into_iter().map(|m| (id, m)).collect(),
        )
    }

    fn elevator(t: f32) -> RecordedSpatialQuery {
        let rotation = quat_from_axis_angle(Vec3::Z, 0.2 * t);
        let translation = Vec3::new(0.08, 0.16, 0.04) * t;
        let normal = quat_mul_vec3(rotation, Vec3::Y);
        let frame = Affine3A::from_rotation_translation(rotation, translation);
        let id = CarrierId(52);
        let hits = [-0.15, 0.15]
            .into_iter()
            .map(|x| {
                let origin = Vec3::new(x, 0.58, 0.);
                let distance = (vec3_dot(origin - translation, normal) - 0.08) / normal.y;
                SphereCastResult::Hit(RaycastHit {
                    distance,
                    point: origin - Vec3::Y * distance - normal * 0.08,
                    normal,
                    carrier_id: Some(id),
                })
            })
            .collect();
        RecordedSpatialQuery::new(vec![], hits, vec![(id, frame)])
    }

    // PartialEq alone cannot distinguish the two signs of floating-point zero.
    fn state_bits(state: &FootPlantingState) -> impl Iterator<Item = u32> + '_ {
        [state.pelvis_offset, state.pelvis_velocity]
            .into_iter()
            .chain(state.foot_weights)
            .chain(state.foot_locks.iter().flat_map(|foot| {
                [
                    foot.anchor_local,
                    foot.anchor_normal_local,
                    foot.contact_pos,
                    foot.contact_vel,
                    foot.offset_pos,
                    foot.offset_vel,
                    foot.prev_raw_ankle,
                    foot.prev_free_goal,
                    foot.prev_ankle_local,
                    foot.normal_ws,
                    foot.normal_offset,
                ]
                .into_iter()
                .flat_map(|v| v.to_array())
                .chain([foot.prev_hip_rel_height])
            }))
            .map(f32::to_bits)
    }

    #[test]
    fn moving_tilting_lock_survives_replay_then_inertializes_on_carrier_loss() {
        let (s, cfg) = biped();
        let mut pose = Pose::from_rest(&s);
        let mut state = FootPlantingState::default();
        let mut snapshot = FootPlantingState::default();
        let recording: [_; 31] = core::array::from_fn(|i| elevator(i as f32 / 30.));
        for (i, query) in recording.iter().enumerate() {
            let plan = step(&s, &mut pose, &cfg, &mut state, &query.cursor());
            let inv = try_invert_affine(query.carriers()[0].1).unwrap();
            for (j, leg) in cfg.legs.iter().enumerate() {
                let ankle = pose.model_if_synced(leg.ankle).unwrap();
                let expected = Vec3::new([-0.15, 0.15][j], 0.08, 0.);
                assert!(plan.legs[j].locked);
                near(state.foot_locks[j].anchor_local, expected);
                near(point(inv, position(ankle)), expected);
                near(mat3a_mul_vec3((inv * ankle).matrix3, Vec3::Y), Vec3::Y);
            }
            if i == 12 {
                snapshot.copy_from(&state);
            }
        }
        let final_state = state;
        let expected = pose.locals().to_vec();
        state.copy_from(&snapshot);
        for query in &recording[13..] {
            step(&s, &mut pose, &cfg, &mut state, &query.cursor());
        }
        assert_eq!(state, final_state);
        assert!(state_bits(&state).eq(state_bits(&final_state)));
        for (a, b) in pose.locals().iter().zip(expected) {
            assert_eq!(
                a.rotation.to_array().map(f32::to_bits),
                b.rotation.to_array().map(f32::to_bits)
            );
            assert_eq!(
                a.translation.to_array().map(f32::to_bits),
                b.translation.to_array().map(f32::to_bits)
            );
            assert_eq!(
                a.scale.to_array().map(f32::to_bits),
                b.scale.to_array().map(f32::to_bits)
            );
        }
        let plan = step(&s, &mut pose, &cfg, &mut state, &plane(Vec3::ZERO, Vec3::Y));
        for (i, leg) in plan.legs.iter().enumerate() {
            assert!(!leg.locked && state.foot_locks[i].carrier_id.is_none());
            assert!(
                vec3_length(leg.ankle_target_ws - final_state.foot_locks[i].contact_pos) < 0.025
            );
        }
    }

    #[test]
    fn inferred_contact_tracks_passenger_motion_in_the_carrier_frame() {
        let (s, cfg) = biped();
        let mut pose = Pose::from_rest(&s);
        let mut state = FootPlantingState::default();
        for i in 0..=10 {
            let mut query = elevator(0.);
            let shift = Vec3::X * (i as f32 * 0.05);
            let frame = Affine3A::from_translation(shift);
            query = with_carrier(query, Some(frame));
            for response in &mut query.sphere_hits {
                if let SphereCastResult::Hit(hit) = response {
                    hit.point += shift;
                }
            }
            pose.reset_to_rest(&s, frame).unwrap();
            let plan = step_foot_planting(
                &s,
                &mut pose,
                &cfg,
                &mut state,
                &query.cursor(),
                [None; 2],
                DT,
                &mut NoopDebugSink,
            );
            assert!(plan.legs.iter().all(|leg| leg.locked));
            near(
                plan.legs[0].ankle_target_ws,
                shift + Vec3::new(-0.15, 0.08, 0.),
            );
        }
    }

    #[test]
    fn relative_lift_distinguishes_descending_root_from_swing() {
        let (s, mut cfg) = biped();
        let mut pose = Pose::from_rest(&s);
        let mut state = FootPlantingState::default();
        let floor = plane(Vec3::ZERO, Vec3::Y);
        for height in [0., -0.05, -0.1] {
            pose.reset_to_rest(&s, Affine3A::from_translation(Vec3::Y * height))
                .unwrap();
            let plan = probe_foot_planting(
                &s,
                &mut pose,
                &cfg,
                &mut state,
                &floor,
                [None; 2],
                DT,
                &mut NoopDebugSink,
            );
            assert!(plan.legs[0].locked);
        }
        let ankle = cfg.legs[0].ankle;
        pose.set_local_translation(&s, ankle, s.rest_local(ankle).translation + Vec3::Y * 0.04);
        let plan = probe_foot_planting(
            &s,
            &mut pose,
            &cfg,
            &mut state,
            &floor,
            [None; 2],
            DT,
            &mut NoopDebugSink,
        );
        assert!(!plan.legs[0].locked && plan.legs[1].locked);
        for preserve in [true, false] {
            state.reset();
            cfg.preserve_swing_clearance = preserve;
            let plan = probe_foot_planting(
                &s,
                &mut pose,
                &cfg,
                &mut state,
                &floor,
                [Some(false); 2],
                DT,
                &mut NoopDebugSink,
            );
            let expected = if preserve { 0.12 } else { 0.08 };
            assert!(abs(plan.legs[0].ankle_target_ws.y - expected) < EPS);
        }
    }

    #[test]
    fn nonidentity_root_and_scaled_parent_keep_world_targets_and_local_writes_separate() {
        let (s, mut cfg) = biped();
        let mut pose = Pose::from_rest(&s);
        let mut state = FootPlantingState::default();
        let root = Affine3A::from_rotation_translation(
            quat_from_axis_angle(Vec3::X, 0.6),
            Vec3::new(2., 3., 4.),
        );
        pose.reset_to_rest(&s, root).unwrap();
        let mut parent = pose.local(BoneId(0));
        parent.scale = Vec3::new(1.2, 1.0, 0.9);
        parent.rotation = quat_from_axis_angle(Vec3::Y, 0.3);
        pose.set_local(&s, BoneId(0), parent);
        let up = character_up(&s, &pose);
        let query = plane(position(root) + up * 0.05, up);
        let before = pose.locals().to_vec();
        let pelvis = position(pose.model_lazy(&s, cfg.pelvis));
        let plan = probe_foot_planting(
            &s,
            &mut pose,
            &cfg,
            &mut state,
            &query,
            STANCE,
            DT,
            &mut NoopDebugSink,
        );
        assert_eq!(pose.locals(), before);
        assert!(plan.pelvis_drop < 0.);
        apply_foot_planting_pelvis(&s, &mut pose, &cfg, &plan);
        near(
            position(pose.model_lazy(&s, cfg.pelvis)),
            pelvis + plan.pelvis_world_shift,
        );
        solve_foot_planting_legs(&s, &mut pose, &cfg, &plan, &mut NoopDebugSink);
        for (leg, target) in cfg.legs.iter().zip(plan.legs) {
            let ankle = pose.model_if_synced(leg.ankle).unwrap();
            near(position(ankle), target.ankle_target_ws);
            near(
                vec3_normalize(mat3a_mul_vec3(ankle.matrix3, leg.ankle_up_axis)),
                up,
            );
        }
        cfg.pelvis = BoneId(0);
        apply_foot_planting_pelvis(&s, &mut pose, &cfg, &plan);
        assert_eq!(pose.root(), root);
        assert_eq!(pose.local(BoneId(0)), parent);
    }

    #[test]
    fn unreachable_goal_uses_actual_ankle_for_slope_limit() {
        let (s, cfg) = biped();
        let mut pose = Pose::from_rest(&s);
        let leg = LegPlan {
            hit: true,
            ankle_target_ws: Vec3::new(2., -2., 0.),
            ground_normal_ws: Vec3::X,
            weight: 1.,
            ..Default::default()
        };
        let plan = FootPlantingPlan {
            legs: [leg; 2],
            ..Default::default()
        };
        solve_foot_planting_legs(&s, &mut pose, &cfg, &plan, &mut NoopDebugSink);
        let ankle = pose.model_if_synced(cfg.legs[0].ankle).unwrap();
        assert!(vec3_length(position(ankle) - leg.ankle_target_ws) > 1.);
        let up = mat3a_mul_vec3(ankle.matrix3, Vec3::Y);
        assert!(abs(vec3_angle_between(Vec3::Y, up) - cfg.max_slope.get()) < 1e-4);
        assert!(up.x > 0.);
    }
    #[test]
    fn hit_miss_hit_rebases_once_on_static_and_moving_surfaces() {
        let (s, cfg) = biped();
        let mut pose = Pose::from_rest(&s);
        let miss = RecordedSpatialQuery::default();
        for moving in [false, true] {
            let mut state = FootPlantingState::default();
            let ground = |t| {
                let mut q = elevator(t);
                if !moving {
                    q = with_carrier(q, None);
                    for hit in &mut q.sphere_hits {
                        if let SphereCastResult::Hit(h) = hit {
                            h.carrier_id = None;
                        }
                    }
                }
                q
            };
            let first = step(&s, &mut pose, &cfg, &mut state, &ground(0.7).cursor());
            let lost = step(&s, &mut pose, &cfg, &mut state, &miss.cursor());
            let previous = state.foot_locks;
            let next = ground(if moving { 0.75 } else { 0.7 });
            let back = step(&s, &mut pose, &cfg, &mut state, &next.cursor());
            for i in 0..2 {
                let lock = state.foot_locks[i];
                assert!(first.legs[i].locked && !lost.legs[i].locked && back.legs[i].locked);
                assert!(!previous[i].prev_had_hit && lock.prev_had_hit && !lock.forced_unlock);
                assert_eq!(lock.carrier_id.is_some(), moving);
                assert!(back.legs[i].weight > lost.legs[i].weight && back.legs[i].weight < 1.);
                let goal = lock.prev_free_goal;
                let (dp, dv) = decay_spring_damper_exact_vec3(
                    previous[i].contact_pos - goal,
                    previous[i].contact_vel,
                    cfg.lock_blend_halflife,
                    DT,
                );
                near(back.legs[i].ankle_target_ws, goal + dp);
                near(lock.contact_vel, dv);
                assert!(vec3_length(lock.contact_pos - previous[i].contact_pos) < 0.025);
            }
            for _ in 0..120 {
                step(&s, &mut pose, &cfg, &mut state, &next.cursor());
            }
            assert_eq!(state.foot_weights, [1.; 2]);
            for foot in state.foot_locks {
                near(foot.contact_pos, foot.prev_free_goal);
            }
        }
    }

    #[test]
    fn jump_residuals_are_bounded_and_misses_cannot_reset_forced_release() {
        let (s, cfg) = biped();
        let floor = plane(Vec3::Y * 0.1, Vec3::Y);
        let mut pose = Pose::from_rest(&s);
        for jump in [0.50, 1.0, -2.0] {
            let mut state = FootPlantingState::default();
            step(&s, &mut pose, &cfg, &mut state, &floor);
            pose.reset_to_rest(&s, Affine3A::from_translation(Vec3::X * jump))
                .unwrap();
            let released = step_foot_planting(
                &s,
                &mut pose,
                &cfg,
                &mut state,
                &floor,
                STANCE,
                DT,
                &mut NoopDebugSink,
            );
            for (foot, leg) in state.foot_locks.iter().zip(released.legs) {
                assert!(foot.forced_unlock && !leg.locked);
                assert!(vec3_length(foot.offset_pos) <= cfg.unlock_radius);
                assert!(abs(leg.ankle_target_ws.y - 0.18) < EPS);
                if jump.abs() >= 1.0 {
                    assert!(vec3_dot(foot.offset_pos, foot.offset_vel) <= EPS);
                }
            }
            step(
                &s,
                &mut pose,
                &cfg,
                &mut state,
                &RecordedSpatialQuery::default().cursor(),
            );
            let back = step(&s, &mut pose, &cfg, &mut state, &floor);
            assert!(back.legs.iter().all(|leg| !leg.locked));
            for foot in state.foot_locks {
                assert!(foot.forced_unlock && vec3_length(foot.offset_pos) <= cfg.unlock_radius);
            }
        }
        let mut foot = FootLockState {
            initialized: true,
            contact_vel: Vec3::X * 100.,
            ..Default::default()
        };
        foot.follow(Vec3::ZERO, -Vec3::X, true, &cfg, DT);
        assert!(vec3_length(foot.offset_pos) <= cfg.unlock_radius);
        assert!(vec3_dot(foot.offset_pos, foot.offset_vel) <= EPS);
        foot.clamp_residual(0.0);
        assert_eq!((foot.offset_pos, foot.offset_vel), (Vec3::ZERO, Vec3::ZERO));
    }

    #[test]
    fn repeated_transitions_preserve_destination_relative_velocity_at_the_same_time() {
        let cfg = FootPlantingConfig::default();
        let mut foot = FootLockState {
            initialized: true,
            contact_vel: Vec3::X,
            ..Default::default()
        };
        foot.follow(Vec3::X * DT, Vec3::X * DT, true, &cfg, DT);
        near(foot.contact_pos, Vec3::X * DT);
        near(foot.contact_vel, Vec3::X);
        for speed in [-1., 1., 0., 2., -2.] {
            let before = foot;
            let start = Vec3::X * (speed * 0.02);
            let velocity = Vec3::X * speed;
            let dt = 1e-5;
            let (dp, dv) = decay_spring_damper_exact_vec3(
                before.contact_pos - start,
                before.contact_vel - velocity,
                cfg.lock_blend_halflife,
                dt,
            );
            foot.follow(start + velocity * dt, velocity * dt, true, &cfg, dt);
            near(foot.contact_pos, start + velocity * dt + dp);
            near(foot.contact_vel, velocity + dv);
            assert!(vec3_length(foot.contact_vel - before.contact_vel) < 0.003);
        }
    }

    #[test]
    fn inferred_swing_relands_on_translating_and_rotating_deck() {
        let (s, cfg) = biped();
        let mut state = FootPlantingState::default();
        let mut pose = Pose::from_rest(&s);
        for i in 0..=30 {
            let time = DT * i as f32;
            let frame = Affine3A::from_rotation_translation(
                quat_from_axis_angle(Vec3::Y, time * 2.),
                Vec3::X * time,
            );
            pose.reset_to_rest(&s, frame).unwrap();
            let ankle = cfg.legs[0].ankle;
            let lift = match i {
                6..=18 => 0.12,
                19 => 0.06,
                _ => 0.0,
            };
            pose.set_local_translation(&s, ankle, s.rest_local(ankle).translation + Vec3::Y * lift);
            let mut deck = elevator(0.);
            deck = with_carrier(deck, Some(frame));
            for hit in &mut deck.sphere_hits {
                if let SphereCastResult::Hit(h) = hit {
                    h.point = point(frame, h.point);
                }
            }
            let plan = step_foot_planting(
                &s,
                &mut pose,
                &cfg,
                &mut state,
                &deck.cursor(),
                [None; 2],
                DT,
                &mut NoopDebugSink,
            );
            assert_eq!(plan.legs[0].locked, !(6..=19).contains(&i), "tick {i}");
            assert!(plan.legs[1].locked);
            assert_eq!(
                state.foot_locks[0].candidate_carrier_id,
                Some(CarrierId(52))
            );
        }
    }

    #[test]
    fn lateral_locks_reserve_soft_reach_in_scaled_and_reflected_hip_frames() {
        let (s, cfg) = biped();
        let floor = plane(Vec3::ZERO, Vec3::Y);
        for scale in [0.5, -0.5] {
            let mut pose = Pose::from_rest(&s);
            let mut state = FootPlantingState::default();
            for i in 0..120 {
                let root = Affine3A::from_translation(Vec3::X * if i == 0 { 0. } else { 0.25 });
                pose.reset_to_rest(&s, root).unwrap();
                let mut pelvis = pose.local(cfg.pelvis);
                pelvis.scale.x = scale;
                pose.set_local(&s, cfg.pelvis, pelvis);
                let plan = step_foot_planting(
                    &s,
                    &mut pose,
                    &cfg,
                    &mut state,
                    &floor,
                    STANCE,
                    DT,
                    &mut NoopDebugSink,
                );
                assert!(plan.legs.iter().all(|leg| leg.locked));
            }
            assert!(state.pelvis_offset < -0.10);
            for (i, leg) in cfg.legs.iter().enumerate() {
                let ankle = position(pose.model_if_synced(leg.ankle).unwrap());
                near(ankle, Vec3::new([-0.15, 0.15][i] * scale, 0.08, 0.));
            }
        }
    }

    #[test]
    fn only_stance_drives_pelvis_across_trenches_stairs_and_airborne_ticks() {
        let (s, cfg) = biped();
        let mut pose = Pose::from_rest(&s);
        let mut state = FootPlantingState::default();
        let mut tick = |height, contacts| {
            pose.reset_to_rest(&s, Affine3A::IDENTITY).unwrap();
            let floor = RaycastFn(|o: Vec3, d, max| {
                let y = if o.x > 0. { height } else { 0. };
                plane(Vec3::Y * y, Vec3::Y).cast_ray(o, d, max)
            });
            step_foot_planting(
                &s,
                &mut pose,
                &cfg,
                &mut state,
                &floor,
                contacts,
                DT,
                &mut NoopDebugSink,
            )
        };
        for _ in 0..90 {
            let plan = tick(-0.55, [Some(true), Some(false)]);
            assert!(plan.legs[1].hit && !plan.legs[1].locked);
            assert!(plan.legs[1].ankle_target_ws.y >= 0.08 - EPS);
            assert!(abs(plan.pelvis_drop) < EPS);
        }
        for _ in 0..90 {
            tick(-0.18, STANCE);
        }
        assert!(abs(tick(-0.18, STANCE).pelvis_drop - 0.18) < 1e-4);
        for _ in 0..90 {
            tick(-0.55, [Some(false); 2]);
        }
        assert!(abs(tick(-0.55, [Some(false); 2]).pelvis_drop) < EPS);
    }

    #[test]
    fn invalid_time_never_consumes_edges_and_long_misses_flush_to_positive_zero() {
        let (s, cfg) = biped();
        let mut pose = Pose::from_rest(&s);
        let mut state = FootPlantingState::default();
        let miss = RecordedSpatialQuery::default();
        for dt in [0., -1., f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for active in [false, true] {
                state.reset();
                if active {
                    step(&s, &mut pose, &cfg, &mut state, &elevator(0.).cursor());
                    step(&s, &mut pose, &cfg, &mut state, &elevator(0.5).cursor());
                }
                let saved = state;
                let q = if active { miss.clone() } else { elevator(0.5) };
                pose.reset_to_rest(&s, Affine3A::IDENTITY).unwrap();
                probe_foot_planting(
                    &s,
                    &mut pose,
                    &cfg,
                    &mut state,
                    &q.cursor(),
                    [Some(!active); 2],
                    dt,
                    &mut NoopDebugSink,
                );
                assert_eq!(saved, state);
                assert!(state_bits(&saved).eq(state_bits(&state)));
            }
        }
        for _ in 0..1000 {
            let plan = step(&s, &mut pose, &cfg, &mut state, &miss.cursor());
            for leg in plan.legs {
                assert!(leg.weight == 0. || leg.weight >= DEADZONE_EPS);
            }
        }
        assert_eq!(state.foot_weights.map(f32::to_bits), [0f32.to_bits(); 2]);
    }

    #[test]
    fn grazing_or_out_of_range_sphere_planes_cannot_pull_the_ankle_down() {
        let (s, cfg) = biped();
        let mut p = Pose::from_rest(&s);
        for cosine in [1e-4, 0.05] {
            let normal = Vec3::new(sqrt(1. - cosine * cosine), cosine, 0.);
            let hits = [-0.15, 0.15].map(|x| {
                SphereCastResult::Hit(RaycastHit {
                    distance: 0.5,
                    point: Vec3::new(x, 0.08, 0.) - normal * 0.08,
                    normal,
                    carrier_id: None,
                })
            });
            let q = RecordedSpatialQuery::new(vec![], hits.into(), vec![]);
            let mut state = FootPlantingState::default();
            let plan = step(&s, &mut p, &cfg, &mut state, &q.cursor());
            assert_eq!(plan.pelvis_drop, 0.);
            for (leg, foot) in plan.legs.iter().zip(state.foot_locks) {
                assert!(!leg.hit && !foot.locked && foot.valid_snapshot());
                assert!(abs(foot.prev_free_goal.y - 0.08) < EPS);
            }
        }
    }

    #[test]
    fn invalid_sole_or_overflowing_velocity_does_not_commit_history() {
        let (s, mut cfg) = biped();
        let mut p = Pose::from_rest(&s);
        let mut state = FootPlantingState::default();
        let floor = plane(Vec3::ZERO, Vec3::Y);
        step(&s, &mut p, &cfg, &mut state, &floor);
        let before = state;
        cfg.legs[0].sole_height = f32::MAX;
        assert!(!cfg.is_valid_for(&s));
        let plan = step(&s, &mut p, &cfg, &mut state, &floor);
        assert_eq!(state, before);
        assert_eq!(plan.legs, [LegPlan::default(); 2]);
        cfg.legs[0].sole_height = 0.08;
        state.foot_locks[0].contact_pos.x = 2e38;
        let before = state;
        let plan = step(&s, &mut p, &cfg, &mut state, &floor);
        assert_eq!(state, before);
        assert_eq!(plan.legs, [LegPlan::default(); 2]);
    }

    #[test]
    fn steep_sphere_witness_and_vertical_ray_give_the_same_limited_sole_height() {
        let (s, cfg) = biped();
        let mut pose = Pose::from_rest(&s);
        let normal = quat_mul_vec3(
            quat_from_axis_angle(Vec3::Z, Radians::from_degrees(60.).get()),
            Vec3::Y,
        );
        let mut sweep = elevator(0.);
        for (hit, x) in sweep.sphere_hits.iter_mut().zip([-0.15, 0.15]) {
            let y = (cfg.sphere_radius - normal.x * x) / normal.y;
            *hit = SphereCastResult::Hit(RaycastHit {
                distance: 0.58 - y,
                point: Vec3::new(x, y, 0.) - normal * cfg.sphere_radius,
                normal,
                carrier_id: None,
            });
        }
        let sphere = step(
            &s,
            &mut pose,
            &cfg,
            &mut FootPlantingState::default(),
            &sweep.cursor(),
        );
        let rays = step(
            &s,
            &mut pose,
            &cfg,
            &mut FootPlantingState::default(),
            &plane(Vec3::ZERO, normal),
        );
        for (a, b) in sphere.legs.iter().zip(rays.legs) {
            near(a.ankle_target_ws, b.ankle_target_ws);
            assert!(
                abs(vec3_angle_between(a.ground_normal_ws, Vec3::Y) - cfg.max_slope.get()) < 1e-4
            );
            let p = a.ankle_target_ws;
            assert!(abs(p.y + p.x * normal.x / normal.y - 0.08 / cos(cfg.max_slope.get())) < EPS);
        }
    }

    #[test]
    fn missing_transform_retries_and_carrier_loss_blends_the_last_world_normal() {
        let (s, cfg) = biped();
        let mut pose = Pose::from_rest(&s);
        let mut state = FootPlantingState::default();
        let deck = elevator(1.);
        let unavailable = with_carrier(deck.clone(), None);
        step(&s, &mut pose, &cfg, &mut state, &unavailable.cursor());
        assert!(!state.foot_locks[0].prev_input_contact && !state.foot_locks[0].locked);
        let locked = step(&s, &mut pose, &cfg, &mut state, &deck.cursor());
        assert!(locked.legs[0].locked);
        let floor = plane(Vec3::ZERO, Vec3::Y);
        let released = step(&s, &mut pose, &cfg, &mut state, &floor);
        assert!(!released.legs[0].locked);
        assert!(state.foot_locks[0].candidate_carrier_id.is_none());
        let tilt = vec3_angle_between(Vec3::Y, released.legs[0].ground_normal_ws);
        assert!(tilt > 0.1 && tilt < 0.2);
        for _ in 0..80 {
            step(&s, &mut pose, &cfg, &mut state, &floor);
        }
        near(state.foot_locks[0].normal_ws, Vec3::Y);
    }

    #[test]
    fn coplanar_toes_ignore_reach_error_and_overlapping_subtrees_are_rejected() {
        let (s, mut cfg) = biped();
        let mut pose = Pose::from_rest(&s);
        let mut state = FootPlantingState::default();
        let floor = plane(-Vec3::Y * 0.30, Vec3::Y);
        let plan = step(&s, &mut pose, &cfg, &mut state, &floor);
        for (leg, target) in cfg.legs.iter().zip(plan.legs) {
            let actual = position(pose.model_if_synced(leg.ankle).unwrap());
            assert!(target.locked && actual.y > target.ankle_target_ws.y + 0.1);
            assert_eq!(pose.local(leg.toe.unwrap()).rotation, Quat::IDENTITY);
        }
        let other = LegConfig {
            hip: BoneId(3),
            knee: BoneId(4),
            ankle: BoneId(5),
            ..Default::default()
        };
        assert!(other.valid(&s, cfg.pelvis));
        for duplicate in [cfg.legs[0], other] {
            cfg.legs[1] = duplicate;
            assert!(!cfg.is_valid_for(&s));
            let saved = state;
            let skipped = step(&s, &mut pose, &cfg, &mut state, &floor);
            assert_eq!(skipped.legs, [LegPlan::default(); 2]);
            apply_foot_planting_pelvis(&s, &mut pose, &cfg, &plan);
            solve_foot_planting_legs(&s, &mut pose, &cfg, &plan, &mut NoopDebugSink);
            assert_eq!(state, saved);
            assert!(pose.dirty_locals_iter().next().is_none());
        }
    }
}
