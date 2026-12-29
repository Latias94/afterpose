//! Fixed-step Verlet integration, alternating projections and local rotation writeback.
//!
//! Keep one [`SpringRigState`] per character on the Tier 2 display timeline. A frame may
//! contain several fixed steps or only an interpolated writeback. If rendering the same
//! character more than once, reuse the display ID with [`step_spring_bones_for_frame`].

use super::collider::{
    ColliderShape, ExternalSpringCollider, ResolvedCollider, resolve_rod_vs_collider_avoidable,
};
use super::config::*;
use super::wind::{ExternalForceInput, finite_force};
use crate::debug::DebugSink;
use crate::limits::{JointLimit, SwingLimit};
use crate::math::*;
use crate::pose::{Pose, Transform};
use crate::skeleton::{BoneId, Skeleton};
use alloc::{boxed::Box, vec, vec::Vec};
use core::f32::consts::{FRAC_PI_2, PI, TAU};
use glam::{Affine3A, Mat3A, Quat, Vec3, Vec3A};

/// Positions and displacement vectors in the chain's storage frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpringNodeState {
    /// Previous Verlet tail point, paired with `curr_pos` to encode velocity.
    pub prev_pos: Vec3,
    /// Tail position after the latest fixed-step projections.
    pub curr_pos: Vec3,
    /// Previous simulated tail displacement from its animation tip.
    pub prev_pose_offset: Vec3,
    /// Latest simulated tail displacement used for display interpolation.
    pub last_pose_offset: Vec3,
    /// Animation tip corresponding to `prev_pose_offset`.
    pub prev_anchor: Vec3,
    /// Target tip corresponding to `last_pose_offset`.
    pub last_anchor: Vec3,
    /// Final parent-space direction, or zero until the next constraint solve.
    pub solved_direction: Vec3,
}

impl SpringNodeState {
    fn finite(&self) -> bool {
        self.prev_pos.is_finite()
            && self.curr_pos.is_finite()
            && self.prev_pose_offset.is_finite()
            && self.last_pose_offset.is_finite()
            && self.prev_anchor.is_finite()
            && self.last_anchor.is_finite()
            && self.solved_direction.is_finite()
    }
}

/// Tier 2 display state, including the animation sample at the last fixed tick.
/// For gameplay rollback, keep this state on the display timeline and use
/// [`Self::compensate_rollback_shift`] once the corrected pose is available.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "StateData"))]
pub struct SpringRigState {
    /// Completed fixed steps since reset, excluding dropped catch-up steps.
    pub sim_ticks: u64,
    /// Simulation time in seconds derived from `sim_ticks`, used to sample wind.
    pub sim_time: f32,
    /// Unconsumed display time in seconds, less than one fixed step.
    pub accumulator: f32,
    /// Most recent explicit display ID for suppressing duplicate advances, or `None`.
    pub last_display_frame_id: Option<u64>,
    /// Character root at the last fixed sample.
    pub prev_root: Affine3A,
    /// Character root at the last display frame, used for teleport detection.
    pub prev_frame_root: Affine3A,
    /// Previous simulation-to-world frame for each chain in build order.
    pub prev_center_models: Box<[Affine3A]>,
    /// Particle history concatenated in chain order, including virtual slots.
    pub nodes: Box<[SpringNodeState]>,
    /// Whether the rig has a previous animation sample and seeded Verlet history.
    pub initialized: bool,
    prev_locals: Box<[Transform]>,
    layout: StateLayout,
    #[cfg_attr(feature = "serde", serde(skip))]
    scratch: Scratch,
}

// The serialized layout makes buffer lengths checkable before attaching a rig.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
struct StateLayout {
    frame_count: usize,
    bones: usize,
    nodes: usize,
    chains: usize,
    longest: usize,
    colliders: usize,
    fixed_dt: f32,
}

impl StateLayout {
    fn new(config: &SpringRigConfig) -> Self {
        Self {
            frame_count: config.frame_count,
            bones: config.bone_count,
            nodes: config.node_count(),
            chains: config.chains().len(),
            longest: config
                .chains()
                .iter()
                .map(|c| c.nodes.len())
                .max()
                .unwrap_or(0),
            colliders: config.colliders().len(),
            fixed_dt: config.substep().fixed_dt,
        }
    }
}

// Not part of a snapshot. All buffers have their full capacity before stepping.
#[derive(Debug, Default)]
struct Scratch {
    models: Vec<Affine3A>,
    colliders: Vec<CachedCollider>,
    segments: Vec<Segment>,
    ancestors: Vec<BoneId>,
    wind: Vec<Vec3>,
    frames: FrameCache,
    restored_fk: Vec<BoneId>,
    restored_refresh: Vec<bool>,
}

impl PartialEq for Scratch {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Clone for Scratch {
    fn clone(&self) -> Self {
        Self {
            models: vec![Affine3A::IDENTITY; self.models.len()],
            colliders: Vec::with_capacity(self.colliders.capacity()),
            segments: Vec::with_capacity(self.segments.capacity()),
            ancestors: Vec::with_capacity(self.ancestors.capacity()),
            wind: Vec::with_capacity(self.wind.capacity()),
            frames: FrameCache {
                entries: Vec::with_capacity(self.frames.entries.capacity()),
                resolved: Vec::with_capacity(self.frames.resolved.capacity()),
            },
            restored_fk: Vec::with_capacity(self.restored_fk.capacity()),
            restored_refresh: Vec::with_capacity(self.restored_refresh.capacity()),
        }
    }
}

impl Scratch {
    fn for_layout(layout: StateLayout) -> Result<Self, alloc::collections::TryReserveError> {
        let frames = layout.frame_count;
        let mut scratch = Self::default();
        scratch.models.try_reserve_exact(layout.bones)?;
        scratch.models.resize(layout.bones, Affine3A::IDENTITY);
        scratch.ancestors.try_reserve_exact(layout.bones)?;
        scratch.segments.try_reserve_exact(layout.longest)?;
        scratch.colliders.try_reserve_exact(layout.colliders)?;
        scratch.wind.try_reserve_exact(layout.nodes)?;
        scratch.frames.entries.try_reserve_exact(frames)?;
        scratch
            .frames
            .resolved
            .try_reserve_exact(frames.saturating_mul(layout.colliders))?;
        scratch.restored_fk.try_reserve_exact(layout.bones)?;
        scratch.restored_refresh.try_reserve_exact(layout.chains)?;
        Ok(scratch)
    }

    fn attach(&mut self, skeleton: &Skeleton, config: &SpringRigConfig) -> bool {
        if config.needs_skeleton && self.restored_fk.is_empty() {
            for chain in config.chains() {
                for node in &chain.nodes {
                    if let (Some(bone), Some(p)) = (node.bone, node.parent_node) {
                        if skeleton.parent(bone) != chain.nodes[p].bone {
                            return false;
                        }
                    }
                }
            }
            expand_ancestors(skeleton, &config.fk_bones, &mut self.restored_fk);
            self.restored_refresh.extend(
                config
                    .chains()
                    .iter()
                    .map(|c| c.needs_post_subtree_refresh(skeleton)),
            );
        }
        true
    }
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct StateData {
    sim_ticks: u64,
    sim_time: f32,
    accumulator: f32,
    last_display_frame_id: Option<u64>,
    prev_root: Affine3A,
    prev_frame_root: Affine3A,
    prev_center_models: Box<[Affine3A]>,
    nodes: Box<[SpringNodeState]>,
    initialized: bool,
    prev_locals: Box<[Transform]>,
    layout: StateLayout,
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
impl TryFrom<StateData> for SpringRigState {
    type Error = &'static str;
    fn try_from(data: StateData) -> Result<Self, Self::Error> {
        let l = data.layout;
        if l.bones >= u16::MAX as usize
            || l.bones != data.prev_locals.len()
            || l.chains != data.prev_center_models.len()
            || l.frame_count > l.chains
            || (l.frame_count == 0) != (l.chains == 0)
            || l.chains > l.bones
            || l.nodes != data.nodes.len()
            || l.nodes > 2 * l.bones
            || l.longest > l.nodes
            || l.longest.saturating_add(l.chains.saturating_sub(1)) > l.nodes
            || (l.chains == 0) != (l.nodes == 0)
            || l.chains > l.nodes
            || l.longest.saturating_mul(l.chains) < l.nodes
        {
            return Err("inconsistent spring snapshot layout");
        }
        if !valid_fixed_dt(l.fixed_dt)
            || !(0.0..l.fixed_dt).contains(&data.accumulator)
            || !data.sim_time.is_finite()
            || data.sim_time != tick_time(data.sim_ticks, l.fixed_dt)
            || !data.prev_root.is_finite()
            || !data.prev_frame_root.is_finite()
            || data.prev_center_models.iter().any(|m| !m.is_finite())
            || data
                .prev_locals
                .iter()
                .any(|t| !valid_local(*t) || t._pad0 != 0.0 || t._pad1 != 0.0)
            || data.nodes.iter().any(|n| {
                !n.finite()
                    || (n.solved_direction != Vec3::ZERO
                        && abs(vec3_length_sq(n.solved_direction) - 1.0) > 1e-4)
            })
        {
            return Err("invalid spring snapshot samples or clock");
        }
        let scratch = Scratch::for_layout(l).map_err(|_| "invalid spring scratch capacity")?;
        Ok(Self {
            sim_ticks: data.sim_ticks,
            sim_time: data.sim_time,
            accumulator: data.accumulator,
            last_display_frame_id: data.last_display_frame_id,
            prev_root: data.prev_root,
            prev_frame_root: data.prev_frame_root,
            prev_center_models: data.prev_center_models,
            nodes: data.nodes,
            initialized: data.initialized,
            prev_locals: data.prev_locals,
            layout: l,
            scratch,
        })
    }
}

fn valid_local(t: Transform) -> bool {
    t.is_finite() && abs(quat_length_sq(t.rotation) - 1.0) <= 1e-4
}

fn tick_time(ticks: u64, dt: f32) -> f32 {
    (ticks as f64 * dt as f64) as f32
}

impl SpringRigState {
    /// Allocate particle history and reusable scratch for one prepared rig. The first step seeds the
    /// particles from the incoming animation.
    pub fn new(config: &SpringRigConfig) -> Self {
        let layout = StateLayout::new(config);
        Self {
            sim_ticks: 0,
            sim_time: 0.0,
            accumulator: 0.0,
            last_display_frame_id: None,
            prev_root: Affine3A::IDENTITY,
            prev_frame_root: Affine3A::IDENTITY,
            prev_center_models: vec![Affine3A::IDENTITY; layout.chains].into_boxed_slice(),
            nodes: vec![SpringNodeState::default(); layout.nodes].into_boxed_slice(),
            initialized: false,
            prev_locals: vec![Transform::IDENTITY; layout.bones].into_boxed_slice(),
            scratch: Scratch::for_layout(layout).expect("spring scratch capacity"),
            layout,
        }
    }

    fn matches(&self, skeleton: &Skeleton, config: &SpringRigConfig) -> bool {
        skeleton.len() == self.layout.bones && self.matches_layout(config)
    }

    fn matches_layout(&self, config: &SpringRigConfig) -> bool {
        self.layout == StateLayout::new(config)
            && config.frame_count <= self.scratch.frames.entries.capacity()
            && self.nodes.len() == self.layout.nodes
            && self.prev_center_models.len() == self.layout.chains
    }

    /// Add the same world displacement as [`Pose::shift_origin`] to stored positions.
    /// Local particles move with their frame. Time, directions and offsets are preserved.
    /// Ignores incompatible layouts and non-finite deltas. Overflow resets the rig.
    pub fn shift_origin(&mut self, config: &SpringRigConfig, delta: Vec3) {
        if !self.initialized
            || !delta.is_finite()
            || delta == Vec3::ZERO
            || !self.matches_layout(config)
        {
            return;
        }
        let shift = Vec3A::from(delta);
        self.prev_root.translation += shift;
        self.prev_frame_root.translation += shift;
        if !self.prev_root.translation.is_finite() || !self.prev_frame_root.translation.is_finite()
        {
            self.reset();
            return;
        }
        let mut nodes = &mut self.nodes[..];
        for (chain, frame) in config.chains().iter().zip(&mut self.prev_center_models) {
            let (states, rest) = nodes.split_at_mut(chain.nodes.len());
            nodes = rest;
            if chain.sim_space == SimSpace::World {
                for node in states {
                    node.prev_pos += delta;
                    node.curr_pos += delta;
                    node.prev_anchor += delta;
                    node.last_anchor += delta;
                    if !node.finite() {
                        self.reset();
                        return;
                    }
                }
            } else {
                frame.translation += shift;
                if !frame.translation.is_finite() {
                    self.reset();
                    return;
                }
            }
        }
    }

    /// Restore a snapshot of the same rig without allocating or replacing buffers.
    ///
    /// # Panics
    /// Panics if the snapshot layout differs. Use [`Self::try_copy_from`] for fallible restores.
    pub fn copy_from(&mut self, snapshot: &Self) {
        assert!(self.try_copy_from(snapshot), "mismatched spring rig layout");
    }

    /// Restore without allocating. A layout mismatch returns `false` and leaves the
    /// current state unchanged.
    pub fn try_copy_from(&mut self, snapshot: &Self) -> bool {
        if self.layout != snapshot.layout
            || self.nodes.len() != self.layout.nodes
            || self.prev_center_models.len() != self.layout.chains
            || self.nodes.len() != snapshot.nodes.len()
            || self.prev_center_models.len() != snapshot.prev_center_models.len()
        {
            return false;
        }
        self.sim_ticks = snapshot.sim_ticks;
        self.nodes.copy_from_slice(&snapshot.nodes);
        self.prev_center_models
            .copy_from_slice(&snapshot.prev_center_models);
        self.prev_locals.copy_from_slice(&snapshot.prev_locals);
        self.sim_time = snapshot.sim_time;
        self.accumulator = snapshot.accumulator;
        self.last_display_frame_id = snapshot.last_display_frame_id;
        self.prev_root = snapshot.prev_root;
        self.prev_frame_root = snapshot.prev_frame_root;
        self.initialized = snapshot.initialized;
        true
    }

    /// Clear particle history, display ID and simulation clock while retaining allocated buffers.
    pub fn reset(&mut self) {
        self.scratch.restored_fk.clear();
        self.scratch.restored_refresh.clear();
        self.accumulator = 0.0;
        self.sim_ticks = 0;
        self.sim_time = 0.0;
        self.last_display_frame_id = None;
        self.discard_samples();
    }

    // Keep wind time and the outstanding fraction when a sample cannot be represented.
    fn discard_samples(&mut self) {
        self.initialized = false;
        self.prev_root = Affine3A::IDENTITY;
        self.prev_frame_root = Affine3A::IDENTITY;
        self.prev_locals.fill(Transform::IDENTITY);
        self.prev_center_models.fill(Affine3A::IDENTITY);
        self.nodes.fill(SpringNodeState::default());
    }

    /// Discard residual motion and reseed from the next pose, preserving wind time.
    pub fn notify_teleport(&mut self, new_root: Affine3A) {
        self.initialized = false;
        self.accumulator = 0.0;
        self.prev_root = new_root;
        self.prev_frame_root = new_root;
    }

    /// Transfer both Verlet samples through the same blended world correction.
    /// The storage frame always changes fully, even when only part of the shift is applied.
    /// `blend` is clamped to `[0, 1]` with non-finite values treated as zero. This does
    /// not advance the simulation clock. Uninitialized or incompatible state is ignored.
    pub fn compensate_rollback_shift(
        &mut self,
        skeleton: &Skeleton,
        config: &SpringRigConfig,
        pred_pose: &Pose,
        corrected_pose: &Pose,
        blend: f32,
    ) {
        if !self.initialized
            || !self.matches(skeleton, config)
            || pred_pose.len() != skeleton.len()
            || corrected_pose.len() != skeleton.len()
        {
            return;
        }
        if !self.scratch.attach(skeleton, config) {
            return;
        }
        let bones = config.active_bones(&self.scratch.restored_fk);
        if pred_pose.root() == corrected_pose.root()
            && bones
                .iter()
                .all(|&b| pred_pose.local(b) == corrected_pose.local(b))
        {
            return;
        }
        let blend = clamp(blend, 0.0, 1.0);
        let Some(root_shift) = frame_shift(pred_pose.root(), corrected_pose.root()) else {
            // The displacement is unrepresentable. Reseed on the next display
            // visit without consuming the outstanding fraction or advancing time.
            self.discard_samples();
            return;
        };
        let mut nodes = &mut self.nodes[..];
        for (chain, fixed_frame) in config.chains().iter().zip(&mut self.prev_center_models) {
            let (states, rest) = nodes.split_at_mut(chain.nodes.len());
            nodes = rest;
            // Measure the correction on display frames, then transport the last
            // consumed tick by that delta. The remaining motion is still pending.
            let shift = match chain.sim_space {
                SimSpace::CenterBone { bone, .. } => frame_shift(
                    read_model(skeleton, pred_pose, bone, &mut self.scratch.ancestors),
                    read_model(skeleton, corrected_pose, bone, &mut self.scratch.ancestors),
                ),
                _ => Some(root_shift),
            };
            for node in &mut *states {
                node.solved_direction = Vec3::ZERO;
            }
            let Some(shift) = shift else {
                self.discard_samples();
                return;
            };
            if shift == Affine3A::IDENTITY {
                continue;
            }
            let world = chain.sim_space == SimSpace::World;
            let old = *fixed_frame;
            let new = if world {
                Affine3A::IDENTITY
            } else {
                shift * old
            };
            let delta = interpolate_root(Affine3A::IDENTITY, shift, blend);
            let rebase = if world {
                delta
            } else if blend == 1.0 {
                Affine3A::IDENTITY
            } else {
                let Some(inv) = try_invert_affine(new) else {
                    self.discard_samples();
                    return;
                };
                inv * delta * old
            };
            if !new.is_finite() || !rebase.is_finite() {
                self.discard_samples();
                return;
            }
            for state in states {
                let mut node = *state;
                let rebase_offset = |anchor: &mut Vec3, offset: &mut Vec3| {
                    let original = *anchor;
                    if world {
                        *anchor = shift.transform_point3(original);
                    }
                    let residual = if blend == 1.0 {
                        Vec3::ZERO
                    } else {
                        rebase.transform_point3(original) - *anchor
                    };
                    *offset = mat3a_mul_vec3(rebase.matrix3, *offset) + residual;
                };
                rebase_offset(&mut node.prev_anchor, &mut node.prev_pose_offset);
                rebase_offset(&mut node.last_anchor, &mut node.last_pose_offset);
                node.curr_pos = rebase.transform_point3(node.curr_pos);
                node.prev_pos = rebase.transform_point3(node.prev_pos);
                if !node.finite() {
                    self.discard_samples();
                    return;
                }
                *state = node;
            }
            *fixed_frame = new;
        }
        for &b in bones {
            let mut tick = self.prev_locals[b.index()];
            let pred = pred_pose.local(b);
            let corrected = corrected_pose.local(b);
            if pred == corrected {
                continue;
            }
            if !valid_local(pred) || !valid_local(corrected) {
                self.discard_samples();
                return;
            }
            if tick == pred {
                self.prev_locals[b.index()] =
                    Transform::new(corrected.translation, corrected.rotation, corrected.scale);
                continue;
            }
            let next = tick.translation + (corrected.translation - pred.translation);
            tick.translation = if next.is_finite() {
                next
            } else {
                Vec3::from_array(core::array::from_fn(|i| {
                    (f64::from(tick.translation[i])
                        + (f64::from(corrected.translation[i]) - f64::from(pred.translation[i])))
                        as f32
                }))
            };
            tick.rotation = quat_normalize(quat_mul(
                quat_mul(corrected.rotation, pred.rotation.conjugate()),
                tick.rotation,
            ));
            for i in 0..3 {
                // A degenerate prediction supplies no relative scale correction.
                // Widen before forming a ratio that may overflow on its own.
                if abs(pred.scale[i]) > EPS_SQ {
                    tick.scale[i] = (f64::from(tick.scale[i]) * f64::from(corrected.scale[i])
                        / f64::from(pred.scale[i])) as f32;
                }
            }
            if !tick.is_finite() {
                self.discard_samples();
                return;
            }
            self.prev_locals[b.index()] = tick;
        }
        self.prev_frame_root = corrected_pose.root();
        self.prev_root = if self.prev_root == pred_pose.root() {
            corrected_pose.root()
        } else {
            root_shift * self.prev_root
        };
        if !self.prev_root.is_finite() || !self.prev_frame_root.is_finite() {
            self.discard_samples();
        }
    }
}

fn frame_shift(old: Affine3A, new: Affine3A) -> Option<Affine3A> {
    let inv = try_invert_affine(old)?;
    if old == new {
        return Some(Affine3A::IDENTITY);
    }
    try_invert_affine(new)?;
    let shift = new * inv;
    shift.is_finite().then_some(shift)
}

// Match Pose::refresh_all's multiplication order, even when only a suffix is dirty.
fn read_model(skeleton: &Skeleton, pose: &Pose, bone: BoneId, path: &mut Vec<BoneId>) -> Affine3A {
    let mut current = Some(bone);
    let mut model = pose.root();
    while let Some(b) = current {
        if let Some(clean) = pose.model_if_synced(b) {
            model = clean;
            break;
        }
        path.push(b);
        current = skeleton.parent(b);
    }
    while let Some(b) = path.pop() {
        model *= pose.local(b).to_affine3a();
    }
    model
}

// Preserve the root's residual stretch/shear while interpolating its proper rotation.
// All skeletal transforms below the root are interpolated directly as local TRS.
fn interpolate_root(a: Affine3A, b: Affine3A, t: f32) -> Affine3A {
    if t <= 0.0 || a == b {
        return a;
    }
    if t >= 1.0 {
        return b;
    }
    let qa = extract_rotation_or_identity(a.matrix3);
    let qb = extract_rotation_or_identity(b.matrix3);
    let rot = quat_slerp(qa, qb, t);
    let axis = |x, y| {
        quat_mul_vec3(
            rot,
            vec3_lerp(
                quat_mul_vec3(qa.conjugate(), Vec3::from(x)),
                quat_mul_vec3(qb.conjugate(), Vec3::from(y)),
                t,
            ),
        )
        .into()
    };
    Affine3A {
        matrix3: Mat3A::from_cols(
            axis(a.matrix3.x_axis, b.matrix3.x_axis),
            axis(a.matrix3.y_axis, b.matrix3.y_axis),
            axis(a.matrix3.z_axis, b.matrix3.z_axis),
        ),
        translation: vec3_lerp(a.translation.into(), b.translation.into(), t).into(),
    }
}

fn turn(a: Affine3A, b: Affine3A) -> Quat {
    quat_normalize(quat_mul(
        extract_rotation_or_identity(b.matrix3),
        extract_rotation_or_identity(a.matrix3).conjugate(),
    ))
}

fn angle(q: Quat) -> f32 {
    quat_angle_between(Quat::IDENTITY, q)
}

fn limited(q: Quat, max_angle: Option<f32>) -> Quat {
    if let Some(max) = max_angle {
        let radians = angle(q);
        if radians > max {
            return quat_slerp(Quat::IDENTITY, q, max / radians);
        }
    }
    q
}

fn teleport(chains: &[SpringChainConfig], old: Affine3A, new: Affine3A) -> bool {
    let displacement = Vec3::from(new.translation - old.translation);
    if !vec3_length_sq(displacement).is_finite() {
        return true;
    }
    chains.iter().any(|chain| match chain.sim_space {
        SimSpace::CharacterRoot {
            teleport_distance,
            teleport_angle,
            ..
        } => {
            vec3_length(displacement) > teleport_distance
                || angle(turn(old, new)) > teleport_angle.get()
        }
        _ => false,
    })
}

/// Animation sampled at a fixed tick, before any spring writeback.
struct Sample<'a> {
    skeleton: &'a Skeleton,
    root: Affine3A,
    locals: &'a [Transform],
    models: &'a [Affine3A],
}

impl Sample<'_> {
    fn frame(&self, space: SimSpace) -> Affine3A {
        match space {
            SimSpace::World => Affine3A::IDENTITY,
            SimSpace::CharacterRoot { .. } => self.root,
            SimSpace::CenterBone { bone, .. } => self.models[bone.index()],
        }
    }

    fn target(&self, chain: &SpringChainConfig, bone: BoneId) -> Transform {
        let mut local = self.locals[bone.index()];
        if chain.target_pose == TargetPoseSource::InitialRestPose {
            local.rotation = self.skeleton.rest_local(bone).rotation;
        }
        local
    }
}

/// One outgoing segment. All matrices here map to simulation space, except `inverse_parent`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Segment {
    parent: Affine3A,
    inverse_parent: Option<Mat3A>,
    local: Transform,
    animated_local: Transform,
    joint: Vec3,
    scaled: Vec3,
    length: f32,
    animated_tip: Vec3,
    solved: Affine3A,
    solved_rotation: Quat,
    solved_direction: Vec3,
    prev_direction: Vec3,
    prev_solved: Affine3A,
    solved_valid: bool,
    has_real_child: bool,
}

impl Segment {
    fn new(parent: Affine3A, local: Transform, animated_local: Transform, offset: Vec3) -> Self {
        let model = parent * local.to_affine3a();
        let scaled = local.scale * offset;
        let solved = parent * animated_local.to_affine3a();
        Self {
            parent,
            inverse_parent: try_invert_mat3a(parent.matrix3),
            local,
            animated_local,
            joint: model.translation.into(),
            scaled,
            length: vec3_length(scaled),
            animated_tip: model.transform_point3(offset),
            solved,
            solved_rotation: local.rotation,
            solved_direction: Vec3::ZERO,
            prev_direction: Vec3::ZERO,
            prev_solved: solved,
            solved_valid: false,
            has_real_child: false,
        }
    }

    fn set_parent(&mut self, parent: Affine3A) {
        if self.parent == parent {
            return;
        }
        self.parent = parent;
        self.inverse_parent = try_invert_mat3a(parent.matrix3);
        self.joint = parent.transform_point3(self.local.translation);
        self.solved_valid = false;
    }

    fn initial(&self) -> Vec3 {
        quat_mul_vec3(self.local.rotation, self.scaled)
    }

    fn direction(&self, p: Vec3) -> Vec3 {
        self.inverse_parent
            .and_then(|inv| vec3_normalize_checked(mat3a_mul_vec3(inv, p - self.joint)))
            .unwrap_or_else(|| vec3_normalize(self.initial()))
    }

    fn endpoint(&self, dir: Vec3) -> Vec3 {
        self.joint + mat3a_mul_vec3(self.parent.matrix3, dir * self.length)
    }

    fn rotation(&self, dir: Vec3) -> Quat {
        let Some(u) = vec3_normalize_checked(self.initial()) else {
            return self.local.rotation;
        };
        let fallback = quat_mul_vec3(self.local.rotation, Vec3::X);
        let arc = quat_from_rotation_arc_with_fallback(u, dir, Some(fallback));
        // The shared arc helper snaps near parallel/antiparallel inputs. Recover the
        // residual small angle to keep FK coincident with very small particle motions.
        let mapped = quat_mul_vec3(arc, u);
        let cross = vec3_cross(mapped, dir);
        let residual = quat_normalize(Quat::from_xyzw(
            cross.x,
            cross.y,
            cross.z,
            1.0 + vec3_dot(mapped, dir),
        ));
        quat_normalize(quat_mul(quat_mul(residual, arc), self.local.rotation))
    }

    fn clamp_limit_dir(&self, dir: Vec3, cfg: &SpringNodeConfig, skeleton: &Skeleton) -> Vec3 {
        if cfg.limit.is_none() {
            return dir;
        }
        let rest_dir = quat_mul_vec3(self.local.rotation.conjugate(), dir);
        let clamped =
            cfg.limit
                .clamp_direction(rest_dir, self.scaled, skeleton.coord_system().handedness);
        vec3_normalize_or(quat_mul_vec3(self.local.rotation, clamped), dir)
    }

    fn clamp_limit(&self, p: Vec3, cfg: &SpringNodeConfig, skeleton: &Skeleton) -> Vec3 {
        if cfg.limit.is_none() {
            return p;
        }
        self.endpoint(self.clamp_limit_dir(self.direction(p), cfg, skeleton))
    }

    fn preview_solved(&mut self, p: Vec3, cfg: &SpringNodeConfig) {
        if !self.has_real_child {
            return;
        }
        if cfg.child_count > 1 || self.inverse_parent.is_none() || self.length <= EPS {
            self.solved = self.parent * self.animated_local.to_affine3a();
            self.solved_valid = false;
            return;
        }
        let dir = self.direction(p);
        let mut local = self.local;
        local.rotation = self.rotation(dir);
        self.solved = self.parent * local.to_affine3a();
        self.solved_valid = false;
    }

    #[inline]
    fn single_collider_residual_at(
        &self,
        p: Vec3,
        fallback: Vec3,
        hit: f32,
        parent_hit: f32,
        collide_rods: bool,
        collider: &CachedCollider,
    ) -> Option<(Vec3, f64)> {
        let tip_push = collider.resolve_point(p, hit, fallback) - p;
        if !tip_push.is_finite() {
            return None;
        }
        let tip_sq = vec3_length_sq_f64(tip_push);
        if !collide_rods || !collider.supports_rod_contact() {
            return Some((tip_push, tip_sq));
        }
        let rod_push = resolve_rod_vs_collider_avoidable(
            self.joint,
            p,
            parent_hit,
            hit,
            &collider.collider,
            fallback,
        ) - p;
        if !rod_push.is_finite() {
            return None;
        }
        let rod_sq = vec3_length_sq_f64(rod_push);
        if rod_sq > tip_sq {
            Some((rod_push, rod_sq))
        } else {
            Some((tip_push, tip_sq))
        }
    }

    fn single_collider_residual(
        &self,
        dir: Vec3,
        hit: f32,
        parent_hit: f32,
        collide_rods: bool,
        collider: &CachedCollider,
    ) -> Option<(Vec3, f64)> {
        let p = self.endpoint(dir);
        if !p.is_finite() {
            return None;
        }
        self.single_collider_residual_at(p, p - self.joint, hit, parent_hit, collide_rods, collider)
    }

    fn contact_residual_at(
        &self,
        p: Vec3,
        hit: f32,
        parent_hit: f32,
        collide_rods: bool,
        colliders: &Colliders<'_>,
    ) -> (Vec3, f64, usize) {
        if !p.is_finite() {
            return (Vec3::ZERO, f64::INFINITY, 0);
        }
        let fallback = p - self.joint;
        let mut total_push = Vec3::ZERO;
        let mut err_sq = 0.0_f64;
        let mut valid_count = 0usize;
        let mut invalid = false;
        colliders.for_each(|collider| {
            valid_count += 1;
            if invalid {
                return;
            }
            let Some((push, sq)) = self.single_collider_residual_at(
                p,
                fallback,
                hit,
                parent_hit,
                collide_rods,
                collider,
            ) else {
                invalid = true;
                return;
            };
            if sq > 0.0 {
                total_push += push;
                err_sq += sq;
            }
        });
        if invalid || !total_push.is_finite() || !err_sq.is_finite() {
            return (Vec3::ZERO, f64::INFINITY, valid_count);
        }
        (total_push, err_sq, valid_count)
    }

    #[inline]
    fn contact_residual(
        &self,
        dir: Vec3,
        hit: f32,
        parent_hit: f32,
        collide_rods: bool,
        colliders: &Colliders<'_>,
    ) -> (Vec3, f64, usize) {
        let p = self.endpoint(dir);
        self.contact_residual_at(p, hit, parent_hit, collide_rods, colliders)
    }

    fn tangent_principal_axes(&self, start: Vec3) -> (Vec3, Vec3) {
        let u = orthogonal(start);
        let v = vec3_cross(start, u);
        let au = mat3a_mul_vec3(self.parent.matrix3, u);
        let av = mat3a_mul_vec3(self.parent.matrix3, v);
        let m00 = vec3_length_sq_f64(au);
        let m11 = vec3_length_sq_f64(av);
        let m01 = f64::from(au.x) * f64::from(av.x)
            + f64::from(au.y) * f64::from(av.y)
            + f64::from(au.z) * f64::from(av.z);
        let scale = m00.max(m11);
        if scale <= 0.0 || !scale.is_finite() || !m01.is_finite() {
            return (u, v);
        }
        let phi = 0.5 * atan2(((2.0 * m01) / scale) as f32, ((m00 - m11) / scale) as f32);
        let (s, c) = sin_cos(phi);
        let e1 = vec3_normalize(u * c + v * s);
        let e2 = vec3_normalize(-u * s + v * c);
        (e1, e2)
    }

    // A radial lock may undo a contact. Pull the normal back by Aᵀ, then
    // move on the parent-space length sphere while staying inside the joint limit.
    // Every trial evaluates the actual transformed endpoint, including direction-dependent
    // stretch and shear.
    #[allow(clippy::too_many_arguments)]
    fn march_great_circles(
        &self,
        start: Vec3,
        push: Vec3,
        cfg: &SpringNodeConfig,
        skeleton: &Skeleton,
        residual: &impl Fn(Vec3) -> (Vec3, f64),
        best: &mut BestDir,
    ) {
        let Some(normal) = vec3_normalize_checked(push) else {
            return;
        };
        let gradient = mat3a_mul_vec3(self.parent.matrix3.transpose(), normal);
        let tangent = gradient - start * vec3_dot(start, gradient);
        let (p0, p1) = self.tangent_principal_axes(start);
        let (basis, cross, had_tangent) = match vec3_normalize_checked(tangent) {
            Some(b) => (b, vec3_cross(start, b), true),
            // Under a collinear normal, align the primary rays directly with the exact
            // principal axes of AᵀA on the tangent plane so rotated anisotropic scales
            // always probe their true minor and major axes.
            None => (p0, p1, false),
        };
        let init_step = clamp(
            safe_div(vec3_length(push), self.length * vec3_length(tangent), 0.125),
            0.001,
            0.25,
        );
        let march_axis = |axis: Vec3, best: &mut BestDir| {
            let at = |theta| {
                let (s, c) = sin_cos(theta);
                self.clamp_limit_dir(vec3_normalize(start * c + axis * s), cfg, skeleton)
            };
            let max_theta = if best.clear && start == best.target {
                acos(clamp(best.align, -1.0, 1.0))
            } else {
                PI
            };
            if max_theta <= 0.0 {
                return;
            }
            let mut lo = 0.0;
            let mut hi = init_step.min(max_theta);
            loop {
                let trial = at(hi);
                let (_, gap) = residual(trial);
                if gap <= EPS_SQ_F64 {
                    // Refine the first clear point to avoid adding a large impulse.
                    let mut clear_dir = trial;
                    let mut clear_gap = gap;
                    for _ in 0..17 {
                        let mid = 0.5 * (lo + hi);
                        let cand = at(mid);
                        let (_, mid_gap) = residual(cand);
                        if mid_gap <= EPS_SQ_F64 {
                            hi = mid;
                            clear_dir = cand;
                            clear_gap = mid_gap;
                        } else {
                            lo = mid;
                        }
                    }
                    best.consider(clear_dir, clear_gap);
                    break;
                }
                best.consider(trial, gap);
                if hi >= max_theta {
                    break;
                }
                lo = hi;
                hi = (hi + hi.min(0.25)).min(max_theta);
            }
        };
        for axis in [basis, cross, -basis, -cross] {
            march_axis(axis, best);
        }
        if !best.clear {
            let extra = if had_tangent {
                [p0, p1, -p0, -p1]
            } else {
                let d0 = vec3_normalize(p0 + p1);
                let d1 = vec3_normalize(p0 - p1);
                [d0, d1, -d0, -d1]
            };
            for axis in extra {
                march_axis(axis, best);
            }
        }
    }

    fn bisect_geodesic_toward(
        &self,
        target: Vec3,
        feasible: Vec3,
        cfg: &SpringNodeConfig,
        skeleton: &Skeleton,
        residual: &impl Fn(Vec3) -> (Vec3, f64),
        best: &mut BestDir,
    ) {
        let mut lo = 0.0_f32;
        let mut hi = 1.0_f32;
        let mut clear_dir = feasible;
        let mut clear_gap = residual(feasible).1;
        if clear_gap > EPS_SQ_F64 {
            return;
        }
        best.consider(clear_dir, clear_gap);
        for _ in 0..17 {
            let mid = 0.5 * (lo + hi);
            let cand = self.clamp_limit_dir(slerp_unit(target, feasible, mid), cfg, skeleton);
            let (_, gap) = residual(cand);
            if gap <= EPS_SQ_F64 {
                hi = mid;
                clear_dir = cand;
                clear_gap = gap;
            } else {
                lo = mid;
            }
        }
        best.consider(clear_dir, clear_gap);
    }

    fn pattern_search_interior(
        &self,
        cfg: &SpringNodeConfig,
        skeleton: &Skeleton,
        residual: &impl Fn(Vec3) -> (Vec3, f64),
        best: &mut BestDir,
    ) {
        let mut cur = best.dir;
        let mut cur_err = best.err_sq;
        let mut step = 0.5_f32;
        for _ in 0..16 {
            if best.clear || step <= 1e-5 {
                break;
            }
            let u = orthogonal(cur);
            let v = vec3_cross(cur, u);
            let d0 = vec3_normalize(u + v);
            let d1 = vec3_normalize(u - v);
            let (s, c) = sin_cos(step);
            let mut improved = false;
            for axis in [u, -u, v, -v, d0, -d0, d1, -d1] {
                let cand = self.clamp_limit_dir(vec3_normalize(cur * c + axis * s), cfg, skeleton);
                let (_, err) = residual(cand);
                best.consider(cand, err);
                if err < cur_err {
                    cur = cand;
                    cur_err = err;
                    improved = true;
                }
                if best.clear {
                    break;
                }
            }
            if !improved {
                step *= 0.5;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_limit_boundary(
        &self,
        lo: f32,
        hi: f32,
        periodic: bool,
        samples: usize,
        cfg: &SpringNodeConfig,
        skeleton: &Skeleton,
        limit_to_parent: Quat,
        sample_local: impl Fn(f32) -> Vec3,
        residual: &impl Fn(Vec3) -> (Vec3, f64),
        best: &mut BestDir,
    ) {
        const MAX_SAMPLES: usize = 64;
        const MAX_LOCAL_REFINEMENTS: usize = 8;
        let n = samples.clamp(8, MAX_SAMPLES);
        let count = if periodic { n } else { n + 1 };
        let step = (hi - lo) / (n as f32);
        let target = best.target;
        let eval = |t: f32| -> (Vec3, f64) {
            let local = sample_local(t);
            let raw = vec3_normalize_or(quat_mul_vec3(limit_to_parent, local), target);
            let dir = self.clamp_limit_dir(raw, cfg, skeleton);
            let (_, err) = residual(dir);
            (dir, err)
        };

        let mut errs = [f64::INFINITY; MAX_SAMPLES + 1];
        for (k, slot) in errs.iter_mut().enumerate().take(count) {
            let t = if !periodic && k == n {
                hi
            } else {
                lo + step * (k as f32)
            };
            let (dir, err) = eval(t);
            *slot = err;
            best.consider(dir, err);
        }

        let bisect_edge = |mut t_infeas: f32,
                           mut t_feas: f32,
                           mut feas_dir: Vec3,
                           mut feas_err: f64,
                           best: &mut BestDir| {
            for _ in 0..18 {
                let mid = 0.5 * (t_infeas + t_feas);
                let (dir, err) = eval(mid);
                if err <= EPS_SQ_F64 {
                    t_feas = mid;
                    feas_dir = dir;
                    feas_err = err;
                } else {
                    t_infeas = mid;
                }
            }
            best.consider(feas_dir, feas_err);
        };

        // Pass 2: bisect every feasibility crossing to pinpoint exact limit ∩ collider corners.
        for k in 0..n {
            let next_idx = if periodic && k + 1 == n { 0 } else { k + 1 };
            let c0 = errs[k] <= EPS_SQ_F64;
            let c1 = errs[next_idx] <= EPS_SQ_F64;
            if c0 == c1 {
                continue;
            }
            let t0 = lo + step * (k as f32);
            let t1 = if !periodic && k + 1 == n {
                hi
            } else {
                lo + step * ((k + 1) as f32)
            };
            if c1 {
                let (d1, e1) = eval(t1);
                bisect_edge(t0, t1, d1, e1, best);
            } else {
                let (d0, e0) = eval(t0);
                bisect_edge(t1, t0, d0, e0, best);
            }
        }

        // Pass 3: refine at most MAX_LOCAL_REFINEMENTS strict local minima to uncover narrow
        // feasible slits (< step) or locate the minimum-penetration direction without wasting
        // golden-section budgets across flat infeasible plateaus.
        let mut minima = [(usize::MAX, f64::INFINITY); MAX_LOCAL_REFINEMENTS];
        let mut minima_len = 0usize;
        for k in 0..count {
            if errs[k] <= EPS_SQ_F64 || !errs[k].is_finite() {
                continue;
            }
            let prev_idx = if k == 0 {
                if periodic { n - 1 } else { 0 }
            } else {
                k - 1
            };
            let next_idx = if k + 1 == count {
                if periodic { 0 } else { count - 1 }
            } else {
                k + 1
            };
            let has_prev = periodic || k > 0;
            let has_next = periodic || k + 1 < count;
            if (has_prev && errs[prev_idx] <= EPS_SQ_F64)
                || (has_next && errs[next_idx] <= EPS_SQ_F64)
            {
                continue;
            }
            if (has_prev && errs[k] > errs[prev_idx]) || (has_next && errs[k] > errs[next_idx]) {
                continue;
            }
            let strictly_lower =
                (has_prev && errs[k] < errs[prev_idx]) || (has_next && errs[k] < errs[next_idx]);
            if !strictly_lower {
                continue;
            }
            if minima_len < MAX_LOCAL_REFINEMENTS {
                minima[minima_len] = (k, errs[k]);
                minima_len += 1;
            } else {
                let mut worst = 0;
                for j in 1..MAX_LOCAL_REFINEMENTS {
                    if minima[j].1 > minima[worst].1 {
                        worst = j;
                    }
                }
                if errs[k] < minima[worst].1 {
                    minima[worst] = (k, errs[k]);
                }
            }
        }

        const INV_PHI: f32 = 0.618_034;
        for &(k, _) in &minima[..minima_len] {
            let center = if !periodic && k == n {
                hi
            } else {
                lo + step * (k as f32)
            };
            let mut a = if periodic {
                center - step
            } else {
                (center - step).max(lo)
            };
            let mut b = if periodic {
                center + step
            } else {
                (center + step).min(hi)
            };
            let orig_a = a;
            let orig_b = b;
            let mut c = b - (b - a) * INV_PHI;
            let mut d = a + (b - a) * INV_PHI;
            let (mut dc, mut ec) = eval(c);
            let (mut dd, mut ed) = eval(d);
            best.consider(dc, ec);
            best.consider(dd, ed);
            for iter in 0..16 {
                let go_left = ec < ed || (ec == ed && iter % 2 == 0);
                if go_left {
                    b = d;
                    d = c;
                    dd = dc;
                    ed = ec;
                    c = b - (b - a) * INV_PHI;
                    (dc, ec) = eval(c);
                    best.consider(dc, ec);
                } else {
                    a = c;
                    c = d;
                    dc = dd;
                    ec = ed;
                    d = a + (b - a) * INV_PHI;
                    (dd, ed) = eval(d);
                    best.consider(dd, ed);
                }
            }
            let (t_hit, d_hit, e_hit) = if ec <= ed { (c, dc, ec) } else { (d, dd, ed) };
            if e_hit <= EPS_SQ_F64 {
                bisect_edge(orig_a, t_hit, d_hit, e_hit, best);
                bisect_edge(orig_b, t_hit, d_hit, e_hit, best);
            }
        }
    }

    fn search_limit_boundary(
        &self,
        d_target: Vec3,
        cfg: &SpringNodeConfig,
        skeleton: &Skeleton,
        residual: &impl Fn(Vec3) -> (Vec3, f64),
        best: &mut BestDir,
    ) {
        let handedness = skeleton.coord_system().handedness;
        let sign = handedness.sign();
        let limit_to_parent = quat_normalize(quat_mul(
            self.local.rotation,
            quat_mul(
                JointLimit::canonical_axis_rotation(self.scaled),
                cfg.limit.local_frame(),
            ),
        ));
        let axis_parent = quat_mul_vec3(limit_to_parent, Vec3::Y);
        let gamma = vec3_angle_between(d_target, axis_parent);

        let can_skip_by_inscribed_cone = |inscribed_radius: f32, best: &BestDir| -> bool {
            if !best.clear || gamma >= inscribed_radius {
                return false;
            }
            let rim_dist = inscribed_radius - gamma;
            best.align >= cos(rim_dist) + 1e-6
        };

        match cfg.limit {
            JointLimit::None
            | JointLimit::SwingTwist {
                swing: SwingLimit::None,
                ..
            } => {}
            JointLimit::Cone { max_angle, .. }
            | JointLimit::SwingTwist {
                swing: SwingLimit::Cone { max_angle },
                ..
            } => {
                let alpha = clamp(max_angle.get(), 0.0, PI);
                if alpha <= 0.0 || alpha >= PI - EPS || can_skip_by_inscribed_cone(alpha, best) {
                    return;
                }
                let (sin_a, cos_a) = sin_cos(alpha);
                self.scan_limit_boundary(
                    0.0,
                    TAU,
                    true,
                    64,
                    cfg,
                    skeleton,
                    limit_to_parent,
                    |theta| {
                        let (s, c) = sin_cos(theta);
                        Vec3::new(sin_a * c, cos_a, sin_a * s)
                    },
                    residual,
                    best,
                );
            }
            JointLimit::Hinge {
                min_angle,
                max_angle,
                ..
            } => {
                let (lo, hi) = if min_angle.get() <= max_angle.get() {
                    (
                        clamp(min_angle.get(), -PI, PI),
                        clamp(max_angle.get(), -PI, PI),
                    )
                } else {
                    (
                        clamp(max_angle.get(), -PI, PI),
                        clamp(min_angle.get(), -PI, PI),
                    )
                };
                let span = hi - lo;
                if span <= 0.0 {
                    return;
                }
                let periodic = span >= TAU - EPS;
                self.scan_limit_boundary(
                    lo,
                    hi,
                    periodic,
                    64,
                    cfg,
                    skeleton,
                    limit_to_parent,
                    |a| {
                        let (s, c) = sin_cos(a * sign);
                        Vec3::new(0.0, c, s)
                    },
                    residual,
                    best,
                );
            }
            JointLimit::EllipticalCone {
                min_x,
                max_x,
                min_z,
                max_z,
                ..
            }
            | JointLimit::SwingTwist {
                swing:
                    SwingLimit::EllipticalCone {
                        min_x,
                        max_x,
                        min_z,
                        max_z,
                    },
                ..
            } => {
                let min_x = clamp(abs(min_x.get()), 0.0, PI);
                let max_x = clamp(abs(max_x.get()), 0.0, PI);
                let min_z = clamp(abs(min_z.get()), 0.0, PI);
                let max_z = clamp(abs(max_z.get()), 0.0, PI);
                if min_x >= PI - EPS && max_x >= PI - EPS && min_z >= PI - EPS && max_z >= PI - EPS
                {
                    return;
                }
                if min_z <= EPS && max_z <= EPS {
                    let span = min_x + max_x;
                    if span <= 0.0 {
                        return;
                    }
                    self.scan_limit_boundary(
                        -min_x,
                        max_x,
                        span >= TAU - EPS,
                        64,
                        cfg,
                        skeleton,
                        limit_to_parent,
                        |a| {
                            let (s, c) = sin_cos(a * sign);
                            Vec3::new(0.0, c, s)
                        },
                        residual,
                        best,
                    );
                    return;
                }
                if min_x <= EPS && max_x <= EPS {
                    let span = min_z + max_z;
                    if span <= 0.0 {
                        return;
                    }
                    self.scan_limit_boundary(
                        -min_z,
                        max_z,
                        span >= TAU - EPS,
                        64,
                        cfg,
                        skeleton,
                        limit_to_parent,
                        |a| {
                            let (s, c) = sin_cos(a * sign);
                            Vec3::new(-s, c, 0.0)
                        },
                        residual,
                        best,
                    );
                    return;
                }
                let inscribed = min_x.min(max_x).min(min_z).min(max_z);
                if can_skip_by_inscribed_cone(inscribed, best) {
                    return;
                }
                self.scan_limit_boundary(
                    0.0,
                    4.0,
                    true,
                    64,
                    cfg,
                    skeleton,
                    limit_to_parent,
                    |u| {
                        let wrapped = u - floor(u * 0.25) * 4.0;
                        let q = (floor(wrapped) as i32).clamp(0, 3);
                        let t = (wrapped - q as f32) * FRAC_PI_2;
                        let (s, c) = sin_cos(t);
                        let (cx, cz) = match q {
                            0 => (max_x * c, max_z * s),
                            1 => (-min_x * s, max_z * c),
                            2 => (-min_x * c, -min_z * s),
                            _ => (max_x * s, -min_z * c),
                        };
                        let theta = sqrt(cx * cx + cz * cz);
                        if theta <= EPS {
                            return Vec3::Y;
                        }
                        let (st, ct) = sin_cos(clamp(theta, 0.0, PI));
                        let scale = st / theta;
                        let dz = cx * scale * sign;
                        let dx = -cz * scale * sign;
                        vec3_normalize_or(Vec3::new(dx, ct, dz), Vec3::Y)
                    },
                    residual,
                    best,
                );
            }
            JointLimit::Spherical {
                max_pitch, max_yaw, ..
            } => {
                let lim_p = clamp(max_pitch.get(), 0.0, PI);
                let lim_y = clamp(max_yaw.get(), 0.0, FRAC_PI_2);
                if lim_p >= PI - EPS && lim_y >= FRAC_PI_2 - EPS {
                    return;
                }
                if lim_y <= EPS {
                    if lim_p <= EPS {
                        return;
                    }
                    self.scan_limit_boundary(
                        -lim_p,
                        lim_p,
                        lim_p >= PI - EPS,
                        64,
                        cfg,
                        skeleton,
                        limit_to_parent,
                        |pitch| {
                            let (sp, cp) = sin_cos(pitch);
                            Vec3::new(0.0, cp, sp)
                        },
                        residual,
                        best,
                    );
                    return;
                }
                if lim_p <= EPS {
                    self.scan_limit_boundary(
                        -lim_y,
                        lim_y,
                        false,
                        64,
                        cfg,
                        skeleton,
                        limit_to_parent,
                        |yaw| {
                            let (sy, cy) = sin_cos(yaw);
                            Vec3::new(sy, cy, 0.0)
                        },
                        residual,
                        best,
                    );
                    return;
                }
                let inscribed = lim_p.min(lim_y);
                if can_skip_by_inscribed_cone(inscribed, best) {
                    return;
                }
                self.scan_limit_boundary(
                    0.0,
                    4.0,
                    true,
                    64,
                    cfg,
                    skeleton,
                    limit_to_parent,
                    |u| {
                        let wrapped = u - floor(u * 0.25) * 4.0;
                        let edge = (floor(wrapped) as i32).clamp(0, 3);
                        let t = wrapped - edge as f32;
                        let (pitch, yaw) = match edge {
                            0 => (-lim_p + 2.0 * lim_p * t, lim_y),
                            1 => (lim_p, lim_y - 2.0 * lim_y * t),
                            2 => (lim_p - 2.0 * lim_p * t, -lim_y),
                            _ => (-lim_p, -lim_y + 2.0 * lim_y * t),
                        };
                        let (sp, cp) = sin_cos(pitch);
                        let (sy, cy) = sin_cos(yaw);
                        Vec3::new(sy, cy * cp, cy * sp)
                    },
                    residual,
                    best,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lock(
        &mut self,
        p_input: Vec3,
        cfg: &SpringNodeConfig,
        parent_hit: f32,
        collide_rods: bool,
        skeleton: &Skeleton,
        colliders: &Colliders<'_>,
        update_solved: bool,
    ) -> Vec3 {
        if cfg.child_count > 1 || self.inverse_parent.is_none() || self.length <= EPS {
            self.solved = self.parent * self.animated_local.to_affine3a();
            self.solved_valid = false;
            return self.solved.transform_point3(cfg.local_child_offset);
        }
        let d_ref = self.clamp_limit_dir(self.direction(p_input), cfg, skeleton);
        let p_ref = self.endpoint(d_ref);
        let ref_finite = p_ref.is_finite();
        let (dir, out) = if cfg.limit.locks_direction() || (colliders.is_empty() && ref_finite) {
            (d_ref, p_ref)
        } else {
            let (push_ref, err_ref, valid_colliders) = self.contact_residual_at(
                p_ref,
                cfg.hit_radius,
                parent_hit,
                collide_rods,
                colliders,
            );
            if err_ref <= EPS_SQ_F64 || (valid_colliders == 0 && err_ref.is_finite()) {
                (d_ref, p_ref)
            } else {
                let p_pre = if cfg.limit.is_none() { p_input } else { p_ref };
                let p_post = contact_point(
                    self,
                    p_pre,
                    cfg.hit_radius,
                    parent_hit,
                    collide_rods,
                    colliders,
                );
                let d_post = self.clamp_limit_dir(self.direction(p_post), cfg, skeleton);
                let rest_dir =
                    self.clamp_limit_dir(vec3_normalize_or(self.initial(), d_ref), cfg, skeleton);
                let residual = |d| {
                    let (push, err, _) = self.contact_residual(
                        d,
                        cfg.hit_radius,
                        parent_hit,
                        collide_rods,
                        colliders,
                    );
                    (push, err)
                };
                // If d_ref itself overflows endpoint(), anchor BestDir on a finite fallback
                // (d_post or rest_dir) so an overflowing reference cannot poison history.
                let (target, target_push, target_err) = if err_ref.is_finite() {
                    (d_ref, push_ref, err_ref)
                } else {
                    let (pp, ep) = residual(d_post);
                    if ep.is_finite() {
                        (d_post, pp, ep)
                    } else {
                        let (pr, er) = residual(rest_dir);
                        (rest_dir, pr, er)
                    }
                };
                let mut best = BestDir::new(target, target_err);
                if !best.clear {
                    let mut push_post = Vec3::ZERO;
                    if d_post != target {
                        let (pp, err_post) = residual(d_post);
                        push_post = pp;
                        if err_post <= EPS_SQ_F64 {
                            self.bisect_geodesic_toward(
                                target, d_post, cfg, skeleton, &residual, &mut best,
                            );
                        } else {
                            best.consider(d_post, err_post);
                        }
                    }
                    if rest_dir != target && rest_dir != d_post && !ref_finite {
                        let (_, err_rest) = residual(rest_dir);
                        if err_rest <= EPS_SQ_F64 {
                            self.bisect_geodesic_toward(
                                target, rest_dir, cfg, skeleton, &residual, &mut best,
                            );
                        } else {
                            best.consider(rest_dir, err_rest);
                        }
                    }
                    // Stage 1a: projected great-circle escape along combined push gradient.
                    self.march_great_circles(
                        target,
                        target_push,
                        cfg,
                        skeleton,
                        &residual,
                        &mut best,
                    );
                    if !best.clear && d_post != target && vec3_dot(d_post, target) > 0.0 {
                        self.march_great_circles(
                            d_post, push_post, cfg, skeleton, &residual, &mut best,
                        );
                        if best.clear {
                            self.bisect_geodesic_toward(
                                target, best.dir, cfg, skeleton, &residual, &mut best,
                            );
                        }
                    }
                    // Stage 1b: iterative restart from best.dir (handles narrow caps stepped over by
                    // Stage 1a regardless of valid collider count) + Gauss-Seidel multi-collider pass.
                    if !best.clear {
                        for _ in 0..4 {
                            let start = best.dir;
                            let prev_err = best.err_sq;
                            let (push, _) = residual(start);
                            self.march_great_circles(
                                start, push, cfg, skeleton, &residual, &mut best,
                            );
                            if best.clear || best.err_sq >= prev_err {
                                break;
                            }
                        }
                        if !best.clear && (valid_colliders > 1 || collide_rods) {
                            let mut d = best.dir;
                            for _ in 0..8 {
                                let mut moved = false;
                                colliders.for_each(|collider| {
                                    let one = |cand| {
                                        self.single_collider_residual(
                                            cand,
                                            cfg.hit_radius,
                                            parent_hit,
                                            collide_rods,
                                            collider,
                                        )
                                        .unwrap_or((Vec3::ZERO, f64::INFINITY))
                                    };
                                    let (push, sq) = one(d);
                                    if sq > EPS_SQ_F64 && sq.is_finite() {
                                        let mut local_best = BestDir::new(d, sq);
                                        self.march_great_circles(
                                            d,
                                            push,
                                            cfg,
                                            skeleton,
                                            &one,
                                            &mut local_best,
                                        );
                                        if local_best.dir != d {
                                            d = local_best.dir;
                                            moved = true;
                                        }
                                    }
                                });
                                let (_, err) = residual(d);
                                best.consider(d, err);
                                if err <= EPS_SQ_F64 || !moved {
                                    break;
                                }
                            }
                        }
                        if best.clear {
                            self.bisect_geodesic_toward(
                                target, best.dir, cfg, skeleton, &residual, &mut best,
                            );
                        }
                    }
                    // Stage 2: exact 1D limit-boundary search for limit ∩ collider intersections.
                    if !cfg.limit.is_none() {
                        self.search_limit_boundary(target, cfg, skeleton, &residual, &mut best);
                    }
                    // Stage 3: if still infeasible, probe active collider-informed & parent-principal
                    // seeds (thin OBB faces via Aᵀn and A⁻¹n, plane normals, containment centers,
                    // ellipsoid minor axes) under a fixed budget, then run 2D tangent pattern search.
                    if !best.clear {
                        const MAX_COLLIDER_SEEDS: usize = 24;
                        let inv = self.inverse_parent.unwrap_or(Mat3A::IDENTITY);
                        let try_seed = |raw: Vec3, best: &mut BestDir| {
                            let Some(unit) = vec3_normalize_checked(raw) else {
                                return;
                            };
                            let cand = self.clamp_limit_dir(unit, cfg, skeleton);
                            let (_, err) = residual(cand);
                            if err <= EPS_SQ_F64 {
                                self.bisect_geodesic_toward(
                                    target, cand, cfg, skeleton, &residual, best,
                                );
                            } else {
                                best.consider(cand, err);
                            }
                        };
                        let probe_dir = best.dir;
                        let mut seed_budget = MAX_COLLIDER_SEEDS;
                        colliders.for_each(|c| {
                            if best.clear || seed_budget == 0 {
                                return;
                            }
                            let active = self
                                .single_collider_residual(
                                    probe_dir,
                                    cfg.hit_radius,
                                    parent_hit,
                                    collide_rods,
                                    c,
                                )
                                .is_none_or(|(_, sq)| sq > EPS_SQ_F64);
                            if !active {
                                return;
                            }
                            let mut emit = |raw: Vec3| {
                                if !best.clear && seed_budget > 0 {
                                    seed_budget -= 1;
                                    try_seed(raw, &mut best);
                                }
                            };
                            match c.collider.shape {
                                ColliderShape::Obb { rotation, .. } => {
                                    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                                        let world_axis = quat_mul_vec3(rotation, axis);
                                        let grad_dir = mat3a_mul_vec3(
                                            self.parent.matrix3.transpose(),
                                            world_axis,
                                        );
                                        emit(grad_dir);
                                        emit(-grad_dir);
                                        let inv_dir = mat3a_mul_vec3(inv, world_axis);
                                        if vec3_length_sq(
                                            vec3_normalize_or_zero(grad_dir)
                                                - vec3_normalize_or_zero(inv_dir),
                                        ) > 1e-4
                                        {
                                            emit(inv_dir);
                                            emit(-inv_dir);
                                        }
                                    }
                                }
                                ColliderShape::HalfSpacePlane { normal, .. } => {
                                    emit(mat3a_mul_vec3(self.parent.matrix3.transpose(), normal));
                                }
                                ColliderShape::Sphere {
                                    offset,
                                    inside: true,
                                    ..
                                } => {
                                    emit(mat3a_mul_vec3(inv, offset - self.joint));
                                }
                                ColliderShape::Capsule {
                                    head,
                                    tail,
                                    inside: true,
                                    ..
                                } => {
                                    let mid = vec3_lerp(head, tail, 0.5);
                                    emit(mat3a_mul_vec3(inv, mid - self.joint));
                                }
                                _ => {}
                            }
                        });
                        if !best.clear {
                            let limit_axis = quat_mul_vec3(
                                quat_mul(
                                    self.local.rotation,
                                    quat_mul(
                                        JointLimit::canonical_axis_rotation(self.scaled),
                                        cfg.limit.local_frame(),
                                    ),
                                ),
                                Vec3::Y,
                            );
                            for seed in [
                                limit_axis,
                                rest_dir,
                                Vec3::from(inv.x_axis),
                                -Vec3::from(inv.x_axis),
                                Vec3::from(inv.y_axis),
                                -Vec3::from(inv.y_axis),
                                Vec3::from(inv.z_axis),
                                -Vec3::from(inv.z_axis),
                            ] {
                                try_seed(seed, &mut best);
                            }
                        }
                        if !best.clear && !matches!(cfg.limit, JointLimit::Hinge { .. }) {
                            self.pattern_search_interior(cfg, skeleton, &residual, &mut best);
                            if best.clear {
                                self.bisect_geodesic_toward(
                                    target, best.dir, cfg, skeleton, &residual, &mut best,
                                );
                            }
                        }
                    }
                }
                let best_out = self.endpoint(best.dir);
                if best_out.is_finite() {
                    (best.dir, best_out)
                } else {
                    let rest_out = self.endpoint(rest_dir);
                    if rest_out.is_finite() {
                        (rest_dir, rest_out)
                    } else {
                        (best.dir, best_out)
                    }
                }
            }
        };
        if update_solved && (!self.solved_valid || self.solved_direction != dir) {
            let mut local = self.local;
            local.rotation = self.rotation(dir);
            self.solved_rotation = local.rotation;
            self.solved = self.parent * local.to_affine3a();
            self.solved_valid = true;
        }
        self.solved_direction = dir;
        out
    }
}

const EPS_SQ_F64: f64 = (EPS as f64) * (EPS as f64);

#[inline]
fn vec3_length_sq_f64(v: Vec3) -> f64 {
    let x = f64::from(v.x);
    let y = f64::from(v.y);
    let z = f64::from(v.z);
    x * x + y * y + z * z
}

struct BestDir {
    target: Vec3,
    dir: Vec3,
    err_sq: f64,
    align: f32,
    clear: bool,
}

impl BestDir {
    fn new(target: Vec3, err_sq: f64) -> Self {
        let valid_err = if err_sq.is_finite() {
            err_sq
        } else {
            f64::INFINITY
        };
        Self {
            target,
            dir: target,
            err_sq: valid_err,
            align: 1.0,
            clear: valid_err <= EPS_SQ_F64,
        }
    }

    fn consider(&mut self, dir: Vec3, err_sq: f64) -> bool {
        if !dir.is_finite() || !err_sq.is_finite() {
            return false;
        }
        let clear = err_sq <= EPS_SQ_F64;
        let align = vec3_dot(dir, self.target);
        if !align.is_finite() {
            return false;
        }
        let better = if clear {
            !self.clear || align > self.align
        } else if !self.clear {
            err_sq < self.err_sq || (err_sq == self.err_sq && align > self.align)
        } else {
            false
        };
        if better {
            self.dir = dir;
            self.err_sq = err_sq;
            self.align = align;
            self.clear = clear;
            true
        } else {
            false
        }
    }
}

fn slerp_unit(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    if t <= 0.0 {
        return a;
    }
    if t >= 1.0 {
        return b;
    }
    // Compute the rotation plane via the widened double cross product (a × b) × a in f64 so
    // non-axis near-antiparallel vectors (whose f32 norm differs from 1 by ~1 ULP) never leak
    // an axial residual into the tangent direction.
    let (ax, ay, az) = (f64::from(a.x), f64::from(a.y), f64::from(a.z));
    let (bx, by, bz) = (f64::from(b.x), f64::from(b.y), f64::from(b.z));
    let cx = ay * bz - az * by;
    let cy = az * bx - ax * bz;
    let cz = ax * by - ay * bx;
    let cross_len = sqrt_f64(cx * cx + cy * cy + cz * cz);
    let dot = ax * bx + ay * by + az * bz;
    let theta = atan2(cross_len as f32, dot as f32);
    if theta <= 1e-4 {
        return vec3_normalize_or(vec3_lerp(a, b, t), b);
    }
    let tangent = if cross_len > 1e-12 {
        let tx = cy * az - cz * ay;
        let ty = cz * ax - cx * az;
        let tz = cx * ay - cy * ax;
        let t_len = sqrt_f64(tx * tx + ty * ty + tz * tz);
        if t_len > 1e-15 {
            vec3_normalize_or(
                Vec3::new(
                    (tx / t_len) as f32,
                    (ty / t_len) as f32,
                    (tz / t_len) as f32,
                ),
                orthogonal(a),
            )
        } else {
            orthogonal(a)
        }
    } else {
        orthogonal(a)
    };
    let (s, c) = sin_cos(theta * t);
    vec3_normalize_or(a * c + tangent * s, b)
}

#[derive(Clone, Copy, Debug)]
struct Frame {
    frame: Affine3A,
    to_sim: Affine3A,
}

impl Frame {
    fn new(frame: Affine3A) -> Option<Self> {
        Some(Self {
            frame,
            to_sim: try_invert_affine(frame)?,
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct CachedCollider {
    collider: ResolvedCollider,
    capsule_bounds: Option<(Vec3, Vec3, f32)>,
}

impl CachedCollider {
    fn new(collider: ResolvedCollider) -> Self {
        let capsule_bounds = match collider.shape {
            super::ColliderShape::Capsule {
                head,
                tail,
                radius,
                inside: false,
            } => {
                // Bound the actual rounded expression head + (tail - head) * t
                // for 0 <= t <= 1, including cancellation at the far end.
                let end = head + (tail - head);
                (head.is_finite() && end.is_finite())
                    .then(|| (head.min(end).min(tail), head.max(end).max(tail), radius))
            }
            _ => None,
        };
        Self {
            collider,
            capsule_bounds,
        }
    }

    #[inline]
    fn excludes(&self, p: Vec3, hit: f32) -> bool {
        if let Some((lo, hi, radius)) = self.capsule_bounds {
            let a = lo - p;
            let b = p - hi;
            // The lower bound excludes both contact and the coincident-point
            // fallback. Defer to the solver if any squared distance can overflow.
            vec3_length(a.max(b).max(Vec3::ZERO)) > (radius + hit).max(EPS)
                && vec3_length_sq(a.abs().max(b.abs())).is_finite()
        } else {
            false
        }
    }

    #[inline]
    fn resolve_point(&self, p: Vec3, hit: f32, fallback: Vec3) -> Vec3 {
        if self.excludes(p, hit) {
            p
        } else {
            self.collider.resolve_point(p, hit, fallback)
        }
    }

    #[inline]
    fn supports_rod_contact(&self) -> bool {
        matches!(
            self.collider.shape,
            ColliderShape::Sphere { inside: false, .. }
                | ColliderShape::Capsule { inside: false, .. }
                | ColliderShape::TaperedCapsule { .. }
                | ColliderShape::Obb { .. }
        )
    }
}

/// Slots are assigned in first-use order, including non-adjacent chains.
#[derive(Debug, Default)]
struct FrameCache {
    entries: Vec<Frame>,
    resolved: Vec<Option<CachedCollider>>,
}

impl FrameCache {
    fn clear(&mut self) {
        self.entries.clear();
        self.resolved.clear();
    }

    fn get(&mut self, slot: usize, sample: &Sample<'_>, space: SimSpace) -> Option<Frame> {
        if slot == self.entries.len() {
            self.entries.push(Frame::new(sample.frame(space))?);
        }
        Some(self.entries[slot])
    }

    fn select(
        &mut self,
        config: &SpringRigConfig,
        chain_index: usize,
        models: &[Affine3A],
        out: &mut Vec<CachedCollider>,
    ) {
        let slot = config.plans[chain_index].frame;
        let to_sim = self.entries[slot].to_sim;
        let base = slot * config.colliders().len();
        if self.resolved.len() < base + config.colliders().len() {
            self.resolved.resize(base + config.colliders().len(), None);
        }
        out.clear();
        let mut add = |i: usize| {
            let shape = self.resolved[base + i].get_or_insert_with(|| {
                let c = &config.colliders()[i];
                CachedCollider::new(c.resolve(to_sim * models[c.bone.index()]))
            });
            if shape.collider.shape.valid() {
                out.push(*shape);
            }
        };
        if let Some(indices) = &config.chains()[chain_index].collider_indices {
            for &i in indices {
                add(i);
            }
        } else {
            for i in 0..config.colliders().len() {
                add(i);
            }
        }
    }
}

// Keep the rig cache bounded by its static layout. Resolve arbitrary host slices
// one shape at a time, in input order, after the chain's selected rig colliders.
struct Colliders<'a> {
    attached: &'a [CachedCollider],
    external: &'a [ExternalSpringCollider],
    to_sim: Option<&'a Affine3A>,
}

impl Colliders<'_> {
    #[inline]
    fn is_empty(&self) -> bool {
        self.attached.is_empty() && self.external.is_empty()
    }

    #[inline]
    fn for_each(&self, mut visit: impl FnMut(&CachedCollider)) {
        for collider in self.attached {
            visit(collider);
        }
        for external in self.external {
            if let Some(shape) = external.resolve(self.to_sim) {
                visit(&CachedCollider::new(shape));
            }
        }
    }
}

fn contact_point(
    seg: &Segment,
    mut p: Vec3,
    hit: f32,
    parent_hit: f32,
    collide_rods: bool,
    colliders: &Colliders<'_>,
) -> Vec3 {
    let fallback = mat3a_mul_vec3(seg.parent.matrix3, seg.initial());
    colliders.for_each(|c| {
        p = c.resolve_point(p, hit, fallback);
        if collide_rods {
            p = resolve_rod_vs_collider_avoidable(
                seg.joint,
                p,
                parent_hit,
                hit,
                &c.collider,
                fallback,
            );
        }
    });
    p
}

fn orthogonal(axis: Vec3) -> Vec3 {
    let side = if abs(axis.x) < 0.9 { Vec3::X } else { Vec3::Y };
    vec3_normalize(vec3_cross(axis, side))
}

// Project the distance gradient onto the reachable ellipsoid's tangent plane.
// Removing radial corrections avoids losing most of the impulse at the length lock.
fn distance_gradient(
    seg: &Segment,
    node: &SpringNodeConfig,
    pos: Vec3,
    dir: Vec3,
    frozen: bool,
) -> Vec3 {
    if frozen || node.child_count > 1 || seg.length <= EPS || node.limit.locks_direction() {
        return Vec3::ZERO;
    }
    let Some(inv) = seg.inverse_parent else {
        return Vec3::ZERO;
    };
    let local = mat3a_mul_vec3(inv, pos - seg.joint);
    let normal = vec3_normalize_or_zero(mat3a_mul_vec3(inv.transpose(), local));
    dir - normal * vec3_dot(dir, normal)
}

fn distances(
    chain: &SpringChainConfig,
    states: &mut [SpringNodeState],
    segments: &[Segment],
    dt: f32,
    frozen: bool,
) {
    for c in &chain.constraints {
        let a = c.node_a;
        let b = c.node_b;
        let d = states[b].curr_pos - states[a].curr_pos;
        let dir = vec3_normalize(d);
        let mut ga = distance_gradient(
            &segments[a],
            &chain.nodes[a],
            states[a].curr_pos,
            -dir,
            frozen,
        );
        let mut gb = distance_gradient(
            &segments[b],
            &chain.nodes[b],
            states[b].curr_pos,
            dir,
            frozen,
        );
        if vec3_length_sq(ga) + vec3_length_sq(gb) <= EPS_SQ {
            // Opposite arms must bend to the same side to shorten the chord.
            let side = orthogonal(dir);
            let other = if vec3_length(d) > c.rest_length {
                side
            } else {
                -side
            };
            ga = distance_gradient(
                &segments[a],
                &chain.nodes[a],
                states[a].curr_pos,
                side,
                frozen,
            );
            gb = distance_gradient(
                &segments[b],
                &chain.nodes[b],
                states[b].curr_pos,
                other,
                frozen,
            );
        }
        let weight = vec3_length_sq(ga) + vec3_length_sq(gb);
        // Each pre/post collision pass starts with zero accumulated multiplier.
        let alpha = c.compliance / (dt * dt);
        let lambda = safe_div(c.rest_length - vec3_length(d), weight + alpha, 0.0);
        // Bound the Newton step near a collinear pair where the Jacobian vanishes.
        let apply = |gradient: Vec3, length: f32| {
            let delta = gradient * lambda;
            delta * (length / vec3_length(delta).max(EPS)).min(1.0)
        };
        states[a].curr_pos += apply(ga, segments[a].length);
        states[b].curr_pos += apply(gb, segments[b].length);
    }
}

#[inline]
fn node_in_xpbd(chain: &SpringChainConfig, index: usize) -> bool {
    chain
        .constraints
        .iter()
        .any(|c| c.node_a == index || c.node_b == index)
}

fn project(
    chain: &SpringChainConfig,
    substep: SubstepConfig,
    skeleton: &Skeleton,
    states: &mut [SpringNodeState],
    segments: &mut [Segment],
    colliders: &Colliders<'_>,
    max_turn: Option<f32>,
) {
    // Identify which nodes actually feed a real child bone so leaf segments skip
    // rebuilding solved matrices inside `project()`.
    for node in &chain.nodes {
        if node.bone.is_some() {
            if let Some(p) = node.parent_node {
                segments[p].has_real_child = true;
            }
        }
    }

    // Reconstruct each node's previous parent-space direction before this substep moves any
    // parent. In steady state every child already carries `solved_direction != Vec3::ZERO`;
    // only after seeding or rollback compensation do we need the top-down `prev_solved` pass.
    if max_turn.is_some() {
        let needs_prev_solved = chain.nodes.iter().enumerate().any(|(i, n)| {
            n.bone.is_some() && n.parent_node.is_some() && states[i].solved_direction == Vec3::ZERO
        });
        if needs_prev_solved {
            for (i, node) in chain.nodes.iter().enumerate() {
                if node.bone.is_none() {
                    continue;
                }
                let mut prev_seg = segments[i];
                if let Some(p) = node.parent_node {
                    prev_seg.set_parent(segments[p].prev_solved);
                }
                let prev_dir =
                    if node.parent_node.is_some() && states[i].solved_direction != Vec3::ZERO {
                        states[i].solved_direction
                    } else {
                        prev_seg.direction(states[i].prev_pos)
                    };
                segments[i].prev_direction = prev_dir;
                if segments[i].has_real_child {
                    segments[i].prev_solved = if node.child_count > 1
                        || prev_seg.inverse_parent.is_none()
                        || prev_seg.length <= EPS
                    {
                        prev_seg.parent * prev_seg.animated_local.to_affine3a()
                    } else {
                        let mut local = prev_seg.local;
                        local.rotation = prev_seg.rotation(prev_dir);
                        prev_seg.parent * local.to_affine3a()
                    };
                }
            }
        } else {
            for (i, node) in chain.nodes.iter().enumerate() {
                if node.bone.is_none() {
                    continue;
                }
                segments[i].prev_direction = if node.parent_node.is_some() {
                    states[i].solved_direction
                } else {
                    segments[i].direction(states[i].prev_pos)
                };
            }
        }
    }

    let zero_speed = max_turn == Some(0.0);
    let apply_speed_cap = |i: usize, states: &mut [SpringNodeState], seg: &Segment| {
        let Some(max) = max_turn else {
            return;
        };
        let from = seg.prev_direction;
        if max == 0.0 {
            states[i].curr_pos = seg.endpoint(from);
            return;
        }
        let to = seg.direction(states[i].curr_pos);
        let arc = quat_from_rotation_arc(from, to);
        if angle(arc) > max {
            states[i].curr_pos = seg.endpoint(quat_mul_vec3(limited(arc, max_turn), from));
        }
    };

    let has_distances = !chain.constraints.is_empty();
    if has_distances {
        // Prepare parent frames and enforce speed/limit constraints ONLY on nodes participating
        // in XPBD links before the first distance solve. Non-participating nodes keep their raw
        // predicted state untouched so unrelated XPBD links never alter their behavior.
        for (i, node) in chain.nodes.iter().enumerate() {
            if node.bone.is_none() {
                continue;
            }
            if let Some(p) = node.parent_node {
                segments[i].set_parent(segments[p].solved);
            }
            if node_in_xpbd(chain, i) {
                apply_speed_cap(i, states, &segments[i]);
                states[i].curr_pos = segments[i].clamp_limit(states[i].curr_pos, node, skeleton);
                if node.child_count > 1
                    || segments[i].inverse_parent.is_none()
                    || segments[i].length <= EPS
                {
                    let locked = segments[i].parent * segments[i].animated_local.to_affine3a();
                    states[i].curr_pos = locked.transform_point3(node.local_child_offset);
                }
            }
            segments[i].preview_solved(states[i].curr_pos, node);
        }
    }
    for iter in 0..substep.constraint_iterations.max(1) {
        if has_distances {
            distances(chain, states, segments, substep.fixed_dt, zero_speed);
            for (i, node) in chain.nodes.iter().enumerate() {
                if node.bone.is_none() {
                    continue;
                }
                if let Some(p) = node.parent_node {
                    segments[i].set_parent(segments[p].solved);
                }
                if node_in_xpbd(chain, i) {
                    let immovable = zero_speed
                        || node.limit.locks_direction()
                        || node.child_count > 1
                        || segments[i].inverse_parent.is_none()
                        || segments[i].length <= EPS;
                    if immovable {
                        if zero_speed {
                            apply_speed_cap(i, states, &segments[i]);
                        }
                        let p_clamped = segments[i].clamp_limit(states[i].curr_pos, node, skeleton);
                        states[i].curr_pos = if node.child_count > 1
                            || segments[i].inverse_parent.is_none()
                            || segments[i].length <= EPS
                        {
                            let locked =
                                segments[i].parent * segments[i].animated_local.to_affine3a();
                            locked.transform_point3(node.local_child_offset)
                        } else {
                            p_clamped
                        };
                        segments[i].preview_solved(states[i].curr_pos, node);
                    } else {
                        let parent_hit = node
                            .parent_node
                            .map_or(node.hit_radius, |p| chain.nodes[p].hit_radius);
                        let update_solved = segments[i].has_real_child;
                        states[i].curr_pos = segments[i].lock(
                            states[i].curr_pos,
                            node,
                            parent_hit,
                            chain.collide_rods,
                            skeleton,
                            colliders,
                            update_solved,
                        );
                    }
                } else {
                    segments[i].preview_solved(states[i].curr_pos, node);
                }
            }
            distances(chain, states, segments, substep.fixed_dt, zero_speed);
        }
        // Solve parent-before-child so every child receives its parent's updated world pivot
        // before limit clamping, contact resolution, and joint feasible-set projection.
        for (i, node) in chain.nodes.iter().enumerate() {
            if node.bone.is_none() {
                continue;
            }
            if let Some(p) = node.parent_node {
                segments[i].set_parent(segments[p].solved);
            }
            if iter == 0 && (!has_distances || !node_in_xpbd(chain, i)) || zero_speed {
                apply_speed_cap(i, states, &segments[i]);
            }
            let parent_hit = node
                .parent_node
                .map_or(node.hit_radius, |p| chain.nodes[p].hit_radius);
            let update_solved = segments[i].has_real_child;
            states[i].curr_pos = segments[i].lock(
                states[i].curr_pos,
                node,
                parent_hit,
                chain.collide_rods,
                skeleton,
                colliders,
                update_solved,
            );
        }
    }
}

// Local storage can be mirrored or sheared. Transport displacements through
// both full linear maps, limiting only the intervening world-space turn.
struct Motion {
    old_linear: Mat3A,
    inv_new: Mat3A,
    rotation: Quat,
    clamped: Quat,
    translation: Vec3,
    world_pivot: Option<Vec3>,
}

impl Motion {
    fn new(
        space: SimSpace,
        old_root: Affine3A,
        root: Affine3A,
        old: Affine3A,
        current: Frame,
        max_turn: Option<f32>,
    ) -> Option<Self> {
        let world = space == SimSpace::World;
        let ride_center = matches!(
            space,
            SimSpace::CenterBone {
                reflect_root_motion: false,
                ..
            }
        );
        let (a, b) = if world {
            (old_root, root)
        } else {
            (old, current.frame)
        };
        let inv_new = if world || ride_center {
            Mat3A::IDENTITY
        } else {
            current.to_sim.matrix3
        };
        let rotation = if ride_center || a.matrix3 == b.matrix3 {
            Quat::IDENTITY
        } else {
            extract_rotation_or_identity(b.matrix3 * try_invert_mat3a(a.matrix3)?)
        };
        let delta = Vec3::from(b.translation - a.translation);
        let translation = match space {
            SimSpace::World => delta,
            SimSpace::CharacterRoot { move_scale, .. } => {
                -mat3a_mul_vec3(inv_new, delta) * move_scale
            }
            SimSpace::CenterBone {
                reflect_root_motion: false,
                ..
            } => Vec3::ZERO,
            SimSpace::CenterBone { .. } => -mat3a_mul_vec3(inv_new, delta),
        };
        let stationary = ride_center || a.matrix3 == b.matrix3;
        Some(Self {
            old_linear: if stationary || world {
                Mat3A::IDENTITY
            } else {
                a.matrix3
            },
            inv_new: if stationary { Mat3A::IDENTITY } else { inv_new },
            rotation,
            clamped: limited(rotation, max_turn),
            translation,
            world_pivot: world.then(|| old_root.translation.into()),
        })
    }

    fn apply(&self, node: &SpringNodeConfig, state: &SpringNodeState) -> (Vec3, Vec3) {
        let (q, weight) = if self.world_pivot.is_some() {
            (
                quat_slerp(Quat::IDENTITY, self.clamped, node.world_damping_rot),
                node.world_damping_loc,
            )
        } else {
            // Follow any rotation beyond the cap. The inverse new frame supplies
            // the opposite turn, so the relative inertia stays bounded.
            let q = if self.rotation == self.clamped {
                Quat::IDENTITY
            } else {
                quat_mul(self.rotation, self.clamped.conjugate())
            };
            (
                quat_slerp(q, self.rotation, node.world_damping_rot),
                1.0 - node.world_damping_loc,
            )
        };
        let transport = |v| {
            mat3a_mul_vec3(
                self.inv_new,
                quat_mul_vec3(q, mat3a_mul_vec3(self.old_linear, v)),
            )
        };
        let pivot = self
            .world_pivot
            .filter(|_| q != Quat::IDENTITY)
            .unwrap_or(Vec3::ZERO);
        let curr = pivot + transport(state.curr_pos - pivot) + self.translation * weight;
        (curr, transport(state.curr_pos - state.prev_pos))
    }
}

fn sync_pushes(
    chain: &SpringChainConfig,
    sample: &Sample<'_>,
    to_sim: Affine3A,
    states: &mut [SpringNodeState],
    segments: &[Segment],
) {
    for sync in &chain.sync_bones {
        let b = sync.source_bone;
        let rest = sample.skeleton.rest_model(b);
        // Tracking a point one bone length along the source also detects a pure hip rotation.
        let axis = sample.skeleton.default_axis(b)
            * vec3_length(sample.skeleton.rest_local(b).translation);
        let current = sample.models[b.index()].transform_point3(axis);
        let reference = (sample.root * rest).transform_point3(axis);
        let delta = mat3a_mul_vec3(to_sim.matrix3, current - reference);
        for &(i, mask) in &sync.target_nodes {
            let push = delta * mask;
            let dir = vec3_normalize_or_zero(push);
            let offset = states[i].curr_pos - segments[i].animated_tip;
            // A held kick supplies a floor along the push direction, not a recurring impulse.
            states[i].curr_pos += dir * (vec3_length(push) - vec3_dot(offset, dir)).max(0.0);
        }
    }
}

struct Tick<'a> {
    sample: Sample<'a>,
    config: &'a SpringRigConfig,
    forces: &'a ExternalForceInput<'a>,
    wind: &'a [Vec3],
    old_root: Affine3A,
    seed: bool,
}

impl Tick<'_> {
    fn simulate(
        &self,
        chain_index: usize,
        states: &mut [SpringNodeState],
        center: &mut Affine3A,
        segments: &mut Vec<Segment>,
        frames: &mut FrameCache,
        colliders: &mut Vec<CachedCollider>,
    ) -> bool {
        let sample = &self.sample;
        let chain = &self.config.chains()[chain_index];
        let plan = &self.config.plans[chain_index];
        let Some(current) = frames.get(plan.frame, sample, chain.sim_space) else {
            return false;
        };
        let to_sim = current.to_sim;
        let sub = *self.config.substep();
        let dt = sub.fixed_dt;
        let max_turn = sub.max_angular_speed.map(|w| w * dt);
        let Some(motion) = Motion::new(
            chain.sim_space,
            self.old_root,
            sample.root,
            *center,
            current,
            max_turn,
        ) else {
            return false;
        };
        *center = current.frame;
        segments.clear();
        for (i, node) in chain.nodes.iter().enumerate() {
            let Some(b) = node.bone else {
                segments.push(segments[node.parent_node.unwrap()]);
                continue;
            };
            let parent = sample
                .skeleton
                .parent(b)
                .map_or(sample.root, |p| sample.models[p.index()]);
            let seg = Segment::new(
                to_sim * parent,
                sample.target(chain, b),
                sample.locals[b.index()],
                node.local_child_offset,
            );
            segments.push(seg);
            let state = &mut states[i];
            if !seg.animated_tip.is_finite() {
                return false;
            }
            if self.seed {
                *state = SpringNodeState {
                    prev_pos: seg.animated_tip,
                    curr_pos: seg.animated_tip,
                    prev_anchor: seg.animated_tip,
                    last_anchor: seg.animated_tip,
                    ..SpringNodeState::default()
                };
                continue;
            }
            let (curr, velocity) = motion.apply(node, state);
            if !curr.is_finite() || !velocity.is_finite() {
                state.curr_pos = seg.animated_tip;
                state.prev_pos = seg.animated_tip;
                continue;
            }
            let gravity = self
                .forces
                .global_gravity_override
                .unwrap_or(node.gravity_dir * node.gravity_accel);
            let wind = self.wind[plan.wind_slots[i]];
            let accel = mat3a_mul_vec3(to_sim.matrix3, finite_force(gravity + wind));
            state.prev_pos = curr;
            state.curr_pos =
                curr + velocity * (1.0 - node.drag) + accel * (dt * dt * node.force_response);
        }
        if !self.seed {
            sync_pushes(chain, sample, to_sim, states, segments);
            for ((node, state), seg) in chain.nodes.iter().zip(&mut *states).zip(&*segments) {
                if node.bone.is_none() {
                    continue;
                }
                let pull = match node.stiffness {
                    StiffnessModel::PosePull(k) => {
                        (seg.animated_tip - state.curr_pos) * (k * dt * dt).min(1.0)
                    }
                    StiffnessModel::VrmDirectional(k) => {
                        vec3_normalize_or_zero(seg.animated_tip - seg.joint)
                            * (k * 60.0 * dt * dt * node.force_response)
                    }
                };
                state.curr_pos += pull;
            }
            frames.select(self.config, chain_index, sample.models, colliders);
            let contacts = Colliders {
                attached: colliders,
                external: self.forces.external_colliders,
                to_sim: (chain.sim_space != SimSpace::World).then_some(&to_sim),
            };
            project(
                chain,
                sub,
                sample.skeleton,
                states,
                segments,
                &contacts,
                max_turn,
            );
        }
        for (i, node) in chain.nodes.iter().enumerate() {
            if node.bone.is_none() {
                states[i] = states[node.parent_node.unwrap()];
                continue;
            }
            let state = &mut states[i];
            state.solved_direction = segments[i].solved_direction;
            state.prev_anchor = state.last_anchor;
            state.last_anchor = segments[i].animated_tip;
            state.prev_pose_offset = state.last_pose_offset;
            state.last_pose_offset = state.curr_pos - segments[i].animated_tip;
            if !state.finite() {
                return false;
            }
        }
        true
    }
}

impl SpringRigState {
    fn tick(
        &mut self,
        skeleton: &Skeleton,
        pose: &Pose,
        config: &SpringRigConfig,
        forces: &ExternalForceInput<'_>,
        fraction: f32,
    ) -> bool {
        let old_root = self.prev_root;
        let root = interpolate_root(old_root, pose.root(), fraction);
        if !root.is_finite() {
            return false;
        }
        let scratch = &mut self.scratch;
        for &bone in config.active_bones(&scratch.restored_fk) {
            let i = bone.index();
            let local = &mut self.prev_locals[i];
            let input = pose.local(bone);
            let next = if fraction >= 1.0 {
                input
            } else {
                local.lerp(input, fraction)
            };
            let base = skeleton
                .parent(bone)
                .map_or(root, |p| scratch.models[p.index()]);
            if !valid_local(next) {
                return false;
            }
            let model = base * next.to_affine3a();
            if !model.is_finite() {
                return false;
            }
            *local = Transform::new(next.translation, next.rotation, next.scale);
            scratch.models[i] = model;
        }
        scratch.frames.clear();
        scratch.wind.clear();
        if self.initialized {
            let prepared = forces.procedural_wind.map(|cfg| cfg.prepare(self.sim_time));
            for &depth in &config.wind_depths {
                let mut wind = forces.constant_wind;
                if let Some(ref field) = prepared {
                    wind += field.sample_depth(depth);
                }
                scratch.wind.push(finite_force(wind));
            }
            for gust in forces.gusts {
                let force = gust.sample(self.sim_time);
                for wind in &mut scratch.wind {
                    *wind = finite_force(*wind + force);
                }
            }
        }
        let tick = Tick {
            sample: Sample {
                skeleton,
                root,
                locals: &self.prev_locals,
                models: &scratch.models,
            },
            config,
            forces,
            wind: &scratch.wind,
            old_root,
            seed: !self.initialized,
        };
        let mut nodes = &mut self.nodes[..];
        for (index, (chain, center)) in config
            .chains()
            .iter()
            .zip(&mut self.prev_center_models)
            .enumerate()
        {
            let (states, rest) = nodes.split_at_mut(chain.nodes.len());
            nodes = rest;
            if !tick.simulate(
                index,
                states,
                center,
                &mut scratch.segments,
                &mut scratch.frames,
                &mut scratch.colliders,
            ) {
                return false;
            }
        }
        self.prev_root = root;
        self.initialized = true;
        true
    }

    fn writeback(
        &mut self,
        skeleton: &Skeleton,
        pose: &mut Pose,
        config: &SpringRigConfig,
        external: &[ExternalSpringCollider],
        debug: &mut impl DebugSink,
    ) {
        let sub = *config.substep();
        let alpha = clamp(self.accumulator / sub.fixed_dt, 0.0, 1.0);
        let scratch = &mut self.scratch;
        let bones = config.active_bones(&scratch.restored_fk);
        // Host colliders can move even on a frame with no fixed ticks. Reproject
        // whenever one is present, but preserve cached directions for invalid input.
        let display_changed = external.iter().any(ExternalSpringCollider::valid)
            || self.prev_root != pose.root()
            || bones
                .iter()
                .any(|&b| self.prev_locals[b.index()] != pose.local(b));
        // Freeze all upstream references before any chain can move a collider or center.
        for &b in bones {
            scratch.models[b.index()] = pose.model_lazy(skeleton, b);
        }
        scratch.frames.clear();
        let sample = Sample {
            skeleton,
            root: pose.root(),
            locals: pose.locals(),
            models: &scratch.models,
        };
        // Frame slots are assigned in build order, independently of DFS writeback.
        for (plan, chain) in config.plans.iter().zip(config.chains()) {
            if scratch
                .frames
                .get(plan.frame, &sample, chain.sim_space)
                .is_none()
            {
                self.discard_samples();
                return;
            }
        }
        for tree in &config.writeback {
            let index = tree.chain;
            let chain = &config.chains()[index];
            let plan = &config.plans[index];
            let states = &self.nodes[tree.state_start..][..chain.nodes.len()];
            let Frame { frame, to_sim } = scratch.frames.entries[plan.frame];
            // Within a tree the tick already used each solved parent. Across trees
            // a moved root parent invalidates every cached direction below it.
            let changed = display_changed
                || skeleton
                    .parent(tree.bone)
                    .is_some_and(|p| pose.model_lazy(skeleton, p) != scratch.models[p.index()]);
            let solved_chain = !sub.interpolate_output
                && !changed
                && tree
                    .nodes
                    .iter()
                    .all(|&i| states[i].solved_direction != Vec3::ZERO);
            let draw = debug.is_enabled();
            let attached: &[_] = if solved_chain && !draw {
                &[]
            } else {
                scratch
                    .frames
                    .select(config, index, &scratch.models, &mut scratch.colliders);
                &scratch.colliders
            };
            if draw && tree.nodes[0] == 0 {
                for c in attached {
                    c.collider.draw(frame, debug);
                }
            }
            let colliders = Colliders {
                attached,
                external,
                to_sim: (chain.sim_space != SimSpace::World).then_some(&to_sim),
            };
            for &i in &tree.nodes {
                let node = &chain.nodes[i];
                let state = &states[i];
                let Some(b) = node.bone else {
                    continue;
                };
                let parent = skeleton.parent(b);
                let upstream = parent.map_or(pose.root(), |p| scratch.models[p.index()]);
                let animated_local = pose.local(b);
                let mut local = animated_local;
                if chain.target_pose == TargetPoseSource::InitialRestPose {
                    local.rotation = skeleton.rest_local(b).rotation;
                }
                let parent_model = parent.map_or(pose.root(), |p| pose.model_lazy(skeleton, p));
                let mut seg = Segment::new(
                    to_sim * upstream,
                    local,
                    animated_local,
                    node.local_child_offset,
                );
                if parent_model != upstream {
                    seg.set_parent(to_sim * parent_model);
                }
                let mut solved_sample = !changed && state.solved_direction != Vec3::ZERO;
                let mut tip = state.curr_pos;
                if sub.interpolate_output {
                    tip = seg.animated_tip
                        + vec3_lerp(state.prev_pose_offset, state.last_pose_offset, alpha);
                    // Alpha zero displays the previous offset. Even equal offsets
                    // can lose precision or belong to a different parent frame.
                    solved_sample = solved_sample
                        && (alpha == 1.0 || state.prev_pose_offset == state.last_pose_offset)
                        && tip == state.curr_pos
                        && parent_model == upstream
                        && node.limit.is_none()
                        && !chain.collide_rods
                        && seg.direction(tip) == state.solved_direction
                        && seg.endpoint(state.solved_direction) == tip
                        && attached.iter().all(|c| c.excludes(tip, node.hit_radius));
                }
                if !solved_sample {
                    let parent_hit = node
                        .parent_node
                        .map_or(node.hit_radius, |p| chain.nodes[p].hit_radius);
                    tip = seg.lock(
                        tip,
                        node,
                        parent_hit,
                        chain.collide_rods,
                        skeleton,
                        &colliders,
                        true,
                    );
                } else {
                    // At the solved sample, a second contact pass can perturb the
                    // solution, especially for a non-uniformly scaled parent.
                    seg.solved_rotation = seg.rotation(state.solved_direction);
                }
                if node.child_count <= 1 && seg.length > EPS && seg.inverse_parent.is_some() {
                    local.rotation = seg.solved_rotation;
                    pose.set_local_and_model_inline(
                        skeleton,
                        b,
                        local,
                        parent_model * local.to_affine3a(),
                    );
                } else {
                    // A branch point or degenerate segment may still have a dirty parent path.
                    pose.model_lazy(skeleton, b);
                }
                if draw && debug.is_enabled() {
                    let end = frame.transform_point3(tip);
                    debug.draw_line(frame.transform_point3(seg.joint), end, [0.1, 0.9, 0.5, 1.0]);
                    if !debug.is_enabled() {
                        continue;
                    }
                    let velocity = mat3a_mul_vec3(frame.matrix3, state.curr_pos - state.prev_pos)
                        / sub.fixed_dt;
                    debug.draw_line(end, end + velocity * 0.05, [0.1, 0.5, 1.0, 1.0]);
                }
            }
            let refresh = if config.needs_skeleton {
                scratch.restored_refresh[index]
            } else {
                plan.needs_post_subtree_refresh
            };
            if refresh {
                pose.refresh_subtree(skeleton, tree.bone);
            }
        }
    }
}

/// Advance once per display frame. Supply fresh animation locals on each call.
/// Excess whole ticks are dropped after a stall. A zero delta still writes the pose.
/// Negative or non-finite `dt` in seconds, incompatible layouts and non-finite root
/// transforms skip the step.
/// Spring subtrees are synchronized on return. Unrelated branches may remain dirty.
#[doc(alias = "spring-bone")]
pub fn step_spring_bones(
    skeleton: &Skeleton,
    pose: &mut Pose,
    config: &SpringRigConfig,
    state: &mut SpringRigState,
    forces: &ExternalForceInput<'_>,
    dt: f32,
    debug: &mut impl DebugSink,
) {
    step_spring_bones_for_frame(skeleton, pose, config, state, forces, dt, None, debug);
}

/// With an explicit display ID, repeated visits write the pose without advancing
/// physics. `None` always steps. Supply the upstream pose for each visit.
#[allow(clippy::too_many_arguments)]
pub fn step_spring_bones_for_frame(
    skeleton: &Skeleton,
    pose: &mut Pose,
    config: &SpringRigConfig,
    state: &mut SpringRigState,
    forces: &ExternalForceInput<'_>,
    dt: f32,
    display_frame_id: Option<u64>,
    debug: &mut impl DebugSink,
) {
    if !dt.is_finite()
        || dt < 0.0
        || config.chains().is_empty()
        || !pose.root().is_finite()
        || pose.len() != skeleton.len()
        || !state.matches(skeleton, config)
    {
        return;
    }
    if !state.scratch.attach(skeleton, config) {
        return;
    }
    if display_frame_id.is_some()
        && state.last_display_frame_id == display_frame_id
        && state.initialized
    {
        state.writeback(skeleton, pose, config, forces.external_colliders, debug);
        return;
    }
    if state.initialized
        && (teleport(config.chains(), state.prev_frame_root, pose.root())
            || !Vec3::from(pose.root().translation - state.prev_root.translation).is_finite())
    {
        state.notify_teleport(pose.root());
    }
    if !state.initialized {
        state.prev_root = pose.root();
        if !state.tick(skeleton, pose, config, forces, 1.0) {
            state.discard_samples();
            return;
        }
    }
    let sub = *config.substep();
    let steps = if f64::from(dt) >= (1u64 << 24) as f64 * f64::from(sub.fixed_dt) {
        // Past the last consecutive f32 integer, reduce before adding phase.
        // The quotient can exceed f32::MAX even for a finite display step.
        let fixed = f64::from(sub.fixed_dt);
        let phase = f64::from(dt) % fixed + f64::from(state.accumulator);
        let remainder = (phase % fixed) as f32;
        state.accumulator = if remainder < sub.fixed_dt {
            remainder
        } else {
            0.0
        };
        let count = (f64::from(dt) / fixed) as u32;
        count
            .saturating_add(u32::from(phase >= fixed))
            .min(sub.max_substeps)
    } else {
        let elapsed = state.accumulator + dt;
        let ticks = elapsed / sub.fixed_dt;
        let mut whole = floor(ticks);
        // Round up only within the precision of the elapsed frame duration.
        if whole + 1.0 - ticks <= (ticks * f32::EPSILON).min(0.001) {
            whole += 1.0;
        }
        let remainder = (ticks - whole) * sub.fixed_dt;
        state.accumulator = if (0.0..sub.fixed_dt).contains(&remainder) {
            remainder
        } else {
            0.0
        };
        (whole as u32).min(sub.max_substeps)
    };
    for remaining in (1..=steps).rev() {
        let fraction = sub.fixed_dt / (remaining as f32 * sub.fixed_dt + state.accumulator);
        if !state.tick(skeleton, pose, config, forces, fraction) {
            state.discard_samples();
            return;
        }
        state.sim_ticks = state.sim_ticks.saturating_add(1);
        state.sim_time = tick_time(state.sim_ticks, sub.fixed_dt);
    }
    state.prev_frame_root = pose.root();
    state.last_display_frame_id = display_frame_id;
    if !forces.external_colliders.is_empty() && debug.is_enabled() {
        for external in forces.external_colliders {
            if let Some(shape) = external.resolve(None) {
                shape.draw(Affine3A::IDENTITY, debug);
            }
        }
    }
    state.writeback(skeleton, pose, config, forces.external_colliders, debug);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spring_bone::{ColliderShape, ProceduralWindConfig, SpringColliderConfig};
    use crate::{JointLimit, NoopDebugSink, Radians, SkeletonBuilder};
    use core::f32::consts::PI;

    const DT: f32 = 1.0 / 60.0;
    const HEAD: BoneId = BoneId(0);
    const HAIR: BoneId = BoneId(1);
    const PIN: BoneId = BoneId(2);
    const LEG: BoneId = BoneId(3);

    fn skeleton(parent: Transform, local: Transform) -> Skeleton {
        let mut b = SkeletonBuilder::new(Default::default());
        b.add_bone(None, parent);
        b.add_bone(Some(0), local);
        b.add_bone(Some(1), Transform::from_translation(Vec3::Y));
        b.add_bone(Some(0), Transform::from_translation(Vec3::NEG_Y));
        b.build().unwrap().0
    }
    fn simple() -> Skeleton {
        skeleton(Transform::IDENTITY, Transform::IDENTITY)
    }
    fn chain() -> SpringChainConfig {
        SpringChainConfig::new([SpringNodeConfig::new(HAIR, None, Vec3::Y)])
    }
    fn rig(sk: &Skeleton, chain: SpringChainConfig) -> SpringRigConfig {
        let mut b = SpringRigBuilder::new(sk);
        b.substep.interpolate_output = false;
        b.add_chain(chain);
        b.build().unwrap()
    }
    fn step(
        sk: &Skeleton,
        cfg: &SpringRigConfig,
        s: &mut SpringRigState,
        p: &mut Pose,
        dt: f32,
        wind: Vec3,
    ) -> Vec3 {
        let f = ExternalForceInput {
            constant_wind: wind,
            ..Default::default()
        };
        step_spring_bones(sk, p, cfg, s, &f, dt, &mut NoopDebugSink);
        p.model_if_synced(PIN)
            .expect("accessory refreshed")
            .translation
            .into()
    }
    fn close(a: Vec3, b: Vec3) {
        assert!(vec3_length(a - b) < 1e-4, "{a:?} vs {b:?}");
    }

    #[cfg(feature = "serde")]
    #[test]
    fn snapshots_reject_unknown_fields_before_attaching() {
        use serde::{
            Deserialize,
            de::value::{Error, MapDeserializer},
        };
        let unknown = || MapDeserializer::<_, Error>::new([("unexpected", 0_u32)].into_iter());
        for error in [
            SpringRigConfig::deserialize(unknown()).unwrap_err(),
            SpringRigState::deserialize(unknown()).unwrap_err(),
        ] {
            assert!(alloc::format!("{error}").contains("unknown field"));
        }
    }

    #[test]
    fn cached_capsule_bounds_include_exact_and_rounded_tail() {
        let head = Vec3::X * 1024.0;
        let tail = -Vec3::X / 32768.0;
        let c = CachedCollider::new(ResolvedCollider {
            shape: ColliderShape::Capsule {
                head,
                tail,
                radius: 1e-5,
                inside: false,
            },
        });
        for p in [tail, head + (tail - head)] {
            assert!(!c.excludes(p, 0.0));
        }
        assert_ne!(c.resolve_point(tail, 0.0, Vec3::Y), tail);
    }

    #[test]
    fn distance_projection_cannot_move_a_root_outside_its_cone() {
        let sk = simple();
        let mut c = chain();
        c.nodes[0].limit = JointLimit::Cone {
            max_angle: Radians::ZERO,
            local_frame: Quat::IDENTITY,
        };
        c.nodes.push(SpringNodeConfig::new(LEG, None, Vec3::X));
        c.constraints.push(XpbdDistanceConstraintConfig {
            node_a: 0,
            node_b: 1,
            rest_length: 0.5,
            compliance: 0.,
        });
        let cfg = rig(&sk, c);
        let mut state = SpringRigState::new(&cfg);
        step(
            &sk,
            &cfg,
            &mut state,
            &mut Pose::from_rest(&sk),
            DT,
            Vec3::ZERO,
        );
        close(state.nodes[0].curr_pos, Vec3::Y);
        close(state.nodes[0].solved_direction, Vec3::Y);
    }

    #[test]
    fn singular_reference_skips_then_reseeds_simulation_and_rollback() {
        let sk = simple();
        let mut c = chain();
        c.sim_space = root_space();
        let cfg = rig(&sk, c);
        let mut state = SpringRigState::new(&cfg);
        let mut singular = Pose::from_rest(&sk);
        singular.set_root(Affine3A::from_scale(Vec3::new(1., 0., 1.)));
        let before = singular.locals().to_vec();
        step_spring_bones(
            &sk,
            &mut singular,
            &cfg,
            &mut state,
            &ExternalForceInput::default(),
            DT,
            &mut NoopDebugSink,
        );
        assert!(!state.initialized);
        assert_eq!(state.sim_ticks, 0);
        assert_eq!(singular.locals(), before);
        let mut valid = Pose::from_rest(&sk);
        step(&sk, &cfg, &mut state, &mut valid, DT, Vec3::ZERO);
        assert!(state.initialized);
        state.compensate_rollback_shift(&sk, &cfg, &singular, &valid, 1.);
        assert!(!state.initialized);
        assert_eq!(state.sim_ticks, 1);
        assert!(frame_shift(valid.root(), singular.root()).is_none());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn snapshot_checks_stored_local_norm_padding_and_tick_bound() {
        let state = SpringRigState::new(&rig(&simple(), chain()));
        let snapshot = || StateData {
            sim_ticks: 0,
            sim_time: 0.,
            accumulator: 0.,
            last_display_frame_id: None,
            prev_root: state.prev_root,
            prev_frame_root: state.prev_frame_root,
            prev_center_models: state.prev_center_models.clone(),
            nodes: state.nodes.clone(),
            initialized: false,
            prev_locals: state.prev_locals.clone(),
            layout: state.layout,
        };
        assert!(SpringRigState::try_from(snapshot()).is_ok());
        for invalid in 0..4 {
            let mut s = snapshot();
            match invalid {
                0 => s.prev_locals[0].rotation.w = 2.,
                1 => s.prev_locals[0]._pad0 = f32::NAN,
                2 => s.prev_locals[0]._pad1 = 1.,
                _ => s.layout.fixed_dt = f32::MAX,
            }
            assert!(SpringRigState::try_from(s).is_err());
        }
    }

    #[test]
    fn clock_keeps_finite_phase_and_capped_steps_at_extremes() {
        let max_dt = f32::MAX / (u64::MAX as f32);
        assert!(valid_fixed_dt(max_dt));
        assert!((max_dt * max_dt).is_finite());
        assert!(tick_time(u64::MAX, max_dt).is_finite());
        let sk = simple();
        let cfg = rig(&sk, chain());
        let mut state = SpringRigState::new(&cfg);
        state.accumulator = 0.25 * DT;
        let phase = ((f64::from(f32::MAX) % f64::from(DT) + f64::from(state.accumulator))
            % f64::from(DT)) as f32;
        step(
            &sk,
            &cfg,
            &mut state,
            &mut Pose::from_rest(&sk),
            f32::MAX,
            Vec3::ZERO,
        );
        assert_eq!(state.sim_ticks, u64::from(cfg.substep().max_substeps));
        assert_eq!(state.accumulator, phase);
    }

    #[test]
    fn one_iteration_enforces_zero_cones_in_each_solved_parent_frame() {
        for count in [2, 3] {
            let mut builder = SkeletonBuilder::new(Default::default());
            builder.add_bone(None, Transform::IDENTITY);
            let mut nodes = alloc::vec![SpringNodeConfig::new(HEAD, None, Vec3::Y)];
            nodes[0].gravity_dir = Vec3::X;
            nodes[0].gravity_accel = 3600.;
            for i in 1..count {
                builder.add_bone(Some(i - 1), Transform::from_translation(Vec3::Y));
                let mut node = SpringNodeConfig::new(BoneId(i), Some(usize::from(i - 1)), Vec3::Y);
                node.limit = JointLimit::Cone {
                    max_angle: Radians(0.),
                    local_frame: Quat::IDENTITY,
                };
                nodes.push(node);
            }
            let sk = builder.build().unwrap().0;
            let mut b = SpringRigBuilder::new(&sk);
            b.substep.fixed_dt = DT;
            b.substep.constraint_iterations = 1;
            b.substep.interpolate_output = false;
            b.substep.max_angular_speed = None;
            b.add_chain(SpringChainConfig::new(nodes));
            let cfg = b.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let mut pose = Pose::from_rest(&sk);
            step_spring_bones(
                &sk,
                &mut pose,
                &cfg,
                &mut state,
                &ExternalForceInput::default(),
                DT,
                &mut NoopDebugSink,
            );
            let direction = vec3_normalize(Vec3::X + Vec3::Y);
            close(state.nodes[0].solved_direction, direction);
            for i in 1..count {
                let node = &state.nodes[usize::from(i)];
                close(node.solved_direction, Vec3::Y);
                close(node.curr_pos, direction * f32::from(i + 1));
                close(
                    pose.model_if_synced(BoneId(i))
                        .unwrap()
                        .transform_point3(Vec3::Y),
                    node.curr_pos,
                );
            }
        }
    }

    #[test]
    fn world_child_fk_clears_sphere_after_parent_chain_rotates() {
        let sk = simple();
        let center = Vec3::new(0.84, 1.4, 0.0);
        for reverse in [false, true] {
            let mut b = SpringRigBuilder::new(&sk);
            b.substep.interpolate_output = false;
            b.substep.max_angular_speed = None;
            b.add_collider(SpringColliderConfig {
                bone: HEAD,
                shape: ColliderShape::Sphere {
                    offset: center,
                    radius: 0.69,
                    inside: false,
                },
            });
            let mut parent = chain();
            parent.collider_indices = Some(Box::new([]));
            parent.nodes[0].gravity_dir = Vec3::X;
            parent.nodes[0].gravity_accel = 3600.0;
            let child = SpringChainConfig::new([SpringNodeConfig::new(PIN, None, Vec3::Y)]);
            for chain in if reverse {
                [child, parent]
            } else {
                [parent, child]
            } {
                b.add_chain(chain);
            }
            let cfg = b.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let mut pose = Pose::from_rest(&sk);
            step(&sk, &cfg, &mut state, &mut pose, DT, Vec3::ZERO);
            let model = pose.model_if_synced(PIN).unwrap();
            assert!(model.translation.x > 0.7);
            let tail = model.transform_point3(Vec3::Y);
            assert!(vec3_length(tail - center) >= 0.69 - 2e-6, "{tail:?}");
        }
    }

    #[test]
    fn mismatch_is_atomic_and_reset_retains_attachment_capacity() {
        let sk = simple();
        let mut s = SpringRigState::new(&rig(&sk, chain()));
        let other = SpringRigState::new(&scratch_fixture(&sk));
        let before = s.clone();
        assert!(!s.try_copy_from(&other));
        assert_eq!(s, before);
        s.scratch.restored_fk.push(HEAD);
        s.scratch.restored_refresh.push(true);
        let buffers = (
            s.scratch.restored_fk.as_ptr(),
            s.scratch.restored_refresh.as_ptr(),
        );
        s.reset();
        assert!(s.scratch.restored_fk.is_empty() && s.scratch.restored_refresh.is_empty());
        assert_eq!(
            buffers,
            (
                s.scratch.restored_fk.as_ptr(),
                s.scratch.restored_refresh.as_ptr()
            )
        );
    }

    #[test]
    #[should_panic(expected = "mismatched spring rig layout")]
    fn mismatched_restore_panics() {
        let sk = simple();
        SpringRigState::new(&rig(&sk, chain()))
            .copy_from(&SpringRigState::new(&scratch_fixture(&sk)));
    }

    #[test]
    fn extreme_local_correction_and_invalid_seed_never_poison_history() {
        let sk = simple();
        let cfg = rig(&sk, chain());
        let mut state = SpringRigState::new(&cfg);
        let at = |x| {
            let mut p = Pose::from_rest(&sk);
            p.set_local_translation(&sk, HEAD, Vec3::X * x);
            p
        };
        let seed = |state: &mut SpringRigState, mut pose: Pose| {
            step_spring_bones(
                &sk,
                &mut pose,
                &cfg,
                state,
                &ExternalForceInput::default(),
                0.0,
                &mut NoopDebugSink,
            )
        };
        seed(&mut state, at(f32::NAN));
        assert!(!state.initialized && state.prev_locals[0].is_finite());
        let mut overflow = at(f32::MAX);
        overflow.set_local_translation(&sk, HAIR, Vec3::X * f32::MAX);
        seed(&mut state, overflow);
        assert!(!state.initialized && state.nodes[0].finite());
        seed(&mut state, at(-1.5e38));
        state.compensate_rollback_shift(&sk, &cfg, &at(-2e38), &at(2e38), 1.0);
        assert!(state.initialized && state.prev_locals[0].translation.x > 2.4e38);
        state.compensate_rollback_shift(&sk, &cfg, &at(-2e38), &at(2e38), 1.0);
        assert!(!state.initialized && state.prev_locals[0].is_finite());
        seed(&mut state, at(0.0));
        assert!(state.initialized && state.nodes[0].finite());
        state.nodes[0].curr_pos.x = f32::MAX;
        let mut corrected = at(0.0);
        corrected.set_root(Affine3A::from_translation(Vec3::X * 2e38));
        state.compensate_rollback_shift(&sk, &cfg, &at(0.0), &corrected, 1.0);
        assert!(!state.initialized && state.nodes[0].finite());
    }

    #[test]
    fn rollback_scale_ratio_can_overflow_while_the_result_fits() {
        let sk = simple();
        let cfg = rig(&sk, chain());
        let mut state = SpringRigState::new(&cfg);
        let scaled = |scale| {
            let mut p = Pose::from_rest(&sk);
            let mut t = p.local(HAIR);
            t.scale = scale;
            p.set_local(&sk, HAIR, t);
            p
        };
        let mut pose = scaled(Vec3::new(0.25, 1., 1.));
        step(&sk, &cfg, &mut state, &mut pose, DT, Vec3::ZERO);
        let pred = scaled(Vec3::new(0.5, 0., 1.));
        let corrected = scaled(Vec3::new(f32::MAX, 2., 1.));
        state.compensate_rollback_shift(&sk, &cfg, &pred, &corrected, 1.);
        assert!(state.initialized);
        assert_eq!(
            state.prev_locals[HAIR.index()].scale,
            Vec3::new(f32::MAX * 0.5, 1., 1.)
        );
    }

    #[test]
    fn angular_speed_cap_resolves_micro_rotations() {
        for max in [0., 5e-5] {
            let sk = simple();
            let mut b = SpringRigBuilder::new(&sk);
            b.substep.interpolate_output = false;
            b.substep.max_angular_speed = Some(max / DT);
            b.add_chain(chain());
            let cfg = b.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let mut pose = Pose::from_rest(&sk);
            let tip = step(&sk, &cfg, &mut state, &mut pose, DT, Vec3::X * 0.36);
            assert!(abs(tip.x - max) < 1e-8, "{tip:?}");
            assert!(abs(state.nodes[0].solved_direction.x - max) < 1e-8);
        }
    }

    #[test]
    fn fixed_boundary_displays_previous_offset_and_ignores_inactive_locals() {
        let sk = simple();
        let mut builder = SpringRigBuilder::new(&sk);
        builder.add_chain(chain());
        let cfg = builder.build().unwrap();
        assert!(cfg.plans[0].needs_post_subtree_refresh);
        let mut state = SpringRigState::new(&cfg);
        let mut pose = Pose::from_rest(&sk);
        pose.set_local_translation(&sk, LEG, Vec3::X);
        let tip = step(&sk, &cfg, &mut state, &mut pose, DT, 200.0 * Vec3::X);
        assert_eq!(tip, Vec3::Y);
        assert!(state.nodes[0].curr_pos.x > 0.01);
        assert!(pose.is_model_dirty(LEG));
        assert_eq!(state.prev_locals[LEG.index()], Transform::IDENTITY);
        let snapshot = state.clone();
        let mut corrected = pose.clone();
        corrected.set_local_translation(&sk, LEG, Vec3::Z);
        state.compensate_rollback_shift(&sk, &cfg, &pose, &corrected, 0.5);
        assert_eq!(state, snapshot);
        let cfg = rig(&sk, chain());
        close(
            step(&sk, &cfg, &mut state, &mut corrected, 0.0, Vec3::ZERO),
            snapshot.nodes[0].curr_pos,
        );
        assert_eq!(state, snapshot);
    }

    #[test]
    fn interleaved_frames_share_shapes_and_preserve_debug_order() {
        #[derive(Default)]
        struct Draws {
            enabled: bool,
            stop_after_one: bool,
            spheres: Vec<f32>,
            lines: usize,
        }
        impl DebugSink for Draws {
            fn is_enabled(&self) -> bool {
                self.enabled && (!self.stop_after_one || self.spheres.is_empty())
            }
            fn draw_line(&mut self, _: Vec3, _: Vec3, _: [f32; 4]) {
                self.lines += 1;
            }
            fn draw_sphere(&mut self, p: Vec3, _: f32, _: [f32; 4]) {
                self.spheres.push(p.x);
            }
            fn draw_capsule(&mut self, _: Vec3, _: Vec3, _: f32, _: [f32; 4]) {
                unreachable!()
            }
            fn draw_cone(&mut self, _: Vec3, _: Vec3, _: Radians, _: f32, _: [f32; 4]) {
                unreachable!()
            }
        }
        let sk = simple();
        let mut builder = SpringRigBuilder::new(&sk);
        for x in [4.0, 8.0] {
            builder.add_collider(SpringColliderConfig {
                bone: HEAD,
                shape: ColliderShape::Sphere {
                    offset: Vec3::X * x,
                    radius: 0.1,
                    inside: false,
                },
            });
        }
        for (bone, space, indices) in [
            (HAIR, root_space(), Some(vec![1, 0])),
            (PIN, SimSpace::World, Some(vec![0])),
            (LEG, root_space(), None),
        ] {
            let mut chain = SpringChainConfig::new([SpringNodeConfig::new(bone, None, Vec3::Y)]);
            chain.sim_space = space;
            chain.collider_indices = indices.map(Vec::into_boxed_slice);
            builder.add_chain(chain);
        }
        let cfg = builder.build().unwrap();
        let mut state = SpringRigState::new(&cfg);
        let mut draws = Draws::default();
        for x in [1.0, 2.0] {
            let mut pose = Pose::from_rest(&sk);
            pose.set_root(Affine3A::from_translation(Vec3::X * x));
            step_spring_bones(
                &sk,
                &mut pose,
                &cfg,
                &mut state,
                &ExternalForceInput::default(),
                DT,
                &mut draws,
            );
            assert_eq!(state.scratch.frames.entries.len(), 2);
            assert_eq!(state.scratch.frames.resolved.iter().flatten().count(), 3);
            if !draws.enabled {
                assert!(draws.spheres.is_empty());
                assert_eq!(draws.lines, 0);
                draws.enabled = true;
            }
        }
        assert_eq!(draws.spheres, [10.0, 6.0, 6.0, 6.0, 10.0]);
        assert_eq!(draws.lines, 6);
        draws.spheres.clear();
        draws.stop_after_one = true;
        step_spring_bones(
            &sk,
            &mut Pose::from_rest(&sk),
            &cfg,
            &mut state,
            &ExternalForceInput::default(),
            DT,
            &mut draws,
        );
        assert_eq!((draws.spheres.len(), draws.lines), (1, 6));
    }

    #[test]
    fn cached_capsule_matches_exact_projection_at_extreme_scales() {
        for scale in [0.0, EPS, 1.0, 1e9, 1e20] {
            let collider = ResolvedCollider {
                shape: ColliderShape::Capsule {
                    head: Vec3::X * scale,
                    tail: Vec3::new(1.0, 1.0, 0.0),
                    radius: 0.25,
                    inside: false,
                },
            };
            let cached = CachedCollider::new(collider);
            for p in [
                Vec3::ZERO,
                Vec3::X * scale,
                Vec3::Y,
                Vec3::Z * 0.3,
                Vec3::Z * 1e20,
            ] {
                assert_eq!(
                    cached.resolve_point(p, 0.05, Vec3::Z),
                    collider.resolve_point(p, 0.05, Vec3::Z)
                );
            }
        }
    }

    #[test]
    fn feasible_plane_and_unit_length_survive_default_interpolated_writeback() {
        let sk = simple();
        let mut b = SpringRigBuilder::new(&sk);
        b.add_chain(chain());
        b.add_collider(SpringColliderConfig {
            bone: HEAD,
            shape: ColliderShape::HalfSpacePlane {
                offset: Vec3::X * 0.8,
                normal: Vec3::X,
            },
        });
        let cfg = b.build().unwrap();
        let mut state = SpringRigState::new(&cfg);
        let tip = step(
            &sk,
            &cfg,
            &mut state,
            &mut Pose::from_rest(&sk),
            DT,
            Vec3::ZERO,
        );
        for p in [tip, state.nodes[0].curr_pos] {
            assert!(p.x >= 0.8 - 1e-3);
            assert!(abs(vec3_length(p) - 1.0) < 1e-3);
            close(p, Vec3::new(0.8, 0.6, 0.0));
        }
    }

    #[test]
    fn mirrored_local_and_parent_follow_force_and_refresh_accessories() {
        let mirror = Transform::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        for parent in [mirror, Transform::IDENTITY] {
            for local in [mirror, Transform::IDENTITY] {
                let sk = skeleton(parent, local);
                let cfg = rig(&sk, chain());
                let mut state = SpringRigState::new(&cfg);
                for _ in 0..6 {
                    let tip = step(
                        &sk,
                        &cfg,
                        &mut state,
                        &mut Pose::from_rest(&sk),
                        DT,
                        Vec3::X * 3.0,
                    );
                    assert!(tip.x > 0.0);
                    close(tip, state.nodes[0].curr_pos);
                }
            }
        }
    }

    #[test]
    fn sheared_multi_joint_chain_locks_in_each_parent_space() {
        let sk = skeleton(
            Transform::from_scale(Vec3::new(-2.0, 0.7, 1.2)),
            Transform::new(
                Vec3::X,
                quat_from_axis_angle(Vec3::Z, 0.7),
                Vec3::new(1.0, 1.4, 1.0),
            ),
        );
        let mut c = chain();
        c.nodes.push(SpringNodeConfig::new(PIN, Some(0), Vec3::X));
        let cfg = rig(&sk, c);
        let mut state = SpringRigState::new(&cfg);
        for _ in 0..30 {
            let mut p = Pose::from_rest(&sk);
            let first = step(&sk, &cfg, &mut state, &mut p, DT, Vec3::new(1.0, 3.0, 4.0));
            close(first, state.nodes[0].curr_pos);
            let second = p.model_if_synced(PIN).unwrap().transform_point3(Vec3::X);
            close(second, state.nodes[1].curr_pos);
            let m = p.model_if_synced(HAIR).unwrap();
            assert!(
                abs(vec3_length(mat3a_mul_vec3(
                    try_invert_affine(m).unwrap().matrix3,
                    second - first
                )) - 1.0)
                    < 1e-4
            );
        }
    }

    #[test]
    fn center_flick_and_teleport_keep_hair_outside_head() {
        let sk = simple();
        let mut c = chain();
        c.sim_space = SimSpace::CenterBone {
            bone: HEAD,
            reflect_root_motion: false,
        };
        c.nodes[0].limit = JointLimit::Cone {
            max_angle: Radians(1.0),
            local_frame: Quat::IDENTITY,
        };
        c.nodes[0].hit_radius = 0.1;
        let mut b = SpringRigBuilder::new(&sk);
        b.add_chain(c);
        b.add_collider(SpringColliderConfig {
            bone: HEAD,
            shape: ColliderShape::Sphere {
                offset: Vec3::X * 0.55,
                radius: 0.55,
                inside: false,
            },
        });
        let cfg = b.build().unwrap();
        let mut state = SpringRigState::new(&cfg);
        for i in 0..45 {
            let mut p = Pose::from_rest(&sk);
            if i >= 10 {
                p.set_root(Affine3A::from_translation(Vec3::X * 100.0));
            }
            if i % 2 == 1 {
                p.set_local_rotation(&sk, HEAD, quat_from_axis_angle(Vec3::Z, PI));
            }
            let tip = step(&sk, &cfg, &mut state, &mut p, DT, Vec3::X * 50.0);
            let head = p.model_if_synced(HEAD).unwrap();
            let local = try_invert_affine(head).unwrap().transform_point3(tip);
            assert!(abs(vec3_length(local) - 1.0) < 1e-4);
            assert!(vec3_length(local - Vec3::X * 0.55) >= 0.65 - 1e-3);
            assert!(local.y > 0.0);
        }
    }

    #[test]
    fn teleport_uses_display_motion_and_speed_limit_caps_a_single_step() {
        let sk = simple();
        let mut c = chain();
        c.sim_space = SimSpace::CharacterRoot {
            teleport_distance: 2.0,
            teleport_angle: Radians(2.0),
            move_scale: Vec3::ONE,
        };
        let cfg = rig(&sk, c);
        let mut state = SpringRigState::new(&cfg);
        let tip = step(
            &sk,
            &cfg,
            &mut state,
            &mut Pose::from_rest(&sk),
            DT,
            Vec3::X * 1e6,
        );
        assert!(abs(vec3_angle_between(tip, Vec3::Y) - 12.0 * DT) < 1e-5);
        assert_eq!(angle(Quat::from_xyzw(0.0, 0.0, 0.0, -1.0)), 0.0);
        let mut pose = Pose::from_rest(&sk);
        pose.set_root(Affine3A::from_translation(100.0 * Vec3::X));
        let end = step(&sk, &cfg, &mut state, &mut pose, DT * 0.5, Vec3::ZERO);
        close(end, Vec3::new(100.0, 1.0, 0.0));
        assert_eq!(state.nodes[0].curr_pos, state.nodes[0].prev_pos);
        assert_eq!(state.sim_time, DT);
    }

    #[test]
    fn sync_bone_kick_filters_displacement_by_axis() {
        let sk = simple();
        let mut c = chain();
        c.sync_bones.push(SyncBoneConfig {
            source_bone: LEG,
            target_nodes: Box::new([(0, Vec3::X * 0.5)]),
        });
        let cfg = rig(&sk, c);
        let mut state = SpringRigState::new(&cfg);
        let mut p = Pose::from_rest(&sk);
        p.set_local_translation(&sk, LEG, Vec3::new(0.25, 2.0, 3.0));
        let tip = step(&sk, &cfg, &mut state, &mut p, DT, Vec3::ZERO);
        close(tip, vec3_normalize(Vec3::new(0.125, 1.0, 0.0)));
    }

    #[test]
    fn rollback_rebases_both_samples_and_offsets_without_advancing_clocks() {
        let sk = simple();
        for space in [
            SimSpace::World,
            SimSpace::CharacterRoot {
                teleport_distance: 2.0,
                teleport_angle: Radians(1.0),
                move_scale: Vec3::ONE,
            },
            SimSpace::CenterBone {
                bone: HEAD,
                reflect_root_motion: true,
            },
        ] {
            let mut c = chain();
            c.sim_space = space;
            let cfg = rig(&sk, c);
            let mut s = SpringRigState::new(&cfg);
            let mut old = Pose::from_rest(&sk);
            old.set_root(Affine3A::from_translation(Vec3::Z));
            step(&sk, &cfg, &mut s, &mut old, DT * 2.5, Vec3::X * 40.0);
            let before = s.clone();
            let mut new = Pose::from_rest(&sk);
            new.set_root(Affine3A::from_rotation_translation(
                quat_from_axis_angle(Vec3::Z, 0.7),
                Vec3::X * 12.0,
            ));
            new.set_local_rotation(&sk, HEAD, quat_from_axis_angle(Vec3::X, 1.0));
            s.compensate_rollback_shift(&sk, &cfg, &old, &new, 1.0);
            let delta = if space == SimSpace::World {
                new.root() * try_invert_affine(old.root()).unwrap()
            } else {
                Affine3A::IDENTITY
            };
            let a = before.nodes[0];
            let b = s.nodes[0];
            close(b.curr_pos, delta.transform_point3(a.curr_pos));
            close(b.prev_pos, delta.transform_point3(a.prev_pos));
            close(
                b.curr_pos - b.prev_pos,
                mat3a_mul_vec3(delta.matrix3, a.curr_pos - a.prev_pos),
            );
            close(
                b.last_pose_offset,
                mat3a_mul_vec3(delta.matrix3, a.last_pose_offset),
            );
            close(
                b.prev_pose_offset,
                mat3a_mul_vec3(delta.matrix3, a.prev_pose_offset),
            );
            assert_eq!(
                (s.sim_time, s.accumulator, s.last_display_frame_id),
                (
                    before.sim_time,
                    before.accumulator,
                    before.last_display_frame_id
                )
            );
            assert_eq!((s.prev_root, s.prev_frame_root), (new.root(), new.root()));
            if matches!(space, SimSpace::CenterBone { .. }) {
                assert_eq!(s.prev_center_models[0], new.model_lazy(&sk, HEAD));
            }
            let mut partial = before.clone();
            let corrected = Affine3A::from_translation(Vec3::Z + Vec3::X * 0.4);
            let mut shifted = Pose::from_rest(&sk);
            shifted.set_root(corrected);
            partial.compensate_rollback_shift(&sk, &cfg, &old, &shifted, 0.25);
            let new_anchor = if space == SimSpace::World {
                Vec3::from(corrected.translation) + Vec3::Y
            } else {
                Vec3::Y
            };
            close(
                new_anchor + partial.nodes[0].last_pose_offset,
                partial.nodes[0].curr_pos,
            );
            close(
                partial.nodes[0].last_pose_offset,
                a.last_pose_offset - Vec3::X * 0.3,
            );
            s.nodes[0].prev_pos = s.nodes[0].curr_pos;
            s.compensate_rollback_shift(&sk, &cfg, &new, &old, 0.4);
            assert_eq!(s.nodes[0].curr_pos, s.nodes[0].prev_pos);
        }
    }

    #[test]
    fn fixed_ticks_match_at_60_and_120_display_hz_and_snapshot_replays_exactly() {
        let sk = simple();
        let cfg = rig(&sk, chain());
        let mut full = SpringRigState::new(&cfg);
        let mut half = full.clone();
        let mut snapshot = SpringRigState::new(&cfg);
        let wind = ProceduralWindConfig {
            random_force: 4.0,
            sway_force: 3.0,
            seed: 71,
            direction_cone_half_angle: Radians(0.4),
            ..Default::default()
        };
        let run = |s: &mut SpringRigState, i: usize, dt| {
            let mut p = Pose::from_rest(&sk);
            p.set_root(Affine3A::from_translation(Vec3::Y * (i as f32 * 0.001)));
            p.set_local_rotation(&sk, HEAD, quat_from_axis_angle(Vec3::Y, i as f32 * 0.01));
            let input = ExternalForceInput {
                procedural_wind: Some(&wind),
                ..Default::default()
            };
            step_spring_bones(&sk, &mut p, &cfg, s, &input, dt, &mut NoopDebugSink);
            p.local(HAIR).rotation.to_array().map(f32::to_bits)
        };
        run(&mut full, 0, 0.0);
        run(&mut half, 0, 0.0);
        let mut history = Vec::new();
        for i in 1..=60 {
            history.push(run(&mut full, i * 2, DT));
            run(&mut half, i * 2 - 1, DT * 0.5);
            assert_eq!(run(&mut half, i * 2, DT * 0.5), history[i - 1]);
            assert_eq!(full.nodes, half.nodes);
            if i == 20 {
                snapshot.copy_from(&full);
            }
        }
        let ptr = half.nodes.as_ptr();
        half.copy_from(&snapshot);
        assert_eq!(ptr, half.nodes.as_ptr());
        for i in 21..=60 {
            assert_eq!(run(&mut half, i * 2, DT), history[i - 1]);
        }
        assert_eq!(full, half);
        half.reset();
        assert_eq!(half, SpringRigState::new(&cfg));
    }

    #[test]
    fn vrm_drag_and_gravity_rescale_across_fixed_rates() {
        let sk = simple();
        let make = |dt| {
            let node = SpringNodeConfig::from_vrm_1_0(HAIR, Vec3::Y, 0.05, 0.1, Vec3::X, 0.01, dt);
            let mut b = SpringRigBuilder::new(&sk);
            b.substep.fixed_dt = dt;
            b.substep.interpolate_output = false;
            b.add_chain(SpringChainConfig::new([node]));
            b.build().unwrap()
        };
        let a = make(DT);
        let b = make(DT * 0.5);
        let drag = b.chains()[0].nodes[0].drag;
        assert!(abs((1.0 - drag) * (1.0 - drag) - 0.95) < 1e-6);
        let mut sa = SpringRigState::new(&a);
        let mut sb = SpringRigState::new(&b);
        for _ in 0..60 {
            let x = step(&sk, &a, &mut sa, &mut Pose::from_rest(&sk), DT, Vec3::ZERO);
            let y = step(&sk, &b, &mut sb, &mut Pose::from_rest(&sk), DT, Vec3::ZERO);
            assert!(vec3_length(x - y) < 0.003, "{x:?} vs {y:?}");
        }
    }

    #[test]
    fn sphere_center_contact_survives_length_lock_and_interpolation() {
        let sk = simple();
        let mut b = SpringRigBuilder::new(&sk);
        let mut c = chain();
        c.nodes[0].hit_radius = 0.1;
        b.add_chain(c);
        b.add_collider(SpringColliderConfig {
            bone: HEAD,
            shape: ColliderShape::Sphere {
                offset: Vec3::Y,
                radius: 0.2,
                inside: false,
            },
        });
        let cfg = b.build().unwrap();
        let mut state = SpringRigState::new(&cfg);
        for _ in 0..4 {
            let tip = step(
                &sk,
                &cfg,
                &mut state,
                &mut Pose::from_rest(&sk),
                DT * 0.5,
                Vec3::ZERO,
            );
            assert!(abs(vec3_length(tip) - 1.0) < 1e-5);
            assert!(vec3_length(tip - Vec3::Y) >= 0.3 - 1e-5);
        }
    }

    #[test]
    fn xpbd_couples_two_strands_and_keeps_both_fk_lengths() {
        let sk = simple();
        let solve = |compliance| {
            let mut c = chain();
            c.nodes.push(SpringNodeConfig::new(LEG, None, Vec3::Y));
            c.constraints.push(XpbdDistanceConstraintConfig {
                node_a: 0,
                node_b: 1,
                rest_length: 1.5,
                compliance,
            });
            let mut builder = SpringRigBuilder::new(&sk);
            builder.add_chain(c);
            builder.substep.interpolate_output = false;
            builder.substep.constraint_iterations = 12;
            let cfg = builder.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let mut pose = Pose::from_rest(&sk);
            let a = step(&sk, &cfg, &mut state, &mut pose, DT, Vec3::X * 120.0);
            let b = pose.model_if_synced(LEG).unwrap().transform_point3(Vec3::Y);
            close(a, state.nodes[0].curr_pos);
            close(b, state.nodes[1].curr_pos);
            assert!(abs(vec3_length(a) - 1.0) < 1e-4);
            assert!(abs(vec3_length(b + Vec3::Y) - 1.0) < 1e-4);
            vec3_length(a - b)
        };
        let tight = solve(COMPLIANCE_TENDON);
        let loose = solve(1.0);
        assert!(abs(tight - 1.5) < 1e-3, "{tight}");
        assert!(loose < 1.1);
    }

    #[test]
    fn rotating_collider_is_sampled_on_arc_and_substeps_are_bounded() {
        let sk = simple();
        let mut c = SpringChainConfig::new([SpringNodeConfig::new(LEG, None, Vec3::Y * 2.0)]);
        c.nodes[0].drag = 1.0;
        let mut builder = SpringRigBuilder::new(&sk);
        builder.substep.interpolate_output = false;
        builder.add_chain(c);
        builder.add_collider(SpringColliderConfig {
            bone: HAIR,
            shape: ColliderShape::Sphere {
                offset: Vec3::X,
                radius: 0.3,
                inside: false,
            },
        });
        let cfg = builder.build().unwrap();
        let mut state = SpringRigState::new(&cfg);
        let run = |s: &mut SpringRigState, t: f32, dt: f32| {
            let mut p = Pose::from_rest(&sk);
            p.set_local_rotation(&sk, HAIR, quat_from_axis_angle(Vec3::Z, t));
            step_spring_bones(
                &sk,
                &mut p,
                &cfg,
                s,
                &ExternalForceInput::default(),
                dt,
                &mut NoopDebugSink,
            );
            // LEG owns the spring here. PIN is below the collider, outside the spring subtree.
            assert!(p.model_if_synced(LEG).is_some());
            assert!(p.model_if_synced(HAIR).is_some());
            assert!(p.is_model_dirty(PIN));
            let mut full = p.clone();
            full.refresh_all(&sk);
            assert_eq!(p.model_lazy(&sk, PIN), full.model_if_synced(PIN).unwrap());
        };
        run(&mut state, 0.0, 0.0);
        let mut split = state.clone();
        run(&mut state, PI, DT * 2.0);
        run(&mut split, PI * 0.5, DT);
        run(&mut split, PI, DT);
        assert!(vec3_length(state.nodes[0].curr_pos - Vec3::Y) > 0.25);
        close(state.nodes[0].curr_pos, split.nodes[0].curr_pos);
        run(&mut state, PI, 100.0);
        assert!(abs(state.sim_time - DT * 6.0) < 1e-6);
        assert_eq!(state.accumulator, 0.0);
    }

    #[test]
    fn radial_contacts_escape_on_the_length_sphere() {
        let sk = simple();
        let head = Vec3::new(-1.0, 0.9, 0.0);
        let tail = Vec3::new(1.0, 0.9, 0.0);
        for shape in [
            ColliderShape::Capsule {
                head,
                tail,
                radius: 0.3,
                inside: false,
            },
            ColliderShape::TaperedCapsule {
                head,
                tail,
                radius0: 0.3,
                radius1: 0.3,
            },
            ColliderShape::Obb {
                offset: Vec3::Y * 0.9,
                rotation: Quat::IDENTITY,
                half_extents: Vec3::new(1.0, 0.3, 0.45),
            },
        ] {
            let mut builder = SpringRigBuilder::new(&sk);
            builder.add_chain(chain());
            let collider = SpringColliderConfig { bone: HEAD, shape };
            builder.add_collider(collider);
            let cfg = builder.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let tip = step(
                &sk,
                &cfg,
                &mut state,
                &mut Pose::from_rest(&sk),
                DT,
                Vec3::ZERO,
            );
            for p in [tip, state.nodes[0].curr_pos] {
                assert!(abs(vec3_length(p) - 1.0) < 1e-5);
                close(
                    collider
                        .resolve(Affine3A::IDENTITY)
                        .resolve_point(p, 0.0, Vec3::Y),
                    p,
                );
                assert!(
                    vec3_length(p - Vec3::new(p.x, 0.9, 0.0)) >= 0.3 - 1e-5,
                    "{p:?}"
                );
            }
        }
    }

    #[test]
    fn scaled_parent_contact_preserves_solved_particle_on_writeback() {
        let mut bones = SkeletonBuilder::new(Default::default());
        bones.add_bone(None, Transform::from_scale(Vec3::new(2.0, 1.0, 1.0)));
        bones.add_bone(Some(0), Transform::IDENTITY);
        bones.add_bone(Some(1), Transform::from_translation(Vec3::Y));
        bones.add_bone(None, Transform::IDENTITY);
        let sk = bones.build().unwrap().0;
        let mut builder = SpringRigBuilder::new(&sk);
        builder.substep.interpolate_output = false;
        builder.add_chain(chain());
        let center = Vec3::new(1.0, 0.5, 0.0);
        builder.add_collider(SpringColliderConfig {
            bone: LEG,
            shape: ColliderShape::Sphere {
                offset: center,
                radius: 1.5,
                inside: false,
            },
        });
        let cfg = builder.build().unwrap();
        let mut state = SpringRigState::new(&cfg);
        let tip = step(
            &sk,
            &cfg,
            &mut state,
            &mut Pose::from_rest(&sk),
            DT,
            Vec3::ZERO,
        );
        close(tip, state.nodes[0].curr_pos);
        assert!(abs(vec3_length(tip * Vec3::new(0.5, 1.0, 1.0)) - 1.0) < 1e-5);
        assert!(vec3_length(tip - center) >= 1.5 - 1e-5);
        close(
            tip,
            state.nodes[0].solved_direction * Vec3::new(2.0, 1.0, 1.0),
        );
    }

    #[test]
    fn xpbd_collinear_opposite_arms_break_symmetry() {
        let sk = skeleton(Transform::IDENTITY, Transform::from_translation(-Vec3::Y));
        let mut c = SpringChainConfig::new([
            SpringNodeConfig::new(HAIR, None, Vec3::X),
            SpringNodeConfig::new(LEG, None, -Vec3::X),
        ]);
        c.constraints.push(XpbdDistanceConstraintConfig {
            node_a: 0,
            node_b: 1,
            rest_length: 1.0,
            compliance: 0.0,
        });
        let cfg = rig(&sk, c);
        let mut s = SpringRigState::new(&cfg);
        step(&sk, &cfg, &mut s, &mut Pose::from_rest(&sk), DT, Vec3::ZERO);
        let d = vec3_length(s.nodes[0].curr_pos - s.nodes[1].curr_pos);
        assert!(abs(d - 1.0) < 1e-4, "{d}");
    }

    fn root_space() -> SimSpace {
        SimSpace::CharacterRoot {
            teleport_distance: 10.0,
            teleport_angle: Radians(PI),
            move_scale: Vec3::ONE,
        }
    }

    #[test]
    fn reflected_and_sheared_reference_transport_preserves_world_inertia() {
        let mirror = Affine3A::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        let turn = Affine3A::from_quat(quat_from_axis_angle(Vec3::Z, 0.1));
        for space in [
            root_space(),
            SimSpace::CenterBone {
                bone: HEAD,
                reflect_root_motion: true,
            },
        ] {
            for shear in [0.0, 0.35] {
                let mut old = mirror;
                old.matrix3.y_axis.x = shear;
                let new = turn * old;
                let motion =
                    Motion::new(space, old, new, old, Frame::new(new).unwrap(), Some(0.2)).unwrap();
                let node = SpringNodeConfig::new(HAIR, None, Vec3::Y);
                let input = SpringNodeState {
                    curr_pos: Vec3::Y,
                    prev_pos: Vec3::X,
                    ..Default::default()
                };
                let (pos, v) = motion.apply(&node, &input);
                close(new.transform_point3(pos), old.transform_point3(Vec3::Y));
                close(new.transform_point3(pos - v), old.transform_point3(Vec3::X));
            }
        }
        let sk = simple();
        let mut c = chain();
        c.sim_space = root_space();
        let cfg = rig(&sk, c);
        let mut s = SpringRigState::new(&cfg);
        let mut p = Pose::from_rest(&sk);
        p.set_root(mirror);
        step(&sk, &cfg, &mut s, &mut p, DT, Vec3::ZERO);
        p.reset_to_rest(&sk, turn * mirror).unwrap();
        let end = step(&sk, &cfg, &mut s, &mut p, DT, Vec3::ZERO);
        close(end, Vec3::Y);
        assert!(s.nodes[0].curr_pos.x < 0.0);
    }

    #[test]
    fn rollback_keeps_unconsumed_half_tick_and_identical_poses_are_a_noop() {
        let sk = simple();
        for space in [
            SimSpace::World,
            root_space(),
            SimSpace::CenterBone {
                bone: HEAD,
                reflect_root_motion: true,
            },
        ] {
            let mut c = chain();
            c.sim_space = space;
            let cfg = rig(&sk, c);
            let mut s = SpringRigState::new(&cfg);
            step(&sk, &cfg, &mut s, &mut Pose::from_rest(&sk), DT, Vec3::X);
            let mut pred = Pose::from_rest(&sk);
            pred.set_root(Affine3A::from_translation(Vec3::X));
            pred.set_local_translation(&sk, HEAD, Vec3::Y);
            step(&sk, &cfg, &mut s, &mut pred.clone(), 0.5 * DT, Vec3::ZERO);
            let before = s.clone();
            s.compensate_rollback_shift(&sk, &cfg, &pred, &pred, 0.5);
            assert_eq!(s, before);
            let mut corrected = pred.clone();
            corrected.set_root(Affine3A::from_translation(Vec3::X * 3.0));
            corrected.set_local_translation(&sk, HEAD, Vec3::Y * 4.0);
            s.compensate_rollback_shift(&sk, &cfg, &pred, &corrected, 1.0);
            assert_eq!(s.prev_root.translation.x, 2.0);
            assert_eq!(s.prev_frame_root.translation.x, 3.0);
            assert_eq!(s.prev_locals[0].translation.y, 3.0);
            if matches!(space, SimSpace::CenterBone { .. }) {
                assert_eq!(s.prev_center_models[0].translation.y, 3.0);
            }
            assert_eq!(s.accumulator, DT * 0.5);
            assert_eq!(s.sim_ticks, before.sim_ticks);
            step(&sk, &cfg, &mut s, &mut corrected, 0.5 * DT, Vec3::ZERO);
            assert_eq!(s.prev_root.translation.x, 3.0);
            assert_eq!(s.prev_locals[0].translation.y, 4.0);
        }
    }

    #[test]
    fn partial_rotation_rebases_two_distinct_offset_anchors() {
        let sk = simple();
        for space in [
            SimSpace::World,
            root_space(),
            SimSpace::CenterBone {
                bone: HEAD,
                reflect_root_motion: false,
            },
        ] {
            let mut c = chain();
            c.sim_space = space;
            let cfg = rig(&sk, c);
            let mut s = SpringRigState::new(&cfg);
            step(&sk, &cfg, &mut s, &mut Pose::from_rest(&sk), DT, Vec3::X);
            let mut pred = Pose::from_rest(&sk);
            pred.set_local_translation(&sk, HAIR, Vec3::X);
            step(&sk, &cfg, &mut s, &mut pred.clone(), DT, Vec3::X);
            let a = s.nodes[0];
            assert_ne!(a.prev_anchor, a.last_anchor);
            let mut corrected = pred.clone();
            let shift = Affine3A::from_quat(quat_from_axis_angle(Vec3::Z, 1.0));
            corrected.set_root(shift);
            s.compensate_rollback_shift(&sk, &cfg, &pred, &corrected, 0.5);
            let b = s.nodes[0];
            let half = Affine3A::from_quat(quat_from_axis_angle(Vec3::Z, 0.5));
            let frame = if space == SimSpace::World {
                Affine3A::IDENTITY
            } else {
                shift
            };
            for (old, offset, new, rebased) in [
                (
                    a.prev_anchor,
                    a.prev_pose_offset,
                    b.prev_anchor,
                    b.prev_pose_offset,
                ),
                (
                    a.last_anchor,
                    a.last_pose_offset,
                    b.last_anchor,
                    b.last_pose_offset,
                ),
            ] {
                close(frame.transform_point3(new), shift.transform_point3(old));
                close(
                    frame.transform_point3(new + rebased),
                    half.transform_point3(old + offset),
                );
            }
        }
    }

    #[test]
    fn dirty_model_accumulation_is_bit_identical_to_root_first_fk() {
        let sk = skeleton(
            Transform::from_translation(Vec3::X * 0.01),
            Transform::from_translation(Vec3::X * 0.02),
        );
        let mut pose = Pose::from_rest(&sk);
        pose.set_root(Affine3A::from_translation(Vec3::X * 10000.0));
        let mut path = Vec::with_capacity(sk.len());
        let dirty = read_model(&sk, &pose, HAIR, &mut path);
        pose.refresh_all(&sk);
        assert_eq!(
            dirty.to_cols_array().map(f32::to_bits),
            pose.model_if_synced(HAIR)
                .unwrap()
                .to_cols_array()
                .map(f32::to_bits)
        );
        assert!(path.is_empty());
    }

    #[test]
    fn capped_ticks_retain_fraction_and_duplicate_display_id_does_not_advance() {
        let sk = simple();
        let cfg = rig(&sk, chain());
        let mut s = SpringRigState::new(&cfg);
        let run = |s: &mut SpringRigState, dt, id| {
            let mut pose = Pose::from_rest(&sk);
            step_spring_bones_for_frame(
                &sk,
                &mut pose,
                &cfg,
                s,
                &ExternalForceInput {
                    constant_wind: Vec3::X,
                    ..Default::default()
                },
                dt,
                id,
                &mut NoopDebugSink,
            );
            pose.local(HAIR)
        };
        let local = run(&mut s, DT * 4.5, Some(5));
        assert_eq!(s.sim_ticks, 4);
        assert!(abs(s.accumulator - DT * 0.5) < 1e-7);
        let before = s.clone();
        assert_eq!(run(&mut s, DT, Some(5)), local);
        assert_eq!(s, before);
        run(&mut s, DT * 0.5, Some(6));
        assert_eq!(s.sim_ticks, 5);
        run(&mut s, DT, None);
        run(&mut s, DT, None);
        assert_eq!(s.sim_ticks, 7);
    }

    #[test]
    fn integer_clock_preserves_hour_long_phase() {
        let sk = simple();
        let cfg = rig(&sk, chain());
        let mut s = SpringRigState::new(&cfg);
        s.sim_ticks = 215_940;
        s.sim_time = tick_time(s.sim_ticks, DT);
        for _ in 0..60 {
            step(&sk, &cfg, &mut s, &mut Pose::from_rest(&sk), DT, Vec3::ZERO);
        }
        assert_eq!(s.sim_ticks, 216_000);
        assert_eq!(
            s.sim_time.to_bits(),
            ((216_000_f64 * DT as f64) as f32).to_bits()
        );
    }

    #[test]
    fn unrepresentable_root_displacement_reseeds_before_interpolation() {
        let sk = simple();
        let mut c = chain();
        c.sim_space = root_space();
        let cfg = rig(&sk, c);
        let mut s = SpringRigState::new(&cfg);
        for x in [-2.0e38, 2.0e38] {
            let mut pose = Pose::from_rest(&sk);
            pose.set_root(Affine3A::from_translation(Vec3::X * x));
            let tip = step(&sk, &cfg, &mut s, &mut pose, 2.0 * DT, Vec3::ZERO);
            assert!(tip.is_finite());
            assert_eq!(s.nodes[0].curr_pos, Vec3::Y);
            assert_eq!(s.nodes[0].prev_pos, Vec3::Y);
        }
    }

    #[test]
    fn vrm_full_drag_matches_steady_gravity_at_both_rates() {
        let sk = simple();
        let make = |dt, drag_multiplier| {
            let node = SpringNodeConfig::from_vrm_1_0(HAIR, Vec3::Y, 1.0, 0.0, Vec3::X, 0.12, dt);
            let mut c = SpringChainConfig::new([node]);
            c.depth_curves.drag = DepthCurve::linear(drag_multiplier, drag_multiplier);
            let mut b = SpringRigBuilder::new(&sk);
            b.substep.fixed_dt = dt;
            b.substep.interpolate_output = false;
            b.add_chain(c);
            b.build().unwrap()
        };
        let adjusted = make(DT * 0.5, 0.75);
        assert_eq!(adjusted.chains()[0].nodes[0].drag, 0.5);
        let a = make(DT, 1.0);
        let b = make(DT * 0.5, 1.0);
        let mut sa = SpringRigState::new(&a);
        let mut sb = SpringRigState::new(&b);
        for _ in 0..60 {
            let x = step(&sk, &a, &mut sa, &mut Pose::from_rest(&sk), DT, Vec3::ZERO);
            let y = step(&sk, &b, &mut sb, &mut Pose::from_rest(&sk), DT, Vec3::ZERO);
            assert!(vec3_length(x - y) < 1e-4, "{x:?} vs {y:?}");
        }
        assert!(sa.nodes[0].curr_pos.x > 0.11);
    }

    fn scratch_fixture(sk: &Skeleton) -> SpringRigConfig {
        let mut b = SpringRigBuilder::new(sk);
        let mut c = chain();
        c.dummy_tip_length = 1.0;
        c.sim_space = SimSpace::CenterBone {
            bone: HEAD,
            reflect_root_motion: false,
        };
        c.collider_indices = Some(Box::new([0, 0, 0]));
        b.add_collider(SpringColliderConfig {
            bone: HEAD,
            shape: ColliderShape::Sphere {
                offset: Vec3::ZERO,
                radius: 0.1,
                inside: false,
            },
        });
        b.add_chain(c);
        b.build().unwrap()
    }

    fn assert_scratch_stable(sk: &Skeleton, cfg: &SpringRigConfig, state: &mut SpringRigState) {
        let buffers = |s: &Scratch| {
            [
                (s.models.as_ptr() as usize, s.models.capacity()),
                (s.segments.as_ptr() as usize, s.segments.capacity()),
                (s.colliders.as_ptr() as usize, s.colliders.capacity()),
                (s.ancestors.as_ptr() as usize, s.ancestors.capacity()),
                (s.wind.as_ptr() as usize, s.wind.capacity()),
                (
                    s.frames.entries.as_ptr() as usize,
                    s.frames.entries.capacity(),
                ),
                (
                    s.frames.resolved.as_ptr() as usize,
                    s.frames.resolved.capacity(),
                ),
                (s.restored_fk.as_ptr() as usize, s.restored_fk.capacity()),
                (
                    s.restored_refresh.as_ptr() as usize,
                    s.restored_refresh.capacity(),
                ),
            ]
        };
        let initial = buffers(&state.scratch);
        assert!(
            initial[0].1 >= sk.len()
                && initial[1].1 >= 2
                && initial[2].1 >= 1
                && initial[3].1 >= sk.len()
        );
        step(sk, cfg, state, &mut Pose::from_rest(sk), DT, Vec3::X);
        let mut corrected = Pose::from_rest(sk);
        corrected.set_root(Affine3A::from_translation(Vec3::Y));
        state.compensate_rollback_shift(sk, cfg, &Pose::from_rest(sk), &corrected, 0.5);
        assert_eq!(initial, buffers(&state.scratch));
    }

    #[test]
    fn clone_preserves_empty_scratch_capacity_before_first_tick() {
        let sk = simple();
        let cfg = scratch_fixture(&sk);
        let state = SpringRigState::new(&cfg);
        assert_scratch_stable(&sk, &cfg, &mut state.clone());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_snapshot_conversion_checks_layout_and_allocates_scratch_on_restore() {
        let sk = simple();
        let cfg = scratch_fixture(&sk);
        let mut s = SpringRigState::new(&cfg);
        step(
            &sk,
            &cfg,
            &mut s,
            &mut Pose::from_rest(&sk),
            DT * 1.5,
            Vec3::X,
        );
        let data = || StateData {
            sim_ticks: s.sim_ticks,
            sim_time: s.sim_time,
            accumulator: s.accumulator,
            last_display_frame_id: s.last_display_frame_id,
            prev_root: s.prev_root,
            prev_frame_root: s.prev_frame_root,
            prev_center_models: s.prev_center_models.clone(),
            nodes: s.nodes.clone(),
            initialized: s.initialized,
            prev_locals: s.prev_locals.clone(),
            layout: s.layout,
        };
        let mut restored = SpringRigState::try_from(data()).unwrap();
        assert_eq!(restored, s);
        assert_scratch_stable(&sk, &cfg, &mut restored);
        let mut bad = data();
        bad.nodes = Box::new([]);
        assert!(SpringRigState::try_from(bad).is_err());
        let mut bad = data();
        bad.prev_center_models = Box::new([]);
        assert!(SpringRigState::try_from(bad).is_err());
        let mut bad = data();
        bad.prev_locals = Box::new([]);
        assert!(SpringRigState::try_from(bad).is_err());
        let mut bad = data();
        bad.sim_ticks += 1;
        assert!(SpringRigState::try_from(bad).is_err());
        let mut bad = data();
        bad.nodes[0].last_anchor = Vec3::NAN;
        assert!(SpringRigState::try_from(bad).is_err());
        let mut bad = data();
        bad.accumulator = DT;
        assert!(SpringRigState::try_from(bad).is_err());
        let mut bad = data();
        bad.layout.frame_count = bad.layout.chains + 1;
        assert!(SpringRigState::try_from(bad).is_err());
        let mut shared = data();
        shared.layout.chains = 2;
        shared.layout.longest = 1;
        shared.prev_center_models = vec![Affine3A::IDENTITY; 2].into_boxed_slice();
        assert_eq!(
            SpringRigState::try_from(shared)
                .unwrap()
                .scratch
                .frames
                .resolved
                .capacity(),
            1
        );
        let mut bad = data();
        bad.layout.colliders = usize::MAX;
        assert!(SpringRigState::try_from(bad).is_err());
    }

    #[test]
    fn scarf_chain_joint_cone_and_torso_sphere_keeps_all_six_links_feasible() {
        const LINKS: usize = 6;
        const SEG_LEN: f32 = 0.355;
        const ANCHOR: Vec3 = Vec3::new(-0.31, 2.97, 0.25);
        const TORSO_CENTER: Vec3 = Vec3::new(-0.045, 2.56, 0.07);
        const TORSO_RADIUS: f32 = 0.36;
        const SCARF_RADIUS: f32 = 0.285;
        const INFLATED_RADIUS: f32 = TORSO_RADIUS + SCARF_RADIUS;

        let step_dir = vec3_normalize(Vec3::new(-0.29, -0.94, 0.13));
        let step_offset = step_dir * SEG_LEN;
        let bind_tip = ANCHOR + step_offset * (LINKS as f32);

        let build_rig = |attached_torso: bool, interpolate: bool| {
            let mut sb = SkeletonBuilder::new(Default::default());
            sb.add_bone(None, Transform::IDENTITY); // BoneId(0): robot root
            for i in 0..LINKS {
                let parent = Some(i as u16);
                let t = if i == 0 { ANCHOR } else { step_offset };
                sb.add_bone(parent, Transform::from_translation(t));
            }
            let sk = sb.build().unwrap().0;
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep = SubstepConfig {
                fixed_dt: DT,
                max_substeps: 4,
                constraint_iterations: 4,
                interpolate_output: interpolate,
                max_angular_speed: None,
            };
            if attached_torso {
                rb.add_collider(SpringColliderConfig {
                    bone: BoneId(0),
                    shape: ColliderShape::Sphere {
                        offset: TORSO_CENTER,
                        radius: TORSO_RADIUS,
                        inside: false,
                    },
                });
            }
            let step_drag = 1.0 - exp(-6.4 * DT);
            let limit = JointLimit::Cone {
                max_angle: Radians(FRAC_PI_2),
                local_frame: Quat::IDENTITY,
            };
            let nodes: Vec<_> = (0..LINKS)
                .map(|i| {
                    let mut node = SpringNodeConfig::new(
                        BoneId((i + 1) as u16),
                        i.checked_sub(1),
                        step_offset,
                    );
                    node.drag = step_drag;
                    node.force_response = 1.0;
                    node.stiffness = StiffnessModel::VrmDirectional(22.0 / 60.0);
                    node.hit_radius = SCARF_RADIUS;
                    node.gravity_dir = Vec3::NEG_Y;
                    node.gravity_accel = 9.81;
                    node.limit = limit;
                    node
                })
                .collect();
            let mut chain = SpringChainConfig::new(nodes);
            chain.sim_space = SimSpace::World;
            chain.target_pose = TargetPoseSource::AnimatedPose;
            rb.add_chain(chain);
            let cfg = rb.build().unwrap();
            (sk, cfg)
        };

        let torso_ext = [ExternalSpringCollider {
            shape: ColliderShape::Sphere {
                offset: Vec3::ZERO,
                radius: TORSO_RADIUS,
                inside: false,
            },
            world_transform: Affine3A::from_translation(TORSO_CENTER),
        }];

        // Verify both external-collider and attached-collider paths, plus both display modes.
        for (attached_torso, interpolate, frame_dt) in [
            (false, false, DT),
            (false, true, DT * 0.5),
            (true, false, DT),
            (true, true, DT * 0.5),
        ] {
            let (sk, cfg) = build_rig(attached_torso, interpolate);
            let mut state = SpringRigState::new(&cfg);
            let (sk_free, cfg_free) = build_rig(false, interpolate);
            let mut state_free = SpringRigState::new(&cfg_free);

            let mut min_clearance = f32::INFINITY;
            let mut max_cone_angle = 0.0_f32;
            let mut max_len_err = 0.0_f32;
            let mut max_wind_deflection = 0.0_f32;
            let mut max_contact_deflection = 0.0_f32;
            let mut min_free_clearance = f32::INFINITY;

            let wind_dir = vec3_normalize(Vec3::new(-0.87, 0.0, 0.49));
            let wind_side = Vec3::new(-wind_dir.z, 0.0, wind_dir.x);

            for frame in 0..180 {
                let t = frame as f32 * frame_dt;
                let gust = 0.56 * (0.5 + 0.5 * sin(t * 0.52 * TAU));
                let turb = 0.32 * cos(t * 2.3);
                let speed = 7.0 * (1.0 + gust) * 2.8;
                let wind = wind_dir * speed + wind_side * (speed * turb);

                let mut pose = Pose::from_rest(&sk);
                let forces = ExternalForceInput {
                    constant_wind: wind,
                    external_colliders: if attached_torso { &[] } else { &torso_ext },
                    ..Default::default()
                };
                step_spring_bones(
                    &sk,
                    &mut pose,
                    &cfg,
                    &mut state,
                    &forces,
                    frame_dt,
                    &mut NoopDebugSink,
                );

                let mut pose_free = Pose::from_rest(&sk_free);
                let forces_free = ExternalForceInput {
                    constant_wind: wind,
                    ..Default::default()
                };
                step_spring_bones(
                    &sk_free,
                    &mut pose_free,
                    &cfg_free,
                    &mut state_free,
                    &forces_free,
                    frame_dt,
                    &mut NoopDebugSink,
                );

                for i in 0..LINKS {
                    let b = BoneId((i + 1) as u16);
                    let model = pose.model_lazy(&sk, b);
                    let pivot = Vec3::from(model.translation);
                    let tip = model.transform_point3(step_offset);
                    let len_err = abs(vec3_length(tip - pivot) - SEG_LEN);
                    max_len_err = max_len_err.max(len_err);

                    let local_rot = pose.local(b).rotation;
                    let solved_dir = vec3_normalize(quat_mul_vec3(local_rot, step_dir));
                    let cone_ang = vec3_angle_between(solved_dir, step_dir);
                    max_cone_angle = max_cone_angle.max(cone_ang);

                    let clearance = vec3_length(tip - TORSO_CENTER) - INFLATED_RADIUS;
                    min_clearance = min_clearance.min(clearance);

                    if i == 0 {
                        let free_tip0 = pose_free
                            .model_lazy(&sk_free, b)
                            .transform_point3(step_offset);
                        min_free_clearance = min_free_clearance
                            .min(vec3_length(free_tip0 - TORSO_CENTER) - INFLATED_RADIUS);
                    }
                    if i + 1 == LINKS {
                        let free_tip = pose_free
                            .model_lazy(&sk_free, b)
                            .transform_point3(step_offset);
                        max_wind_deflection = max_wind_deflection.max(vec3_length(tip - bind_tip));
                        max_contact_deflection =
                            max_contact_deflection.max(vec3_length(tip - free_tip));
                    }
                }
            }

            assert!(
                max_len_err < 1e-4,
                "attached={attached_torso} interp={interpolate}: max_len_err={max_len_err}"
            );
            assert!(
                max_cone_angle <= FRAC_PI_2 + 1e-4,
                "attached={attached_torso} interp={interpolate}: max_cone_angle={max_cone_angle} > {}",
                FRAC_PI_2
            );
            assert!(
                min_clearance >= -1e-5,
                "attached={attached_torso} interp={interpolate}: min_clearance={min_clearance}"
            );
            assert!(
                min_free_clearance < -0.05
                    && max_wind_deflection > 0.20
                    && max_contact_deflection > 0.08,
                "degenerate scarf motion: free={min_free_clearance} wind={max_wind_deflection} contact={max_contact_deflection}"
            );
        }
    }

    #[test]
    fn child_link_cone_limit_follows_solved_parent_without_animated_rest_snap() {
        let mut sb = SkeletonBuilder::new(Default::default());
        sb.add_bone(None, Transform::IDENTITY);
        sb.add_bone(Some(0), Transform::from_translation(Vec3::Y));
        sb.add_bone(Some(1), Transform::from_translation(Vec3::Y));
        let sk = sb.build().unwrap().0;

        for iters in [1, 4] {
            let mut nodes = vec![
                SpringNodeConfig::new(BoneId(0), None, Vec3::Y),
                SpringNodeConfig::new(BoneId(1), Some(0), Vec3::Y),
                SpringNodeConfig::new(BoneId(2), Some(1), Vec3::Y),
            ];
            for node in &mut nodes {
                node.drag = 0.25;
                node.stiffness = StiffnessModel::VrmDirectional(0.05);
            }
            let child_cap = Radians::from_degrees(20.0);
            nodes[1].limit = JointLimit::Cone {
                max_angle: child_cap,
                local_frame: Quat::IDENTITY,
            };
            nodes[2].limit = JointLimit::Cone {
                max_angle: child_cap,
                local_frame: Quat::IDENTITY,
            };

            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.fixed_dt = DT;
            rb.substep.constraint_iterations = iters;
            rb.substep.interpolate_output = false;
            rb.add_chain(SpringChainConfig::new(nodes));
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);

            let mut final_tip = Vec3::ZERO;
            for _ in 0..40 {
                let mut pose = Pose::from_rest(&sk);
                let forces = ExternalForceInput {
                    constant_wind: Vec3::X * 80.0,
                    ..Default::default()
                };
                step_spring_bones(
                    &sk,
                    &mut pose,
                    &cfg,
                    &mut state,
                    &forces,
                    DT,
                    &mut NoopDebugSink,
                );
                for b in [BoneId(1), BoneId(2)] {
                    let local_dir = quat_mul_vec3(pose.local(b).rotation, Vec3::Y);
                    let ang = vec3_angle_between(local_dir, Vec3::Y);
                    assert!(
                        ang <= child_cap.get() + 1e-4,
                        "iters={iters} bone={b:?} ang={ang}"
                    );
                }
                final_tip = pose.model_lazy(&sk, BoneId(2)).transform_point3(Vec3::Y);
            }
            // Root swings strongly toward +X and children follow without snapping back to animated +Y.
            assert!(
                final_tip.x > 2.2,
                "iters={iters}: children snapped toward animated rest, tip={final_tip:?}"
            );
        }
    }

    #[test]
    fn all_joint_limit_variants_stay_jointly_feasible_with_tight_colliders() {
        use crate::skeleton::{CoordSystem, Handedness};

        let limits = [
            JointLimit::Cone {
                max_angle: Radians::from_degrees(50.0),
                local_frame: Quat::IDENTITY,
            },
            JointLimit::Hinge {
                min_angle: Radians::from_degrees(-15.0),
                max_angle: Radians::from_degrees(75.0),
                local_frame: Quat::IDENTITY,
            },
            JointLimit::EllipticalCone {
                min_x: Radians::from_degrees(25.0),
                max_x: Radians::from_degrees(60.0),
                min_z: Radians::from_degrees(15.0),
                max_z: Radians::from_degrees(45.0),
                local_frame: Quat::IDENTITY,
            },
            JointLimit::EllipticalCone {
                min_x: Radians::from_degrees(20.0),
                max_x: Radians::from_degrees(70.0),
                min_z: Radians::ZERO,
                max_z: Radians::ZERO,
                local_frame: Quat::IDENTITY,
            },
            JointLimit::Spherical {
                max_pitch: Radians::from_degrees(65.0),
                max_yaw: Radians::from_degrees(35.0),
                local_frame: Quat::IDENTITY,
            },
            JointLimit::SwingTwist {
                swing: SwingLimit::Cone {
                    max_angle: Radians::from_degrees(55.0),
                },
                min_twist: Radians::from_degrees(-10.0),
                max_twist: Radians::from_degrees(10.0),
                local_frame: Quat::IDENTITY,
            },
            JointLimit::SwingTwist {
                swing: SwingLimit::EllipticalCone {
                    min_x: Radians::from_degrees(20.0),
                    max_x: Radians::from_degrees(55.0),
                    min_z: Radians::from_degrees(20.0),
                    max_z: Radians::from_degrees(40.0),
                },
                min_twist: Radians::from_degrees(-10.0),
                max_twist: Radians::from_degrees(10.0),
                local_frame: Quat::IDENTITY,
            },
        ];

        for handedness in [Handedness::RightHanded, Handedness::LeftHanded] {
            let z_sign = handedness.sign();
            let colliders = [
                ColliderShape::Sphere {
                    offset: Vec3::new(0.0, 0.95, 0.15 * z_sign),
                    radius: 0.32,
                    inside: false,
                },
                ColliderShape::HalfSpacePlane {
                    offset: Vec3::new(0.0, 0.0, 0.25 * z_sign),
                    normal: Vec3::Z * z_sign,
                },
                ColliderShape::Sphere {
                    offset: Vec3::new(0.0, 0.85, 0.30 * z_sign),
                    radius: 0.70,
                    inside: true,
                },
                ColliderShape::Obb {
                    offset: Vec3::new(0.0, 0.95, -0.10 * z_sign),
                    rotation: Quat::IDENTITY,
                    half_extents: Vec3::new(0.45, 0.20, 0.25),
                },
            ];
            let coord = if handedness == Handedness::RightHanded {
                CoordSystem::RH_Y_UP
            } else {
                CoordSystem::LH_Y_UP
            };
            for parent_tf in [
                Transform::IDENTITY,
                Transform::from_scale(Vec3::new(-1.2, 0.9, 1.3)),
            ] {
                let mut sb = SkeletonBuilder::new(coord);
                sb.add_bone(None, parent_tf);
                sb.add_bone(Some(0), Transform::IDENTITY);
                let sk = sb.build().unwrap().0;
                let head_model = sk.rest_model(BoneId(0));

                for &limit in &limits {
                    for &shape in &colliders {
                        let mut node = SpringNodeConfig::new(BoneId(1), None, Vec3::Y);
                        node.limit = limit;
                        node.hit_radius = 0.04;
                        let mut rb = SpringRigBuilder::new(&sk);
                        rb.substep.interpolate_output = false;
                        rb.substep.max_angular_speed = None;
                        rb.add_chain(SpringChainConfig::new([node]));
                        let collider_cfg = SpringColliderConfig {
                            bone: BoneId(0),
                            shape,
                        };
                        rb.add_collider(collider_cfg);
                        let cfg = rb.build().unwrap();
                        let mut state = SpringRigState::new(&cfg);
                        let mut pose = Pose::from_rest(&sk);
                        let forces = ExternalForceInput {
                            constant_wind: Vec3::new(8.0, -5.0, -35.0),
                            ..Default::default()
                        };
                        step_spring_bones(
                            &sk,
                            &mut pose,
                            &cfg,
                            &mut state,
                            &forces,
                            DT,
                            &mut NoopDebugSink,
                        );

                        let local_dir =
                            vec3_normalize(quat_mul_vec3(pose.local(BoneId(1)).rotation, Vec3::Y));
                        let clamped = limit.clamp_direction(local_dir, Vec3::Y, handedness);
                        assert!(
                            vec3_length(local_dir - clamped) < 2e-5,
                            "limit violated: hand={handedness:?} limit={limit:?} shape={shape:?} dir={local_dir:?} clamped={clamped:?}"
                        );

                        let tip = pose.model_lazy(&sk, BoneId(1)).transform_point3(Vec3::Y);
                        let resolved = collider_cfg.resolve(head_model);
                        let pushed = resolved.resolve_point(tip, node.hit_radius, Vec3::Y);
                        assert!(
                            vec3_length(pushed - tip) < 2e-5,
                            "collider violated: hand={handedness:?} limit={limit:?} shape={shape:?} tip={tip:?} pushed={pushed:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn narrow_cone_rim_feasible_slit_multi_collider_wedge_and_infeasible_cap() {
        let sk = simple();

        // 1. Narrow (< 3 deg) feasible slit on a 60 deg cone rim pinched between two spheres.
        {
            let alpha = 60.0_f32.to_radians();
            let (sin_a, cos_a) = sin_cos(alpha);
            let rim = |theta: f32| {
                let (s, c) = sin_cos(theta);
                Vec3::new(sin_a * c, cos_a, sin_a * s)
            };
            // Place two spheres symmetrically around azimuth 0.25 rad leaving a ~2.4 deg gap at 0.25 rad.
            let target_az = 0.25_f32;
            let half_gap = 0.021_f32;
            let sphere_offset = 0.35_f32;
            let c1 = rim(target_az - sphere_offset);
            let c2 = rim(target_az + sphere_offset);
            let r = vec3_length(rim(target_az - half_gap) - c1);
            // Also block the rest of the cone rim except around target_az with a half-space plane.
            let mid = rim(target_az);
            let plane_n = vec3_normalize(Vec3::new(mid.x, 0.0, mid.z));
            let plane_p = plane_n * (sin_a * cos(0.08));

            let mut node = SpringNodeConfig::new(HAIR, None, Vec3::Y);
            node.limit = JointLimit::Cone {
                max_angle: Radians(alpha),
                local_frame: Quat::IDENTITY,
            };
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = None;
            rb.add_chain(SpringChainConfig::new([node]));
            for shape in [
                ColliderShape::Sphere {
                    offset: c1,
                    radius: r,
                    inside: false,
                },
                ColliderShape::Sphere {
                    offset: c2,
                    radius: r,
                    inside: false,
                },
                ColliderShape::HalfSpacePlane {
                    offset: plane_p,
                    normal: plane_n,
                },
            ] {
                rb.add_collider(SpringColliderConfig { bone: HEAD, shape });
            }
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let tip = step(
                &sk,
                &cfg,
                &mut state,
                &mut Pose::from_rest(&sk),
                DT,
                Vec3::X * 200.0,
            );
            assert!(abs(vec3_length(tip) - 1.0) < 1e-5);
            assert!(vec3_angle_between(tip, Vec3::Y) <= alpha + 1e-4);
            assert!(vec3_length(tip - c1) >= r - 2e-5, "c1 hit: {tip:?}");
            assert!(vec3_length(tip - c2) >= r - 2e-5, "c2 hit: {tip:?}");
            assert!(
                vec3_dot(tip - plane_p, plane_n) >= -2e-5,
                "plane hit: {tip:?}"
            );
        }

        // 2. Multi-collider wedge with JointLimit::None clears all overlapping colliders simultaneously.
        {
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = None;
            rb.add_chain(chain());
            let c1 = Vec3::new(-0.25, 0.9, 0.0);
            let c2 = Vec3::new(0.25, 0.9, 0.0);
            let plane_p = Vec3::new(0.0, 0.0, 0.1);
            for shape in [
                ColliderShape::Sphere {
                    offset: c1,
                    radius: 0.45,
                    inside: false,
                },
                ColliderShape::Sphere {
                    offset: c2,
                    radius: 0.45,
                    inside: false,
                },
                ColliderShape::HalfSpacePlane {
                    offset: plane_p,
                    normal: Vec3::Z,
                },
            ] {
                rb.add_collider(SpringColliderConfig { bone: HEAD, shape });
            }
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let tip = step(
                &sk,
                &cfg,
                &mut state,
                &mut Pose::from_rest(&sk),
                DT,
                Vec3::ZERO,
            );
            assert!(abs(vec3_length(tip) - 1.0) < 1e-5);
            assert!(vec3_length(tip - c1) >= 0.45 - 2e-5, "{tip:?}");
            assert!(vec3_length(tip - c2) >= 0.45 - 2e-5, "{tip:?}");
            assert!(tip.z >= 0.1 - 2e-5, "{tip:?}");
        }

        // 3. Genuinely infeasible (Limit ∩ Collider == ∅) strictly preserves JointLimit and
        // lands on the minimum-penetration boundary direction inside the cone.
        {
            let alpha = 30.0_f32.to_radians();
            let mut node = SpringNodeConfig::new(HAIR, None, Vec3::Y);
            node.limit = JointLimit::Cone {
                max_angle: Radians(alpha),
                local_frame: Quat::IDENTITY,
            };
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = None;
            rb.add_chain(SpringChainConfig::new([node]));
            rb.add_collider(SpringColliderConfig {
                bone: HEAD,
                shape: ColliderShape::Sphere {
                    offset: Vec3::new(-0.3, 1.0, 0.0),
                    radius: 2.0,
                    inside: false,
                },
            });
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let tip = step(
                &sk,
                &cfg,
                &mut state,
                &mut Pose::from_rest(&sk),
                DT,
                Vec3::ZERO,
            );
            assert!(tip.is_finite());
            assert!(abs(vec3_length(tip) - 1.0) < 1e-5);
            assert!(vec3_angle_between(tip, Vec3::Y) <= alpha + 1e-4);
            // Furthest point in the 30 deg cone from (-0.3, 1.0, 0) lies on the +X rim.
            assert!(tip.x > sin(alpha) - 1e-3, "{tip:?}");
        }
    }

    #[test]
    fn collide_rods_with_cone_limit_and_embedded_pivot_keeps_tip_and_rod_feasible() {
        let sk = simple();

        // A. Midspan sphere hit with Cone(45 deg) clears both the rod midspan and stays inside cone.
        {
            let mut node = SpringNodeConfig::new(HAIR, None, Vec3::Y);
            node.hit_radius = 0.02;
            node.limit = JointLimit::Cone {
                max_angle: Radians::from_degrees(45.0),
                local_frame: Quat::IDENTITY,
            };
            let mut c = SpringChainConfig::new([node]);
            c.collide_rods = true;
            let center = Vec3::new(0.05, 0.5, 0.0);
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = None;
            rb.add_chain(c);
            rb.add_collider(SpringColliderConfig {
                bone: HEAD,
                shape: ColliderShape::Sphere {
                    offset: center,
                    radius: 0.15,
                    inside: false,
                },
            });
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let tip = step(
                &sk,
                &cfg,
                &mut state,
                &mut Pose::from_rest(&sk),
                DT,
                Vec3::ZERO,
            );
            assert!(vec3_angle_between(tip, Vec3::Y) <= 45.0_f32.to_radians() + 1e-4);
            let t = clamp(vec3_dot(center, tip), 0.0, 1.0);
            let nearest = tip * t;
            assert!(
                vec3_length(nearest - center) >= 0.17 - 1e-4,
                "midspan hit: tip={tip:?} nearest={nearest:?}"
            );
        }

        // B. Embedded root pivot with collide_rods = true still achieves clean tip clearance inside Cone(90 deg).
        {
            let mut node = SpringNodeConfig::new(HAIR, None, Vec3::Y * 0.355);
            node.hit_radius = 0.285;
            node.limit = JointLimit::Cone {
                max_angle: Radians(FRAC_PI_2),
                local_frame: Quat::IDENTITY,
            };
            let mut c = SpringChainConfig::new([node]);
            c.collide_rods = true;
            let center = Vec3::new(0.2, 0.4, 0.0);
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = None;
            rb.add_chain(c);
            rb.add_collider(SpringColliderConfig {
                bone: HEAD,
                shape: ColliderShape::Sphere {
                    offset: center,
                    radius: 0.36,
                    inside: false,
                },
            });
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let mut pose = Pose::from_rest(&sk);
            step_spring_bones(
                &sk,
                &mut pose,
                &cfg,
                &mut state,
                &ExternalForceInput::default(),
                DT,
                &mut NoopDebugSink,
            );
            let tip = pose.model_lazy(&sk, HAIR).transform_point3(Vec3::Y * 0.355);
            assert!(vec3_angle_between(vec3_normalize(tip), Vec3::Y) <= FRAC_PI_2 + 1e-4);
            assert!(
                vec3_length(tip - center) >= 0.645 - 1e-4,
                "embedded pivot broke tip clearance: tip={tip:?} dist={}",
                vec3_length(tip - center)
            );
        }
    }

    #[test]
    fn stationary_branching_and_mismatched_offset_children_stay_still_under_speed_cap() {
        let mut sb = SkeletonBuilder::new(Default::default());
        sb.add_bone(None, Transform::IDENTITY); // 0: branching parent
        sb.add_bone(Some(0), Transform::from_translation(Vec3::Y)); // 1: child A at Y
        sb.add_bone(Some(0), Transform::from_translation(Vec3::X)); // 2: child B at X
        let sk = sb.build().unwrap().0;

        for max_speed in [Some(0.0), Some(12.0)] {
            let nodes = vec![
                SpringNodeConfig::new(BoneId(0), None, Vec3::Y),
                SpringNodeConfig::new(BoneId(1), Some(0), Vec3::Y),
                SpringNodeConfig::new(BoneId(2), Some(0), Vec3::Y),
            ];
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = max_speed;
            rb.add_chain(SpringChainConfig::new(nodes));
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);

            for _ in 0..5 {
                let mut pose = Pose::from_rest(&sk);
                step_spring_bones(
                    &sk,
                    &mut pose,
                    &cfg,
                    &mut state,
                    &ExternalForceInput::default(),
                    DT,
                    &mut NoopDebugSink,
                );
                close(
                    pose.model_lazy(&sk, BoneId(2)).transform_point3(Vec3::Y),
                    Vec3::new(1.0, 1.0, 0.0),
                );
                assert!(
                    quat_angle_between(pose.local(BoneId(2)).rotation, Quat::IDENTITY) < 1e-5,
                    "max_speed={max_speed:?} rotated stationary child"
                );
            }
        }
    }

    #[test]
    fn xpbd_locked_rod_never_pulls_free_strand_and_unrelated_xpbd_preserves_speed_cap() {
        // 1. Locked Cone(0) rod A with strong acceleration must not pull free rod B off rest_length=1.
        {
            let mut sb = SkeletonBuilder::new(Default::default());
            sb.add_bone(None, Transform::IDENTITY);
            sb.add_bone(Some(0), Transform::IDENTITY); // 1: A at origin
            sb.add_bone(Some(0), Transform::from_translation(Vec3::X)); // 2: B at X
            let sk = sb.build().unwrap().0;

            let mut a = SpringNodeConfig::new(BoneId(1), None, Vec3::Y);
            a.limit = JointLimit::Cone {
                max_angle: Radians::ZERO,
                local_frame: Quat::IDENTITY,
            };
            a.gravity_dir = Vec3::X;
            a.gravity_accel = 1800.0;
            let b = SpringNodeConfig::new(BoneId(2), None, Vec3::Y);

            let mut c = SpringChainConfig::new([a, b]);
            c.constraints.push(XpbdDistanceConstraintConfig {
                node_a: 0,
                node_b: 1,
                rest_length: 1.0,
                compliance: 0.0,
            });
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = None;
            rb.substep.constraint_iterations = 1;
            rb.add_chain(c);
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let mut pose = Pose::from_rest(&sk);
            step_spring_bones(
                &sk,
                &mut pose,
                &cfg,
                &mut state,
                &ExternalForceInput::default(),
                DT,
                &mut NoopDebugSink,
            );
            close(state.nodes[0].curr_pos, Vec3::Y);
            close(state.nodes[1].curr_pos, Vec3::new(1.0, 1.0, 0.0));
            assert!(
                abs(vec3_length(state.nodes[0].curr_pos - state.nodes[1].curr_pos) - 1.0) < 1e-6
            );
        }

        // 2. Adding an unrelated satisfied XPBD link in the same chain leaves child speed cap identical.
        {
            let mut sb = SkeletonBuilder::new(Default::default());
            sb.add_bone(None, Transform::IDENTITY); // 0: root
            sb.add_bone(Some(0), Transform::IDENTITY); // 1: strand A link 0
            sb.add_bone(Some(1), Transform::from_translation(Vec3::Y)); // 2: strand A link 1
            sb.add_bone(Some(0), Transform::from_translation(Vec3::X * 10.0)); // 3: strand B
            sb.add_bone(Some(0), Transform::from_translation(Vec3::X * 11.0)); // 4: strand C
            let sk = sb.build().unwrap().0;

            let run = |with_unrelated_xpbd: bool| {
                let mut c = SpringChainConfig::new([
                    SpringNodeConfig::new(BoneId(1), None, Vec3::Y),
                    SpringNodeConfig::new(BoneId(2), Some(0), Vec3::Y),
                    SpringNodeConfig::new(BoneId(3), None, Vec3::Y),
                    SpringNodeConfig::new(BoneId(4), None, Vec3::Y),
                ]);
                if with_unrelated_xpbd {
                    c.constraints.push(XpbdDistanceConstraintConfig {
                        node_a: 2,
                        node_b: 3,
                        rest_length: 1.0,
                        compliance: 0.0,
                    });
                }
                let mut rb = SpringRigBuilder::new(&sk);
                rb.substep.interpolate_output = false;
                rb.add_chain(c);
                rb.add_collider(SpringColliderConfig {
                    bone: BoneId(0),
                    shape: ColliderShape::Sphere {
                        offset: Vec3::new(-0.1, 1.0, 0.0),
                        radius: 0.6,
                        inside: false,
                    },
                });
                let cfg = rb.build().unwrap();
                let mut state = SpringRigState::new(&cfg);
                let mut pose = Pose::from_rest(&sk);
                step_spring_bones(
                    &sk,
                    &mut pose,
                    &cfg,
                    &mut state,
                    &ExternalForceInput::default(),
                    DT,
                    &mut NoopDebugSink,
                );
                (
                    pose.local(BoneId(1)).rotation,
                    pose.local(BoneId(2)).rotation,
                )
            };
            let (r0_a, r1_a) = run(false);
            let (r0_b, r1_b) = run(true);
            assert!(
                quat_angle_between(r0_a, r0_b) < 1e-5,
                "r0: {r0_a:?} vs {r0_b:?} diff={}",
                quat_angle_between(r0_a, r0_b)
            );
            assert!(
                quat_angle_between(r1_a, r1_b) < 1e-5,
                "r1: {r1_a:?} vs {r1_b:?} diff={}",
                quat_angle_between(r1_a, r1_b)
            );
            assert!(
                abs(quat_angle_between(r1_b, Quat::IDENTITY) - 12.0 * DT) < 1e-4,
                "child exceeded local angular speed cap: local={r1_b:?}, angle={}",
                quat_angle_between(r1_b, Quat::IDENTITY)
            );
        }
    }

    #[test]
    fn anisotropic_rotated_parent_finds_interior_containment_pocket() {
        // A = diag(2, 1, 0.5) * Ry(45 deg), Cone(90 deg), inside sphere (0, 0.45, 0), r = 0.46.
        let mut sb = SkeletonBuilder::new(Default::default());
        sb.add_bone(None, Transform::from_scale(Vec3::new(2.0, 1.0, 0.5)));
        sb.add_bone(
            Some(0),
            Transform::from_rotation(quat_from_axis_angle(Vec3::Y, FRAC_PI_2 * 0.5)),
        );
        sb.add_bone(Some(1), Transform::IDENTITY);
        let sk = sb.build().unwrap().0;

        let mut node = SpringNodeConfig::new(BoneId(2), None, Vec3::Y);
        node.limit = JointLimit::Cone {
            max_angle: Radians(FRAC_PI_2),
            local_frame: Quat::IDENTITY,
        };
        let mut rb = SpringRigBuilder::new(&sk);
        rb.substep.interpolate_output = false;
        rb.substep.max_angular_speed = None;
        rb.add_chain(SpringChainConfig::new([node]));
        let cfg = rb.build().unwrap();
        let mut state = SpringRigState::new(&cfg);
        let mut pose = Pose::from_rest(&sk);
        let sphere = [ExternalSpringCollider {
            shape: ColliderShape::Sphere {
                offset: Vec3::ZERO,
                radius: 0.46,
                inside: true,
            },
            world_transform: Affine3A::from_translation(Vec3::Y * 0.45),
        }];
        step_spring_bones(
            &sk,
            &mut pose,
            &cfg,
            &mut state,
            &ExternalForceInput {
                external_colliders: &sphere,
                ..Default::default()
            },
            DT,
            &mut NoopDebugSink,
        );
        let tip = pose.model_lazy(&sk, BoneId(2)).transform_point3(Vec3::Y);
        let local_dir = vec3_normalize(quat_mul_vec3(pose.local(BoneId(2)).rotation, Vec3::Y));
        assert!(vec3_angle_between(local_dir, Vec3::Y) <= FRAC_PI_2 + 1e-4);
        assert!(
            vec3_length(tip - Vec3::Y * 0.45) <= 0.46 + 1e-5,
            "missed interior pocket: tip={tip:?} dist={}",
            vec3_length(tip - Vec3::Y * 0.45)
        );
    }

    #[test]
    fn embedded_pivot_still_resolves_avoidable_midspan_and_ignores_pivot_only_overlap() {
        let sk = simple();

        // 1. Pivot embedded by 0.01 in sphere (0, 0.45, 0), r = 0.46, rod pierces center (0.46 deep).
        // Spherical(max_pitch=0, max_yaw=90) allows swinging in XY to clear midspan completely.
        {
            let mut node = SpringNodeConfig::new(HAIR, None, Vec3::Y);
            node.limit = JointLimit::Spherical {
                max_pitch: Radians::ZERO,
                max_yaw: Radians(FRAC_PI_2),
                local_frame: Quat::IDENTITY,
            };
            let mut c = SpringChainConfig::new([node]);
            c.collide_rods = true;
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = None;
            rb.add_chain(c);
            rb.add_collider(SpringColliderConfig {
                bone: HEAD,
                shape: ColliderShape::Sphere {
                    offset: Vec3::Y * 0.45,
                    radius: 0.46,
                    inside: false,
                },
            });
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let tip = step(
                &sk,
                &cfg,
                &mut state,
                &mut Pose::from_rest(&sk),
                DT,
                Vec3::ZERO,
            );
            assert!(abs(tip.z) < 1e-4, "violated Spherical max_pitch=0: {tip:?}");
            // Closest point on rod to (0, 0.45, 0) must be no deeper than the unavoidable 0.01 pivot overlap.
            let t = clamp(vec3_dot(Vec3::Y * 0.45, tip), 0.0, 1.0);
            let dist = vec3_length(tip * t - Vec3::Y * 0.45);
            assert!(
                dist >= 0.45 - 1e-4,
                "midspan penetration remained: tip={tip:?} t={t} dist={dist}"
            );
        }

        // 2. Sphere centered exactly at pivot (r=0.2) has zero avoidable midspan penetration on unit Y rod.
        {
            let mut c = chain();
            c.collide_rods = true;
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = None;
            rb.add_chain(c);
            rb.add_collider(SpringColliderConfig {
                bone: HEAD,
                shape: ColliderShape::Sphere {
                    offset: Vec3::ZERO,
                    radius: 0.2,
                    inside: false,
                },
            });
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let tip = step(
                &sk,
                &cfg,
                &mut state,
                &mut Pose::from_rest(&sk),
                DT,
                Vec3::ZERO,
            );
            close(tip, Vec3::Y);
        }
    }

    #[test]
    fn invalid_external_colliders_never_change_solution_and_narrow_plane_cap_clears() {
        let sk = simple();
        let n = Vec3::new(sin(0.8), cos(0.8), 0.0);
        let plane = ExternalSpringCollider {
            shape: ColliderShape::HalfSpacePlane {
                offset: n * 0.9999,
                normal: n,
            },
            world_transform: Affine3A::IDENTITY,
        };
        let invalid = ExternalSpringCollider {
            shape: ColliderShape::Sphere {
                offset: Vec3::ZERO,
                radius: 1.0,
                inside: false,
            },
            world_transform: Affine3A::from_translation(Vec3::NAN),
        };

        let run = |exts: &[ExternalSpringCollider]| {
            let mut node = SpringNodeConfig::new(HAIR, None, Vec3::Y);
            node.limit = JointLimit::Cone {
                max_angle: Radians(1.2),
                local_frame: Quat::IDENTITY,
            };
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = None;
            rb.substep.constraint_iterations = 1;
            rb.add_chain(SpringChainConfig::new([node]));
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let mut pose = Pose::from_rest(&sk);
            step_spring_bones(
                &sk,
                &mut pose,
                &cfg,
                &mut state,
                &ExternalForceInput {
                    external_colliders: exts,
                    ..Default::default()
                },
                DT,
                &mut NoopDebugSink,
            );
            pose.model_lazy(&sk, PIN).translation
        };

        let a = run(&[plane]);
        let b = run(&[plane, invalid]);
        assert_eq!(
            a.to_array().map(f32::to_bits),
            b.to_array().map(f32::to_bits)
        );
        assert!(vec3_dot(Vec3::from(a), n) >= 0.9999 - 1e-5, "{a:?}");
    }

    #[test]
    fn thin_obb_hinge_slit_pivot_crossing_no_flip_negative_ellipse_overflow_and_slerp() {
        let sk = simple();

        // 1. Thin rotated OBB slit on Hinge[-1, 1] rad (P2-2).
        {
            let mut node = SpringNodeConfig::new(HAIR, None, Vec3::Y);
            node.limit = JointLimit::Hinge {
                min_angle: Radians(-1.0),
                max_angle: Radians(1.0),
                local_frame: Quat::IDENTITY,
            };
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = None;
            rb.add_chain(SpringChainConfig::new([node]));
            let obb = SpringColliderConfig {
                bone: HEAD,
                shape: ColliderShape::Obb {
                    offset: Vec3::ZERO,
                    rotation: quat_from_axis_angle(Vec3::X, 0.462),
                    half_extents: Vec3::new(0.00005, 0.99998, 2.0),
                },
            };
            rb.add_collider(obb);
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let tip = step(
                &sk,
                &cfg,
                &mut state,
                &mut Pose::from_rest(&sk),
                DT,
                Vec3::ZERO,
            );
            let resolved = obb.resolve(Affine3A::IDENTITY);
            close(resolved.resolve_point(tip, 0.0, Vec3::Y), tip);
            assert!(abs(tip.x) < 1e-5);
        }

        // 2. Contact push crossing pivot does not cause 120°/180° flip (P2-4).
        {
            let mut node = SpringNodeConfig::new(HAIR, None, Vec3::Y);
            node.limit = JointLimit::Cone {
                max_angle: Radians::from_degrees(120.0),
                local_frame: Quat::IDENTITY,
            };
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = None;
            rb.add_chain(SpringChainConfig::new([node]));
            rb.add_collider(SpringColliderConfig {
                bone: HEAD,
                shape: ColliderShape::Sphere {
                    offset: Vec3::Y * 1.1,
                    radius: 1.2,
                    inside: false,
                },
            });
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let tip = step(
                &sk,
                &cfg,
                &mut state,
                &mut Pose::from_rest(&sk),
                DT,
                Vec3::ZERO,
            );
            assert!(vec3_length(tip - Vec3::Y * 1.1) >= 1.2 - 1e-5, "{tip:?}");
            // Optimal deflection is acos(0.35) ≈ 1.2132 rad (69.5°), NOT 120°!
            assert!(
                abs(vec3_angle_between(tip, Vec3::Y) - acos(0.35)) < 1e-3,
                "unexpected flip: tip={tip:?} angle={}",
                vec3_angle_between(tip, Vec3::Y)
            );
        }

        // 3. InitialRestPose branching parent uses animated rotation consistently (P2-5).
        {
            let mut sb = SkeletonBuilder::new(Default::default());
            sb.add_bone(None, Transform::IDENTITY); // 0: branching parent
            sb.add_bone(Some(0), Transform::from_translation(Vec3::Y)); // 1: child A
            sb.add_bone(Some(0), Transform::from_translation(Vec3::NEG_Y)); // 2: child B
            let sk_br = sb.build().unwrap().0;
            let mut c = SpringChainConfig::new([
                SpringNodeConfig::new(BoneId(0), None, Vec3::Y),
                SpringNodeConfig::new(BoneId(1), Some(0), Vec3::X),
                SpringNodeConfig::new(BoneId(2), Some(0), Vec3::X),
            ]);
            c.target_pose = TargetPoseSource::InitialRestPose;
            let mut rb = SpringRigBuilder::new(&sk_br);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = None;
            rb.add_chain(c);
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let mut pose = Pose::from_rest(&sk_br);
            pose.set_local_rotation(&sk_br, BoneId(0), Quat::from_xyzw(0.5, 0.5, 0.5, 0.5));
            step_spring_bones(
                &sk_br,
                &mut pose,
                &cfg,
                &mut state,
                &ExternalForceInput::default(),
                DT,
                &mut NoopDebugSink,
            );
            let fk_tip = pose.model_lazy(&sk_br, BoneId(1)).transform_point3(Vec3::X);
            close(fk_tip, state.nodes[1].curr_pos);
        }

        // 4. Negative EllipticalCone extents are NOT falsely locked (P2-6).
        {
            let mut node = SpringNodeConfig::new(HAIR, None, Vec3::Y);
            node.limit = JointLimit::EllipticalCone {
                min_x: Radians(-0.6),
                max_x: Radians(-0.6),
                min_z: Radians(-0.6),
                max_z: Radians(-0.6),
                local_frame: Quat::IDENTITY,
            };
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = None;
            rb.add_chain(SpringChainConfig::new([node]));
            rb.add_collider(SpringColliderConfig {
                bone: HEAD,
                shape: ColliderShape::Sphere {
                    offset: Vec3::Y,
                    radius: 0.3,
                    inside: false,
                },
            });
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let tip = step(
                &sk,
                &cfg,
                &mut state,
                &mut Pose::from_rest(&sk),
                DT,
                Vec3::ZERO,
            );
            assert!(vec3_length(tip - Vec3::Y) >= 0.3 - 1e-5, "{tip:?}");
        }

        // 5. Extreme anisotropic scale rejects overflowing candidates and picks finite Z escape (P2-7).
        {
            let mut sb = SkeletonBuilder::new(Default::default());
            sb.add_bone(None, Transform::from_scale(Vec3::new(5e37, 1.0, 1.0)));
            sb.add_bone(Some(0), Transform::IDENTITY);
            let sk_big = sb.build().unwrap().0;
            let mut rb = SpringRigBuilder::new(&sk_big);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = None;
            rb.substep.constraint_iterations = 1;
            rb.add_chain(SpringChainConfig::new([SpringNodeConfig::new(
                BoneId(1),
                None,
                Vec3::Y * 1000.0,
            )]));
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let mut pose = Pose::from_rest(&sk_big);
            let plane = [ExternalSpringCollider {
                shape: ColliderShape::HalfSpacePlane {
                    offset: Vec3::Y * 999.0,
                    normal: Vec3::NEG_Y,
                },
                world_transform: Affine3A::IDENTITY,
            }];
            step_spring_bones(
                &sk_big,
                &mut pose,
                &cfg,
                &mut state,
                &ExternalForceInput {
                    external_colliders: &plane,
                    ..Default::default()
                },
                DT,
                &mut NoopDebugSink,
            );
            assert!(state.initialized);
            let tip = pose
                .model_lazy(&sk_big, BoneId(1))
                .transform_point3(Vec3::Y * 1000.0);
            assert!(tip.is_finite() && tip.y <= 999.0 + 1e-3, "{tip:?}");
        }

        // 6. Near-antiparallel slerp_unit keeps the exact rotation plane (P2-8 & R2 P2-6).
        {
            let a = Vec3::Y;
            let b = Vec3::new(sin(0.0002), -cos(0.0002), 0.0);
            let mid = slerp_unit(a, b, 0.5);
            assert!(mid.x > 0.999 && abs(mid.z) < 1e-4, "{mid:?}");
            assert_eq!(slerp_unit(a, b, 0.0), a);
            assert_eq!(slerp_unit(a, b, 1.0), b);

            // Non-axis f32 unit pair whose f64 norm^2 differs from 1 by ~1 ULP:
            let na = Vec3::new(0.052335955, 0.9986295, 0.0);
            let nb = Vec3::new(-0.052335955, -0.9986295, 1e-8);
            let nmid = slerp_unit(na, nb, 0.5);
            assert!(nmid.z > 0.999, "non-axis slerp drifted: {nmid:?}");
        }
    }

    #[test]
    fn round2_audit_counterexamples_shallow_pivot_22deg_anisotropic_xpbd_and_scaled_obb() {
        // 1. Shallow embedded pivot (< EPS) must not amplify into a 60° deflection (R2 P1-1).
        {
            let mut sb = SkeletonBuilder::new(Default::default());
            sb.add_bone(None, Transform::IDENTITY);
            sb.add_bone(Some(0), Transform::from_translation(Vec3::Y * 0.5));
            let sk = sb.build().unwrap().0;
            let mut node = SpringNodeConfig::new(BoneId(1), None, Vec3::Y);
            node.limit = JointLimit::Hinge {
                min_angle: Radians(-1.4),
                max_angle: Radians(1.4),
                local_frame: Quat::IDENTITY,
            };
            let mut c = SpringChainConfig::new([node]);
            c.collide_rods = true;
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = None;
            rb.add_chain(c);
            rb.add_collider(SpringColliderConfig {
                bone: BoneId(0),
                shape: ColliderShape::Sphere {
                    offset: Vec3::Y * 0.4375,
                    radius: 0.062500246,
                    inside: false,
                },
            });
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let mut pose = Pose::from_rest(&sk);
            step_spring_bones(
                &sk,
                &mut pose,
                &cfg,
                &mut state,
                &ExternalForceInput::default(),
                DT,
                &mut NoopDebugSink,
            );
            close(
                pose.model_lazy(&sk, BoneId(1)).transform_point3(Vec3::Y),
                Vec3::Y * 1.5,
            );
        }

        // 2. Arbitrary 22.5° rotated anisotropic parent A = diag(3, 1, 0.5) * Ry(22.5°) (R2 P1-2).
        {
            let mut sb = SkeletonBuilder::new(Default::default());
            sb.add_bone(None, Transform::from_scale(Vec3::new(3.0, 1.0, 0.5)));
            sb.add_bone(
                Some(0),
                Transform::from_rotation(quat_from_axis_angle(Vec3::Y, FRAC_PI_2 * 0.25)),
            );
            sb.add_bone(Some(1), Transform::IDENTITY);
            let sk = sb.build().unwrap().0;
            let mut node = SpringNodeConfig::new(BoneId(2), None, Vec3::Y);
            node.limit = JointLimit::Cone {
                max_angle: Radians(FRAC_PI_2),
                local_frame: Quat::IDENTITY,
            };
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = None;
            rb.add_chain(SpringChainConfig::new([node]));
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let mut pose = Pose::from_rest(&sk);
            let sphere = [ExternalSpringCollider {
                shape: ColliderShape::Sphere {
                    offset: Vec3::ZERO,
                    radius: 0.46,
                    inside: true,
                },
                world_transform: Affine3A::from_translation(Vec3::Y * 0.45),
            }];
            step_spring_bones(
                &sk,
                &mut pose,
                &cfg,
                &mut state,
                &ExternalForceInput {
                    external_colliders: &sphere,
                    ..Default::default()
                },
                DT,
                &mut NoopDebugSink,
            );
            let tip = pose.model_lazy(&sk, BoneId(2)).transform_point3(Vec3::Y);
            assert!(
                vec3_length(tip - Vec3::Y * 0.45) <= 0.46 + 1e-5,
                "missed 22.5 deg interior pocket: tip={tip:?} dist={}",
                vec3_length(tip - Vec3::Y * 0.45)
            );
        }

        // 3. Unrelated XPBD link never alters pivot-crossing cone angle (R2 P1-3) or Hinge speed cap (R2 P2-3).
        {
            let mut sb = SkeletonBuilder::new(Default::default());
            sb.add_bone(None, Transform::IDENTITY);
            sb.add_bone(Some(0), Transform::IDENTITY); // 1: test bone
            sb.add_bone(Some(0), Transform::from_translation(Vec3::X * 10.0)); // 2
            sb.add_bone(Some(0), Transform::from_translation(Vec3::X * 11.0)); // 3
            let sk = sb.build().unwrap().0;

            let run_cone = |with_xpbd: bool| {
                let mut n0 = SpringNodeConfig::new(BoneId(1), None, Vec3::Y);
                n0.limit = JointLimit::Cone {
                    max_angle: Radians::from_degrees(120.0),
                    local_frame: Quat::IDENTITY,
                };
                let mut c = SpringChainConfig::new([
                    n0,
                    SpringNodeConfig::new(BoneId(2), None, Vec3::Y),
                    SpringNodeConfig::new(BoneId(3), None, Vec3::Y),
                ]);
                if with_xpbd {
                    c.constraints.push(XpbdDistanceConstraintConfig {
                        node_a: 1,
                        node_b: 2,
                        rest_length: 1.0,
                        compliance: 0.0,
                    });
                }
                let mut rb = SpringRigBuilder::new(&sk);
                rb.substep.interpolate_output = false;
                rb.substep.max_angular_speed = None;
                rb.add_chain(c);
                rb.add_collider(SpringColliderConfig {
                    bone: BoneId(0),
                    shape: ColliderShape::Sphere {
                        offset: Vec3::Y * 1.1,
                        radius: 1.2,
                        inside: false,
                    },
                });
                let cfg = rb.build().unwrap();
                let mut state = SpringRigState::new(&cfg);
                let mut pose = Pose::from_rest(&sk);
                step_spring_bones(
                    &sk,
                    &mut pose,
                    &cfg,
                    &mut state,
                    &ExternalForceInput::default(),
                    DT,
                    &mut NoopDebugSink,
                );
                pose.local(BoneId(1)).rotation
            };
            let ra = run_cone(false);
            let rb = run_cone(true);
            assert_eq!(
                ra.to_array().map(f32::to_bits),
                rb.to_array().map(f32::to_bits)
            );

            let run_hinge = |with_xpbd: bool| {
                let mut n0 = SpringNodeConfig::new(BoneId(1), None, Vec3::Y);
                n0.limit = JointLimit::Hinge {
                    min_angle: Radians(-PI),
                    max_angle: Radians(PI),
                    local_frame: Quat::IDENTITY,
                };
                let mut c = SpringChainConfig::new([
                    n0,
                    SpringNodeConfig::new(BoneId(2), None, Vec3::Y),
                    SpringNodeConfig::new(BoneId(3), None, Vec3::Y),
                ]);
                if with_xpbd {
                    c.constraints.push(XpbdDistanceConstraintConfig {
                        node_a: 1,
                        node_b: 2,
                        rest_length: 1.0,
                        compliance: 0.0,
                    });
                }
                let mut rb = SpringRigBuilder::new(&sk);
                rb.substep.interpolate_output = false;
                rb.add_chain(c);
                let cfg = rb.build().unwrap();
                let mut state = SpringRigState::new(&cfg);
                let mut pose = Pose::from_rest(&sk);
                step_spring_bones(
                    &sk,
                    &mut pose,
                    &cfg,
                    &mut state,
                    &ExternalForceInput {
                        constant_wind: Vec3::new(3600.0, 0.0, 3600.0),
                        ..Default::default()
                    },
                    DT,
                    &mut NoopDebugSink,
                );
                pose.local(BoneId(1)).rotation
            };
            assert_eq!(
                run_hinge(false).to_array().map(f32::to_bits),
                run_hinge(true).to_array().map(f32::to_bits)
            );
        }

        // 4. Child XPBD rod with max_angular_speed = 0 stays stationary (R2 P1-4), and locked
        // Cone(0) XPBD rod with midspan collide_rods never pushes neighbor B (R2 P2-1).
        {
            let mut sb = SkeletonBuilder::new(Default::default());
            sb.add_bone(None, Transform::IDENTITY); // 0: root
            sb.add_bone(Some(0), Transform::from_translation(Vec3::NEG_Y)); // 1: parent of A
            sb.add_bone(Some(1), Transform::from_translation(Vec3::Y)); // 2: child A at origin
            sb.add_bone(Some(0), Transform::from_translation(Vec3::X)); // 3: free B at X
            let sk = sb.build().unwrap().0;

            let p_node = SpringNodeConfig::new(BoneId(1), None, Vec3::Y);
            let mut a_node = SpringNodeConfig::new(BoneId(2), Some(0), Vec3::Y);
            a_node.gravity_dir = Vec3::X;
            a_node.gravity_accel = 1800.0;
            let b_node = SpringNodeConfig::new(BoneId(3), None, Vec3::Y);
            let mut c = SpringChainConfig::new([p_node, a_node, b_node]);
            c.constraints.push(XpbdDistanceConstraintConfig {
                node_a: 1,
                node_b: 2,
                rest_length: 1.0,
                compliance: 0.0,
            });
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = Some(0.0);
            rb.add_chain(c);
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let mut pose = Pose::from_rest(&sk);
            step_spring_bones(
                &sk,
                &mut pose,
                &cfg,
                &mut state,
                &ExternalForceInput::default(),
                DT,
                &mut NoopDebugSink,
            );
            close(state.nodes[1].curr_pos, Vec3::Y);
            close(state.nodes[2].curr_pos, Vec3::new(1.0, 1.0, 0.0));

            // Locked Cone(0) rod with collide_rods=true midspan sphere must not push B.
            let mut a_locked = SpringNodeConfig::new(BoneId(2), None, Vec3::Y);
            a_locked.limit = JointLimit::Cone {
                max_angle: Radians::ZERO,
                local_frame: Quat::IDENTITY,
            };
            let b_free = SpringNodeConfig::new(BoneId(3), None, Vec3::Y);
            let mut c2 = SpringChainConfig::new([a_locked, b_free]);
            c2.collide_rods = true;
            c2.constraints.push(XpbdDistanceConstraintConfig {
                node_a: 0,
                node_b: 1,
                rest_length: 1.0,
                compliance: 0.0,
            });
            let mut rb2 = SpringRigBuilder::new(&sk);
            rb2.substep.interpolate_output = false;
            rb2.substep.max_angular_speed = None;
            rb2.add_chain(c2);
            rb2.add_collider(SpringColliderConfig {
                bone: BoneId(0),
                shape: ColliderShape::Sphere {
                    offset: Vec3::new(-0.1, 0.5, 0.0),
                    radius: 0.2,
                    inside: false,
                },
            });
            let cfg2 = rb2.build().unwrap();
            let mut state2 = SpringRigState::new(&cfg2);
            let mut pose2 = Pose::from_rest(&sk);
            step_spring_bones(
                &sk,
                &mut pose2,
                &cfg2,
                &mut state2,
                &ExternalForceInput::default(),
                DT,
                &mut NoopDebugSink,
            );
            close(state2.nodes[0].curr_pos, Vec3::Y);
            close(state2.nodes[1].curr_pos, Vec3::new(1.0, 1.0, 0.0));
        }

        // 5. Seeded child followed by 90° animated rotation still obeys max_angular_speed = 0 (R2 P2-2).
        {
            let mut sb = SkeletonBuilder::new(Default::default());
            sb.add_bone(None, Transform::IDENTITY);
            sb.add_bone(Some(0), Transform::from_translation(Vec3::Y));
            let sk = sb.build().unwrap().0;
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = Some(0.0);
            rb.add_chain(SpringChainConfig::new([
                SpringNodeConfig::new(BoneId(0), None, Vec3::Y),
                SpringNodeConfig::new(BoneId(1), Some(0), Vec3::Y),
            ]));
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let mut pose = Pose::from_rest(&sk);
            step_spring_bones(
                &sk,
                &mut pose,
                &cfg,
                &mut state,
                &ExternalForceInput::default(),
                0.0,
                &mut NoopDebugSink,
            );
            pose.set_local_rotation(&sk, BoneId(1), quat_from_axis_angle(Vec3::Z, FRAC_PI_2));
            step_spring_bones(
                &sk,
                &mut pose,
                &cfg,
                &mut state,
                &ExternalForceInput::default(),
                DT,
                &mut NoopDebugSink,
            );
            close(
                pose.model_lazy(&sk, BoneId(1)).transform_point3(Vec3::Y),
                Vec3::Y * 2.0,
            );
        }

        // 6. Non-uniform parent A = diag(1, 1, 2) + thin rotated OBB on Hinge[-1, 1] via Aᵀn (R2 P2-4).
        {
            let mut sb = SkeletonBuilder::new(Default::default());
            sb.add_bone(None, Transform::from_scale(Vec3::new(1.0, 1.0, 2.0)));
            sb.add_bone(Some(0), Transform::IDENTITY);
            let sk = sb.build().unwrap().0;
            let mut node = SpringNodeConfig::new(BoneId(1), None, Vec3::Y);
            node.limit = JointLimit::Hinge {
                min_angle: Radians(-1.0),
                max_angle: Radians(1.0),
                local_frame: Quat::IDENTITY,
            };
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = None;
            rb.add_chain(SpringChainConfig::new([node]));
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let mut pose = Pose::from_rest(&sk);
            let obb = ExternalSpringCollider {
                shape: ColliderShape::Obb {
                    offset: Vec3::ZERO,
                    rotation: quat_from_axis_angle(Vec3::X, 0.23881165),
                    half_extents: Vec3::new(0.00005, 1.0806581, 3.0),
                },
                world_transform: Affine3A::IDENTITY,
            };
            step_spring_bones(
                &sk,
                &mut pose,
                &cfg,
                &mut state,
                &ExternalForceInput {
                    external_colliders: &[obb],
                    ..Default::default()
                },
                DT,
                &mut NoopDebugSink,
            );
            let tip = pose.model_lazy(&sk, BoneId(1)).transform_point3(Vec3::Y);
            let resolved = obb.resolve(None).unwrap();
            close(resolved.resolve_point(tip, 0.0, Vec3::Y), tip);
        }

        // 7. Overflowing d_ref rescues to finite fallback without discarding state (R2 P2-5).
        {
            let mut sb = SkeletonBuilder::new(Default::default());
            sb.add_bone(None, Transform::from_scale(Vec3::new(5e37, 1.0, 1.0)));
            sb.add_bone(Some(0), Transform::IDENTITY);
            let sk = sb.build().unwrap().0;
            let mut node = SpringNodeConfig::new(BoneId(1), None, Vec3::Y * 1000.0);
            node.gravity_dir = Vec3::NEG_Y;
            node.gravity_accel = 1000.0;
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.fixed_dt = 1.0;
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = None;
            rb.add_chain(SpringChainConfig::new([node]));
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let mut pose = Pose::from_rest(&sk);
            let plane = [ExternalSpringCollider {
                shape: ColliderShape::HalfSpacePlane {
                    offset: Vec3::ZERO,
                    normal: Vec3::NEG_X,
                },
                world_transform: Affine3A::IDENTITY,
            }];
            step_spring_bones(
                &sk,
                &mut pose,
                &cfg,
                &mut state,
                &ExternalForceInput {
                    constant_wind: Vec3::X * 5e37,
                    external_colliders: &plane,
                    ..Default::default()
                },
                1.0,
                &mut NoopDebugSink,
            );
            assert!(state.initialized);
            let tip = pose
                .model_lazy(&sk, BoneId(1))
                .transform_point3(Vec3::Y * 1000.0);
            assert!(tip.is_finite() && tip.x <= 1e-3, "{tip:?}");
        }

        // 8. Tiny non-zero EllipticalCone (8e-7 rad) on 1e6 rod retains its observable DOF (R2 P2-7).
        {
            let sk = simple();
            let mut node = SpringNodeConfig::new(HAIR, None, Vec3::Y * 1e6);
            node.limit = JointLimit::EllipticalCone {
                min_x: Radians(8e-7),
                max_x: Radians(8e-7),
                min_z: Radians::ZERO,
                max_z: Radians::ZERO,
                local_frame: Quat::IDENTITY,
            };
            let mut rb = SpringRigBuilder::new(&sk);
            rb.substep.interpolate_output = false;
            rb.substep.max_angular_speed = None;
            rb.add_chain(SpringChainConfig::new([node]));
            let cfg = rb.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let mut pose = Pose::from_rest(&sk);
            let plane = [ExternalSpringCollider {
                shape: ColliderShape::HalfSpacePlane {
                    offset: Vec3::Z * 0.5,
                    normal: Vec3::Z,
                },
                world_transform: Affine3A::IDENTITY,
            }];
            step_spring_bones(
                &sk,
                &mut pose,
                &cfg,
                &mut state,
                &ExternalForceInput {
                    external_colliders: &plane,
                    ..Default::default()
                },
                DT,
                &mut NoopDebugSink,
            );
            let tip = pose.model_lazy(&sk, HAIR).transform_point3(Vec3::Y * 1e6);
            assert!(tip.z >= 0.5 - 1e-3, "tiny elliptical DOF locked: {tip:?}");
        }
    }
}
