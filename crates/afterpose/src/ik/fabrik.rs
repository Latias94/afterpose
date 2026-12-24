//! Constrained FABRIK and shared iterative chain machinery.
//!
//! [`apply_fabrik`] alternates a backward reach toward the model-space target and a
//! forward pass anchored at the root. [`apply_fabrik_tree`] also translates a common
//! ancestor to reconcile multiple goals. For rollback, prefer fresh input locals via
//! [`ChainIkInitMode::Deterministic`]. Incremental solves read the previous scratch state.

use super::{arc, norm, point, position, preview_model, preview_parent, unit};
use crate::math::*;
use crate::{BoneDirection, BoneId, JointLimit, Pose, Radians, Skeleton, SolverScratch};
use alloc::boxed::Box;
use glam::{Affine3A, Mat3A, Quat, Vec3};

/// Source of the first trial rotations. Use [`Self::Deterministic`] for replay from fresh samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ChainIkInitMode {
    /// Start from this frame's input pose, independent of scratch history.
    #[default]
    Deterministic,
    /// Seed from the previous solve's locals when the chain matches. Dedicate
    /// one scratch buffer per chain to retain the warm start across frames.
    Incremental,
}

/// Local rotation policy for one pivot in an iterative IK chain.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChainIkJointConfig {
    /// Joint in the skeleton used for this solve.
    pub bone: BoneId,
    /// Hard rest-relative angular bound applied to trial rotations.
    pub limit: JointLimit,
    /// Fraction of each proposed angular step, clamped to `[0, 1]`.
    pub weight: f32,
}

/// Adjacent joints in root-to-tip order. Without an extension the last joint
/// is a position marker and its local rotation is preserved.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[doc(alias = "fabrik")]
#[doc(alias = "ccd")]
pub struct ChainIkConfig {
    /// Nonempty path of direct parent-child links, starting at the anchored joint.
    pub joints: Box<[ChainIkJointConfig]>,
    /// Optional terminal segment in the last joint's local coordinates.
    pub extend_end_bone: Option<(BoneDirection, f32)>,
    /// Maximum sweeps per solve. Zero evaluates the input pose without iterating.
    pub max_iterations: u32,
    /// Acceptable tip-to-goal distance in model units. Negative values and NaN become zero.
    pub tolerance: f32,
    /// Per-joint step cap per iteration. Hard limits take precedence.
    pub max_angular_delta: Option<Radians>,
    /// Choose fresh animation locals or a matching warm start from solver scratch.
    pub init_mode: ChainIkInitMode,
}

/// Convergence report for FABRIK or cyclic coordinate descent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChainIkResult {
    /// Whether the finite final tip error lies within the requested tolerance.
    pub reached: bool,
    /// Sweeps performed, zero for an invalid chain or an already satisfied goal.
    pub iterations: u32,
    /// Measured after FK, or infinity for an invalid chain or target.
    pub final_distance: f32,
}

impl ChainIkConfig {
    fn valid(&self, skeleton: &Skeleton) -> bool {
        !self.joints.is_empty()
            && self.joints.iter().all(|j| j.bone.index() < skeleton.len())
            && self
                .joints
                .windows(2)
                .all(|pair| skeleton.parent(pair[1].bone) == Some(pair[0].bone))
            && self
                .extend_end_bone
                .is_none_or(|(_, l)| l.is_finite() && l >= 0.0)
    }

    fn extension(&self, skeleton: &Skeleton) -> Option<Vec3> {
        let (dir, len) = self.extend_end_bone?;
        Some(skeleton.resolve_bone_direction(self.joints.last()?.bone, dir) * len)
    }
}

// Trees keep all branches in the same preallocated buffers. Each pass borrows
// only the slices for the branch being solved.
pub(super) struct ChainWork<'a> {
    pub chain: &'a [BoneId],
    pub positions: &'a mut [Vec3],
    pub rotations: &'a mut [Quat],
    pub lengths: &'a mut [f32],
    forward_axes: &'a mut [Vec3],
    pub sweep_input: &'a mut [Quat],
}

#[derive(Clone, Copy)]
struct ChainFrame {
    parent: Affine3A,
    root: Vec3,
    extension: Option<Vec3>,
}

impl ChainFrame {
    fn load(skeleton: &Skeleton, pose: &Pose, cfg: &ChainIkConfig) -> Self {
        let base = cfg.joints[0].bone;
        Self {
            root: position(preview_model(skeleton, pose, base)),
            parent: preview_parent(skeleton, pose, base),
            extension: cfg.extension(skeleton),
        }
    }
}

pub(super) struct Chain<'a> {
    pub skeleton: &'a Skeleton,
    pub cfg: &'a ChainIkConfig,
    pub work: ChainWork<'a>,
    pub(super) parent: Affine3A,
    root: Vec3,
    pub(super) extension: Option<Vec3>,
    finite_fk: bool,
}

impl<'a> Chain<'a> {
    fn new(
        skeleton: &'a Skeleton,
        pose: &Pose,
        cfg: &'a ChainIkConfig,
        work: &'a mut SolverScratch,
    ) -> Self {
        let frame = ChainFrame::load(skeleton, pose, cfg);
        let n = cfg.segment_count();
        let warm = cfg.init_mode == ChainIkInitMode::Incremental
            && cfg.max_iterations > 0
            && work.rotations.len() == n
            && work
                .chain
                .iter()
                .copied()
                .eq(cfg.joints.iter().map(|j| j.bone));
        work.chain.clear();
        work.chain.extend(cfg.joints.iter().map(|j| j.bone));
        work.positions.resize(n + 1, Vec3::ZERO);
        work.rotations.resize(n, Quat::IDENTITY);
        work.forward_axes.resize(n, Vec3::ZERO);
        work.lengths.resize(n, 0.0);
        work.rest_globals.resize(n, Quat::IDENTITY);
        for (i, joint) in cfg.joints.iter().take(n).enumerate() {
            if !warm || joint.weight <= 0.0 {
                work.rotations[i] = pose.local(joint.bone).rotation;
            }
        }
        let mut chain = Self {
            skeleton,
            cfg,
            work: ChainWork {
                chain: &work.chain,
                positions: &mut work.positions,
                rotations: &mut work.rotations,
                lengths: &mut work.lengths,
                forward_axes: &mut work.forward_axes,
                sweep_input: &mut work.rest_globals,
            },
            parent: frame.parent,
            root: frame.root,
            extension: frame.extension,
            finite_fk: true,
        };
        chain.init_axes(pose);
        chain.project_initial(pose);
        chain
    }

    fn branch(
        skeleton: &'a Skeleton,
        cfg: &'a ChainIkConfig,
        frame: ChainFrame,
        work: &'a mut SolverScratch,
        joint: usize,
        segment: usize,
    ) -> Self {
        let n = cfg.segment_count();
        let range = segment..segment + n;
        Self {
            skeleton,
            cfg,
            work: ChainWork {
                chain: &work.chain[joint..joint + cfg.joints.len()],
                positions: &mut work.positions[joint..=joint + n],
                rotations: &mut work.input_locals[range.clone()],
                lengths: &mut work.lengths[range.clone()],
                forward_axes: &mut work.forward_axes[range.clone()],
                sweep_input: &mut work.rest_globals[range],
            },
            parent: frame.parent,
            root: frame.root,
            extension: frame.extension,
            finite_fk: true,
        }
    }

    fn init_axes(&mut self, pose: &Pose) {
        for (i, axis) in self.work.forward_axes.iter_mut().enumerate() {
            let bone = self.work.chain[i];
            let child = match self.work.chain.get(i + 1) {
                Some(&next) => pose.local(next).translation,
                None => self.extension.unwrap(),
            };
            *axis = vec3_normalize_or(
                pose.local(bone).scale * child,
                self.skeleton.default_axis(bone),
            );
        }
    }

    fn project_initial(&mut self, pose: &Pose) {
        // A pose that already touches the target may still violate its limits.
        if self.cfg.max_iterations > 0 {
            for (i, joint) in self
                .cfg
                .joints
                .iter()
                .take(self.work.rotations.len())
                .enumerate()
            {
                if joint.weight > 0.0 && !joint.limit.is_none() {
                    self.work.rotations[i] = self.constrain(i, self.work.rotations[i]);
                }
            }
        }
        self.project(pose);
    }

    /// Forward kinematics from the current trial locals. No pose writes until
    /// the solve is complete, even for a capped or constrained chain.
    pub(super) fn project(&mut self, pose: &Pose) {
        self.finite_fk = true;
        let mut parent = self.parent;
        for (i, joint) in self.cfg.joints.iter().enumerate() {
            let mut local = pose.local(joint.bone);
            if let Some(rotation) = self.work.rotations.get(i) {
                local.rotation = *rotation;
            }
            parent *= local.to_affine3a();
            self.finite_fk &= parent.is_finite();
            self.work.positions[i] = position(parent);
        }
        if let Some(extension) = self.extension {
            self.work.positions[self.cfg.joints.len()] = point(parent, extension);
        }
        for (len, pair) in self
            .work
            .lengths
            .iter_mut()
            .zip(self.work.positions.windows(2))
        {
            *len = norm(pair[1] - pair[0]);
        }
    }

    pub(super) fn step(&self, i: usize, desired: Quat) -> Quat {
        let joint = self.cfg.joints[i];
        let current = self.work.rotations[i];
        let mut t = clamp(joint.weight, 0.0, 1.0);
        if t == 0.0 {
            return current;
        }
        if let Some(cap) = self.cfg.max_angular_delta {
            let angle = quat_angle_between(current, desired);
            if angle > 0.0 {
                t = t.min(cap.get().max(0.0) / angle);
            }
        }
        self.constrain(i, quat_slerp(current, desired, t))
    }

    pub(super) fn constrain(&self, i: usize, next: Quat) -> Quat {
        let joint = self.cfg.joints[i];
        if joint.limit.is_none() {
            return next;
        }
        let rest = self.skeleton.rest_local(joint.bone).rotation;
        let delta = joint.limit.clamp_rotation(
            quat_mul(rest.conjugate(), next),
            self.work.forward_axes[i],
            self.skeleton.coord_system().handedness,
        );
        quat_normalize(quat_mul(rest, delta))
    }

    // Signed rotation axis in the joint's parent space. The allowed hinge
    // direction changes with both the interval and the host handedness.
    pub(super) fn bend_axis(&self, i: usize) -> Vec3 {
        let joint = self.cfg.joints[i];
        let sign = match joint.limit {
            JointLimit::Hinge {
                min_angle,
                max_angle,
                ..
            } => {
                let side = if min_angle.get() + max_angle.get() < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                side * self.skeleton.coord_system().handedness.sign()
            }
            _ => 1.0,
        };
        let frame = quat_mul(
            JointLimit::canonical_axis_rotation(self.work.forward_axes[i]),
            joint.limit.local_frame(),
        );
        let rest = self.skeleton.rest_local(joint.bone).rotation;
        quat_mul_vec3(quat_mul(rest, frame), Vec3::X * sign)
    }

    // Probe the constrained step itself so a fixed hinge, zero cone, twist-only
    // joint or zero lever cannot consume the seed. CCD prefers the distal pair.
    pub(super) fn bend_pair(&self, distal: bool) -> Option<(usize, usize, Vec3)> {
        let tip = self.work.lengths.len();
        let mut first = None;
        let mut pair = None;
        for i in 0..tip {
            if self.cfg.joints[i].weight <= 0.0
                || self.cfg.joints[i].limit.locks_direction()
                || self.work.lengths[i] <= EPS
                || norm(self.work.positions[tip] - self.work.positions[i]) <= EPS
            {
                continue;
            }
            let current = self.work.rotations[i];
            let forward = quat_mul_vec3(current, self.work.forward_axes[i]);
            let preferred = self.bend_axis(i);
            let other = vec3_cross(preferred, forward);
            let Some(axis) = [preferred, -preferred, other, -other]
                .into_iter()
                .find(|&axis| {
                    let trial = self.step(i, quat_mul(quat_from_axis_angle(axis, 0.25), current));
                    vec3_length_sq(quat_mul_vec3(trial, self.work.forward_axes[i]) - forward)
                        > EPS_SQ
                })
            else {
                continue;
            };
            if let Some(j) =
                first.filter(|&j| norm(self.work.positions[i] - self.work.positions[j]) > EPS)
            {
                pair = Some((j, i, axis));
                if !distal {
                    break;
                }
            }
            first = Some(i);
        }
        pair
    }

    // A rest-space limit acts after undoing the entire parent linear map,
    // including reflection and stretch. Return the accepted parent direction.
    fn direction(&self, i: usize, in_parent: Vec3) -> Vec3 {
        let joint = self.cfg.joints[i];
        let rest = self.skeleton.rest_local(joint.bone).rotation;
        let local = quat_mul_vec3(rest.conjugate(), unit(in_parent).unwrap_or(Vec3::ZERO));
        let clamped = joint.limit.clamp_direction(
            local,
            self.work.forward_axes[i],
            self.skeleton.coord_system().handedness,
        );
        quat_mul_vec3(rest, clamped)
    }

    fn local_linear(&self, pose: &Pose, i: usize) -> Mat3A {
        let mut local = pose.local(self.work.chain[i]);
        local.rotation = self.work.rotations[i];
        local.to_affine3a().matrix3
    }

    fn backward(&mut self, pose: &Pose, target: Vec3) {
        let n = self.work.lengths.len();
        self.work.positions[0] = self.backward_span(pose, 0..n, self.parent.matrix3, target);
    }

    // Cache a short run of parent matrices on the stack. Split longer chains
    // in half to bound stack depth without rebuilding every prefix per joint.
    fn backward_span(
        &mut self,
        pose: &Pose,
        span: core::ops::Range<usize>,
        parent: Mat3A,
        mut tail: Vec3,
    ) -> Vec3 {
        const BLOCK: usize = 16;
        let start = span.start;
        if span.len() > BLOCK {
            let mid = start + span.len() / 2;
            let next = (start..mid).fold(parent, |m, i| m * self.local_linear(pose, i));
            tail = self.backward_span(pose, mid..span.end, next, tail);
            return self.backward_span(pose, start..mid, parent, tail);
        }
        let mut parents = [parent; BLOCK];
        for j in 1..span.len() {
            parents[j] = parents[j - 1] * self.local_linear(pose, start + j - 1);
        }
        for i in span.rev() {
            let head = self.work.positions[i];
            let joint = self.cfg.joints[i];
            let linear = parents[i - start];
            let original = self.work.positions[i + 1] - head;
            let segment = if joint.weight <= 0.0 || self.cfg.max_iterations == 0 {
                original
            } else if joint.limit.is_none() && tail != head {
                unit(tail - head).unwrap_or(Vec3::ZERO) * self.work.lengths[i]
            } else if let Some(inv) = try_invert_mat3a(linear) {
                let accepted = self.direction(i, mat3a_mul_vec3(inv, tail - head));
                let child = self
                    .work
                    .chain
                    .get(i + 1)
                    .map_or_else(|| self.extension.unwrap(), |&b| pose.local(b).translation);
                let length = norm(pose.local(joint.bone).scale * child);
                mat3a_mul_vec3(linear, accepted * length)
            } else {
                original
            };
            self.work.positions[i + 1] = tail;
            tail -= segment;
        }
        tail
    }

    fn forward(&mut self, pose: &Pose, root_inverse: Option<Mat3A>) {
        self.work.positions[0] = self.root;
        let mut parent = self.parent;
        for i in 0..self.work.lengths.len() {
            let bone = self.work.chain[i];
            // A straight locked continuation moves rigidly with this pivot.
            // Aim at its far end to avoid alternating overshoot on the short link.
            let mut end = i + 1;
            if self.cfg.joints[i].weight > 0.0 && !self.cfg.joints[i].limit.locks_direction() {
                while end < self.work.lengths.len() {
                    let next = self.cfg.joints[end];
                    if next.weight > 0.0 && !next.limit.locks_direction() {
                        break;
                    }
                    let scale = pose.local(self.work.chain[end - 1]).scale;
                    let axis = vec3_normalize_or_zero(
                        scale
                            * quat_mul_vec3(self.work.rotations[end], self.work.forward_axes[end]),
                    );
                    if vec3_length_sq(axis - self.work.forward_axes[end - 1]) > EPS_SQ {
                        break;
                    }
                    end += 1;
                }
            }
            let dir = self.work.positions[end] - self.work.positions[i];

            let mut local = pose.local(bone);
            if self.work.lengths[i] > EPS {
                // Recover only the swing from the original animated local,
                // so reprojecting a curved chain never integrates axial roll.
                let input = local.rotation;
                let axis = self.work.forward_axes[i];
                let inverse = if i == 0 { root_inverse } else { None }
                    .or_else(|| try_invert_mat3a(parent.matrix3));
                let dir = unit(dir).unwrap_or(Vec3::ZERO);
                let in_parent = inverse.map_or(dir, |m| mat3a_mul_vec3(m, dir));
                let in_input = quat_mul_vec3(input.conjugate(), self.direction(i, in_parent));
                let (swing, _) = swing_twist_decompose(arc(axis, in_input, Vec3::X), axis);
                self.work.rotations[i] = self.step(i, quat_mul(input, swing));
            }
            local.rotation = self.work.rotations[i];
            parent *= local.to_affine3a();
            self.finite_fk &= parent.is_finite();
            // A cap, a locked joint or a hard stop can reject the proposed
            // direction. The next pivot is always the accepted FK tail.
            let tail = match self.work.chain.get(i + 1) {
                Some(&next) => pose.local(next).translation,
                None => self.extension.unwrap(),
            };
            self.work.positions[i + 1] = point(parent, tail);
        }
    }

    fn fabrik_pass(&mut self, pose: &Pose, target: Vec3) {
        let reach = self.work.lengths.iter().sum::<f32>();
        let distance = norm(target - self.root);
        // At full extension the usual alternating projections only converge
        // asymptotically. Seed the limiting straight line in one pass.
        if distance >= reach && distance > EPS {
            // Each joint aims independently from its accepted head.
            self.work.positions[1..].fill(target);
        } else {
            self.seed_bend(pose, target, distance, reach);
            self.backward(pose, target);
        }
        self.forward(pose, None);
        self.project(pose);
    }

    fn seed_bend(&mut self, pose: &Pose, target: Vec3, distance: f32, reach: f32) {
        // A perfectly straight chain with a goal on its interior has no
        // preferred bend plane. Seed one so the two projections can separate.
        let p = &self.work.positions;
        if p.len() > 2 && distance < reach - EPS {
            let direction = vec3_normalize_or(target - self.root, vec3_normalize(p[1] - self.root));
            if p.iter()
                .all(|&v| vec3_length_sq(vec3_cross(v - self.root, direction)) <= EPS_SQ)
            {
                let Some((first, pivot, axis)) = self.bend_pair(false) else {
                    return;
                };
                let parent =
                    (0..pivot).fold(self.parent.matrix3, |m, i| m * self.local_linear(pose, i));
                let Some(inv) = try_invert_mat3a(parent) else {
                    return;
                };
                // Cross in parent space so a reflected frame keeps the hinge side.
                let side = vec3_cross(mat3a_mul_vec3(inv, direction), axis);
                let side = vec3_normalize_or(
                    mat3a_mul_vec3(parent, side),
                    quat_mul_vec3(JointLimit::canonical_axis_rotation(direction), Vec3::Z),
                );
                // Translate the intervening locked span rigidly in the backward pass.
                let shift = side * (norm(p[pivot] - p[first]) * 0.25);
                for pos in &mut self.work.positions[first + 1..=pivot] {
                    *pos += shift;
                }
            }
        }
    }

    fn distance(&self, target: Vec3) -> f32 {
        norm(self.work.positions[self.work.lengths.len()] - target)
    }
}

pub(super) fn iterate(
    skeleton: &Skeleton,
    pose: &mut Pose,
    cfg: &ChainIkConfig,
    target: Vec3,
    scratch: &mut SolverScratch,
    pass: impl Fn(&mut Chain<'_>, &Pose, Vec3),
) -> ChainIkResult {
    if !cfg.valid(skeleton) || !target.is_finite() {
        return ChainIkResult {
            reached: false,
            iterations: 0,
            final_distance: f32::INFINITY,
        };
    }
    let mut chain = Chain::new(skeleton, pose, cfg, scratch);
    let result = run_passes(&mut chain, pose, target, pass);
    // A finite pivot does not guarantee a finite linear map. Reject the
    // entire trial before touching the pose and invalidate the warm start.
    if !chain.finite_fk {
        scratch.rotations.clear();
        return ChainIkResult {
            reached: false,
            final_distance: f32::INFINITY,
            ..result
        };
    }
    for (&bone, &rotation) in scratch.chain.iter().zip(&scratch.rotations) {
        if rotation != pose.local(bone).rotation {
            pose.set_local_rotation(skeleton, bone, rotation);
        }
    }
    pose.refresh_subtree(skeleton, scratch.chain[0]);
    result
}

fn run_passes(
    chain: &mut Chain<'_>,
    pose: &Pose,
    target: Vec3,
    pass: impl Fn(&mut Chain<'_>, &Pose, Vec3),
) -> ChainIkResult {
    let cfg = chain.cfg;
    let tolerance = cfg.tolerance.max(0.0);
    let mut iterations = 0;
    let mut final_distance = chain.distance(target);
    while chain.finite_fk
        && iterations < cfg.max_iterations
        && final_distance > tolerance
        && !chain.work.lengths.is_empty()
    {
        pass(chain, pose, target);
        iterations += 1;
        final_distance = chain.distance(target);
    }
    ChainIkResult {
        reached: final_distance.is_finite() && final_distance <= tolerance,
        iterations,
        final_distance,
    }
}

/// Solves a root-pinned chain. Preallocate [`SolverScratch::with_capacity`]
/// for the largest joint count to avoid growth during the solve. Invalid chains,
/// non-finite targets and non-finite trial FK matrices leave the pose untouched
/// and report infinite error. A valid trial is written back even outside tolerance.
#[doc(alias = "fabrik")]
pub fn apply_fabrik(
    skeleton: &Skeleton,
    pose: &mut Pose,
    cfg: &ChainIkConfig,
    target: Vec3,
    scratch: &mut SolverScratch,
) -> ChainIkResult {
    iterate(skeleton, pose, cfg, target, scratch, |chain, p, t| {
        chain.fabrik_pass(p, t)
    })
}

/// An independent branch rooted strictly below the translating sub-base.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TreeFabrikLimb {
    /// Adjacent joints in this branch, excluding the shared sub-base.
    pub chain: ChainIkConfig,
    /// Centroid weight. Zero and subnormal values disable this effector.
    pub weight: f32,
}

/// Several independent chains coupled by a shared translation.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[doc(alias = "tree-fabrik")]
pub struct TreeFabrikConfig {
    /// Common ancestor allowed to translate to reconcile competing limb targets.
    pub sub_base: BoneId,
    /// Branches in the same order as the model-space targets supplied to the solver.
    pub limbs: Box<[TreeFabrikLimb]>,
    /// Index of the priority limb when no shared base can satisfy all goals.
    pub dominant_effector: Option<usize>,
}

/// Aggregate convergence and torso displacement after a tree solve.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TreeIkResult {
    /// Whether every active limb met its own tolerance.
    pub reached: bool,
    /// Whether incompatible spans caused the priority limb to determine the shift.
    pub dominant_fallback: bool,
    /// Largest final tip error in model units, or infinity on rejected input.
    pub max_distance: f32,
    /// Translation applied to the shared base in model-space axes.
    pub sub_base_shift: Vec3,
}

impl ChainIkConfig {
    fn segment_count(&self) -> usize {
        self.joints.len() - 1 + usize::from(self.extend_end_bone.is_some())
    }

    // Project each segment's reach ellipsoid onto the axis separating the
    // two translation goals. Parent scale and shear can vary along the limb.
    fn support_radius(&self, skeleton: &Skeleton, pose: &Pose, d: Vec3) -> f32 {
        let mut parent = preview_parent(skeleton, pose, self.joints[0].bone).matrix3;
        let mut radius = 0.;
        for (i, joint) in self.joints[..self.segment_count()].iter().enumerate() {
            let local = pose.local(joint.bone);
            let child = self.joints.get(i + 1).map_or_else(
                || self.extension(skeleton).unwrap(),
                |j| pose.local(j.bone).translation,
            );
            radius += norm(mat3a_mul_vec3(parent.transpose(), d)) * norm(local.scale * child);
            parent *= local.to_affine3a().matrix3;
        }
        radius
    }

    fn tip(&self, skeleton: &Skeleton, pose: &mut Pose) -> Vec3 {
        let last = pose.model_lazy(skeleton, self.joints.last().unwrap().bone);
        self.extension(skeleton)
            .map_or_else(|| position(last), |v| point(last, v))
    }
}

impl TreeFabrikLimb {
    fn effective_weight(&self) -> f32 {
        if self.weight.to_bits() & 0x7f80_0000 == 0 {
            0.0
        } else {
            self.weight
        }
    }
}

impl TreeFabrikConfig {
    // Cache the centers of feasible translations in the scratch
    // slots before reusing them for the individual branch projections.
    fn prepare(
        &self,
        skeleton: &Skeleton,
        pose: &Pose,
        targets: &[Vec3],
        work: &mut SolverScratch,
    ) -> Option<bool> {
        if self.sub_base.index() >= skeleton.len() || self.limbs.len() != targets.len() {
            return None;
        }
        work.positions.clear();
        work.lengths.clear();
        work.chain.clear();
        work.input_locals.clear();
        let mut over_span = false;
        for (limb, &target) in self.limbs.iter().zip(targets) {
            if limb.effective_weight() <= 0.0 {
                continue;
            }
            let cfg = &limb.chain;
            if !limb.weight.is_finite() || !target.is_finite() || !cfg.valid(skeleton) {
                return None;
            }
            let root = cfg.joints[0].bone;
            if root == self.sub_base || !skeleton.is_in_subtree(self.sub_base, root) {
                return None;
            }
            let center = target - position(preview_model(skeleton, pose, root));
            if !center.is_finite() {
                return None;
            }
            for (i, (_, previous)) in self.active().take(work.positions.len()).enumerate() {
                let other = previous.chain.joints[0].bone;
                if skeleton.is_in_subtree(root, other) || skeleton.is_in_subtree(other, root) {
                    return None;
                }
                let separation = center - work.positions[i];
                let distance = norm(separation);
                if !distance.is_finite() {
                    return None;
                }
                if distance > 0. {
                    let d = separation / distance;
                    let span = cfg.support_radius(skeleton, pose, d)
                        + previous.chain.support_radius(skeleton, pose, d);
                    if !span.is_finite() {
                        return None;
                    }
                    over_span |= distance > span;
                }
            }
            work.positions.push(center);
            work.input_locals.extend(
                cfg.joints[..cfg.segment_count()]
                    .iter()
                    .map(|j| pose.local(j.bone).rotation),
            );
        }
        (!work.positions.is_empty()).then_some(over_span)
    }

    fn active(&self) -> impl DoubleEndedIterator<Item = (usize, &TreeFabrikLimb)> {
        self.limbs
            .iter()
            .enumerate()
            .filter(|(_, limb)| limb.effective_weight() > 0.0)
    }

    // Until convergence the pose stays at frame input. Translating targets
    // by -shift is equivalent to moving the sub-base by +shift, and keeps
    // the unmodified animated rotations available for swing reconstruction.
    fn solve_centroid(
        &self,
        skeleton: &Skeleton,
        pose: &Pose,
        targets: &[Vec3],
        work: &mut SolverScratch,
    ) -> Option<Vec3> {
        let mut frames = [None; 4];
        let mut total = 0.0_f64;
        work.rotations.clear();
        for (slot, (_, limb)) in self.active().enumerate() {
            let cfg = &limb.chain;
            if let Some(entry) = frames.get_mut(slot) {
                *entry = Some(ChainFrame::load(skeleton, pose, cfg));
            }
            work.chain.extend(cfg.joints.iter().map(|j| j.bone));
            total += f64::from(limb.effective_weight());
        }
        // An extension uses one temporary endpoint beyond its joint range.
        work.positions.resize(work.chain.len() + 1, Vec3::ZERO);
        let segments = work.input_locals.len();
        work.forward_axes.resize(segments, Vec3::ZERO);
        work.lengths.resize(segments, 0.0);
        work.rest_globals.resize(segments, Quat::IDENTITY);
        // Only the first pivot's parent stays fixed throughout the solve.
        let root_inverses = frames.map(|f| f.and_then(|f| try_invert_mat3a(f.parent.matrix3)));
        let frame = |slot: usize, cfg: &ChainIkConfig, pose: &Pose| {
            frames
                .get(slot)
                .copied()
                .flatten()
                .unwrap_or_else(|| ChainFrame::load(skeleton, pose, cfg))
        };
        let mut shift = Vec3::ZERO;
        for iteration in 0..64 {
            let mut weighted = [0.0_f64; 3];
            let (mut slot, mut joint, mut segment) = (0, 0, 0);
            for (i, limb) in self.active() {
                let cfg = &limb.chain;
                let mut trial =
                    Chain::branch(skeleton, cfg, frame(slot, cfg, pose), work, joint, segment);
                if iteration == 0 {
                    trial.init_axes(pose);
                }
                // Reproject the accepted locals once per iteration. Even the
                // lengths can change under non-uniform parent scale.
                trial.project_initial(pose);
                if !trial.finite_fk {
                    return None;
                }
                let n = cfg.segment_count();
                let tip = trial.work.positions[n];
                let target = targets[i] - shift;
                let proposal =
                    if cfg.max_iterations == 0 || cfg.joints[..n].iter().all(|j| j.weight <= 0.0) {
                        target - tip
                    } else {
                        trial.backward(pose, target);
                        trial.work.positions[0] - trial.root
                    };
                for (sum, v) in weighted.iter_mut().zip(proposal.to_array()) {
                    *sum += f64::from(v) * f64::from(limb.effective_weight());
                }
                // The forward pass pins the root, leaving this slot free for
                // the original tip used by its distance check.
                trial.work.positions[0] = tip;
                slot += 1;
                joint += cfg.joints.len();
                segment += n;
            }
            let delta = Vec3::from_array(weighted.map(|v| (v / total) as f32));
            let next = shift + delta;
            if !next.is_finite() {
                return None;
            }
            let movement = norm(next - shift);
            let settled = movement <= EPS;
            let mut reached = true;
            // Consume branches in reverse so an extension can reuse the next
            // branch's root slot after its saved tip has been consumed.
            for (i, limb) in self.active().rev() {
                let cfg = &limb.chain;
                let n = cfg.segment_count();
                slot -= 1;
                joint -= cfg.joints.len();
                segment -= n;
                let mut trial =
                    Chain::branch(skeleton, cfg, frame(slot, cfg, pose), work, joint, segment);
                let target = targets[i] - next;
                let tolerance = cfg.tolerance.max(0.0);
                let mut error = norm(trial.work.positions[0] - target);
                if cfg.max_iterations > 0 && error > tolerance {
                    trial.work.positions[n] = targets[i] - shift;
                    for p in &mut trial.work.positions[1..] {
                        *p -= delta;
                    }
                    trial.forward(pose, root_inverses.get(slot).copied().flatten());
                    error = trial.distance(target);
                    if settled && error > tolerance && cfg.max_iterations > 1 {
                        trial.project(pose);
                        for _ in 1..cfg.max_iterations {
                            if trial.distance(target) <= tolerance {
                                break;
                            }
                            trial.fabrik_pass(pose, target);
                        }
                        error = trial.distance(target);
                    }
                }
                if !trial.finite_fk {
                    return None;
                }
                reached &= error <= tolerance;
            }
            shift = next;
            if reached || settled {
                break;
            }
        }
        Some(shift)
    }
}

// Preview every descendant, including attachments and disabled limbs. Tail-walk
// the child larger than half the subtree so recursion is bounded by log2(bones).
fn finite_subtree(
    skeleton: &Skeleton,
    mut bone: BoneId,
    mut parent: Affine3A,
    candidate: &impl Fn(BoneId) -> crate::Transform,
) -> bool {
    loop {
        parent *= candidate(bone).to_affine3a();
        if !parent.is_finite() {
            return false;
        }
        let end = skeleton.subtree_end(bone);
        let mut child = bone.index() + 1;
        let mut large = None;
        while child < end {
            let id = BoneId(child as u16);
            let next = skeleton.subtree_end(id);
            if next - child > (end - bone.index()) / 2 {
                large = Some(id);
            } else if !finite_subtree(skeleton, id, parent, candidate) {
                return false;
            }
            child = next;
        }
        let Some(next) = large else {
            return true;
        };
        bone = next;
    }
}

/// Solves independent branches about a translating shared base. Preallocate
/// scratch for the sum of active joint counts. The tree uses up to 64 centroid
/// iterations and finishes with fixed-root refinement when the base settles.
/// Supply one model-space target per limb, including disabled limbs. Invalid
/// topology, target counts or a singular base parent yield infinite maximum error.
pub fn apply_fabrik_tree(
    skeleton: &Skeleton,
    pose: &mut Pose,
    cfg: &TreeFabrikConfig,
    targets: &[Vec3],
    scratch: &mut SolverScratch,
) -> TreeIkResult {
    let base = cfg.sub_base;
    let invalid = TreeIkResult {
        max_distance: f32::INFINITY,
        ..TreeIkResult::default()
    };
    let Some(over_span) = cfg.prepare(skeleton, pose, targets, scratch) else {
        return invalid;
    };
    let base_parent = preview_parent(skeleton, pose, base);
    let Some(inv) = try_invert_affine(base_parent) else {
        return invalid;
    };
    let dominant = cfg
        .dominant_effector
        .filter(|&i| over_span && cfg.limbs.get(i).is_some_and(|l| l.effective_weight() > 0.0));
    let shift = if let Some(i) = dominant {
        // The constrained arm may not realize its backward proposal. Translate
        // by the residual of its actual pose, then leave those rotations intact.
        let mut solve = |index: usize, shift: Vec3, offset: usize| {
            let chain = &cfg.limbs[index].chain;
            let target = targets[index] - shift;
            let mut trial = Chain::new(skeleton, pose, chain, scratch);
            run_passes(&mut trial, pose, target, |c, p, t| c.fabrik_pass(p, t));
            if !trial.finite_fk {
                return None;
            }
            let tip = trial.work.positions[chain.segment_count()];
            scratch.input_locals[offset..offset + chain.segment_count()]
                .copy_from_slice(&scratch.rotations);
            let residual = target - tip;
            residual.is_finite().then_some(residual)
        };
        let primary_offset = cfg
            .active()
            .take_while(|(j, _)| *j != i)
            .map(|(_, l)| l.chain.segment_count())
            .sum();
        let Some(shift) = solve(i, Vec3::ZERO, primary_offset) else {
            return invalid;
        };
        let mut offset = 0;
        for (other, limb) in cfg.active() {
            if other != i && solve(other, shift, offset).is_none() {
                return invalid;
            }
            offset += limb.chain.segment_count();
        }
        shift
    } else if let Some(shift) = cfg.solve_centroid(skeleton, pose, targets, scratch) {
        shift
    } else {
        return invalid;
    };
    let local = pose.local(base).translation + mat3a_mul_vec3(inv.matrix3, shift);
    if !local.is_finite()
        || !shift.is_finite()
        || !point(base_parent, local).is_finite()
        || !scratch
            .input_locals
            .iter()
            .all(|&q| abs(quat_length_sq(q) - 1.0) <= 1e-4)
    {
        return invalid;
    }
    let candidate = |bone: BoneId| {
        let mut t = pose.local(bone);
        if bone == base {
            t.translation = local;
        } else {
            let mut offset = 0;
            for (_, limb) in cfg.active() {
                let n = limb.chain.segment_count();
                if let Ok(i) =
                    limb.chain.joints[..n].binary_search_by_key(&bone.index(), |j| j.bone.index())
                {
                    t.rotation = scratch.input_locals[offset + i];
                    break;
                }
                offset += n;
            }
        }
        t
    };
    if !finite_subtree(skeleton, base, base_parent, &candidate) {
        return invalid;
    }
    pose.set_local_translation(skeleton, base, local);
    let mut offset = 0;
    let mut result = TreeIkResult {
        reached: true,
        dominant_fallback: dominant.is_some(),
        sub_base_shift: shift,
        max_distance: 0.0,
    };
    for (i, limb) in cfg.active() {
        let chain = &limb.chain;
        let end = offset + chain.segment_count();
        for (joint, &rotation) in chain.joints.iter().zip(&scratch.input_locals[offset..end]) {
            if pose.local(joint.bone).rotation != rotation {
                pose.set_local_rotation(skeleton, joint.bone, rotation);
            }
        }
        offset = end;
        let error = norm(targets[i] - chain.tip(skeleton, pose));
        result.max_distance = result.max_distance.max(error);
        result.reached &= error.is_finite() && error <= chain.tolerance.max(0.0);
    }
    pose.refresh_subtree(skeleton, base);
    result
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::BoneAxis;
    use crate::ik::tests::*;
    pub(in crate::ik) fn config(start: u16) -> ChainIkConfig {
        ChainIkConfig {
            joints: (start..start + 3)
                .map(|i| ChainIkJointConfig {
                    bone: BoneId(i),
                    limit: JointLimit::None,
                    weight: 1.0,
                })
                .collect(),
            extend_end_bone: None,
            max_iterations: 48,
            tolerance: 1e-5,
            max_angular_delta: None,
            init_mode: ChainIkInitMode::Deterministic,
        }
    }
    #[test]
    fn collinear_seed_skips_locked_pivots_in_both_solvers() {
        let s = rig(&[
            (None, Vec3::ZERO),
            (Some(0), Vec3::Y),
            (Some(1), Vec3::Y),
            (Some(2), Vec3::Y),
        ]);
        for solve in [apply_fabrik, crate::ik::apply_ccd] {
            for locked in 0..3 {
                for limit in [
                    JointLimit::None,
                    JointLimit::Hinge {
                        min_angle: Radians::ZERO,
                        max_angle: Radians::ZERO,
                        local_frame: Quat::IDENTITY,
                    },
                    JointLimit::Cone {
                        max_angle: Radians::ZERO,
                        local_frame: Quat::IDENTITY,
                    },
                ] {
                    let mut cfg = config(0);
                    cfg.max_iterations = 160;
                    cfg.joints = (0..4)
                        .map(|i| ChainIkJointConfig {
                            bone: BoneId(i),
                            weight: 1.,
                            limit: JointLimit::None,
                        })
                        .collect();
                    cfg.joints[locked].limit = limit;
                    if limit.is_none() {
                        cfg.joints[locked].weight = 0.;
                    }
                    let mut pose = Pose::from_rest(&s);
                    let result = solve(
                        &s,
                        &mut pose,
                        &cfg,
                        Vec3::Y * 2.5,
                        &mut SolverScratch::with_capacity(4),
                    );
                    assert!(result.reached, "{locked} {limit:?} {result:?}");
                    let rotation = pose.local(BoneId(locked as u16)).rotation;
                    if matches!(limit, JointLimit::Cone { .. }) {
                        // A cone permits twist and preserves sub-epsilon swing.
                        assert!(norm(quat_mul_vec3(rotation, Vec3::Y) - Vec3::Y) <= EPS);
                    } else {
                        assert_eq!(rotation, Quat::IDENTITY);
                    }
                }
            }
        }
    }

    #[test]
    fn backward_clamps_forward_direction() {
        let s = chain(Vec3::Y);
        let p = Pose::from_rest(&s);
        let mut cfg = config(0);
        cfg.joints[1].limit = JointLimit::Cone {
            max_angle: Radians(0.5),
            local_frame: Quat::IDENTITY,
        };
        let mut work = SolverScratch::with_capacity(3);
        let mut trial = Chain::new(&s, &p, &cfg, &mut work);
        let dir = vec3_normalize(Vec3::Y + Vec3::X * 0.2);
        trial.backward(&p, Vec3::Y + dir);
        near(trial.work.positions[1], Vec3::Y);
        trial.backward(&p, Vec3::Y + Vec3::X);
        near(
            trial.work.positions[2] - trial.work.positions[1],
            Vec3::new(sin(0.5), cos(0.5), 0.0),
        );
    }
    #[test]
    fn backward_preserves_locked_segments_across_parent_cache_blocks() {
        let mut bones = [(None, Vec3::ZERO); 34];
        for (i, bone) in bones[1..].iter_mut().enumerate() {
            *bone = (Some(i as u16), Vec3::Y);
        }
        let s = rig(&bones);
        let mut p = Pose::from_rest(&s);
        p.set_root(Affine3A::from_scale(Vec3::new(4., 1., 1.)));
        let mut cfg = config(0);
        cfg.joints = (0..34)
            .map(|i| ChainIkJointConfig {
                bone: BoneId(i),
                limit: JointLimit::Cone {
                    max_angle: Radians::from_degrees(45.),
                    local_frame: Quat::IDENTITY,
                },
                weight: if i == 16 { 0. } else { 1. },
            })
            .collect();
        let mut work = SolverScratch::with_capacity(34);
        let mut trial = Chain::new(&s, &p, &cfg, &mut work);
        trial.backward(&p, Vec3::new(2.4, 32.8, 0.));
        near(
            trial.work.positions[33] - trial.work.positions[32],
            Vec3::new(2.4, 0.8, 0.),
        );
        near(trial.work.positions[17] - trial.work.positions[16], Vec3::Y);
        near(trial.work.positions[0], Vec3::ZERO);
        trial.project(&p);
        trial.backward(&p, Vec3::new(100., 33., 0.));
        near(trial.work.positions[17] - trial.work.positions[16], Vec3::Y);
        assert!(trial.work.positions[18].x - trial.work.positions[17].x > 1.);
    }

    #[test]
    fn exact_fk_reprojection_and_animated_twist() {
        let s = chain(Vec3::Y);
        let mut work = SolverScratch::with_capacity(3);
        let cfg = config(0);
        for target in [Vec3::X + Vec3::Y, Vec3::Y, Vec3::new(0.6, 1.1, 0.4)] {
            let mut p = Pose::from_rest(&s);
            let twist = quat_from_axis_angle(Vec3::Y, 0.7);
            p.set_local_rotation(&s, BoneId(0), twist);
            let result = apply_fabrik(&s, &mut p, &cfg, target, &mut work);
            assert!(result.reached, "{result:?}");
            near(position(p.model_if_synced(BoneId(2)).unwrap()), target);
            let (_, out) = swing_twist_decompose(p.local(BoneId(0)).rotation, Vec3::Y);
            assert!(quat_angle_between(out, twist) < 1e-5);
        }
    }
    #[test]
    fn full_extension_and_unreachable_goal_use_preallocated_storage() {
        let s = chain(Vec3::Y);
        let mut work = SolverScratch::with_capacity(3);
        let mut cfg = config(0);
        cfg.max_iterations = 1;
        for target in [Vec3::X * 2.0, Vec3::X * 3.0] {
            let mut p = Pose::from_rest(&s);
            let r = apply_fabrik(&s, &mut p, &cfg, target, &mut work);
            near(
                position(p.model_if_synced(BoneId(2)).unwrap()),
                Vec3::X * 2.0,
            );
            assert_eq!(r.reached, target.x == 2.0);
            assert!(abs(r.final_distance - (target.x - 2.0)) < 1e-5);
        }
        assert_eq!(work.positions.capacity(), 4);
        assert_eq!(work.chain.capacity(), 3);
        assert_eq!(work.rotations.capacity(), 3);
    }

    #[test]
    fn extension_step_cap_and_warm_start() {
        let s = chain(Vec3::Y);
        let mut work = SolverScratch::with_capacity(1);
        let mut cfg = config(0);
        cfg.joints = cfg.joints[..1].into();
        cfg.extend_end_bone = Some((BoneDirection::Axis(BoneAxis::PosY), 1.0));
        cfg.max_iterations = 1;
        cfg.max_angular_delta = Some(Radians(0.2));
        for (mode, angle) in [
            (ChainIkInitMode::Deterministic, 0.2),
            (ChainIkInitMode::Incremental, 0.4),
            (ChainIkInitMode::Deterministic, 0.2),
        ] {
            cfg.init_mode = mode;
            let mut p = Pose::from_rest(&s);
            apply_fabrik(&s, &mut p, &cfg, Vec3::X, &mut work);
            near(work.positions[1], Vec3::new(sin(angle), cos(angle), 0.0));
        }
    }
    #[test]
    fn over_span_prioritizes_selected_hand() {
        let s = rig(&[
            (None, Vec3::ZERO),
            (Some(0), Vec3::ZERO),
            (Some(1), Vec3::NEG_X),
            (Some(2), Vec3::NEG_X),
            (Some(0), Vec3::ZERO),
            (Some(4), Vec3::X),
            (Some(5), Vec3::X),
        ]);
        let targets = [Vec3::NEG_X * 4.0, Vec3::X * 4.0];
        let mut cfg = TreeFabrikConfig {
            sub_base: BoneId(0),
            limbs: [
                TreeFabrikLimb {
                    chain: config(1),
                    weight: 1.0,
                },
                TreeFabrikLimb {
                    chain: config(4),
                    weight: 3.0,
                },
            ]
            .into(),
            dominant_effector: None,
        };
        for dominant in [None, Some(0), Some(1)] {
            cfg.dominant_effector = dominant;
            let mut p = Pose::from_rest(&s);
            let r = apply_fabrik_tree(
                &s,
                &mut p,
                &cfg,
                &targets,
                &mut SolverScratch::with_capacity(3),
            );
            assert!(!r.reached);
            assert_eq!(r.dominant_fallback, dominant.is_some());
            if let Some(i) = dominant {
                near(
                    position(p.model_if_synced([BoneId(3), BoneId(6)][i]).unwrap()),
                    targets[i],
                );
            } else {
                near(r.sub_base_shift, Vec3::X);
            }
        }
        // The priority hand must stay exact even with a diagonal goal and
        // just one iteration available to choose its rotations.
        cfg.dominant_effector = Some(1);
        cfg.limbs[1].chain.max_iterations = 1;
        let mut p = Pose::from_rest(&s);
        let targets = [Vec3::NEG_X * 3.0, Vec3::new(3.0, 1.0, 2.0)];
        apply_fabrik_tree(
            &s,
            &mut p,
            &cfg,
            &targets,
            &mut SolverScratch::with_capacity(3),
        );
        near(position(p.model_if_synced(BoneId(6)).unwrap()), targets[1]);
    }

    #[test]
    fn collinear_hinge_bends_to_the_allowed_side_in_both_conventions() {
        use crate::{CoordSystem, SkeletonBuilder, Transform};
        for coord in [CoordSystem::RH_Y_UP, CoordSystem::LH_Y_UP] {
            for (sign, roll) in [(1.0, 0.0), (-1.0, 0.0), (1.0, core::f32::consts::FRAC_PI_2)] {
                let mut builder = SkeletonBuilder::new(coord);
                builder.add_bone(None, Transform::IDENTITY);
                builder.add_bone(Some(0), Transform::from_translation(Vec3::Y));
                builder.add_bone(Some(1), Transform::from_translation(Vec3::Y));
                let s = builder.build().unwrap().0;
                let mut cfg = config(0);
                let bound = sign * core::f32::consts::PI;
                let local_frame = quat_from_axis_angle(Vec3::Y, roll);
                cfg.joints[1].limit = JointLimit::Hinge {
                    min_angle: Radians(bound.min(0.0)),
                    max_angle: Radians(bound.max(0.0)),
                    local_frame,
                };
                let mut p = Pose::from_rest(&s);
                let target = Vec3::Y * 1.5;
                let r = apply_fabrik(
                    &s,
                    &mut p,
                    &cfg,
                    target,
                    &mut SolverScratch::with_capacity(3),
                );
                assert!(r.reached, "{coord:?} {sign} {r:?}");
                near(position(p.model_if_synced(BoneId(2)).unwrap()), target);
                let bend = quat_to_scaled_axis(p.local(BoneId(1)).rotation);
                assert!(
                    vec3_dot(bend, quat_mul_vec3(local_frame, Vec3::X))
                        * sign
                        * coord.handedness.sign()
                        > 0.0
                );
            }
        }
    }

    #[test]
    fn initial_hit_must_obey_hard_limits_unless_immovable() {
        let s = chain(Vec3::Y);
        let root = BoneId(0);
        for solve in [apply_fabrik, crate::ik::apply_ccd] {
            for (weight, iterations) in [(1.0, 4), (0.0, 4), (1.0, 0)] {
                let mut cfg = config(0);
                cfg.max_iterations = iterations;
                let max_angle = Radians::from_degrees(15.0);
                cfg.joints[0].limit = JointLimit::Cone {
                    max_angle,
                    local_frame: Quat::IDENTITY,
                };
                cfg.joints[0].weight = weight;
                let mut p = Pose::from_rest(&s);
                let q = quat_from_rotation_arc(Vec3::Y, Vec3::X);
                p.set_local_rotation(&s, root, q);
                let target = position(p.model_lazy(&s, BoneId(2)));
                let r = solve(
                    &s,
                    &mut p,
                    &cfg,
                    target,
                    &mut SolverScratch::with_capacity(3),
                );
                if weight == 0.0 || iterations == 0 {
                    assert!(r.reached);
                    assert_eq!(p.local(root).rotation, q);
                } else {
                    assert!(!r.reached);
                    assert!(
                        quat_angle_between(p.local(root).rotation, Quat::IDENTITY)
                            <= max_angle.get() + 1e-5
                    );
                    assert!(
                        abs(r.final_distance
                            - vec3_length(
                                position(p.model_if_synced(BoneId(2)).unwrap()) - target
                            ))
                            < 1e-5
                    );
                }
            }
        }
    }

    #[test]
    fn actual_accepted_head_drives_the_next_joint() {
        let s = chain(Vec3::Y);
        for target in [Vec3::X * 2.0, Vec3::X + Vec3::Y * 0.5] {
            let mut cfg = config(0);
            cfg.max_iterations = 1;
            cfg.joints[0].weight = 0.0;
            let mut p = Pose::from_rest(&s);
            apply_fabrik(
                &s,
                &mut p,
                &cfg,
                target,
                &mut SolverScratch::with_capacity(3),
            );
            near(
                position(p.model_if_synced(BoneId(2)).unwrap()),
                Vec3::Y + vec3_normalize(target - Vec3::Y),
            );
        }
    }

    #[test]
    fn overflowed_squared_distance_is_not_a_hit() {
        let s = chain(Vec3::Y);
        for solve in [apply_fabrik, crate::ik::apply_ccd] {
            let mut p = Pose::from_rest(&s);
            let r = solve(
                &s,
                &mut p,
                &config(0),
                Vec3::X * 2.0e19,
                &mut SolverScratch::with_capacity(3),
            );
            assert!(
                !r.reached && r.final_distance.is_finite() && r.final_distance > 1.99e19,
                "{r:?}"
            );
            assert!(p.locals().iter().all(|x| x.is_finite()));
        }
    }

    fn two_shoulders(offset: f32) -> (Skeleton, TreeFabrikConfig) {
        let s = rig(&[
            (None, Vec3::ZERO),
            (Some(0), Vec3::NEG_X * offset),
            (Some(1), Vec3::Y),
            (Some(0), Vec3::X * offset),
            (Some(3), Vec3::Y),
        ]);
        let limbs = [1, 3].map(|i| {
            let mut chain = config(i);
            chain.joints = chain.joints[..2].into();
            TreeFabrikLimb { chain, weight: 1.0 }
        });
        (
            s,
            TreeFabrikConfig {
                sub_base: BoneId(0),
                limbs: limbs.into(),
                dominant_effector: Some(0),
            },
        )
    }

    #[test]
    fn trial_branch_rotation_rejects_overflow_beyond_the_marker() {
        let s = rig(&[
            (None, Vec3::ZERO),
            (Some(0), Vec3::ZERO),
            (Some(1), Vec3::Y),
            (Some(2), Vec3::Y),
        ]);
        let mut chain = config(1);
        chain.joints = chain.joints[..2].into();
        let cfg = TreeFabrikConfig {
            sub_base: BoneId(0),
            limbs: Box::new([TreeFabrikLimb { chain, weight: 1. }]),
            dominant_effector: None,
        };
        let mut pose = Pose::from_rest(&s);
        pose.set_root(Affine3A::from_scale(Vec3::new(3., 1., 1.)));
        pose.set_local_translation(&s, BoneId(3), Vec3::Y * 2e38);
        pose.refresh_all(&s);
        let before = pose.locals().to_vec();
        let cached = pose.model_if_synced(BoneId(3));
        assert!(cached.unwrap().is_finite());
        let result = apply_fabrik_tree(
            &s,
            &mut pose,
            &cfg,
            &[Vec3::X * 3.],
            &mut SolverScratch::default(),
        );
        assert!(result.max_distance.is_infinite());
        assert_eq!(pose.locals(), before);
        assert_eq!(pose.model_if_synced(BoneId(3)), cached);
    }

    #[test]
    fn base_move_rejects_overflow_in_disabled_descendant_atomically() {
        let (s, mut cfg) = two_shoulders(0.);
        cfg.limbs[1].weight = 0.;
        cfg.limbs[0].chain.max_iterations = 0;
        let mut pose = Pose::from_rest(&s);
        pose.set_local_translation(&s, BoneId(4), Vec3::X * 2e38);
        pose.refresh_all(&s);
        let before = pose.locals().to_vec();
        let cached = pose.model_if_synced(BoneId(4));
        let result = apply_fabrik_tree(
            &s,
            &mut pose,
            &cfg,
            &[Vec3::X * 2e38, Vec3::ZERO],
            &mut SolverScratch::default(),
        );
        assert!(result.max_distance.is_infinite());
        assert_eq!(pose.locals(), before);
        assert_eq!(pose.model_if_synced(BoneId(4)), cached);
    }

    #[test]
    fn subnormal_dominant_branch_is_disabled_before_validation_and_centroid() {
        let (s, mut cfg) = two_shoulders(0.);
        cfg.limbs[0].weight = f32::from_bits(1);
        let mut pose = Pose::from_rest(&s);
        let result = apply_fabrik_tree(
            &s,
            &mut pose,
            &cfg,
            &[Vec3::NAN, Vec3::Y * 2.],
            &mut SolverScratch::default(),
        );
        assert!(result.reached && !result.dominant_fallback);
        near(result.sub_base_shift, Vec3::Y);
    }

    #[test]
    fn centroid_keeps_moving_across_f32_rounding_boundaries() {
        let (s, mut cfg) = two_shoulders(0.);
        cfg.dominant_effector = None;
        let mut pose = Pose::from_rest(&s);
        pose.set_local_translation(&s, BoneId(0), Vec3::X * 300.);
        for (i, limb) in cfg.limbs.iter_mut().enumerate() {
            pose.set_local_translation(&s, limb.chain.joints[1].bone, Vec3::X);
            limb.weight = [17., 16.][i];
            limb.chain.tolerance = [0.00011, 0.00016][i];
        }
        let d = 4. / 32768.;
        let targets = [301. + d, 301. - d].map(|x| Vec3::X * x);
        let r = apply_fabrik_tree(
            &s,
            &mut pose,
            &cfg,
            &targets,
            &mut SolverScratch::with_capacity(4),
        );
        assert!(r.reached, "{r:?}");
    }

    #[test]
    fn limits_use_scaled_and_reflected_parent_space_in_both_passes() {
        let s = chain(Vec3::Y);
        let mut cfg = config(0);
        cfg.joints = cfg.joints[..2].into();
        let angle = Radians::from_degrees(45.);
        for (scale, limit, target) in [
            (
                Vec3::new(4., 1., 1.),
                JointLimit::Cone {
                    max_angle: angle,
                    local_frame: Quat::IDENTITY,
                },
                Vec3::new(2.4, 0.8, 0.),
            ),
            (
                Vec3::new(1., 1., -1.),
                JointLimit::Hinge {
                    min_angle: Radians::ZERO,
                    max_angle: angle,
                    local_frame: Quat::IDENTITY,
                },
                Vec3::new(0., 0.8, -0.6),
            ),
        ] {
            let mut p = Pose::from_rest(&s);
            p.set_root(Affine3A::from_scale(scale));
            cfg.joints[0].limit = limit;
            let mut work = SolverScratch::with_capacity(2);
            let mut trial = Chain::new(&s, &p, &cfg, &mut work);
            trial.backward(&p, target);
            near(trial.work.positions[0], Vec3::ZERO);
            assert!(apply_fabrik(&s, &mut p, &cfg, target, &mut work).reached);
            near(position(p.model_lazy(&s, BoneId(1))), target);
        }
    }

    #[test]
    fn horizontal_stretch_does_not_expand_vertical_support() {
        let (s, cfg) = two_shoulders(0.);
        let mut p = Pose::from_rest(&s);
        p.set_root(Affine3A::from_scale(Vec3::new(2., 1., 1.)));
        let targets = [Vec3::Y * 1.5, Vec3::NEG_Y * 1.5];
        let r = apply_fabrik_tree(
            &s,
            &mut p,
            &cfg,
            &targets,
            &mut SolverScratch::with_capacity(4),
        );
        assert!(r.dominant_fallback && !r.reached, "{r:?}");
        near(position(p.model_if_synced(BoneId(2)).unwrap()), targets[0]);
    }

    #[test]
    fn support_accounts_for_scale_inside_a_limb() {
        let s = rig(&[(None, Vec3::ZERO), (Some(0), Vec3::Y), (Some(1), Vec3::Y)]);
        let mut p = Pose::from_rest(&s);
        let mut root = p.local(BoneId(0));
        root.scale.x = 2.;
        p.set_local(&s, BoneId(0), root);
        let cfg = config(0);
        assert_eq!(cfg.support_radius(&s, &p, Vec3::Y), 2.);
        assert_eq!(cfg.support_radius(&s, &p, Vec3::X), 3.);
    }

    #[test]
    fn trial_rotation_overflow_cannot_pollute_cached_fk() {
        let s = rig(&[(None, Vec3::ZERO), (Some(0), Vec3::X)]);
        let mut p = Pose::from_rest(&s);
        p.set_root(Affine3A::from_scale(Vec3::new(2., 1., 1.)));
        let mut t = p.local(BoneId(0));
        t.scale.y = 0.75 * f32::MAX;
        p.set_local(&s, BoneId(0), t);
        p.refresh_all(&s);
        let before = p.model_if_synced(BoneId(0)).unwrap();
        assert!(before.is_finite());
        let mut cfg = config(0);
        cfg.joints = cfg.joints[..2].into();
        cfg.max_iterations = 1;
        let result = apply_fabrik(
            &s,
            &mut p,
            &cfg,
            Vec3::Y * 2.,
            &mut SolverScratch::with_capacity(2),
        );
        assert!(!result.reached && result.final_distance.is_infinite());
        assert_eq!(p.local(BoneId(0)), t);
        assert_eq!(p.model_if_synced(BoneId(0)), Some(before));
        assert!(p.model_if_synced(BoneId(1)).unwrap().is_finite());
    }

    #[test]
    fn horizontal_stretch_prevents_false_dominant_fallback() {
        let (s, cfg) = two_shoulders(0.);
        let mut p = Pose::from_rest(&s);
        p.set_root(Affine3A::from_scale(Vec3::new(2., 1., 1.)));
        let r = apply_fabrik_tree(
            &s,
            &mut p,
            &cfg,
            &[Vec3::X * 1.5, Vec3::NEG_X * 1.5],
            &mut SolverScratch::with_capacity(4),
        );
        assert!(!r.dominant_fallback && r.max_distance.is_finite());
        near(r.sub_base_shift, Vec3::ZERO);
    }

    #[test]
    fn locked_limbs_translate_by_actual_tip_residual() {
        for (weight, iterations) in [(0., 4), (1., 0)] {
            let (s, mut cfg) = two_shoulders(0.);
            for limb in &mut cfg.limbs {
                limb.chain.joints[0].weight = weight;
                limb.chain.max_iterations = iterations;
            }
            let mut p = Pose::from_rest(&s);
            let r = apply_fabrik_tree(
                &s,
                &mut p,
                &cfg,
                &[Vec3::X; 2],
                &mut SolverScratch::with_capacity(4),
            );
            assert!(r.reached);
            near(r.sub_base_shift, Vec3::X - Vec3::Y);
            assert_eq!(p.local(BoneId(1)).rotation, Quat::IDENTITY);
        }
    }

    #[test]
    fn dominant_translation_overflow_leaves_rotations_untouched() {
        let (s, cfg) = two_shoulders(0.);
        let mut p = Pose::from_rest(&s);
        p.set_root(Affine3A::from_scale(Vec3::new(0.5, 1., 1.)));
        let before = p.locals().to_vec();
        let r = apply_fabrik_tree(
            &s,
            &mut p,
            &cfg,
            &[Vec3::X * 1.8e38, Vec3::ZERO],
            &mut SolverScratch::with_capacity(4),
        );
        assert!(r.max_distance.is_infinite());
        assert!(p.is_model_dirty(BoneId(1)));
        assert_eq!(p.locals(), before);
    }

    #[test]
    fn shoulder_offsets_change_span_in_translation_space() {
        let (s, cfg) = two_shoulders(0.5);
        for (x, fallback) in [(1.5, false), (-1.0, true)] {
            let targets = [Vec3::NEG_X * x, Vec3::X * x];
            let mut p = Pose::from_rest(&s);
            let r = apply_fabrik_tree(
                &s,
                &mut p,
                &cfg,
                &targets,
                &mut SolverScratch::with_capacity(4),
            );
            assert_eq!(r.dominant_fallback, fallback, "{r:?}");
            near(position(p.model_if_synced(BoneId(2)).unwrap()), targets[0]);
            if !fallback {
                assert!(r.reached);
            }
        }
    }

    #[test]
    fn priority_uses_locked_elbows_actual_residual() {
        let s = rig(&[
            (None, Vec3::ZERO),
            (Some(0), Vec3::NEG_X * 0.5),
            (Some(1), Vec3::Y),
            (Some(2), Vec3::Y),
            (Some(0), Vec3::X * 0.5),
            (Some(4), Vec3::Y),
            (Some(5), Vec3::Y),
        ]);
        let mut primary = config(1);
        primary.joints[1].limit = JointLimit::Hinge {
            min_angle: Radians::ZERO,
            max_angle: Radians::ZERO,
            local_frame: Quat::IDENTITY,
        };
        let cfg = TreeFabrikConfig {
            sub_base: BoneId(0),
            limbs: [
                TreeFabrikLimb {
                    chain: primary,
                    weight: 1.0,
                },
                TreeFabrikLimb {
                    chain: config(4),
                    weight: 1.0,
                },
            ]
            .into(),
            dominant_effector: Some(0),
        };
        let targets = [Vec3::X, Vec3::NEG_X * 8.0];
        let mut p = Pose::from_rest(&s);
        let r = apply_fabrik_tree(
            &s,
            &mut p,
            &cfg,
            &targets,
            &mut SolverScratch::with_capacity(6),
        );
        assert!(r.dominant_fallback);
        near(position(p.model_if_synced(BoneId(3)).unwrap()), targets[0]);
        assert!(quat_angle_between(p.local(BoneId(2)).rotation, Quat::IDENTITY) < 1e-5);
    }

    #[test]
    fn feasible_one_segment_branches_iterate_to_a_common_base() {
        let (s, cfg) = two_shoulders(0.0);
        let targets = [Vec3::X, Vec3::Y * 1.5];
        let mut p = Pose::from_rest(&s);
        let r = apply_fabrik_tree(
            &s,
            &mut p,
            &cfg,
            &targets,
            &mut SolverScratch::with_capacity(4),
        );
        assert!(r.reached && !r.dominant_fallback, "{r:?}");
        for (tip, target) in [BoneId(2), BoneId(4)].into_iter().zip(targets) {
            near(position(p.model_if_synced(tip).unwrap()), target);
        }
    }

    #[test]
    fn packed_branches_share_endpoint_storage_across_extensions_and_markers() {
        let s = rig(&[
            (None, Vec3::ZERO),
            (Some(0), Vec3::ZERO),
            (Some(0), Vec3::ZERO),
            (Some(0), Vec3::ZERO),
            (Some(3), Vec3::Y),
            (Some(0), Vec3::ZERO),
            (Some(0), Vec3::ZERO),
            (Some(0), Vec3::ZERO),
        ]);
        let mut pose = Pose::from_rest(&s);
        pose.set_local(
            &s,
            BoneId(1),
            crate::Transform::from_scale(Vec3::new(1.0, 1.5, 0.5)),
        );
        let limbs = [1, 2, 3, 3, 5, 6, 7].map(|id| {
            let mut chain = config(id);
            chain.joints = chain.joints[..if id == 3 { 2 } else { 1 }].into();
            if id != 3 && id != 6 {
                chain.extend_end_bone = Some((BoneDirection::Axis(BoneAxis::PosY), 1.0));
            }
            TreeFabrikLimb { chain, weight: 1.0 }
        });
        let mut cfg = TreeFabrikConfig {
            sub_base: BoneId(0),
            limbs: limbs.into(),
            dominant_effector: None,
        };
        cfg.limbs[2].weight = 0.0;
        let shift = Vec3::new(0.12, 0.15, -0.02);
        let targets = [
            Vec3::X * 1.5,
            Vec3::NEG_X,
            Vec3::NAN,
            Vec3::Y,
            Vec3::Z,
            Vec3::ZERO,
            Vec3::NEG_Z,
        ]
        .map(|v| v + shift);
        let mut work = SolverScratch::with_capacity(7);
        let result = apply_fabrik_tree(&s, &mut pose, &cfg, &targets, &mut work);
        assert!(result.reached, "{result:?}");
        near(result.sub_base_shift, shift);
        for (i, limb) in cfg.active() {
            near(limb.chain.tip(&s, &mut pose), targets[i]);
        }
        assert_eq!(work.positions.capacity(), 8);
        assert_eq!(work.chain.capacity(), 7);
        assert_eq!(work.input_locals.capacity(), 7);
        assert_eq!(work.lengths.capacity(), 7);
        assert_eq!(work.forward_axes.capacity(), 7);
        assert_eq!(work.rest_globals.capacity(), 7);
    }

    #[test]
    fn extreme_centroid_weights_keep_the_solution_finite() {
        let (s, mut cfg) = two_shoulders(0.0);
        for limb in &mut cfg.limbs {
            limb.weight = f32::MAX;
        }
        let targets = [Vec3::X * 4.0, Vec3::X * 4.0];
        let mut p = Pose::from_rest(&s);
        let r = apply_fabrik_tree(
            &s,
            &mut p,
            &cfg,
            &targets,
            &mut SolverScratch::with_capacity(4),
        );
        assert!(p.locals().iter().all(|l| l.is_finite()));
        assert!(r.sub_base_shift.is_finite() && r.max_distance.is_finite());
        near(r.sub_base_shift, Vec3::X * 3.0);
        let mut p = Pose::from_rest(&s);
        let r = apply_fabrik_tree(
            &s,
            &mut p,
            &cfg,
            &[Vec3::X * 4.0, Vec3::X * 2.0],
            &mut SolverScratch::with_capacity(4),
        );
        assert!(p.locals().iter().all(|l| l.is_finite()));
        assert!(r.sub_base_shift.is_finite() && r.max_distance.is_finite());
    }
}
