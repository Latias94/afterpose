//! Authoring data and one-time preparation of spring rigs.
//!
//! Register bone-local colliders on [`SpringRigBuilder`], then append chains in stable
//! order. Each [`SpringNodeConfig`] references its parent by chain-local index and its
//! skeleton joint by DFS handle. Building validates ownership, resolves virtual tips and
//! bakes depth-dependent coefficients at the selected fixed step.

use super::collider::SpringColliderConfig;
use crate::limits::JointLimit;
use crate::math::{EPS, clamp, vec3_length, vec3_normalize_or, vec3_normalize_or_zero};
use crate::skeleton::{BoneId, Radians, Skeleton};
use alloc::{boxed::Box, collections::BTreeMap, vec, vec::Vec};
use core::fmt;
use glam::Vec3;

/// Coordinate frame for storing Verlet particles and applying motion inertia.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SimSpace {
    /// Store particles in world space so character motion can leave them behind.
    #[default]
    World,
    /// `move_scale` weights translation inertia along each root-local axis.
    CharacterRoot {
        /// Root displacement in meters above which the rig reseeds its particle history.
        teleport_distance: f32,
        /// Root rotation threshold in radians for the same teleport test.
        teleport_angle: Radians,
        /// Per-axis multiplier on root-local translation inertia. Zero suppresses it.
        move_scale: Vec3,
    },
    /// With reflection disabled, particles ride the center without root inertia.
    CenterBone {
        /// Bone whose animated model transform defines the storage frame.
        bone: BoneId,
        /// Include inertia from changes in the center frame. Disable to follow it rigidly.
        reflect_root_motion: bool,
    },
}

/// Source of the local rotation used to construct the target segment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TargetPoseSource {
    /// Follow the incoming animation at each fixed tick.
    #[default]
    AnimatedPose,
    /// Substitute the skeleton's rest rotation while retaining animated translation and scale.
    InitialRestPose,
}

/// Law that accelerates a simulated tip toward its target.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StiffnessModel {
    /// Spring acceleration per unit displacement (s⁻²).
    PosePull(f32),
    /// VRM stiffness at 60 Hz, applied along the target direction.
    VrmDirectional(f32),
}

/// Shared fixed-step clock, projection budget and display sampling policy.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SubstepConfig {
    /// Simulation interval in seconds, above [`crate::math::EPS`] and at most
    /// `f32::MAX / (u64::MAX as f32)` so the full tick clock fits. Defaults to 1/60 s.
    pub fixed_dt: f32,
    /// Positive catch-up budget per display frame. Excess whole steps are discarded.
    pub max_substeps: u32,
    /// Constraint projection passes per fixed tick, with a minimum of one.
    pub constraint_iterations: u32,
    /// Interpolate the two most recent pose-relative offsets for display.
    pub interpolate_output: bool,
    /// Optional nonnegative angular rate cap in radians per second for the spring solve.
    pub max_angular_speed: Option<f32>,
}

pub(super) fn valid_fixed_dt(dt: f32) -> bool {
    // This upper bound also keeps dt squared representable.
    dt > EPS && dt <= f32::MAX / (u64::MAX as f32)
}

impl Default for SubstepConfig {
    fn default() -> Self {
        Self {
            fixed_dt: 1.0 / 60.0,
            max_substeps: 4,
            constraint_iterations: 3,
            interpolate_output: true,
            max_angular_speed: Some(12.0),
        }
    }
}

/// Piecewise linear multiplier with strictly increasing depths in `[0, 1]`.
/// Empty curves multiply by one. Values outside the keys use the closest endpoint.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DepthCurve(
    /// Ordered `(normalized depth, nonnegative multiplier)` keys validated at build time.
    pub Box<[(f32, f32)]>,
);

impl DepthCurve {
    /// Interpolate between multipliers at normalized depths zero and one.
    pub fn linear(root: f32, tip: f32) -> Self {
        Self(Box::new([(0.0, root), (1.0, tip)]))
    }

    fn sample(&self, depth: f32) -> Result<f32, SpringConfigError> {
        let mut last = -1.0;
        let mut value = 1.0;
        for &(x, y) in &self.0 {
            if !(0.0..=1.0).contains(&x) || x <= last || !nonnegative(y) {
                return Err(SpringConfigError::InvalidCurve);
            }
            if last < 0.0 || depth >= x {
                value = y;
            } else if depth > last {
                value += (y - value) * ((depth - last) / (x - last));
            }
            last = x;
        }
        Ok(value)
    }
}

/// Multipliers baked into node parameters once at build time using normalized path length.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DepthCurves {
    /// Scale velocity loss before converting any authored 60 Hz drag.
    pub drag: DepthCurve,
    /// Scale the coefficient of either stiffness law.
    pub stiffness: DepthCurve,
    /// Scale the fraction of translation followed without inertia.
    pub world_damping_loc: DepthCurve,
    /// Scale the fraction of rotation followed without inertia.
    pub world_damping_rot: DepthCurve,
    /// Scale the particle collision radius.
    pub hit_radius: DepthCurve,
    /// Scale gravitational acceleration without changing its direction.
    pub gravity_scale: DepthCurve,
}

/// Source displacement from the reference pose, weighted per simulation-space axis.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SyncBoneConfig {
    /// Animated joint whose displacement drives the selected tails.
    pub source_bone: BoneId,
    /// Chain-local node indices paired with finite per-axis displacement multipliers.
    pub target_nodes: Box<[(usize, Vec3)]>,
}

/// Low compliance for nearly rigid tendon-like links.
pub const COMPLIANCE_TENDON: f32 = 1.0e-7;
/// Intermediate compliance for links with more give than a tendon.
pub const COMPLIANCE_MUSCLE: f32 = 1.0e-5;
/// Higher compliance for flexible cloth links.
pub const COMPLIANCE_CLOTH: f32 = 1.0e-4;

/// Extended position-based dynamics (XPBD) link between two distinct tail particles.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[doc(alias = "xpbd")]
pub struct XpbdDistanceConstraintConfig {
    /// First chain-local node index. Virtual tips alias their parent's tail.
    pub node_a: usize,
    /// Second chain-local node index, resolved with the same aliasing rule.
    pub node_b: usize,
    /// Nonnegative target separation in simulation-space distance units.
    pub rest_length: f32,
    /// Nonnegative inverse stiffness, divided by the squared time step. Zero gives a rigid link.
    pub compliance: f32,
}

/// A real node owns its outgoing tail particle. A virtual terminal marks that same
/// endpoint for addressing by constraints and never writes a skeleton bone.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpringNodeConfig {
    /// Skeleton joint driven by this node, or `None` for a virtual tip.
    pub bone: Option<BoneId>,
    /// Earlier node in the same chain, or `None` for a simulation root.
    pub parent_node: Option<usize>,
    /// Rest vector from pivot to tail in bone-local units. A zero offset can be inferred from a real
    /// child.
    pub local_child_offset: Vec3,
    /// Fraction of velocity removed per fixed step.
    pub drag: f32,
    /// Original VRM damping, retained so depth curves apply before rate conversion.
    pub vrm_drag_60hz: Option<f32>,
    /// Fixed-step force multiplier preserving damped terminal velocity.
    pub force_response: f32,
    /// Restoring force applied to this node's tail each fixed step.
    pub stiffness: StiffnessModel,
    /// Fraction of frame translation followed without inertia, capped at one.
    pub world_damping_loc: f32,
    /// Fraction of frame rotation followed without inertia, capped at one during preparation.
    pub world_damping_rot: f32,
    /// Nonnegative particle collision radius in simulation units.
    pub hit_radius: f32,
    /// World-space gravity direction, normalized at build time with zero fallback.
    pub gravity_dir: Vec3,
    /// Nonnegative gravitational acceleration in meters per second squared.
    pub gravity_accel: f32,
    /// Angular bound on the outgoing segment relative to its reference orientation.
    pub limit: JointLimit,
    /// Path length from the chain root divided by the longest path, computed during build.
    pub length_rate_from_root: f32,
    /// Direct children including virtual tips, recomputed by the builder.
    pub child_count: u16,
}

impl Default for SpringNodeConfig {
    fn default() -> Self {
        Self {
            bone: None,
            parent_node: None,
            local_child_offset: Vec3::ZERO,
            drag: 0.0,
            vrm_drag_60hz: None,
            force_response: 1.0,
            stiffness: StiffnessModel::PosePull(0.0),
            world_damping_loc: 0.0,
            world_damping_rot: 0.0,
            hit_radius: 0.0,
            gravity_dir: Vec3::NEG_Y,
            gravity_accel: 0.0,
            limit: JointLimit::None,
            length_rate_from_root: 0.0,
            child_count: 0,
        }
    }
}

impl SpringNodeConfig {
    /// Create a real joint with a local tail offset and no external acceleration or stiffness.
    pub fn new(bone: BoneId, parent_node: Option<usize>, local_child_offset: Vec3) -> Self {
        Self {
            bone: Some(bone),
            parent_node,
            local_child_offset,
            ..Self::default()
        }
    }

    /// Import VRM 1.0 parameters for `fixed_dt`. The builder uses its configured
    /// step and the retained 60 Hz drag when baking curves. Two half steps retain
    /// the same fraction of velocity as one full step.
    pub fn from_vrm_1_0(
        bone: BoneId,
        local_child_offset: Vec3,
        drag_force: f32,
        stiffness: f32,
        gravity_dir: Vec3,
        gravity_power: f32,
        fixed_dt: f32,
    ) -> Self {
        let author_drag = clamp(drag_force, 0.0, 1.0);
        let (drag, force_response) = vrm_response(author_drag, fixed_dt);
        Self {
            drag,
            vrm_drag_60hz: Some(author_drag),
            force_response,
            stiffness: StiffnessModel::VrmDirectional(stiffness),
            gravity_dir: vec3_normalize_or_zero(gravity_dir),
            gravity_accel: gravity_power * 60.0,
            ..Self::new(bone, None, local_child_offset)
        }
    }

    fn bake(&mut self, curves: &DepthCurves, fixed_dt: f32) -> Result<(), SpringConfigError> {
        let t = self.length_rate_from_root;
        let multiplier = curves.drag.sample(t)?;
        if let Some(authored) = self.vrm_drag_60hz {
            (self.drag, self.force_response) =
                vrm_response((authored * multiplier).min(1.0), fixed_dt);
        } else {
            self.drag *= multiplier;
        }
        self.world_damping_loc *= curves.world_damping_loc.sample(t)?;
        self.world_damping_rot *= curves.world_damping_rot.sample(t)?;
        self.hit_radius *= curves.hit_radius.sample(t)?;
        self.gravity_accel *= curves.gravity_scale.sample(t)?;
        let (StiffnessModel::PosePull(k) | StiffnessModel::VrmDirectional(k)) = &mut self.stiffness;
        *k *= curves.stiffness.sample(t)?;
        if !self.valid() {
            return Err(SpringConfigError::InvalidParameter);
        }
        self.drag = self.drag.min(1.0);
        self.world_damping_loc = self.world_damping_loc.min(1.0);
        self.world_damping_rot = self.world_damping_rot.min(1.0);
        self.gravity_dir = vec3_normalize_or_zero(self.gravity_dir);
        Ok(())
    }
    fn valid(&self) -> bool {
        let (StiffnessModel::PosePull(k) | StiffnessModel::VrmDirectional(k)) = self.stiffness;
        [
            k,
            self.drag,
            self.world_damping_loc,
            self.world_damping_rot,
            self.hit_radius,
            self.gravity_accel,
            self.force_response,
        ]
        .into_iter()
        .all(nonnegative)
            && valid_limit(self.limit)
            && self.local_child_offset.is_finite()
            && self.gravity_dir.is_finite()
            && (0.0..=1.0).contains(&self.length_rate_from_root)
            && self.vrm_drag_60hz.is_none_or(|d| (0.0..=1.0).contains(&d))
    }
}

fn valid_limit(limit: JointLimit) -> bool {
    use crate::limits::SwingLimit;
    let finite = |a: Radians| a.get().is_finite();
    let (frame, angles_ok) = match limit {
        JointLimit::None => return true,
        JointLimit::Cone {
            local_frame,
            max_angle,
        } => (local_frame, finite(max_angle)),
        JointLimit::Hinge {
            local_frame,
            min_angle,
            max_angle,
        } => (local_frame, finite(min_angle) && finite(max_angle)),
        JointLimit::Spherical {
            local_frame,
            max_pitch,
            max_yaw,
        } => (local_frame, finite(max_pitch) && finite(max_yaw)),
        JointLimit::EllipticalCone {
            local_frame,
            min_x,
            max_x,
            min_z,
            max_z,
        } => (
            local_frame,
            [min_x, max_x, min_z, max_z].into_iter().all(finite),
        ),
        JointLimit::SwingTwist {
            local_frame,
            swing,
            min_twist,
            max_twist,
        } => {
            let swing_ok = match swing {
                SwingLimit::None => true,
                SwingLimit::Cone { max_angle } => finite(max_angle),
                SwingLimit::EllipticalCone {
                    min_x,
                    max_x,
                    min_z,
                    max_z,
                } => [min_x, max_x, min_z, max_z].into_iter().all(finite),
            };
            (
                local_frame,
                swing_ok && finite(min_twist) && finite(max_twist),
            )
        }
    };
    angles_ok && frame.is_finite()
}

// The steady displacement per second is acceleration * dt / drag. Match
// its 60 Hz value while retaining the exponential velocity decay per second.
fn vrm_response(drag: f32, fixed_dt: f32) -> (f32, f32) {
    let ratio = fixed_dt * 60.0;
    if ratio == 1.0 || drag == 0.0 {
        return (drag, 1.0);
    }
    let d = f64::from(drag);
    let ratio = f64::from(ratio);
    #[cfg(feature = "libm")]
    let step_drag = -libm::expm1(ratio * libm::log1p(-d));
    #[cfg(not(feature = "libm"))]
    let step_drag = -(ratio * (-d).ln_1p()).exp_m1();
    (step_drag as f32, (step_drag / (ratio * d)) as f32)
}

/// One parent-first particle hierarchy with a shared simulation frame and collision set.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpringChainConfig {
    /// Real joints and virtual tips in parent-before-child order.
    pub nodes: Vec<SpringNodeConfig>,
    /// Storage frame and response to motion of the character or center bone.
    pub sim_space: SimSpace,
    /// Reference orientation for restoring forces and limits.
    pub target_pose: TargetPoseSource,
    /// Positive length in local units adds a virtual tip to each real leaf. Zero disables
    /// generation.
    pub dummy_tip_length: f32,
    /// Depth multipliers consumed when the builder prepares the nodes.
    pub depth_curves: DepthCurves,
    /// Animated displacements applied to selected particles.
    pub sync_bones: Vec<SyncBoneConfig>,
    /// Additional XPBD links between tails within this chain.
    pub constraints: Vec<XpbdDistanceConstraintConfig>,
    /// Test segment interiors against colliders in addition to particle contacts.
    pub collide_rods: bool,
    /// `None` selects all rig colliders. An empty selection skips rig colliders.
    /// Per-frame external colliders always apply.
    pub collider_indices: Option<Box<[usize]>>,
}

impl SpringChainConfig {
    /// Start a world-space chain following the animated pose, with all rig colliders selected.
    pub fn new(nodes: impl Into<Vec<SpringNodeConfig>>) -> Self {
        Self {
            nodes: nodes.into(),
            ..Self::default()
        }
    }

    fn particle(&self, index: usize) -> Result<usize, SpringConfigError> {
        let node = self
            .nodes
            .get(index)
            .ok_or(SpringConfigError::InvalidNode(index))?;
        Ok(if node.bone.is_none() {
            node.parent_node
                .ok_or(SpringConfigError::InvalidNode(index))?
        } else {
            index
        })
    }
}

// Motion response parameters affect each chain independently of its frame.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum FrameKey {
    World,
    CharacterRoot,
    Center(BoneId),
}

/// Per-chain indices into the shared frame and wind samples.
#[derive(Clone, Debug)]
pub(super) struct ChainPlan {
    pub frame: usize,
    pub wind_slots: Box<[usize]>,
    pub needs_post_subtree_refresh: bool,
}

impl SpringChainConfig {
    pub(super) fn needs_post_subtree_refresh(&self, skeleton: &Skeleton) -> bool {
        // Every real node belongs to a root's contiguous DFS subtree. Extra
        // descendants (including another chain) need a refresh after writeback.
        let mut descendants = 0usize;
        let mut real = 0;
        for node in &self.nodes {
            if let Some(bone) = node.bone {
                real += 1;
                if node.parent_node.is_none() {
                    descendants =
                        descendants.saturating_add(skeleton.subtree_end(bone) - bone.index());
                }
            }
        }
        descendants != real
    }
}

/// Expand sorted references in DFS order. Any already emitted ancestor of
/// the next bone must also contain the immediately preceding reference.
pub(super) fn expand_ancestors(skeleton: &Skeleton, refs: &[BoneId], out: &mut Vec<BoneId>) {
    out.clear();
    for &bone in refs {
        let start = out.len();
        let previous = out.last().copied();
        out.push(bone);
        let mut current = bone;
        while let Some(parent) = skeleton.parent(current) {
            if previous.is_some_and(|p| skeleton.is_in_subtree(parent, p)) {
                break;
            }
            out.push(parent);
            current = parent;
        }
        out[start..].reverse();
    }
}

/// Prepared rig. Rebuild after changing bone references, simulation frames, or
/// baked node depths. Keep topology and fixed step unchanged for the lifetime of its state.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "RigData"))]
#[doc(alias = "spring-bone")]
#[doc(alias = "vrm")]
#[doc(alias = "kawaii")]
pub struct SpringRigConfig {
    substep: SubstepConfig,
    chains: Box<[SpringChainConfig]>,
    colliders: Box<[SpringColliderConfig]>,
    pub(crate) bone_count: usize,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(super) fk_bones: Box<[BoneId]>,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(super) needs_skeleton: bool,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(super) plans: Box<[ChainPlan]>,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(super) writeback: Box<[WritebackRoot]>,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(super) frame_count: usize,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(super) wind_depths: Box<[f32]>,
}

// Derived data depends on whether a skeleton was available at load time.
impl PartialEq for SpringRigConfig {
    fn eq(&self, other: &Self) -> bool {
        self.substep == other.substep
            && self.chains == other.chains
            && self.colliders == other.colliders
            && self.bone_count == other.bone_count
    }
}

// Separate root trees can interleave across chains. Keep the particle buffers
// in authoring order while visiting these trees in skeleton DFS order.
#[derive(Clone, Debug)]
pub(super) struct WritebackRoot {
    pub bone: BoneId,
    pub chain: usize,
    pub state_start: usize,
    pub nodes: Vec<usize>,
}

impl SpringRigConfig {
    /// Timing and iteration policy shared by all prepared chains.
    pub fn substep(&self) -> &SubstepConfig {
        &self.substep
    }
    /// Chains in insertion order with curves baked and virtual tips resolved.
    pub fn chains(&self) -> &[SpringChainConfig] {
        &self.chains
    }
    /// Bone-local shapes in the index order used by chain collision selections.
    pub fn colliders(&self) -> &[SpringColliderConfig] {
        &self.colliders
    }

    pub(super) fn active_bones<'a>(&'a self, restored: &'a [BoneId]) -> &'a [BoneId] {
        if self.needs_skeleton {
            restored
        } else {
            &self.fk_bones
        }
    }

    /// Total state slots across all chains, including virtual tips.
    pub fn node_count(&self) -> usize {
        self.chains.iter().map(|c| c.nodes.len()).sum()
    }
}

#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
struct RigData {
    substep: SubstepConfig,
    chains: Box<[SpringChainConfig]>,
    colliders: Box<[SpringColliderConfig]>,
    bone_count: usize,
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
impl TryFrom<RigData> for SpringRigConfig {
    type Error = SpringConfigError;
    fn try_from(data: RigData) -> Result<Self, Self::Error> {
        data.prepare(None)
    }
}

impl RigData {
    // Shared by the builder and deserialization. Never bake a prepared rig twice.
    fn validate(&self) -> Result<(), SpringConfigError> {
        use SpringConfigError::*;
        let sub = self.substep;
        if !valid_fixed_dt(sub.fixed_dt)
            || sub.max_substeps == 0
            || sub.max_angular_speed.is_some_and(|v| !nonnegative(v))
        {
            return Err(InvalidSubstep);
        }
        if self.bone_count >= u16::MAX as usize {
            return Err(InvalidParameter);
        }
        let bone = |b: BoneId| {
            if b.index() < self.bone_count {
                Ok(())
            } else {
                Err(InvalidBone(b))
            }
        };
        for (i, c) in self.colliders.iter().enumerate() {
            bone(c.bone)?;
            if !c.shape.valid() {
                return Err(InvalidCollider(i));
            }
        }
        let mut seen = vec![false; self.bone_count];
        for chain in &self.chains {
            match chain.sim_space {
                SimSpace::CenterBone { bone: b, .. } => bone(b)?,
                SimSpace::CharacterRoot {
                    teleport_angle,
                    teleport_distance,
                    move_scale,
                } if !nonnegative(teleport_angle.get())
                    || !nonnegative(teleport_distance)
                    || !move_scale.is_finite() =>
                {
                    return Err(InvalidParameter);
                }
                _ => {}
            }
            if chain.nodes.is_empty()
                || !nonnegative(chain.dummy_tip_length)
                || chain.depth_curves != DepthCurves::default()
            {
                return Err(InvalidParameter);
            }
            if let Some(indices) = &chain.collider_indices {
                let mut selected = vec![false; self.colliders.len()];
                for &i in indices {
                    if i >= selected.len() || selected[i] {
                        return Err(InvalidCollider(i));
                    }
                    selected[i] = true;
                }
            }
            let mut counts = vec![0usize; chain.nodes.len()];
            for (i, node) in chain.nodes.iter().enumerate() {
                if !node.valid()
                    || node.drag > 1.0
                    || node.world_damping_rot > 1.0
                    || node.world_damping_loc > 1.0
                {
                    return Err(InvalidNode(i));
                }
                if let Some(b) = node.bone {
                    bone(b)?;
                    if seen[b.index()] {
                        return Err(DuplicateBone(b));
                    }
                    seen[b.index()] = true;
                }
                if let Some(p) = node.parent_node {
                    if p >= i
                        || chain.nodes[p].bone.is_none()
                        || (node.bone.is_none() && chain.nodes[p].child_count != 1)
                    {
                        return Err(InvalidParent(i));
                    }
                    counts[p] += 1;
                } else if node.bone.is_none() {
                    return Err(InvalidParent(i));
                }
            }
            for (i, node) in chain.nodes.iter().enumerate() {
                if counts[i] != usize::from(node.child_count) {
                    return Err(InvalidNode(i));
                }
            }
            for c in &chain.constraints {
                if c.node_a == c.node_b
                    || chain.particle(c.node_a)? != c.node_a
                    || chain.particle(c.node_b)? != c.node_b
                    || !nonnegative(c.rest_length)
                    || !nonnegative(c.compliance)
                {
                    return Err(InvalidParameter);
                }
            }
            for sync in &chain.sync_bones {
                bone(sync.source_bone)?;
                for &(i, mask) in &sync.target_nodes {
                    if chain.particle(i)? != i || !mask.is_finite() {
                        return Err(InvalidNode(i));
                    }
                }
            }
        }
        Ok(())
    }

    fn prepare(self, skeleton: Option<&Skeleton>) -> Result<SpringRigConfig, SpringConfigError> {
        self.validate()?;
        let mut refs: Vec<_> = self.colliders.iter().map(|c| c.bone).collect();
        let mut frames = BTreeMap::new();
        let mut depths = BTreeMap::new();
        let mut wind_depths = Vec::new();
        let mut plans = Vec::with_capacity(self.chains.len());
        let mut writeback = Vec::new();
        let mut roots = Vec::new();
        let mut state_start = 0;
        for (index, chain) in self.chains.iter().enumerate() {
            roots.clear();
            for (i, node) in chain.nodes.iter().enumerate() {
                let root: usize = match node.parent_node {
                    Some(p) => roots[p],
                    None => {
                        writeback.push(WritebackRoot {
                            bone: node.bone.unwrap(),
                            chain: index,
                            state_start,
                            nodes: Vec::new(),
                        });
                        writeback.len() - 1
                    }
                };
                roots.push(root);
                if node.bone.is_some() {
                    writeback[root].nodes.push(i);
                }
            }
            state_start += chain.nodes.len();
            refs.extend(chain.sync_bones.iter().map(|s| s.source_bone));
            let key = match chain.sim_space {
                SimSpace::World => FrameKey::World,
                SimSpace::CharacterRoot { .. } => FrameKey::CharacterRoot,
                SimSpace::CenterBone { bone, .. } => {
                    refs.push(bone);
                    FrameKey::Center(bone)
                }
            };
            let next = frames.len();
            let frame = *frames.entry(key).or_insert(next);
            let mut wind_slots = Vec::with_capacity(chain.nodes.len());
            for node in &chain.nodes {
                if let Some(b) = node.bone {
                    refs.push(b);
                    let depth = node.length_rate_from_root;
                    let slot = depths.entry(depth.to_bits()).or_insert_with(|| {
                        wind_depths.push(depth);
                        wind_depths.len() - 1
                    });
                    wind_slots.push(*slot);
                } else {
                    wind_slots.push(0);
                }
            }
            plans.push(ChainPlan {
                frame,
                wind_slots: wind_slots.into_boxed_slice(),
                needs_post_subtree_refresh: skeleton
                    .is_some_and(|sk| chain.needs_post_subtree_refresh(sk)),
            });
        }
        writeback.sort_unstable_by_key(|r| r.bone);
        refs.sort_unstable();
        refs.dedup();
        // RigData has no skeleton topology. On restore the state expands these
        // direct references once, when the skeleton is first supplied.
        if let Some(sk) = skeleton {
            let mut bones = Vec::with_capacity(refs.len());
            expand_ancestors(sk, &refs, &mut bones);
            refs = bones;
        }
        Ok(SpringRigConfig {
            substep: self.substep,
            chains: self.chains,
            colliders: self.colliders,
            bone_count: self.bone_count,
            fk_bones: refs.into_boxed_slice(),
            needs_skeleton: skeleton.is_none(),
            plans: plans.into_boxed_slice(),
            writeback: writeback.into_boxed_slice(),
            frame_count: frames.len(),
            wind_depths: wind_depths.into_boxed_slice(),
        })
    }
}

/// Reason preparation or validation of a spring rig failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SpringConfigError {
    /// Invalid fixed interval, zero catch-up budget or invalid angular speed cap.
    InvalidSubstep,
    /// A rig parameter violates its range or a link resolves to the same particle twice.
    InvalidParameter,
    /// Curve depths are unordered or outside `[0, 1]`, or a multiplier is negative or non-finite.
    InvalidCurve,
    /// Referenced DFS handle falls outside the skeleton.
    InvalidBone(BoneId),
    /// Multiple simulation nodes claim the same skeleton joint.
    DuplicateBone(BoneId),
    /// Chain-local node with an invalid parent link or incompatible skeleton ancestry.
    InvalidParent(usize),
    /// Node index outside the chain or referring to invalid particle data.
    InvalidNode(usize),
    /// Rig collider index with invalid geometry or an invalid selection entry.
    InvalidCollider(usize),
}

impl fmt::Display for SpringConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidSubstep => {
                f.write_str("invalid spring time step, step count or angular speed")
            }
            Self::InvalidParameter => f.write_str("invalid spring rig parameter"),
            Self::InvalidCurve => f.write_str(
                "expected increasing depths in [0, 1] and nonnegative finite multipliers",
            ),
            Self::InvalidBone(b) => write!(f, "spring bone {} is outside the skeleton", b.index()),
            Self::DuplicateBone(b) => write!(f, "spring bone {} has multiple writers", b.index()),
            Self::InvalidParent(i) => write!(f, "invalid parent for spring node {i}"),
            Self::InvalidNode(i) => write!(f, "invalid spring node {i}"),
            Self::InvalidCollider(i) => write!(f, "invalid spring collider {i}"),
        }
    }
}
impl core::error::Error for SpringConfigError {}

fn nonnegative(x: f32) -> bool {
    x.is_finite() && x >= 0.0
}

/// Prepare shareable simulation data against a specific skeleton and rest pose.
#[derive(Debug)]
pub struct SpringRigBuilder<'a> {
    skeleton: &'a Skeleton,
    /// Fixed step used to bake rate-dependent parameters. Set before building.
    pub substep: SubstepConfig,
    chains: Vec<SpringChainConfig>,
    colliders: Vec<SpringColliderConfig>,
}

impl<'a> SpringRigBuilder<'a> {
    /// Start an empty rig with the default 60 Hz step.
    pub fn new(skeleton: &'a Skeleton) -> Self {
        Self {
            skeleton,
            substep: SubstepConfig::default(),
            chains: Vec::new(),
            colliders: Vec::new(),
        }
    }

    /// Register a bone-local shape and return its rig-wide selection index.
    pub fn add_collider(&mut self, collider: SpringColliderConfig) -> usize {
        self.colliders.push(collider);
        self.colliders.len() - 1
    }

    /// Append a hierarchy and return its index in [`SpringRigConfig::chains`].
    pub fn add_chain(&mut self, chain: SpringChainConfig) -> usize {
        self.chains.push(chain);
        self.chains.len() - 1
    }

    /// Validate topology and parameters, bake depth curves and resolve virtual tail aliases. Returns
    /// [`SpringConfigError`] if the rig cannot be prepared.
    pub fn build(self) -> Result<SpringRigConfig, SpringConfigError> {
        if !valid_fixed_dt(self.substep.fixed_dt) {
            return Err(SpringConfigError::InvalidSubstep);
        }
        let bone_count = self.skeleton.len();
        let mut seen = vec![false; bone_count];
        let mut chains = self.chains;
        for chain in &mut chains {
            if let Some(indices) = chain.collider_indices.take() {
                let mut selected = vec![false; self.colliders.len()];
                let mut unique = Vec::new();
                for i in indices.into_vec() {
                    let flag = selected
                        .get_mut(i)
                        .ok_or(SpringConfigError::InvalidCollider(i))?;
                    if !*flag {
                        unique.push(i);
                        *flag = true;
                    }
                }
                chain.collider_indices = Some(unique.into_boxed_slice());
            }
            prepare_nodes(self.skeleton, chain, &mut seen, self.substep.fixed_dt)?;
            // Resolve virtual aliases once so XPBD and SyncBone operate on the actual particle.
            for i in 0..chain.constraints.len() {
                let mut c = chain.constraints[i];
                c.node_a = chain.particle(c.node_a)?;
                c.node_b = chain.particle(c.node_b)?;
                if c.node_a == c.node_b || !nonnegative(c.rest_length) || !nonnegative(c.compliance)
                {
                    return Err(SpringConfigError::InvalidParameter);
                }
                chain.constraints[i] = c;
            }
            let mut sync_bones = core::mem::take(&mut chain.sync_bones);
            for sync in &mut sync_bones {
                for (i, weights) in &mut sync.target_nodes {
                    *i = chain.particle(*i)?;
                    if !weights.is_finite() {
                        return Err(SpringConfigError::InvalidParameter);
                    }
                }
            }
            chain.sync_bones = sync_bones;
        }
        RigData {
            substep: self.substep,
            chains: chains.into_boxed_slice(),
            colliders: self.colliders.into_boxed_slice(),
            bone_count,
        }
        .prepare(Some(self.skeleton))
    }
}

fn prepare_nodes(
    skeleton: &Skeleton,
    chain: &mut SpringChainConfig,
    seen: &mut [bool],
    fixed_dt: f32,
) -> Result<(), SpringConfigError> {
    let nodes = &mut chain.nodes;
    if nodes.is_empty() || !nonnegative(chain.dummy_tip_length) {
        return Err(SpringConfigError::InvalidParameter);
    }
    for i in 0..nodes.len() {
        let node = nodes[i];
        nodes[i].child_count = 0;
        if let Some(b) = node.bone {
            let slot = seen
                .get_mut(b.index())
                .ok_or(SpringConfigError::InvalidBone(b))?;
            if *slot {
                return Err(SpringConfigError::DuplicateBone(b));
            }
            *slot = true;
        }
        if let Some(p) = node.parent_node {
            if p >= i || nodes[p].bone.is_none() {
                return Err(SpringConfigError::InvalidParent(i));
            }
            let parent = &mut nodes[p];
            if let Some(b) = node.bone {
                if skeleton.parent(b) != parent.bone {
                    return Err(SpringConfigError::InvalidParent(i));
                }
                if parent.local_child_offset == Vec3::ZERO {
                    parent.local_child_offset = skeleton.rest_local(b).translation;
                }
            } else if node.local_child_offset != Vec3::ZERO {
                parent.local_child_offset = node.local_child_offset;
            }
            parent.child_count = parent
                .child_count
                .checked_add(1)
                .ok_or(SpringConfigError::InvalidParent(i))?;
        } else if node.bone.is_none() {
            return Err(SpringConfigError::InvalidParent(i));
        }
    }
    for i in 0..nodes.len() {
        let node = nodes[i];
        let Some(bone) = node.bone else {
            if nodes[node.parent_node.unwrap()].child_count != 1 {
                return Err(SpringConfigError::InvalidParent(i));
            }
            continue;
        };
        if node.child_count == 0 && chain.dummy_tip_length > 0.0 {
            let axis = vec3_normalize_or(node.local_child_offset, skeleton.default_axis(bone));
            nodes[i].local_child_offset = axis * chain.dummy_tip_length;
            nodes[i].child_count = 1;
            nodes.push(SpringNodeConfig {
                bone: None,
                parent_node: Some(i),
                local_child_offset: Vec3::ZERO,
                ..node
            });
        }
    }
    let mut longest = 0.0_f32;
    for i in 0..nodes.len() {
        let distance = nodes[i].parent_node.map_or(0.0, |p| {
            nodes[p].length_rate_from_root + vec3_length(nodes[p].local_child_offset)
        });
        nodes[i].length_rate_from_root = distance;
        longest = longest.max(distance);
    }
    let curves = core::mem::take(&mut chain.depth_curves);
    for node in nodes {
        if longest > EPS {
            node.length_rate_from_root /= longest;
        }
        node.bake(&curves, fixed_dt)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spring_bone::ColliderShape;
    use crate::{SkeletonBuilder, Transform};

    #[test]
    fn tiny_drag_retains_force_at_high_rates() {
        let (d, response) = vrm_response(1e-6, 1.0 / 2400.0);
        assert!((d - 2.5e-8).abs() < 1e-13 && (response - 1.0).abs() < 1e-6);
        assert_eq!(
            alloc::format!("{}", SpringConfigError::InvalidParent(3)),
            "invalid parent for spring node 3"
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn restored_chain_rejects_mismatched_skeleton_before_refresh() {
        use crate::spring_bone::{SpringRigState, step_spring_bones};
        let mut b = SkeletonBuilder::new(Default::default());
        b.add_bone(None, Transform::IDENTITY);
        b.add_bone(None, Transform::IDENTITY);
        let (sk, _) = b.build().unwrap();
        let mut root = SpringNodeConfig::new(BoneId(0), None, Vec3::Y);
        root.child_count = 1;
        let cfg = SpringRigConfig::try_from(RigData {
            bone_count: 2,
            chains: Box::new([SpringChainConfig::new([
                root,
                SpringNodeConfig::new(BoneId(1), Some(0), Vec3::Y),
            ])]),
            colliders: Box::new([]),
            substep: Default::default(),
        })
        .unwrap();
        let mut state = SpringRigState::new(&cfg);
        step_spring_bones(
            &sk,
            &mut crate::Pose::from_rest(&sk),
            &cfg,
            &mut state,
            &Default::default(),
            0.1,
            &mut crate::NoopDebugSink,
        );
        assert_eq!(state, SpringRigState::new(&cfg));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn reset_attaches_restored_rig_with_different_active_bones() {
        use crate::spring_bone::{SpringRigState, step_spring_bones};
        let mut b = SkeletonBuilder::new(Default::default());
        b.add_bone(None, Transform::IDENTITY);
        b.add_bone(Some(0), Transform::from_translation(Vec3::Y));
        b.add_bone(None, Transform::from_translation(Vec3::X));
        let (sk, _) = b.build().unwrap();
        let restored = |bone| {
            SpringRigConfig::try_from(RigData {
                bone_count: 3,
                substep: Default::default(),
                colliders: Box::new([]),
                chains: Box::new([SpringChainConfig::new([SpringNodeConfig::new(
                    BoneId(bone),
                    None,
                    Vec3::Y,
                )])]),
            })
            .unwrap()
        };
        let (first, second) = (restored(2), restored(0));
        let run = |cfg: &SpringRigConfig, state: &mut SpringRigState| {
            let mut pose = crate::Pose::from_rest(&sk);
            pose.set_local_translation(&sk, BoneId(0), Vec3::Z);
            step_spring_bones(
                &sk,
                &mut pose,
                cfg,
                state,
                &Default::default(),
                0.0,
                &mut crate::NoopDebugSink,
            );
            pose
        };
        let mut state = SpringRigState::new(&first);
        run(&first, &mut state);
        state.reset();
        let pose = run(&second, &mut state);
        assert_eq!(state.nodes[0].curr_pos, Vec3::Z + Vec3::Y);
        assert!(pose.model_if_synced(BoneId(1)).is_some());
    }

    #[test]
    fn active_fk_includes_only_references_and_their_ancestors() {
        let mut bones = SkeletonBuilder::new(Default::default());
        for parent in [
            None,
            Some(0),
            Some(1),
            Some(1),
            Some(0),
            Some(4),
            Some(0),
            Some(0),
            None,
        ] {
            bones.add_bone(parent, Transform::from_translation(Vec3::Y));
        }
        let sk = bones.build().unwrap().0;
        let mut chain = SpringChainConfig::new([SpringNodeConfig::new(BoneId(2), None, Vec3::Y)]);
        chain.sim_space = SimSpace::CenterBone {
            bone: BoneId(5),
            reflect_root_motion: true,
        };
        chain.sync_bones.push(SyncBoneConfig {
            source_bone: BoneId(6),
            target_nodes: Box::new([(0, Vec3::ONE)]),
        });
        let mut builder = SpringRigBuilder::new(&sk);
        builder.add_chain(chain);
        builder.add_collider(SpringColliderConfig {
            bone: BoneId(7),
            shape: ColliderShape::Sphere {
                offset: Vec3::ZERO,
                radius: 0.1,
                inside: false,
            },
        });
        let rig = builder.build().unwrap();
        assert_eq!(&*rig.fk_bones, &[0, 1, 2, 4, 5, 6, 7].map(BoneId));
        assert!(!rig.plans[0].needs_post_subtree_refresh);

        #[cfg(feature = "serde")]
        {
            use crate::spring_bone::{ExternalForceInput, SpringRigState, step_spring_bones};
            use crate::{NoopDebugSink, Pose};
            let restored = SpringRigConfig::try_from(RigData {
                substep: *rig.substep(),
                chains: rig.chains().into(),
                colliders: rig.colliders().into(),
                bone_count: sk.len(),
            })
            .unwrap();
            assert_eq!(restored, rig);
            let run = |cfg: &SpringRigConfig| {
                let mut state = SpringRigState::new(cfg);
                let mut pose = Pose::from_rest(&sk);
                pose.set_local_translation(&sk, BoneId(4), Vec3::Z);
                step_spring_bones(
                    &sk,
                    &mut pose,
                    cfg,
                    &mut state,
                    &ExternalForceInput::default(),
                    2.5 * cfg.substep().fixed_dt,
                    &mut NoopDebugSink,
                );
                (state, pose.local(BoneId(2)))
            };
            assert_eq!(run(&restored), run(&rig));
        }
    }

    #[test]
    fn bakes_depth_from_lengths_and_appends_a_terminal_without_changing_indices() {
        let mut skeleton = SkeletonBuilder::new(Default::default());
        skeleton.add_bone(None, Transform::IDENTITY);
        skeleton.add_bone(Some(0), Transform::from_translation(Vec3::Y));
        let sk = skeleton.build().unwrap().0;
        let mut builder = SpringRigBuilder::new(&sk);
        let mut chain = SpringChainConfig::new([
            SpringNodeConfig::new(BoneId(0), None, Vec3::ZERO),
            SpringNodeConfig::new(BoneId(1), Some(0), Vec3::ZERO),
        ]);
        chain.dummy_tip_length = 3.0;
        let ramp = DepthCurve::linear(0.0, 1.0);
        chain.depth_curves = DepthCurves {
            drag: ramp.clone(),
            stiffness: ramp.clone(),
            hit_radius: ramp.clone(),
            gravity_scale: ramp.clone(),
            world_damping_loc: ramp.clone(),
            world_damping_rot: ramp,
        };
        let node = &mut chain.nodes[1];
        node.drag = 0.8;
        node.stiffness = StiffnessModel::PosePull(8.0);
        node.gravity_accel = 4.0;
        node.hit_radius = 0.4;
        node.world_damping_loc = 0.2;
        node.world_damping_rot = 0.6;
        builder.add_chain(chain);
        let cfg = builder.build().unwrap();
        let nodes = &cfg.chains()[0].nodes;
        assert_eq!(nodes.len(), 3);
        assert_eq!(nodes[0].local_child_offset, Vec3::Y);
        assert_eq!(nodes[1].local_child_offset, Vec3::Y * 3.0);
        assert_eq!(nodes[1].child_count, 1);
        assert_eq!(nodes[1].length_rate_from_root, 0.25);
        assert_eq!(nodes[1].drag, 0.2);
        assert_eq!(nodes[1].stiffness, StiffnessModel::PosePull(2.0));
        assert_eq!(nodes[1].gravity_accel, 1.0);
        assert_eq!(nodes[1].hit_radius, 0.1);
        assert_eq!(nodes[1].world_damping_loc, 0.05);
        assert_eq!(nodes[1].world_damping_rot, 0.15);
        assert_eq!(nodes[2].bone, None);
        assert_eq!(nodes[2].parent_node, Some(1));
        assert_eq!(nodes[2].length_rate_from_root, 1.0);
    }

    #[test]
    fn rejects_forward_parents_invalid_colliders_and_invalid_timesteps() {
        let mut skeleton = SkeletonBuilder::new(Default::default());
        skeleton.add_bone(None, Transform::IDENTITY);
        let sk = skeleton.build().unwrap().0;
        let mut builder = SpringRigBuilder::new(&sk);
        builder.add_chain(SpringChainConfig::new([SpringNodeConfig::new(
            BoneId(0),
            Some(1),
            Vec3::Y,
        )]));
        assert_eq!(builder.build(), Err(SpringConfigError::InvalidParent(0)));
        let mut builder = SpringRigBuilder::new(&sk);
        builder.add_collider(SpringColliderConfig {
            bone: BoneId(1),
            shape: ColliderShape::Sphere {
                offset: Vec3::ZERO,
                radius: 0.5,
                inside: false,
            },
        });
        assert_eq!(
            builder.build(),
            Err(SpringConfigError::InvalidBone(BoneId(1)))
        );
        for dt in [0.0, -1.0, f32::NAN, f32::INFINITY, 2e19, f32::MAX] {
            let mut builder = SpringRigBuilder::new(&sk);
            builder.substep.fixed_dt = dt;
            assert_eq!(builder.build(), Err(SpringConfigError::InvalidSubstep));
        }
    }

    #[test]
    fn collider_selection_deduplicates_in_first_seen_order() {
        let mut skeleton = SkeletonBuilder::new(Default::default());
        skeleton.add_bone(None, Transform::IDENTITY);
        let sk = skeleton.build().unwrap().0;
        let mut builder = SpringRigBuilder::new(&sk);
        let mut chain = SpringChainConfig::new([SpringNodeConfig::new(BoneId(0), None, Vec3::Y)]);
        chain.collider_indices = Some(Box::new([2, 0, 2, 2, 1, 0]));
        builder.add_chain(chain);
        for radius in [0.1, 0.2, 0.3] {
            builder.add_collider(SpringColliderConfig {
                bone: BoneId(0),
                shape: ColliderShape::Sphere {
                    offset: Vec3::ZERO,
                    radius,
                    inside: false,
                },
            });
        }
        let rig = builder.build().unwrap();
        assert_eq!(
            rig.chains()[0].collider_indices.as_deref(),
            Some(&[2, 0, 1][..])
        );
    }

    #[test]
    fn malformed_shape_parameters_are_rejected_before_resolution() {
        use ColliderShape::*;
        let mut skeleton = SkeletonBuilder::new(Default::default());
        skeleton.add_bone(None, Transform::IDENTITY);
        let sk = skeleton.build().unwrap().0;
        for shape in [
            Sphere {
                offset: Vec3::NAN,
                radius: 0.3,
                inside: false,
            },
            Capsule {
                head: Vec3::X,
                tail: Vec3::Y,
                radius: f32::INFINITY,
                inside: true,
            },
            TaperedCapsule {
                head: Vec3::X,
                tail: Vec3::Y,
                radius0: 0.1,
                radius1: f32::NAN,
            },
            Obb {
                offset: Vec3::ZERO,
                rotation: glam::Quat::NAN,
                half_extents: Vec3::ONE,
            },
            HalfSpacePlane {
                offset: Vec3::ZERO,
                normal: Vec3::NAN,
            },
        ] {
            let mut builder = SpringRigBuilder::new(&sk);
            builder.add_collider(SpringColliderConfig {
                bone: BoneId(0),
                shape,
            });
            assert_eq!(builder.build(), Err(SpringConfigError::InvalidCollider(0)));
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_rig_conversion_rejects_invalid_indices_and_topology() {
        let data = || RigData {
            substep: SubstepConfig::default(),
            bone_count: 1,
            colliders: Box::new([]),
            chains: Box::new([SpringChainConfig::new([SpringNodeConfig::new(
                BoneId(0),
                None,
                Vec3::Y,
            )])]),
        };
        assert!(SpringRigConfig::try_from(data()).is_ok());
        let mut bad = data();
        bad.chains[0].nodes[0].limit = JointLimit::Cone {
            max_angle: Radians(f32::NAN),
            local_frame: glam::Quat::IDENTITY,
        };
        assert!(SpringRigConfig::try_from(bad).is_err());
        let mut bad = data();
        bad.chains[0].nodes[0].parent_node = Some(usize::MAX);
        assert!(SpringRigConfig::try_from(bad).is_err());
        let mut bad = data();
        bad.chains[0].collider_indices = Some(Box::new([0]));
        assert!(SpringRigConfig::try_from(bad).is_err());
        let mut bad = data();
        bad.chains[0]
            .constraints
            .push(XpbdDistanceConstraintConfig {
                node_a: 0,
                node_b: 1,
                rest_length: 1.0,
                compliance: 0.0,
            });
        assert!(SpringRigConfig::try_from(bad).is_err());
        let mut bad = data();
        bad.chains[0].sync_bones.push(SyncBoneConfig {
            source_bone: BoneId(0),
            target_nodes: Box::new([(1, Vec3::X)]),
        });
        assert!(SpringRigConfig::try_from(bad).is_err());
        let mut bad = data();
        bad.chains[0].sim_space = SimSpace::CenterBone {
            bone: BoneId(1),
            reflect_root_motion: false,
        };
        assert!(SpringRigConfig::try_from(bad).is_err());
    }
}
