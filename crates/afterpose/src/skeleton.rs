//! Build a validated skeleton and map imported bone indices to depth-first pre-order.
//!
//! [`SkeletonBuilder`] accepts forward parent references and multiple roots. Keep the
//! [`SkeletonRemap`] to reorder samples, names and inverse bind matrices. Each subtree
//! occupies a single half-open interval.
//!
//! ```
//! use afterpose::{BoneId, SkeletonBuilder, Transform};
//!
//! let mut builder = SkeletonBuilder::new(Default::default());
//! let child = builder.add_bone(Some(1), Transform::IDENTITY);
//! let parent = builder.add_bone(None, Transform::IDENTITY);
//! let (rig, map) = builder.build()?;
//! let root = map.old_to_new[parent as usize];
//! assert_eq!(root, BoneId(0));
//! assert_eq!(rig.parent(map.old_to_new[child as usize]), Some(root));
//! assert_eq!(root.index()..rig.subtree_end(root), 0..2);
//! # Ok::<(), afterpose::SkeletonError>(())
//! ```

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use glam::{Affine3A, Vec3};

use crate::math::{
    EPS, EPS_SQ, quat_length_sq, quat_mul_vec3, quat_normalize, vec3_cross, vec3_dot,
    vec3_length_sq, vec3_normalize_checked, vec3_normalize_or,
};
use crate::pose::Transform;

/// DFS pre-order handle scoped to one [`Skeleton`]. Use [`SkeletonRemap`] for imported indices.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(transparent)]
pub struct BoneId(
    /// Zero-based DFS index, or `u16::MAX` for [`BoneId::NONE`].
    pub u16,
);

impl BoneId {
    /// Sentinel value representing no parent / invalid bone.
    pub const NONE: Self = Self(u16::MAX);

    /// Wrap a DFS pre-order index, rejecting only the reserved [`Self::NONE`] value. Check bounds
    /// against the intended [`Skeleton`] separately.
    #[inline]
    pub const fn new(index: u16) -> Option<Self> {
        if index == u16::MAX {
            None
        } else {
            Some(Self(index))
        }
    }

    /// Widen the raw index for slice access. The sentinel widens to 65,535.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Whether this handle denotes the absent parent of a root.
    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == u16::MAX
    }

    /// Whether this handle differs from [`Self::NONE`], irrespective of rig size.
    #[inline]
    pub const fn is_some(self) -> bool {
        self.0 != u16::MAX
    }
}

/// Coordinate system handedness.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Handedness {
    /// Right-handed (`+1.0`: glTF, Bevy, Godot).
    RightHanded,
    /// Left-handed (`-1.0`: Unity, Unreal Engine).
    LeftHanded,
}

impl Handedness {
    /// Cross-product multiplier for the right axis, +1 for right-handed and −1 for left-handed.
    #[inline]
    pub const fn sign(self) -> f32 {
        match self {
            Self::RightHanded => 1.0,
            Self::LeftHanded => -1.0,
        }
    }
}

/// Host engine coordinate system convention (SI meters recommended).
///
/// Right vector is defined canonically as `handedness.sign() * forward.cross(up)`:
/// - `RH_Y_UP` (`up = +Y, forward = -Z`) -> `right = +X` (Bevy / Godot camera / OpenGL)
/// - `RH_Y_UP_POS_Z` (`up = +Y, forward = +Z`) -> `right = -X` (glTF / VRM character forward)
/// - `LH_Y_UP` (`up = +Y, forward = +Z`) -> `right = +X` (Unity)
/// - `LH_Z_UP` (`up = +Z, forward = +X`) -> `right = +Y` (Unreal Engine)
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CoordSystem {
    /// Unit world vector opposite gravity.
    pub up: Vec3,
    /// Unit forward vector perpendicular to `up`.
    pub forward: Vec3,
    /// Orientation used to derive the right axis and signed joint angles.
    pub handedness: Handedness,
}

impl CoordSystem {
    /// Right-handed, Y up, −Z forward. This is the default basis.
    pub const RH_Y_UP: Self = Self {
        up: Vec3::Y,
        forward: Vec3::NEG_Z,
        handedness: Handedness::RightHanded,
    };
    /// Right-handed, Y up, +Z forward, as for a VRM character.
    pub const RH_Y_UP_POS_Z: Self = Self {
        up: Vec3::Y,
        forward: Vec3::Z,
        handedness: Handedness::RightHanded,
    };
    /// Left-handed, Y up, +Z forward.
    pub const LH_Y_UP: Self = Self {
        up: Vec3::Y,
        forward: Vec3::Z,
        handedness: Handedness::LeftHanded,
    };
    /// Left-handed, Z up, +X forward.
    pub const LH_Z_UP: Self = Self {
        up: Vec3::Z,
        forward: Vec3::X,
        handedness: Handedness::LeftHanded,
    };

    /// Normalize `up` and project `forward` onto the perpendicular plane.
    /// Returns [`SkeletonError::InvalidCoordSystem`] for non-finite, degenerate or
    /// effectively collinear inputs.
    pub fn try_new(up: Vec3, forward: Vec3, handedness: Handedness) -> Result<Self, SkeletonError> {
        let unit_up = vec3_normalize_checked(up).ok_or(SkeletonError::InvalidCoordSystem)?;
        let forward = vec3_normalize_checked(forward).ok_or(SkeletonError::InvalidCoordSystem)?;
        let normal = vec3_normalize_checked(vec3_cross(unit_up, forward))
            .ok_or(SkeletonError::InvalidCoordSystem)?;
        let unit_fwd = vec3_normalize_checked(vec3_cross(normal, unit_up))
            .ok_or(SkeletonError::InvalidCoordSystem)?;
        if vec3_dot(unit_up, unit_fwd).abs() > EPS {
            return Err(SkeletonError::InvalidCoordSystem);
        }
        Ok(Self {
            up: unit_up,
            forward: unit_fwd,
            handedness,
        })
    }

    /// Computes the canonical right axis (`handedness.sign() * forward.cross(up)`).
    #[inline]
    pub fn right(&self) -> Vec3 {
        vec3_normalize_or(
            vec3_cross(self.forward, self.up) * self.handedness.sign(),
            Vec3::X,
        )
    }

    /// Computes the canonical world gravity direction (`-up`).
    #[inline]
    pub fn down(&self) -> Vec3 {
        -self.up
    }
}

impl Default for CoordSystem {
    fn default() -> Self {
        Self::RH_Y_UP
    }
}

/// Cardinal local bone axis (cross-DCC compatibility: Blender `+Y`, Maya/UE `+X`, Mixamo `+Z`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BoneAxis {
    /// Positive local X, often the length axis of a Maya joint.
    PosX,
    /// Negative local X.
    NegX,
    /// Positive local Y, the length axis of a Blender bone.
    PosY,
    /// Negative local Y.
    NegY,
    /// Positive local Z.
    PosZ,
    /// Negative local Z.
    NegZ,
}

impl BoneAxis {
    /// Unit vector in the bone's local frame.
    #[inline]
    pub const fn as_vec3(self) -> Vec3 {
        match self {
            Self::PosX => Vec3::X,
            Self::NegX => Vec3::NEG_X,
            Self::PosY => Vec3::Y,
            Self::NegY => Vec3::NEG_Y,
            Self::PosZ => Vec3::Z,
            Self::NegZ => Vec3::NEG_Z,
        }
    }
}

/// Flexible direction specification for bones or virtual leaf extensions.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BoneDirection {
    /// Use a signed cardinal axis in the bone's local frame.
    Axis(BoneAxis),
    /// Derives direction from incoming parent-to-bone vector pulled into the bone's local rest frame.
    FromParent,
    /// Normalize a local vector, falling back to [`Skeleton::default_axis`] if degenerate.
    Custom(Vec3),
}

/// Strongly typed angle in radians (prevents degree/radian mix-ups).
#[derive(Copy, Clone, Debug, Default, PartialEq, PartialOrd)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(transparent)]
pub struct Radians(
    /// Unwrapped angle in radians. Construction does not check finiteness.
    pub f32,
);

impl Radians {
    /// Zero angular displacement.
    pub const ZERO: Self = Self(0.0);

    /// Wrap a radian value without normalization or range checks.
    #[inline]
    pub const fn from_radians(rad: f32) -> Self {
        Self(rad)
    }

    /// Convert degrees to radians, preserving the sign and full turns.
    #[inline]
    pub const fn from_degrees(deg: f32) -> Self {
        Self(deg * (core::f32::consts::PI / 180.0))
    }

    /// Signed angle in radians, without wrapping.
    #[inline]
    pub const fn get(self) -> f32 {
        self.0
    }

    /// Convert to degrees without reducing modulo 360.
    #[inline]
    pub const fn to_degrees(self) -> f32 {
        self.0 * (180.0 / core::f32::consts::PI)
    }
}

/// Errors produced when building or deserializing a [`Skeleton`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SkeletonError {
    /// More than `u16::MAX - 1` (65,534) bones were supplied.
    TooManyBones,
    /// Input arrays had mismatched lengths.
    LengthMismatch,
    /// A bone referenced an out-of-range parent index.
    ParentOutOfBounds {
        /// Child index in the original input.
        bone: usize,
        /// Invalid parent index supplied for that child.
        parent: u16,
    },
    /// A bone cycle (including self-parenting) was detected.
    CycleDetected {
        /// Input index left unreachable by the traversal or referencing itself.
        bone: usize,
    },
    /// A rest transform contained NaN/Inf or a zero-length rotation quaternion.
    InvalidRestTransform {
        /// Input index whose local transform or composed model failed validation.
        bone: usize,
    },
    /// The supplied coordinate system basis was zero, non-finite, or collinear.
    InvalidCoordSystem,
}

impl fmt::Display for SkeletonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyBones => write!(f, "skeleton exceeds maximum of 65,534 bones"),
            Self::LengthMismatch => write!(f, "skeleton input slice lengths do not match"),
            Self::ParentOutOfBounds { bone, parent } => {
                write!(f, "bone {bone} references out-of-bounds parent {parent}")
            }
            Self::CycleDetected { bone } => write!(f, "cycle detected involving bone {bone}"),
            Self::InvalidRestTransform { bone } => {
                write!(
                    f,
                    "bone {bone} has a non-finite or zero-rotation rest transform"
                )
            }
            Self::InvalidCoordSystem => {
                write!(
                    f,
                    "coordinate system up/forward axes are zero, non-finite, or collinear"
                )
            }
        }
    }
}

impl core::error::Error for SkeletonError {}

/// Mapping returned by [`SkeletonBuilder::build`] between caller indices and DFS [`BoneId`]s.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SkeletonRemap {
    /// Maps original caller bone index -> DFS [`BoneId`].
    pub old_to_new: Box<[BoneId]>,
    /// Maps DFS bone index -> original caller bone index.
    pub new_to_old: Box<[u16]>,
}

/// Immutable, shared, DFS pre-order skeleton topology.
///
/// ## Guaranteed Invariants
/// 1. `parents.len() == subtree_end.len() == rest_local.len() == rest_model.len() == default_axes.len() <= 65_534`.
/// 2. Strict DFS pre-order: for every `i`, `parents[i]` is either `BoneId::NONE` or `< i`.
/// 3. Contiguous subtrees (Nested Set): all descendants of `i` occupy `i + 1 .. subtree_end[i] as usize`.
/// 4. Every `rest_local[i]` is finite with a normalized rotation quaternion.
#[derive(Clone, Debug, PartialEq)]
#[doc(alias = "rig")]
pub struct Skeleton {
    coord: CoordSystem,
    parents: Box<[BoneId]>,
    subtree_end: Box<[u16]>,
    rest_local: Box<[Transform]>,
    rest_model: Box<[Affine3A]>,
    default_axes: Box<[Vec3]>,
}

impl Skeleton {
    /// Number of bones across all roots, also the exclusive upper bound for DFS indices.
    #[inline]
    pub fn len(&self) -> usize {
        self.parents.len()
    }

    /// Whether the skeleton contains no roots or descendants.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.parents.is_empty()
    }

    /// Orthonormalized basis selected when building the rig.
    #[inline]
    pub fn coord_system(&self) -> CoordSystem {
        self.coord
    }

    /// Parent handles in DFS order, with [`BoneId::NONE`] for each root.
    #[inline]
    pub fn parents(&self) -> &[BoneId] {
        &self.parents
    }

    /// Direct parent, or `None` for a root or out-of-range handle.
    #[inline]
    pub fn parent(&self, bone: BoneId) -> Option<BoneId> {
        let p = self.parents.get(bone.index()).copied()?;
        if p.is_none() { None } else { Some(p) }
    }

    /// Exclusive DFS end of the contiguous subtree starting at `bone.index()`.
    /// Panics if `bone` is outside this skeleton.
    #[inline]
    pub fn subtree_end(&self, bone: BoneId) -> usize {
        self.subtree_end[bone.index()] as usize
    }

    /// Returns `true` iff `bone` has no children.
    #[inline]
    pub fn is_leaf(&self, bone: BoneId) -> bool {
        self.subtree_end(bone) == bone.index() + 1
    }

    /// Returns `true` iff `candidate` is `ancestor` or a strict descendant of `ancestor`.
    #[inline]
    pub fn is_in_subtree(&self, ancestor: BoneId, candidate: BoneId) -> bool {
        let a = ancestor.index();
        let c = candidate.index();
        c >= a && c < self.subtree_end(ancestor)
    }

    /// Parent-relative rest transform. Panics for an out-of-range handle.
    #[inline]
    pub fn rest_local(&self, bone: BoneId) -> Transform {
        self.rest_local[bone.index()]
    }

    /// Rest transforms in DFS order, suitable for [`crate::Pose::reset_from_locals`].
    #[inline]
    pub fn rest_locals(&self) -> &[Transform] {
        &self.rest_local
    }

    /// Rest transform composed up to an identity character root. Panics for an invalid handle.
    #[inline]
    pub fn rest_model(&self, bone: BoneId) -> Affine3A {
        self.rest_model[bone.index()]
    }

    /// Model-space rest transforms in the same order as [`Self::rest_locals`].
    #[inline]
    pub fn rest_models(&self) -> &[Affine3A] {
        &self.rest_model
    }

    /// Unit local axis toward the first usable child. Falls back to the incoming bone direction,
    /// then the configured up vector. Panics for an invalid handle.
    #[inline]
    pub fn default_axis(&self, bone: BoneId) -> Vec3 {
        self.default_axes[bone.index()]
    }

    /// Resolves a [`BoneDirection`] into a unit local-space direction for `bone`.
    pub fn resolve_bone_direction(&self, bone: BoneId, dir: BoneDirection) -> Vec3 {
        match dir {
            BoneDirection::Axis(axis) => axis.as_vec3(),
            BoneDirection::FromParent => {
                let local = self.rest_local(bone);
                let in_bone = quat_mul_vec3(local.rotation.conjugate(), local.translation);
                vec3_normalize_or(in_bone, self.default_axis(bone))
            }
            BoneDirection::Custom(v) => vec3_normalize_or(v, self.default_axis(bone)),
        }
    }

    /// Collects the ancestor chain from `root` down to `end` (inclusive).
    /// Replaces `out` and returns `true` on success. Invalid handles or an `end` outside
    /// the subtree clear `out` and return `false`.
    pub fn collect_chain(&self, root: BoneId, end: BoneId, out: &mut Vec<BoneId>) -> bool {
        out.clear();
        if root.index() >= self.len() || end.index() >= self.len() || !self.is_in_subtree(root, end)
        {
            return false;
        }
        let mut cur = end;
        loop {
            out.push(cur);
            if cur == root {
                break;
            }
            match self.parent(cur) {
                Some(p) => cur = p,
                None => {
                    out.clear();
                    return false;
                }
            }
        }
        out.reverse();
        true
    }
}

/// Builder that accepts arbitrary bone ordering (e.g., glTF BFS or ECS trees),
/// validates acyclicity and finite transforms, and reorders into strict DFS pre-order.
#[derive(Clone, Debug)]
pub struct SkeletonBuilder {
    coord: CoordSystem,
    parents: Vec<Option<u16>>,
    rest_local: Vec<Transform>,
}

impl SkeletonBuilder {
    /// Start an empty forest. [`Self::build`] validates and orthonormalizes `coord`.
    pub fn new(coord: CoordSystem) -> Self {
        Self {
            coord,
            parents: Vec::new(),
            rest_local: Vec::new(),
        }
    }

    /// Appends a bone in caller order and returns its temporary caller index.
    pub fn add_bone(&mut self, parent: Option<u16>, rest_local: Transform) -> u16 {
        let idx = self.parents.len();
        self.parents.push(parent);
        self.rest_local.push(rest_local);
        idx as u16
    }

    /// Build a DFS pre-order [`Skeleton`] and its [`SkeletonRemap`]. Root and sibling
    /// order follow insertion order. Error indices refer to the original input.
    ///
    /// # Errors
    ///
    /// Returns [`SkeletonError`] for an invalid basis, more than 65,534 bones,
    /// out-of-range parents, cycles, degenerate rotations or non-finite transforms.
    pub fn build(self) -> Result<(Skeleton, SkeletonRemap), SkeletonError> {
        // Preserve validated axes bit for bit when rebuilding serialized rigs.
        let coord = if (vec3_length_sq(self.coord.up) - 1.).abs() <= EPS
            && (vec3_length_sq(self.coord.forward) - 1.).abs() <= EPS
            && vec3_dot(self.coord.up, self.coord.forward).abs() <= EPS
        {
            self.coord
        } else {
            CoordSystem::try_new(self.coord.up, self.coord.forward, self.coord.handedness)?
        };
        let n = self.parents.len();
        if n != self.rest_local.len() {
            return Err(SkeletonError::LengthMismatch);
        }
        if n >= u16::MAX as usize {
            return Err(SkeletonError::TooManyBones);
        }

        // Validate parent bounds and rest transforms.
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut roots: Vec<usize> = Vec::new();
        for i in 0..n {
            let t = self.rest_local[i];
            if !t.is_finite() || quat_length_sq(t.rotation) <= EPS_SQ {
                return Err(SkeletonError::InvalidRestTransform { bone: i });
            }
            match self.parents[i] {
                None => roots.push(i),
                Some(p) => {
                    if p as usize >= n {
                        return Err(SkeletonError::ParentOutOfBounds { bone: i, parent: p });
                    }
                    if p as usize == i {
                        return Err(SkeletonError::CycleDetected { bone: i });
                    }
                    children[p as usize].push(i);
                }
            }
        }

        // Iterative DFS pre-order traversal (zero recursion stack overflow risk).
        let mut old_to_new = vec![BoneId::NONE; n];
        let mut new_to_old = Vec::with_capacity(n);
        let mut dfs_parents = Vec::with_capacity(n);
        let mut subtree_end = vec![0u16; n];
        let mut rest_local = Vec::with_capacity(n);

        // Stack holds (old_idx, new_parent_id, exiting_flag)
        let mut stack: Vec<(usize, BoneId, bool)> = Vec::with_capacity(n * 2);
        for &root in roots.iter().rev() {
            stack.push((root, BoneId::NONE, false));
        }

        while let Some((old_idx, new_parent, exiting)) = stack.pop() {
            if exiting {
                let new_idx = old_to_new[old_idx].index();
                subtree_end[new_idx] = new_to_old.len() as u16;
                continue;
            }
            if old_to_new[old_idx].is_some() {
                return Err(SkeletonError::CycleDetected { bone: old_idx });
            }
            let new_id = BoneId(new_to_old.len() as u16);
            old_to_new[old_idx] = new_id;
            new_to_old.push(old_idx as u16);
            dfs_parents.push(new_parent);
            let mut rest = self.rest_local[old_idx];
            rest._pad0 = 0.0;
            rest._pad1 = 0.0;
            // Re-normalizing an already unit rotation can change its serialized bits.
            if (quat_length_sq(rest.rotation) - 1.0).abs() > EPS {
                rest.rotation = quat_normalize(rest.rotation);
            }
            rest_local.push(rest);

            stack.push((old_idx, new_parent, true));
            for &child in children[old_idx].iter().rev() {
                stack.push((child, new_id, false));
            }
        }

        // Any unvisited node belongs to a disconnected cycle.
        if new_to_old.len() != n {
            let cycle_bone = old_to_new.iter().position(|id| id.is_none()).unwrap_or(0);
            return Err(SkeletonError::CycleDetected { bone: cycle_bone });
        }

        // Compute rest_model in one linear forward pass.
        let mut rest_model = Vec::with_capacity(n);
        for i in 0..n {
            let local_m = rest_local[i].to_affine3a();
            let p = dfs_parents[i];
            let m = if p.is_none() {
                local_m
            } else {
                rest_model[p.index()] * local_m
            };
            if !m.is_finite() {
                return Err(SkeletonError::InvalidRestTransform {
                    bone: new_to_old[i] as usize,
                });
            }
            rest_model.push(m);
        }

        // Precompute default local bone axes (first non-zero child offset, else FromParent, else coord.up).
        let mut default_axes = vec![coord.up; n];
        for i in 0..n {
            let mut found = None;
            let mut c = i + 1;
            let end = subtree_end[i] as usize;
            while c < end {
                if dfs_parents[c].index() == i {
                    if let Some(dir) = vec3_normalize_checked(rest_local[c].translation) {
                        found = Some(dir);
                        break;
                    }
                    c = subtree_end[c] as usize;
                } else {
                    c += 1;
                }
            }
            default_axes[i] = match found {
                Some(dir) => dir,
                None => {
                    let from_parent = quat_mul_vec3(
                        rest_local[i].rotation.conjugate(),
                        rest_local[i].translation,
                    );
                    vec3_normalize_or(from_parent, coord.up)
                }
            };
        }

        let skeleton = Skeleton {
            coord,
            parents: dfs_parents.into_boxed_slice(),
            subtree_end: subtree_end.into_boxed_slice(),
            rest_local: rest_local.into_boxed_slice(),
            rest_model: rest_model.into_boxed_slice(),
            default_axes: default_axes.into_boxed_slice(),
        };
        let remap = SkeletonRemap {
            old_to_new: old_to_new.into_boxed_slice(),
            new_to_old: new_to_old.into_boxed_slice(),
        };
        Ok((skeleton, remap))
    }
}

/// Optional deterministic name-to-[`BoneId`] index (sorted array + binary search, zero `HashMap`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(from = "NamesDescriptor"))]
pub struct SkeletonNames {
    entries: Box<[(Box<str>, BoneId)]>,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct NamesDescriptor {
    entries: Vec<(String, BoneId)>,
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
impl From<NamesDescriptor> for SkeletonNames {
    fn from(dto: NamesDescriptor) -> Self {
        Self::from_pairs(dto.entries)
    }
}

impl SkeletonNames {
    /// Sort name bindings lexicographically, breaking ties by DFS index. Retains duplicates.
    pub fn from_pairs(mut pairs: Vec<(String, BoneId)>) -> Self {
        pairs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let entries = pairs
            .into_iter()
            .map(|(name, id)| (name.into_boxed_str(), id))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self { entries }
    }

    /// Binary search for an exact name. Returns `None` on a miss and one matching ID for duplicates.
    #[inline]
    pub fn get(&self, name: &str) -> Option<BoneId> {
        self.entries
            .binary_search_by(|(k, _)| k.as_ref().cmp(name))
            .ok()
            .map(|idx| self.entries[idx].1)
    }

    /// Number of bindings, including duplicate names.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the index contains no bindings.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Non-fatal diagnostic issues detected by [`RigValidator`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum RigValidationIssue {
    /// Bone has zero or near-zero scale component (singular affine matrix).
    NearZeroScale {
        /// Bone whose local rest scale is nearly singular.
        bone: BoneId,
    },
    /// Bone has negative scale determinant (mirrored DCC bone; supported via mirror-safe solvers).
    NegativeScale {
        /// Bone whose local rest transform reverses orientation.
        bone: BoneId,
    },
    /// Child has a zero or nearly zero rest offset from its parent.
    ZeroRestLength {
        /// Child with a negligible local offset.
        bone: BoneId,
        /// Parent sharing the child's approximate rest origin.
        parent: BoneId,
    },
}

/// Inspects a built [`Skeleton`] for common DCC export pathologies.
#[derive(Copy, Clone, Debug, Default)]
pub struct RigValidator;

impl RigValidator {
    /// Scan rest locals in DFS order. A bone can report both a scale issue and a length issue.
    pub fn validate(skeleton: &Skeleton) -> Vec<RigValidationIssue> {
        let mut issues = Vec::new();
        for i in 0..skeleton.len() {
            let id = BoneId(i as u16);
            let t = skeleton.rest_local(id);
            if t.scale.x.abs() <= EPS || t.scale.y.abs() <= EPS || t.scale.z.abs() <= EPS {
                issues.push(RigValidationIssue::NearZeroScale { bone: id });
            } else if t.scale.x * t.scale.y * t.scale.z < 0.0 {
                issues.push(RigValidationIssue::NegativeScale { bone: id });
            }
            if let Some(p) = skeleton.parent(id) {
                if vec3_length_sq(t.translation) <= EPS_SQ {
                    issues.push(RigValidationIssue::ZeroRestLength {
                        bone: id,
                        parent: p,
                    });
                }
            }
        }
        issues
    }
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
mod serde_impl {
    use super::*;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    /// Validated DTO ensuring deserialized [`Skeleton`] values always preserve DFS invariants.
    #[derive(Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct SkeletonDescriptor {
        coord: CoordSystem,
        parents: Vec<Option<u16>>,
        rest_local: Vec<Transform>,
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
    impl Serialize for Skeleton {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let parents = self
                .parents
                .iter()
                .map(|p| if p.is_none() { None } else { Some(p.0) })
                .collect();
            let dto = SkeletonDescriptor {
                coord: self.coord,
                parents,
                rest_local: self.rest_local.to_vec(),
            };
            dto.serialize(serializer)
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
    impl<'de> Deserialize<'de> for Skeleton {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            let dto = SkeletonDescriptor::deserialize(deserializer)?;
            if dto.parents.len() != dto.rest_local.len() {
                return Err(serde::de::Error::custom(SkeletonError::LengthMismatch));
            }
            let mut builder = SkeletonBuilder::new(dto.coord);
            for (p, t) in dto.parents.into_iter().zip(dto.rest_local) {
                builder.add_bone(p, t);
            }
            let (skeleton, remap) = builder.build().map_err(serde::de::Error::custom)?;
            // Snapshot handles already refer to these indices. Never silently renumber them.
            if remap
                .old_to_new
                .iter()
                .enumerate()
                .any(|(i, id)| i != id.index())
            {
                return Err(serde::de::Error::custom(
                    "skeleton parents must be in DFS order",
                ));
            }
            Ok(skeleton)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_collinear_axes_are_rejected() {
        let up = Vec3::new(1.0, 2.0, 3.0);
        assert_eq!(
            CoordSystem::try_new(up, 10.0 * up, Handedness::RightHanded),
            Err(SkeletonError::InvalidCoordSystem)
        );
        let frame =
            CoordSystem::try_new(up, 10.0 * up + Vec3::Z * 0.001, Handedness::RightHanded).unwrap();
        assert!(vec3_dot(frame.up, frame.forward).abs() <= EPS);
    }

    #[test]
    fn rejects_overflow_in_composed_rest_transform() {
        let mut b = SkeletonBuilder::new(CoordSystem::default());
        b.add_bone(None, Transform::from_scale(Vec3::splat(1e30)));
        b.add_bone(Some(0), Transform::from_translation(Vec3::X * 1e10));
        assert_eq!(
            b.build(),
            Err(SkeletonError::InvalidRestTransform { bone: 1 })
        );
    }

    #[test]
    fn rebuilding_rest_locals_preserves_normalized_rotation_bits() {
        let mut b = SkeletonBuilder::new(CoordSystem::default());
        b.add_bone(
            None,
            Transform::from_rotation(glam::Quat::from_xyzw(1.0, 2.0, 3.0, 4.0)),
        );
        let first = b.build().unwrap().0;
        let mut b = SkeletonBuilder::new(first.coord_system());
        b.add_bone(None, first.rest_local(BoneId(0)));
        let second = b.build().unwrap().0;
        let bits = |s: &Skeleton| {
            s.rest_local(BoneId(0))
                .rotation
                .to_array()
                .map(f32::to_bits)
        };
        assert_eq!(bits(&first), bits(&second));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn descriptors_reject_unknown_fields_and_rebuild_name_order() {
        use alloc::string::ToString;
        use serde::Deserialize;
        use serde::de::value::{Error, MapDeserializer};
        let map = || MapDeserializer::<_, Error>::new([("extra", 0u64)].into_iter());
        assert!(
            Skeleton::deserialize(map())
                .unwrap_err()
                .to_string()
                .contains("extra")
        );
        assert!(
            SkeletonNames::deserialize(map())
                .unwrap_err()
                .to_string()
                .contains("extra")
        );
        let names = SkeletonNames::from(NamesDescriptor {
            entries: vec![("z".into(), BoneId(0)), ("a".into(), BoneId(1))],
        });
        assert_eq!(names.get("a"), Some(BoneId(1)));
        assert_eq!(names.get("z"), Some(BoneId(0)));
    }

    #[test]
    fn coord_system_presets_match_all_engine_conventions() {
        assert!((CoordSystem::RH_Y_UP.right() - Vec3::X).length() < 1e-6);
        assert!((CoordSystem::RH_Y_UP_POS_Z.right() - Vec3::NEG_X).length() < 1e-6);
        assert!((CoordSystem::LH_Y_UP.right() - Vec3::X).length() < 1e-6);
        assert!((CoordSystem::LH_Z_UP.right() - Vec3::Y).length() < 1e-6);
        assert_eq!(
            CoordSystem::try_new(Vec3::Y, Vec3::Y * 2.0, Handedness::RightHanded),
            Err(SkeletonError::InvalidCoordSystem)
        );
    }

    #[test]
    fn builder_reorders_bfs_and_rejects_cycles() {
        // BFS input: 0=root, 1=left_hip, 2=right_hip, 3=left_knee, 4=right_knee
        let mut b = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
        let root = b.add_bone(None, Transform::IDENTITY);
        let l_hip = b.add_bone(
            Some(root),
            Transform::from_translation(Vec3::new(-0.1, 0.0, 0.0)),
        );
        let r_hip = b.add_bone(
            Some(root),
            Transform::from_translation(Vec3::new(0.1, 0.0, 0.0)),
        );
        let l_knee = b.add_bone(
            Some(l_hip),
            Transform::from_translation(Vec3::new(0.0, -0.4, 0.0)),
        );
        let r_knee = b.add_bone(
            Some(r_hip),
            Transform::from_translation(Vec3::new(0.0, -0.4, 0.0)),
        );
        let (skel, remap) = b.build().expect("valid skeleton");

        let lh = remap.old_to_new[l_hip as usize];
        let lk = remap.old_to_new[l_knee as usize];
        let rh = remap.old_to_new[r_hip as usize];
        let rk = remap.old_to_new[r_knee as usize];

        assert!(skel.is_in_subtree(lh, lk));
        assert!(!skel.is_in_subtree(lh, rh));
        assert!(skel.is_in_subtree(rh, rk));
        assert_eq!(skel.subtree_end(lh), lh.index() + 2);
        assert_eq!(skel.subtree_end(rh), rh.index() + 2);

        // Cycle check
        let mut cyc = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
        cyc.add_bone(Some(1), Transform::IDENTITY);
        cyc.add_bone(Some(0), Transform::IDENTITY);
        assert!(matches!(
            cyc.build(),
            Err(SkeletonError::CycleDetected { .. })
        ));
    }
}
