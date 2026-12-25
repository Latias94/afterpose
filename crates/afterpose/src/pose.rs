//! Edit parent-relative transforms and refresh forward kinematics (FK) on demand.
//!
//! A local write marks that bone for writeback and invalidates its entire model subtree.
//! [`Pose::model_lazy`] updates the path through dirty ancestors and leaves writeback
//! flags intact. Use [`Pose::refresh_all`] for a full pass or [`Pose::write_skin_matrices`]
//! to refresh and export in one call.
//!
//! ```
//! use afterpose::{BoneId, Pose, SkeletonBuilder, Transform};
//! use glam::{Affine3A, Vec3};
//!
//! let mut builder = SkeletonBuilder::new(Default::default());
//! let root = builder.add_bone(None, Transform::IDENTITY);
//! builder.add_bone(Some(root), Transform::from_translation(Vec3::Y));
//! let (rig, _) = builder.build()?;
//! let mut pose = Pose::from_rest(&rig);
//! pose.set_root(Affine3A::from_translation(Vec3::Z));
//! pose.set_local_translation(&rig, BoneId(0), Vec3::X);
//! assert!(pose.model_if_synced(BoneId(1)).is_none());
//! let tip = pose.model_lazy(&rig, BoneId(1));
//! assert_eq!(Vec3::from(tip.translation), Vec3::ONE);
//! assert!(pose.dirty_locals_iter().eq([BoneId(0)]));
//! # Ok::<(), afterpose::SkeletonError>(())
//! ```

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use glam::{Affine3A, Mat4, Quat, Vec3, Vec3A};

use crate::math::{EPS_SQ, quat_length_sq, quat_normalize, quat_slerp, vec3_lerp};
use crate::skeleton::{BoneId, Skeleton};

/// Local-space TRS transform with deterministic 48-byte, 16-byte-aligned layout across
/// both SIMD and `scalar-math` builds. The `bytemuck` feature enables `Pod` and `Zeroable`.
/// An all-zero byte pattern has a zero quaternion. Use [`Self::IDENTITY`] for a neutral pose.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
#[repr(C, align(16))]
pub struct Transform {
    /// Displacement from the parent origin in parent axes, typically in meters.
    pub translation: Vec3,
    /// Explicit fourth translation lane. Constructors write zero.
    pub _pad0: f32,
    /// Unit quaternion mapping local directions into the parent frame.
    pub rotation: Quat,
    /// Dimensionless factors along the local axes, applied before rotation.
    pub scale: Vec3,
    /// Explicit fourth scale lane. Constructors write zero.
    pub _pad1: f32,
}

// Compile-time layout invariants guaranteeing 0 implicit padding on SIMD & scalar-math.
const _: () = {
    assert!(core::mem::size_of::<Transform>() == 48);
    assert!(core::mem::align_of::<Transform>() == 16);
    assert!(core::mem::offset_of!(Transform, translation) == 0);
    assert!(core::mem::offset_of!(Transform, _pad0) == 12);
    assert!(core::mem::offset_of!(Transform, rotation) == 16);
    assert!(core::mem::offset_of!(Transform, scale) == 32);
    assert!(core::mem::offset_of!(Transform, _pad1) == 44);
};

impl Transform {
    /// No displacement or rotation and unit scale on all axes.
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        _pad0: 0.0,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        _pad1: 0.0,
    };

    /// Pack local components with zero padding. The caller supplies finite values and a unit
    /// rotation.
    #[inline]
    pub const fn new(translation: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self {
            translation,
            _pad0: 0.0,
            rotation,
            scale,
            _pad1: 0.0,
        }
    }

    /// Pure displacement in the parent frame with identity rotation and unit scale.
    #[inline]
    pub const fn from_translation(translation: Vec3) -> Self {
        Self::new(translation, Quat::IDENTITY, Vec3::ONE)
    }

    /// Pure rotation from a unit quaternion, with zero translation and unit scale.
    #[inline]
    pub const fn from_rotation(rotation: Quat) -> Self {
        Self::new(Vec3::ZERO, rotation, Vec3::ONE)
    }

    /// Axis-aligned local scale with no translation or rotation.
    #[inline]
    pub const fn from_scale(scale: Vec3) -> Self {
        Self::new(Vec3::ZERO, Quat::IDENTITY, scale)
    }

    /// Check all TRS components for NaN and infinity. Ignores padding and quaternion length.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.translation.is_finite() && self.rotation.is_finite() && self.scale.is_finite()
    }

    /// Normalize the rotation and zero the padding lanes. Returns `None` for non-finite
    /// TRS components or a rotation with squared norm at most [`crate::math::EPS_SQ`].
    #[inline]
    pub fn validate_finite_unit(self) -> Option<Self> {
        if !self.is_finite() || quat_length_sq(self.rotation) <= EPS_SQ {
            return None;
        }
        Some(Self::new(
            self.translation,
            quat_normalize(self.rotation),
            self.scale,
        ))
    }

    /// Map local points to the parent frame by scaling, rotating and translating in that order.
    /// Requires a unit rotation.
    #[inline]
    pub fn to_affine3a(self) -> Affine3A {
        Affine3A::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }

    /// Blend translation and scale linearly and rotation along the shortest arc.
    /// Supply finite `t` in `[0, 1]`. Only rotation clamps the factor to this interval.
    #[inline]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        Self::new(
            vec3_lerp(self.translation, other.translation, t),
            quat_slerp(self.rotation, other.rotation, t),
            vec3_lerp(self.scale, other.scale, t),
        )
    }
}

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Optional analytic joint velocity (parent-frame linear velocity + spatial angular velocity).
///
/// Supply analytic rates to [`crate::inertialize::InertializerState`] when the sampled
/// motion changes too quickly for finite differences, especially across large turns.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct JointVelocity {
    /// Linear velocity of local translation (units/s).
    pub linear: Vec3,
    /// Spatial (parent-frame) angular velocity `omega` in rad/s (`q_dot = 0.5 * (0, omega) * q`).
    pub angular: Vec3,
}

/// Errors returned by checked [`Pose`] operations.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum PoseError {
    /// Slice length did not match the required bone or palette count.
    BoneCountMismatch {
        /// Required number of entries.
        expected: usize,
        /// Length of the incompatible input or output.
        actual: usize,
    },
    /// A skinning palette references a bone outside the pose.
    InvalidBone {
        /// Rejected palette entry.
        bone: BoneId,
        /// Number of bones in the pose.
        len: usize,
    },
    /// Bone handle was out of range for this pose.
    BoneOutOfBounds {
        /// Rejected DFS handle.
        bone: BoneId,
        /// Exclusive upper bound for valid indices.
        len: usize,
    },
}

impl fmt::Display for PoseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BoneCountMismatch { expected, actual } => {
                write!(f, "bone count mismatch: expected {expected}, got {actual}")
            }
            Self::InvalidBone { bone, len } => {
                write!(
                    f,
                    "invalid palette bone {bone:?} for a pose with {len} bones"
                )
            }
            Self::BoneOutOfBounds { bone, len } => {
                write!(f, "bone {:?} out of bounds for pose of len {len}", bone)
            }
        }
    }
}

impl core::error::Error for PoseError {}

/// Single-frame transient skeletal pose buffer (Local TRS + Model [`Affine3A`] + dual dirty bitmaps).
///
/// Use the same [`Skeleton`] and its DFS indices throughout the lifetime of a pose.
/// Direct indexed reads and writes can panic for an invalid [`BoneId`], including
/// [`BoneId::NONE`]. Indexed setters, [`Pose::finalize_rotations`] and FK refreshes
/// require matching bone counts and panic before mutation on a mismatch.
///
/// ## Dirty flags
/// - A bone's `dirty_model_bits` entry is cleared **only** after its parent is clean and its own
///   `model[i]` has been recomputed.
/// - [`Pose::refresh_subtree`] and [`Pose::refresh_range`] first refresh any dirty ancestors above
///   `root`/`from` so a partial refresh can never bake stale ancestor transforms into a clean flag.
/// - `dirty_local_bits` records every bone modified after [`Pose::reset_from_locals`], enabling
///   minimal ECS scatter writebacks.
#[derive(Debug)]
#[doc(alias = "forward-kinematics")]
pub struct Pose {
    root: Affine3A,
    local: Box<[Transform]>,
    model: Box<[Affine3A]>,
    dirty_model_bits: Box<[u64]>,
    dirty_local_bits: Box<[u64]>,
    dirty_model_count: usize,
    /// Reusable scratch for upward ancestor walks during lazy/partial refresh (sized to `len`, 0 hot allocs).
    ancestor_scratch: Vec<u16>,
}

impl Clone for Pose {
    /// Capacity-preserving clone so cloned poses never reallocate `ancestor_scratch` on deep chains.
    fn clone(&self) -> Self {
        let mut ancestor_scratch =
            Vec::with_capacity(self.ancestor_scratch.capacity().max(self.local.len()));
        ancestor_scratch.extend_from_slice(&self.ancestor_scratch);
        Self {
            root: self.root,
            local: self.local.clone(),
            model: self.model.clone(),
            dirty_model_bits: self.dirty_model_bits.clone(),
            dirty_local_bits: self.dirty_local_bits.clone(),
            dirty_model_count: self.dirty_model_count,
            ancestor_scratch,
        }
    }

    fn clone_from(&mut self, source: &Self) {
        if self.len() == source.len() {
            self.copy_from(source);
        } else {
            *self = source.clone();
        }
    }
}

impl Pose {
    /// Restore the root, locals, FK cache and dirty flags without allocating.
    ///
    /// # Panics
    ///
    /// Panics before copying if the bone counts differ.
    pub fn copy_from(&mut self, snapshot: &Self) {
        assert_eq!(self.len(), snapshot.len());
        self.root = snapshot.root;
        self.local.copy_from_slice(&snapshot.local);
        self.model.copy_from_slice(&snapshot.model);
        self.dirty_model_bits
            .copy_from_slice(&snapshot.dirty_model_bits);
        self.dirty_local_bits
            .copy_from_slice(&snapshot.dirty_local_bits);
        self.dirty_model_count = snapshot.dirty_model_count;
        self.ancestor_scratch.clear();
    }

    /// Allocates a pose initialized to the skeleton's rest pose with synchronized model transforms.
    pub fn from_rest(skeleton: &Skeleton) -> Self {
        let n = skeleton.len();
        let words = n.div_ceil(64);
        Self {
            root: Affine3A::IDENTITY,
            local: skeleton.rest_locals().to_vec().into_boxed_slice(),
            model: skeleton.rest_models().to_vec().into_boxed_slice(),
            dirty_model_bits: vec![0u64; words].into_boxed_slice(),
            dirty_local_bits: vec![0u64; words].into_boxed_slice(),
            dirty_model_count: 0,
            ancestor_scratch: Vec::with_capacity(n),
        }
    }

    /// Number of local transforms and corresponding model cache entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.local.len()
    }

    /// Whether the pose has no bone transforms.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.local.is_empty()
    }

    /// Transform applied above every skeleton root. Use a character-to-world transform here for
    /// world-space IK and probes.
    #[inline]
    pub fn root(&self) -> Affine3A {
        self.root
    }

    /// Updates the character root transform and marks all model transforms dirty.
    #[inline]
    pub fn set_root(&mut self, root: Affine3A) {
        self.root = root;
        self.mark_all_model_dirty();
    }

    /// Add a world displacement to the root, preserving locals and writeback flags.
    /// Invalidates every model so FK evaluates from the rebased root with the same
    /// rounding regardless of which bones were cached. Zero or non-finite displacements
    /// and sums that would make the root translation non-finite leave the pose unchanged.
    pub fn shift_origin(&mut self, delta: Vec3) {
        if !delta.is_finite() || delta == Vec3::ZERO {
            return;
        }
        let translation = self.root.translation + Vec3A::from(delta);
        if translation.is_finite() {
            self.root.translation = translation;
            self.mark_all_model_dirty();
        }
    }

    /// Gather one local per DFS handle directly from the host, clearing writeback flags
    /// and invalidating FK. Supply finite transforms with unit rotations.
    /// If the callback panics, all locals and models remain marked dirty.
    pub fn reset_from_fn(&mut self, root: Affine3A, mut f: impl FnMut(BoneId) -> Transform) {
        self.root = root;
        self.mark_all_model_dirty();
        self.mark_all_local_dirty();
        for (i, local) in self.local.iter_mut().enumerate() {
            *local = f(BoneId(i as u16));
        }
        self.dirty_local_bits.fill(0);
    }

    /// Gather entry point: copies freshly sampled animation locals, resets `dirty_local_bits`,
    /// and marks all model transforms dirty until the next FK pass. Supply finite local
    /// transforms with unit rotations in DFS order. A length mismatch returns
    /// [`PoseError::BoneCountMismatch`] without changing the pose.
    pub fn reset_from_locals(
        &mut self,
        root: Affine3A,
        locals: &[Transform],
    ) -> Result<(), PoseError> {
        if locals.len() != self.local.len() {
            return Err(PoseError::BoneCountMismatch {
                expected: self.local.len(),
                actual: locals.len(),
            });
        }
        self.root = root;
        self.local.copy_from_slice(locals);
        for w in &mut self.dirty_local_bits {
            *w = 0;
        }
        self.mark_all_model_dirty();
        Ok(())
    }

    /// Resets the pose back to the skeleton's rest pose under `root`.
    pub fn reset_to_rest(&mut self, skeleton: &Skeleton, root: Affine3A) -> Result<(), PoseError> {
        self.reset_from_locals(root, skeleton.rest_locals())
    }

    /// Parent-relative transform, independent of the FK cache. Panics on an invalid index.
    #[inline]
    pub fn local(&self, bone: BoneId) -> Transform {
        self.local[bone.index()]
    }

    /// Current local transforms in skeleton DFS order, including edits awaiting writeback.
    #[inline]
    pub fn locals(&self) -> &[Transform] {
        &self.local
    }

    /// Mutates all local transforms via closure `f` (e.g., Stage 1 Inertialization),
    /// atomically marking both `dirty_local_bits` and `dirty_model_bits` across the whole pose.
    pub fn mutate_locals_all(&mut self, f: impl FnOnce(&mut [Transform])) {
        self.mark_all_local_dirty();
        self.mark_all_model_dirty();
        f(&mut self.local);
    }

    /// Writes a bone's local transform and marks its entire DFS subtree dirty in O(subtree / 64).
    #[inline]
    pub fn set_local(&mut self, skeleton: &Skeleton, bone: BoneId, transform: Transform) {
        assert_eq!(self.len(), skeleton.len());
        assert!(bone.index() < self.len());
        self.mark_subtree_model_dirty(skeleton, bone);
        self.set_local_in_dirty_subtree(bone, transform);
    }

    /// Requires the entire subtree to have been invalidated by an earlier edit.
    #[inline]
    pub(crate) fn set_local_in_dirty_subtree(&mut self, bone: BoneId, transform: Transform) {
        debug_assert!(self.is_model_dirty(bone));
        self.local[bone.index()] = transform;
        self.set_local_dirty_bit(bone.index());
    }

    /// Writes only a bone's local rotation (normalized by caller or [`Pose::finalize_rotations`]).
    #[inline]
    pub fn set_local_rotation(&mut self, skeleton: &Skeleton, bone: BoneId, rotation: Quat) {
        assert_eq!(self.len(), skeleton.len());
        assert!(bone.index() < self.len());
        self.local[bone.index()].rotation = rotation;
        self.set_local_dirty_bit(bone.index());
        self.mark_subtree_model_dirty(skeleton, bone);
    }

    /// Batch-writes local rotations along a chain rooted at `chain_root` in `O(chain.len() + subtree / 64)`
    /// by marking the root subtree once. Each off-chain bone outside this subtree
    /// additionally marks its own subtree. Only paired entries are considered, and
    /// out-of-range entries in `bones` are skipped.
    ///
    /// # Panics
    ///
    /// Panics on a skeleton length mismatch or an invalid `chain_root` for a nonempty batch.
    #[inline]
    pub fn set_chain_rotations_batch(
        &mut self,
        skeleton: &Skeleton,
        chain_root: BoneId,
        bones: &[BoneId],
        rotations: &[Quat],
    ) {
        assert_eq!(self.len(), skeleton.len());
        let count = bones.len().min(rotations.len());
        if count == 0 {
            return;
        }
        self.mark_subtree_model_dirty(skeleton, chain_root);
        for i in 0..count {
            let idx = bones[i].index();
            if idx < self.local.len() {
                self.local[idx].rotation = rotations[i];
                self.set_local_dirty_bit(idx);
                if !skeleton.is_in_subtree(chain_root, bones[i]) {
                    self.mark_subtree_model_dirty(skeleton, bones[i]);
                }
            }
        }
    }

    /// Writes only a bone's local translation.
    #[inline]
    pub fn set_local_translation(&mut self, skeleton: &Skeleton, bone: BoneId, translation: Vec3) {
        assert_eq!(self.len(), skeleton.len());
        assert!(bone.index() < self.len());
        self.local[bone.index()].translation = translation;
        self.set_local_dirty_bit(bone.index());
        self.mark_subtree_model_dirty(skeleton, bone);
    }

    /// Directly writes both local and already-known model transform for `bone` (e.g., inline
    /// SpringBone chain update), marking proper descendants dirty while keeping `bone` clean.
    ///
    /// Precondition: `bone`'s parent (if any) must already be clean.
    #[inline]
    pub fn set_local_and_model_inline(
        &mut self,
        skeleton: &Skeleton,
        bone: BoneId,
        local: Transform,
        model: Affine3A,
    ) {
        assert_eq!(self.len(), skeleton.len());
        assert!(bone.index() < self.len());
        let idx = bone.index();
        self.local[idx] = local;
        self.model[idx] = model;
        self.set_local_dirty_bit(idx);
        self.clear_model_dirty_bit(idx);
        let end = skeleton.subtree_end(bone);
        if idx + 1 < end {
            self.mark_range_model_dirty(idx + 1, end);
        }
    }

    /// Whether the cached model needs forward kinematics before use. Requires a valid bone.
    #[inline]
    pub fn is_model_dirty(&self, bone: BoneId) -> bool {
        let idx = bone.index();
        (self.dirty_model_bits[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Whether the local transform was marked for writeback since gather. Requires a valid bone.
    #[inline]
    pub fn is_local_dirty(&self, bone: BoneId) -> bool {
        let idx = bone.index();
        (self.dirty_local_bits[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Whether any local transform needs writeback since the last gather.
    pub fn has_dirty_locals(&self) -> bool {
        self.dirty_local_bits.iter().any(|&w| w != 0)
    }

    /// Iterates over every bone whose local transform was modified since gather.
    pub fn dirty_locals_iter(&self) -> impl Iterator<Item = BoneId> + '_ {
        let len = self.local.len();
        self.dirty_local_bits
            .iter()
            .enumerate()
            .flat_map(move |(word_idx, &word)| {
                let base = word_idx * 64;
                DirtyBitIter {
                    bits: word,
                    base,
                    len,
                }
            })
    }

    /// Reads an already-synchronized model transform, returning `None` if `bone` is still dirty.
    #[inline]
    pub fn model_if_synced(&self, bone: BoneId) -> Option<Affine3A> {
        if self.is_model_dirty(bone) {
            None
        } else {
            Some(self.model[bone.index()])
        }
    }

    /// Resolve `bone` and its dirty ancestors, including the character root transform.
    /// Panics on an invalid index or if the skeleton and pose lengths differ.
    pub fn model_lazy(&mut self, skeleton: &Skeleton, bone: BoneId) -> Affine3A {
        assert_eq!(skeleton.len(), self.len());
        if !self.is_model_dirty(bone) {
            return self.model[bone.index()];
        }
        self.refresh_ancestors_inclusive(skeleton, bone);
        self.model[bone.index()]
    }

    /// Borrow the full model cache in DFS order if synchronized. This check takes O(1) time.
    pub fn models_if_synced(&self) -> Option<&[Affine3A]> {
        if self.dirty_model_count != 0 {
            None
        } else {
            Some(&self.model)
        }
    }

    /// Refresh FK and borrow the models in DFS order. Panics if bone counts differ.
    pub fn refresh_all_and_models(&mut self, skeleton: &Skeleton) -> &[Affine3A] {
        self.refresh_all(skeleton);
        &self.model
    }

    /// Refresh every dirty bone in a single parent-first pass. Panics if the bone
    /// counts differ.
    pub fn refresh_all(&mut self, skeleton: &Skeleton) {
        assert_eq!(skeleton.len(), self.len());
        if self.dirty_model_count == 0 {
            return;
        }
        let n = self.len();
        let parents = skeleton.parents();
        for i in 0..n {
            if self.is_model_dirty_idx(i) {
                let local_m = self.local[i].to_affine3a();
                let p = parents[i];
                self.model[i] = if p.is_none() {
                    self.root * local_m
                } else {
                    self.model[p.index()] * local_m
                };
                self.clear_model_dirty_bit(i);
            }
        }
        debug_assert_eq!(self.dirty_model_count, 0);
    }

    /// Refreshes `root` and all its DFS descendants `[root, subtree_end(root))`.
    /// First refresh dirty ancestors. An out-of-range `root` is ignored.
    /// Panics if the skeleton and pose lengths differ.
    pub fn refresh_subtree(&mut self, skeleton: &Skeleton, root: BoneId) {
        assert_eq!(skeleton.len(), self.len());
        if self.dirty_model_count == 0 || root.index() >= self.local.len() {
            return;
        }
        let end = skeleton.subtree_end(root).min(self.local.len());
        self.refresh_range_exclusive(skeleton, root.index(), end);
    }

    /// Refreshes dirty bones within `[from, min(to_inclusive + 1, subtree_end(from)))`.
    /// Leaves bones outside this range (such as trailing accessories) dirty so later consumers
    /// or [`Pose::write_skin_matrices`] will flush them accurately. Reversed ranges
    /// and invalid starts do nothing. A skeleton length mismatch panics.
    pub fn refresh_range(&mut self, skeleton: &Skeleton, from: BoneId, to_inclusive: BoneId) {
        assert_eq!(skeleton.len(), self.len());
        if self.dirty_model_count == 0 || from.index() >= self.local.len() {
            return;
        }
        let start = from.index();
        let end = (to_inclusive.index() + 1)
            .min(skeleton.subtree_end(from))
            .min(self.local.len());
        if start < end {
            self.refresh_range_exclusive(skeleton, start, end);
        }
    }

    /// Normalizes every dirty local rotation quaternion (defends downstream engines such as
    /// Bevy `Dir3` / Avian from drifted non-unit quaternions) and marks affected subtrees dirty.
    pub fn finalize_rotations(&mut self, skeleton: &Skeleton) {
        assert_eq!(self.len(), skeleton.len());
        for i in 0..self.len() {
            if self.is_local_dirty_idx(i) {
                let norm = quat_normalize(self.local[i].rotation);
                if norm != self.local[i].rotation {
                    self.local[i].rotation = norm;
                    self.mark_subtree_model_dirty(skeleton, BoneId(i as u16));
                }
            }
        }
    }

    /// Ensures all model matrices are up to date, then writes GPU skinning matrices
    /// `out[i] = Mat4::from(model[i] * inv_bind[i])` in DFS order. Returns
    /// [`PoseError::BoneCountMismatch`] before writing if the skeleton, inverse binds
    /// or output do not have exactly one entry per pose bone.
    pub fn write_skin_matrices(
        &mut self,
        skeleton: &Skeleton,
        inv_bind: &[Affine3A],
        out: &mut [Mat4],
    ) -> Result<(), PoseError> {
        let n = self.local.len();
        if skeleton.len() != n {
            return Err(PoseError::BoneCountMismatch {
                expected: n,
                actual: skeleton.len(),
            });
        }
        if inv_bind.len() != n {
            return Err(PoseError::BoneCountMismatch {
                expected: n,
                actual: inv_bind.len(),
            });
        }
        if out.len() != n {
            return Err(PoseError::BoneCountMismatch {
                expected: n,
                actual: out.len(),
            });
        }
        self.refresh_all(skeleton);
        for i in 0..n {
            out[i] = Mat4::from(self.model[i] * inv_bind[i]);
        }
        Ok(())
    }

    /// Write [`Self::write_skin_affines_mapped`] results as 4×4 matrices.
    /// Validation errors leave `out` unchanged.
    pub fn write_skin_matrices_mapped(
        &mut self,
        skeleton: &Skeleton,
        space_from_world: Affine3A,
        palette_bones: &[BoneId],
        inv_bind: &[Affine3A],
        out: &mut [Mat4],
    ) -> Result<(), PoseError> {
        self.write_mapped(skeleton, space_from_world, palette_bones, inv_bind, out)
    }

    /// Write `space_from_world * model[bone] * inv_bind[slot]` in palette order.
    /// Subsets and repeated bones are allowed. Both slices must match the palette
    /// length. Invalid lengths or bone handles leave `out` and the FK cache unchanged.
    pub fn write_skin_affines_mapped(
        &mut self,
        skeleton: &Skeleton,
        space_from_world: Affine3A,
        palette_bones: &[BoneId],
        inv_bind: &[Affine3A],
        out: &mut [Affine3A],
    ) -> Result<(), PoseError> {
        self.write_mapped(skeleton, space_from_world, palette_bones, inv_bind, out)
    }

    fn write_mapped<T: From<Affine3A>>(
        &mut self,
        skeleton: &Skeleton,
        space_from_world: Affine3A,
        palette_bones: &[BoneId],
        inv_bind: &[Affine3A],
        out: &mut [T],
    ) -> Result<(), PoseError> {
        let slots = palette_bones.len();
        for (expected, actual) in [
            (self.len(), skeleton.len()),
            (slots, inv_bind.len()),
            (slots, out.len()),
        ] {
            if actual != expected {
                return Err(PoseError::BoneCountMismatch { expected, actual });
            }
        }
        for &bone in palette_bones {
            if bone.index() >= self.len() {
                return Err(PoseError::InvalidBone {
                    bone,
                    len: self.len(),
                });
            }
        }
        let dense = slots.saturating_mul(2) >= self.len();
        if dense {
            self.refresh_all(skeleton);
        }
        for ((&bone, &bind), slot) in palette_bones.iter().zip(inv_bind).zip(out) {
            let model = if dense {
                self.model[bone.index()]
            } else {
                self.model_lazy(skeleton, bone)
            };
            *slot = T::from(space_from_world * model * bind);
        }
        Ok(())
    }

    fn refresh_range_exclusive(&mut self, skeleton: &Skeleton, start: usize, end: usize) {
        let parents = skeleton.parents();
        if let Some(p) = skeleton.parent(BoneId(start as u16)) {
            if self.is_model_dirty(p) {
                self.refresh_ancestors_inclusive(skeleton, p);
            }
        }
        for i in start..end {
            if self.is_model_dirty_idx(i) {
                let p = parents[i];
                // For any bone inside start..end, its parent is either < start (already clean)
                // or in start..i (just cleaned above) because of DFS pre-order.
                let local_m = self.local[i].to_affine3a();
                self.model[i] = if p.is_none() {
                    self.root * local_m
                } else {
                    self.model[p.index()] * local_m
                };
                self.clear_model_dirty_bit(i);
            }
        }
    }

    fn refresh_ancestors_inclusive(&mut self, skeleton: &Skeleton, bone: BoneId) {
        self.ancestor_scratch.clear();
        let parents = skeleton.parents();
        let mut cur = bone;
        while cur.is_some() && self.is_model_dirty(cur) {
            self.ancestor_scratch.push(cur.0);
            cur = parents[cur.index()];
        }
        while let Some(idx_u16) = self.ancestor_scratch.pop() {
            let i = idx_u16 as usize;
            let p = parents[i];
            let local_m = self.local[i].to_affine3a();
            self.model[i] = if p.is_none() {
                self.root * local_m
            } else {
                self.model[p.index()] * local_m
            };
            self.clear_model_dirty_bit(i);
        }
    }

    #[inline]
    fn is_model_dirty_idx(&self, idx: usize) -> bool {
        (self.dirty_model_bits[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    fn is_local_dirty_idx(&self, idx: usize) -> bool {
        (self.dirty_local_bits[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    fn set_local_dirty_bit(&mut self, idx: usize) {
        self.dirty_local_bits[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    fn clear_model_dirty_bit(&mut self, idx: usize) {
        let word = &mut self.dirty_model_bits[idx >> 6];
        let mask = 1u64 << (idx & 63);
        self.dirty_model_count -= usize::from(*word & mask != 0);
        *word &= !mask;
    }

    fn mark_all_model_dirty(&mut self) {
        let n = self.local.len();
        set_bit_range(&mut self.dirty_model_bits, 0, n);
        self.dirty_model_count = n;
    }

    fn mark_all_local_dirty(&mut self) {
        let n = self.local.len();
        set_bit_range(&mut self.dirty_local_bits, 0, n);
    }

    #[inline]
    fn mark_subtree_model_dirty(&mut self, skeleton: &Skeleton, root: BoneId) {
        let start = root.index();
        let end = skeleton.subtree_end(root).min(self.local.len());
        self.mark_range_model_dirty(start, end);
    }

    #[inline]
    fn mark_range_model_dirty(&mut self, start: usize, end: usize) {
        self.dirty_model_count += set_bit_range(&mut self.dirty_model_bits, start, end);
    }
}

#[inline]
fn set_bit_range(words: &mut [u64], start: usize, end: usize) -> usize {
    // Count only transitions, including when edited subtrees overlap.
    fn mark(word: &mut u64, mask: u64) -> usize {
        let added = (mask & !*word).count_ones();
        *word |= mask;
        added as usize
    }
    if start >= end {
        return 0;
    }
    let first_word = start >> 6;
    let last_word = (end - 1) >> 6;
    let first_mask = u64::MAX << (start & 63);
    let last_shift = (64 - (end & 63)) & 63;
    let last_mask = u64::MAX >> last_shift;
    if first_word == last_word {
        mark(&mut words[first_word], first_mask & last_mask)
    } else {
        let mut added = mark(&mut words[first_word], first_mask);
        for w in &mut words[(first_word + 1)..last_word] {
            added += mark(w, u64::MAX);
        }
        added + mark(&mut words[last_word], last_mask)
    }
}

struct DirtyBitIter {
    bits: u64,
    base: usize,
    len: usize,
}

impl Iterator for DirtyBitIter {
    type Item = BoneId;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.bits == 0 {
            return None;
        }
        let tz = self.bits.trailing_zeros() as usize;
        self.bits &= self.bits - 1;
        let idx = self.base + tz;
        if idx < self.len {
            Some(BoneId(idx as u16))
        } else {
            None
        }
    }
}

/// Reusable scratch buffer for multi-joint IK solvers (FABRIK, CCD, tree IK) ensuring
/// zero per-frame heap allocations on hot solve paths.
#[derive(Debug, Default)]
pub struct SolverScratch {
    /// DFS handles in solver traversal order.
    pub chain: Vec<BoneId>,
    /// Model-space trial points, including room for a virtual end effector.
    pub positions: Vec<Vec3>,
    /// Candidate local rotations for batched pose writeback.
    pub rotations: Vec<Quat>,
    /// Segment lengths in model units for distance projection.
    pub lengths: Vec<f32>,
    /// Unit local directions from joints toward their children.
    pub forward_axes: Vec<Vec3>,
    /// Local rotation workspace for individual tree limbs.
    pub input_locals: Vec<Quat>,
    /// Temporary quaternion storage reused for the input to a solver sweep.
    pub rest_globals: Vec<Quat>,
}

impl Clone for SolverScratch {
    fn clone(&self) -> Self {
        fn copy_reserved<T: Copy>(source: &Vec<T>) -> Vec<T> {
            let mut copy = Vec::with_capacity(source.capacity());
            copy.extend_from_slice(source);
            copy
        }
        Self {
            chain: copy_reserved(&self.chain),
            positions: copy_reserved(&self.positions),
            rotations: copy_reserved(&self.rotations),
            lengths: copy_reserved(&self.lengths),
            forward_axes: copy_reserved(&self.forward_axes),
            input_locals: copy_reserved(&self.input_locals),
            rest_globals: copy_reserved(&self.rest_globals),
        }
    }
}

impl SolverScratch {
    /// Reserve buffers for `max_chain_len` joints and one extra endpoint. Size for all simultaneous
    /// limbs when solving a tree.
    pub fn with_capacity(max_chain_len: usize) -> Self {
        Self {
            chain: Vec::with_capacity(max_chain_len),
            positions: Vec::with_capacity(max_chain_len + 1),
            rotations: Vec::with_capacity(max_chain_len),
            lengths: Vec::with_capacity(max_chain_len),
            forward_axes: Vec::with_capacity(max_chain_len),
            input_locals: Vec::with_capacity(max_chain_len),
            rest_globals: Vec::with_capacity(max_chain_len),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::quat_from_axis_angle;
    use crate::skeleton::{CoordSystem, SkeletonBuilder};

    fn roots(n: usize) -> Skeleton {
        let mut b = SkeletonBuilder::new(CoordSystem::default());
        for _ in 0..n {
            b.add_bone(None, Transform::IDENTITY);
        }
        b.build().unwrap().0
    }

    #[test]
    fn rollback_preserves_storage_and_copies_dirty_and_clean_states() {
        let rig = roots(65);
        let mut src = Pose::from_rest(&rig);
        let mut dst = src.clone();
        let pointers = |p: &Pose| {
            (
                p.local.as_ptr(),
                p.model.as_ptr(),
                p.dirty_model_bits.as_ptr(),
                p.dirty_local_bits.as_ptr(),
                p.ancestor_scratch.as_ptr(),
                p.ancestor_scratch.capacity(),
            )
        };
        let storage = pointers(&dst);
        src.set_root(Affine3A::from_translation(Vec3::Z));
        src.refresh_all(&rig);
        src.set_local_translation(&rig, BoneId(64), Vec3::X);
        for restore in [Pose::copy_from, Pose::clone_from] {
            dst.reset_to_rest(&rig, Affine3A::IDENTITY).unwrap();
            dst.refresh_all(&rig);
            restore(&mut dst, &src);
            assert_eq!(pointers(&dst), storage);
            assert_eq!(dst.root, src.root);
            assert_eq!(dst.model, src.model);
            assert_eq!(dst.local, src.local);
            assert_eq!(dst.dirty_model_bits, src.dirty_model_bits);
            assert_eq!(dst.dirty_local_bits, src.dirty_local_bits);
            assert_eq!(dst.dirty_model_count, 1);
        }
        src.refresh_all(&rig);
        dst.copy_from(&src);
        assert_eq!(dst.dirty_model_count, 0);
        dst.clone_from(&Pose::from_rest(&roots(1)));
        assert_eq!(dst.len(), 1);
    }

    #[test]
    fn short_skeleton_cannot_clear_dirty_state() {
        extern crate std;
        let (rig, short) = (roots(2), roots(1));
        let mut pose = Pose::from_rest(&rig);
        pose.set_root(Affine3A::from_translation(Vec3::X));
        let mut out = [Mat4::IDENTITY; 2];
        assert_eq!(
            pose.write_skin_matrices(&short, &[Affine3A::IDENTITY; 2], &mut out),
            Err(PoseError::BoneCountMismatch {
                expected: 2,
                actual: 1
            })
        );
        assert_eq!(out, [Mat4::IDENTITY; 2]);
        for which in 0..3 {
            assert!(
                std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| match which {
                    0 => pose.refresh_all(&short),
                    1 => pose.refresh_subtree(&short, BoneId(0)),
                    _ => pose.refresh_range(&short, BoneId(0), BoneId(1)),
                }))
                .is_err()
            );
            assert!(pose.dirty_model_count == 2 && pose.is_model_dirty(BoneId(1)));
        }
        pose.refresh_all(&rig);
        assert_eq!(pose.model[1], pose.root);
    }

    #[test]
    fn batch_marks_other_roots_and_panicking_mutations_dirty() {
        extern crate std;
        let rig = roots(2);
        let mut pose = Pose::from_rest(&rig);
        pose.set_chain_rotations_batch(
            &rig,
            BoneId(0),
            &[BoneId(1)],
            &[quat_from_axis_angle(Vec3::X, 1.0)],
        );
        assert!(pose.is_model_dirty(BoneId(1)));
        pose.refresh_all(&rig);
        let result = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
            pose.mutate_locals_all(|locals| {
                locals[0].translation = Vec3::X;
                panic!("interrupted mutation");
            })
        }));
        assert!(result.is_err());
        assert!(pose.is_local_dirty(BoneId(0)) && pose.is_model_dirty(BoneId(0)));
        assert_eq!(pose.model_lazy(&rig, BoneId(0)).translation, Vec3::X.into());
    }

    #[test]
    fn partial_refresh_cleans_dirty_ancestors_and_leaves_trailing_accessories_dirty() {
        // 0=root -> 1=hip -> 2=knee -> 3=ankle -> 4=foot_accessory
        let mut b = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
        let root = b.add_bone(None, Transform::IDENTITY);
        let hip = b.add_bone(
            Some(root),
            Transform::from_translation(Vec3::new(0.0, 1.0, 0.0)),
        );
        let knee = b.add_bone(
            Some(hip),
            Transform::from_translation(Vec3::new(0.0, -0.4, 0.0)),
        );
        let ankle = b.add_bone(
            Some(knee),
            Transform::from_translation(Vec3::new(0.0, -0.4, 0.0)),
        );
        let acc = b.add_bone(
            Some(ankle),
            Transform::from_translation(Vec3::new(0.0, 0.0, 0.2)),
        );
        let (skel, remap) = b.build().unwrap();
        let b_hip = remap.old_to_new[hip as usize];
        let b_ankle = remap.old_to_new[ankle as usize];
        let b_acc = remap.old_to_new[acc as usize];

        let mut pose = Pose::from_rest(&skel);
        let rot = quat_from_axis_angle(Vec3::X, 0.5);
        pose.set_local_rotation(&skel, b_hip, rot);

        // Refresh only hip..=ankle (Codex P1-2 test):
        pose.refresh_range(&skel, b_hip, b_ankle);
        assert!(!pose.is_model_dirty(b_hip));
        assert!(!pose.is_model_dirty(b_ankle));
        assert!(
            pose.is_model_dirty(b_acc),
            "trailing accessory must stay dirty"
        );

        // Now dirty hip again, and call refresh_subtree(ankle) directly:
        // must clean hip & knee first before computing ankle!
        let rot2 = quat_from_axis_angle(Vec3::Z, -0.4);
        pose.set_local_rotation(&skel, b_hip, rot2);
        pose.refresh_subtree(&skel, b_ankle);
        assert!(!pose.is_model_dirty(b_hip));
        assert!(!pose.is_model_dirty(b_acc));

        // Compare against full refresh_all reference.
        let mut ref_pose = Pose::from_rest(&skel);
        ref_pose.set_local_rotation(&skel, b_hip, rot2);
        ref_pose.refresh_all(&skel);
        for i in 0..skel.len() {
            let id = BoneId(i as u16);
            assert_eq!(pose.model_lazy(&skel, id), ref_pose.model_lazy(&skel, id));
        }
    }

    #[test]
    fn write_skin_matrices_flushes_dirty_accessories_and_preserves_shear() {
        let mut b = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
        let p = b.add_bone(
            None,
            Transform::new(Vec3::ZERO, Quat::IDENTITY, Vec3::new(1.0, 3.0, 1.0)),
        );
        let c = b.add_bone(
            Some(p),
            Transform::new(
                Vec3::new(0.0, 1.0, 0.0),
                quat_from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_4),
                Vec3::ONE,
            ),
        );
        let (skel, remap) = b.build().unwrap();
        let bc = remap.old_to_new[c as usize];

        let mut pose = Pose::from_rest(&skel);
        pose.set_local_rotation(&skel, bc, quat_from_axis_angle(Vec3::Z, 0.6));
        let inv_bind = vec![Affine3A::IDENTITY; skel.len()];
        let mut out = vec![Mat4::IDENTITY; skel.len()];
        pose.write_skin_matrices(&skel, &inv_bind, &mut out)
            .unwrap();
        assert!(!pose.is_model_dirty(bc));
        // Shear check: x and y columns of out[bc] must not be orthogonal under parent scale (1,3,1).
        let x_col = out[bc.index()].x_axis.truncate();
        let y_col = out[bc.index()].y_axis.truncate();
        assert!(crate::math::vec3_dot(x_col, y_col).abs() > 0.5);
    }
}
