//! Transfer model-space motion between skeletons, optionally correcting limb goals with IK.
//!
//! Build one immutable [`RetargetMap`] per rig pair. Share it across characters and give
//! each simultaneous solve its own [`RetargetScratch`]. Neither holds simulation history.
//! Both pose roots participate in model space. For independent world placements, retarget
//! with identity roots and apply the destination placement afterwards.
//!
//! ```
//! use afterpose::{BoneId, Pose, SkeletonBuilder, Transform};
//! use afterpose::retarget::*;
//! use glam::Vec3;
//!
//! let rig = |height| {
//!     let mut builder = SkeletonBuilder::new(Default::default());
//!     builder.add_bone(None, Transform::from_translation(Vec3::Y * height));
//!     builder.build().unwrap().0
//! };
//! let (tall, short) = (rig(2.0), rig(1.0));
//! let config = RetargetConfig {
//!     src_profile: auto_map_humanoid_by_names(&tall, &["mixamorig:Hips"]),
//!     tgt_profile: auto_map_humanoid_by_names(&short, &["pelvis"]),
//!     ..Default::default()
//! };
//! let map = RetargetMap::build(&tall, &short, &config)?;
//! let mut scratch = RetargetScratch::new(&map);
//! let mut source = Pose::from_rest(&tall);
//! let mut target = Pose::from_rest(&short);
//! source.set_local_translation(&tall, BoneId(0), Vec3::new(1., 2., 0.));
//! retarget_pose(&map, &source, &mut target, &mut scratch)?;
//! assert_eq!(target.local(BoneId(0)).translation, Vec3::new(0.5, 1., 0.));
//! # Ok::<(), RetargetError>(())
//! ```
//!
//! Every mapped joint inherits the motion of **all** source ancestors, including skipped
//! chest or twist bones. An unmapped terminal joint has no descendant to carry its motion.
//! To end a shorter spine at the source upper chest, assign that source handle to the
//! `Chest` slot paired with the target chest, leaving `UpperChest` empty.

mod limb;
mod profile;

pub use limb::{HumanoidSide, LimbGoalMode, RetargetLimbIk, align_arm_rest_pose_to_tpose};
pub use profile::{HumanoidBone, HumanoidProfile, auto_map_humanoid_by_names};

use alloc::{borrow::Cow, boxed::Box, vec::Vec};
use core::fmt;
use glam::{Affine3A, Mat3A, Quat, Vec3};

use crate::math::{
    EPS, extract_rotation_or_identity, mat3a_mul_vec3, quat_abs, quat_mul, quat_normalize,
    try_invert_mat3a, vec3_cross, vec3_dot,
};
use crate::{BoneId, CoordSystem, Pose, Skeleton, Transform};
use limb::Limb;

/// Errors from profile validation, map compilation or pose transfer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum RetargetError {
    /// A required handle is absent or out of bounds.
    InvalidBone(BoneId),
    /// A profile repeats a handle or two pairs write the same target.
    DuplicateBone(BoneId),
    /// A required profile slot is empty.
    MissingSlot(HumanoidBone),
    /// A chain is out of order, disconnected or has a zero-length segment.
    InvalidChain(BoneId),
    /// Blend, pole weight and softening must be finite fractions.
    InvalidWeight,
    /// An explicit scale or computed ratio is nonpositive or non-finite.
    InvalidScale,
    /// A local or model transform is unusable.
    InvalidTransform(BoneId),
    /// A pose, reference or scratch buffer belongs to a different rig size.
    BoneCountMismatch {
        /// Required number of bones.
        expected: usize,
        /// Supplied number of bones.
        actual: usize,
    },
}

impl fmt::Display for RetargetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBone(id) => write!(f, "invalid retarget bone {id:?}"),
            Self::DuplicateBone(id) => write!(f, "duplicate retarget bone {id:?}"),
            Self::MissingSlot(slot) => write!(f, "missing humanoid slot {slot:?}"),
            Self::InvalidChain(id) => write!(f, "invalid limb starting at {id:?}"),
            Self::InvalidWeight => f.write_str("expected a finite fraction in [0, 1]"),
            Self::InvalidScale => f.write_str("expected a finite positive scale"),
            Self::InvalidTransform(id) => write!(f, "invalid transform at {id:?}"),
            Self::BoneCountMismatch { expected, actual } => {
                write!(f, "expected {expected} bones, got {actual}")
            }
        }
    }
}

impl core::error::Error for RetargetError {}

/// How a mapped joint's translation follows the source. Scale always comes from target rest.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TranslationRetargetMode {
    /// Keep the target rest local displacement.
    #[default]
    None,
    /// Add the source model displacement since reference to the target reference position.
    ScaledDelta {
        /// Positive multiplier. `None` uses the reference hips height ratio, falling back
        /// to one for absent hips or heights at or below the ground plane.
        scale: Option<f32>,
    },
    /// Transfer the model displacement in the same units.
    AbsoluteDelta,
    /// Scale the source model position about the origin by the reference hips height ratio.
    ScaledAbsolute,
}

/// One additional correspondence, independent of the humanoid hierarchy.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BonePairConfig {
    /// Source DFS handle.
    pub src: BoneId,
    /// Target DFS handle. Each target can occur only once.
    pub tgt: BoneId,
    /// Translation policy for this pair.
    pub translation: TranslationRetargetMode,
}

/// Serializable setup inputs. Default to empty profiles, scaled hips and no IK.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RetargetConfig {
    /// Source slots. Only slots assigned on both rigs participate.
    pub src_profile: HumanoidProfile,
    /// Target slots.
    pub tgt_profile: HumanoidProfile,
    /// Additional generic pairs, in any order.
    pub extra_pairs: Vec<BonePairConfig>,
    /// Canonical source locals in DFS order. Defaults to rest.
    pub src_reference_pose: Option<Vec<Transform>>,
    /// Canonical target locals in DFS order. Defaults to rest. A T-pose override on
    /// an A-pose rig makes a source reference sample produce the target T-pose.
    pub tgt_reference_pose: Option<Vec<Transform>>,
    /// Translation of the paired hips. Other humanoid slots retain rest offsets.
    pub hips_translation: TranslationRetargetMode,
    /// Retain current unmapped target locals. By default restore them to rest.
    pub preserve_unmapped_target_bones: bool,
    /// Optional goal corrections applied in the given order after rotation transfer.
    pub ik_limbs: Vec<RetargetLimbIk>,
}

impl Default for RetargetConfig {
    fn default() -> Self {
        Self {
            src_profile: HumanoidProfile::default(),
            tgt_profile: HumanoidProfile::default(),
            extra_pairs: Vec::new(),
            src_reference_pose: None,
            tgt_reference_pose: None,
            hips_translation: TranslationRetargetMode::ScaledDelta { scale: None },
            preserve_unmapped_target_bones: false,
            ik_limbs: Vec::new(),
        }
    }
}

fn check_bone(rig: &Skeleton, id: BoneId) -> Result<(), RetargetError> {
    if id.index() >= rig.len() {
        Err(RetargetError::InvalidBone(id))
    } else {
        Ok(())
    }
}

fn check_len(rig: &Skeleton, actual: usize) -> Result<(), RetargetError> {
    if rig.len() != actual {
        return Err(RetargetError::BoneCountMismatch {
            expected: rig.len(),
            actual,
        });
    }
    Ok(())
}

fn positive(scale: f32) -> Result<f32, RetargetError> {
    if scale.is_finite() && scale > 0.0 {
        Ok(scale)
    } else {
        Err(RetargetError::InvalidScale)
    }
}

fn position(model: Affine3A) -> Vec3 {
    model.translation.into()
}

fn reference<'a>(
    rig: &'a Skeleton,
    locals: Option<&[Transform]>,
) -> Result<Cow<'a, [Affine3A]>, RetargetError> {
    // Reuse the original FK bits at rest. A second normalization of the rest
    // quaternions would introduce a small delta even on an untouched pose.
    let models = if let Some(locals) = locals {
        check_len(rig, locals.len())?;
        let mut models = Vec::with_capacity(locals.len());
        for (i, local) in locals.iter().enumerate() {
            let id = BoneId(i as u16);
            let local = local
                .validate_finite_unit()
                .ok_or(RetargetError::InvalidTransform(id))?;
            let parent = rig
                .parent(id)
                .map_or(Affine3A::IDENTITY, |p| models[p.index()]);
            models.push(parent * local.to_affine3a());
        }
        Cow::Owned(models)
    } else {
        Cow::Borrowed(rig.rest_models())
    };
    for (i, model) in models.iter().enumerate() {
        if !model.is_finite() || try_invert_mat3a(model.matrix3).is_none() {
            return Err(RetargetError::InvalidTransform(BoneId(i as u16)));
        }
    }
    Ok(models)
}

#[derive(Clone, Copy, Debug)]
struct Basis {
    matrix: Mat3A,
    rotation: Option<Quat>,
}

fn product(a: Mat3A, b: Mat3A) -> Mat3A {
    Mat3A::from_cols_array_2d(
        &b.to_cols_array_2d()
            .map(|col| mat3a_mul_vec3(a, col.into()).into()),
    )
}

impl Basis {
    fn new(src: CoordSystem, tgt: CoordSystem) -> Self {
        let axes =
            |c: CoordSystem| Mat3A::from_cols(c.right().into(), c.up.into(), c.forward.into());
        let matrix = if src == tgt {
            Mat3A::IDENTITY
        } else {
            product(axes(tgt), axes(src).transpose())
        };
        let rotation =
            (src.handedness == tgt.handedness).then(|| extract_rotation_or_identity(matrix));
        Self { matrix, rotation }
    }

    fn vector(self, v: Vec3) -> Vec3 {
        mat3a_mul_vec3(self.matrix, v)
    }

    fn rotation(self, delta: Quat) -> Quat {
        if let Some(q) = self.rotation {
            return quat_mul(quat_mul(q, delta), q.conjugate());
        }
        // A reflection has no quaternion. Conjugating the rotation matrix by B
        // gives a proper rotation and reverses the sign of the transformed axis.
        let rotated = product(self.matrix, Mat3A::from_quat(quat_normalize(delta)));
        extract_rotation_or_identity(product(rotated, self.matrix.transpose()))
    }
}

#[derive(Clone, Debug)]
struct Pair {
    src: BoneId,
    tgt: BoneId,
    src_inverse: Quat,
    tgt_rotation: Quat,
    translation: Option<Translation>,
}

#[derive(Clone, Debug)]
struct Translation {
    src_origin: Vec3,
    tgt_origin: Vec3,
    scale: f32,
}

impl BonePairConfig {
    fn compile(
        self,
        source: &[Affine3A],
        target: &[Affine3A],
        ratio: f32,
    ) -> Result<Pair, RetargetError> {
        let Self {
            src,
            tgt,
            translation,
        } = self;
        let a = *source
            .get(src.index())
            .ok_or(RetargetError::InvalidBone(src))?;
        let b = *target
            .get(tgt.index())
            .ok_or(RetargetError::InvalidBone(tgt))?;
        let delta = |scale| Translation {
            src_origin: position(a),
            tgt_origin: position(b),
            scale,
        };
        let translation = match translation {
            TranslationRetargetMode::None => None,
            TranslationRetargetMode::AbsoluteDelta => Some(delta(1.0)),
            TranslationRetargetMode::ScaledDelta { scale } => {
                Some(delta(positive(scale.unwrap_or(ratio))?))
            }
            TranslationRetargetMode::ScaledAbsolute => Some(Translation {
                src_origin: Vec3::ZERO,
                tgt_origin: Vec3::ZERO,
                scale: ratio,
            }),
        };
        Ok(Pair {
            src,
            tgt,
            src_inverse: extract_rotation_or_identity(a.matrix3).conjugate(),
            tgt_rotation: extract_rotation_or_identity(b.matrix3),
            translation,
        })
    }
}

/// Validated, immutable plan borrowing both rigs. Entries are sorted by target DFS handle.
#[derive(Clone, Debug)]
pub struct RetargetMap<'a> {
    src: &'a Skeleton,
    tgt: &'a Skeleton,
    basis: Basis,
    pairs: Box<[Pair]>,
    preserve: bool,
    limbs: Box<[Limb]>,
}

impl<'a> RetargetMap<'a> {
    /// Validate IDs, references, scales and IK chains and compile all frame-independent data.
    pub fn build(
        src: &'a Skeleton,
        tgt: &'a Skeleton,
        config: &RetargetConfig,
    ) -> Result<Self, RetargetError> {
        config.src_profile.validate(src)?;
        config.tgt_profile.validate(tgt)?;
        let source = reference(src, config.src_reference_pose.as_deref())?;
        let target = reference(tgt, config.tgt_reference_pose.as_deref())?;
        let hips = config
            .src_profile
            .get(HumanoidBone::Hips)
            .zip(config.tgt_profile.get(HumanoidBone::Hips));
        let mut ratio = 1.0;
        if let Some((s, t)) = hips {
            let sh = vec3_dot(position(source[s.index()]), src.coord_system().up);
            let th = vec3_dot(position(target[t.index()]), tgt.coord_system().up);
            if sh > EPS && th > EPS {
                ratio = positive(th / sh)?;
            }
        }
        if let TranslationRetargetMode::ScaledDelta { scale: Some(scale) } = config.hips_translation
        {
            positive(scale)?;
        }
        let humanoid = HumanoidBone::ALL.into_iter().filter_map(|slot| {
            Some(BonePairConfig {
                src: config.src_profile.get(slot)?,
                tgt: config.tgt_profile.get(slot)?,
                translation: if slot == HumanoidBone::Hips {
                    config.hips_translation
                } else {
                    TranslationRetargetMode::None
                },
            })
        });
        let mut pairs = humanoid
            .chain(config.extra_pairs.iter().copied())
            .map(|pair| pair.compile(&source, &target, ratio))
            .collect::<Result<Vec<_>, _>>()?;
        pairs.sort_unstable_by_key(|pair| pair.tgt);
        for adjacent in pairs.windows(2) {
            if adjacent[0].tgt == adjacent[1].tgt {
                return Err(RetargetError::DuplicateBone(adjacent[0].tgt));
            }
        }
        let mut limbs = Vec::new();
        for &ik in &config.ik_limbs {
            let limb = Limb::build(ik, src, tgt, &source, &target, hips, ratio)?;
            if ik.blend > 0.0 {
                limbs.push(limb);
            }
        }
        Ok(Self {
            src,
            tgt,
            basis: Basis::new(src.coord_system(), tgt.coord_system()),
            pairs: pairs.into(),
            preserve: config.preserve_unmapped_target_bones,
            limbs: limbs.into(),
        })
    }
}

/// Reusable FK storage. The target pose doubles as a staging buffer so errors never
/// partially overwrite the caller's pose. All storage is allocated by [`Self::new`].
#[derive(Clone, Debug)]
pub struct RetargetScratch {
    source: Pose,
    target: Pose,
}

impl RetargetScratch {
    /// Reserve both FK caches, dirty masks and ancestor walks for this map.
    pub fn new(map: &RetargetMap<'_>) -> Self {
        Self {
            source: Pose::from_rest(map.src),
            target: Pose::from_rest(map.tgt),
        }
    }
}

// A scaled parent can shear the child's model basis. Pull back the axes before
// Gram-Schmidt, assigning reflections to X as in ik::apply_end_effector_rotation.
fn local_rotation(parent: Mat3A, desired: Quat, scale: Vec3) -> Option<Quat> {
    let [x, y, z] = [parent.x_axis, parent.y_axis, parent.z_axis].map(Vec3::from);
    let rigid = scale.min_element() > 0.0
        && (vec3_dot(x, x) - 1.0).abs() <= EPS
        && (vec3_dot(y, y) - 1.0).abs() <= EPS
        && (vec3_dot(z, z) - 1.0).abs() <= EPS
        && vec3_dot(x, y).abs() <= EPS
        && vec3_dot(x, z).abs() <= EPS
        && vec3_dot(y, z).abs() <= EPS
        && vec3_dot(vec3_cross(x, y), z) > 0.0;
    let local = if rigid {
        quat_mul(extract_rotation_or_identity(parent).conjugate(), desired)
    } else {
        let mut basis = product(try_invert_mat3a(parent)?, Mat3A::from_quat(desired));
        basis.x_axis *= scale.x.signum();
        basis.y_axis *= scale.y.signum();
        basis.z_axis *= scale.z.signum();
        extract_rotation_or_identity(basis)
    };
    Some(quat_abs(quat_normalize(local)))
}

/// Transfer a single frame without allocating. The source may be dirty. The target's
/// root is retained and its FK cache is synchronized on success. A size mismatch or
/// unusable mapped transform leaves the target unchanged. Supply finite poses with
/// unit local rotations, using the rigs passed to [`RetargetMap::build`].
///
/// The model delta is `source_current * inverse(source_reference)`. Changing basis
/// and premultiplying the target reference removes differences in local bone axes.
/// A later IK pass can move a limb away from that FK result to reach its goal.
pub fn retarget_pose(
    map: &RetargetMap<'_>,
    src_pose: &Pose,
    tgt_pose: &mut Pose,
    scratch: &mut RetargetScratch,
) -> Result<(), RetargetError> {
    check_len(map.src, src_pose.len())?;
    check_len(map.src, scratch.source.len())?;
    check_len(map.tgt, tgt_pose.len())?;
    check_len(map.tgt, scratch.target.len())?;
    let source = if let Some(models) = src_pose.models_if_synced() {
        models
    } else {
        scratch.source.copy_from(src_pose);
        scratch.source.refresh_all_and_models(map.src)
    };
    let target = &mut scratch.target;
    if map.preserve {
        target.copy_from(tgt_pose);
    } else {
        target.set_root(tgt_pose.root());
        target.mutate_locals_all(|locals| locals.copy_from_slice(map.tgt.rest_locals()));
    }
    for pair in &map.pairs {
        let current = source[pair.src.index()];
        if !current.is_finite() || src_pose.local(pair.src).scale.abs().min_element() == 0.0 {
            return Err(RetargetError::InvalidTransform(pair.src));
        }
        let delta = quat_mul(
            extract_rotation_or_identity(current.matrix3),
            pair.src_inverse,
        );
        let desired = quat_normalize(quat_mul(map.basis.rotation(delta), pair.tgt_rotation));
        let id = pair.tgt;
        // Earlier mapped parents are already clean. Only skipped ancestors need lazy FK.
        let parent = match map.tgt.parent(id) {
            Some(p) => target.model_lazy(map.tgt, p),
            None => target.root(),
        };
        let mut local = map.tgt.rest_local(id);
        let invalid = RetargetError::InvalidTransform(id);
        if local.scale.abs().min_element() == 0.0 {
            return Err(invalid);
        }
        local.rotation = local_rotation(parent.matrix3, desired, local.scale).ok_or(invalid)?;
        if let Some(t) = &pair.translation {
            let goal = t.tgt_origin + map.basis.vector(position(current) - t.src_origin) * t.scale;
            let inverse = try_invert_mat3a(parent.matrix3).ok_or(invalid)?;
            local.translation = mat3a_mul_vec3(inverse, goal - position(parent));
        }
        let model = parent * local.to_affine3a();
        if !model.is_finite() {
            return Err(invalid);
        }
        target.set_local_and_model_inline(map.tgt, id, local, model);
    }
    for limb in &map.limbs {
        limb.solve(map, source, target)?;
    }
    target.refresh_all(map.tgt);
    tgt_pose.copy_from(target);
    Ok(())
}

#[cfg(all(test, feature = "deterministic"))]
mod tests {
    use super::*;
    use crate::{SkeletonBuilder, math::quat_from_axis_angle};

    fn leg(c: CoordSystem, height: f32) -> Skeleton {
        let mut rig = SkeletonBuilder::new(c);
        let hip = rig.add_bone(None, Transform::from_translation(c.up * height));
        let thigh = rig.add_bone(Some(hip), Transform::from_translation(c.right() * 0.13));
        let down = -c.up * (height * 0.5);
        let bend = c.forward * 0.15;
        let knee = rig.add_bone(Some(thigh), Transform::from_translation(down + bend));
        rig.add_bone(Some(knee), Transform::from_translation(down - bend));
        rig.build().unwrap().0
    }

    // Run this same fixture on native and WASI with the deterministic backend.
    #[test]
    fn reflected_fk_and_soft_ik_have_stable_bits() {
        let src = leg(CoordSystem::LH_Z_UP, 1.15);
        let tgt = leg(CoordSystem::RH_Y_UP_POS_Z, 0.7);
        let p = auto_map_humanoid_by_names(&src, &["pelvis", "thigh_r", "calf_r", "foot_r"]);
        let mut cfg = RetargetConfig {
            src_profile: p,
            tgt_profile: p,
            ..Default::default()
        };
        let mut input = Pose::from_rest(&src);
        let mut output = Pose::from_rest(&tgt);
        let mut hash = 0xcbf29ce484222325_u64;
        for ik in [false, true] {
            if ik {
                let mut leg =
                    RetargetLimbIk::from_humanoid_leg(&p, &p, HumanoidSide::Right).unwrap();
                leg.soften = 0.73;
                leg.pole_weight = 0.45;
                cfg.ik_limbs.push(leg);
            }
            let map = RetargetMap::build(&src, &tgt, &cfg).unwrap();
            let mut scratch = RetargetScratch::new(&map);
            for tick in 1..=16 {
                let angle = tick as f32 * 0.037;
                input.set_local_rotation(&src, BoneId(0), quat_from_axis_angle(Vec3::Z, angle));
                input.set_local_rotation(&src, BoneId(2), quat_from_axis_angle(Vec3::Y, -angle));
                retarget_pose(&map, &input, &mut output, &mut scratch).unwrap();
                for local in output.locals() {
                    for v in local
                        .translation
                        .to_array()
                        .into_iter()
                        .chain(local.rotation.to_array())
                    {
                        hash = (hash ^ u64::from(v.to_bits())).wrapping_mul(0x100000001b3);
                    }
                }
            }
        }
        assert_eq!(hash, 13_146_432_389_232_789_389);
    }
}
