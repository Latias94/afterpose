//! Bridge `baryx-ragdoll` world poses into [`afterpose::hit_reaction`] capture and
//! inertializer recovery without steady-state heap allocations.
//!
//! Works with both [`baryx_3d::World3d`] and [`baryx_3d::World3dF64`] (when `f64-world` is
//! enabled): pass the host's local render/animation origin to subtract world translations in
//! world precision before narrowing to `f32`.

use afterpose::hit_reaction::{RagdollSnapshot, capture_ragdoll_world_poses};
use afterpose::{BoneId, Pose, Skeleton, Transform};
use baryx_3d::{PhysicsError, Transform3, World3dCore, WorldPos3};
#[cfg(feature = "articulation")]
use baryx_ragdoll::ArticulatedRagdoll3d;
use baryx_ragdoll::RagdollInstance3d;

use crate::verim_transform_to_afterpose;

/// Scatter physics-space ragdoll transforms into a skeleton-indexed `Option<Transform>` slice.
fn scatter_ragdoll_transforms(
    ragdoll_poses: &[Transform3],
    ragdoll_to_skeleton: &[Option<BoneId>],
    out_skeleton_transforms: &mut [Option<Transform>],
) -> Result<(), PhysicsError> {
    if ragdoll_poses.len() != ragdoll_to_skeleton.len() {
        return Err(PhysicsError::InvalidParameter);
    }
    out_skeleton_transforms.fill(None);
    for (&pose, &bone) in ragdoll_poses.iter().zip(ragdoll_to_skeleton) {
        if let Some(bone) = bone {
            let slot = out_skeleton_transforms
                .get_mut(bone.index())
                .ok_or(PhysicsError::InvalidParameter)?;
            *slot = Some(verim_transform_to_afterpose(pose));
        }
    }
    Ok(())
}

/// Read live rigid-body poses from a [`RagdollInstance3d`] relative to `origin` and scatter
/// them into a skeleton-indexed slice ready for [`capture_ragdoll_world_poses`].
///
/// `scratch_poses` must have length `instance.body_ids().len()`, `ragdoll_to_skeleton` must
/// have the same length mapping each ragdoll bone index to its optional [`BoneId`], and
/// `out_skeleton_transforms` must have length `skeleton.len()`.
pub fn read_ragdoll_instance_transforms<P: WorldPos3>(
    instance: &RagdollInstance3d,
    world: &World3dCore<P>,
    origin: P,
    ragdoll_to_skeleton: &[Option<BoneId>],
    scratch_poses: &mut [Transform3],
    out_skeleton_transforms: &mut [Option<Transform>],
) -> Result<(), PhysicsError> {
    if scratch_poses.len() != instance.body_ids().len()
        || ragdoll_to_skeleton.len() != instance.body_ids().len()
    {
        return Err(PhysicsError::InvalidParameter);
    }
    instance.read_world_poses_relative_to(world, origin, scratch_poses)?;
    scatter_ragdoll_transforms(scratch_poses, ragdoll_to_skeleton, out_skeleton_transforms)
}

/// Capture a live [`RagdollInstance3d`] pose directly into an `afterpose` [`Pose`] and
/// [`RagdollSnapshot`] ready for [`afterpose::hit_reaction::handoff_ragdoll_to_inertializer`].
///
/// Returns `Ok(true)` if the pose was captured, `Ok(false)` if `afterpose` rejected the
/// skeleton/pose/snapshot dimensions or non-finite root, or `Err` on Baryx read/mapping error.
#[allow(clippy::too_many_arguments)]
pub fn capture_ragdoll_instance<P: WorldPos3>(
    skeleton: &Skeleton,
    pose: &mut Pose,
    instance: &RagdollInstance3d,
    world: &World3dCore<P>,
    origin: P,
    ragdoll_to_skeleton: &[Option<BoneId>],
    scratch_poses: &mut [Transform3],
    scratch_transforms: &mut [Option<Transform>],
    snapshot: &mut RagdollSnapshot,
) -> Result<bool, PhysicsError> {
    if scratch_transforms.len() != skeleton.len() {
        return Err(PhysicsError::InvalidParameter);
    }
    read_ragdoll_instance_transforms(
        instance,
        world,
        origin,
        ragdoll_to_skeleton,
        scratch_poses,
        scratch_transforms,
    )?;
    Ok(capture_ragdoll_world_poses(
        skeleton,
        pose,
        scratch_transforms,
        snapshot,
    ))
}

/// Read live link poses from an [`ArticulatedRagdoll3d`] relative to `origin` and scatter
/// them into a skeleton-indexed slice ready for [`capture_ragdoll_world_poses`].
#[cfg(feature = "articulation")]
#[cfg_attr(docsrs, doc(cfg(all(feature = "ragdoll", feature = "articulation"))))]
pub fn read_articulated_ragdoll_transforms<P: WorldPos3>(
    ragdoll: &ArticulatedRagdoll3d<P>,
    world: &World3dCore<P>,
    origin: P,
    ragdoll_to_skeleton: &[Option<BoneId>],
    scratch_poses: &mut [Transform3],
    out_skeleton_transforms: &mut [Option<Transform>],
) -> Result<(), PhysicsError> {
    let count = ragdoll.link_ids().len();
    if scratch_poses.len() != count || ragdoll_to_skeleton.len() != count {
        return Err(PhysicsError::InvalidParameter);
    }
    ragdoll.read_world_poses_relative_to(world, origin, scratch_poses)?;
    scatter_ragdoll_transforms(scratch_poses, ragdoll_to_skeleton, out_skeleton_transforms)
}

/// Capture a live [`ArticulatedRagdoll3d`] pose directly into an `afterpose` [`Pose`] and
/// [`RagdollSnapshot`] ready for [`afterpose::hit_reaction::handoff_ragdoll_to_inertializer`].
#[cfg(feature = "articulation")]
#[cfg_attr(docsrs, doc(cfg(all(feature = "ragdoll", feature = "articulation"))))]
#[allow(clippy::too_many_arguments)]
pub fn capture_articulated_ragdoll<P: WorldPos3>(
    skeleton: &Skeleton,
    pose: &mut Pose,
    ragdoll: &ArticulatedRagdoll3d<P>,
    world: &World3dCore<P>,
    origin: P,
    ragdoll_to_skeleton: &[Option<BoneId>],
    scratch_poses: &mut [Transform3],
    scratch_transforms: &mut [Option<Transform>],
    snapshot: &mut RagdollSnapshot,
) -> Result<bool, PhysicsError> {
    if scratch_transforms.len() != skeleton.len() {
        return Err(PhysicsError::InvalidParameter);
    }
    read_articulated_ragdoll_transforms(
        ragdoll,
        world,
        origin,
        ragdoll_to_skeleton,
        scratch_poses,
        scratch_transforms,
    )?;
    Ok(capture_ragdoll_world_poses(
        skeleton,
        pose,
        scratch_transforms,
        snapshot,
    ))
}
