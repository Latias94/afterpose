# Changelog

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.3.0] - 2026-12-25

### Added

- Added standalone `afterpose-baozi` crate (`crates/afterpose-baozi`, MSRV `1.97`, excluded from the root workspace so `afterpose` and `afterpose-motion-matching` remain `#![no_std]` and MSRV `1.85`) bridging `baozi` `0.3.1` scenes and VRM 0.x/1.0 avatars to unified DFS `Skeleton`, 55-bone `HumanoidProfile`, `SpringRigConfig` with core and `VRMC_springBone_extended_collider` sphere/capsule/plane colliders, `NodeConstraintPlan` (`Roll`/`Aim`/`Rotation`), and VRM 1.0 shared-space `ExtractedLookAt` (`Bone` and `Expression`).

### Changed

- Updated `README.md` with companion links to `prepose` and direct references to upstream algorithms and specifications.

## [0.2.0] - 2026-12-25

### Added

- `afterpose::retarget` transfers motion across rigs with different reference poses, bone axes and handedness. Reuse `RetargetMap` and `RetargetScratch` for allocation-free pose transfer with hip-height scaling and optional limb IK.
- `afterpose::warping` adjusts root motion to a landing target, turns the pelvis toward travel and scales stride before foot planting.
- `afterpose::hit_reaction` adds localized recoil with rollback support and blends or inertializes external ragdoll poses into animation.
- Sandbox Scene 8 lets you toggle limb IK and compare wrist and ankle reach across two rigs.
- The `fuzz/` harness, solver invariant tests and a 1,000,000-frame soak cover stateful playback, solver accuracy and allocation stability.
- The [documentation site](https://frankorz.com/afterpose/) includes solver guides, an eight-scene live sandbox and cross-platform stress results.

## [0.1.0]

### Added

- `afterpose` provides a `no_std` + `alloc` pose pipeline with forward kinematics,
  inertialization, inverse kinematics, joint constraints, foot planting and spring
  bones. The `deterministic` feature supports replay across CPU architectures.
- `Pose::reset_from_fn` and `PosePipeline::gather_with` gather directly from host
  storage. `Pose::has_dirty_locals`, `models_if_synced` and `refresh_all_and_models`
  support sparse writeback and bulk access to synchronized transforms.
- `Pose::write_skin_matrices_mapped` and `Pose::write_skin_affines_mapped` write
  joint subsets in mesh palette order with output-space conversion.
  `PoseError::InvalidBone { bone, len }` identifies invalid palette entries.
- `shift_origin` rebases `Pose`, `FootLockState`, `FootPlantingState`,
  `SpringRigState` and `TrajectoryPredictorState` in place.
- `ExternalForceInput::external_colliders` accepts per-frame `ExternalSpringCollider`
  shapes alongside rig colliders. `ik::apply_end_effector_rotation` aligns a hand
  or foot with a world orientation after positional IK.
- Compile-time `Send + Sync` checks cover immutable rigs, configurations and
  databases as well as per-character poses, states and solver scratch buffers.
- `afterpose-motion-matching` adds feature databases, shared normalization,
  clip-aligned two-level AABB search, trajectory prediction and rollback state.
- `afterpose-rapier3d` connects `SpatialQuery` to Rapier 3D for ray and sphere
  probes, including moving platforms and deterministic tie-breaking.
  `carrier_id_for_body` and `body_handle_from_carrier_id` convert between
  generation-tagged body handles and carrier IDs.
- The native and WebAssembly sandbox visualizes solver behavior in seven scenes
  with debug gizmos. The native app also supports glTF skeleton previews and
  offscreen PNG capture.
- Integration tests cover full-pipeline replay, rollback and allocation counts
  in the frame loop.
