# Changelog

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `afterpose::retarget`: Added cross-skeleton humanoid and extra-chain motion retargeting (`HumanoidBone`, `HumanoidProfile` with Mixamo/VRM/UE5/Blender auto-mapping, `RetargetRig`, `RetargetConfig`, `RetargetRuntime`, T/A-Pose reference alignment, arbitrary local bone axes, cross-handedness conversion, proportional hip-height translation modes, and optional Two-Bone IK limb goal transfer with zero hot-path heap allocations and cross-ISA bit-exact parity).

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
