# Changelog

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.7.0] - 2027-01-02

### Changed

- **Baryx 0.8 upgrade (breaking public dependency)**: Upgraded `afterpose-baryx` from `baryx-3d` / `baryx-ragdoll` `0.7` to `0.8` (retaining `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, and MSRV `1.88`) and synchronized lockfiles with `verim` `0.4.4`; hosts using `afterpose-baryx` should bump `baryx-3d` (and optional `baryx-ragdoll`) to `0.8`.
- **Convex exit-ray fidelity**: Tightened `BaryxSpatialQuery` inside-solid recovery to `started_inside && treat_convex_as_solid && t == 0.0` so custom filters opting into `treat_convex_as_solid = false` preserve true convex exit hits (`t > 0.0`) under `baryx 0.8`'s updated `started_inside` semantics.

## [0.6.0] - 2026-12-30

### Changed

- Upgraded `afterpose-baryx` to `baryx-3d` and `baryx-ragdoll` `0.7` (breaking public dependency bump; keeps `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, and MSRV `1.88`), adopting `f32::INFINITY` unbounded `project_point` recovery and updated lockfiles (`verim` `0.4.3`, docs site `astro` `7.5.5`).

## [0.5.1] - 2026-12-30

### Fixed

- Restored Rust 1.85 MSRV compatibility in `afterpose::spring_bone` by replacing a Rust 1.88 `let`-chain in solver projection with a nested `if let`.

## [0.5.0] - 2026-12-30

### Changed

- Upgraded `afterpose-baryx` to `baryx-3d` and `baryx-ragdoll` `0.6` (breaking public dependency bump; keeps `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, and MSRV `1.88`): `solid_query_filter()` returns `QueryFilter3d<'static>`, `BaryxSpatialQuery::exclude_bodies(&'a [BodyId]) -> Self` is now infallible and borrows arbitrary-length exclusion slices without a four-body cap, and `read_articulated_ragdoll_transforms` / `capture_articulated_ragdoll` accept generic `ArticulatedRagdoll3d<P>` across both `World3d` and `World3dF64`.
- Reject disabled, parked, or quarantined bodies in `BaryxSpatialQuery::carrier_transform` via `is_body_enabled`, releasing moving-platform foot locks cleanly when a carrier is deactivated.
- Simplified `afterpose-baozi`'s `baozi` dependency specifier to `"0.4"` and updated lockfiles across the workspace and docs site (`verim` `0.4.2`, `astro` `7.5.4`, `@astrojs/starlight` `0.43.4`).

## [0.4.0] - 2026-12-27

### Added

- Added `afterpose-baryx` (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, MSRV `1.88`), a `SpatialQuery` and optional `baryx-ragdoll` adapter for `baryx-3d` `0.5` featuring zero-allocation linear ray and sphere queries, solid-only defaults (`solid_query_filter`) with up to five excluded bodies (`exclude_body` and `exclude_bodies`), inside-solid ray surface normal and witness recovery via `World3dCore::project_point`, five-state `ShapeCastStatus` mapping (skipping `Separating` contacts so floors underneath remain visible and returning `SphereCastResult::Unsupported` on unconfirmed `IterationCap` bounds), generation-validated `CarrierId` tracking (`carrier_id_for_body` / `body_id_from_carrier_id`), double-precision `f64-world` origin rebasing (`BaryxSpatialQueryF64`), opt-in `articulation` queries (`with_articulations`), and zero-allocation `ragdoll` capture helpers (`capture_ragdoll_instance`, `capture_articulated_ragdoll`).

### Changed

- Upgraded `afterpose-baozi` to `baozi` `0.4` (breaking public dependency bump; keeps MSRV `1.97` and `glam` `0.34`) and documented the whole-scene `baozi::Scene::nodes_preorder()` DFS bone-indexing contract shared with `prepose-baozi`.

### Fixed

- Refactored `afterpose::spring_bone` constraint projection to solve length-sphere, `JointLimit`, and collider constraints jointly in a single deterministic zero-allocation step while updating child world pivots serially top-down (`parent -> child`), preventing tight colliders from pushing rods outside angular limits or sweeping child segments into obstacles using stale parent frames.
- Deducted unavoidable positive pivot penetration before resolving rod-vs-collider contacts so shallowly embedded pivots avoid lever amplification, and aligned `JointLimit::locks_direction` for `EllipticalCone` with symmetric absolute-angle clamping.
- Preserved child bone `max_angular_speed` caps on the first substep after seeding and across `compensate_rollback_shift` without introducing rollback position discontinuities.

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
