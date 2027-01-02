# afterpose

**Engine-agnostic, asset-format-agnostic, `#![no_std]` + `alloc` character skeletal pose post-processing pipeline in pure Rust.**

`afterpose` processes sampled animation before skinning. Retarget clips across rigs, warp steps to match travel, plant feet with IK and recover from hits or falls. The host controls animation sampling, rigid-body simulation, collision queries and rendering.

[![CI](https://github.com/Latias94/afterpose/actions/workflows/ci.yml/badge.svg)](https://github.com/Latias94/afterpose/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/afterpose.svg)](https://crates.io/crates/afterpose)
[![docs.rs](https://docs.rs/afterpose/badge.svg)](https://docs.rs/afterpose)
[![Docs & Live Sandbox](https://img.shields.io/badge/docs%20%26%20sandbox-frankorz.com-0891b2.svg)](https://frankorz.com/afterpose/)
[![MSRV: 1.85](https://img.shields.io/badge/MSRV-1.85-orange.svg)](https://frankorz.com/afterpose/reference/crates-and-msrv/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://github.com/Latias94/afterpose/blob/main/README.md#license)

The [Host Engine Integration Guide](https://frankorz.com/afterpose/tutorials/host-engine-integration/) shows how to gather ECS transforms directly, write skinning palettes in each mesh's glTF joint order, rebase a floating origin and feed nearby scene colliders to Spring Bone.

Pairs cleanly with upstream companion [`prepose`](https://github.com/Latias94/prepose) ([crates.io](https://crates.io/crates/prepose) · [docs](https://frankorz.com/prepose/)) for compressed `pclip` sampling, wide-SIMD `AoSoA<8>` blending, and tiered streaming — sharing an ABI-identical 48-byte `Transform` and 0-bit cross-ISA replay parity.

---

## Core Design Pillars

- **Portable math.** The core crates use `glam` 0.34 with optional `libm` and support `no_std` with `alloc`. They preserve the host's SIMD layout without requiring `glam/scalar-math` or nightly `glam/core-simd`.
- **Incremental FK.** Each `BoneId` indexes a depth-first pre-order array. A local edit invalidates one contiguous subtree. A floating-origin shift invalidates every model so the next FK pass rounds consistently from the new root.
- **Rollback.** Keep immutable rig data shared and restore per-character histories in place. Supply ground queries through [`SpatialQuery`](https://github.com/Latias94/afterpose/blob/main/crates/afterpose/src/spatial_query.rs) or replay hits and carrier transforms with `RecordedSpatialQuery`.
- **Allocation checks.** A thread-local counting allocator checks the [tested frame paths](https://github.com/Latias94/afterpose/blob/main/crates/afterpose-tests/tests/zero_alloc.rs) after rig construction and scratch reservation.

---

## Workspace Crates

The minimum supported Rust version (MSRV) is **1.85** for `afterpose` and `afterpose-motion-matching`, **1.88** for `afterpose-baryx`, **1.89** for `afterpose-rapier3d` and the `afterpose-tests` integration suite, and **1.95** for `afterpose-sandbox`. Commands that build the entire workspace include the sandbox and require Rust 1.95 or newer.

| Crate | Description | `no_std` | `forbid(unsafe)` |
|---|---|:---:|:---:|
| [`afterpose`](https://github.com/Latias94/afterpose/tree/main/crates/afterpose) | `Skeleton`, `Pose`, incremental FK and `PosePipeline` with retargeting, inertialization (`Spring` and `DeadBlend`), warping, IK (Two-Bone, Aim, Look-At, FABRIK, Tree-FABRIK and CCD), full-body coupling, node constraints, foot planting, hit reaction, ragdoll recovery, angular velocity limits and spring bones. | Yes (`alloc`) | Yes |
| [`afterpose-motion-matching`](https://github.com/Latias94/afterpose/tree/main/crates/afterpose-motion-matching) | Standalone deterministic Motion Matching: seconds-based `FeatureSchema`, shared multi-DB isotropic `NormalizationSet`, clip-aligned 2-level 64/16 `AabbIndex` with `BlockTransition` and tag bitmasks, exact optimality under negative continuing bias, white-box `CostBreakdown`, spring `TrajectoryPredictor`, and Tier 1 rollback `MatcherState`. | Yes (`alloc`) | Yes |
| [`afterpose-baryx`](https://github.com/Latias94/afterpose/tree/main/crates/afterpose-baryx) | `#![no_std]` [`SpatialQuery`](https://github.com/Latias94/afterpose/blob/main/crates/afterpose/src/spatial_query.rs) and optional `baryx-ragdoll` adapter for [`baryx-3d`](https://crates.io/crates/baryx-3d) `0.8`: zero-alloc linear queries, solid-only defaults with arbitrary borrowed multi-body exclusion slices, inside-ray `project_point` normal recovery, 5-state `ShapeCastStatus` mapping, generation-validated `CarrierId`, `f64-world` large-world origin rebasing (`BaryxSpatialQueryF64`), and opt-in `articulation` & `ragdoll` bridges. | Yes (`alloc`) | Yes |
| [`afterpose-rapier3d`](https://github.com/Latias94/afterpose/tree/main/crates/afterpose-rapier3d) | [`SpatialQuery`](https://github.com/Latias94/afterpose/blob/main/crates/afterpose/src/spatial_query.rs) bridge for [`rapier3d`](https://crates.io/crates/rapier3d) `0.36` with deterministic equal-distance tie-breaking, surface witnesses, and generation-validated `CarrierId` tracking for moving/tilting platforms. | `std` | Yes |
| [`afterpose-baozi`](https://github.com/Latias94/afterpose/tree/main/crates/afterpose-baozi) | Standalone thin bridge for [`baozi`](https://crates.io/crates/baozi) `0.4` scenes and VRM 0.x/1.0 avatars (excluded from root workspace so core crates stay `no_std`, MSRV `1.85`, and asset-format-agnostic): unified DFS `Skeleton`, 55-bone `HumanoidProfile`, VRM 1.0 `SpringRigConfig` with extended sphere/capsule/plane colliders, `NodeConstraintPlan`, and bone/expression `LookAt` mapping (MSRV `1.97`). | `std` | Yes |
| [`afterpose-sandbox`](https://github.com/Latias94/afterpose/tree/main/crates/afterpose-sandbox) | Cross-platform (`Native` + `wasm32-unknown-unknown`) interactive 3D visual debugger built with `wgpu 30`, `winit 0.30`, and `egui 0.38`, featuring 8 interactive scenes, `DebugSink` gizmos, offscreen Retina PNG capture, and `.glb`/`.gltf` skeleton drag-and-drop preview. | `std` | Yes |
| [`afterpose-tests`](https://github.com/Latias94/afterpose/tree/main/crates/afterpose-tests) | Cross-crate tests for the seven-stage pipeline, rollback on a moving Rapier elevator, solver invariants, allocation counts and a million-frame soak. | `std` | Tests only |

`afterpose-rapier3d` streams filtered BVH candidates without heap allocation. Ray and sphere casts against `Ball`, `Capsule` and `HalfSpace` use analytic intersections, including initial penetration. `Cuboid` initial contacts are also analytic. Other paths, including separated sphere sweeps against cuboids, can invoke allocating Parry routines. Custom filters and dispatchers have their own allocation costs.

### Retargeting, warping & hit reaction

- [`afterpose::retarget`](https://frankorz.com/afterpose/solvers/retargeting/) transfers motion across skeletons with different proportions, rest poses and handedness. Share a `RetargetMap` per rig pair and reuse `RetargetScratch` for allocation-free `retarget_pose` calls with optional limb IK.
- [`afterpose::warping`](https://frankorz.com/afterpose/solvers/warping/) adjusts the root to land at a world target, turns the pelvis toward travel and scales stride to match speed. Apply foot locks last.
- [`afterpose::hit_reaction`](https://frankorz.com/afterpose/solvers/hit-reaction-and-ragdoll/) adds localized recoil with rollback history. Capture bone frames from an external ragdoll and blend or inertialize into a get-up clip.

---

## Feature Flags (`afterpose`)

| Feature | Default | Description |
|---|:---:|---|
| `std` | Yes | Uses `std` math backend unless `libm` / `deterministic` is also enabled. |
| `libm` | No | Routes all transcendentals through pure-Rust `libm` (enables `#![no_std]`). |
| `deterministic` | No | Enables `libm` for cross-platform replay under the conditions below. |
| `serde` | No | Serialize and deserialize supported configs and snapshots. Validation depends on the type. |
| `bytemuck` | No | Zero-copy `Pod` / `Zeroable` for 48-byte `#[repr(C, align(16))]` `Transform`. |
| `mint` | No | Interoperability conversions with `mint` math types. |

> **Note:** Either `std` or `libm` (`deterministic`) must be enabled. For `#![no_std]` or cross-platform rollback netcode:
> ```toml
> afterpose = { version = "0.7", default-features = false, features = ["deterministic", "serde"] }
> ```

### Replay and snapshot contracts

For bitwise Tier 1 replay across x86-64, AArch64 and wasm32, enable `deterministic` on the core crates you use. Use identical versions, settings, initial histories, input bits, time steps and stage order. Supply valid finite inputs within each solver's documented domain, including unit rotations. Use normal values or zero for inputs and keep intermediate results finite and free of subnormal values. Use IEEE 754 round-to-nearest, ties-to-even, with gradual underflow, no fast math, no forced FMA contraction and no flush-to-zero or denormals-are-zero modes. The default `std` backend alone makes no cross-platform bitwise guarantee.

Host sampling and live physics are external inputs. Replay identical query results, including moving carrier transforms. Use deterministic IK initialization or restore warm-start data. Keep display springs out of intermediate rollback ticks.

Serde rebuilds `Skeleton` from validated rest data and requires canonical DFS indices. Validation is type-specific. For example, `FootPlantingState` checks its history on import, while `FootPlantingConfig` uses derived deserialization. A decoded config can still be incompatible with a particular rig. Call `config.is_valid_for(&skeleton)` on the decoded `FootPlantingConfig` before using imported foot settings and use the relevant builders for rig-dependent data.

The [steady-stance test](https://github.com/Latias94/afterpose/blob/main/crates/afterpose-tests/tests/full_pipeline.rs) repeats a 60-tick run and checks final and rolling skin hashes against golden values with `deterministic`. It restores the state after 20 ticks and compares the remaining 40 ticks against the Tier 1 reference, including local transform bytes and skin matrix bits. A separate 120-tick run uses clip contact bits to check release and re-lock on both feet.

---

## Single-Frame Pipeline Order

`afterpose` models a clean 2-tier deterministic pipeline separating gameplay-authoritative Tier 1 state (snapshotted on rollback) from visual-only Tier 2 secondary physics (compensated via `SpringRigState::compensate_rollback_shift`):

```text
Upstream Animation (e.g. prepose) / Motion Matching
  │
  ▼  Stage 0  Gather local TRS + Pose root
  ▼  Stage 1  Pose Inertialization (Spring C¹ / DeadBlend) → single FK pass
  ▼  Stage 2  Foot-Planting Probe (read pre-IK pose once for both legs)
  ▼  Stage 3  Pelvis Drop + Full-Body Pre-Pull / Slope Spine Bend
  ▼  Stage 4  Limb IK (Two-Bone Soften, FABRIK / Tree-FABRIK / CCD) + Clavicle Reach
  ▼  Stage 5  Aim / Look-At (Behind-Head Anti-Flip) + Node Constraints (Roll/Aim/Rot)
  ▼  Stage 6  Tier 1 Angular Velocity Limit
  ▼  Stage 7  Tier 2 Spring Bone Physics (display frames only; rollback shift compensated)
  │
  ▼  Finalize rotations & write GPU skinning matrices (`Pose::write_skin_matrices`)
```

---

## Quick Start

Add `afterpose` and `glam` `0.34` to your dependencies so the math types match.

```rust
use afterpose::foot_ik::{FootPlantingConfig, FootPlantingState, LegConfig, step_foot_planting};
use afterpose::inertialize::{InertializerConfig, InertializerState};
use afterpose::pipeline::PosePipeline;
use afterpose::{
    CoordSystem, NoopDebugSink, Pose, RaycastFn, RaycastHit, SkeletonBuilder, Transform,
};
use glam::{Affine3A, Vec3};

// 1. Build a DFS pre-order skeleton once (supports RH/LH and Y-up/Z-up).
let mut builder = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
let root = builder.add_bone(None, Transform::IDENTITY);
let pelvis = builder.add_bone(Some(root), Transform::from_translation(Vec3::Y));
let l_hip = builder.add_bone(Some(pelvis), Transform::from_translation(Vec3::new(-0.13, 0.0, 0.0)));
let l_knee = builder.add_bone(Some(l_hip), Transform::from_translation(Vec3::new(0.0, -0.46, -0.10)));
let l_ankle = builder.add_bone(Some(l_knee), Transform::from_translation(Vec3::new(0.0, -0.46, 0.10)));
let r_hip = builder.add_bone(Some(pelvis), Transform::from_translation(Vec3::new(0.13, 0.0, 0.0)));
let r_knee = builder.add_bone(Some(r_hip), Transform::from_translation(Vec3::new(0.0, -0.46, -0.10)));
let r_ankle = builder.add_bone(Some(r_knee), Transform::from_translation(Vec3::new(0.0, -0.46, 0.10)));
let (skeleton, remap) = builder.build().unwrap();
let id = |b: u16| remap.old_to_new[b as usize];

// 2. Allocate reusable Pose and rollback-ready States once.
let mut pose = Pose::from_rest(&skeleton);
let inert_cfg = InertializerConfig::default();
let mut inert_state = InertializerState::new(&skeleton, inert_cfg.mode);
let foot_cfg = FootPlantingConfig {
    pelvis: id(pelvis),
    legs: [
        LegConfig { hip: id(l_hip), knee: id(l_knee), ankle: id(l_ankle), ..Default::default() },
        LegConfig { hip: id(r_hip), knee: id(r_knee), ankle: id(r_ankle), ..Default::default() },
    ],
    ..Default::default()
};
let mut foot_state = FootPlantingState::default();
let floor = RaycastFn(|origin: Vec3, dir: Vec3, max_dist: f32| {
    let t = -origin.y / dir.y;
    (0.0..=max_dist).contains(&t).then_some(RaycastHit {
        distance: t,
        point: origin + dir * t,
        normal: Vec3::Y,
        carrier_id: None,
    })
});

// 3. Execute a zero-allocation post-processing frame.
let mut frame = PosePipeline::new(&skeleton, &mut pose, 1.0 / 60.0);
frame.gather(Affine3A::IDENTITY, skeleton.rest_locals()).unwrap();
frame.stage(|_, p, dt| inert_state.update(&inert_cfg, p, None, dt));
frame.refresh_models();
frame.stage(|s, p, dt| {
    step_foot_planting(s, p, &foot_cfg, &mut foot_state, &floor, [Some(true); 2], dt, &mut NoopDebugSink)
});
let final_pose = frame.finish();
assert!(final_pose.locals().iter().all(|t| t.is_finite()));
```

---

## Interactive 3D Sandbox (`wgpu` + `egui`)

Press `1`–`8` to switch scenes, `Space` to pause and `R` to reframe. In [Scene 8 · Retargeting](https://frankorz.com/afterpose/sandbox/?scene=retarget), toggle **Limb IK correction** to compare foot contact and hand reach across two rigs. The native debugger supports mouse orbit, pan and zoom, plus `.glb`/`.gltf` drag-and-drop.

```bash
cargo run --release -p afterpose-sandbox
```

Render all 8 scenes offscreen via native GPU (2× Retina PNGs). Use `--scene retarget` for Scene 8 alone.

```bash
cargo run --release -p afterpose-sandbox -- \
  --screenshot ./screenshots --scene all --width 1440 --height 900 --frames 90
```

Verify WebAssembly (`wasm32-unknown-unknown`) build:

```bash
cargo check -p afterpose-sandbox --target wasm32-unknown-unknown
```

---

## Benchmarks & Stress Testing

Criterion microbenchmarks and the 10,000-frame adversarial stability test live in [`crates/afterpose-tests`](https://github.com/Latias94/afterpose/tree/main/crates/afterpose-tests). The [v0.2 stress results](https://frankorz.com/afterpose/benchmarks/benchmarks/) cover the layered crowd, Motion Matching, cross-ISA replay and the million-frame soak.

```bash
# Run 64-bone solver & 100-character crowd benchmarks (deterministic / libm backend)
cargo bench -p afterpose-tests --bench solvers_bench

# Run 10k -> 200k frame x 27D Motion Matching AABB vs brute-force scaling benchmarks
cargo bench -p afterpose-tests --bench motion_matching_bench

# Compare against the host `std` math backend
cargo bench -p afterpose-tests --no-default-features --bench solvers_bench

# Run the 10,000-frame adversarial stability torture test (teleports, extreme dt, mirror scale, cliff drops)
cargo nextest run -p afterpose-tests --test stress_stability --release
```

Reference single-threaded medians measured on Apple Silicon (`arm64`, `--release`, Criterion `0.8`):

| Benchmark | `std` | `deterministic` (`libm`) | Notes |
|---|---:|---:|---|
| `fk/refresh_all_64` | 342 ns | 343 ns | Full 64-bone humanoid FK |
| `fk/refresh_subtree_arm_6` | 29.1 ns | 29.1 ns | **11.8x faster** via Nested Set dirty-bitmap partial FK |
| `inertialize/spring_64` | 1.92 µs | 1.90 µs | 64-bone C¹ SO(3) spring inertializer |
| `inertialize/dead_blend_64` | 4.91 µs | 4.85 µs | 64-bone DeadBlend inertializer (multi-turn unwrap) |
| `ik/two_bone` | 574 ns | 567 ns | Analytical Two-Bone with C¹ soften + trial FK guard |
| `ik/look_at` | 213 ns | 219 ns | Damped yaw/pitch + rear-meridian hysteresis anti-flip |
| `ik/node_constraints_4` | 89.8 ns | 101 ns | 4 topologically sorted Roll/Rotation constraints |
| `ik/ccd_6_seg_limited` | 11.24 µs | 11.43 µs | 6-segment constrained chain (10 iters max) |
| `ik/fabrik_6_seg_limited` | 23.83 µs | 24.75 µs | 6-segment constrained FABRIK (10 iters max) |
| `ik/tree_fabrik_dual_arms` | 78.10 µs | 81.09 µs | Dual-arm Tree FABRIK with shared base + limits |
| `foot_ik/analytic_slope` | 1.75 µs | 1.74 µs | Bipedal Foot-Planting + FootLock on 20° slope |
| `foot_ik/rapier3d_slope` | 2.90 µs | 2.88 µs | Same with live `rapier3d` BVH + carrier tracking |
| `spring_bone/hair_16_nodes_4_colliders` | 14.27 µs | 14.17 µs | 4 hair strands, 4 colliders, procedural wind |
| `spring_bone/hair_cape_32_nodes_8_colliders_xpbd` | 29.91 µs | 29.68 µs | 32 nodes, 8 colliders, lateral XPBD cloth constraints |
| `pipeline/single_char_full_7_stage_64_bones` | 23.09 µs | 22.56 µs | Animated walk and gaze, transitions every 30 frames, 64 skinning matrices |
| `pipeline/crowd_100_chars_full_7_stage_64_bones` | 2.31 ms | 2.29 ms | 100 characters with staggered transitions on one core (~13.8% of a 60 fps frame) |
| `motion_matching_27d/aabb_exact/10000` | 6.11 µs | 5.87 µs | vs 80.4 µs early-exit brute-force (**13.7x** speedup) |
| `motion_matching_27d/aabb_exact/100000` | 16.94 µs | 17.00 µs | vs 674 µs early-exit brute-force (**39.6x** speedup) |
| `motion_matching_27d/aabb_exact/200000` | 31.60 µs | 31.27 µs | vs 1.38 ms early-exit brute-force (**44.1x** speedup) |
| `trajectory_advance_and_predict_4_horizons` | 359 ns | 375 ns | Critically damped spring predictor (4 horizons) |

---

## Verification & Quality Gates

The [solver invariant tests](https://github.com/Latias94/afterpose/blob/main/crates/afterpose-tests/tests/solver_invariants.rs) check reach, joint limits, contact anchors, retargeting and search against independent references. The [stateful soak suite](https://github.com/Latias94/afterpose/blob/main/crates/afterpose-tests/tests/stateful_soak.rs) exercises rollback and variable frame timing. Its opt-in `soak_one_million_frames` checks bounded energy and zero allocations during playback. The standalone [`fuzz/` harness](https://github.com/Latias94/afterpose/tree/main/fuzz) drives the stateful pipeline with generated inputs.

```bash
cargo nextest run --locked -p afterpose-tests --test solver_invariants --test stateful_soak
cargo nextest run --locked -p afterpose-tests --release --test stateful_soak --run-ignored only soak_one_million_frames
```

Run the workspace checks before submitting changes.

```bash
# 1. Mechanical determinism & hygiene gate (core crates)
python3 scripts/check_determinism_hygiene.py

# 2. Formatting, strict Clippy, and Rustdoc warnings
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features

# 3. Full unit, doc, rollback, and zero-allocation test suite
cargo nextest run --workspace --all-features
cargo test --doc --workspace --all-features

# 4. Isolated #![no_std] + deterministic + WASM (scalar & simd128) checks
cargo check -p afterpose --no-default-features --features deterministic
cargo check -p afterpose-motion-matching --no-default-features --features deterministic
cargo check -p afterpose --target wasm32-unknown-unknown --no-default-features --features deterministic,serde
cargo check -p afterpose-motion-matching --target wasm32-unknown-unknown --no-default-features --features deterministic,serde
RUSTFLAGS="-C target-feature=+simd128" cargo check -p afterpose --target wasm32-unknown-unknown --no-default-features --features deterministic
RUSTFLAGS="-C target-feature=+simd128" cargo check -p afterpose-motion-matching --target wasm32-unknown-unknown --no-default-features --features deterministic
```

---

## Architecture & Acknowledgments

`afterpose` is a clean-room pure Rust design inspired by mathematical formulations and public specifications from the open-source animation community, including:
- [**ozz-animation**](https://github.com/guillaumeblanc/ozz-animation) (MIT) — analytical two-bone softening & aim IK math
- [**Daniel Holden's Motion Matching & Inertialization**](https://github.com/orangeduck/Motion-Matching) (MIT) and [**Dead Blending**](https://theorangeduck.com/page/dead-blending) — exact critically damped springs, inertialization, dead blending, and AABB pose search
- [**VRM 1.0 Specifications**](https://github.com/vrm-c/vrm-specification) (`VRMC_springBone-1.0`, `VRMC_node_constraint-1.0`, MIT) and [**KawaiiPhysics**](https://github.com/pafuhana1213/KawaiiPhysics) (MIT) — center-space inertia, analytical colliders, and bone-length constraints
- [**Godot 4 Skeleton Modifiers**](https://github.com/godotengine/godot) (MIT) — modifier stack ergonomics, multi-axis DCC bone conventions, and constrained chain IK
- [**XPBD**](https://matthias-research.github.io/pages/publications/XPBD.pdf) (Macklin, Müller & Chentanez, 2016) — compliance-based lateral cloth/cape distance constraints in Spring Bone

---

## License

Dual-licensed under either of:

- [Apache License, Version 2.0](https://github.com/Latias94/afterpose/blob/main/LICENSE-APACHE)
- [MIT license](https://github.com/Latias94/afterpose/blob/main/LICENSE-MIT)

at your option.
