//! Skeletal pose processing between animation sampling and skinning, independent of the
//! host engine, asset format and physics backend.
//!
//! [Documentation](https://frankorz.com/afterpose/) ·
//! [Live WASM sandbox](https://frankorz.com/afterpose/sandbox/) ·
//! [Complete frame example](pipeline)
//!
//! Build a [`Skeleton`] once, share it across instances and give each character a [`Pose`].
//! Bones use compact [`BoneId`]s in depth-first pre-order. A local edit invalidates a
//! contiguous range of model transforms, so a solver can refresh just the path it reads.
//!
//! # Quick start
//!
//! Use the builder's remap even when the importer happens to emit parents first.
//! Here the child inherits a one-meter movement of its parent.
//!
//! ```
//! use afterpose::{CoordSystem, Pose, SkeletonBuilder, SkeletonRemap, Transform};
//! use glam::Vec3;
//!
//! let mut builder = SkeletonBuilder::new(CoordSystem::default());
//! let root = builder.add_bone(None, Transform::IDENTITY);
//! let tip = builder.add_bone(Some(root), Transform::from_translation(Vec3::Y));
//! let (rig, remap): (_, SkeletonRemap) = builder.build()?;
//! let mut pose = Pose::from_rest(&rig);
//! pose.set_local_translation(&rig, remap.old_to_new[root as usize], Vec3::X);
//! let model = pose.model_lazy(&rig, remap.old_to_new[tip as usize]);
//! assert_eq!(Vec3::from(model.translation), Vec3::X + Vec3::Y);
//! # Ok::<(), afterpose::SkeletonError>(())
//! ```
//!
//! # Seven stages in one frame
//!
//! Gather fresh parent-relative translation, rotation and scale (TRS) before the seven
//! stages. [`pipeline::PosePipeline`] passes the same pose and time step to each stage.
//! You choose the stages and when to refresh forward kinematics (FK).
//!
//! ```text
//!         Animation samples + character root
//!                        │ gather
//! ┌──────────────────────▼──────────────────────────────────┐
//! │ Tier 1 · simulation and rollback ticks                  │
//! │ 1  Inertialize local samples → refresh FK               │
//! │ 2  Probe both feet against the same pre-IK pose         │
//! │ 3  Shift the pelvis and bend the torso for reach        │
//! │ 4  Solve legs, clavicles and arm chains                 │
//! │ 5  Apply aim, gaze and ordered node constraints         │
//! │ 6  Limit joint angular speed → save simulation state    │
//! └──────────────────────┬──────────────────────────────────┘
//!                        │ display frames only
//! ┌──────────────────────▼──────────────────────────────────┐
//! │ Tier 2 · presentation                                   │
//! │ 7  Advance Spring Bone and write secondary motion       │
//! └──────────────────────┬──────────────────────────────────┘
//!                        ▼
//!         Finalize rotations → scatter locals or skin
//! ```
//!
//! Model transforms include [`Pose::root`]. Set it to the character's world transform
//! when feeding world-space IK goals or physics hits. Use meters consistently for lengths,
//! seconds for time, radians for angles and unit quaternions for rotations.
//!
//! # Module guide
//!
//! | Module | Role | Tier |
//! | --- | --- | --- |
//! | [`skeleton`] | Validate topology, remap imported indices and define axes | Both, shared |
//! | [`pose`] | Store local TRS, cache FK and write skinning matrices | Both, per frame |
//! | [`retarget`] | Transfer model-space motion and IK goals between rigs | 1 |
//! | [`pipeline`] | Gather, order modifiers and finalize a frame | Both |
//! | [`inertialize`] | Preserve motion across clip changes | 1 |
//! | [`warping`] | Align locomotion heading, stride and traversal endpoints | 1 |
//! | [`hit_reaction`] | Recoil from impacts and recover from ragdoll poses | 1 |
//! | [`spatial_query`] | Supply or replay ground hits and carrier transforms | 1, input |
//! | [`foot_ik`] | Probe support and preserve planted feet | 1 |
//! | [`ik`] | Couple torso and limbs, solve reach, aim and gaze | 1 |
//! | [`constraint`] | Schedule rest-relative roll, aim and rotation dependencies | 1 |
//! | [`angular_limit`] | Cap local angular speed across ticks | 1 |
//! | [`spring_bone`] | Simulate hair, clothing and accessories at fixed intervals | 2 |
//! | [`limits`] | Project directions and rotations into joint bounds | Both |
//! | [`spring_damper`] | Smooth scalar, vector and rotation signals | Both |
//! | [`math`] | Route sensitive vector, quaternion and scalar operations | Both |
//! | [`debug`] | Send solver geometry to a host renderer | Both, output only |
//!
//! # Determinism and `no_std`
//!
//! For **Tier 1**, restore mutable solver histories together, then replay identical samples,
//! configuration, time steps and [`SpatialQuery`] results in the same order. Keep a
//! [`RecordedSpatialQuery`] per tick if the physics world cannot be rewound. For iterative
//! IK, use [`ik::ChainIkInitMode::Deterministic`] or also restore the warm-start rotations.
//!
//! Keep **Tier 2** out of intermediate replay ticks. After correcting the character, call
//! [`spring_bone::SpringRigState::compensate_rollback_shift`] before the next display step.
//! Keep the display pose separate from the next tick's animation inputs.
//!
//! The crate uses `#![no_std]` with `alloc`. Supply an allocator and enable at least one
//! math backend. For cross-ISA replay on x86-64, AArch64 and wasm32, disable defaults
//! and enable `deterministic`. This controls the crate's math, leaving animation sampling,
//! physics and other host inputs under the caller's control.
//!
//! # Feature flags
//!
//! | Feature | Effect |
//! | --- | --- |
//! | `std` (default) | Enable `glam/std` and use platform math unless `libm` is active. |
//! | `libm` | Route transcendental functions through `libm` and enable `glam/nostd-libm`. |
//! | `deterministic` | Enable `libm` for bit-reproducible math across the supported targets. |
//! | `serde` | Serialize supported configurations and snapshots. Rebuild validated rig data on import. |
//! | `bytemuck` | Derive `Pod` and `Zeroable` for [`Transform`] and enable `glam` interop. |
//! | `mint` | Enable `glam` conversions to and from `mint` 0.5 types. |
//!
//! Cargo unifies dependency features across the application. Enabling `glam/scalar-math`
//! could change SIMD layout for the renderer, and `glam/core-simd` would require nightly.
//! This crate enables neither. [`math`] fixes operation order locally and `libm` takes
//! precedence when both backends are enabled.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;

#[cfg(not(any(feature = "std", feature = "libm")))]
compile_error!(
    "afterpose requires either the `std` feature or the `libm` / `deterministic` feature to be enabled."
);

#[doc(alias = "angular-velocity")]
pub mod angular_limit;
#[doc(alias = "vrm")]
#[doc(alias = "VRMC_node_constraint")]
pub mod constraint;
pub mod debug;
#[doc(alias = "foot-planting")]
pub mod foot_ik;
#[doc(alias = "ragdoll")]
#[doc(alias = "physical-animation")]
pub mod hit_reaction;
#[doc(alias = "inverse-kinematics")]
pub mod ik;
#[doc(alias = "inertialization")]
#[doc(alias = "dead-blend")]
pub mod inertialize;
#[doc(alias = "kawaii")]
pub mod limits;
pub mod math;
#[doc(alias = "rollback")]
pub mod pipeline;
#[doc(alias = "fk")]
pub mod pose;
pub mod retarget;
pub mod skeleton;
#[doc(alias = "raycast")]
pub mod spatial_query;
#[doc(alias = "spring-bone")]
#[doc(alias = "vrm")]
#[doc(alias = "kawaii")]
#[doc(alias = "xpbd")]
pub mod spring_bone;
pub mod spring_damper;
#[doc(alias = "stride-warping")]
#[doc(alias = "orientation-warping")]
#[doc(alias = "motion-warping")]
pub mod warping;

pub use debug::{DebugSink, NoopDebugSink};
pub use limits::{JointLimit, SwingLimit};
pub use pose::{JointVelocity, Pose, PoseError, SolverScratch, Transform};
pub use retarget::{
    HumanoidBone, HumanoidProfile, RetargetConfig, RetargetError, RetargetMap, RetargetScratch,
    retarget_pose,
};
pub use skeleton::{
    BoneAxis, BoneDirection, BoneId, CoordSystem, Handedness, Radians, RigValidationIssue,
    RigValidator, Skeleton, SkeletonBuilder, SkeletonError, SkeletonNames, SkeletonRemap,
};
pub use spatial_query::{
    CarrierId, RaycastFn, RaycastHit, RecordedQueryCursor, RecordedSpatialQuery, SpatialQuery,
    SphereCastResult,
};
