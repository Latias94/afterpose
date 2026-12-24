//! Fixed-step secondary motion for hair, accessories and cloth.
//!
//! Build a [`SpringRigConfig`] once, then keep one [`SpringRigState`] per character.
//! Pass a fresh upstream animation pose to [`step_spring_bones`] each display frame.
//! Use [`step_spring_bones_for_frame`] when multiple passes may visit one display frame.
//! Node indices in a chain are local to that chain. State concatenates chains in build order.
//!
//! The [configuration](config) selects a world, character-root or center-bone frame.
//! The [solver] projects segment lengths, angular bounds, [contacts](collider) and
//! optional XPBD links after integration. [Wind](wind) is supplied in world axes.
//! Pass borrowed [`ExternalSpringCollider`]s through [`ExternalForceInput::external_colliders`]
//! for contacts that change each frame without rebuilding the rig.
//! Skip this Tier 2 pass during intermediate rollback ticks.
//!
//! # Drive a single strand
//!
//! ```
//! use afterpose::{BoneId, CoordSystem, NoopDebugSink, Pose, SkeletonBuilder, Transform};
//! use afterpose::spring_bone::*;
//! use glam::Vec3;
//!
//! let mut bones = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
//! bones.add_bone(None, Transform::IDENTITY);
//! let (skeleton, _) = bones.build().unwrap();
//! let mut builder = SpringRigBuilder::new(&skeleton);
//! let mut strand = SpringChainConfig::new([
//!     SpringNodeConfig::new(BoneId(0), None, Vec3::NEG_Y),
//! ]);
//! strand.dummy_tip_length = 0.2;
//! builder.add_chain(strand);
//! let rig = builder.build().unwrap();
//! let mut state = SpringRigState::new(&rig);
//! let mut pose = Pose::from_rest(&skeleton);
//! let forces = ExternalForceInput { constant_wind: Vec3::X, ..Default::default() };
//! step_spring_bones(&skeleton, &mut pose, &rig, &mut state, &forces,
//!                   1.0 / 60.0, &mut NoopDebugSink);
//! ```

pub mod collider;
pub mod config;
pub mod solver;
pub mod wind;

pub use collider::*;
pub use config::*;
pub use solver::*;
pub use wind::*;
