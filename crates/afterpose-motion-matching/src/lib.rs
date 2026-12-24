//! Select animation frames by motion similarity and predict future movement for a
//! character controller. Databases are immutable and can be shared across players.
//!
//! # From clips to a match
//!
//! 1. Pack each frame in [`FeatureSchema`] order. Trajectory horizons are in seconds,
//!    so a half-second request has the same meaning at 30 Hz and 60 Hz.
//! 2. Fit [`NormalizationSet::compute_many`] over all databases that compete for the same
//!    query. Pass a clone to each [`MotionDatabaseBuilder::with_normalization`]. One scale
//!    per channel preserves the relative lengths of its vector components.
//! 3. Build a [`MotionDatabase`]. Its [`AabbIndex`] groups up to 64 frames per parent and
//!    16 per leaf without crossing clip boundaries. Entry masks and tags reject entire
//!    blocks before distance evaluation.
//! 4. Use [`TrajectoryPredictorState::predict_into`] to sample future world positions and
//!    headings. [`TrajectoryPoint::root_local`] converts each to `(right, forward)` pairs.
//! 5. Call [`try_step_matcher`] with raw features. Read [`MatcherState::current_frame`]
//!    on every tick, including those between searches. Use [`MatchEvent::transitioned`]
//!    to trigger a clip transition in the animation system.
//!
//! [`search_aabb`] scores eligible continuation **before** pruning. Even a negative
//! continuation bias leaves the remaining external costs nonnegative. The same ordered
//! `f64` distance sum and lowest-index tie break as [`search_exact_bruteforce`] preserve
//! exact selection. [`CostBreakdown`] reports rounded contributions for debugging.
//!
//! # Predict and select a frame
//!
//! A forward speed of one meter per second predicts half a meter of travel at 0.5 s.
//! The middle row of this three-frame clip matches that prediction.
//!
//! ```
//! use afterpose_motion_matching::*;
//! use glam::{Quat, Vec3};
//!
//! let schema = FeatureSchema::new([FeatureChannel {
//!     name_id: 1,
//!     kind: FeatureChannelKind::TrajectoryPosition { horizon_sec: 0.5 },
//!     weight: 1.0,
//! }])?;
//! let mut builder = MotionDatabaseBuilder::new(schema);
//! builder.add_clip(30.0, true, &[0.0, 0.0, 0.0, 0.5, 0.0, 1.0], &[])?;
//! let db = builder.build()?;
//!
//! let prediction = TrajectoryPredictorConfig {
//!     coord: Default::default(), position_halflife: 0.0, rotation_halflife: 0.1,
//!     horizons_sec: Box::new([0.5]),
//! };
//! let root = TrajectoryPredictorState::default();
//! let mut future = [TrajectoryPoint::default()];
//! root.predict_into(&prediction, Vec3::NEG_Z, Quat::IDENTITY, &mut future);
//! let (position, _) = future[0].root_local(&root, prediction.coord);
//!
//! let mut scratch = SearchScratch::new(db.schema());
//! let config = MatcherConfig::default();
//! let mut state = MatcherState::try_new(&config)?;
//! let query = SearchQuery::new(&position);
//! let hit = try_step_matcher(&db, &config, &mut state, &query, 0.0, &mut scratch)?.unwrap();
//! assert_eq!(hit.frame, 1);
//! assert_eq!(hit.breakdown.channel_costs, &[0.0]);
//! # Ok::<(), MotionError>(())
//! ```
//!
//! # Tier 1 rollback
//!
//! Save [`MatcherState`] and [`TrajectoryPredictorState`] at the same tick. Restore the
//! fractional frame time, cooldown history and [`RotationBranch`] together, then replay
//! with identical clip data, configuration and controller inputs. Allocate one
//! [`SearchScratch`] per concurrent search. Its contents need no snapshot.
//!
//! # Feature flags
//!
//! This `#![no_std]` crate needs `alloc` and a math backend supplied through `afterpose`.
//!
//! | Feature | Effect |
//! | --- | --- |
//! | `std` (default) | Enable platform math in `afterpose` and `glam`. |
//! | `libm` | Select portable software math, including when `std` is also enabled. |
//! | `deterministic` | Enable `libm` and `afterpose/deterministic` for cross-ISA replay. |
//! | `serde` | Persist schemas, fitted statistics, databases and playback snapshots. Loading a database rebuilds the index. |

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;

pub mod aabb;
pub mod database;
#[doc(alias = "motion-matching")]
pub mod matcher;
pub mod schema;
#[doc(alias = "TrajectoryPredictor")]
pub mod trajectory;

pub use aabb::{
    AabbIndex, CostBreakdown, LR_BLOCK_SIZE, SM_BLOCK_SIZE, SearchQuery, SearchResult,
    SearchScratch, search_aabb, search_exact_bruteforce,
};
pub use database::{
    ClipRange, FramePoseStore, MotionDatabase, MotionDatabaseBuilder, MotionFrameMeta,
};
pub use matcher::{MatchEvent, MatcherConfig, MatcherState, step_matcher, try_step_matcher};
pub use schema::{FeatureChannel, FeatureChannelKind, FeatureSchema, NormalizationSet};
pub use trajectory::{
    RotationBranch, TrajectoryPoint, TrajectoryPredictorConfig, TrajectoryPredictorState,
};

/// Validation errors for imported features, clip data and snapshots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MotionError {
    /// Empty layout, invalid bone sentinel, horizon or channel weight.
    InvalidSchema,
    /// Feature rows or scratch buffers do not match the schema width.
    InvalidDimensions,
    /// A raw or converted feature is NaN or infinite.
    NonFiniteFeature,
    /// Offsets or channel scales cannot represent the requested metric.
    InvalidNormalization,
    /// Empty or inconsistent frame range, or a nonpositive or non-finite rate.
    InvalidClip,
    /// Frame tags, transition mask or clip indices disagree with clip boundaries.
    InvalidMetadata,
    /// Invalid pose layout, non-finite motion data, non-unit rotation or missing referenced bone.
    InvalidPoseStore,
    /// Playback history is invalid for the database, configuration or destination buffer.
    InvalidState,
    /// Timing, cost policy or cooldown capacity is outside the supported range.
    InvalidConfig,
    /// Invalid step duration, search cost adjustment or channel override.
    InvalidQuery,
    /// The matcher could not reserve its cooldown ring.
    AllocationFailed,
}

impl core::fmt::Display for MotionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::InvalidSchema => "invalid feature schema or channel weight",
            Self::InvalidDimensions => "feature dimensions do not match the schema",
            Self::NonFiniteFeature => "feature value is not finite",
            Self::InvalidNormalization => "invalid normalization offsets or inverse scales",
            Self::InvalidClip => "invalid clip range or sample rate",
            Self::InvalidMetadata => "frame metadata does not match the clips",
            Self::InvalidPoseStore => "pose storage does not match the frames or skeleton",
            Self::InvalidState => "invalid or incompatible motion state",
            Self::InvalidConfig => "invalid motion matching configuration",
            Self::InvalidQuery => "invalid motion search query or time step",
            Self::AllocationFailed => "could not allocate motion matching buffers",
        })
    }
}

impl core::error::Error for MotionError {}

#[cfg(test)]
fn scalar_schema() -> FeatureSchema {
    FeatureSchema::new([FeatureChannel {
        name_id: 0,
        kind: FeatureChannelKind::CustomScalar,
        weight: 1.0,
    }])
    .unwrap()
}

/// Narrow a finite intermediate only at the public f32 storage boundary.
fn finite_f32(x: f64) -> f32 {
    schema::flush_subnormal(x.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32)
}

#[test]
fn readable_motion_error() {
    assert_eq!(
        alloc::format!("{}", MotionError::InvalidClip),
        "invalid clip range or sample rate"
    );
}
