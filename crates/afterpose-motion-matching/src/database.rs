//! Immutable, densely packed frame data. All ranges are half-open.
//!
//! Append one clip at a time to [`MotionDatabaseBuilder`]. Each raw row follows the
//! same [`FeatureSchema`], even when adjacent clips use different sample rates. Keep
//! [`FramePoseStore`] optional when a host animation system already owns the samples.
//!
//! The frame returned by a search is a global index. Subtract [`ClipRange::start`]
//! and divide by [`ClipRange::sample_rate`] to obtain the time in seconds within a clip.

use crate::{AabbIndex, FeatureChannelKind, FeatureSchema, MotionError, NormalizationSet};
use afterpose::{
    JointVelocity, Transform,
    math::{abs, quat_length_sq},
};
use alloc::{boxed::Box, vec::Vec};

/// Contiguous half-open interval of frames sharing a playback rate and looping policy.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "ClipRangeDto"))]
pub struct ClipRange {
    /// Global index of the first frame in the clip.
    pub start: u32,
    /// Exclusive end index, one past the last frame.
    pub stop: u32,
    /// Positive, normal sampling frequency in Hz.
    pub sample_rate: f32,
    /// Wrap playback to `start` at the end and allow transitions into the clip tail.
    pub looping: bool,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ClipRangeDto {
    start: u32,
    stop: u32,
    sample_rate: f32,
    looping: bool,
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
impl TryFrom<ClipRangeDto> for ClipRange {
    type Error = MotionError;
    fn try_from(dto: ClipRangeDto) -> Result<Self, Self::Error> {
        Self::new(dto.start, dto.stop, dto.sample_rate, dto.looping)
    }
}

impl ClipRange {
    /// Validate `[start, stop)` and its sampling frequency. Empty or reversed ranges and invalid
    /// rates return [`MotionError::InvalidClip`].
    pub fn new(
        start: u32,
        stop: u32,
        sample_rate: f32,
        looping: bool,
    ) -> Result<Self, MotionError> {
        if start >= stop || !sample_rate.is_normal() || sample_rate <= 0.0 {
            return Err(MotionError::InvalidClip);
        }
        Ok(Self {
            start,
            stop,
            sample_rate,
            looping,
        })
    }
}

/// Per-frame membership and entry policy, independent of feature costs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MotionFrameMeta {
    /// Zero-based clip index in insertion order.
    pub clip_index: u32,
    /// Application-defined bit set matched against required and forbidden query bits.
    pub tags: u64,
    /// Only natural playback may enter this frame.
    pub block_transition: bool,
}

/// Optional import data. Transforms and velocities are in frame-major DFS order.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct FramePoseStore {
    /// Number of DFS-ordered bones in each frame, from 1 through 65,534.
    pub bone_count: usize,
    /// Parent-relative transforms with finite components, unit rotations and zero padding.
    pub transforms: Box<[Transform]>,
    /// Optional parent-frame linear and angular rates (m/s and rad/s) matching `transforms`.
    pub velocities: Option<Box<[JointVelocity]>>,
    /// Optional application-defined contact mask, one byte per frame.
    pub contacts: Option<Box<[u8]>>,
}

impl FramePoseStore {
    /// Check dimensions, finite components, zero padding and unit rotations (squared norm within
    /// `1e-4` of one). Returns [`MotionError::InvalidPoseStore`] on any mismatch.
    pub fn validate(&self, frames: usize) -> Result<(), MotionError> {
        if !(1..u16::MAX as usize).contains(&self.bone_count)
            || frames.checked_mul(self.bone_count) != Some(self.transforms.len())
            || self.transforms.iter().any(|t| {
                !t.is_finite()
                    || t._pad0 != 0.0
                    || t._pad1 != 0.0
                    || abs(quat_length_sq(t.rotation) - 1.0) > 1e-4
            })
            || self.velocities.as_ref().is_some_and(|v| {
                v.len() != self.transforms.len()
                    || v.iter()
                        .any(|j| !j.linear.is_finite() || !j.angular.is_finite())
            })
            || self.contacts.as_ref().is_some_and(|c| c.len() != frames)
        {
            return Err(MotionError::InvalidPoseStore);
        }
        Ok(())
    }

    fn row<T>(&self, data: &[T], frame: u32) -> Option<core::ops::Range<usize>> {
        if self.bone_count == 0 || frame as usize >= data.len() / self.bone_count {
            return None;
        }
        let start = frame as usize * self.bone_count;
        Some(start..start + self.bone_count)
    }

    /// Borrow one complete row of local transforms, or `None` for a missing frame.
    pub fn pose(&self, frame: u32) -> Option<&[Transform]> {
        Some(&self.transforms[self.row(&self.transforms, frame)?])
    }
    /// Borrow one velocity row, or `None` if absent or out of range.
    pub fn velocities(&self, frame: u32) -> Option<&[JointVelocity]> {
        let data = self.velocities.as_ref()?;
        Some(&data[self.row(data, frame)?])
    }
    /// Contact mask for a global frame, or `None` if absent or out of range.
    pub fn contacts(&self, frame: u32) -> Option<u8> {
        self.contacts.as_ref()?.get(frame as usize).copied()
    }
}

/// The serialized image deliberately omits all derived bounds and block masks.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
struct DatabaseData {
    normalization: NormalizationSet,
    features: Box<[f32]>,
    tags: Box<[u64]>,
    block_transition: Box<[u64]>,
    clip_ranges: Box<[ClipRange]>,
    poses: Option<FramePoseStore>,
}

/// Immutable normalized clips and their search index. Share across players and allocate separate
/// [`crate::SearchScratch`] buffers for simultaneous queries.
#[derive(Clone, Debug, PartialEq)]
pub struct MotionDatabase {
    data: DatabaseData,
    index: AabbIndex,
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
impl serde::Serialize for MotionDatabase {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.data.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
impl<'de> serde::Deserialize<'de> for MotionDatabase {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::try_from(DatabaseData::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

impl TryFrom<DatabaseData> for MotionDatabase {
    type Error = MotionError;
    fn try_from(mut data: DatabaseData) -> Result<Self, Self::Error> {
        let frames = data.tags.len();
        let dims = data.normalization.schema().total_dims();
        if frames == 0 || frames.checked_mul(dims) != Some(data.features.len()) {
            return Err(MotionError::InvalidDimensions);
        }
        let mut stop = 0;
        for clip in &data.clip_ranges {
            if clip.start != stop {
                return Err(MotionError::InvalidClip);
            }
            ClipRange::new(clip.start, clip.stop, clip.sample_rate, clip.looping)?;
            stop = clip.stop;
        }
        if stop as usize != frames {
            return Err(MotionError::InvalidClip);
        }
        if data.block_transition.len() != frames.div_ceil(64)
            || (frames % 64 != 0 && data.block_transition[frames / 64] >> (frames % 64) != 0)
        {
            return Err(MotionError::InvalidMetadata);
        }
        let scales = data.normalization.inv_scales();
        for row in data.features.chunks_exact_mut(dims) {
            for (x, &s) in row.iter_mut().zip(scales) {
                if x.is_subnormal() {
                    *x = 0.0;
                }
                if !x.is_finite() {
                    return Err(MotionError::NonFiniteFeature);
                }
                if s == 0.0 && *x != 0.0 {
                    return Err(MotionError::InvalidNormalization);
                }
            }
        }
        if let Some(poses) = &data.poses {
            poses.validate(frames)?;
            for channel in data.normalization.schema().channels() {
                if let FeatureChannelKind::FootPosition { bone }
                | FeatureChannelKind::FootVelocity { bone }
                | FeatureChannelKind::HipVelocity { bone } = channel.kind
                {
                    if bone.index() >= poses.bone_count {
                        return Err(MotionError::InvalidPoseStore);
                    }
                }
            }
        }
        let index = AabbIndex::build(
            &data.clip_ranges,
            dims,
            &data.features,
            &data.tags,
            &data.block_transition,
        );
        Ok(Self { data, index })
    }
}

impl MotionDatabase {
    /// Channel layout for raw queries and stored rows.
    pub fn schema(&self) -> &FeatureSchema {
        self.data.normalization.schema()
    }
    /// Fitted metric used to put incoming queries in the database's feature space.
    pub fn normalization(&self) -> &NormalizationSet {
        &self.data.normalization
    }
    /// Number of rows across all clips, also the exclusive frame-index bound.
    pub fn num_frames(&self) -> u32 {
        self.data.tags.len() as u32
    }
    /// Flat frame-major **normalized** features, with schema weights already applied.
    pub fn features(&self) -> &[f32] {
        &self.data.features
    }
    /// Borrow the normalized row for a global frame, or `None` outside the database.
    pub fn frame_features(&self, frame: u32) -> Option<&[f32]> {
        if frame >= self.num_frames() {
            return None;
        }
        let dims = self.schema().total_dims();
        let start = frame as usize * dims;
        Some(&self.features()[start..start + dims])
    }
    /// Adjacent, non-overlapping clip ranges in insertion order.
    pub fn clip_ranges(&self) -> &[ClipRange] {
        &self.data.clip_ranges
    }
    /// Optional per-frame animation samples for direct pose playback.
    pub fn pose_store(&self) -> Option<&FramePoseStore> {
        self.data.poses.as_ref()
    }
    /// Clip-aligned bounds and entry masks rebuilt on import or deserialization.
    pub fn index(&self) -> &AabbIndex {
        &self.index
    }
    /// One application-defined tag mask per global frame.
    pub fn tags(&self) -> &[u64] {
        &self.data.tags
    }

    pub(crate) fn clip_index(&self, frame: u32) -> u32 {
        debug_assert!(frame < self.num_frames());
        self.clip_ranges().partition_point(|c| c.stop <= frame) as u32
    }

    /// Recover clip membership, tags and transition policy, or `None` outside the database.
    pub fn frame_meta(&self, frame: u32) -> Option<MotionFrameMeta> {
        let tags = *self.tags().get(frame as usize)?;
        let clip_index = self.clip_index(frame);
        let block_transition = blocked(&self.data.block_transition, frame);
        Some(MotionFrameMeta {
            clip_index,
            tags,
            block_transition,
        })
    }
}

pub(crate) fn blocked(bits: &[u64], frame: u32) -> bool {
    bits[frame as usize / 64] & (1 << (frame % 64)) != 0
}

/// Collect raw clips and optionally their animation samples before building a shared index.
#[derive(Debug)]
pub struct MotionDatabaseBuilder {
    schema: FeatureSchema,
    normalization: Option<NormalizationSet>,
    raw: Vec<f32>,
    tags: Vec<u64>,
    block_transition: Vec<u64>,
    clips: Vec<ClipRange>,
    poses: Option<FramePoseStore>,
}

impl MotionDatabaseBuilder {
    /// Start a database that fits normalization to all appended clips at build time.
    pub fn new(schema: FeatureSchema) -> Self {
        Self {
            schema,
            normalization: None,
            raw: Vec::new(),
            tags: Vec::new(),
            block_transition: Vec::new(),
            clips: Vec::new(),
            poses: None,
        }
    }

    /// Reuse a fitted metric and its schema so scores remain comparable across databases.
    pub fn with_normalization(set: NormalizationSet) -> Self {
        let mut builder = Self::new(set.schema().clone());
        builder.normalization = Some(set);
        builder
    }

    /// Attach samples for the complete sequence of clips. [`Self::build`] checks frame and bone
    /// coverage.
    pub fn with_pose_store(mut self, poses: FramePoseStore) -> Self {
        self.poses = Some(poses);
        self
    }

    /// Append a nonempty clip at `sample_rate` Hz and return its zero-based clip index.
    /// Supply finite raw rows in schema order. Empty metadata makes every frame
    /// untagged and enterable. Otherwise provide one entry per row with the new clip
    /// index. Validation errors leave the builder unchanged.
    pub fn add_clip(
        &mut self,
        sample_rate: f32,
        looping: bool,
        raw: &[f32],
        metadata: &[MotionFrameMeta],
    ) -> Result<u32, MotionError> {
        let dims = self.schema.total_dims();
        if raw.len() % dims != 0 {
            return Err(MotionError::InvalidDimensions);
        }
        let count = u32::try_from(raw.len() / dims).map_err(|_| MotionError::InvalidDimensions)?;
        let start = self.tags.len() as u32;
        let stop = start
            .checked_add(count)
            .ok_or(MotionError::InvalidDimensions)?;
        let range = ClipRange::new(start, stop, sample_rate, looping)?;
        let index = self.clips.len() as u32;
        if !metadata.is_empty()
            && (metadata.len() != count as usize || metadata.iter().any(|m| m.clip_index != index))
        {
            return Err(MotionError::InvalidMetadata);
        }
        if raw.iter().any(|x| !x.is_finite()) {
            return Err(MotionError::NonFiniteFeature);
        }
        self.raw.extend_from_slice(raw);
        self.clips.push(range);
        self.block_transition
            .resize((stop as usize).div_ceil(64), 0);
        for frame in start..stop {
            let meta = metadata
                .get((frame - start) as usize)
                .copied()
                .unwrap_or_default();
            self.tags.push(meta.tags);
            if meta.block_transition {
                self.block_transition[frame as usize / 64] |= 1 << (frame % 64);
            }
        }
        Ok(index)
    }

    /// Normalize the collected rows and build clip-local bounds. Rejects an empty database,
    /// unrepresentable normalized features or incompatible pose storage.
    pub fn build(mut self) -> Result<MotionDatabase, MotionError> {
        let normalization = match self.normalization {
            Some(set) => set,
            None => NormalizationSet::compute(&self.schema, &self.raw)?,
        };
        for row in self.raw.chunks_exact_mut(self.schema.total_dims()) {
            for (d, x) in row.iter_mut().enumerate() {
                *x = normalization.normalize(d, *x);
            }
        }
        MotionDatabase::try_from(DatabaseData {
            normalization,
            features: self.raw.into_boxed_slice(),
            tags: self.tags.into_boxed_slice(),
            block_transition: self.block_transition.into_boxed_slice(),
            clip_ranges: self.clips.into_boxed_slice(),
            poses: self.poses,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        MatcherConfig, MatcherState, SearchQuery, SearchScratch, scalar_schema, step_matcher,
    };
    use afterpose::{
        SkeletonBuilder,
        inertialize::{InertializerConfig, InertializerState},
    };

    fn poses() -> FramePoseStore {
        FramePoseStore {
            bone_count: 1,
            transforms: Box::new([
                Transform::IDENTITY,
                Transform::from_translation(glam::Vec3::X),
            ]),
            velocities: Some(Box::new([JointVelocity::default(); 2])),
            contacts: Some(Box::new([1, 2])),
        }
    }

    fn sample_db() -> MotionDatabase {
        let mut builder = MotionDatabaseBuilder::new(scalar_schema()).with_pose_store(poses());
        builder.add_clip(30.0, true, &[0.0, 1.0], &[]).unwrap();
        builder.build().unwrap()
    }

    #[test]
    fn validates_before_appending_and_checks_pose_lengths() {
        let mut builder = MotionDatabaseBuilder::new(scalar_schema());
        for rate in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(builder.add_clip(rate, true, &[0.0], &[]).is_err());
        }
        assert!(builder.add_clip(1.0, true, &[], &[]).is_err());
        assert!(builder.add_clip(1.0, true, &[f32::INFINITY], &[]).is_err());
        assert!(
            builder
                .add_clip(1.0, true, &[1.0, 2.0], &[MotionFrameMeta::default()])
                .is_err()
        );
        assert_eq!(builder.add_clip(1.0, true, &[1.0], &[]), Ok(0));
        assert_eq!(
            builder.with_pose_store(poses()).build(),
            Err(MotionError::InvalidPoseStore)
        );
        let mut invalid = poses();
        invalid.bone_count = usize::MAX;
        assert!(invalid.pose(2).is_none());
        assert!(invalid.validate(2).is_err());
    }

    #[test]
    fn bone_channels_must_fit_the_pose_store() {
        let bone = afterpose::BoneId(1);
        for kind in [
            FeatureChannelKind::FootPosition { bone },
            FeatureChannelKind::FootVelocity { bone },
            FeatureChannelKind::HipVelocity { bone },
        ] {
            let schema = FeatureSchema::new([crate::FeatureChannel {
                name_id: 0,
                kind,
                weight: 1.0,
            }])
            .unwrap();
            let mut builder = MotionDatabaseBuilder::new(schema).with_pose_store(poses());
            builder.add_clip(24.0, true, &[0.; 6], &[]).unwrap();
            assert_eq!(builder.build(), Err(MotionError::InvalidPoseStore));
        }
    }

    #[test]
    fn selected_frame_feeds_inertializer() {
        let db = sample_db();
        let store = db.pose_store().unwrap();
        let mut rig = SkeletonBuilder::new(Default::default());
        rig.add_bone(None, Transform::IDENTITY);
        let (skeleton, _) = rig.build().unwrap();
        let blend = InertializerConfig::default();
        let mut inertializer = InertializerState::new(&skeleton, blend.mode);
        let mut locals = [store.pose(0).unwrap()[0]];
        inertializer.update_locals(&blend, &mut locals, store.velocities(0), 0.0);
        let config = MatcherConfig::default();
        let mut scratch = SearchScratch::new(db.schema());
        let hit = step_matcher(
            &db,
            &config,
            &mut MatcherState::new(&config),
            &SearchQuery::new(&[1.0]),
            0.0,
            &mut scratch,
        )
        .unwrap();
        assert!(hit.transitioned);
        assert_eq!(store.contacts(hit.frame), Some(2));
        let dst = store.pose(hit.frame).unwrap();
        let velocities = store.velocities(hit.frame);
        inertializer.trigger_transition(&blend, dst, velocities, None);
        locals.copy_from_slice(dst);
        inertializer.update_locals(&blend, &mut locals, velocities, 0.0);
        assert_eq!(locals, [Transform::IDENTITY]);
        assert!(store.pose(db.num_frames()).is_none());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn deserialize_rebuilds_bounds_and_rejects_corrupt_data() {
        let db = sample_db();
        let mut clip = db.clip_ranges()[0];
        clip.start = clip.stop;
        assert!(serde_json::from_value::<ClipRange>(serde_json::to_value(clip).unwrap()).is_err());
        let image = serde_json::to_value(&db).unwrap();
        assert_eq!(db, serde_json::from_value(image.clone()).unwrap());
        for path in [
            "/features",
            "/tags",
            "/block_transition",
            "/poses/contacts",
            "/poses/velocities",
            "/normalization/offsets",
        ] {
            let mut bad = image.clone();
            *bad.pointer_mut(path).unwrap() = serde_json::json!([]);
            assert!(
                serde_json::from_value::<MotionDatabase>(bad).is_err(),
                "{path}"
            );
        }
        for path in [
            "/clip_ranges/0/stop",
            "/clip_ranges/0/sample_rate",
            "/normalization/schema/total_dims",
            "/normalization/inv_scales/0",
            "/poses/bone_count",
        ] {
            let mut bad = image.clone();
            *bad.pointer_mut(path).unwrap() = serde_json::json!(0);
            assert!(
                serde_json::from_value::<MotionDatabase>(bad).is_err(),
                "{path}"
            );
        }
    }
}
