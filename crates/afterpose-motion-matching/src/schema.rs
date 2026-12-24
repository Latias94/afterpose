//! Feature layout and shared, per-channel isotropic normalization.
//!
//! A schema defines the packing order for both imported frames and live queries.
//! For example, a foot position followed by a trajectory heading occupies five floats.
//! Weights apply before squaring, so doubling a channel's weight quadruples its cost.
//!
//! To compare hits from different databases, pool their raw rows in
//! [`NormalizationSet::compute_many`] and reuse the fitted set in each builder.

use crate::MotionError;
use afterpose::{
    BoneId,
    math::{EPS, sqrt_f64},
};
use alloc::{boxed::Box, vec};

/// Bone channels use root-local XYZ. Trajectories use ground-plane (right, forward).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FeatureChannelKind {
    /// Foot position in character-root XYZ coordinates, in meters.
    FootPosition {
        /// Foot joint in skeleton DFS order.
        bone: BoneId,
    },
    /// Foot velocity in character-root axes, in meters per second.
    FootVelocity {
        /// Joint sampled for the foot channel.
        bone: BoneId,
    },
    /// Hip velocity in character-root axes, in meters per second.
    HipVelocity {
        /// Joint sampled for the hip channel.
        bone: BoneId,
    },
    /// Predicted root displacement as `(right, forward)` in meters.
    TrajectoryPosition {
        /// Finite, nonnegative look-ahead time in seconds from this frame.
        horizon_sec: f32,
    },
    /// Predicted ground-plane heading as `(right, forward)` components.
    TrajectoryDirection {
        /// Finite, nonnegative look-ahead time in seconds from this frame.
        horizon_sec: f32,
    },
    /// One caller-defined scalar with matching units at import and query time.
    CustomScalar,
    /// Three caller-defined components sharing one isotropic scale.
    CustomVec3,
}

impl FeatureChannelKind {
    /// Number of consecutive floats occupied by this channel in each row.
    pub const fn dims(self) -> usize {
        match self {
            Self::CustomScalar => 1,
            Self::TrajectoryPosition { .. } | Self::TrajectoryDirection { .. } => 2,
            _ => 3,
        }
    }

    fn valid(self) -> bool {
        match self {
            Self::FootPosition { bone }
            | Self::FootVelocity { bone }
            | Self::HipVelocity { bone } => bone.is_some(),
            Self::TrajectoryPosition { horizon_sec }
            | Self::TrajectoryDirection { horizon_sec } => nonnegative(horizon_sec),
            _ => true,
        }
    }
}

// Inspect the exponent before comparisons or widening: DAZ can otherwise
// change validation, scoring, and the ceiling of a positive time window.
pub(crate) fn flush_subnormal(value: f32) -> f32 {
    if value.to_bits() & 0x7f80_0000 == 0 {
        0.0
    } else {
        value
    }
}

pub(crate) fn nonnegative(value: f32) -> bool {
    value.is_finite() && flush_subnormal(value) >= 0.0
}

/// One named group of features sharing a weight and normalization scale.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FeatureChannel {
    /// Caller-defined identifier for matching a channel to its feature extractor.
    pub name_id: u32,
    /// Meaning, component count and sampling reference for this group.
    pub kind: FeatureChannelKind,
    /// Finite nonnegative multiplier applied before squaring. Zero disables this
    /// channel. Normalization rejects subnormal weights.
    pub weight: f32,
}

/// Ordered layout shared by the importer, normalization pass and runtime queries.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(try_from = "SchemaDto")
)]
pub struct FeatureSchema {
    channels: Box<[FeatureChannel]>,
    total_dims: usize,
}

impl FeatureSchema {
    /// Require at least one channel, finite nonnegative weights and horizons, and bone IDs other
    /// than [`BoneId::NONE`]. Violations return [`MotionError::InvalidSchema`].
    pub fn new(channels: impl Into<Box<[FeatureChannel]>>) -> Result<Self, MotionError> {
        let channels = channels.into();
        if channels.is_empty()
            || channels
                .iter()
                .any(|c| !nonnegative(c.weight) || !c.kind.valid())
        {
            return Err(MotionError::InvalidSchema);
        }
        let total_dims = channels.iter().map(|c| c.kind.dims()).sum();
        Ok(Self {
            channels,
            total_dims,
        })
    }

    /// Channels in packed row order, also the order of per-channel costs.
    pub fn channels(&self) -> &[FeatureChannel] {
        &self.channels
    }
    /// Width of one feature row in `f32` elements, including disabled channels.
    pub fn total_dims(&self) -> usize {
        self.total_dims
    }
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SchemaDto {
    channels: Box<[FeatureChannel]>,
    total_dims: usize,
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
impl TryFrom<SchemaDto> for FeatureSchema {
    type Error = MotionError;
    fn try_from(dto: SchemaDto) -> Result<Self, Self::Error> {
        let schema = Self::new(dto.channels)?;
        if schema.total_dims != dto.total_dims {
            return Err(MotionError::InvalidDimensions);
        }
        Ok(schema)
    }
}

/// Cloning the fitted set gives independent databases an identical metric.
///
/// Statistics accumulate in `f64`. Offsets, inverse scales and normalized rows
/// are stored in `f32`, so small differences near a large common offset can be
/// lost. Center or rescale raw features before conversion to `f32` if needed.
/// Enabled inverse scales must exceed `f32::MIN_POSITIVE`. Subnormal features
/// and offsets are flushed to zero before scoring. Overflow returns an error.
/// Search scores use `f64` but cannot recover precision lost during import.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(try_from = "NormalizationDto")
)]
pub struct NormalizationSet {
    schema: FeatureSchema,
    offsets: Box<[f32]>,
    inv_scales: Box<[f32]>,
}

// Test before narrowing so hardware flush-to-zero modes see the same rows.
fn normalized_f32(x: f64) -> f32 {
    if x.abs() < f64::from(f32::MIN_POSITIVE) {
        0.0
    } else {
        x as f32
    }
}

impl NormalizationSet {
    /// Fit a metric to one nonempty matrix of finite, frame-major rows. See [`Self::compute_many`]
    /// for pooling clips from multiple databases.
    pub fn compute(schema: &FeatureSchema, rows: &[f32]) -> Result<Self, MotionError> {
        Self::compute_many(schema, [rows])
    }

    /// Pool all frames without concatenating databases. The scale for each channel
    /// is the mean of its component population standard deviations, or one if the
    /// mean is at most [`EPS`]. The inverse scale includes the channel weight.
    /// Empty training data, incomplete rows, non-finite values or unrepresentable
    /// statistics return an error.
    pub fn compute_many<'a>(
        schema: &FeatureSchema,
        matrices: impl IntoIterator<Item = &'a [f32]>,
    ) -> Result<Self, MotionError> {
        let dims = schema.total_dims;
        let mut means = vec![0.0_f64; dims];
        let mut m2 = vec![0.0_f64; dims];
        let mut count = 0_u64;
        for matrix in matrices {
            if matrix.len() % dims != 0 {
                return Err(MotionError::InvalidDimensions);
            }
            for row in matrix.chunks_exact(dims) {
                count += 1;
                for (d, &value) in row.iter().enumerate() {
                    if !value.is_finite() {
                        return Err(MotionError::NonFiniteFeature);
                    }
                    let value = flush_subnormal(value);
                    // Welford's recurrence keeps nearly constant columns stable.
                    let delta = f64::from(value) - means[d];
                    means[d] += delta / count as f64;
                    m2[d] += delta * (f64::from(value) - means[d]);
                }
            }
        }
        if count == 0 {
            return Err(MotionError::InvalidDimensions);
        }
        let mut inv_scales = vec![0.0; dims].into_boxed_slice();
        let mut start = 0;
        for channel in schema.channels() {
            let width = channel.kind.dims();
            let end = start + width;
            let std = m2[start..end]
                .iter()
                .map(|&v| sqrt_f64(v / count as f64))
                .sum::<f64>()
                / width as f64;
            let scale = if std <= f64::from(EPS) { 1.0 } else { std };
            if channel.weight.is_subnormal() {
                return Err(MotionError::InvalidNormalization);
            }
            let inverse = f64::from(channel.weight) / scale;
            if channel.weight != 0.0 && inverse <= f64::from(f32::MIN_POSITIVE) {
                return Err(MotionError::InvalidNormalization);
            }
            inv_scales[start..end].fill(inverse as f32);
            start = end;
        }
        let offsets = means.into_iter().map(normalized_f32).collect();
        Self::validated(schema.clone(), offsets, inv_scales)
    }

    fn validated(
        schema: FeatureSchema,
        mut offsets: Box<[f32]>,
        inv_scales: Box<[f32]>,
    ) -> Result<Self, MotionError> {
        if offsets.len() != schema.total_dims
            || inv_scales.len() != schema.total_dims
            || offsets.iter().any(|x| !x.is_finite())
        {
            return Err(MotionError::InvalidNormalization);
        }
        for offset in &mut offsets {
            if offset.is_subnormal() {
                *offset = 0.0;
            }
        }
        let mut start = 0;
        for channel in schema.channels() {
            let end = start + channel.kind.dims();
            let scale = inv_scales[start];
            if !nonnegative(scale)
                || channel.weight.is_subnormal()
                || scale.is_subnormal()
                || scale == f32::MIN_POSITIVE
                || (scale == 0.0) != (channel.weight == 0.0)
                || inv_scales[start..end]
                    .iter()
                    .any(|&s| s.is_subnormal() || s != scale)
            {
                return Err(MotionError::InvalidNormalization);
            }
            start = end;
        }
        Ok(Self {
            schema,
            offsets,
            inv_scales,
        })
    }

    /// Layout against which these statistics were fitted.
    pub fn schema(&self) -> &FeatureSchema {
        &self.schema
    }
    /// Training means in raw units, one per scalar dimension.
    pub fn offsets(&self) -> &[f32] {
        &self.offsets
    }
    /// Multipliers applied after centering. Each channel repeats one factor across its dimensions,
    /// with zero for disabled channels.
    pub fn inv_scales(&self) -> &[f32] {
        &self.inv_scales
    }

    pub(crate) fn normalize(&self, d: usize, raw: f32) -> f32 {
        let raw = flush_subnormal(raw);
        normalized_f32(
            (f64::from(raw) - f64::from(self.offsets[d])) * f64::from(self.inv_scales[d]),
        )
    }

    /// Center and scale one raw row. Both slices must have exactly the schema width. A non-finite
    /// input or result returns an error and can leave a written prefix in `out`.
    pub fn normalize_into(&self, raw: &[f32], out: &mut [f32]) -> Result<(), MotionError> {
        self.convert(raw, out, |d, value| self.normalize(d, value))
    }

    /// Disabled channels have no inverse. Recover their training mean.
    pub fn denormalize_into(&self, normalized: &[f32], out: &mut [f32]) -> Result<(), MotionError> {
        self.convert(normalized, out, |d, value| {
            if self.inv_scales[d] == 0.0 {
                self.offsets[d]
            } else {
                (f64::from(value) / f64::from(self.inv_scales[d]) + f64::from(self.offsets[d]))
                    as f32
            }
        })
    }

    fn convert(
        &self,
        input: &[f32],
        out: &mut [f32],
        f: impl Fn(usize, f32) -> f32,
    ) -> Result<(), MotionError> {
        if input.len() != self.schema.total_dims || out.len() != input.len() {
            return Err(MotionError::InvalidDimensions);
        }
        for (d, &x) in input.iter().enumerate() {
            let value = f(d, x);
            if !x.is_finite() || !value.is_finite() {
                return Err(MotionError::NonFiniteFeature);
            }
            out[d] = value;
        }
        Ok(())
    }
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct NormalizationDto {
    schema: FeatureSchema,
    offsets: Box<[f32]>,
    inv_scales: Box<[f32]>,
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
impl TryFrom<NormalizationDto> for NormalizationSet {
    type Error = MotionError;
    fn try_from(dto: NormalizationDto) -> Result<Self, Self::Error> {
        Self::validated(dto.schema, dto.offsets, dto.inv_scales)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MotionDatabaseBuilder;

    #[test]
    fn subnormal_inverse_is_rejected_before_narrowing() {
        let schema = crate::scalar_schema();
        assert_eq!(
            NormalizationSet::compute(&schema, &[f32::MIN, f32::MAX]),
            Err(MotionError::InvalidNormalization)
        );
        assert!(
            NormalizationSet::validated(schema, Box::new([0.0]), Box::new([f32::from_bits(1)]))
                .is_err()
        );
    }

    #[test]
    fn pooled_isotropic_scaling_and_disabled_dimensions() {
        let schema = FeatureSchema::new([
            FeatureChannel {
                name_id: 0,
                kind: FeatureChannelKind::CustomVec3,
                weight: 4.0,
            },
            FeatureChannel {
                name_id: 1,
                kind: FeatureChannelKind::CustomScalar,
                weight: 2.0,
            },
            FeatureChannel {
                name_id: 2,
                kind: FeatureChannelKind::CustomScalar,
                weight: 0.0,
            },
        ])
        .unwrap();
        let a = [0.0, -2.0, 4.0, 7.0, -5.0];
        let b = [2.0, 2.0, 10.0, 7.0, 9.0];
        let set = NormalizationSet::compute_many(&schema, [&a[..], &b[..]]).unwrap();
        assert_eq!(set.offsets(), &[1.0, 0.0, 7.0, 7.0, 2.0]);
        assert_eq!(set.inv_scales(), &[2.0, 2.0, 2.0, 2.0, 0.0]);
        let build = |raw: &[f32]| {
            let mut builder = MotionDatabaseBuilder::with_normalization(set.clone());
            builder.add_clip(24.0, true, raw, &[]).unwrap();
            builder.build().unwrap()
        };
        let first = build(&a);
        let second = build(&b);
        assert_eq!(first.normalization(), second.normalization());
        assert_eq!(first.features(), &[-2.0, -4.0, -6.0, 0.0, 0.0]);
        assert_eq!(second.features(), &[2.0, 4.0, 6.0, 0.0, 0.0]);
        let mut raw = [0.0; 5];
        set.denormalize_into(first.features(), &mut raw).unwrap();
        assert_eq!(raw, [0.0, -2.0, 4.0, 7.0, 2.0]);
        assert!(set.normalize_into(&raw, &mut [0.0; 4]).is_err());
        assert!(set.normalize_into(&[f32::NAN; 5], &mut raw).is_err());
    }

    #[test]
    fn schema_rejects_bad_layouts() {
        assert!(FeatureSchema::new([]).is_err());
        let base = crate::scalar_schema().channels()[0];
        for weight in [f32::INFINITY, f32::NAN, -1.0] {
            assert!(FeatureSchema::new([FeatureChannel { weight, ..base }]).is_err());
        }
        for kind in [
            FeatureChannelKind::FootVelocity { bone: BoneId::NONE },
            FeatureChannelKind::TrajectoryDirection { horizon_sec: -0.1 },
        ] {
            assert!(FeatureSchema::new([FeatureChannel { kind, ..base }]).is_err());
        }
    }
}
