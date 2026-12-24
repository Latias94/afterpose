//! Clip-aligned exact search with reusable query and diagnostics storage.
//! Both searches and box bounds sum squared differences in flat dimension
//! order in `f64`. Rounded per-channel diagnostics need not sum to the score.
//!
//! [`search_aabb`] visits clip-aligned parent blocks and then their leaves. Tags and
//! entry masks eliminate impossible jumps. Each remaining box bounds the cost of
//! all its rows, so the solver can skip it once no row can win, including on ties.
//! A continuing frame is scored separately, even when entry by transition is blocked.
//!
//! Use [`search_exact_bruteforce`] to check a new feature extractor against the same
//! ranking rules. Direct queries measure exclusion windows in global frame indices.
//! [`crate::matcher`] converts seconds per clip and restricts jump windows to that clip.

use crate::{
    ClipRange, FeatureSchema, MotionDatabase, MotionError,
    database::blocked,
    finite_f32,
    schema::{flush_subnormal, nonnegative},
};

use alloc::{boxed::Box, vec, vec::Vec};

/// Maximum frames in a leaf block, truncated at the end of each clip.
pub const SM_BLOCK_SIZE: u32 = 16;
/// Maximum frames in a parent block, fitting one 64-bit entry mask.
pub const LR_BLOCK_SIZE: u32 = 64;

#[derive(Clone, Debug, PartialEq)]
struct Block {
    start: u32,
    stop: u32,
    offset: usize,
    tags_or: u64,
    valid_entry_mask: u64,
}

#[derive(Clone, Debug, PartialEq)]
struct LargeBlock {
    header: Block,
    clip_index: u32,
    children: core::ops::Range<usize>,
}

/// Two-level axis-aligned bounding boxes over normalized feature rows. Each block belongs to a
/// single clip and caches tag and transition masks.
#[derive(Clone, Debug, Default, PartialEq)]
#[doc(alias = "bounding-box")]
pub struct AabbIndex {
    large: Vec<LargeBlock>,
    small: Vec<Block>,
    bounds_min: Vec<f32>,
    bounds_max: Vec<f32>,
}

impl AabbIndex {
    pub(crate) fn build(
        clips: &[ClipRange],
        dims: usize,
        features: &[f32],
        tags: &[u64],
        transitions: &[u64],
    ) -> Self {
        let mut index = Self::default();
        for (id, clip) in clips.iter().enumerate() {
            for start in (clip.start..clip.stop).step_by(LR_BLOCK_SIZE as usize) {
                let stop = start.saturating_add(LR_BLOCK_SIZE).min(clip.stop);
                let first = index.small.len();
                let mut header = index.empty_block(start, stop, dims);
                for i in (start..stop).step_by(SM_BLOCK_SIZE as usize) {
                    let mut child =
                        index.empty_block(i, i.saturating_add(SM_BLOCK_SIZE).min(stop), dims);
                    for frame in i..child.stop {
                        let f = frame as usize;
                        child.tags_or |= tags[f];
                        if !blocked(transitions, frame) {
                            child.valid_entry_mask |= 1 << (frame - i);
                        }
                        for d in 0..dims {
                            let k = child.offset + d;
                            let value = features[f * dims + d];
                            index.bounds_min[k] = index.bounds_min[k].min(value);
                            index.bounds_max[k] = index.bounds_max[k].max(value);
                        }
                    }
                    header.valid_entry_mask |= child.valid_entry_mask << (i - start);
                    header.tags_or |= child.tags_or;
                    for d in 0..dims {
                        let k = header.offset + d;
                        index.bounds_min[k] =
                            index.bounds_min[k].min(index.bounds_min[child.offset + d]);
                        index.bounds_max[k] =
                            index.bounds_max[k].max(index.bounds_max[child.offset + d]);
                    }
                    index.small.push(child);
                }
                index.large.push(LargeBlock {
                    header,
                    clip_index: id as u32,
                    children: first..index.small.len(),
                });
            }
        }
        index
    }

    fn empty_block(&mut self, start: u32, stop: u32, dims: usize) -> Block {
        let offset = self.bounds_min.len();
        self.bounds_min.resize(offset + dims, f32::INFINITY);
        self.bounds_max.resize(offset + dims, f32::NEG_INFINITY);
        Block {
            start,
            stop,
            offset,
            tags_or: 0,
            valid_entry_mask: 0,
        }
    }
}

/// Borrowed raw feature row and candidate filters for a single search.
#[derive(Clone, Copy, Debug, Default)]
pub struct SearchQuery<'a> {
    /// Exactly one finite row in schema order, before centering or weighting.
    pub raw_query: &'a [f32],
    /// Every set bit must be present on a candidate, including a continuation.
    pub required_tags: u64,
    /// Any matching bit disqualifies a candidate, including a continuation.
    pub forbidden_tags: u64,
    /// Global frame reached by natural playback. If in range and tag-compatible, it can bypass entry
    /// restrictions.
    pub continuing_frame: Option<u32>,
    /// Finite cost added only to continuation. Negative values favor staying in the clip.
    pub continuing_pose_cost_bias: f32,
    /// Minimum absolute frame-index separation from a valid continuation for direct search.
    pub min_jump_frames: u32,
    /// Exclude this many trailing frames of each non-looping clip from new entries.
    pub ignore_clip_end_frames: u32,
    /// Global frame indices subject to a repeat penalty on external entry.
    pub reselect_history: &'a [u32],
    /// Nonnegative finite cost added once for a candidate found in `reselect_history`.
    pub reselect_penalty: f32,
    /// One nonnegative multiplier per channel, applied before squaring. Subnormals disable the channel.
    pub channel_weight_overrides: Option<&'a [f32]>,
}

impl<'a> SearchQuery<'a> {
    /// Search for the closest enterable frame with no tag restrictions or adjustments.
    pub fn new(raw_query: &'a [f32]) -> Self {
        Self {
            raw_query,
            ..Self::default()
        }
    }

    fn weight(&self, channel: usize) -> f32 {
        self.channel_weight_overrides
            .map_or(1.0, |weights| flush_subnormal(weights[channel]))
    }

    fn accepts(&self, tags: u64) -> bool {
        tags & self.required_tags == self.required_tags && tags & self.forbidden_tags == 0
    }
}

/// One allocation per buffer at construction, shared by both search algorithms.
#[derive(Debug)]
pub struct SearchScratch {
    normalized: Box<[f32]>,
    dim_weights: Box<[f64]>,
    has_overrides: bool,
    costs: Box<[f32]>,
}

impl SearchScratch {
    /// Check every raw value, including disabled channels, before transforming
    /// active channels. A failed preparation never advances playback.
    pub(crate) fn prepare(
        &mut self,
        db: &MotionDatabase,
        query: &SearchQuery<'_>,
    ) -> Result<(), MotionError> {
        let channels = db.schema().channels();
        let dims = db.schema().total_dims();
        if self.normalized.len() != dims
            || self.dim_weights.len() != dims
            || query.raw_query.len() != dims
            || self.costs.len() != channels.len()
        {
            return Err(MotionError::InvalidDimensions);
        }
        if !query.continuing_pose_cost_bias.is_finite()
            || !nonnegative(query.reselect_penalty)
            || query
                .channel_weight_overrides
                .is_some_and(|w| w.len() != channels.len() || w.iter().any(|&x| !nonnegative(x)))
        {
            return Err(MotionError::InvalidQuery);
        }
        if query.raw_query.iter().any(|v| !v.is_finite()) {
            return Err(MotionError::NonFiniteFeature);
        }
        let mut any_override = false;
        let mut start = 0;
        for (j, channel) in channels.iter().enumerate() {
            let end = start + channel.kind.dims();
            let w = query.weight(j);
            if w != 1.0 {
                any_override = true;
            }
            self.dim_weights[start..end].fill(f64::from(w));
            if w == 0.0 {
                self.normalized[start..end].fill(0.0);
            } else {
                for d in start..end {
                    let x = db.normalization().normalize(d, query.raw_query[d]);
                    if !x.is_finite() {
                        return Err(MotionError::NonFiniteFeature);
                    }
                    self.normalized[d] = x;
                }
            }
            start = end;
        }
        self.has_overrides = any_override;
        Ok(())
    }

    /// Reserve normalization, override and diagnostic buffers for one search at a time.
    pub fn new(schema: &FeatureSchema) -> Self {
        let dims = schema.total_dims();
        Self {
            normalized: vec![0.0; dims].into(),
            dim_weights: vec![1.0; dims].into(),
            has_overrides: false,
            costs: vec![0.0; schema.channels().len()].into(),
        }
    }
}

/// Rounded contributions to the winning score. Channel costs borrow [`SearchScratch`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostBreakdown<'a> {
    /// Squared, weighted feature errors in schema order, before bias or penalty.
    pub channel_costs: &'a [f32],
    /// Signed adjustment for natural playback, zero on a jump.
    pub continuing_bias: f32,
    /// Cooldown cost paid for re-entering a recent frame, zero on continuation.
    pub reselect_penalty: f32,
}

/// Best eligible frame, with ties resolved by the lowest global index.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchResult<'a> {
    /// Zero-based index across the database's concatenated clips.
    pub frame_index: u32,
    /// Rounded independently of the channel costs, after ranking in `f64`.
    pub total_cost: f32,
    /// Contributions for the winning frame, valid while the scratch buffer is borrowed.
    pub breakdown: CostBreakdown<'a>,
}

/// A matcher uses seconds per candidate clip and a local jump window, including
/// when the last frame can no longer continue. Direct queries use frame units.
#[derive(Clone, Copy)]
pub(crate) struct PlaybackWindow {
    pub origin: Option<u32>,
    pub min_jump_sec: f32,
    pub ignore_end_sec: f32,
}

// A fractional frame can carry input rounding from many previous f32 steps.
// Bound the correction to ten millionths of a cycle, even for long jumps.
pub(crate) fn snap_cycles(cycles: f64) -> f64 {
    let fraction = cycles % 1.0;
    let tolerance = cycles.min(1.0) * 1e-5;
    if fraction <= tolerance {
        cycles - fraction
    } else if 1.0 - fraction <= tolerance {
        cycles - fraction + 1.0
    } else {
        cycles
    }
}

impl PlaybackWindow {
    fn frames(seconds: f32, rate: f32) -> u32 {
        let frames =
            snap_cycles(f64::from(flush_subnormal(seconds)) * f64::from(flush_subnormal(rate)));
        (frames as u32).saturating_add(u32::from(frames % 1.0 != 0.0))
    }
}

/// External candidates must lie before `stop` and outside the jump window.
struct FrameWindow {
    stop: u32,
    origin: Option<u32>,
    jump: u32,
}

/// Returns `None` for malformed inputs or an empty candidate set. The diagnostics
/// borrow scratch until the next query. Equal costs favor the lowest frame index.
pub fn search_aabb<'s>(
    db: &MotionDatabase,
    query: &SearchQuery<'_>,
    scratch: &'s mut SearchScratch,
) -> Option<SearchResult<'s>> {
    scratch.prepare(db, query).ok()?;
    search_prepared(db, query, scratch, None, true)
}

/// Exhaustive reference implementation, independent of all block bounds and masks.
pub fn search_exact_bruteforce<'s>(
    db: &MotionDatabase,
    query: &SearchQuery<'_>,
    scratch: &'s mut SearchScratch,
) -> Option<SearchResult<'s>> {
    scratch.prepare(db, query).ok()?;
    search_prepared(db, query, scratch, None, false)
}

/// Requires a successful `SearchScratch::prepare` for these features and weights.
pub(crate) fn search_playback<'s>(
    db: &MotionDatabase,
    query: &SearchQuery<'_>,
    scratch: &'s mut SearchScratch,
    window: PlaybackWindow,
) -> Option<SearchResult<'s>> {
    search_prepared(db, query, scratch, Some(window), true)
}

struct Search<'a> {
    db: &'a MotionDatabase,
    query: &'a SearchQuery<'a>,
    normalized: &'a [f32],
    dim_weights: &'a [f64],
    has_overrides: bool,
    window: Option<PlaybackWindow>,
    best: Option<Winner>,
}

#[derive(Clone, Copy)]
struct Winner {
    frame: u32,
    cost: f64,
    bias: f64,
    penalty: f64,
}

fn search_prepared<'s>(
    db: &MotionDatabase,
    query: &SearchQuery<'_>,
    scratch: &'s mut SearchScratch,
    window: Option<PlaybackWindow>,
    indexed: bool,
) -> Option<SearchResult<'s>> {
    let mut search = Search {
        db,
        query,
        normalized: &scratch.normalized,
        dim_weights: &scratch.dim_weights,
        has_overrides: scratch.has_overrides,
        window,
        best: None,
    };
    // The only possibly negative cost must be evaluated before any lower bound.
    if let Some(frame) = query
        .continuing_frame
        .filter(|&i| i < db.num_frames() && query.accepts(db.tags()[i as usize]))
    {
        search.score_unbounded(
            frame,
            f64::from(flush_subnormal(query.continuing_pose_cost_bias)),
            0.0,
        );
    }
    if indexed {
        // No external candidate can offset a negative incumbent.
        if search.best.is_none_or(|best| best.cost >= 0.0) {
            search.traverse();
        }
    } else {
        for clip in db.clip_ranges() {
            let window = search.frame_window(clip);
            for frame in clip.start..window.stop {
                if !db.frame_meta(frame)?.block_transition {
                    search.external(frame, &window);
                }
            }
        }
    }
    let winner = search.best?;
    let row = db.frame_features(winner.frame)?;
    search.fill_channel_costs(row, &mut scratch.costs);
    Some(SearchResult {
        frame_index: winner.frame,
        total_cost: finite_f32(winner.cost),
        breakdown: CostBreakdown {
            channel_costs: &scratch.costs,
            continuing_bias: finite_f32(winner.bias),
            reselect_penalty: finite_f32(winner.penalty),
        },
    })
}

impl Search<'_> {
    #[inline]
    fn fill_channel_costs(&self, row: &[f32], out: &mut [f32]) {
        let mut d = 0;
        for (j, channel) in self.db.schema().channels().iter().enumerate() {
            let end = d + channel.kind.dims();
            let weight = f64::from(self.query.weight(j));
            let mut cost = 0.0;
            if weight > 0.0 {
                for (&q, &r) in self.normalized[d..end].iter().zip(&row[d..end]) {
                    let delta = (f64::from(q) - f64::from(r)) * weight;
                    cost += delta * delta;
                }
            }
            out[j] = finite_f32(cost);
            d = end;
        }
    }

    // Exact flat `f64` sum with optional early-exit cutoff. Both box lower bounds
    // and candidate frames accumulate dimensions in identical left-to-right order,
    // guaranteeing monotone exactness down to the last ULP of `f64`.
    #[inline]
    fn row_distance_full(&self, row: &[f32]) -> f64 {
        let mut total = 0.0;
        if !self.has_overrides {
            for (&q, &r) in self.normalized.iter().zip(row) {
                let delta = f64::from(q) - f64::from(r);
                total += delta * delta;
            }
        } else {
            for ((&q, &r), &w) in self.normalized.iter().zip(row).zip(self.dim_weights) {
                if w > 0.0 {
                    let delta = (f64::from(q) - f64::from(r)) * w;
                    total += delta * delta;
                }
            }
        }
        total
    }

    /// Evaluates `row_distance + penalty` with exact early exit against `best`.
    #[inline]
    fn score_external(&mut self, frame: u32, penalty: f64) {
        let row = self.db.frame_features(frame).unwrap();
        let Some(best) = self.best else {
            let cost = self.row_distance_full(row) + penalty;
            self.best = Some(Winner {
                frame,
                cost,
                bias: 0.0,
                penalty,
            });
            return;
        };
        let reject_equal = frame >= best.frame;
        let limit = best.cost;
        if (reject_equal && penalty >= limit) || (!reject_equal && penalty > limit) {
            return;
        }
        let mut total = 0.0;
        if !self.has_overrides {
            if penalty == 0.0 {
                for (&q, &r) in self.normalized.iter().zip(row) {
                    let delta = f64::from(q) - f64::from(r);
                    total += delta * delta;
                    if (reject_equal && total >= limit) || (!reject_equal && total > limit) {
                        return;
                    }
                }
            } else {
                for (&q, &r) in self.normalized.iter().zip(row) {
                    let delta = f64::from(q) - f64::from(r);
                    total += delta * delta;
                    let c = total + penalty;
                    if (reject_equal && c >= limit) || (!reject_equal && c > limit) {
                        return;
                    }
                }
            }
        } else {
            for ((&q, &r), &w) in self.normalized.iter().zip(row).zip(self.dim_weights) {
                if w > 0.0 {
                    let delta = (f64::from(q) - f64::from(r)) * w;
                    total += delta * delta;
                    let c = total + penalty;
                    if (reject_equal && c >= limit) || (!reject_equal && c > limit) {
                        return;
                    }
                }
            }
        }
        let cost = total + penalty;
        if (cost, frame) < (best.cost, best.frame) {
            self.best = Some(Winner {
                frame,
                cost,
                bias: 0.0,
                penalty,
            });
        }
    }

    fn score_unbounded(&mut self, frame: u32, bias: f64, penalty: f64) {
        let row = self.db.frame_features(frame).unwrap();
        let cost = self.row_distance_full(row) + bias + penalty;
        if self
            .best
            .is_none_or(|best| (cost, frame) < (best.cost, best.frame))
        {
            self.best = Some(Winner {
                frame,
                cost,
                bias,
                penalty,
            });
        }
    }

    fn frame_window(&self, clip: &ClipRange) -> FrameWindow {
        let q = self.query;
        let (jump, tail, origin) = match self.window {
            Some(w) => (
                PlaybackWindow::frames(w.min_jump_sec, clip.sample_rate),
                PlaybackWindow::frames(w.ignore_end_sec, clip.sample_rate),
                w.origin.filter(|i| (clip.start..clip.stop).contains(i)),
            ),
            None => (
                q.min_jump_frames,
                q.ignore_clip_end_frames,
                q.continuing_frame.filter(|&i| i < self.db.num_frames()),
            ),
        };
        let stop = if clip.looping {
            clip.stop
        } else {
            clip.stop.saturating_sub(tail)
        };
        FrameWindow { stop, origin, jump }
    }

    #[inline]
    fn external(&mut self, frame: u32, window: &FrameWindow) {
        let q = self.query;
        if !q.accepts(self.db.tags()[frame as usize])
            || window
                .origin
                .is_some_and(|i| i == frame || i.abs_diff(frame) < window.jump)
        {
            return;
        }
        let penalty = if q.reselect_history.contains(&frame) {
            f64::from(flush_subnormal(q.reselect_penalty))
        } else {
            0.0
        };
        self.score_external(frame, penalty);
    }

    #[inline]
    fn viable(&self, block: &Block) -> bool {
        let required = self.query.required_tags;
        if block.valid_entry_mask == 0 || block.tags_or & required != required {
            return false;
        }
        let Some(best) = self.best else {
            return true;
        };
        let reject_equal = block.start >= best.frame;
        let limit = best.cost;
        let index = self.db.index();
        let range = block.offset..block.offset + self.normalized.len();
        let lo = &index.bounds_min[range.clone()];
        let hi = &index.bounds_max[range];
        let mut total = 0.0;
        if !self.has_overrides {
            for ((&q, &lo_k), &hi_k) in self.normalized.iter().zip(lo).zip(hi) {
                let delta = if q < lo_k {
                    f64::from(lo_k) - f64::from(q)
                } else if q > hi_k {
                    f64::from(q) - f64::from(hi_k)
                } else {
                    continue;
                };
                total += delta * delta;
                if (reject_equal && total >= limit) || (!reject_equal && total > limit) {
                    return false;
                }
            }
        } else {
            for (((&q, &lo_k), &hi_k), &w) in
                self.normalized.iter().zip(lo).zip(hi).zip(self.dim_weights)
            {
                if w == 0.0 {
                    continue;
                }
                let delta = if q < lo_k {
                    (f64::from(lo_k) - f64::from(q)) * w
                } else if q > hi_k {
                    (f64::from(q) - f64::from(hi_k)) * w
                } else {
                    continue;
                };
                total += delta * delta;
                if (reject_equal && total >= limit) || (!reject_equal && total > limit) {
                    return false;
                }
            }
        }
        (total, block.start) < (best.cost, best.frame)
    }

    fn traverse(&mut self) {
        let index = self.db.index();
        for large in &index.large {
            if !self.viable(&large.header) {
                continue;
            }
            let clip = &self.db.clip_ranges()[large.clip_index as usize];
            let window = self.frame_window(clip);
            for block in &index.small[large.children.clone()] {
                if block.start >= window.stop || !self.viable(block) {
                    continue;
                }
                let mut mask = block.valid_entry_mask;
                while mask != 0 {
                    let frame = block.start + mask.trailing_zeros();
                    debug_assert!(frame < block.stop);
                    if frame >= window.stop {
                        break;
                    }
                    mask &= mask - 1;
                    self.external(frame, &window);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        FeatureChannel, FeatureChannelKind::*, MotionDatabaseBuilder, MotionFrameMeta,
        scalar_schema,
    };
    use afterpose::BoneId;

    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }
        fn sample(&mut self) -> f32 {
            (self.next() % 1024) as f32 / 256.0 - 2.0
        }
    }

    #[test]
    fn exact_oracle_multiclip_random_and_adversarial() {
        let kinds = [
            FootPosition { bone: BoneId(1) },
            FootVelocity { bone: BoneId(1) },
            HipVelocity { bone: BoneId(0) },
            TrajectoryPosition { horizon_sec: 0.33 },
            TrajectoryDirection { horizon_sec: 0.33 },
            CustomVec3,
            CustomVec3,
            CustomScalar,
        ];
        let mut name_id = 0;
        let schema = FeatureSchema::new(kinds.map(|kind| {
            name_id += 1;
            FeatureChannel {
                name_id,
                kind,
                weight: name_id as f32 * 0.25,
            }
        }))
        .unwrap();
        assert_eq!(schema.total_dims(), 20);
        let mut rng = Rng(0x537a_051c);
        let mut builder = MotionDatabaseBuilder::new(schema);
        for clip_index in 0..5 {
            let mut raw = [0.0; 2000];
            for x in &mut raw {
                *x = rng.sample() + clip_index as f32 * 2.0;
            }
            let meta: [MotionFrameMeta; 100] = core::array::from_fn(|i| MotionFrameMeta {
                clip_index,
                tags: u64::from(rng.next() & 15) | (1 << (clip_index + 32)),
                block_transition: (13..34).contains(&i) || (clip_index == 3 && i < 64),
            });
            builder
                .add_clip(24.0 + clip_index as f32, clip_index % 2 == 0, &raw, &meta)
                .unwrap();
        }
        let db = builder.build().unwrap();
        assert_eq!(db.num_frames(), 500);
        assert_eq!(db.index().large.len(), 10);
        assert_eq!(db.index().small.len(), 35);
        assert_eq!(db.index().large[6].header.valid_entry_mask, 0);
        for parent in &db.index().large {
            let clip = db.clip_ranges()[parent.clip_index as usize];
            assert!(parent.header.start >= clip.start && parent.header.stop <= clip.stop);
            for block in &db.index().small[parent.children.clone()] {
                assert!(block.start >= parent.header.start && block.stop <= parent.header.stop);
            }
        }
        let mut indexed = SearchScratch::new(db.schema());
        let mut exhaustive = SearchScratch::new(db.schema());
        let buffers = (indexed.normalized.as_ptr(), indexed.costs.as_ptr());
        let mut successful = 0;
        for i in 0..512 {
            let current = rng.next() % 500;
            let raw: [f32; 20] = core::array::from_fn(|_| rng.sample() + (i % 6) as f32 * 2.0);
            let weights: [f32; 8] = core::array::from_fn(|_| {
                if i % 13 == 0 {
                    0.0
                } else {
                    (rng.next() % 8) as f32 * 0.25
                }
            });
            let history: [u32; 12] = core::array::from_fn(|_| rng.next() % 500);
            let query = SearchQuery {
                raw_query: &raw,
                required_tags: if i % 17 == 0 {
                    1 << 63
                } else if i % 5 == 0 {
                    1 << (32 + i % 4)
                } else {
                    u64::from(rng.next() & 3)
                },
                forbidden_tags: u64::from(rng.next() & 12),
                continuing_frame: (i % 7 != 0).then_some(current),
                continuing_pose_cost_bias: -2.0,
                min_jump_frames: rng.next() % 20,
                ignore_clip_end_frames: rng.next() % 25,
                reselect_history: &history,
                reselect_penalty: 4.5,
                channel_weight_overrides: Some(&weights),
            };
            let fast = search_aabb(&db, &query, &mut indexed);
            let oracle = search_exact_bruteforce(&db, &query, &mut exhaustive);
            assert_eq!(fast, oracle, "query {i}");
            if let Some(hit) = fast {
                successful += 1;
                assert_eq!(
                    hit.total_cost.to_bits(),
                    oracle.unwrap().total_cost.to_bits()
                );
                let breakdown = hit.breakdown;
                // The score and channel diagnostics round independently.
                let channels: f64 = breakdown.channel_costs.iter().copied().map(f64::from).sum();
                let total = channels
                    + f64::from(breakdown.continuing_bias)
                    + f64::from(breakdown.reselect_penalty);
                assert!(
                    (f64::from(hit.total_cost) - total).abs()
                        <= f64::from(f32::EPSILON) * (channels + total.abs())
                );
                let meta = db.frame_meta(hit.frame_index).unwrap();
                assert!(query.accepts(meta.tags));
                assert!(!meta.block_transition || query.continuing_frame == Some(hit.frame_index));
            }
            assert_eq!(
                buffers,
                (indexed.normalized.as_ptr(), indexed.costs.as_ptr())
            );
        }
        assert!(successful > 400);
    }

    #[test]
    fn biased_continuation_precedes_pruning_and_ties_use_lowest_index() {
        let mut builder = MotionDatabaseBuilder::new(scalar_schema());
        builder.add_clip(30.0, true, &[0.0; 64], &[]).unwrap();
        builder.add_clip(30.0, true, &[1.0; 64], &[]).unwrap();
        let db = builder.build().unwrap();
        let mut scratch = SearchScratch::new(db.schema());
        // Second block's bound (1.5625) exceeds the best external cost (0.5625).
        let mut q = SearchQuery {
            continuing_frame: Some(127),
            continuing_pose_cost_bias: -2.0,
            ..SearchQuery::new(&[0.375])
        };
        let hit = search_aabb(&db, &q, &mut scratch).unwrap();
        assert_eq!((hit.frame_index, hit.total_cost), (127, -0.4375));
        q.continuing_pose_cost_bias = -1.0;
        assert_eq!(search_aabb(&db, &q, &mut scratch).unwrap().frame_index, 0);
        q.reselect_history = &[0, 1];
        q.reselect_penalty = 1.0;
        assert_eq!(search_aabb(&db, &q, &mut scratch).unwrap().frame_index, 2);
        q.min_jump_frames = 126;
        assert_eq!(search_aabb(&db, &q, &mut scratch).unwrap().frame_index, 127);
        q.required_tags = 1;
        assert!(search_aabb(&db, &q, &mut scratch).is_none());
    }

    #[test]
    fn malformed_queries_fail_closed() {
        let mut builder = MotionDatabaseBuilder::new(scalar_schema());
        builder.add_clip(30.0, true, &[0.0], &[]).unwrap();
        let db = builder.build().unwrap();
        let mut scratch = SearchScratch::new(db.schema());
        let q = SearchQuery::new(&[0.0]);
        for invalid in [
            SearchQuery::new(&[]),
            SearchQuery::new(&[f32::NAN]),
            SearchQuery {
                reselect_penalty: -0.1,
                ..q
            },
            SearchQuery {
                continuing_pose_cost_bias: f32::NAN,
                ..q
            },
            SearchQuery {
                channel_weight_overrides: Some(&[-0.1]),
                ..q
            },
            SearchQuery {
                channel_weight_overrides: Some(&[]),
                ..q
            },
        ] {
            assert!(search_aabb(&db, &invalid, &mut scratch).is_none());
        }
    }

    #[test]
    fn public_costs_flush_only_after_ranking() {
        let mut builder = MotionDatabaseBuilder::new(scalar_schema());
        builder.add_clip(24., false, &[0., 1.], &[]).unwrap();
        let db = builder.build().unwrap();
        let mut scratch = SearchScratch::new(db.schema());
        let q = SearchQuery {
            channel_weight_overrides: Some(&[1e-20]),
            ..SearchQuery::new(&[0.75])
        };
        for search in [search_aabb, search_exact_bruteforce] {
            let result = search(&db, &q, &mut scratch).unwrap();
            assert_eq!(result.frame_index, 1);
            assert_eq!(result.total_cost.to_bits(), 0);
            assert_eq!(result.breakdown.channel_costs[0].to_bits(), 0);
        }
        assert_eq!(finite_f32(-1e-41).to_bits(), 0);
        assert_eq!(finite_f32(1e-30), 1e-30);
    }

    #[test]
    fn subnormal_overrides_disable_scoring_in_both_searches() {
        let mut builder = MotionDatabaseBuilder::new(scalar_schema());
        builder.add_clip(24., false, &[0., 1.], &[]).unwrap();
        let db = builder.build().unwrap();
        let mut scratch = SearchScratch::new(db.schema());
        for tiny in [f32::from_bits(1), f32::from_bits(0x007f_ffff)] {
            let q = SearchQuery {
                channel_weight_overrides: Some(&[tiny]),
                ..SearchQuery::new(&[1.])
            };
            assert_eq!(search_aabb(&db, &q, &mut scratch).unwrap().frame_index, 0);
            assert_eq!(
                search_exact_bruteforce(&db, &q, &mut scratch)
                    .unwrap()
                    .frame_index,
                0
            );
            assert_eq!(PlaybackWindow::frames(tiny, 24.), 0);
        }
    }

    #[test]
    fn integer_window_and_subnormal_ties_are_stable() {
        for rate in [50.0, 100.0] {
            assert_eq!(PlaybackWindow::frames(1.0 / rate, rate), 1);
            assert_eq!(PlaybackWindow::frames(3.0 / rate, rate), 3);
            assert_eq!(PlaybackWindow::frames(1.001 / rate, rate), 2);
        }
        let norm = crate::NormalizationSet::compute(&scalar_schema(), &[-2.0, 2.0]).unwrap();
        let mut b = MotionDatabaseBuilder::with_normalization(norm);
        b.add_clip(50.0, true, &[f32::MIN_POSITIVE, 0.0], &[])
            .unwrap();
        let db = b.build().unwrap();
        assert_eq!(db.features()[0].to_bits(), 0);
        let mut scratch = SearchScratch::new(db.schema());
        let q = SearchQuery::new(&[0.0]);
        assert_eq!(search_aabb(&db, &q, &mut scratch).unwrap().frame_index, 0);
        assert_eq!(
            search_exact_bruteforce(&db, &q, &mut scratch)
                .unwrap()
                .frame_index,
            0
        );
        scratch
            .prepare(&db, &SearchQuery::new(&[f32::MIN_POSITIVE]))
            .unwrap();
        assert_eq!(scratch.normalized[0].to_bits(), 0);
    }

    #[test]
    fn ranking_precedes_diagnostic_rounding() {
        let mut builder = MotionDatabaseBuilder::new(scalar_schema());
        // Separate blocks exercise both candidate ranking and pruning.
        builder.add_clip(30.0, true, &[0.0], &[]).unwrap();
        builder.add_clip(30.0, true, &[1.0], &[]).unwrap();
        let db = builder.build().unwrap();
        let mut scratch = SearchScratch::new(db.schema());
        // Normalized distances are 1.5 and 0.5. The second cost is one ninth
        // the first even when both reported values saturate or round to zero.
        for (weight, reported) in [(4e19, f32::MAX), (1e-23, 0.0)] {
            let q = SearchQuery {
                channel_weight_overrides: Some(&[weight]),
                ..SearchQuery::new(&[0.75])
            };
            for indexed in [true, false] {
                let hit = if indexed {
                    search_aabb(&db, &q, &mut scratch)
                } else {
                    search_exact_bruteforce(&db, &q, &mut scratch)
                }
                .unwrap();
                assert_eq!(hit.frame_index, 1);
                assert_eq!(hit.total_cost, reported);
                assert_eq!(hit.breakdown.channel_costs, &[reported]);
            }
        }
    }

    #[test]
    fn disabled_channel_skips_overflow_but_requires_finite_input() {
        let channel = scalar_schema().channels()[0];
        let mut builder = MotionDatabaseBuilder::new(
            FeatureSchema::new([
                channel,
                FeatureChannel {
                    name_id: 1,
                    ..channel
                },
            ])
            .unwrap(),
        );
        builder
            .add_clip(30.0, true, &[0.0, 0.0, 1.0, 1.0], &[])
            .unwrap();
        let db = builder.build().unwrap();
        let mut scratch = SearchScratch::new(db.schema());
        let q = SearchQuery {
            channel_weight_overrides: Some(&[0.0, 1.0]),
            ..SearchQuery::new(&[f32::MAX, 1.0])
        };
        let active = SearchQuery {
            channel_weight_overrides: None,
            ..q
        };
        assert_eq!(
            scratch.prepare(&db, &active),
            Err(MotionError::NonFiniteFeature)
        );
        assert_eq!(search_aabb(&db, &q, &mut scratch).unwrap().frame_index, 1);
        assert_eq!(scratch.normalized[0], 0.0);
        let bad = SearchQuery {
            raw_query: &[f32::INFINITY, 1.0],
            ..q
        };
        assert!(search_aabb(&db, &bad, &mut scratch).is_none());
    }

    #[test]
    fn playback_oracle_respects_clip_local_windows_and_forced_exit() {
        let mut builder = MotionDatabaseBuilder::new(scalar_schema());
        builder
            .add_clip(4.0, false, &[0., 1., 2., 3.], &[])
            .unwrap();
        builder
            .add_clip(8.0, false, &[4., 5., 6., 7.], &[])
            .unwrap();
        let db = builder.build().unwrap();
        let mut indexed = SearchScratch::new(db.schema());
        let mut oracle = SearchScratch::new(db.schema());
        // Origin 3 is adjacent to 4 but in a different clip. A quarter-second
        // tail removes one frame in clip zero and two in clip one.
        for (raw, continuing, jump, tail, expected) in [
            (4., Some(3), 1., 0., 4),
            (3., None, 1., 0., 4),
            (7., None, 0., 0.25, 5),
            (7., None, 0., 0., 7),
            (3., Some(3), 0., 0., 3),
            (2., None, 0., 0.25, 2),
        ] {
            let features = [raw];
            let query = SearchQuery {
                continuing_frame: continuing,
                ..SearchQuery::new(&features)
            };
            let window = PlaybackWindow {
                origin: Some(3),
                min_jump_sec: jump,
                ignore_end_sec: tail,
            };
            indexed.prepare(&db, &query).unwrap();
            oracle.prepare(&db, &query).unwrap();
            let fast = search_playback(&db, &query, &mut indexed, window).unwrap();
            let reference = search_prepared(&db, &query, &mut oracle, Some(window), false).unwrap();
            assert_eq!(fast, reference);
            assert_eq!(fast.frame_index, expected);
        }
    }
}
