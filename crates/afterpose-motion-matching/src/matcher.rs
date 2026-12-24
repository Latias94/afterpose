//! Playback, periodic search and Tier 1 rollback state.
//!
//! Use [`try_step_matcher`] to distinguish a rejected tick from a valid tick with no event.
//! Natural playback advances between searches. This example restores the first selection
//! after playing one sample at 8 Hz.
//!
//! ```
//! use afterpose_motion_matching::*;
//!
//! let schema = FeatureSchema::new([FeatureChannel {
//!     name_id: 0, kind: FeatureChannelKind::CustomScalar, weight: 1.0,
//! }])?;
//! let mut clips = MotionDatabaseBuilder::new(schema);
//! clips.add_clip(8.0, true, &[0.0, 1.0], &[])?;
//! let db = clips.build()?;
//! let mut scratch = SearchScratch::new(db.schema());
//! let policy = MatcherConfig { search_interval_sec: 0.5, ..Default::default() };
//! let mut state = MatcherState::try_new(&policy)?;
//! let query = SearchQuery::new(&[0.0]);
//! let first = try_step_matcher(&db, &policy, &mut state, &query, 0.0, &mut scratch)?;
//! assert!(first.unwrap().transitioned);
//! let snapshot = state.clone();
//! let next = try_step_matcher(&db, &policy, &mut state, &query, 0.125, &mut scratch)?;
//! assert!(next.is_none());
//! assert_eq!(state.current_frame(), Some(1));
//! state.try_copy_from(&snapshot)?;
//! assert_eq!(state.current_frame(), Some(0));
//! # Ok::<(), MotionError>(())
//! ```

use crate::{
    CostBreakdown, MotionDatabase, MotionError, SearchQuery, SearchScratch,
    aabb::{PlaybackWindow, search_playback, snap_cycles},
    schema::{flush_subnormal, nonnegative},
};
use alloc::{boxed::Box, vec::Vec};

const EMPTY: u32 = u32::MAX;
// Preserve boundary snapping for ordinary steps. Beyond this many cycles
// the f32 step itself has no fractional precision left.
const LARGE_STEP: f64 = (1_u32 << f32::MANTISSA_DIGITS) as f64;

/// Playback and transition policy. Durations and penalties must be finite and nonnegative, except
/// that the continuation bias may be negative. Subnormal values are treated as zero.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "MatcherConfigDto"))]
pub struct MatcherConfig {
    /// Seconds between searches. Zero searches every tick. Initialization and clip end force a
    /// search.
    pub search_interval_sec: f32,
    /// Minimum jump in seconds within the current clip, converted using that clip's rate.
    pub min_jump_sec: f32,
    /// Seconds at the end of each non-looping clip closed to external entry.
    pub ignore_clip_end_sec: f32,
    /// Signed addition to the natural playback score. A negative value discourages cuts.
    pub continuing_pose_cost_bias: f32,
    /// Remember jumps for this many playback ticks, including ticks without a search.
    pub reselect_cooldown_frames: usize,
    /// Cost added once when jumping back to a frame in the recent selection ring.
    pub reselect_penalty: f32,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct MatcherConfigDto {
    search_interval_sec: f32,
    min_jump_sec: f32,
    ignore_clip_end_sec: f32,
    continuing_pose_cost_bias: f32,
    reselect_cooldown_frames: usize,
    reselect_penalty: f32,
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
impl TryFrom<MatcherConfigDto> for MatcherConfig {
    type Error = MotionError;
    fn try_from(dto: MatcherConfigDto) -> Result<Self, Self::Error> {
        let config = Self {
            search_interval_sec: dto.search_interval_sec,
            min_jump_sec: dto.min_jump_sec,
            ignore_clip_end_sec: dto.ignore_clip_end_sec,
            continuing_pose_cost_bias: dto.continuing_pose_cost_bias,
            reselect_cooldown_frames: dto.reselect_cooldown_frames,
            reselect_penalty: dto.reselect_penalty,
        };
        config
            .valid()
            .then_some(config)
            .ok_or(MotionError::InvalidConfig)
    }
}

impl MatcherConfig {
    /// Bounds the cooldown ring to 256 KiB per character on every target.
    pub const MAX_COOLDOWN_FRAMES: usize = 65_536;

    fn valid(&self) -> bool {
        self.reselect_cooldown_frames <= Self::MAX_COOLDOWN_FRAMES
            && nonnegative(self.search_interval_sec)
            && nonnegative(self.min_jump_sec)
            && nonnegative(self.ignore_clip_end_sec)
            && self.continuing_pose_cost_bias.is_finite()
            && nonnegative(self.reselect_penalty)
    }
}

/// Tier 1 snapshot for one player, including fractional playback, search timing and cooldown
/// history. Restore against the same database and configuration.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(try_from = "MatcherSnapshot")
)]
#[doc(alias = "motion-matching")]
#[doc(alias = "rollback")]
pub struct MatcherState {
    current_frame: u32,
    current_clip: u32,
    /// Fraction of a frame in [0, 1).
    frame_time_remainder: f64,
    /// Seconds since the previous search, retaining periodic overshoot.
    search_timer: f64,
    recent_selected: Box<[u32]>,
    recent_cursor: usize,
    initialized: bool,
    ended: bool,
}

impl MatcherState {
    /// For trusted configuration. Use [`Self::try_new`] for fallible allocation.
    ///
    /// # Panics
    /// Panics on invalid configuration or if the cooldown ring cannot be allocated.
    pub fn new(config: &MatcherConfig) -> Self {
        Self::try_new(config).expect("invalid matcher configuration or insufficient memory")
    }

    /// Validate the policy and reserve the history ring. Returns [`MotionError::InvalidConfig`] or
    /// [`MotionError::AllocationFailed`] without creating partial state.
    pub fn try_new(config: &MatcherConfig) -> Result<Self, MotionError> {
        if !config.valid() {
            return Err(MotionError::InvalidConfig);
        }
        let mut recent = Vec::new();
        recent
            .try_reserve_exact(config.reselect_cooldown_frames)
            .map_err(|_| MotionError::AllocationFailed)?;
        recent.resize(config.reselect_cooldown_frames, EMPTY);
        Ok(Self {
            current_frame: 0,
            current_clip: 0,
            frame_time_remainder: 0.0,
            search_timer: 0.0,
            recent_selected: recent.into_boxed_slice(),
            recent_cursor: 0,
            initialized: false,
            ended: false,
        })
    }
    /// Clear playback and cooldown history in place.
    pub fn reset(&mut self) {
        self.recent_selected.fill(EMPTY);
        self.recent_cursor = 0;
        self.current_frame = 0;
        self.current_clip = 0;
        self.frame_time_remainder = 0.0;
        self.search_timer = 0.0;
        self.initialized = false;
        self.ended = false;
    }
    /// Global playback frame, or `None` until a first match succeeds.
    pub fn current_frame(&self) -> Option<u32> {
        self.initialized.then_some(self.current_frame)
    }
    /// Index into [`MotionDatabase::clip_ranges`], or `None` before selection.
    pub fn current_clip(&self) -> Option<u32> {
        self.initialized.then_some(self.current_clip)
    }
    /// Fraction of the current sample interval already played, in `[0, 1)` frames.
    pub fn frame_time_remainder(&self) -> f64 {
        self.frame_time_remainder
    }
    /// Elapsed seconds retained toward the next periodic search, including overshoot.
    pub fn search_timer(&self) -> f64 {
        self.search_timer
    }

    /// Restore in place. Use [`Self::try_copy_from`] for untrusted snapshots.
    ///
    /// # Panics
    /// Panics if the snapshots have different cooldown capacities.
    pub fn copy_from(&mut self, snapshot: &Self) {
        self.try_copy_from(snapshot)
            .expect("mismatched matcher cooldown capacity");
    }

    /// Restore without allocating. A cooldown capacity mismatch returns
    /// [`MotionError::InvalidState`] and leaves the destination untouched.
    /// Use [`Self::validate_for`] to check compatibility with the playback database.
    pub fn try_copy_from(&mut self, snapshot: &Self) -> Result<(), MotionError> {
        if self.recent_selected.len() != snapshot.recent_selected.len() {
            return Err(MotionError::InvalidState);
        }
        self.recent_selected
            .copy_from_slice(&snapshot.recent_selected);
        self.recent_cursor = snapshot.recent_cursor;
        self.current_frame = snapshot.current_frame;
        self.current_clip = snapshot.current_clip;
        self.frame_time_remainder = snapshot.frame_time_remainder;
        self.search_timer = snapshot.search_timer;
        self.initialized = snapshot.initialized;
        self.ended = snapshot.ended;
        Ok(())
    }

    /// Check database-dependent invariants after loading a snapshot.
    pub fn validate_for(
        &self,
        db: &MotionDatabase,
        config: &MatcherConfig,
    ) -> Result<(), MotionError> {
        if !config.valid() {
            return Err(MotionError::InvalidConfig);
        }
        let interval = f64::from(flush_subnormal(config.search_interval_sec));
        if (interval == 0.0 && self.search_timer != 0.0)
            || (interval > 0.0 && !(0.0..interval).contains(&self.search_timer))
            || (self.ended
                && (!self.initialized
                    || self.frame_time_remainder != 0.0
                    || self.search_timer != 0.0))
            || self.recent_selected.len() != config.reselect_cooldown_frames
            || self
                .recent_selected
                .iter()
                .any(|&i| i != EMPTY && i >= db.num_frames())
            || (self.initialized
                && !db
                    .clip_ranges()
                    .get(self.current_clip as usize)
                    .is_some_and(|c| {
                        (c.start..c.stop).contains(&self.current_frame)
                            && (!self.ended || (!c.looping && self.current_frame == c.stop - 1))
                    }))
        {
            return Err(MotionError::InvalidState);
        }
        Ok(())
    }

    fn record(&mut self, jump: Option<u32>) {
        if !self.recent_selected.is_empty() {
            self.recent_selected[self.recent_cursor] = jump.unwrap_or(EMPTY);
            self.recent_cursor = (self.recent_cursor + 1) % self.recent_selected.len();
        }
    }

    fn advance(&mut self, db: &MotionDatabase, dt: f32) {
        if self.ended || !self.initialized || dt == 0.0 {
            return;
        }
        let clip = db.clip_ranges()[self.current_clip as usize];
        // The product of two f32 values is exact in f64. Strip full loops
        // before adding the saved fraction, which can be smaller than one ulp.
        let mut advance = f64::from(dt) * f64::from(clip.sample_rate);
        if clip.looping && advance >= LARGE_STEP {
            advance %= f64::from(clip.stop - clip.start);
        }
        let frames = snap_cycles(self.frame_time_remainder + advance);
        self.frame_time_remainder = frames % 1.0;
        let whole = frames - self.frame_time_remainder;
        if clip.looping {
            let len = u64::from(clip.stop - clip.start);
            let offset = u64::from(self.current_frame - clip.start);
            self.current_frame = clip.start + ((offset + (whole % len as f64) as u64) % len) as u32;
        } else {
            // The final sample owns [stop - 1, stop), just like every other frame.
            let next = self.current_frame.saturating_add(whole as u32);
            self.ended = next >= clip.stop;
            self.current_frame = next.min(clip.stop - 1);
            if self.ended {
                self.frame_time_remainder = 0.0;
            }
        }
    }
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct MatcherSnapshot {
    current_frame: u32,
    current_clip: u32,
    frame_time_remainder: f64,
    search_timer: f64,
    #[serde(deserialize_with = "deserialize_recent")]
    recent_selected: Box<[u32]>,
    recent_cursor: usize,
    initialized: bool,
    ended: bool,
}

#[cfg(feature = "serde")]
fn deserialize_recent<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Box<[u32]>, D::Error> {
    use serde::de::{Error, SeqAccess, Visitor};
    struct Recent;
    impl<'de> Visitor<'de> for Recent {
        type Value = Box<[u32]>;
        fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            write!(
                f,
                "at most {} cooldown entries",
                MatcherConfig::MAX_COOLDOWN_FRAMES
            )
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let hint = seq.size_hint().unwrap_or(0);
            if hint > MatcherConfig::MAX_COOLDOWN_FRAMES {
                return Err(A::Error::invalid_length(hint, &self));
            }
            let mut entries = Vec::with_capacity(hint.min(1024));
            while let Some(frame) = seq.next_element::<u32>()? {
                if entries.len() == MatcherConfig::MAX_COOLDOWN_FRAMES {
                    return Err(A::Error::invalid_length(entries.len() + 1, &self));
                }
                entries.push(frame);
            }
            Ok(entries.into_boxed_slice())
        }
    }
    d.deserialize_seq(Recent)
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
impl TryFrom<MatcherSnapshot> for MatcherState {
    type Error = MotionError;
    fn try_from(s: MatcherSnapshot) -> Result<Self, Self::Error> {
        if !(0.0..1.0).contains(&s.frame_time_remainder)
            || !(0.0..f64::from(f32::MAX)).contains(&s.search_timer)
            || s.recent_selected.len() > MatcherConfig::MAX_COOLDOWN_FRAMES
            || (s.ended
                && (!s.initialized || s.frame_time_remainder != 0.0 || s.search_timer != 0.0))
            || s.current_frame == EMPTY
            || s.current_clip > s.current_frame
            || s.recent_cursor >= s.recent_selected.len().max(1)
            || (!s.initialized
                && (s.current_frame != 0
                    || s.current_clip != 0
                    || s.frame_time_remainder != 0.0
                    || s.search_timer != 0.0
                    || s.recent_cursor != 0
                    || s.recent_selected.iter().any(|&i| i != EMPTY)))
        {
            return Err(MotionError::InvalidState);
        }
        Ok(Self {
            current_frame: s.current_frame,
            current_clip: s.current_clip,
            frame_time_remainder: s.frame_time_remainder,
            search_timer: s.search_timer,
            recent_selected: s.recent_selected,
            recent_cursor: s.recent_cursor,
            initialized: s.initialized,
            ended: s.ended,
        })
    }
}

/// Successful search result for one tick, borrowing costs from [`SearchScratch`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatchEvent<'a> {
    /// Global frame to sample for this tick.
    pub frame: u32,
    /// True on initial selection or a jump away from natural playback.
    pub transitioned: bool,
    /// Winning squared-distance score after the continuation or cooldown adjustment.
    pub total_cost: f32,
    /// Per-channel errors and the winning frame's cost adjustments.
    pub breakdown: CostBreakdown<'a>,
}

/// Advance playback and emit an event on a successful search. Read
/// [`MatcherState::current_frame`] for the pose on intervening ticks. The first
/// selection counts as a transition. Playback owns the query's continuation,
/// timing and history fields. The caller supplies features, tags and weights.
/// Returns `None` for invalid input, an unscheduled search or no eligible frame.
/// Use [`try_step_matcher`] to distinguish errors.
#[doc(alias = "motion-matching")]
pub fn step_matcher<'s>(
    db: &MotionDatabase,
    config: &MatcherConfig,
    state: &mut MatcherState,
    query: &SearchQuery<'_>,
    dt: f32,
    scratch: &'s mut SearchScratch,
) -> Option<MatchEvent<'s>> {
    try_step_matcher(db, config, state, query, dt, scratch)
        .ok()
        .flatten()
}

/// Fallible [`step_matcher`]. Invalid input leaves the entire playback state
/// untouched, including on ticks where no search would have been scheduled.
/// `dt` must be finite and nonnegative in seconds. `Ok(None)` allows playback to
/// advance without selecting a new frame.
pub fn try_step_matcher<'s>(
    db: &MotionDatabase,
    config: &MatcherConfig,
    state: &mut MatcherState,
    query: &SearchQuery<'_>,
    dt: f32,
    scratch: &'s mut SearchScratch,
) -> Result<Option<MatchEvent<'s>>, MotionError> {
    let dt = flush_subnormal(dt);
    if !nonnegative(dt) {
        return Err(MotionError::InvalidQuery);
    }
    state.validate_for(db, config)?;
    scratch.prepare(db, query)?;
    state.advance(db, dt);
    let ended = state.ended;
    let interval = f64::from(flush_subnormal(config.search_interval_sec));
    let dt = f64::from(dt);
    let reduced = interval > 0.0 && dt >= interval * LARGE_STEP;
    let elapsed = state.search_timer + if reduced { dt % interval } else { dt };
    let cycles = if interval > 0.0 {
        snap_cycles(elapsed / interval)
    } else {
        0.0
    };
    if state.initialized && !ended && interval > 0.0 && !reduced && cycles < 1.0 {
        state.search_timer = elapsed;
        state.record(None);
        return Ok(None);
    }
    state.search_timer = if !state.initialized || ended || cycles % 1.0 == 0.0 {
        0.0
    } else {
        elapsed % interval
    };
    let origin = state.current_frame();
    let window = PlaybackWindow {
        origin,
        min_jump_sec: config.min_jump_sec,
        ignore_end_sec: config.ignore_clip_end_sec,
    };
    let playback = SearchQuery {
        continuing_frame: if ended { None } else { origin },
        continuing_pose_cost_bias: config.continuing_pose_cost_bias,
        reselect_history: &state.recent_selected,
        reselect_penalty: config.reselect_penalty,
        ..*query
    };
    let Some(hit) = search_playback(db, &playback, scratch, window) else {
        if state.initialized {
            state.record(None);
        }
        return Ok(None);
    };
    let frame = hit.frame_index;
    let transitioned = Some(frame) != origin;
    if transitioned {
        state.current_frame = frame;
        state.current_clip = db.clip_index(frame);
        state.frame_time_remainder = 0.0;
        state.initialized = true;
        state.ended = false;
    }
    state.record(transitioned.then_some(frame));
    Ok(Some(MatchEvent {
        frame,
        transitioned,
        total_cost: hit.total_cost,
        breakdown: hit.breakdown,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MotionDatabaseBuilder, MotionFrameMeta, scalar_schema, search_aabb};
    use alloc::vec::Vec;

    fn database() -> MotionDatabase {
        let mut builder = MotionDatabaseBuilder::new(scalar_schema());
        let meta: [MotionFrameMeta; 6] = core::array::from_fn(|i| MotionFrameMeta {
            tags: 1,
            block_transition: (1..4).contains(&i),
            ..Default::default()
        });
        builder
            .add_clip(8.0, false, &[0., 1., 2., 3., 4., 5.], &meta)
            .unwrap();
        builder
            .add_clip(16.0, true, &[6., 7., 8., 9.], &[])
            .unwrap();
        builder.build().unwrap()
    }

    #[test]
    fn only_playback_can_enter_blocked_frames() {
        let db = database();
        let mut scratch = SearchScratch::new(db.schema());
        let config = MatcherConfig {
            continuing_pose_cost_bias: -2.0,
            ..Default::default()
        };
        let mut state = MatcherState::new(&config);
        for i in 0..5 {
            let raw = [i as f32];
            let query = SearchQuery::new(&raw);
            let external = search_aabb(&db, &query, &mut scratch).unwrap();
            assert!(
                !db.frame_meta(external.frame_index)
                    .unwrap()
                    .block_transition
            );
            let event =
                step_matcher(&db, &config, &mut state, &query, 0.125, &mut scratch).unwrap();
            assert_eq!(event.frame, i);
            assert_eq!(event.transitioned, i == 0);
            assert_eq!(event.total_cost, if i == 0 { 0.0 } else { -2.0 });
        }
    }

    #[test]
    fn forced_search_loop_wrap_and_clip_local_seconds() {
        let db = database();
        let mut scratch = SearchScratch::new(db.schema());
        let config = MatcherConfig {
            search_interval_sec: 10.0,
            ignore_clip_end_sec: 0.25,
            min_jump_sec: 1.0,
            continuing_pose_cost_bias: -100.0,
            ..Default::default()
        };
        let mut state = MatcherState::new(&config);
        let start = SearchQuery {
            required_tags: 1,
            ..SearchQuery::new(&[5.0])
        };
        // Last two frames excluded, 1..4 blocked, only frame zero is enterable.
        let first = step_matcher(&db, &config, &mut state, &start, 0.0, &mut scratch).unwrap();
        assert_eq!(first.frame, 0);
        let goal = SearchQuery::new(&[9.0]);
        assert!(step_matcher(&db, &config, &mut state, &goal, 0.5625, &mut scratch).is_none());
        assert_eq!(state.current_frame(), Some(4));
        assert_eq!(state.frame_time_remainder(), 0.5);
        for dt in [0.0625, 0.0, 0.0625] {
            assert!(step_matcher(&db, &config, &mut state, &goal, dt, &mut scratch).is_none());
            assert_eq!(state.current_frame(), Some(5));
        }
        let jump = step_matcher(&db, &config, &mut state, &goal, 0.0625, &mut scratch).unwrap();
        assert_eq!(jump.frame, 9);
        assert!(jump.transitioned);
        assert_eq!(state.current_clip(), Some(1));
        assert!(step_matcher(&db, &config, &mut state, &goal, 0.5625, &mut scratch).is_none());
        assert_eq!(state.current_frame(), Some(6));
    }

    #[test]
    fn reselect_penalty_expires_in_ticks() {
        let db = database();
        let config = MatcherConfig {
            reselect_cooldown_frames: 2,
            reselect_penalty: 20.0,
            ..Default::default()
        };
        let mut state = MatcherState::new(&config);
        let mut scratch = SearchScratch::new(db.schema());
        let mut select = |v| {
            step_matcher(
                &db,
                &config,
                &mut state,
                &SearchQuery::new(&[v]),
                0.0,
                &mut scratch,
            )
            .unwrap()
            .frame
        };
        assert_eq!(select(6.0), 6);
        assert_eq!(select(9.0), 9);
        assert_ne!(select(6.0), 6);
        assert_eq!(select(6.0), 6);
    }

    #[test]
    fn rollback_replays_every_state_and_event_bit() {
        let db = database();
        let config = MatcherConfig {
            search_interval_sec: 0.07,
            min_jump_sec: 0.05,
            ignore_clip_end_sec: 0.08,
            continuing_pose_cost_bias: -0.12,
            reselect_cooldown_frames: 5,
            reselect_penalty: 0.75,
        };
        let mut state = MatcherState::new(&config);
        let mut scratch = SearchScratch::new(db.schema());
        let ring = state.recent_selected.as_ptr();
        let mut buffer = None;
        let mut tick = |state: &mut MatcherState, i: u32| {
            let value = [(i * 13 % 29) as f32 / 3.0];
            let event = step_matcher(
                &db,
                &config,
                state,
                &SearchQuery::new(&value),
                if i % 3 == 0 { 0.09 } else { 0.025 },
                &mut scratch,
            );
            assert_eq!(state.recent_selected.as_ptr(), ring);
            let bits = event.map(|e| {
                let costs = e.breakdown.channel_costs;
                let storage = (costs.as_ptr(), costs.len());
                assert_eq!(*buffer.get_or_insert(storage), storage);
                (
                    e.frame,
                    e.transitioned,
                    e.total_cost.to_bits(),
                    costs[0].to_bits(),
                    e.breakdown.continuing_bias.to_bits(),
                    e.breakdown.reselect_penalty.to_bits(),
                )
            });
            (
                bits,
                state.clone(),
                state.frame_time_remainder.to_bits(),
                state.search_timer.to_bits(),
            )
        };
        for i in 1..=20 {
            tick(&mut state, i);
        }
        let snapshot = state.clone();
        #[cfg(feature = "serde")]
        let snapshot =
            serde_json::from_slice::<MatcherState>(&serde_json::to_vec(&snapshot).unwrap())
                .unwrap();
        let reference: Vec<_> = (21..=60).map(|i| tick(&mut state, i)).collect();
        assert!(reference.iter().any(|v| v.0.is_some()));
        assert!(reference.iter().any(|v| v.0.is_none()));
        state.copy_from(&snapshot);
        for (i, expected) in (21..=60).zip(reference) {
            assert_eq!(tick(&mut state, i), expected);
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn corrupted_snapshots_are_rejected() {
        let config = MatcherConfig {
            reselect_cooldown_frames: 3,
            ..Default::default()
        };
        let image = serde_json::to_value(MatcherState::new(&config)).unwrap();
        for (key, value) in [
            ("current_frame", 1),
            ("current_clip", 1),
            ("frame_time_remainder", 1),
            ("search_timer", -1),
            ("recent_cursor", 3),
            ("unknown", 1),
        ] {
            let mut corrupt = image.clone();
            corrupt[key] = serde_json::json!(value);
            assert!(
                serde_json::from_value::<MatcherState>(corrupt).is_err(),
                "{key}"
            );
        }
        let mut incompatible = image.clone();
        incompatible["initialized"] = serde_json::json!(true);
        incompatible["current_frame"] = serde_json::json!(99);
        let state: MatcherState = serde_json::from_value(incompatible).unwrap();
        assert!(state.validate_for(&database(), &config).is_err());
        let mut missing_ended = image;
        missing_ended.as_object_mut().unwrap().remove("ended");
        assert!(serde_json::from_value::<MatcherState>(missing_ended).is_err());
    }

    #[test]
    fn subnormal_timing_matches_zero_for_entry_playback_and_reselection() {
        let mut builder = MotionDatabaseBuilder::new(scalar_schema());
        builder.add_clip(24., false, &[0., 1.], &[]).unwrap();
        let db = builder.build().unwrap();
        let mut scratch = SearchScratch::new(db.schema());
        for tiny in [0., f32::from_bits(1), f32::from_bits(0x007f_ffff)] {
            assert!(crate::ClipRange::new(0, 2, tiny, false).is_err());
            let cfg = MatcherConfig {
                search_interval_sec: tiny,
                min_jump_sec: tiny,
                ignore_clip_end_sec: tiny,
                ..Default::default()
            };
            let mut state = MatcherState::new(&cfg);
            for _ in 0..2 {
                let hit = try_step_matcher(
                    &db,
                    &cfg,
                    &mut state,
                    &SearchQuery::new(&[1.]),
                    tiny,
                    &mut scratch,
                )
                .unwrap()
                .unwrap();
                assert_eq!(hit.frame, 1);
                assert_eq!(
                    (state.frame_time_remainder(), state.search_timer()),
                    (0., 0.)
                );
                state.validate_for(&db, &cfg).unwrap();
            }
        }
    }

    #[test]
    fn huge_loop_and_search_step_preserves_both_fractions() {
        let mut builder = MotionDatabaseBuilder::new(scalar_schema());
        builder.add_clip(1., true, &[0.; 3], &[]).unwrap();
        let db = builder.build().unwrap();
        let cfg = MatcherConfig {
            search_interval_sec: 1.,
            continuing_pose_cost_bias: -1.,
            ..Default::default()
        };
        let mut scratch = SearchScratch::new(db.schema());
        let mut state = MatcherState::new(&cfg);
        for (dt, due) in [(0., true), (0.75, false), ((1_u64 << 52) as f32, true)] {
            assert_eq!(
                step_matcher(
                    &db,
                    &cfg,
                    &mut state,
                    &SearchQuery::new(&[0.]),
                    dt,
                    &mut scratch
                )
                .is_some(),
                due
            );
        }
        assert_eq!(state.current_frame(), Some(1));
        assert_eq!(
            (state.frame_time_remainder(), state.search_timer()),
            (0.75, 0.75)
        );
    }

    #[test]
    fn mixed_rate_boundaries_and_periodic_search_are_tick_exact() {
        for (rate, hz) in [(24, 50), (24, 100), (50, 50), (100, 100), (1, 50)] {
            let mut builder = MotionDatabaseBuilder::new(scalar_schema());
            builder
                .add_clip(rate as f32, true, &[0.; 128], &[])
                .unwrap();
            let db = builder.build().unwrap();
            let cfg = MatcherConfig {
                search_interval_sec: 1.,
                continuing_pose_cost_bias: -1.,
                ..Default::default()
            };
            let mut scratch = SearchScratch::new(db.schema());
            let mut state = MatcherState::new(&cfg);
            let mut step = |state: &mut MatcherState, dt| {
                step_matcher(&db, &cfg, state, &SearchQuery::new(&[0.]), dt, &mut scratch).is_some()
            };
            assert!(step(&mut state, 0.));
            let mut early = state.clone();
            assert!(!step(&mut early, 0.999));
            assert_eq!(early.current_frame(), Some(rate - 1));
            for tick in 1..=hz {
                assert_eq!(
                    step(&mut state, 1. / hz as f32),
                    tick == hz,
                    "search {hz} Hz tick {tick}"
                );
                assert_eq!(
                    state.current_frame(),
                    Some(tick * rate / hz),
                    "{rate}/{hz} tick {tick}"
                );
            }
            assert_eq!(
                (state.frame_time_remainder(), state.search_timer()),
                (0., 0.)
            );
        }
    }

    #[test]
    fn fractional_clocks_hit_frame_and_search_boundaries() {
        for (rate, ticks) in [(60.0, 12), (30.0, 24)] {
            let mut builder = MotionDatabaseBuilder::new(scalar_schema());
            builder.add_clip(rate, true, &[0.; 128], &[]).unwrap();
            let db = builder.build().unwrap();
            let config = MatcherConfig {
                search_interval_sec: 1.0,
                continuing_pose_cost_bias: -1.0,
                ..Default::default()
            };
            let mut state = MatcherState::try_new(&config).unwrap();
            let mut scratch = SearchScratch::new(db.schema());
            let mut step = |state: &mut MatcherState, dt| {
                step_matcher(
                    &db,
                    &config,
                    state,
                    &SearchQuery::new(&[0.]),
                    dt,
                    &mut scratch,
                )
                .is_some()
            };
            assert!(step(&mut state, 0.0));
            let initial = state.clone();
            for i in 1..=ticks {
                assert!(!step(&mut state, 1.0 / 144.0));
                assert_eq!(state.current_frame(), Some(i * 5 / ticks));
            }
            assert_eq!(state.current_frame(), Some(5));
            state.try_copy_from(&initial).unwrap();
            for i in 1..=60 {
                assert_eq!(step(&mut state, 1.0 / 60.0), i == 60);
            }
            assert_eq!(state.current_frame(), Some(rate as u32));
        }
    }

    #[test]
    fn failed_forced_search_stays_ended_across_restore_and_zero_dt() {
        let mut builder = MotionDatabaseBuilder::new(scalar_schema());
        builder.add_clip(4.0, false, &[0.0], &[]).unwrap();
        builder.add_clip(4.0, true, &[1.0], &[]).unwrap();
        let db = builder.build().unwrap();
        let cfg = MatcherConfig {
            continuing_pose_cost_bias: -100.0,
            reselect_cooldown_frames: 3,
            ..Default::default()
        };
        let mut state = MatcherState::new(&cfg);
        let ring = state.recent_selected.as_ptr();
        let mut scratch = SearchScratch::new(db.schema());
        let q = SearchQuery::new(&[0.0]);
        assert_eq!(
            step_matcher(&db, &cfg, &mut state, &q, 0.0, &mut scratch)
                .unwrap()
                .frame,
            0
        );
        let blocked = SearchQuery {
            required_tags: 1,
            ..q
        };
        assert!(step_matcher(&db, &cfg, &mut state, &blocked, 0.25, &mut scratch).is_none());
        assert!(state.ended);
        let saved = state.clone();
        #[cfg(feature = "serde")]
        let saved: MatcherState =
            serde_json::from_slice(&serde_json::to_vec(&saved).unwrap()).unwrap();
        state.reset();
        assert_eq!(state, MatcherState::new(&cfg));
        assert_eq!(ring, state.recent_selected.as_ptr());
        state.copy_from(&saved);
        let event = step_matcher(&db, &cfg, &mut state, &q, 0.0, &mut scratch).unwrap();
        assert_eq!(
            (event.frame, event.transitioned, state.ended),
            (1, true, false)
        );
        state.ended = true;
        assert!(state.validate_for(&db, &cfg).is_err());
    }

    #[test]
    fn same_rate_clock_and_timer_validation() {
        for rate in [50.0, 100.0] {
            let mut b = MotionDatabaseBuilder::new(scalar_schema());
            b.add_clip(rate, true, &[0.0; 4], &[]).unwrap();
            let db = b.build().unwrap();
            let mut scratch = SearchScratch::new(db.schema());
            let cfg = MatcherConfig {
                search_interval_sec: 1.0,
                ..Default::default()
            };
            let mut state = MatcherState::new(&cfg);
            for dt in [0.0, 1.0 / rate] {
                try_step_matcher(
                    &db,
                    &cfg,
                    &mut state,
                    &SearchQuery::new(&[0.0]),
                    dt,
                    &mut scratch,
                )
                .unwrap();
            }
            assert_eq!(
                (state.current_frame(), state.frame_time_remainder()),
                (Some(1), 0.0)
            );
            assert!(state.validate_for(&db, &MatcherConfig::default()).is_err());
            state.search_timer = 1.0;
            assert!(state.validate_for(&db, &cfg).is_err());
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn cooldown_decoder_stops_at_limit_before_trailing_data() {
        let n = MatcherConfig::MAX_COOLDOWN_FRAMES;
        let input = alloc::format!("[{}invalid]", "0,".repeat(n + 1));
        let err = deserialize_recent(&mut serde_json::Deserializer::from_str(&input)).unwrap_err();
        assert!(alloc::format!("{err}").contains("65536 cooldown entries"));
        let input = alloc::format!("[{}0]", "0,".repeat(n - 1));
        assert_eq!(
            deserialize_recent(&mut serde_json::Deserializer::from_str(&input))
                .unwrap()
                .len(),
            n
        );
    }

    #[test]
    fn single_frame_clip_owns_one_sample_period() {
        let mut builder = MotionDatabaseBuilder::new(scalar_schema());
        builder.add_clip(4., false, &[0.], &[]).unwrap();
        builder.add_clip(8., false, &[1.], &[]).unwrap();
        let db = builder.build().unwrap();
        let config = MatcherConfig {
            search_interval_sec: 10.,
            ..Default::default()
        };
        let mut state = MatcherState::new(&config);
        let mut scratch = SearchScratch::new(db.schema());
        let query = SearchQuery::new(&[0.]);
        for (dt, expected) in [
            (0., Some(0)),
            (0., None),
            (0.125, None),
            (0., None),
            (0.125, Some(1)),
            (0., None),
        ] {
            assert_eq!(
                step_matcher(&db, &config, &mut state, &query, dt, &mut scratch).map(|e| e.frame),
                expected
            );
        }
    }

    #[test]
    fn invalid_input_and_mismatched_restore_are_atomic() {
        let db = database();
        let config = MatcherConfig {
            search_interval_sec: 0.5,
            reselect_cooldown_frames: 3,
            ..Default::default()
        };
        let mut state = MatcherState::try_new(&config).unwrap();
        let mut scratch = SearchScratch::new(db.schema());
        let q = SearchQuery::new(&[0.]);
        step_matcher(&db, &config, &mut state, &q, 0., &mut scratch).unwrap();
        let saved = state.clone();
        for bad in [
            SearchQuery::new(&[]),
            SearchQuery::new(&[f32::NAN]),
            SearchQuery {
                channel_weight_overrides: Some(&[-1.]),
                ..q
            },
            SearchQuery {
                reselect_penalty: -1.,
                ..q
            },
        ] {
            for dt in [0.125, 1.] {
                assert!(
                    try_step_matcher(&db, &config, &mut state, &bad, dt, &mut scratch).is_err()
                );
                assert!(step_matcher(&db, &config, &mut state, &bad, dt, &mut scratch).is_none());
                assert_eq!(saved, state);
            }
        }
        assert!(
            state
                .try_copy_from(&MatcherState::new(&MatcherConfig::default()))
                .is_err()
        );
        assert_eq!(state, saved);
        for bad in [
            MatcherConfig {
                reselect_cooldown_frames: usize::MAX,
                ..config
            },
            MatcherConfig {
                min_jump_sec: -0.1,
                ..config
            },
        ] {
            assert!(MatcherState::try_new(&bad).is_err());
            #[cfg(feature = "serde")]
            assert!(
                serde_json::from_value::<MatcherConfig>(serde_json::to_value(bad).unwrap())
                    .is_err()
            );
        }
    }

    #[test]
    fn replay_restores_predictor_and_playback_together() {
        use crate::{
            FeatureChannel, FeatureChannelKind, FeatureSchema, TrajectoryPoint,
            TrajectoryPredictorConfig, TrajectoryPredictorState,
        };
        use afterpose::{CoordSystem, math::quat_from_axis_angle};
        use glam::{Quat, Vec3};
        let schema = FeatureSchema::new([FeatureChannel {
            name_id: 1,
            kind: FeatureChannelKind::TrajectoryPosition { horizon_sec: 0.25 },
            weight: 1.0,
        }])
        .unwrap();
        let mut builder = MotionDatabaseBuilder::new(schema);
        builder
            .add_clip(
                30.,
                true,
                &[0., 0., 0.5, 0., 0., 0.5, -0.5, 0., 0., -0.5],
                &[],
            )
            .unwrap();
        let db = builder.build().unwrap();
        let cfg = MatcherConfig {
            search_interval_sec: 0.03125,
            reselect_cooldown_frames: 6,
            reselect_penalty: 1.,
            ..Default::default()
        };
        let prediction = TrajectoryPredictorConfig {
            coord: CoordSystem::RH_Y_UP,
            position_halflife: 0.15,
            rotation_halflife: 0.5,
            horizons_sec: Box::new([0.25]),
        };
        let mut predictor = TrajectoryPredictorState {
            facing: quat_from_axis_angle(Vec3::Y, 3.),
            angular_velocity: Vec3::Y * 6.,
            ..Default::default()
        };
        let mut state = MatcherState::new(&cfg);
        let mut scratch = SearchScratch::new(db.schema());
        let mut tick = |i, state: &mut MatcherState, predictor: &mut TrajectoryPredictorState| {
            let dt = 1.0 / 128.0;
            let velocity = if i < 40 { Vec3::X } else { Vec3::Z } * 2.0;
            let goal = if i < 40 {
                Quat::IDENTITY
            } else {
                quat_from_axis_angle(Vec3::Y, 1.0)
            };
            predictor.advance(&prediction, velocity, goal, dt);
            let mut points = [TrajectoryPoint::default()];
            predictor.predict_into(&prediction, velocity, goal, &mut points);
            let (raw, _) = points[0].root_local(predictor, prediction.coord);
            let event =
                try_step_matcher(&db, &cfg, state, &SearchQuery::new(&raw), dt, &mut scratch)
                    .unwrap();
            let hit = event.map(|e| {
                (
                    e.frame,
                    e.transitioned,
                    e.total_cost.to_bits(),
                    e.breakdown.channel_costs[0].to_bits(),
                    e.breakdown.reselect_penalty.to_bits(),
                )
            });
            (*predictor, raw.map(f32::to_bits), state.clone(), hit)
        };
        for i in 1..=20 {
            tick(i, &mut state, &mut predictor);
        }
        assert!(predictor.facing.w < 0.0);
        let snapshot = (state.clone(), predictor);
        #[cfg(feature = "serde")]
        let snapshot: (MatcherState, TrajectoryPredictorState) =
            serde_json::from_slice(&serde_json::to_vec(&snapshot).unwrap()).unwrap();
        let reference: Vec<_> = (21..=60)
            .map(|i| tick(i, &mut state, &mut predictor))
            .collect();
        assert!(reference.iter().any(|entry| entry.3.is_some()));
        state.try_copy_from(&snapshot.0).unwrap();
        predictor = snapshot.1;
        for (i, expected) in (21..=60).zip(reference) {
            assert_eq!(tick(i, &mut state, &mut predictor), expected);
        }
    }
}
