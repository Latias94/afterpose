//! World-space accelerations sampled by simulation time, independent of traversal order.
//!
//! Combine constant wind, a seeded [`ProceduralWindConfig`] and timed [`WindGust`]s in
//! [`ExternalForceInput`]. Prepare procedural wind once per fixed tick and sample it at
//! normalized chain depths. A positive tip delay makes variations travel down the strand.

use super::ExternalSpringCollider;
use crate::math::{
    EPS, clamp, floor, sin, sin_cos, vec3_cross, vec3_normalize, vec3_normalize_or_zero,
};
use crate::skeleton::Radians;
use core::f32::consts::{PI, TAU};
use glam::Vec3;

pub(super) fn finite_force(v: Vec3) -> Vec3 {
    if v.is_finite() { v } else { Vec3::ZERO }
}

/// Finite-duration world-space acceleration with a linear attack and release.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WindGust {
    /// Simulation time in seconds when the gust begins.
    pub start_time: f32,
    /// Seconds to ramp from zero to peak strength.
    pub rise: f32,
    /// Seconds at peak strength before the release.
    pub hold: f32,
    /// Seconds to ramp back to zero.
    pub decay: f32,
    /// Peak signed acceleration in meters per second squared.
    pub strength: f32,
    /// World-space direction normalized on sampling. A zero vector produces no gust.
    pub direction: Vec3,
}

impl WindGust {
    /// A zero rise or decay gives an instantaneous edge.
    pub fn sample(&self, time: f32) -> Vec3 {
        let t = time - self.start_time;
        let rise = self.rise.max(0.0);
        let end = rise + self.hold.max(0.0);
        let envelope = if t < 0.0 {
            0.0
        } else if t < rise {
            t / rise
        } else if t < end {
            1.0
        } else if t < end + self.decay.max(0.0) {
            1.0 - (t - end) / self.decay
        } else {
            0.0
        };
        finite_force(vec3_normalize_or_zero(self.direction) * (self.strength * envelope))
    }
}

/// Time-based wind signal with periodic modulation and seeded, smoothly varying noise.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ProceduralWindConfig {
    /// World-space direction at the center of the variation cone.
    pub base_direction: Vec3,
    /// Steady acceleration before cycle modulation, in meters per second squared.
    pub constant_force: f32,
    /// Amplitude of the slow sinusoid in meters per second squared.
    pub sway_force: f32,
    /// Seconds per sway cycle. Non-finite or negligible periods suppress the wave.
    pub sway_period: f32,
    /// Amplitude of the ripple sinusoid in meters per second squared.
    pub ripple_force: f32,
    /// Seconds per ripple cycle. Non-finite or negligible periods suppress the wave.
    pub ripple_period: f32,
    /// Delay in seconds at normalized depth one.
    pub tip_phase_delay: f32,
    /// Lower multiplier for the combined wind strength.
    pub strength_cycle_min: f32,
    /// Upper multiplier for the combined wind strength.
    pub strength_cycle_max: f32,
    /// Seconds per strength cycle. Equal endpoints give constant gain.
    pub strength_cycle_period: f32,
    /// Amplitude of the signed noise contribution in meters per second squared.
    pub random_force: f32,
    /// Seconds between noise samples for strength and direction.
    pub random_period: f32,
    /// Maximum deviation from the base direction, clamped to `[0, π]` radians.
    pub direction_cone_half_angle: Radians,
    /// Seed selecting the repeatable noise sequence, independent of node order.
    pub seed: u32,
}

impl Default for ProceduralWindConfig {
    fn default() -> Self {
        Self {
            base_direction: Vec3::X,
            constant_force: 0.0,
            sway_force: 0.0,
            sway_period: 2.0,
            ripple_force: 0.0,
            ripple_period: 0.25,
            tip_phase_delay: 0.0,
            strength_cycle_min: 1.0,
            strength_cycle_max: 1.0,
            strength_cycle_period: 4.0,
            random_force: 0.0,
            random_period: 1.0,
            direction_cone_half_angle: Radians::ZERO,
            seed: 0,
        }
    }
}

// Fixed byte order for FNV-1a, then avalanche the low-entropy lattice coordinates.
fn lattice(seed: u32, channel: u32, cell: i32) -> f32 {
    let mut h = 0x811c9dc5u32;
    for word in [seed, channel, cell as u32] {
        for byte in word.to_le_bytes() {
            h = (h ^ u32::from(byte)).wrapping_mul(0x01000193);
        }
    }
    h = (h ^ (h >> 16)).wrapping_mul(0x7feb352d);
    h = (h ^ (h >> 15)).wrapping_mul(0x846ca68b);
    h ^= h >> 16;
    (h >> 8) as f32 * (2.0 / 16777216.0) - 1.0
}

/// A wind sample shared by all nodes at a fixed simulation time.
#[derive(Clone, Copy, Debug)]
pub struct PreparedWind {
    config: ProceduralWindConfig,
    time: f32,
    direction: Vec3,
    side: Vec3,
    up: Vec3,
    cone: f32,
    root: Vec3,
}

impl ProceduralWindConfig {
    /// Cache the direction basis and root sample at `time` seconds for reuse across depths.
    #[inline]
    pub fn prepare(&self, time: f32) -> PreparedWind {
        let direction = vec3_normalize_or_zero(self.base_direction);
        let cone = clamp(self.direction_cone_half_angle.get(), 0.0, PI);
        let side = if cone > 0.0 && direction != Vec3::ZERO {
            vec3_normalize(vec3_cross(
                direction,
                if direction.y.abs() < 0.9 {
                    Vec3::Y
                } else {
                    Vec3::X
                },
            ))
        } else {
            Vec3::ZERO
        };
        let mut wind = PreparedWind {
            config: *self,
            time,
            direction,
            side,
            up: vec3_cross(direction, side),
            cone,
            root: Vec3::ZERO,
        };
        wind.root = wind.sample_at(f64::from(time));
        wind
    }

    /// World acceleration at simulation time in seconds and depth clamped to `[0, 1]`.
    #[inline]
    pub fn sample(&self, time: f32, depth: f32) -> Vec3 {
        self.prepare(time).sample_depth(depth)
    }
}

impl PreparedWind {
    /// Phase delay shifts the entire signal, including the noise lattice and cone.
    /// The solver samples each distinct delayed depth once across all chains.
    #[inline]
    pub fn sample_depth(&self, depth: f32) -> Vec3 {
        let depth = clamp(depth, 0.0, 1.0);
        let delay = self.config.tip_phase_delay;
        if depth == 0.0 || delay == 0.0 {
            return self.root;
        }
        let t = self.time - depth * delay;
        // Preserve ordinary-time replay bits but never narrow an overflowing delay.
        self.sample_at(if t.is_finite() {
            f64::from(t)
        } else {
            f64::from(self.time) - f64::from(depth) * f64::from(delay)
        })
    }

    fn sample_at(&self, t: f64) -> Vec3 {
        let cfg = &self.config;
        let wave = |amplitude: f32, period: f32| {
            if amplitude == 0.0 || !period.is_finite() || period <= EPS {
                return 0.0;
            }
            let cycles = t / f64::from(period);
            let phase = if cycles.abs() < 1024.0 {
                cycles
            } else {
                (t % f64::from(period)) / f64::from(period)
            };
            amplitude * sin(TAU * phase as f32)
        };
        let noise = |channel| {
            if !cfg.random_period.is_finite() || cfg.random_period <= EPS {
                return 0.0;
            }
            let period = f64::from(cfg.random_period);
            let x = t / period;
            // The lattice wraps every 2^32 cells. Keep the fraction in f64 at large times.
            let (cell, a) = if x.abs() < 1024.0 {
                let x = x as f32;
                let i = floor(x);
                (i as i32, x - i)
            } else {
                let x = (t % (4294967296.0 * period)) / period;
                let i = x as i64 - i64::from(x % 1.0 < 0.0);
                (i as i32, (x - i as f64) as f32)
            };
            let left = lattice(cfg.seed, channel, cell);
            let right = lattice(cfg.seed, channel, cell.wrapping_add(1));
            left + (right - left) * (a * a * (3.0 - 2.0 * a))
        };
        let cycle = if cfg.strength_cycle_min == cfg.strength_cycle_max {
            cfg.strength_cycle_min
        } else {
            cfg.strength_cycle_min
                + (cfg.strength_cycle_max - cfg.strength_cycle_min)
                    * (0.5 + wave(0.5, cfg.strength_cycle_period))
        };
        let mut strength = cfg.constant_force
            + wave(cfg.sway_force, cfg.sway_period)
            + wave(cfg.ripple_force, cfg.ripple_period);
        if cfg.random_force != 0.0 {
            strength += cfg.random_force * noise(0);
        }
        let mut dir = self.direction;
        if self.cone > 0.0 && dir != Vec3::ZERO {
            let (s, c) = sin_cos(PI * noise(1));
            let (tilt, forward) = sin_cos(self.cone * noise(2));
            dir = dir * forward + (self.side * c + self.up * s) * tilt;
        }
        finite_force(dir * (strength * cycle))
    }
}

/// Borrowed inputs for one display frame. Gravity replaces the node's full acceleration.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExternalForceInput<'a> {
    /// Optional world-space acceleration in m/s² replacing all per-node gravity.
    pub global_gravity_override: Option<Vec3>,
    /// Uniform world-space wind acceleration in m/s², added before gusts.
    pub constant_wind: Vec3,
    /// Optional time- and depth-dependent contribution to world wind.
    pub procedural_wind: Option<&'a ProceduralWindConfig>,
    /// Gust envelopes evaluated in slice order at the same simulation time.
    pub gusts: &'a [WindGust],
    /// Additional world-space colliders tested against every active chain on this display frame.
    /// Empty by default. Invalid shapes and non-finite transforms are ignored.
    pub external_colliders: &'a [ExternalSpringCollider],
}

impl ExternalForceInput<'_> {
    /// Combine wind contributions in m/s² at `time` seconds and normalized depth. Non-finite sums
    /// fall back to zero. Gravity is handled separately.
    pub fn wind_at(&self, time: f32, depth: f32) -> Vec3 {
        let mut wind = self.constant_wind;
        if let Some(config) = self.procedural_wind {
            wind = finite_force(wind + config.sample(time, depth));
        }
        for gust in self.gusts {
            wind = finite_force(wind + gust.sample(time));
        }
        finite_force(wind)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extreme_phase_delay_and_overflowing_forces_stay_finite() {
        let mut cfg = ProceduralWindConfig {
            constant_force: 2.0,
            tip_phase_delay: -f32::MAX,
            random_period: f32::NAN,
            ..Default::default()
        };
        assert_eq!(cfg.sample(f32::MAX, 1.0), 2.0 * Vec3::X);
        cfg.random_period = 0.25;
        cfg.random_force = 1.0;
        cfg.sway_force = 0.5;
        assert_eq!(cfg.sample(f32::MAX, 1.0), cfg.sample(0.0, 0.0));
        cfg.constant_force = f32::MAX;
        let forces = ExternalForceInput {
            constant_wind: Vec3::X * f32::MAX,
            procedural_wind: Some(&cfg),
            ..Default::default()
        };
        assert!(forces.wind_at(f32::MAX, 1.0).is_finite());
    }

    #[cfg(feature = "deterministic")]
    #[test]
    fn prepared_wind_matches_original_delayed_signal_bits() {
        let wind = ProceduralWindConfig {
            base_direction: Vec3::new(0.8, 0.0, 0.6),
            constant_force: 2.5,
            sway_force: 1.5,
            sway_period: 2.4,
            ripple_force: 0.8,
            ripple_period: 0.7,
            tip_phase_delay: 0.15,
            strength_cycle_min: 0.5,
            strength_cycle_max: 1.4,
            strength_cycle_period: 3.5,
            random_force: 0.6,
            random_period: 0.4,
            direction_cone_half_angle: Radians::from_degrees(20.0),
            seed: 7,
        };
        for (tick, level, expected) in [
            (-7, 1, [1065712156, 1042018075, 1060005714]),
            (0, 0, [1075211647, 1049138640, 1067975174]),
            (47, 17, [1083061764, 1044121962, 1079084550]),
            (121, 32, [1053395101, 1027170796, 1053302534]),
        ] {
            let time = tick as f32 / 59.0;
            let depth = level as f32 / 32.0;
            let sample = wind.prepare(time).sample_depth(depth);
            assert_eq!(sample.to_array().map(f32::to_bits), expected);
            assert_eq!(
                wind.sample(time, depth).to_array().map(f32::to_bits),
                expected
            );
        }
    }

    #[test]
    fn trapezoid_and_zero_duration_edges() {
        let mut gust = WindGust {
            start_time: 1.0,
            rise: 1.0,
            hold: 1.0,
            decay: 2.0,
            strength: 4.0,
            direction: Vec3::Z * 2.0,
        };
        for (t, f) in [(0.0, 0.0), (1.5, 2.0), (2.5, 4.0), (4.0, 2.0), (5.0, 0.0)] {
            assert_eq!(gust.sample(t), Vec3::Z * f);
        }
        gust.rise = 0.0;
        gust.decay = 0.0;
        assert_eq!(gust.sample(1.0), Vec3::Z * 4.0);
        assert_eq!(gust.sample(2.0), Vec3::ZERO);
    }
    #[test]
    fn lattice_noise_is_bit_exact_in_reverse_order_and_delayed_at_tip() {
        let wind = ProceduralWindConfig {
            constant_force: 3.0,
            random_force: 1.0,
            random_period: 0.25,
            ripple_force: 0.25,
            sway_force: 0.1,
            tip_phase_delay: 0.5,
            seed: 42,
            direction_cone_half_angle: Radians(0.35),
            ..Default::default()
        };
        let bits = |t, depth| wind.sample(t, depth).to_array().map(f32::to_bits);
        let samples: [_; 128] = core::array::from_fn(|i| bits(i as f32 / 32.0, 1.0));
        assert_ne!(samples[0], samples[1]);
        for i in (0..128).rev() {
            let t = i as f32 / 32.0;
            assert_eq!(bits(t, 1.0), samples[i]);
            assert_eq!(bits(t - 0.5, 0.0), samples[i]);
        }
    }
}
