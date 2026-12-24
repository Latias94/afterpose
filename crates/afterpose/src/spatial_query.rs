//! Physics-engine-agnostic spatial query trait for Foot-Planting and environment probing.
//!
//! Implement [`SpatialQuery`] for a read-only view of the current physics tick, or
//! wrap a simple floor test in [`RaycastFn`]. Use the same space and distance units as
//! [`crate::Pose::model_lazy`]. Include [`CarrierId`] on moving supports so planted
//! feet can follow rotations as well as translations.

use alloc::boxed::Box;
use alloc::vec::Vec;
use glam::{Affine3A, Vec3};

/// Opaque generation-tagged identifier for a moving platform / vehicle / rigid body.
///
/// Used by Foot-Planting to anchor [`crate::foot_ik`] locks in carrier-local space so
/// feet do not slide on moving elevators, trains, or ships.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(transparent)]
pub struct CarrierId(
    /// Backend-defined handle bits. Preserve the generation when recording a tick.
    pub u64,
);

/// Result of a ground or obstacle probe.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RaycastHit {
    /// Distance along the cast direction (`0.0 <= distance <= max_distance`).
    pub distance: f32,
    /// Contact point in the query coordinate space (typically world space).
    pub point: Vec3,
    /// Unit surface normal at the contact point.
    pub normal: Vec3,
    /// Optional carrier ID when the hit surface belongs to a moving platform.
    pub carrier_id: Option<CarrierId>,
}

/// Explicit outcome for [`SpatialQuery::cast_sphere`] so solvers can distinguish an actual
/// miss from a backend that does not support sphere sweeps (and intentionally fall back to
/// dual-ray probing).
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SphereCastResult {
    /// The sweep found a surface, possibly at zero travel for an initial overlap.
    Hit(RaycastHit),
    /// The backend performed the sweep and found no contact in range.
    Miss,
    /// The caller may retry with rays because the backend has no sphere sweep.
    Unsupported,
}

/// Minimal spatial query abstraction decoupling `afterpose` from any physics engine.
///
/// ## Deterministic Rollback Contract
/// When re-simulating historical ticks in rollback netcode, the caller must pass a read-only
/// query view bound to that specific tick's physics state (or a [`RecordedSpatialQuery`])
/// with deterministic tie-breaking on equidistant hits.
pub trait SpatialQuery {
    /// Casts a ray from `origin` along `unit_dir` up to `max_distance`.
    fn cast_ray(&self, origin: Vec3, unit_dir: Vec3, max_distance: f32) -> Option<RaycastHit>;

    /// Casts a sphere of `radius` from `origin` along `unit_dir` up to `max_distance`.
    /// Default implementation returns [`SphereCastResult::Unsupported`], allowing Foot-Planting
    /// to switch deterministically to its dual-ray (ankle + toe) strategy.
    #[inline]
    fn cast_sphere(
        &self,
        _origin: Vec3,
        _radius: f32,
        _unit_dir: Vec3,
        _max_distance: f32,
    ) -> SphereCastResult {
        SphereCastResult::Unsupported
    }

    /// Queries the current world transform of a moving carrier hit by a previous probe.
    #[inline]
    fn carrier_transform(&self, _carrier_id: CarrierId) -> Option<Affine3A> {
        None
    }
}

/// Closure adapter implementing [`SpatialQuery`] for quick integration or analytical test floors.
pub struct RaycastFn<F>(
    /// Ray callback taking origin, unit direction and maximum travel in query units.
    pub F,
);

impl<F> core::fmt::Debug for RaycastFn<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("RaycastFn(..)")
    }
}

impl<F> SpatialQuery for RaycastFn<F>
where
    F: Fn(Vec3, Vec3, f32) -> Option<RaycastHit>,
{
    #[inline]
    fn cast_ray(&self, origin: Vec3, unit_dir: Vec3, max_distance: f32) -> Option<RaycastHit> {
        (self.0)(origin, unit_dir, max_distance)
    }
}

/// Recorded inputs for deterministic Tier 1 replay of ground probes.
///
/// Stores a sequential list of recorded ray/sphere responses and carrier transforms for one tick.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "RecordedSnapshot"))]
pub struct RecordedSpatialQuery {
    /// Ray responses in call order, including `None` for misses. Exhaustion yields `None`.
    pub ray_hits: Box<[Option<RaycastHit>]>,
    /// Sweep responses in call order. Exhaustion yields [`SphereCastResult::Unsupported`].
    pub sphere_hits: Box<[SphereCastResult]>,
    /// Sorted by `CarrierId` for deterministic O(log K) lookup without `HashMap`.
    carriers: Box<[(CarrierId, Affine3A)]>,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize, Default)]
#[serde(rename = "RecordedSpatialQuery", deny_unknown_fields)]
struct RecordedSnapshot {
    ray_hits: Box<[Option<RaycastHit>]>,
    sphere_hits: Box<[SphereCastResult]>,
    carriers: Box<[(CarrierId, Affine3A)]>,
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
impl TryFrom<RecordedSnapshot> for RecordedSpatialQuery {
    type Error = &'static str;

    fn try_from(s: RecordedSnapshot) -> Result<Self, Self::Error> {
        let hits = s
            .ray_hits
            .iter()
            .flatten()
            .chain(s.sphere_hits.iter().filter_map(|result| match result {
                SphereCastResult::Hit(hit) => Some(hit),
                _ => None,
            }));
        if !s.carriers.windows(2).all(|pair| pair[0].0 < pair[1].0)
            || !s.carriers.iter().all(|(_, frame)| frame.is_finite())
            || !hits.into_iter().all(|hit| {
                hit.distance.is_finite()
                    && hit.distance >= 0.
                    && hit.point.is_finite()
                    && (crate::math::vec3_length_sq(hit.normal) - 1.0).abs() <= 1e-3
            })
        {
            return Err("invalid recorded spatial query");
        }
        Ok(Self {
            ray_hits: s.ray_hits,
            sphere_hits: s.sphere_hits,
            carriers: s.carriers,
        })
    }
}

impl RecordedSpatialQuery {
    /// Sort carriers by ID, keeping the first transform for duplicate IDs.
    pub fn new(
        ray_hits: Vec<Option<RaycastHit>>,
        sphere_hits: Vec<SphereCastResult>,
        mut carriers: Vec<(CarrierId, Affine3A)>,
    ) -> Self {
        carriers.sort_by_key(|(id, _)| *id);
        carriers.dedup_by_key(|(id, _)| *id);
        Self {
            ray_hits: ray_hits.into_boxed_slice(),
            sphere_hits: sphere_hits.into_boxed_slice(),
            carriers: carriers.into_boxed_slice(),
        }
    }

    /// Unique carrier transforms in ascending ID order.
    pub fn carriers(&self) -> &[(CarrierId, Affine3A)] {
        &self.carriers
    }

    /// Creates a stateful cursor that replays the recorded responses in deterministic order.
    pub fn cursor(&self) -> RecordedQueryCursor<'_> {
        RecordedQueryCursor {
            recorded: self,
            ray_idx: core::cell::Cell::new(0),
            sphere_idx: core::cell::Cell::new(0),
        }
    }
}

/// Replay one tick of [`RecordedSpatialQuery`] responses through [`SpatialQuery`].
/// Rays and sweeps advance independent cursors regardless of the cast arguments.
/// Recreate the cursor at the start of each replay. Carrier lookups are keyed by ID.
#[derive(Debug)]
pub struct RecordedQueryCursor<'a> {
    recorded: &'a RecordedSpatialQuery,
    ray_idx: core::cell::Cell<usize>,
    sphere_idx: core::cell::Cell<usize>,
}

impl SpatialQuery for RecordedQueryCursor<'_> {
    fn cast_ray(&self, _origin: Vec3, _unit_dir: Vec3, _max_distance: f32) -> Option<RaycastHit> {
        let i = self.ray_idx.get();
        self.ray_idx.set(i + 1);
        self.recorded.ray_hits.get(i).copied().flatten()
    }

    fn cast_sphere(
        &self,
        _origin: Vec3,
        _radius: f32,
        _unit_dir: Vec3,
        _max_distance: f32,
    ) -> SphereCastResult {
        let i = self.sphere_idx.get();
        self.sphere_idx.set(i + 1);
        self.recorded
            .sphere_hits
            .get(i)
            .copied()
            .unwrap_or(SphereCastResult::Unsupported)
    }

    fn carrier_transform(&self, carrier_id: CarrierId) -> Option<Affine3A> {
        self.recorded
            .carriers
            .binary_search_by_key(&carrier_id, |(id, _)| *id)
            .ok()
            .map(|idx| self.recorded.carriers[idx].1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn recordings_keep_the_first_transform_per_id() {
        let a = (CarrierId(1), Affine3A::IDENTITY);
        let b = (CarrierId(2), Affine3A::from_translation(Vec3::X));
        let q = RecordedSpatialQuery::new(vec![], vec![], vec![b, a, (a.0, b.1)]);
        assert_eq!(q.carriers(), &[a, b]);
        assert_eq!(q.cursor().carrier_transform(a.0), Some(a.1));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn reject_unordered_duplicate_and_nonfinite_recordings() {
        use serde::Deserialize;
        use serde::de::value::{Error, MapDeserializer};
        let unknown = MapDeserializer::<_, Error>::new([("unknown", 0u8)].into_iter());
        let err = RecordedSpatialQuery::deserialize(unknown).unwrap_err();
        assert!(alloc::format!("{err}").contains("unknown field"));

        let a = (CarrierId(1), Affine3A::IDENTITY);
        let b = (CarrierId(2), Affine3A::IDENTITY);
        let bad = (CarrierId(3), Affine3A::from_translation(Vec3::NAN));
        for carriers in [[a, a], [b, a], [a, bad]] {
            assert!(
                RecordedSpatialQuery::try_from(RecordedSnapshot {
                    carriers: carriers.into(),
                    ..Default::default()
                })
                .is_err()
            );
        }
        let hit = RaycastHit {
            distance: 1.,
            point: Vec3::ZERO,
            normal: Vec3::Y,
            carrier_id: None,
        };
        for hit in [
            RaycastHit {
                normal: Vec3::ZERO,
                ..hit
            },
            RaycastHit {
                normal: Vec3::Y * 1.01,
                ..hit
            },
            RaycastHit {
                normal: Vec3::splat(f32::MAX),
                ..hit
            },
            RaycastHit {
                distance: f32::INFINITY,
                ..hit
            },
            RaycastHit {
                point: Vec3::NAN,
                ..hit
            },
            RaycastHit {
                normal: Vec3::NAN,
                ..hit
            },
        ] {
            assert!(
                RecordedSpatialQuery::try_from(RecordedSnapshot {
                    ray_hits: [Some(hit)].into(),
                    ..Default::default()
                })
                .is_err()
            );
            assert!(
                RecordedSpatialQuery::try_from(RecordedSnapshot {
                    sphere_hits: [SphereCastResult::Hit(hit)].into(),
                    ..Default::default()
                })
                .is_err()
            );
        }
    }
}
