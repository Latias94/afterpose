//! Use Baryx 3D (`baryx-3d` 0.8) as the [`SpatialQuery`] backend for
//! [foot planting](afterpose::foot_ik) and environment probing.
//!
//! Borrow a coherent [`QueryView3d`] after [`World3d::step`](baryx_3d::World3d::step) or
//! [`World3d::sync_queries`](baryx_3d::World3d::sync_queries) and wrap it in
//! [`BaryxSpatialQuery`]. By default [`BaryxSpatialQuery::new`] excludes trigger sensors
//! ([`solid_query_filter`]); supply a custom [`QueryFilter3d`] via
//! [`BaryxSpatialQuery::with_filter`] or exclude the character's controller body and ragdoll
//! bodies via [`BaryxSpatialQuery::exclude_body`] / [`BaryxSpatialQuery::exclude_bodies`].
//!
//! # Probe a static surface
//!
//! ```
//! use afterpose::SpatialQuery;
//! use afterpose_baryx::BaryxSpatialQuery;
//! use baryx_3d::{BodyDesc3d, Shape3d, ShapeDesc3d, Sphere3d, Vec3 as BVec3, World3d};
//! use glam::Vec3;
//!
//! let mut world = World3d::new();
//! let body = world.create_body(BodyDesc3d::static_at(BVec3::ZERO)).unwrap();
//! world
//!     .attach_shape(
//!         body,
//!         ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.0).unwrap())),
//!     )
//!     .unwrap();
//! let view = world.sync_queries().unwrap();
//! let query = BaryxSpatialQuery::new(view);
//! let hit = query.cast_ray(Vec3::Y * 2.0, Vec3::NEG_Y, 2.0).unwrap();
//! assert!((hit.distance - 1.0).abs() < 1e-5);
//! assert!((hit.normal - Vec3::Y).length() < 1e-5);
//! ```
//!
//! # Contact, inside-start, and sweep contract
//!
//! - **Allocation budget**: Ray casts, `project_point`, `carrier_transform`, and normal linear
//!   sphere sweeps (`ShapeCastStatus != Separating`) run with zero steady-state heap
//!   allocations. Only a separating initial contact that requires re-querying behind an
//!   overhead grazing surface allocates if more than 16 hits spill past Baryx's inline buffer.
//! - **Ray starting inside a solid (`t == 0.0`)**: When `WorldRayHit3d::started_inside` is
//!   set under `treat_convex_as_solid = true` (the default), the adapter calls
//!   [`baryx_3d::World3dCore::project_point`] to recover the true outward surface point and
//!   unit normal, falling back to the hit normal or `-unit_dir` only if no valid interior
//!   projection exists. When the caller explicitly configures `treat_convex_as_solid = false`,
//!   convex exit hits (`t > 0.0`) are preserved verbatim without overriding them to `t == 0.0`.
//! - **Five-state [`ShapeCastStatus`] mapping**:
//!   - [`ShapeCastStatus::Hit`] -> [`SphereCastResult::Hit`] at `precise_fraction * max_distance`.
//!   - [`ShapeCastStatus::InitialOverlap`] / [`ShapeCastStatus::ZeroMotion`] ->
//!     [`SphereCastResult::Hit`] at `distance = 0.0` with a target-surface witness and outward
//!     unit normal.
//!   - [`ShapeCastStatus::Separating`] -> skipped via a collector re-query so an overhead or
//!     grazing receding contact never masks a real floor beneath it; if no non-separating
//!     contact exists, returns [`SphereCastResult::Miss`].
//!   - [`ShapeCastStatus::IterationCap`] -> treated as [`SphereCastResult::Hit`] when
//!     `separation <= 0.0` (confirmed contact), or [`SphereCastResult::Unsupported`] when
//!     `separation > 0.0` so callers such as foot planting can fall back deterministically to
//!     dual-ray probing.
//! - **Moving platforms & rollback**: Dynamic and kinematic bodies encode their generational
//!   [`BodyId`] in [`CarrierId`] (matching [`BodyId::raw`]). Static bodies return `None`
//!   (world-anchored). Disabled, parked, quarantined, stale, or destroyed bodies return `None`
//!   from [`SpatialQuery::carrier_transform`]. Because Baryx queries are bit-exact deterministic
//!   across SIMD backends and CoW snapshots preserve body generations, rollback replay works
//!   natively.
//! - **Large worlds (`f64-world` feature)**: Construct [`BaryxSpatialQueryF64`] with
//!   [`BaryxSpatialQuery::with_origin`] set to the character's local double-precision origin.
//!   All casts run in `f64` world space and subtract `origin` before narrowing hits and
//!   carrier transforms to `glam::Vec3` / `glam::Affine3A`.
//! - **Articulations (`articulation` feature)**: Opt in via
//!   [`BaryxSpatialQuery::with_articulations`] to include reduced-coordinate
//!   `ArticulationTree` links alongside rigid bodies. Rigid bodies break exact ties ahead of
//!   links (matching `QueryTarget3d` order); link hits return `carrier_id: None`.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(feature = "ragdoll")]
#[cfg_attr(docsrs, doc(cfg(feature = "ragdoll")))]
pub mod ragdoll;

use afterpose::math::{clamp, vec3_normalize_checked};
use afterpose::{CarrierId, RaycastHit, SpatialQuery, SphereCastResult, Transform};
#[cfg(feature = "articulation")]
use baryx_3d::QueryTarget3d;
use baryx_3d::{
    BodyId, BodyPose3d, BodyType, Quat as BaryxQuat, QueryFilter3d, QueryView3d, SensorMode,
    Shape3d, ShapeCastScratch3d, ShapeCastStatus, Sphere3d, Transform3, Vec3 as BaryxVec3,
    WorldPos3, WorldShapeCastHit3d,
};
use core::fmt;
use glam::{Affine3A, Quat, Vec3};

/// Alias for [`BaryxSpatialQuery`] backed by a double-precision [`baryx_3d::World3dF64`].
#[cfg(feature = "f64-world")]
#[cfg_attr(docsrs, doc(cfg(feature = "f64-world")))]
pub type BaryxSpatialQueryF64<'a> = BaryxSpatialQuery<'a, baryx_3d::DVec3>;

/// Pack a Baryx [`BodyId`] into a generation-tagged [`CarrierId`].
///
/// The layout matches [`BodyId::raw`]: slot `index` in the upper 32 bits and `generation` in
/// the lower 32 bits.
#[inline]
pub const fn carrier_id_for_body(id: BodyId) -> CarrierId {
    CarrierId(id.raw())
}

/// Recover a Baryx [`BodyId`] from a [`CarrierId`].
///
/// Always look the handle up in the live world before use; a decoded handle can be stale or
/// belong to a destroyed body.
#[inline]
pub const fn body_id_from_carrier_id(carrier_id: CarrierId) -> BodyId {
    BodyId::from_raw((carrier_id.0 >> 32) as u32, carrier_id.0 as u32)
}

/// Default solid-only query filter for foot planting and environment probing
/// ([`QueryFilter3d::ALL`] with [`SensorMode::Exclude`]).
#[inline]
pub const fn solid_query_filter() -> QueryFilter3d<'static> {
    QueryFilter3d {
        sensor_mode: SensorMode::Exclude,
        ..QueryFilter3d::ALL
    }
}

/// Convert a `baryx`/`verim` rigid [`Transform3`] into an `afterpose` [`Transform`] (unit scale).
#[inline]
pub fn verim_transform_to_afterpose(t: Transform3) -> Transform {
    Transform::new(to_glam_vec3(t.p), to_glam_quat(t.q), Vec3::ONE)
}

/// Convert an `afterpose` [`Transform`] (ignoring scale) into a `baryx`/`verim` rigid [`Transform3`].
#[inline]
pub fn afterpose_transform_to_verim(t: Transform) -> Transform3 {
    Transform3 {
        p: to_baryx_vec3(t.translation),
        q: to_baryx_quat(t.rotation),
    }
}

/// Convert a Baryx [`BodyPose3d`] into a local-space `glam::Affine3A`, subtracting `origin`
/// in world precision before narrowing to `f32`.
#[inline]
pub fn body_pose_to_affine<P: WorldPos3>(pose: BodyPose3d<P>, origin: P) -> Affine3A {
    let local_p = pose.p.sub_to_f32(origin);
    Affine3A::from_rotation_translation(to_glam_quat(pose.q), to_glam_vec3(local_p))
}

#[inline]
fn to_baryx_vec3(v: Vec3) -> BaryxVec3 {
    BaryxVec3::new(v.x, v.y, v.z)
}

#[inline]
fn to_glam_vec3(v: BaryxVec3) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

#[inline]
fn to_baryx_quat(q: Quat) -> BaryxQuat {
    BaryxQuat::from_xyzw(q.x, q.y, q.z, q.w)
}

#[inline]
fn to_glam_quat(q: BaryxQuat) -> Quat {
    Quat::from_xyzw(q.x, q.y, q.z, q.w)
}

#[inline]
fn canonical_distance(distance: f32) -> f32 {
    if distance == 0.0 { 0.0 } else { distance }
}

struct RawRayHit<P: WorldPos3> {
    t: f64,
    point: P,
    normal: BaryxVec3,
    started_inside: bool,
    body_id: Option<BodyId>,
}

/// Read-only [`SpatialQuery`] adapter over a synchronized Baryx [`QueryView3d`].
///
/// Works identically for [`baryx_3d::World3d`] (`P = baryx_3d::Vec3`) and, with `f64-world`,
/// [`baryx_3d::World3dF64`] (`P = baryx_3d::DVec3`, aliased as [`BaryxSpatialQueryF64`]).
#[doc(alias = "baryx")]
pub struct BaryxSpatialQuery<'a, P: WorldPos3 = BaryxVec3> {
    view: QueryView3d<'a, P>,
    filter: QueryFilter3d<'a>,
    origin: P,
    #[cfg(feature = "articulation")]
    include_articulations: bool,
}

impl<P: WorldPos3> fmt::Debug for BaryxSpatialQuery<'_, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("BaryxSpatialQuery");
        s.field("epoch", &self.view.epoch)
            .field("kind", &self.view.kind)
            .field("filter", &self.filter)
            .field("origin", &self.origin);
        #[cfg(feature = "articulation")]
        s.field("include_articulations", &self.include_articulations);
        s.finish()
    }
}

impl<'a, P: WorldPos3> BaryxSpatialQuery<'a, P> {
    /// Wrap a synchronized Baryx [`QueryView3d`] using [`solid_query_filter`] (sensors excluded).
    #[inline]
    pub fn new(view: QueryView3d<'a, P>) -> Self {
        Self::with_filter(view, solid_query_filter())
    }

    /// Wrap a synchronized Baryx [`QueryView3d`] with an explicit [`QueryFilter3d`].
    #[inline]
    pub fn with_filter(view: QueryView3d<'a, P>, filter: QueryFilter3d<'a>) -> Self {
        Self {
            view,
            filter,
            origin: P::default(),
            #[cfg(feature = "articulation")]
            include_articulations: false,
        }
    }

    /// Set the local render/animation origin subtracted from world positions in `P` precision
    /// before narrowing to `f32`.
    ///
    /// On [`baryx_3d::World3dF64`], set this to the character's nearby sector origin so foot
    /// planting and moving-platform locks retain sub-millimeter precision tens of kilometers
    /// from the world origin.
    #[inline]
    pub fn with_origin(mut self, origin: P) -> Self {
        self.origin = origin;
        self
    }

    /// Exclude a single rigid body (for example the character's kinematic controller body).
    #[inline]
    pub fn exclude_body(mut self, body: BodyId) -> Self {
        self.filter.exclude_body = Some(body);
        self
    }

    /// Borrow an arbitrary slice of additional rigid bodies to exclude (for example a whole
    /// `ragdoll.body_ids()` slice) while retaining any primary exclusion set via
    /// [`Self::exclude_body`].
    #[inline]
    pub fn exclude_bodies(mut self, bodies: &'a [BodyId]) -> Self {
        self.filter = self.filter.exclude_bodies(bodies);
        self
    }

    /// Include reduced-coordinate `ArticulationTree` links alongside rigid bodies in ray and
    /// sphere queries.
    ///
    /// Rigid bodies win exact distance ties ahead of articulation links. Link hits return
    /// `carrier_id: None`.
    #[cfg(feature = "articulation")]
    #[cfg_attr(docsrs, doc(cfg(feature = "articulation")))]
    #[inline]
    pub fn with_articulations(mut self, enabled: bool) -> Self {
        self.include_articulations = enabled;
        self
    }

    /// Return the active [`QueryFilter3d`].
    #[inline]
    pub fn filter(&self) -> QueryFilter3d<'a> {
        self.filter
    }

    /// Return the active rebasing origin.
    #[inline]
    pub fn origin(&self) -> P {
        self.origin
    }

    /// Borrow the underlying [`QueryView3d`].
    #[inline]
    pub fn view(&self) -> &QueryView3d<'a, P> {
        &self.view
    }

    #[inline]
    fn carrier_for_body(&self, body: BodyId) -> Option<CarrierId> {
        if body.is_null() || !self.view.is_body_enabled(body)? {
            return None;
        }
        match self.view.body_type(body)? {
            BodyType::Static => None,
            BodyType::Kinematic | BodyType::Dynamic => Some(carrier_id_for_body(body)),
        }
    }

    fn recover_inside_hit(
        &self,
        origin_p: P,
        raw_normal: BaryxVec3,
        unit_dir: Vec3,
        body_id: Option<BodyId>,
    ) -> Option<RaycastHit> {
        // Recover the closest outward surface point and normal when a ray begins inside a
        // rigid solid (t == 0.0). `project_point` runs best-first BVH4 pruning in f64 with zero
        // allocations and tightens immediately on the containing solid.
        if body_id.is_some()
            && let Ok(Some(proj)) = self
                .view
                .project_point(origin_p, f32::INFINITY, self.filter)
            && proj.inside
            && let Some(normal) = vec3_normalize_checked(to_glam_vec3(proj.normal))
        {
            let point = to_glam_vec3(proj.point.sub_to_f32(self.origin));
            if point.is_finite() {
                return Some(RaycastHit {
                    distance: 0.0,
                    point,
                    normal,
                    carrier_id: self.carrier_for_body(proj.body),
                });
            }
        }
        let normal = vec3_normalize_checked(to_glam_vec3(raw_normal)).unwrap_or(-unit_dir);
        let point = to_glam_vec3(origin_p.sub_to_f32(self.origin));
        point.is_finite().then(|| RaycastHit {
            distance: 0.0,
            point,
            normal,
            carrier_id: body_id.and_then(|id| self.carrier_for_body(id)),
        })
    }

    fn finalize_ray_hit(
        &self,
        origin_p: P,
        unit_dir: Vec3,
        max_distance: f32,
        hit: RawRayHit<P>,
    ) -> Option<RaycastHit> {
        if hit.started_inside && self.filter.treat_convex_as_solid && hit.t == 0.0 {
            return self.recover_inside_hit(origin_p, hit.normal, unit_dir, hit.body_id);
        }
        if !hit.t.is_finite() || hit.t < 0.0 {
            return None;
        }
        let distance = canonical_distance(hit.t as f32);
        if !(0.0..=max_distance).contains(&distance) {
            return None;
        }
        let point = to_glam_vec3(hit.point.sub_to_f32(self.origin));
        if !point.is_finite() {
            return None;
        }
        let normal = vec3_normalize_checked(to_glam_vec3(hit.normal))?;
        Some(RaycastHit {
            distance,
            point,
            normal,
            carrier_id: hit.body_id.and_then(|id| self.carrier_for_body(id)),
        })
    }

    fn convert_rigid_sweep_hit(
        &self,
        origin_p: P,
        unit_dir: Vec3,
        max_distance: f32,
        hit: WorldShapeCastHit3d<P>,
    ) -> SphereCastResult {
        match hit.status {
            ShapeCastStatus::Separating => SphereCastResult::Miss,
            ShapeCastStatus::IterationCap if hit.separation > 0.0 => SphereCastResult::Unsupported,
            ShapeCastStatus::Hit
            | ShapeCastStatus::InitialOverlap
            | ShapeCastStatus::ZeroMotion
            | ShapeCastStatus::IterationCap => {
                let distance = match hit.status {
                    ShapeCastStatus::InitialOverlap | ShapeCastStatus::ZeroMotion => 0.0,
                    _ => {
                        if !hit.precise_fraction.is_finite() || hit.precise_fraction < 0.0 {
                            return SphereCastResult::Miss;
                        }
                        canonical_distance(clamp(
                            (hit.precise_fraction * f64::from(max_distance)) as f32,
                            0.0,
                            max_distance,
                        ))
                    }
                };
                let mut point = to_glam_vec3(hit.witness_target.sub_to_f32(self.origin));
                let mut normal = vec3_normalize_checked(to_glam_vec3(hit.surface_normal))
                    .or_else(|| vec3_normalize_checked(to_glam_vec3(hit.contact_normal)));
                if normal.is_none()
                    && matches!(
                        hit.status,
                        ShapeCastStatus::InitialOverlap | ShapeCastStatus::ZeroMotion
                    )
                    && let Ok(Some(proj)) =
                        self.view
                            .project_point(origin_p, f32::INFINITY, self.filter)
                    && let Some(n) = vec3_normalize_checked(to_glam_vec3(proj.normal))
                {
                    let proj_pt = to_glam_vec3(proj.point.sub_to_f32(self.origin));
                    if proj_pt.is_finite() {
                        point = proj_pt;
                        normal = Some(n);
                    }
                }
                let Some(normal) = normal.or_else(|| {
                    matches!(
                        hit.status,
                        ShapeCastStatus::InitialOverlap | ShapeCastStatus::ZeroMotion
                    )
                    .then_some(-unit_dir)
                }) else {
                    return SphereCastResult::Miss;
                };
                if !point.is_finite() {
                    return SphereCastResult::Miss;
                }
                SphereCastResult::Hit(RaycastHit {
                    distance,
                    point,
                    normal,
                    carrier_id: self.carrier_for_body(hit.body),
                })
            }
        }
    }
}

impl<P: WorldPos3> SpatialQuery for BaryxSpatialQuery<'_, P> {
    fn cast_ray(&self, origin: Vec3, unit_dir: Vec3, max_distance: f32) -> Option<RaycastHit> {
        if !origin.is_finite() || !max_distance.is_finite() || max_distance < 0.0 {
            return None;
        }
        let unit = vec3_normalize_checked(unit_dir)?;
        let origin_p = self.origin.add_f32(to_baryx_vec3(origin));
        let origin_dvec = origin_p.to_dvec3();
        if !origin_dvec.x.is_finite() || !origin_dvec.y.is_finite() || !origin_dvec.z.is_finite() {
            return None;
        }
        let b_dir = to_baryx_vec3(unit);

        #[cfg(feature = "articulation")]
        if self.include_articulations {
            let hit = self
                .view
                .cast_ray_f64_all_targets(origin_dvec, b_dir, f64::from(max_distance), self.filter)
                .ok()??;
            let body_id = match hit.target {
                QueryTarget3d::RigidBody(id) => Some(id),
                QueryTarget3d::ArticulationLink(_) => None,
            };
            return self.finalize_ray_hit(
                origin_p,
                unit,
                max_distance,
                RawRayHit {
                    t: hit.t,
                    point: hit.point,
                    normal: hit.normal,
                    started_inside: hit.started_inside,
                    body_id,
                },
            );
        }

        let hit = self
            .view
            .cast_ray_f64(origin_dvec, b_dir, f64::from(max_distance), self.filter)
            .ok()??;
        self.finalize_ray_hit(
            origin_p,
            unit,
            max_distance,
            RawRayHit {
                t: hit.t,
                point: hit.point,
                normal: hit.normal,
                started_inside: hit.started_inside,
                body_id: Some(hit.body_id),
            },
        )
    }

    fn cast_sphere(
        &self,
        origin: Vec3,
        radius: f32,
        unit_dir: Vec3,
        max_distance: f32,
    ) -> SphereCastResult {
        if !origin.is_finite()
            || !radius.is_finite()
            || radius <= 0.0
            || !max_distance.is_finite()
            || max_distance < 0.0
        {
            return SphereCastResult::Miss;
        }
        let Some(unit) = vec3_normalize_checked(unit_dir) else {
            return SphereCastResult::Miss;
        };
        let delta = unit * max_distance;
        if !delta.is_finite() {
            return SphereCastResult::Miss;
        }
        let Ok(sphere) = Sphere3d::try_new(radius) else {
            return SphereCastResult::Miss;
        };
        let shape = Shape3d::Sphere(sphere);
        let origin_p = self.origin.add_f32(to_baryx_vec3(origin));
        let start = BodyPose3d::new(origin_p, BaryxQuat::IDENTITY);
        let b_delta = to_baryx_vec3(delta);

        // Zero-allocation linear BVH fast path.
        let rigid_raw = match self.view.cast_shape(&shape, start, b_delta, self.filter) {
            Ok(Some(hit)) if hit.status == ShapeCastStatus::Separating => {
                // Re-query filtering out separating initial contacts so a grazing overhead
                // surface never masks a real floor further along the sweep.
                let mut scratch = ShapeCastScratch3d::default();
                self.view
                    .cast_shape_with_scratch(
                        &shape,
                        start,
                        b_delta,
                        self.filter,
                        &mut scratch,
                        |h| h.status != ShapeCastStatus::Separating,
                    )
                    .ok()
                    .flatten()
            }
            Ok(hit) => hit,
            Err(_) => return SphereCastResult::Miss,
        };

        let rigid_res = rigid_raw.map_or(SphereCastResult::Miss, |h| {
            self.convert_rigid_sweep_hit(origin_p, unit, max_distance, h)
        });
        let rigid_frac = if matches!(rigid_res, SphereCastResult::Hit(_)) {
            rigid_raw.map(|h| h.precise_fraction)
        } else {
            None
        };

        #[cfg(feature = "articulation")]
        if self.include_articulations
            && let Ok(Some((_link_id, link_hit))) =
                self.view
                    .cast_shape_articulation(&shape, start, b_delta, self.filter.collision)
            && link_hit.status != ShapeCastStatus::Separating
        {
            // Rigid bodies win exact ties ahead of articulation links (matching QueryTarget3d).
            let link_beats_rigid = rigid_frac.is_none_or(|rf| link_hit.precise_fraction < rf);
            if link_beats_rigid {
                if link_hit.status == ShapeCastStatus::IterationCap && link_hit.separation > 0.0 {
                    return SphereCastResult::Unsupported;
                }
                let distance = match link_hit.status {
                    ShapeCastStatus::InitialOverlap | ShapeCastStatus::ZeroMotion => 0.0,
                    _ => {
                        if !link_hit.precise_fraction.is_finite() || link_hit.precise_fraction < 0.0
                        {
                            return rigid_res;
                        }
                        canonical_distance(clamp(
                            (link_hit.precise_fraction * f64::from(max_distance)) as f32,
                            0.0,
                            max_distance,
                        ))
                    }
                };
                // `cast_shape_articulation` returns witnesses relative to the cast origin.
                let point = to_glam_vec3(
                    origin_p
                        .add_f32(link_hit.witness_target)
                        .sub_to_f32(self.origin),
                );
                let normal = vec3_normalize_checked(to_glam_vec3(link_hit.surface_normal))
                    .or_else(|| vec3_normalize_checked(to_glam_vec3(link_hit.contact_normal)))
                    .or_else(|| {
                        matches!(
                            link_hit.status,
                            ShapeCastStatus::InitialOverlap | ShapeCastStatus::ZeroMotion
                        )
                        .then_some(-unit)
                    });
                if let Some(normal) = normal
                    && point.is_finite()
                {
                    return SphereCastResult::Hit(RaycastHit {
                        distance,
                        point,
                        normal,
                        carrier_id: None,
                    });
                }
            }
        }
        #[cfg(not(feature = "articulation"))]
        let _ = rigid_frac;

        rigid_res
    }

    fn carrier_transform(&self, carrier_id: CarrierId) -> Option<Affine3A> {
        let id = body_id_from_carrier_id(carrier_id);
        if id.is_null() || !self.view.is_body_enabled(id)? {
            return None;
        }
        match self.view.body_type(id)? {
            BodyType::Static => return None,
            BodyType::Kinematic | BodyType::Dynamic => {}
        }
        let pose = self.view.body_transform(id)?;
        let affine = body_pose_to_affine(pose, self.origin);
        affine.is_finite().then_some(affine)
    }
}

#[cfg(test)]
mod tests {
    extern crate alloc;
    use super::*;
    use afterpose::foot_ik::{
        FootPlantingConfig, FootPlantingState, LegConfig, step_foot_planting,
    };
    use afterpose::math::{quat_from_axis_angle, vec3_length};
    use afterpose::{CoordSystem, NoopDebugSink, Pose, Skeleton, SkeletonBuilder};
    use baryx_3d::{BodyDesc3d, Box3d, Capsule3d, HalfSpace3d, ShapeDesc3d, World3d};

    fn biped() -> (Skeleton, FootPlantingConfig) {
        let mut b = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
        let root = b.add_bone(None, Transform::IDENTITY);
        let pelvis = b.add_bone(Some(root), Transform::from_translation(Vec3::Y * 0.95));
        let l_hip = b.add_bone(
            Some(pelvis),
            Transform::from_translation(Vec3::new(-0.12, -0.05, 0.0)),
        );
        let l_knee = b.add_bone(Some(l_hip), Transform::from_translation(Vec3::NEG_Y * 0.45));
        let l_ankle = b.add_bone(
            Some(l_knee),
            Transform::from_translation(Vec3::NEG_Y * 0.40),
        );
        let l_toe = b.add_bone(
            Some(l_ankle),
            Transform::from_translation(Vec3::new(0.0, -0.05, -0.12)),
        );
        let r_hip = b.add_bone(
            Some(pelvis),
            Transform::from_translation(Vec3::new(0.12, -0.05, 0.0)),
        );
        let r_knee = b.add_bone(Some(r_hip), Transform::from_translation(Vec3::NEG_Y * 0.45));
        let r_ankle = b.add_bone(
            Some(r_knee),
            Transform::from_translation(Vec3::NEG_Y * 0.40),
        );
        let r_toe = b.add_bone(
            Some(r_ankle),
            Transform::from_translation(Vec3::new(0.0, -0.05, -0.12)),
        );
        let (sk, remap) = b.build().unwrap();
        let bone = |idx: u16| remap.old_to_new[usize::from(idx)];
        let cfg = FootPlantingConfig {
            pelvis: bone(pelvis),
            legs: [
                LegConfig {
                    hip: bone(l_hip),
                    knee: bone(l_knee),
                    ankle: bone(l_ankle),
                    toe: Some(bone(l_toe)),
                    knee_pole_local: Vec3::NEG_Z,
                    sole_height: 0.05,
                    ..Default::default()
                },
                LegConfig {
                    hip: bone(r_hip),
                    knee: bone(r_knee),
                    ankle: bone(r_ankle),
                    toe: Some(bone(r_toe)),
                    knee_pole_local: Vec3::NEG_Z,
                    sole_height: 0.05,
                    ..Default::default()
                },
            ],
            sphere_radius: 0.06,
            ray_up_offset: 0.5,
            ray_max_distance: 1.5,
            lock_blend_halflife: 0.0,
            pelvis_halflife: 0.0,
            ..Default::default()
        };
        (sk, cfg)
    }

    #[test]
    fn carrier_roundtrip_and_lifecycle_checks() {
        let id = BodyId::from_raw(0x1234_5678, 0x9abc_def1);
        let carrier = carrier_id_for_body(id);
        assert_eq!(body_id_from_carrier_id(carrier), id);

        let mut world = World3d::new();
        let static_body = world
            .create_body(BodyDesc3d::static_at(BaryxVec3::ZERO))
            .unwrap();
        let kin_body = world
            .create_body(BodyDesc3d::kinematic_at(BaryxVec3::new(1.0, 2.0, 3.0)))
            .unwrap();
        let view = world.sync_queries().unwrap();
        let q = BaryxSpatialQuery::new(view);
        assert!(q.carrier_transform(CarrierId(0)).is_none());
        assert!(
            q.carrier_transform(carrier_id_for_body(static_body))
                .is_none()
        );
        let tf = q.carrier_transform(carrier_id_for_body(kin_body)).unwrap();
        assert!(vec3_length(Vec3::from(tf.translation) - Vec3::new(1.0, 2.0, 3.0)) < 1e-6);

        // Disabled / parked / quarantined bodies must drop carrier tracking until re-enabled.
        let kin_carrier = carrier_id_for_body(kin_body);
        world.set_body_enabled(kin_body, false).unwrap();
        {
            let view = world.sync_queries().unwrap();
            let q = BaryxSpatialQuery::new(view);
            assert!(q.carrier_transform(kin_carrier).is_none());
        }
        world.set_body_enabled(kin_body, true).unwrap();
        {
            let view = world.sync_queries().unwrap();
            let q = BaryxSpatialQuery::new(view);
            assert!(q.carrier_transform(kin_carrier).is_some());
        }

        // Destroy and re-create in the same slot -> old generation must return None.
        let stale = kin_carrier;
        world.destroy_body(kin_body).unwrap();
        let _reused = world
            .create_body(BodyDesc3d::kinematic_at(BaryxVec3::new(9.0, 0.0, 0.0)))
            .unwrap();
        let view = world.sync_queries().unwrap();
        let q = BaryxSpatialQuery::new(view);
        assert!(q.carrier_transform(stale).is_none());
    }

    #[test]
    fn ray_and_sphere_invalid_inputs_miss_cleanly() {
        let mut world = World3d::new();
        let floor = world
            .create_body(BodyDesc3d::static_at(BaryxVec3::ZERO))
            .unwrap();
        world
            .attach_shape(
                floor,
                ShapeDesc3d::new(Shape3d::HalfSpace(
                    HalfSpace3d::try_new(BaryxVec3::Y, 0.0).unwrap(),
                )),
            )
            .unwrap();
        let view = world.sync_queries().unwrap();
        let q = BaryxSpatialQuery::new(view);

        assert!(q.cast_ray(Vec3::NAN, Vec3::NEG_Y, 1.0).is_none());
        assert!(q.cast_ray(Vec3::Y, Vec3::ZERO, 1.0).is_none());
        assert!(q.cast_ray(Vec3::Y, Vec3::NEG_Y, -1.0).is_none());
        assert!(q.cast_ray(Vec3::Y, Vec3::NEG_Y, f32::INFINITY).is_none());

        assert_eq!(
            q.cast_sphere(Vec3::Y, 0.0, Vec3::NEG_Y, 1.0),
            SphereCastResult::Miss
        );
        assert_eq!(
            q.cast_sphere(Vec3::Y, -0.1, Vec3::NEG_Y, 1.0),
            SphereCastResult::Miss
        );
        assert_eq!(
            q.cast_sphere(Vec3::Y, f32::NAN, Vec3::NEG_Y, 1.0),
            SphereCastResult::Miss
        );
        assert_eq!(
            q.cast_sphere(Vec3::Y, 0.1, Vec3::ZERO, 1.0),
            SphereCastResult::Miss
        );
        assert_eq!(
            q.cast_sphere(Vec3::Y, 0.1, Vec3::NEG_Y, -0.5),
            SphereCastResult::Miss
        );
    }

    #[test]
    fn solid_filter_skips_sensors_and_multi_body_exclusion_works() {
        let mut world = World3d::new();
        let sensor = world
            .create_body(BodyDesc3d::static_at(BaryxVec3::new(0.0, 2.0, 0.0)))
            .unwrap();
        let mut trigger =
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(BaryxVec3::splat(0.5)).unwrap()));
        trigger.is_sensor = true;
        world.attach_shape(sensor, trigger).unwrap();

        let char_body = world
            .create_body(BodyDesc3d::kinematic_at(BaryxVec3::new(0.0, 1.2, 0.0)))
            .unwrap();
        world
            .attach_shape(
                char_body,
                ShapeDesc3d::new(Shape3d::Capsule(Capsule3d::try_vertical(0.2, 0.2).unwrap())),
            )
            .unwrap();

        let ragdoll_bodies: [BodyId; 6] = core::array::from_fn(|i| {
            let body = world
                .create_body(BodyDesc3d::dynamic_at(BaryxVec3::new(
                    0.0,
                    0.4 + 0.1 * i as f32,
                    0.0,
                )))
                .unwrap();
            world
                .attach_shape(
                    body,
                    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.15).unwrap())),
                )
                .unwrap();
            body
        });

        let floor = world
            .create_body(BodyDesc3d::static_at(BaryxVec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        world
            .attach_shape(
                floor,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(BaryxVec3::new(5.0, 0.5, 5.0)).unwrap(),
                )),
            )
            .unwrap();

        let view = world.sync_queries().unwrap();
        let q = BaryxSpatialQuery::new(view)
            .exclude_body(char_body)
            .exclude_bodies(&ragdoll_bodies);
        // Skips sensor at y=2, char_body at y=1.2, and all 6 ragdoll bodies -> hits floor at y=0.
        let hit = q.cast_ray(Vec3::Y * 3.0, Vec3::NEG_Y, 5.0).unwrap();
        assert!((hit.distance - 3.0).abs() < 1e-4, "hit={hit:?}");
        assert!(vec3_length(hit.point) < 1e-4);
        assert!(vec3_length(hit.normal - Vec3::Y) < 1e-4);
        assert!(hit.carrier_id.is_none());

        let SphereCastResult::Hit(sh) = q.cast_sphere(Vec3::Y * 3.0, 0.2, Vec3::NEG_Y, 5.0) else {
            panic!("expected sphere hit on floor");
        };
        assert!((sh.distance - 2.8).abs() < 1e-3, "sh={sh:?}");
        assert!(vec3_length(sh.normal - Vec3::Y) < 1e-4);

        // Verify lifetime covariance when the exclusion slice is created after the QueryView3d.
        let q_cov = BaryxSpatialQuery::new(world.sync_queries().unwrap()).exclude_body(char_body);
        let late_excluded = ragdoll_bodies;
        let q_cov = q_cov.exclude_bodies(&late_excluded);
        let hit_cov = q_cov.cast_ray(Vec3::Y * 3.0, Vec3::NEG_Y, 5.0).unwrap();
        assert!((hit_cov.distance - 3.0).abs() < 1e-4, "hit_cov={hit_cov:?}");
    }

    #[test]
    fn inside_ray_recovers_outward_surface_normal_and_witness() {
        let mut world = World3d::new();
        let wall = world
            .create_body(BodyDesc3d::static_at(BaryxVec3::new(3.0, 1.0, 0.0)))
            .unwrap();
        world
            .attach_shape(
                wall,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(BaryxVec3::new(0.5, 1.0, 2.0)).unwrap(),
                )),
            )
            .unwrap();
        let view = world.sync_queries().unwrap();
        let q = BaryxSpatialQuery::new(view);

        let hit = q
            .cast_ray(Vec3::new(2.7, 1.0, 0.0), Vec3::Y, 3.0)
            .expect("embedded ray hit");
        assert_eq!(hit.distance, 0.0);
        assert!(
            vec3_length(hit.point - Vec3::new(2.5, 1.0, 0.0)) < 1e-4,
            "{hit:?}"
        );
        assert!(vec3_length(hit.normal - Vec3::NEG_X) < 1e-4, "{hit:?}");

        // Opting into `treat_convex_as_solid = false` preserves the true exit hit (`t > 0.0`)
        // even though baryx 0.8 reports `started_inside = true` on interior exits.
        let exit_filter = QueryFilter3d {
            treat_convex_as_solid: false,
            ..solid_query_filter()
        };
        let q_exit = BaryxSpatialQuery::with_filter(world.sync_queries().unwrap(), exit_filter);
        let exit_hit = q_exit
            .cast_ray(Vec3::new(2.7, 1.0, 0.0), Vec3::Y, 3.0)
            .expect("convex exit hit");
        assert!((exit_hit.distance - 1.0).abs() < 1e-4, "{exit_hit:?}");
        assert!(
            vec3_length(exit_hit.point - Vec3::new(2.7, 2.0, 0.0)) < 1e-4,
            "{exit_hit:?}"
        );
        assert!(
            vec3_length(exit_hit.normal - Vec3::Y) < 1e-4,
            "{exit_hit:?}"
        );
    }

    #[test]
    fn separating_overhead_contact_does_not_mask_floor_below() {
        let mut world = World3d::new();
        // Ceiling bottom face at y = 1.2; sphere radius = 0.2 centered at y = 1.0 touches it.
        let ceiling = world
            .create_body(BodyDesc3d::static_at(BaryxVec3::new(0.0, 1.7, 0.0)))
            .unwrap();
        world
            .attach_shape(
                ceiling,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(BaryxVec3::new(5.0, 0.5, 5.0)).unwrap(),
                )),
            )
            .unwrap();
        // Floor top face at y = 0.0.
        let floor = world
            .create_body(BodyDesc3d::static_at(BaryxVec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        world
            .attach_shape(
                floor,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(BaryxVec3::new(5.0, 0.5, 5.0)).unwrap(),
                )),
            )
            .unwrap();

        let view = world.sync_queries().unwrap();
        let q = BaryxSpatialQuery::new(view);
        // Sweeping downward from y = 1.0 (touching ceiling at y = 1.2) must skip the
        // separating ceiling contact and hit the floor at distance 0.8 (sphere bottom at 0.0).
        let SphereCastResult::Hit(hit) = q.cast_sphere(Vec3::Y * 1.0, 0.2, Vec3::NEG_Y, 2.0) else {
            panic!("expected floor hit past separating ceiling");
        };
        assert!((hit.distance - 0.8).abs() < 1e-3, "hit={hit:?}");
        assert!(vec3_length(hit.normal - Vec3::Y) < 1e-4, "hit={hit:?}");

        // Without the floor, a purely separating sweep returns Miss.
        let q_no_floor = q.exclude_body(floor);
        assert_eq!(
            q_no_floor.cast_sphere(Vec3::Y * 1.0, 0.2, Vec3::NEG_Y, 2.0),
            SphereCastResult::Miss
        );
    }

    #[test]
    fn foot_planting_tracks_moving_tilting_platform_and_origin_shift() {
        let (sk, cfg) = biped();
        let mut world = World3d::new();
        let deck = world
            .create_body(BodyDesc3d::kinematic_at(BaryxVec3::new(0.0, -0.25, 0.0)))
            .unwrap();
        world
            .attach_shape(
                deck,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(BaryxVec3::new(4.0, 0.25, 4.0)).unwrap(),
                )),
            )
            .unwrap();

        let mut state = FootPlantingState::default();
        let mut pose = Pose::from_rest(&sk);
        let dt = 1.0 / 60.0;

        // Tick 0: plant both feet on level deck at y = 0.
        {
            let view = world.sync_queries().unwrap();
            let q = BaryxSpatialQuery::new(view);
            let plan = step_foot_planting(
                &sk,
                &mut pose,
                &cfg,
                &mut state,
                &q,
                [Some(true), Some(true)],
                dt,
                &mut NoopDebugSink,
            );
            assert!(plan.legs[0].locked && plan.legs[1].locked);
            assert_eq!(
                state.foot_locks[0].carrier_id,
                Some(carrier_id_for_body(deck))
            );
        }

        // Tick 1: move & tilt deck, plus exercise World3d::shift_origin.
        let tilt = quat_from_axis_angle(Vec3::Z, 0.12);
        world
            .set_body_transform(deck, BaryxVec3::new(0.15, -0.15, 0.0), to_baryx_quat(tilt))
            .unwrap();
        let shift = Vec3::new(20.0, 0.0, -10.0);
        world.shift_origin(to_baryx_vec3(shift)).unwrap();
        let view = world.sync_queries().unwrap();
        let q = BaryxSpatialQuery::new(view).with_origin(to_baryx_vec3(-shift));
        pose.reset_to_rest(&sk, Affine3A::IDENTITY).unwrap();
        let plan = step_foot_planting(
            &sk,
            &mut pose,
            &cfg,
            &mut state,
            &q,
            [Some(true), Some(true)],
            dt,
            &mut NoopDebugSink,
        );
        assert!(plan.legs[0].locked);
        let expected_normal = afterpose::math::quat_mul_vec3(tilt, Vec3::Y);
        assert!(
            vec3_length(plan.legs[0].ground_normal_ws - expected_normal) < 1e-3,
            "normal={:?} expected={expected_normal:?}",
            plan.legs[0].ground_normal_ws
        );
    }

    #[cfg(feature = "f64-world")]
    #[test]
    fn f64_world_large_coordinate_foot_planting_stays_submillimeter() {
        use baryx_3d::{DVec3, World3dF64};

        let (sk, cfg) = biped();
        let origin = DVec3::new(50_000.0, 0.0, -50_000.0);
        let mut world = World3dF64::new();
        let deck = world
            .create_body(BodyDesc3d::kinematic_at(DVec3::new(
                origin.x,
                origin.y - 0.25,
                origin.z,
            )))
            .unwrap();
        world
            .attach_shape(
                deck,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(BaryxVec3::new(5.0, 0.25, 5.0)).unwrap(),
                )),
            )
            .unwrap();

        let view = world.sync_queries().unwrap();
        let q = BaryxSpatialQueryF64::new(view).with_origin(origin);

        let ray = q.cast_ray(Vec3::Y * 1.0, Vec3::NEG_Y, 2.0).unwrap();
        assert!((ray.distance - 1.0).abs() < 1e-5, "{ray:?}");
        assert!(vec3_length(ray.point) < 1e-5, "{ray:?}");
        assert_eq!(ray.carrier_id, Some(carrier_id_for_body(deck)));

        let SphereCastResult::Hit(sphere) = q.cast_sphere(Vec3::Y * 1.0, 0.1, Vec3::NEG_Y, 2.0)
        else {
            panic!("expected f64 sphere hit");
        };
        assert!((sphere.distance - 0.9).abs() < 1e-4, "{sphere:?}");
        assert!(vec3_length(sphere.point) < 1e-4, "{sphere:?}");

        let mut pose = Pose::from_rest(&sk);
        let mut state = FootPlantingState::default();
        let plan = step_foot_planting(
            &sk,
            &mut pose,
            &cfg,
            &mut state,
            &q,
            [Some(true), Some(true)],
            1.0 / 60.0,
            &mut NoopDebugSink,
        );
        assert!(plan.legs[0].hit && plan.legs[0].locked);
        assert!(
            (plan.legs[0].ankle_target_ws.y - 0.05).abs() < 1e-4,
            "ankle={:?}",
            plan.legs[0].ankle_target_ws
        );
    }

    #[cfg(feature = "articulation")]
    #[test]
    fn articulation_query_channel_is_opt_in_and_world_anchored() {
        use baryx_3d::{ArticulationJoint, ArticulationTree, Base, JointState, LinkBody};

        let mut world = World3d::new();
        let mut tree = ArticulationTree::new(
            Base::Fixed,
            Transform3 {
                p: BaryxVec3::ZERO,
                q: BaryxQuat::IDENTITY,
            },
        )
        .unwrap();
        tree.add_link(
            0,
            Transform3 {
                p: BaryxVec3::new(0.0, 0.5, 0.0),
                q: BaryxQuat::IDENTITY,
            },
            LinkBody::from_diagonal(1.0, BaryxVec3::ZERO, BaryxVec3::splat(0.1)),
            ArticulationJoint::Fixed,
            JointState::default(),
        )
        .unwrap();
        let art_id = world.create_articulation(tree).unwrap();
        let link_id = world.articulation_link(art_id, 1).unwrap();
        world
            .attach_articulation_shape(
                link_id,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(BaryxVec3::new(2.0, 0.25, 2.0)).unwrap(),
                )),
            )
            .unwrap();
        let view = world.sync_queries().unwrap();

        // Default (articulations off) misses the articulation link.
        let q_rigid = BaryxSpatialQuery::new(view);
        assert!(q_rigid.cast_ray(Vec3::Y * 2.0, Vec3::NEG_Y, 3.0).is_none());
        assert_eq!(
            q_rigid.cast_sphere(Vec3::Y * 2.0, 0.1, Vec3::NEG_Y, 3.0),
            SphereCastResult::Miss
        );

        // Opt-in hits top of link box at y = 0.75 with world-anchored carrier_id = None.
        let q_all = q_rigid.with_articulations(true);
        let ray = q_all.cast_ray(Vec3::Y * 2.0, Vec3::NEG_Y, 3.0).unwrap();
        assert!((ray.distance - 1.25).abs() < 1e-4, "{ray:?}");
        assert!(vec3_length(ray.point - Vec3::Y * 0.75) < 1e-4, "{ray:?}");
        assert!(ray.carrier_id.is_none());

        let SphereCastResult::Hit(sh) = q_all.cast_sphere(Vec3::Y * 2.0, 0.1, Vec3::NEG_Y, 3.0)
        else {
            panic!("expected articulation sphere hit");
        };
        assert!((sh.distance - 1.15).abs() < 1e-3, "{sh:?}");
        assert!(vec3_length(sh.point - Vec3::Y * 0.75) < 1e-3, "{sh:?}");
        assert!(sh.carrier_id.is_none());
    }

    #[cfg(feature = "ragdoll")]
    #[test]
    fn ragdoll_capture_hands_off_to_afterpose_inertializer() {
        use crate::ragdoll::capture_ragdoll_instance;
        use afterpose::hit_reaction::{RagdollSnapshot, handoff_ragdoll_to_inertializer};
        use afterpose::inertialize::{InertializerConfig, InertializerState};
        use alloc::vec;
        use baryx_ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};

        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let bone_count = asset.bones().len();

        // Build matching afterpose skeleton mirroring the ragdoll hierarchy.
        let mut sb = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
        let mut raw_ids = vec![0_u16; bone_count];
        for (i, bone) in asset.bones().iter().enumerate() {
            let parent = bone.parent.map(|p| raw_ids[p]);
            raw_ids[i] = sb.add_bone(parent, verim_transform_to_afterpose(bone.bind_pose));
        }
        let (sk, remap) = sb.build().unwrap();
        let map: alloc::vec::Vec<Option<afterpose::BoneId>> = raw_ids
            .iter()
            .map(|&idx| Some(remap.old_to_new[usize::from(idx)]))
            .collect();

        let mut world = World3d::new();
        let spawn = BodyPose3d::new(BaryxVec3::new(0.0, 1.5, 0.0), BaryxQuat::IDENTITY);
        let mut bind_poses = vec![spawn; bone_count];
        asset.write_bind_poses(spawn, &mut bind_poses).unwrap();
        let mut pool = RagdollPool3d::new(&mut world, asset, 1, spawn).unwrap();
        let slot = pool
            .spawn(
                &mut world,
                RagdollMode::Dynamic,
                &bind_poses,
                &bind_poses,
                1.0 / 60.0,
            )
            .unwrap();
        for _ in 0..5 {
            pool.step(&mut world, 1.0 / 60.0).unwrap();
        }

        let mut pose = Pose::from_rest(&sk);
        let mut snapshot = RagdollSnapshot::new(&sk);
        let mut scratch_poses = vec![Transform3::IDENTITY; bone_count];
        let mut scratch_transforms = vec![None; sk.len()];
        let captured = capture_ragdoll_instance(
            &sk,
            &mut pose,
            pool.instance(slot).unwrap(),
            &world,
            BaryxVec3::ZERO,
            &map,
            &mut scratch_poses,
            &mut scratch_transforms,
            &mut snapshot,
        )
        .unwrap();
        assert!(captured);

        let inert_cfg = InertializerConfig::default();
        let mut inert = InertializerState::new(&sk, inert_cfg.mode);
        handoff_ragdoll_to_inertializer(&snapshot, None, &mut inert).unwrap();
        let mut recover = sk.rest_locals().to_vec();
        inert.trigger_transition(&inert_cfg, &recover, None, None);
        inert.update_locals(&inert_cfg, &mut recover, None, 0.0);
        // Root must start smoothly from the fallen ragdoll pelvis height (< 1.5 m).
        assert!(recover[0].translation.y < 1.5 && recover[0].translation.y > 0.5);
    }

    #[cfg(all(feature = "ragdoll", feature = "articulation"))]
    #[test]
    fn articulated_ragdoll_capture_hands_off_to_afterpose_inertializer() {
        use crate::ragdoll::capture_articulated_ragdoll;
        use afterpose::hit_reaction::{RagdollSnapshot, handoff_ragdoll_to_inertializer};
        use afterpose::inertialize::{InertializerConfig, InertializerState};
        use alloc::vec;
        use baryx_ragdoll::{ArticulatedRagdoll3d, RagdollAsset3d};

        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let bone_count = asset.bones().len();

        let mut sb = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
        let mut raw_ids = vec![0_u16; bone_count];
        for (i, bone) in asset.bones().iter().enumerate() {
            let parent = bone.parent.map(|p| raw_ids[p]);
            raw_ids[i] = sb.add_bone(parent, verim_transform_to_afterpose(bone.bind_pose));
        }
        let (sk, remap) = sb.build().unwrap();
        let map: alloc::vec::Vec<Option<afterpose::BoneId>> = raw_ids
            .iter()
            .map(|&idx| Some(remap.old_to_new[usize::from(idx)]))
            .collect();

        let mut world = World3d::new();
        let spawn = BodyPose3d::new(BaryxVec3::new(0.0, 1.5, 0.0), BaryxQuat::IDENTITY);
        let ragdoll = ArticulatedRagdoll3d::spawn(&mut world, asset, spawn).unwrap();
        for _ in 0..5 {
            world.step(1.0 / 60.0).unwrap();
        }

        let mut pose = Pose::from_rest(&sk);
        let mut snapshot = RagdollSnapshot::new(&sk);
        let mut scratch_poses = vec![Transform3::IDENTITY; bone_count];
        let mut scratch_transforms = vec![None; sk.len()];
        let captured = capture_articulated_ragdoll(
            &sk,
            &mut pose,
            &ragdoll,
            &world,
            BaryxVec3::ZERO,
            &map,
            &mut scratch_poses,
            &mut scratch_transforms,
            &mut snapshot,
        )
        .unwrap();
        assert!(captured);

        let inert_cfg = InertializerConfig::default();
        let mut inert = InertializerState::new(&sk, inert_cfg.mode);
        handoff_ragdoll_to_inertializer(&snapshot, None, &mut inert).unwrap();
        let mut recover = sk.rest_locals().to_vec();
        inert.trigger_transition(&inert_cfg, &recover, None, None);
        inert.update_locals(&inert_cfg, &mut recover, None, 0.0);
        assert!(recover[0].translation.y < 1.5 && recover[0].translation.y > 0.5);
    }

    #[cfg(all(feature = "ragdoll", feature = "articulation", feature = "f64-world"))]
    #[test]
    fn f64_world_articulated_ragdoll_capture_rebases_cleanly() {
        use crate::ragdoll::capture_articulated_ragdoll;
        use afterpose::hit_reaction::RagdollSnapshot;
        use alloc::vec;
        use baryx_3d::{DVec3, World3dF64};
        use baryx_ragdoll::{ArticulatedRagdoll3d, RagdollAsset3d};

        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let bone_count = asset.bones().len();

        let mut sb = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
        let mut raw_ids = vec![0_u16; bone_count];
        for (i, bone) in asset.bones().iter().enumerate() {
            let parent = bone.parent.map(|p| raw_ids[p]);
            raw_ids[i] = sb.add_bone(parent, verim_transform_to_afterpose(bone.bind_pose));
        }
        let (sk, remap) = sb.build().unwrap();
        let map: alloc::vec::Vec<Option<afterpose::BoneId>> = raw_ids
            .iter()
            .map(|&idx| Some(remap.old_to_new[usize::from(idx)]))
            .collect();

        let origin = DVec3::new(50_000.0, 0.0, -50_000.0);
        let mut world = World3dF64::new();
        let spawn = BodyPose3d::new(
            DVec3::new(origin.x, origin.y + 1.5, origin.z),
            BaryxQuat::IDENTITY,
        );
        let ragdoll = ArticulatedRagdoll3d::spawn(&mut world, asset, spawn).unwrap();
        for _ in 0..5 {
            world.step(1.0 / 60.0).unwrap();
        }

        let mut pose = Pose::from_rest(&sk);
        let mut snapshot = RagdollSnapshot::new(&sk);
        let mut scratch_poses = vec![Transform3::IDENTITY; bone_count];
        let mut scratch_transforms = vec![None; sk.len()];
        let captured = capture_articulated_ragdoll(
            &sk,
            &mut pose,
            &ragdoll,
            &world,
            origin,
            &map,
            &mut scratch_poses,
            &mut scratch_transforms,
            &mut snapshot,
        )
        .unwrap();
        assert!(captured);
        let root_pos = pose.local(map[0].unwrap()).translation;
        assert!(
            root_pos.x.abs() < 1e-2 && root_pos.z.abs() < 1e-2,
            "{root_pos:?}"
        );
        assert!(root_pos.y < 1.5 && root_pos.y > 0.5, "{root_pos:?}");
    }

    #[test]
    fn steady_state_queries_allocate_nothing() {
        let mut world = World3d::new();
        let floor = world
            .create_body(BodyDesc3d::kinematic_at(BaryxVec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        world
            .attach_shape(
                floor,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(BaryxVec3::new(5.0, 0.5, 5.0)).unwrap(),
                )),
            )
            .unwrap();
        let view = world.sync_queries().unwrap();
        let q = BaryxSpatialQuery::new(view);
        let carrier = carrier_id_for_body(floor);

        // Warm once, then verify 0 heap allocations in steady state.
        let _ = q.cast_ray(Vec3::Y * 2.0, Vec3::NEG_Y, 4.0);
        let _ = q.cast_sphere(Vec3::Y * 2.0, 0.1, Vec3::NEG_Y, 4.0);
        let _ = q.carrier_transform(carrier);

        let info = allocation_counter::measure(|| {
            let r = q.cast_ray(Vec3::Y * 2.0, Vec3::NEG_Y, 4.0).unwrap();
            assert!((r.distance - 2.0).abs() < 1e-4);
            let SphereCastResult::Hit(s) = q.cast_sphere(Vec3::Y * 2.0, 0.1, Vec3::NEG_Y, 4.0)
            else {
                panic!();
            };
            assert!((s.distance - 1.9).abs() < 1e-3);
            assert!(q.carrier_transform(carrier).is_some());
        });
        assert_eq!(info.count_total, 0, "unexpected heap allocations: {info:?}");
    }

    #[test]
    fn boundary_ray_zero_motion_sphere_and_equal_distance_ties() {
        let mut world = World3d::new();
        let a = world
            .create_body(BodyDesc3d::kinematic_at(BaryxVec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        world
            .attach_shape(
                a,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(BaryxVec3::new(2.0, 0.5, 2.0)).unwrap(),
                )),
            )
            .unwrap();
        let b = world
            .create_body(BodyDesc3d::kinematic_at(BaryxVec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        world
            .attach_shape(
                b,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(BaryxVec3::new(2.0, 0.5, 2.0)).unwrap(),
                )),
            )
            .unwrap();
        let view = world.sync_queries().unwrap();
        let q = BaryxSpatialQuery::new(view);

        // Exact tie breaks deterministically in favor of the earlier shape/body handle `a`.
        let hit = q.cast_ray(Vec3::Y * 1.0, Vec3::NEG_Y, 2.0).unwrap();
        assert!((hit.distance - 1.0).abs() < 1e-5);
        assert_eq!(hit.carrier_id, Some(carrier_id_for_body(a)));

        // Tangent ray starting right on top surface boundary (y = 0.0) reports t = 0 and +Y normal.
        let boundary = q.cast_ray(Vec3::ZERO, Vec3::X, 1.0).unwrap();
        assert_eq!(boundary.distance, 0.0);
        assert!(
            vec3_length(boundary.normal - Vec3::Y) < 1e-4,
            "{boundary:?}"
        );

        // Zero-motion overlapping sphere sweep (max_distance = 0.0) reports distance = 0.0.
        let SphereCastResult::Hit(zero_motion) =
            q.cast_sphere(Vec3::Y * 0.05, 0.1, Vec3::NEG_Y, 0.0)
        else {
            panic!("expected zero-motion overlap hit");
        };
        assert_eq!(zero_motion.distance, 0.0);
        assert!(
            vec3_length(zero_motion.normal - Vec3::Y) < 1e-4,
            "{zero_motion:?}"
        );
        assert_eq!(zero_motion.carrier_id, Some(carrier_id_for_body(a)));
    }
}
