//! Use Rapier 3D as the [`SpatialQuery`] backend for [foot planting](afterpose::foot_ik).
//! Borrow a filtered [`QueryPipeline`] after stepping the world and rebuild the view on the
//! next physics tick. Positions, distances and radii use the world's length unit (usually
//! meters). Set [`afterpose::Pose::root`] so FK and queries use the same world coordinates.
//!
//! # Probe a static surface
//!
//! ```
//! use afterpose::SpatialQuery;
//! use afterpose_rapier3d::RapierSpatialQuery;
//! use glam::Vec3;
//! use rapier3d::prelude::{ColliderBuilder, PhysicsWorld};
//!
//! let mut world = PhysicsWorld::new();
//! world.insert_collider(ColliderBuilder::ball(1.0), None);
//! world.step();
//! let query = RapierSpatialQuery::new(world.query_pipeline());
//! let hit = query.cast_ray(Vec3::Y * 2., Vec3::NEG_Y, 2.).unwrap();
//! assert_eq!(hit.distance, 1.0);
//! ```
//!
//! # Allocation and contact contract
//!
//! [`RapierSpatialQuery`] streams filtered BVH candidates directly into a nearest-hit
//! comparison. Rays and sphere sweeps against `Ball`, `Capsule` and `HalfSpace` use
//! allocation-free analytic intersections, including initial overlaps. `Cuboid` initial
//! contacts are also analytic. Other sweeps and contact queries can allocate in Parry.
//! Initial contacts report zero travel and a witness on the original surface.
//! Custom filters and dispatchers must meet their own allocation budgets.
//!
//! Invalid origins, directions or distance limits produce a miss. Sphere radii must be
//! finite and positive. If any candidate's sweep is unsupported, the adapter reports
//! [`SphereCastResult::Unsupported`] so the caller can retry with rays.
//!
//! # Moving platforms and replay
//!
//! Equal distances favor the smallest collider `(index, generation)` independently of BVH
//! visit order. A dynamic or kinematic body's [`CarrierId`] encodes its body handle, so
//! [`SpatialQuery::carrier_transform`] follows both translation and tilt. A stale generation
//! returns `None`. Fixed and standalone colliders use world anchors.
//!
//! For rollback, restore the same world state **and handle assignments**, or capture hits
//! and carrier transforms in [`afterpose::RecordedSpatialQuery`] and replay its cursor.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

use afterpose::{
    CarrierId, RaycastHit, SpatialQuery, SphereCastResult,
    math::{sqrt_f64, vec3_normalize_checked},
};
use core::fmt;
use glam::{Affine3A, Quat, Vec3};
use rapier3d::glamx::DVec3;
use rapier3d::math::{Pose, Vector};
use rapier3d::parry::{
    bounding_volume::{Aabb, BoundingVolume},
    partitioning::{Bvh, BvhNodeIndex, TraversalAction},
    query::{ShapeCastOptions, ShapeCastStatus},
    shape::{Ball, TypedShape},
};
use rapier3d::prelude::{Collider, QueryPipeline, Ray, RigidBodyHandle};

/// Pack a body handle as a carrier, with its generation in the upper 32 bits.
pub fn carrier_id_for_body(handle: RigidBodyHandle) -> CarrierId {
    let (index, generation) = handle.into_raw_parts();
    CarrierId((u64::from(generation) << 32) | u64::from(index))
}

/// Recover the body handle. The caller's body set determines whether it is still live.
pub fn body_handle_from_carrier_id(carrier_id: CarrierId) -> RigidBodyHandle {
    RigidBodyHandle::from_raw_parts(carrier_id.0 as u32, (carrier_id.0 >> 32) as u32)
}

/// A read-only adapter preserving the caller's filter, including any character
/// or sensor exclusions. Fixed and standalone colliders use world anchors.
/// Equal distances are ordered by collider index, then generation. Replay
/// requires the same handle assignments as the original physics tick.
///
/// Rays and sphere sweeps against balls, capsules and half-spaces, plus initial
/// contacts with cuboids, are resolved analytically without heap allocation.
/// Other shapes may invoke allocating Parry contact routines. User-provided
/// filters and dispatchers are responsible for their own allocation behavior.
#[derive(Clone, Copy)]
#[doc(alias = "rapier")]
pub struct RapierSpatialQuery<'a> {
    pipeline: QueryPipeline<'a>,
}

impl fmt::Debug for RapierSpatialQuery<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RapierSpatialQuery").finish_non_exhaustive()
    }
}

impl<'a> RapierSpatialQuery<'a> {
    /// Borrow this tick's colliders and bodies with the pipeline's existing filter.
    /// Exclude the querying character in that filter before constructing the adapter.
    pub fn new(pipeline: QueryPipeline<'a>) -> Self {
        Self { pipeline }
    }

    // Stream filtered candidates directly into the reduction. Identical TOIs
    // must give the same result even after a BVH refit changes visitation order.
    fn closest(
        &self,
        ray: &Ray,
        radius: f32,
        max: f32,
        mut cast: impl FnMut(&Collider, f32) -> Option<Hit>,
    ) -> Option<RaycastHit> {
        let bound = max.next_up().min(f32::MAX);
        let end = ray.point_at(bound);
        let extent = Vector::splat(radius);
        let bounds = Aabb::new(ray.origin.min(end) - extent, ray.origin.max(end) + extent);
        let pipeline = &self.pipeline;
        let mut best: Option<((u32, u32), RaycastHit)> = None;
        visit(pipeline.bvh, None, &bounds, &mut |index| {
            let Some((collider, handle)) = pipeline.colliders.get_unknown_gen(index) else {
                return;
            };
            if !pipeline.filter.test(pipeline.bodies, handle, collider) {
                return;
            }
            // Resolve initial contacts before Parry, even for rays. A solid ray
            // starting at a ball center or tangent to a plane can have no Parry normal.
            let Some((distance, point, normal)) =
                cast_candidate(collider, ray, radius, || cast(collider, bound))
            else {
                return;
            };
            if !(0.0..=max).contains(&distance) || !point.is_finite() {
                return;
            }
            // total_cmp distinguishes signed zeros. Both denote the same TOI.
            let distance = if distance == 0.0 { 0.0 } else { distance };
            let key = handle.into_raw_parts();
            if best.is_some_and(|(other, hit)| {
                distance
                    .total_cmp(&hit.distance)
                    .then(key.cmp(&other))
                    .is_ge()
            }) {
                return;
            }
            let Some(normal) = vec3_normalize_checked(Vec3::from_array(normal.to_array())) else {
                return;
            };
            best = Some((
                key,
                RaycastHit {
                    distance,
                    point: Vec3::from_array(point.to_array()),
                    normal,
                    carrier_id: self.carrier(collider),
                },
            ));
        });
        best.map(|(_, hit)| hit)
    }

    fn carrier(&self, collider: &Collider) -> Option<CarrierId> {
        let handle = collider.parent()?;
        let body = self.pipeline.bodies.get(handle)?;
        (!body.is_fixed()).then(|| carrier_id_for_body(handle))
    }
}

// Parry 0.31 keeps 32 pending branches inline. Start a fresh traversal for
// deeper subtrees before the internal stack could spill onto the heap.
fn visit(bvh: &Bvh, root: Option<BvhNodeIndex>, bounds: &Aabb, leaf: &mut impl FnMut(u32)) {
    let mut remaining = 32;
    bvh.traverse_indexed(root, |node, index| {
        if !node.aabb().intersects(bounds) {
            return TraversalAction::Prune;
        }
        if let Some(id) = node.leaf_data() {
            leaf(id);
        } else if remaining > 0 {
            remaining -= 1;
            return TraversalAction::Continue;
        } else {
            visit(bvh, Some(index), bounds, leaf);
        }
        TraversalAction::Prune
    });
}

type Hit = (f32, Vector, Vector);

// Solve |p + t*d| = r for the entry time. The projected cylinder direction
// need not be unit length. Compute the chord from the closest approach instead
// of subtracting two squared distances of the order of the cast length.
fn radial_entry(p: DVec3, d: DVec3, r: f64) -> Option<f64> {
    let speed2 = d.length_squared();
    let approach = -p.dot(d);
    if speed2 == 0. || approach <= 0. {
        return None;
    }
    let mid = approach / speed2;
    let chord2 = r * r - (p + d * mid).length_squared();
    if chord2 < 0. {
        return None;
    }
    let t = mid - sqrt_f64(chord2 / speed2);
    (t >= 0.).then_some(t)
}

// A ball is a capsule with a zero-length segment. Use the union of the finite
// cylinder and both end balls, then project back onto the uninflated surface.
fn cast_capsule(
    p: DVec3,
    d: DVec3,
    a: DVec3,
    b: DVec3,
    r: f64,
    radius: f64,
) -> Option<(f64, DVec3, DVec3)> {
    let ab = b - a;
    let len2 = ab.length_squared();
    let fraction = |v: DVec3| if len2 == 0. { 0. } else { v.dot(ab) / len2 };
    // A rounded projection subtracted from an axial point can leave a tiny
    // axial residual. Project directly into the plane normal to the segment.
    let radial = |v: DVec3| ab.cross(v.cross(ab)) / len2;
    let project = |v: DVec3| {
        let u = fraction(v - a);
        if u <= 0. {
            (a, v - a)
        } else if u >= 1. {
            (b, v - b)
        } else {
            (a + ab * u, radial(v - a))
        }
    };
    let inflated = r + radius;
    let (c, offset) = project(p);
    let (t, c, offset) = if offset.length_squared() <= inflated * inflated {
        (0., c, offset)
    } else {
        let t = if len2 == 0. {
            radial_entry(p - a, d, inflated)?
        } else {
            let side = radial_entry(radial(p - a), radial(d), inflated)
                .filter(|&t| (0.0..=1.0).contains(&fraction(p - a + d * t)));
            [
                side,
                radial_entry(p - a, d, inflated),
                radial_entry(p - b, d, inflated),
            ]
            .into_iter()
            .flatten()
            .reduce(f64::min)?
        };
        let (c, offset) = project(p + d * t);
        (t, c, offset)
    };
    let n = offset.try_normalize().unwrap_or_else(|| {
        if len2 == 0. {
            -d
        } else {
            // An axial normal would leave the witness inside the cylinder.
            let axis = ab.normalize();
            axis.cross((-d).cross(axis))
                .try_normalize()
                .unwrap_or_else(|| axis.any_orthonormal_vector())
        }
    });
    Some((t, c + n * r, n))
}

fn cast_candidate(
    collider: &Collider,
    ray: &Ray,
    radius: f32,
    fallback: impl FnOnce() -> Option<Hit>,
) -> Option<Hit> {
    let pose = collider.position();
    let translation = pose.translation.as_dvec3();
    let p = ray.origin.as_dvec3() - translation;
    let d = ray.dir.as_dvec3().normalize();
    let radius = f64::from(radius);
    let rotate = |v: Vector| pose.rotation.as_dquat().normalize() * v.as_dvec3();
    let (t, point, normal) = match collider.shape().as_typed_shape() {
        TypedShape::Ball(ball) => {
            cast_capsule(p, d, DVec3::ZERO, DVec3::ZERO, ball.radius.into(), radius)?
        }
        TypedShape::Capsule(c) => cast_capsule(
            p,
            d,
            rotate(c.segment.a),
            rotate(c.segment.b),
            c.radius.into(),
            radius,
        )?,
        TypedShape::HalfSpace(plane) => {
            let n = rotate(plane.normal).normalize();
            let distance = p.dot(n);
            let t = if distance <= radius {
                0.
            } else {
                let approach = -d.dot(n);
                if approach <= 0. {
                    return None;
                }
                (distance - radius) / approach
            };
            let at = p + d * t;
            (t, at - n * at.dot(n), n)
        }
        TypedShape::Cuboid(cuboid) => {
            let p = pose.inverse_transform_point(ray.origin);
            let h = cuboid.half_extents;
            let closest = p.clamp(-h, h);
            let delta = p.as_dvec3() - closest.as_dvec3();
            if delta.length_squared() > radius * radius {
                return fallback();
            }
            let (point, normal) = if let Some(n) = delta.try_normalize() {
                (closest, n.as_vec3())
            } else {
                // Nearest face, including stable ties at the center.
                let i = (h - p.abs()).min_position();
                let mut n = Vector::ZERO;
                n[i] = if p[i] < 0. { -1. } else { 1. };
                let mut point = p;
                point[i] = n[i] * h[i];
                (point, n)
            };
            return Some((
                0.,
                pose.transform_point(point),
                pose.transform_vector(normal),
            ));
        }
        _ => return fallback(),
    };
    Some((t as f32, (translation + point).as_vec3(), normal.as_vec3()))
}

fn project(collider: &Collider, ray: &Ray, boundary_normal: Vector) -> (Vector, Vector) {
    let p = collider
        .shape()
        .project_point(collider.position(), ray.origin, false);
    if p.point == ray.origin
        && boundary_normal.is_finite()
        && boundary_normal.length_squared() > 0.0
    {
        return (ray.origin, boundary_normal);
    }
    let delta = if p.is_inside {
        p.point - ray.origin
    } else {
        ray.origin - p.point
    };
    let scale = delta.abs().max_element();
    if delta.is_finite() && scale > 0. {
        let scaled = delta / scale;
        (p.point, scaled / scaled.length())
    } else {
        (ray.origin, -ray.dir)
    }
}

fn ray(origin: Vec3, direction: Vec3, max_distance: f32) -> Option<Ray> {
    if !origin.is_finite() || !max_distance.is_finite() || max_distance < 0.0 {
        return None;
    }
    let unit = vec3_normalize_checked(direction)?;
    Some(Ray::new(
        Vector::from_array(origin.to_array()),
        Vector::from_array(unit.to_array()),
    ))
}

impl SpatialQuery for RapierSpatialQuery<'_> {
    fn cast_ray(&self, origin: Vec3, unit_dir: Vec3, max_distance: f32) -> Option<RaycastHit> {
        let ray = ray(origin, unit_dir, max_distance)?;
        self.closest(&ray, 0.0, max_distance, |collider, bound| {
            let hit =
                collider
                    .shape()
                    .cast_ray_and_get_normal(collider.position(), &ray, bound, true)?;
            let t = hit.time_of_impact;
            let (point, normal) = if t == 0.0 {
                project(collider, &ray, hit.normal)
            } else {
                (ray.point_at(t), hit.normal)
            };
            Some((t, point, normal))
        })
    }

    fn cast_sphere(
        &self,
        origin: Vec3,
        radius: f32,
        unit_dir: Vec3,
        max_distance: f32,
    ) -> SphereCastResult {
        if !radius.is_finite() || radius <= 0.0 {
            return SphereCastResult::Miss;
        }
        let Some(ray) = ray(origin, unit_dir, max_distance) else {
            return SphereCastResult::Miss;
        };
        let start = Pose::from_translation(ray.origin);
        let ball = Ball::new(radius);
        let mut unsupported = false;
        let closest = self.closest(&ray, radius, max_distance, |collider, bound| {
            let pose = collider.position();
            let shape = collider.shape();
            let relative = pose.inv_mul(&start);
            let hit = self
                .pipeline
                .dispatcher
                .cast_shapes(
                    &relative,
                    pose.inverse_transform_vector(ray.dir),
                    shape,
                    &ball,
                    ShapeCastOptions::with_max_time_of_impact(bound),
                )
                .unwrap_or_else(|_| {
                    unsupported = true;
                    None
                })?;
            let (point, normal) = if hit.status == ShapeCastStatus::PenetratingOrWithinTargetDist {
                let exact = self
                    .pipeline
                    .dispatcher
                    .contact(&relative, shape, &ball, 0.0)
                    .ok()
                    .flatten();
                if let Some(c) = exact {
                    (
                        pose.transform_point(c.point1),
                        pose.transform_vector(c.normal1),
                    )
                } else {
                    project(collider, &ray, Vector::ZERO)
                }
            } else {
                let world = hit.transform1_by(pose);
                (world.witness1, world.normal1)
            };
            Some((hit.time_of_impact, point, normal))
        });
        if unsupported {
            SphereCastResult::Unsupported
        } else {
            closest.map_or(SphereCastResult::Miss, SphereCastResult::Hit)
        }
    }

    fn carrier_transform(&self, carrier_id: CarrierId) -> Option<Affine3A> {
        let handle = body_handle_from_carrier_id(carrier_id);
        let body = self.pipeline.bodies.get(handle)?;
        if body.is_fixed() {
            return None;
        }
        let p = body.position();
        Some(Affine3A::from_rotation_translation(
            Quat::from_array(p.rotation.to_array()),
            Vec3::from_array(p.translation.to_array()),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use afterpose::foot_ik::{
        FootPlantingConfig, FootPlantingState, LegConfig, step_foot_planting,
    };
    use afterpose::math::{
        quat_from_axis_angle, quat_mul_vec3, try_invert_affine, vec3_dot, vec3_length,
    };
    use afterpose::{BoneId, CoordSystem, NoopDebugSink, SkeletonBuilder, Transform};
    use rapier3d::prelude::{ColliderBuilder, PhysicsWorld, QueryFilter, RigidBodyBuilder};

    use rapier3d::parry::{
        query::{
            ClosestPoints, Contact, NonlinearRigidMotion, QueryDispatcher, ShapeCastHit,
            ShapeDistance, ShapeIntersection, Unsupported,
        },
        shape::{Shape, SharedShape},
    };

    #[test]
    fn carrier_roundtrip_preserves_index_and_generation() {
        let handle = RigidBodyHandle::from_raw_parts(0x89ab_cdef, 0xfedc_ba98);
        let id = carrier_id_for_body(handle);
        assert_eq!(id, CarrierId(0xfedc_ba98_89ab_cdef));
        assert_eq!(body_handle_from_carrier_id(id), handle);
    }

    enum TestDispatcher {
        NoSweeps,
        Penetrating,
    }
    use TestDispatcher::NoSweeps;

    impl QueryDispatcher for TestDispatcher {
        fn intersection_test(
            &self,
            _: &Pose,
            _: &dyn Shape,
            _: &dyn Shape,
        ) -> Result<ShapeIntersection, Unsupported> {
            Err(Unsupported)
        }
        fn distance(
            &self,
            _: &Pose,
            _: &dyn Shape,
            _: &dyn Shape,
        ) -> Result<ShapeDistance, Unsupported> {
            Err(Unsupported)
        }
        fn contact(
            &self,
            relative: &Pose,
            _: &dyn Shape,
            _: &dyn Shape,
            prediction: f32,
        ) -> Result<Option<Contact>, Unsupported> {
            if matches!(self, Self::NoSweeps) {
                return Err(Unsupported);
            }
            assert_eq!(prediction, 0.);
            assert!((relative.translation - Vector::X * 0.25).length() < 1e-6);
            Ok(Some(Contact::new(
                Vector::Y,
                Vector::ZERO,
                Vector::Y,
                -Vector::Y,
                -0.25,
            )))
        }
        fn closest_points(
            &self,
            _: &Pose,
            _: &dyn Shape,
            _: &dyn Shape,
            _: f32,
        ) -> Result<ClosestPoints, Unsupported> {
            Err(Unsupported)
        }
        fn cast_shapes(
            &self,
            _: &Pose,
            _: Vector,
            _: &dyn Shape,
            _: &dyn Shape,
            _: ShapeCastOptions,
        ) -> Result<Option<ShapeCastHit>, Unsupported> {
            if matches!(self, Self::NoSweeps) {
                return Err(Unsupported);
            }
            Ok(Some(ShapeCastHit {
                time_of_impact: 0.,
                status: ShapeCastStatus::PenetratingOrWithinTargetDist,
                witness1: Vector::ZERO,
                witness2: Vector::ZERO,
                normal1: Vector::ZERO,
                normal2: Vector::ZERO,
                subshape1: 0,
                subshape2: 0,
            }))
        }
        fn cast_shapes_nonlinear(
            &self,
            _: &NonlinearRigidMotion,
            _: &dyn Shape,
            _: &NonlinearRigidMotion,
            _: &dyn Shape,
            _: f32,
            _: f32,
            _: bool,
        ) -> Result<Option<ShapeCastHit>, Unsupported> {
            Err(Unsupported)
        }
    }

    #[test]
    fn penetrating_recovery_uses_custom_contact_in_collider_space() {
        let mut world = PhysicsWorld::new();
        world.insert_collider(
            ColliderBuilder::cylinder(1., 1.)
                .rotation(Vector::Z * core::f32::consts::FRAC_PI_2)
                .translation(Vector::X * 3.),
            None,
        );
        world.step();
        let mut pipeline = world.query_pipeline();
        pipeline.dispatcher = &TestDispatcher::Penetrating;
        let query = RapierSpatialQuery::new(pipeline);
        let SphereCastResult::Hit(hit) =
            query.cast_sphere(Vec3::new(3., 0.25, 0.), 0.2, Vec3::NEG_Z, 1.)
        else {
            panic!()
        };
        assert_eq!(hit.distance, 0.);
        assert!(hit.point.abs_diff_eq(Vec3::X * 2., 1e-6));
        assert!(hit.normal.abs_diff_eq(Vec3::NEG_X, 1e-6));
    }

    #[test]
    fn shallow_compound_interior_keeps_surface_normal() {
        let mut world = PhysicsWorld::new();
        world.insert_collider(
            ColliderBuilder::compound(vec![(Pose::IDENTITY, SharedShape::cuboid(1., 1., 1.))]),
            None,
        );
        world.step();
        let query = RapierSpatialQuery::new(world.query_pipeline());
        let hit = query
            .cast_ray(Vec3::X * 1f32.next_down(), Vec3::Y, 1.)
            .unwrap();
        assert_eq!(
            (hit.distance, hit.point, hit.normal),
            (0., Vec3::X, Vec3::X)
        );
    }

    #[test]
    fn concentric_cuboid_and_axial_capsule_project_to_boundary() {
        for (shape, radius, origin) in [
            (ColliderBuilder::cuboid(0.25, 1., 2.), 0.25, Vec3::ZERO),
            (ColliderBuilder::capsule_y(1., 0.5), 0.5, Vec3::ZERO),
            (ColliderBuilder::capsule_y(0.4, 0.5), 0.5, Vec3::Y * 0.01),
        ] {
            let mut world = PhysicsWorld::new();
            world.insert_collider(shape, None);
            world.step();
            let q = RapierSpatialQuery::new(world.query_pipeline());
            let ray = q.cast_ray(origin, Vec3::NEG_Y, 0.).unwrap();
            assert_eq!(ray.distance, 0.);
            assert_eq!(ray.normal.y, 0.);
            assert_eq!(ray.point, origin + ray.normal * radius);
            assert_eq!(
                q.cast_sphere(origin, 0.1, Vec3::NEG_Y, 0.),
                SphereCastResult::Hit(ray)
            );
        }
    }

    #[test]
    fn analytic_sweeps_bypass_dispatcher_and_preserve_surface_witnesses() {
        for (shape, origin, dir, distance, point, normal) in [
            (
                ColliderBuilder::ball(1.),
                Vec3::X * 10000.,
                Vec3::NEG_X,
                9998.75,
                Vec3::X,
                Vec3::X,
            ),
            (
                ColliderBuilder::ball(1.).translation(Vector::X * 10000.),
                Vec3::ZERO,
                Vec3::X,
                9998.75,
                Vec3::X * 9999.,
                Vec3::NEG_X,
            ),
            (
                ColliderBuilder::ball(1.),
                Vec3::new(-2., 1.25, 0.),
                Vec3::X,
                2.,
                Vec3::Y,
                Vec3::Y,
            ),
            (
                ColliderBuilder::capsule_y(1., 0.5),
                Vec3::new(2., 0.5, 0.),
                Vec3::NEG_X,
                1.25,
                Vec3::new(0.5, 0.5, 0.),
                Vec3::X,
            ),
            (
                ColliderBuilder::capsule_y(1., 0.5),
                Vec3::new(-2., 1.75, 0.),
                Vec3::X,
                2.,
                Vec3::Y * 1.5,
                Vec3::Y,
            ),
            (
                ColliderBuilder::capsule_y(0., 0.5),
                Vec3::Y,
                Vec3::NEG_Y,
                0.25,
                Vec3::Y * 0.5,
                Vec3::Y,
            ),
            (
                ColliderBuilder::new(SharedShape::halfspace(Vector::Y)),
                Vec3::Y,
                Vec3::NEG_Y,
                0.75,
                Vec3::ZERO,
                Vec3::Y,
            ),
        ] {
            let mut world = PhysicsWorld::new();
            world.insert_collider(shape, None);
            world.step();
            let mut pipeline = world.query_pipeline();
            pipeline.dispatcher = &NoSweeps;
            let q = RapierSpatialQuery::new(pipeline);
            let SphereCastResult::Hit(hit) = q.cast_sphere(origin, 0.25, dir, distance) else {
                panic!("miss from {origin:?}")
            };
            assert_eq!(
                (hit.distance, hit.point, hit.normal),
                (distance, point, normal)
            );
            assert_eq!(
                q.cast_sphere(origin, 0.25, dir, distance.next_down()),
                SphereCastResult::Miss
            );
            assert_eq!(
                q.cast_sphere(origin, 0.25, -dir, distance),
                SphereCastResult::Miss
            );
        }
    }

    #[test]
    fn tangent_halfspace_ray_starts_in_contact() {
        let mut world = PhysicsWorld::new();
        world.insert_collider(
            ColliderBuilder::new(SharedShape::halfspace(Vector::Y)),
            None,
        );
        world.step();
        let q = RapierSpatialQuery::new(world.query_pipeline());
        let hit = q.cast_ray(Vec3::Z, Vec3::X, 0.).unwrap();
        assert_eq!(
            (hit.distance, hit.point, hit.normal),
            (0., Vec3::Z, Vec3::Y)
        );
        assert!(q.cast_ray(Vec3::Y, Vec3::X, 1.).is_none());
    }

    fn floor() -> ColliderBuilder {
        ColliderBuilder::cuboid(3.0, 0.1, 3.0).translation(Vector::new(0., -0.1, 0.))
    }

    #[test]
    fn capsule_interior_near_axis_has_a_radial_normal() {
        let mut world = PhysicsWorld::new();
        world.insert_collider(ColliderBuilder::capsule_y(1., 0.5), None);
        world.step();
        let query = RapierSpatialQuery::new(world.query_pipeline());
        let origin = Vec3::new(1e-8, 0.1, 0.);
        let ray = query.cast_ray(origin, Vec3::NEG_Y, 1.).unwrap();
        let SphereCastResult::Hit(sphere) = query.cast_sphere(origin, 0.1, Vec3::NEG_Y, 1.) else {
            panic!()
        };
        for hit in [ray, sphere] {
            assert_eq!(hit.distance, 0.);
            assert!(vec3_length(hit.normal - Vec3::X) < 1e-6);
            assert!(vec3_length(hit.point - Vec3::new(0.5, 0.1, 0.)) < 1e-6);
        }
    }

    #[test]
    fn penetrating_primitives_bypass_the_dispatcher() {
        for shape in [
            ColliderBuilder::ball(1.).translation(Vector::NEG_Y),
            floor(),
            ColliderBuilder::capsule_x(1., 0.5).translation(Vector::NEG_Y * 0.5),
            ColliderBuilder::new(SharedShape::halfspace(Vector::Y)),
        ] {
            let mut world = PhysicsWorld::new();
            world.insert_collider(shape, None);
            world.step();
            let mut pipeline = world.query_pipeline();
            pipeline.dispatcher = &NoSweeps;
            let query = RapierSpatialQuery::new(pipeline);
            for y in [-0.07, 0.07] {
                let SphereCastResult::Hit(hit) =
                    query.cast_sphere(Vec3::Y * y, 0.08, Vec3::NEG_Y, 1.)
                else {
                    panic!("expected analytical contact");
                };
                assert_eq!(hit.distance, 0.);
                assert!(vec3_length(hit.point) < 1e-6);
                assert_eq!(hit.normal, Vec3::Y);
            }
        }
    }

    #[test]
    fn unsupported_candidates_fall_back_only_after_filtering() {
        let mut world = PhysicsWorld::new();
        let handle = world.insert_collider(floor(), None);
        world.step();
        let mut pipeline = world.query_pipeline();
        pipeline.dispatcher = &NoSweeps;
        let cast = |pipeline| {
            RapierSpatialQuery::new(pipeline).cast_sphere(Vec3::Y, 0.08, Vec3::NEG_Y, 2.)
        };
        assert_eq!(cast(pipeline), SphereCastResult::Unsupported);
        pipeline.filter = QueryFilter::default().exclude_collider(handle);
        assert_eq!(cast(pipeline), SphereCastResult::Miss);
    }

    #[test]
    fn surface_rays_keep_outward_normals_on_slopes() {
        let mut world = PhysicsWorld::new();
        let n = Vector::new(0.6, 0.8, 0.);
        world.insert_collider(ColliderBuilder::new(SharedShape::halfspace(n)), None);
        world.step();
        let q = RapierSpatialQuery::new(world.query_pipeline());
        let hit = q.cast_ray(Vec3::ZERO, Vec3::NEG_Y, 1.).unwrap();
        assert_eq!(hit.distance, 0.);
        assert_eq!(hit.normal, Vec3::new(0.6, 0.8, 0.));
    }

    #[test]
    fn signed_zero_ties_use_the_lower_handle() {
        let mut world = PhysicsWorld::new();
        let center = Vector::NEG_X + Vector::NEG_Y;
        let body = world.insert_body(RigidBodyBuilder::kinematic_position_based());
        world.insert_collider(ColliderBuilder::ball(1.).translation(center), Some(body));
        let plane = world.insert_collider(
            ColliderBuilder::new(SharedShape::halfspace(Vector::Y)),
            None,
        );
        world.step();
        let ray = Ray::new(Vector::NEG_X, Vector::NEG_Y);
        let c = &world.colliders[plane];
        let raw = c
            .shape()
            .cast_ray_and_get_normal(c.position(), &ray, 1., true)
            .unwrap();
        assert_eq!(raw.time_of_impact.to_bits(), (-0.0f32).to_bits());
        let q = RapierSpatialQuery::new(world.query_pipeline());
        let hit = q.cast_ray(Vec3::NEG_X, Vec3::NEG_Y, 1.).unwrap();
        assert_eq!(hit.distance.to_bits(), 0);
        assert!(hit.carrier_id.is_some());
    }

    #[test]
    fn initial_overlaps_recover_the_surface_and_coincident_centres_have_a_default() {
        let mut world = PhysicsWorld::new();
        let center = Vec3::new(3., 1., 2.);
        world.insert_collider(
            ColliderBuilder::ball(1.).translation(Vector::from_array(center.to_array())),
            None,
        );
        world.step();
        let query = RapierSpatialQuery::new(world.query_pipeline());
        for x in [1.125, 0.125, 0.] {
            let origin = center + Vec3::X * x;
            let SphereCastResult::Hit(hit) = query.cast_sphere(origin, 0.25, -Vec3::Y, 0.) else {
                panic!()
            };
            assert_eq!(hit.distance, 0.);
            if x == 0. {
                assert_eq!((hit.point, hit.normal), (center + Vec3::Y, Vec3::Y));
            } else {
                assert_eq!((hit.point, hit.normal), (center + Vec3::X, Vec3::X));
            }
        }
        world.insert_collider(floor(), None);
        world.step();
        let query = RapierSpatialQuery::new(world.query_pipeline());
        for y in [0.079, -0.07] {
            let SphereCastResult::Hit(hit) = query.cast_sphere(Vec3::Y * y, 0.08, -Vec3::Y, 1.)
            else {
                panic!()
            };
            assert_eq!(hit.distance, 0.);
            assert!(vec3_length(hit.point) < 1e-5);
            assert!(vec3_length(hit.normal - Vec3::Y) < 1e-5);
        }
    }

    #[test]
    fn finite_cast_intervals_are_closed_and_inside_rays_project_to_the_surface() {
        let mut world = PhysicsWorld::new();
        world.insert_collider(ColliderBuilder::ball(1.), None);
        world.step();
        let query = RapierSpatialQuery::new(world.query_pipeline());
        let origin = Vec3::Y * 2.;
        assert_eq!(query.cast_ray(origin, -Vec3::Y, 1.).unwrap().distance, 1.);
        assert!(query.cast_ray(origin, -Vec3::Y, 1f32.next_down()).is_none());
        let SphereCastResult::Hit(hit) = query.cast_sphere(origin, 0.25, -Vec3::Y, 0.75) else {
            panic!()
        };
        assert_eq!(hit.distance, 0.75);
        assert_eq!(
            query.cast_sphere(origin, 0.25, -Vec3::Y, 0.75f32.next_down()),
            SphereCastResult::Miss
        );
        let inside = query.cast_ray(Vec3::X * 0.5, -Vec3::Y, 0.).unwrap();
        assert_eq!(
            (inside.distance, inside.point, inside.normal),
            (0., Vec3::X, Vec3::X)
        );
        let center = query.cast_ray(Vec3::ZERO, -Vec3::Y, 0.).unwrap();
        assert_eq!((center.point, center.normal), (Vec3::Y, Vec3::Y));
        world.insert_collider(
            ColliderBuilder::cuboid(1., 1., 1.).translation(Vector::X * 4.),
            None,
        );
        world.step();
        let query = RapierSpatialQuery::new(world.query_pipeline());
        let inside = query.cast_ray(Vec3::X * 4.5, -Vec3::Y, 0.).unwrap();
        assert_eq!((inside.point, inside.normal), (Vec3::X * 5., Vec3::X));
    }

    #[test]
    fn equal_toi_uses_collider_handle_independent_of_bvh_and_body_order() {
        for reverse in [false, true] {
            let mut world = PhysicsWorld::new();
            let a = world.insert_body(RigidBodyBuilder::kinematic_position_based());
            let b = world.insert_body(RigidBodyBuilder::kinematic_position_based());
            let [first, second] = if reverse { [b, a] } else { [a, b] };
            let mut low = world.insert_collider(floor(), Some(first));
            let high = world.insert_collider(floor(), Some(second));
            if reverse {
                // Insert the smaller index last, with a newer generation.
                world.remove_collider(low).unwrap();
                low = world.insert_collider(floor(), Some(first));
                assert!(low.into_raw_parts().0 < high.into_raw_parts().0);
                assert!(low.into_raw_parts().1 > high.into_raw_parts().1);
            }
            // Exercise segmented traversal and change the order of leaf visits.
            for _ in 0..80 {
                world.insert_collider(floor(), None);
            }
            world.step();
            for (excluded, expected) in [(None, first), (Some(high), first), (Some(low), second)] {
                let filter = QueryFilter {
                    exclude_collider: excluded,
                    ..Default::default()
                };
                let query = RapierSpatialQuery::new(world.query_pipeline_with_filter(filter));
                let id = Some(carrier_id_for_body(expected));
                let ray = query.cast_ray(Vec3::Y, -Vec3::Y, 2.).unwrap();
                let SphereCastResult::Hit(sphere) = query.cast_sphere(Vec3::Y, 0.1, -Vec3::Y, 2.)
                else {
                    panic!()
                };
                assert_eq!(ray.carrier_id, id);
                assert_eq!(sphere.carrier_id, id);
            }
        }
    }

    #[test]
    fn slope_reports_world_witness_and_distance_along_unit_direction() {
        let mut world = PhysicsWorld::new();
        let angle = core::f32::consts::FRAC_PI_6;
        let (_, collider) = world.insert(
            RigidBodyBuilder::fixed().rotation(Vector::Z * angle),
            floor(),
        );
        world.step();
        let query = RapierSpatialQuery::new(world.query_pipeline());
        let n = quat_mul_vec3(quat_from_axis_angle(Vec3::Z, angle), Vec3::Y);
        let ray = query.cast_ray(Vec3::Y, -Vec3::Y * 4., 1.1).unwrap();
        assert_eq!(ray.carrier_id, None);
        assert!((ray.distance - 1.).abs() < 1e-5);
        assert!(vec3_length(ray.point) < 1e-5 && vec3_length(ray.normal - n) < 1e-5);
        let SphereCastResult::Hit(ball) = query.cast_sphere(Vec3::Y, 0.1, -Vec3::Y * 2., 1.) else {
            panic!()
        };
        assert_eq!(ball.carrier_id, None);
        assert!((ball.distance - (1. - 0.1 / n.y)).abs() < 0.001);
        assert!(vec3_dot(ball.point, n).abs() < 0.001);
        assert!(vec3_length(ball.normal - n) < 0.001);
        assert_eq!(
            query.cast_sphere(Vec3::Y, 0.1, -Vec3::Y, 0.5),
            SphereCastResult::Miss
        );
        assert!(query.cast_ray(Vec3::Y, Vec3::ZERO, 1.).is_none());
        let filter = QueryFilter::default().exclude_collider(collider);
        let excluded = RapierSpatialQuery::new(world.query_pipeline_with_filter(filter));
        assert!(excluded.cast_ray(Vec3::Y, -Vec3::Y, 2.).is_none());
    }

    #[test]
    fn kinematic_elevator_keeps_both_ankles_in_body_space_and_rejects_stale_handles() {
        let mut world = PhysicsWorld::new();
        let (body, _) = world.insert(RigidBodyBuilder::kinematic_position_based(), floor());
        world.step();
        let query = RapierSpatialQuery::new(world.query_pipeline());
        let id = query
            .cast_ray(Vec3::Y, -Vec3::Y, 2.)
            .unwrap()
            .carrier_id
            .unwrap();
        assert_eq!(id, carrier_id_for_body(body));
        assert_eq!(query.carrier_transform(id), Some(Affine3A::IDENTITY));

        let mut b = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
        b.add_bone(None, Transform::IDENTITY);
        b.add_bone(Some(0), Transform::from_translation(Vec3::Y));
        for x in [-0.15, 0.15] {
            let hip = b.add_bone(Some(1), Transform::from_translation(Vec3::X * x));
            let knee = b.add_bone(
                Some(hip),
                Transform::from_translation(Vec3::new(0., -0.46, -0.2)),
            );
            b.add_bone(
                Some(knee),
                Transform::from_translation(Vec3::new(0., -0.46, 0.2)),
            );
        }
        let (s, _) = b.build().unwrap();
        let config = FootPlantingConfig {
            pelvis: BoneId(1),
            legs: [2, 5].map(|i| LegConfig {
                hip: BoneId(i),
                knee: BoneId(i + 1),
                ankle: BoneId(i + 2),
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut state = FootPlantingState::default();
        let mut pose = afterpose::Pose::from_rest(&s);
        for i in 0..=20 {
            let t = i as f32 / 20.;
            let rot = quat_from_axis_angle(Vec3::Z, 0.2 * t);
            let translation = Vec3::new(0.05, 0.15, 0.) * t;
            world.bodies[body].set_next_kinematic_position(Pose::from_parts(
                Vector::from_array(translation.to_array()),
                rapier3d::math::Rotation::from_array(rot.to_array()),
            ));
            world.step();
            let query = RapierSpatialQuery::new(world.query_pipeline());
            let platform = query.carrier_transform(id).unwrap();
            let inv = try_invert_affine(platform).unwrap();
            assert!(vec3_length(Vec3::from(platform.translation) - translation) < 1e-5);
            assert!(
                vec3_length(Vec3::from(platform.matrix3.y_axis) - quat_mul_vec3(rot, Vec3::Y))
                    < 1e-5
            );
            pose.reset_to_rest(&s, Affine3A::IDENTITY).unwrap();
            let plan = step_foot_planting(
                &s,
                &mut pose,
                &config,
                &mut state,
                &query,
                [Some(true); 2],
                1. / 60.,
                &mut NoopDebugSink,
            );
            for (j, leg) in config.legs.iter().enumerate() {
                assert!(plan.legs[j].hit && plan.legs[j].locked);
                assert_eq!(state.foot_locks[j].carrier_id, Some(id));
                let ankle = pose.model_if_synced(leg.ankle).unwrap();
                let local = inv.transform_point3(ankle.translation.into());
                let expected = Vec3::new([-0.15, 0.15][j], 0.08, 0.);
                assert!(vec3_length(local - expected) < 0.0002, "{local:?}");
            }
        }
        world.remove_body(body).unwrap();
        let (replacement, _) = world.insert(RigidBodyBuilder::dynamic(), floor());
        assert_eq!(replacement.into_raw_parts().0, body.into_raw_parts().0);
        world.step();
        let query = RapierSpatialQuery::new(world.query_pipeline());
        assert_eq!(query.carrier_transform(id), None);
        let new_id = query
            .cast_ray(Vec3::Y, -Vec3::Y, 2.)
            .unwrap()
            .carrier_id
            .unwrap();
        assert_ne!(new_id, id);
        assert!(query.carrier_transform(new_id).is_some());
    }
}
