//! Analytical contacts. Resolved shapes and particles share the same simulation frame.
//!
//! Author [`ColliderShape`] in bone-local units. [`SpringColliderConfig::resolve`] takes
//! the bone-to-simulation transform once per substep. Use [`ResolvedCollider::resolve_point`]
//! for individual tails and [`resolve_rod_vs_collider`] for the segment between particles.

use crate::debug::DebugSink;
use crate::math::*;
use crate::skeleton::BoneId;
use glam::{Affine3A, Mat3A, Quat, Vec3};

/// Analytic geometry authored in bone space and resolved into the chain's simulation space.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ColliderShape {
    /// Round obstacle or containment volume.
    Sphere {
        /// Center relative to the frame origin.
        offset: Vec3,
        /// Nonnegative radius in frame units.
        radius: f32,
        /// Keep particles inside the volume when true, outside otherwise.
        inside: bool,
    },
    /// Constant-radius volume swept along a segment.
    Capsule {
        /// Center of the first end cap in the shape's frame.
        head: Vec3,
        /// Center of the second end cap in the same frame.
        tail: Vec3,
        /// Nonnegative common radius in frame units.
        radius: f32,
        /// Keep particles inside the volume when true, outside otherwise.
        inside: bool,
    },
    /// Exterior obstacle with a different radius at each end.
    TaperedCapsule {
        /// Center of the first end cap in the shape's frame.
        head: Vec3,
        /// Center of the second end cap in the same frame.
        tail: Vec3,
        /// Nonnegative radius at `head` in frame units.
        radius0: f32,
        /// Nonnegative radius at `tail` in frame units.
        radius1: f32,
    },
    /// Oriented box with three perpendicular local axes.
    Obb {
        /// Box center relative to the frame origin.
        offset: Vec3,
        /// Unit quaternion orienting the box axes in the enclosing frame.
        rotation: Quat,
        /// Nonnegative distances from center to faces along the box axes.
        half_extents: Vec3,
    },
    /// Infinite plane bounding the allowed side of space.
    HalfSpacePlane {
        /// Point on the plane in frame coordinates.
        offset: Vec3,
        /// Nonzero vector pointing toward the permitted half-space.
        normal: Vec3,
    },
}

/// A per-frame world-space collider supplied outside the static [`super::SpringRigConfig`],
/// such as held props, neighboring characters, or nearby world geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExternalSpringCollider {
    /// Analytical shape in the collider's own local frame.
    pub shape: ColliderShape,
    /// World-space transform of the collider for the current display frame.
    pub world_transform: Affine3A,
}

impl ExternalSpringCollider {
    pub(super) fn valid(&self) -> bool {
        self.world_transform.is_finite() && self.shape.valid()
    }

    pub(super) fn resolve(&self, to_sim: Option<&Affine3A>) -> Option<ResolvedCollider> {
        if !self.valid() {
            return None;
        }
        let transform = to_sim.map_or(self.world_transform, |m| *m * self.world_transform);
        if !transform.is_finite() {
            return None;
        }
        let resolved = self.shape.resolve(transform);
        resolved.shape.valid().then_some(resolved)
    }
}

/// Collision volume attached to one animated joint.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpringColliderConfig {
    /// Skeleton bone providing the local-to-model transform.
    pub bone: BoneId,
    /// Geometry expressed in the attached bone's local frame.
    pub shape: ColliderShape,
}

/// Geometry transformed once for reuse by particles in the same simulation frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedCollider {
    /// Shape in the same coordinates as the positions being projected.
    pub shape: ColliderShape,
}

// Gershgorin bounds on the eigenvalues of AᵀA. Containment needs the
// lower bound, exterior contact the upper. Use f64 even for very large axes.
fn radius_scale(m: Mat3A, inside: bool) -> f32 {
    let [x, y, z] = [m.x_axis, m.y_axis, m.z_axis].map(Vec3::from);
    let xy = dot64(x, y).abs();
    let xz = dot64(x, z).abs();
    let yz = dot64(y, z).abs();
    let k = if inside {
        (dot64(x, x) - xy - xz)
            .min(dot64(y, y) - xy - yz)
            .min(dot64(z, z) - xz - yz)
    } else {
        (dot64(x, x) + xy + xz)
            .max(dot64(y, y) + xy + yz)
            .max(dot64(z, z) + xz + yz)
    };
    sqrt_f64(k).min(f64::from(f32::MAX)) as f32
}

fn dot64(a: Vec3, b: Vec3) -> f64 {
    f64::from(a.x) * f64::from(b.x)
        + f64::from(a.y) * f64::from(b.y)
        + f64::from(a.z) * f64::from(b.z)
}

fn distance(v: Vec3) -> f32 {
    let sq = vec3_length_sq(v);
    if sq.is_finite() {
        sqrt(sq)
    } else if v.is_finite() {
        sqrt_f64(dot64(v, v)) as f32
    } else {
        f32::INFINITY
    }
}

impl ColliderShape {
    pub(super) fn valid(&self) -> bool {
        let radius_ok = |r: f32| r.is_finite() && r >= 0.0;
        match *self {
            Self::Sphere { offset, radius, .. } => offset.is_finite() && radius_ok(radius),
            Self::Capsule {
                head, tail, radius, ..
            } => head.is_finite() && tail.is_finite() && radius_ok(radius),
            Self::TaperedCapsule {
                head,
                tail,
                radius0,
                radius1,
            } => head.is_finite() && tail.is_finite() && radius_ok(radius0) && radius_ok(radius1),
            Self::Obb {
                offset,
                rotation,
                half_extents,
            } => {
                let norm = quat_length_sq(rotation);
                offset.is_finite()
                    && norm.is_finite()
                    && norm > EPS_SQ
                    && half_extents.is_finite()
                    && half_extents.min_element() >= 0.0
            }
            Self::HalfSpacePlane { offset, normal } => {
                offset.is_finite() && vec3_normalize_checked(normal).is_some()
            }
        }
    }
}

impl SpringColliderConfig {
    /// Resolve once per substep using `world_to_sim * bone_model`.
    /// A plane with an unusable transform is disabled with a zero normal.
    pub fn resolve(&self, bone_to_sim: Affine3A) -> ResolvedCollider {
        self.shape.resolve(bone_to_sim)
    }
}

impl ColliderShape {
    fn resolve(self, bone_to_sim: Affine3A) -> ResolvedCollider {
        use ColliderShape::*;
        let m = bone_to_sim.matrix3;
        let point = |p| bone_to_sim.transform_point3(p);
        let shape = match self {
            Sphere {
                offset,
                radius,
                inside,
            } => Sphere {
                offset: point(offset),
                radius: radius.max(0.0) * radius_scale(m, inside),
                inside,
            },
            Capsule {
                head,
                tail,
                radius,
                inside,
            } => Capsule {
                head: point(head),
                tail: point(tail),
                radius: radius.max(0.0) * radius_scale(m, inside),
                inside,
            },
            TaperedCapsule {
                head,
                tail,
                radius0,
                radius1,
            } => {
                let k = radius_scale(m, false);
                TaperedCapsule {
                    head: point(head),
                    tail: point(tail),
                    radius0: radius0.max(0.0) * k,
                    radius1: radius1.max(0.0) * k,
                }
            }
            HalfSpacePlane { offset, normal } => {
                let n = vec3_normalize_checked(normal).and_then(|unit| {
                    let inverse = try_invert_mat3a(m)?;
                    let n = mat3a_mul_vec3(inverse.transpose(), unit);
                    let scale = n.abs().max_element();
                    if !scale.is_normal() {
                        return None;
                    }
                    vec3_normalize_checked(n / scale)
                });
                HalfSpacePlane {
                    offset: point(offset),
                    normal: n.unwrap_or(Vec3::ZERO),
                }
            }
            Obb {
                offset,
                rotation,
                half_extents,
            } => {
                let axes = m * Mat3A::from_quat(quat_normalize(rotation));
                let rotation = extract_rotation_or_identity(axes);
                // Project all three transformed half-axes onto the orthonormal box basis.
                let extent =
                    |axis, size| quat_mul_vec3(rotation.conjugate(), Vec3::from(axis) * size).abs();
                let half_extents = extent(axes.x_axis, half_extents.x)
                    + extent(axes.y_axis, half_extents.y)
                    + extent(axes.z_axis, half_extents.z);
                Obb {
                    offset: point(offset),
                    rotation,
                    half_extents,
                }
            }
        };
        ResolvedCollider { shape }
    }
}

fn closest(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    if p == a || p == b {
        return p;
    }
    let axis = b - a;
    let numerator = vec3_dot(p - a, axis);
    let denominator = vec3_length_sq(axis);
    let t = if numerator.is_finite() && denominator.is_finite() {
        if denominator == 0.0 {
            return a;
        }
        numerator / denominator
    } else {
        let mut n = 0.0;
        let mut d = 0.0;
        for i in 0..3 {
            let v = f64::from(b[i]) - f64::from(a[i]);
            n += (f64::from(p[i]) - f64::from(a[i])) * v;
            d += v * v;
        }
        if d == 0.0 {
            return a;
        }
        (n / d) as f32
    };
    if t <= 0.0 {
        a
    } else if t >= 1.0 {
        b
    } else {
        vec3_lerp(a, b, t)
    }
}

fn sphere(p: Vec3, center: Vec3, radius: f32, inside: bool, hit: f32, fallback: Vec3) -> Vec3 {
    let d = p - center;
    let len = distance(d);
    if !len.is_finite() {
        if !inside {
            return p;
        }
        let delta: [f64; 3] = core::array::from_fn(|i| f64::from(p[i]) - f64::from(center[i]));
        let len = sqrt_f64(delta.iter().map(|x| x * x).sum());
        let scale = f64::from((radius - hit).max(0.0)) / len;
        return Vec3::from_array(core::array::from_fn(|i| {
            (f64::from(center[i]) + delta[i] * scale) as f32
        }));
    }
    if inside {
        let limit = (radius - hit).max(0.0);
        if len <= EPS {
            center
        } else if len > limit {
            center + d * (limit / len)
        } else {
            p
        }
    } else {
        let limit = radius + hit;
        if len <= EPS {
            center + vec3_normalize(fallback) * limit
        } else if len < limit {
            center + d * (limit / len)
        } else {
            p
        }
    }
}

fn perpendicular(axis: Vec3, fallback: Vec3) -> Vec3 {
    let side = if abs(axis.x) < 0.9 { Vec3::X } else { Vec3::Y };
    vec3_normalize_or(
        fallback - axis * vec3_dot(axis, fallback),
        vec3_normalize(vec3_cross(axis, side)),
    )
}

// Signed distance and outward normal of the common tangent or a spherical cap.
// Both point projections and rod minimization use the same cap boundaries.
fn tapered_contact(p: Vec3, a: Vec3, b: Vec3, r0: f32, r1: f32, fallback: Vec3) -> (f32, Vec3) {
    let cap = |c, r, outward| {
        let d = p - c;
        let len = distance(d);
        let n = if len > EPS { d / len } else { outward };
        (len - r, n)
    };
    let len = distance(b - a);
    let dr = r1 - r0;
    if len <= abs(dr).max(EPS) {
        return if dr > 0.0 {
            cap(b, r1, vec3_normalize(fallback))
        } else {
            cap(a, r0, vec3_normalize(fallback))
        };
    }
    let axis = (b - a) / len;
    let z = vec3_dot(p - a, axis);
    let radial = p - a - axis * z;
    let rho = distance(radial);
    let slope = dr / len;
    let cos = sqrt(1.0 - slope * slope);
    let along = z * cos + rho * slope;
    if along <= 0.0 {
        return cap(a, r0, -axis);
    }
    if along >= len * cos || p == b {
        return cap(b, r1, axis);
    }
    let n = if rho > EPS {
        radial / rho
    } else {
        perpendicular(axis, fallback)
    };
    (rho * cos - z * slope - r0, n * cos - axis * slope)
}

fn box_contact(p: Vec3, ext: Vec3, hit: f32) -> Vec3 {
    let p = vec3_deadzone(p, f32::MIN_POSITIVE);
    let nearest = p.max(-ext).min(ext);
    let d = p - nearest;
    let len = distance(d);
    if len > EPS {
        return if len >= hit {
            p
        } else {
            nearest + d * (hit / len)
        };
    }
    let gap = ext - p.abs();
    let i = if gap.x <= gap.y && gap.x <= gap.z {
        0
    } else if gap.y <= gap.z {
        1
    } else {
        2
    };
    let mut out = p;
    out[i] = if p[i] < 0.0 {
        -ext[i] - hit
    } else {
        ext[i] + hit
    };
    out
}

impl ResolvedCollider {
    /// Return the corrected position. The fallback direction breaks exact overlap ties.
    pub fn resolve_point(&self, p: Vec3, hit_radius: f32, fallback_dir: Vec3) -> Vec3 {
        use ColliderShape::*;
        let hit = hit_radius.max(0.0);
        let out = match self.shape {
            Sphere {
                offset,
                radius,
                inside,
            } => sphere(p, offset, radius, inside, hit, fallback_dir),
            Capsule {
                head,
                tail,
                radius,
                inside,
            } => {
                let axis = vec3_normalize_or_zero(tail - head);
                sphere(
                    p,
                    closest(p, head, tail),
                    radius,
                    inside,
                    hit,
                    perpendicular(axis, fallback_dir),
                )
            }
            TaperedCapsule {
                head,
                tail,
                radius0,
                radius1,
            } => {
                let (gap, n) = tapered_contact(p, head, tail, radius0, radius1, fallback_dir);
                p + n * (hit - gap).max(0.0)
            }
            Obb {
                offset,
                rotation,
                half_extents,
            } => {
                let local = quat_mul_vec3(rotation.conjugate(), p - offset);
                p + quat_mul_vec3(rotation, box_contact(local, half_extents, hit) - local)
            }
            HalfSpacePlane { offset, normal } => {
                p + normal * (hit - vec3_dot(p - offset, normal)).max(0.0)
            }
        };
        if out.is_finite() { out } else { p }
    }

    pub(crate) fn draw(&self, frame: Affine3A, debug: &mut impl DebugSink) {
        use ColliderShape::*;
        if !debug.is_enabled() {
            return;
        }
        let color = [1.0, 0.45, 0.05, 1.0];
        let w = |p| frame.transform_point3(p);
        let k = radius_scale(frame.matrix3, false);
        match self.shape {
            Sphere { offset, radius, .. } => debug.draw_sphere(w(offset), radius * k, color),
            Capsule {
                head, tail, radius, ..
            } => debug.draw_capsule(w(head), w(tail), radius * k, color),
            TaperedCapsule {
                head,
                tail,
                radius0,
                radius1,
            } => {
                debug.draw_sphere(w(head), radius0 * k, color);
                if !debug.is_enabled() {
                    return;
                }
                debug.draw_sphere(w(tail), radius1 * k, color);
                if !debug.is_enabled() {
                    return;
                }
                debug.draw_line(w(head), w(tail), color);
            }
            HalfSpacePlane { offset, normal } => {
                debug.draw_line(w(offset), w(offset + normal), color)
            }
            Obb {
                offset,
                rotation,
                half_extents,
            } => {
                let corner = |i: usize| {
                    let sign = |bit: usize| if i & bit == 0 { -1.0 } else { 1.0 };
                    w(offset
                        + quat_mul_vec3(
                            rotation,
                            half_extents * Vec3::new(sign(1), sign(2), sign(4)),
                        ))
                };
                for i in 0..8 {
                    for bit in [1, 2, 4] {
                        if i & bit == 0 {
                            if !debug.is_enabled() {
                                return;
                            }
                            debug.draw_line(corner(i), corner(i | bit), color);
                        }
                    }
                }
            }
        }
    }
}

// Signed distance to a convex shape along a segment is convex, as is the
// gap after subtracting a linearly varying rod radius. Bracket its minimum
// rather than sampling at fixed intervals that can miss thin obstacles.
fn convex_rod(
    parent: Vec3,
    tail: Vec3,
    r0: f32,
    r1: f32,
    collider: &ResolvedCollider,
    fallback: Vec3,
    deduct_pivot_overlap: bool,
) -> Vec3 {
    let u = tail - parent;
    if !u.is_finite() || vec3_length_sq(u) <= EPS_SQ {
        return tail;
    }
    let point = |t| vec3_lerp(parent, tail, t);
    let radius = |t| r0 + (r1 - r0) * t;
    let gap = |t| {
        let p = point(t);
        let signed = match collider.shape {
            ColliderShape::Obb {
                offset,
                rotation,
                half_extents,
            } => {
                let d = quat_mul_vec3(rotation.conjugate(), p - offset).abs() - half_extents;
                distance(d.max(Vec3::ZERO)) + d.max_element().min(0.0)
            }
            ColliderShape::TaperedCapsule {
                head,
                tail,
                radius0,
                radius1,
            } => tapered_contact(p, head, tail, radius0, radius1, fallback).0,
            _ => unreachable!(),
        };
        signed - radius(t)
    };
    // Signed distance is 1-Lipschitz. Exclude distant shapes before refinement.
    if gap(0.5) > 0.5 * (distance(u) + (r1 - r0).abs()) {
        return tail;
    }
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..40 {
        let a = lo + (hi - lo) / 3.0;
        let b = hi - (hi - lo) / 3.0;
        if a == b {
            break;
        }
        let (left, right) = (gap(a), gap(b));
        if left <= right {
            hi = b;
        }
        if left >= right {
            lo = a;
        }
    }
    let t = (lo + hi) * 0.5;
    let raw_depth = -gap(t);
    let depth = if deduct_pivot_overlap {
        let pivot_depth = (-gap(0.0)).max(0.0);
        let excess = raw_depth - pivot_depth;
        if excess <= EPS {
            return tail;
        }
        excess
    } else {
        raw_depth
    };
    if depth <= 0.0 {
        return tail;
    }
    let p = point(t);
    let dir = vec3_normalize(u);
    let side = match collider.shape {
        ColliderShape::TaperedCapsule { head, tail, .. } => {
            vec3_normalize_or(vec3_cross(dir, tail - head), perpendicular(dir, fallback))
        }
        _ => perpendicular(dir, fallback),
    };
    let push = collider.resolve_point(p, radius(t), side) - p;
    // At a medial-axis tie a nearest face may point straight along the rod.
    let normal = vec3_normalize_or(push - dir * vec3_dot(push, dir), side);
    let out = tail + normal * (depth / t.max(0.1));
    if out.is_finite() { out } else { tail }
}

/// Project a tapered rod contact back to its movable tail. The lever is bounded near
/// the pinned joint. For convex containment, endpoint tests already bound the rod.
pub fn resolve_rod_vs_collider(
    parent: Vec3,
    tail: Vec3,
    radius0: f32,
    radius1: f32,
    collider: &ResolvedCollider,
    fallback_dir: Vec3,
) -> Vec3 {
    resolve_rod_inner(
        parent,
        tail,
        radius0,
        radius1,
        collider,
        fallback_dir,
        false,
    )
}

/// Like [`resolve_rod_vs_collider`], but deducts unavoidable overlap at the pinned pivot (`t = 0`)
/// so rods rooted inside a collider still resolve deeper avoidable midspan penetrations without
/// introducing phantom impulses once the rod exits monotonically.
pub(super) fn resolve_rod_vs_collider_avoidable(
    parent: Vec3,
    tail: Vec3,
    radius0: f32,
    radius1: f32,
    collider: &ResolvedCollider,
    fallback_dir: Vec3,
) -> Vec3 {
    resolve_rod_inner(parent, tail, radius0, radius1, collider, fallback_dir, true)
}

fn resolve_rod_inner(
    parent: Vec3,
    tail: Vec3,
    radius0: f32,
    radius1: f32,
    collider: &ResolvedCollider,
    fallback_dir: Vec3,
    deduct_pivot_overlap: bool,
) -> Vec3 {
    if !tail.is_finite() {
        return if parent.is_finite() {
            parent
        } else {
            Vec3::ZERO
        };
    }
    if !radius0.is_finite() || !radius1.is_finite() || !parent.is_finite() {
        return tail;
    }
    let (a, b, r) = match collider.shape {
        ColliderShape::TaperedCapsule { .. } | ColliderShape::Obb { .. } => {
            return convex_rod(
                parent,
                tail,
                radius0,
                radius1,
                collider,
                fallback_dir,
                deduct_pivot_overlap,
            );
        }
        ColliderShape::Sphere {
            offset,
            radius,
            inside: false,
        } => (offset, offset, radius),
        ColliderShape::Capsule {
            head,
            tail,
            radius,
            inside: false,
        } => (head, tail, radius),
        _ => return tail,
    };
    let u = tail - parent;
    let v = b - a;
    let vv = vec3_length_sq(v);
    let uu = vec3_length_sq(u);
    if !uu.is_finite() || !vv.is_finite() || uu <= EPS_SQ || !r.is_finite() {
        return tail;
    }
    let dr = radius1 - radius0;
    let pivot_depth = {
        let q0 = closest(parent, a, b);
        let sq0 = vec3_length_sq(parent - q0);
        if sq0.is_finite() {
            (radius0.max(0.0) + r - sqrt(sq0)).max(0.0)
        } else {
            0.0
        }
    };
    let mut best = (f32::INFINITY, 0.0, parent, a);
    let mut consider = |t: f32| {
        let t = clamp(t, 0.0, 1.0);
        let p = parent + u * t;
        let q = closest(p, a, b);
        let sq = vec3_length_sq(p - q);
        if !sq.is_finite() {
            return;
        }
        let gap = sqrt(sq) - (radius0 + dr * t).max(0.0) - r;
        if gap < best.0 {
            best = (gap, t, p, q);
        }
    };
    consider(0.0);
    consider(1.0);
    // In each cap/shaft region minimize |d + t*w| - t*dr. The stationary
    // point lies dr*rho/(|w|*sqrt(|w|²-dr²)) past the axis minimum.
    // Evaluate candidates against the finite capsule, so out-of-region
    // candidates cannot beat the true minimum. Include the region boundaries.
    let stationary = |d: Vec3, w: Vec3| {
        let ww = vec3_length_sq(w);
        if ww <= dr * dr || ww <= EPS_SQ {
            return None;
        }
        let t = -vec3_dot(d, w) / ww;
        let rho = vec3_length(d + w * t);
        Some(t + (dr / sqrt(ww - dr * dr)) * (rho / sqrt(ww)))
    };
    let d = parent - a;
    if let Some(t) = stationary(d, u) {
        consider(t);
    }
    if vv > EPS_SQ {
        let s0 = vec3_dot(d, v) / vv;
        let ds = vec3_dot(u, v) / vv;
        if ds != 0.0 {
            consider(-s0 / ds);
            consider((1.0 - s0) / ds);
        }
        if let Some(t) = stationary(d - v * s0, u - v * ds) {
            consider(t);
        }
        if let Some(t) = stationary(parent - b, u) {
            consider(t);
        }
    }
    let (gap, lambda, p, q) = best;
    if gap >= 0.0 {
        return tail;
    }
    let depth = if deduct_pivot_overlap {
        let excess = -gap - pivot_depth;
        if excess <= EPS {
            return tail;
        }
        excess
    } else {
        -gap
    };
    let fallback = vec3_normalize_or(
        vec3_cross(u, v),
        perpendicular(vec3_normalize(u), fallback_dir),
    );
    let out = tail + vec3_normalize_or(p - q, fallback) * (depth / lambda.max(0.1));
    if out.is_finite() { out } else { tail }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ColliderShape::*;
    fn resolve(shape: ColliderShape, m: Affine3A) -> ResolvedCollider {
        SpringColliderConfig {
            bone: BoneId(0),
            shape,
        }
        .resolve(m)
    }
    #[test]
    fn precise_caps_and_large_distances() {
        let a = Vec3::X * 1024.0;
        let b = -Vec3::X / 32768.0;
        assert_eq!(closest(b, a, b), b);
        assert_eq!(closest(a, a, b), a);
        let huge = 2e19;
        assert_eq!(
            radius_scale(Mat3A::from_diagonal(Vec3::splat(huge)), false),
            huge
        );
        for shape in [
            Sphere {
                offset: Vec3::ZERO,
                radius: 1.0,
                inside: true,
            },
            Capsule {
                head: -Vec3::Z,
                tail: Vec3::Z,
                radius: 1.0,
                inside: true,
            },
        ] {
            let c = resolve(shape, Affine3A::from_scale(Vec3::new(2.0, 1.0, 1.0)));
            assert_eq!(c.resolve_point(Vec3::Y * 1.5, 0.0, Vec3::X), Vec3::Y);
            assert_eq!(c.resolve_point(Vec3::Y * huge, 0.0, Vec3::X), Vec3::Y);
        }
        assert_eq!(
            sphere(Vec3::X * huge, Vec3::ZERO, 1.0, false, 0.0, Vec3::Y),
            Vec3::X * huge
        );
    }

    #[test]
    fn tapered_cap_centers_project_outward_against_inward_fallbacks() {
        let c = resolve(
            TaperedCapsule {
                head: Vec3::ZERO,
                tail: Vec3::Y,
                radius0: 0.25,
                radius1: 0.5,
            },
            Affine3A::IDENTITY,
        );
        for (center, fallback, expected) in [
            (Vec3::ZERO, Vec3::Y, -Vec3::Y * 0.25),
            (Vec3::Y, -Vec3::Y, Vec3::Y * 1.5),
        ] {
            let result = c.resolve_point(center, 0., fallback);
            assert_eq!(result, expected);
            assert_eq!(c.resolve_point(result, 0., fallback), result);
        }
    }

    #[test]
    fn rods_detect_thin_midspan_boxes_and_tapered_capsules() {
        for shape in [
            Obb {
                offset: Vec3::X * 0.37,
                rotation: Quat::IDENTITY,
                half_extents: Vec3::splat(0.05),
            },
            TaperedCapsule {
                head: Vec3::X * 0.37 - Vec3::Z,
                tail: Vec3::X * 0.37 + Vec3::Z,
                radius0: 0.02,
                radius1: 0.08,
            },
        ] {
            let c = resolve(shape, Affine3A::IDENTITY);
            let mut tail = Vec3::X;
            for _ in 0..8 {
                tail = resolve_rod_vs_collider(-Vec3::X, tail, 0.01, 0.02, &c, Vec3::Y);
            }
            assert!(tail.y.abs() + tail.z.abs() > 0.06);
            for i in 0..=200 {
                let t = i as f32 / 200.0;
                let p = vec3_lerp(-Vec3::X, tail, t);
                assert!(distance(c.resolve_point(p, 0.01 + t * 0.01, Vec3::Y) - p) < 1e-4);
            }
        }
    }

    #[test]
    fn coincident_and_oversized_particles() {
        for inside in [false, true] {
            for shape in [
                Sphere {
                    offset: Vec3::ZERO,
                    radius: 0.25,
                    inside,
                },
                Capsule {
                    head: -Vec3::Y,
                    tail: Vec3::Y,
                    radius: 0.25,
                    inside,
                },
                Capsule {
                    head: Vec3::ZERO,
                    tail: Vec3::ZERO,
                    radius: 0.25,
                    inside,
                },
            ] {
                let c = resolve(shape, Affine3A::IDENTITY);
                let p = c.resolve_point(Vec3::ZERO, 0.5, Vec3::X);
                assert_eq!(p, if inside { Vec3::ZERO } else { Vec3::X * 0.75 });
                if inside {
                    assert_eq!(c.resolve_point(Vec3::X, 0.5, Vec3::ZERO), Vec3::ZERO);
                }
            }
        }
    }

    #[test]
    fn box_exits_nearest_face_and_rounds_exterior_corners() {
        let c = resolve(
            Obb {
                offset: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                half_extents: Vec3::new(3.0, 1.0, 2.0),
            },
            Affine3A::IDENTITY,
        );
        assert_eq!(
            c.resolve_point(-Vec3::Y * 0.1, 0.25, Vec3::X),
            -Vec3::Y * 1.25
        );
        let corner = Vec3::new(3.0, 1.0, 2.0);
        let p = c.resolve_point(corner + Vec3::splat(0.02), 0.5, Vec3::X);
        assert!(abs(vec3_length(p - corner) - 0.5) < 1e-5);
    }

    #[test]
    fn tiny_negative_box_coordinate_uses_the_zero_face_tie_break() {
        let p = Vec3::new(-f32::from_bits(1), 0., 0.);
        assert_eq!(box_contact(p, Vec3::ONE, 0.), Vec3::X);
        assert_eq!(box_contact(-Vec3::X * 1e-30, Vec3::ONE, 0.), -Vec3::X);
    }

    #[test]
    fn plane_normal_survives_extreme_scale_and_rejects_singular_frames() {
        for (size, scale) in [(1., 1e20), (1e30, 1e-20)] {
            let c = resolve(
                HalfSpacePlane {
                    offset: Vec3::ZERO,
                    normal: Vec3::X * size,
                },
                Affine3A::from_scale(Vec3::splat(scale)),
            );
            assert_eq!(c.resolve_point(-Vec3::X, 0., Vec3::Y), Vec3::ZERO);
        }
        let shape = HalfSpacePlane {
            offset: Vec3::ZERO,
            normal: Vec3::X,
        };
        let ext = ExternalSpringCollider {
            shape,
            world_transform: Affine3A::ZERO,
        };
        assert!(ext.resolve(None).is_none());
        assert_eq!(
            resolve(shape, Affine3A::ZERO).resolve_point(-Vec3::X, 1., Vec3::Y),
            -Vec3::X
        );
    }

    #[test]
    fn transformed_half_space_is_signed_even_far_behind_plane() {
        let scale = Affine3A::from_scale(Vec3::new(2.0, -1.0, 3.0));
        let c = resolve(
            HalfSpacePlane {
                offset: Vec3::X,
                normal: Vec3::X + Vec3::Y,
            },
            scale,
        );
        let normal = vec3_normalize(Vec3::new(0.5, -1.0, 0.0));
        let p = c.resolve_point(-100.0 * normal, 0.2, Vec3::Z);
        assert!(abs(vec3_dot(p - 2.0 * Vec3::X, normal) - 0.2) < 2e-5);
        let ball = resolve(
            Sphere {
                offset: Vec3::ZERO,
                radius: 0.5,
                inside: false,
            },
            scale,
        );
        assert_eq!(ball.resolve_point(Vec3::ZERO, 0.0, Vec3::Y), Vec3::Y * 1.5);
    }

    #[test]
    fn rod_finds_midspan_contacts_and_uses_interpolated_radius_and_lever() {
        for shape in [
            Sphere {
                offset: Vec3::ZERO,
                radius: 0.2,
                inside: false,
            },
            Capsule {
                head: -Vec3::Z,
                tail: Vec3::Z,
                radius: 0.2,
                inside: false,
            },
        ] {
            let c = resolve(shape, Affine3A::IDENTITY);
            let a = -Vec3::X + Vec3::Y * 0.1;
            let b = Vec3::X + Vec3::Y * 0.1;
            assert_eq!(c.resolve_point(b, 0.2, Vec3::Y), b);
            let end = resolve_rod_vs_collider(a, b, 0.0, 0.2, &c, Vec3::Y);
            // The increasing radius shifts the witness beyond the midpoint.
            let t = 0.5 + 0.2 * 0.1 / (2.0 * sqrt(4.0 - 0.04));
            let d = a + (b - a) * t;
            let push = vec3_normalize(d) * ((0.2 + 0.2 * t - vec3_length(d)) / t);
            assert!(vec3_length(end - b - push) < 1e-5);
        }
    }

    #[test]
    fn tapered_capsule_side_and_contained_cap() {
        for (r0, r1) in [(0.25, 0.5), (0.25, 1.5)] {
            let c = resolve(
                TaperedCapsule {
                    head: Vec3::ZERO,
                    tail: Vec3::Y,
                    radius0: r0,
                    radius1: r1,
                },
                Affine3A::IDENTITY,
            );
            let p = c.resolve_point(Vec3::Y * 0.5, 0.1, Vec3::X);
            assert!(p.is_finite());
            for i in 0..=100 {
                let t = i as f32 / 100.0;
                assert!(vec3_length(p - Vec3::Y * t) >= r0 + t * (r1 - r0) + 0.1 - 1e-5);
            }
        }
    }

    #[test]
    fn thick_end_contact_uses_stationary_point_for_caps_and_shaft() {
        let center = Vec3::new(0.25, 0.27, 0.0);
        for shape in [
            Sphere {
                offset: center,
                radius: 0.1,
                inside: false,
            },
            Capsule {
                head: center - Vec3::Z,
                tail: center + Vec3::Z,
                radius: 0.1,
                inside: false,
            },
            Capsule {
                head: center,
                tail: center + Vec3::Y,
                radius: 0.1,
                inside: false,
            },
        ] {
            let c = resolve(shape, Affine3A::IDENTITY);
            let end = resolve_rod_vs_collider(Vec3::ZERO, Vec3::X, 0.0, 0.6, &c, Vec3::Z);
            let t = 0.25 + 0.27 * 0.6 / 0.8;
            assert!(end.y < 0.0 && end.x > 1.0);
            assert!(abs(vec3_length(end * t - center) - (0.1 + 0.6 * t)) < 1e-5);
            assert_eq!(
                resolve_rod_vs_collider(Vec3::Y, Vec3::NAN, 0.0, 0.6, &c, Vec3::Z),
                Vec3::Y
            );
            assert_eq!(
                resolve_rod_vs_collider(Vec3::ZERO, Vec3::X, 0.0, f32::INFINITY, &c, Vec3::Z),
                Vec3::X
            );
            let huge = Vec3::X * 2e38;
            assert_eq!(
                resolve_rod_vs_collider(-huge, huge, 0.0, 0.6, &c, Vec3::Z),
                huge
            );
        }
    }
}
