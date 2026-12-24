//! Evaluate VRM 1.0 `VRMC_node_constraint` roll, aim and rotation rules in dependency order.
//!
//! Build a [`NodeConstraintPlan`] once per skeleton. Aim reads model positions and therefore
//! depends on ancestor rotations. The builder rejects cycles and duplicate destinations.
//! Each weight blends from the destination's rest rotation, even when animation has already
//! rotated that joint.
//!
//! ```
//! use afterpose::{BoneId, Pose, SkeletonBuilder, Transform, constraint::*};
//! use glam::Quat;
//!
//! let mut builder = SkeletonBuilder::new(Default::default());
//! builder.add_bone(None, Transform::IDENTITY);
//! builder.add_bone(None, Transform::IDENTITY);
//! let (rig, _) = builder.build().unwrap();
//! let plan = NodeConstraintPlan::build(&rig, &[NodeConstraint {
//!     source: BoneId(0), destination: BoneId(1), kind: ConstraintKind::Rotation, weight: 1.0,
//! }])?;
//! let mut pose = Pose::from_rest(&rig);
//! let turn = Quat::from_xyzw(0.0, 1.0, 0.0, 0.0);
//! pose.set_local_rotation(&rig, BoneId(0), turn);
//! apply_node_constraints(&rig, &mut pose, &plan);
//! assert_eq!(pose.local(BoneId(1)).rotation, turn);
//! # Ok::<(), ConstraintError>(())
//! ```

use crate::math::*;
use crate::{BoneId, Pose, Skeleton};
use alloc::{boxed::Box, vec, vec::Vec};
use core::fmt;
use glam::{Quat, Vec3};

/// Rule for deriving a destination rotation from a source bone.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ConstraintKind {
    /// Copy the source's twist about a destination-local axis.
    Roll {
        /// Finite, nonzero twist axis in the destination rest frame.
        axis: Vec3,
    },
    /// Point a destination-local axis toward the source position.
    Aim {
        /// Finite, nonzero pointing direction in the destination rest frame.
        axis: Vec3,
    },
    /// Copy the source-local rotation relative to its rest orientation.
    Rotation,
}

/// One directed rotation dependency, compiled by [`NodeConstraintPlan::build`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NodeConstraint {
    /// Bone providing a local rotation or model-space aim point.
    pub source: BoneId,
    /// Joint to rotate. Each bone may appear here at most once per plan.
    pub destination: BoneId,
    /// Which part of the source transform drives the destination.
    pub kind: ConstraintKind,
    /// Influence from rest to the solution, clamped to `[0, 1]`. NaN and infinities select rest.
    pub weight: f32,
}

/// Reason a set of constraints cannot be scheduled on the supplied skeleton.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConstraintError {
    /// A writer directly or indirectly reads its own result, possibly through an aim ancestor.
    CyclicDependency,
    /// At least one endpoint lies outside the skeleton's DFS range.
    BoneOutOfBounds,
    /// A roll or aim axis could not be normalized.
    InvalidAxis,
    /// Two rules would overwrite the same local rotation.
    DuplicateDestination {
        /// Destination claimed by multiple rules.
        bone: BoneId,
    },
}

impl fmt::Display for ConstraintError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateDestination { bone } => {
                write!(f, "multiple constraints target bone {}", bone.index())
            }
            Self::CyclicDependency => f.write_str("cyclic node constraint dependency"),
            Self::BoneOutOfBounds => f.write_str("node constraint bone out of bounds"),
            Self::InvalidAxis => f.write_str("node constraint axis must be finite and nonzero"),
        }
    }
}
impl core::error::Error for ConstraintError {}

#[derive(Clone, Debug, PartialEq)]
struct Step {
    constraint: NodeConstraint,
    inv_dst_rest: Quat,
    inv_src_rest: Quat,
    inv_src_rest_mul_dst_rest: Quat,
    needs_subtree_refresh: bool,
}

/// Immutable evaluation order and cached rest rotations for one skeleton.
#[derive(Clone, Debug, PartialEq)]
#[doc(alias = "constraint")]
#[doc(alias = "vrm")]
pub struct NodeConstraintPlan {
    steps: Box<[Step]>,
}

// Reading a model transform implicitly reads every ancestor's local. Aim
// derives its own origin from the parent model and destination translation,
// so its own prior rotation is deliberately absent from this read set.
fn reads(skeleton: &Skeleton, reader: &NodeConstraint, written: BoneId) -> bool {
    match reader.kind {
        ConstraintKind::Aim { .. } => {
            skeleton.is_in_subtree(written, reader.source)
                || skeleton
                    .parent(reader.destination)
                    .is_some_and(|p| skeleton.is_in_subtree(written, p))
        }
        ConstraintKind::Rotation | ConstraintKind::Roll { .. } => written == reader.source,
    }
}

impl NodeConstraintPlan {
    /// Orders dependencies with stable input-order tie breaking. Leaf writes
    /// remain dirty until a subsequent model consumer requests FK.
    pub fn build(
        skeleton: &Skeleton,
        constraints: &[NodeConstraint],
    ) -> Result<Self, ConstraintError> {
        Self::build_with_refresh(skeleton, constraints, false)
    }

    /// Set `refresh_all` when external consumers also require every written
    /// subtree to be synchronized immediately, e.g. pre-physics colliders.
    pub fn build_with_refresh(
        skeleton: &Skeleton,
        constraints: &[NodeConstraint],
        refresh_all: bool,
    ) -> Result<Self, ConstraintError> {
        for (i, c) in constraints.iter().enumerate() {
            if c.source.index() >= skeleton.len() || c.destination.index() >= skeleton.len() {
                return Err(ConstraintError::BoneOutOfBounds);
            }
            if constraints[..i]
                .iter()
                .any(|prev| prev.destination == c.destination)
            {
                return Err(ConstraintError::DuplicateDestination {
                    bone: c.destination,
                });
            }
            if let ConstraintKind::Aim { axis } | ConstraintKind::Roll { axis } = c.kind {
                if vec3_normalize_checked(axis).is_none() {
                    return Err(ConstraintError::InvalidAxis);
                }
            }
        }
        // Kahn's algorithm with implicit edges. Re-evaluating the cheap DFS
        // interval test on removal keeps build memory linear even for dense rigs.
        let mut incoming = vec![0usize; constraints.len()];
        let mut ready = Vec::with_capacity(constraints.len());
        for (i, reader) in constraints.iter().enumerate() {
            incoming[i] = constraints
                .iter()
                .filter(|writer| reads(skeleton, reader, writer.destination))
                .count();
            if incoming[i] == 0 {
                ready.push(i);
            }
        }
        let mut steps = Vec::with_capacity(constraints.len());
        while let Some(&i) = ready.get(steps.len()) {
            let constraint = constraints[i];
            let mut needs_subtree_refresh = refresh_all;
            for (j, reader) in constraints.iter().enumerate() {
                if reads(skeleton, reader, constraint.destination) {
                    needs_subtree_refresh = true;
                    incoming[j] -= 1;
                    if incoming[j] == 0 {
                        ready.push(j);
                    }
                }
            }
            let dst_rest = skeleton.rest_local(constraint.destination).rotation;
            let inv_src_rest = skeleton.rest_local(constraint.source).rotation.conjugate();
            steps.push(Step {
                constraint,
                inv_dst_rest: dst_rest.conjugate(),
                inv_src_rest,
                inv_src_rest_mul_dst_rest: quat_mul(inv_src_rest, dst_rest),
                needs_subtree_refresh,
            });
        }
        if steps.len() != constraints.len() {
            return Err(ConstraintError::CyclicDependency);
        }
        Ok(Self {
            steps: steps.into_boxed_slice(),
        })
    }

    /// Number of destination rotations scheduled per application.
    pub fn len(&self) -> usize {
        self.steps.len()
    }
    /// Whether applying this plan leaves the entire pose untouched.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }
}

/// Applies the plan in dependency order. `skeleton` must be the skeleton used
/// to build the plan. Only destination local rotations are changed. Coincident
/// aim points and singular parent transforms give the destination its rest rotation.
pub fn apply_node_constraints(skeleton: &Skeleton, pose: &mut Pose, plan: &NodeConstraintPlan) {
    for step in &plan.steps {
        let NodeConstraint {
            source,
            destination,
            kind,
            weight,
        } = step.constraint;
        let rest = step.inv_dst_rest.conjugate();
        let delta = match kind {
            ConstraintKind::Rotation => quat_mul(step.inv_src_rest, pose.local(source).rotation),
            ConstraintKind::Roll { axis } => {
                // Express the parent-space change in the destination rest basis.
                let change = quat_mul(
                    step.inv_dst_rest,
                    quat_mul(pose.local(source).rotation, step.inv_src_rest_mul_dst_rest),
                );
                swing_twist_decompose(change, axis).1
            }
            ConstraintKind::Aim { axis } => {
                let target = Vec3::from(pose.model_lazy(skeleton, source).translation);
                let parent = match skeleton.parent(destination) {
                    Some(p) => pose.model_lazy(skeleton, p),
                    None => pose.root(),
                };
                let local = pose.local(destination);
                let origin = Vec3::from(parent.translation)
                    + mat3a_mul_vec3(parent.matrix3, local.translation);
                let direction = target - origin;
                if vec3_length_sq(direction) <= EPS_SQ {
                    Quat::IDENTITY
                } else if let Some(inv) = try_invert_affine(parent) {
                    let dir =
                        quat_mul_vec3(step.inv_dst_rest, mat3a_mul_vec3(inv.matrix3, direction));
                    crate::ik::arc(local.scale * axis, dir, Vec3::ZERO)
                } else {
                    Quat::IDENTITY
                }
            }
        };
        let rotation = quat_slerp(rest, quat_mul(rest, delta), weight);
        pose.set_local_rotation(skeleton, destination, rotation);
        if step.needs_subtree_refresh {
            pose.refresh_subtree(skeleton, destination);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ik::tests::{near, rig};
    use crate::{CoordSystem, SkeletonBuilder, Transform};
    fn constraint(source: u16, destination: u16, kind: ConstraintKind) -> NodeConstraint {
        NodeConstraint {
            source: BoneId(source),
            destination: BoneId(destination),
            kind,
            weight: 1.0,
        }
    }
    const AIM: ConstraintKind = ConstraintKind::Aim { axis: Vec3::X };
    #[test]
    fn duplicate_destination_is_invalid_even_for_independent_sources() {
        let s = rig(&[(None, Vec3::ZERO); 3]);
        let constraints = [
            constraint(0, 2, AIM),
            constraint(1, 2, ConstraintKind::Rotation),
        ];
        assert_eq!(
            NodeConstraintPlan::build(&s, &constraints),
            Err(ConstraintError::DuplicateDestination { bone: BoneId(2) })
        );
    }

    #[test]
    fn transitive_shoulder_write_precedes_hand_model_read() {
        let s = rig(&[
            (None, Vec3::ZERO),
            (Some(0), Vec3::X),
            (Some(1), Vec3::X),
            (None, Vec3::ZERO),
            (None, Vec3::ZERO),
        ]);
        let mut p = Pose::from_rest(&s);
        p.set_local_rotation(&s, BoneId(4), quat_from_rotation_arc(Vec3::X, Vec3::Y));
        let aim = constraint(2, 3, AIM);
        let shoulder = constraint(4, 0, ConstraintKind::Rotation);
        let plan = NodeConstraintPlan::build(&s, &[aim, shoulder]).unwrap();
        assert_eq!(plan.steps[0].constraint, shoulder);
        assert!(plan.steps[0].needs_subtree_refresh && !plan.steps[1].needs_subtree_refresh);
        apply_node_constraints(&s, &mut p, &plan);
        near(quat_mul_vec3(p.local(BoneId(3)).rotation, Vec3::X), Vec3::Y);
        assert!(p.is_model_dirty(BoneId(3)));
        assert!(!p.is_model_dirty(BoneId(2)));
    }
    #[test]
    fn aim_depends_on_destination_parent_ancestors() {
        let s = rig(&[
            (None, Vec3::ZERO),
            (Some(0), Vec3::ZERO),
            (Some(1), Vec3::ZERO),
            (None, Vec3::X),
            (None, Vec3::ZERO),
        ]);
        let mut p = Pose::from_rest(&s);
        p.set_local_rotation(&s, BoneId(4), quat_from_rotation_arc(Vec3::X, Vec3::Y));
        let plan = NodeConstraintPlan::build_with_refresh(
            &s,
            &[
                constraint(3, 2, AIM),
                constraint(4, 0, ConstraintKind::Rotation),
            ],
            true,
        )
        .unwrap();
        apply_node_constraints(&s, &mut p, &plan);
        near(
            mat3a_mul_vec3(p.model_if_synced(BoneId(2)).unwrap().matrix3, Vec3::X),
            Vec3::X,
        );
    }
    #[test]
    fn rejects_model_local_and_self_cycles_and_invalid_inputs() {
        let s = rig(&[
            (None, Vec3::ZERO),
            (Some(0), Vec3::X),
            (Some(1), Vec3::X),
            (None, Vec3::ZERO),
        ]);
        for constraints in [
            &[
                constraint(2, 3, AIM),
                constraint(3, 0, ConstraintKind::Rotation),
            ][..],
            &[constraint(2, 0, AIM)],
            &[
                constraint(0, 3, ConstraintKind::Rotation),
                constraint(3, 0, ConstraintKind::Roll { axis: Vec3::X }),
            ],
        ] {
            assert_eq!(
                NodeConstraintPlan::build(&s, constraints),
                Err(ConstraintError::CyclicDependency)
            );
        }
        assert_eq!(
            NodeConstraintPlan::build(&s, &[constraint(0, 4, AIM)]),
            Err(ConstraintError::BoneOutOfBounds)
        );
        assert_eq!(
            NodeConstraintPlan::build(
                &s,
                &[constraint(0, 3, ConstraintKind::Aim { axis: Vec3::ZERO })]
            ),
            Err(ConstraintError::InvalidAxis)
        );
    }
    #[test]
    fn pure_swing_roll_and_coincident_aim_fall_back_to_rest() {
        let s = rig(&[(None, Vec3::ZERO), (None, Vec3::ZERO)]);
        for kind in [ConstraintKind::Roll { axis: Vec3::Y }, AIM] {
            let mut p = Pose::from_rest(&s);
            let swing = Quat::from_xyzw(1.0, 0.0, 0.0, 0.0);
            p.set_local_rotation(&s, BoneId(0), swing);
            p.set_local_rotation(&s, BoneId(1), swing);
            let plan = NodeConstraintPlan::build(&s, &[constraint(0, 1, kind)]).unwrap();
            apply_node_constraints(&s, &mut p, &plan);
            assert_eq!(p.local(BoneId(1)).rotation, Quat::IDENTITY);
        }
    }
    #[test]
    fn rotation_copies_local_delta_and_roll_changes_basis() {
        let mut b = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
        let src = quat_from_axis_angle(Vec3::Z, 0.5);
        let dst = quat_from_rotation_arc(Vec3::X, Vec3::Y);
        b.add_bone(None, Transform::from_rotation(src));
        b.add_bone(None, Transform::from_rotation(dst));
        let s = b.build().unwrap().0;
        let mut p = Pose::from_rest(&s);
        let delta = quat_from_axis_angle(Vec3::Y, 0.8);
        for (kind, source, expected) in [
            (
                ConstraintKind::Rotation,
                quat_mul(src, delta),
                quat_mul(dst, quat_from_axis_angle(Vec3::Y, 0.4)),
            ),
            (
                ConstraintKind::Roll { axis: Vec3::X },
                quat_mul(delta, src),
                quat_mul(dst, quat_from_axis_angle(Vec3::X, 0.4)),
            ),
        ] {
            p.set_local_rotation(&s, BoneId(0), source);
            let plan = NodeConstraintPlan::build(
                &s,
                &[NodeConstraint {
                    weight: 0.5,
                    ..constraint(0, 1, kind)
                }],
            )
            .unwrap();
            apply_node_constraints(&s, &mut p, &plan);
            assert!(quat_angle_between(p.local(BoneId(1)).rotation, expected) < 1e-5);
        }
    }

    #[test]
    fn near_antiparallel_aim_keeps_the_true_shortest_side() {
        let s = rig(&[(None, Vec3::NEG_X + Vec3::Z * 0.001), (None, Vec3::ZERO)]);
        let mut p = Pose::from_rest(&s);
        let plan = NodeConstraintPlan::build(
            &s,
            &[NodeConstraint {
                weight: 0.5,
                ..constraint(0, 1, AIM)
            }],
        )
        .unwrap();
        apply_node_constraints(&s, &mut p, &plan);
        near(
            quat_mul_vec3(p.local(BoneId(1)).rotation, Vec3::X),
            Vec3::new(0.0005, 0.0, 1.0),
        );
    }
}
