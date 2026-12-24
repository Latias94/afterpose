//! Linear-time cyclic coordinate descent with parent-space goal caching.
//!
//! [`apply_ccd`] rotates one pivot at a time, starting nearest the effector. It shares
//! [`ChainIkConfig`] with [`super::apply_fabrik`], so the same joint limits, iteration
//! budget and model-space tolerance can be used to compare the two solvers.

use super::fabrik::{Chain, ChainIkConfig, ChainIkResult, iterate};
use super::{arc, norm};
use crate::math::*;
use crate::{Pose, Skeleton, SolverScratch};
use glam::Vec3;

/// Solves an adjacent chain using rigid downstream rotations. During a
/// tip-to-root sweep only the tip and unvisited pivots are read. We apply
/// each rotation immediately to the tip and defer materializing the other
/// downstream points to one FK pass, avoiding a quadratic nested loop.
/// Use a model-space goal and reserve scratch for the joint count. As with
/// [`super::apply_fabrik`], invalid chains and non-finite targets return infinite
/// error without modifying the pose.
#[doc(alias = "ccd")]
pub fn apply_ccd(
    skeleton: &Skeleton,
    pose: &mut Pose,
    cfg: &ChainIkConfig,
    target: Vec3,
    scratch: &mut SolverScratch,
) -> ChainIkResult {
    iterate(skeleton, pose, cfg, target, scratch, sweep)
}

fn sweep(chain: &mut Chain<'_>, pose: &Pose, target: Vec3) {
    let tip = chain.work.lengths.len();
    let initial_error = norm(chain.work.positions[tip] - target);
    let mut scaled_parent = false;
    let seed = if tip > 1 && straight_interior(chain, target) {
        chain.bend_pair(true)
    } else {
        None
    };
    // Cache each pivot-to-goal vector in that pivot's parent frame. The
    // reverse scan folds the effector up the same hierarchy, so its offset
    // is already in that frame, even with nested non-uniform scales.
    let mut parent = chain.parent;
    for i in 0..tip {
        let mut local = pose.local(chain.work.chain[i]);
        local.rotation = chain.work.rotations[i];
        let pivot = chain.work.positions[i];
        let linear = parent.matrix3;
        let inverse = if orthonormal(linear) {
            linear.transpose()
        } else {
            scaled_parent = true;
            let Some(inv) = try_invert_mat3a(linear) else {
                chain.project(pose);
                return;
            };
            inv
        };
        chain.work.positions[i] = mat3a_mul_vec3(inverse, target - pivot);
        parent *= local.to_affine3a();
    }
    // The parent-space shortest arc need not improve world-space error on
    // an ellipsoid. Save the sweep input in the unused local scratch.
    if scaled_parent {
        chain.work.sweep_input.copy_from_slice(chain.work.rotations);
    }
    let mut effector = chain
        .extension
        .unwrap_or_else(|| pose.local(chain.work.chain[tip]).translation);
    for i in (0..tip).rev() {
        let local = pose.local(chain.work.chain[i]);
        let current = chain.work.rotations[i];
        let scaled = local.scale * effector;
        let from = quat_mul_vec3(current, scaled);
        let delta = if let Some((_, _, axis)) = seed.filter(|&(_, pivot, _)| pivot == i) {
            quat_from_axis_angle(axis, 0.25)
        } else {
            arc(from, chain.work.positions[i], Vec3::X)
        };
        let next = chain.step(i, quat_mul(delta, current));
        chain.work.rotations[i] = next;
        effector = local.translation + quat_mul_vec3(next, scaled);
    }
    chain.project(pose);
    if scaled_parent {
        // Test full FK so a straight-chain bend seed can still be compensated
        // by the other pivots. Halve the sweep before giving up the step.
        for _ in 0..8 {
            if norm(chain.work.positions[tip] - target) <= initial_error {
                return;
            }
            for i in 0..tip {
                if chain.cfg.joints[i].weight > 0.0 {
                    let half = quat_slerp(chain.work.sweep_input[i], chain.work.rotations[i], 0.5);
                    chain.work.rotations[i] = chain.constrain(i, half);
                }
            }
            chain.project(pose);
        }
        if norm(chain.work.positions[tip] - target) > initial_error {
            chain.work.rotations.copy_from_slice(chain.work.sweep_input);
            chain.project(pose);
        }
    }
}

fn orthonormal(m: glam::Mat3A) -> bool {
    let [x, y, z] = [m.x_axis, m.y_axis, m.z_axis].map(Vec3::from);
    abs(vec3_length_sq(x) - 1.0) <= EPS
        && abs(vec3_length_sq(y) - 1.0) <= EPS
        && abs(vec3_length_sq(z) - 1.0) <= EPS
        && abs(vec3_dot(x, y)) <= EPS
        && abs(vec3_dot(y, z)) <= EPS
        && abs(vec3_dot(z, x)) <= EPS
}

fn straight_interior(chain: &Chain<'_>, target: Vec3) -> bool {
    let positions = &chain.work.positions;
    let root = positions[0];
    let span = positions[chain.work.lengths.len()] - root;
    let length = norm(span);
    length > EPS
        && norm(target - root) < length - EPS
        && vec3_length_sq(vec3_cross(span / length, target - root)) <= EPS_SQ
        && length >= chain.work.lengths.iter().sum::<f32>() - EPS
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ik::{fabrik::tests::config, position, tests::*};
    use crate::{BoneId, JointLimit, Radians, SwingLimit};
    use glam::Quat;
    #[test]
    fn scaled_parent_sweep_reduces_model_space_error() {
        let s = chain(Vec3::Y);
        let mut p = Pose::from_rest(&s);
        p.set_root(glam::Affine3A::from_scale(Vec3::new(4., 1., 1.)));
        let mut cfg = config(0);
        cfg.joints = cfg.joints[..2].into();
        let r = apply_ccd(
            &s,
            &mut p,
            &cfg,
            Vec3::X,
            &mut SolverScratch::with_capacity(2),
        );
        assert!(r.final_distance < sqrt(2.), "{r:?}");
        assert_eq!(
            r.final_distance,
            norm(position(p.model_lazy(&s, BoneId(1))) - Vec3::X)
        );
    }

    #[test]
    fn limited_sweep_converges_and_preserves_lengths() {
        let s = chain(Vec3::Y);
        let mut p = Pose::from_rest(&s);
        let mut cfg = config(0);
        cfg.joints[0].limit = JointLimit::SwingTwist {
            swing: SwingLimit::Cone {
                max_angle: Radians(1.2),
            },
            min_twist: Radians(-0.1),
            max_twist: Radians(0.1),
            local_frame: Quat::IDENTITY,
        };
        cfg.joints[1].limit = JointLimit::Hinge {
            min_angle: Radians::ZERO,
            max_angle: Radians(2.0),
            local_frame: Quat::IDENTITY,
        };
        cfg.max_angular_delta = Some(Radians(0.3));
        cfg.joints[1].weight = 0.8;
        cfg.tolerance = 0.0001;
        let mut work = SolverScratch::with_capacity(3);
        let target = Vec3::Y + Vec3::Z;
        let r = apply_ccd(&s, &mut p, &cfg, target, &mut work);
        assert!(r.reached && r.iterations > 1, "{r:?}");
        near(position(p.model_if_synced(BoneId(2)).unwrap()), target);
        for pair in work.positions.windows(2) {
            assert!(abs(vec3_length(pair[1] - pair[0]) - 1.0) < 1e-5);
        }
        for j in &cfg.joints[..2] {
            let q = p.local(j.bone).rotation;
            assert!(
                quat_angle_between(
                    q,
                    j.limit
                        .clamp_rotation(q, Vec3::Y, s.coord_system().handedness)
                ) < 1e-5
            );
        }
    }
    #[test]
    fn straight_chain_can_shorten_along_its_axis() {
        let s = chain(Vec3::Y);
        for target in [Vec3::Y, Vec3::Y * 1.5] {
            let mut pose = Pose::from_rest(&s);
            let mut cfg = config(0);
            cfg.joints[1].limit = JointLimit::Hinge {
                min_angle: Radians(-2.5),
                max_angle: Radians::ZERO,
                local_frame: Quat::IDENTITY,
            };
            let result = apply_ccd(
                &s,
                &mut pose,
                &cfg,
                target,
                &mut SolverScratch::with_capacity(3),
            );
            assert!(result.reached, "{result:?}");
            near(position(pose.model_if_synced(BoneId(2)).unwrap()), target);
        }
    }

    #[test]
    fn locked_root_and_unreachable_target_report_actual_error() {
        let s = chain(Vec3::Y);
        let mut p = Pose::from_rest(&s);
        let mut cfg = config(0);
        cfg.joints[0].weight = 0.0;
        let target = Vec3::X * 4.0;
        let r = apply_ccd(&s, &mut p, &cfg, target, &mut SolverScratch::default());
        assert!(!r.reached);
        near(position(p.model_lazy(&s, BoneId(1))), Vec3::Y);
        assert!(abs(r.final_distance - (sqrt(17.0) - 1.0)) < 1e-5);
    }

    #[test]
    fn parent_space_arc_reaches_scaled_and_mirrored_ellipses() {
        let s = chain(Vec3::Y);
        for sx in [4.0, -1.0] {
            let mut p = Pose::from_rest(&s);
            p.set_local(
                &s,
                BoneId(0),
                crate::Transform::from_scale(Vec3::new(sx, 1.0, 1.0)),
            );
            let mut cfg = config(0);
            cfg.joints = cfg.joints[1..].into();
            cfg.max_iterations = 1;
            let target = Vec3::new(0.8 * sx, 1.6, 0.0);
            let r = apply_ccd(
                &s,
                &mut p,
                &cfg,
                target,
                &mut SolverScratch::with_capacity(2),
            );
            assert!(r.reached, "{sx} {r:?}");
            near(position(p.model_if_synced(BoneId(2)).unwrap()), target);
        }
    }
}
