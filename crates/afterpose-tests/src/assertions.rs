//! Validate raw solver output before using math helpers with fallback values.
use afterpose::{Pose, Transform, ik::ChainIkResult, math};
use glam::{Quat, Vec3};

#[track_caller]
pub fn assert_unit(q: Quat) {
    assert!(
        q.is_finite() && (q.length_squared() - 1.).abs() <= 1e-4,
        "invalid rotation {q:?}"
    );
}

#[track_caller]
pub fn assert_locals(locals: &[Transform]) {
    for &local in locals {
        assert!(local.is_finite(), "invalid transform {local:?}");
        assert_unit(local.rotation);
    }
}

#[track_caller]
pub fn checked_length(v: Vec3) -> f32 {
    assert!(v.is_finite(), "invalid displacement {v:?}");
    math::vec3_length(v)
}

#[track_caller]
pub fn checked_angle(a: Quat, b: Quat) -> f32 {
    assert_unit(a);
    assert_unit(b);
    math::quat_angle_between(a, b)
}

/// Recompose an unbranched chain from locals, independently of solver scratch and FK caches.
#[track_caller]
pub fn check_chain_residual(pose: &Pose, goal: Vec3, result: ChainIkResult) -> f32 {
    assert_locals(pose.locals());
    let tip = pose
        .locals()
        .iter()
        .fold(pose.root(), |m, t| m * t.to_affine3a());
    assert!(tip.is_finite());
    let distance = Vec3::from(tip.translation).distance(goal);
    assert!(
        distance.is_finite() && (distance - result.final_distance).abs() <= 1e-5,
        "FK residual {distance}, solver {result:?}"
    );
    distance
}
