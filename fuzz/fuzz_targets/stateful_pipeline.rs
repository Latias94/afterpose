#![no_main]
#![forbid(unsafe_code)]

use afterpose::angular_limit::{
    AngularVelocityConfig, AngularVelocityState, step_angular_velocity_limit,
};
use afterpose::foot_ik::{
    FootPlantingConfig, FootPlantingState, LegConfig, apply_foot_planting_pelvis,
    probe_foot_planting, solve_foot_planting_legs,
};
use afterpose::hit_reaction::{
    HitImpulse, HitReactionConfig, HitReactionState, RagdollSnapshot, apply_hit_impulse,
    blend_ragdoll_to_pose, capture_ragdoll_world_poses, step_hit_reaction,
};
use afterpose::ik::{
    ChainIkConfig, ChainIkInitMode, ChainIkJointConfig, LookAtConfig, LookAtState, SoftenCurve,
    TwoBoneIkParams, apply_ccd, apply_fabrik, apply_look_at, apply_two_bone_ik,
};
use afterpose::inertialize::{InertializerConfig, InertializerState, TransitionMode};
use afterpose::math::quat_length_sq;
use afterpose::spring_bone::{
    ExternalForceInput, SpringChainConfig, SpringNodeConfig, SpringRigBuilder, SpringRigState,
    step_spring_bones,
};
use afterpose::warping::{
    MotionWarpConfig, MotionWarpTarget, MotionWarpWindow, OrientationWarpConfig,
    OrientationWarpInput, StrideWarpConfig, StrideWarpInput, solve_orientation_warp,
    solve_stride_warp, warp_root_transform,
};
use afterpose::{
    BoneAxis, BoneId, CoordSystem, JointLimit, NoopDebugSink, Pose, Radians, RaycastFn, RaycastHit,
    SkeletonBuilder, SolverScratch, Transform,
};
use glam::{Affine3A, Mat4, Quat, Vec3};
use libfuzzer_sys::fuzz_target;

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
    fn u8(&mut self) -> u8 {
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos = self.pos.saturating_add(1);
        b
    }
    fn f32(&mut self) -> f32 {
        let mut bytes = [0u8; 4];
        for slot in &mut bytes {
            *slot = self.u8();
        }
        f32::from_le_bytes(bytes)
    }
    fn vec3(&mut self) -> Vec3 {
        Vec3::new(self.f32(), self.f32(), self.f32())
    }
    fn quat(&mut self) -> Quat {
        Quat::from_xyzw(self.f32(), self.f32(), self.f32(), self.f32())
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 16 {
        return;
    }

    let mut b = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
    let root = b.add_bone(None, Transform::IDENTITY);
    let pelvis = b.add_bone(
        Some(root),
        Transform::from_translation(Vec3::new(0.0, 0.96, 0.0)),
    );
    let l_hip = b.add_bone(
        Some(pelvis),
        Transform::from_translation(Vec3::new(-0.12, 0.0, 0.0)),
    );
    let l_knee = b.add_bone(
        Some(l_hip),
        Transform::from_translation(Vec3::new(0.0, -0.44, -0.04)),
    );
    let l_ankle = b.add_bone(
        Some(l_knee),
        Transform::from_translation(Vec3::new(0.0, -0.44, 0.04)),
    );
    let r_hip = b.add_bone(
        Some(pelvis),
        Transform::from_translation(Vec3::new(0.12, 0.0, 0.0)),
    );
    let r_knee = b.add_bone(
        Some(r_hip),
        Transform::from_translation(Vec3::new(0.0, -0.44, -0.04)),
    );
    let r_ankle = b.add_bone(
        Some(r_knee),
        Transform::from_translation(Vec3::new(0.0, -0.44, 0.04)),
    );
    let spine = b.add_bone(
        Some(pelvis),
        Transform::from_translation(Vec3::new(0.0, 0.25, 0.0)),
    );
    let head = b.add_bone(
        Some(spine),
        Transform::from_translation(Vec3::new(0.0, 0.35, 0.0)),
    );
    let hair = b.add_bone(
        Some(head),
        Transform::from_translation(Vec3::new(0.0, -0.15, 0.08)),
    );
    let (rig, remap) = b.build().expect("valid rig");
    let m = |idx: u16| remap.old_to_new[idx as usize];
    let (pelvis, l_hip, l_knee, l_ankle, r_hip, r_knee, r_ankle, spine, head, hair) = (
        m(pelvis),
        m(l_hip),
        m(l_knee),
        m(l_ankle),
        m(r_hip),
        m(r_knee),
        m(r_ankle),
        m(spine),
        m(head),
        m(hair),
    );

    let foot_cfg = FootPlantingConfig {
        pelvis,
        legs: [
            LegConfig {
                hip: l_hip,
                knee: l_knee,
                ankle: l_ankle,
                ..Default::default()
            },
            LegConfig {
                hip: r_hip,
                knee: r_knee,
                ankle: r_ankle,
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let look_cfg = LookAtConfig {
        bone: head,
        forward_axis: BoneAxis::NegZ,
        primary_axis: BoneAxis::PosY,
        origin_offset: Vec3::ZERO,
        primary_pos: Radians::from_degrees(65.0),
        primary_neg: Radians::from_degrees(65.0),
        secondary_pos: Radians::from_degrees(35.0),
        secondary_neg: Radians::from_degrees(35.0),
        damp_threshold: 0.7,
        transition_duration: 0.2,
        weight: 1.0,
    };
    let chain_cfg = ChainIkConfig {
        joints: Box::new([
            ChainIkJointConfig {
                bone: l_hip,
                limit: JointLimit::Cone {
                    max_angle: Radians::from_degrees(80.0),
                    local_frame: Quat::IDENTITY,
                },
                weight: 1.0,
            },
            ChainIkJointConfig {
                bone: l_knee,
                limit: JointLimit::Hinge {
                    min_angle: Radians::from_degrees(-5.0),
                    max_angle: Radians::from_degrees(135.0),
                    local_frame: Quat::IDENTITY,
                },
                weight: 1.0,
            },
            ChainIkJointConfig {
                bone: l_ankle,
                limit: JointLimit::None,
                weight: 1.0,
            },
        ]),
        extend_end_bone: None,
        max_iterations: 4,
        tolerance: 1e-3,
        max_angular_delta: None,
        init_mode: ChainIkInitMode::Deterministic,
    };
    let mut sb = SpringRigBuilder::new(&rig);
    let mut chain = SpringChainConfig::new([SpringNodeConfig::new(hair, None, Vec3::NEG_Y)]);
    chain.dummy_tip_length = 0.1;
    sb.add_chain(chain);
    let spring_cfg = sb.build().expect("spring rig");
    let inert_cfg = InertializerConfig::default();
    let ang_cfg = AngularVelocityConfig::default();
    let hit_cfg = HitReactionConfig::default();

    let mut pose = Pose::from_rest(&rig);
    let mut inert = InertializerState::new(&rig, TransitionMode::Spring);
    let mut foot = FootPlantingState::default();
    let mut look = LookAtState::default();
    let mut spring = SpringRigState::new(&spring_cfg);
    let mut ang = AngularVelocityState::new(&rig);
    let mut hit_state = HitReactionState::new(&rig);
    let mut snapshot = RagdollSnapshot::new(&rig);
    let mut scratch = SolverScratch::with_capacity(8);
    let inv_bind = vec![Affine3A::IDENTITY; rig.len()];
    let mut skin = vec![Mat4::IDENTITY; rig.len()];

    let mut cur = Cursor::new(data);
    let steps = (cur.u8() as usize % 32).max(1);
    for _ in 0..steps {
        if cur.remaining() < 16 {
            break;
        }
        let op = cur.u8();
        let dt = cur.f32();
        let v0 = cur.vec3();
        let v1 = cur.vec3();

        match op % 9 {
            0 => {
                // Warping (orientation + stride + root motion)
                let _ = solve_orientation_warp(
                    &rig,
                    &mut pose,
                    &OrientationWarpConfig {
                        pelvis,
                        spine: &[spine],
                        max_yaw: Radians::from_degrees(60.0),
                    },
                    &OrientationWarpInput {
                        forward_ws: v0,
                        velocity_ws: v1,
                        alpha: dt,
                    },
                );
                let _ = solve_stride_warp(
                    CoordSystem::RH_Y_UP,
                    &StrideWarpConfig::default(),
                    &StrideWarpInput {
                        pivot_ws: v0,
                        ankle_targets_ws: [v0, v1],
                        velocity_ws: v1,
                        authored_speed: dt,
                        alpha: 0.5,
                    },
                );
                let _ = warp_root_transform(
                    CoordSystem::RH_Y_UP,
                    &MotionWarpConfig {
                        window: MotionWarpWindow::default(),
                        authored_end: Transform::from_translation(v0),
                        target: MotionWarpTarget {
                            position_ws: v1,
                            yaw: Radians::from_radians(dt),
                        },
                    },
                    dt,
                    Transform::IDENTITY,
                );
            }
            1 => {
                let _ = apply_two_bone_ik(
                    &rig,
                    &mut pose,
                    &TwoBoneIkParams {
                        start: l_hip,
                        mid: l_knee,
                        end: l_ankle,
                        target: v0,
                        pole_vector: v1,
                        mid_axis: Vec3::X,
                        weight: dt,
                        soften: 0.96,
                        soften_curve: SoftenCurve::default(),
                        twist_angle: Radians::ZERO,
                    },
                );
            }
            2 => {
                apply_fabrik(&rig, &mut pose, &chain_cfg, v0, &mut scratch);
                apply_ccd(&rig, &mut pose, &chain_cfg, v1, &mut scratch);
            }
            3 => {
                let floor = RaycastFn(|origin: Vec3, dir: Vec3, max_d: f32| {
                    if dir.y.abs() < 1e-6 {
                        return None;
                    }
                    let t = -origin.y / dir.y;
                    (t >= 0.0 && t <= max_d).then_some(RaycastHit {
                        distance: t,
                        point: origin + dir * t,
                        normal: Vec3::Y,
                        carrier_id: None,
                    })
                });
                let plan = probe_foot_planting(
                    &rig,
                    &mut pose,
                    &foot_cfg,
                    &mut foot,
                    &floor,
                    [Some(true), Some(false)],
                    dt,
                    &mut NoopDebugSink,
                );
                apply_foot_planting_pelvis(&rig, &mut pose, &foot_cfg, &plan);
                solve_foot_planting_legs(&rig, &mut pose, &foot_cfg, &plan, &mut NoopDebugSink);
            }
            4 => {
                apply_look_at(&rig, &mut pose, &look_cfg, &mut look, v0, dt);
                step_angular_velocity_limit(&rig, &mut pose, &ang_cfg, &mut ang, dt);
            }
            5 => {
                let _ = apply_hit_impulse(
                    &rig,
                    &mut pose,
                    &hit_cfg,
                    &mut hit_state,
                    HitImpulse {
                        bone: BoneId(op as u16 % rig.len() as u16),
                        angular_velocity_ws: v0,
                    },
                );
                let _ = step_hit_reaction(&rig, &mut pose, &hit_cfg, &mut hit_state, dt);
            }
            6 => {
                let q = cur.quat();
                let bodies = [None, Some(Transform::new(v0, q, Vec3::ONE))];
                let _ = capture_ragdoll_world_poses(&rig, &mut pose, &bodies, &mut snapshot);
                // Reset to rest before blending so blend interpolates between distinct poses.
                let _ = pose.reset_to_rest(&rig, Affine3A::IDENTITY);
                let _ = blend_ragdoll_to_pose(&rig, &mut pose, &snapshot, dt);
            }
            7 => {
                pose.shift_origin(v0);
                foot.shift_origin(v0);
                spring.shift_origin(&spring_cfg, v0);
                inert.trigger_transition(&inert_cfg, rig.rest_locals(), None, None);
                inert.update(&inert_cfg, &mut pose, None, dt);
            }
            _ => {
                step_spring_bones(
                    &rig,
                    &mut pose,
                    &spring_cfg,
                    &mut spring,
                    &ExternalForceInput {
                        constant_wind: v0,
                        ..Default::default()
                    },
                    dt,
                    &mut NoopDebugSink,
                );
            }
        }

        // Check raw solver output locals BEFORE finalize_rotations masks defects.
        assert!(
            pose.root().is_finite(),
            "non-finite pose root after fuzz op {op}"
        );
        for local in pose.locals() {
            assert!(
                local.is_finite(),
                "non-finite raw local transform after fuzz op {op}"
            );
            assert!(
                (quat_length_sq(local.rotation) - 1.0).abs() < 1e-2,
                "non-unit raw local rotation after fuzz op {op}"
            );
        }
        pose.finalize_rotations(&rig);
        pose.refresh_all(&rig);
        pose.write_skin_matrices(&rig, &inv_bind, &mut skin)
            .expect("skin write");
        // Individual finite root/local translations near f32::MAX (e.g. ragdoll at -2.2e38
        // followed by shift_origin(-2.2e38)) legitimately sum past f32::MAX in FK. When all
        // inputs stay well inside f32 FK headroom, every skinning matrix must remain finite;
        // when they exceed it, continue fuzzing subsequent solvers against the overflowed model.
        let fk_translation_budget_fits_f32 = pose.root().translation.abs().max_element() < 1e36
            && pose
                .locals()
                .iter()
                .all(|l| l.translation.abs().max_element() < 1e36);
        if fk_translation_budget_fits_f32 {
            for m in &skin {
                for f in m.to_cols_array() {
                    assert!(
                        f.is_finite(),
                        "non-finite skinning matrix after fuzz op {op}"
                    );
                }
            }
        }
    }
});
