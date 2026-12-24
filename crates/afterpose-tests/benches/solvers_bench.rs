//! Criterion microbenchmarks for `afterpose` core solvers (64-bone standard humanoid)
//! and 100-character full-pipeline crowd throughput.

#![forbid(unsafe_code)]

use core::hint::black_box;
use core::time::Duration;

use afterpose::angular_limit::{
    AngularVelocityConfig, AngularVelocityState, step_angular_velocity_limit,
};
use afterpose::constraint::{
    ConstraintKind, NodeConstraint, NodeConstraintPlan, apply_node_constraints,
};
use afterpose::foot_ik::{
    FootPlantingConfig, FootPlantingState, LegConfig, apply_foot_planting_pelvis,
    probe_foot_planting, solve_foot_planting_legs, step_foot_planting,
};
use afterpose::ik::{
    ChainIkConfig, ChainIkInitMode, ChainIkJointConfig, FullBodyPrePullParams, LimbEffector,
    LookAtConfig, LookAtState, TreeFabrikConfig, TreeFabrikLimb, TwoBoneIkParams, apply_ccd,
    apply_fabrik, apply_fabrik_tree, apply_look_at, apply_pelvis_pre_pull_and_slope_bend,
    apply_two_bone_ik,
};
use afterpose::inertialize::{InertializerConfig, InertializerState, TransitionMode};
use afterpose::math::{cos, quat_from_axis_angle, sin};
use afterpose::pipeline::PosePipeline;
use afterpose::spring_bone::{
    COMPLIANCE_CLOTH, ColliderShape, ExternalForceInput, ProceduralWindConfig, SimSpace,
    SpringChainConfig, SpringColliderConfig, SpringNodeConfig, SpringRigBuilder, SpringRigConfig,
    SpringRigState, StiffnessModel, XpbdDistanceConstraintConfig, step_spring_bones,
};
use afterpose::{
    BoneAxis, JointLimit, NoopDebugSink, Pose, Radians, RaycastFn, RaycastHit, SolverScratch,
};
use afterpose_rapier3d::RapierSpatialQuery;
use afterpose_tests::fixtures::Humanoid64;
use criterion::{Criterion, criterion_group, criterion_main};
use glam::{Affine3A, Mat4, Quat, Vec3};
use rapier3d::math::Vector as RapierVector;
use rapier3d::prelude::{ColliderBuilder, PhysicsWorld, RigidBodyBuilder};

fn build_spring_rig(rig: &Humanoid64, include_cape: bool) -> SpringRigConfig {
    let mut sb = SpringRigBuilder::new(&rig.skeleton);
    let head_col = sb.add_collider(SpringColliderConfig {
        bone: rig.head,
        shape: ColliderShape::Sphere {
            offset: Vec3::ZERO,
            radius: 0.11,
            inside: false,
        },
    });
    let chest_col = sb.add_collider(SpringColliderConfig {
        bone: rig.chest,
        shape: ColliderShape::Capsule {
            head: Vec3::new(0.0, -0.10, 0.0),
            tail: Vec3::new(0.0, 0.16, 0.0),
            radius: 0.14,
            inside: false,
        },
    });
    let l_arm_col = sb.add_collider(SpringColliderConfig {
        bone: rig.l_upper_arm,
        shape: ColliderShape::Capsule {
            head: Vec3::ZERO,
            tail: Vec3::new(-0.26, 0.0, 0.0),
            radius: 0.06,
            inside: false,
        },
    });
    let r_arm_col = sb.add_collider(SpringColliderConfig {
        bone: rig.r_upper_arm,
        shape: ColliderShape::Capsule {
            head: Vec3::ZERO,
            tail: Vec3::new(0.26, 0.0, 0.0),
            radius: 0.06,
            inside: false,
        },
    });
    let base_cols = [head_col, chest_col, l_arm_col, r_arm_col];

    let all_cols = if include_cape {
        let pelvis_col = sb.add_collider(SpringColliderConfig {
            bone: rig.pelvis,
            shape: ColliderShape::Sphere {
                offset: Vec3::ZERO,
                radius: 0.15,
                inside: false,
            },
        });
        let l_thigh_col = sb.add_collider(SpringColliderConfig {
            bone: rig.l_hip,
            shape: ColliderShape::Capsule {
                head: Vec3::ZERO,
                tail: Vec3::new(0.0, -0.42, 0.0),
                radius: 0.08,
                inside: false,
            },
        });
        let r_thigh_col = sb.add_collider(SpringColliderConfig {
            bone: rig.r_hip,
            shape: ColliderShape::Capsule {
                head: Vec3::ZERO,
                tail: Vec3::new(0.0, -0.42, 0.0),
                radius: 0.08,
                inside: false,
            },
        });
        let floor_col = sb.add_collider(SpringColliderConfig {
            bone: rig.pelvis,
            shape: ColliderShape::HalfSpacePlane {
                offset: Vec3::new(0.0, -0.94, 0.0),
                normal: Vec3::Y,
            },
        });
        vec![
            head_col,
            chest_col,
            l_arm_col,
            r_arm_col,
            pelvis_col,
            l_thigh_col,
            r_thigh_col,
            floor_col,
        ]
    } else {
        base_cols.to_vec()
    };

    for strand in &rig.hair_chains {
        let nodes = [
            SpringNodeConfig {
                bone: Some(strand[0]),
                parent_node: None,
                local_child_offset: Vec3::new(0.0, -0.11, 0.02),
                drag: 0.25,
                stiffness: StiffnessModel::PosePull(18.0),
                hit_radius: 0.025,
                gravity_accel: 9.81,
                ..Default::default()
            },
            SpringNodeConfig {
                bone: Some(strand[1]),
                parent_node: Some(0),
                local_child_offset: Vec3::new(0.0, -0.11, 0.02),
                drag: 0.30,
                stiffness: StiffnessModel::PosePull(14.0),
                hit_radius: 0.025,
                gravity_accel: 9.81,
                ..Default::default()
            },
            SpringNodeConfig {
                bone: Some(strand[2]),
                parent_node: Some(1),
                local_child_offset: Vec3::new(0.0, -0.11, 0.02),
                drag: 0.35,
                stiffness: StiffnessModel::PosePull(10.0),
                hit_radius: 0.025,
                gravity_accel: 9.81,
                ..Default::default()
            },
            SpringNodeConfig {
                bone: Some(strand[3]),
                parent_node: Some(2),
                local_child_offset: Vec3::NEG_Y,
                drag: 0.40,
                stiffness: StiffnessModel::PosePull(8.0),
                hit_radius: 0.02,
                gravity_accel: 9.81,
                ..Default::default()
            },
        ];
        let mut chain = SpringChainConfig::new(nodes);
        chain.sim_space = SimSpace::CharacterRoot {
            teleport_distance: 2.0,
            teleport_angle: Radians::from_degrees(90.0),
            move_scale: Vec3::splat(0.75),
        };
        chain.dummy_tip_length = 0.09;
        chain.collider_indices = Some(base_cols.to_vec().into_boxed_slice());
        sb.add_chain(chain);
    }

    if include_cape {
        // Combine all 4 cape strands into one coupled cloth chain with lateral XPBD constraints!
        let mut nodes = Vec::with_capacity(16);
        let mut constraints = Vec::new();
        for (s, strand) in rig.cape_chains.iter().enumerate() {
            let base_idx = s * 4;
            for (j, &bone) in strand.iter().enumerate() {
                nodes.push(SpringNodeConfig {
                    bone: Some(bone),
                    parent_node: j.checked_sub(1).map(|parent| base_idx + parent),
                    local_child_offset: if j < 3 {
                        Vec3::new(0.0, -0.16, 0.02)
                    } else {
                        Vec3::NEG_Y
                    },
                    drag: 0.32,
                    stiffness: StiffnessModel::PosePull(10.0),
                    hit_radius: 0.03,
                    gravity_accel: 9.81,
                    ..Default::default()
                });
                if s > 0 && j > 0 {
                    constraints.push(XpbdDistanceConstraintConfig {
                        node_a: (s - 1) * 4 + j,
                        node_b: base_idx + j,
                        rest_length: 0.09,
                        compliance: COMPLIANCE_CLOTH,
                    });
                }
            }
        }
        let mut cape = SpringChainConfig::new(nodes);
        cape.sim_space = SimSpace::CharacterRoot {
            teleport_distance: 2.0,
            teleport_angle: Radians::from_degrees(90.0),
            move_scale: Vec3::splat(0.85),
        };
        cape.dummy_tip_length = 0.14;
        cape.constraints = constraints;
        cape.collider_indices = Some(all_cols.into_boxed_slice());
        sb.add_chain(cape);
    }

    sb.build().expect("valid spring rig")
}

fn bench_fk(c: &mut Criterion) {
    let rig = Humanoid64::build();
    let mut pose = Pose::from_rest(&rig.skeleton);
    let mut locals = rig.skeleton.rest_locals().to_vec();
    rig.sample_walk_locals(0.42, &mut locals);

    let mut group = c.benchmark_group("fk");
    group.bench_function("refresh_all_64", |b| {
        b.iter(|| {
            pose.reset_from_locals(Affine3A::IDENTITY, black_box(&locals))
                .unwrap();
            pose.refresh_all(&rig.skeleton);
            black_box(pose.model_if_synced(rig.l_hand))
        });
    });

    pose.reset_from_locals(Affine3A::IDENTITY, &locals).unwrap();
    pose.refresh_all(&rig.skeleton);
    let q = quat_from_axis_angle(Vec3::Y, 0.35);
    group.bench_function("refresh_subtree_arm_6", |b| {
        b.iter(|| {
            pose.set_local_rotation(&rig.skeleton, rig.l_upper_arm, black_box(q));
            pose.refresh_subtree(&rig.skeleton, rig.l_upper_arm);
            black_box(pose.model_if_synced(rig.l_hand))
        });
    });
    group.finish();
}

#[allow(clippy::manual_is_multiple_of)] // Keep the benchmark portable to Rust 1.89 MSRV.
fn bench_inertialize(c: &mut Criterion) {
    let rig = Humanoid64::build();
    let mut pose = Pose::from_rest(&rig.skeleton);
    let mut locals_a = rig.skeleton.rest_locals().to_vec();
    let mut locals_b = rig.skeleton.rest_locals().to_vec();
    rig.sample_walk_locals(0.25, &mut locals_a);
    rig.sample_walk_locals(1.10, &mut locals_b);

    let mut group = c.benchmark_group("inertialize");
    for (name, mode) in [
        ("spring_64", TransitionMode::Spring),
        ("dead_blend_64", TransitionMode::DeadBlend),
    ] {
        let cfg = InertializerConfig {
            mode,
            default_halflife: 0.14,
            ..Default::default()
        };
        let mut state = InertializerState::new(&rig.skeleton, mode);
        pose.reset_from_locals(Affine3A::IDENTITY, &locals_a)
            .unwrap();
        state.update(&cfg, &mut pose, None, 1.0 / 60.0);
        state.trigger_transition(&cfg, &locals_b, None, None);
        let mut tick = 0u32;
        group.bench_function(name, |b| {
            b.iter(|| {
                tick = tick.wrapping_add(1);
                let src = if (tick / 30) % 2 == 0 {
                    &locals_b
                } else {
                    &locals_a
                };
                if tick % 30 == 0 {
                    state.trigger_transition(&cfg, src, None, None);
                }
                pose.reset_from_locals(Affine3A::IDENTITY, src).unwrap();
                state.update(&cfg, &mut pose, None, black_box(1.0 / 60.0));
                black_box(pose.local(rig.l_hip))
            });
        });
    }
    group.finish();
}

fn bench_ik_and_constraints(c: &mut Criterion) {
    let rig = Humanoid64::build();
    let mut pose = Pose::from_rest(&rig.skeleton);
    let mut locals = rig.skeleton.rest_locals().to_vec();
    rig.sample_walk_locals(0.35, &mut locals);
    pose.reset_from_locals(Affine3A::IDENTITY, &locals).unwrap();
    pose.refresh_all(&rig.skeleton);
    let mut scratch = SolverScratch::with_capacity(rig.skeleton.len());

    let mut group = c.benchmark_group("ik");

    let two_bone_params = TwoBoneIkParams {
        start: rig.l_upper_arm,
        mid: rig.l_forearm,
        end: rig.l_hand,
        target: Vec3::new(-0.46, 1.48, -0.34),
        pole_vector: Vec3::new(-0.2, 0.0, 1.0),
        mid_axis: Vec3::Y,
        twist_angle: Radians::ZERO,
        soften: 0.97,
        soften_curve: afterpose::ik::SoftenCurve::Rational,
        weight: 1.0,
    };
    group.bench_function("two_bone", |b| {
        b.iter(|| {
            pose.reset_from_locals(Affine3A::IDENTITY, &locals).unwrap();
            pose.refresh_all(&rig.skeleton);
            black_box(apply_two_bone_ik(
                &rig.skeleton,
                &mut pose,
                black_box(&two_bone_params),
            ))
        });
    });

    let look_cfg = LookAtConfig {
        bone: rig.head,
        forward_axis: BoneAxis::NegZ,
        primary_axis: BoneAxis::PosY,
        origin_offset: Vec3::ZERO,
        primary_pos: Radians::from_degrees(65.0),
        primary_neg: Radians::from_degrees(65.0),
        secondary_pos: Radians::from_degrees(35.0),
        secondary_neg: Radians::from_degrees(35.0),
        damp_threshold: 0.7,
        transition_duration: 0.25,
        weight: 1.0,
    };
    let mut look_state = LookAtState::default();
    let mut angle = 0.0f32;
    group.bench_function("look_at", |b| {
        b.iter(|| {
            angle = (angle + 0.04) % core::f32::consts::TAU;
            let target = Vec3::new(sin(angle) * 2.0, 1.72, -cos(angle) * 2.0);
            black_box(apply_look_at(
                &rig.skeleton,
                &mut pose,
                &look_cfg,
                &mut look_state,
                black_box(target),
                1.0 / 60.0,
            ))
        });
    });

    // 6-joint spine -> clavicle -> arm limited chain for FABRIK & CCD
    let chain_cfg = ChainIkConfig {
        joints: Box::new([
            ChainIkJointConfig {
                bone: rig.spine_0,
                limit: JointLimit::Cone {
                    max_angle: Radians::from_degrees(30.0),
                    local_frame: Quat::IDENTITY,
                },
                weight: 0.4,
            },
            ChainIkJointConfig {
                bone: rig.spine_1,
                limit: JointLimit::Cone {
                    max_angle: Radians::from_degrees(30.0),
                    local_frame: Quat::IDENTITY,
                },
                weight: 0.5,
            },
            ChainIkJointConfig {
                bone: rig.chest,
                limit: JointLimit::Cone {
                    max_angle: Radians::from_degrees(35.0),
                    local_frame: Quat::IDENTITY,
                },
                weight: 0.6,
            },
            ChainIkJointConfig {
                bone: rig.l_clavicle,
                limit: JointLimit::Cone {
                    max_angle: Radians::from_degrees(25.0),
                    local_frame: Quat::IDENTITY,
                },
                weight: 0.7,
            },
            ChainIkJointConfig {
                bone: rig.l_upper_arm,
                limit: JointLimit::Cone {
                    max_angle: Radians::from_degrees(95.0),
                    local_frame: Quat::IDENTITY,
                },
                weight: 1.0,
            },
            ChainIkJointConfig {
                bone: rig.l_forearm,
                limit: JointLimit::Hinge {
                    min_angle: Radians::from_degrees(-5.0),
                    max_angle: Radians::from_degrees(135.0),
                    local_frame: Quat::IDENTITY,
                },
                weight: 1.0,
            },
            ChainIkJointConfig {
                bone: rig.l_hand,
                limit: JointLimit::None,
                weight: 1.0,
            },
        ]),
        extend_end_bone: None,
        max_iterations: 10,
        tolerance: 1e-3,
        max_angular_delta: None,
        init_mode: ChainIkInitMode::Deterministic,
    };
    let chain_target = Vec3::new(-0.52, 1.56, -0.42);
    group.bench_function("fabrik_6_seg_limited", |b| {
        b.iter(|| {
            pose.reset_from_locals(Affine3A::IDENTITY, &locals).unwrap();
            pose.refresh_all(&rig.skeleton);
            black_box(apply_fabrik(
                &rig.skeleton,
                &mut pose,
                &chain_cfg,
                black_box(chain_target),
                &mut scratch,
            ))
        });
    });

    group.bench_function("ccd_6_seg_limited", |b| {
        b.iter(|| {
            pose.reset_from_locals(Affine3A::IDENTITY, &locals).unwrap();
            pose.refresh_all(&rig.skeleton);
            black_box(apply_ccd(
                &rig.skeleton,
                &mut pose,
                &chain_cfg,
                black_box(chain_target),
                &mut scratch,
            ))
        });
    });

    let tree_cfg = TreeFabrikConfig {
        sub_base: rig.chest,
        limbs: Box::new([
            TreeFabrikLimb {
                chain: ChainIkConfig {
                    joints: Box::new([
                        ChainIkJointConfig {
                            bone: rig.l_upper_arm,
                            limit: JointLimit::Cone {
                                max_angle: Radians::from_degrees(90.0),
                                local_frame: Quat::IDENTITY,
                            },
                            weight: 1.0,
                        },
                        ChainIkJointConfig {
                            bone: rig.l_forearm,
                            limit: JointLimit::Hinge {
                                min_angle: Radians::from_degrees(0.0),
                                max_angle: Radians::from_degrees(135.0),
                                local_frame: Quat::IDENTITY,
                            },
                            weight: 1.0,
                        },
                        ChainIkJointConfig {
                            bone: rig.l_hand,
                            limit: JointLimit::None,
                            weight: 1.0,
                        },
                    ]),
                    extend_end_bone: None,
                    max_iterations: 8,
                    tolerance: 1e-3,
                    max_angular_delta: None,
                    init_mode: ChainIkInitMode::Deterministic,
                },
                weight: 1.0,
            },
            TreeFabrikLimb {
                chain: ChainIkConfig {
                    joints: Box::new([
                        ChainIkJointConfig {
                            bone: rig.r_upper_arm,
                            limit: JointLimit::Cone {
                                max_angle: Radians::from_degrees(90.0),
                                local_frame: Quat::IDENTITY,
                            },
                            weight: 1.0,
                        },
                        ChainIkJointConfig {
                            bone: rig.r_forearm,
                            limit: JointLimit::Hinge {
                                min_angle: Radians::from_degrees(0.0),
                                max_angle: Radians::from_degrees(135.0),
                                local_frame: Quat::IDENTITY,
                            },
                            weight: 1.0,
                        },
                        ChainIkJointConfig {
                            bone: rig.r_hand,
                            limit: JointLimit::None,
                            weight: 1.0,
                        },
                    ]),
                    extend_end_bone: None,
                    max_iterations: 8,
                    tolerance: 1e-3,
                    max_angular_delta: None,
                    init_mode: ChainIkInitMode::Deterministic,
                },
                weight: 1.0,
            },
        ]),
        dominant_effector: Some(0),
    };
    let tree_targets = [Vec3::new(-0.48, 1.55, -0.40), Vec3::new(0.45, 1.50, -0.38)];
    group.bench_function("tree_fabrik_dual_arms", |b| {
        b.iter(|| {
            pose.reset_from_locals(Affine3A::IDENTITY, &locals).unwrap();
            pose.refresh_all(&rig.skeleton);
            black_box(apply_fabrik_tree(
                &rig.skeleton,
                &mut pose,
                &tree_cfg,
                black_box(&tree_targets),
                &mut scratch,
            ))
        });
    });

    let constraints = NodeConstraintPlan::build(
        &rig.skeleton,
        &[
            NodeConstraint {
                source: rig.l_hand,
                destination: rig.l_forearm_twist,
                kind: ConstraintKind::Roll { axis: Vec3::NEG_X },
                weight: 0.5,
            },
            NodeConstraint {
                source: rig.r_hand,
                destination: rig.r_forearm_twist,
                kind: ConstraintKind::Roll { axis: Vec3::X },
                weight: 0.5,
            },
            NodeConstraint {
                source: rig.l_upper_arm,
                destination: rig.l_clavicle,
                kind: ConstraintKind::Rotation,
                weight: 0.2,
            },
            NodeConstraint {
                source: rig.r_upper_arm,
                destination: rig.r_clavicle,
                kind: ConstraintKind::Rotation,
                weight: 0.2,
            },
        ],
    )
    .unwrap();
    group.bench_function("node_constraints_4", |b| {
        b.iter(|| {
            apply_node_constraints(&rig.skeleton, &mut pose, &constraints);
            black_box(pose.local(rig.l_forearm_twist))
        });
    });

    group.finish();
}

fn bench_foot_ik_and_springs(c: &mut Criterion) {
    let rig = Humanoid64::build();
    let mut pose = Pose::from_rest(&rig.skeleton);
    let mut locals = rig.skeleton.rest_locals().to_vec();
    rig.sample_walk_locals(0.35, &mut locals);

    let foot_cfg = FootPlantingConfig {
        pelvis: rig.pelvis,
        legs: [
            LegConfig {
                hip: rig.l_hip,
                knee: rig.l_knee,
                ankle: rig.l_ankle,
                toe: Some(rig.l_toe),
                ..Default::default()
            },
            LegConfig {
                hip: rig.r_hip,
                knee: rig.r_knee,
                ankle: rig.r_ankle,
                toe: Some(rig.r_toe),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let mut foot_state = FootPlantingState::default();

    let slope_normal = Vec3::new(-0.34202014, 0.9396926, 0.0);
    let analytic_floor = RaycastFn(|o: Vec3, d: Vec3, max: f32| {
        let denom = d.x * slope_normal.x + d.y * slope_normal.y + d.z * slope_normal.z;
        if denom.abs() < 1e-6 {
            return None;
        }
        let t = -(o.x * slope_normal.x + o.y * slope_normal.y + o.z * slope_normal.z) / denom;
        (0.0..=max).contains(&t).then_some(RaycastHit {
            distance: t,
            point: o + d * t,
            normal: slope_normal,
            carrier_id: None,
        })
    });

    let mut world = PhysicsWorld::new();
    world.insert(
        RigidBodyBuilder::fixed().rotation(RapierVector::Z * 0.35),
        ColliderBuilder::cuboid(6.0, 0.1, 6.0).translation(RapierVector::new(0.0, -0.1, 0.0)),
    );
    world.step();
    let rapier_query = RapierSpatialQuery::new(world.query_pipeline());

    let mut group = c.benchmark_group("foot_ik");
    group.bench_function("analytic_slope", |b| {
        b.iter(|| {
            pose.reset_from_locals(Affine3A::IDENTITY, &locals).unwrap();
            pose.refresh_all(&rig.skeleton);
            black_box(step_foot_planting(
                &rig.skeleton,
                &mut pose,
                &foot_cfg,
                &mut foot_state,
                &analytic_floor,
                [Some(true), Some(true)],
                1.0 / 60.0,
                &mut NoopDebugSink,
            ))
        });
    });

    group.bench_function("rapier3d_slope", |b| {
        b.iter(|| {
            pose.reset_from_locals(Affine3A::IDENTITY, &locals).unwrap();
            pose.refresh_all(&rig.skeleton);
            black_box(step_foot_planting(
                &rig.skeleton,
                &mut pose,
                &foot_cfg,
                &mut foot_state,
                &rapier_query,
                [Some(true), Some(true)],
                1.0 / 60.0,
                &mut NoopDebugSink,
            ))
        });
    });
    group.finish();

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
    let forces = ExternalForceInput {
        procedural_wind: Some(&wind),
        ..Default::default()
    };

    let mut spring_group = c.benchmark_group("spring_bone");
    for (label, include_cape) in [
        ("hair_16_nodes_4_colliders", false),
        ("hair_cape_32_nodes_8_colliders_xpbd", true),
    ] {
        let spring_cfg = build_spring_rig(&rig, include_cape);
        let mut spring_state = SpringRigState::new(&spring_cfg);
        pose.reset_from_locals(Affine3A::IDENTITY, &locals).unwrap();
        pose.refresh_all(&rig.skeleton);
        step_spring_bones(
            &rig.skeleton,
            &mut pose,
            &spring_cfg,
            &mut spring_state,
            &forces,
            1.0 / 60.0,
            &mut NoopDebugSink,
        );
        spring_group.bench_function(label, |b| {
            b.iter(|| {
                pose.reset_from_locals(Affine3A::IDENTITY, &locals).unwrap();
                pose.refresh_all(&rig.skeleton);
                step_spring_bones(
                    &rig.skeleton,
                    &mut pose,
                    &spring_cfg,
                    &mut spring_state,
                    &forces,
                    black_box(1.0 / 60.0),
                    &mut NoopDebugSink,
                );
                black_box(pose.local(rig.hair_chains[0][3]))
            });
        });
    }
    spring_group.finish();
}

struct CharacterAgent {
    tick: u32,
    pose: Pose,
    inert: InertializerState,
    foot: FootPlantingState,
    look: LookAtState,
    spring: SpringRigState,
    ang: AngularVelocityState,
    skin: Vec<Mat4>,
}

#[allow(clippy::manual_is_multiple_of)] // Keep the benchmark portable to Rust 1.89 MSRV.
fn bench_full_pipeline_and_crowd(c: &mut Criterion) {
    let rig = Humanoid64::build();
    let foot_cfg = FootPlantingConfig {
        pelvis: rig.pelvis,
        legs: [
            LegConfig {
                hip: rig.l_hip,
                knee: rig.l_knee,
                ankle: rig.l_ankle,
                toe: Some(rig.l_toe),
                ..Default::default()
            },
            LegConfig {
                hip: rig.r_hip,
                knee: rig.r_knee,
                ankle: rig.r_ankle,
                toe: Some(rig.r_toe),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let look_cfg = LookAtConfig {
        bone: rig.head,
        forward_axis: BoneAxis::NegZ,
        primary_axis: BoneAxis::PosY,
        origin_offset: Vec3::ZERO,
        primary_pos: Radians::from_degrees(65.0),
        primary_neg: Radians::from_degrees(65.0),
        secondary_pos: Radians::from_degrees(35.0),
        secondary_neg: Radians::from_degrees(35.0),
        damp_threshold: 0.7,
        transition_duration: 0.25,
        weight: 1.0,
    };
    let constraints = NodeConstraintPlan::build(
        &rig.skeleton,
        &[
            NodeConstraint {
                source: rig.l_hand,
                destination: rig.l_forearm_twist,
                kind: ConstraintKind::Roll { axis: Vec3::NEG_X },
                weight: 0.5,
            },
            NodeConstraint {
                source: rig.r_hand,
                destination: rig.r_forearm_twist,
                kind: ConstraintKind::Roll { axis: Vec3::X },
                weight: 0.5,
            },
        ],
    )
    .unwrap();
    let spring_cfg = build_spring_rig(&rig, false);
    let inert_cfg = InertializerConfig::default();
    let ang_cfg = AngularVelocityConfig {
        max_angular_velocity: 18.0,
        ..Default::default()
    };
    let inv_bind = vec![Affine3A::IDENTITY; rig.skeleton.len()];
    let mut locals = rig.skeleton.rest_locals().to_vec();

    let floor = RaycastFn(|o: Vec3, d: Vec3, max: f32| {
        let t = -o.y / d.y;
        (0.0..=max).contains(&t).then_some(RaycastHit {
            distance: t,
            point: o + d * t,
            normal: Vec3::Y,
            carrier_id: None,
        })
    });
    let forces = ExternalForceInput {
        constant_wind: Vec3::new(0.8, 0.0, 0.3),
        ..Default::default()
    };

    let make_agent = |tick| CharacterAgent {
        tick,
        pose: Pose::from_rest(&rig.skeleton),
        inert: InertializerState::new(&rig.skeleton, inert_cfg.mode),
        foot: FootPlantingState::default(),
        look: LookAtState::default(),
        spring: SpringRigState::new(&spring_cfg),
        ang: AngularVelocityState::new(&rig.skeleton),
        skin: vec![Mat4::IDENTITY; rig.skeleton.len()],
    };

    let mut step_agent = |agent: &mut CharacterAgent| {
        let dt = 1.0 / 60.0;
        // Five walk cycles and two gaze sweeps per 360 frames. Stagger the crowd's cuts.
        let tick = agent.tick;
        agent.tick = (tick + 1) % 360;
        let phase = core::f32::consts::TAU * tick as f32 / 360.0;
        let clip_offset = if (tick / 30) % 2 == 0 { 0.0 } else { 0.15 };
        rig.sample_walk_locals(phase * 5.0 / 5.2 + clip_offset, &mut locals);
        if tick % 30 == 0 {
            agent
                .inert
                .trigger_transition(&inert_cfg, &locals, None, None);
        }
        let target = Vec3::new(0.8 * sin(2.0 * phase), 1.65 + 0.2 * cos(phase), -2.0);
        let mut pipe = PosePipeline::new(&rig.skeleton, &mut agent.pose, dt);
        pipe.gather(Affine3A::IDENTITY, &locals).unwrap();
        pipe.stage(|_, p, dt| agent.inert.update(&inert_cfg, p, None, dt));
        pipe.refresh_models();
        let plan = pipe.stage(|s, p, dt| {
            probe_foot_planting(
                s,
                p,
                &foot_cfg,
                &mut agent.foot,
                &floor,
                [Some(true), Some(true)],
                dt,
                &mut NoopDebugSink,
            )
        });
        pipe.stage(|s, p, _| {
            apply_foot_planting_pelvis(s, p, &foot_cfg, &plan);
            let effectors = [
                LimbEffector {
                    root: rig.l_hip,
                    target: plan.legs[0].ankle_target_ws,
                    weight: plan.legs[0].weight,
                    soft_reach: 0.96,
                },
                LimbEffector {
                    root: rig.r_hip,
                    target: plan.legs[1].ankle_target_ws,
                    weight: plan.legs[1].weight,
                    soft_reach: 0.96,
                },
            ];
            apply_pelvis_pre_pull_and_slope_bend(
                s,
                p,
                &FullBodyPrePullParams {
                    pelvis: rig.pelvis,
                    effectors: &effectors,
                    max_drop: 0.04,
                    max_horizontal_shift: 0.02,
                    spine_bend: None,
                },
            );
        });
        pipe.stage(|s, p, _| {
            solve_foot_planting_legs(s, p, &foot_cfg, &plan, &mut NoopDebugSink);
        });
        pipe.stage(|s, p, dt| {
            apply_look_at(s, p, &look_cfg, &mut agent.look, target, dt);
            apply_node_constraints(s, p, &constraints);
            step_angular_velocity_limit(s, p, &ang_cfg, &mut agent.ang, dt);
            step_spring_bones(
                s,
                p,
                &spring_cfg,
                &mut agent.spring,
                &forces,
                dt,
                &mut NoopDebugSink,
            );
        });
        let out = pipe.finish();
        out.write_skin_matrices(&rig.skeleton, &inv_bind, &mut agent.skin)
            .unwrap();
    };

    let mut single = make_agent(29);
    step_agent(&mut single);

    let mut group = c.benchmark_group("pipeline");
    group.bench_function("single_char_full_7_stage_64_bones", |b| {
        b.iter(|| {
            step_agent(&mut single);
            black_box(single.skin[63])
        });
    });

    let mut crowd: Vec<CharacterAgent> = (0..100).map(make_agent).collect();
    for a in &mut crowd {
        step_agent(a);
    }
    group.sample_size(25);
    group.measurement_time(Duration::from_secs(4));
    group.bench_function("crowd_100_chars_full_7_stage_64_bones", |b| {
        b.iter(|| {
            for agent in &mut crowd {
                step_agent(agent);
            }
            black_box(crowd[99].skin[63])
        });
    });
    group.finish();
}

fn configure_criterion() -> Criterion {
    Criterion::default()
        .warm_up_time(Duration::from_millis(800))
        .measurement_time(Duration::from_secs(2))
        .sample_size(40)
}

criterion_group! {
    name = benches;
    config = configure_criterion();
    targets = bench_fk, bench_inertialize, bench_ik_and_constraints, bench_foot_ik_and_springs, bench_full_pipeline_and_crowd
}
criterion_main!(benches);
