//! Strict zero-heap-allocation verification on every hot-path solver in `afterpose`,
//! `afterpose-motion-matching`, and `afterpose-rapier3d` using a thread-local counting allocator.

#![forbid(unsafe_code)]

#[path = "support/retarget.rs"]
mod retarget;

use afterpose::angular_limit::{
    AngularVelocityConfig, AngularVelocityState, step_angular_velocity_limit,
};
use afterpose::constraint::{
    ConstraintKind, NodeConstraint, NodeConstraintPlan, apply_node_constraints,
};
use afterpose::foot_ik::{FootPlantingConfig, FootPlantingState, LegConfig, step_foot_planting};
use afterpose::ik::{
    ChainIkConfig, ChainIkInitMode, ChainIkJointConfig, ClavicleReach, FullBodyPrePullParams,
    LimbEffector, LookAtConfig, LookAtState, SoftenCurve, SpineBend, TwoBoneIkParams,
    UpperBodyCouplingParams, apply_aim_ik_chain, apply_ccd, apply_clavicle_reach_and_chest_yaw,
    apply_fabrik, apply_fabrik_tree, apply_look_at, apply_pelvis_pre_pull_and_slope_bend,
    apply_two_bone_ik, solve_aim_ik_raw,
};
use afterpose::inertialize::{InertializerConfig, InertializerState, TransitionMode};
use afterpose::math::quat_from_axis_angle;
use afterpose::pipeline::PosePipeline;
use afterpose::spring_bone::{
    ColliderShape, ExternalForceInput, ProceduralWindConfig, SpringColliderConfig,
    SpringRigBuilder, SpringRigState, step_spring_bones,
};
use afterpose::{
    BoneAxis, CoordSystem, JointLimit, JointVelocity, NoopDebugSink, Pose, Radians, RaycastFn,
    RaycastHit, RecordedSpatialQuery, SolverScratch, SpatialQuery, SphereCastResult,
};
use afterpose_motion_matching::{
    FeatureChannel, FeatureChannelKind, FeatureSchema, MatcherConfig, MatcherState,
    MotionDatabaseBuilder, SearchQuery, SearchScratch, TrajectoryPoint, TrajectoryPredictorConfig,
    TrajectoryPredictorState, search_aabb, step_matcher,
};
use afterpose_rapier3d::{RapierSpatialQuery, body_handle_from_carrier_id, carrier_id_for_body};
use afterpose_tests::assertions::*;
use afterpose_tests::fixtures::Humanoid64;
use glam::{Affine3A, Mat4, Quat, Vec3};
use rapier3d::math::Vector as RapierVector;
use rapier3d::prelude::{ColliderBuilder, PhysicsWorld, RigidBodyBuilder, SharedShape};

fn assert_zero_allocs<R>(label: &str, f: impl FnOnce() -> R) -> R {
    let mut result = None;
    let info = allocation_counter::measure(|| result = Some(f()));
    assert_eq!(
        (info.count_total, info.bytes_total),
        (0, 0),
        "{label}: {info:?}"
    );
    result.unwrap()
}

#[test]
fn all_core_solvers_perform_zero_heap_allocations_on_hot_path() {
    let rig = Humanoid64::build();
    let skel = &rig.skeleton;
    let tree = rig.arm_tree();
    let (joints, aim) = rig.aim(Vec3::new(0.4, 1.7, -2.0));
    let mut pose = Pose::from_rest(skel);
    let inv_bind = vec![Affine3A::IDENTITY; skel.len()];
    let mut skin = vec![Mat4::IDENTITY; skel.len()];
    let mut scratch = SolverScratch::with_capacity(skel.len());

    // Prepare all configs & states OUTSIDE the hot loop.
    let inert_spring_cfg = InertializerConfig {
        mode: TransitionMode::Spring,
        ..Default::default()
    };
    let mut inert_spring = InertializerState::new(skel, TransitionMode::Spring);
    let inert_dead_cfg = InertializerConfig {
        mode: TransitionMode::DeadBlend,
        ..Default::default()
    };
    let mut inert_dead = InertializerState::new(skel, TransitionMode::DeadBlend);
    let mut alt_locals = skel.rest_locals().to_vec();
    alt_locals[rig.l_hip.index()].rotation = quat_from_axis_angle(Vec3::X, 0.4);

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
    let mut rapier_foot_state = FootPlantingState::default();
    let floor_cb = RaycastFn(|o: Vec3, d: Vec3, max: f32| {
        let t = -o.y / d.y;
        (0.0..=max).contains(&t).then_some(RaycastHit {
            distance: t,
            point: o + d * t,
            normal: Vec3::Y,
            carrier_id: None,
        })
    });

    // Real Rapier 3D world for zero-alloc RapierSpatialQuery verification.
    let mut rapier_world = PhysicsWorld::new();
    rapier_world.insert(
        RigidBodyBuilder::fixed(),
        ColliderBuilder::cuboid(5.0, 0.1, 5.0).translation(RapierVector::new(0.0, -0.1, 0.0)),
    );
    rapier_world.step();
    let rapier_query = RapierSpatialQuery::new(rapier_world.query_pipeline());

    let chain_cfg = ChainIkConfig {
        joints: Box::new([
            ChainIkJointConfig {
                bone: rig.l_hip,
                limit: JointLimit::Cone {
                    max_angle: Radians::from_degrees(80.0),
                    local_frame: Quat::IDENTITY,
                },
                weight: 1.0,
            },
            ChainIkJointConfig {
                bone: rig.l_knee,
                limit: JointLimit::Hinge {
                    min_angle: Radians::from_degrees(0.0),
                    max_angle: Radians::from_degrees(120.0),
                    local_frame: Quat::IDENTITY,
                },
                weight: 1.0,
            },
            ChainIkJointConfig {
                bone: rig.l_ankle,
                limit: JointLimit::None,
                weight: 1.0,
            },
        ]),
        extend_end_bone: None,
        max_iterations: 6,
        tolerance: 1e-3,
        max_angular_delta: None,
        init_mode: ChainIkInitMode::Deterministic,
    };

    let look_cfg = LookAtConfig {
        bone: rig.head,
        forward_axis: BoneAxis::NegZ,
        primary_axis: BoneAxis::PosY,
        origin_offset: Vec3::ZERO,
        primary_pos: Radians::from_degrees(60.0),
        primary_neg: Radians::from_degrees(60.0),
        secondary_pos: Radians::from_degrees(30.0),
        secondary_neg: Radians::from_degrees(30.0),
        damp_threshold: 0.7,
        transition_duration: 0.2,
        weight: 1.0,
    };
    let mut look_state = LookAtState::default();

    let constraints = NodeConstraintPlan::build(
        skel,
        &[NodeConstraint {
            source: rig.l_hand,
            destination: rig.l_forearm_twist,
            kind: ConstraintKind::Roll { axis: Vec3::NEG_X },
            weight: 0.5,
        }],
    )
    .unwrap();

    let mut sb = SpringRigBuilder::new(skel);
    let col = sb.add_collider(SpringColliderConfig {
        bone: rig.head,
        shape: ColliderShape::Capsule {
            head: Vec3::new(0.0, -0.05, 0.0),
            tail: Vec3::new(0.0, 0.12, 0.0),
            radius: 0.10,
            inside: false,
        },
    });
    for mut group in rig.hair_groups() {
        group.collider_indices = Some(Box::new([col]));
        sb.add_chain(group);
    }
    let spring_cfg = sb.build().unwrap();
    let mut spring_state = SpringRigState::new(&spring_cfg);
    let wind = ProceduralWindConfig {
        base_direction: Vec3::X,
        constant_force: 0.5,
        sway_force: 0.3,
        sway_period: 2.0,
        ripple_force: 0.2,
        ripple_period: 0.6,
        tip_phase_delay: 0.15,
        strength_cycle_min: 0.5,
        strength_cycle_max: 1.2,
        strength_cycle_period: 4.0,
        random_force: 0.15,
        random_period: 0.5,
        direction_cone_half_angle: Radians::from_degrees(15.0),
        seed: 42,
    };
    let forces = ExternalForceInput {
        procedural_wind: Some(&wind),
        ..Default::default()
    };

    let ang_cfg = AngularVelocityConfig {
        max_angular_velocity: 12.0,
        ..Default::default()
    };
    let mut ang_state = AngularVelocityState::new(skel);

    // Motion matching database + scratch prepared outside hot loop.
    let schema = FeatureSchema::new([FeatureChannel {
        name_id: 1,
        kind: FeatureChannelKind::TrajectoryPosition { horizon_sec: 0.25 },
        weight: 1.0,
    }])
    .unwrap();
    let mut db_builder = MotionDatabaseBuilder::new(schema);
    let clip_feats: Vec<f32> = (0..128)
        .flat_map(|i| [(i as f32) * 0.01, (i as f32) * 0.02])
        .collect();
    db_builder.add_clip(60.0, true, &clip_feats, &[]).unwrap();
    let db = db_builder.build().unwrap();
    let mut mm_scratch = SearchScratch::new(db.schema());
    let mm_cfg = MatcherConfig {
        search_interval_sec: 0.05,
        reselect_cooldown_frames: 8,
        ..Default::default()
    };
    let mut mm_state = MatcherState::new(&mm_cfg);
    let traj_cfg = TrajectoryPredictorConfig {
        coord: CoordSystem::RH_Y_UP,
        position_halflife: 0.2,
        rotation_halflife: 0.2,
        horizons_sec: Box::new([0.25]),
    };
    let mut traj_state = TrajectoryPredictorState::default();
    let mut traj_out = [TrajectoryPoint::default(); 1];

    let dt = 1.0 / 60.0;
    let mut step = |tick| {
        let mut frame = PosePipeline::new(skel, &mut pose, dt);
        let root = Affine3A::from_translation(Vec3::X * (0.01 * tick as f32));
        let locals = if tick < 3 {
            skel.rest_locals()
        } else {
            &alt_locals
        };
        frame.gather(root, locals).unwrap();

        // 1. Motion Matching & Trajectory Predictor
        traj_state.advance(&traj_cfg, Vec3::NEG_Z, Quat::IDENTITY, dt);
        traj_state.predict_into(&traj_cfg, Vec3::NEG_Z, Quat::IDENTITY, &mut traj_out);
        let (p2, _) = traj_out[0].root_local(&traj_state, traj_cfg.coord);
        let q = SearchQuery::new(&p2);
        let result = search_aabb(&db, &q, &mut mm_scratch).unwrap();
        assert!(result.frame_index < 128 && result.total_cost.is_finite());
        let event = step_matcher(&db, &mm_cfg, &mut mm_state, &q, dt, &mut mm_scratch);
        assert!(tick != 0 || event.is_some());
        assert_eq!(mm_state.current_clip(), Some(0));
        assert!(mm_state.current_frame().unwrap() < 128);

        // 2. Inertializer (Spring + DeadBlend, including trigger_transition!)
        if tick == 3 {
            inert_spring.trigger_transition(&inert_spring_cfg, &alt_locals, None, None);
            inert_dead.trigger_transition(&inert_dead_cfg, &alt_locals, None, None);
            assert!(inert_spring.is_active() && inert_dead.is_active());
        }
        frame.stage(|_, p, dt| inert_spring.update(&inert_spring_cfg, p, None, dt));
        frame.stage(|_, p, dt| inert_dead.update(&inert_dead_cfg, p, None, dt));
        frame.refresh_models();
        frame.stage(|skel, pose, dt| {
            // 3. Foot Planting (callback + RapierSpatialQuery!)
            let floor = step_foot_planting(
                skel,
                pose,
                &foot_cfg,
                &mut foot_state,
                &floor_cb,
                [Some(true), Some(true)],
                dt,
                &mut NoopDebugSink,
            );
            let rapier = step_foot_planting(
                skel,
                pose,
                &foot_cfg,
                &mut rapier_foot_state,
                &rapier_query,
                [Some(true), Some(true)],
                dt,
                &mut NoopDebugSink,
            );

            for plan in [floor, rapier] {
                assert!(plan.legs.iter().all(|leg| leg.hit && leg.weight > 0.));
            }
            let hand = LimbEffector {
                root: rig.l_upper_arm,
                target: Vec3::new(-0.7, 1.7, -0.8),
                soft_reach: 0.5,
                weight: 1.0,
            };
            apply_pelvis_pre_pull_and_slope_bend(
                skel,
                pose,
                &FullBodyPrePullParams {
                    pelvis: rig.pelvis,
                    effectors: &[hand],
                    max_drop: 0.04,
                    max_horizontal_shift: 0.02,
                    spine_bend: Some(SpineBend {
                        joints: &[rig.spine_0, rig.spine_1],
                        ground_normal: Vec3::new(0.0, 0.96, 0.28),
                        max_angle: Radians::from_degrees(15.0),
                        weight: 1.0,
                    }),
                },
            );
            apply_clavicle_reach_and_chest_yaw(
                skel,
                pose,
                &UpperBodyCouplingParams {
                    upper_chest: rig.chest,
                    arms: &[ClavicleReach {
                        clavicle: rig.l_clavicle,
                        hand,
                        start_fraction: 0.65,
                        max_angle: Radians::from_degrees(25.0),
                    }],
                    yaw_weight: 0.5,
                    max_yaw: Radians::from_degrees(15.0),
                },
            );
            let targets = [hand.target, Vec3::new(0.5, 1.4, -0.3)];
            assert!(
                apply_fabrik_tree(skel, pose, &tree, &targets, &mut scratch)
                    .max_distance
                    .is_finite()
            );
            assert!(solve_aim_ik_raw(pose.model_lazy(skel, rig.head), &aim).reached);
            assert!(apply_aim_ik_chain(skel, pose, &joints, &aim));

            // 4. Two-Bone, FABRIK, CCD, Look-At, NodeConstraints
            let hip_before = pose.local(rig.l_hip);
            let reached = apply_two_bone_ik(
                skel,
                pose,
                &TwoBoneIkParams {
                    start: rig.l_hip,
                    mid: rig.l_knee,
                    end: rig.l_ankle,
                    target: Vec3::new(-0.13, 0.12, -0.05),
                    pole_vector: Vec3::NEG_Z,
                    mid_axis: Vec3::NEG_X,
                    twist_angle: Radians::ZERO,
                    soften: 0.97,
                    soften_curve: SoftenCurve::Rational,
                    weight: 1.0,
                },
            );
            // Soft reach may stop short of the exact goal.
            assert!(reached || pose.local(rig.l_hip) != hip_before);
            assert!(
                apply_fabrik(
                    skel,
                    pose,
                    &chain_cfg,
                    Vec3::new(-0.13, 0.15, -0.1),
                    &mut scratch,
                )
                .final_distance
                .is_finite()
            );
            assert!(
                apply_ccd(
                    skel,
                    pose,
                    &chain_cfg,
                    Vec3::new(-0.13, 0.15, -0.1),
                    &mut scratch,
                )
                .final_distance
                .is_finite()
            );
            assert!(apply_look_at(
                skel,
                pose,
                &look_cfg,
                &mut look_state,
                Vec3::new(0.4, 1.7, -2.0),
                dt,
            ));
            apply_node_constraints(skel, pose, &constraints);

            step_angular_velocity_limit(skel, pose, &ang_cfg, &mut ang_state, dt);
            step_spring_bones(
                skel,
                pose,
                &spring_cfg,
                &mut spring_state,
                &forces,
                dt,
                &mut NoopDebugSink,
            );
        });
        frame
            .finish()
            .write_skin_matrices(skel, &inv_bind, &mut skin)
            .unwrap();
    };
    assert_zero_allocs("first frame and matcher selection", || step(0));
    assert_zero_allocs("hot_path_10_ticks", || {
        for tick in 1..=10 {
            step(tick);
        }
    });

    let mut restored_pose = Pose::from_rest(skel);
    let mut restored_inert = InertializerState::new(skel, TransitionMode::Spring);
    let mut restored_ang = AngularVelocityState::new(skel);
    let mut restored_spring = SpringRigState::new(&spring_cfg);
    let mut restored_mm = MatcherState::new(&mm_cfg);
    let mut restored_traj = TrajectoryPredictorState::default();
    assert_zero_allocs("rollback", || {
        restored_pose.copy_from(&pose);
        assert_eq!(restored_pose.locals(), pose.locals());
        restored_pose
            .reset_to_rest(skel, Affine3A::IDENTITY)
            .unwrap();
        restored_pose.clone_from(&pose);
        restored_inert.copy_from(&inert_spring);
        assert_eq!(restored_inert, inert_spring);
        restored_inert.copy_from(&inert_dead);
        restored_ang.copy_from(&ang_state);
        restored_spring.copy_from(&spring_state);
        assert_eq!(restored_spring, spring_state);
        restored_pose.set_root(Affine3A::IDENTITY);
        restored_spring.compensate_rollback_shift(skel, &spring_cfg, &pose, &restored_pose, 0.8);
        assert_ne!(restored_spring.nodes, spring_state.nodes);
        assert!(restored_spring.try_copy_from(&spring_state));
        restored_mm.copy_from(&mm_state);
        assert_eq!(restored_mm, mm_state);
        restored_mm.reset();
        restored_traj.copy_from(&traj_state);
        assert_eq!(restored_traj, traj_state);
        restored_traj.reset();
    });
    assert_eq!(restored_pose.locals(), pose.locals());
    assert_eq!(restored_inert, inert_dead);
    assert_eq!(restored_ang, ang_state);
    assert_eq!(restored_spring, spring_state);
    assert_eq!(restored_mm, MatcherState::new(&mm_cfg));
    assert_eq!(restored_traj, TrajectoryPredictorState::default());
}

#[test]
fn moving_carrier_and_recorded_queries_allocate_nothing() {
    let mut world = PhysicsWorld::new();
    let (body, _) = world.insert(
        RigidBodyBuilder::kinematic_position_based(),
        ColliderBuilder::cuboid(2.0, 0.1, 2.0).translation(-RapierVector::Y * 0.1),
    );
    world.step();
    let id = RapierSpatialQuery::new(world.query_pipeline())
        .cast_ray(Vec3::Y, Vec3::NEG_Y, 2.0)
        .unwrap()
        .carrier_id
        .unwrap();
    for height in [0.1, 0.2] {
        world.bodies[body].set_next_kinematic_translation(RapierVector::Y * height);
        world.step();
        let query = RapierSpatialQuery::new(world.query_pipeline());
        let (ray, sphere, carrier) = assert_zero_allocs("moving platform", || {
            assert_eq!(body_handle_from_carrier_id(id), body);
            assert_eq!(carrier_id_for_body(body), id);
            (
                query.cast_ray(Vec3::Y, Vec3::NEG_Y, 2.0),
                query.cast_sphere(Vec3::Y, 0.1, Vec3::NEG_Y, 2.0),
                query.carrier_transform(id).unwrap(),
            )
        });
        assert_eq!(carrier.translation.y, height);
        assert_eq!(ray.unwrap().carrier_id, Some(id));
        let SphereCastResult::Hit(hit) = sphere else {
            panic!("expected sphere hit")
        };
        assert_eq!(hit.carrier_id, Some(id));
        assert!((hit.distance - (0.9 - height)).abs() < 1e-3);
        let recorded = RecordedSpatialQuery::new(vec![ray], vec![sphere], vec![(id, carrier)]);
        assert_zero_allocs("recorded replay", || {
            let cursor = recorded.cursor();
            assert_eq!(cursor.cast_ray(Vec3::Y, Vec3::NEG_Y, 2.0), ray);
            assert_eq!(cursor.cast_sphere(Vec3::Y, 0.1, Vec3::NEG_Y, 2.0), sphere);
            assert_eq!(cursor.carrier_transform(id), Some(carrier));
        });
    }
}

#[test]
fn penetrating_sphere_casts_allocate_nothing() {
    for (label, shape) in [
        (
            "Cuboid",
            ColliderBuilder::cuboid(2.0, 0.5, 2.0).translation(-RapierVector::Y * 0.5),
        ),
        (
            "Ball",
            ColliderBuilder::ball(1.0).translation(-RapierVector::Y),
        ),
        (
            "Capsule",
            ColliderBuilder::capsule_x(1.0, 0.5).translation(-RapierVector::Y * 0.5),
        ),
        (
            "HalfSpace",
            ColliderBuilder::new(SharedShape::halfspace(RapierVector::Y)),
        ),
    ] {
        let mut world = PhysicsWorld::new();
        world.insert_collider(shape, None);
        world.step();
        let query = RapierSpatialQuery::new(world.query_pipeline());
        for y in [-0.07, 0.07] {
            let result = assert_zero_allocs(label, || {
                query.cast_sphere(Vec3::Y * y, 0.08, Vec3::NEG_Y, 1.0)
            });
            let SphereCastResult::Hit(hit) = result else {
                panic!("missing overlap for {label}")
            };
            assert_eq!(hit.distance, 0.0);
            assert!(checked_length(hit.point) < 1e-6);
            assert_eq!(hit.normal, Vec3::Y);
        }
    }
}

#[test]
fn host_gather_skin_rebase_and_external_contacts_allocate_nothing() {
    use afterpose::{
        foot_ik::FootLockState, ik::apply_end_effector_rotation,
        spring_bone::ExternalSpringCollider,
    };
    let rig = Humanoid64::build();
    let sk = &rig.skeleton;
    let mut pose = Pose::from_rest(sk);
    let mut builder = SpringRigBuilder::new(sk);
    for mut chain in rig.hair_groups() {
        chain.collide_rods = true;
        builder.add_chain(chain);
    }
    let cfg = builder.build().unwrap();
    let mut state = SpringRigState::new(&cfg);
    let mut feet = FootPlantingState {
        foot_locks: [FootLockState {
            initialized: true,
            ..Default::default()
        }; 2],
        ..Default::default()
    };
    let mut predictor = TrajectoryPredictorState::default();
    let mut matrices = vec![Mat4::ZERO; sk.len()];
    let mut affines = vec![Affine3A::IDENTITY; sk.len()];
    let binds = vec![Affine3A::IDENTITY; sk.len()];
    let palette: Vec<_> = (0..sk.len())
        .rev()
        .map(|i| afterpose::BoneId(i as u16))
        .collect();
    let shapes = [
        ColliderShape::Sphere {
            offset: Vec3::ZERO,
            radius: 0.1,
            inside: false,
        },
        ColliderShape::Capsule {
            head: Vec3::Y,
            tail: Vec3::ZERO,
            radius: 0.05,
            inside: false,
        },
        ColliderShape::TaperedCapsule {
            head: Vec3::Y,
            tail: Vec3::ZERO,
            radius0: 0.05,
            radius1: 0.15,
        },
        ColliderShape::HalfSpacePlane {
            offset: Vec3::ZERO,
            normal: Vec3::Y,
        },
        ColliderShape::Obb {
            offset: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            half_extents: Vec3::splat(0.05),
        },
    ];
    let external = shapes.map(|shape| ExternalSpringCollider {
        shape,
        world_transform: sk.rest_models()[rig.head.index()],
    });
    let forces = ExternalForceInput {
        external_colliders: &external,
        ..Default::default()
    };
    let delta = Vec3::new(1., -2., 3.);
    let dt = cfg.substep().fixed_dt;
    assert_zero_allocs("host integration", || {
        pose.reset_from_fn(Affine3A::IDENTITY, |bone| sk.rest_local(bone));
        assert!(!pose.has_dirty_locals());
        assert!(pose.models_if_synced().is_none());
        pose.refresh_all_and_models(sk);
        for n in [2, sk.len()] {
            PosePipeline::new(sk, &mut pose, dt)
                .gather_with(Affine3A::IDENTITY, |bone| sk.rest_local(bone));
            assert!(apply_end_effector_rotation(
                sk,
                &mut pose,
                rig.l_hand,
                quat_from_axis_angle(Vec3::Y, 0.75),
                0.5
            ));
            pose.write_skin_affines_mapped(
                sk,
                Affine3A::IDENTITY,
                &palette[..n],
                &binds[..n],
                &mut affines[..n],
            )
            .unwrap();
            pose.set_root(Affine3A::IDENTITY);
            pose.write_skin_matrices_mapped(
                sk,
                Affine3A::IDENTITY,
                &palette[..n],
                &binds[..n],
                &mut matrices[..n],
            )
            .unwrap();
            step_spring_bones(
                sk,
                &mut pose,
                &cfg,
                &mut state,
                &forces,
                dt,
                &mut NoopDebugSink,
            );
            assert!(state.initialized);
            pose.shift_origin(delta);
            feet.shift_origin(delta);
            state.shift_origin(&cfg, delta);
            predictor.shift_origin(delta);
            state.shift_origin(&cfg, -delta);
        }
        assert_eq!(state.sim_ticks, 2);
        assert_eq!(predictor.position, 2. * delta);
        assert_eq!(feet.foot_locks[0].contact_pos, 2. * delta);
    });
}

#[test]
fn spring_joint_limit_collider_projection_allocates_nothing() {
    use afterpose::spring_bone::{ExternalSpringCollider, SpringChainConfig, SpringNodeConfig};
    use afterpose::{BoneId, SkeletonBuilder, Transform};

    let mut sb = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
    sb.add_bone(None, Transform::IDENTITY);
    let step = afterpose::math::vec3_normalize(Vec3::new(-0.29, -0.94, 0.13)) * 0.355;
    for i in 0..6usize {
        let offset = if i == 0 {
            Vec3::new(-0.31, 2.97, 0.25)
        } else {
            step
        };
        sb.add_bone(Some(i as u16), Transform::from_translation(offset));
    }
    let sk = sb.build().unwrap().0;
    let mut rb = SpringRigBuilder::new(&sk);
    rb.substep.max_angular_speed = None;
    let nodes: Vec<_> = (0..6usize)
        .map(|i| {
            let mut n = SpringNodeConfig::new(BoneId((i + 1) as u16), i.checked_sub(1), step);
            n.hit_radius = 0.285;
            n.gravity_accel = 9.81;
            n.limit = JointLimit::Cone {
                max_angle: Radians(core::f32::consts::FRAC_PI_2),
                local_frame: Quat::IDENTITY,
            };
            n
        })
        .collect();
    rb.add_chain(SpringChainConfig::new(nodes));
    let cfg = rb.build().unwrap();
    let mut state = SpringRigState::new(&cfg);
    let mut pose = Pose::from_rest(&sk);
    let torso = [ExternalSpringCollider {
        shape: ColliderShape::Sphere {
            offset: Vec3::ZERO,
            radius: 0.36,
            inside: false,
        },
        world_transform: Affine3A::from_translation(Vec3::new(-0.045, 2.56, 0.07)),
    }];
    let forces = ExternalForceInput {
        constant_wind: Vec3::new(-18.0, 0.0, 10.0),
        external_colliders: &torso,
        ..Default::default()
    };
    let dt = cfg.substep().fixed_dt;
    assert_zero_allocs("spring joint limit + collider projection", || {
        for _ in 0..8 {
            pose.reset_from_fn(Affine3A::IDENTITY, |b| sk.rest_local(b));
            step_spring_bones(
                &sk,
                &mut pose,
                &cfg,
                &mut state,
                &forces,
                dt,
                &mut NoopDebugSink,
            );
        }
    });
}

#[test]
fn primitive_sweeps_allocate_nothing_across_the_contact_boundary() {
    for (shape, height) in [
        (ColliderBuilder::capsule_y(1., 0.5), 1.5f32),
        (ColliderBuilder::ball(1.), 1.),
        (
            ColliderBuilder::new(SharedShape::halfspace(RapierVector::Y)),
            0.,
        ),
    ] {
        let mut world = PhysicsWorld::new();
        world.insert_collider(shape, None);
        world.step();
        let query = RapierSpatialQuery::new(world.query_pipeline());
        let tangent = height + 0.125;
        for y in [tangent.next_up(), tangent, tangent.next_down()] {
            assert_zero_allocs("near-contact sphere", || {
                let SphereCastResult::Hit(hit) =
                    query.cast_sphere(Vec3::Y * y, 0.125, Vec3::NEG_Y, 1.)
                else {
                    panic!()
                };
                assert_eq!(hit.distance, (y - tangent).max(0.));
                assert_eq!((hit.normal, hit.point), (Vec3::Y, Vec3::Y * height));
            });
        }
    }
}

#[test]
fn segmented_bvh_visits_all_candidates_without_allocating() {
    let mut world = PhysicsWorld::new();
    for i in 0..96 {
        world.insert_collider(
            ColliderBuilder::ball(0.25).translation(RapierVector::NEG_Y * i as f32),
            None,
        );
    }
    world.step();
    let visits = core::sync::atomic::AtomicUsize::new(0);
    let predicate = |_, _: &rapier3d::prelude::Collider| {
        visits.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        true
    };
    let mut pipeline = world.query_pipeline();
    pipeline.filter.predicate = Some(&predicate);
    let query = RapierSpatialQuery::new(pipeline);
    assert_zero_allocs("segmented BVH", || {
        let ray = query.cast_ray(Vec3::Y, Vec3::NEG_Y, 100.).unwrap();
        let SphereCastResult::Hit(sphere) = query.cast_sphere(Vec3::Y, 0.25, Vec3::NEG_Y, 100.)
        else {
            panic!()
        };
        assert_eq!((ray.distance, sphere.distance), (0.75, 0.5));
        assert_eq!(visits.load(core::sync::atomic::Ordering::Relaxed), 192);
    });
}

#[test]
fn cloned_empty_scratch_needs_no_growth_on_first_fabrik_solve() {
    let rig = Humanoid64::build();
    let tree = rig.arm_tree();
    let mut pose = Pose::from_rest(&rig.skeleton);
    let mut scratch = SolverScratch::with_capacity(64).clone();
    assert_zero_allocs("first cloned FABRIK", || {
        let result = apply_fabrik(
            &rig.skeleton,
            &mut pose,
            &tree.limbs[0].chain,
            Vec3::new(-0.5, 1.35, -0.3),
            &mut scratch,
        );
        assert!(result.iterations > 0 && result.final_distance.is_finite());
        assert!(pose.is_local_dirty(rig.l_upper_arm));
    });
}

#[test]
fn reseeding_active_transitions_replaces_pose_and_velocity_without_allocating() {
    let rig = Humanoid64::build();
    let sk = &rig.skeleton;
    let mut seed = sk.rest_locals().to_vec();
    seed[0].translation = Vec3::X;
    let mut vels = vec![JointVelocity::default(); sk.len()];
    vels[0].linear = Vec3::Y * 2.;
    let mut prior = vels.clone();
    prior[0].linear = Vec3::NEG_Z * 4.;
    for mode in [TransitionMode::Spring, TransitionMode::DeadBlend] {
        let config = InertializerConfig {
            mode,
            ..Default::default()
        };
        for velocities in [None, Some(vels.as_slice())] {
            let mut state = InertializerState::new(sk, mode);
            let mut out = sk.rest_locals().to_vec();
            state.seed_current_pose(sk.rest_locals(), Some(&prior));
            state.trigger_transition(&config, &out, None, None);
            state.update_locals(&config, &mut out, None, 1. / 60.);
            assert!(state.is_active() && out[0].translation.z < 0.);
            assert_zero_allocs("active reseed", || {
                state.seed_current_pose(&seed, velocities);
                assert!(!state.is_active());
                out.copy_from_slice(sk.rest_locals());
                state.trigger_transition(&config, &out, None, None);
                assert!(state.is_active());
                state.update_locals(&config, &mut out, None, 1. / 60.);
                assert!(state.is_active());
            });
            let p = out[0].translation;
            assert!(p.x > 0.9 && p.x < 1. && p.z == 0., "{mode:?} {p:?}");
            if velocities.is_some() {
                assert!(p.y > 0.01);
            } else {
                assert_eq!(p.y, 0.);
            }
        }
    }
}

#[test]
fn retarget_dirty_and_clean_64_bone_frames_with_and_without_limb_ik() {
    use afterpose::BoneId;
    use afterpose::retarget::*;
    let rig = Humanoid64::build();
    let skel = &rig.skeleton;
    let mut profile = HumanoidProfile::default();
    profile.set(HumanoidBone::Hips, rig.pelvis);
    let mut cfg = RetargetConfig {
        src_profile: profile,
        tgt_profile: profile,
        extra_pairs: (0..skel.len())
            .map(|i| BoneId(i as u16))
            .filter(|&id| id != rig.pelvis)
            .map(|id| BonePairConfig {
                src: id,
                tgt: id,
                translation: TranslationRetargetMode::None,
            })
            .collect(),
        ..Default::default()
    };
    for with_ik in [false, true] {
        if with_ik {
            cfg.ik_limbs.push(RetargetLimbIk {
                src_root: rig.l_upper_arm,
                src_mid: rig.l_forearm,
                src_tip: rig.l_hand,
                tgt_root: rig.l_upper_arm,
                tgt_mid: rig.l_forearm,
                tgt_tip: rig.l_hand,
                blend: 1.,
                goal_mode: LimbGoalMode::HipsRelativeScaled,
                soften: 0.8,
                soften_curve: SoftenCurve::Rational,
                pole_weight: 1.,
            });
        }
        let map = RetargetMap::build(skel, skel, &cfg).unwrap();
        let mut scratch = RetargetScratch::new(&map);
        let mut src = Pose::from_rest(skel);
        let mut dirty = Pose::from_rest(skel);
        let mut clean = Pose::from_rest(skel);
        src.set_local_rotation(skel, rig.l_forearm, quat_from_axis_angle(Vec3::Y, 0.4));
        assert_zero_allocs("retarget_pose", || {
            assert!(src.models_if_synced().is_none());
            retarget_pose(&map, &src, &mut dirty, &mut scratch).unwrap();
            src.refresh_all(skel);
            assert!(src.models_if_synced().is_some());
            retarget_pose(&map, &src, &mut clean, &mut scratch).unwrap();
        });
        assert_same_retarget(&dirty, &clean);
        assert_ne!(clean.locals(), skel.rest_locals());
    }
}

#[test]
fn retarget_four_limbs_across_proportions_allocates_nothing_from_first_frame() {
    use afterpose::retarget::{RetargetMap, RetargetScratch, retarget_pose};
    let src = retarget::humanoid(1., 1.);
    let tgt = retarget::humanoid(1.4, 1.6);
    let cfg = retarget::four_limbs();
    let map = RetargetMap::build(&src, &tgt, &cfg).unwrap();
    let mut scratch = RetargetScratch::new(&map);
    let mut input = Pose::from_rest(&src);
    let mut output = Pose::from_rest(&tgt);
    let mut clean = Pose::from_rest(&tgt);
    let wrist = cfg.ik_limbs[1].tgt_tip;
    let before = output.model_lazy(&tgt, wrist);
    assert_zero_allocs("four-limb retarget", || {
        for frame in 1..=60 {
            input.set_local_rotation(
                &src,
                cfg.ik_limbs[1].src_mid,
                quat_from_axis_angle(Vec3::X, frame as f32 * 0.01),
            );
            retarget_pose(&map, &input, &mut output, &mut scratch).unwrap();
            input.refresh_all(&src);
            retarget_pose(&map, &input, &mut clean, &mut scratch).unwrap();
            assert_same_retarget(&output, &clean);
        }
    });
    assert_ne!(
        output.model_if_synced(wrist).unwrap().translation,
        before.translation
    );
}

fn assert_same_retarget(dirty: &Pose, clean: &Pose) {
    assert_locals(dirty.locals());
    assert_eq!(dirty.locals(), clean.locals());
    let models = dirty.models_if_synced().unwrap();
    assert!(models.iter().all(|m| m.is_finite()));
    assert_eq!(models, clean.models_if_synced().unwrap());
}
