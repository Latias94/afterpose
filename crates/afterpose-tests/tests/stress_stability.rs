//! 10,000-frame adversarial stability stress test covering variable/extreme `dt`,
//! sudden teleports, non-uniform & negative mirror scales, 180-degree reversals,
//! moving/disappearing Rapier elevators, violent wind gusts, and finite/unit/length invariants.

#![forbid(unsafe_code)]

use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use afterpose::angular_limit::{
    AngularVelocityConfig, AngularVelocityState, step_angular_velocity_limit,
};
use afterpose::constraint::{
    ConstraintKind, NodeConstraint, NodeConstraintPlan, apply_node_constraints,
};
use afterpose::foot_ik::{FootPlantingConfig, FootPlantingState, LegConfig, step_foot_planting};
use afterpose::ik::{
    LookAtConfig, LookAtState, apply_aim_ik_chain, apply_ccd, apply_fabrik, apply_fabrik_tree,
    apply_look_at,
};
use afterpose::inertialize::{InertializerConfig, InertializerState, TransitionMode};
use afterpose::math::{
    abs, cos, quat_from_axis_angle, quat_length_sq, sin, try_invert_mat3a, vec3_length,
};
use afterpose::spring_bone::{
    ColliderShape, ExternalForceInput, ProceduralWindConfig, SimSpace, SpringChainConfig,
    SpringColliderConfig, SpringRigBuilder, SpringRigState, step_spring_bones,
};
use afterpose::{BoneAxis, CoordSystem, NoopDebugSink, Pose, Radians, SolverScratch};
use afterpose_motion_matching::{
    MatcherConfig, MatcherState, SearchQuery, SearchScratch, TrajectoryPoint,
    TrajectoryPredictorConfig, TrajectoryPredictorState, try_step_matcher,
};
use afterpose_rapier3d::RapierSpatialQuery;
use afterpose_tests::fixtures::{Humanoid64, build_synthetic_locomotion_db_27d};
use glam::{Affine3A, Mat4, Vec3};
use rapier3d::math::{Pose as RapierPose, Rotation as RapierRotation, Vector as RapierVector};
use rapier3d::prelude::{ColliderBuilder, PhysicsWorld, RigidBodyBuilder};

struct Xorshift64(u64);

impl Xorshift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

#[test]
fn ten_thousand_frame_adversarial_torture_never_produces_nan_or_explodes() {
    let rig = Humanoid64::build();
    // Each stage owns a continuous 10,000-frame history. The laterally linked
    // strands share one rig, independent of the world and head-space strands.
    let [linked, world, center] = rig.hair_groups();
    std::thread::scope(|scope| {
        let (tx, gameplay) = sync_channel(16);
        let (next, partial) = sync_channel(16);
        scope.spawn(|| generate_frames(&rig, tx));
        scope.spawn(|| {
            simulate_hair(&rig, [linked], gameplay, move |frame| {
                next.send(frame).unwrap()
            })
        });
        let inv_bind = vec![Affine3A::IDENTITY; rig.skeleton.len()];
        let mut skin = vec![Mat4::IDENTITY; rig.skeleton.len()];
        simulate_hair(&rig, [world, center], partial, |frame| {
            check_display_frame(&rig, frame, &inv_bind, &mut skin);
        });
    });
}

const FRAMES: usize = 10_000;

struct Frame {
    tick: usize,
    pose: Pose,
    dt: f32,
    max_scale: f32,
}

fn generate_frames(rig: &Humanoid64, tx: SyncSender<Frame>) {
    let (db, mut raw_query) = build_synthetic_locomotion_db_27d(rig, 2_000);
    let mut rng = Xorshift64(0xAFFE_CAFE_1234_5678);

    let mut pose = Pose::from_rest(&rig.skeleton);
    let mut locals = rig.skeleton.rest_locals().to_vec();
    let mut ik_scratch = SolverScratch::with_capacity(rig.skeleton.len());
    let mut mm_scratch = SearchScratch::new(db.schema());

    let mut inert_cfg = InertializerConfig {
        default_halflife: 0.12,
        ..Default::default()
    };
    let mut inert_state = InertializerState::new(&rig.skeleton, inert_cfg.mode);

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

    let tree = rig.arm_tree();
    let arm_cfg = &tree.limbs[0].chain;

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
        transition_duration: 0.2,
        weight: 1.0,
    };
    let mut look_state = LookAtState::default();

    let constraints = NodeConstraintPlan::build(
        &rig.skeleton,
        &[NodeConstraint {
            source: rig.l_hand,
            destination: rig.l_forearm_twist,
            kind: ConstraintKind::Roll { axis: Vec3::NEG_X },
            weight: 0.5,
        }],
    )
    .unwrap();

    let ang_cfg = AngularVelocityConfig {
        max_angular_velocity: 20.0,
        ..Default::default()
    };
    let mut ang_state = AngularVelocityState::new(&rig.skeleton);

    let traj_cfg = TrajectoryPredictorConfig {
        coord: CoordSystem::RH_Y_UP,
        position_halflife: 0.2,
        rotation_halflife: 0.15,
        horizons_sec: Box::new([0.33, 0.66, 1.0]),
    };
    let mut traj_state = TrajectoryPredictorState::default();
    let mut traj_pts = [TrajectoryPoint::default(); 3];
    let mm_cfg = MatcherConfig {
        search_interval_sec: 0.08,
        reselect_cooldown_frames: 12,
        continuing_pose_cost_bias: -0.05,
        ..Default::default()
    };
    let mut mm_state = MatcherState::new(&mm_cfg);

    let mut world = PhysicsWorld::new();
    let (elevator, _) = world.insert(
        RigidBodyBuilder::kinematic_position_based(),
        ColliderBuilder::cuboid(3.0, 0.1, 3.0).translation(RapierVector::new(0.0, -0.1, 0.0)),
    );
    world.step();

    let dt_schedule = [0.0f32, 1e-5, 1.0 / 144.0, 1.0 / 60.0, 1.0 / 30.0, 0.25, 1.5];
    let mut sim_time = 0.0f32;
    let mut root_pos = Vec3::ZERO;
    let mut root_yaw = 0.0f32;

    let mut advances = 0;
    let mut hits = [0; 2];
    let mut locks = [0; 2];
    let mut cliff_releases = [0; 2];
    let mut reached = [0; 3];
    for tick in 0..FRAMES {
        let dt = dt_schedule[(rng.next_u64() as usize) % dt_schedule.len()];
        sim_time += dt;

        // Adversarial teleports, instant 180-deg flips, and non-uniform/mirror scales.
        if tick % 333 == 0 {
            root_pos += Vec3::new(
                rng.range(-50.0, 50.0),
                rng.range(-5.0, 5.0),
                rng.range(-50.0, 50.0),
            );
            root_yaw += core::f32::consts::PI;
        } else {
            root_pos += Vec3::new(rng.range(-0.08, 0.08), 0.0, rng.range(-0.08, 0.08));
            root_yaw += rng.range(-0.25, 0.25);
        }
        let scale = match (tick / 500) % 4 {
            0 => Vec3::ONE,
            1 => Vec3::new(-1.0, 1.0, 1.0),   // mirror X
            2 => Vec3::new(0.65, 1.35, 0.85), // non-uniform
            _ => Vec3::new(-1.2, 0.9, 1.15),  // mirrored + non-uniform
        };
        let root = Affine3A::from_scale_rotation_translation(
            scale,
            quat_from_axis_angle(Vec3::Y, root_yaw),
            root_pos,
        );

        // Move and tilt elevator beneath character (or drop away periodically for cliff-miss stress).
        let cliff = (tick / 200) % 5 == 4;
        let elev_y = if cliff {
            root_pos.y - 25.0 // sudden cliff drop
        } else {
            root_pos.y + 0.15 * sin(sim_time * 1.7)
        };
        let elev_rot = quat_from_axis_angle(Vec3::Z, 0.45 * cos(sim_time * 1.1));
        world.bodies[elevator].set_next_kinematic_position(RapierPose::from_parts(
            RapierVector::new(root_pos.x, elev_y, root_pos.z),
            RapierRotation::from_array(elev_rot.to_array()),
        ));
        world.step();
        let query = RapierSpatialQuery::new(world.query_pipeline());

        // Advance Motion Matching + Trajectory Predictor.
        let goal_vel = Vec3::new(rng.range(-5.0, 5.0), 0.0, rng.range(-5.0, 5.0));
        let goal_facing = quat_from_axis_angle(
            Vec3::Y,
            rng.range(-core::f32::consts::PI, core::f32::consts::PI),
        );
        traj_state.advance(&traj_cfg, goal_vel, goal_facing, dt);
        traj_state.predict_into(&traj_cfg, goal_vel, goal_facing, &mut traj_pts);
        for (h, pt) in traj_pts.iter().enumerate() {
            let (p2, d2) = pt.root_local(&traj_state, traj_cfg.coord);
            assert!(p2[0].is_finite() && p2[1].is_finite());
            assert!(d2[0].is_finite() && d2[1].is_finite());
            raw_query[15 + h * 2] = p2[0];
            raw_query[16 + h * 2] = p2[1];
            raw_query[21 + h * 2] = d2[0];
            raw_query[22 + h * 2] = d2[1];
        }
        let previous = mm_state.current_frame();
        try_step_matcher(
            &db,
            &mm_cfg,
            &mut mm_state,
            &SearchQuery::new(&raw_query),
            dt,
            &mut mm_scratch,
        )
        .unwrap();
        let current = mm_state.current_frame().unwrap();
        advances += usize::from(previous.is_some_and(|old| old != current));

        // Pose update + violent inertialization cuts.
        rig.sample_walk_locals(
            sim_time + if tick % 37 == 0 { 1.7 } else { 0.0 },
            &mut locals,
        );
        if tick % 37 == 0 {
            inert_cfg.mode = if tick % 74 == 0 {
                TransitionMode::Spring
            } else {
                TransitionMode::DeadBlend
            };
            inert_state.trigger_transition(&inert_cfg, &locals, None, None);
            assert!(tick == 0 || inert_state.is_active());
        }
        pose.reset_from_locals(root, &locals).unwrap();
        inert_state.update(&inert_cfg, &mut pose, None, dt);
        pose.refresh_all(&rig.skeleton);

        // Foot-Planting on live moving/tilting/cliff Rapier elevator.
        let contacts = [
            if tick % 3 == 0 {
                None
            } else {
                Some(tick % 17 < 12)
            },
            if tick % 5 == 0 {
                None
            } else {
                Some(tick % 19 < 11)
            },
        ];
        let previous = foot_state.foot_locks;
        let plan = step_foot_planting(
            &rig.skeleton,
            &mut pose,
            &foot_cfg,
            &mut foot_state,
            &query,
            contacts,
            dt,
            &mut NoopDebugSink,
        );

        for (i, leg) in plan.legs.iter().enumerate() {
            hits[i] += usize::from(leg.hit);
            locks[i] += usize::from(leg.locked && !previous[i].locked);
            if cliff {
                assert!(!leg.hit && !leg.locked, "stale support at {tick}");
                cliff_releases[i] += usize::from(previous[i].locked);
            }
        }

        // Mix dual-arm tree solves with single-arm FABRIK and CCD at extreme targets.
        let arm_target = root_pos
            + Vec3::new(
                rng.range(-4.0, 4.0),
                rng.range(-1.0, 4.0),
                rng.range(-4.0, 4.0),
            );
        // Include reachable targets as well as extreme ones. Preserve the random stream.
        let nearby = tick % 100 < 3;
        if tick % 10 == 0 {
            let targets = if nearby {
                [rig.l_hand, rig.r_hand].map(|id| {
                    Vec3::from(pose.model_lazy(&rig.skeleton, id).translation) + Vec3::Y * 0.04
                })
            } else {
                [arm_target, 2.0 * root_pos - arm_target]
            };
            let result =
                apply_fabrik_tree(&rig.skeleton, &mut pose, &tree, &targets, &mut ik_scratch);
            assert!(
                result.max_distance.is_finite(),
                "invalid tree solve at {tick}"
            );
            reached[2] += usize::from(result.reached);
        } else {
            let target = if nearby {
                Vec3::from(pose.model_lazy(&rig.skeleton, rig.l_hand).translation) + Vec3::Y * 0.005
            } else {
                arm_target
            };
            let solve = if tick % 2 == 0 {
                apply_fabrik
            } else {
                apply_ccd
            };
            let result = solve(&rig.skeleton, &mut pose, arm_cfg, target, &mut ik_scratch);
            assert!(
                result.final_distance.is_finite(),
                "invalid chain solve at {tick}"
            );
            reached[tick % 2] += usize::from(result.reached && result.iterations > 0);
        }

        // Look-At sweeping violently around behind-head meridian.
        let look_target = root_pos
            + Vec3::new(
                sin(sim_time * 3.1) * 3.0,
                1.6 + cos(sim_time * 2.3),
                cos(sim_time * 3.1) * 3.0,
            );
        let (joints, aim) = rig.aim(look_target);
        assert!(
            apply_aim_ik_chain(&rig.skeleton, &mut pose, &joints, &aim),
            "aim failed at {tick}"
        );
        assert!(apply_look_at(
            &rig.skeleton,
            &mut pose,
            &look_cfg,
            &mut look_state,
            look_target,
            dt,
        ));
        apply_node_constraints(&rig.skeleton, &mut pose, &constraints);
        step_angular_velocity_limit(&rig.skeleton, &mut pose, &ang_cfg, &mut ang_state, dt);
        tx.send(Frame {
            tick,
            pose: pose.clone(),
            dt,
            max_scale: scale.abs().max_element(),
        })
        .unwrap();
    }
    assert!(advances > FRAMES / 3, "matcher advances: {advances}");
    assert!(hits.iter().all(|&n| n > FRAMES / 4), "hits: {hits:?}");
    assert!(
        locks.iter().all(|&n| n > 100),
        "lock transitions: {locks:?}"
    );
    assert!(
        cliff_releases.iter().all(|&n| n > 0),
        "cliff releases: {cliff_releases:?}"
    );
    assert!(
        reached.iter().all(|&n| n > 0),
        "FABRIK, CCD, tree successes: {reached:?}"
    );
}

fn simulate_hair(
    rig: &Humanoid64,
    chains: impl IntoIterator<Item = SpringChainConfig>,
    rx: Receiver<Frame>,
    mut output: impl FnMut(Frame),
) {
    let mut sb = SpringRigBuilder::new(&rig.skeleton);
    let head_col = sb.add_collider(SpringColliderConfig {
        bone: rig.head,
        shape: ColliderShape::Sphere {
            offset: Vec3::ZERO,
            radius: 0.11,
            inside: false,
        },
    });
    let inside = sb.add_collider(SpringColliderConfig {
        bone: rig.head,
        shape: ColliderShape::Sphere {
            offset: Vec3::ZERO,
            radius: 0.42,
            inside: true,
        },
    });
    for mut chain in chains {
        chain.collider_indices = Some(if chain.sim_space == SimSpace::World {
            Box::new([head_col, inside])
        } else {
            Box::new([head_col])
        });
        sb.add_chain(chain);
    }
    let spring_cfg = sb.build().unwrap();
    let mut spring_state = SpringRigState::new(&spring_cfg);

    let wind = ProceduralWindConfig {
        base_direction: Vec3::new(1.0, 0.2, -0.5),
        constant_force: 6.0,
        sway_force: 8.0,
        sway_period: 0.8,
        ripple_force: 4.0,
        ripple_period: 0.3,
        tip_phase_delay: 0.12,
        strength_cycle_min: 0.0,
        strength_cycle_max: 2.5,
        strength_cycle_period: 1.5,
        random_force: 5.0,
        random_period: 0.2,
        direction_cone_half_angle: Radians::from_degrees(45.0),
        seed: 99,
    };
    for tick in 0..FRAMES {
        let mut frame = rx.recv().unwrap();
        assert_eq!(frame.tick, tick);
        let previous_ticks = spring_state.sim_ticks;
        step_spring_bones(
            &rig.skeleton,
            &mut frame.pose,
            &spring_cfg,
            &mut spring_state,
            &ExternalForceInput {
                procedural_wind: Some(&wind),
                ..Default::default()
            },
            frame.dt,
            &mut NoopDebugSink,
        );
        assert!(
            spring_state
                .nodes
                .iter()
                .all(|n| n.curr_pos.is_finite() && n.prev_pos.is_finite()),
            "non-finite particle at {tick}"
        );
        assert!(spring_state.initialized, "spring reset at {tick}");
        assert_eq!(spring_state.prev_frame_root, frame.pose.root());
        assert!(
            spring_state.sim_ticks
                >= previous_ticks + u64::from(frame.dt >= spring_cfg.substep().fixed_dt)
        );
        // Every local scale in this fixture is one. Remove the sampled root scale
        // and shear before comparing particle distances, including dummy tips.
        let unscale = try_invert_mat3a(spring_state.prev_root.matrix3).unwrap();
        let mut states = &spring_state.nodes[..];
        for (chain, space) in spring_cfg
            .chains()
            .iter()
            .zip(&spring_state.prev_center_models)
        {
            let (nodes, rest) = states.split_at(chain.nodes.len());
            states = rest;
            for (node, sample) in chain.nodes.iter().zip(nodes) {
                if let Some(parent) = node.parent_node {
                    let segment = sample.curr_pos - nodes[parent].curr_pos;
                    let length = vec3_length(unscale * space.transform_vector3(segment));
                    let expected = vec3_length(node.local_child_offset);
                    assert!(
                        abs(length - expected) < 0.001,
                        "segment at {tick} {:?}: {length} vs {expected}",
                        node.bone
                    );
                }
            }
        }
        output(frame);
    }
    assert!(spring_state.sim_ticks > 0);
}

fn check_display_frame(rig: &Humanoid64, frame: Frame, inv_bind: &[Affine3A], skin: &mut [Mat4]) {
    let Frame {
        mut pose,
        tick,
        max_scale,
        ..
    } = frame;
    // Finalization can hide invalid solver output by repairing the quaternion.
    for (i, t) in pose.locals().iter().enumerate() {
        assert!(
            t.is_finite(),
            "non-finite local transform at tick {tick} bone {i}: {t:?}"
        );
        let len_sq = quat_length_sq(t.rotation);
        assert!(
            abs(len_sq - 1.0) < 1e-3,
            "non-unit rotation at tick {tick} bone {i}: len_sq={len_sq}"
        );
    }
    pose.finalize_rotations(&rig.skeleton);
    pose.write_skin_matrices(&rig.skeleton, inv_bind, skin)
        .unwrap();
    for (i, m) in skin.iter().enumerate() {
        assert!(
            m.is_finite(),
            "non-finite skin matrix at tick {tick} bone {i}"
        );
    }
    // Spring bone root-to-tip distance must never explode relative to rig scale!
    let head_pos = Vec3::from(pose.model_lazy(&rig.skeleton, rig.head).translation);
    for &bone in rig.hair_chains.iter().flatten() {
        let pos = Vec3::from(pose.model_lazy(&rig.skeleton, bone).translation);
        assert!(
            pos.is_finite() && vec3_length(pos - head_pos) < 1.5 * max_scale,
            "spring explosion at tick {tick}, bone {bone:?}: {pos:?}"
        );
    }
}
