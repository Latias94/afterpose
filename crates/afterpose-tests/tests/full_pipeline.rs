//! End-to-end 7-stage pipeline integration, full rollback replay, and deterministic golden tests.

#![forbid(unsafe_code)]

#[path = "full_pipeline/retarget.rs"]
mod retarget;

use afterpose::angular_limit::{
    AngularVelocityConfig, AngularVelocityState, step_angular_velocity_limit,
};
use afterpose::constraint::{
    ConstraintKind, NodeConstraint, NodeConstraintPlan, apply_node_constraints,
};
use afterpose::foot_ik::{
    FootPlantingConfig, FootPlantingState, LegConfig, apply_foot_planting_pelvis,
    probe_foot_planting, solve_foot_planting_legs,
};
use afterpose::ik::{
    ChainIkConfig, ChainIkInitMode, ChainIkJointConfig, FullBodyPrePullParams, LimbEffector,
    LookAtConfig, LookAtState, apply_ccd, apply_fabrik, apply_look_at,
    apply_pelvis_pre_pull_and_slope_bend,
};
use afterpose::inertialize::{InertializerConfig, InertializerState, TransitionMode};
use afterpose::math::{quat_from_axis_angle, sin, vec3_length};
use afterpose::pipeline::PosePipeline;
use afterpose::spring_bone::{
    ColliderShape, ExternalForceInput, SpringChainConfig, SpringColliderConfig, SpringNodeConfig,
    SpringRigBuilder, SpringRigConfig, SpringRigState, step_spring_bones,
};
use afterpose::{
    BoneAxis, BoneDirection, BoneId, CoordSystem, JointLimit, NoopDebugSink, Pose, Radians,
    Skeleton, SkeletonBuilder, SolverScratch, SpatialQuery, Transform,
};
use afterpose_motion_matching::{
    FeatureChannel, FeatureChannelKind, FeatureSchema, FramePoseStore, MatcherConfig, MatcherState,
    MotionDatabase, MotionDatabaseBuilder, SearchQuery, SearchScratch, TrajectoryPoint,
    TrajectoryPredictorConfig, TrajectoryPredictorState, step_matcher,
};
use afterpose_rapier3d::RapierSpatialQuery;
use glam::{Affine3A, Mat4, Quat, Vec3};
use rapier3d::math::{Pose as RapierPose, Rotation as RapierRotation, Vector as RapierVector};
use rapier3d::prelude::{ColliderBuilder, PhysicsWorld, RigidBodyBuilder, RigidBodyHandle};

struct HumanoidRig {
    skeleton: Skeleton,
    pelvis: BoneId,
    l_hip: BoneId,
    l_knee: BoneId,
    l_ankle: BoneId,
    l_toe: BoneId,
    r_hip: BoneId,
    r_knee: BoneId,
    r_ankle: BoneId,
    r_toe: BoneId,
    spine: BoneId,
    head: BoneId,
    l_upper_arm: BoneId,
    l_forearm: BoneId,
    l_forearm_twist: BoneId,
    l_hand: BoneId,
    r_upper_arm: BoneId,
    r_forearm: BoneId,
    r_hand: BoneId,
    hair_0: BoneId,
    hair_1: BoneId,
    hair_2: BoneId,
}

fn build_humanoid() -> HumanoidRig {
    let mut b = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
    let root = b.add_bone(None, Transform::IDENTITY);
    let pelvis = b.add_bone(
        Some(root),
        Transform::from_translation(Vec3::new(0.0, 0.96, 0.0)),
    );

    let l_hip = b.add_bone(
        Some(pelvis),
        Transform::from_translation(Vec3::new(-0.13, 0.0, 0.0)),
    );
    let l_knee = b.add_bone(
        Some(l_hip),
        Transform::from_translation(Vec3::new(0.0, -0.44, -0.05)),
    );
    let l_ankle = b.add_bone(
        Some(l_knee),
        Transform::from_translation(Vec3::new(0.0, -0.44, 0.05)),
    );
    let l_toe = b.add_bone(
        Some(l_ankle),
        Transform::from_translation(Vec3::new(0.0, -0.04, -0.14)),
    );

    let r_hip = b.add_bone(
        Some(pelvis),
        Transform::from_translation(Vec3::new(0.13, 0.0, 0.0)),
    );
    let r_knee = b.add_bone(
        Some(r_hip),
        Transform::from_translation(Vec3::new(0.0, -0.44, -0.05)),
    );
    let r_ankle = b.add_bone(
        Some(r_knee),
        Transform::from_translation(Vec3::new(0.0, -0.44, 0.05)),
    );
    let r_toe = b.add_bone(
        Some(r_ankle),
        Transform::from_translation(Vec3::new(0.0, -0.04, -0.14)),
    );

    let spine = b.add_bone(
        Some(pelvis),
        Transform::from_translation(Vec3::new(0.0, 0.22, 0.0)),
    );
    let chest = b.add_bone(
        Some(spine),
        Transform::from_translation(Vec3::new(0.0, 0.26, 0.0)),
    );
    let head = b.add_bone(
        Some(chest),
        Transform::from_translation(Vec3::new(0.0, 0.24, 0.0)),
    );

    let l_upper_arm = b.add_bone(
        Some(chest),
        Transform::from_translation(Vec3::new(-0.20, 0.14, 0.0)),
    );
    let l_forearm = b.add_bone(
        Some(l_upper_arm),
        Transform::from_translation(Vec3::new(-0.28, 0.0, 0.0)),
    );
    let l_forearm_twist = b.add_bone(
        Some(l_forearm),
        Transform::from_translation(Vec3::new(-0.14, 0.0, 0.0)),
    );
    let l_hand = b.add_bone(
        Some(l_forearm),
        Transform::from_translation(Vec3::new(-0.26, 0.0, 0.0)),
    );

    let r_upper_arm = b.add_bone(
        Some(chest),
        Transform::from_translation(Vec3::new(0.20, 0.14, 0.0)),
    );
    let r_forearm = b.add_bone(
        Some(r_upper_arm),
        Transform::from_translation(Vec3::new(0.28, 0.0, 0.0)),
    );
    let r_hand = b.add_bone(
        Some(r_forearm),
        Transform::from_translation(Vec3::new(0.26, 0.0, 0.0)),
    );

    let hair_0 = b.add_bone(
        Some(head),
        Transform::from_translation(Vec3::new(0.0, 0.08, 0.12)),
    );
    let hair_1 = b.add_bone(
        Some(hair_0),
        Transform::from_translation(Vec3::new(0.0, -0.14, 0.06)),
    );
    let hair_2 = b.add_bone(
        Some(hair_1),
        Transform::from_translation(Vec3::new(0.0, -0.14, 0.04)),
    );

    let (skeleton, remap) = b.build().expect("valid humanoid skeleton");
    let map = |idx: u16| remap.old_to_new[idx as usize];
    HumanoidRig {
        skeleton,
        pelvis: map(pelvis),
        l_hip: map(l_hip),
        l_knee: map(l_knee),
        l_ankle: map(l_ankle),
        l_toe: map(l_toe),
        r_hip: map(r_hip),
        r_knee: map(r_knee),
        r_ankle: map(r_ankle),
        r_toe: map(r_toe),
        spine: map(spine),
        head: map(head),
        l_upper_arm: map(l_upper_arm),
        l_forearm: map(l_forearm),
        l_forearm_twist: map(l_forearm_twist),
        l_hand: map(l_hand),
        r_upper_arm: map(r_upper_arm),
        r_forearm: map(r_forearm),
        r_hand: map(r_hand),
        hair_0: map(hair_0),
        hair_1: map(hair_1),
        hair_2: map(hair_2),
    }
}

fn build_locomotion_db(rig: &HumanoidRig) -> MotionDatabase {
    let schema = FeatureSchema::new([
        FeatureChannel {
            name_id: 1,
            kind: FeatureChannelKind::TrajectoryPosition { horizon_sec: 0.3 },
            weight: 1.0,
        },
        FeatureChannel {
            name_id: 2,
            kind: FeatureChannelKind::TrajectoryDirection { horizon_sec: 0.3 },
            weight: 0.75,
        },
    ])
    .expect("valid schema");

    let mut builder = MotionDatabaseBuilder::new(schema);
    let mut transforms = Vec::new();
    let mut contacts = Vec::new();

    for clip in 0..2 {
        let frames = 40;
        let mut features = Vec::with_capacity(frames * 4);
        for f in 0..frames {
            let phase = (f as f32) / (frames as f32) * core::f32::consts::TAU;
            let speed = if clip == 0 { 0.0 } else { 1.4 };
            features.extend_from_slice(&[0.0, speed * 0.3, 0.0, 1.0]);

            let mut locals = rig.skeleton.rest_locals().to_vec();
            let stride = if clip == 0 { 0.02 } else { 0.28 };
            locals[rig.l_hip.index()].rotation = quat_from_axis_angle(Vec3::X, stride * sin(phase));
            locals[rig.r_hip.index()].rotation =
                quat_from_axis_angle(Vec3::X, -stride * sin(phase));
            locals[rig.spine.index()].rotation = quat_from_axis_angle(Vec3::Y, 0.08 * sin(phase));
            transforms.extend_from_slice(&locals);
            contacts.push(if sin(phase) >= 0.0 { 0b01 } else { 0b10 });
        }
        builder
            .add_clip(60.0, true, &features, &[])
            .expect("valid clip");
    }

    builder
        .with_pose_store(FramePoseStore {
            bone_count: rig.skeleton.len(),
            transforms: transforms.into_boxed_slice(),
            velocities: None,
            contacts: Some(contacts.into_boxed_slice()),
        })
        .build()
        .expect("valid motion db")
}

struct PipelineBundle {
    foot_cfg: FootPlantingConfig,
    look_cfg: LookAtConfig,
    l_arm_fabrik: ChainIkConfig,
    r_arm_ccd: ChainIkConfig,
    constraints: NodeConstraintPlan,
    spring_cfg: SpringRigConfig,
    inert_cfg: InertializerConfig,
    ang_cfg: AngularVelocityConfig,
    traj_cfg: TrajectoryPredictorConfig,
    matcher_cfg: MatcherConfig,
}

fn build_bundle(rig: &HumanoidRig) -> PipelineBundle {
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

    let l_arm_fabrik = ChainIkConfig {
        joints: Box::new([
            ChainIkJointConfig {
                bone: rig.l_upper_arm,
                limit: JointLimit::Cone {
                    max_angle: Radians::from_degrees(85.0),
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
        max_iterations: 8,
        tolerance: 1e-3,
        max_angular_delta: None,
        init_mode: ChainIkInitMode::Deterministic,
    };

    let r_arm_ccd = ChainIkConfig {
        joints: Box::new([
            ChainIkJointConfig {
                bone: rig.r_upper_arm,
                limit: JointLimit::Cone {
                    max_angle: Radians::from_degrees(85.0),
                    local_frame: Quat::IDENTITY,
                },
                weight: 1.0,
            },
            ChainIkJointConfig {
                bone: rig.r_forearm,
                limit: JointLimit::Hinge {
                    min_angle: Radians::from_degrees(-5.0),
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
        extend_end_bone: Some((BoneDirection::FromParent, 0.08)),
        max_iterations: 8,
        tolerance: 1e-3,
        max_angular_delta: None,
        init_mode: ChainIkInitMode::Deterministic,
    };

    let constraints = NodeConstraintPlan::build(
        &rig.skeleton,
        &[NodeConstraint {
            source: rig.l_hand,
            destination: rig.l_forearm_twist,
            kind: ConstraintKind::Roll { axis: Vec3::NEG_X },
            weight: 0.5,
        }],
    )
    .expect("valid node constraints");

    let mut sb = SpringRigBuilder::new(&rig.skeleton);
    let head_col = sb.add_collider(SpringColliderConfig {
        bone: rig.head,
        shape: ColliderShape::Sphere {
            offset: Vec3::ZERO,
            radius: 0.11,
            inside: false,
        },
    });
    let mut chain = SpringChainConfig::new([
        SpringNodeConfig::new(rig.hair_0, None, Vec3::new(0.0, -0.14, 0.06)),
        SpringNodeConfig::new(rig.hair_1, Some(0), Vec3::new(0.0, -0.14, 0.04)),
        SpringNodeConfig::new(rig.hair_2, Some(1), Vec3::NEG_Y),
    ]);
    chain.dummy_tip_length = 0.12;
    chain.collider_indices = Some(Box::new([head_col]));
    sb.add_chain(chain);
    let spring_cfg = sb.build().expect("valid spring rig");

    PipelineBundle {
        foot_cfg,
        look_cfg,
        l_arm_fabrik,
        r_arm_ccd,
        constraints,
        spring_cfg,
        inert_cfg: InertializerConfig {
            mode: TransitionMode::Spring,
            default_halflife: 0.12,
            ..Default::default()
        },
        ang_cfg: AngularVelocityConfig {
            max_angular_velocity: 18.0,
            bones: Box::new([rig.hair_0, rig.hair_1, rig.hair_2]),
            exclude: true,
        },
        traj_cfg: TrajectoryPredictorConfig {
            coord: CoordSystem::RH_Y_UP,
            position_halflife: 0.25,
            rotation_halflife: 0.20,
            horizons_sec: Box::new([0.3]),
        },
        matcher_cfg: MatcherConfig {
            search_interval_sec: 0.1,
            min_jump_sec: 0.05,
            ignore_clip_end_sec: 0.0,
            continuing_pose_cost_bias: -0.05,
            reselect_cooldown_frames: 8,
            reselect_penalty: 0.25,
        },
    }
}

struct WorldElevator {
    world: PhysicsWorld,
    elevator: RigidBodyHandle,
}

impl WorldElevator {
    fn new() -> Self {
        let mut world = PhysicsWorld::new();
        let (elevator, _) = world.insert(
            RigidBodyBuilder::kinematic_position_based(),
            ColliderBuilder::cuboid(4.0, 0.1, 4.0).translation(RapierVector::new(0.0, -0.1, 0.0)),
        );
        world.step();
        Self { world, elevator }
    }

    fn step_to(&mut self, tick: usize) {
        let t = tick as f32 / 60.0;
        let y = 0.08 * t;
        let tilt = 0.18 * sin(t * 1.5);
        let rot = quat_from_axis_angle(Vec3::Z, tilt);
        self.world.bodies[self.elevator].set_next_kinematic_position(RapierPose::from_parts(
            RapierVector::new(0.0, y, 0.0),
            RapierRotation::from_array(rot.to_array()),
        ));
        self.world.step();
    }

    fn query(&self) -> RapierSpatialQuery<'_> {
        RapierSpatialQuery::new(self.world.query_pipeline())
    }
}

#[derive(Clone)]
struct FrameState {
    traj: TrajectoryPredictorState,
    matcher: MatcherState,
    inert: InertializerState,
    foot: FootPlantingState,
    look: LookAtState,
    spring: SpringRigState,
    ang: AngularVelocityState,
    pose: Pose,
}

#[derive(Clone, Copy, PartialEq)]
enum Stance {
    Steady,
    FromClip,
}

#[derive(Clone, Copy, PartialEq)]
enum Branch {
    Canonical,
    Predicted,
    Replay,
}

#[allow(clippy::too_many_arguments, clippy::collapsible_if)] // Nested if keeps Rust 1.89 MSRV compatibility.
fn step_full_frame<Q: SpatialQuery>(
    tick: usize,
    branch: Branch,
    stance: Stance,
    rig: &HumanoidRig,
    db: &MotionDatabase,
    bundle: &PipelineBundle,
    state: &mut FrameState,
    search_scratch: &mut SearchScratch,
    ik_scratch: &mut SolverScratch,
    query: &Q,
    inv_bind: &[Affine3A],
    skin_out: &mut [Mat4],
) -> (bool, Option<Pose>) {
    let FrameState {
        traj: traj_state,
        matcher: matcher_state,
        inert: inert_state,
        foot: foot_state,
        look: look_state,
        spring: spring_state,
        ang: ang_state,
        pose,
    } = state;
    let dt = 1.0 / 60.0;
    let t = tick as f32 * dt;
    let goal_vel = if branch == Branch::Predicted {
        Vec3::X
    } else if tick < 25 {
        Vec3::ZERO
    } else {
        Vec3::new(0.0, 0.0, -1.4)
    };
    traj_state.advance(&bundle.traj_cfg, goal_vel, Quat::IDENTITY, dt);
    let mut pt = [TrajectoryPoint::default(); 1];
    traj_state.predict_into(&bundle.traj_cfg, goal_vel, Quat::IDENTITY, &mut pt);
    let (pos2, dir2) = pt[0].root_local(traj_state, bundle.traj_cfg.coord);
    let raw_query = [pos2[0], pos2[1], dir2[0], dir2[1]];

    let mut entered_walk = false;
    if let Some(ev) = step_matcher(
        db,
        &bundle.matcher_cfg,
        matcher_state,
        &SearchQuery::new(&raw_query),
        dt,
        search_scratch,
    ) {
        if ev.transitioned {
            entered_walk = matcher_state.current_clip() == Some(1);
            let next_locals = db.pose_store().unwrap().pose(ev.frame).unwrap();
            inert_state.trigger_transition(&bundle.inert_cfg, next_locals, None, None);
        }
    }
    let frame = matcher_state.current_frame().unwrap_or(0);
    let src_locals = db.pose_store().unwrap().pose(frame).unwrap();
    let x = if branch == Branch::Predicted {
        (tick - 19) as f32 * 0.01
    } else {
        0.0
    };
    let root = Affine3A::from_translation(Vec3::new(x, 0.08 * t, 0.0));

    let mut pipe = PosePipeline::new(&rig.skeleton, pose, dt);
    pipe.gather(root, src_locals).unwrap();
    pipe.stage(|_, p, dt| inert_state.update(&bundle.inert_cfg, p, None, dt));
    pipe.refresh_models();

    let contacts = match stance {
        Stance::Steady => [Some(true); 2],
        Stance::FromClip => {
            let bits = db.pose_store().unwrap().contacts(frame).unwrap();
            [1, 2].map(|mask| Some(bits & mask != 0))
        }
    };
    let plan = pipe.stage(|s, p, dt| {
        probe_foot_planting(
            s,
            p,
            &bundle.foot_cfg,
            foot_state,
            query,
            contacts,
            dt,
            &mut NoopDebugSink,
        )
    });
    pipe.stage(|s, p, _| {
        apply_foot_planting_pelvis(s, p, &bundle.foot_cfg, &plan);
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
        solve_foot_planting_legs(s, p, &bundle.foot_cfg, &plan, &mut NoopDebugSink);
    });
    pipe.stage(|s, p, _| {
        let l_target = Vec3::new(-0.42, 1.35 + 0.08 * t, -0.35);
        let r_target = Vec3::new(0.42, 1.38 + 0.08 * t, -0.32);
        apply_fabrik(s, p, &bundle.l_arm_fabrik, l_target, ik_scratch);
        apply_ccd(s, p, &bundle.r_arm_ccd, r_target, ik_scratch);
    });
    pipe.stage(|s, p, dt| {
        apply_look_at(
            s,
            p,
            &bundle.look_cfg,
            look_state,
            Vec3::new(0.5 * sin(t * 2.0), 1.65 + 0.08 * t, -2.0),
            dt,
        );
        apply_node_constraints(s, p, &bundle.constraints);
    });
    pipe.stage(|s, p, dt| {
        step_angular_velocity_limit(s, p, &bundle.ang_cfg, ang_state, dt);
    });
    // Keep a reference at the gameplay boundary, including the bones that
    // the display-only spring pass is about to overwrite.
    let gameplay = (branch == Branch::Canonical).then(|| {
        pipe.stage(|s, p, _| {
            let mut snapshot = p.clone();
            snapshot.finalize_rotations(s);
            snapshot.refresh_all(s);
            snapshot
        })
    });
    if branch != Branch::Replay {
        pipe.stage(|s, p, dt| {
            step_spring_bones(
                s,
                p,
                &bundle.spring_cfg,
                spring_state,
                &ExternalForceInput {
                    constant_wind: Vec3::new(0.4, 0.0, 0.2),
                    ..Default::default()
                },
                dt,
                &mut NoopDebugSink,
            );
        });
    }
    let out_pose = pipe.finish();
    out_pose
        .write_skin_matrices(&rig.skeleton, inv_bind, skin_out)
        .unwrap();
    (entered_walk, gameplay)
}

#[cfg(feature = "deterministic")]
const GOLDEN_FULL_PIPELINE_HASH: u64 = 0x8403_f747_cd63_461f;
#[cfg(feature = "deterministic")]
const GOLDEN_ROLLING_HASH: u64 = 0x39f2_d3d1_fe47_b3b6;

const FNV_OFFSET: u64 = 0xcbf29ce484222325;

fn fnv1a_skin_hash(mut hash: u64, skin: &[Mat4]) -> u64 {
    for mat in skin {
        for val in mat.to_cols_array() {
            // Normalize -0.0 to +0.0 before bit hashing.
            let bits = if val == 0.0 { 0u32 } else { val.to_bits() };
            for b in bits.to_le_bytes() {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(0x100000001b3);
            }
        }
    }
    hash
}

struct ReferenceTick {
    gameplay: Pose,
    traj: TrajectoryPredictorState,
    matcher: MatcherState,
    inert: InertializerState,
    foot: FootPlantingState,
    look: LookAtState,
    ang: AngularVelocityState,
    rolling: u64,
}

impl ReferenceTick {
    fn check_replay(&self, tick: usize, state: &FrameState, skin: &[Mat4], rig: &HumanoidRig) {
        assert_eq!(
            state.pose.root(),
            self.gameplay.root(),
            "root at tick {tick}"
        );
        for (bone, matrix) in skin.iter().enumerate() {
            let id = BoneId(bone as u16);
            assert_eq!(
                bytemuck::bytes_of(&state.pose.local(id)),
                bytemuck::bytes_of(&self.gameplay.local(id)),
                "Tier 1 local at (tick, bone) = ({tick}, {bone})"
            );
            // The fixture uses identity inverse binds, so the gameplay model
            // is the expected skin matrix before display springs.
            let expected =
                Mat4::from(self.gameplay.model_if_synced(id).unwrap() * Affine3A::IDENTITY);
            assert_eq!(
                matrix.to_cols_array().map(f32::to_bits),
                expected.to_cols_array().map(f32::to_bits),
                "Tier 1 skin at (tick, bone) = ({tick}, {bone})"
            );
        }
        assert_eq!(state.traj, self.traj, "trajectory at tick {tick}");
        assert_eq!(state.matcher, self.matcher, "matcher at tick {tick}");
        for (side, id) in [rig.l_ankle, rig.r_ankle].into_iter().enumerate() {
            let bone = id.index();
            assert_eq!(
                (state.foot.foot_locks[side], state.foot.foot_weights[side]),
                (self.foot.foot_locks[side], self.foot.foot_weights[side]),
                "foot planting at (tick, bone) = ({tick}, {bone})"
            );
        }
        assert_eq!(
            state.foot,
            self.foot,
            "pelvis at (tick, bone) = ({tick}, {})",
            rig.pelvis.index()
        );
        assert_eq!(
            state.look,
            self.look,
            "look at (tick, bone) = ({tick}, {})",
            rig.head.index()
        );
        // Only inspect private per-bone histories on failure. Keep native
        // equality as the oracle for the complete snapshot, including clocks.
        if state.inert != self.inert {
            check_history(
                tick,
                "bones",
                serde_json::json!(state.inert),
                serde_json::json!(self.inert),
            );
            panic!("inertialization metadata at tick {tick}");
        }
        if state.ang != self.ang {
            check_history(
                tick,
                "previous",
                serde_json::json!(state.ang),
                serde_json::json!(self.ang),
            );
            panic!("angular limit metadata at tick {tick}");
        }
    }
}

fn check_history(tick: usize, field: &str, actual: serde_json::Value, expected: serde_json::Value) {
    for (bone, entry) in expected[field].as_array().unwrap().iter().enumerate() {
        assert_eq!(
            &actual[field][bone], entry,
            "{field} at (tick, bone) = ({tick}, {bone})"
        );
    }
}

#[test]
fn full_seven_stage_pipeline_with_rapier_elevator_and_exact_rollback() {
    check_rollback(Stance::Steady, 60);
}

#[test]
fn alternating_clip_contacts_release_and_relock_both_feet_on_replay() {
    check_rollback(Stance::FromClip, 120);
}

fn check_rollback(stance: Stance, end: usize) {
    let rig = build_humanoid();
    let db = build_locomotion_db(&rig);
    let bundle = build_bundle(&rig);

    let inv_bind = vec![Affine3A::IDENTITY; rig.skeleton.len()];
    let mut skin = vec![Mat4::IDENTITY; rig.skeleton.len()];
    let mut search_scratch = SearchScratch::new(db.schema());
    let mut ik_scratch = SolverScratch::with_capacity(rig.skeleton.len());
    let initial = FrameState {
        traj: TrajectoryPredictorState::default(),
        matcher: MatcherState::new(&bundle.matcher_cfg),
        inert: InertializerState::new(&rig.skeleton, bundle.inert_cfg.mode),
        foot: FootPlantingState::default(),
        look: LookAtState::default(),
        spring: SpringRigState::new(&bundle.spring_cfg),
        ang: AngularVelocityState::new(&rig.skeleton),
        pose: Pose::from_rest(&rig.skeleton),
    };
    let mut reference = Vec::<ReferenceTick>::with_capacity(end);
    let mut run = |state: &mut FrameState, ticks: core::ops::Range<usize>, branch: Branch| {
        // Rebuild the same physics history for each independent run or suffix.
        let mut elevator = WorldElevator::new();
        for tick in 0..ticks.start {
            elevator.step_to(tick);
        }
        let mut entered_walk = false;
        let mut rolling = FNV_OFFSET;
        for tick in ticks {
            elevator.step_to(tick);
            let (entered, gameplay) = step_full_frame(
                tick,
                branch,
                stance,
                &rig,
                &db,
                &bundle,
                state,
                &mut search_scratch,
                &mut ik_scratch,
                &elevator.query(),
                &inv_bind,
                &mut skin,
            );
            entered_walk |= entered;
            rolling = fnv1a_skin_hash(rolling, &skin);
            match branch {
                Branch::Canonical if tick == reference.len() => reference.push(ReferenceTick {
                    gameplay: gameplay.unwrap(),
                    traj: state.traj,
                    matcher: state.matcher.clone(),
                    inert: state.inert.clone(),
                    foot: state.foot,
                    look: state.look,
                    ang: state.ang.clone(),
                    rolling,
                }),
                Branch::Canonical => assert_eq!(
                    rolling, reference[tick].rolling,
                    "rolling hash at tick {tick}"
                ),
                Branch::Replay => reference[tick].check_replay(tick, state, &skin, &rig),
                Branch::Predicted => (),
            }
            assert!(skin.iter().all(|m| m.is_finite()));
            assert!(state.pose.locals().iter().all(|t| t.is_finite()));
            if stance == Stance::Steady && branch != Branch::Predicted {
                let lock = state.foot.foot_locks[0];
                assert!(lock.locked);
                let platform = elevator
                    .query()
                    .carrier_transform(lock.carrier_id.unwrap())
                    .unwrap();
                if tick == 59 {
                    assert!(platform.translation.y > 0.07 && platform.matrix3.y_axis.x < -0.17);
                }
                let ankle = state.pose.model_if_synced(rig.l_ankle).unwrap();
                let anchor = Vec3::new(-0.13, bundle.foot_cfg.legs[0].sole_height, 0.0);
                // Soft reach leaves a small clearance during initial contact.
                let error = Vec3::from(ankle.translation) - platform.transform_point3(anchor);
                assert!(
                    vec3_length(error) < 0.01,
                    "ankle drift at {tick}: {error:?}"
                );
                let tilt = Vec3::from(ankle.matrix3.y_axis - platform.matrix3.y_axis);
                assert!(vec3_length(tilt) < 0.001, "ankle tilt at {tick}: {tilt:?}");
            }
        }
        if branch != Branch::Predicted && state.matcher.current_clip() == Some(1) {
            assert!(entered_walk);
        }
        (fnv1a_skin_hash(FNV_OFFSET, &skin), rolling)
    };

    let mut canonical = initial.clone();
    let hash_a = run(&mut canonical, 0..end, Branch::Canonical);
    assert_eq!(canonical.matcher.current_clip(), Some(1));
    let hash_b = run(&mut initial.clone(), 0..end, Branch::Canonical);
    assert_eq!(hash_a, hash_b, "deterministic full-pipeline bit-hash drift");
    #[cfg(feature = "deterministic")]
    if stance == Stance::Steady {
        assert_eq!(hash_a, (GOLDEN_FULL_PIPELINE_HASH, GOLDEN_ROLLING_HASH));
    }

    let mut state = initial;
    run(&mut state, 0..20, Branch::Canonical);
    assert_eq!(state.matcher.current_clip(), Some(0));
    let traj = state.traj;
    let matcher = state.matcher.clone();
    let inert = state.inert.clone();
    let foot = state.foot;
    let look = state.look;
    let ang = state.ang.clone();
    let snap_pose = state.pose.clone();
    run(&mut state, 20..end, Branch::Predicted);
    assert_eq!(state.matcher.current_clip(), Some(0));
    assert_ne!(state.traj, canonical.traj);
    let pred_pose_before_rollback = state.pose.clone();
    assert_ne!(state.pose.locals(), snap_pose.locals());

    // Restore Tier 1 in place. Keep the live predicted spring samples for display.
    state.traj.copy_from(&traj);
    state.matcher.copy_from(&matcher);
    state.inert.copy_from(&inert);
    state.foot.copy_from(&foot);
    state.look.copy_from(&look);
    state.ang.copy_from(&ang);
    let pose = &mut state.pose;
    let ptr = pose.locals().as_ptr();
    pose.copy_from(&snap_pose);
    assert_eq!(pose.locals().as_ptr(), ptr);
    assert_eq!(pose.locals(), snap_pose.locals());
    assert_eq!(pose.root(), snap_pose.root());
    // Invalidate FK so clone_from must also restore the model cache and dirty flags.
    pose.set_root(Affine3A::IDENTITY);
    pose.clone_from(&snap_pose);
    assert_eq!(pose.locals().as_ptr(), ptr);
    assert_eq!(pose.root(), snap_pose.root());
    assert_eq!(
        pose.model_if_synced(rig.l_ankle).unwrap(),
        snap_pose.model_if_synced(rig.l_ankle).unwrap()
    );

    run(&mut state, 20..end, Branch::Replay);
    if stance == Stance::FromClip {
        // check_replay compared every restored tick with this history. Require two
        // acquisitions separated by a release on each side in the suffix itself.
        for side in 0..2 {
            let mut previous = reference[19].foot.foot_locks[side].locked;
            let mut acquisitions = 0;
            let mut releases = 0;
            for sample in &reference[20..] {
                let bits = db
                    .pose_store()
                    .unwrap()
                    .contacts(sample.matcher.current_frame().unwrap())
                    .unwrap();
                let lock = sample.foot.foot_locks[side];
                assert_eq!(lock.prev_input_contact, bits & (1 << side) != 0);
                if lock.locked {
                    assert!(lock.prev_input_contact && lock.carrier_id.is_some());
                    acquisitions += usize::from(!previous);
                } else {
                    releases += usize::from(previous && !lock.prev_input_contact);
                }
                previous = lock.locked;
            }
            assert!(
                acquisitions >= 2 && releases >= 1,
                "side {side}: {acquisitions} locks and {releases} releases"
            );
        }
    }
    assert_eq!(state.traj, canonical.traj);
    assert_eq!(state.matcher, canonical.matcher);
    assert_eq!(state.inert, canonical.inert);
    assert_eq!(state.foot, canonical.foot);
    assert_eq!(state.look, canonical.look);
    assert_eq!(state.ang, canonical.ang);
    let FrameState {
        mut pose,
        mut spring,
        ..
    } = state;
    let hair = [rig.hair_0, rig.hair_1, rig.hair_2];
    for i in 0..rig.skeleton.len() {
        let id = BoneId(i as u16);
        if !hair.contains(&id) {
            assert_eq!(
                pose.local(id),
                canonical.pose.local(id),
                "rollback mismatch at bone {id:?}"
            );
        }
    }

    let shift = Vec3::from(pose.root().translation - pred_pose_before_rollback.root().translation);
    assert!(vec3_length(shift) > 0.3);
    let before = spring.nodes[0].curr_pos;
    spring.compensate_rollback_shift(
        &rig.skeleton,
        &bundle.spring_cfg,
        &pred_pose_before_rollback,
        &pose,
        0.8,
    );
    assert!(vec3_length(spring.nodes[0].curr_pos - before - 0.8 * shift) < 1e-5);
    let ticks = spring.sim_ticks;
    step_spring_bones(
        &rig.skeleton,
        &mut pose,
        &bundle.spring_cfg,
        &mut spring,
        &ExternalForceInput::default(),
        1.0 / 60.0,
        &mut NoopDebugSink,
    );
    assert_eq!(spring.sim_ticks, ticks + 1);
    let head = Vec3::from(pose.model_lazy(&rig.skeleton, rig.head).translation);
    for bone in hair {
        let pos = Vec3::from(pose.model_lazy(&rig.skeleton, bone).translation);
        assert!(pos.is_finite() && vec3_length(pos - head) < 0.7);
    }
    for node in &spring.nodes {
        assert!(node.curr_pos.is_finite() && vec3_length(node.curr_pos - head) < 0.7);
    }
}
