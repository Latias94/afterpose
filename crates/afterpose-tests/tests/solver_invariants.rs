//! Black-box invariants measured from FK, particle history and independent reference curves.
#![forbid(unsafe_code)]

#[path = "support/retarget.rs"]
mod retarget;

use afterpose::{
    BoneId, CarrierId, CoordSystem, JointLimit, JointVelocity, NoopDebugSink, Pose, Radians,
    RaycastHit, Skeleton, SkeletonBuilder, SolverScratch, SpatialQuery, SwingLimit, Transform,
    foot_ik::*,
    ik::*,
    inertialize::*,
    math::*,
    retarget::{RetargetMap, RetargetScratch, retarget_pose},
    spring_bone::*,
};
use afterpose_motion_matching::*;
use afterpose_tests::assertions::*;
use afterpose_tests::fixtures::Humanoid64;
use glam::{Affine3A, Quat, Vec3, vec3};
use proptest::{prelude::*, test_runner::RngSeed};

fn chain(offsets: &[Vec3]) -> Skeleton {
    let mut builder = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
    let mut parent = None;
    for &offset in offsets {
        parent = Some(builder.add_bone(parent, Transform::from_translation(offset)));
    }
    builder.build().unwrap().0
}

fn position(p: &Pose, id: BoneId) -> Vec3 {
    let model = p.model_if_synced(id).unwrap();
    assert!(model.is_finite());
    model.translation.into()
}

fn limb(target: Vec3) -> TwoBoneIkParams {
    TwoBoneIkParams {
        start: BoneId(0),
        mid: BoneId(1),
        end: BoneId(2),
        target,
        mid_axis: Vec3::NEG_Z,
        pole_vector: Vec3::Y,
        weight: 1.,
        twist_angle: Radians::ZERO,
        soften: 1.,
        soften_curve: SoftenCurve::Rational,
    }
}

struct Platform(Affine3A);
impl SpatialQuery for Platform {
    fn cast_ray(&self, origin: Vec3, dir: Vec3, max: f32) -> Option<RaycastHit> {
        let normal = self.0.transform_vector3(Vec3::Y);
        let distance =
            vec3_dot(self.0.transform_point3(Vec3::ZERO) - origin, normal) / vec3_dot(dir, normal);
        (0.0..=max).contains(&distance).then_some(RaycastHit {
            point: origin + dir * distance,
            distance,
            normal,
            carrier_id: Some(CarrierId(7)),
        })
    }
    fn carrier_transform(&self, id: CarrierId) -> Option<Affine3A> {
        (id == CarrierId(7)).then_some(self.0)
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: std::env::var("PROPTEST_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(64),
        rng_seed: RngSeed::Fixed(0xaffe_805e), failure_persistence: None, ..Default::default()
    })]

    #[test]
    fn reachable_two_bone_geometry(
        a in 0.3f32..1.5,
        b in 0.3f32..1.5,
        fraction in 0.001f32..0.999,
        yaw in -core::f32::consts::PI..core::f32::consts::PI,
        elevation in -1.3f32..1.3,
        roll in -2.8f32..2.8,
    ) {
        let sk = chain(&[Vec3::ZERO, Vec3::X * a, Vec3::X * b]);
        let mut pose = Pose::from_rest(&sk);
        let frame = quat_mul(
            quat_from_axis_angle(Vec3::Y, yaw),
            quat_from_axis_angle(Vec3::Z, elevation),
        );
        let aim = quat_mul_vec3(frame, Vec3::X);
        let pole = quat_mul_vec3(frame, vec3(0., cos(roll), sin(roll)));
        let target = aim * ((a - b).abs() + 2. * a.min(b) * fraction);
        let params = TwoBoneIkParams {
            pole_vector: pole,
            ..limb(target)
        };
        let result = apply_two_bone_ik(&sk, &mut pose, &params);
        assert_locals(pose.locals());
        let mid = position(&pose, params.mid);
        let end = position(&pose, params.end);
        prop_assert!(result);
        prop_assert!(checked_length(end - target) <= 1e-4);
        prop_assert!((checked_length(mid) - a).abs() <= 1e-5);
        prop_assert!((checked_length(end - mid) - b).abs() <= 1e-5);
        prop_assert!(vec3_dot(mid, vec3_cross(aim, pole)).abs() <= 1e-5);
        prop_assert!(vec3_dot(mid, pole) > 0.);
    }

    #[test]
    fn softened_extension_has_bounded_angular_speed(
        soften in 0.65f32..0.9,
        length in 0.4f32..1.4,
    ) {
        let sk = chain(&[Vec3::ZERO, Vec3::X * length, Vec3::X * length]);
        for curve in [SoftenCurve::Rational, SoftenCurve::Exponential] {
            let mut pose = Pose::from_rest(&sk);
            let mut previous = [Quat::IDENTITY; 2];
            let mut last_reach = 0.;
            // Advance by one full reach per second. The hard clamp would exceed 40 rad/s.
            for i in 144..=288 {
                pose.reset_to_rest(&sk, Affine3A::IDENTITY).unwrap();
                let goal = Vec3::X * (2. * length * i as f32 / 240.);
                apply_two_bone_ik(
                    &sk,
                    &mut pose,
                    &TwoBoneIkParams {
                        soften,
                        soften_curve: curve,
                        ..limb(goal)
                    },
                );
                for (j, last) in previous.iter_mut().enumerate() {
                    let q = pose.local(BoneId(j as u16)).rotation;
                    let speed = checked_angle(*last, q) * 240.;
                    prop_assert!(i == 144 || speed < 6.);
                    *last = q;
                }
                let tip = position(&pose, BoneId(2));
                let reach = tip.x / (2. * length);
                let requested = i as f32 / 240.;
                prop_assert!(checked_length(tip - Vec3::X * tip.x) < 1e-5);
                prop_assert!(reach <= requested.min(1.) + 1e-5);
                if requested <= soften {
                    prop_assert!((reach - requested).abs() < 1e-5);
                }
                if i > 144 {
                    prop_assert!(reach > last_reach && reach - last_reach <= 1. / 240. + 1e-5);
                }
                if i == 240 {
                    // At one full reach both curves traverse about 60% of the soft zone.
                    prop_assert!((0.58..0.64).contains(&((reach - soften) / (1. - soften))));
                }
                last_reach = reach;
            }
        }
    }

    #[test]
    fn iterative_limits_and_lengths(
        cone in 0.2f32..1.2,
        twist in 0.05f32..0.5,
        x in -2f32..2.,
        y in -1f32..1.,
        z in -2f32..2.,
    ) {
        let sk = chain(&[Vec3::ZERO, Vec3::Y * 0.55, Vec3::Y * 0.4, Vec3::Y * 0.65]);
        let limit = JointLimit::SwingTwist {
            swing: SwingLimit::Cone {
                max_angle: Radians(cone),
            },
            min_twist: Radians(-twist),
            max_twist: Radians(twist * 0.5),
            local_frame: Quat::IDENTITY,
        };
        let cfg = ChainIkConfig {
            joints: (0..4)
                .map(|i| ChainIkJointConfig {
                    bone: BoneId(i),
                    weight: 1.,
                    limit: if i < 3 { limit } else { JointLimit::None },
                })
                .collect(),
            extend_end_bone: None,
            max_iterations: 12,
            tolerance: 1e-5,
            max_angular_delta: None,
            init_mode: ChainIkInitMode::Deterministic,
        };
        let mut scratch = SolverScratch::with_capacity(4);
        for solve in [apply_fabrik, apply_ccd] {
            let mut pose = Pose::from_rest(&sk);
            for i in 0..3 {
                pose.set_local_rotation(
                    &sk,
                    BoneId(i),
                    quat_from_axis_angle(Vec3::Y, if i == 1 { -1. } else { 1. }),
                );
            }
            let goal = vec3(x, y, z);
            let result = solve(&sk, &mut pose, &cfg, goal, &mut scratch);
            let residual = check_chain_residual(&pose, goal, result);
            prop_assert!(result.iterations > 0);
            prop_assert_eq!(result.reached, residual <= cfg.tolerance);
            for i in 0..3 {
                let (s, t) = swing_twist_decompose(pose.local(BoneId(i)).rotation, Vec3::Y);
                prop_assert!(checked_angle(s, Quat::IDENTITY) <= cone + 1e-5);
                let angle = quat_to_scaled_axis(quat_abs(t)).y;
                prop_assert!((-twist - 1e-5..=twist * 0.5 + 1e-5).contains(&angle));
                let delta = position(&pose, BoneId(i + 1)) - position(&pose, BoneId(i));
                prop_assert!(
                    (checked_length(delta) - sk.rest_local(BoneId(i + 1)).translation.y).abs() <= 1e-5
                );
            }
        }
    }

    #[test]
    fn planted_ankles_track_carrier_space(
        tilt in 0.05f32..0.85,
        yaw in 0.3f32..1.1,
        travel in 0.03f32..0.1,
    ) {
        let r = Humanoid64::build();
        let sk = &r.skeleton;
        let cfg = FootPlantingConfig {
            pelvis: r.pelvis,
            legs: [
                (r.l_hip, r.l_knee, r.l_ankle),
                (r.r_hip, r.r_knee, r.r_ankle),
            ]
            .map(|(hip, knee, ankle)| LegConfig {
                hip,
                knee,
                ankle,
                soften: 1.,
                ..Default::default()
            }),
            max_slope: Radians(0.35),
            max_pelvis_lift: 0.,
            ..Default::default()
        };
        let mut pose = Pose::from_rest(sk);
        for moving in [false, true] {
            let mut state = FootPlantingState::default();
            let mut anchors = [Vec3::ZERO; 2];
            for i in 0..32 {
                let phase = i as f32 / 31.;
                let u = if moving { phase } else { 0. };
                let platform = Platform(Affine3A::from_rotation_translation(
                    quat_mul(
                        quat_from_axis_angle(Vec3::Y, yaw * u),
                        quat_from_axis_angle(Vec3::X, tilt),
                    ),
                    vec3(travel * u, 0.11 + 0.02 * u, 0.025 * u),
                ));
                pose.reset_to_rest(sk, Affine3A::from_translation(Vec3::X * (0.045 * phase)))
                    .unwrap();
                let plan = step_foot_planting(
                    sk,
                    &mut pose,
                    &cfg,
                    &mut state,
                    &platform,
                    [Some(true); 2],
                    1. / 60.,
                    &mut NoopDebugSink,
                );
                assert_locals(pose.locals());
                for (j, leg) in cfg.legs.iter().enumerate() {
                    let step = plan.legs[j];
                    prop_assert!(step.hit && step.locked && step.weight == 1.);
                    let model = pose.model_lazy(sk, leg.ankle);
                    let ankle = Vec3::from(model.translation);
                    if i == 0 {
                        anchors[j] = try_invert_affine(platform.0)
                            .unwrap()
                            .transform_point3(ankle);
                    }
                    prop_assert!(
                        checked_length(ankle - platform.0.transform_point3(anchors[j])) < 0.001
                    );
                    prop_assert!(checked_length(ankle - step.ankle_target_ws) < 0.001);
                    let up = model.transform_vector3(Vec3::Y);
                    prop_assert!(up.is_finite() && step.ground_normal_ws.is_finite());
                    prop_assert!(vec3_angle_between(Vec3::Y, up) <= cfg.max_slope.get() + 1e-5);
                    prop_assert!(
                        (vec3_angle_between(Vec3::Y, step.ground_normal_ws) - tilt.min(0.35)).abs()
                            < 1e-5
                    );
                    prop_assert!(checked_length(up - step.ground_normal_ws) < 1e-4);
                }
            }
        }
    }

    #[test]
    fn spring_segments_contacts_and_center_teleport(
        wind in 2f32..24.,
        radius in 0.12f32..0.21,
        drift in -2f32..2.,
    ) {
        let sk = chain(&[Vec3::ZERO, Vec3::ZERO, Vec3::Y, Vec3::Y * 0.4]);
        let center = vec3(0.1, 1., 0.);
        let z = Vec3::Z * 0.2;
        let skin = 0.025;
        for shape in [
            ColliderShape::Sphere {
                offset: center,
                radius,
                inside: false,
            },
            ColliderShape::Capsule {
                head: center - z,
                tail: center + z,
                radius,
                inside: false,
            },
            ColliderShape::HalfSpacePlane {
                offset: Vec3::NEG_X * 0.04,
                normal: Vec3::NEG_X,
            },
        ] {
            let mut builder = SpringRigBuilder::new(&sk);
            builder.substep.interpolate_output = false;
            builder.substep.constraint_iterations = 8;
            builder.add_collider(SpringColliderConfig {
                bone: BoneId(0),
                shape,
            });
            let mut strand = SpringChainConfig::new([
                SpringNodeConfig::new(BoneId(1), None, Vec3::Y),
                SpringNodeConfig::new(BoneId(2), Some(0), Vec3::Y * 0.4),
            ]);
            strand.sim_space = SimSpace::CenterBone {
                bone: BoneId(0),
                reflect_root_motion: true,
            };
            for n in &mut strand.nodes {
                n.drag = 0.4;
                n.hit_radius = skin;
            }
            builder.add_chain(strand);
            let cfg = builder.build().unwrap();
            let mut state = SpringRigState::new(&cfg);
            let mut pose = Pose::from_rest(&sk);
            // Each obstacle overlaps the initial particle. Wind keeps pushing into contact.
            for i in 0..24 {
                let shift = if i < 12 { Vec3::ZERO } else { Vec3::Z * 1000. };
                pose.reset_to_rest(&sk, Affine3A::from_translation(shift))
                    .unwrap();
                if i == 12 {
                    let old = state.nodes.clone();
                    state.compensate_rollback_shift(&sk, &cfg, &Pose::from_rest(&sk), &pose, 1.);
                    prop_assert_eq!(state.prev_center_models[0].translation.z, 1000.);
                    for (a, b) in old.iter().zip(&state.nodes) {
                        prop_assert_eq!(a.curr_pos, b.curr_pos);
                        prop_assert_eq!(a.prev_pos, b.prev_pos);
                    }
                }
                step_spring_bones(
                    &sk,
                    &mut pose,
                    &cfg,
                    &mut state,
                    &ExternalForceInput {
                        constant_wind: vec3(wind, 0., drift),
                        ..Default::default()
                    },
                    1. / 60.,
                    &mut NoopDebugSink,
                );
                assert_locals(pose.locals());
                prop_assert_eq!(state.sim_ticks, i + 1);
                let mut parent = Vec3::ZERO;
                for (j, n) in state.nodes.iter().enumerate() {
                    let p = n.curr_pos;
                    prop_assert!((checked_length(p - parent) - [1., 0.4][j]).abs() <= 1e-4);
                    let distance = match shape {
                        ColliderShape::Sphere { .. } => checked_length(p - center) - radius,
                        ColliderShape::Capsule { .. } => {
                            checked_length(p - center - Vec3::Z * p.z.clamp(-0.2, 0.2)) - radius
                        }
                        _ => -0.04 - p.x,
                    };
                    prop_assert!(
                        skin - distance <= 1e-4,
                        "{shape:?} at {i}/{j}, {p:?}, clearance {distance}"
                    );
                    prop_assert!(checked_length(p - n.prev_pos) < 0.3);
                    let fk = Vec3::from(pose.model_lazy(&sk, BoneId(j as u16 + 2)).translation);
                    prop_assert!(checked_length(fk - shift - p) < 2e-4);
                    parent = p;
                }
            }
        }
    }

    #[test]
    fn inertial_cut_is_c0_c1(
        offset in 0.3f32..1.2,
        velocity in -1.2f32..-0.2,
        incoming in 0.2f32..1.,
    ) {
        let sk = chain(&[Vec3::ZERO]);
        let v = |speed| {
            [JointVelocity {
                linear: Vec3::X * speed,
                angular: Vec3::ZERO,
            }]
        };
        for mode in [TransitionMode::Spring, TransitionMode::DeadBlend] {
            let config = InertializerConfig {
                mode,
                ..Default::default()
            };
            let mut state = InertializerState::new(&sk, mode);
            state.seed_current_pose(
                &[Transform::from_translation(Vec3::X * offset)],
                Some(&v(velocity)),
            );
            state.trigger_transition(&config, sk.rest_locals(), Some(&v(incoming)), None);
            let mut sample = |time, dt| {
                let mut locals = [Transform::from_translation(Vec3::X * (time * incoming))];
                state.update_locals(&config, &mut locals, Some(&v(incoming)), dt);
                locals[0].translation.x
            };
            let h = 0.0005;
            let x = sample(0., 0.);
            let x1 = sample(h, h);
            let x2 = sample(2. * h, h);
            // Second-order forward difference avoids conflating initial acceleration with a velocity jump.
            let speed = (4. * (x1 - x) - (x2 - x)) / (2. * h);
            prop_assert!((x - offset).abs() < 1e-6);
            prop_assert!(
                (speed - velocity).abs() < 0.004,
                "{mode:?}: {speed} vs {velocity}"
            );
        }
    }

    #[test]
    fn spring_decay_matches_continuous_solution(
        offset in 0.3f32..1.5,
        half in 0.07f32..0.2,
        jitter in 0.1f32..0.8,
    ) {
        let sk = chain(&[Vec3::ZERO]);
        let cfg = InertializerConfig {
            default_halflife: half,
            mode: TransitionMode::Spring,
            ..Default::default()
        };
        let omega = 2. * core::f32::consts::LN_2 / half;
        let speed = -offset * 0.25 * omega;
        for schedule in [
            &[1. / 60.][..],
            &[1. / 120., 1. / 120.],
            &[(1. - jitter) / 120., (1. + jitter) / 120.],
        ] {
            let mut state = InertializerState::new(&sk, cfg.mode);
            state.seed_current_pose(
                &[Transform::from_translation(Vec3::X * offset)],
                Some(&[JointVelocity {
                    linear: Vec3::X * speed,
                    angular: Vec3::ZERO,
                }]),
            );
            state.trigger_transition(&cfg, sk.rest_locals(), None, None);
            let mut last = offset;
            let mut t = 0.;
            for dt in schedule.iter().cycle().take(180 * schedule.len()) {
                t += dt;
                let expected = (offset + (speed + omega * offset) * t) * exp(-omega * t);
                let mut out = [Transform::IDENTITY];
                state.update_locals(&cfg, &mut out, None, *dt);
                let x = out[0].translation.x;
                prop_assert!(x >= 0. && x <= last + 1e-6);
                prop_assert!((x - expected).abs() < 1e-5, "at {t}: {x} vs {expected}");
                last = x;
            }
            prop_assert!(last < 2e-5);
        }
    }

    #[test]
    fn self_retarget_preserves_every_joint(
        angle in -2.5f32..2.5,
        shift in -0.5f32..0.5,
    ) {
        let sk = retarget::humanoid(1., 1.);
        let mut cfg = retarget::four_limbs();
        cfg.ik_limbs.clear();
        let map = RetargetMap::build(&sk, &sk, &cfg).unwrap();
        let mut input = Pose::from_rest(&sk);
        let mut output = Pose::from_rest(&sk);
        input.set_local_translation(&sk, BoneId(0), vec3(shift, 1. + shift, -shift));
        for i in 0..sk.len() {
            input.set_local_rotation(
                &sk,
                BoneId(i as u16),
                quat_from_axis_angle(vec3(1., i as f32, -2.), angle + i as f32 * 0.3),
            );
        }
        retarget_pose(&map, &input, &mut output, &mut RetargetScratch::new(&map)).unwrap();
        input.refresh_all(&sk);
        for i in 0..sk.len() {
            let id = BoneId(i as u16);
            let (a, b) = (input.local(id), output.local(id));
            prop_assert!(checked_angle(a.rotation, b.rotation) <= 1e-5);
            prop_assert!(checked_length(a.translation - b.translation) <= 1e-5);
            prop_assert!(checked_length(position(&input, id) - position(&output, id)) <= 1e-5);
        }
    }

    #[test]
    fn scaled_feet_and_wrists_follow_independent_goals(
        height in 0.55f32..1.75,
        factor in 1.1f32..1.4,
        lift in 0.01f32..0.06,
        step in -0.12f32..0.12,
    ) {
        let arm = height * factor;
        let src = retarget::humanoid(1., 1.);
        let tgt = retarget::humanoid(height, arm);
        let cfg = retarget::four_limbs();
        let map = RetargetMap::build(&src, &tgt, &cfg).unwrap();
        let mut input = Pose::from_rest(&src);
        let mut output = Pose::from_rest(&tgt);
        let hips = vec3(step, 1. + lift, -step);
        input.set_local_translation(&src, BoneId(0), hips);
        // The left foot stays down while the other follows the pelvis upward.
        let planted = BoneId(3);
        input.set_local_translation(
            &src,
            planted,
            src.rest_local(planted).translation + vec3(0., -lift, step),
        );
        input.refresh_all(&src);
        retarget_pose(&map, &input, &mut output, &mut RetargetScratch::new(&map)).unwrap();
        assert_locals(output.locals());
        for (foot, hand) in [(BoneId(3), BoneId(6)), (BoneId(9), BoneId(12))] {
            let p = position(&input, foot);
            let goal = vec3(p.x * height, p.y, p.z * height);
            prop_assert!(checked_length(position(&output, foot) - goal) < 1e-4);
            let wrist = hips * height + (position(&input, hand) - hips) * arm;
            prop_assert!(checked_length(position(&output, hand) - wrist) < 1e-4);
        }
        prop_assert!(position(&output, BoneId(3)).y.abs() < 1e-5);
    }

    #[test]
    fn aabb_matches_exhaustive_search(
        rows in prop::collection::vec((-8i8..9, -8i8..9, 0u64..8, any::<bool>()), 240..420),
        query in prop::array::uniform2(-8i8..9),
        current in any::<u16>(),
        bias in 0.01f32..4.,
        gap in 1u32..32,
        tail in 1u32..16,
        tag in 0..3,
    ) {
        let schema = FeatureSchema::new([FeatureChannel {
            name_id: 1,
            kind: FeatureChannelKind::TrajectoryPosition { horizon_sec: 0.25 },
            weight: 1.,
        }])
        .unwrap();
        let mut builder = MotionDatabaseBuilder::new(schema);
        for (clip, chunk) in rows.chunks(rows.len().div_ceil(3)).enumerate() {
            let mut data = Vec::new();
            let mut meta = Vec::new();
            for (i, &(x, y, tags, blocked)) in chunk.iter().enumerate() {
                // Each clip has an earlier blocked match and an enterable tie.
                let reserved = matches!(i, 2 | 3);
                data.extend(if reserved {
                    [10., 10.]
                } else {
                    [x as f32, y as f32]
                });
                meta.push(MotionFrameMeta {
                    clip_index: clip as u32,
                    tags: if reserved { 8 } else { tags },
                    block_transition: if reserved { i == 2 } else { blocked },
                });
            }
            builder.add_clip(60., clip == 1, &data, &meta).unwrap();
        }
        let db = builder.build().unwrap();
        let mut indexed = SearchScratch::new(db.schema());
        let mut brute = SearchScratch::new(db.schema());
        let raw = query.map(f32::from);
        let filtered = SearchQuery {
            required_tags: 1u64 << tag,
            forbidden_tags: 1u64 << ((tag + 1) % 3),
            continuing_frame: Some(current as u32 % rows.len() as u32),
            continuing_pose_cost_bias: -bias,
            min_jump_frames: gap,
            ignore_clip_end_frames: tail,
            ..SearchQuery::new(&raw)
        };
        let tie = SearchQuery {
            required_tags: 8,
            ..SearchQuery::new(&[10., 10.])
        };
        // A blocked frame in the second clip is legal only as a continuation.
        let blocked = rows.len().div_ceil(3) as u32 + 2;
        let continuation = SearchQuery {
            continuing_frame: Some(blocked),
            continuing_pose_cost_bias: -bias,
            min_jump_frames: gap,
            ..tie
        };
        for q in [filtered, tie, continuation] {
            let expected = search_exact_bruteforce(&db, &q, &mut brute);
            let actual = search_aabb(&db, &q, &mut indexed);
            prop_assert_eq!(actual, expected);
            if q.required_tags == 8 {
                prop_assert_eq!(actual.unwrap().frame_index, q.continuing_frame.unwrap_or(3));
            }
        }
    }
}

#[test]
fn iterative_solvers_converge_to_reachable_goals_from_rest() {
    let sk = chain(&[Vec3::ZERO, Vec3::Y * 0.55, Vec3::Y * 0.4, Vec3::Y * 0.65]);
    let cfg = ChainIkConfig {
        joints: (0..4)
            .map(|i| ChainIkJointConfig {
                bone: BoneId(i),
                weight: 1.,
                limit: JointLimit::None,
            })
            .collect(),
        extend_end_bone: None,
        max_iterations: 64,
        tolerance: 1e-4,
        max_angular_delta: None,
        init_mode: ChainIkInitMode::Deterministic,
    };
    for solve in [apply_fabrik, apply_ccd] {
        for goal in [vec3(0.7, 0.8, -0.2), vec3(-0.6, 0.4, 0.8)] {
            let mut pose = Pose::from_rest(&sk);
            let result = solve(
                &sk,
                &mut pose,
                &cfg,
                goal,
                &mut SolverScratch::with_capacity(4),
            );
            let residual = check_chain_residual(&pose, goal, result);
            assert!(
                result.reached && residual <= cfg.tolerance,
                "{goal:?}: {result:?}"
            );
        }
    }
}
