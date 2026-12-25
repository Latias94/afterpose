//! Continuous playback, rollback and hostile frame pacing on a small articulated rig.
#![forbid(unsafe_code)]

use afterpose::{
    BoneId, JointLimit, NoopDebugSink, Pose, Radians, Skeleton, SkeletonBuilder, SolverScratch,
    Transform,
    ik::*,
    inertialize::*,
    math::{cos, quat_from_axis_angle, sin, try_invert_affine, vec3_length_sq},
    spring_bone::*,
};
use afterpose_tests::assertions::*;
use glam::{Affine3A, Mat4, Vec3, vec3};

const DT: f32 = 1. / 60.;
const JOINTS: usize = 7;

struct Rig {
    sk: Skeleton,
    spring: SpringRigConfig,
    filter: InertializerConfig,
    inverse_bind: Vec<Affine3A>,
}

impl Rig {
    fn new() -> Self {
        let mut b = SkeletonBuilder::new(Default::default());
        // Two branches share an animated root. The arm can collapse independently of the strand.
        for (parent, offset) in [
            (None, Vec3::Y),
            (Some(0), Vec3::X * 0.1),
            (Some(1), Vec3::X * 0.35),
            (Some(2), Vec3::X * 0.3),
            (Some(0), Vec3::Y * 0.35),
            (Some(4), Vec3::NEG_Y * 0.2),
            (Some(5), Vec3::NEG_Y * 0.2),
        ] {
            b.add_bone(parent, Transform::from_translation(offset));
        }
        let sk = b.build().unwrap().0;
        let inverse_bind = sk
            .rest_models()
            .iter()
            .map(|&m| try_invert_affine(m).unwrap())
            .collect();
        let mut builder = SpringRigBuilder::new(&sk);
        let mut strand = SpringChainConfig::new([
            SpringNodeConfig::new(BoneId(4), None, Vec3::NEG_Y * 0.2),
            SpringNodeConfig::new(BoneId(5), Some(0), Vec3::NEG_Y * 0.2),
        ]);
        for node in &mut strand.nodes {
            node.gravity_accel = 9.81;
            node.stiffness = StiffnessModel::PosePull(8.);
            node.drag = 0.28;
            node.hit_radius = 0.02;
        }
        builder.add_chain(strand);
        builder.add_collider(SpringColliderConfig {
            bone: BoneId(0),
            shape: ColliderShape::Sphere {
                offset: vec3(0.1, 0.15, 0.),
                radius: 0.1,
                inside: false,
            },
        });
        builder.add_collider(SpringColliderConfig {
            bone: BoneId(0),
            shape: ColliderShape::HalfSpacePlane {
                normal: Vec3::X,
                offset: Vec3::NEG_X * 0.24,
            },
        });
        Self {
            spring: builder.build().unwrap(),
            sk,
            inverse_bind,
            filter: InertializerConfig::default(),
        }
    }
}

#[derive(Clone, Debug)]
struct Playback {
    pose: Pose,
    spring: SpringRigState,
    filter: InertializerState,
    phase: f32,
    clip: bool,
    skin: [Mat4; JOINTS],
}

impl Playback {
    fn new(r: &Rig) -> Self {
        Self {
            pose: Pose::from_rest(&r.sk),
            spring: SpringRigState::new(&r.spring),
            filter: InertializerState::new(&r.sk, r.filter.mode),
            phase: 0.,
            clip: false,
            skin: [Mat4::IDENTITY; JOINTS],
        }
    }

    fn restore(&mut self, other: &Self) {
        self.pose.copy_from(&other.pose);
        self.spring.copy_from(&other.spring);
        self.filter.copy_from(&other.filter);
        self.phase = other.phase;
        self.clip = other.clip;
        self.skin = other.skin;
    }

    fn tick(&mut self, r: &Rig, frame: usize, dt: f32, teleport: Option<Vec3>, hostile: bool) {
        let sk = &r.sk;
        if frame > 0 && frame.is_multiple_of(128) {
            let delta = -Vec3::from(self.pose.root().translation);
            self.pose.shift_origin(delta);
            self.spring.shift_origin(&r.spring, delta);
        }
        let mut root = self.pose.root();
        if let Some(p) = teleport {
            root = Affine3A::from_translation(p);
            self.spring.notify_teleport(root);
        }
        // Only the host clock is sanitized. Both stateful solvers receive the original dt.
        if dt.is_finite() {
            self.phase = (self.phase + dt * 4.) % core::f32::consts::TAU;
            root.translation.x += 0.6 * dt;
        }
        let cut = frame > 0 && frame.is_multiple_of(37);
        self.clip ^= cut;
        let (s, c) = (sin(self.phase), cos(self.phase));
        self.pose.reset_to_rest(sk, root).unwrap();
        self.pose
            .set_local_rotation(sk, BoneId(0), quat_from_axis_angle(Vec3::Y, s * 0.4));
        self.pose.set_local_rotation(
            sk,
            BoneId(1),
            quat_from_axis_angle(
                Vec3::Z,
                if self.clip {
                    0.75 + c * 0.2
                } else {
                    -0.65 + s * 0.3
                },
            ),
        );
        self.pose
            .set_local_translation(sk, BoneId(0), Vec3::Y * (1. + 0.04 * c));
        if cut {
            self.filter
                .trigger_transition(&r.filter, self.pose.locals(), None, None);
            assert!(self.filter.is_active());
        }
        self.filter.update(&r.filter, &mut self.pose, None, dt);
        if hostile {
            if frame.is_multiple_of(11) {
                self.pose.set_local_translation(sk, BoneId(2), Vec3::ZERO);
            }
            if frame.is_multiple_of(17) {
                self.pose.set_local_translation(sk, BoneId(3), Vec3::ZERO);
            }
            let shoulder = Vec3::from(self.pose.model_lazy(sk, BoneId(1)).translation);
            let target = shoulder
                + match frame % 5 {
                    0 => Vec3::ZERO,
                    1 => Vec3::Y * 0.5,
                    2 => Vec3::splat(1e6),
                    3 => Vec3::NEG_X * 0.65,
                    _ => vec3(0.4, s * 0.2, 0.1),
                };
            apply_two_bone_ik(
                sk,
                &mut self.pose,
                &TwoBoneIkParams {
                    start: BoneId(1),
                    mid: BoneId(2),
                    end: BoneId(3),
                    target,
                    pole_vector: Vec3::Y,
                    mid_axis: Vec3::Z,
                    weight: 1.,
                    soften: 1.,
                    soften_curve: SoftenCurve::Rational,
                    twist_angle: Radians::ZERO,
                },
            );
        }
        let forces = ExternalForceInput {
            constant_wind: vec3(6. * s, 0., 3. * c),
            ..Default::default()
        };
        step_spring_bones(
            sk,
            &mut self.pose,
            &r.spring,
            &mut self.spring,
            &forces,
            dt,
            &mut NoopDebugSink,
        );
        assert_locals(self.pose.locals());
        self.pose
            .write_skin_matrices(sk, &r.inverse_bind, &mut self.skin)
            .unwrap();
        assert!(
            self.skin.iter().all(|m| m.is_finite()),
            "skin at frame {frame}"
        );
        if dt.is_finite() {
            assert!(self.spring.initialized);
        }
        for n in &self.spring.nodes {
            assert!(n.curr_pos.is_finite() && n.prev_pos.is_finite());
        }
    }

    fn energy(&self) -> f32 {
        // Unit-mass kinetic energy plus gravitational potential above the lowest reachable tip.
        let floor = self.spring.prev_root.translation.y + 0.85;
        self.spring
            .nodes
            .iter()
            .map(|p| {
                let height = p.curr_pos.y - floor;
                assert!((0.0..1.0).contains(&height));
                0.5 * vec3_length_sq((p.curr_pos - p.prev_pos) / DT) + 9.81 * height
            })
            .sum()
    }
}

#[test]
fn ten_thousand_interleaved_steps() {
    let rig = Rig::new();
    let mut sim = Playback::new(&rig);
    let mut checkpoint = sim.clone();
    let mut seed = 0xAE53_917Bu32;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let steps = [
        0.,
        1e-9,
        1. / 240.,
        DT,
        1. / 15.,
        0.5,
        f32::NAN,
        f32::INFINITY,
    ];
    for frame in 0..10_000 {
        match frame % 29 {
            0 => checkpoint.restore(&sim),
            23 => sim.restore(&checkpoint),
            _ => {}
        }
        let dt = steps[(random() % 8) as usize];
        let teleport = random().is_multiple_of(41).then(|| {
            vec3(random() as f32, random() as f32, random() as f32) * (2000. / u32::MAX as f32)
                - Vec3::splat(1000.)
        });
        sim.tick(&rig, frame, dt, teleport, true);
    }
    assert!(sim.spring.sim_ticks > 1000);
}

#[test]
fn sixty_rollbacks_replay_the_same_gameplay_frame_bit_for_bit() {
    let rig = Rig::new();
    let mut sim = Playback::new(&rig);
    for frame in 0..74 {
        sim.tick(&rig, frame, DT, None, true);
    }
    let checkpoint = sim.clone();
    sim.tick(&rig, 74, DT, None, true);
    let expected = sim.clone();
    assert_ne!(expected.skin, checkpoint.skin);
    for _ in 0..60 {
        sim.restore(&checkpoint);
        sim.tick(&rig, 74, DT, None, true);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(sim.pose.locals()),
            bytemuck::cast_slice::<_, u8>(expected.pose.locals())
        );
        assert_eq!(
            sim.skin.map(|m| m.to_cols_array().map(f32::to_bits)),
            expected.skin.map(|m| m.to_cols_array().map(f32::to_bits))
        );
        assert_eq!(sim.filter, expected.filter);
        assert_eq!(sim.spring, expected.spring);
    }
}

#[test]
fn alternating_15_and_240_hz_keeps_both_histories_bounded() {
    let rig = Rig::new();
    let mut sim = Playback::new(&rig);
    for frame in 0..4096 {
        sim.tick(
            &rig,
            frame,
            if frame % 2 == 0 { 1. / 15. } else { 1. / 240. },
            None,
            false,
        );
        assert!(sim.energy() < 60.);
        assert!(sim.pose.local(BoneId(1)).rotation.z.abs() < 0.8);
    }
    assert_eq!(sim.spring.sim_ticks, 2048 * 4 + 2048 / 4);
}

#[test]
fn deep_chain_fk_and_fabrik() {
    let mut builder = SkeletonBuilder::new(Default::default());
    let mut parent = None;
    for _ in 0..512 {
        parent = Some(builder.add_bone(parent, Transform::from_translation(Vec3::Y * 0.01)));
    }
    let sk = builder.build().unwrap().0;
    let mut pose = Pose::from_rest(&sk);
    pose.set_local_rotation(&sk, BoneId(0), quat_from_axis_angle(Vec3::Z, 0.25));
    let tip = BoneId(511);
    let goal = vec3(2., 3., 0.5);
    let initial = Vec3::from(pose.model_lazy(&sk, tip).translation).distance(goal);
    let mut cfg = ChainIkConfig {
        joints: (0..512)
            .map(|i| ChainIkJointConfig {
                bone: BoneId(i),
                weight: 1.,
                limit: JointLimit::None,
            })
            .collect(),
        extend_end_bone: None,
        max_iterations: 12,
        tolerance: 1e-4,
        max_angular_delta: None,
        init_mode: ChainIkInitMode::Deterministic,
    };
    let mut scratch = SolverScratch::with_capacity(512);
    let mut short = pose.clone();
    let result = apply_fabrik(&sk, &mut short, &cfg, goal, &mut scratch);
    let residual = check_chain_residual(&short, goal, result);
    assert!(
        result.iterations > 0 && residual < initial * 0.02,
        "{result:?}"
    );

    // Allow up to one sweep per link for full convergence from the same sample.
    cfg.max_iterations = sk.len() as u32;
    let result = apply_fabrik(&sk, &mut pose, &cfg, goal, &mut scratch);
    let residual = check_chain_residual(&pose, goal, result);
    assert!(result.reached && residual <= cfg.tolerance, "{result:?}");
    assert!(
        pose.refresh_all_and_models(&sk)
            .iter()
            .all(|m| m.is_finite())
    );
}

#[test]
#[ignore = "long-running allocation and energy soak"]
fn soak_one_million_frames() {
    let rig = Rig::new();
    let mut sim = Playback::new(&rig);
    let info = allocation_counter::measure(|| {
        for frame in 0..1_000_000 {
            sim.tick(&rig, frame, DT, None, false);
            let energy = sim.energy();
            assert!(
                energy.is_finite() && energy < 60.,
                "frame {frame}: {energy}"
            );
        }
    });
    assert_eq!(sim.spring.sim_ticks, 1_000_000);
    assert_eq!((info.count_total, info.bytes_total), (0, 0));
}
