use afterpose::{
    BoneId, DebugSink, NoopDebugSink, Pose, Radians, Skeleton, SkeletonBuilder, Transform,
    math::quat_from_axis_angle, spring_bone::*,
};
use glam::{Affine3A, Quat, Vec3};

const DT: f32 = 1. / 60.;
const ROOT: Vec3 = Vec3::new(3., 4., 5.);
const JOINT: Vec3 = Vec3::new(3., 4.5, 5.);
const BONES: [BoneId; 3] = [BoneId(1), BoneId(2), BoneId(3)];
const HIT: f32 = 0.02;

// Three coincident strands with distinct storage frames see the same obstacle.
fn rig(rods: bool, interpolate: bool) -> (Skeleton, SpringRigConfig) {
    let mut sk = SkeletonBuilder::new(Default::default());
    let center = sk.add_bone(
        None,
        Transform::new(
            Vec3::Y * 0.5,
            quat_from_axis_angle(Vec3::Y, -0.3),
            Vec3::ONE,
        ),
    );
    for _ in BONES {
        sk.add_bone(Some(center), Transform::IDENTITY);
    }
    let sk = sk.build().unwrap().0;
    let mut builder = SpringRigBuilder::new(&sk);
    builder.substep.interpolate_output = interpolate;
    let spaces = [
        SimSpace::World,
        SimSpace::CharacterRoot {
            teleport_distance: 1.,
            teleport_angle: Radians::from_degrees(90.),
            move_scale: Vec3::ONE,
        },
        SimSpace::CenterBone {
            bone: BoneId(0),
            reflect_root_motion: true,
        },
    ];
    for (bone, space) in BONES.into_iter().zip(spaces) {
        let mut node = SpringNodeConfig::new(bone, None, Vec3::Y);
        node.hit_radius = HIT;
        let mut chain = SpringChainConfig::new([node]);
        chain.sim_space = space;
        chain.collide_rods = rods;
        chain.collider_indices = Some(Box::new([]));
        builder.add_chain(chain);
    }
    let config = builder.build().unwrap();
    (sk, config)
}

fn sample(sk: &Skeleton) -> Pose {
    let mut p = Pose::from_rest(sk);
    p.set_root(Affine3A::from_rotation_translation(
        quat_from_axis_angle(Vec3::Y, 0.8),
        ROOT,
    ));
    p
}

#[test]
fn rebase_keeps_verlet_motion_in_each_storage_frame() {
    let (sk, cfg) = rig(false, false);
    let delta = Vec3::new(1000., 0., -500.);
    let mut live = SpringRigState::new(&cfg);
    let forces = ExternalForceInput {
        constant_wind: Vec3::new(18., 0., -9.),
        ..Default::default()
    };
    let advance = |s: &mut SpringRigState, shift: Vec3| {
        let mut pose = sample(&sk);
        pose.shift_origin(shift);
        step_spring_bones(&sk, &mut pose, &cfg, s, &forces, DT, &mut NoopDebugSink);
        BONES.map(|b| pose.local(b).rotation)
    };
    for _ in 0..6 {
        advance(&mut live, Vec3::ZERO);
    }
    let mut shifted = live.clone();
    let wrong = SpringRigBuilder::new(&sk).build().unwrap();
    shifted.shift_origin(&wrong, delta);
    shifted.shift_origin(&cfg, Vec3::NAN);
    assert_eq!(live, shifted);
    shifted.shift_origin(&cfg, delta);
    let translation = Affine3A::from_translation(delta);
    assert_eq!(shifted.prev_root, translation * live.prev_root);
    assert_eq!(shifted.prev_frame_root, translation * live.prev_frame_root);
    for i in 0..3 {
        let mut expected = live.nodes[i];
        assert!((expected.curr_pos - expected.prev_pos).length() > 0.01);
        if i == 0 {
            expected.prev_pos += delta;
            expected.curr_pos += delta;
            expected.prev_anchor += delta;
            expected.last_anchor += delta;
            assert_eq!(shifted.prev_center_models[i], Affine3A::IDENTITY);
        } else {
            assert_eq!(
                shifted.prev_center_models[i],
                translation * live.prev_center_models[i]
            );
        }
        assert_eq!(shifted.nodes[i], expected);
    }
    let before = advance(&mut live, Vec3::ZERO);
    let after = advance(&mut shifted, delta);
    assert_eq!(shifted.sim_ticks, 7);
    for i in 0..3 {
        assert!(
            before[i].abs_diff_eq(after[i], 1.5e-4),
            "chain {i}: {:?} vs {:?}",
            before[i],
            after[i]
        );
        let motion = |s: &SpringRigState| s.nodes[i].curr_pos - s.nodes[i].prev_pos;
        assert!(motion(&live).abs_diff_eq(motion(&shifted), 1.5e-4));
    }
    shifted.nodes[0].last_anchor.x = f32::MAX;
    shifted.shift_origin(&cfg, Vec3::splat(f32::MAX));
    assert_eq!(shifted, SpringRigState::new(&cfg));
}

fn sphere() -> ColliderShape {
    ColliderShape::Sphere {
        offset: Vec3::ZERO,
        radius: 0.15,
        inside: false,
    }
}

#[test]
fn external_contacts_correct_fixed_and_display_tips_in_all_spaces() {
    let shapes = [
        sphere(),
        ColliderShape::Capsule {
            head: -Vec3::Z * 0.3,
            tail: Vec3::Z * 0.3,
            radius: 0.15,
            inside: false,
        },
        ColliderShape::TaperedCapsule {
            head: -Vec3::Z * 0.3,
            tail: Vec3::Z * 0.3,
            radius0: 0.1,
            radius1: 0.2,
        },
        ColliderShape::HalfSpacePlane {
            offset: Vec3::ZERO,
            normal: Vec3::NEG_X,
        },
        ColliderShape::Obb {
            offset: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            half_extents: Vec3::splat(0.15),
        },
    ];
    for interpolate in [false, true] {
        let (sk, cfg) = rig(false, interpolate);
        for shape in shapes {
            let mut state = SpringRigState::new(&cfg);
            let mut p = sample(&sk);
            step_spring_bones(
                &sk,
                &mut p,
                &cfg,
                &mut state,
                &ExternalForceInput::default(),
                DT,
                &mut NoopDebugSink,
            );
            let tip = JOINT + Vec3::Y;
            let x = if matches!(shape, ColliderShape::HalfSpacePlane { .. }) {
                -0.08
            } else {
                0.08
            };
            let ext = ExternalSpringCollider {
                shape,
                world_transform: Affine3A::from_translation(tip + x * Vec3::X),
            };
            let resolved = SpringColliderConfig {
                bone: BoneId(0),
                shape,
            }
            .resolve(ext.world_transform);
            let clear = |v: Vec3| resolved.resolve_point(v, HIT, Vec3::Y).abs_diff_eq(v, 5e-6);
            assert!(!clear(tip));
            // A newly arrived obstacle must also invalidate a fully solved display sample.
            for dt in [0., DT] {
                let mut p = sample(&sk);
                let input = ExternalForceInput {
                    external_colliders: &[ext],
                    ..Default::default()
                };
                step_spring_bones(
                    &sk,
                    &mut p,
                    &cfg,
                    &mut state,
                    &input,
                    dt,
                    &mut NoopDebugSink,
                );
                for (i, b) in BONES.into_iter().enumerate() {
                    let display = p.model_lazy(&sk, b).transform_point3(Vec3::Y);
                    assert!(clear(display), "{shape:?}, chain {i}, display {display:?}");
                    if dt != 0. {
                        let fixed =
                            state.prev_center_models[i].transform_point3(state.nodes[i].curr_pos);
                        assert!(clear(fixed), "{shape:?}, chain {i}, fixed {fixed:?}");
                    }
                }
            }
            assert!(cfg.colliders().is_empty());
        }
    }
}

#[derive(Default)]
struct Draws(Vec<Vec3>);
impl DebugSink for Draws {
    fn draw_line(&mut self, _: Vec3, _: Vec3, _: [f32; 4]) {}
    fn draw_capsule(&mut self, _: Vec3, _: Vec3, _: f32, _: [f32; 4]) {}
    fn draw_cone(&mut self, _: Vec3, _: Vec3, _: Radians, _: f32, _: [f32; 4]) {}
    fn draw_sphere(&mut self, c: Vec3, _: f32, _: [f32; 4]) {
        self.0.push(c);
    }
}

#[test]
fn rods_hit_midspan_once_per_frame_in_debug_output() {
    let center = JOINT + Vec3::Y * 0.5 + Vec3::X * 0.05;
    let valid = ExternalSpringCollider {
        shape: sphere(),
        world_transform: Affine3A::from_translation(center),
    };
    let invalid = ExternalSpringCollider {
        world_transform: Affine3A::from_translation(Vec3::NAN),
        ..valid
    };
    let forces = ExternalForceInput {
        external_colliders: &[invalid, valid],
        ..Default::default()
    };
    for rods in [false, true] {
        let (sk, cfg) = rig(rods, false);
        let mut state = SpringRigState::new(&cfg);
        let mut debug = Draws::default();
        for _ in 0..2 {
            let mut p = sample(&sk);
            step_spring_bones_for_frame(
                &sk,
                &mut p,
                &cfg,
                &mut state,
                &forces,
                2. * DT,
                Some(12),
                &mut debug,
            );
            for b in BONES {
                let dir = p.model_lazy(&sk, b).transform_vector3(Vec3::Y);
                let nearest = JOINT + dir * (center - JOINT).dot(dir).clamp(0., 1.);
                assert_eq!(nearest.distance(center) >= 0.15 + HIT - 1e-5, rods);
            }
        }
        assert_eq!(debug.0, [center]);
        assert_eq!(state.sim_ticks, 2);
    }
}
