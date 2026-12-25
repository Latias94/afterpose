//! Tier 1 geometry, recovery continuity, replay and per-call allocation budgets.

use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::f32::consts::PI;
use std::alloc::System;

use afterpose::hit_reaction::*;
use afterpose::inertialize::{InertializerConfig, InertializerState, TransitionMode};
use afterpose::math::*;
use afterpose::warping::*;
use afterpose::{
    BoneId, CoordSystem, Handedness, JointVelocity, Pose, Radians, Skeleton, SkeletonBuilder,
    Transform,
};
use glam::{Affine3A, Quat, Vec3};
use proptest::prelude::*;

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING.with(|active| {
            if active.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING.with(|active| {
            if active.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn assert_zero_allocs<R>(label: &str, f: impl FnOnce() -> R) -> R {
    ALLOC_COUNT.with(|c| c.set(0));
    COUNTING.with(|active| active.set(true));
    let result = f();
    COUNTING.with(|active| active.set(false));
    let count = ALLOC_COUNT.with(Cell::get);
    assert_eq!(
        count, 0,
        "{label} performed {count} heap allocations on hot path"
    );
    result
}

fn chain(coord: CoordSystem) -> Skeleton {
    let mut builder = SkeletonBuilder::new(coord);
    let root = builder.add_bone(None, Transform::IDENTITY);
    let middle = builder.add_bone(Some(root), Transform::from_translation(coord.up));
    builder.add_bone(Some(middle), Transform::from_translation(coord.up));
    builder.build().unwrap().0
}

fn orientation() -> OrientationWarpConfig<'static> {
    OrientationWarpConfig {
        pelvis: BoneId(0),
        spine: &[BoneId(1), BoneId(2)],
        max_yaw: Radians::from_radians(PI),
    }
}

fn traversal(end: Transform, yaw: f32) -> MotionWarpConfig {
    MotionWarpConfig {
        window: MotionWarpWindow::default(),
        authored_end: end,
        target: MotionWarpTarget {
            position_ws: Vec3::new(-1.0, 3.0, 2.0),
            yaw: Radians::from_radians(yaw),
        },
    }
}

fn model_rotation(skeleton: &Skeleton, pose: &mut Pose, index: u16) -> Quat {
    extract_rotation_or_identity(pose.model_lazy(skeleton, BoneId(index)).matrix3)
}

proptest! {
    #[test]
    fn bent_spine_preserves_gaze_in_a_rotated_character_frame(
        turn in -PI..PI, bend in -1.5f32..1.5, tilt in -PI..PI,
    ) {
        let coord = CoordSystem::LH_Z_UP;
        let rig = chain(coord);
        let mut pose = Pose::from_rest(&rig);
        let frame = quat_from_axis_angle(Vec3::Y, tilt);
        pose.set_root(Affine3A::from_quat(frame));
        pose.set_local_rotation(&rig, BoneId(1), quat_from_axis_angle(Vec3::X, bend));
        pose.set_local_rotation(&rig, BoneId(2), quat_from_axis_angle(Vec3::Y, -bend));
        let gaze = model_rotation(&rig, &mut pose, 2);
        let forward = quat_mul_vec3(frame, coord.forward);
        let up = quat_mul_vec3(frame, coord.up);
        let desired = quat_mul_vec3(quat_from_axis_angle(up, turn), forward);
        let input = OrientationWarpInput { forward_ws: forward, velocity_ws: desired + up, alpha: 1.0 };
        solve_orientation_warp(&rig, &mut pose, &orientation(), &input);
        let facing = quat_mul_vec3(model_rotation(&rig, &mut pose, 0), coord.forward);
        prop_assert!(vec3_length(facing - desired) < 1e-5);
        prop_assert!(quat_angle_between(model_rotation(&rig, &mut pose, 2), gaze) < 1e-5);
    }

    #[test]
    fn oblique_stride_scales_only_travel_and_cancels_stance_drift(
        speed in 0.05f32..2.0, x in -2.0f32..2.0, side in -1.0f32..1.0,
    ) {
        let coord = CoordSystem::try_new(Vec3::ONE, Vec3::X, Handedness::RightHanded).unwrap();
        let pivot = Vec3::new(2.0, 3.0, -1.0);
        let foot = pivot + coord.forward * x + coord.right() * side - coord.up;
        let input = StrideWarpInput {
            pivot_ws: pivot, ankle_targets_ws: [foot, pivot], velocity_ws: coord.forward * speed,
            authored_speed: 1.0, alpha: 1.0,
        };
        let solve = |i: &StrideWarpInput| solve_stride_warp(coord, &StrideWarpConfig::default(), i).unwrap();
        let out = solve(&input);
        let expected = foot + coord.forward * (x * (speed - 1.0));
        prop_assert!(vec3_length(out.ankle_targets_ws[0] - expected) < 1e-5);
        prop_assert_eq!(out.ankle_targets_ws[1], pivot);
        // The body advances at the requested speed while the stance ankle
        // recedes in the clip at the authored speed.
        let dt = 0.1;
        let next = StrideWarpInput {
            pivot_ws: pivot + input.velocity_ws * dt,
            ankle_targets_ws: [foot + (input.velocity_ws - coord.forward) * dt, pivot],
            ..input
        };
        prop_assert!(vec3_length(solve(&next).ankle_targets_ws[0] - out.ankle_targets_ws[0]) < 1e-5);
    }

    #[test]
    fn world_deltas_match_absolute_samples_and_land_on_yaw(
        yaw in -PI..PI, pitch in -1.4f32..1.4, heading in -PI..PI, time in 0.0f32..1.0,
    ) {
        let coord = CoordSystem::RH_Y_UP;
        let end = Transform::new(Vec3::Z, quat_mul(quat_from_axis_angle(coord.up, heading),
            quat_from_axis_angle(coord.right(), pitch)), Vec3::ONE);
        let config = traversal(end, yaw);
        let sample = Transform::new(Vec3::X * 0.5, quat_from_axis_angle(Vec3::Z, -0.6), Vec3::ONE);
        let delta = Transform::new(end.translation - sample.translation,
            quat_mul(end.rotation, sample.rotation.conjugate()), Vec3::ONE);
        let start = warp_root_transform(coord, &config, time, sample).unwrap();
        let step = warp_root_motion_delta(coord, &config, time, 1.0, delta).unwrap();
        let land = warp_root_transform(coord, &config, 1.0, end).unwrap();
        prop_assert_eq!(land.translation, config.target.position_ws);
        prop_assert!(vec3_length(start.translation + step.translation - land.translation) < 1e-5);
        prop_assert!(quat_angle_between(quat_mul(step.rotation, start.rotation), land.rotation) < 1e-5);
        let expected = quat_mul(quat_from_axis_angle(coord.up, yaw), quat_from_axis_angle(coord.right(), pitch));
        prop_assert!(quat_angle_between(land.rotation, expected) < 1e-5);
    }

    #[test]
    fn recoil_is_bounded_and_spring_step_subdivision_is_continuous(
        strength in -40.0f32..40.0, dt in 0.001f32..0.05, cap in 0.01f32..1.0,
    ) {
        let rig = chain(CoordSystem::default());
        let mut pose = Pose::from_rest(&rig);
        let mut config = HitReactionConfig { max_angle: Radians::from_radians(cap), ..Default::default() };
        let mut state = HitReactionState::new(&rig);
        let hit = HitImpulse { bone: BoneId(1), angular_velocity_ws: Vec3::ONE * strength };
        apply_hit_impulse(&rig, &mut pose, &config, &mut state, hit);
        let saved = state.clone();
        step_hit_reaction(&rig, &mut pose, &config, &mut state, dt);
        for local in pose.locals() {
            prop_assert!(quat_angle_between(local.rotation, Quat::IDENTITY) <= cap + EPS);
        }
        // Compare subdivision without activating the nonlinear angle limit.
        let mut whole = saved.clone();
        let mut halves = saved;
        config.max_angle = Radians::from_radians(PI);
        let mut sample = |state: &mut HitReactionState, step| {
            pose.reset_to_rest(&rig, Affine3A::IDENTITY).unwrap();
            step_hit_reaction(&rig, &mut pose, &config, state, step);
            pose.local(BoneId(1)).rotation
        };
        let a = sample(&mut whole, dt);
        sample(&mut halves, dt * 0.5);
        let b = sample(&mut halves, dt * 0.5);
        prop_assert!(quat_angle_between(a, b) < 1e-5);
    }
}

#[test]
fn stationary_reverse_and_invalid_samples_are_deterministic() {
    let coord = CoordSystem::default();
    let rig = chain(coord);
    let mut pose = Pose::from_rest(&rig);
    let mut input = OrientationWarpInput {
        forward_ws: coord.forward,
        velocity_ws: Vec3::ZERO,
        alpha: 1.0,
    };
    assert_eq!(
        solve_orientation_warp(&rig, &mut pose, &orientation(), &input),
        Radians::ZERO
    );
    input.velocity_ws = -coord.forward;
    assert_eq!(
        solve_orientation_warp(&rig, &mut pose, &orientation(), &input).get(),
        PI
    );
    assert!(quat_angle_between(model_rotation(&rig, &mut pose, 2), Quat::IDENTITY) < EPS);
    for distance in [0.0, 1e-12] {
        let end = Transform::from_translation(Vec3::X * distance);
        let config = traversal(end, 0.5);
        let step = warp_root_motion_delta(coord, &config, 0.0, 1.0, end).unwrap();
        assert_eq!(step.translation, config.target.position_ws);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(warp_root_transform(coord, &config, bad, end).is_none());
            let sample = StrideWarpInput {
                pivot_ws: Vec3::ZERO,
                ankle_targets_ws: [Vec3::X; 2],
                velocity_ws: Vec3::splat(bad),
                authored_speed: 1.0,
                alpha: 1.0,
            };
            assert!(solve_stride_warp(coord, &StrideWarpConfig::default(), &sample).is_none());
        }
    }
}

#[test]
fn clone_and_replay_preserves_every_rotation_bit() {
    let rig = chain(CoordSystem::default());
    let config = HitReactionConfig::default();
    let mut state = HitReactionState::new(&rig);
    let tick = |state: &mut HitReactionState, tick: u16| {
        let mut pose = Pose::from_rest(&rig);
        if tick & 7 == 0 {
            let impulse = HitImpulse {
                bone: BoneId(tick % 3),
                angular_velocity_ws: Vec3::new(f32::from(tick), 3.2, -1.0),
            };
            assert!(apply_hit_impulse(&rig, &mut pose, &config, state, impulse));
        }
        assert!(step_hit_reaction(
            &rig,
            &mut pose,
            &config,
            state,
            1.0 / 60.0
        ));
        pose
    };
    for i in 0..16 {
        tick(&mut state, i);
    }
    let mut replay = state.clone();
    let encoded = serde_json::to_vec(&state).unwrap();
    assert_eq!(
        serde_json::from_slice::<HitReactionState>(&encoded).unwrap(),
        state
    );
    for i in 16..100 {
        let a = tick(&mut state, i);
        let b = tick(&mut replay, i);
        assert_eq!(state, replay);
        assert_eq!(
            bytemuck::cast_slice::<_, u32>(a.locals()),
            bytemuck::cast_slice::<_, u32>(b.locals())
        );
    }
}

#[test]
fn ragdoll_handoff_preserves_pose_and_spatial_velocity_at_getup() {
    let rig = chain(CoordSystem::default());
    let mut pose = Pose::from_rest(&rig);
    let mut snapshot = RagdollSnapshot::new(&rig);
    let root = Transform::new(Vec3::Y * 0.2, quat_from_axis_angle(Vec3::X, 0.3), Vec3::ONE);
    assert!(capture_ragdoll_world_poses(
        &rig,
        &mut pose,
        &[Some(root)],
        &mut snapshot
    ));
    let mut rates = [JointVelocity::default(); 3];
    rates[0] = JointVelocity {
        linear: Vec3::X,
        angular: Vec3::Y,
    };
    let config = InertializerConfig::default();
    let mut history = InertializerState::new(&rig, config.mode);
    handoff_ragdoll_to_inertializer(&snapshot, Some(&rates), &mut history).unwrap();
    let incoming = [JointVelocity::default(); 3];
    history.trigger_transition(&config, rig.rest_locals(), Some(&incoming), None);
    let mut sample = |dt| {
        pose.reset_to_rest(&rig, Affine3A::IDENTITY).unwrap();
        history.update(&config, &mut pose, Some(&incoming), dt);
        pose.local(BoneId(0))
    };
    let at_cut = sample(0.0);
    assert!(vec3_length(at_cut.translation - root.translation) < EPS);
    assert!(quat_angle_between(at_cut.rotation, root.rotation) < EPS);
    let dt = 0.0001;
    let next = sample(dt);
    let linear = (next.translation - at_cut.translation) / dt;
    let angular = quat_differentiate_angular_velocity(next.rotation, at_cut.rotation, dt);
    assert!(vec3_length(linear - rates[0].linear) < 0.005, "{linear:?}");
    assert!(
        vec3_length(angular - rates[0].angular) < 0.005,
        "{angular:?}"
    );
}

#[test]
fn every_hot_path_is_allocation_free_from_the_first_call() {
    let coord = CoordSystem::default();
    let rig = chain(coord);
    let mut pose = Pose::from_rest(&rig);
    pose.set_root(Affine3A::from_translation(Vec3::Y));
    let heading = OrientationWarpInput {
        forward_ws: coord.forward,
        velocity_ws: Vec3::X,
        alpha: 0.6,
    };
    let stride = StrideWarpInput {
        pivot_ws: Vec3::Y,
        ankle_targets_ws: [-Vec3::X, Vec3::X],
        velocity_ws: Vec3::X * 1.5,
        authored_speed: 1.0,
        alpha: 1.0,
    };
    let strides = StrideWarpConfig {
        max_pelvis_drop: 0.1,
        ..Default::default()
    };
    let clip = traversal(Transform::IDENTITY, 0.7);
    let config = HitReactionConfig::default();
    let mut state = HitReactionState::new(&rig);
    let mut saved = HitReactionState::new(&rig);
    let hit = HitImpulse {
        bone: BoneId(1),
        angular_velocity_ws: Vec3::Z * 3.0,
    };
    let mut snapshot = RagdollSnapshot::new(&rig);
    let mut history = InertializerState::new(&rig, TransitionMode::Spring);
    let world = [Some(Transform::from_translation(Vec3::X)); 3];
    let velocities = [JointVelocity::default(); 3];
    for _ in 0..3 {
        let yaw = assert_zero_allocs("solve_orientation_warp", || {
            solve_orientation_warp(&rig, &mut pose, &orientation(), &heading)
        });
        assert_ne!(yaw, Radians::ZERO);
        let goals = assert_zero_allocs("solve_stride_warp", || {
            solve_stride_warp(coord, &strides, &stride)
        })
        .unwrap();
        assert_eq!(goals.scale, 1.5);
        assert_zero_allocs("warp_root_transform", || {
            warp_root_transform(coord, &clip, 0.5, Transform::IDENTITY)
        })
        .unwrap();
        assert_zero_allocs("warp_root_motion_delta", || {
            warp_root_motion_delta(coord, &clip, 0.2, 0.8, Transform::IDENTITY)
        })
        .unwrap();
        assert!(assert_zero_allocs("apply_hit_impulse", || {
            apply_hit_impulse(&rig, &mut pose, &config, &mut state, hit)
        }));
        assert!(assert_zero_allocs("step_hit_reaction", || {
            step_hit_reaction(&rig, &mut pose, &config, &mut state, 0.016)
        }));
        assert_zero_allocs("copy_from", || saved.copy_from(&state));
        assert!(assert_zero_allocs("is_active", || saved.is_active()));
        assert_zero_allocs("reset", || saved.reset());
        assert!(assert_zero_allocs("capture_ragdoll_local_poses", || {
            capture_ragdoll_local_poses(&pose, Some(&[BoneId(0)]), &mut snapshot)
        }));
        assert!(assert_zero_allocs("capture_ragdoll_world_poses", || {
            capture_ragdoll_world_poses(&rig, &mut pose, &world, &mut snapshot)
        }));
        assert_eq!(
            assert_zero_allocs("locals", || snapshot.locals()),
            pose.locals()
        );
        pose.reset_to_rest(&rig, Affine3A::IDENTITY).unwrap();
        assert!(assert_zero_allocs("blend_ragdoll_to_pose", || {
            blend_ragdoll_to_pose(&rig, &mut pose, &snapshot, 0.4)
        }));
        assert_zero_allocs("handoff_ragdoll_to_inertializer", || {
            handoff_ragdoll_to_inertializer(&snapshot, Some(&velocities), &mut history)
        })
        .unwrap();
    }
}
