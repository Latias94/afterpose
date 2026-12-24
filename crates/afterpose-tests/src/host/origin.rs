use afterpose::{
    BoneId, CarrierId, CoordSystem, NoopDebugSink, Pose, RaycastHit, SkeletonBuilder, SpatialQuery,
    Transform, foot_ik::*,
};
use afterpose_motion_matching::{
    TrajectoryPoint, TrajectoryPredictorConfig, TrajectoryPredictorState,
};
use glam::{Affine3A, Quat, Vec3};

const DELTA: Vec3 = Vec3::new(1000., -500., 250.);

struct Floor {
    position: Vec3,
    id: Option<CarrierId>,
}

impl SpatialQuery for Floor {
    fn cast_ray(&self, origin: Vec3, dir: Vec3, max: f32) -> Option<RaycastHit> {
        let distance = (self.position.y - origin.y) / dir.y;
        (0.0..=max).contains(&distance).then_some(RaycastHit {
            distance,
            point: origin + dir * distance,
            normal: Vec3::Y,
            carrier_id: self.id,
        })
    }
    fn carrier_transform(&self, id: CarrierId) -> Option<Affine3A> {
        (self.id == Some(id)).then_some(Affine3A::from_translation(self.position))
    }
}

fn biped(hip_offset: f32) -> (afterpose::Skeleton, FootPlantingConfig) {
    let mut builder = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
    let root = builder.add_bone(None, Transform::IDENTITY);
    let pelvis = builder.add_bone(Some(root), Transform::from_translation(Vec3::Y));
    for x in [-hip_offset, hip_offset] {
        let hip = builder.add_bone(Some(pelvis), Transform::from_translation(Vec3::X * x));
        let knee = builder.add_bone(
            Some(hip),
            Transform::from_translation(Vec3::new(0., -0.4375, -0.1875)),
        );
        builder.add_bone(
            Some(knee),
            Transform::from_translation(Vec3::new(0., -0.4375, 0.1875)),
        );
    }
    let sk = builder.build().unwrap().0;
    let cfg = FootPlantingConfig {
        pelvis: BoneId(1),
        legs: [2, 5].map(|i| LegConfig {
            hip: BoneId(i),
            knee: BoneId(i + 1),
            ankle: BoneId(i + 2),
            sole_height: 0.125,
            ..Default::default()
        }),
        ..Default::default()
    };
    (sk, cfg)
}

#[test]
fn planted_feet_follow_static_ground_and_a_moving_deck_across_rebases() {
    let (sk, cfg) = biped(0.125);
    for id in [None, Some(CarrierId(123))] {
        let step = |state: &mut FootPlantingState, shift: Vec3, frame: i32| {
            let movement = if id.is_some() {
                Vec3::X * (frame as f32 / 64.)
            } else {
                Vec3::ZERO
            };
            let floor = Floor {
                id,
                position: shift + movement + Vec3::Y * 0.03125,
            };
            let mut p = Pose::from_rest(&sk);
            p.shift_origin(shift);
            let plan = step_foot_planting(
                &sk,
                &mut p,
                &cfg,
                state,
                &floor,
                [Some(true); 2],
                1. / 60.,
                &mut NoopDebugSink,
            );
            assert!(plan.legs.iter().all(|leg| leg.locked));
            cfg.legs
                .map(|leg| Vec3::from(p.model_lazy(&sk, leg.ankle).translation))
        };
        let mut live = FootPlantingState::default();
        for frame in 0..4 {
            step(&mut live, Vec3::ZERO, frame);
        }
        assert_ne!(live.pelvis_offset, 0.);
        let mut rebased = live;
        rebased.shift_origin(DELTA);
        assert_eq!(rebased.pelvis_velocity, live.pelvis_velocity);
        for (a, b) in live.foot_locks.iter().zip(&rebased.foot_locks) {
            assert_eq!(a.carrier_id, id);
            assert_eq!(
                b.anchor_local,
                if id.is_some() {
                    a.anchor_local
                } else {
                    a.anchor_local + DELTA
                }
            );
            assert_eq!(b.prev_raw_ankle, a.prev_raw_ankle + DELTA);
            assert_eq!(b.prev_free_goal, a.prev_free_goal + DELTA);
            assert_eq!(b.prev_ankle_local, a.prev_ankle_local);
            assert_eq!(b.contact_vel, a.contact_vel);
        }
        for frame in 4..8 {
            let expected = step(&mut live, Vec3::ZERO, frame);
            let actual = step(&mut rebased, DELTA, frame);
            assert_eq!(rebased.pelvis_offset, live.pelvis_offset);
            assert_eq!(rebased.foot_weights, live.foot_weights);
            for i in 0..2 {
                assert_eq!(
                    rebased.foot_locks[i].contact_pos,
                    live.foot_locks[i].contact_pos + DELTA
                );
                assert_eq!(
                    rebased.foot_locks[i].contact_vel,
                    live.foot_locks[i].contact_vel
                );
                assert!(actual[i].abs_diff_eq(expected[i] + DELTA, 1.3e-4));
            }
        }
    }
}

#[test]
fn lock_preserves_residuals_and_resets_on_overflow() {
    let mut lock = FootLockState {
        initialized: true,
        offset_pos: Vec3::X,
        offset_vel: Vec3::Z,
        normal_ws: Vec3::Y,
        contact_pos: Vec3::splat(f32::MAX),
        ..Default::default()
    };
    let original = lock;
    lock.shift_origin(Vec3::NAN);
    assert_eq!(lock, original);
    lock.shift_origin(DELTA);
    assert_eq!(lock.offset_pos, original.offset_pos);
    assert_eq!(lock.offset_vel, original.offset_vel);
    assert_eq!(lock.normal_ws, original.normal_ws);
    let mut state = FootPlantingState {
        foot_locks: [FootLockState::default(), lock],
        foot_weights: [0., 1.],
        ..Default::default()
    };
    state.shift_origin(Vec3::splat(f32::MAX));
    assert_eq!(state, FootPlantingState::default());
    lock.shift_origin(Vec3::splat(f32::MAX));
    assert_eq!(lock, FootLockState::default());
    lock.shift_origin(DELTA);
    assert_eq!(lock, FootLockState::default());
}

#[test]
fn root_local_predictions_remain_bit_exact_for_representable_offsets() {
    let config = TrajectoryPredictorConfig {
        coord: CoordSystem::RH_Y_UP,
        position_halflife: 0.1,
        rotation_halflife: 0.1,
        horizons_sec: Box::new([0.125, 0.5, 1.]),
    };
    let mut state = TrajectoryPredictorState {
        position: Vec3::new(0.5, 0., -1.),
        velocity: Vec3::new(1., 0., -2.),
        ..Default::default()
    };
    let predict = |s: &TrajectoryPredictorState| {
        let mut out = [TrajectoryPoint::default(); 3];
        s.predict_into(&config, s.velocity, Quat::IDENTITY, &mut out);
        out.map(|sample| {
            let (offset, heading) = sample.root_local(s, config.coord);
            (offset.map(f32::to_bits), heading.map(f32::to_bits))
        })
    };
    let before = predict(&state);
    assert_eq!(before[2].0, [1.0f32.to_bits(), 2.0f32.to_bits()]);
    let original = state;
    state.shift_origin(DELTA);
    assert_eq!(
        state,
        TrajectoryPredictorState {
            position: original.position + DELTA,
            ..original
        }
    );
    assert_eq!(before, predict(&state));
    state.position = Vec3::splat(f32::MAX);
    state.shift_origin(Vec3::NAN);
    state.shift_origin(Vec3::splat(f32::MAX));
    assert_eq!(state.position, Vec3::splat(f32::MAX));
}

#[test]
fn rebase_recomputes_identical_fk_and_foot_locks_from_every_cache_state() {
    // The hip offset loses low bits if added to the old root before rebasing.
    let (sk, cfg) = biped(0.13);
    let mut dirty = Pose::from_rest(&sk);
    dirty.set_root(Affine3A::from_translation(Vec3::X * 256.));
    let mut partial = dirty.clone();
    partial.model_lazy(&sk, cfg.legs[0].ankle);
    let mut clean = dirty.clone();
    clean.refresh_all(&sk);
    let floor = Floor {
        position: Vec3::ZERO,
        id: None,
    };
    let run = |mut pose: Pose| {
        pose.shift_origin(-256. * Vec3::X);
        assert!((0..sk.len()).all(|i| pose.is_model_dirty(BoneId(i as u16))));
        let fk: Vec<_> = pose
            .refresh_all_and_models(&sk)
            .iter()
            .map(|m| m.to_cols_array().map(f32::to_bits))
            .collect();
        assert_eq!(pose.models_if_synced().unwrap(), sk.rest_models());
        let mut state = FootPlantingState::default();
        let plan = step_foot_planting(
            &sk,
            &mut pose,
            &cfg,
            &mut state,
            &floor,
            [Some(true); 2],
            1. / 60.,
            &mut NoopDebugSink,
        );
        assert!(plan.legs.iter().all(|leg| leg.hit && leg.locked));
        (fk, state, plan)
    };
    let expected = run(dirty);
    assert_eq!(run(clean), expected);
    assert_eq!(run(partial), expected);
}

#[test]
fn overflowing_root_rebase_preserves_root_cache_and_writeback() {
    let sk = super::chain(3);
    let mut p = Pose::from_rest(&sk);
    let root = Affine3A::from_translation(Vec3::X * f32::MAX);
    p.set_root(root);
    p.set_local_translation(&sk, BoneId(2), Vec3::Z);
    let cached = p.model_lazy(&sk, BoneId(1));
    for delta in [Vec3::new(f32::MAX, 1., 0.), Vec3::INFINITY, Vec3::NAN] {
        p.shift_origin(delta);
        assert_eq!(p.root(), root);
        assert_eq!(p.model_if_synced(BoneId(1)), Some(cached));
        assert!(p.is_model_dirty(BoneId(2)));
        assert!(p.dirty_locals_iter().eq([BoneId(2)]));
    }
}
