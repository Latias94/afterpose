use afterpose::{
    BoneId, Pose, PoseError, Skeleton, SkeletonBuilder, Transform,
    ik::apply_end_effector_rotation,
    math::{extract_rotation_or_identity, quat_dot, quat_from_axis_angle, quat_slerp},
    pipeline::PosePipeline,
};
use glam::{Affine3A, Mat4, Quat, Vec3};

mod origin;
mod springs;

fn chain(count: usize) -> Skeleton {
    let mut builder = SkeletonBuilder::new(Default::default());
    let mut parent = None;
    for _ in 0..count {
        parent = Some(builder.add_bone(parent, Transform::from_translation(Vec3::Y)));
    }
    builder.build().unwrap().0
}

#[test]
fn gather_and_rebase_preserve_cache_and_scatter_contracts() {
    let skeleton = chain(66);
    let mut pose = Pose::from_rest(&skeleton);
    let root = Affine3A::from_scale_rotation_translation(
        Vec3::new(2., 1., 0.5),
        quat_from_axis_angle(Vec3::Y, 0.7),
        Vec3::X,
    );
    pose.set_local_translation(&skeleton, BoneId(65), Vec3::ZERO);
    assert!(pose.has_dirty_locals());
    let mut calls = 0;
    PosePipeline::new(&skeleton, &mut pose, 0.).gather_with(root, |b| {
        assert_eq!(b.index(), calls);
        calls += 1;
        Transform::from_translation(Vec3::Y * 0.25)
    });
    assert_eq!(calls, 66);
    assert_eq!(pose.root(), root);
    assert!(!pose.has_dirty_locals());
    assert!(pose.models_if_synced().is_none());
    assert_eq!(
        pose.refresh_all_and_models(&skeleton)[65].translation.y,
        16.5
    );
    let original = pose.models_if_synced().unwrap().to_vec();
    for d in [Vec3::NAN, Vec3::ZERO] {
        pose.shift_origin(d);
    }
    assert_eq!(pose.models_if_synced().unwrap(), original);
    pose.set_local_translation(&skeleton, BoneId(64), Vec3::Z);
    let delta = Vec3::new(1000., -500., 250.);
    pose.shift_origin(delta);
    assert!(pose.model_if_synced(BoneId(63)).is_none());
    assert!(pose.model_if_synced(BoneId(64)).is_none());
    assert!(pose.dirty_locals_iter().eq([BoneId(64)]));
    let mut fresh = Pose::from_rest(&skeleton);
    fresh
        .reset_from_locals(Affine3A::from_translation(delta) * root, pose.locals())
        .unwrap();
    assert_eq!(
        pose.refresh_all_and_models(&skeleton),
        fresh.refresh_all_and_models(&skeleton)
    );
    pose.shift_origin(-delta);
    assert!(pose.models_if_synced().is_none());
    pose.reset_from_fn(root, |b| skeleton.rest_local(b));
    assert!(!pose.has_dirty_locals());
    assert_eq!(pose.locals(), skeleton.rest_locals());
    assert!(pose.models_if_synced().is_none());
}

#[test]
fn palette_preserves_slot_order_space_and_lazy_refresh() {
    let sk = chain(5);
    let mut p = Pose::from_rest(&sk);
    let space = Affine3A::from_rotation_translation(quat_from_axis_angle(Vec3::Z, 0.4), Vec3::Y);
    let root = Affine3A::from_translation(Vec3::Z);
    for indices in [&[2, 0][..], &[1, 1], &[2, 0, 1], &[3, 2, 0, 4, 1], &[]] {
        let bones: Vec<_> = indices.iter().copied().map(BoneId).collect();
        let binds: Vec<_> = (0..bones.len())
            .map(|i| Affine3A::from_translation(Vec3::X * (1 + i) as f32))
            .collect();
        let mut affines = vec![Affine3A::IDENTITY; bones.len()];
        let mut matrices = vec![Mat4::ZERO; bones.len()];
        p.set_root(root);
        p.write_skin_affines_mapped(&sk, space, &bones, &binds, &mut affines)
            .unwrap();
        assert_eq!(p.models_if_synced().is_some(), bones.len() >= 3);
        p.set_root(root);
        p.write_skin_matrices_mapped(&sk, space, &bones, &binds, &mut matrices)
            .unwrap();
        assert_eq!(p.models_if_synced().is_some(), bones.len() >= 3);
        for (slot, bone) in bones.iter().enumerate() {
            let model = root * sk.rest_models()[bone.index()];
            let expected = space * model * binds[slot];
            assert_eq!(affines[slot], expected);
            assert_eq!(matrices[slot], Mat4::from(expected));
        }
    }
}

#[test]
fn both_palette_formats_validate_atomically_in_order() {
    let sk = chain(5);
    let short = chain(4);
    let mut p = Pose::from_rest(&sk);
    p.set_root(Affine3A::IDENTITY);
    let bones = [BoneId(0), BoneId(5)];
    let id = Affine3A::IDENTITY;
    let mismatch = |expected, actual| PoseError::BoneCountMismatch { expected, actual };
    for (rig, binds, len, error) in [
        (&short, 1, 1, mismatch(5, 4)),
        (&sk, 1, 1, mismatch(2, 1)),
        (&sk, 2, 1, mismatch(2, 1)),
        (
            &sk,
            2,
            2,
            PoseError::InvalidBone {
                bone: BoneId(5),
                len: 5,
            },
        ),
    ] {
        let mut a = [id; 2];
        let mut m = [Mat4::ZERO; 2];
        let inv = &[id; 2][..binds];
        assert_eq!(
            p.write_skin_affines_mapped(rig, id, &bones, inv, &mut a[..len]),
            Err(error)
        );
        assert_eq!(
            p.write_skin_matrices_mapped(rig, id, &bones, inv, &mut m[..len]),
            Err(error)
        );
        assert_eq!(a, [id; 2]);
        assert_eq!(m, [Mat4::ZERO; 2]);
        assert!(p.is_model_dirty(BoneId(0)));
    }
}

#[test]
fn end_effector_aligns_extracted_fk_even_under_reflection_and_shear() {
    let sk = chain(3);
    let bone = BoneId(1);
    let target = quat_from_axis_angle(Vec3::new(0.6, 0., 0.8), 1.3);
    let start = quat_from_axis_angle(Vec3::Z, -0.55);
    for (scale, angle) in [
        (Vec3::ONE, 0.),
        (Vec3::ONE, 0.7),
        (Vec3::new(0.5, 2., 3.), 0.7),
        (Vec3::new(2., -1., 0.75), -0.4),
        (Vec3::splat(1e8), 0.4),
    ] {
        for local_scale in [Vec3::ONE, Vec3::new(2., 3., 0.5), Vec3::new(-1., 1., -2.)] {
            let mut p = Pose::from_rest(&sk);
            p.set_root(Affine3A::from_scale(scale));
            p.set_local_rotation(&sk, BoneId(0), quat_from_axis_angle(Vec3::Y, angle));
            p.set_local(&sk, bone, Transform::new(Vec3::Y, start, local_scale));
            p.refresh_all(&sk);
            let mut partial = p.clone();
            assert!(apply_end_effector_rotation(
                &sk,
                &mut p,
                bone,
                -target * 2.,
                1.
            ));
            assert!(p.is_model_dirty(BoneId(2)));
            assert_eq!(p.local(bone).scale, local_scale);
            let actual = extract_rotation_or_identity(p.model_lazy(&sk, bone).matrix3);
            assert!(
                quat_dot(actual, target).abs() > 0.999999,
                "{scale:?} {local_scale:?} {actual:?}"
            );
            assert!(apply_end_effector_rotation(
                &sk,
                &mut partial,
                bone,
                target,
                0.5
            ));
            let expected = quat_slerp(start, p.local(bone).rotation, 0.5);
            assert!(quat_dot(partial.local(bone).rotation, expected) > 0.999999);
        }
    }
}

#[test]
fn root_effector_accepts_small_nonzero_targets_and_rejects_trial_overflow() {
    let sk = chain(1);
    let mut pose = Pose::from_rest(&sk);
    let bone = BoneId(0);
    let target = quat_from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_2);
    assert!(apply_end_effector_rotation(
        &sk,
        &mut pose,
        bone,
        target * 1e-25,
        2.
    ));
    assert!(quat_dot(pose.local(bone).rotation, target) > 0.999999);

    pose.set_root(Affine3A::from_scale(Vec3::new(20., 1., 1.)));
    let initial = Transform::from_scale(Vec3::new(1., 2e37, 1.));
    pose.reset_from_fn(pose.root(), |_| initial);
    pose.refresh_all(&sk);
    assert!(!apply_end_effector_rotation(
        &sk, &mut pose, bone, target, 1.
    ));
    assert_eq!(pose.local(bone), initial);
    assert!(!pose.has_dirty_locals());
    assert!(pose.models_if_synced().is_some());
}

#[test]
fn end_effector_failures_and_zero_weight_preserve_dirty_ancestors() {
    let sk = chain(2);
    let mut pose = Pose::from_rest(&sk);
    let bone = BoneId(1);
    let q = Quat::IDENTITY;
    let zero = Quat::from_xyzw(0., 0., 0., 0.);
    for (b, goal, w, ok) in [
        (bone, q, 0., true),
        (bone, q, -1., true),
        (BoneId::NONE, q, 1., false),
        (bone, q, f32::NAN, false),
        (bone, zero, 1., false),
        (bone, Quat::NAN, 1., false),
    ] {
        assert_eq!(apply_end_effector_rotation(&sk, &mut pose, b, goal, w), ok);
        assert!(pose.models_if_synced().is_some());
        assert!(!pose.has_dirty_locals());
    }
    assert!(!apply_end_effector_rotation(
        &chain(3),
        &mut pose,
        bone,
        q,
        1.
    ));
    for root in [
        Affine3A::from_scale(Vec3::X),
        Affine3A::from_translation(Vec3::NAN),
    ] {
        pose.set_root(root);
        assert!(!apply_end_effector_rotation(&sk, &mut pose, bone, q, 1.));
        assert!(pose.is_model_dirty(BoneId(0)));
        assert_eq!(pose.locals(), sk.rest_locals());
        assert!(!pose.has_dirty_locals());
    }
}

#[test]
fn interrupted_gather_marks_even_the_unvisited_tail_dirty() {
    let sk = chain(66);
    let mut pose = Pose::from_rest(&sk);
    let result = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
        pose.reset_from_fn(Affine3A::IDENTITY, |bone| {
            assert_ne!(bone, BoneId(1));
            Transform::from_translation(Vec3::X)
        });
    }));
    assert!(result.is_err());
    assert!(pose.has_dirty_locals());
    assert!(pose.dirty_locals_iter().eq((0..66).map(BoneId)));
    assert!((0..66).all(|i| pose.is_model_dirty(BoneId(i))));
    assert_eq!(
        pose.model_lazy(&sk, BoneId(1)).translation,
        (Vec3::X + Vec3::Y).into()
    );
    pose.reset_from_fn(Affine3A::IDENTITY, |id| sk.rest_local(id));
    assert!(!pose.has_dirty_locals());
}

#[test]
fn invalid_pose_writes_panic_before_mutation() {
    let sk = chain(3);
    let mut pose = Pose::from_rest(&sk);
    pose.set_local_rotation(&sk, BoneId(0), Quat::IDENTITY * 2.);
    let before = pose.clone();
    for (rig, id) in [
        (chain(2), BoneId(1)),
        (chain(4), BoneId(1)),
        (chain(3), BoneId(3)),
        (chain(3), BoneId::NONE),
    ] {
        for op in 0..if rig.len() == sk.len() { 4 } else { 5 } {
            let result = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| match op {
                0 => pose.set_local(&rig, id, Transform::IDENTITY),
                1 => pose.set_local_rotation(&rig, id, -Quat::IDENTITY),
                2 => pose.set_local_translation(&rig, id, Vec3::Z),
                3 => pose.set_local_and_model_inline(
                    &rig,
                    id,
                    Transform::IDENTITY,
                    Affine3A::IDENTITY,
                ),
                _ => pose.finalize_rotations(&rig),
            }));
            assert!(result.is_err());
            assert_eq!(pose.locals(), before.locals());
            assert!(pose.dirty_locals_iter().eq(before.dirty_locals_iter()));
            assert_eq!(pose.models_if_synced(), before.models_if_synced());
            for i in (0..3).map(BoneId) {
                assert_eq!(pose.model_if_synced(i), before.model_if_synced(i));
            }
        }
    }
}

#[test]
fn inline_write_cleans_last_dirty_model_and_repeated_writes_are_idempotent() {
    for n in [1, 2, 130] {
        let sk = chain(n);
        let mut pose = Pose::from_rest(&sk);
        pose.set_root(Affine3A::IDENTITY);
        let leaf = BoneId((n - 1) as u16);
        if n > 1 {
            pose.refresh_range(&sk, BoneId(0), BoneId(leaf.0 - 1));
        }
        assert!(pose.models_if_synced().is_none());
        for _ in 0..2 {
            pose.set_local_and_model_inline(
                &sk,
                leaf,
                sk.rest_local(leaf),
                sk.rest_models()[n - 1],
            );
            assert_eq!(pose.models_if_synced().unwrap(), sk.rest_models());
        }
    }
}

#[test]
fn independent_roots_stay_dirty_across_bitmap_words_until_the_last_refresh() {
    let mut b = SkeletonBuilder::new(Default::default());
    for _ in 0..193 {
        b.add_bone(None, Transform::IDENTITY);
    }
    let sk = b.build().unwrap().0;
    let mut pose = Pose::from_rest(&sk);
    pose.set_root(Affine3A::from_translation(Vec3::X));
    for i in 0..192 {
        assert!(pose.models_if_synced().is_none());
        if i % 2 == 0 {
            pose.refresh_subtree(&sk, BoneId(i));
        } else {
            pose.model_lazy(&sk, BoneId(i));
        }
    }
    let mut dst = Pose::from_rest(&sk);
    dst.copy_from(&pose.clone());
    assert!(dst.models_if_synced().is_none());
    dst.model_lazy(&sk, BoneId(192));
    assert!(
        dst.models_if_synced()
            .unwrap()
            .iter()
            .all(|m| *m == dst.root())
    );
}

proptest::proptest! {
    #[test]
    fn overlapping_dirty_ranges_match_a_per_bone_oracle(ops in proptest::collection::vec((0..130u16, 0..4u8), 1..80)) {
        let sk = chain(130);
        let mut pose = Pose::from_rest(&sk);
        let mut dirty = [false; 130];
        for (i, op) in ops {
            let id = BoneId(i);
            match op {
                0 => { pose.set_local(&sk, id, sk.rest_local(id)); dirty[id.index()..].fill(true); }
                1 => { pose.model_lazy(&sk, id); dirty[..=id.index()].fill(false); }
                2 => { pose.refresh_subtree(&sk, id); dirty.fill(false); }
                _ => { pose.set_root(Affine3A::IDENTITY); dirty.fill(true); }
            }
            assert_eq!(pose.models_if_synced().is_none(), dirty.contains(&true));
            for (j, expected) in dirty.iter().enumerate() {
                assert_eq!(pose.is_model_dirty(BoneId(j as u16)), *expected);
            }
        }
        pose.refresh_all(&sk);
        assert_eq!(pose.models_if_synced().unwrap(), sk.rest_models());
    }
}

#[test]
fn skeleton_snapshot_preserves_dfs_indices_and_canonicalizes_padding() {
    let mut builder = SkeletonBuilder::new(Default::default());
    for (i, parent) in [None, Some(0), None, Some(2)].into_iter().enumerate() {
        builder.add_bone(
            parent,
            Transform {
                _pad0: f32::NAN,
                _pad1: -123.,
                ..Transform::from_translation(Vec3::X * i as f32)
            },
        );
    }
    let sk = builder.build().unwrap().0;
    for t in sk.rest_locals() {
        assert_eq!([t._pad0.to_bits(), t._pad1.to_bits()], [0; 2]);
    }
    let mut dto = serde_json::to_value(&sk).unwrap();
    assert_eq!(serde_json::from_value::<Skeleton>(dto.clone()).unwrap(), sk);
    for parents in [
        serde_json::json!([null, null, 0, 1]),
        serde_json::json!([1, null, 1, 2]),
        serde_json::json!([null, 0, null]),
    ] {
        dto["parents"] = parents;
        assert!(serde_json::from_value::<Skeleton>(dto.clone()).is_err());
    }
}
