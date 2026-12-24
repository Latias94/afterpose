use afterpose::math::{
    extract_rotation_or_identity, quat_from_axis_angle, quat_from_rotation_arc, quat_mul,
    quat_mul_vec3, vec3_cross, vec3_dot, vec3_length,
};
use afterpose::retarget::{
    HumanoidBone::*,
    TranslationRetargetMode::{AbsoluteDelta, ScaledAbsolute, ScaledDelta},
    *,
};
use afterpose::{BoneId, CoordSystem, Pose, Skeleton, SkeletonBuilder, Transform};
use afterpose_tests::fixtures::Humanoid64;
use core::f32::consts::{FRAC_PI_2, FRAC_PI_4};
use glam::{Affine3A, Quat, Vec3};

fn chain(coord: CoordSystem, locals: &[Transform]) -> Skeleton {
    let mut builder = SkeletonBuilder::new(coord);
    let mut parent = None;
    for &local in locals {
        parent = Some(builder.add_bone(parent, local));
    }
    builder.build().unwrap().0
}

fn profile(slots: &[HumanoidBone]) -> HumanoidProfile {
    let mut p = HumanoidProfile::default();
    for (i, &slot) in slots.iter().enumerate() {
        p.set(slot, BoneId(i as u16));
    }
    p
}

fn config(slots: &[HumanoidBone]) -> RetargetConfig {
    RetargetConfig {
        src_profile: profile(slots),
        tgt_profile: profile(slots),
        ..Default::default()
    }
}

fn solve(src: &Skeleton, tgt: &Skeleton, pose: &Pose, config: &RetargetConfig) -> Pose {
    let map = RetargetMap::build(src, tgt, config).unwrap();
    let mut result = Pose::from_rest(tgt);
    retarget_pose(&map, pose, &mut result, &mut RetargetScratch::new(&map)).unwrap();
    result
}

fn point(pose: &Pose, id: u16) -> Vec3 {
    pose.model_if_synced(BoneId(id)).unwrap().translation.into()
}

#[track_caller]
fn near(a: Vec3, b: Vec3) {
    assert!(
        a.is_finite() && b.is_finite() && vec3_length(a - b) < 1e-5,
        "{a:?} vs {b:?}"
    );
}

#[track_caller]
fn near_model(a: Affine3A, b: Affine3A) {
    for (x, y) in a.to_cols_array().into_iter().zip(b.to_cols_array()) {
        assert!((x - y).abs() < 1e-5, "{a:?} vs {b:?}");
    }
}

#[test]
fn identity_64_bones_unsorted_extras_and_dirty_fk() {
    let rig = Humanoid64::build();
    let skel = &rig.skeleton;
    let mut cfg = RetargetConfig::default();
    cfg.src_profile.set(Hips, rig.pelvis);
    cfg.tgt_profile = cfg.src_profile;
    let mut src = Pose::from_rest(skel);
    for i in (0..skel.len()).rev() {
        let id = BoneId(i as u16);
        let mut local = skel.rest_local(id);
        local.rotation =
            quat_from_axis_angle(Vec3::new(i as f32, -1., 3.), i as f32 * 0.077 - 0.35);
        if id == rig.pelvis {
            local.translation += Vec3::new(-0.17, 0.12, 0.32);
        } else {
            cfg.extra_pairs.push(BonePairConfig {
                src: id,
                tgt: id,
                translation: TranslationRetargetMode::None,
            });
        }
        src.set_local(skel, id, local);
    }
    let result = solve(skel, skel, &src, &cfg);
    assert!(src.models_if_synced().is_none());
    for (&a, &b) in result
        .models_if_synced()
        .unwrap()
        .iter()
        .zip(src.refresh_all_and_models(skel))
    {
        near_model(a, b);
    }
    let clean = solve(skel, skel, &src, &cfg);
    assert_eq!(
        bytemuck::cast_slice::<_, u8>(clean.locals()),
        bytemuck::cast_slice::<_, u8>(result.locals())
    );
}

#[test]
fn t_and_a_pose_distinct_local_axes_and_explicit_reference() {
    let coord = CoordSystem::RH_Y_UP;
    let arm = |angle, offset| {
        chain(
            coord,
            &[
                Transform::from_rotation(quat_from_axis_angle(Vec3::Z, angle)),
                Transform::from_translation(offset),
                Transform::from_translation(offset),
            ],
        )
    };
    let src = arm(-FRAC_PI_2, Vec3::Y);
    let tgt = arm(-FRAC_PI_4, Vec3::X);
    let mut cfg = config(&[RightUpperArm, RightLowerArm, RightHand]);
    let mut input = Pose::from_rest(&src);
    let rest = solve(&src, &tgt, &input, &cfg);
    for (&a, &b) in rest
        .models_if_synced()
        .unwrap()
        .iter()
        .zip(tgt.rest_models())
    {
        near_model(a, b);
    }
    cfg.tgt_reference_pose = Some(align_arm_rest_pose_to_tpose(&tgt, &cfg.tgt_profile).unwrap());
    near(point(&solve(&src, &tgt, &input, &cfg), 2), Vec3::X * 2.);
    let forward = quat_from_axis_angle(coord.up, FRAC_PI_2);
    input.set_local_rotation(
        &src,
        BoneId(0),
        quat_mul(forward, src.rest_local(BoneId(0)).rotation),
    );
    let raised = solve(&src, &tgt, &input, &cfg);
    near(point(&raised, 1), coord.forward);
    near(point(&raised, 2), coord.forward * 2.);
    let reverse = RetargetConfig {
        src_reference_pose: cfg.tgt_reference_pose.take(),
        ..cfg
    };
    let back = solve(&tgt, &src, &raised, &reverse);
    near(point(&back, 2), coord.forward * 2.);
}

#[test]
fn reflection_preserves_physical_lean_yaw_and_both_arm_raises() {
    let s = CoordSystem::LH_Z_UP;
    let src = chain(s, &[Transform::from_translation(s.up)]);
    for t in [
        CoordSystem::RH_Y_UP,
        CoordSystem::RH_Y_UP_POS_Z,
        CoordSystem::LH_Y_UP,
    ] {
        let tgt = chain(t, &[Transform::from_translation(t.up)]);
        let basis = |c: CoordSystem| vec3_dot(vec3_cross(c.right(), c.up), c.forward);
        assert_eq!(
            basis(s) * basis(t),
            if s.handedness == t.handedness {
                1.
            } else {
                -1.
            }
        );
        for (from, to, a, b) in [
            (s.up, s.forward, t.up, t.forward),
            (s.forward, s.right(), t.forward, t.right()),
            (s.right(), s.up, t.right(), t.up),
            (-s.right(), s.up, -t.right(), t.up),
        ] {
            let mut input = Pose::from_rest(&src);
            input.set_local_rotation(&src, BoneId(0), quat_from_rotation_arc(from, to));
            input.set_local_translation(&src, BoneId(0), s.up * 1.25 + s.right() * 0.5 + s.forward);
            let out = solve(&src, &tgt, &input, &config(&[Hips]));
            near(quat_mul_vec3(out.local(BoneId(0)).rotation, a), b);
            near(point(&out, 0), t.up * 1.25 + t.right() * 0.5 + t.forward);
        }
    }
}

#[test]
fn omitted_chest_joints_fold_into_neck_and_head() {
    let offsets = [Transform::from_translation(Vec3::Y); 6];
    let src = chain(Default::default(), &offsets);
    let tgt = chain(Default::default(), &offsets[..4]);
    let cfg = RetargetConfig {
        src_profile: profile(&[Hips, Spine, Chest, UpperChest, Neck, Head]),
        tgt_profile: profile(&[Hips, Spine, Neck, Head]),
        ..Default::default()
    };
    let mut input = Pose::from_rest(&src);
    for (i, axis) in [Vec3::Y, Vec3::X, Vec3::Z, Vec3::Y, Vec3::X, Vec3::Y]
        .into_iter()
        .enumerate()
    {
        input.set_local_rotation(&src, BoneId(i as u16), quat_from_axis_angle(axis, 0.31));
    }
    let output = solve(&src, &tgt, &input, &cfg);
    for (s, t) in [(4, 2), (5, 3)] {
        let a = input.model_lazy(&src, BoneId(s));
        let b = output.model_if_synced(BoneId(t)).unwrap();
        near_model(
            Affine3A {
                translation: b.translation,
                ..a
            },
            b,
        );
    }
}

#[test]
fn translations_invert_the_live_parent_and_preserve_unmapped_locals() {
    let loc = Transform::from_translation;
    let src = chain(Default::default(), &[loc(Vec3::new(1., 2., 0.))]);
    let tgt = chain(
        Default::default(),
        &[Transform::IDENTITY, loc(Vec3::new(-1., 1., 0.))],
    );
    let mut input = Pose::from_rest(&src);
    input.set_root(Affine3A::from_translation(Vec3::Z * 2.));
    let parent = Transform::new(
        Vec3::X,
        quat_from_axis_angle(Vec3::Y, 0.4),
        Vec3::new(2., 1., 3.),
    );
    for (mode, expected) in [
        (ScaledDelta { scale: None }, Vec3::new(-1., 1., 1.)),
        (ScaledDelta { scale: Some(1.5) }, Vec3::new(-1., 1., 3.)),
        (ScaledAbsolute, Vec3::new(0.5, 1., 1.)),
        (AbsoluteDelta, Vec3::new(-1., 1., 2.)),
        (TranslationRetargetMode::None, Vec3::new(-1., 1., 0.)),
    ] {
        for preserve in [false, true] {
            let mut cfg = config(&[Hips]);
            cfg.tgt_profile.set(Hips, BoneId(1));
            cfg.preserve_unmapped_target_bones = preserve;
            cfg.hips_translation = mode;
            let mut out = Pose::from_rest(&tgt);
            out.set_local(&tgt, BoneId(0), parent);
            let map = RetargetMap::build(&src, &tgt, &cfg).unwrap();
            retarget_pose(&map, &input, &mut out, &mut RetargetScratch::new(&map)).unwrap();
            let live = if preserve {
                parent
            } else {
                Transform::IDENTITY
            };
            assert_eq!(out.local(BoneId(0)), live);
            let p = if mode == TranslationRetargetMode::None {
                live.to_affine3a().transform_point3(expected)
            } else {
                expected
            };
            near(point(&out, 1), p);
            let q = extract_rotation_or_identity(out.model_if_synced(BoneId(1)).unwrap().matrix3);
            near(quat_mul_vec3(q, Vec3::X), Vec3::X);
        }
    }
}

fn character(scale: f32, arm_scale: f32) -> Skeleton {
    let mut b = SkeletonBuilder::new(Default::default());
    let mut add = |parent, v| b.add_bone(parent, Transform::from_translation(v));
    let hips = add(None, Vec3::Y * scale);
    for sign in [-1., 1.] {
        let thigh = add(Some(hips), Vec3::X * (0.15 * sign * scale));
        let knee = add(Some(thigh), Vec3::new(0., -0.5, -0.22) * scale);
        add(Some(knee), Vec3::new(0., -0.5, 0.22) * scale);
        let shoulder = add(Some(hips), Vec3::new(0.2 * sign, 0.4, 0.) * scale);
        let elbow = add(
            Some(shoulder),
            Vec3::new(0.1 * sign, -0.2, -0.2) * arm_scale,
        );
        add(Some(elbow), Vec3::new(-0.3 * sign, 0.2, -0.2) * arm_scale);
    }
    add(Some(hips), Vec3::Y * (0.85 * scale));
    b.build().unwrap().0
}

fn limbs() -> RetargetConfig {
    let mut cfg = config(&[
        Hips,
        LeftUpperLeg,
        LeftLowerLeg,
        LeftFoot,
        LeftUpperArm,
        LeftLowerArm,
        LeftHand,
        RightUpperLeg,
        RightLowerLeg,
        RightFoot,
        RightUpperArm,
        RightLowerArm,
        RightHand,
        Head,
    ]);
    for side in [HumanoidSide::Left, HumanoidSide::Right] {
        for build in [
            RetargetLimbIk::from_humanoid_leg,
            RetargetLimbIk::from_humanoid_arm,
        ] {
            cfg.ik_limbs
                .push(build(&cfg.src_profile, &cfg.tgt_profile, side).unwrap());
        }
    }
    cfg
}

#[test]
fn half_height_feet_plant_and_longer_arms_meet_at_one_goal() {
    let src = character(1., 1.);
    let tgt = character(0.5, 0.6);
    let mut input = Pose::from_rest(&src);
    let mut cfg = limbs();
    // Raise the hips while keeping the source feet on the floor. Rotation-only
    // leg transfer misses the floor, and the wider reach separates the wrists.
    input.set_local_translation(&src, BoneId(0), Vec3::new(0.1, 1.05, -0.2));
    for foot in [BoneId(3), BoneId(9)] {
        input.set_local_translation(
            &src,
            foot,
            src.rest_local(foot).translation - Vec3::Y * 0.05,
        );
    }
    let output = solve(&src, &tgt, &input, &cfg);
    let hips = Vec3::new(0.05, 0.525, -0.1);
    near(point(&output, 0), hips);
    for (foot, hand, sign) in [(3, 6, -1.), (9, 12, 1.)] {
        near(
            point(&output, foot),
            Vec3::new(hips.x + sign * 0.075, 0., hips.z),
        );
        near(point(&output, hand), hips + Vec3::new(0., 0.24, -0.24));
        assert!(point(&output, foot - 1).z < hips.z);
    }
    for ik in &mut cfg.ik_limbs {
        ik.blend = 0.;
    }
    let off = solve(&src, &tgt, &input, &cfg);
    assert!(point(&off, 3).y > 0.02 && vec3_length(point(&off, 6) - point(&off, 12)) > 0.03);
    cfg.ik_limbs.clear();
    assert_eq!(off.locals(), solve(&src, &tgt, &input, &cfg).locals());
}

#[test]
fn ik_replay_ignores_scratch_history_and_honors_softening_and_blend() {
    let src = character(1., 1.);
    let tgt = character(0.5, 0.6);
    let mut cfg = limbs();
    let mut input = Pose::from_rest(&src);
    let mut out = Pose::from_rest(&tgt);
    for ik in &mut cfg.ik_limbs {
        ik.soften = 0.62;
        ik.soften_curve = afterpose::ik::SoftenCurve::Exponential;
        ik.pole_weight = 0.35;
    }
    let full = solve(&src, &tgt, &input, &cfg);
    assert!(point(&full, 3).y > 0.01);
    for ik in &mut cfg.ik_limbs {
        ik.blend = 0.5;
    }
    let map = RetargetMap::build(&src, &tgt, &cfg).unwrap();
    let mut scratch = RetargetScratch::new(&map);
    retarget_pose(&map, &input, &mut out, &mut scratch).unwrap();
    assert!((0.0..point(&full, 3).y).contains(&point(&out, 3).y));
    let expected = out.clone();
    input.set_local_rotation(&src, BoneId(0), quat_from_axis_angle(Vec3::Y, 1.2));
    retarget_pose(&map, &input, &mut out, &mut scratch).unwrap();
    assert_ne!(out.locals(), expected.locals());
    input.set_local_rotation(&src, BoneId(0), Quat::IDENTITY);
    retarget_pose(&map, &input, &mut out, &mut scratch).unwrap();
    assert_eq!(
        bytemuck::cast_slice::<_, u8>(expected.locals()),
        bytemuck::cast_slice::<_, u8>(out.locals())
    );
}

#[test]
fn names_slots_and_serialized_config_round_trip() {
    let slots = HumanoidBone::ALL;
    let rig = chain(Default::default(), &[Transform::IDENTITY; 55]);
    let names = slots.map(|slot| format!("{slot:?}"));
    let names = names.each_ref().map(String::as_str);
    assert_eq!(auto_map_humanoid_by_names(&rig, &names), profile(&slots));
    assert_eq!(Hips.parent(), None);
    for &slot in &slots[1..] {
        assert!((slot.parent().unwrap() as usize) < slot as usize);
    }
    assert_eq!(RightLittleProximal.parent(), Some(RightHand));
    assert_eq!(LeftUpperArm.parent(), Some(LeftShoulder));
    let aliases = [
        ("mixamorig:Hips", Hips),
        ("Spine_01", Spine),
        ("mixamorig:Spine1", Chest),
        ("mixamorig:LeftArm", LeftUpperArm),
        ("mixamorig:LeftForeArm", LeftLowerArm),
        ("mixamorig:LeftHandPinky2", LeftLittleIntermediate),
        ("mixamorig:RightUpLeg", RightUpperLeg),
        ("thigh_l", LeftUpperLeg),
        ("cAlF_R", RightLowerLeg),
        ("upperarm_r", RightUpperArm),
        ("index_03_r", RightIndexDistal),
        ("clavicle_l", LeftShoulder),
        ("ball_l", LeftToes),
        ("Hand.L", LeftHand),
        ("forearm.R", RightLowerArm),
        ("foot_L", LeftFoot),
        ("rightEye", RightEye),
        ("leftThumbProximal", LeftThumbIntermediate),
        ("leftThumbMetacarpal", LeftThumbProximal),
        ("leftThumbDistal", LeftThumbDistal),
        ("rightThumbProximal", RightThumbProximal),
        ("rightThumbIntermediate", RightThumbIntermediate),
    ];
    assert_eq!(
        auto_map_humanoid_by_names(&rig, &aliases.map(|p| p.0)),
        profile(&aliases.map(|p| p.1))
    );
    assert_eq!(
        auto_map_humanoid_by_names(&rig, &["pelvis", "hips", "upperarm_twist_01_l", "髋"]),
        profile(&[Hips])
    );
    let cfg = limbs();
    let json = serde_json::to_string(&cfg).unwrap();
    assert_eq!(serde_json::from_str::<RetargetConfig>(&json).unwrap(), cfg);
    assert!(serde_json::from_str::<HumanoidProfile>(r#"{"ids":[0]}"#).is_err());
}

#[test]
fn malformed_inputs_are_rejected_before_writing_output() {
    use RetargetError::*;
    let rig = character(1., 1.);
    let error = |cfg: &RetargetConfig| RetargetMap::build(&rig, &rig, cfg).unwrap_err();
    let mut cfg = limbs();
    cfg.src_profile.set(Head, BoneId(99));
    assert_eq!(error(&cfg), InvalidBone(BoneId(99)));
    cfg.src_profile.set(Head, BoneId(0));
    assert_eq!(error(&cfg), DuplicateBone(BoneId(0)));
    cfg = limbs();
    cfg.extra_pairs.push(BonePairConfig {
        src: BoneId::NONE,
        tgt: BoneId(0),
        translation: TranslationRetargetMode::None,
    });
    assert_eq!(error(&cfg), InvalidBone(BoneId::NONE));
    cfg.extra_pairs[0].src = BoneId(3);
    assert_eq!(error(&cfg), DuplicateBone(BoneId(0)));
    cfg = limbs();
    for scale in [0., -1., f32::NAN, f32::INFINITY] {
        cfg.hips_translation = ScaledDelta { scale: Some(scale) };
        assert_eq!(error(&cfg), InvalidScale);
    }
    cfg = limbs();
    for id in [BoneId(0), BoneId(2), BoneId(6)] {
        cfg.ik_limbs[0].src_tip = id;
        assert_eq!(error(&cfg), InvalidChain(BoneId(1)));
    }
    cfg = limbs();
    cfg.ik_limbs[0].tgt_mid = BoneId::NONE;
    assert_eq!(error(&cfg), InvalidBone(BoneId::NONE));
    cfg = limbs();
    cfg.ik_limbs[0].blend = f32::NAN;
    assert_eq!(error(&cfg), InvalidWeight);
    cfg = limbs();
    cfg.src_reference_pose = Some(vec![]);
    assert_eq!(
        error(&cfg),
        BoneCountMismatch {
            expected: rig.len(),
            actual: 0
        }
    );
    cfg.src_reference_pose = None;
    let mut locals = rig.rest_locals().to_vec();
    locals[2].scale.y = 0.;
    cfg.tgt_reference_pose = Some(locals);
    assert_eq!(error(&cfg), InvalidTransform(BoneId(2)));
    let tiny = chain(Default::default(), &[Transform::IDENTITY]);
    let map = RetargetMap::build(&rig, &rig, &limbs()).unwrap();
    let mut scratch = RetargetScratch::new(&map);
    let mut out = Pose::from_rest(&rig);
    let before = out.clone();
    assert!(matches!(
        retarget_pose(&map, &Pose::from_rest(&tiny), &mut out, &mut scratch),
        Err(BoneCountMismatch { .. })
    ));
    let mut input = Pose::from_rest(&rig);
    input.set_local_translation(&rig, BoneId(12), Vec3::NAN);
    assert_eq!(
        retarget_pose(&map, &input, &mut out, &mut scratch),
        Err(InvalidTransform(BoneId(12)))
    );
    assert_eq!(out.locals(), before.locals());
    assert!(!out.has_dirty_locals());
}

#[test]
fn mirrored_scale_and_shear_preserve_rigid_animation_on_the_same_rig() {
    let rig = chain(
        CoordSystem::RH_Y_UP,
        &[
            Transform::new(
                Vec3::Y,
                quat_from_axis_angle(Vec3::Z, 0.4),
                Vec3::new(-1.5, 0.8, 1.2),
            ),
            Transform::new(
                Vec3::Y,
                quat_from_axis_angle(Vec3::X, 0.2),
                Vec3::new(1., -1., 1.),
            ),
            Transform::from_translation(Vec3::Z),
        ],
    );
    let mut src = Pose::from_rest(&rig);
    for (i, axis) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
        src.set_local_rotation(&rig, BoneId(i as u16), quat_from_axis_angle(axis, 0.73));
    }
    let tgt = solve(&rig, &rig, &src, &config(&[Hips, Spine, Head]));
    for (&a, &b) in tgt
        .models_if_synced()
        .unwrap()
        .iter()
        .zip(src.refresh_all_and_models(&rig))
    {
        near_model(a, b);
    }
}

#[test]
fn generic_socket_follows_a_longer_chain_through_an_unmapped_target_parent() {
    let src = chain(
        Default::default(),
        &[Transform::from_translation(Vec3::Y); 4],
    );
    let tgt = chain(
        Default::default(),
        &[Transform::from_translation(Vec3::Y); 3],
    );
    let cfg = RetargetConfig {
        extra_pairs: vec![
            BonePairConfig {
                src: BoneId(3),
                tgt: BoneId(2),
                translation: AbsoluteDelta,
            },
            BonePairConfig {
                src: BoneId(0),
                tgt: BoneId(0),
                translation: TranslationRetargetMode::None,
            },
        ],
        preserve_unmapped_target_bones: true,
        ..Default::default()
    };
    let mut input = Pose::from_rest(&src);
    let mut target = Pose::from_rest(&tgt);
    input.set_local_rotation(&src, BoneId(0), quat_from_axis_angle(Vec3::Z, 0.3));
    input.set_local_rotation(&src, BoneId(2), quat_from_axis_angle(Vec3::X, 0.7));
    let twist = quat_from_axis_angle(Vec3::Y, 1.1);
    target.set_local_rotation(&tgt, BoneId(1), twist);
    let map = RetargetMap::build(&src, &tgt, &cfg).unwrap();
    retarget_pose(&map, &input, &mut target, &mut RetargetScratch::new(&map)).unwrap();
    assert_eq!(target.local(BoneId(1)).rotation, twist);
    let mut goal = input.model_lazy(&src, BoneId(3));
    goal.translation.y -= 1.0;
    near_model(target.model_if_synced(BoneId(2)).unwrap(), goal);
}

#[test]
fn ground_uses_target_up_and_preserves_lift_above_the_shoe() {
    let s = CoordSystem::RH_Y_UP;
    let t = CoordSystem::LH_Z_UP;
    let leg = |c: CoordSystem, h: f32, shoe: f32| {
        chain(
            c,
            &[
                Transform::from_translation(c.up * h),
                Transform::from_translation(c.right() * (h * 0.2)),
                Transform::from_translation((c.forward * 0.2 - c.up * 0.5) * h),
                Transform::from_translation((-c.forward * 0.2 - c.up * 0.5) * h + c.up * shoe),
            ],
        )
    };
    let src = leg(s, 1., 0.02);
    let tgt = leg(t, 0.5, 0.04);
    let mut cfg = config(&[Hips, RightUpperLeg, RightLowerLeg, RightFoot]);
    cfg.ik_limbs.push(
        RetargetLimbIk::from_humanoid_leg(&cfg.src_profile, &cfg.tgt_profile, HumanoidSide::Right)
            .unwrap(),
    );
    let mut pose = Pose::from_rest(&src);
    let foot = BoneId(3);
    for lift in [0., 0.08] {
        pose.set_local_translation(
            &src,
            foot,
            src.rest_local(foot).translation + s.up * lift + s.forward * 0.06,
        );
        let out = solve(&src, &tgt, &pose, &cfg);
        near(
            point(&out, 3),
            t.up * (0.04 + lift) + t.right() * 0.1 + t.forward * 0.03,
        );
    }
}
