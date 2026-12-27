//! End-to-end tests comparing `afterpose-baozi` against `baozi::eval` across VRM 0.x/1.0,
//! extended colliders, node constraints, look-at modes, matrix rest poses, and non-VRM fallbacks.

use std::collections::BTreeMap;

use afterpose::constraint::apply_node_constraints;
use afterpose::ik::{LookAtState, apply_look_at};
use afterpose::math::{
    extract_rotation_or_identity, quat_angle_between, quat_from_axis_angle, quat_mul_vec3,
    sqrt_f64, vec3_dot, vec3_length,
};
use afterpose::retarget::HumanoidBone;
use afterpose::spring_bone::{
    ColliderShape, ExternalForceInput, SimSpace, SpringRigState, SubstepConfig, TargetPoseSource,
    step_spring_bones,
};
use afterpose::{CoordSystem, NoopDebugSink, Pose};
use afterpose_baozi::{
    BridgeError, ConditioningConfig, ExtractConfig, ExtractedLookAtTarget, HumanoidExtractConfig,
    MAX_BONES, SkeletonConfig, SpringExtractConfig, TransformDecomposePolicy, VrmDiagnosticKind,
    condition_scene, conditioning_pipeline, extract_asset, extract_from_report, extract_skeleton,
};
use baozi::eval::{SceneEvaluator, ScenePose, VrmSpringBoneSolver};
use baozi::scene::vrm::{
    VrmAimAxis, VrmAvatar, VrmCapsule, VrmCollider, VrmColliderGroup, VrmColliderShape,
    VrmConstraintKind, VrmData, VrmFirstPerson, VrmHumanBone, VrmHumanoid, VrmLookAt,
    VrmLookAtKind, VrmLookAtRange, VrmNodeConstraint, VrmNodeConstraintBinding, VrmPlane,
    VrmRollAxis, VrmSpecVersion, VrmSphere, VrmSpring, VrmSpringBone, VrmSpringJoint,
};
use baozi::scene::{
    AnimationChannel, AnimationClip, AnimationClipId, AnimationInterpolation, AnimationTarget,
    AnimationValues, AuthoredTransform, Mat4 as BMat4, Node, NodeId, Quat as BQuat, Scene,
    SceneSpace, Vec3 as BVec3,
};
use baozi::{Diagnostic, ImportMode, Importer};
use glam::{Quat, Vec3};

fn make_tr_node(name: &str, t: [f32; 3], r: [f32; 4], s: [f32; 3]) -> Node {
    let mut n = Node::new();
    n.name = Some(name.into());
    n.transform = AuthoredTransform::Trs {
        translation: BVec3::from_array(t),
        rotation: BQuat::from_array(r),
        scale: BVec3::from_array(s),
    };
    n
}

fn world_pos_err_m(a: Vec3, b: BVec3) -> f64 {
    let dx = f64::from(a.x) - f64::from(b.x);
    let dy = f64::from(a.y) - f64::from(b.y);
    let dz = f64::from(a.z) - f64::from(b.z);
    sqrt_f64(dx * dx + dy * dy + dz * dz)
}

fn build_equivalent_vrm0_json() -> Vec<u8> {
    // Official VRM 0.x orientation in glTF (+Y up, +Z front, RH): avatar faces `-Z`
    // (left is `-X`, right is `+X`, eyes at `z = -0.08`, hair behind head at `z = +0.10`).
    // `NormalizeVrm` rotates 180 deg around +Y to match VRM 1.0 (`+Z` front in glTF), then
    // `ConvertSpace(SceneSpace::WGPU)` converts `+Z` front -> `-Z` front so both land facing `-Z`!
    let json = r#"{
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [
            { "name": "hips", "translation": [0.0, 0.9, 0.0], "children": [1, 5, 8] },
            { "name": "spine", "translation": [0.0, 0.3, 0.0], "children": [2, 11, 14] },
            { "name": "head", "translation": [0.0, 0.3, 0.0], "children": [3, 4, 17] },
            { "name": "leftEye", "translation": [-0.03, 0.08, -0.08] },
            { "name": "rightEye", "translation": [0.03, 0.08, -0.08] },
            { "name": "leftUpperLeg", "translation": [-0.1, 0.0, 0.0], "children": [6] },
            { "name": "leftLowerLeg", "translation": [0.0, -0.4, 0.0], "children": [7] },
            { "name": "leftFoot", "translation": [0.0, -0.4, 0.0] },
            { "name": "rightUpperLeg", "translation": [0.1, 0.0, 0.0], "children": [9] },
            { "name": "rightLowerLeg", "translation": [0.0, -0.4, 0.0], "children": [10] },
            { "name": "rightFoot", "translation": [0.0, -0.4, 0.0] },
            { "name": "leftUpperArm", "translation": [-0.2, 0.2, 0.0], "children": [12] },
            { "name": "leftLowerArm", "translation": [-0.25, 0.0, 0.0], "children": [13] },
            { "name": "leftHand", "translation": [-0.25, 0.0, 0.0] },
            { "name": "rightUpperArm", "translation": [0.2, 0.2, 0.0], "children": [15] },
            { "name": "rightLowerArm", "translation": [0.25, 0.0, 0.0], "children": [16] },
            { "name": "rightHand", "translation": [0.25, 0.0, 0.0] },
            { "name": "hair_0", "translation": [0.0, 0.0, 0.10], "children": [18] },
            { "name": "hair_1", "translation": [0.0, -0.15, 0.0] }
        ],
        "extensionsUsed": ["VRM"],
        "extensions": {
            "VRM": {
                "specVersion": "0.0",
                "meta": { "title": "EquivVrm0" },
                "humanoid": {
                    "humanBones": [
                        { "bone": "hips", "node": 0 },
                        { "bone": "spine", "node": 1 },
                        { "bone": "head", "node": 2 },
                        { "bone": "leftEye", "node": 3 },
                        { "bone": "rightEye", "node": 4 },
                        { "bone": "leftUpperLeg", "node": 5 },
                        { "bone": "leftLowerLeg", "node": 6 },
                        { "bone": "leftFoot", "node": 7 },
                        { "bone": "rightUpperLeg", "node": 8 },
                        { "bone": "rightLowerLeg", "node": 9 },
                        { "bone": "rightFoot", "node": 10 },
                        { "bone": "leftUpperArm", "node": 11 },
                        { "bone": "leftLowerArm", "node": 12 },
                        { "bone": "leftHand", "node": 13 },
                        { "bone": "rightUpperArm", "node": 14 },
                        { "bone": "rightLowerArm", "node": 15 },
                        { "bone": "rightHand", "node": 16 }
                    ]
                },
                "firstPerson": {
                    "firstPersonBone": 2,
                    "firstPersonBoneOffset": { "x": 0.0, "y": 0.06, "z": -0.05 },
                    "lookAtTypeName": "Bone",
                    "lookAtHorizontalInner": { "xRange": 90.0, "yRange": 12.0 },
                    "lookAtHorizontalOuter": { "xRange": 90.0, "yRange": 18.0 },
                    "lookAtVerticalDown": { "xRange": 90.0, "yRange": 10.0 },
                    "lookAtVerticalUp": { "xRange": 90.0, "yRange": 14.0 }
                },
                "secondaryAnimation": {
                    "boneGroups": [{
                        "comment": "hair",
                        "stiffiness": 1.2,
                        "gravityPower": 0.6,
                        "gravityDir": { "x": 0.0, "y": -0.8, "z": 0.6 },
                        "dragForce": 0.35,
                        "center": 1,
                        "hitRadius": 0.025,
                        "bones": [17],
                        "colliderGroups": [0]
                    }],
                    "colliderGroups": [{
                        "node": 2,
                        "colliders": [{
                            "offset": { "x": 0.0, "y": -0.02, "z": 0.04 },
                            "radius": 0.11
                        }]
                    }]
                }
            }
        }
    }"#;
    json.as_bytes().to_vec()
}

fn build_equivalent_vrm1_json() -> Vec<u8> {
    // Official VRM 1.0 orientation in glTF (+Y up, +Z front, RH): avatar faces `+Z`
    // (left is `+X`, right is `-X`, eyes at `z = +0.08`, hair behind head at `z = -0.10`),
    // with explicit 7 cm leaf tail node `hair_tail` matching `NormalizeVrm`'s `_vrm_tail`.
    let json = r#"{
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [
            { "name": "hips", "translation": [0.0, 0.9, 0.0], "children": [1, 5, 8] },
            { "name": "spine", "translation": [0.0, 0.3, 0.0], "children": [2, 11, 14] },
            { "name": "head", "translation": [0.0, 0.3, 0.0], "children": [3, 4, 17] },
            { "name": "leftEye", "translation": [0.03, 0.08, 0.08] },
            { "name": "rightEye", "translation": [-0.03, 0.08, 0.08] },
            { "name": "leftUpperLeg", "translation": [0.1, 0.0, 0.0], "children": [6] },
            { "name": "leftLowerLeg", "translation": [0.0, -0.4, 0.0], "children": [7] },
            { "name": "leftFoot", "translation": [0.0, -0.4, 0.0] },
            { "name": "rightUpperLeg", "translation": [-0.1, 0.0, 0.0], "children": [9] },
            { "name": "rightLowerLeg", "translation": [0.0, -0.4, 0.0], "children": [10] },
            { "name": "rightFoot", "translation": [0.0, -0.4, 0.0] },
            { "name": "leftUpperArm", "translation": [0.2, 0.2, 0.0], "children": [12] },
            { "name": "leftLowerArm", "translation": [0.25, 0.0, 0.0], "children": [13] },
            { "name": "leftHand", "translation": [0.25, 0.0, 0.0] },
            { "name": "rightUpperArm", "translation": [-0.2, 0.2, 0.0], "children": [15] },
            { "name": "rightLowerArm", "translation": [-0.25, 0.0, 0.0], "children": [16] },
            { "name": "rightHand", "translation": [-0.25, 0.0, 0.0] },
            { "name": "hair_0", "translation": [0.0, 0.0, -0.10], "children": [18] },
            { "name": "hair_1", "translation": [0.0, -0.15, 0.0], "children": [19] },
            { "name": "hair_tail", "translation": [0.0, -0.07, 0.0] }
        ],
        "extensionsUsed": ["VRMC_vrm", "VRMC_springBone"],
        "extensions": {
            "VRMC_vrm": {
                "specVersion": "1.0",
                "meta": {
                    "name": "EquivVrm1",
                    "licenseUrl": "https://vrm.dev/licenses/1.0/",
                    "authors": ["Test"]
                },
                "humanoid": {
                    "humanBones": {
                        "hips": { "node": 0 },
                        "spine": { "node": 1 },
                        "head": { "node": 2 },
                        "leftEye": { "node": 3 },
                        "rightEye": { "node": 4 },
                        "leftUpperLeg": { "node": 5 },
                        "leftLowerLeg": { "node": 6 },
                        "leftFoot": { "node": 7 },
                        "rightUpperLeg": { "node": 8 },
                        "rightLowerLeg": { "node": 9 },
                        "rightFoot": { "node": 10 },
                        "leftUpperArm": { "node": 11 },
                        "leftLowerArm": { "node": 12 },
                        "leftHand": { "node": 13 },
                        "rightUpperArm": { "node": 14 },
                        "rightLowerArm": { "node": 15 },
                        "rightHand": { "node": 16 }
                    }
                },
                "lookAt": {
                    "offsetFromHeadBone": [0.0, 0.06, 0.05],
                    "type": "bone",
                    "rangeMapHorizontalInner": { "inputMaxValue": 90.0, "outputScale": 12.0 },
                    "rangeMapHorizontalOuter": { "inputMaxValue": 90.0, "outputScale": 18.0 },
                    "rangeMapVerticalDown": { "inputMaxValue": 90.0, "outputScale": 10.0 },
                    "rangeMapVerticalUp": { "inputMaxValue": 90.0, "outputScale": 14.0 }
                }
            },
            "VRMC_springBone": {
                "specVersion": "1.0",
                "colliders": [{
                    "node": 2,
                    "shape": {
                        "sphere": {
                            "offset": [0.0, -0.02, -0.04],
                            "radius": 0.11
                        }
                    }
                }],
                "colliderGroups": [{
                    "name": "head_col",
                    "colliders": [0]
                }],
                "springs": [{
                    "name": "hair",
                    "center": 1,
                    "colliderGroups": [0],
                    "joints": [
                        {
                            "node": 17,
                            "hitRadius": 0.025,
                            "stiffness": 1.2,
                            "gravityPower": 0.6,
                            "gravityDir": [0.0, -0.8, -0.6],
                            "dragForce": 0.35
                        },
                        {
                            "node": 18,
                            "hitRadius": 0.025,
                            "stiffness": 1.2,
                            "gravityPower": 0.6,
                            "gravityDir": [0.0, -0.8, -0.6],
                            "dragForce": 0.35
                        },
                        {
                            "node": 19,
                            "hitRadius": 0.025,
                            "stiffness": 1.2,
                            "gravityPower": 0.6,
                            "gravityDir": [0.0, -0.8, -0.6],
                            "dragForce": 0.35
                        }
                    ]
                }]
            }
        }
    }"#;
    json.as_bytes().to_vec()
}

#[test]
fn vrm0_and_vrm1_converge_to_identical_facing_tail_length_spring_and_lookat() {
    let pipeline0 = conditioning_pipeline(&ConditioningConfig::default());
    let report0 = Importer::default()
        .with_mode(ImportMode::Lenient)
        .with_postprocess(pipeline0)
        .read_bytes("equiv_v0.vrm", &build_equivalent_vrm0_json())
        .expect("import vrm0");

    let pipeline1 = conditioning_pipeline(&ConditioningConfig::default());
    let report1 = Importer::default()
        .with_mode(ImportMode::Strict)
        .with_postprocess(pipeline1)
        .read_bytes("equiv_v1.vrm", &build_equivalent_vrm1_json())
        .expect("import vrm1");

    let cfg = ExtractConfig {
        spring: SpringExtractConfig {
            substep: SubstepConfig {
                fixed_dt: 1.0 / 60.0,
                max_substeps: 4,
                constraint_iterations: 3,
                interpolate_output: false,
                max_angular_speed: None,
            },
            target_pose: TargetPoseSource::InitialRestPose,
            collide_rods: false,
            require_vrm1: true,
        },
        ..Default::default()
    };

    let a0 = extract_from_report(&report0, &cfg).expect("extract vrm0");
    let a1 = extract_from_report(&report1, &cfg).expect("extract vrm1");

    // 1. Both land in RH_Y_UP (+Y up, -Z forward, RH) with identical bone count (20).
    assert_eq!(a0.skeleton.skeleton.coord_system(), CoordSystem::RH_Y_UP);
    assert_eq!(a1.skeleton.skeleton.coord_system(), CoordSystem::RH_Y_UP);
    assert_eq!(a0.skeleton.len(), 20);
    assert_eq!(a1.skeleton.len(), 20);

    // 2. Humanoid facing & eye positions match identically AND land in true WGPU orientation:
    //    facing `-Z` (eyes `z < head.z`), character left is `-X` (`leftEye.x < 0`),
    //    character right is `+X` (`rightEye.x > 0`), hair behind head (`z > head.z`)!
    for slot in [
        HumanoidBone::Hips,
        HumanoidBone::Head,
        HumanoidBone::LeftEye,
        HumanoidBone::RightEye,
        HumanoidBone::LeftHand,
        HumanoidBone::RightHand,
    ] {
        let b0 = a0.humanoid.get(slot).expect("vrm0 slot");
        let b1 = a1.humanoid.get(slot).expect("vrm1 slot");
        let p0 = Vec3::from(a0.skeleton.skeleton.rest_model(b0).translation);
        let p1 = Vec3::from(a1.skeleton.skeleton.rest_model(b1).translation);
        assert!(
            vec3_length(p0 - p1) < 1e-5,
            "slot {slot:?} world pos mismatch: vrm0={p0:?}, vrm1={p1:?}"
        );
    }
    let head_p = Vec3::from(
        a1.skeleton
            .skeleton
            .rest_model(a1.humanoid.get(HumanoidBone::Head).unwrap())
            .translation,
    );
    let leye_p = Vec3::from(
        a1.skeleton
            .skeleton
            .rest_model(a1.humanoid.get(HumanoidBone::LeftEye).unwrap())
            .translation,
    );
    let reye_p = Vec3::from(
        a1.skeleton
            .skeleton
            .rest_model(a1.humanoid.get(HumanoidBone::RightEye).unwrap())
            .translation,
    );
    assert!(
        leye_p.z < head_p.z && reye_p.z < head_p.z,
        "eyes must face -Z in WGPU"
    );
    assert!(
        leye_p.x < -0.02 && reye_p.x > 0.02,
        "leftEye=-X, rightEye=+X in WGPU"
    );
    let hair0_bone = a1
        .skeleton
        .bone_names
        .iter()
        .position(|n| n.as_deref() == Some("hair_0"))
        .map(|i| afterpose::BoneId(i as u16))
        .unwrap();
    let hair0_p = Vec3::from(a1.skeleton.skeleton.rest_model(hair0_bone).translation);
    assert!(
        hair0_p.z > head_p.z,
        "hair must sit behind head (+Z) in WGPU"
    );

    // 3. SpringBone chain topology, center space, 7 cm leaf tail length, and colliders match.
    let rig0 = a0.spring_rig.as_ref().expect("vrm0 spring rig");
    let rig1 = a1.spring_rig.as_ref().expect("vrm1 spring rig");
    assert_eq!(rig0.chains().len(), 1);
    assert_eq!(rig1.chains().len(), 1);
    let c0 = &rig0.chains()[0];
    let c1 = &rig1.chains()[0];
    assert_eq!(c0.nodes.len(), 2);
    assert_eq!(c1.nodes.len(), 2);
    assert_eq!(c0.dummy_tip_length, 0.0);
    assert_eq!(c1.dummy_tip_length, 0.0);
    assert!(matches!(c0.sim_space, SimSpace::CenterBone { .. }));
    assert!(matches!(c1.sim_space, SimSpace::CenterBone { .. }));
    // Explicit 7 cm _vrm_tail length preserved on the final segment!
    assert!((vec3_length(c0.nodes[1].local_child_offset) - 0.07).abs() < 1e-5);
    assert!((vec3_length(c1.nodes[1].local_child_offset) - 0.07).abs() < 1e-5);
    assert_eq!(rig0.colliders().len(), 1);
    assert_eq!(rig1.colliders().len(), 1);

    // 4. LookAt bone configs match between VRM 0.x and VRM 1.0.
    let l0 = a0.look_at.expect("vrm0 look_at");
    let l1 = a1.look_at.expect("vrm1 look_at");
    assert!(vec3_length(l0.origin_offset - l1.origin_offset) < 1e-5);
    match (l0.target, l1.target) {
        (ExtractedLookAtTarget::Bone(b0), ExtractedLookAtTarget::Bone(b1)) => {
            assert_eq!(b0.ranges, b1.ranges);
            assert!((b0.ranges.horizontal_inner.output_scale_deg - 12.0).abs() < 1e-5);
            assert!((b0.ranges.horizontal_outer.output_scale_deg - 18.0).abs() < 1e-5);
            assert!(b0.left_eye.is_some() && b1.left_eye.is_some());
            assert!(b0.right_eye.is_some() && b1.right_eye.is_some());
            // Exercise `apply_look_at` on LeftEye toward a target to character-left (-X, -Z).
            let mut pose = Pose::from_rest(&a1.skeleton.skeleton);
            let mut look_state = LookAtState::default();
            let eye_cfg = b1.left_eye.unwrap();
            assert!(apply_look_at(
                &a1.skeleton.skeleton,
                &mut pose,
                &eye_cfg,
                &mut look_state,
                Vec3::new(-1.0, 1.58, -1.0),
                1.0 / 60.0,
            ));
            let gaze = quat_mul_vec3(pose.local(eye_cfg.bone).rotation, Vec3::NEG_Z);
            assert!(
                gaze.x < -0.1,
                "left eye should turn left (-X), got {gaze:?}"
            );
        }
        other => panic!("expected Bone look_at for both, got {other:?}"),
    }

    // 5. Simulate 30 ticks of SpringBone on VRM 0.x, VRM 1.0, AND baozi-eval VrmSpringBoneSolver!
    let mut pose0 = Pose::from_rest(&a0.skeleton.skeleton);
    let mut state0 = SpringRigState::new(rig0);
    let mut pose1 = Pose::from_rest(&a1.skeleton.skeleton);
    let mut state1 = SpringRigState::new(rig1);

    let mut bpose1 = ScenePose::from_rest(&report1.scene).expect("baozi rest pose");
    let mut bsolver1 =
        VrmSpringBoneSolver::new(&report1.scene, &bpose1).expect("baozi spring solver");
    let mut bpose0 = ScenePose::from_rest(&report0.scene).expect("baozi rest pose v0");
    let mut bsolver0 =
        VrmSpringBoneSolver::new(&report0.scene, &bpose0).expect("baozi spring solver v0");

    let tail_bone0 = a0
        .skeleton
        .bone_names
        .iter()
        .position(|n| n.as_deref().is_some_and(|s| s.contains("_vrm_tail")))
        .map(|i| afterpose::BoneId(i as u16))
        .expect("vrm0 _vrm_tail bone");
    let tail_bone1 = a1
        .skeleton
        .bone_names
        .iter()
        .position(|n| n.as_deref() == Some("hair_tail"))
        .map(|i| afterpose::BoneId(i as u16))
        .expect("vrm1 hair_tail bone");
    let tail_node0 = a0.skeleton.node_of(tail_bone0).unwrap();
    let tail_node1 = a1.skeleton.node_of(tail_bone1).unwrap();

    let dt = 1.0 / 60.0;
    for step in 0..30 {
        step_spring_bones(
            &a0.skeleton.skeleton,
            &mut pose0,
            rig0,
            &mut state0,
            &ExternalForceInput::default(),
            dt,
            &mut NoopDebugSink,
        );
        step_spring_bones(
            &a1.skeleton.skeleton,
            &mut pose1,
            rig1,
            &mut state1,
            &ExternalForceInput::default(),
            dt,
            &mut NoopDebugSink,
        );
        bsolver0
            .step(&report0.scene, &mut bpose0, dt)
            .expect("baozi v0 step");
        bsolver1
            .step(&report1.scene, &mut bpose1, dt)
            .expect("baozi v1 step");

        let t0 = Vec3::from(
            pose0
                .model_lazy(&a0.skeleton.skeleton, tail_bone0)
                .translation,
        );
        let t1 = Vec3::from(
            pose1
                .model_lazy(&a1.skeleton.skeleton, tail_bone1)
                .translation,
        );
        let bt0 = bpose0.worlds()[tail_node0].transform_point3(BVec3::ZERO);
        let bt1 = bpose1.worlds()[tail_node1].transform_point3(BVec3::ZERO);

        // Normalized VRM 0.x and VRM 1.0 trajectories match tightly in afterpose!
        assert!(
            vec3_length(t0 - t1) < 1e-4,
            "step {step}: afterpose vrm0={t0:?} vs vrm1={t1:?}"
        );
        // afterpose matches baozi::eval::VrmSpringBoneSolver oracle!
        let oracle_err_v1 = world_pos_err_m(t1, bt1);
        let oracle_err_v0 = world_pos_err_m(t0, bt0);
        assert!(
            oracle_err_v1 < 5e-3 && oracle_err_v0 < 5e-3,
            "step {step}: afterpose vs baozi-eval err v0={oracle_err_v0:.5}m v1={oracle_err_v1:.5}m (t1={t1:?}, bt1={bt1:?})"
        );
    }
}

#[test]
fn extended_colliders_inside_sphere_capsule_and_plane_match_baozi_eval() {
    let mut scene = Scene::new();
    scene.space = SceneSpace::WGPU;

    let root = scene.add_root_node(make_tr_node(
        "root",
        [0.0; 3],
        [0.0, 0.0, 0.0, 1.0],
        [1.0; 3],
    ));

    // 3 independent single-segment chains at x = -1, 0, +1, each pulled strongly toward +X
    // and constrained by one extended collider:
    //  chain 0: inside sphere centered at chain 0 root (radius 0.16)
    //  chain 1: inside capsule along Y at chain 1 root (radius 0.14)
    //  chain 2: half-space plane x <= 1.04 (normal = -X, offset = [0.04, 0, 0])
    let mut make_strand = |name_h: &str, name_t: &str, x: f32| -> (NodeId, NodeId) {
        let h = scene
            .add_child_node(
                root,
                make_tr_node(name_h, [x, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
            )
            .unwrap();
        let t = scene
            .add_child_node(
                h,
                make_tr_node(name_t, [0.0, -0.20, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
            )
            .unwrap();
        (h, t)
    };
    let (h0, t0) = make_strand("s0_h", "s0_t", -1.0);
    let (h1, t1) = make_strand("s1_h", "s1_t", 0.0);
    let (h2, t2) = make_strand("s2_h", "s2_t", 1.0);

    let mut sb = VrmSpringBone::new("1.0");
    // Attach all 3 extended colliders to static `root` (matching real VRM avatars where head/body
    // colliders live on parent anatomy rather than on the driven hair joint itself).
    // Collider 0: inside sphere centered at (-1, 0.85, 0), radius 0.12.
    let mut sph = VrmSphere::default();
    sph.offset = [-1.0, 0.85, 0.0];
    sph.radius = 0.12;
    sph.inside = true;
    sb.colliders.push(VrmCollider::new(
        root,
        VrmColliderShape::new(Some(sph), None),
    ));

    // Collider 1: inside capsule along Y at x = 0, radius 0.10.
    let mut cap = VrmCapsule::default();
    cap.offset = [0.0, 0.95, 0.0];
    cap.tail = [0.0, 0.78, 0.0];
    cap.radius = 0.10;
    cap.inside = true;
    sb.colliders.push(VrmCollider::new(
        root,
        VrmColliderShape::new(None, Some(cap)),
    ));

    // Collider 2: half-space plane keeping particle x <= 1.05 (normal -X).
    let mut pln = VrmPlane::default();
    pln.offset = [1.05, 1.0, 0.0];
    pln.normal = [-1.0, 0.0, 0.0];
    sb.colliders
        .push(VrmCollider::new(root, VrmColliderShape::from_plane(pln)));

    for i in 0..3u32 {
        sb.collider_groups.push(VrmColliderGroup::new(vec![i]));
    }

    let make_joint = |node: NodeId| {
        let mut j = VrmSpringJoint::new(node);
        j.hit_radius = 0.02;
        j.stiffness = 0.2;
        j.gravity_power = 2.0;
        j.gravity_dir = [1.0, 0.0, 0.0]; // strong +X pull testing all 3 extended colliders!
        j.drag_force = 0.3;
        j
    };
    for (idx, (h, t)) in [(h0, t0), (h1, t1), (h2, t2)].into_iter().enumerate() {
        let mut s = VrmSpring::new(vec![make_joint(h), make_joint(t)]);
        s.name = Some(format!("ext_{idx}"));
        s.collider_groups = vec![idx as u32];
        sb.springs.push(s);
    }

    let mut vrm = VrmData::new(VrmSpecVersion::V1);
    vrm.spring_bone = Some(sb);
    scene.vrm = Some(Box::new(vrm));
    scene.validate().expect("valid extended collider scene");

    let cfg = ExtractConfig {
        spring: SpringExtractConfig {
            substep: SubstepConfig {
                fixed_dt: 1.0 / 60.0,
                max_substeps: 4,
                constraint_iterations: 3,
                interpolate_output: false,
                max_angular_speed: None,
            },
            target_pose: TargetPoseSource::InitialRestPose,
            collide_rods: false,
            require_vrm1: true,
        },
        ..Default::default()
    };
    let asset = extract_asset(&scene, &cfg).expect("extract extended colliders");
    let rig = asset.spring_rig.as_ref().expect("spring rig");

    // Verify 1:1 extended collider mapping!
    assert_eq!(rig.colliders().len(), 3);
    assert!(matches!(
        rig.colliders()[0].shape,
        ColliderShape::Sphere { inside: true, .. }
    ));
    assert!(matches!(
        rig.colliders()[1].shape,
        ColliderShape::Capsule { inside: true, .. }
    ));
    assert!(matches!(
        rig.colliders()[2].shape,
        ColliderShape::HalfSpacePlane { .. }
    ));

    let mut pose = Pose::from_rest(&asset.skeleton.skeleton);
    let mut state = SpringRigState::new(rig);
    let mut bpose = ScenePose::from_rest(&scene).unwrap();
    let mut bsolver = VrmSpringBoneSolver::new(&scene, &bpose).unwrap();

    let tb0 = asset.skeleton.bone_of(t0).unwrap();
    let tb1 = asset.skeleton.bone_of(t1).unwrap();
    let tb2 = asset.skeleton.bone_of(t2).unwrap();

    let dt = 1.0 / 60.0;
    for step in 0..45 {
        step_spring_bones(
            &asset.skeleton.skeleton,
            &mut pose,
            rig,
            &mut state,
            &ExternalForceInput::default(),
            dt,
            &mut NoopDebugSink,
        );
        bsolver.step(&scene, &mut bpose, dt).unwrap();

        let p0 = Vec3::from(pose.model_lazy(&asset.skeleton.skeleton, tb0).translation);
        let p1 = Vec3::from(pose.model_lazy(&asset.skeleton.skeleton, tb1).translation);
        let p2 = Vec3::from(pose.model_lazy(&asset.skeleton.skeleton, tb2).translation);

        // Verify exact bone length AND geometric containment / half-space invariants!
        for (head_pos, tip_pos) in [
            (Vec3::new(-1.0, 1.0, 0.0), p0),
            (Vec3::new(0.0, 1.0, 0.0), p1),
            (Vec3::new(1.0, 1.0, 0.0), p2),
        ] {
            assert!(
                (vec3_length(tip_pos - head_pos) - 0.20).abs() < 1e-4,
                "step {step}: bone length drift at head={head_pos:?} tip={tip_pos:?}"
            );
        }
        // Inside sphere: dist(p0, (-1, 0.85, 0)) <= (0.12 - 0.02) + eps
        assert!(
            vec3_length(p0 - Vec3::new(-1.0, 0.85, 0.0)) <= 0.1005,
            "step {step}: inside sphere violated: p0={p0:?}"
        );
        // Inside capsule: radial x/z distance <= (0.10 - 0.02) + eps
        assert!(
            p1.x <= 0.0805,
            "step {step}: inside capsule violated: p1={p1:?}"
        );
        // Plane x <= 1.05 - hit_radius(0.02) = 1.03 + eps
        assert!(
            vec3_dot(p2 - Vec3::new(1.05, 1.0, 0.0), Vec3::NEG_X) >= 0.0195,
            "step {step}: half-space plane violated: p2={p2:?}"
        );

        // Cross-check against baozi::eval::VrmSpringBoneSolver oracle!
        // Under 12 G lateral acceleration, afterpose projects onto the exact `length-sphere ∩
        // collider` boundary (e.g. x = 0.08000, y = 0.81670 on the inside capsule), whereas
        // baozi-eval's single-pass VRM 1.0 radial length-lock shrinks ~1.03 mm inward of the wall
        // (and up to ~6 mm during step 1 impact). Verify afterpose hits the exact analytical
        // inside-capsule equilibrium once settled, and stays within 1.5 mm of baozi-eval.
        if step >= 15 {
            let exact_capsule_tip = Vec3::new(
                0.08,
                1.0 - afterpose::math::sqrt(0.20_f32 * 0.20 - 0.08 * 0.08),
                0.0,
            );
            assert!(
                vec3_length(p1 - exact_capsule_tip) < 1e-4,
                "step {step}: afterpose drifted from exact analytical capsule boundary: p1={p1:?} vs {exact_capsule_tip:?}"
            );
        }
        for (idx, (ap, bn)) in [(p0, t0), (p1, t1), (p2, t2)].into_iter().enumerate() {
            let tol = if step < 10 {
                8e-3
            } else if idx == 1 {
                1.5e-3
            } else {
                1e-3
            };
            let bp = bpose.worlds()[bn].transform_point3(BVec3::ZERO);
            let err = world_pos_err_m(ap, bp);
            assert!(
                err < tol,
                "step {step} chain {idx}: afterpose={ap:?} vs baozi-eval={bp:?} (err={err:.5}m, tol={tol})"
            );
        }
    }
}

#[test]
fn node_constraints_roll_aim_rotation_match_baozi_eval() {
    let mut scene = Scene::new();
    scene.space = SceneSpace::WGPU;

    let root = scene.add_root_node(make_tr_node(
        "root",
        [0.0; 3],
        [0.0, 0.0, 0.0, 1.0],
        [1.0; 3],
    ));
    let driver = scene
        .add_child_node(
            root,
            make_tr_node("driver", [0.4, 0.2, -0.5], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
        )
        .unwrap();
    let dst_roll = scene
        .add_child_node(
            root,
            make_tr_node("dst_roll", [-0.3, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
        )
        .unwrap();
    let dst_aim = scene
        .add_child_node(
            root,
            make_tr_node("dst_aim", [0.0, 0.5, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
        )
        .unwrap();
    let dst_rot = scene
        .add_child_node(
            root,
            make_tr_node("dst_rot", [0.0, -0.3, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
        )
        .unwrap();

    // Animate `driver` translation + rotation so all 3 constraint kinds have non-trivial inputs.
    let q_end = quat_from_axis_angle(Vec3::new(0.2, 0.9, 0.3), 1.1);
    let clip = AnimationClip::new(
        1.0,
        vec![
            AnimationChannel::new(
                AnimationTarget::NodeTranslation(driver),
                AnimationInterpolation::Linear,
                vec![0.0, 1.0],
                AnimationValues::Vec3(vec![[0.4, 0.2, -0.5], [-0.2, 0.7, -0.3]]),
            ),
            AnimationChannel::new(
                AnimationTarget::NodeRotation(driver),
                AnimationInterpolation::Slerp,
                vec![0.0, 1.0],
                AnimationValues::Quat(vec![[0.0, 0.0, 0.0, 1.0], q_end.to_array()]),
            ),
        ],
    );
    scene.animations.push(clip);

    let mut vrm = VrmData::new(VrmSpecVersion::V1);
    vrm.node_constraints = vec![
        VrmNodeConstraintBinding::new(
            dst_roll,
            VrmNodeConstraint::new(driver, 0.65, VrmConstraintKind::Roll(VrmRollAxis::Y)),
        ),
        VrmNodeConstraintBinding::new(
            dst_aim,
            VrmNodeConstraint::new(driver, 0.85, VrmConstraintKind::Aim(VrmAimAxis::PositiveX)),
        ),
        VrmNodeConstraintBinding::new(
            dst_rot,
            VrmNodeConstraint::new(driver, 0.75, VrmConstraintKind::Rotation),
        ),
    ];
    scene.vrm = Some(Box::new(vrm));
    scene.validate().expect("valid constraint scene");

    let asset = extract_asset(&scene, &ExtractConfig::default()).expect("extract constraints");
    assert_eq!(asset.node_constraints.len(), 3);
    let plan = asset
        .node_constraint_plan
        .as_ref()
        .expect("compiled constraint plan");

    let evaluator =
        SceneEvaluator::with_vrm_constraints(&scene).expect("baozi evaluator with constraints");
    let mut bpose = ScenePose::from_rest(&scene).unwrap();
    let mut apose = Pose::from_rest(&asset.skeleton.skeleton);

    let driver_bone = asset.skeleton.bone_of(driver).unwrap();
    for step in 0..=10 {
        let t = step as f64 / 10.0;
        evaluator
            .evaluate_clip(&scene, AnimationClipId::new(0), t, &mut bpose)
            .unwrap();

        // Feed the exact sampled driver transform into afterpose, then solve constraints.
        apose
            .reset_to_rest(&asset.skeleton.skeleton, glam::Affine3A::IDENTITY)
            .unwrap();
        let (dt_pos, dt_rot, _) = bpose.locals()[driver.index()].try_to_trs().unwrap();
        apose.set_local_translation(
            &asset.skeleton.skeleton,
            driver_bone,
            Vec3::from_array(dt_pos.to_array()),
        );
        apose.set_local_rotation(
            &asset.skeleton.skeleton,
            driver_bone,
            Quat::from_array(dt_rot.to_array()),
        );
        apply_node_constraints(&asset.skeleton.skeleton, &mut apose, plan);

        for (label, node) in [("roll", dst_roll), ("aim", dst_aim), ("rotation", dst_rot)] {
            let bone = asset.skeleton.bone_of(node).unwrap();
            let a_world = apose.model_lazy(&asset.skeleton.skeleton, bone);
            let a_rot = extract_rotation_or_identity(a_world.matrix3);
            let (_, b_rot, _) = bpose.worlds()[node].decompose_trs().expect("rigid world");
            let b_q = Quat::from_array(b_rot.to_array());
            let ang = quat_angle_between(a_rot, b_q);
            assert!(
                ang < 1e-3,
                "t={t:.2} {label}: afterpose vs baozi-eval angle err {ang:.6} rad"
            );
        }
    }
}

#[test]
fn lookat_expression_first_person_fallback_sheared_matrix_and_non_vrm_fallback() {
    // 1. VRM 1.0 with Expression LookAt + explicit first_person_bone fallback (neck != head) +
    //    reversed node arena.
    let mut scene = Scene::new();
    scene.space = SceneSpace::WGPU;

    let head = NodeId::new(0);
    let neck = NodeId::new(1);
    let hips = NodeId::new(2);

    let mut n_head = make_tr_node("head", [0.0, 0.15, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]);
    n_head.parent = Some(neck);
    let mut n_neck = make_tr_node("neck", [0.0, 0.45, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]);
    n_neck.parent = Some(hips);
    n_neck.children = vec![head];
    let mut n_hips = make_tr_node("hips", [0.0, 0.9, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]);
    n_hips.children = vec![neck];
    scene.nodes = vec![n_head, n_neck, n_hips];
    scene.roots = vec![hips];

    let mut hb = BTreeMap::new();
    hb.insert("hips".into(), VrmHumanBone::new(hips));
    hb.insert("neck".into(), VrmHumanBone::new(neck));
    hb.insert("head".into(), VrmHumanBone::new(head));
    let mut fp = VrmFirstPerson::new(Vec::new());
    fp.first_person_bone = Some(neck);
    let mut la = VrmLookAt::default();
    la.kind = Some(VrmLookAtKind::Expression);
    la.offset_from_head_bone = Some([0.0, 0.08, -0.02]);
    la.range_map_horizontal_outer = Some(VrmLookAtRange::new(Some(60.0), Some(0.8)));
    la.range_map_vertical_down = Some(VrmLookAtRange::new(Some(45.0), Some(0.7)));
    la.range_map_vertical_up = Some(VrmLookAtRange::new(Some(50.0), Some(0.9)));

    let mut avatar = VrmAvatar::new("1.0");
    avatar.humanoid = Some(VrmHumanoid::new(hb));
    avatar.first_person = Some(fp);
    avatar.look_at = Some(la);
    let mut vrm = VrmData::new(VrmSpecVersion::V1);
    vrm.avatar = Some(avatar);
    scene.vrm = Some(Box::new(vrm));

    let asset =
        extract_asset(&scene, &ExtractConfig::default()).expect("extract expression lookat");
    let look = asset.look_at.expect("look_at");
    assert_eq!(look.reference_bone, asset.skeleton.bone_of(neck));
    assert!(
        asset
            .vrm_diagnostics
            .iter()
            .any(|d| matches!(d.kind, VrmDiagnosticKind::LookAtUsingFirstPersonFallback(_)))
    );
    match look.target {
        ExtractedLookAtTarget::Expression(expr) => {
            assert!((expr.horizontal_outer.input_max_deg - 60.0).abs() < 1e-5);
            assert!((expr.horizontal_outer.output_weight_scale - 0.8).abs() < 1e-5);
            assert!((expr.vertical_down.output_weight_scale - 0.7).abs() < 1e-5);
            assert!((expr.vertical_up.output_weight_scale - 0.9).abs() < 1e-5);
        }
        other => panic!("expected Expression look_at, got {other:?}"),
    }

    // 2. Non-VRM skeleton falls back to `auto_map_humanoid_by_names`, and sheared matrix enforces
    //    Strict rejection / Lossy opt-in reporting!
    let mut non_vrm = Scene::new();
    non_vrm.space = SceneSpace::WGPU;
    let r = non_vrm.add_root_node(make_tr_node(
        "mixamorig:Hips",
        [0.0, 0.95, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [1.0; 3],
    ));
    let mut sp = Node::new();
    sp.name = Some("mixamorig:Spine".into());
    let mut cols = BMat4::IDENTITY.columns;
    cols[1][0] = 0.2; // XY shear
    cols[3] = [0.0, 0.25, 0.0, 1.0];
    sp.transform = AuthoredTransform::Matrix(BMat4::from_cols_array_2d(cols));
    let sp_id = non_vrm.add_child_node(r, sp).unwrap();

    // Strict rejects shear.
    let err = extract_skeleton(&non_vrm, &SkeletonConfig::default()).unwrap_err();
    assert!(matches!(err, BridgeError::ShearedOrNonTrsTransform { node, .. } if node == sp_id));

    // Lossy succeeds, reports reconstruction error, and auto-maps Mixamo names!
    let lossy_asset = extract_asset(
        &non_vrm,
        &ExtractConfig {
            skeleton: SkeletonConfig {
                transform_policy: TransformDecomposePolicy::Lossy {
                    max_reconstruction_error: Some(0.5),
                },
                ..Default::default()
            },
            humanoid: HumanoidExtractConfig {
                fallback_to_name_heuristics: true,
                require_vrm1: true,
            },
            ..Default::default()
        },
    )
    .expect("lossy non-vrm extract");
    assert_eq!(lossy_asset.skeleton.lossy_transforms.len(), 1);
    assert!(lossy_asset.skeleton.lossy_transforms[0].max_matrix_error > 0.1);
    assert_eq!(
        lossy_asset.humanoid.get(HumanoidBone::Hips),
        lossy_asset.skeleton.bone_of(r)
    );
    assert_eq!(
        lossy_asset.humanoid.get(HumanoidBone::Spine),
        lossy_asset.skeleton.bone_of(sp_id)
    );

    // 3. Un-normalized VRM 0.x scene is explicitly rejected when `require_vrm1 = true`.
    let mut raw_v0 = Importer::default()
        .with_mode(ImportMode::Lenient)
        .read_bytes("raw_v0.vrm", &build_equivalent_vrm0_json())
        .expect("raw vrm0 import")
        .into_scene();
    let unnorm_err = extract_asset(&raw_v0, &ExtractConfig::default()).unwrap_err();
    assert!(matches!(unnorm_err, BridgeError::UnnormalizedVrm0));
    condition_scene(&mut raw_v0, &ConditioningConfig::default()).expect("condition raw v0");
    assert!(extract_asset(&raw_v0, &ExtractConfig::default()).is_ok());

    // 4. Left-handed space (Unity: +Y up, +Z forward, LH) preserves asymmetric vertical LookAt limits!
    let unity_pipeline = conditioning_pipeline(&ConditioningConfig::for_space(SceneSpace::UNITY));
    let unity_report = Importer::default()
        .with_mode(ImportMode::Strict)
        .with_postprocess(unity_pipeline)
        .read_bytes("equiv_v1_unity.vrm", &build_equivalent_vrm1_json())
        .expect("import vrm1 unity");
    let unity_asset =
        extract_from_report(&unity_report, &ExtractConfig::default()).expect("extract unity vrm1");
    assert_eq!(
        unity_asset.skeleton.skeleton.coord_system(),
        CoordSystem::LH_Y_UP
    );
    let ExtractedLookAtTarget::Bone(unity_look) = unity_asset.look_at.unwrap().target else {
        panic!("expected Bone look_at");
    };
    let left_eye_cfg = unity_look.left_eye.unwrap();
    // Target high above eye (+Y, +Z in Unity LH): must clamp to vertical_up (14°), NOT vertical_down (10°).
    let mut pose_up = Pose::from_rest(&unity_asset.skeleton.skeleton);
    let mut st_up = LookAtState::default();
    assert!(apply_look_at(
        &unity_asset.skeleton.skeleton,
        &mut pose_up,
        &left_eye_cfg,
        &mut st_up,
        Vec3::new(0.0, 5.0, 1.0),
        1.0 / 60.0,
    ));
    let gaze_up = quat_mul_vec3(pose_up.local(left_eye_cfg.bone).rotation, Vec3::Z);
    let up_deg = afterpose::math::asin(gaze_up.y).to_degrees();
    assert!(
        (up_deg - 14.0).abs() < 0.25,
        "Unity LH upward gaze should clamp to 14° (vertical_up), got {up_deg:.2}°"
    );

    // 5. `extract_from_report` rejects error diagnostics and retains warnings.
    let mut warn_report = unity_report;
    let initial_diags = warn_report.diagnostics.len();
    warn_report
        .diagnostics
        .push(Diagnostic::warning("TEST_WARN", "advisory"));
    let warn_asset = extract_from_report(&warn_report, &ExtractConfig::default()).unwrap();
    assert_eq!(warn_asset.import_diagnostics.len(), initial_diags + 1);

    warn_report
        .diagnostics
        .push(Diagnostic::error("TEST_ERR", "synthetic failure"));
    let rep_err = extract_from_report(&warn_report, &ExtractConfig::default()).unwrap_err();
    assert!(matches!(
        rep_err,
        BridgeError::ImportReportHasErrors { error_count: 1, .. }
    ));
}

#[test]
fn audit_counterexamples_vrm_lookat_rangemap_twisted_head_and_spring_guards() {
    assert_eq!(MAX_BONES, 65_534);

    // 1. VRM 1.0 Bone LookAt: shared LookAt space, proportional `inputMaxValue` scaling,
    //    `inputMaxValue == 0`, close-range straight-ahead zero yaw, and 90-deg twisted head rest!
    let mut s = Scene::new();
    s.space = SceneSpace::WGPU;
    let hips = s.add_root_node(make_tr_node(
        "hips",
        [0.0, 0.9, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [1.0; 3],
    ));
    // Twist head rest orientation 90 deg around Y (like VRM1_Constraint_Twist_Sample),
    // with eyes counter-rotated so their rest model forward aligns with WGPU -Z.
    let head_rot = quat_from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2);
    let head = s
        .add_child_node(
            hips,
            make_tr_node("head", [0.0, 0.6, 0.0], head_rot.to_array(), [1.0; 3]),
        )
        .unwrap();
    let inv_head_rot = head_rot.conjugate();
    let leye = s
        .add_child_node(
            head,
            make_tr_node(
                "leftEye",
                (inv_head_rot * Vec3::new(-0.03, 0.08, -0.08)).to_array(),
                inv_head_rot.to_array(),
                [1.0; 3],
            ),
        )
        .unwrap();
    let reye = s
        .add_child_node(
            head,
            make_tr_node(
                "rightEye",
                (inv_head_rot * Vec3::new(0.03, 0.08, -0.08)).to_array(),
                inv_head_rot.to_array(),
                [1.0; 3],
            ),
        )
        .unwrap();

    let mut hb = BTreeMap::new();
    hb.insert("hips".into(), VrmHumanBone::new(hips));
    hb.insert("head".into(), VrmHumanBone::new(head));
    hb.insert("leftEye".into(), VrmHumanBone::new(leye));
    hb.insert("rightEye".into(), VrmHumanBone::new(reye));
    let mut la = VrmLookAt::default();
    la.kind = Some(VrmLookAtKind::Bone);
    la.offset_from_head_bone = Some((inv_head_rot * Vec3::new(0.0, 0.06, -0.05)).to_array());
    la.range_map_horizontal_inner = Some(VrmLookAtRange::new(Some(90.0), Some(10.0)));
    la.range_map_horizontal_outer = Some(VrmLookAtRange::new(Some(90.0), Some(18.0)));
    la.range_map_vertical_down = Some(VrmLookAtRange::new(Some(90.0), Some(10.0)));
    la.range_map_vertical_up = Some(VrmLookAtRange::new(Some(0.0), Some(14.0))); // inputMaxValue = 0!
    let mut avatar = VrmAvatar::new("1.0");
    avatar.humanoid = Some(VrmHumanoid::new(hb));
    avatar.look_at = Some(la);
    let mut vrm = VrmData::new(VrmSpecVersion::V1);
    vrm.avatar = Some(avatar);
    s.vrm = Some(Box::new(vrm));

    let asset = extract_asset(&s, &ExtractConfig::default()).expect("extract twisted lookat");
    let look = asset.look_at.unwrap();
    let sk = &asset.skeleton.skeleton;
    let le_bone = asset.humanoid.get(HumanoidBone::LeftEye).unwrap();
    let re_bone = asset.humanoid.get(HumanoidBone::RightEye).unwrap();

    // 1a. Close-range target 20 cm straight ahead of look-at origin (0, 1.56, -0.25):
    //     BOTH eyes must stay near 0 deg yaw (shared LookAt space, NOT cross-eyed ±8.5 deg!).
    let mut pose = Pose::from_rest(sk);
    let angles_front = look
        .compute_gaze_angles(sk, &mut pose, Vec3::new(0.0, 1.56, -0.25))
        .unwrap();
    assert!(angles_front.yaw_left_deg.abs() < 1e-3);
    assert!(angles_front.pitch_down_deg.abs() < 1e-3);
    assert!(look.apply_bone_look_at(sk, &mut pose, Vec3::new(0.0, 1.56, -0.25), 1.0));
    let le_fwd = quat_mul_vec3(
        extract_rotation_or_identity(pose.model_lazy(sk, le_bone).matrix3),
        Vec3::NEG_Z,
    );
    let re_fwd = quat_mul_vec3(
        extract_rotation_or_identity(pose.model_lazy(sk, re_bone).matrix3),
        Vec3::NEG_Z,
    );
    assert!(le_fwd.x.abs() < 1e-4 && re_fwd.x.abs() < 1e-4);

    // 1b. 5-degree target to character-left (-X, -Z) at eye height:
    //     leftEye uses horizontal_outer (5/90 * 18° = 1.0°), rightEye uses horizontal_inner (5/90 * 10° = 0.556°)!
    let ang5 = 5.0_f32.to_radians();
    let target_5_left = Vec3::new(
        -afterpose::math::sin(ang5),
        1.56,
        -0.05 - afterpose::math::cos(ang5),
    );
    assert!(look.apply_bone_look_at(sk, &mut pose, target_5_left, 1.0));
    let le_fwd_5 = quat_mul_vec3(
        extract_rotation_or_identity(pose.model_lazy(sk, le_bone).matrix3),
        Vec3::NEG_Z,
    );
    let re_fwd_5 = quat_mul_vec3(
        extract_rotation_or_identity(pose.model_lazy(sk, re_bone).matrix3),
        Vec3::NEG_Z,
    );
    let le_yaw_deg = afterpose::math::atan2(-le_fwd_5.x, -le_fwd_5.z).to_degrees();
    let re_yaw_deg = afterpose::math::atan2(-re_fwd_5.x, -re_fwd_5.z).to_degrees();
    assert!(
        (le_yaw_deg - 1.0).abs() < 0.05,
        "expected ~1.0°, got {le_yaw_deg:.3}°"
    );
    assert!(
        (re_yaw_deg - (5.0 / 90.0 * 10.0)).abs() < 0.05,
        "expected ~0.556°, got {re_yaw_deg:.3}°"
    );

    // 1c. `inputMaxValue == 0.0` on vertical_up saturates immediately to 14° for any upward gaze!
    let ang1 = 1.0_f32.to_radians();
    let target_up_1deg = Vec3::new(
        0.0,
        1.56 + afterpose::math::sin(ang1),
        -0.05 - afterpose::math::cos(ang1),
    );
    assert!(look.apply_bone_look_at(sk, &mut pose, target_up_1deg, 1.0));
    let le_fwd_up = quat_mul_vec3(
        extract_rotation_or_identity(pose.model_lazy(sk, le_bone).matrix3),
        Vec3::NEG_Z,
    );
    let le_up_deg = afterpose::math::asin(le_fwd_up.y).to_degrees();
    assert!(
        (le_up_deg - 14.0).abs() < 0.1,
        "inputMaxValue=0 should saturate to 14°, got {le_up_deg:.2}°"
    );

    // 2. Non-unit `gravityDir = [0.5, 0, 0]` preserves magnitude and matches baozi-eval!
    {
        let mut gs = Scene::new();
        gs.space = SceneSpace::WGPU;
        let root = gs.add_root_node(make_tr_node(
            "root",
            [0.0; 3],
            [0.0, 0.0, 0.0, 1.0],
            [1.0; 3],
        ));
        let h = gs
            .add_child_node(
                root,
                make_tr_node("h", [0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
            )
            .unwrap();
        let t = gs
            .add_child_node(
                h,
                make_tr_node("t", [0.0, -0.2, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
            )
            .unwrap();
        let mut jh = VrmSpringJoint::new(h);
        jh.stiffness = 0.5;
        jh.drag_force = 0.4;
        jh.gravity_power = 1.0;
        jh.gravity_dir = [0.5, 0.0, 0.0]; // non-unit!
        let jt = VrmSpringJoint::new(t);
        let mut sb = VrmSpringBone::new("1.0");
        sb.springs.push(VrmSpring::new(vec![jh, jt]));
        let mut vrm = VrmData::new(VrmSpecVersion::V1);
        vrm.spring_bone = Some(sb);
        gs.vrm = Some(Box::new(vrm));

        let g_asset = extract_asset(
            &gs,
            &ExtractConfig {
                spring: SpringExtractConfig {
                    substep: SubstepConfig {
                        fixed_dt: 1.0 / 60.0,
                        max_substeps: 4,
                        constraint_iterations: 3,
                        interpolate_output: false,
                        max_angular_speed: None,
                    },
                    target_pose: TargetPoseSource::InitialRestPose,
                    collide_rods: false,
                    require_vrm1: true,
                },
                ..Default::default()
            },
        )
        .unwrap();
        let rig = g_asset.spring_rig.as_ref().unwrap();
        let mut ap = Pose::from_rest(&g_asset.skeleton.skeleton);
        let mut ast = SpringRigState::new(rig);
        let mut bp = ScenePose::from_rest(&gs).unwrap();
        let mut bst = VrmSpringBoneSolver::new(&gs, &bp).unwrap();
        let tb = g_asset.skeleton.bone_of(t).unwrap();
        for _ in 0..20 {
            step_spring_bones(
                &g_asset.skeleton.skeleton,
                &mut ap,
                rig,
                &mut ast,
                &ExternalForceInput::default(),
                1.0 / 60.0,
                &mut NoopDebugSink,
            );
            bst.step(&gs, &mut bp, 1.0 / 60.0).unwrap();
            let p_a = Vec3::from(ap.model_lazy(&g_asset.skeleton.skeleton, tb).translation);
            let p_b = bp.worlds()[t].transform_point3(BVec3::ZERO);
            assert!(world_pos_err_m(p_a, p_b) < 1e-3);
        }
    }

    // 3. SpringBone topology guards (skipped intermediate bone, scaled center, shared tail,
    //    legacy V0 with require_vrm1=false), invalid NodeConstraint weight, and condition_scene
    //    pre-validation (no panic on invalid V0 node ref!).
    {
        let mut ts = Scene::new();
        ts.space = SceneSpace::WGPU;
        let r = ts.add_root_node(make_tr_node("r", [0.0; 3], [0.0, 0.0, 0.0, 1.0], [2.0; 3]));
        let a = ts
            .add_child_node(
                r,
                make_tr_node("a", [0.0, 0.5, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
            )
            .unwrap();
        let x = ts
            .add_child_node(
                a,
                make_tr_node("x", [0.0, -0.1, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
            )
            .unwrap();
        let b = ts
            .add_child_node(
                x,
                make_tr_node("b", [0.0, -0.1, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
            )
            .unwrap();

        // 3a. Skipped intermediate bone `x` in `[a, b]` -> UnsupportedSpringTopology!
        let mut s_skip = ts.clone();
        let mut sb = VrmSpringBone::new("1.0");
        sb.springs.push(VrmSpring::new(vec![
            VrmSpringJoint::new(a),
            VrmSpringJoint::new(b),
        ]));
        let mut vrm = VrmData::new(VrmSpecVersion::V1);
        vrm.spring_bone = Some(sb);
        s_skip.vrm = Some(Box::new(vrm));
        assert!(matches!(
            extract_asset(&s_skip, &ExtractConfig::default()),
            Err(BridgeError::UnsupportedSpringTopology { .. })
        ));

        // 3b. Scaled `center` bone `r` (scale=2) -> UnsupportedSpringTopology!
        let mut s_center = ts.clone();
        let mut sb2 = VrmSpringBone::new("1.0");
        let mut sp = VrmSpring::new(vec![VrmSpringJoint::new(a), VrmSpringJoint::new(x)]);
        sp.center = Some(r);
        sb2.springs.push(sp);
        let mut vrm2 = VrmData::new(VrmSpecVersion::V1);
        vrm2.spring_bone = Some(sb2);
        s_center.vrm = Some(Box::new(vrm2));
        assert!(matches!(
            extract_asset(&s_center, &ExtractConfig::default()),
            Err(BridgeError::UnsupportedSpringTopology { .. })
        ));

        // 3c. Cross-chain shared tail bone `[a, x]` and `[x, b]` -> UnsupportedSpringTopology!
        let mut s_dup = ts.clone();
        let mut sb3 = VrmSpringBone::new("1.0");
        sb3.springs.push(VrmSpring::new(vec![
            VrmSpringJoint::new(a),
            VrmSpringJoint::new(x),
        ]));
        sb3.springs.push(VrmSpring::new(vec![
            VrmSpringJoint::new(x),
            VrmSpringJoint::new(b),
        ]));
        let mut vrm3 = VrmData::new(VrmSpecVersion::V1);
        vrm3.spring_bone = Some(sb3);
        s_dup.vrm = Some(Box::new(vrm3));
        assert!(matches!(
            extract_asset(&s_dup, &ExtractConfig::default()),
            Err(BridgeError::UnsupportedSpringTopology { .. })
        ));

        // 3d. Legacy V0 single-joint spring rejected even with require_vrm1 = false!
        let mut s_v0 = ts.clone();
        let mut sb_v0 = VrmSpringBone::new("0.0");
        sb_v0
            .springs
            .push(VrmSpring::new(vec![VrmSpringJoint::new(a)]));
        let mut vrm_v0 = VrmData::new(VrmSpecVersion::V0);
        vrm_v0.spring_bone = Some(sb_v0);
        s_v0.vrm = Some(Box::new(vrm_v0));
        let mut cfg_relaxed = ExtractConfig::default();
        cfg_relaxed.humanoid.require_vrm1 = false;
        cfg_relaxed.spring.require_vrm1 = false;
        assert!(matches!(
            extract_asset(&s_v0, &cfg_relaxed),
            Err(BridgeError::UnnormalizedVrm0)
        ));

        // 3e. Out-of-range / NaN NodeConstraint weight rejected!
        for bad_w in [-0.1_f32, 1.1, f32::NAN] {
            let mut s_nc = ts.clone();
            let mut vrm_nc = VrmData::new(VrmSpecVersion::V1);
            vrm_nc.node_constraints.push(VrmNodeConstraintBinding::new(
                x,
                VrmNodeConstraint::new(a, bad_w, VrmConstraintKind::Rotation),
            ));
            s_nc.vrm = Some(Box::new(vrm_nc));
            assert!(matches!(
                extract_asset(&s_nc, &ExtractConfig::default()),
                Err(BridgeError::InvalidNodeConstraintWeight { binding: 0, .. })
            ));
        }

        // 3f. Unvalidated V0 scene with out-of-range joint returns BridgeError::InvalidScene, no panic!
        let mut bad_v0 = Scene::new();
        bad_v0.space = SceneSpace::GLTF;
        let _only = bad_v0.add_root_node(make_tr_node(
            "only",
            [0.0; 3],
            [0.0, 0.0, 0.0, 1.0],
            [1.0; 3],
        ));
        let mut sb_bad = VrmSpringBone::new("0.0");
        sb_bad
            .springs
            .push(VrmSpring::new(vec![VrmSpringJoint::new(NodeId::new(99))]));
        let mut vrm_bad = VrmData::new(VrmSpecVersion::V0);
        vrm_bad.spring_bone = Some(sb_bad);
        bad_v0.vrm = Some(Box::new(vrm_bad));
        assert!(matches!(
            condition_scene(&mut bad_v0, &ConditioningConfig::default()),
            Err(BridgeError::InvalidScene(_))
        ));
    }

    // 4. Real VRM 1.0 JSON import of `VRMC_springBone_extended_collider` plane:
    //    omitted `normal` defaults to glTF `+Z` (WGPU `-Z` after ConvertSpace), while explicit
    //    `normal: [0, 1, 0]` stays `+Y`!
    {
        let json = r#"{
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [
                { "name": "root", "children": [1] },
                { "name": "hair_0", "translation": [0.0, 1.0, 0.0], "children": [2] },
                { "name": "hair_1", "translation": [0.0, -0.2, 0.0] }
            ],
            "extensionsUsed": ["VRMC_springBone", "VRMC_springBone_extended_collider"],
            "extensions": {
                "VRMC_springBone": {
                    "specVersion": "1.0",
                    "colliders": [
                        {
                            "node": 0,
                            "shape": { "sphere": { "offset": [0, 0, 0], "radius": 0.01 } },
                            "extensions": {
                                "VRMC_springBone_extended_collider": {
                                    "specVersion": "1.0",
                                    "shape": { "plane": { "offset": [0.0, 0.0, 0.0] } }
                                }
                            }
                        },
                        {
                            "node": 0,
                            "shape": { "sphere": { "offset": [0, 0, 0], "radius": 0.01 } },
                            "extensions": {
                                "VRMC_springBone_extended_collider": {
                                    "specVersion": "1.0",
                                    "shape": { "plane": { "offset": [0.0, 0.0, 0.0], "normal": [0.0, 1.0, 0.0] } }
                                }
                            }
                        }
                    ],
                    "colliderGroups": [{ "colliders": [0, 1] }],
                    "springs": [{
                        "joints": [{ "node": 1 }, { "node": 2 }],
                        "colliderGroups": [0]
                    }]
                }
            }
        }"#;
        let report_gltf = Importer::default()
            .with_mode(ImportMode::Strict)
            .read_bytes("ext_plane_default.vrm", json.as_bytes())
            .expect("import gltf extended plane");
        let asset_gltf = extract_from_report(&report_gltf, &ExtractConfig::default()).unwrap();
        let rig_gltf = asset_gltf.spring_rig.as_ref().unwrap();
        assert_eq!(rig_gltf.colliders().len(), 2);
        match rig_gltf.colliders()[0].shape {
            ColliderShape::HalfSpacePlane { normal, .. } => {
                assert!(
                    vec3_length(normal - Vec3::Z) < 1e-5,
                    "omitted plane normal in glTF must default to +Z, got {normal:?}"
                );
            }
            other => panic!("expected HalfSpacePlane, got {other:?}"),
        }
        match rig_gltf.colliders()[1].shape {
            ColliderShape::HalfSpacePlane { normal, .. } => {
                assert!(
                    vec3_length(normal - Vec3::Y) < 1e-5,
                    "explicit plane normal [0,1,0] must stay +Y, got {normal:?}"
                );
            }
            other => panic!("expected HalfSpacePlane, got {other:?}"),
        }

        // And after conditioning to SceneSpace::WGPU (+Y up, -Z front), glTF +Z flips to WGPU -Z
        // while +Y remains +Y!
        let report_wgpu = Importer::default()
            .with_mode(ImportMode::Strict)
            .with_postprocess(conditioning_pipeline(&ConditioningConfig::default()))
            .read_bytes("ext_plane_wgpu.vrm", json.as_bytes())
            .expect("import wgpu extended plane");
        let asset_wgpu = extract_from_report(&report_wgpu, &ExtractConfig::default()).unwrap();
        let rig_wgpu = asset_wgpu.spring_rig.as_ref().unwrap();
        match rig_wgpu.colliders()[0].shape {
            ColliderShape::HalfSpacePlane { normal, .. } => {
                assert!(
                    vec3_length(normal - Vec3::NEG_Z) < 1e-5,
                    "omitted plane normal in WGPU must be -Z, got {normal:?}"
                );
            }
            other => panic!("expected HalfSpacePlane, got {other:?}"),
        }
        match rig_wgpu.colliders()[1].shape {
            ColliderShape::HalfSpacePlane { normal, .. } => {
                assert!(
                    vec3_length(normal - Vec3::Y) < 1e-5,
                    "explicit plane normal [0,1,0] in WGPU must stay +Y, got {normal:?}"
                );
            }
            other => panic!("expected HalfSpacePlane, got {other:?}"),
        }
    }
}
