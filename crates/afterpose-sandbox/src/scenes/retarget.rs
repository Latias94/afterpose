//! Compare a common model-space motion before applying the two display offsets.
use super::*;
use crate::rig::Body;
use afterpose::{
    Skeleton, SkeletonBuilder,
    math::{quat_from_axis_angle, quat_mul},
    retarget::*,
};
use std::sync::LazyLock;

const HIPS: f32 = 1.33;
const ARMS: f32 = 1.50;
const SOLE: f32 = 0.06;
pub(super) const OFFSET: Vec3 = Vec3::new(0.86, 0., 0.);

// Maps borrow immutable reference skeletons. Keep those references independent of
// scene switches, with per-scene mutable poses and scratch.
static REFERENCE: LazyLock<(Skeleton, Skeleton, Body)> = LazyLock::new(|| {
    let source = Rig::humanoid(true, false);
    let body = source.body.unwrap();
    let sk = source.skeleton;
    let mut locals = sk.rest_locals().to_vec();
    for local in &mut locals {
        local.translation *= 1.15;
    }
    locals[0].translation = sk.rest_local(BoneId(0)).translation * HIPS;
    for [hip, knee, ankle, toe] in body.legs.unwrap() {
        // Keep both reference ankles at the same height despite unequal thigh/shin ratios.
        let ankle_height = sk.rest_models()[ankle.index()].translation.y;
        let length = locals[0].translation.y - ankle_height;
        locals[hip.index()].translation = sk.rest_local(hip).translation * HIPS;
        locals[knee.index()].translation = vec3(0., -0.54 * length, 0.095);
        locals[ankle.index()].translation = vec3(0., -0.46 * length, -0.095);
        locals[toe.index()].translation.y = sk.rest_local(toe).translation.y;
    }
    for arm in body.arms {
        for id in [arm.elbow, arm.roll, arm.wrist] {
            locals[id.index()].translation = sk.rest_local(id).translation * ARMS;
        }
    }
    let mut builder = SkeletonBuilder::new(COORD);
    for (i, local) in locals.into_iter().enumerate() {
        builder.add_bone(sk.parent(BoneId(i as u16)).map(|p| p.0), local);
    }
    (sk, builder.build().unwrap().0, body)
});

pub struct Retarget {
    pub(super) source: Rig,
    pub ik: bool,
    pub reach: f32,
    fk: RetargetMap<'static>,
    corrected: RetargetMap<'static>,
    scratch: RetargetScratch,
    max_error: f32,
}

impl Retarget {
    pub(super) fn target() -> Rig {
        let mut target = Rig::new(REFERENCE.1.clone());
        target.body = Some(REFERENCE.2);
        target
    }

    pub(super) fn new() -> Self {
        use HumanoidBone::*;
        let (src, tgt, body) = &*REFERENCE;
        let mut source = Rig::new(src.clone());
        source.body = Some(*body);
        let mut profile = HumanoidProfile::default();
        profile.set(Hips, body.pelvis);
        profile.set(Chest, body.chest);
        profile.set(Head, body.head);
        for (i, slots) in [
            [
                LeftUpperArm,
                LeftLowerArm,
                LeftHand,
                LeftUpperLeg,
                LeftLowerLeg,
                LeftFoot,
                LeftToes,
            ],
            [
                RightUpperArm,
                RightLowerArm,
                RightHand,
                RightUpperLeg,
                RightLowerLeg,
                RightFoot,
                RightToes,
            ],
        ]
        .into_iter()
        .enumerate()
        {
            let arm = body.arms[i];
            let [hip, knee, ankle, toe] = body.legs.unwrap()[i];
            for (slot, id) in
                slots
                    .into_iter()
                    .zip([arm.shoulder, arm.elbow, arm.wrist, hip, knee, ankle, toe])
            {
                profile.set(slot, id);
            }
        }
        let mut cfg = RetargetConfig {
            src_profile: profile,
            tgt_profile: profile,
            ..Default::default()
        };
        let fk = RetargetMap::build(src, tgt, &cfg).unwrap();
        for side in [HumanoidSide::Left, HumanoidSide::Right] {
            cfg.ik_limbs
                .push(RetargetLimbIk::from_humanoid_arm(&profile, &profile, side).unwrap());
            cfg.ik_limbs
                .push(RetargetLimbIk::from_humanoid_leg(&profile, &profile, side).unwrap());
        }
        let corrected = RetargetMap::build(src, tgt, &cfg).unwrap();
        let scratch = RetargetScratch::new(&corrected);
        Self {
            source,
            ik: true,
            reach: 1.,
            fk,
            corrected,
            scratch,
            max_error: 0.,
        }
    }

    fn animate(&mut self, t: f32) {
        let r = &mut self.source;
        r.reset();
        let body = r.body.unwrap();
        let phase = t * 4.;
        r.stride(phase, 0.32);
        r.pose.set_local_translation(
            &r.skeleton,
            body.pelvis,
            Vec3::Y * (-0.074 + 0.012 * cos(2. * phase)),
        );
        for ([hip, knee, ankle, _], s) in body.legs.unwrap().into_iter().zip([1., -1.]) {
            let lift = 0.16 * (s * cos(phase)).max(0.);
            let target = vec3(r.pos(hip).x, SOLE + lift, 0.21 * s * sin(phase));
            apply_two_bone_ik(
                &r.skeleton,
                &mut r.pose,
                &TwoBoneIkParams {
                    start: hip,
                    mid: knee,
                    end: ankle,
                    target,
                    pole_vector: Vec3::Z,
                    mid_axis: Vec3::X,
                    soften: 1.,
                    soften_curve: SoftenCurve::Rational,
                    twist_angle: Radians::ZERO,
                    weight: 1.,
                },
            );
            apply_end_effector_rotation(&r.skeleton, &mut r.pose, ankle, Quat::IDENTITY, 1.);
        }
        let arm = body.arms[0];
        let reach = self.reach * (0.5 + 0.5 * cos(phase));
        r.rotate(
            arm.shoulder,
            quat_mul(
                quat_from_axis_angle(Vec3::Y, -0.5 * reach),
                quat_from_axis_angle(Vec3::Z, -1.25 + 1.45 * reach),
            ),
        );
        r.rotate(
            arm.elbow,
            quat_from_axis_angle(Vec3::Y, -1.35 + 0.22 * reach),
        );
    }

    pub(super) fn step(&mut self, target: &mut Rig, g: &mut Geometry, t: f32) -> (Vec3, String) {
        self.animate(t);
        let source = &mut self.source;
        let map = if self.ik { &self.corrected } else { &self.fk };
        retarget_pose(map, &source.pose, &mut target.pose, &mut self.scratch).unwrap();
        let body = source.body.unwrap();
        let hips = source.pos(body.pelvis);
        let dest = target.pos(body.pelvis);
        self.max_error = 0.;
        for (arm, [_, _, ankle, _]) in body.arms.into_iter().zip(body.legs.unwrap()) {
            let hand = dest + (source.pos(arm.wrist) - hips) * ARMS;
            let foot = source.pos(ankle);
            let ground = vec3(foot.x * HIPS, foot.y, foot.z * HIPS);
            let target_foot = target.pos(ankle);
            for (actual, goal) in [(target.pos(arm.wrist), hand), (target_foot, ground)] {
                self.max_error = self.max_error.max(actual.distance(goal));
                g.draw_sphere(goal + OFFSET, 0.049, AMBER);
                g.draw_line(goal + OFFSET, actual + OFFSET, AMBER);
            }
            for p in [foot - OFFSET, target_foot + OFFSET] {
                if (p.y - SOLE).abs() <= 0.001 {
                    let floor = vec3(p.x, 0.005, p.z);
                    g.draw_line(p, floor, MINT);
                    g.ring(floor, Vec3::Y, 0.105, MINT);
                }
            }
        }
        source.pose.set_root(Affine3A::from_translation(-OFFSET));
        target.pose.set_root(Affine3A::from_translation(OFFSET));
        for (p, color) in [(-OFFSET, CORAL), (OFFSET, CYAN)] {
            g.ring(p + Vec3::Y * 0.003, Vec3::Y, 0.51, color);
        }
        (
            vec3(0.16, 1.06, 0.),
            format!("Max limb error   {:.2} mm", self.max_error * 1000.),
        )
    }
}

#[test]
fn goals_stay_aligned_across_a_stride_and_diverge_without_ik() {
    let has_ring = |scene: &Scene, target: bool| {
        scene
            .debug
            .line_segments(MINT)
            .any(|(a, b)| (a.x > 0.) == target && a.y == b.y)
    };
    let mut scene = Scene::new(Kind::Retarget);
    for _ in 0..120 {
        scene.step(1. / 60.);
        let Demo::Retarget(r) = &scene.demo else {
            unreachable!()
        };
        assert!(r.max_error < 0.001, "{} at {}", scene.metric, scene.time);
        assert!(scene.debug.line_segments(AMBER).next().is_some());
        assert!(has_ring(&scene, false) && has_ring(&scene, true));
    }
    let Demo::Retarget(r) = &mut scene.demo else {
        unreachable!()
    };
    r.ik = false;
    scene.step(0.);
    let Demo::Retarget(r) = &scene.demo else {
        unreachable!()
    };
    assert!(r.max_error > 0.01);
    // With correction off, a planted source can have both target feet off the floor.
    let mut saw_gap = false;
    for _ in 0..120 {
        scene.step(1. / 60.);
        let ankles = scene
            .rig
            .body
            .unwrap()
            .legs
            .unwrap()
            .map(|[_, _, ankle, _]| scene.rig.pos(ankle));
        let contact = ankles.iter().any(|p| (p.y - SOLE).abs() <= 0.001);
        assert!(has_ring(&scene, false));
        assert_eq!(has_ring(&scene, true), contact, "{ankles:?}");
        saw_gap |= !contact;
    }
    assert!(saw_gap);
}
