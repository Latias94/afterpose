//! A bent reference pose leaves reach margin for independent hand and foot goals.
use afterpose::retarget::{
    HumanoidBone::*, HumanoidProfile, HumanoidSide, RetargetConfig, RetargetLimbIk,
};
use afterpose::{BoneId, Skeleton, SkeletonBuilder, Transform};
use glam::Vec3;

pub fn humanoid(height: f32, arm: f32) -> Skeleton {
    let mut b = SkeletonBuilder::new(Default::default());
    let mut add = |parent, v| b.add_bone(parent, Transform::from_translation(v));
    let hips = add(None, Vec3::Y * height);
    for side in [-1., 1.] {
        let thigh = add(Some(hips), Vec3::X * (side * 0.14 * height));
        let knee = add(Some(thigh), Vec3::new(0., -0.5, -0.23) * height);
        add(Some(knee), Vec3::new(0., -0.5, 0.23) * height);
        let shoulder = add(Some(hips), Vec3::new(side * 0.2, 0.45, 0.) * height);
        let elbow = add(Some(shoulder), Vec3::new(side * 0.2, -0.23, -0.12) * arm);
        add(Some(elbow), Vec3::new(-side * 0.2, 0.1, -0.24) * arm);
    }
    add(Some(hips), Vec3::Y * (0.8 * height));
    b.build().unwrap().0
}

pub fn four_limbs() -> RetargetConfig {
    let mut profile = HumanoidProfile::default();
    for (i, slot) in [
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
    ]
    .into_iter()
    .enumerate()
    {
        profile.set(slot, BoneId(i as u16));
    }
    let mut cfg = RetargetConfig {
        src_profile: profile,
        tgt_profile: profile,
        ..Default::default()
    };
    for side in [HumanoidSide::Left, HumanoidSide::Right] {
        cfg.ik_limbs
            .push(RetargetLimbIk::from_humanoid_leg(&profile, &profile, side).unwrap());
        cfg.ik_limbs
            .push(RetargetLimbIk::from_humanoid_arm(&profile, &profile, side).unwrap());
    }
    cfg
}
