//! Metre-scale rigs, Y up and facing +Z. Author in DFS order so joint handles
//! can be kept across clips and solver configurations.
use afterpose::{
    BoneId, CoordSystem, Pose, Skeleton, SkeletonBuilder, Transform,
    math::{cos, sin},
};
use glam::{Affine3A, Quat, Vec3, vec3};

pub const COORD: CoordSystem = CoordSystem::RH_Y_UP_POS_Z;
#[derive(Clone, Copy)]
pub struct Arm {
    pub clavicle: BoneId,
    pub shoulder: BoneId,
    pub elbow: BoneId,
    pub roll: BoneId,
    pub wrist: BoneId,
}
#[derive(Clone, Copy)]
pub struct Body {
    pub pelvis: BoneId,
    pub chest: BoneId,
    pub head: BoneId,
    pub arms: [Arm; 2],
    pub legs: Option<[[BoneId; 4]; 2]>,
}

pub struct Rig {
    pub skeleton: Skeleton,
    pub pose: Pose,
    pub body: Option<Body>,
    pub strands: Vec<Vec<BoneId>>,
}

fn joint(builder: &mut SkeletonBuilder, parent: BoneId, offset: Vec3) -> BoneId {
    BoneId(builder.add_bone(Some(parent.0), Transform::from_translation(offset)))
}
fn finish(builder: SkeletonBuilder) -> Skeleton {
    let (skeleton, remap) = builder.build().unwrap();
    assert!(
        remap
            .old_to_new
            .iter()
            .enumerate()
            .all(|(i, b)| b.index() == i)
    );
    skeleton
}
impl Rig {
    pub fn new(skeleton: Skeleton) -> Self {
        Self {
            pose: Pose::from_rest(&skeleton),
            skeleton,
            body: None,
            strands: Vec::new(),
        }
    }
    pub fn humanoid(full: bool, hair: bool) -> Self {
        let mut b = SkeletonBuilder::new(COORD);
        let root = BoneId(b.add_bone(
            None,
            Transform::from_translation(Vec3::Y * if full { 0.96 } else { 0.35 }),
        ));
        let pelvis = joint(&mut b, root, Vec3::ZERO);
        let spine = joint(&mut b, pelvis, vec3(0., 0.21, -0.02));
        let chest = joint(&mut b, spine, vec3(0., 0.23, 0.02));
        let neck = joint(&mut b, chest, vec3(0., 0.14, 0.));
        let head = joint(&mut b, neck, vec3(0., 0.09, 0.02));
        joint(&mut b, head, vec3(0., 0.18, 0.));
        joint(&mut b, head, vec3(0., 0.065, 0.115));
        let mut strands = Vec::new();
        if hair {
            for i in -2_i32..=2 {
                let side = i.abs() == 2;
                let x = i as f32;
                let mut p = head;
                let mut chain = Vec::new();
                for j in 0..=if side { 5 } else { 8 } {
                    let offset = match (j, side) {
                        (0, true) => vec3(x * 0.065, 0.11, 0.04),
                        (0, false) => vec3(x * 0.054, 0.14, -0.105),
                        (_, true) => vec3(x * 0.006, -0.081, 0.025),
                        (_, false) => vec3(x * 0.012, -0.073, -0.061),
                    };
                    p = joint(&mut b, p, offset);
                    chain.push(p);
                }
                strands.push(chain);
            }
        }
        let arms = [1., -1.].map(|s| {
            let clavicle = joint(&mut b, chest, vec3(s * 0.07, 0.05, 0.));
            let shoulder = joint(&mut b, clavicle, vec3(s * 0.165, 0., 0.));
            let elbow = joint(&mut b, shoulder, Vec3::X * (s * 0.305));
            let roll = joint(&mut b, elbow, Vec3::X * (s * 0.14));
            let wrist = joint(&mut b, roll, Vec3::X * (s * 0.13));
            joint(&mut b, wrist, vec3(s * 0.11, 0., 0.01));
            joint(&mut b, wrist, vec3(s * 0.055, 0., 0.05));
            Arm {
                clavicle,
                shoulder,
                elbow,
                roll,
                wrist,
            }
        });
        let legs = full.then(|| {
            [1., -1.].map(|s| {
                let hip = joint(&mut b, pelvis, Vec3::X * (s * 0.119));
                let knee = joint(&mut b, hip, vec3(0., -0.44, 0.044));
                let ankle = joint(&mut b, knee, vec3(0., -0.44, -0.044));
                let toe = joint(&mut b, ankle, vec3(0., -0.054, 0.177));
                [hip, knee, ankle, toe]
            })
        });
        let mut rig = Self::new(finish(b));
        rig.strands = strands;
        rig.body = Some(Body {
            pelvis,
            chest,
            head,
            arms,
            legs,
        });
        rig
    }
    pub fn mechanism(tree: bool) -> Self {
        let mut b = SkeletonBuilder::new(COORD);
        let base = BoneId(b.add_bone(None, Transform::from_translation(Vec3::Y * 0.13)));
        for s in [1., -1.].into_iter().take(if tree { 2 } else { 1 }) {
            let mut p = joint(
                &mut b,
                base,
                vec3(if tree { s * 0.19 } else { 0. }, 0.14, 0.),
            );
            for _ in 0..6 {
                p = joint(&mut b, p, Vec3::Y * 0.24);
            }
        }
        Self::new(finish(b))
    }
    pub fn reset(&mut self) {
        self.pose
            .reset_to_rest(&self.skeleton, Affine3A::IDENTITY)
            .unwrap();
        if let Some(body) = self.body {
            for (a, s) in body.arms.into_iter().zip([1., -1.]) {
                self.rotate(a.shoulder, Quat::from_rotation_z(-s * 1.27));
                self.rotate(a.elbow, Quat::from_rotation_y(-s * 0.42));
            }
        }
    }
    pub fn rotate(&mut self, id: BoneId, q: Quat) {
        self.pose.set_local_rotation(&self.skeleton, id, q);
    }
    pub fn model(&mut self, id: BoneId) -> Affine3A {
        self.pose.model_lazy(&self.skeleton, id)
    }
    pub fn pos(&mut self, id: BoneId) -> Vec3 {
        self.model(id).translation.into()
    }
    pub fn stride(&mut self, phase: f32, amplitude: f32) {
        let body = self.body.unwrap();
        let swing = sin(phase) * amplitude;
        self.rotate(body.chest, Quat::from_rotation_y(0.35 * swing));
        self.pose.set_local_translation(
            &self.skeleton,
            body.pelvis,
            Vec3::Y * (-0.035 - 0.022 * cos(phase * 2.)),
        );
        for (([hip, knee, ankle, _], arm), s) in
            body.legs.unwrap().into_iter().zip(body.arms).zip([1., -1.])
        {
            let bend = 0.15 + amplitude * (cos(phase) * s).max(0.) * 1.35;
            self.rotate(hip, Quat::from_rotation_x(-s * swing - 0.5 * bend));
            self.rotate(knee, Quat::from_rotation_x(bend));
            self.rotate(ankle, Quat::from_rotation_x(s * swing - 0.5 * bend));
            self.rotate(
                arm.shoulder,
                Quat::from_rotation_x(s * swing) * Quat::from_rotation_z(-s * 1.33),
            );
            self.rotate(arm.elbow, Quat::from_rotation_y(-s * (0.48 + amplitude)));
        }
    }
}
