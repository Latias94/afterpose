mod retarget;
use crate::{
    renderer::{AMBER, CORAL, CYAN, Geometry, MINT, VIOLET},
    rig::{COORD, Rig},
};
use afterpose::{
    BoneAxis, BoneId, DebugSink, JointLimit, Radians, SolverScratch,
    constraint::{ConstraintKind, NodeConstraint, NodeConstraintPlan, apply_node_constraints},
    foot_ik::*,
    ik::*,
    inertialize::*,
    math::{asin, atan2, cos, sin, vec3_normalize_or},
    spring_bone::*,
};
use afterpose_motion_matching as mm;
use glam::{Affine3A, Quat, Vec3, vec3};
use retarget::Retarget;
use std::f32::consts::{PI, TAU};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Cut,
    Arm,
    Chain,
    Feet,
    Look,
    Hair,
    Motion,
    Retarget,
    Imported,
}
impl Kind {
    pub const ALL: [Self; 8] = [
        Self::Cut,
        Self::Arm,
        Self::Chain,
        Self::Feet,
        Self::Look,
        Self::Hair,
        Self::Motion,
        Self::Retarget,
    ];
    pub fn slug(self) -> &'static str {
        [
            "inertialize",
            "two-bone",
            "fabrik-ccd",
            "foot-ik",
            "look-at",
            "spring-bone",
            "motion-matching",
            "retarget",
            "imported",
        ][self as usize]
    }
    pub fn title(self) -> &'static str {
        [
            "Inertialization",
            "Two-Bone + Twist",
            "FABRIK / CCD / Tree",
            "Foot-Planting IK",
            "Look-At Anti-Flip",
            "Spring Bone Physics",
            "Motion Matching",
            "Retargeting",
            "Imported skeleton",
        ][self as usize]
    }
    pub fn summary(self) -> &'static str {
        [
            "Compare raw cuts with a smoothed pose.",
            "Reach across the arm’s extension limit.",
            "Solve a chain with cone and hinge limits.",
            "Keep foot anchors stable on uneven ground.",
            "Track a target through the rear meridian.",
            "Test hair dynamics against body capsules.",
            "Match a gait to a predicted trajectory.",
            "Transfer a stride and reach to a taller rig.",
            "Inspect the rest pose and local joint axes.",
        ][self as usize]
    }
}

pub struct Layers {
    pub bones: bool,
    pub axes: bool,
    pub debug: bool,
    pub terrain: bool,
}
pub struct Scene {
    pub kind: Kind,
    pub time: f32,
    pub focus: Vec3,
    pub metric: String,
    pub demo: Demo,
    rig: Rig,
    debug: Geometry,
    environment: Geometry,
}
pub enum Demo {
    Cut(Box<Cut>),
    Arm(Reach),
    Chain(Chain),
    Feet(Box<Feet>),
    Look(Look),
    Hair(Box<Hair>),
    Motion(Box<Motion>),
    Retarget(Box<Retarget>),
    #[cfg(not(target_arch = "wasm32"))]
    Imported,
}
impl Demo {
    fn comparison(&mut self) -> Option<&mut Rig> {
        match self {
            Self::Cut(c) => Some(&mut c.raw),
            Self::Retarget(r) => Some(&mut r.source),
            _ => None,
        }
    }
}
impl Scene {
    pub fn new(kind: Kind) -> Self {
        let mut rig = match kind {
            Kind::Chain => Rig::mechanism(false),
            Kind::Retarget => Retarget::target(),
            _ => Rig::humanoid(
                matches!(kind, Kind::Cut | Kind::Feet | Kind::Motion),
                kind == Kind::Hair,
            ),
        };
        let demo = match kind {
            Kind::Cut => Demo::Cut(Box::new(Cut::new(&rig))),
            Kind::Arm => Demo::Arm(Reach {
                soften: true,
                exponential: true,
                coupling: true,
                roll: true,
                roll_plan: {
                    let arm = rig.body.unwrap().arms[0];
                    NodeConstraintPlan::build(
                        &rig.skeleton,
                        &[NodeConstraint {
                            source: arm.wrist,
                            destination: arm.roll,
                            kind: ConstraintKind::Roll { axis: Vec3::X },
                            weight: 0.68,
                        }],
                    )
                    .expect("valid forearm roll")
                },
            }),
            Kind::Chain => Demo::Chain(Chain::new()),
            Kind::Feet => Demo::Feet(Box::default()),
            Kind::Look => Demo::Look(Look {
                state: Default::default(),
                duration: 0.58,
                yaw: 65.,
                pitch: 32.,
            }),
            Kind::Hair => Demo::Hair(Box::new(Hair::new(&rig))),
            Kind::Motion => Demo::Motion(Box::new(Motion::new(&mut rig))),
            Kind::Retarget => Demo::Retarget(Box::new(Retarget::new())),
            Kind::Imported => unreachable!("use imported"),
        };
        Self {
            kind,
            time: 0.,
            focus: Vec3::ZERO,
            metric: String::new(),
            demo,
            rig,
            debug: Geometry::default(),
            environment: Geometry::default(),
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn imported(rig: Rig) -> Self {
        Self {
            kind: Kind::Imported,
            time: 0.,
            focus: Vec3::Y * 0.95,
            metric: format!("{} joints   /   rest pose", rig.skeleton.len()),
            demo: Demo::Imported,
            rig,
            debug: Geometry::default(),
            environment: Geometry::default(),
        }
    }
    pub fn step(&mut self, dt: f32) {
        if self.kind == Kind::Imported {
            return;
        }
        self.time += dt;
        let t = self.time;
        let rig = &mut self.rig;
        let g = &mut self.debug;
        let env = &mut self.environment;
        g.clear();
        env.clear();
        rig.reset();
        (self.focus, self.metric) = match &mut self.demo {
            Demo::Cut(c) => c.step(rig, g, t, dt),
            Demo::Arm(a) => a.step(rig, g, t),
            Demo::Chain(c) => c.step(rig, g, env, t),
            Demo::Feet(f) => f.step(rig, g, env, t, dt),
            Demo::Look(l) => l.step(rig, g, t, dt),
            Demo::Hair(h) => h.step(rig, g, env, t, dt),
            Demo::Motion(m) => m.step(rig, g, t, dt),
            Demo::Retarget(r) => r.step(rig, g, t),
            #[cfg(not(target_arch = "wasm32"))]
            Demo::Imported => unreachable!(),
        };
    }
    /// Center of the ground shadows and horizontal separation from the center.
    pub fn ground_shadows(&self) -> glam::Vec4 {
        match self.kind {
            Kind::Cut => self.focus.extend(Cut::OFFSET),
            Kind::Retarget => Vec3::ZERO.extend(retarget::OFFSET.x),
            _ => self.focus.extend(0.),
        }
    }
    /// Joint positions in normalized device coordinates, including both comparison rigs.
    pub fn project_joints(&mut self, vp: glam::Mat4, mut visit: impl FnMut(Vec3)) {
        let mut project = |r: &mut Rig| {
            r.pose.refresh_all(&r.skeleton);
            for i in 0..r.skeleton.len() {
                let model = r.pose.model_if_synced(BoneId(i as u16)).unwrap();
                visit(vp.project_point3(model.translation.into()));
            }
        };
        project(&mut self.rig);
        if let Some(source) = self.demo.comparison() {
            project(source);
        }
    }
    pub fn can_shade(&self, limit: u64) -> bool {
        let joints = self.rig.skeleton.len()
            + match &self.demo {
                Demo::Cut(c) => c.raw.skeleton.len(),
                Demo::Retarget(r) => r.source.skeleton.len(),
                _ => 0,
            };
        Geometry::shading_fits(joints, &self.debug, &self.environment, limit)
    }
    pub fn draw(&mut self, out: &mut Geometry, layers: &Layers, limit: u64) {
        let shaded = layers.bones && self.can_shade(limit);
        out.skeleton(&mut self.rig, false, shaded, layers.axes);
        if let Some(source) = self.demo.comparison() {
            out.skeleton(source, true, shaded, layers.axes);
        }
        if layers.debug {
            out.append(&self.debug);
        }
        if layers.terrain {
            out.append(&self.environment);
        }
    }
}

pub struct Cut {
    pub mode: TransitionMode,
    pub halflife: f32,
    pub trigger: bool,
    raw: Rig,
    filter: InertializerState,
    previous: Option<Vec3>,
    phase: f32,
    alternate: bool,
}
impl Cut {
    pub const OFFSET: f32 = 0.72;
    fn new(rig: &Rig) -> Self {
        Self {
            mode: TransitionMode::Spring,
            halflife: 0.19,
            trigger: false,
            raw: Rig::humanoid(true, false),
            filter: InertializerState::new(&rig.skeleton, TransitionMode::Spring),
            previous: None,
            phase: 0.,
            alternate: false,
        }
    }
    fn step(&mut self, r: &mut Rig, g: &mut Geometry, t: f32, dt: f32) -> (Vec3, String) {
        self.phase += dt;
        let cut = self.trigger || self.phase >= 1.2 - 1e-6;
        if cut {
            self.alternate = !self.alternate;
            self.phase = 0.;
            self.trigger = false;
        }
        let body = r.body.unwrap();
        let side = if self.alternate { 1. } else { -1. };
        r.stride(side * 1.25 + t * 0.65, 0.36);
        for (arm, s) in body.arms.into_iter().zip([1., -1.]) {
            let angle = if side == s {
                0.76 + 0.21 * sin(t * 3.)
            } else {
                -1.04
            };
            r.rotate(arm.shoulder, Quat::from_rotation_z(s * angle));
            r.rotate(arm.elbow, Quat::from_rotation_y(-s * 0.98));
        }
        let dx = Vec3::X * Self::OFFSET;
        self.raw
            .pose
            .reset_from_locals(Affine3A::from_translation(-dx), r.pose.locals())
            .unwrap();
        r.pose.set_root(Affine3A::from_translation(dx));
        let config = InertializerConfig {
            mode: self.mode,
            default_halflife: self.halflife,
            dead_blend: DeadBlendConfig {
                halflife_scale: self.halflife,
                blend_duration: self.halflife * 3.,
                ..Default::default()
            },
            ..Default::default()
        };
        if cut {
            self.filter
                .trigger_transition(&config, r.pose.locals(), None, None);
        }
        self.filter.update(&config, &mut r.pose, None, dt);
        let wrist = r.pos(body.arms[0].wrist);
        let velocity = (wrist - self.previous.replace(wrist).unwrap_or(wrist)) / dt.max(1e-5);
        g.arrow(wrist, velocity * 0.125, AMBER);
        for (p, c) in [(-dx, CORAL), (dx, CYAN)] {
            g.ring(p + Vec3::Y * 0.003, Vec3::Y, 0.49, c);
        }
        (
            Vec3::Y * 0.91,
            format!(
                "Wrist  {:.2} m/s    Cut  {:.2} s",
                velocity.length(),
                1.2 - self.phase
            ),
        )
    }
}

pub struct Reach {
    pub soften: bool,
    pub exponential: bool,
    pub coupling: bool,
    pub roll: bool,
    roll_plan: NodeConstraintPlan,
}
impl Reach {
    fn step(&self, r: &mut Rig, g: &mut Geometry, t: f32) -> (Vec3, String) {
        let body = r.body.unwrap();
        let arm = body.arms[0];
        let shoulder = r.pos(arm.shoulder);
        let center = shoulder + vec3(0.42, 0.018, 0.263);
        let target = center + vec3(cos(t * 2.3) * 0.198, sin(t * 2.3) * 0.198, 0.);
        let pole = vec3(0., -1., -0.43);
        if self.coupling {
            apply_clavicle_reach_and_chest_yaw(
                &r.skeleton,
                &mut r.pose,
                &UpperBodyCouplingParams {
                    upper_chest: body.chest,
                    arms: &[ClavicleReach {
                        clavicle: arm.clavicle,
                        hand: LimbEffector {
                            root: arm.shoulder,
                            target,
                            soft_reach: 0.575,
                            weight: 1.,
                        },
                        start_fraction: 0.75,
                        max_angle: Radians(0.5),
                    }],
                    yaw_weight: 0.28,
                    max_yaw: Radians(0.31),
                },
            );
        }
        apply_two_bone_ik(
            &r.skeleton,
            &mut r.pose,
            &TwoBoneIkParams {
                start: arm.shoulder,
                mid: arm.elbow,
                end: arm.wrist,
                target,
                pole_vector: pole,
                mid_axis: Vec3::Y,
                soften: if self.soften { 0.97 } else { 1. },
                twist_angle: Radians::ZERO,
                weight: 1.,
                soften_curve: if self.exponential {
                    SoftenCurve::Exponential
                } else {
                    SoftenCurve::Rational
                },
            },
        );
        let angle = sin(t * 3.) * 1.52;
        let target_twist = Quat::from_rotation_x(angle);
        r.rotate(arm.wrist, target_twist);
        if self.roll {
            apply_node_constraints(&r.skeleton, &mut r.pose, &self.roll_plan);
            // The roll bone parents the wrist. Leave only the residual local twist.
            let inherited = r.pose.local(arm.roll).rotation;
            r.rotate(arm.wrist, inherited.conjugate() * target_twist);
        }
        let twist = r.pose.local(arm.roll).rotation;
        let roll = 2.0 * atan2(twist.x, twist.w);
        let m = r.model(arm.roll);
        let p = m.translation.into();
        g.arrow(p, m.transform_vector3(Vec3::Y) * 0.105, MINT);
        g.ring(p, m.transform_vector3(Vec3::X), 0.075, MINT);
        g.ring(center, Vec3::Z, 0.198, [1., 0.53, 0.1, 0.55]);
        g.orb(target, 0.036, AMBER);
        let shoulder = r.pos(arm.shoulder);
        let q = shoulder + pole * 0.39;
        g.draw_line(r.pos(arm.elbow), q, VIOLET);
        g.draw_sphere(q, 0.041, VIOLET);
        g.arrow(shoulder, pole * 0.39, VIOLET);
        (
            vec3(0.23, 0.65, 0.07),
            format!(
                "Reach  {:.0}%    Roll  {:+.0}°",
                target.distance(shoulder) / 0.575 * 100.,
                roll.to_degrees()
            ),
        )
    }
}

pub struct Chain {
    pub mode: usize,
    pub iterations: u32,
    scratch: SolverScratch,
    tree: TreeFabrikConfig,
}
impl Chain {
    fn new() -> Self {
        let limbs = [1, 8].map(|start| TreeFabrikLimb {
            weight: 1.,
            chain: ChainIkConfig {
                joints: (0..7)
                    .map(|i| ChainIkJointConfig {
                        bone: BoneId(start + i),
                        weight: 1.,
                        limit: match i {
                            0 | 2 | 4 => JointLimit::Cone {
                                max_angle: Radians(0.71),
                                local_frame: Quat::IDENTITY,
                            },
                            1 | 3 => JointLimit::Hinge {
                                min_angle: Radians(-0.9),
                                max_angle: Radians(0.9),
                                local_frame: Quat::IDENTITY,
                            },
                            _ => JointLimit::None,
                        },
                    })
                    .collect(),
                extend_end_bone: None,
                max_iterations: 12,
                tolerance: 0.002,
                max_angular_delta: None,
                init_mode: Default::default(),
            },
        });
        Self {
            mode: 0,
            iterations: 12,
            scratch: SolverScratch::with_capacity(16),
            tree: TreeFabrikConfig {
                sub_base: BoneId(0),
                limbs: Box::new(limbs),
                dominant_effector: None,
            },
        }
    }
    fn step(
        &mut self,
        r: &mut Rig,
        g: &mut Geometry,
        env: &mut Geometry,
        t: f32,
    ) -> (Vec3, String) {
        let tree = self.mode == 2;
        if tree != (r.skeleton.len() > 8) {
            *r = Rig::mechanism(tree);
        }
        for l in &mut self.tree.limbs {
            l.chain.max_iterations = self.iterations;
        }
        let targets = [
            vec3(
                0.69 * sin(1.5 * t),
                1.24 + 0.19 * sin(2. * t),
                0.44 * cos(1.7 * t),
            ),
            vec3(-0.65, 1.4 + 0.16 * cos(2. * t), 0.44 * sin(t)),
        ];
        let cfg = &self.tree.limbs[0].chain;
        let metric = if tree {
            let result = apply_fabrik_tree(
                &r.skeleton,
                &mut r.pose,
                &self.tree,
                &targets,
                &mut self.scratch,
            );
            // TreeIkResult reports convergence and residual, without an iteration count.
            let status = if result.reached {
                "Reached"
            } else {
                "Unreached"
            };
            format!("{status}    Max Δ {:.1} mm", result.max_distance * 1000.)
        } else {
            let solve = if self.mode == 0 {
                apply_fabrik
            } else {
                apply_ccd
            };
            let result = solve(&r.skeleton, &mut r.pose, cfg, targets[0], &mut self.scratch);
            let iterations_used = result.iterations;
            let suffix = if iterations_used == 1 { "" } else { "s" };
            format!(
                "{iterations_used} iteration{suffix}    Δ {:.1} mm",
                result.final_distance * 1000.
            )
        };
        for (limb, target) in self
            .tree
            .limbs
            .iter()
            .zip(targets)
            .take(if tree { 2 } else { 1 })
        {
            g.orb(target, 0.048, AMBER);
            for joint in &limb.chain.joints {
                let m = r.model(r.skeleton.parent(joint.bone).unwrap());
                let p = r.pos(joint.bone);
                let axis = m.transform_vector3(Vec3::Y);
                match joint.limit {
                    JointLimit::Cone { max_angle, .. } => {
                        g.draw_cone(p, axis, max_angle, 0.26, [0.01, 0.72, 1., 0.64])
                    }
                    JointLimit::Hinge {
                        min_angle,
                        max_angle,
                        ..
                    } => {
                        let v = m.transform_vector3(Vec3::Z);
                        g.arc(p, axis * 0.27, v * 0.27, min_angle.0, max_angle.0, VIOLET);
                        for a in [min_angle, max_angle] {
                            g.draw_line(p, p + (axis * cos(a.0) + v * sin(a.0)) * 0.27, VIOLET);
                        }
                        let d = m.transform_vector3(Vec3::X) * 0.09;
                        g.draw_line(p - d, p + d, VIOLET);
                    }
                    _ => {}
                }
            }
        }
        env.deck(
            Vec3::Y * 0.065,
            vec3(0.26, 0.065, 0.26),
            Quat::IDENTITY,
            [0.075, 0.117, 0.19, 1.],
        );
        (
            vec3(if tree { 0. } else { targets[0].x * 0.45 }, 0.69, 0.),
            metric,
        )
    }
}

pub struct Look {
    state: LookAtState,
    pub duration: f32,
    pub yaw: f32,
    pub pitch: f32,
}
impl Look {
    fn step(&mut self, r: &mut Rig, g: &mut Geometry, t: f32, dt: f32) -> (Vec3, String) {
        let head = r.body.unwrap().head;
        let p = r.pos(head);
        let angle = t * 2.28;
        let target = p + vec3(sin(angle) * 0.59, 0.155 * sin(t * 1.42), cos(angle) * 0.59);
        let yaw = Radians::from_degrees(self.yaw);
        let pitch = Radians::from_degrees(self.pitch);
        apply_look_at(
            &r.skeleton,
            &mut r.pose,
            &LookAtConfig {
                bone: head,
                forward_axis: BoneAxis::PosZ,
                primary_axis: BoneAxis::PosY,
                origin_offset: Vec3::ZERO,
                primary_pos: yaw,
                primary_neg: yaw,
                secondary_pos: pitch,
                secondary_neg: pitch,
                damp_threshold: 0.76,
                transition_duration: self.duration,
                weight: 1.,
            },
            &mut self.state,
            target,
            dt,
        );
        let forward = self.state.previous_rotation * Vec3::Z;
        for (axis, limit, color) in [(Vec3::X, yaw, VIOLET), (Vec3::Y, pitch, CYAN)] {
            g.arc(
                p,
                Vec3::Z * 0.4,
                axis * 0.4,
                -limit.get(),
                limit.get(),
                color,
            );
        }
        g.ring(
            vec3(p.x, target.y, p.z),
            Vec3::Y,
            0.59,
            [1., 0.53, 0.1, 0.38],
        );
        g.orb(target, 0.039, AMBER);
        g.draw_line(p, target, AMBER);
        g.arrow(p, forward * 0.45, MINT);
        (
            Vec3::Y * 0.69,
            format!(
                "Yaw {:+.0}°   Pitch {:+.0}°   Via rest {:.2} s",
                atan2(forward.x, forward.z).to_degrees(),
                asin(forward.y).to_degrees(),
                self.state.transition_remaining
            ),
        )
    }
}

#[derive(Clone, Copy)]
struct Deck {
    center: Vec3,
    half: Vec3,
    tilt: f32,
    moving: bool,
}
impl Deck {
    fn rotation(self) -> Quat {
        Quat::from_rotation_x(self.tilt)
    }
    fn terrain(mode: usize, t: f32) -> (Vec<Self>, f32) {
        match mode {
            0 => {
                let tilt = -25f32.to_radians();
                let y = 0.57;
                let center = Vec3::Y * y - Quat::from_rotation_x(tilt) * Vec3::Y * 0.078;
                (
                    vec![Self {
                        center,
                        half: vec3(0.67, 0.078, 1.22),
                        tilt,
                        moving: false,
                    }],
                    y,
                )
            }
            1 => (
                (0..6)
                    .map(|i| {
                        let h = 0.068 * (i + 1) as f32;
                        Self {
                            center: vec3(0., h, (i as f32 - 2.5) * 0.35),
                            half: vec3(0.64, h, 0.175),
                            tilt: 0.,
                            moving: false,
                        }
                    })
                    .collect(),
                0.476,
            ),
            _ => {
                let y = 0.42 + 0.24 * sin(1.5 * t);
                let tilt = 0.209 * sin(t * 2.4);
                let center = Vec3::Y * y - Quat::from_rotation_x(tilt) * Vec3::Y * 0.07;
                (
                    vec![Self {
                        center,
                        half: vec3(0.78, 0.07, 0.78),
                        tilt,
                        moving: true,
                    }],
                    y,
                )
            }
        }
    }
    fn draw(self, env: &mut Geometry) {
        let q = self.rotation();
        let h = self.half;
        env.deck(self.center, h, q, [0.048, 0.082, 0.134, 1.]);
        if !self.moving && self.tilt != 0. {
            // Solid supports terminate the raised end of the ramp at the grid.
            for z in [-0.5, 0.3, 1.02] {
                let top = self.center + q * vec3(0., -0.038, z);
                env.deck(
                    vec3(0., top.y * 0.5, top.z),
                    vec3(h.x - 0.08, top.y * 0.5, 0.064),
                    Quat::IDENTITY,
                    [0.046, 0.075, 0.113, 1.],
                );
            }
        }
        for s in [-1., 1.] {
            let p = self.center + q * vec3(s * (h.x - 0.04), h.y + 0.001, 0.);
            env.deck(
                p,
                vec3(0.009, 0.001, h.z),
                q,
                if self.moving { AMBER } else { CYAN },
            );
        }
        if self.moving {
            env.deck(
                self.center * 0.5,
                vec3(0.2, self.center.y * 0.5, 0.2),
                Quat::IDENTITY,
                [0.1, 0.18, 0.28, 1.],
            );
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn on_terrain<T>(
    decks: &[Deck],
    run: impl FnOnce(&afterpose_rapier3d::RapierSpatialQuery<'_>) -> T,
) -> T {
    use rapier3d::{parry::query::DefaultQueryDispatcher, prelude::*};
    let mut bodies = RigidBodySet::new();
    let mut colliders = ColliderSet::new();
    let mut broad = BroadPhaseBvh::new();
    let mut handles = Vec::new();
    for deck in decks {
        let body = if deck.moving {
            RigidBodyBuilder::kinematic_position_based()
        } else {
            RigidBodyBuilder::fixed()
        };
        let parent = bodies.insert(
            body.translation(Vector::from_array(deck.center.to_array()))
                .rotation(Vector::X * deck.tilt),
        );
        let h = deck.half;
        handles.push(colliders.insert_with_parent(
            ColliderBuilder::cuboid(h.x, h.y, h.z),
            parent,
            &mut bodies,
        ));
    }
    broad.update(
        &Default::default(),
        &colliders,
        &bodies,
        &handles,
        &[],
        &mut Vec::new(),
    );
    run(&afterpose_rapier3d::RapierSpatialQuery::new(
        broad.as_query_pipeline(
            &DefaultQueryDispatcher,
            &bodies,
            &colliders,
            QueryFilter::default(),
        ),
    ))
}

#[cfg(any(target_arch = "wasm32", test))]
struct Analytic<'a>(&'a [Deck]);
#[cfg(any(target_arch = "wasm32", test))]
impl Analytic<'_> {
    // Downward foot probes stay inside the treads in X. Intersect the top and side
    // faces and the rounded edges of the radius-expanded YZ cross section.
    fn cast(&self, origin: Vec3, dir: Vec3, max: f32, r: f32) -> Option<afterpose::RaycastHit> {
        let mut best: Option<afterpose::RaycastHit> = None;
        for deck in self.0 {
            let q = deck.rotation();
            let o = q.conjugate() * (origin - deck.center);
            let v = q.conjugate() * dir;
            let h = deck.half;
            if o.x.abs() > h.x {
                continue;
            }
            let mut hit = |d: f32, n: Vec3| {
                if (0.0..=max).contains(&d) && best.is_none_or(|b| d < b.distance) {
                    let normal = q * n;
                    best = Some(afterpose::RaycastHit {
                        distance: d,
                        point: origin + d * dir - normal * r,
                        normal,
                        carrier_id: deck.moving.then_some(afterpose::CarrierId(0)),
                    });
                }
            };
            for axis in [Vec3::Y, Vec3::Z, Vec3::NEG_Z] {
                if v.dot(axis) >= -1e-7 {
                    continue;
                }
                let d = (h.dot(axis.abs()) + r - o.dot(axis)) / v.dot(axis);
                let p = o + v * d;
                let inside = if axis.y != 0. {
                    p.z.abs() <= h.z
                } else {
                    p.y.abs() <= h.y
                };
                if inside {
                    hit(d, axis);
                }
            }
            for sign in [-1., 1.] {
                let delta = o - vec3(o.x, h.y, h.z * sign);
                let b = delta.dot(v);
                let disc = b * b - delta.length_squared() + r * r;
                if disc >= 0. && r > 0. {
                    let d = -b - afterpose::math::sqrt(disc);
                    let n = (delta + d * v) / r;
                    if n.y >= 0. && n.z * sign >= 0. {
                        hit(d, n);
                    }
                }
            }
        }
        best
    }
}
#[cfg(any(target_arch = "wasm32", test))]
impl afterpose::SpatialQuery for Analytic<'_> {
    fn cast_ray(&self, o: Vec3, d: Vec3, max: f32) -> Option<afterpose::RaycastHit> {
        self.cast(o, d, max, 0.)
    }
    fn cast_sphere(&self, o: Vec3, r: f32, d: Vec3, max: f32) -> afterpose::SphereCastResult {
        self.cast(o, d, max, r).map_or(
            afterpose::SphereCastResult::Miss,
            afterpose::SphereCastResult::Hit,
        )
    }
    fn carrier_transform(&self, id: afterpose::CarrierId) -> Option<Affine3A> {
        let deck = self.0.get(id.0 as usize)?;
        deck.moving
            .then(|| Affine3A::from_rotation_translation(deck.rotation(), deck.center))
    }
}
#[cfg(target_arch = "wasm32")]
fn on_terrain<T>(decks: &[Deck], run: impl FnOnce(&Analytic<'_>) -> T) -> T {
    run(&Analytic(decks))
}

pub struct Feet {
    pub terrain: usize,
    pub unlock: f32,
    pub walk: bool,
    pub spheres: bool,
    state: FootPlantingState,
    previous: usize,
}
impl Default for Feet {
    fn default() -> Self {
        Self {
            terrain: 0,
            unlock: 0.38,
            walk: true,
            spheres: true,
            state: Default::default(),
            previous: 0,
        }
    }
}
fn foot_contact(leg: &LegPlan, sole: f32) -> Option<(Vec3, Vec3)> {
    leg.hit.then_some((
        leg.ankle_target_ws - leg.ground_normal_ws * sole,
        leg.ground_normal_ws,
    ))
}

impl Feet {
    fn step(
        &mut self,
        r: &mut Rig,
        g: &mut Geometry,
        env: &mut Geometry,
        t: f32,
        dt: f32,
    ) -> (Vec3, String) {
        if self.previous != self.terrain {
            self.state.reset();
            self.previous = self.terrain;
        }
        let (decks, y) = Deck::terrain(self.terrain, t);
        for d in &decks {
            d.draw(env);
        }
        let body = r.body.unwrap();
        // Move the root with the stride so the planted ankle stays within
        // its unlock radius even at the end of the support phase.
        let z = if self.walk {
            0.48 * sin(1.4 * t - 2.1)
        } else {
            0.
        };
        let phase = z * 7.6 + 2.65;
        let y = y + match self.terrain {
            0 => z * afterpose::math::tan(25f32.to_radians()),
            1 => z * 0.136 / 0.35,
            _ => z * afterpose::math::tan(-decks[0].tilt),
        };
        if self.walk {
            r.stride(phase, 0.235);
        } else {
            for ([hip, _, _, _], angle) in body.legs.unwrap().into_iter().zip([0.17, -0.17]) {
                r.rotate(hip, Quat::from_rotation_x(angle));
            }
        }
        r.pose.set_root(Affine3A::from_translation(vec3(0., y, z)));
        let config = FootPlantingConfig {
            pelvis: body.pelvis,
            legs: body.legs.unwrap().map(|[hip, knee, ankle, toe]| LegConfig {
                hip,
                knee,
                ankle,
                toe: Some(toe),
                knee_axis: Vec3::X,
                knee_pole_local: Vec3::Z,
                ankle_forward_axis: Vec3::Z,
                ..Default::default()
            }),
            sphere_radius: if self.spheres { 0.054 } else { 0. },
            unlock_radius: self.unlock,
            ..Default::default()
        };
        let contacts = [1., -1.].map(|s| Some(!self.walk || cos(phase) * s < 0.13));
        let origins = config
            .legs
            .map(|leg| r.pos(leg.ankle) + Vec3::Y * config.ray_up_offset);
        let plan = on_terrain(&decks, |query| {
            let plan = step_foot_planting(
                &r.skeleton,
                &mut r.pose,
                &config,
                &mut self.state,
                query,
                contacts,
                dt,
                g,
            );
            for ((leg, o), cfg) in plan.legs.iter().zip(origins).zip(&config.legs) {
                if self.spheres {
                    g.draw_sphere(o, config.sphere_radius, CYAN);
                }
                if let Some((anchor, normal)) = foot_contact(leg, cfg.sole_height) {
                    g.arrow(anchor, normal * 0.27, MINT);
                    if leg.locked {
                        g.orb(leg.ankle_target_ws, 0.036, AMBER);
                        g.ring(anchor, normal, 0.11, AMBER);
                    }
                }
            }
            plan
        });
        (
            vec3(0., y + 0.82, z),
            format!(
                "Pelvis {:+.1} cm    {} / 2 locked",
                plan.pelvis_drop * 100.,
                plan.legs.iter().filter(|l| l.locked).count()
            ),
        )
    }
}

pub struct Hair {
    pub space: usize,
    pub wind: f32,
    pub flick: f32,
    pub teleport: bool,
    pub mirror: bool,
    config: SpringRigConfig,
    state: SpringRigState,
    x: f32,
}
impl Hair {
    fn wind_arrow(&self, wind: &ProceduralWindConfig) -> Vec3 {
        wind.sample(self.state.sim_time, 0.5) * 0.026
    }
    fn build_config(r: &Rig, sim_space: SimSpace) -> SpringRigConfig {
        let body = r.body.unwrap();
        let mut b = SpringRigBuilder::new(&r.skeleton);
        for (bone, head, tail, radius) in [
            (body.head, Vec3::ZERO, Vec3::Y * 0.094, 0.114),
            (body.chest, Vec3::NEG_Y * 0.235, Vec3::ZERO, 0.161),
        ] {
            b.add_collider(SpringColliderConfig {
                bone,
                shape: ColliderShape::Capsule {
                    head,
                    tail,
                    radius,
                    inside: false,
                },
            });
        }
        for strand in &r.strands {
            let nodes = strand
                .windows(2)
                .enumerate()
                .map(|(i, w)| SpringNodeConfig {
                    drag: 0.092,
                    stiffness: StiffnessModel::PosePull(59.),
                    hit_radius: 0.016,
                    gravity_accel: 3.2,
                    ..SpringNodeConfig::new(
                        w[0],
                        i.checked_sub(1),
                        r.skeleton.rest_local(w[1]).translation,
                    )
                })
                .collect::<Vec<_>>();
            let mut chain = SpringChainConfig::new(nodes);
            chain.sim_space = sim_space;
            b.add_chain(chain);
        }
        b.build().unwrap()
    }
    fn new(r: &Rig) -> Self {
        let config = Self::build_config(r, SimSpace::World);
        let state = SpringRigState::new(&config);
        Self {
            config,
            state,
            space: 0,
            wind: 7.2,
            flick: 0.,
            teleport: false,
            mirror: false,
            x: 0.,
        }
    }
    fn step(
        &mut self,
        r: &mut Rig,
        g: &mut Geometry,
        env: &mut Geometry,
        t: f32,
        dt: f32,
    ) -> (Vec3, String) {
        let body = r.body.unwrap();
        if self.teleport {
            self.x += 5.;
        }
        let root = Affine3A::from_scale_rotation_translation(
            vec3(if self.mirror { -1. } else { 1. }, 1., 1.),
            Quat::IDENTITY,
            vec3(self.x + 0.11 * sin(2.3 * t), 0., 0.),
        );
        r.pose.set_root(root);
        if self.teleport {
            self.state.notify_teleport(root);
            self.teleport = false;
        }
        self.flick = (self.flick - dt * 3.).max(0.);
        r.rotate(
            body.head,
            Quat::from_rotation_y(0.53 * sin(3. * t) + 1.34 * sin(PI * self.flick)),
        );
        let space = match self.space {
            0 => SimSpace::World,
            1 => SimSpace::CharacterRoot {
                teleport_distance: 2.,
                teleport_angle: Radians(2.),
                move_scale: Vec3::splat(0.34),
            },
            _ => SimSpace::CenterBone {
                bone: body.head,
                reflect_root_motion: false,
            },
        };
        if self.config.chains()[0].sim_space != space {
            self.config = Self::build_config(r, space);
            self.state.reset();
        }
        let wind = ProceduralWindConfig {
            base_direction: vec3(0.82, 0., -0.58),
            constant_force: self.wind,
            sway_force: self.wind * 0.46,
            sway_period: 1.28,
            ripple_force: self.wind * 0.29,
            tip_phase_delay: 0.41,
            ..Default::default()
        };
        step_spring_bones(
            &r.skeleton,
            &mut r.pose,
            &self.config,
            &mut self.state,
            &ExternalForceInput {
                procedural_wind: Some(&wind),
                ..Default::default()
            },
            dt,
            g,
        );
        for collider in self.config.colliders() {
            if let ColliderShape::Capsule {
                head, tail, radius, ..
            } = collider.resolve(r.model(collider.bone)).shape
            {
                env.capsule(head, tail, radius, [0.16, 0.45, 0.76, 0.18]);
                env.draw_capsule(head, tail, radius, [0.29, 0.69, 1., 0.47]);
            }
        }
        let p = Vec3::from(root.translation);
        g.arrow(p + vec3(-0.44, 1.04, 0.36), self.wind_arrow(&wind), AMBER);
        let rx = if p.x.abs() < 0.05 { 0.0 } else { p.x };
        (
            p + vec3(0.112, 0.69, -0.102),
            format!("{} nodes    Root X  {:.1} m", self.state.nodes.len(), rx),
        )
    }
}

pub struct Motion {
    pub speed: f32,
    pub costs: [f32; 4],
    pub total: f32,
    db: mm::MotionDatabase,
    config: mm::MatcherConfig,
    matcher: mm::MatcherState,
    scratch: mm::SearchScratch,
    prediction: mm::TrajectoryPredictorState,
    trajectory: mm::TrajectoryPredictorConfig,
    filter: InertializerState,
    foot: Vec3,
}
impl Motion {
    fn new(r: &mut Rig) -> Self {
        use mm::FeatureChannelKind::*;
        let body = r.body.unwrap();
        let ankle = body.legs.unwrap()[0][2];
        let channels = [
            (TrajectoryPosition { horizon_sec: 0.6 }, 1.5),
            (TrajectoryDirection { horizon_sec: 0.6 }, 0.65),
            (HipVelocity { bone: body.pelvis }, 0.85),
            (FootPosition { bone: ankle }, 0.8),
        ];
        let schema = mm::FeatureSchema::new(
            channels
                .into_iter()
                .enumerate()
                .map(|(i, (kind, weight))| mm::FeatureChannel {
                    name_id: i as u32,
                    kind,
                    weight,
                })
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let mut builder = mm::MotionDatabaseBuilder::new(schema);
        let mut transforms = Vec::new();
        for speed in [0.35, 0.8, 1.25, 1.7] {
            for turn in [-0.6, 0., 0.6] {
                let mut rows = Vec::new();
                for i in 0..36 {
                    r.reset();
                    r.stride(TAU * i as f32 / 36., speed * 0.305);
                    rows.extend([
                        sin(turn * 0.5) * speed * 0.6,
                        cos(turn * 0.5) * speed * 0.6,
                        sin(turn),
                        cos(turn),
                        0.,
                        0.,
                        speed,
                    ]);
                    rows.extend(r.pos(ankle).to_array());
                    transforms.extend_from_slice(r.pose.locals());
                }
                builder
                    .add_clip(26. + speed * 10., true, &rows, &[])
                    .unwrap();
            }
        }
        // Building the database also constructs the AabbIndex used by step_matcher.
        let db = builder
            .with_pose_store(mm::FramePoseStore {
                bone_count: r.skeleton.len(),
                transforms: transforms.into(),
                velocities: None,
                contacts: None,
            })
            .build()
            .unwrap();
        let scratch = mm::SearchScratch::new(db.schema());
        let config = mm::MatcherConfig {
            search_interval_sec: 0.08,
            min_jump_sec: 0.18,
            continuing_pose_cost_bias: -0.035,
            ..Default::default()
        };
        let trajectory = mm::TrajectoryPredictorConfig {
            coord: COORD,
            position_halflife: 0.16,
            rotation_halflife: 0.17,
            horizons_sec: (1..=12).map(|i| i as f32 * 0.1).collect(),
        };
        Self {
            speed: 1.2,
            costs: [0.; 4],
            total: 0.,
            db,
            matcher: mm::MatcherState::new(&config),
            config,
            scratch,
            prediction: Default::default(),
            trajectory,
            filter: InertializerState::new(&r.skeleton, TransitionMode::Spring),
            foot: r.pos(ankle),
        }
    }
    fn step(&mut self, r: &mut Rig, g: &mut Geometry, t: f32, dt: f32) -> (Vec3, String) {
        let a = t * 0.5;
        let velocity = vec3(cos(a), 0., cos(2. * a)) * self.speed;
        let facing = Quat::from_rotation_y(atan2(velocity.x, velocity.z));
        let state = &mut self.prediction;
        state.advance(&self.trajectory, velocity, facing, dt);
        let mut points = [mm::TrajectoryPoint::default(); 12];
        state.predict_into(&self.trajectory, velocity, facing, &mut points);
        let (pos, dir) = points[5].root_local(state, COORD);
        let local = state.facing.conjugate() * state.velocity;
        let raw = [
            pos[0],
            pos[1],
            dir[0],
            dir[1],
            local.x,
            local.y,
            local.z,
            self.foot.x,
            self.foot.y,
            self.foot.z,
        ];
        let event = mm::step_matcher(
            &self.db,
            &self.config,
            &mut self.matcher,
            &mm::SearchQuery::new(&raw),
            dt,
            &mut self.scratch,
        );
        let frame = self.matcher.current_frame().unwrap();
        let sample = self.db.pose_store().unwrap().pose(frame).unwrap();
        let smooth = InertializerConfig {
            default_halflife: 0.078,
            ..Default::default()
        };
        if let Some(hit) = event {
            self.total = hit.total_cost;
            self.costs.copy_from_slice(hit.breakdown.channel_costs);
            if hit.transitioned {
                self.filter.trigger_transition(&smooth, sample, None, None);
            }
        }
        let root = Affine3A::from_rotation_translation(state.facing, state.position);
        r.pose.reset_from_locals(root, sample).unwrap();
        self.filter.update(&smooth, &mut r.pose, None, dt);
        self.foot = state.facing.conjugate()
            * (r.pos(r.body.unwrap().legs.unwrap()[0][2]) - state.position);
        let mut last = state.position + Vec3::Y * 0.018;
        let mut prev_side = vec3_normalize_or(state.velocity.cross(Vec3::Y), Vec3::X) * 0.049;
        g.ring(last, Vec3::Y, 0.32, CYAN);
        for (i, point) in points.iter().enumerate() {
            let p = point.position + Vec3::Y * 0.018;
            let side = vec3_normalize_or((p - last).cross(Vec3::Y), Vec3::X) * 0.049;
            g.quad(
                [last - prev_side, last + prev_side, p + side, p - side],
                Vec3::Y,
                [0.01, 0.61, 1., 0.61],
            );
            if i % 3 == 2 {
                let top = p + Vec3::Y * 0.16;
                g.draw_line(p, top, MINT);
                g.arrow(top, point.facing_dir * 0.222, AMBER);
                g.ball(p, 0.029, MINT);
            }
            prev_side = side;
            last = p;
        }
        (
            state.position + Vec3::Y * 0.84,
            format!(
                "Frame {frame:03}   /   {}    {:.2} m/s",
                self.db.num_frames(),
                state.velocity.length()
            ),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pole_follows_coupled_shoulder() {
        let mut scene = Scene::new(Kind::Arm);
        let arm = scene.rig.body.unwrap().arms[0];
        let rest = scene.rig.pos(arm.shoulder);
        scene.step(0.0);
        let shoulder = scene.rig.pos(arm.shoulder);
        assert_ne!(rest, shoulder);
        let (start, end) = scene.debug.line_segments(VIOLET).next().unwrap();
        assert_eq!(start, scene.rig.pos(arm.elbow));
        assert_eq!(end, shoulder + vec3(0., -1., -0.43) * 0.39);
    }

    #[test]
    fn look_limits_span_independent_planes() {
        let mut scene = Scene::new(Kind::Look);
        scene.step(0.0);
        let head = scene.rig.pos(scene.rig.body.unwrap().head);
        for (color, axis, degrees) in [(VIOLET, Vec3::X, 65f32), (CYAN, Vec3::Y, 32.)] {
            let mut arc = scene.debug.line_segments(color);
            let (s, c) = afterpose::math::sin_cos(degrees.to_radians());
            let start = arc.next().unwrap().0 - head;
            let end = arc.last().unwrap().1 - head;
            assert!(start.abs_diff_eq((Vec3::Z * c - axis * s) * 0.4, 1e-6));
            assert!(end.abs_diff_eq((Vec3::Z * c + axis * s) * 0.4, 1e-6));
        }
    }

    #[test]
    fn roll_plan_transfers_twist_without_changing_world_wrist() {
        let mut scene = Scene::new(Kind::Arm);
        scene.step(0.5);
        let arm = scene.rig.body.unwrap().arms[0];
        let wrist = scene.rig.model(arm.wrist);
        let twist = scene.rig.pose.local(arm.roll).rotation;
        assert!(twist.x.abs() > 0.4);
        let Demo::Arm(a) = &mut scene.demo else {
            unreachable!()
        };
        assert_eq!(a.roll_plan.len(), 1);
        a.roll = false;
        scene.step(0.0);
        assert_eq!(scene.rig.pose.local(arm.roll).rotation, Quat::IDENTITY);
        assert!(scene.rig.model(arm.wrist).abs_diff_eq(wrist, 1e-5));
    }

    #[test]
    fn chain_hud_reports_solve_and_tree_residual() {
        for mode in 0..3 {
            let mut scene = Scene::new(Kind::Chain);
            let Demo::Chain(c) = &mut scene.demo else {
                unreachable!()
            };
            c.mode = mode;
            c.iterations = 32;
            scene.step(0.0);
            if mode == 2 {
                assert!(scene.metric.contains("Max Δ"));
            } else {
                let Demo::Chain(c) = &scene.demo else {
                    unreachable!()
                };
                let solve = if mode == 0 { apply_fabrik } else { apply_ccd };
                let mut rig = Rig::mechanism(false);
                let result = solve(
                    &rig.skeleton,
                    &mut rig.pose,
                    &c.tree.limbs[0].chain,
                    vec3(0., 1.24, 0.44),
                    &mut SolverScratch::with_capacity(16),
                );
                assert!(
                    scene
                        .metric
                        .starts_with(&format!("{} iteration", result.iterations))
                );
            }
        }
    }

    #[test]
    fn foot_gizmo_uses_plan_normal_and_sole() {
        let mut leg = LegPlan {
            hit: true,
            ankle_target_ws: Vec3::Y,
            ground_normal_ws: Vec3::X,
            ..Default::default()
        };
        assert_eq!(
            foot_contact(&leg, 0.08),
            Some((Vec3::Y - Vec3::X * 0.08, Vec3::X))
        );
        leg.hit = false;
        assert_eq!(foot_contact(&leg, 0.08), None);
    }

    #[test]
    fn hair_rebuilds_and_wind_follows_fixed_time() {
        let mut scene = Scene::new(Kind::Hair);
        scene.step(1.0);
        for space in [1, 2, 0] {
            let Demo::Hair(h) = &mut scene.demo else {
                unreachable!()
            };
            h.space = space;
            scene.step(0.0);
            let Demo::Hair(h) = &scene.demo else {
                unreachable!()
            };
            assert!(h.config.chains().iter().all(|c| match c.sim_space {
                SimSpace::World => space == 0,
                SimSpace::CharacterRoot { .. } => space == 1,
                SimSpace::CenterBone { .. } => space == 2,
            }));
            assert_eq!(h.state.sim_ticks, 0);
            let wind = ProceduralWindConfig {
                sway_force: 1.0,
                sway_period: 4.0,
                ..Default::default()
            };
            assert_eq!(h.wind_arrow(&wind), Vec3::ZERO);
            assert_ne!(wind.sample(scene.time, 0.5), Vec3::ZERO);
        }
    }

    #[test]
    fn eight_scenes_stay_finite() {
        assert_eq!(Kind::ALL.len(), 8);
        for kind in Kind::ALL {
            let mut scene = Scene::new(kind);
            for tick in 0..120 {
                scene.step(1. / 60.);
                assert!(
                    scene.debug.valid() && scene.focus.is_finite(),
                    "{kind:?} at {tick}"
                );
                let rig = &mut scene.rig;
                rig.pose.refresh_all(&rig.skeleton);
                assert!(rig.pose.locals().iter().all(|tr| tr.is_finite()));
                assert!((0..rig.skeleton.len()).all(|i| {
                    rig.pose
                        .model_if_synced(BoneId(i as u16))
                        .unwrap()
                        .is_finite()
                }));
            }
            match &scene.demo {
                Demo::Feet(f) => assert!(f.state.foot_locks.iter().any(|l| l.locked)),
                Demo::Motion(m) => assert!(m.costs.iter().sum::<f32>() > 0.),
                Demo::Hair(h) => assert!(h.state.sim_ticks > 100),
                _ => {}
            }
        }
    }
    #[test]
    fn default_cameras_keep_joints_in_canvas() {
        use crate::camera::Camera;
        for kind in Kind::ALL {
            let mut scene = Scene::new(kind);
            let camera = Camera::new(kind);
            for tick in 0..240 {
                scene.step(1. / 60.);
                for aspect in [1130. / 900., 0.72] {
                    let (vp, _) = camera.view(scene.focus, aspect);
                    scene.project_joints(vp, |ndc| {
                        assert!(
                            ndc.x.abs() < 0.96 && ndc.y.abs() < 0.91,
                            "{kind:?} frame {tick} at {ndc:?}"
                        )
                    });
                }
            }
        }
    }
    #[test]
    fn interactive_modes() {
        for kind in Kind::ALL {
            let mut s = Scene::new(kind);
            for tick in 0..120 {
                match &mut s.demo {
                    Demo::Cut(c) => {
                        c.mode = TransitionMode::DeadBlend;
                        c.trigger = tick % 30 == 0;
                    }
                    Demo::Chain(c) => c.mode = tick / 40,
                    Demo::Feet(f) => {
                        f.terrain = tick / 40;
                        f.walk = tick < 80;
                        f.spheres = tick % 40 < 20;
                    }
                    Demo::Hair(h) => {
                        h.space = tick / 40;
                        h.teleport = tick % 40 == 15;
                        h.mirror = tick % 40 > 20;
                        h.flick = 1.;
                    }
                    _ => {}
                }
                s.step(1. / 60.);
                assert!(s.debug.valid() && !s.metric.contains("inf"));
            }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn analytic_probes_agree_with_rapier() {
        use afterpose::{SpatialQuery, SphereCastResult};
        for i in 0..3 {
            let (decks, y) = Deck::terrain(i, 1.5);
            on_terrain(&decks, |query| {
                for z in [-0.24, -0.028, 0.12, 0.29] {
                    let o = vec3(0.13, y + 0.6, z);
                    let hit = |q: &dyn SpatialQuery| match q.cast_sphere(o, 0.054, Vec3::NEG_Y, 1.2)
                    {
                        SphereCastResult::Hit(h) => h,
                        _ => panic!("missing contact"),
                    };
                    let a = hit(query);
                    let b = hit(&Analytic(&decks));
                    assert!(
                        a.point.distance(b.point) < 0.002 && a.normal.distance(b.normal) < 0.025,
                        "{a:?} {b:?}"
                    );
                    assert_eq!(a.carrier_id.is_some(), b.carrier_id.is_some());
                }
            });
        }
    }
}
