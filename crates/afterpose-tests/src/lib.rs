//! Workspace integration, zero-allocation, serialization, stress, and benchmark fixtures.

#![forbid(unsafe_code)]

pub mod assertions;

/// Reusable 64-bone standard humanoid and realistic Motion Matching dataset builders
/// shared across integration tests, stress tests, and Criterion benchmarks.
pub mod fixtures {
    use afterpose::ik::{
        AimChainJoint, AimIkParams, ChainIkConfig, ChainIkInitMode, ChainIkJointConfig,
        OffsetFallback, TreeFabrikConfig, TreeFabrikLimb,
    };
    use afterpose::math::{cos, quat_from_axis_angle, sin};
    use afterpose::spring_bone::{
        COMPLIANCE_CLOTH, SimSpace, SpringChainConfig, SpringNodeConfig, StiffnessModel,
        XpbdDistanceConstraintConfig,
    };
    use afterpose::{BoneId, CoordSystem, Skeleton, SkeletonBuilder, Transform};
    use afterpose::{JointLimit, Radians};
    use afterpose_motion_matching::{
        FeatureChannel, FeatureChannelKind, FeatureSchema, MotionDatabase, MotionDatabaseBuilder,
    };
    use glam::{Quat, Vec3};

    /// Standard 64-bone game-ready humanoid skeleton (legs, spine, arms, fingers, hair, cape).
    #[derive(Clone, Debug)]
    pub struct Humanoid64 {
        pub skeleton: Skeleton,
        pub pelvis: BoneId,
        pub l_hip: BoneId,
        pub l_knee: BoneId,
        pub l_ankle: BoneId,
        pub l_toe: BoneId,
        pub r_hip: BoneId,
        pub r_knee: BoneId,
        pub r_ankle: BoneId,
        pub r_toe: BoneId,
        pub spine_0: BoneId,
        pub spine_1: BoneId,
        pub chest: BoneId,
        pub neck: BoneId,
        pub head: BoneId,
        pub l_clavicle: BoneId,
        pub l_upper_arm: BoneId,
        pub l_forearm: BoneId,
        pub l_forearm_twist: BoneId,
        pub l_hand: BoneId,
        pub r_clavicle: BoneId,
        pub r_upper_arm: BoneId,
        pub r_forearm: BoneId,
        pub r_forearm_twist: BoneId,
        pub r_hand: BoneId,
        pub hair_chains: [[BoneId; 4]; 4],
        pub cape_chains: [[BoneId; 4]; 4],
    }

    impl Humanoid64 {
        /// Builds an exact 64-bone DFS pre-order humanoid skeleton.
        pub fn build() -> Self {
            let mut b = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
            let root = b.add_bone(None, Transform::IDENTITY);
            let pelvis = b.add_bone(
                Some(root),
                Transform::from_translation(Vec3::new(0.0, 0.96, 0.0)),
            );

            // Legs (8 bones)
            let l_hip = b.add_bone(
                Some(pelvis),
                Transform::from_translation(Vec3::new(-0.13, 0.0, 0.0)),
            );
            let l_knee = b.add_bone(
                Some(l_hip),
                Transform::from_translation(Vec3::new(0.0, -0.44, -0.05)),
            );
            let l_ankle = b.add_bone(
                Some(l_knee),
                Transform::from_translation(Vec3::new(0.0, -0.44, 0.05)),
            );
            let l_toe = b.add_bone(
                Some(l_ankle),
                Transform::from_translation(Vec3::new(0.0, -0.04, -0.14)),
            );

            let r_hip = b.add_bone(
                Some(pelvis),
                Transform::from_translation(Vec3::new(0.13, 0.0, 0.0)),
            );
            let r_knee = b.add_bone(
                Some(r_hip),
                Transform::from_translation(Vec3::new(0.0, -0.44, -0.05)),
            );
            let r_ankle = b.add_bone(
                Some(r_knee),
                Transform::from_translation(Vec3::new(0.0, -0.44, 0.05)),
            );
            let r_toe = b.add_bone(
                Some(r_ankle),
                Transform::from_translation(Vec3::new(0.0, -0.04, -0.14)),
            );

            // Spine & Head (5 bones)
            let spine_0 = b.add_bone(
                Some(pelvis),
                Transform::from_translation(Vec3::new(0.0, 0.14, 0.0)),
            );
            let spine_1 = b.add_bone(
                Some(spine_0),
                Transform::from_translation(Vec3::new(0.0, 0.16, 0.0)),
            );
            let chest = b.add_bone(
                Some(spine_1),
                Transform::from_translation(Vec3::new(0.0, 0.18, 0.0)),
            );
            let neck = b.add_bone(
                Some(chest),
                Transform::from_translation(Vec3::new(0.0, 0.14, 0.0)),
            );
            let head = b.add_bone(
                Some(neck),
                Transform::from_translation(Vec3::new(0.0, 0.12, 0.0)),
            );

            // Left arm + 3 finger stubs (8 bones)
            let l_clavicle = b.add_bone(
                Some(chest),
                Transform::from_translation(Vec3::new(-0.07, 0.10, 0.0)),
            );
            let l_upper_arm = b.add_bone(
                Some(l_clavicle),
                Transform::from_translation(Vec3::new(-0.13, 0.0, 0.0)),
            );
            let l_forearm = b.add_bone(
                Some(l_upper_arm),
                Transform::from_translation(Vec3::new(-0.28, 0.0, 0.0)),
            );
            let l_forearm_twist = b.add_bone(
                Some(l_forearm),
                Transform::from_translation(Vec3::new(-0.14, 0.0, 0.0)),
            );
            let l_hand = b.add_bone(
                Some(l_forearm),
                Transform::from_translation(Vec3::new(-0.26, 0.0, 0.0)),
            );
            for f in 0..3 {
                let z = (f as f32 - 1.0) * 0.025;
                let _ = b.add_bone(
                    Some(l_hand),
                    Transform::from_translation(Vec3::new(-0.08, 0.0, z)),
                );
            }

            // Right arm + 3 finger stubs (8 bones)
            let r_clavicle = b.add_bone(
                Some(chest),
                Transform::from_translation(Vec3::new(0.07, 0.10, 0.0)),
            );
            let r_upper_arm = b.add_bone(
                Some(r_clavicle),
                Transform::from_translation(Vec3::new(0.13, 0.0, 0.0)),
            );
            let r_forearm = b.add_bone(
                Some(r_upper_arm),
                Transform::from_translation(Vec3::new(0.28, 0.0, 0.0)),
            );
            let r_forearm_twist = b.add_bone(
                Some(r_forearm),
                Transform::from_translation(Vec3::new(0.14, 0.0, 0.0)),
            );
            let r_hand = b.add_bone(
                Some(r_forearm),
                Transform::from_translation(Vec3::new(0.26, 0.0, 0.0)),
            );
            for f in 0..3 {
                let z = (f as f32 - 1.0) * 0.025;
                let _ = b.add_bone(
                    Some(r_hand),
                    Transform::from_translation(Vec3::new(0.08, 0.0, z)),
                );
            }

            // Extra facial / accessory bones (1 bone so total = 2 + 8 + 5 + 8 + 8 + 1 + 16 + 16 = 64)
            let _jaw = b.add_bone(
                Some(head),
                Transform::from_translation(Vec3::new(0.0, -0.04, -0.08)),
            );

            // 4 hair strands x 4 bones = 16 bones
            let mut raw_hair = [[0u16; 4]; 4];
            for (s, strand) in raw_hair.iter_mut().enumerate() {
                let x = (s as f32 - 1.5) * 0.045;
                let mut prev = head;
                for (j, slot) in strand.iter_mut().enumerate() {
                    let offset = if j == 0 {
                        Vec3::new(x, 0.06, 0.11)
                    } else {
                        Vec3::new(0.0, -0.11, 0.02)
                    };
                    prev = b.add_bone(Some(prev), Transform::from_translation(offset));
                    *slot = prev;
                }
            }

            // 4 cape/coat-tail strands x 4 bones = 16 bones
            let mut raw_cape = [[0u16; 4]; 4];
            for (s, strand) in raw_cape.iter_mut().enumerate() {
                let x = (s as f32 - 1.5) * 0.09;
                let mut prev = chest;
                for (j, slot) in strand.iter_mut().enumerate() {
                    let offset = if j == 0 {
                        Vec3::new(x, 0.08, 0.13)
                    } else {
                        Vec3::new(0.0, -0.16, 0.02)
                    };
                    prev = b.add_bone(Some(prev), Transform::from_translation(offset));
                    *slot = prev;
                }
            }

            let (skeleton, remap) = b.build().expect("valid 64-bone humanoid");
            assert_eq!(skeleton.len(), 64);
            let m = |idx: u16| remap.old_to_new[idx as usize];
            Self {
                skeleton,
                pelvis: m(pelvis),
                l_hip: m(l_hip),
                l_knee: m(l_knee),
                l_ankle: m(l_ankle),
                l_toe: m(l_toe),
                r_hip: m(r_hip),
                r_knee: m(r_knee),
                r_ankle: m(r_ankle),
                r_toe: m(r_toe),
                spine_0: m(spine_0),
                spine_1: m(spine_1),
                chest: m(chest),
                neck: m(neck),
                head: m(head),
                l_clavicle: m(l_clavicle),
                l_upper_arm: m(l_upper_arm),
                l_forearm: m(l_forearm),
                l_forearm_twist: m(l_forearm_twist),
                l_hand: m(l_hand),
                r_clavicle: m(r_clavicle),
                r_upper_arm: m(r_upper_arm),
                r_forearm: m(r_forearm),
                r_forearm_twist: m(r_forearm_twist),
                r_hand: m(r_hand),
                hair_chains: raw_hair.map(|s| s.map(m)),
                cape_chains: raw_cape.map(|s| s.map(m)),
            }
        }

        pub fn arm_tree(&self) -> TreeFabrikConfig {
            let arms = [
                [self.l_upper_arm, self.l_forearm, self.l_hand],
                [self.r_upper_arm, self.r_forearm, self.r_hand],
            ];
            TreeFabrikConfig {
                sub_base: self.chest,
                limbs: Box::new(arms.map(|[upper, forearm, hand]| TreeFabrikLimb {
                    weight: 1.0,
                    chain: ChainIkConfig {
                        joints: Box::new([
                            ChainIkJointConfig {
                                bone: upper,
                                weight: 1.0,
                                limit: JointLimit::Cone {
                                    max_angle: Radians::from_degrees(90.0),
                                    local_frame: Quat::IDENTITY,
                                },
                            },
                            ChainIkJointConfig {
                                bone: forearm,
                                weight: 1.0,
                                limit: JointLimit::Hinge {
                                    min_angle: Radians::from_degrees(-5.0),
                                    max_angle: Radians::from_degrees(135.0),
                                    local_frame: Quat::IDENTITY,
                                },
                            },
                            ChainIkJointConfig {
                                bone: hand,
                                weight: 1.0,
                                limit: JointLimit::None,
                            },
                        ]),
                        extend_end_bone: None,
                        max_iterations: 6,
                        tolerance: 1e-3,
                        max_angular_delta: None,
                        init_mode: ChainIkInitMode::Deterministic,
                    },
                })),
                dominant_effector: Some(0),
            }
        }

        pub fn aim(&self, target: Vec3) -> ([AimChainJoint; 2], AimIkParams) {
            (
                [
                    AimChainJoint {
                        bone: self.head,
                        weight: 0.6,
                    },
                    AimChainJoint {
                        bone: self.neck,
                        weight: 0.4,
                    },
                ],
                AimIkParams {
                    forward: Vec3::NEG_Z,
                    up: Vec3::Y,
                    offset: Vec3::NEG_Z * 0.05,
                    target,
                    pole_vector: Vec3::Y,
                    twist_angle: Radians::ZERO,
                    weight: 1.0,
                    offset_fallback: OffsetFallback::FallbackOrigin,
                },
            )
        }

        /// The first two strands share a storage frame so XPBD links can span their tips.
        pub fn hair_groups(&self) -> [SpringChainConfig; 3] {
            let mut groups = [
                SimSpace::CharacterRoot {
                    teleport_distance: 2.0,
                    teleport_angle: Radians::from_degrees(90.0),
                    move_scale: Vec3::splat(0.8),
                },
                SimSpace::World,
                SimSpace::CenterBone {
                    bone: self.head,
                    reflect_root_motion: true,
                },
            ]
            .map(|sim_space| SpringChainConfig {
                sim_space,
                dummy_tip_length: 0.09,
                ..Default::default()
            });
            for (strand, group) in self.hair_chains.iter().zip([0, 0, 1, 2]) {
                let nodes = &mut groups[group].nodes;
                let base = nodes.len();
                for (depth, &bone) in strand.iter().enumerate() {
                    nodes.push(SpringNodeConfig {
                        bone: Some(bone),
                        parent_node: depth.checked_sub(1).map(|p| base + p),
                        local_child_offset: if depth == 3 {
                            Vec3::NEG_Y
                        } else {
                            Vec3::new(0.0, -0.11, 0.02)
                        },
                        drag: 0.3 + 0.05 * depth as f32,
                        stiffness: StiffnessModel::PosePull(16.0 - 4.0 * depth as f32),
                        hit_radius: if depth < 2 { 0.025 } else { 0.02 },
                        gravity_accel: 9.81,
                        ..Default::default()
                    });
                }
            }
            for depth in 0..4 {
                groups[0].constraints.push(XpbdDistanceConstraintConfig {
                    node_a: depth,
                    node_b: depth + 4,
                    rest_length: 0.045,
                    compliance: COMPLIANCE_CLOTH,
                });
            }
            groups
        }

        /// Produces a realistic animated walking pose at phase `t` (seconds).
        pub fn sample_walk_locals(&self, t: f32, out: &mut [Transform]) {
            out.copy_from_slice(self.skeleton.rest_locals());
            let phase = t * 5.2;
            let stride = sin(phase);
            let opp = sin(phase + core::f32::consts::PI);
            out[self.pelvis.index()].translation.y = 0.96 + 0.025 * cos(phase * 2.0);
            out[self.l_hip.index()].rotation = quat_from_axis_angle(Vec3::X, 0.34 * stride);
            out[self.l_knee.index()].rotation =
                quat_from_axis_angle(Vec3::NEG_X, 0.42 * stride.max(0.0));
            out[self.r_hip.index()].rotation = quat_from_axis_angle(Vec3::X, 0.34 * opp);
            out[self.r_knee.index()].rotation =
                quat_from_axis_angle(Vec3::NEG_X, 0.42 * opp.max(0.0));
            out[self.spine_0.index()].rotation = quat_from_axis_angle(Vec3::Y, 0.08 * stride);
            out[self.chest.index()].rotation = quat_from_axis_angle(Vec3::Y, -0.10 * stride);
            out[self.l_upper_arm.index()].rotation = quat_from_axis_angle(Vec3::Y, -0.22 * stride);
            out[self.r_upper_arm.index()].rotation = quat_from_axis_angle(Vec3::Y, 0.22 * stride);
        }
    }

    /// Standard 27-dimensional locomotion feature schema matching Daniel Holden's Motion Matching:
    /// 2 foot positions (6) + 2 foot velocities (6) + hip velocity (3) +
    /// 3 future trajectory positions (6) + 3 future trajectory directions (6) = 27 dims.
    pub fn build_locomotion_schema_27d(rig: &Humanoid64) -> FeatureSchema {
        FeatureSchema::new([
            FeatureChannel {
                name_id: 1,
                kind: FeatureChannelKind::FootPosition { bone: rig.l_ankle },
                weight: 0.75,
            },
            FeatureChannel {
                name_id: 2,
                kind: FeatureChannelKind::FootPosition { bone: rig.r_ankle },
                weight: 0.75,
            },
            FeatureChannel {
                name_id: 3,
                kind: FeatureChannelKind::FootVelocity { bone: rig.l_ankle },
                weight: 1.0,
            },
            FeatureChannel {
                name_id: 4,
                kind: FeatureChannelKind::FootVelocity { bone: rig.r_ankle },
                weight: 1.0,
            },
            FeatureChannel {
                name_id: 5,
                kind: FeatureChannelKind::HipVelocity { bone: rig.pelvis },
                weight: 1.0,
            },
            FeatureChannel {
                name_id: 6,
                kind: FeatureChannelKind::TrajectoryPosition { horizon_sec: 0.33 },
                weight: 1.0,
            },
            FeatureChannel {
                name_id: 7,
                kind: FeatureChannelKind::TrajectoryPosition { horizon_sec: 0.66 },
                weight: 1.0,
            },
            FeatureChannel {
                name_id: 8,
                kind: FeatureChannelKind::TrajectoryPosition { horizon_sec: 1.00 },
                weight: 1.0,
            },
            FeatureChannel {
                name_id: 9,
                kind: FeatureChannelKind::TrajectoryDirection { horizon_sec: 0.33 },
                weight: 1.5,
            },
            FeatureChannel {
                name_id: 10,
                kind: FeatureChannelKind::TrajectoryDirection { horizon_sec: 0.66 },
                weight: 1.5,
            },
            FeatureChannel {
                name_id: 11,
                kind: FeatureChannelKind::TrajectoryDirection { horizon_sec: 1.00 },
                weight: 1.5,
            },
        ])
        .expect("valid 27D locomotion schema")
    }

    /// Generates a temporally coherent multi-clip 27D motion database with `total_frames` frames,
    /// realistic gait/turn/strafe clip clustering, gait tags, and `BlockTransition` segments.
    pub fn build_synthetic_locomotion_db_27d(
        rig: &Humanoid64,
        total_frames: usize,
    ) -> (MotionDatabase, [f32; 27]) {
        let schema = build_locomotion_schema_27d(rig);
        assert_eq!(schema.total_dims(), 27);
        let clip_len = 500usize.min(total_frames);
        let num_clips = total_frames.div_ceil(clip_len);
        let mut builder = MotionDatabaseBuilder::new(schema);
        let mut sample_query = [0.0f32; 27];
        let mut built = 0usize;

        for c in 0..num_clips {
            let frames = clip_len.min(total_frames - built);
            let mut features = Vec::with_capacity(frames * 27);
            let mut meta = Vec::with_capacity(frames);

            // Spread clips smoothly across gait speed, turn curvature, and strafe angles.
            let gait = c % 4;
            let base_speed = match gait {
                0 => 0.05, // idle / fidget
                1 => 1.35, // walk
                2 => 3.10, // jog
                _ => 5.40, // sprint
            };
            let turn_rate = (((c / 4) % 9) as f32 - 4.0) * 0.35;
            let strafe_angle = (((c / 36) % 7) as f32 - 3.0) * 0.35;
            let tag_mask = 1u64 << gait;

            for f in 0..frames {
                let t = f as f32 / 60.0;
                let cycle = t * (2.5 + base_speed * 0.9);
                let s = sin(cycle);
                let cs = cos(cycle);
                let speed = base_speed * (1.0 + 0.08 * sin(t * 0.7 + c as f32));
                let vx = speed * sin(strafe_angle);
                let vz = speed * cos(strafe_angle);

                let row = [
                    // L/R foot pos (6)
                    -0.13 + 0.04 * s,
                    0.08 + 0.09 * s.max(0.0),
                    0.32 * s * (base_speed / 3.0).min(1.2),
                    0.13 - 0.04 * s,
                    0.08 + 0.09 * (-s).max(0.0),
                    -0.32 * s * (base_speed / 3.0).min(1.2),
                    // L/R foot vel (6)
                    0.1 * cs,
                    0.4 * cs,
                    speed * (0.4 + 0.6 * cs),
                    -0.1 * cs,
                    -0.4 * cs,
                    speed * (0.4 - 0.6 * cs),
                    // Hip vel (3)
                    vx,
                    0.06 * sin(cycle * 2.0),
                    vz,
                    // Trajectory pos at 0.33s, 0.66s, 1.00s (6)
                    vx * 0.33 + 0.05 * turn_rate * 0.11,
                    vz * 0.33,
                    vx * 0.66 + 0.05 * turn_rate * 0.44,
                    vz * 0.66,
                    vx * 1.00 + 0.05 * turn_rate * 1.00,
                    vz * 1.00,
                    // Trajectory dir at 0.33s, 0.66s, 1.00s (6)
                    sin(turn_rate * 0.33),
                    cos(turn_rate * 0.33),
                    sin(turn_rate * 0.66),
                    cos(turn_rate * 0.66),
                    sin(turn_rate * 1.00),
                    cos(turn_rate * 1.00),
                ];
                if c == num_clips / 2 && f == frames / 2 {
                    sample_query = row;
                    sample_query[14] += 0.03;
                    sample_query[19] -= 0.02;
                }
                features.extend_from_slice(&row);
                meta.push((tag_mask, f < 8 || f + 8 >= frames));
            }
            let clip_meta: Vec<afterpose_motion_matching::MotionFrameMeta> = meta
                .into_iter()
                .map(
                    |(tags, block_transition)| afterpose_motion_matching::MotionFrameMeta {
                        clip_index: c as u32,
                        tags,
                        block_transition,
                    },
                )
                .collect();
            builder
                .add_clip(60.0, true, &features, &clip_meta)
                .expect("valid synthetic clip");
            built += frames;
        }
        (
            builder.build().expect("valid synthetic 27D db"),
            sample_query,
        )
    }
}

#[cfg(test)]
mod wave0_foundation_tests {
    use afterpose::math::{
        quat_from_axis_angle, quat_mul, quat_mul_vec3, quat_normalize, quat_slerp,
        so3_left_jacobian, so3_left_jacobian_inv, try_invert_affine, vec3_lerp, vec3_normalize,
    };
    use afterpose::{
        BoneId, CoordSystem, Handedness, JointLimit, Pose, Radians, Skeleton, SkeletonBuilder,
        Transform,
    };
    use glam::{Affine3A, Mat4, Quat, Vec3};

    #[test]
    fn cross_isa_golden_bit_patterns() {
        // Fixed regression inputs shared by both math backends.
        let q = quat_normalize(Quat::from_xyzw(0.1, 0.3, 0.9, 0.3));
        let v = vec3_normalize(Vec3::new(1.0, 1.0, 3.0));
        let r = quat_mul_vec3(q, v);
        let q2 = quat_from_axis_angle(v, 1.234567);
        let qm = quat_mul(q, q2);
        let qs = quat_slerp(q, q2, 0.37);

        let a = Affine3A::from_scale_rotation_translation(
            Vec3::new(-1.5, 2.0, 0.75),
            qs,
            Vec3::new(0.5, -1.25, 3.0),
        );
        let a_inv = try_invert_affine(a).expect("invertible");

        // Both backends must produce finite results.
        assert!(r.is_finite() && qm.is_finite() && qs.is_finite() && a_inv.is_finite());

        // Exact left-jacobian check for large non-collinear rotation.
        let rot_vec = Vec3::new(0.0, 0.0, core::f32::consts::FRAC_PI_2);
        let w = so3_left_jacobian(rot_vec, Vec3::X);
        let rdot = so3_left_jacobian_inv(rot_vec, w);
        assert!((rdot - Vec3::X).length() < 1e-6);

        // Overflow-safe finite-in -> finite-out TRS interpolation.
        let mid = vec3_lerp(Vec3::splat(-f32::MAX), Vec3::splat(f32::MAX), 0.5);
        assert!(mid.is_finite() && mid == Vec3::ZERO);
        #[cfg(feature = "deterministic")]
        {
            assert_eq!(
                q.to_array().map(f32::to_bits),
                [0x3dcccccd, 0x3e99999a, 0x3f666666, 0x3e99999a]
            );
            assert_eq!(
                v.to_array().map(f32::to_bits),
                [0x3e9a5fb2, 0x3e9a5fb2, 0x3f678f8a]
            );
            assert_eq!(
                r.to_array().map(f32::to_bits),
                [0xbd76ff88, 0x3ed81f94, 0x3f678f8a]
            );
            assert_eq!(
                q2.to_array().map(f32::to_bits),
                [0x3e32b5c1, 0x3e32b5c1, 0x3f060850, 0x3f50c195]
            );
            assert_eq!(
                qm.to_array().map(f32::to_bits),
                [0x3e091d8f, 0x3ecdac58, 0x3f5b27a1, 0xbe97bf29]
            );
            assert_eq!(
                qs.to_array().map(f32::to_bits),
                [0x3e0a195e, 0x3e8893b0, 0x3f4cdd88, 0x3f051515]
            );
            assert_eq!(
                a_inv.to_cols_array().map(f32::to_bits),
                [
                    0x3e906dad, 0xbec294a3, 0x3f2857c8, 0xbf1a477b, 0xbe226718, 0x3ec3bc44,
                    0x3d27ebee, 0x3e913127, 0x3f8c2ba2, 0xbf823881, 0xbf5be4c9, 0xc048b701,
                ]
            );
            assert_eq!(w.to_array().map(f32::to_bits), [0x3f22f984, 0x3f22f983, 0]);
            assert_eq!(
                rdot.to_array().map(f32::to_bits),
                [0x3f800000, 0xb3800000, 0]
            );
            assert_eq!(mid.to_array().map(f32::to_bits), [0; 3]);
        }
    }

    #[test]
    fn transform_bytemuck_pod_roundtrip() {
        let t = Transform::new(
            Vec3::new(1.0, 2.0, 3.0),
            quat_from_axis_angle(Vec3::Y, 0.7),
            Vec3::new(1.0, 1.0, 1.0),
        );
        let bytes: &[u8] = bytemuck::bytes_of(&t);
        assert_eq!(bytes.len(), 48);
        let decoded: Transform = *bytemuck::from_bytes(bytes);
        assert_eq!(t, decoded);
        assert!(decoded.validate_finite_unit().is_some());
    }

    #[test]
    fn non_axial_coordinates_roundtrip_bit_exactly() {
        let coord = CoordSystem::try_new(
            Vec3::new(0., 1., 1.),
            Vec3::new(1., 2., 3.),
            Handedness::RightHanded,
        )
        .unwrap();
        let mut b = SkeletonBuilder::new(coord);
        b.add_bone(None, Transform::IDENTITY);
        let sk = b.build().unwrap().0;
        let restored: Skeleton = serde_json::from_slice(&serde_json::to_vec(&sk).unwrap()).unwrap();
        for c in [sk.coord_system(), restored.coord_system()] {
            assert_eq!(
                c.up.to_array().map(f32::to_bits),
                coord.up.to_array().map(f32::to_bits)
            );
            assert_eq!(
                c.forward.to_array().map(f32::to_bits),
                coord.forward.to_array().map(f32::to_bits)
            );
        }
    }

    #[test]
    fn pending_spring_snapshot_roundtrips_after_thirteen_micro_steps() {
        use afterpose::inertialize::{InertializerConfig, InertializerState};
        let cfg = InertializerConfig::default();
        let mut b = SkeletonBuilder::new(CoordSystem::default());
        b.add_bone(None, Transform::IDENTITY);
        let mut state = InertializerState::new(&b.build().unwrap().0, cfg.mode);
        state.update_locals(&cfg, &mut [Transform::from_translation(Vec3::X)], None, 0.);
        state.trigger_transition(&cfg, &[Transform::IDENTITY], None, None);
        for _ in 0..13 {
            state.update_locals(
                &cfg,
                &mut [Transform::IDENTITY],
                None,
                f32::from_bits(0x33a530ea),
            );
        }
        let restored: InertializerState =
            serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
        assert_eq!(state, restored);
    }

    #[test]
    fn pending_spring_snapshot_requires_all_fields_and_denies_unknown_nested_fields() {
        use afterpose::inertialize::{InertializerConfig, InertializerState, TransitionMode};
        let mut b = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
        b.add_bone(None, Transform::IDENTITY);
        let (skel, _) = b.build().unwrap();
        let config = InertializerConfig::default();
        let mut state = InertializerState::new(&skel, TransitionMode::Spring);
        state.seed_current_pose(&[Transform::IDENTITY], None);
        state.trigger_transition(&config, &[Transform::from_translation(Vec3::X)], None, None);
        let value = serde_json::to_value(&state).unwrap();
        assert_eq!(
            serde_json::from_value::<InertializerState>(value.clone()).unwrap(),
            state
        );
        let mut missing_elapsed = value.clone();
        missing_elapsed["bones"][0]["transition"]["Spring"]["seed"]["Pending"]
            .as_object_mut()
            .unwrap()
            .remove("elapsed");
        assert!(serde_json::from_value::<InertializerState>(missing_elapsed).is_err());

        let mut unknown_pending = value.clone();
        unknown_pending["bones"][0]["transition"]["Spring"]["seed"]["Pending"]
            .as_object_mut()
            .unwrap()
            .insert("extra".into(), serde_json::json!(1));
        assert!(serde_json::from_value::<InertializerState>(unknown_pending).is_err());

        let mut unknown_clock = value;
        unknown_clock["clock"]
            .as_object_mut()
            .unwrap()
            .insert("extra".into(), serde_json::json!(1));
        assert!(serde_json::from_value::<InertializerState>(unknown_clock).is_err());
    }

    #[test]
    fn skeleton_serde_rejects_corrupted_cycle_or_length_mismatch() {
        let mut b = SkeletonBuilder::new(CoordSystem::RH_Y_UP);
        let r = b.add_bone(None, Transform::IDENTITY);
        let _c = b.add_bone(Some(r), Transform::from_translation(Vec3::Y));
        let (skel, _) = b.build().unwrap();

        let json = serde_json::to_string(&skel).unwrap();
        let restored: Skeleton = serde_json::from_str(&json).unwrap();
        assert_eq!(skel, restored);

        // Corrupt JSON: self-parenting cycle parents[0] = 0 must fail deserialization!
        let bad_json = json.replace("[null,0]", "[0,0]");
        assert!(serde_json::from_str::<Skeleton>(&bad_json).is_err());
    }

    #[test]
    fn pose_fk_matches_across_all_coord_systems_and_limits() {
        for coord in [
            CoordSystem::RH_Y_UP,
            CoordSystem::RH_Y_UP_POS_Z,
            CoordSystem::LH_Y_UP,
            CoordSystem::LH_Z_UP,
        ] {
            let mut b = SkeletonBuilder::new(coord);
            let root = b.add_bone(None, Transform::IDENTITY);
            let child = b.add_bone(Some(root), Transform::from_translation(coord.up));
            let (skel, remap) = b.build().unwrap();
            let mut pose = Pose::from_rest(&skel);
            let bc = remap.old_to_new[child as usize];
            let lim = JointLimit::Cone {
                max_angle: Radians::from_degrees(45.0),
                local_frame: Quat::IDENTITY,
            };
            let clamped = lim.clamp_direction(coord.right(), coord.up, coord.handedness);
            assert!(clamped.is_finite());
            pose.set_local_rotation(&skel, bc, quat_from_axis_angle(coord.right(), 0.25));
            pose.finalize_rotations(&skel);
            let inv_bind = vec![Affine3A::IDENTITY; skel.len()];
            let mut skin = vec![Mat4::IDENTITY; skel.len()];
            pose.write_skin_matrices(&skel, &inv_bind, &mut skin)
                .unwrap();
            assert!(skin.iter().all(|m| m.is_finite()));
            assert!(pose.model_if_synced(BoneId(0)).is_some());
        }
        assert_eq!(Handedness::RightHanded.sign(), 1.0);
        assert_eq!(Handedness::LeftHanded.sign(), -1.0);
    }
}

#[cfg(test)]
mod host;

#[test]
fn host_types_are_send_and_sync() {
    use afterpose::{
        Pose, Skeleton, SolverScratch, angular_limit::*, constraint::NodeConstraintPlan,
        foot_ik::*, ik::*, inertialize::*, pipeline::PosePipeline, spring_bone::*,
    };
    use afterpose_motion_matching::*;
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<Pose>();
    assert_send_sync::<PosePipeline<'_>>();
    assert_send_sync::<Skeleton>();
    assert_send_sync::<SolverScratch>();
    assert_send_sync::<NodeConstraintPlan>();
    assert_send_sync::<AngularVelocityConfig>();
    assert_send_sync::<AngularVelocityState>();
    assert_send_sync::<DeadBlendConfig>();
    assert_send_sync::<InertializerConfig>();
    assert_send_sync::<InertializerState>();
    assert_send_sync::<LegConfig>();
    assert_send_sync::<FootPlantingConfig>();
    assert_send_sync::<FootLockState>();
    assert_send_sync::<FootPlantingState>();
    assert_send_sync::<ChainIkJointConfig>();
    assert_send_sync::<ChainIkConfig>();
    assert_send_sync::<TreeFabrikConfig>();
    assert_send_sync::<LookAtConfig>();
    assert_send_sync::<LookAtState>();
    assert_send_sync::<SubstepConfig>();
    assert_send_sync::<SyncBoneConfig>();
    assert_send_sync::<XpbdDistanceConstraintConfig>();
    assert_send_sync::<SpringNodeConfig>();
    assert_send_sync::<SpringChainConfig>();
    assert_send_sync::<SpringRigConfig>();
    assert_send_sync::<SpringColliderConfig>();
    assert_send_sync::<SpringNodeState>();
    assert_send_sync::<SpringRigState>();
    assert_send_sync::<ProceduralWindConfig>();
    assert_send_sync::<ExternalSpringCollider>();
    assert_send_sync::<ExternalForceInput<'_>>();
    assert_send_sync::<FeatureSchema>();
    assert_send_sync::<NormalizationSet>();
    assert_send_sync::<MotionDatabase>();
    assert_send_sync::<MotionDatabaseBuilder>();
    assert_send_sync::<FramePoseStore>();
    assert_send_sync::<SearchScratch>();
    assert_send_sync::<MatcherConfig>();
    assert_send_sync::<MatcherState>();
    assert_send_sync::<TrajectoryPredictorConfig>();
    assert_send_sync::<TrajectoryPredictorState>();
}
