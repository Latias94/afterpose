use std::collections::HashSet;

use afterpose::constraint::{ConstraintKind, NodeConstraint, NodeConstraintPlan};
use afterpose::ik::LookAtConfig;
use afterpose::math::{
    EPS_SQ, atan2, clamp, extract_rotation_or_identity, quat_from_axis_angle, quat_mul,
    quat_mul_vec3, quat_normalize, quat_slerp, sqrt, vec3_cross, vec3_dot, vec3_length,
    vec3_length_sq, vec3_normalize_checked,
};
use afterpose::retarget::{HumanoidBone, HumanoidProfile, auto_map_humanoid_by_names};
use afterpose::spring_bone::{
    ColliderShape, SimSpace, SpringChainConfig, SpringColliderConfig, SpringNodeConfig,
    SpringRigBuilder, SpringRigConfig, SubstepConfig, TargetPoseSource,
};
use afterpose::{BoneAxis, BoneId, CoordSystem, Handedness, Pose, Radians, Skeleton};
use baozi::Scene;
use baozi::scene::vrm::{
    VrmAimAxis, VrmColliderShape, VrmConstraintKind, VrmHumanoid, VrmLookAtKind, VrmLookAtRange,
    VrmRollAxis, VrmSpecVersion,
};
use glam::{Quat, Vec3};

use crate::{BridgeError, ExtractedSkeleton};

/// Nonfatal diagnostic kind emitted during VRM 1.0 asset mapping.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum VrmDiagnosticKind {
    /// A VRM humanoid entry used a non-standard bone name not in `VrmHumanoid::STANDARD_V1_BONES`.
    UnknownHumanoidBoneName(String),
    /// A VRM spring chain had fewer than 2 joints (0 segments) and was skipped.
    SkippedShortSpringChain {
        /// Index in `vrm.spring_bone.springs`.
        spring: usize,
        /// Optional spring chain name.
        name: Option<String>,
        /// Authored joint count.
        joint_count: usize,
    },
    /// LookAt retained an explicit `first_person_bone` fallback instead of `head`.
    LookAtUsingFirstPersonFallback(BoneId),
    /// `avatar.look_at` was present but neither `first_person_bone` nor `head` could be resolved.
    LookAtMissingReferenceBone,
}

/// Nonfatal diagnostic emitted during VRM translation.
#[derive(Clone, Debug, PartialEq)]
pub struct VrmDiagnostic {
    /// Diagnostic payload.
    pub kind: VrmDiagnosticKind,
}

/// Configuration for [`extract_humanoid_profile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HumanoidExtractConfig {
    /// Fall back to [`afterpose::retarget::auto_map_humanoid_by_names`] when the scene has no
    /// VRM humanoid bindings (non-VRM skeletons or empty VRM humanoid tables). Defaults to `true`.
    pub fallback_to_name_heuristics: bool,
    /// Reject scenes still carrying un-normalized [`VrmSpecVersion::V0`] metadata.
    /// Defaults to `true`.
    pub require_vrm1: bool,
}

impl Default for HumanoidExtractConfig {
    fn default() -> Self {
        Self {
            fallback_to_name_heuristics: true,
            require_vrm1: true,
        }
    }
}

/// Configuration for [`extract_spring_rig`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringExtractConfig {
    /// Shared fixed-step clock and solver budget passed to [`SpringRigBuilder`].
    pub substep: SubstepConfig,
    /// Restoring-force pose reference. Defaults to [`TargetPoseSource::InitialRestPose`] to
    /// match the VRM 1.0 `VRMC_springBone` specification (`initialLocalRotation`).
    pub target_pose: TargetPoseSource,
    /// Whether to collide segment interiors (rods) against colliders in addition to tips.
    /// Defaults to `false` (matches VRM 1.0 joint-sphere collision semantics).
    pub collide_rods: bool,
    /// Reject scenes still carrying un-normalized [`VrmSpecVersion::V0`] metadata.
    /// Defaults to `true`.
    pub require_vrm1: bool,
}

impl Default for SpringExtractConfig {
    fn default() -> Self {
        Self {
            substep: SubstepConfig::default(),
            target_pose: TargetPoseSource::InitialRestPose,
            collide_rods: false,
            require_vrm1: true,
        }
    }
}

/// Configuration for [`extract_look_at`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LookAtExtractConfig {
    /// Fraction of each angular stop at which soft damping begins (`1.0` = hard VRM stop).
    /// Defaults to `1.0`.
    pub damp_threshold: f32,
    /// Seconds to transition through rest when a target crosses behind the head.
    /// Defaults to `0.15`.
    pub transition_duration: f32,
    /// LookAt blend weight in `[0, 1]`. Defaults to `1.0`.
    pub weight: f32,
    /// Reject scenes still carrying un-normalized [`VrmSpecVersion::V0`] metadata.
    /// Defaults to `true`.
    pub require_vrm1: bool,
}

impl Default for LookAtExtractConfig {
    fn default() -> Self {
        Self {
            damp_threshold: 1.0,
            transition_duration: 0.15,
            weight: 1.0,
            require_vrm1: true,
        }
    }
}

/// VRM 1.0 angular range mapping for [`VrmLookAtKind::Bone`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VrmLookAtAngleCurve {
    /// Input gaze angle magnitude in degrees at which the output saturates (default `90°`).
    pub input_max_deg: f32,
    /// Maximum bone rotation magnitude in degrees (default `10°`).
    pub output_scale_deg: f32,
}

/// VRM 1.0 expression weight curve for [`VrmLookAtKind::Expression`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VrmLookAtWeightCurve {
    /// Input gaze angle magnitude in degrees at which the weight saturates (default `90°`).
    pub input_max_deg: f32,
    /// Saturation expression weight (dimensionless, default `1.0`).
    pub output_weight_scale: f32,
}

/// All four directional angular range curves authored for [`VrmLookAtKind::Bone`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VrmBoneLookAtRanges {
    /// Horizontal rotation toward the nose.
    pub horizontal_inner: VrmLookAtAngleCurve,
    /// Horizontal rotation away from the nose.
    pub horizontal_outer: VrmLookAtAngleCurve,
    /// Downward pitch curve.
    pub vertical_down: VrmLookAtAngleCurve,
    /// Upward pitch curve.
    pub vertical_up: VrmLookAtAngleCurve,
}

/// Gaze direction angles evaluated in VRM 1.0's shared LookAt space (`VRMC_vrm-1.0/lookAt.md`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VrmGazeAngles {
    /// Horizontal angle in degrees: positive turns toward character left, negative toward right.
    pub yaw_left_deg: f32,
    /// Vertical angle in degrees: positive pitches downward, negative pitches upward.
    pub pitch_down_deg: f32,
}

/// Expression weights evaluated from [`VrmLookAtKind::Expression`] RangeMap curves.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VrmLookAtExpressionWeights {
    /// Weight for the `lookLeft` expression.
    pub look_left: f32,
    /// Weight for the `lookRight` expression.
    pub look_right: f32,
    /// Weight for the `lookUp` expression.
    pub look_up: f32,
    /// Weight for the `lookDown` expression.
    pub look_down: f32,
}

/// Bone-driven gaze data generated from [`VrmLookAtKind::Bone`].
///
/// Use [`ExtractedLookAt::apply_bone_look_at`] for exact VRM 1.0 shared-LookAt-space +
/// `inputMaxValue` proportional RangeMap evaluation (including models with non-identity head or
/// eye rest rotations). The optional [`LookAtConfig`] fields provide clamp-only approximations
/// compatible with `afterpose::ik::apply_look_at`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VrmBoneLookAt {
    /// Authored input/output angle curves in degrees.
    pub ranges: VrmBoneLookAtRanges,
    /// Bound `HumanoidBone::LeftEye` bone used by [`ExtractedLookAt::apply_bone_look_at`].
    pub left_eye_bone: Option<BoneId>,
    /// Bound `HumanoidBone::RightEye` bone used by [`ExtractedLookAt::apply_bone_look_at`].
    pub right_eye_bone: Option<BoneId>,
    /// Approximate clamp-only [`LookAtConfig`] for `HumanoidBone::LeftEye`, when bound.
    pub left_eye: Option<LookAtConfig>,
    /// Approximate clamp-only [`LookAtConfig`] for `HumanoidBone::RightEye`, when bound.
    pub right_eye: Option<LookAtConfig>,
    /// Approximate clamp-only [`LookAtConfig`] bound to [`ExtractedLookAt::reference_bone`].
    pub reference: Option<LookAtConfig>,
}

/// Expression-driven gaze weight curves generated from [`VrmLookAtKind::Expression`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VrmExpressionLookAt {
    /// Horizontal left/right expression weight curve.
    pub horizontal_outer: VrmLookAtWeightCurve,
    /// Downward gaze expression weight curve.
    pub vertical_down: VrmLookAtWeightCurve,
    /// Upward gaze expression weight curve.
    pub vertical_up: VrmLookAtWeightCurve,
}

/// Discriminated VRM LookAt output separating angular bone limits from dimensionless expression
/// weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExtractedLookAtTarget {
    /// Eye/head bone rotation limits (`VrmLookAtKind::Bone`).
    Bone(VrmBoneLookAt),
    /// Expression weight curves (`VrmLookAtKind::Expression`).
    Expression(VrmExpressionLookAt),
}

/// Extracted VRM 1.0 LookAt metadata and VRM 1.0 shared-space evaluators.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExtractedLookAt {
    /// Bone supplying the gaze origin frame (`first_person_bone` fallback if set, else `head`).
    pub reference_bone: Option<BoneId>,
    /// Gaze origin offset in `reference_bone` local coordinates (meters).
    pub origin_offset: Vec3,
    /// Rest-pose model-space rotation of `reference_bone`, canceled when constructing the shared
    /// VRM 1.0 LookAt space so forward gaze always aligns with the skeleton's rest forward axis.
    pub reference_rest_model_rotation: Quat,
    /// Bone rotation configs or expression weight curves.
    pub target: ExtractedLookAtTarget,
}

impl ExtractedLookAt {
    /// Evaluates shared VRM 1.0 LookAt `(yaw_left_deg, pitch_down_deg)` for `world_target` in
    /// the common LookAt space anchored at [`Self::reference_bone`] + [`Self::origin_offset`]
    /// with [`Self::reference_rest_model_rotation`] canceled.
    ///
    /// Returns `None` if `reference_bone` is unset/out of bounds or `world_target` coincides with
    /// the gaze origin.
    pub fn compute_gaze_angles(
        &self,
        skeleton: &Skeleton,
        pose: &mut Pose,
        world_target: Vec3,
    ) -> Option<VrmGazeAngles> {
        let ref_bone = self.reference_bone?;
        if ref_bone.index() >= skeleton.len() || !world_target.is_finite() {
            return None;
        }
        let ref_model = pose.model_lazy(skeleton, ref_bone);
        let origin = ref_model.transform_point3(self.origin_offset);
        let ref_world_rot = extract_rotation_or_identity(ref_model.matrix3);
        let look_at_rot = quat_normalize(quat_mul(
            ref_world_rot,
            self.reference_rest_model_rotation.conjugate(),
        ));
        let rel = quat_mul_vec3(look_at_rot.conjugate(), world_target - origin);
        if !rel.is_finite() || vec3_length_sq(rel) <= EPS_SQ {
            return None;
        }
        let cs = skeleton.coord_system();
        let left = vec3_cross(cs.up, cs.forward) * cs.handedness.sign();
        let x_left = vec3_dot(rel, left);
        let y_up = vec3_dot(rel, cs.up);
        let z_fwd = vec3_dot(rel, cs.forward);
        let horiz = sqrt(x_left * x_left + z_fwd * z_fwd);
        Some(VrmGazeAngles {
            yaw_left_deg: atan2(x_left, z_fwd).to_degrees(),
            pitch_down_deg: atan2(-y_up, horiz).to_degrees(),
        })
    }

    /// Evaluates VRM 1.0 shared-space gaze angles once and applies exact directional `RangeMap`
    /// rotations to `left_eye_bone` and `right_eye_bone`, canceling any non-identity rest model
    /// orientation on the head/eyes and blending with `weight` in `[0, 1]`.
    ///
    /// Returns `true` if at least one eye bone was updated.
    pub fn apply_bone_look_at(
        &self,
        skeleton: &Skeleton,
        pose: &mut Pose,
        world_target: Vec3,
        weight: f32,
    ) -> bool {
        let ExtractedLookAtTarget::Bone(bone_look) = self.target else {
            return false;
        };
        let Some(angles) = self.compute_gaze_angles(skeleton, pose, world_target) else {
            return false;
        };
        let w = clamp(weight, 0.0, 1.0);
        if !w.is_finite() {
            return false;
        }
        let cs = skeleton.coord_system();
        let left = vec3_cross(cs.up, cs.forward) * cs.handedness.sign();
        // Right-handed rotation axes that turn `forward` toward `left` and `-up` respectively,
        // valid in both right-handed and left-handed coordinate systems.
        let yaw_left_axis = vec3_cross(cs.forward, left);
        let pitch_down_axis = vec3_cross(cs.up, cs.forward);

        let ranges = bone_look.ranges;
        let pitch_rad = if angles.pitch_down_deg >= 0.0 {
            eval_range_map(
                angles.pitch_down_deg,
                ranges.vertical_down.input_max_deg,
                ranges.vertical_down.output_scale_deg,
            )
            .to_radians()
        } else {
            -eval_range_map(
                -angles.pitch_down_deg,
                ranges.vertical_up.input_max_deg,
                ranges.vertical_up.output_scale_deg,
            )
            .to_radians()
        };

        let mut updated = false;
        let eye_specs = [
            (
                bone_look.left_eye_bone,
                ranges.horizontal_outer,
                ranges.horizontal_inner,
            ),
            (
                bone_look.right_eye_bone,
                ranges.horizontal_inner,
                ranges.horizontal_outer,
            ),
        ];

        for (eye_opt, pos_left_curve, neg_right_curve) in eye_specs {
            let Some(eye_bone) = eye_opt else {
                continue;
            };
            if eye_bone.index() >= skeleton.len() {
                continue;
            }
            let yaw_rad = if angles.yaw_left_deg >= 0.0 {
                eval_range_map(
                    angles.yaw_left_deg,
                    pos_left_curve.input_max_deg,
                    pos_left_curve.output_scale_deg,
                )
                .to_radians()
            } else {
                -eval_range_map(
                    -angles.yaw_left_deg,
                    neg_right_curve.input_max_deg,
                    neg_right_curve.output_scale_deg,
                )
                .to_radians()
            };

            let yaw_q = quat_from_axis_angle(yaw_left_axis, yaw_rad);
            let pitch_q = quat_from_axis_angle(pitch_down_axis, pitch_rad);
            let delta_model = quat_normalize(quat_mul(yaw_q, pitch_q));

            let parent_rest_rot = skeleton.parent(eye_bone).map_or(Quat::IDENTITY, |p| {
                extract_rotation_or_identity(skeleton.rest_model(p).matrix3)
            });
            let delta_parent_local = quat_normalize(quat_mul(
                quat_mul(parent_rest_rot.conjugate(), delta_model),
                parent_rest_rot,
            ));
            let rest_local = skeleton.rest_local(eye_bone).rotation;
            let goal_local = quat_normalize(quat_mul(delta_parent_local, rest_local));
            let current_local = pose.local(eye_bone).rotation;
            let blended = if w >= 1.0 {
                goal_local
            } else if w <= 0.0 {
                current_local
            } else {
                quat_slerp(current_local, goal_local, w)
            };
            pose.set_local_rotation(skeleton, eye_bone, blended);
            pose.refresh_subtree(skeleton, eye_bone);
            updated = true;
        }
        updated
    }

    /// Evaluates VRM 1.0 [`VrmLookAtKind::Expression`] weights from shared LookAt space angles.
    ///
    /// Returns `None` if the target is not `Expression` or gaze angles cannot be computed.
    pub fn evaluate_expression_weights(
        &self,
        skeleton: &Skeleton,
        pose: &mut Pose,
        world_target: Vec3,
    ) -> Option<VrmLookAtExpressionWeights> {
        let ExtractedLookAtTarget::Expression(expr) = self.target else {
            return None;
        };
        let angles = self.compute_gaze_angles(skeleton, pose, world_target)?;
        let (look_left, look_right) = if angles.yaw_left_deg >= 0.0 {
            (
                eval_range_map(
                    angles.yaw_left_deg,
                    expr.horizontal_outer.input_max_deg,
                    expr.horizontal_outer.output_weight_scale,
                ),
                0.0,
            )
        } else {
            (
                0.0,
                eval_range_map(
                    -angles.yaw_left_deg,
                    expr.horizontal_outer.input_max_deg,
                    expr.horizontal_outer.output_weight_scale,
                ),
            )
        };
        let (look_down, look_up) = if angles.pitch_down_deg >= 0.0 {
            (
                eval_range_map(
                    angles.pitch_down_deg,
                    expr.vertical_down.input_max_deg,
                    expr.vertical_down.output_weight_scale,
                ),
                0.0,
            )
        } else {
            (
                0.0,
                eval_range_map(
                    -angles.pitch_down_deg,
                    expr.vertical_up.input_max_deg,
                    expr.vertical_up.output_weight_scale,
                ),
            )
        };
        Some(VrmLookAtExpressionWeights {
            look_left,
            look_right,
            look_up,
            look_down,
        })
    }
}

fn eval_range_map(magnitude_deg: f32, input_max_deg: f32, output_scale: f32) -> f32 {
    if magnitude_deg <= 0.0 {
        0.0
    } else if input_max_deg <= 0.0 {
        output_scale
    } else {
        (magnitude_deg.min(input_max_deg) / input_max_deg) * output_scale
    }
}

/// Maps a standard VRM 1.0 humanoid bone name (all 55 entries in
/// [`VrmHumanoid::STANDARD_V1_BONES`]) to [`afterpose::retarget::HumanoidBone`].
///
/// VRM 1.0 thumb segments (`Metacarpal`, `Proximal`, `Distal`) map to `afterpose`'s three thumb
/// slots (`ThumbProximal`, `ThumbIntermediate`, `ThumbDistal`) in order, matching
/// [`afterpose::retarget::auto_map_humanoid_by_names`].
pub fn vrm_bone_name_to_humanoid(name: &str) -> Option<HumanoidBone> {
    use HumanoidBone::*;
    Some(match name {
        "hips" => Hips,
        "spine" => Spine,
        "chest" => Chest,
        "upperChest" => UpperChest,
        "neck" => Neck,
        "head" => Head,
        "leftEye" => LeftEye,
        "rightEye" => RightEye,
        "jaw" => Jaw,
        "leftUpperLeg" => LeftUpperLeg,
        "leftLowerLeg" => LeftLowerLeg,
        "leftFoot" => LeftFoot,
        "leftToes" => LeftToes,
        "rightUpperLeg" => RightUpperLeg,
        "rightLowerLeg" => RightLowerLeg,
        "rightFoot" => RightFoot,
        "rightToes" => RightToes,
        "leftShoulder" => LeftShoulder,
        "leftUpperArm" => LeftUpperArm,
        "leftLowerArm" => LeftLowerArm,
        "leftHand" => LeftHand,
        "rightShoulder" => RightShoulder,
        "rightUpperArm" => RightUpperArm,
        "rightLowerArm" => RightLowerArm,
        "rightHand" => RightHand,
        "leftThumbMetacarpal" => LeftThumbProximal,
        "leftThumbProximal" => LeftThumbIntermediate,
        "leftThumbDistal" => LeftThumbDistal,
        "leftIndexProximal" => LeftIndexProximal,
        "leftIndexIntermediate" => LeftIndexIntermediate,
        "leftIndexDistal" => LeftIndexDistal,
        "leftMiddleProximal" => LeftMiddleProximal,
        "leftMiddleIntermediate" => LeftMiddleIntermediate,
        "leftMiddleDistal" => LeftMiddleDistal,
        "leftRingProximal" => LeftRingProximal,
        "leftRingIntermediate" => LeftRingIntermediate,
        "leftRingDistal" => LeftRingDistal,
        "leftLittleProximal" => LeftLittleProximal,
        "leftLittleIntermediate" => LeftLittleIntermediate,
        "leftLittleDistal" => LeftLittleDistal,
        "rightThumbMetacarpal" => RightThumbProximal,
        "rightThumbProximal" => RightThumbIntermediate,
        "rightThumbDistal" => RightThumbDistal,
        "rightIndexProximal" => RightIndexProximal,
        "rightIndexIntermediate" => RightIndexIntermediate,
        "rightIndexDistal" => RightIndexDistal,
        "rightMiddleProximal" => RightMiddleProximal,
        "rightMiddleIntermediate" => RightMiddleIntermediate,
        "rightMiddleDistal" => RightMiddleDistal,
        "rightRingProximal" => RightRingProximal,
        "rightRingIntermediate" => RightRingIntermediate,
        "rightRingDistal" => RightRingDistal,
        "rightLittleProximal" => RightLittleProximal,
        "rightLittleIntermediate" => RightLittleIntermediate,
        "rightLittleDistal" => RightLittleDistal,
        _ => return None,
    })
}

/// Extracts [`HumanoidProfile`] from VRM 1.0 humanoid bindings, falling back to
/// [`auto_map_humanoid_by_names`] for non-VRM skeletons when configured.
pub fn extract_humanoid_profile(
    scene: &Scene,
    skeleton: &ExtractedSkeleton,
    config: &HumanoidExtractConfig,
    diagnostics: &mut Vec<VrmDiagnostic>,
) -> Result<HumanoidProfile, BridgeError> {
    if let Some(vrm) = scene.vrm.as_deref() {
        if config.require_vrm1 && vrm.spec_version == VrmSpecVersion::V0 {
            return Err(BridgeError::UnnormalizedVrm0);
        }
        if let Some(humanoid) = vrm.avatar.as_ref().and_then(|a| a.humanoid.as_ref())
            && !humanoid.human_bones.is_empty()
        {
            let mut profile = HumanoidProfile::default();
            for &standard_name in VrmHumanoid::STANDARD_V1_BONES {
                if let Some(binding) = humanoid.human_bones.get(standard_name) {
                    let bone =
                        skeleton
                            .bone_of(binding.node)
                            .ok_or(BridgeError::UnmappedVrmNode {
                                section: "humanoid",
                                node: binding.node,
                            })?;
                    let slot = vrm_bone_name_to_humanoid(standard_name)
                        .expect("STANDARD_V1_BONES must all map 1:1");
                    profile.set(slot, bone);
                }
            }
            for name in humanoid.human_bones.keys() {
                if vrm_bone_name_to_humanoid(name).is_none() {
                    diagnostics.push(VrmDiagnostic {
                        kind: VrmDiagnosticKind::UnknownHumanoidBoneName(name.clone()),
                    });
                }
            }
            return Ok(profile);
        }
    }

    if config.fallback_to_name_heuristics {
        let names: Vec<&str> = skeleton
            .bone_names
            .iter()
            .map(|n| n.as_deref().unwrap_or(""))
            .collect();
        return Ok(auto_map_humanoid_by_names(&skeleton.skeleton, &names));
    }

    Ok(HumanoidProfile::default())
}

/// Extracts and builds [`SpringRigConfig`] from normalized VRM 1.0 SpringBone chains and core +
/// `VRMC_springBone_extended_collider` colliders.
///
/// Each VRM spring chain with `N` joints maps to `N - 1` simulated segments (`dummy_tip_length =
/// 0.0`), using the materialized tail bone's rest offset in `skeleton` (including 7 cm `_vrm_tail`
/// leaf nodes added by `baozi::NormalizeVrm` for VRM 0.x assets).
pub fn extract_spring_rig(
    scene: &Scene,
    skeleton: &ExtractedSkeleton,
    config: &SpringExtractConfig,
    diagnostics: &mut Vec<VrmDiagnostic>,
) -> Result<Option<SpringRigConfig>, BridgeError> {
    let Some(vrm) = scene.vrm.as_deref() else {
        return Ok(None);
    };
    let Some(sb) = vrm.spring_bone.as_ref() else {
        if config.require_vrm1 && vrm.spec_version == VrmSpecVersion::V0 {
            return Err(BridgeError::UnnormalizedVrm0);
        }
        return Ok(None);
    };
    // Always reject legacy VRM 0.x SpringBone data lacking materialized 7 cm tail nodes so
    // single-joint and multi-joint VRM 0.x chains never silently lose their final segment.
    if vrm.spec_version == VrmSpecVersion::V0 && (config.require_vrm1 || sb.spec_version != "1.0") {
        return Err(BridgeError::UnnormalizedVrm0);
    }
    if sb.springs.is_empty() {
        return Ok(None);
    }

    let unit_scale = skeleton.unit_scale_to_meters as f32;
    let mut builder = SpringRigBuilder::new(&skeleton.skeleton);
    builder.substep = config.substep;

    // 1:1 collider mapping (core Sphere/Capsule + extended inside Sphere/Capsule + HalfSpacePlane).
    let mut collider_map = Vec::with_capacity(sb.colliders.len());
    for (idx, col) in sb.colliders.iter().enumerate() {
        let bone = skeleton
            .bone_of(col.node)
            .ok_or(BridgeError::UnmappedVrmNode {
                section: "spring_bone_collider",
                node: col.node,
            })?;
        let shape = map_vrm_collider_shape(idx, &col.shape, unit_scale)?;
        let rig_idx = builder.add_collider(SpringColliderConfig { bone, shape });
        collider_map.push(rig_idx);
    }

    // Validate collider group indices up front.
    let mut group_colliders: Vec<Vec<usize>> = Vec::with_capacity(sb.collider_groups.len());
    for (g_idx, group) in sb.collider_groups.iter().enumerate() {
        let mut mapped = Vec::with_capacity(group.colliders.len());
        for &c_idx in &group.colliders {
            let rig_idx =
                *collider_map
                    .get(c_idx as usize)
                    .ok_or(BridgeError::InvalidSpringCollider {
                        group: g_idx,
                        collider: c_idx,
                    })?;
            mapped.push(rig_idx);
        }
        group_colliders.push(mapped);
    }

    let mut used_spring_bones: HashSet<BoneId> = HashSet::new();
    let mut chains_added = 0usize;
    for (s_idx, spring) in sb.springs.iter().enumerate() {
        if spring.joints.len() < 2 {
            diagnostics.push(VrmDiagnostic {
                kind: VrmDiagnosticKind::SkippedShortSpringChain {
                    spring: s_idx,
                    name: spring.name.clone(),
                    joint_count: spring.joints.len(),
                },
            });
            continue;
        }

        // Resolve all joint bones up front and verify cross-chain exclusivity & direct hierarchy.
        let mut chain_bones = Vec::with_capacity(spring.joints.len());
        for j in &spring.joints {
            let bone = skeleton
                .bone_of(j.node)
                .ok_or(BridgeError::UnmappedVrmNode {
                    section: "spring_bone_joint",
                    node: j.node,
                })?;
            if !used_spring_bones.insert(bone) {
                return Err(BridgeError::UnsupportedSpringTopology {
                    spring: s_idx,
                    detail: "spring bone joint is duplicated within or across spring chains",
                });
            }
            chain_bones.push(bone);
        }

        let sim_space = match spring.center {
            Some(center_node) => {
                let bone = skeleton
                    .bone_of(center_node)
                    .ok_or(BridgeError::UnmappedVrmNode {
                        section: "spring_bone_center",
                        node: center_node,
                    })?;
                // Center bone cannot be driven by or descend from any joint in this chain.
                if chain_bones
                    .iter()
                    .any(|&jb| jb == bone || is_descendant_of(&skeleton.skeleton, bone, jb))
                {
                    return Err(BridgeError::UnsupportedSpringTopology {
                        spring: s_idx,
                        detail: "spring center cannot be a joint or descendant of its own chain",
                    });
                }
                // CenterBone transforms colliders/particles through its full affine inverse;
                // non-unit rest scale on `center` would distort `hit_radius` and VRM stiffness.
                if !has_unit_rest_scale(&skeleton.skeleton, bone) {
                    return Err(BridgeError::UnsupportedSpringTopology {
                        spring: s_idx,
                        detail: "spring center bone must have unit rest scale",
                    });
                }
                SimSpace::CenterBone {
                    bone,
                    reflect_root_motion: false,
                }
            }
            None => SimSpace::World,
        };

        let mut selected_colliders = Vec::new();
        for &g_idx in &spring.collider_groups {
            let group = group_colliders.get(g_idx as usize).ok_or(
                BridgeError::InvalidSpringColliderGroup {
                    spring: s_idx,
                    group: g_idx,
                },
            )?;
            for &rig_c in group {
                if !selected_colliders.contains(&rig_c) {
                    selected_colliders.push(rig_c);
                }
            }
        }

        let segment_count = spring.joints.len() - 1;
        let mut nodes = Vec::with_capacity(segment_count);

        for seg_idx in 0..segment_count {
            let head_j = &spring.joints[seg_idx];
            let head_bone = chain_bones[seg_idx];
            let tail_bone = chain_bones[seg_idx + 1];

            // Require direct parent-child links so `afterpose::spring_bone` maintains exact
            // parent-to-child live coupling (including NormalizeVrm's 7 cm `_vrm_tail` leaf nodes).
            if skeleton.skeleton.parent(tail_bone) != Some(head_bone) {
                let detail = if is_descendant_of(&skeleton.skeleton, tail_bone, head_bone) {
                    "skipped intermediate bones between consecutive spring joints are not supported"
                } else {
                    "consecutive spring joints must be direct parent -> child bones"
                };
                return Err(BridgeError::UnsupportedSpringTopology {
                    spring: s_idx,
                    detail,
                });
            }

            let local_child_offset = skeleton.skeleton.rest_local(tail_bone).translation;

            if !head_j.hit_radius.is_finite()
                || head_j.hit_radius < 0.0
                || !head_j.stiffness.is_finite()
                || head_j.stiffness < 0.0
                || !head_j.gravity_power.is_finite()
                || head_j.gravity_power < 0.0
                || !head_j.drag_force.is_finite()
                || !(0.0..=1.0).contains(&head_j.drag_force)
                || !head_j.gravity_dir.iter().all(|v| v.is_finite())
            {
                return Err(BridgeError::SpringRig(
                    afterpose::spring_bone::SpringConfigError::InvalidParameter,
                ));
            }

            // Preserve non-unit `gravityDir` length per VRM 1.0 (`gravityDir * gravityPower`).
            let raw_gdir = Vec3::from_array(head_j.gravity_dir);
            let gdir_len = vec3_length(raw_gdir);
            let (norm_gdir, scaled_gpower) = if gdir_len > 0.0 {
                let p = head_j.gravity_power * gdir_len;
                if !p.is_finite() {
                    return Err(BridgeError::SpringRig(
                        afterpose::spring_bone::SpringConfigError::InvalidParameter,
                    ));
                }
                (raw_gdir / gdir_len, p)
            } else {
                (Vec3::ZERO, 0.0)
            };

            let scaled_hit_radius = head_j.hit_radius * unit_scale;
            if !scaled_hit_radius.is_finite() {
                return Err(BridgeError::SpringRig(
                    afterpose::spring_bone::SpringConfigError::InvalidParameter,
                ));
            }

            let mut node_cfg = SpringNodeConfig::from_vrm_1_0(
                head_bone,
                local_child_offset,
                head_j.drag_force,
                head_j.stiffness,
                norm_gdir,
                scaled_gpower,
                config.substep.fixed_dt,
            );
            node_cfg.parent_node = seg_idx.checked_sub(1);
            node_cfg.hit_radius = scaled_hit_radius;
            nodes.push(node_cfg);
        }

        let mut chain = SpringChainConfig::new(nodes);
        chain.sim_space = sim_space;
        chain.target_pose = config.target_pose;
        chain.dummy_tip_length = 0.0;
        chain.collide_rods = config.collide_rods;
        // Preserve VRM 1.0 semantics: an empty `collider_groups` collides with nothing (`Some([])`),
        // NOT with every rig collider (`None`).
        chain.collider_indices = Some(selected_colliders.into_boxed_slice());
        builder.add_chain(chain);
        chains_added += 1;
    }

    if chains_added == 0 {
        return Ok(None);
    }

    Ok(Some(builder.build()?))
}

fn is_descendant_of(skeleton: &Skeleton, mut candidate: BoneId, ancestor: BoneId) -> bool {
    while let Some(parent) = skeleton.parent(candidate) {
        if parent == ancestor {
            return true;
        }
        candidate = parent;
    }
    false
}

fn has_unit_rest_scale(skeleton: &Skeleton, bone: BoneId) -> bool {
    let m = skeleton.rest_model(bone).matrix3;
    [m.x_axis, m.y_axis, m.z_axis].into_iter().all(|col| {
        let len = vec3_length(Vec3::from(col));
        len.is_finite() && (len - 1.0).abs() <= 1e-4
    })
}

fn map_vrm_collider_shape(
    idx: usize,
    shape: &VrmColliderShape,
    unit_scale: f32,
) -> Result<ColliderShape, BridgeError> {
    let count = usize::from(shape.sphere.is_some())
        + usize::from(shape.capsule.is_some())
        + usize::from(shape.plane.is_some());
    if count != 1 {
        return Err(BridgeError::InvalidVrmCollider {
            collider: idx,
            detail: "expected exactly one of sphere, capsule, or plane",
        });
    }
    if let Some(s) = &shape.sphere {
        let offset = Vec3::from_array(s.offset) * unit_scale;
        let radius = s.radius * unit_scale;
        if !offset.is_finite() || !radius.is_finite() || radius < 0.0 {
            return Err(BridgeError::InvalidVrmCollider {
                collider: idx,
                detail: "invalid sphere offset or radius",
            });
        }
        return Ok(ColliderShape::Sphere {
            offset,
            radius,
            inside: s.inside,
        });
    }
    if let Some(c) = &shape.capsule {
        let head = Vec3::from_array(c.offset) * unit_scale;
        let tail = Vec3::from_array(c.tail) * unit_scale;
        let radius = c.radius * unit_scale;
        if !head.is_finite() || !tail.is_finite() || !radius.is_finite() || radius < 0.0 {
            return Err(BridgeError::InvalidVrmCollider {
                collider: idx,
                detail: "invalid capsule endpoints or radius",
            });
        }
        return Ok(ColliderShape::Capsule {
            head,
            tail,
            radius,
            inside: c.inside,
        });
    }
    if let Some(p) = &shape.plane {
        let offset = Vec3::from_array(p.offset) * unit_scale;
        let normal = Vec3::from_array(p.normal);
        if !offset.is_finite() || vec3_normalize_checked(normal).is_none() {
            return Err(BridgeError::InvalidVrmCollider {
                collider: idx,
                detail: "invalid plane offset or normal",
            });
        }
        return Ok(ColliderShape::HalfSpacePlane { offset, normal });
    }
    unreachable!("checked count == 1")
}

/// Maps `vrm.node_constraints` 1:1 into [`NodeConstraint`]s and compiles them into a
/// [`NodeConstraintPlan`].
pub fn extract_node_constraints(
    scene: &Scene,
    skeleton: &ExtractedSkeleton,
) -> Result<(Vec<NodeConstraint>, Option<NodeConstraintPlan>), BridgeError> {
    let Some(vrm) = scene.vrm.as_deref() else {
        return Ok((Vec::new(), None));
    };
    if vrm.node_constraints.is_empty() {
        return Ok((Vec::new(), None));
    }

    let mut constraints = Vec::with_capacity(vrm.node_constraints.len());
    for (idx, binding) in vrm.node_constraints.iter().enumerate() {
        let weight = binding.constraint.weight;
        if !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
            return Err(BridgeError::InvalidNodeConstraintWeight {
                binding: idx,
                weight,
            });
        }
        let destination = skeleton
            .bone_of(binding.node)
            .ok_or(BridgeError::UnmappedVrmNode {
                section: "node_constraint",
                node: binding.node,
            })?;
        let source =
            skeleton
                .bone_of(binding.constraint.source)
                .ok_or(BridgeError::UnmappedVrmNode {
                    section: "node_constraint",
                    node: binding.constraint.source,
                })?;
        let kind = match binding.constraint.kind {
            VrmConstraintKind::Roll(axis) => ConstraintKind::Roll {
                axis: match axis {
                    VrmRollAxis::X => Vec3::X,
                    VrmRollAxis::Y => Vec3::Y,
                    VrmRollAxis::Z => Vec3::Z,
                    _ => {
                        return Err(BridgeError::NodeConstraint(
                            afterpose::constraint::ConstraintError::InvalidAxis,
                        ));
                    }
                },
            },
            VrmConstraintKind::Aim(axis) => ConstraintKind::Aim {
                axis: match axis {
                    VrmAimAxis::PositiveX => Vec3::X,
                    VrmAimAxis::NegativeX => Vec3::NEG_X,
                    VrmAimAxis::PositiveY => Vec3::Y,
                    VrmAimAxis::NegativeY => Vec3::NEG_Y,
                    VrmAimAxis::PositiveZ => Vec3::Z,
                    VrmAimAxis::NegativeZ => Vec3::NEG_Z,
                    _ => {
                        return Err(BridgeError::NodeConstraint(
                            afterpose::constraint::ConstraintError::InvalidAxis,
                        ));
                    }
                },
            },
            VrmConstraintKind::Rotation => ConstraintKind::Rotation,
            _ => {
                return Err(BridgeError::NodeConstraint(
                    afterpose::constraint::ConstraintError::InvalidAxis,
                ));
            }
        };
        constraints.push(NodeConstraint {
            source,
            destination,
            kind,
            weight,
        });
    }

    let plan = NodeConstraintPlan::build(&skeleton.skeleton, &constraints)?;
    Ok((constraints, Some(plan)))
}

/// Extracts VRM 1.0 `avatar.look_at`, honoring any `first_person_bone` fallback and separating
/// [`VrmLookAtKind::Bone`] angular [`LookAtConfig`] limits from [`VrmLookAtKind::Expression`]
/// weight curves.
pub fn extract_look_at(
    scene: &Scene,
    skeleton: &ExtractedSkeleton,
    humanoid: &HumanoidProfile,
    config: &LookAtExtractConfig,
    diagnostics: &mut Vec<VrmDiagnostic>,
) -> Result<Option<ExtractedLookAt>, BridgeError> {
    let Some(vrm) = scene.vrm.as_deref() else {
        return Ok(None);
    };
    if config.require_vrm1 && vrm.spec_version == VrmSpecVersion::V0 {
        return Err(BridgeError::UnnormalizedVrm0);
    }
    let Some(avatar) = vrm.avatar.as_ref() else {
        return Ok(None);
    };
    let Some(look_at) = avatar.look_at.as_ref() else {
        return Ok(None);
    };
    if !config.damp_threshold.is_finite()
        || !(0.0..=1.0).contains(&config.damp_threshold)
        || !config.transition_duration.is_finite()
        || config.transition_duration < 0.0
        || !config.weight.is_finite()
        || !(0.0..=1.0).contains(&config.weight)
    {
        return Err(BridgeError::InvalidLookAt {
            detail: "LookAtExtractConfig parameters must be finite and within valid ranges",
        });
    }

    let unit_scale = skeleton.unit_scale_to_meters as f32;
    let origin_offset = match look_at.offset_from_head_bone {
        Some(o) => {
            let v = Vec3::from_array(o) * unit_scale;
            if !v.is_finite() {
                return Err(BridgeError::InvalidLookAt {
                    detail: "offset_from_head_bone must be finite",
                });
            }
            v
        }
        None => Vec3::ZERO,
    };

    // Honor `first_person_bone` if `NormalizeVrm` retained it (e.g. singular head transform),
    // otherwise anchor to humanoid `head`.
    let reference_bone = if let Some(fp_node) = avatar
        .first_person
        .as_ref()
        .and_then(|fp| fp.first_person_bone)
    {
        let bone = skeleton
            .bone_of(fp_node)
            .ok_or(BridgeError::UnmappedVrmNode {
                section: "look_at_first_person",
                node: fp_node,
            })?;
        if humanoid.get(HumanoidBone::Head) != Some(bone) {
            diagnostics.push(VrmDiagnostic {
                kind: VrmDiagnosticKind::LookAtUsingFirstPersonFallback(bone),
            });
        }
        Some(bone)
    } else if let Some(head) = humanoid.get(HumanoidBone::Head) {
        Some(head)
    } else {
        diagnostics.push(VrmDiagnostic {
            kind: VrmDiagnosticKind::LookAtMissingReferenceBone,
        });
        None
    };

    let reference_rest_model_rotation = reference_bone.map_or(Quat::IDENTITY, |b| {
        extract_rotation_or_identity(skeleton.skeleton.rest_model(b).matrix3)
    });

    let kind = look_at.kind.unwrap_or(VrmLookAtKind::Bone);
    let target = match kind {
        VrmLookAtKind::Bone => {
            let ranges = VrmBoneLookAtRanges {
                horizontal_inner: parse_angle_curve(look_at.range_map_horizontal_inner.as_ref())?,
                horizontal_outer: parse_angle_curve(look_at.range_map_horizontal_outer.as_ref())?,
                vertical_down: parse_angle_curve(look_at.range_map_vertical_down.as_ref())?,
                vertical_up: parse_angle_curve(look_at.range_map_vertical_up.as_ref())?,
            };
            let (forward_axis, primary_axis) =
                axes_for_coord_system(skeleton.skeleton.coord_system())?;
            let (secondary_pos_deg, secondary_neg_deg) =
                match skeleton.skeleton.coord_system().handedness {
                    Handedness::RightHanded => (
                        ranges.vertical_up.output_scale_deg,
                        ranges.vertical_down.output_scale_deg,
                    ),
                    Handedness::LeftHanded => (
                        ranges.vertical_down.output_scale_deg,
                        ranges.vertical_up.output_scale_deg,
                    ),
                };
            let make_cfg = |bone: BoneId,
                            offset: Vec3,
                            primary_pos_deg: f32,
                            primary_neg_deg: f32| LookAtConfig {
                bone,
                forward_axis,
                primary_axis,
                origin_offset: offset,
                primary_pos: Radians::from_degrees(primary_pos_deg),
                primary_neg: Radians::from_degrees(primary_neg_deg),
                secondary_pos: Radians::from_degrees(secondary_pos_deg),
                secondary_neg: Radians::from_degrees(secondary_neg_deg),
                damp_threshold: config.damp_threshold,
                transition_duration: config.transition_duration,
                weight: config.weight,
            };

            let left_eye_bone = humanoid.get(HumanoidBone::LeftEye);
            let right_eye_bone = humanoid.get(HumanoidBone::RightEye);
            let left_eye = left_eye_bone.map(|bone| {
                make_cfg(
                    bone,
                    Vec3::ZERO,
                    ranges.horizontal_outer.output_scale_deg,
                    ranges.horizontal_inner.output_scale_deg,
                )
            });
            let right_eye = right_eye_bone.map(|bone| {
                make_cfg(
                    bone,
                    Vec3::ZERO,
                    ranges.horizontal_inner.output_scale_deg,
                    ranges.horizontal_outer.output_scale_deg,
                )
            });
            let reference = reference_bone.map(|bone| {
                make_cfg(
                    bone,
                    origin_offset,
                    ranges.horizontal_outer.output_scale_deg,
                    ranges.horizontal_outer.output_scale_deg,
                )
            });

            ExtractedLookAtTarget::Bone(VrmBoneLookAt {
                ranges,
                left_eye_bone,
                right_eye_bone,
                left_eye,
                right_eye,
                reference,
            })
        }
        VrmLookAtKind::Expression => {
            let horizontal_outer = parse_weight_curve(look_at.range_map_horizontal_outer.as_ref())?;
            let vertical_down = parse_weight_curve(look_at.range_map_vertical_down.as_ref())?;
            let vertical_up = parse_weight_curve(look_at.range_map_vertical_up.as_ref())?;
            ExtractedLookAtTarget::Expression(VrmExpressionLookAt {
                horizontal_outer,
                vertical_down,
                vertical_up,
            })
        }
        _ => {
            return Err(BridgeError::InvalidLookAt {
                detail: "unsupported VrmLookAtKind variant",
            });
        }
    };

    Ok(Some(ExtractedLookAt {
        reference_bone,
        origin_offset,
        reference_rest_model_rotation,
        target,
    }))
}

fn parse_angle_curve(range: Option<&VrmLookAtRange>) -> Result<VrmLookAtAngleCurve, BridgeError> {
    let input_max_deg = range.and_then(|r| r.input_max_value).unwrap_or(90.0);
    let output_scale_deg = range.and_then(|r| r.output_scale).unwrap_or(10.0);
    if !input_max_deg.is_finite()
        || !(0.0..=180.0).contains(&input_max_deg)
        || !output_scale_deg.is_finite()
        || output_scale_deg < 0.0
    {
        return Err(BridgeError::InvalidLookAt {
            detail: "LookAt bone angle range must be finite and nonnegative",
        });
    }
    Ok(VrmLookAtAngleCurve {
        input_max_deg,
        output_scale_deg,
    })
}

fn parse_weight_curve(range: Option<&VrmLookAtRange>) -> Result<VrmLookAtWeightCurve, BridgeError> {
    let input_max_deg = range.and_then(|r| r.input_max_value).unwrap_or(90.0);
    let output_weight_scale = range.and_then(|r| r.output_scale).unwrap_or(1.0);
    if !input_max_deg.is_finite()
        || !(0.0..=180.0).contains(&input_max_deg)
        || !output_weight_scale.is_finite()
        || output_weight_scale < 0.0
    {
        return Err(BridgeError::InvalidLookAt {
            detail: "LookAt expression weight range must be finite and nonnegative",
        });
    }
    Ok(VrmLookAtWeightCurve {
        input_max_deg,
        output_weight_scale,
    })
}

fn axes_for_coord_system(cs: CoordSystem) -> Result<(BoneAxis, BoneAxis), BridgeError> {
    let to_axis = |v: Vec3| -> Option<BoneAxis> {
        if v == Vec3::X {
            Some(BoneAxis::PosX)
        } else if v == Vec3::NEG_X {
            Some(BoneAxis::NegX)
        } else if v == Vec3::Y {
            Some(BoneAxis::PosY)
        } else if v == Vec3::NEG_Y {
            Some(BoneAxis::NegY)
        } else if v == Vec3::Z {
            Some(BoneAxis::PosZ)
        } else if v == Vec3::NEG_Z {
            Some(BoneAxis::NegZ)
        } else {
            None
        }
    };
    let forward = to_axis(cs.forward).ok_or(BridgeError::InvalidLookAt {
        detail: "skeleton forward axis is not a cardinal BoneAxis",
    })?;
    let up = to_axis(cs.up).ok_or(BridgeError::InvalidLookAt {
        detail: "skeleton up axis is not a cardinal BoneAxis",
    })?;
    Ok((forward, up))
}
