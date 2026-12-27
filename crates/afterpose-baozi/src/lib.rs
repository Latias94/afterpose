//! Thin bridge between [`baozi`] scenes / VRM 0.x–1.0 avatars and [`afterpose`].
//!
//! Keeps the core [`afterpose`] crate `#![no_std]` and free of DCC/format dependencies while
//! translating conditioned [`baozi::Scene`] hierarchies and VRM 1.0 metadata (including VRM 0.x
//! avatars normalized by [`baozi::NormalizeVrm`]) into:
//! - a unified DFS pre-order [`afterpose::Skeleton`] with `HashMap<NodeId, BoneId>` mapping;
//! - [`afterpose::retarget::HumanoidProfile`] (55 VRM 1.0 humanoid bones + name-heuristic fallback);
//! - [`afterpose::spring_bone::SpringRigConfig`] (VRM 1.0 `N -> N - 1` chains, `SimSpace::CenterBone`,
//!   and core + `VRMC_springBone_extended_collider` sphere/capsule/plane colliders);
//! - [`afterpose::constraint::NodeConstraintPlan`] (`Roll`, `Aim`, `Rotation`);
//! - [`ExtractedLookAt`] distinguishing [`baozi::scene::vrm::VrmLookAtKind::Bone`] angular
//!   [`afterpose::ik::LookAtConfig`] from [`baozi::scene::vrm::VrmLookAtKind::Expression`] weight
//!   curves.
//!
//! # Whole-scene DFS bone-indexing contract
//!
//! [`extract_skeleton`] (matching `prepose-baozi::extract_skeleton` 1:1) strictly indexes every
//! reachable scene node in [`baozi::Scene::nodes_preorder`] order (`0..N`, `parent < child`),
//! covering skinned joints, VRM humanoid bones, SpringBone chains, colliders, constraint nodes,
//! and `center` nodes in one shared index space. Host engines must **not** rebuild a separate
//! skin-local skeleton from a single `baozi::Skin` subset when pairing `prepose` and `afterpose`;
//! remap skin palettes through [`ExtractedSkeleton::bone_of`] / [`ExtractedSkeleton::node_of`]
//! instead.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod conditioning;
mod error;
mod skeleton;
mod vrm;

pub use conditioning::{
    ConditioningConfig, ConditioningReport, condition_scene, conditioning_pipeline,
    coord_system_for_space,
};
pub use error::BridgeError;
pub use skeleton::{
    ExtractedSkeleton, LossyTransformReport, MAX_BONES, SkeletonConfig, TransformDecomposePolicy,
    extract_skeleton,
};
pub use vrm::{
    ExtractedLookAt, ExtractedLookAtTarget, HumanoidExtractConfig, LookAtExtractConfig,
    SpringExtractConfig, VrmBoneLookAt, VrmBoneLookAtRanges, VrmDiagnostic, VrmDiagnosticKind,
    VrmExpressionLookAt, VrmGazeAngles, VrmLookAtAngleCurve, VrmLookAtExpressionWeights,
    VrmLookAtWeightCurve, extract_humanoid_profile, extract_look_at, extract_node_constraints,
    extract_spring_rig, vrm_bone_name_to_humanoid,
};

use afterpose::constraint::{NodeConstraint, NodeConstraintPlan};
use afterpose::retarget::HumanoidProfile;
use afterpose::spring_bone::SpringRigConfig;
use baozi::{Diagnostic, ImportReport, Scene, Severity};

/// Combined configuration for [`extract_asset`] and [`extract_from_report`].
#[derive(Clone, Debug)]
pub struct ExtractConfig {
    /// Unified skeleton extraction settings.
    pub skeleton: SkeletonConfig,
    /// Humanoid profile extraction settings.
    pub humanoid: HumanoidExtractConfig,
    /// SpringBone rig extraction settings.
    pub spring: SpringExtractConfig,
    /// LookAt extraction settings.
    pub look_at: LookAtExtractConfig,
    /// Reject an [`ImportReport`] if it contains error-severity diagnostics or dropped
    /// error diagnostics due to truncation. Defaults to `true`.
    pub reject_import_errors: bool,
}

impl Default for ExtractConfig {
    fn default() -> Self {
        Self {
            skeleton: SkeletonConfig::default(),
            humanoid: HumanoidExtractConfig::default(),
            spring: SpringExtractConfig::default(),
            look_at: LookAtExtractConfig::default(),
            reject_import_errors: true,
        }
    }
}

/// Complete `afterpose` asset bundle extracted from a conditioned [`baozi::Scene`].
#[derive(Clone, Debug)]
pub struct ExtractedAsset {
    /// Unified DFS pre-order skeleton covering all scene nodes plus `NodeId <-> BoneId` maps.
    pub skeleton: ExtractedSkeleton,
    /// Mapped humanoid profile (VRM 1.0 bindings or optional name-heuristic fallback).
    pub humanoid: HumanoidProfile,
    /// Prepared SpringBone rig when the scene contains VRM SpringBone data with at least one
    /// valid segment.
    pub spring_rig: Option<SpringRigConfig>,
    /// Raw 1:1 mapped VRM node constraints.
    pub node_constraints: Vec<NodeConstraint>,
    /// Topologically compiled node constraint plan when `node_constraints` is non-empty.
    pub node_constraint_plan: Option<NodeConstraintPlan>,
    /// Mapped VRM LookAt configuration when `avatar.look_at` is present.
    pub look_at: Option<ExtractedLookAt>,
    /// Retained import diagnostics when extracted via [`extract_from_report`].
    pub import_diagnostics: Vec<Diagnostic>,
    /// Nonfatal diagnostics emitted during VRM bridge translation.
    pub vrm_diagnostics: Vec<VrmDiagnostic>,
}

/// Extracts a unified [`afterpose::Skeleton`] and all VRM 1.0 humanoid, SpringBone,
/// NodeConstraint, and LookAt assets from a conditioned [`baozi::Scene`].
pub fn extract_asset(scene: &Scene, config: &ExtractConfig) -> Result<ExtractedAsset, BridgeError> {
    let skeleton = extract_skeleton(scene, &config.skeleton)?;
    let mut vrm_diagnostics = Vec::new();
    let humanoid =
        extract_humanoid_profile(scene, &skeleton, &config.humanoid, &mut vrm_diagnostics)?;
    let spring_rig = extract_spring_rig(scene, &skeleton, &config.spring, &mut vrm_diagnostics)?;
    let (node_constraints, node_constraint_plan) = extract_node_constraints(scene, &skeleton)?;
    let look_at = extract_look_at(
        scene,
        &skeleton,
        &humanoid,
        &config.look_at,
        &mut vrm_diagnostics,
    )?;

    Ok(ExtractedAsset {
        skeleton,
        humanoid,
        spring_rig,
        node_constraints,
        node_constraint_plan,
        look_at,
        import_diagnostics: Vec::new(),
        vrm_diagnostics,
    })
}

/// Validates [`ImportReport::diagnostics`] and extracts an [`ExtractedAsset`] from
/// [`ImportReport::scene`], retaining all diagnostics on the returned asset.
pub fn extract_from_report(
    report: &ImportReport,
    config: &ExtractConfig,
) -> Result<ExtractedAsset, BridgeError> {
    if config.reject_import_errors {
        let truncated_error = report.max_dropped_diagnostic_severity() == Some(Severity::Error);
        if report.has_errors() || truncated_error {
            let messages = report
                .errors()
                .map(|d| format!("[{}] {}", d.code, d.message))
                .collect::<Vec<_>>();
            return Err(BridgeError::ImportReportHasErrors {
                error_count: messages.len(),
                truncated_error,
                messages,
            });
        }
    }
    let mut asset = extract_asset(&report.scene, config)?;
    asset.import_diagnostics = report.diagnostics.clone();
    Ok(asset)
}
