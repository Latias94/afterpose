use core::fmt;

use afterpose::SkeletonError;
use afterpose::constraint::ConstraintError;
use afterpose::spring_bone::SpringConfigError;
use baozi::PostProcessError;
use baozi::scene::NodeId;

/// Errors produced while conditioning or converting a [`baozi::Scene`] into `afterpose` assets.
#[derive(Debug)]
#[non_exhaustive]
pub enum BridgeError {
    /// Source scene failed structural validation before conditioning or extraction.
    InvalidScene(String),
    /// Post-processing failed inside `baozi`.
    PostProcess(PostProcessError),
    /// Import report contained error-severity diagnostics (or dropped error diagnostics).
    ImportReportHasErrors {
        /// Number of retained error diagnostics.
        error_count: usize,
        /// Whether error-severity diagnostics were omitted due to diagnostic limits.
        truncated_error: bool,
        /// Formatted error messages from retained error diagnostics.
        messages: Vec<String>,
    },
    /// Scene contains zero reachable nodes.
    EmptySkeleton,
    /// Reachable node count exceeds `afterpose`'s maximum bone capacity (`u16::MAX` is reserved).
    TooManyBones {
        /// Reachable node count.
        count: usize,
        /// Maximum supported bone count.
        max: usize,
    },
    /// Scene contains nodes unreachable from `scene.roots` or inconsistent parent links.
    UnreachableNodes {
        /// Total nodes in `scene.nodes`.
        total_nodes: usize,
        /// Reachable nodes returned by `scene.nodes_preorder()`.
        reachable_nodes: usize,
    },
    /// Scene coordinate space is incomplete or non-orthogonal and no explicit [`afterpose::CoordSystem`]
    /// override was supplied.
    UnsupportedSceneSpace(String),
    /// Node local transform is non-finite or cannot narrow to finite `f32` TRS.
    NonFiniteTransform {
        /// Failing scene node ID.
        node: NodeId,
        /// Optional node name.
        name: Option<String>,
    },
    /// Node matrix transform contains shear or cannot be strictly decomposed into TRS.
    ShearedOrNonTrsTransform {
        /// Failing scene node ID.
        node: NodeId,
        /// Optional node name.
        name: Option<String>,
    },
    /// Lossy TRS decomposition exceeded the configured maximum matrix reconstruction error.
    LossyTransformErrorExceeded {
        /// Failing scene node ID.
        node: NodeId,
        /// Optional node name.
        name: Option<String>,
        /// Maximum elementwise matrix reconstruction error in `f64`.
        max_matrix_error: f64,
        /// Configured threshold.
        limit: f64,
    },
    /// Configured lossy matrix reconstruction error limit is non-finite or negative.
    InvalidLossyErrorLimit(f64),
    /// Scene unit scale to meters is non-finite or non-positive.
    UnsupportedUnitScale {
        /// Authored `SceneSpace::unit_scale_to_meters`.
        unit_scale_to_meters: Option<f64>,
    },
    /// `afterpose::SkeletonBuilder::build` rejected the hierarchy.
    SkeletonBuild(SkeletonError),
    /// A VRM reference points to a node absent from the extracted skeleton.
    UnmappedVrmNode {
        /// VRM subsystem name (e.g. `"humanoid"`, `"spring_bone"`, `"node_constraint"`, `"look_at"`).
        section: &'static str,
        /// Unmapped scene node ID.
        node: NodeId,
    },
    /// Scene still carries un-normalized VRM 0.x data when VRM 1.0 normalization is required.
    UnnormalizedVrm0,
    /// A VRM collider did not contain exactly one valid sphere, capsule, or plane shape.
    InvalidVrmCollider {
        /// Index in `vrm.spring_bone.colliders`.
        collider: usize,
        /// Failure detail.
        detail: &'static str,
    },
    /// A VRM spring chain referenced an out-of-range collider group.
    InvalidSpringColliderGroup {
        /// Index in `vrm.spring_bone.springs`.
        spring: usize,
        /// Out-of-range collider group index.
        group: u32,
    },
    /// A VRM collider group referenced an out-of-range collider index.
    InvalidSpringCollider {
        /// Index in `vrm.spring_bone.collider_groups`.
        group: usize,
        /// Out-of-range collider index.
        collider: u32,
    },
    /// A VRM spring segment has a singular head rest transform, preventing offset computation.
    SingularSpringHead {
        /// Index in `vrm.spring_bone.springs`.
        spring: usize,
        /// Segment index within the spring chain.
        segment: usize,
        /// Head node ID.
        node: NodeId,
    },
    /// A VRM spring chain uses topology or center scaling that `afterpose::spring_bone` cannot
    /// faithfully simulate (such as skipped intermediate bones, non-descendant joint pairs,
    /// cross-chain duplicate joints, descendant centers, or non-unit center bone scale).
    UnsupportedSpringTopology {
        /// Index in `vrm.spring_bone.springs`.
        spring: usize,
        /// Failure detail.
        detail: &'static str,
    },
    /// `afterpose::spring_bone::SpringRigBuilder::build` failed.
    SpringRig(SpringConfigError),
    /// A VRM node constraint has a non-finite or out-of-range (`[0, 1]`) weight.
    InvalidNodeConstraintWeight {
        /// Index in `vrm.node_constraints`.
        binding: usize,
        /// Authored weight value.
        weight: f32,
    },
    /// `afterpose::constraint::NodeConstraintPlan::build` failed.
    NodeConstraint(ConstraintError),
    /// A VRM LookAt parameter or offset is non-finite or out of domain.
    InvalidLookAt {
        /// Failure detail.
        detail: &'static str,
    },
}

impl From<PostProcessError> for BridgeError {
    fn from(value: PostProcessError) -> Self {
        Self::PostProcess(value)
    }
}

impl From<SkeletonError> for BridgeError {
    fn from(value: SkeletonError) -> Self {
        Self::SkeletonBuild(value)
    }
}

impl From<SpringConfigError> for BridgeError {
    fn from(value: SpringConfigError) -> Self {
        Self::SpringRig(value)
    }
}

impl From<ConstraintError> for BridgeError {
    fn from(value: ConstraintError) -> Self {
        Self::NodeConstraint(value)
    }
}

impl fmt::Display for BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidScene(msg) => write!(f, "scene failed validation: {msg}"),
            Self::PostProcess(err) => write!(f, "baozi post-processing failed: {err}"),
            Self::ImportReportHasErrors {
                error_count,
                truncated_error,
                messages,
            } => write!(
                f,
                "baozi import report contains {error_count} error(s) (truncated_error={truncated_error}): {}",
                messages.join("; ")
            ),
            Self::EmptySkeleton => f.write_str("scene contains no reachable nodes for skeleton"),
            Self::TooManyBones { count, max } => {
                write!(f, "skeleton bone count {count} exceeds maximum {max}")
            }
            Self::UnreachableNodes {
                total_nodes,
                reachable_nodes,
            } => write!(
                f,
                "scene has {total_nodes} nodes in arena but only {reachable_nodes} reachable from roots"
            ),
            Self::UnsupportedSceneSpace(desc) => {
                write!(
                    f,
                    "unsupported or incomplete scene coordinate space: {desc}"
                )
            }
            Self::NonFiniteTransform { node, name } => {
                write!(f, "node {node:?} ({name:?}) has non-finite transform")
            }
            Self::ShearedOrNonTrsTransform { node, name } => write!(
                f,
                "node {node:?} ({name:?}) has a sheared or non-TRS matrix transform"
            ),
            Self::LossyTransformErrorExceeded {
                node,
                name,
                max_matrix_error,
                limit,
            } => write!(
                f,
                "node {node:?} ({name:?}) lossy TRS reconstruction error {max_matrix_error:.3e} exceeds limit {limit:.3e}"
            ),
            Self::InvalidLossyErrorLimit(limit) => write!(
                f,
                "invalid lossy transform reconstruction error limit {limit} (must be finite and nonnegative)"
            ),
            Self::UnsupportedUnitScale {
                unit_scale_to_meters,
            } => write!(
                f,
                "unsupported scene unit_scale_to_meters {unit_scale_to_meters:?} (must be finite and > 0)"
            ),
            Self::SkeletonBuild(err) => write!(f, "afterpose skeleton build failed: {err}"),
            Self::UnmappedVrmNode { section, node } => {
                write!(
                    f,
                    "VRM {section} references node {node:?} absent from extracted skeleton"
                )
            }
            Self::UnnormalizedVrm0 => f.write_str(
                "scene contains un-normalized VRM 0.x data; run NormalizeVrm before extracting",
            ),
            Self::InvalidVrmCollider { collider, detail } => {
                write!(f, "VRM collider {collider} is invalid: {detail}")
            }
            Self::InvalidSpringColliderGroup { spring, group } => write!(
                f,
                "VRM spring {spring} references out-of-range collider group {group}"
            ),
            Self::InvalidSpringCollider { group, collider } => write!(
                f,
                "VRM collider group {group} references out-of-range collider {collider}"
            ),
            Self::SingularSpringHead {
                spring,
                segment,
                node,
            } => write!(
                f,
                "VRM spring {spring} segment {segment} head {node:?} has singular rest transform"
            ),
            Self::UnsupportedSpringTopology { spring, detail } => {
                write!(f, "VRM spring {spring} has unsupported topology: {detail}")
            }
            Self::SpringRig(err) => write!(f, "afterpose SpringRig build failed: {err}"),
            Self::InvalidNodeConstraintWeight { binding, weight } => write!(
                f,
                "VRM node constraint binding {binding} has invalid weight {weight} (must be finite and in [0, 1])"
            ),
            Self::NodeConstraint(err) => {
                write!(f, "afterpose NodeConstraintPlan build failed: {err}")
            }
            Self::InvalidLookAt { detail } => write!(f, "invalid VRM LookAt config: {detail}"),
        }
    }
}

impl std::error::Error for BridgeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::PostProcess(err) => Some(err),
            Self::SkeletonBuild(err) => Some(err),
            Self::SpringRig(err) => Some(err),
            Self::NodeConstraint(err) => Some(err),
            _ => None,
        }
    }
}
