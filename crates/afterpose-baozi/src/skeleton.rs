use std::collections::HashMap;

use afterpose::math::sqrt_f64;
use afterpose::{BoneId, CoordSystem, Skeleton, SkeletonBuilder, Transform};
use baozi::Scene;
use baozi::scene::{AuthoredTransform, AuthoredTransform64, NodeId};
use glam::{Quat, Vec3};

use crate::{BridgeError, coord_system_for_space};

/// Maximum bones supported by `afterpose::Skeleton` (`65,534`; `u16::MAX` is reserved for
/// `BoneId::NONE` and `SkeletonBuilder::build` rejects `n >= u16::MAX`).
pub const MAX_BONES: usize = u16::MAX as usize - 1;

/// Policy for converting authored matrix local transforms into rest-pose TRS.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum TransformDecomposePolicy {
    /// Strictly require shear-free TRS-decomposable transforms (`try_to_trs()`).
    #[default]
    Strict,
    /// Fall back to `decompose_trs_lossy()` on sheared matrices, recording reconstruction errors
    /// in [`ExtractedSkeleton::lossy_transforms`] and optionally rejecting errors exceeding
    /// `max_reconstruction_error`.
    Lossy {
        /// Optional maximum allowed elementwise `f64` matrix reconstruction error.
        max_reconstruction_error: Option<f64>,
    },
}

/// Configuration for [`extract_skeleton`].
#[derive(Clone, Debug)]
pub struct SkeletonConfig {
    /// How to handle authored matrix transforms when extracting rest-pose TRS.
    pub transform_policy: TransformDecomposePolicy,
    /// Reject scenes containing nodes unreachable from `scene.roots`, duplicate/out-of-range
    /// child links, mismatched parent pointers, or cyclic links. Defaults to `true`.
    pub reject_unreachable_nodes: bool,
    /// Populate [`ExtractedSkeleton::canonical_paths`] via [`Scene::canonical_node_paths`].
    /// Defaults to `true`. Disable for very deep anonymous hierarchies to avoid quadratic
    /// path-string memory growth.
    pub collect_canonical_paths: bool,
    /// Optional explicit [`CoordSystem`] override. When `None`, inferred from `scene.space` via
    /// [`coord_system_for_space`].
    pub coord_system: Option<CoordSystem>,
}

impl Default for SkeletonConfig {
    fn default() -> Self {
        Self {
            transform_policy: TransformDecomposePolicy::Strict,
            reject_unreachable_nodes: true,
            collect_canonical_paths: true,
            coord_system: None,
        }
    }
}

/// Reconstruction error record emitted when [`TransformDecomposePolicy::Lossy`] removes static
/// matrix shear from a scene node.
#[derive(Clone, Debug, PartialEq)]
pub struct LossyTransformReport {
    /// Source scene node ID.
    pub node: NodeId,
    /// Assigned DFS [`BoneId`] in [`ExtractedSkeleton::skeleton`].
    pub bone: BoneId,
    /// Optional authored node name.
    pub name: Option<String>,
    /// Maximum absolute elementwise difference between the authored `f64` matrix and the
    /// matrix recomposed from the lossily decomposed TRS.
    pub max_matrix_error: f64,
}

/// Unified `afterpose` skeleton extracted from [`Scene::nodes_preorder`], together with
/// bidirectional `NodeId <-> BoneId` mappings.
#[derive(Clone, Debug)]
pub struct ExtractedSkeleton {
    /// Validated DFS pre-order [`afterpose::Skeleton`].
    pub skeleton: Skeleton,
    /// Mapping from [`baozi::scene::NodeId`] to final [`afterpose::BoneId`].
    pub node_to_bone: HashMap<NodeId, BoneId>,
    /// Mapping from final [`afterpose::BoneId`] index to source [`baozi::scene::NodeId`].
    pub bone_to_node: Vec<NodeId>,
    /// Authored node names indexed by `BoneId::index()`.
    pub bone_names: Vec<Option<String>>,
    /// Format-agnostic canonical paths from [`Scene::canonical_node_paths`] in `BoneId` order
    /// (empty when [`SkeletonConfig::collect_canonical_paths`] is `false`).
    pub canonical_paths: Vec<String>,
    /// Physical unit scale (`meters per scene unit`) applied to convert lengths to meters.
    pub unit_scale_to_meters: f64,
    /// Nodes whose static matrix transforms required lossy TRS decomposition.
    pub lossy_transforms: Vec<LossyTransformReport>,
}

impl ExtractedSkeleton {
    /// Looks up the [`BoneId`] corresponding to a scene [`NodeId`].
    #[inline]
    pub fn bone_of(&self, node: NodeId) -> Option<BoneId> {
        self.node_to_bone.get(&node).copied()
    }

    /// Looks up the scene [`NodeId`] corresponding to a [`BoneId`].
    #[inline]
    pub fn node_of(&self, bone: BoneId) -> Option<NodeId> {
        self.bone_to_node.get(bone.index()).copied()
    }

    /// Number of bones in the unified skeleton.
    #[inline]
    pub fn len(&self) -> usize {
        self.skeleton.len()
    }

    /// Returns `true` if the skeleton has no bones.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.skeleton.is_empty()
    }
}

/// Extracts a unified [`afterpose::Skeleton`] over all reachable scene nodes in
/// [`Scene::nodes_preorder`] order, covering skinned joints, VRM humanoid bones, SpringBone chains
/// (including materialized 7 cm `_vrm_tail` leaf nodes), collider nodes, constraint
/// sources/destinations, and `center` nodes in one pass.
///
/// # Indexing contract
///
/// Bone indices (`BoneId(0..len)`) always match the whole-scene DFS pre-order used by
/// `prepose-baozi::extract_skeleton` 1:1 — never a single `baozi::Skin` joint subset. Host
/// engines pairing `prepose` and `afterpose` must keep this whole-scene index space and map
/// per-skin render palettes via [`ExtractedSkeleton::bone_of`] / `Pose::write_skin_matrices_mapped`.
pub fn extract_skeleton(
    scene: &Scene,
    config: &SkeletonConfig,
) -> Result<ExtractedSkeleton, BridgeError> {
    if let TransformDecomposePolicy::Lossy {
        max_reconstruction_error: Some(limit),
    } = config.transform_policy
        && (!limit.is_finite() || limit < 0.0)
    {
        return Err(BridgeError::InvalidLossyErrorLimit(limit));
    }

    let unit_scale_to_meters = match scene.space.unit_scale_to_meters {
        Some(s) if s.is_finite() && s > 0.0 => s,
        Some(_) => {
            return Err(BridgeError::UnsupportedUnitScale {
                unit_scale_to_meters: scene.space.unit_scale_to_meters,
            });
        }
        None => 1.0,
    };

    if config.reject_unreachable_nodes {
        validate_strict_hierarchy(scene)?;
    }

    let preorder_nodes = scene.nodes_preorder();
    if preorder_nodes.is_empty() {
        return Err(BridgeError::EmptySkeleton);
    }
    if config.reject_unreachable_nodes && preorder_nodes.len() != scene.nodes.len() {
        return Err(BridgeError::UnreachableNodes {
            total_nodes: scene.nodes.len(),
            reachable_nodes: preorder_nodes.len(),
        });
    }
    if preorder_nodes.len() > MAX_BONES {
        return Err(BridgeError::TooManyBones {
            count: preorder_nodes.len(),
            max: MAX_BONES,
        });
    }

    let coord_system = match config.coord_system {
        Some(cs) => cs,
        None => coord_system_for_space(scene.space)
            .ok_or_else(|| BridgeError::UnsupportedSceneSpace(scene.space.to_string()))?,
    };

    let mut builder = SkeletonBuilder::new(coord_system);
    let mut node_to_raw = HashMap::with_capacity(preorder_nodes.len());
    let mut pending_lossy: Vec<(NodeId, usize, Option<String>, f64)> = Vec::new();

    for (raw_idx_preview, &node_id) in preorder_nodes.iter().enumerate() {
        let node = &scene[node_id];
        let parent_raw = match node.parent {
            None => None,
            Some(parent_node) => {
                let p = node_to_raw.get(&parent_node).copied().ok_or(
                    BridgeError::UnreachableNodes {
                        total_nodes: scene.nodes.len(),
                        reachable_nodes: preorder_nodes.len(),
                    },
                )?;
                Some(p)
            }
        };

        let local64 = node.local_transform_f64();
        let is_matrix = matches!(node.transform, AuthoredTransform::Matrix(_));
        let (t64, r64, s64) = match local64.try_to_trs() {
            Some(trs) => {
                if let TransformDecomposePolicy::Lossy {
                    max_reconstruction_error,
                } = config.transform_policy
                    && is_matrix
                {
                    let err = matrix_reconstruction_error(&local64, trs);
                    if let Some(limit) = max_reconstruction_error
                        && (!err.is_finite() || err > limit)
                    {
                        return Err(BridgeError::LossyTransformErrorExceeded {
                            node: node_id,
                            name: node.name.clone(),
                            max_matrix_error: err,
                            limit,
                        });
                    }
                    if err > 1e-12 {
                        pending_lossy.push((node_id, raw_idx_preview, node.name.clone(), err));
                    }
                }
                trs
            }
            None => match config.transform_policy {
                TransformDecomposePolicy::Strict => {
                    if !local64.is_valid() {
                        return Err(BridgeError::NonFiniteTransform {
                            node: node_id,
                            name: node.name.clone(),
                        });
                    }
                    return Err(BridgeError::ShearedOrNonTrsTransform {
                        node: node_id,
                        name: node.name.clone(),
                    });
                }
                TransformDecomposePolicy::Lossy {
                    max_reconstruction_error,
                } => {
                    if !local64.is_valid() {
                        return Err(BridgeError::NonFiniteTransform {
                            node: node_id,
                            name: node.name.clone(),
                        });
                    }
                    let trs = local64.decompose_trs_lossy().ok_or_else(|| {
                        BridgeError::ShearedOrNonTrsTransform {
                            node: node_id,
                            name: node.name.clone(),
                        }
                    })?;
                    let err = matrix_reconstruction_error(&local64, trs);
                    if let Some(limit) = max_reconstruction_error
                        && (!err.is_finite() || err > limit)
                    {
                        return Err(BridgeError::LossyTransformErrorExceeded {
                            node: node_id,
                            name: node.name.clone(),
                            max_matrix_error: err,
                            limit,
                        });
                    }
                    pending_lossy.push((node_id, raw_idx_preview, node.name.clone(), err));
                    trs
                }
            },
        };

        let t64_meters = t64.map(|v| v * unit_scale_to_meters);
        let transform =
            narrow_trs(t64_meters, r64, s64).ok_or_else(|| BridgeError::NonFiniteTransform {
                node: node_id,
                name: node.name.clone(),
            })?;

        let raw_idx = builder.add_bone(parent_raw, transform);
        node_to_raw.insert(node_id, raw_idx);
    }

    let (skeleton, remap) = builder.build()?;
    let count = skeleton.len();
    let mut node_to_bone = HashMap::with_capacity(count);
    let mut bone_to_node = vec![NodeId::new(0); count];
    let mut bone_names = vec![None; count];
    let mut all_paths = if config.collect_canonical_paths {
        scene.canonical_node_paths()
    } else {
        Vec::new()
    };
    let mut canonical_paths = if config.collect_canonical_paths {
        vec![String::new(); count]
    } else {
        Vec::new()
    };

    for (raw_idx, &node_id) in preorder_nodes.iter().enumerate() {
        let bone = remap.old_to_new[raw_idx];
        node_to_bone.insert(node_id, bone);
        bone_to_node[bone.index()] = node_id;
        bone_names[bone.index()] = scene[node_id].name.clone();
        if config.collect_canonical_paths {
            canonical_paths[bone.index()] = all_paths
                .get_mut(node_id.index())
                .map(core::mem::take)
                .unwrap_or_default();
        }
    }

    let lossy_transforms = pending_lossy
        .into_iter()
        .map(
            |(node, raw_idx, name, max_matrix_error)| LossyTransformReport {
                node,
                bone: remap.old_to_new[raw_idx],
                name,
                max_matrix_error,
            },
        )
        .collect();

    Ok(ExtractedSkeleton {
        skeleton,
        node_to_bone,
        bone_to_node,
        bone_names,
        canonical_paths,
        unit_scale_to_meters,
        lossy_transforms,
    })
}

fn validate_strict_hierarchy(scene: &Scene) -> Result<(), BridgeError> {
    let n = scene.nodes.len();
    let mut seen_root = vec![false; n];
    for &root in &scene.roots {
        let idx = root.index();
        if idx >= n {
            return Err(BridgeError::InvalidScene(format!(
                "root {root:?} out of bounds for {n} nodes"
            )));
        }
        if seen_root[idx] {
            return Err(BridgeError::InvalidScene(format!(
                "duplicate root {root:?}"
            )));
        }
        seen_root[idx] = true;
        if scene.nodes[idx].parent.is_some() {
            return Err(BridgeError::InvalidScene(format!(
                "root {root:?} has non-None parent"
            )));
        }
    }
    let mut seen_child = vec![false; n];
    for (p_idx, node) in scene.nodes.iter().enumerate() {
        let p_id = NodeId::new(p_idx as u32);
        if let Some(parent) = node.parent
            && parent.index() >= n
        {
            return Err(BridgeError::InvalidScene(format!(
                "node {p_id:?} parent {parent:?} out of bounds"
            )));
        }
        for &child in &node.children {
            let c_idx = child.index();
            if c_idx >= n {
                return Err(BridgeError::InvalidScene(format!(
                    "node {p_id:?} child {child:?} out of bounds"
                )));
            }
            if seen_child[c_idx] || seen_root[c_idx] {
                return Err(BridgeError::InvalidScene(format!(
                    "node {child:?} has duplicate parent or cycle link from {p_id:?}"
                )));
            }
            seen_child[c_idx] = true;
            if scene.nodes[c_idx].parent != Some(p_id) {
                return Err(BridgeError::InvalidScene(format!(
                    "node {child:?} parent {:?} does not match parent {p_id:?}",
                    scene.nodes[c_idx].parent
                )));
            }
        }
    }
    Ok(())
}

fn matrix_reconstruction_error(
    local64: &AuthoredTransform64,
    trs: ([f64; 3], [f64; 4], [f64; 3]),
) -> f64 {
    let orig_mat = local64.to_matrix_f64();
    let recomp_mat = AuthoredTransform64::Trs {
        translation: trs.0,
        rotation: trs.1,
        scale: trs.2,
    }
    .to_matrix_f64();
    max_matrix_diff(orig_mat, recomp_mat)
}

fn narrow_trs(t: [f64; 3], r: [f64; 4], s: [f64; 3]) -> Option<Transform> {
    let norm = sqrt_f64(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]);
    if !norm.is_finite() || norm == 0.0 {
        return None;
    }
    let ru = r.map(|v| (v / norm) as f32);
    let tr = Transform::new(
        Vec3::from_array(t.map(|v| v as f32)),
        Quat::from_array(ru),
        Vec3::from_array(s.map(|v| v as f32)),
    );
    tr.validate_finite_unit()
}

fn max_matrix_diff(a: [[f64; 4]; 4], b: [[f64; 4]; 4]) -> f64 {
    let mut max_err = 0.0_f64;
    for col in 0..4 {
        for row in 0..4 {
            let d = (a[col][row] - b[col][row]).abs();
            if d.is_nan() {
                return f64::NAN;
            }
            if d > max_err {
                max_err = d;
            }
        }
    }
    max_err
}
