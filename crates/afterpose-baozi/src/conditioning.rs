use afterpose::{CoordSystem, Handedness as AfterposeHandedness};
use baozi::postprocess::{PostProcessDiagnostic, PostProcessReport};
use baozi::scene::{Axis, Handedness as BaoziHandedness};
use baozi::{NormalizeVrm, Pipeline, Scene, SceneSpace};
use glam::Vec3;

use crate::BridgeError;

/// Configuration for the minimal `baozi` conditioning pipeline targeting `afterpose`.
///
/// Defaults to [`SceneSpace::WGPU`] (`+Y up`, `-Z forward`, right-handed, meters), which matches
/// [`afterpose::CoordSystem::RH_Y_UP`] exactly, with [`NormalizeVrm`] enabled so VRM 0.x and
/// VRM 1.0 avatars converge to identical VRM 1.0 facing and 7 cm `_vrm_tail` leaf bones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConditioningConfig {
    /// Target coordinate space. Defaults to [`SceneSpace::WGPU`].
    pub target_space: SceneSpace,
    /// Run [`NormalizeVrm`] before coordinate conversion. Defaults to `true`.
    pub normalize_vrm: bool,
}

impl Default for ConditioningConfig {
    fn default() -> Self {
        Self {
            target_space: SceneSpace::WGPU,
            normalize_vrm: true,
        }
    }
}

impl ConditioningConfig {
    /// Creates a conditioning configuration targeting `target_space`.
    pub const fn for_space(target_space: SceneSpace) -> Self {
        Self {
            target_space,
            normalize_vrm: true,
        }
    }

    /// Sets the target coordinate space.
    #[must_use]
    pub const fn with_target_space(mut self, target_space: SceneSpace) -> Self {
        self.target_space = target_space;
        self
    }

    /// Enables or disables VRM 0.x -> 1.0 normalization.
    #[must_use]
    pub const fn with_normalize_vrm(mut self, enabled: bool) -> Self {
        self.normalize_vrm = enabled;
        self
    }
}

/// Summary of diagnostics emitted by [`condition_scene`].
#[derive(Clone, Debug, Default)]
pub struct ConditioningReport {
    /// Post-processing diagnostics emitted by `baozi`.
    pub diagnostics: Vec<PostProcessDiagnostic>,
    /// Whether `baozi`'s diagnostic cap omitted any diagnostics.
    pub diagnostics_truncated: bool,
}

/// Builds a minimal [`baozi::Pipeline`] starting from [`Pipeline::new`] that normalizes VRM 0.x
/// to VRM 1.0 and converts the scene into [`ConditioningConfig::target_space`] (default
/// [`SceneSpace::WGPU`], matching [`CoordSystem::RH_Y_UP`]).
///
/// When invoking the returned [`Pipeline`] directly on a programmatically constructed [`Scene`],
/// validate the scene first via [`Scene::validate`] (as [`condition_scene`] does automatically).
pub fn conditioning_pipeline(config: &ConditioningConfig) -> Pipeline {
    let mut pipeline = Pipeline::new();
    if config.normalize_vrm {
        pipeline = pipeline.with_normalize_vrm(NormalizeVrm::default());
    }
    pipeline.with_target_space(config.target_space)
}

/// Validates `scene` structurally, runs [`conditioning_pipeline`] in place, and retains all
/// post-processing diagnostics.
pub fn condition_scene(
    scene: &mut Scene,
    config: &ConditioningConfig,
) -> Result<ConditioningReport, BridgeError> {
    scene
        .validate()
        .map_err(|e| BridgeError::InvalidScene(e.to_string()))?;
    let pipeline = conditioning_pipeline(config);
    let report: PostProcessReport = pipeline.run_report(scene)?;
    let diagnostics_truncated = report.dropped_diagnostics() > 0;
    let diagnostics = report.into_diagnostics();
    Ok(ConditioningReport {
        diagnostics,
        diagnostics_truncated,
    })
}

/// Converts a complete, orthogonal [`baozi::SceneSpace`] into the matching
/// [`afterpose::CoordSystem`].
///
/// For example:
/// - [`SceneSpace::WGPU`] / [`SceneSpace::VULKAN`] -> [`CoordSystem::RH_Y_UP`] (`+Y up`, `-Z forward`, RH)
/// - [`SceneSpace::GLTF`] -> [`CoordSystem::RH_Y_UP_POS_Z`] (`+Y up`, `+Z forward`, RH)
/// - [`SceneSpace::UNITY`] / [`SceneSpace::DIRECTX`] -> [`CoordSystem::LH_Y_UP`] (`+Y up`, `+Z forward`, LH)
/// - [`SceneSpace::UNREAL`] -> [`CoordSystem::LH_Z_UP`] (`+Z up`, `+X forward`, LH)
pub fn coord_system_for_space(space: SceneSpace) -> Option<CoordSystem> {
    let up = space.up_axis?;
    let front = space.front_axis?;
    let handedness = space.handedness?;
    if !up.is_orthogonal_to(front) {
        return None;
    }
    Some(CoordSystem {
        up: axis_to_vec3(up),
        forward: axis_to_vec3(front),
        handedness: match handedness {
            BaoziHandedness::RightHanded => AfterposeHandedness::RightHanded,
            BaoziHandedness::LeftHanded => AfterposeHandedness::LeftHanded,
        },
    })
}

fn axis_to_vec3(axis: Axis) -> Vec3 {
    let [x, y, z] = axis.components();
    Vec3::new(f32::from(x), f32::from(y), f32::from(z))
}
