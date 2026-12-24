//! Import the node hierarchy directly. Rest transforms live in the JSON
//! chunk, so a dropped skeleton needs neither geometry buffers nor textures.
use crate::rig::{COORD, Rig};
use afterpose::{SkeletonBuilder, Transform};
use glam::{Affine3A, Quat, Vec3};

pub fn load(bytes: &[u8]) -> Result<Rig, String> {
    let doc = gltf::Gltf::from_slice(bytes).map_err(|e| e.to_string())?;
    let count = doc.nodes().len();
    if count == 0 || count >= u16::MAX as usize {
        return Err("Invalid node count".into());
    }
    let mut parents = vec![None; count];
    for node in doc.nodes() {
        for child in node.children() {
            if parents[child.index()].replace(node.index()).is_some() {
                return Err("Multiple parents".into());
            }
        }
    }
    // Retain unskinned helpers and ancestors between skin joints. For an
    // unskinned document, display the entire transform hierarchy.
    let mut keep = vec![doc.skins().len() == 0; count];
    for joint in doc.skins().flat_map(|skin| skin.joints()) {
        let mut next = Some(joint.index());
        while let Some(i) = next {
            if keep[i] {
                break;
            }
            keep[i] = true;
            next = parents[i];
        }
    }
    let mut ids = vec![0; count];
    for (index, i) in (0..count).filter(|&i| keep[i]).enumerate() {
        ids[i] = index as u16;
    }
    let mut builder = SkeletonBuilder::new(COORD);
    for node in doc.nodes().filter(|n| keep[n.index()]) {
        let (t, r, s) = node.transform().decomposed();
        builder.add_bone(
            parents[node.index()].map(|p| ids[p]),
            Transform::new(Vec3::from(t), Quat::from_array(r), Vec3::from(s)),
        );
    }
    let (skeleton, _) = builder.build().map_err(|e| format!("{e:?}"))?;
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = -min;
    for m in skeleton.rest_models() {
        if !m.is_finite() {
            return Err("Non-finite rest model".into());
        }
        let p = m.translation.into();
        min = min.min(p);
        max = max.max(p);
    }
    let extent = (max - min).max_element();
    if !extent.is_finite() || extent < 1e-6 {
        return Err("No measurable skeleton".into());
    }
    let scale = 1.8 / extent;
    let translation = Vec3::Y * 0.95 - (min * 0.5 + max * 0.5) * scale;
    if !translation.is_finite() {
        return Err("Non-finite root translation".into());
    }
    let mut rig = Rig::new(skeleton);
    rig.pose.set_root(Affine3A::from_scale_rotation_translation(
        Vec3::splat(scale),
        Quat::IDENTITY,
        translation,
    ));
    Ok(rig)
}

#[cfg(test)]
mod tests {
    use super::*;
    use afterpose::BoneId;
    #[test]
    fn rejects_overflowing_models_and_preserves_large_midpoints() {
        let bad=br#"{"asset":{"version":"2.0"},"nodes":[{"scale":[2e30,1,1],"children":[1]},{"scale":[2e30,1,1],"translation":[0,1,0]}]}"#;
        let err = load(bad).err().expect("overflowing rest_model must fail");
        assert!(
            err.contains("InvalidRestTransform") || err == "Non-finite rest model",
            "unexpected error: {err}"
        );
        let large=br#"{"asset":{"version":"2.0"},"nodes":[{"translation":[2e38,0,0]},{"translation":[2e38,2,0]}]}"#;
        assert!(load(large).unwrap().pose.root().is_finite());
        let overflow=br#"{"asset":{"version":"2.0"},"nodes":[{"translation":[2e38,0,0]},{"translation":[2e38,0.01,0]}]}"#;
        assert_eq!(
            load(overflow).err().as_deref(),
            Some("Non-finite root translation")
        );
    }
    #[test]
    fn skin_remaps_out_of_order_parents_and_preserves_helpers() {
        let src=br#"{"asset":{"version":"2.0"},"nodes":[{"translation":[0,2,0]}, {"children":[2]}, {"translation":[0,1,0],"children":[0]},{}],"skins":[{"joints":[1,0]}]}"#;
        let glb = gltf::binary::Glb {
            header: gltf::binary::Header {
                magic: *b"glTF",
                version: 2,
                length: 0,
            },
            json: src.as_slice().into(),
            bin: None,
        }
        .to_vec()
        .unwrap();
        let mut rig = load(src).unwrap();
        assert_eq!(
            load(&glb).unwrap().skeleton.rest_models(),
            rig.skeleton.rest_models()
        );
        assert_eq!(rig.skeleton.len(), 3);
        assert_eq!(rig.skeleton.parent(BoneId(2)), Some(BoneId(1)));
        assert!((rig.pos(BoneId(2)).y - 1.85).abs() < 1e-5);
        assert!(load(b"invalid").is_err());
    }
}
