use alloc::string::String;

use super::RetargetError;
use crate::{BoneId, Skeleton};

// Keep enumeration order, canonical names and the semantic tree in one place.
macro_rules! humanoid {
    ($($bone:ident => $parent:ident),+ $(,)?) => {
        /// Standard humanoid slots. Thumb segments are numbered from the palm outwards.
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
        #[repr(u8)]
        pub enum HumanoidBone {
            $(#[doc = concat!(stringify!($bone), " slot.")] $bone,)+
        }

        impl HumanoidBone {
            /// Number of slots in a profile.
            pub const COUNT: usize = 55;
            /// All slots in stable profile order, parents before children.
            pub const ALL: [Self; Self::COUNT] = [$(Self::$bone,)+];

            /// Immediate semantic parent, even if omitted from a particular rig.
            pub const fn parent(self) -> Option<Self> {
                match self {
                    $(Self::$bone => humanoid!(@parent $parent),)+
                }
            }

            fn name(self) -> &'static str {
                match self { $(Self::$bone => stringify!($bone),)+ }
            }
        }
    };
    (@parent None) => { None };
    (@parent $bone:ident) => { Some(Self::$bone) };
}

humanoid! {
    Hips => None,
    Spine => Hips,
    Chest => Spine,
    UpperChest => Chest,
    Neck => UpperChest,
    Head => Neck,
    Jaw => Head,
    LeftEye => Head,
    RightEye => Head,
    LeftShoulder => UpperChest,
    LeftUpperArm => LeftShoulder,
    LeftLowerArm => LeftUpperArm,
    LeftHand => LeftLowerArm,
    RightShoulder => UpperChest,
    RightUpperArm => RightShoulder,
    RightLowerArm => RightUpperArm,
    RightHand => RightLowerArm,
    LeftUpperLeg => Hips,
    LeftLowerLeg => LeftUpperLeg,
    LeftFoot => LeftLowerLeg,
    LeftToes => LeftFoot,
    RightUpperLeg => Hips,
    RightLowerLeg => RightUpperLeg,
    RightFoot => RightLowerLeg,
    RightToes => RightFoot,
    LeftThumbProximal => LeftHand,
    LeftThumbIntermediate => LeftThumbProximal,
    LeftThumbDistal => LeftThumbIntermediate,
    LeftIndexProximal => LeftHand,
    LeftIndexIntermediate => LeftIndexProximal,
    LeftIndexDistal => LeftIndexIntermediate,
    LeftMiddleProximal => LeftHand,
    LeftMiddleIntermediate => LeftMiddleProximal,
    LeftMiddleDistal => LeftMiddleIntermediate,
    LeftRingProximal => LeftHand,
    LeftRingIntermediate => LeftRingProximal,
    LeftRingDistal => LeftRingIntermediate,
    LeftLittleProximal => LeftHand,
    LeftLittleIntermediate => LeftLittleProximal,
    LeftLittleDistal => LeftLittleIntermediate,
    RightThumbProximal => RightHand,
    RightThumbIntermediate => RightThumbProximal,
    RightThumbDistal => RightThumbIntermediate,
    RightIndexProximal => RightHand,
    RightIndexIntermediate => RightIndexProximal,
    RightIndexDistal => RightIndexIntermediate,
    RightMiddleProximal => RightHand,
    RightMiddleIntermediate => RightMiddleProximal,
    RightMiddleDistal => RightMiddleIntermediate,
    RightRingProximal => RightHand,
    RightRingIntermediate => RightRingProximal,
    RightRingDistal => RightRingIntermediate,
    RightLittleProximal => RightHand,
    RightLittleIntermediate => RightLittleProximal,
    RightLittleDistal => RightLittleIntermediate,
}

/// A partial mapping from humanoid slots to the DFS handles of one rig.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HumanoidProfile {
    #[cfg_attr(feature = "serde", serde(with = "slots"))]
    ids: [BoneId; HumanoidBone::COUNT],
}

// Serde only derives array support up to 32 elements. Preserve a flat sequence on the wire.
#[cfg(feature = "serde")]
mod slots {
    use super::*;
    use alloc::vec::Vec;
    use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

    pub fn serialize<S: Serializer>(ids: &[BoneId], serializer: S) -> Result<S::Ok, S::Error> {
        ids.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<[BoneId; HumanoidBone::COUNT], D::Error> {
        Vec::deserialize(deserializer)?
            .try_into()
            .map_err(|ids: Vec<BoneId>| D::Error::invalid_length(ids.len(), &"55 humanoid slots"))
    }
}

impl Default for HumanoidProfile {
    fn default() -> Self {
        Self {
            ids: [BoneId::NONE; HumanoidBone::COUNT],
        }
    }
}

impl HumanoidProfile {
    /// Assign a slot or clear it with [`BoneId::NONE`].
    pub fn set(&mut self, bone: HumanoidBone, id: BoneId) {
        self.ids[bone as usize] = id;
    }

    /// Look up an assigned slot.
    pub fn get(&self, bone: HumanoidBone) -> Option<BoneId> {
        let id = self.ids[bone as usize];
        id.is_some().then_some(id)
    }

    /// Check bounds and uniqueness. Partial profiles and nonstandard hierarchies are allowed.
    pub fn validate(&self, skeleton: &Skeleton) -> Result<(), RetargetError> {
        for (i, &id) in self.ids.iter().enumerate() {
            if id.is_none() {
                continue;
            }
            super::check_bone(skeleton, id)?;
            if self.ids[..i].contains(&id) {
                return Err(RetargetError::DuplicateBone(id));
            }
        }
        Ok(())
    }
}

/// Match names in **DFS order** using ASCII case folding. The first match for each slot wins.
/// Missing names leave slots empty and names past the end of the skeleton are ignored.
/// Supports namespaces, Mixamo, VRM, mannequin and Blender/Unity side conventions.
/// VRM 1.0's thumb metacarpal, proximal and distal map to the three slots in that order.
pub fn auto_map_humanoid_by_names(skeleton: &Skeleton, names: &[&str]) -> HumanoidProfile {
    let names = &names[..names.len().min(skeleton.len())];
    let mut profile = HumanoidProfile::default();
    let mut key = String::new();
    let mut vrm_thumb = [false; 2];
    for &name in names {
        let (side, part) = split_name(name, &mut key);
        if part == "thumbmetacarpal" && !side.is_empty() {
            vrm_thumb[usize::from(side == "Right")] = true;
        }
    }
    for (i, &name) in names.iter().enumerate() {
        let (side, part) = split_name(name, &mut key);
        let part = match part {
            "pelvis" => "hips",
            "spine01" => "spine",
            "spine1" | "spine02" => "chest",
            "spine2" | "spine03" => "upperchest",
            "neck01" => "neck",
            "clavicle" => "shoulder",
            "arm" => "upperarm",
            "forearm" => "lowerarm",
            "upleg" | "thigh" => "upperleg",
            "leg" | "calf" | "shin" => "lowerleg",
            "toe" | "toebase" | "ball" => "toes",
            "thumbmetacarpal" => "thumbproximal",
            "thumbproximal" if vrm_thumb[usize::from(side == "Right")] => "thumbintermediate",
            _ => part,
        };
        if let Some(slot) = HumanoidBone::ALL.into_iter().find(|slot| {
            slot.name()
                .strip_prefix(side)
                .is_some_and(|name| name.eq_ignore_ascii_case(part) || finger_matches(name, part))
        }) {
            if profile.get(slot).is_none() {
                profile.set(slot, BoneId(i as u16));
            }
        }
    }
    profile
}

fn split_name<'a>(name: &str, key: &'a mut String) -> (&'static str, &'a str) {
    let name = name.rsplit([':', '|']).next().unwrap_or_default();
    key.clear();
    key.extend(
        name.chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_lowercase()),
    );
    let key = key.strip_prefix("mixamorig").unwrap_or(key);
    for (word, letter, side) in [("left", 'l', "Left"), ("right", 'r', "Right")] {
        if let Some(part) = key.strip_prefix(word).or_else(|| key.strip_suffix(word)) {
            return (side, part);
        }
        let separated = |c| matches!(c, Some(b'.' | b'_' | b'-' | b' '));
        if key.ends_with(letter) && separated(name.bytes().rev().nth(1)) {
            return (side, &key[..key.len() - 1]);
        }
        if key.starts_with(letter) && separated(name.as_bytes().get(1).copied()) {
            return (side, &key[1..]);
        }
    }
    ("", key)
}

fn finger_matches(name: &str, part: &str) -> bool {
    let part = part.strip_prefix("hand").unwrap_or(part);
    for (suffix, digit) in [("Proximal", '1'), ("Intermediate", '2'), ("Distal", '3')] {
        if let (Some(finger), Some(stem)) = (name.strip_suffix(suffix), part.strip_suffix(digit)) {
            let stem = stem.trim_end_matches('0');
            return finger.eq_ignore_ascii_case(stem) || (finger == "Little" && stem == "pinky");
        }
    }
    false
}
