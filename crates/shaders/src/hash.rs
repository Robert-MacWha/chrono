use glam::{IVec3, Vec3};

/// Returns the hashed IVec3
pub fn hash_ivec3(i: IVec3) -> u32 {
    pcg_hash(i.x as u32 ^ pcg_hash(i.y as u32 ^ pcg_hash(i.z as u32)))
}

pub fn hash_vec3(i: Vec3) -> u32 {
    pcg_hash(i.x.to_bits() ^ pcg_hash(i.y.to_bits() ^ pcg_hash(i.z.to_bits())))
}

pub fn pcg_hash(input: u32) -> u32 {
    let state = input.wrapping_mul(747796405).wrapping_add(2891336453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277803737);
    (word >> 22) ^ word
}
