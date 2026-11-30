use core::f32::consts::TAU;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

use glam::{IVec3, Vec2, Vec3, vec2, vec3};

/// Returns a random float in the range [0, 1)
pub fn rand_f32(seed: &mut u32) -> f32 {
    *seed = pcg_hash(*seed);
    (*seed >> 8) as f32 / (1u32 << 24) as f32
}

/// Returns a random vec2 in the range [(0, 0), (1, 1))
pub fn rand_vec2(seed: &mut u32) -> Vec2 {
    vec2(rand_f32(seed), rand_f32(seed))
}

/// Returns a random unit Vec3
pub fn rand_unit_vec3(seed: &mut u32) -> Vec3 {
    let z = rand_f32(seed) * 2. - 1.;
    let phi = rand_f32(seed) * TAU;
    let r = (1. - z * z).sqrt();

    vec3(r * phi.cos(), r * phi.sin(), z)
}

/// Returns a random unit Vec3 pointing towards a normal
pub fn rand_unit_on_hemisphere(seed: &mut u32, normal: Vec3) -> Vec3 {
    let unit = rand_unit_vec3(seed);
    if unit.dot(normal) > 0. {
        return unit;
    } else {
        return -unit;
    }
}

/// Returns the hashed IVec3
pub fn hash_ivec3(i: IVec3) -> u32 {
    pcg_hash(i.x as u32 ^ pcg_hash(i.y as u32 ^ pcg_hash(i.z as u32)))
}

pub fn pcg_hash(input: u32) -> u32 {
    let state = input.wrapping_mul(747796405).wrapping_add(2891336453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277803737);
    (word >> 22) ^ word
}
