use core::f32::consts::TAU;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

use glam::{Vec2, Vec3, vec2, vec3};

use crate::hash::pcg_hash;

/// Returns a random unit Vec3 pointing towards a normal
pub fn rand_unit_on_hemisphere(seed: &mut u32, normal: Vec3) -> Vec3 {
    let unit = rand_unit_vec3(seed);
    if unit.dot(normal) > 0. {
        return unit;
    } else {
        return -unit;
    }
}

/// Returns a random unit Vec3
pub fn rand_unit_vec3(seed: &mut u32) -> Vec3 {
    let z = rand_f32(seed) * 2. - 1.;
    let phi = rand_f32(seed) * TAU;
    let r = (1. - z * z).sqrt();

    vec3(r * phi.cos(), r * phi.sin(), z)
}

/// Returns a random vec2 in the range [(0, 0), (1, 1))
pub fn rand_vec2(seed: &mut u32) -> Vec2 {
    vec2(rand_f32(seed), rand_f32(seed))
}

/// Returns a random float in the range [0, 1)
pub fn rand_f32(seed: &mut u32) -> f32 {
    *seed = pcg_hash(*seed);
    (*seed >> 8) as f32 / (1u32 << 24) as f32
}
