#![no_std]

use bytemuck::{Pod, Zeroable};
use glam::{IVec3, UVec3, Vec3, Vec3A, Vec4, Vec4Swizzles, vec2, vec3};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::{
    Image,
    arch::{atomic_exchange, atomic_i_add, atomic_i_increment},
    memory::{Scope, Semantics},
    spirv,
};

use crate::{
    camera::Camera,
    hash::{hash_ivec3, pcg_hash},
    hashmap::insert,
    hit::{Hit, Material},
    rand::rand_unit_vec3,
    ray::Ray,
    raymarch::voxel::{self, HALF_DIAG},
    sdf::{op_repetition, sd_box, sd_plane, sd_sphere},
};

pub mod camera;
mod hash;
mod hashmap;
pub mod hit;
mod noise;
mod rand;
pub mod ray;
mod raymarch;
pub mod sdf;

const STEPS: usize = 1024;
const MAX_DIST: f32 = 1024.;
const SAMPLES: usize = 15;
#[allow(unused)]
const EPSILON: f32 = 1e-2;
const VOXEL_SIZE: f32 = 1. / 8.;
const MAX_DEPTH: u32 = 3;
const FIXED_POINT_SCALE: f32 = 4096.;

#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub struct ShaderConstants {
    pub camera: Camera,
    pub frame: u32,
    pub surface_width: u32,
    pub surface_height: u32,
    pub voxels_capacity: u32,
}

type ScreenToVoxelImage = Image!(2D, format = r32ui, sampled = false);
type OutputImage = Image!(2D, format = rgba8, sampled = false);

#[spirv(compute(threads(8, 8, 1)))]
pub fn screen_to_voxel(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(descriptor_set = 0, binding = 0, uniform)] constants: &ShaderConstants,
    #[spirv(descriptor_set = 0, binding = 1)] screen_to_voxel: &ScreenToVoxelImage,
    #[spirv(descriptor_set = 0, binding = 2, storage_buffer)] voxels: &mut [u32],
    #[spirv(descriptor_set = 0, binding = 3, storage_buffer)] last_seen: &mut [u32],
    #[spirv(descriptor_set = 0, binding = 4, storage_buffer)] live_count: &mut [u32],
    #[spirv(descriptor_set = 0, binding = 5, storage_buffer)] miss_count: &mut [u32],
    #[spirv(descriptor_set = 0, binding = 6, storage_buffer)] live_list: &mut [u32],
    #[spirv(descriptor_set = 0, binding = 7, storage_buffer)] voxel_positions: &mut [Vec3A],
    #[spirv(descriptor_set = 0, binding = 8, storage_buffer)] voxel_colors: &mut [Vec4],
) {
    let ray = constants.view_ray(id);

    let sdf = world_sdf(constants);
    let Some(hit) = voxel::raymarch(&ray, sdf, STEPS, MAX_DIST, VOXEL_SIZE, false) else {
        unsafe { screen_to_voxel.write(id.truncate(), 0) }
        return;
    };

    let key = hash_ivec3(hit.idx);
    let check = hash_ivec3(hit.idx + IVec3::ONE);

    let Some((slot, newly_claimed)) = insert(
        voxels,
        last_seen,
        constants.frame,
        constants.voxels_capacity,
        key,
        check,
    ) else {
        unsafe {
            atomic_i_increment::<u32, { Scope::QueueFamily as u32 }, { Semantics::NONE.bits() }>(
                &mut miss_count[0],
            )
        };
        return;
    };

    // Record ptr from pixel to voxel
    unsafe { screen_to_voxel.write(id.truncate(), slot) }

    // TODO: If last_seen was updated, it's the first time claiming the voxel
    // Record the voxel as seen this frame
    let prev = unsafe {
        atomic_exchange::<u32, { Scope::QueueFamily as u32 }, { Semantics::NONE.bits() }>(
            &mut last_seen[slot as usize],
            constants.frame,
        )
    };

    if prev == constants.frame {
        return; // Voxel was already claimed this frame
    }

    // First time claiming a voxel, record in the live list
    let idx = unsafe {
        atomic_i_increment::<u32, { Scope::QueueFamily as u32 }, { Semantics::NONE.bits() }>(
            &mut live_count[3],
        )
    };

    if idx % 64 == 0 {
        // Increment the workgroup for every 64th idx, so that `shade_voxel` is run the correct number of times
        unsafe {
            atomic_i_increment::<u32, { Scope::QueueFamily as u32 }, { Semantics::NONE.bits() }>(
                &mut live_count[0],
            )
        };
    }

    if newly_claimed == 1 {
        voxel_colors[slot as usize] = Vec4::ZERO;
    }

    live_list[idx as usize] = slot;
    voxel_positions[slot as usize] = hit.pos.to_vec3a();
}

#[spirv(compute(threads(64, 1, 1)))]
pub fn shade_voxel(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(descriptor_set = 0, binding = 0, uniform)] constants: &ShaderConstants,
    #[spirv(descriptor_set = 0, binding = 1, storage_buffer)] live_count: &[u32],
    #[spirv(descriptor_set = 0, binding = 2, storage_buffer)] live_list: &[u32],
    #[spirv(descriptor_set = 0, binding = 3, storage_buffer)] voxel_positions: &[Vec3A],
    #[spirv(descriptor_set = 0, binding = 4, storage_buffer)] voxel_accumulator: &mut [[u32; 4]],
    #[spirv(descriptor_set = 0, binding = 5, storage_buffer)] voxel_colors: &[Vec4],
) {
    // Identify this voxel by its index in the live list
    let idx = id.x;
    let live_count = live_count[3];
    if idx >= live_count {
        return;
    }

    let mut seed = pcg_hash(constants.frame) ^ idx;

    // Compute the voxel's position and relative view direction
    let slot = live_list[idx as usize];
    let pos = voxel_positions[slot as usize].to_vec3();
    let view_dir = (pos - constants.camera.pos.to_vec3()).normalize();

    // Accumulate the voxel's color
    let mut color = Vec3::ZERO;
    for _ in 0..SAMPLES {
        color += voxel_color(constants, &mut seed, pos, view_dir);
    }

    color /= SAMPLES as f32;
    color *= FIXED_POINT_SCALE;

    // Accumulate the voxel's color in the voxel accumulator
    let color = color.round();
    unsafe {
        atomic_i_add::<u32, { Scope::QueueFamily as u32 }, { Semantics::NONE.bits() }>(
            &mut voxel_accumulator[slot as usize][0],
            color.x as u32,
        )
    };
    unsafe {
        atomic_i_add::<u32, { Scope::QueueFamily as u32 }, { Semantics::NONE.bits() }>(
            &mut voxel_accumulator[slot as usize][1],
            color.y as u32,
        )
    };
    unsafe {
        atomic_i_add::<u32, { Scope::QueueFamily as u32 }, { Semantics::NONE.bits() }>(
            &mut voxel_accumulator[slot as usize][2],
            color.z as u32,
        )
    };
    unsafe {
        atomic_i_increment::<u32, { Scope::QueueFamily as u32 }, { Semantics::NONE.bits() }>(
            &mut voxel_accumulator[slot as usize][3],
        )
    };
}

#[spirv(compute(threads(64, 1, 1)))]
pub fn resolve_voxel(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(descriptor_set = 0, binding = 0, storage_buffer)] live_count: &[u32],
    #[spirv(descriptor_set = 0, binding = 1, storage_buffer)] live_list: &[u32],
    #[spirv(descriptor_set = 0, binding = 2, storage_buffer)] voxel_accumulator: &[[u32; 4]],
    #[spirv(descriptor_set = 0, binding = 3, storage_buffer)] voxel_color: &mut [Vec4],
) {
    // Identify this voxel by its index in the live list
    let idx = id.x;
    let live_count = live_count[3];
    if idx >= live_count {
        return;
    }

    let slot = live_list[idx as usize];

    let r = voxel_accumulator[slot as usize][0] as f32;
    let g = voxel_accumulator[slot as usize][1] as f32;
    let b = voxel_accumulator[slot as usize][2] as f32;
    let count = voxel_accumulator[slot as usize][3] as f32;

    let color = if count > 0. {
        Vec3::new(r / count, g / count, b / count) / FIXED_POINT_SCALE
    } else {
        Vec3::ZERO
    };

    let old = voxel_color[slot as usize];
    let old_color = old.xyz();
    let n = old.w + 1.;

    let alpha = (1. / n).max(0.001);
    let new_color = mix(old_color, color, alpha);

    let new = Vec4::from((new_color, n));
    voxel_color[slot as usize] = new;
}

#[spirv(compute(threads(8, 8, 1)))]
pub fn render(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(descriptor_set = 0, binding = 0, uniform)] constants: &ShaderConstants,
    #[spirv(descriptor_set = 0, binding = 1)] screen_to_voxel: &ScreenToVoxelImage,
    #[spirv(descriptor_set = 0, binding = 2, storage_buffer)] voxel_colors: &[Vec4],
    #[spirv(descriptor_set = 0, binding = 3)] output: &OutputImage,
) {
    let slot = screen_to_voxel.read(id.truncate());

    let color = if slot == 0 {
        let ray = constants.view_ray(id);
        background_color(ray.dir())
    } else {
        voxel_colors[slot as usize].truncate()
    };

    let color = Vec4::from((color, 1.));
    unsafe { output.write(id.truncate(), color) };
}

/// Returns the color of the voxel at `pos` from the perspective of `dir`.
fn voxel_color(
    constants: &ShaderConstants,
    seed: &mut u32,
    mut pos: Vec3,
    mut incoming_dir: Vec3,
) -> Vec3 {
    // Prepare SDFs
    let sdf = world_sdf(constants);

    let mut throughput = Vec3::ONE;
    let mut radiance = Vec3::ZERO;

    for _ in 0..MAX_DEPTH {
        let normal = normal(pos, &sdf);

        let t = sdf(pos);
        let material = t.material;
        radiance += throughput * t.material.emission;

        let (dir, attenuation) = scatter(seed, incoming_dir, normal, material);
        throughput *= attenuation;

        let origin = pos + normal * (HALF_DIAG * VOXEL_SIZE - t.d + EPSILON);
        let ray = Ray::new(origin, dir);
        let Some(hit) = voxel::raymarch(&ray, &sdf, STEPS, MAX_DIST, VOXEL_SIZE, true) else {
            return radiance + throughput * background_color(dir);
        };

        pos = hit.pos;
        incoming_dir = dir;
    }

    return radiance;
}

/// Returns the world SDF
fn world_sdf(_: &ShaderConstants) -> impl Fn(Vec3) -> Hit {
    move |p| {
        let ground = sd_plane(p - vec3(0., -1., 0.), Vec3::Y).albedo(vec3(0.4, 0.4, 0.4));
        let roof = sd_plane(p - vec3(0., 5., 0.), Vec3::NEG_Y).albedo(vec3(0.8, 0.8, 0.8));

        let pillar = sd_box(
            op_repetition(p - vec3(4., 0., 4.), vec3(8., 0., 8.)),
            vec3(0.5, 5., 0.5),
        )
        .albedo(vec3(0.8, 0.8, 0.8));

        let light_r = sd_sphere(p - vec3(-2., 1., 5.), 0.5)
            .albedo(vec3(1., 1., 1.))
            .emission(30., 0., 0.);
        let light_g = sd_sphere(p - vec3(0., 1., 5.), 0.5)
            .albedo(vec3(1., 1., 1.))
            .emission(0., 30., 0.);
        let light_b = sd_sphere(p - vec3(2., 1., 5.), 0.5)
            .albedo(vec3(1., 1., 1.))
            .emission(0., 0., 30.);

        let light = light_r.union(light_b).union(light_g);

        ground.union(roof).union(pillar).union(light)
    }
}

fn normal(p: Vec3, sdf: impl Fn(Vec3) -> Hit) -> Vec3 {
    let k0 = Vec3::new(1.0, -1.0, -1.0);
    let k1 = Vec3::new(-1.0, -1.0, 1.0);
    let k2 = Vec3::new(-1.0, 1.0, -1.0);
    let k3 = Vec3::new(1.0, 1.0, 1.0);
    (k0 * sdf(p + k0 * EPSILON).d
        + k1 * sdf(p + k1 * EPSILON).d
        + k2 * sdf(p + k2 * EPSILON).d
        + k3 * sdf(p + k3 * EPSILON).d)
        .normalize()
}

/// Returns (direction, attenuation)
/// TODO: Seperate functions for diffuse and specular scattering
fn scatter(seed: &mut u32, _: Vec3, normal: Vec3, m: Material) -> (Vec3, Vec3) {
    // let v = dir_in.normalize();
    // let cos_i = Vec3::dot(-v, normal).clamp(0., 1.);

    // Fresnel, colored for metals
    // let f0 = mix(Vec3::splat(0.04), m.albedo, m.metallic);
    // let f = f0 + (1. - f0) * (1. - cos_i).pow(5.);

    // Lobe weights
    // let w_spec = f;
    // let w_diff = (1. - f) * (1. - m.metallic) * m.albedo;

    // Probability of choosing the specular lobe
    // let p_spec = avg3(w_spec) / (avg3(w_spec) + avg3(w_diff)).max(EPSILON);

    // Candidate directions
    // let rough = m.roughness * m.roughness;
    // let spec_dir = (v.reflect(normal) + rough * rand_unit_vec3(seed)).normalize();
    let diff_dir = (normal + rand_unit_vec3(seed)).normalize();
    (diff_dir, m.albedo)

    // let (mut dir, attenuation) = if rand_f32(seed) < p_spec {
    //     (spec_dir, w_spec / p_spec.max(EPSILON))
    // } else {
    //     (diff_dir, w_diff / (1. - p_spec).max(EPSILON))
    // };

    // Mirror reflections pointing into surface
    // let dn = dir.dot(normal);
    // dir -= 2.0 * dn.min(0.) * normal;

    // (dir, attenuation)
}

fn background_color(dir: Vec3) -> Vec3 {
    Vec3::ZERO
}

fn mix(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a * (1. - t) + b * t
}

impl ShaderConstants {
    pub fn view_ray(&self, id: UVec3) -> Ray {
        let px = id.truncate().as_vec2() + 0.5;
        let w = self.surface_width as f32;
        let h = self.surface_height as f32;
        let uv = vec2(px.x / w, 1. - px.y / h);

        self.camera.view_ray(uv)
    }
}

const _: () = assert!(core::mem::size_of::<ShaderConstants>() % 16 == 0);
