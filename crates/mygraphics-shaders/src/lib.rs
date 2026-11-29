#![no_std]

use bytemuck::{Pod, Zeroable};
use glam::{Quat, UVec3, Vec2, Vec3, Vec4, vec2, vec3};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::{Image, num_traits::Pow, spirv};

use crate::{
    camera::Camera,
    hit::Hit,
    rand::{rand_f32, rand_unit_on_hemisphere, rand_vec2},
    ray::Ray,
    raymarch::{smooth, voxel},
    sdf::{op_rotation, sd_plane, sd_sphere, sd_torus},
};

pub mod camera;
pub mod hit;
mod rand;
pub mod ray;
mod raymarch;
pub mod sdf;

const STEPS: usize = 512;
const MAX_DIST: f32 = 128.;
#[allow(unused)]
const EPSILON: f32 = 1e-2;
const VOXEL_SIZE: f32 = 1. / 8.;
const MAX_DEPTH: u32 = 4;

#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub struct ShaderConstants {
    pub camera: Camera,
    pub time: f32,
    pub frame: u32,
    pub surface_width: u32,
    pub surface_height: u32,
}

type AccumulationImage = Image!(2D, format = rgba32f, sampled = false);
type OutputImage = Image!(2D, format = rgba8, sampled = false);

#[spirv(compute(threads(8, 8, 1)))]
pub fn render(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(descriptor_set = 0, binding = 0, uniform)] constants: &ShaderConstants,
    #[spirv(descriptor_set = 0, binding = 1)] accumulator: &AccumulationImage,
    #[spirv(descriptor_set = 0, binding = 2)] output: &OutputImage,
) {
    let mut seed = constants.time.to_bits();
    seed = rand_f32(&mut seed).to_bits() + id.x;
    seed = rand_f32(&mut seed).to_bits() + id.y;

    // Prepare view ray
    let px = id.truncate().as_vec2() + 0.5;
    let w = constants.surface_width as f32;
    let h = constants.surface_height as f32;
    let uv = vec2(px.x / w, 1. - px.y / h);

    let ray = constants.camera.view_ray(uv);

    // Cast primary view ray
    let color = Vec4::from((ray_color(constants, &mut seed, &ray), 1.));

    // Accumulate color
    let prev = accumulator.read(id.truncate());
    let new = prev + (color - prev) / (constants.frame as f32);
    unsafe { accumulator.write(id.truncate(), new) }
    unsafe { output.write(id.truncate(), new) };
}

/// Returns the colour for a given ray
fn ray_color(constants: &ShaderConstants, seed: &mut u32, ray: &Ray) -> Vec3 {
    let mut ray = ray.clone();

    // Prepare SDFs
    let hit_sdf = world_sdf();
    let dist_sdf = |p: Vec3| hit_sdf(p).d;

    // Cast initial view ray
    let Some(hit) = smooth::raymarch(&ray, dist_sdf, STEPS, MAX_DIST, EPSILON) else {
        return background_color(ray.dir());
    };

    let surface_color = hit_sdf(hit.pos).color;
    let surface_normal = normal(hit.pos, dist_sdf);

    // Calculate GI ray
    ray = Ray::new(
        hit.pos + surface_normal * EPSILON,
        rand_unit_on_hemisphere(seed, surface_normal),
    );

    // Cast GI ray
    let mut color = surface_color;
    for _ in 1..MAX_DEPTH + 1 {
        let Some(hit) = smooth::raymarch(&ray, dist_sdf, STEPS, MAX_DIST, EPSILON) else {
            color *= background_color(ray.dir());
            return color;
        };

        color *= hit_sdf(hit.pos).color;

        let surface_normal = normal(hit.pos, dist_sdf);
        ray = Ray::new(
            hit.pos + surface_normal * EPSILON,
            rand_unit_on_hemisphere(seed, surface_normal),
        );
    }

    return Vec3::ZERO;
}

/// Returns the world SDF
fn world_sdf() -> impl Fn(Vec3) -> Hit {
    move |p| {
        let ground = sd_plane(p - vec3(0., 0.1, 0.), Vec3::Y).color(vec3(0., 0.8, 0.));

        let ball = sd_sphere(p - vec3(0.5, 1., 3.), 1.).color(vec3(0.8, 0.8, 0.8));
        let torus = sd_torus(
            op_rotation(
                p - vec3(-2., 1., 3.),
                Quat::from_rotation_x(90f32.to_radians()),
            ),
            vec2(1., 0.5),
        )
        .color(vec3(0.8, 0., 0.));

        ground.union(ball).union(torus)
    }
}

fn normal(p: Vec3, sdf: impl Fn(Vec3) -> f32) -> Vec3 {
    const E: f32 = 0.001;
    let k0 = Vec3::new(1.0, -1.0, -1.0);
    let k1 = Vec3::new(-1.0, -1.0, 1.0);
    let k2 = Vec3::new(-1.0, 1.0, -1.0);
    let k3 = Vec3::new(1.0, 1.0, 1.0);
    (k0 * sdf(p + k0 * E) + k1 * sdf(p + k1 * E) + k2 * sdf(p + k2 * E) + k3 * sdf(p + k3 * E))
        .normalize()
}

fn background_color(dir: Vec3) -> Vec3 {
    let a = (dir.y + 1.) * 0.5;
    vec3(1., 1., 1.) * (1. - a) + vec3(0.5, 0.7, 1.) * a
}

const _: () = assert!(core::mem::size_of::<ShaderConstants>() % 16 == 0);
