#![no_std]

use bytemuck::{Pod, Zeroable};
use glam::{IVec3, UVec3, Vec3, Vec3Swizzles, Vec4, vec2, vec3};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::{Image, spirv};

use crate::{
    camera::Camera,
    hit::Hit,
    ray::Ray,
    sdf::{op_repetition, sd_plane, sd_sphere},
};

pub mod camera;
pub mod hit;
pub mod ray;
pub mod sdf;

const STEPS: usize = 1024;
const MAX_DIST: f32 = 4096.;
const EPSILON: f32 = 1e-4;
const VOXEL_SIZE: f32 = 1. / 8.;
const HALF_DIAG: f32 = 0.866025404; // sqrt(3) / 2

#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub struct ShaderConstants {
    pub camera: Camera,
    pub time: f32,
    pub surface_width: u32,
    pub surface_height: u32,
    pub _pad0: u32,
}

#[allow(unused)]
pub struct HitInfo {
    steps: usize,
    dist: f32,
    pos: Vec3,
}

type OutputImage = Image!(2D, format = rgba8, sampled = false);

#[spirv(compute(threads(8, 8, 1)))]
pub fn render(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(descriptor_set = 0, binding = 0, uniform)] constants: &ShaderConstants,
    #[spirv(descriptor_set = 0, binding = 1)] output: &OutputImage,
) {
    let px = id.truncate().as_vec2() + 0.5;
    let w = constants.surface_width as f32;
    let h = constants.surface_height as f32;
    let uv = vec2(px.x / w, 1. - px.y / h);

    let ray = constants.camera.view_ray(uv);

    let sdf = world_sdf(0.);
    let sdf = |p: Vec3| sdf(p).d;
    let t = voxel_raymarch(&ray, sdf);
    let color = match t {
        None => background_color(&ray.dir()),
        Some(info) => {
            // Vec3::splat(info.steps as f32 / STEPS as f32)
            (info.pos % 25.).floor() / 25.
            // Vec3::splat(0.)
        }
    };

    let color = Vec4::from((color, 1.));
    unsafe { output.write(id.truncate(), color) };
}

fn world_sdf(time: f32) -> impl Fn(Vec3) -> Hit {
    move |p| {
        let ground = sd_plane(p - vec3(0., 0.1, 0.), Vec3::Y).color(vec3(0., 1., 0.));
        let ball = sd_sphere(
            op_repetition(p - vec3(time.sin(), time.cos(), 3.), vec3(5., 5., 5.)),
            1.,
        )
        .color(vec3(0., 0., 1.));
        ground.smooth_union(ball, 0.1)
    }
}

fn raymarch(ray: &Ray, sdf: impl Fn(Vec3) -> f32) -> Option<HitInfo> {
    let mut t = 0.;
    for i in 0..STEPS {
        if t >= MAX_DIST / VOXEL_SIZE {
            break;
        }

        let pos = ray.at(t);
        let d = sdf(pos);
        if d <= EPSILON * t {
            return Some(HitInfo {
                steps: i,
                dist: t,
                pos,
            });
        }

        t += d;
    }

    return None;
}

fn voxel_raymarch(ray: &Ray, sdf: impl Fn(Vec3) -> f32) -> Option<HitInfo> {
    // Translate ray to voxel space
    let o = ray.pos() / VOXEL_SIZE;
    let dir = ray.dir();
    let step = Vec3::ONE.copysign(dir);
    let dir_inv = dir.recip();
    let delta = dir_inv.abs();

    let mut t = 0.;
    let (mut idx, mut tmax) = seed(o, dir, dir_inv, step, t);
    for i in 0..STEPS {
        if t >= MAX_DIST / VOXEL_SIZE {
            break;
        }

        // Check for hit at current pos
        let pos = (idx.as_vec3() + 0.5) * VOXEL_SIZE;
        let d = sdf(pos) / VOXEL_SIZE;
        if d <= HALF_DIAG {
            return Some(HitInfo {
                steps: i,
                dist: t * VOXEL_SIZE,
                pos,
            });
        }

        // Skip voxels known to be empty
        let safe = d - (3. * HALF_DIAG);
        if t + safe > tmax.min_element() {
            t += safe;
            (idx, tmax) = seed(o, dir, dir_inv, step, t);
            continue;
        }

        // Normal DDA step
        if tmax.x < tmax.y && tmax.x < tmax.z {
            t = tmax.x;
            idx.x += step.x as i32;
            tmax.x += delta.x;
        } else if tmax.y < tmax.z {
            t = tmax.y;
            idx.y += step.y as i32;
            tmax.y += delta.y;
        } else {
            t = tmax.z;
            idx.z += step.z as i32;
            tmax.z += delta.z;
        }
    }

    return None;
}

fn seed(o: Vec3, dir: Vec3, dir_inv: Vec3, step: Vec3, t: f32) -> (IVec3, Vec3) {
    let idx = (o + dir * t).floor();
    let next_boundary = idx + step.max(Vec3::ZERO);
    let tmax = (next_boundary - o) * dir_inv;
    (idx.as_ivec3(), tmax)
}

fn background_color(dir: &Vec3) -> Vec3 {
    let a = (dir.y + 1.) * 0.5;
    vec3(1., 1., 1.) * (1. - a) + vec3(0.5, 0.7, 1.) * a
}

const _: () = assert!(core::mem::size_of::<ShaderConstants>() % 16 == 0);
