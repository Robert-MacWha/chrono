#![no_std]

use bytemuck::{Pod, Zeroable};
use glam::{IVec3, UVec3, UVec4, Vec2, Vec3, Vec4, uvec3, vec2, vec3};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::{Image, num_traits::Pow, spirv};

use crate::{
    camera::Camera,
    hit::Hit,
    ray::Ray,
    sdf::{sd_plane, sd_sphere},
};

pub mod camera;
pub mod hit;
pub mod ray;
pub mod sdf;

const STEPS: usize = 256;
const MAX_DISTANCE: f32 = 1024.;
const EPSILON: f32 = 1e-4;
const VOXEL_SIZE: f32 = 0.1;
const HALF_DIAG: f32 = 0.866025404; // sqrt(3) / 2 * VOXEL_SIZE

#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub struct ShaderConstants {
    pub camera: Camera,
    pub surface_width: u32,
    pub surface_height: u32,
    pub time: f32,
    pub _pad0: f32,
}

#[allow(unused)]
pub struct HitInfo {
    steps: usize,
    dist: f32,
}

type SdfImage = Image!(3D, format = r32ui, sampled = false);

#[spirv(compute(threads(4, 4, 4)))]
pub fn prepare_sdf(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(descriptor_set = 0, binding = 0, uniform)] constants: &ShaderConstants,
    #[spirv(descriptor_set = 0, binding = 1)] sdf: &SdfImage,
) {
    // TODO: Center me on zero-zero
    let p = (id.as_vec3() + 0.5) * VOXEL_SIZE;
    let sdf_fn = world_sdf(constants.time);
    let mut hit = sdf_fn(p);
    hit.d /= VOXEL_SIZE;
    unsafe { sdf.write(id, hit.packed()) };
}

#[spirv(compute(threads(8, 8, 1)))]
pub fn render(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(descriptor_set = 0, binding = 0, uniform)] constants: &ShaderConstants,
    #[spirv(descriptor_set = 0, binding = 1)] sdf: &SdfImage,
    #[spirv(descriptor_set = 0, binding = 2)] output: &Image!(2D, format = rgba8, sampled = false),
) {
    let px = id.truncate().as_vec2() + 0.5;
    let w = constants.surface_width as f32;
    let h = constants.surface_height as f32;
    let uv = vec2(px.x / w, 1. - px.y / h);

    let ray = constants.camera.view_ray(uv);

    let t = voxel_raymarch(&ray, sdf, Vec3::ZERO, 128.);
    let color = match t {
        Some((hit, info)) => {
            hit.color
            // Vec3::splat(info.steps as f32 / STEPS as f32)
        }
        None => background_color(&ray.dir()),
    };

    let color = Vec4::from((color, 1.));
    unsafe { output.write(id.truncate(), color) };
}

fn world_sdf(time: f32) -> impl Fn(Vec3) -> Hit {
    move |p| {
        let ground = sd_plane(p - vec3(0., 0.1, 0.), Vec3::Y).color(vec3(0., 1., 0.));
        let ball = sd_sphere(p - vec3(time.sin(), 1., 2.), 1.).color(vec3(0., 0., 1.));
        ground.smooth_union(ball, 0.1)
    }
}

fn voxel_raymarch(
    ray: &Ray,
    sdf: &SdfImage,
    sdf_pos: Vec3,
    sdf_size: f32,
) -> Option<(Hit, HitInfo)> {
    let o = ray.pos() / VOXEL_SIZE;
    let dir = ray.dir();
    let step = Vec3::ONE.copysign(dir);
    let delta = dir.recip().abs();

    let Some((t_enter, t_exit)) = ray_box(o, dir, sdf_pos, sdf_pos + sdf_size) else {
        return None;
    };

    let mut t = t_enter + EPSILON;
    let (mut idx, mut tmax) = seed(o, dir, step, t);
    for i in 0..STEPS {
        if t >= t_exit - EPSILON {
            break;
        }

        if idx.max_element() as f32 >= sdf_size {
            break;
        }

        // Check for hit at current pos
        let res = Hit::unpack(sdf.read(idx.as_uvec3()));
        if res.d == 0. {
            let _ = t;
            return Some((res, HitInfo { steps: i, dist: t }));
        }

        // Skip voxels known to be empty
        let safe = res.d - HALF_DIAG;
        if t + safe > tmax.min_element() {
            t += safe;
            (idx, tmax) = seed(o, dir, step, t);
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

/// Returns (t_enter, t_exit) or None if the ray misses the box.
fn ray_box(o: Vec3, dir: Vec3, box_min: Vec3, box_max: Vec3) -> Option<(f32, f32)> {
    let inv = dir.recip();
    let t0 = (box_min - o) * inv;
    let t1 = (box_max - o) * inv;

    let t_near = t0.min(t1);
    let t_far = t0.max(t1);

    let t_enter = t_near.max_element().max(0.);
    let t_exit = t_far.min_element();

    if t_enter > t_exit {
        return None;
    }
    Some((t_enter, t_exit))
}

fn seed(o: Vec3, dir: Vec3, step: Vec3, t: f32) -> (IVec3, Vec3) {
    let idx = (o + dir * t).floor();
    let next_boundary = idx + step.max(Vec3::ZERO);
    let tmax = (next_boundary - o) / dir;
    (idx.as_ivec3(), tmax)
}

fn background_color(dir: &Vec3) -> Vec3 {
    let a = (dir.y + 1.) * 0.5;
    vec3(1., 1., 1.) * (1. - a) + vec3(0.5, 0.7, 1.) * a
}

const _: () = assert!(core::mem::size_of::<ShaderConstants>() % 16 == 0);
