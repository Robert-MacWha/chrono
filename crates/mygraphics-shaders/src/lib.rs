#![no_std]

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3, Vec4, vec2, vec3};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::spirv;

use crate::{r#box::Box, camera::Camera, plane::Plane, ray::Ray, sdf::SDF, sphere::Sphere};

pub mod r#box;
pub mod camera;
pub mod plane;
pub mod ray;
pub mod sdf;
pub mod sphere;

const STEPS: usize = 1024;
const EPSILON: f32 = 0.001;
const VOXEL_SIZE: f32 = 0.1;
const DIAG: f32 = 1.73205080757 * VOXEL_SIZE; // sqrt(3) * VOXEL_SIZE

#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub struct ShaderConstants {
    pub camera: Camera,
    pub time: f32,
    pub _pad: [f32; 3],
}

#[spirv(vertex)]
pub fn main_vs(
    #[spirv(vertex_index)] vert_id: i32,
    #[spirv(position)] vtx_pos: &mut Vec4,
    vtx_uv: &mut Vec2,
) {
    let p = vec2(((vert_id << 1) & 2) as f32, (vert_id & 2) as f32);
    *vtx_uv = p;
    *vtx_pos = Vec4::from((p * 2. - 1., 0.0, 1.0));
}

#[spirv(fragment)]
pub fn main_fs(
    #[spirv(descriptor_set = 0, binding = 0, storage_buffer)] constants: &ShaderConstants,
    vtx_uv: Vec2,
    output: &mut Vec4,
) {
    let ray = constants.camera.view_ray(vtx_uv);
    let sdf = world_sdf(constants.time);
    let t = voxel_raymarch(&ray, &sdf);

    let color = match t {
        Some((hit, steps)) => {
            // sdf.sdf_color(&hit)
            Vec3::splat(steps as f32 / STEPS as f32)
        }
        None => background_color(&ray.dir()),
    };
    *output = Vec4::from((color, 1.));
}

fn world_sdf(time: f32) -> impl SDF {
    let ground = Plane::new(vec3(0., -1., 0.), vec3(0., 1., 0.)).color(vec3(0., 1., 0.));
    let sphere = Sphere::new(vec3(time.cos(), time.sin(), 4.), 1.).color(vec3(1., 0., 0.));
    let b = Box::new(vec3(2., 0., 3.5), vec3(0.5, 1., 0.5)).color(vec3(0., 0., 1.));

    sphere
        .smooth_union(b, 0.2)
        .repeat_z(4.)
        .smooth_union(ground, 0.2)
}

fn raymarch(ray: &Ray, sdf: &impl SDF) -> f32 {
    let mut t = 0.;

    for _ in 0..STEPS {
        let res = sdf.sdf_distance(&ray.at(t));
        if res < EPSILON {
            return t;
        }
        t += res;
    }

    return -1.;
}

fn voxel_raymarch(ray: &Ray, sdf: &impl SDF) -> Option<(Vec3, usize)> {
    let center_offset = Vec3::splat(VOXEL_SIZE) / 2.;
    let step = Vec3::splat(VOXEL_SIZE).copysign(ray.dir());
    let delta = VOXEL_SIZE / ray.dir().abs();

    let (mut pos, mut tmax) = voxel_at(ray, 0., step);
    let mut t = 0.;

    for i in 0..STEPS {
        // Check for hit at current pos
        let res = sdf.sdf_distance(&(pos + center_offset));
        if res < EPSILON {
            let _ = t;
            return Some((pos + center_offset, i));
        }

        // Skip voxels known to be empty
        let skip = res - EPSILON - DIAG;
        if skip > VOXEL_SIZE {
            t = tmax.min_element() + skip;
            (pos, tmax) = voxel_at(ray, t, step);
            continue;
        }

        // DDA: Step to next axis where tmax is smallest
        if tmax.x < tmax.y && tmax.x < tmax.z {
            t = tmax.x;
            pos.x += step.x;
            tmax.x += delta.x;
        } else if tmax.y < tmax.z {
            t = tmax.y;
            pos.y += step.y;
            tmax.y += delta.y;
        } else {
            t = tmax.z;
            pos.z += step.z;
            tmax.z += delta.z;
        }
    }

    return None;
}

fn voxel_at(ray: &Ray, t: f32, step: Vec3) -> (Vec3, Vec3) {
    let pos = (ray.at(t) / VOXEL_SIZE).floor() * VOXEL_SIZE;
    let tmax = (pos - ray.pos() + step.max(Vec3::ZERO)) / ray.dir();
    (pos, tmax)
}

fn background_color(dir: &Vec3) -> Vec3 {
    let a = (dir.y + 1.) * 0.5;
    vec3(1., 1., 1.) * (1. - a) + vec3(0.5, 0.7, 1.) * a
}

const _: () = assert!(core::mem::size_of::<ShaderConstants>() % 16 == 0);
