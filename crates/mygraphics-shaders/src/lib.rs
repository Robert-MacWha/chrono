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
    // let t = raymarch(&ray, &sdf);
    let t = voxel_raymarch(&ray, &sdf);

    let color = if t == -1. {
        background_color(&ray.dir())
    } else {
        sdf.sdf_color(&ray.at(t))
    };
    *output = Vec4::from((color, 1.));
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

fn voxel_raymarch(ray: &Ray, sdf: &impl SDF) -> f32 {
    let center_offset = Vec3::splat(VOXEL_SIZE) / 2.;

    let step = Vec3::splat(VOXEL_SIZE).copysign(ray.dir());
    let delta = VOXEL_SIZE / ray.dir().abs();

    let mut pos = (ray.pos() * VOXEL_SIZE).floor() / VOXEL_SIZE;
    let mut tmax = (pos - ray.pos() + step.max(Vec3::ZERO)) / ray.dir();

    let mut axis = 0;
    for _ in 0..STEPS {
        // Check for hit at current pos
        let res = sdf.sdf_distance(&(pos + center_offset));
        if res < EPSILON {
            // Can't just use `tmax[axis] - delta[axis]` because
            // it requires `OpPhi` which isn't available in WGSL
            let t = match axis {
                0 => tmax.x - delta.x,
                1 => tmax.y - delta.y,
                _ => tmax.z - delta.z,
            };
            return t;
        }

        // Step to next axis where tmax is smallest
        if tmax.x < tmax.y {
            if tmax.x < tmax.z {
                axis = 0;
                pos.x += step.x;
                tmax.x += delta.x;
            } else {
                axis = 2;
                pos.z += step.z;
                tmax.z += delta.z;
            }
        } else {
            if tmax.y < tmax.z {
                axis = 1;
                pos.y += step.y;
                tmax.y += delta.y;
            } else {
                axis = 2;
                pos.z += step.z;
                tmax.z += delta.z;
            }
        }
    }

    return -1.;
}

fn world_sdf(time: f32) -> impl SDF {
    let ground = Plane::new(vec3(0., -1., 0.), vec3(0., 1., 0.)).color(vec3(0., 1., 0.));
    let sphere = Sphere::new(vec3(time.cos(), time.sin(), 4.), 1.).color(vec3(1., 0., 0.));
    let b = Box::new(vec3(2., 0., 3.5), vec3(0.5, 1., 0.5)).color(vec3(0., 0., 1.));

    ground.smooth_union(b, 0.2).smooth_union(sphere, 0.2)
}

fn background_color(dir: &Vec3) -> Vec3 {
    let a = (dir.y + 1.) * 0.5;
    vec3(1., 1., 1.) * (1. - a) + vec3(0.5, 0.7, 1.) * a
}

const _: () = assert!(core::mem::size_of::<ShaderConstants>() % 16 == 0);
