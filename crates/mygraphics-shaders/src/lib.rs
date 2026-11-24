#![no_std]

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3, Vec4, vec2, vec3};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::spirv;

use crate::{camera::Camera, ray::Ray, sphere::Sphere};

pub mod camera;
pub mod ray;
pub mod sphere;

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

    let color = world_color(constants.time, &ray);
    *output = Vec4::from((color, 1.));
}

fn world_color(time: f32, ray: &Ray) -> Vec3 {
    let y = time.sin();
    let sphere = Sphere::new(vec3(0., y, 4.), 1.);
    if sphere.hit(&ray) {
        return vec3(1., 0., 0.);
    }

    return world_background_color(&ray.dir);
}

fn world_background_color(dir: &Vec3) -> Vec3 {
    let a = (dir.y + 1.) * 0.5;
    vec3(1., 1., 1.) * (1. - a) + vec3(0.5, 0.7, 1.) * a
}

const _: () = assert!(core::mem::size_of::<ShaderConstants>() % 16 == 0);
