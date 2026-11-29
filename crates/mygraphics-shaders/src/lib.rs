#![no_std]

use bytemuck::{Pod, Zeroable};
use glam::{Quat, UVec3, Vec3, Vec4, vec2, vec3};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::{Image, spirv};

use crate::{
    camera::Camera,
    hit::Hit,
    raymarch::voxel,
    sdf::{op_repetition, op_rotation, sd_box, sd_plane, sd_sphere, sd_torus},
};

pub mod camera;
pub mod hit;
pub mod ray;
mod raymarch;
pub mod sdf;

const STEPS: usize = 1024;
const MAX_DIST: f32 = 4096.;
const EPSILON: f32 = 1e-4;
const VOXEL_SIZE: f32 = 1. / 8.;

#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub struct ShaderConstants {
    pub camera: Camera,
    pub time: f32,
    pub surface_width: u32,
    pub surface_height: u32,
    pub _pad0: u32,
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

    let hit_sdf = world_sdf(constants.time);
    let dist_sdf = |p: Vec3| hit_sdf(p).d;

    let t = voxel::raymarch(&ray, dist_sdf, STEPS, MAX_DIST, VOXEL_SIZE);
    let color = match t {
        None => background_color(&ray.dir()),
        Some(info) => {
            hit_sdf(info.pos).color
            // Vec3::splat(info.steps as f32 / STEPS as f32)
            // (info.pos % 25.).floor() / 25.
            // Vec3::splat(0.)
        }
    };

    let color = Vec4::from((color, 1.));
    unsafe { output.write(id.truncate(), color) };
}

fn world_sdf(time: f32) -> impl Fn(Vec3) -> Hit {
    move |p| {
        let ground = sd_plane(p - vec3(0., 0.1, 0.), Vec3::Y).color(vec3(0., 1., 0.));

        let ball = sd_sphere(p - vec3(time.sin() + 2., time.cos(), 3.), 1.).color(vec3(0., 0., 1.));
        let torus = sd_torus(
            op_rotation(
                p - vec3(-2., 1., 3.),
                Quat::from_rotation_x(90f32.to_radians()),
            ),
            vec2(1., 0.5),
        )
        .color(vec3(1., 0., 0.));

        ground.smooth_union(ball, 0.1).smooth_union(torus, 0.1)
    }
}

fn background_color(dir: &Vec3) -> Vec3 {
    let a = (dir.y + 1.) * 0.5;
    vec3(1., 1., 1.) * (1. - a) + vec3(0.5, 0.7, 1.) * a
}

const _: () = assert!(core::mem::size_of::<ShaderConstants>() % 16 == 0);
