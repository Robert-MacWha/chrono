#![no_std]

use bytemuck::{Pod, Zeroable};
use glam::{UVec3, UVec4, Vec2, Vec3, Vec4, uvec3, vec2, vec3};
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
const EPSILON: f32 = 0.001;
const VOXEL_SIZE: f32 = 0.05;
const LOD_DIST: f32 = 10.;
const DIAG: f32 = 1.73205080757 * VOXEL_SIZE; // sqrt(3) * VOXEL_SIZE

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
    k: f32,
}

type SdfImage = Image!(3D, format = r32ui, sampled = false);

#[spirv(compute(threads(4, 4, 4)))]
pub fn prepare_sdf(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(descriptor_set = 0, binding = 0, uniform)] constants: &ShaderConstants,
    #[spirv(descriptor_set = 0, binding = 1)] sdf: &SdfImage,
) {
    // TODO: Center me on zero-zero
    let p = id.as_vec3() * VOXEL_SIZE;
    let sdf_fn = world_sdf(constants.time);
    let hit = sdf_fn(p);
    unsafe { sdf.write(id, hit.packed()) };
}

#[spirv(compute(threads(8, 8, 1)))]
pub fn render(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(descriptor_set = 0, binding = 0, uniform)] constants: &ShaderConstants,
    #[spirv(descriptor_set = 0, binding = 1)] sdf: &SdfImage,
    #[spirv(descriptor_set = 0, binding = 2)] output: &Image!(2D, format = rgba8, sampled = false),
) {
    let uv = id.as_vec3().truncate()
        / vec2(
            constants.surface_width as f32,
            constants.surface_height as f32,
        );
    let ray = constants.camera.view_ray(uv);

    // let texel = sdf.read(uvec3(id.x, id.y, 1));
    // let hit = Hit::unpack(texel);
    // let d = hit.d / 8.;
    // let color = hit.color;
    let color = Vec4::from((ray.dir(), 1.));
    unsafe { output.write(id.truncate(), color) };
}

// #[spirv(fragment)]
// pub fn main_fs(
//     #[spirv(descriptor_set = 0, binding = 0, storage_buffer)] constants: &ShaderConstants,
//     vtx_uv: Vec2,
//     output: &mut Vec4,
// ) {
//     let ray = constants.camera.view_ray(vtx_uv);
//     let sdf = world_sdf(constants.time);
//     let t = voxel_raymarch(&ray, &sdf);

//     let color = match t {
//         Some((hit, info)) => {
//             hit.color
//             // Vec3::splat(info.steps as f32 / STEPS as f32)
//             // Vec3::splat(info.k / 32.)
//             // vec3(info.k / 16., info.steps as f32 / STEPS as f32, 0.)
//         }
//         None => background_color(&ray.dir()),
//     };
//     *output = Vec4::from((color, 1.));
// }

fn world_sdf(time: f32) -> impl Fn(Vec3) -> Hit {
    move |p| {
        let ground = sd_plane(p, Vec3::Y).color(vec3(0., 1., 0.));
        let ball = sd_sphere(p - vec3(time.sin(), 1., 2.), 1.).color(vec3(0., 0., 1.));
        ground.smooth_union(ball, 0.1)
    }
}

fn voxel_raymarch(ray: &Ray, sdf: &SdfImage) -> Option<(Hit, HitInfo)> {
    let (mut center_offset, mut step, mut delta) = fun_name(ray, VOXEL_SIZE);

    let (mut pos, mut tmax) = voxel_at(ray, 0., VOXEL_SIZE, step);
    let mut t = 0.;
    let mut k = 1.;

    for i in 0..STEPS {
        if t > MAX_DISTANCE {
            break;
        }

        // let new_k = 2f32.pow(f32::max(t / LOD_DIST, 1.).log2().floor());
        // if new_k != k {
        //     k = new_k;

        //     (center_offset, step, delta) = fun_name(ray, VOXEL_SIZE * k);
        //     (pos, tmax) = voxel_at(ray, t + EPSILON, VOXEL_SIZE * k, step);
        // }

        // Check for hit at current pos
        // let res = sdf(pos + center_offset);
        let res = Hit::unpack(sdf.read())
        if res.d < EPSILON {
            let _ = t;
            return Some((
                res,
                HitInfo {
                    steps: i,
                    dist: t,
                    k,
                },
            ));
        }

        // Skip voxels known to be empty
        let skip = res.d - EPSILON - DIAG;
        if skip > VOXEL_SIZE * k {
            t = tmax.min_element() + skip;
            (pos, tmax) = voxel_at(ray, t, VOXEL_SIZE, step);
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

fn fun_name(ray: &Ray, voxel_size: f32) -> (Vec3, Vec3, Vec3) {
    let center_offset = Vec3::splat(voxel_size) / 2.;
    let step = Vec3::splat(voxel_size).copysign(ray.dir());
    let delta = voxel_size / ray.dir().abs();

    (center_offset, step, delta)
}

fn voxel_at(ray: &Ray, t: f32, voxel_size: f32, step: Vec3) -> (Vec3, Vec3) {
    let pos = (ray.at(t) / voxel_size).floor() * voxel_size;
    (pos, voxel_tmax(ray, pos, step))
}

fn voxel_tmax(ray: &Ray, pos: Vec3, step: Vec3) -> Vec3 {
    (pos - ray.pos() + step.max(Vec3::ZERO)) / ray.dir()
}

fn background_color(dir: &Vec3) -> Vec3 {
    let a = (dir.y + 1.) * 0.5;
    vec3(1., 1., 1.) * (1. - a) + vec3(0.5, 0.7, 1.) * a
}

const _: () = assert!(core::mem::size_of::<ShaderConstants>() % 16 == 0);
