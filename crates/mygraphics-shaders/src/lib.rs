#![no_std]

use bytemuck::{Pod, Zeroable};
use glam::{IVec3, UVec3, Vec3, Vec4, vec2, vec3};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::{Image, Sampler, spirv};

use crate::{
    camera::Camera,
    grid::Grid,
    hit::Hit,
    ray::Ray,
    sdf::{op_repetition, sd_plane, sd_sphere},
};

pub mod camera;
mod grid;
pub mod hit;
pub mod ray;
pub mod sdf;

const STEPS: usize = 512;
const EPSILON: f32 = 1e-4;
const VOXEL_SIZE: f32 = 0.4;
const K: f32 = 2.;
const HALF_DIAG: f32 = 0.866025404 * VOXEL_SIZE; // sqrt(3) / 2

#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub struct ShaderConstants {
    pub camera: Camera,
    pub time: f32,
    pub sdf_size: u32,
    pub surface_width: u32,
    pub surface_height: u32,
}

#[allow(unused)]
pub struct HitInfo {
    steps: usize,
    dist: f32,
    pos: Vec3,
}

type BakedDistImage = Image!(3D, format = r16f, sampled = false);
type BakedColorImage = Image!(3D, format = rgba8, sampled = false);
type OutputImage = Image!(2D, format = rgba8, sampled = false);

type BakedDistTex = Image!(3D, format = r16f, sampled);
type BakedColorTex = Image!(3D, format = rgba8, sampled);

#[spirv(compute(threads(4, 4, 4)))]
pub fn bake_sdf(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(descriptor_set = 0, binding = 0, uniform)] constants: &ShaderConstants,
    #[spirv(descriptor_set = 0, binding = 1)] baked_dist: &BakedDistImage,
    #[spirv(descriptor_set = 0, binding = 2)] baked_color: &BakedColorImage,
) {
    let grid = Grid::new(constants.sdf_size as f32, VOXEL_SIZE);

    // Translate position into voxel space
    let p = grid.to_world(id.as_vec3() + 0.5);
    let sdf_fn = world_sdf(constants.time);
    let hit = sdf_fn(p);

    let dist = hit.d;
    let color = Vec4::from((hit.color, 1.));
    unsafe { baked_dist.write(id, dist) }
    unsafe { baked_color.write(id, color) }
}

#[spirv(compute(threads(8, 8, 1)))]
pub fn render(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(descriptor_set = 0, binding = 0, uniform)] constants: &ShaderConstants,
    #[spirv(descriptor_set = 0, binding = 1)] dist: &BakedDistTex,
    #[spirv(descriptor_set = 0, binding = 2)] color: &BakedColorTex,
    #[spirv(descriptor_set = 0, binding = 3)] sampler: &Sampler,
    #[spirv(descriptor_set = 0, binding = 4)] output: &OutputImage,
) {
    let grid = Grid::new(constants.sdf_size as f32 * K, VOXEL_SIZE / K);
    // let grid = Grid::new(constants.sdf_size as f32, VOXEL_SIZE);

    let px = id.truncate().as_vec2() + 0.5;
    let w = constants.surface_width as f32;
    let h = constants.surface_height as f32;
    let uv = vec2(px.x / w, 1. - px.y / h);

    let ray = constants.camera.view_ray(uv);

    // let t = raymarch(&ray, dist, sampler, &grid);
    let t = voxel_raymarch(&ray, dist, sampler, &grid);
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

fn raymarch(ray: &Ray, dist: &BakedDistTex, sampler: &Sampler, grid: &Grid) -> Option<HitInfo> {
    // Translate ray to voxel space
    let o = grid.to_grid(ray.pos());
    let dir = ray.dir();

    let Some((t_enter, t_exit)) = ray_box(o, dir, Vec3::ZERO, Vec3::splat(grid.size)) else {
        return None;
    };

    let mut t = t_enter + EPSILON;
    for i in 0..STEPS {
        if t >= t_exit - EPSILON {
            break;
        }

        let pos = o + dir * t;

        // Check for hit at current pos
        let d = dist.sample_by_lod(*sampler, pos / grid.size, 0.);
        if d <= EPSILON {
            return Some(HitInfo {
                steps: i,
                dist: t * grid.voxel_size,
                pos,
            });
        }

        t += d;
    }

    return None;
}

fn voxel_raymarch(
    ray: &Ray,
    dist: &BakedDistTex,
    sampler: &Sampler,
    grid: &Grid,
) -> Option<HitInfo> {
    // Translate ray to voxel space
    let o = grid.to_grid(ray.pos());
    let dir = ray.dir();
    let step = Vec3::ONE.copysign(dir);
    let delta = dir.recip().abs();

    let Some((t_enter, t_exit)) = ray_box(o, dir, Vec3::ZERO, Vec3::splat(grid.size)) else {
        return None;
    };

    let mut t = t_enter + EPSILON;
    let (mut idx, mut tmax) = seed(o, dir, step, t);
    for i in 0..STEPS {
        if t >= t_exit - EPSILON {
            break;
        }

        if idx.max_element() as f32 >= grid.size {
            break;
        }

        // Check for hit at current pos
        let uvw = (idx.as_vec3() + 0.5) / grid.size;
        let d = dist.sample_by_lod(*sampler, uvw, 0.);
        if d <= EPSILON {
            let _ = t;
            return Some(HitInfo {
                steps: i,
                dist: t,
                pos: idx.as_vec3(),
            });
        }

        // Skip voxels known to be empty
        let safe = d - HALF_DIAG;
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

/// Returns (t_enter, t_exit) or None if the ray misses the box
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

impl ShaderConstants {
    pub fn grid(&self, voxel_size: f32) -> Grid {
        Grid::new(self.sdf_size as f32, voxel_size)
    }
}
