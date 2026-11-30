use glam::{IVec3, Vec3};

use crate::{hit::Hit, ray::Ray, raymarch::HitInfo};

#[allow(unused)]
pub fn raymarch(
    ray: &Ray,
    sdf: impl Fn(Vec3) -> Hit,
    min_steps: usize,
    steps: usize,
    max_dist: f32,
    voxel_size: f32,
) -> Option<HitInfo> {
    const HALF_DIAG: f32 = 0.866025404; // sqrt(3) / 2
    let max_dist = max_dist / voxel_size;

    // Translate ray to voxel space
    let o = ray.pos() / voxel_size;
    let dir = ray.dir();
    let step = Vec3::ONE.copysign(dir);
    let dir_inv = dir.recip();
    let delta = dir_inv.abs();

    let mut t = 0.;
    let mut norma = Vec3::ZERO;
    let (mut idx, mut tmax) = seed(o, dir, dir_inv, step, t);
    for i in 0..steps {
        if t >= max_dist {
            break;
        }

        // Check for hit at current pos
        let pos = (idx.as_vec3() + 0.5) * voxel_size;
        let d = sdf(pos).d / voxel_size;
        if d <= HALF_DIAG && i > min_steps {
            return Some(HitInfo {
                steps: i,
                dist: t * voxel_size,
                pos,
                idx,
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
