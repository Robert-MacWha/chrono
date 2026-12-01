use glam::Vec3;

use crate::{ray::Ray, raymarch::HitInfo};

#[allow(unused)]
pub fn raymarch(
    ray: &Ray,
    sdf: impl Fn(Vec3) -> f32,
    steps: usize,
    max_dist: f32,
    epsilon: f32,
) -> Option<HitInfo> {
    let mut t = 0.;
    for i in 0..steps {
        if t >= max_dist {
            break;
        }

        let pos = ray.at(t);
        let d = sdf(pos);
        if d <= epsilon * t {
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
