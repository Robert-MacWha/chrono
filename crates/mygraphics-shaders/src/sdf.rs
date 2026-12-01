use glam::{Quat, Vec2, Vec3, Vec3Swizzles, vec3};

use crate::hit::Hit;

pub fn sd_sphere(p: Vec3, r: f32) -> Hit {
    let d = p.length() - r;

    Hit {
        d,
        ..Default::default()
    }
}

pub fn sd_box(p: Vec3, b: Vec3) -> Hit {
    let q = p.abs() - b;
    let d = q.max(Vec3::ZERO).length() + f32::min(f32::max(q.x, f32::max(q.y, q.z)), 0.);

    Hit {
        d,
        ..Default::default()
    }
}

pub fn sd_torus(p: Vec3, t: Vec2) -> Hit {
    let q = Vec2::new(p.xz().length() - t.x, p.y);
    let d = q.length() - t.y;

    Hit {
        d,
        ..Default::default()
    }
}

pub fn sd_cross(p: Vec3) -> Hit {
    let da = sd_box(p.xyz(), vec3(f32::MAX, 1., 1.));
    let db = sd_box(p.yzx(), vec3(1., f32::MAX, 1.));
    let dc = sd_box(p.zxy(), vec3(1., 1., f32::MAX));

    da.union(db).union(dc)
}

pub fn sd_plane(p: Vec3, n: Vec3) -> Hit {
    let d = p.dot(n);

    Hit {
        d,
        ..Default::default()
    }
}

pub fn sd_menger(p: Vec3, count: usize) -> Hit {
    let mut d = sd_box(p, Vec3::ONE).d;
    let mut s = 1.0;

    let mut i = 0;
    while i < count {
        i += 1;
        let a = (p * s).rem_euclid(Vec3::splat(2.)) - 1.;
        s *= 3.;
        let r = 1. - 3. * a.abs();

        let c = sd_cross(r).d / s;
        d = d.max(c)
    }

    Hit {
        d,
        ..Default::default()
    }
}

pub fn op_repetition(p: Vec3, s: Vec3) -> Vec3 {
    p - s * op_repetition_id(p, s)
}

pub fn op_repetition_id(p: Vec3, s: Vec3) -> Vec3 {
    (p / s).round()
}

/// Rotates the shape by `q`. Applies the inverse rotation to the sample point.
pub fn op_rotation(p: Vec3, q: Quat) -> Vec3 {
    q.inverse() * p
}

pub fn smax(a: f32, b: f32, k: f32) -> f32 {
    -smin(-a, -b, k)
}

pub fn smax_blend(a: f32, b: f32, k: f32) -> f32 {
    smax(-a, -b, k)
}

pub fn smin(a: f32, b: f32, k: f32) -> f32 {
    let k = k * 4.;
    let h = f32::max(k - (a - b).abs(), 0.) / k;
    a.min(b) - h * h * k * (1.0 / 4.0)
}

pub fn smin_blend(a: f32, b: f32, k: f32) -> f32 {
    let k = k * 4.;
    let h = 1. - f32::min((a - b).abs() / k, 1.);
    let w = h * h;
    let m = w * 0.5;

    if a < b { 1. - m } else { m }
}
