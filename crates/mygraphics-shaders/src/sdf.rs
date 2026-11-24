use glam::{Vec3, Vec3A, vec3};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

pub trait SDF: Sized {
    fn sdf_distance(&self, pos: &Vec3) -> f32;
    fn sdf_color(&self, pos: &Vec3) -> Vec3;

    fn color(self, color: Vec3) -> Colored<Self> {
        Colored(self, color.into())
    }

    fn union<R: SDF>(self, rhs: R) -> Union<Self, R> {
        Union(self, rhs)
    }

    fn smooth_union<R: SDF>(self, rhs: R, k: f32) -> SmoothUnion<Self, R> {
        SmoothUnion(self, rhs, k)
    }

    fn subtract<R: SDF>(self, rhs: R) -> Subtraction<Self, R> {
        Subtraction(self, rhs)
    }

    fn smooth_subtract<R: SDF>(self, rhs: R, k: f32) -> SmoothSubtraction<Self, R> {
        SmoothSubtraction(self, rhs, k)
    }

    fn intersect<R: SDF>(self, rhs: R) -> Intersection<Self, R> {
        Intersection(self, rhs)
    }

    fn smooth_intersect<R: SDF>(self, rhs: R, k: f32) -> SmoothIntersection<Self, R> {
        SmoothIntersection(self, rhs, k)
    }

    fn repeat_x(self, s: f32) -> RepeatedX<Self> {
        RepeatedX(self, s)
    }

    fn repeat_y(self, s: f32) -> RepeatedY<Self> {
        RepeatedY(self, s)
    }

    fn repeat_z(self, s: f32) -> RepeatedZ<Self> {
        RepeatedZ(self, s)
    }
}

pub struct Colored<A: SDF>(A, Vec3A);
pub struct Union<A: SDF, B: SDF>(A, B);
pub struct Subtraction<A: SDF, B: SDF>(A, B);
pub struct Intersection<A: SDF, B: SDF>(A, B);
pub struct SmoothUnion<A: SDF, B: SDF>(A, B, f32);
pub struct SmoothSubtraction<A: SDF, B: SDF>(A, B, f32);
pub struct SmoothIntersection<A: SDF, B: SDF>(A, B, f32);
pub struct RepeatedX<A: SDF>(A, f32);
pub struct RepeatedY<A: SDF>(A, f32);
pub struct RepeatedZ<A: SDF>(A, f32);

impl<A: SDF> SDF for Colored<A> {
    fn sdf_distance(&self, pos: &Vec3) -> f32 {
        self.0.sdf_distance(pos)
    }

    fn sdf_color(&self, _pos: &Vec3) -> Vec3 {
        self.1.into()
    }
}

impl<A: SDF, B: SDF> SDF for Union<A, B> {
    fn sdf_distance(&self, pos: &Vec3) -> f32 {
        self.0.sdf_distance(pos).min(self.1.sdf_distance(pos))
    }

    fn sdf_color(&self, pos: &Vec3) -> Vec3 {
        if self.0.sdf_distance(pos) < self.1.sdf_distance(pos) {
            self.0.sdf_color(pos)
        } else {
            self.1.sdf_color(pos)
        }
    }
}

impl<A: SDF, B: SDF> SDF for SmoothUnion<A, B> {
    fn sdf_distance(&self, pos: &Vec3) -> f32 {
        smin(self.0.sdf_distance(pos), self.1.sdf_distance(pos), self.2)
    }

    fn sdf_color(&self, pos: &Vec3) -> Vec3 {
        let ca = self.0.sdf_color(pos);
        let cb = self.1.sdf_color(pos);

        let m = smin_blend(self.0.sdf_distance(pos), self.1.sdf_distance(pos), self.2);
        ca * m + cb * (1. - m)
    }
}

impl<A: SDF, B: SDF> SDF for Subtraction<A, B> {
    fn sdf_distance(&self, pos: &Vec3) -> f32 {
        self.0.sdf_distance(pos).max(-self.1.sdf_distance(pos))
    }

    fn sdf_color(&self, pos: &Vec3) -> Vec3 {
        if self.0.sdf_distance(pos) > -self.1.sdf_distance(pos) {
            self.0.sdf_color(pos)
        } else {
            self.1.sdf_color(pos)
        }
    }
}

impl<A: SDF, B: SDF> SDF for SmoothSubtraction<A, B> {
    fn sdf_distance(&self, pos: &Vec3) -> f32 {
        smax(self.0.sdf_distance(pos), -self.1.sdf_distance(pos), self.2)
    }

    fn sdf_color(&self, pos: &Vec3) -> Vec3 {
        let ca = self.0.sdf_color(pos);
        let cb = self.1.sdf_color(pos);

        let m = smax_blend(self.0.sdf_distance(pos), -self.1.sdf_distance(pos), self.2);
        ca * m + cb * (1. - m)
    }
}

impl<A: SDF, B: SDF> SDF for Intersection<A, B> {
    fn sdf_distance(&self, pos: &Vec3) -> f32 {
        self.0.sdf_distance(pos).max(self.1.sdf_distance(pos))
    }

    fn sdf_color(&self, pos: &Vec3) -> Vec3 {
        if self.0.sdf_distance(pos) > self.1.sdf_distance(pos) {
            self.0.sdf_color(pos)
        } else {
            self.1.sdf_color(pos)
        }
    }
}

impl<A: SDF, B: SDF> SDF for SmoothIntersection<A, B> {
    fn sdf_distance(&self, pos: &Vec3) -> f32 {
        smax(self.0.sdf_distance(pos), self.1.sdf_distance(pos), self.2)
    }

    fn sdf_color(&self, pos: &Vec3) -> Vec3 {
        let ca = self.0.sdf_color(pos);
        let cb = self.1.sdf_color(pos);

        let m = smax_blend(self.0.sdf_distance(pos), self.1.sdf_distance(pos), self.2);
        ca * m + cb * (1. - m)
    }
}

impl<A: SDF> SDF for RepeatedX<A> {
    fn sdf_distance(&self, pos: &Vec3) -> f32 {
        let (a, b) = repeat_offsets(pos.x, self.1);
        let da = self.0.sdf_distance(&(pos - vec3(a, 0., 0.)));
        let db = self.0.sdf_distance(&(pos - vec3(b, 0., 0.)));
        da.min(db)
    }

    fn sdf_color(&self, pos: &Vec3) -> Vec3 {
        let (a, b) = repeat_offsets(pos.x, self.1);
        let pa = pos - vec3(a, 0., 0.);
        let pb = pos - vec3(b, 0., 0.);
        if self.0.sdf_distance(&pa) < self.0.sdf_distance(&pb) {
            self.0.sdf_color(&pa)
        } else {
            self.0.sdf_color(&pb)
        }
    }
}

impl<A: SDF> SDF for RepeatedY<A> {
    fn sdf_distance(&self, pos: &Vec3) -> f32 {
        let (a, b) = repeat_offsets(pos.y, self.1);
        let da = self.0.sdf_distance(&(pos - vec3(0., a, 0.)));
        let db = self.0.sdf_distance(&(pos - vec3(0., b, 0.)));
        da.min(db)
    }

    fn sdf_color(&self, pos: &Vec3) -> Vec3 {
        let (a, b) = repeat_offsets(pos.y, self.1);
        let pa = pos - vec3(0., a, 0.);
        let pb = pos - vec3(0., b, 0.);
        if self.0.sdf_distance(&pa) < self.0.sdf_distance(&pb) {
            self.0.sdf_color(&pa)
        } else {
            self.0.sdf_color(&pb)
        }
    }
}

impl<A: SDF> SDF for RepeatedZ<A> {
    fn sdf_distance(&self, pos: &Vec3) -> f32 {
        let (a, b) = repeat_offsets(pos.z, self.1);
        let da = self.0.sdf_distance(&(pos - vec3(0., 0., a)));
        let db = self.0.sdf_distance(&(pos - vec3(0., 0., b)));
        da.min(db)
    }

    fn sdf_color(&self, pos: &Vec3) -> Vec3 {
        let (a, b) = repeat_offsets(pos.z, self.1);
        let pa = pos - vec3(0., 0., a);
        let pb = pos - vec3(0., 0., b);
        if self.0.sdf_distance(&pa) < self.0.sdf_distance(&pb) {
            self.0.sdf_color(&pa)
        } else {
            self.0.sdf_color(&pb)
        }
    }
}

/// Offsets of the cell containing `p` and its nearest neighbour along one axis,
/// for repetition with spacing `s`. Checking both avoids artifacts when the
/// shape extends past its cell boundary.
fn repeat_offsets(p: f32, s: f32) -> (f32, f32) {
    let id = (p / s).round();
    let o = 1f32.copysign(p - s * id);
    (s * id, s * (id + o))
}

fn smax(a: f32, b: f32, k: f32) -> f32 {
    -smin(-a, -b, k)
}

fn smax_blend(a: f32, b: f32, k: f32) -> f32 {
    smax(-a, -b, k)
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let k = k * 4.;
    let h = f32::max(k - (a - b).abs(), 0.) / k;
    a.min(b) - h * h * k * (1.0 / 4.0)
}

fn smin_blend(a: f32, b: f32, k: f32) -> f32 {
    let k = k * 4.;
    let h = 1. - f32::min((a - b).abs() / k, 1.);
    let w = h * h;
    let m = w * 0.5;

    if a < b { 1. - m } else { m }
}
