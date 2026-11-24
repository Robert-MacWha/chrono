use glam::{Vec3, Vec3A};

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
}

pub struct Colored<A: SDF>(A, Vec3A);
pub struct Union<A: SDF, B: SDF>(A, B);
pub struct Subtraction<A: SDF, B: SDF>(A, B);
pub struct Intersection<A: SDF, B: SDF>(A, B);
pub struct SmoothUnion<A: SDF, B: SDF>(A, B, f32);
pub struct SmoothSubtraction<A: SDF, B: SDF>(A, B, f32);
pub struct SmoothIntersection<A: SDF, B: SDF>(A, B, f32);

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
