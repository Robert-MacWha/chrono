use glam::Vec3;

use crate::sdf::SDF;

pub struct Sphere {
    pos: Vec3,
    rad: f32,
}

impl Sphere {
    pub fn new(pos: Vec3, rad: f32) -> Sphere {
        Sphere { pos, rad }
    }
}

impl SDF for Sphere {
    fn sdf_distance(&self, pos: &Vec3) -> f32 {
        let p = pos - self.pos;
        p.length() - self.rad
    }

    fn sdf_color(&self, _pos: &Vec3) -> Vec3 {
        Vec3::new(1., 0., 1.)
    }
}
