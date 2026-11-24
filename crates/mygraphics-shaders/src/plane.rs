use glam::{Vec3, Vec3A};

use crate::sdf::SDF;

pub struct Plane {
    pos: Vec3A,
    normal: Vec3A,
}

impl Plane {
    pub fn new(pos: Vec3, normal: Vec3) -> Plane {
        Plane {
            pos: pos.into(),
            normal: normal.into(),
        }
    }
}

impl SDF for Plane {
    fn sdf_distance(&self, pos: &Vec3) -> f32 {
        (pos.to_vec3a() - self.pos).dot(self.normal).into()
    }

    fn sdf_color(&self, _pos: &Vec3) -> Vec3 {
        Vec3::new(1., 0., 1.)
    }
}
