use glam::{Vec3, Vec3A};

use crate::sdf::SDF;

pub struct Box {
    pos: Vec3A,
    size: Vec3A,
}

impl Box {
    pub fn new(pos: Vec3, size: Vec3) -> Box {
        Box {
            pos: pos.into(),
            size: size.into(),
        }
    }
}

impl SDF for Box {
    fn sdf_distance(&self, pos: &Vec3) -> f32 {
        let p = pos - self.pos.to_vec3();
        let q = p.abs() - self.size.to_vec3();

        q.max(Vec3::ZERO).length() + f32::min(f32::max(q.x, f32::max(q.y, q.z)), 0.)
    }

    fn sdf_color(&self, _pos: &Vec3) -> Vec3 {
        Vec3::new(1., 0., 1.)
    }
}
