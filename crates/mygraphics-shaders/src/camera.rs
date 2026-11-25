use crate::ray::Ray;
use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3, Vec3A};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub struct Camera {
    pub pos: Vec3A,
    pub right: Vec3A,
    pub up: Vec3A,
    pub forward: Vec3A,
}

impl Camera {
    pub fn new(pos: Vec3, dir: Vec3, fov: f32, aspect_ratio: f32) -> Self {
        let h = (fov * 0.5).tan();

        let forward = dir.normalize();
        let right = Vec3::Y.cross(forward).normalize();
        let up = forward.cross(right);

        Camera {
            pos: pos.into(),
            forward: forward.into(),
            up: (up * h).into(),
            right: (right * h * aspect_ratio).into(),
        }
    }

    pub fn view_ray(&self, uv: Vec2) -> Ray {
        let ndc = uv * 2. - 1.;
        let dir = self.right * ndc.x + self.up * ndc.y + self.forward;
        Ray::new(self.pos.into(), dir.into())
    }
}
