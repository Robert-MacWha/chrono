use crate::ray::Ray;
use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3, vec3};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub struct Camera {
    pub pos: Vec3,
    pub fov: f32,
    pub dir: Vec3,
    pub aspect_ratio: f32,
}

impl Camera {
    pub fn view_ray(&self, uv: Vec2) -> Ray {
        let ndc = uv * 2. - 1.;
        let h = (self.fov * 0.5).tan();
        let dir = vec3(ndc.x * h * self.aspect_ratio, ndc.y * h, 1.);

        Ray::new(self.pos, dir)
    }
}
