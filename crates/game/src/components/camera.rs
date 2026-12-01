use glam::Vec3;
use shaders::camera::Camera as ShaderCamera;

#[derive(Copy, Clone, Default)]
pub struct Camera {
    pub fov: f32,
    pub aspect_ratio: f32,
    pub pos: Vec3,
    pub dir: Vec3,
}

impl Camera {
    pub fn new(fov: f32, aspect_ratio: f32) -> Self {
        Camera {
            fov,
            aspect_ratio,
            pos: Vec3::ZERO,
            dir: Vec3::Z,
        }
    }

    /// Sets the camera's position and direction to look at a target point.
    pub fn look_at(&mut self, pos: Vec3, target: Vec3) {
        self.pos = pos;
        self.dir = (target - pos).normalize();
    }

    pub fn as_shader_camera(&self) -> ShaderCamera {
        ShaderCamera::new(self.pos, self.dir, self.fov, self.aspect_ratio)
    }
}
