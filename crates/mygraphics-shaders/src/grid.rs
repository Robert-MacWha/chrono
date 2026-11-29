use glam::Vec3;

pub struct Grid {
    /// World-space position of the volume's min corner
    pub min: Vec3,
    /// Voxels per side
    pub size: f32,
    /// World-space units per voxel
    pub voxel_size: f32,
}

impl Grid {
    pub fn new(size: f32, voxel_size: f32) -> Self {
        Grid {
            min: -Vec3::splat(size) * voxel_size * 0.5,
            size,
            voxel_size,
        }
    }

    pub fn to_world(&self, g: Vec3) -> Vec3 {
        self.min + g * self.voxel_size
    }

    pub fn to_grid(&self, p: Vec3) -> Vec3 {
        (p - self.min) / self.voxel_size
    }
}
