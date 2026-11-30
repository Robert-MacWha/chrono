use glam::{IVec3, Vec3};

// pub mod smooth;
pub mod voxel;

#[allow(unused)]
pub struct HitInfo {
    pub steps: usize,
    pub dist: f32,
    pub pos: Vec3,
    pub idx: IVec3,
}
