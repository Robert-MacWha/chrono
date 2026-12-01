use glam::{Vec3, Vec3A};

#[derive(Clone)]
pub struct Ray {
    pos: Vec3A,
    dir: Vec3A,
}

impl Ray {
    pub fn new(pos: Vec3, dir: Vec3) -> Self {
        Self {
            pos: pos.into(),
            dir: dir.normalize().into(),
        }
    }

    pub fn pos(&self) -> Vec3 {
        self.pos.into()
    }

    pub fn dir(&self) -> Vec3 {
        self.dir.into()
    }

    pub fn at(&self, t: f32) -> Vec3 {
        self.pos() + t * self.dir()
    }
}
