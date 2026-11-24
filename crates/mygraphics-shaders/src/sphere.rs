use glam::Vec3;

use crate::ray::Ray;

pub struct Sphere {
    pub pos: Vec3,
    pub rad: f32,
}

impl Sphere {
    pub fn new(pos: Vec3, rad: f32) -> Sphere {
        Sphere { pos, rad }
    }

    pub fn hit(&self, ray: &Ray) -> bool {
        let oc = self.pos - ray.pos;
        let a = ray.dir.dot(ray.dir);
        let b = -2. * ray.dir.dot(oc);
        let c = oc.dot(oc) - self.rad * self.rad;

        let discriminant = b * b - 4. * a * c;
        discriminant >= 0.
    }
}
