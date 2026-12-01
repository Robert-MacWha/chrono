use glam::{Vec3, vec3};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

use crate::sdf::{smin, smin_blend};

#[derive(Copy, Clone, Default)]
pub struct Hit {
    pub d: f32,
    pub material: Material,
}

#[derive(Copy, Clone)]
pub struct Material {
    pub albedo: Vec3,
    pub metallic: f32,
    pub roughness: f32,
    pub emission: Vec3,
}

impl Hit {
    pub fn albedo(mut self, albedo: Vec3) -> Hit {
        self.material.albedo = albedo;
        self
    }

    pub fn metallic(mut self, metallic: f32) -> Hit {
        self.material.metallic = metallic;
        self
    }

    pub fn roughness(mut self, roughness: f32) -> Hit {
        self.material.roughness = roughness;
        self
    }

    pub fn emission(mut self, r: f32, g: f32, b: f32) -> Hit {
        self.material.emission = vec3(r, g, b);
        self
    }

    pub fn union(self, o: Hit) -> Hit {
        if self.d < o.d { self } else { o }
    }

    pub fn smooth_union(self, o: Hit, k: f32) -> Hit {
        let m = smin_blend(self.d, o.d, k);
        Hit {
            d: smin(self.d, o.d, k),
            material: self.material.blend(o.material, m),
        }
    }

    pub fn subtract(self, o: Hit) -> Hit {
        if self.d > -o.d {
            self
        } else {
            Hit {
                d: -o.d,
                material: o.material,
            }
        }
    }

    pub fn intersect(self, o: Hit) -> Hit {
        if self.d > o.d { self } else { o }
    }
}

impl Material {
    pub fn blend(&self, o: Material, t: f32) -> Material {
        let it = 1. - t;
        Material {
            albedo: self.albedo * t + o.albedo * it,
            metallic: self.metallic * t + o.metallic * it,
            roughness: self.roughness * t + o.roughness * it,
            emission: self.emission * t + o.emission * it,
        }
    }
}

impl Default for Material {
    fn default() -> Self {
        Material {
            albedo: vec3(1., 0., 1.),
            metallic: 0.,
            roughness: 1.,
            emission: Vec3::ZERO,
        }
    }
}
