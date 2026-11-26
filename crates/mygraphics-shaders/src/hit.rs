use glam::{Vec3, vec3};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;

use crate::sdf::{smin, smin_blend};

#[derive(Copy, Clone)]
pub struct Hit {
    pub d: f32,
    pub color: Vec3,
}

const SOLID: u32 = 1 << 31;

impl Hit {
    pub fn new(d: f32, color: Vec3) -> Hit {
        Hit { d, color }
    }

    pub fn unpack(bits: u32) -> Hit {
        if bits & SOLID == 0 {
            let d = f32::from_bits(bits);
            Hit::new(d, Vec3::ZERO)
        } else {
            unpack_material(bits & !SOLID)
        }
    }

    pub fn packed(&self) -> u32 {
        if self.d > 0. {
            self.d.to_bits()
        } else {
            SOLID | pack_material(&self)
        }
    }

    pub fn color(self, color: Vec3) -> Hit {
        Hit { d: self.d, color }
    }

    pub fn union(self, o: Hit) -> Hit {
        if self.d < o.d { self } else { o }
    }

    pub fn smooth_union(self, o: Hit, k: f32) -> Hit {
        let m = smin_blend(self.d, o.d, k);
        Hit {
            d: smin(self.d, o.d, k),
            color: self.color * m + o.color * (1. - m),
        }
    }

    pub fn subtract(self, o: Hit) -> Hit {
        if self.d > -o.d {
            self
        } else {
            Hit {
                d: -o.d,
                color: o.color,
            }
        }
    }

    pub fn intersect(self, o: Hit) -> Hit {
        if self.d > o.d { self } else { o }
    }
}

impl Default for Hit {
    fn default() -> Self {
        Hit {
            d: 0.,
            color: vec3(1., 0., 1.),
        }
    }
}

fn pack_material(hit: &Hit) -> u32 {
    let r = (hit.color.x * 255.).floor() as u32;
    let g = (hit.color.y * 255.).floor() as u32;
    let b = (hit.color.z * 255.).floor() as u32;

    r << 16 | g << 8 | b
}

fn unpack_material(bits: u32) -> Hit {
    let r = ((bits >> 16) & 0xff) as f32;
    let g = ((bits >> 8) & 0xff) as f32;
    let b = (bits & 0xff) as f32;

    Hit::new(0., vec3(r / 255., g / 255., b / 255.))
}
