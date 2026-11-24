use glam::{Vec3, vec3};

use crate::sdf::{smin, smin_blend};

#[derive(Copy, Clone)]
pub struct Hit {
    pub d: f32,
    pub color: Vec3,
}

impl Hit {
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
