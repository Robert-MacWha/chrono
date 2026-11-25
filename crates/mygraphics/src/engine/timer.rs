use std::time::Instant;

pub struct Timer {
    start: Instant,
    last_frame: Instant,
    frame: u64,
    delta_time: f32,
    frame_time: f32,
}

impl Timer {
    pub fn new() -> Self {
        let now = Instant::now();
        Self {
            start: now,
            last_frame: now,
            frame: 0,
            delta_time: 0.,
            frame_time: 0.,
        }
    }

    pub(crate) fn tick(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32();
        self.last_frame = now;
        self.frame += 1;

        self.delta_time = dt;
        self.frame_time += (dt - self.frame_time) * 0.05;
    }

    /// Seconds since startup
    pub fn elapsed(&self) -> f32 {
        self.start.elapsed().as_secs_f32()
    }

    /// Current frame count
    pub fn frame(&self) -> u64 {
        self.frame
    }

    /// Seconds since last frame
    pub fn delta_time(&self) -> f32 {
        self.delta_time
    }

    /// Smoothed seconds since last frame
    pub fn frame_time(&self) -> f32 {
        self.frame_time
    }
}
