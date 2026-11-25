use wgpu::{Device, Queue, TextureFormat};

use crate::engine::timer::Timer;

/// Engine state the application is allowed to access.
pub struct GameState {
    pub device: Device,
    pub queue: Queue,
    pub surface_format: TextureFormat,
    pub timer: Timer,
}
