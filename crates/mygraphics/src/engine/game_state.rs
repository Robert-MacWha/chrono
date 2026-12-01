use wgpu::{Device, Queue, TextureFormat};
use wgpu_profiler::{GpuProfiler, GpuTimerQueryResult};
use winit::dpi::PhysicalSize;

use crate::engine::{InputManager, timer::Timer};

/// Engine state the application is allowed to access.
pub struct GameState {
    pub device: Device,
    pub queue: Queue,
    pub surface_format: TextureFormat,
    pub surface_size: PhysicalSize<u32>,
    pub timer: Timer,
    pub input_manager: InputManager,

    pub profiler: GpuProfiler,
    pub gpu_timings: Vec<GpuTimerQueryResult>,
}
