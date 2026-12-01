use anyhow::Result;
use glam::vec3;
use mygraphics::{
    components::Camera,
    engine::{Frame, Game, GameState, Timer},
};
use mygraphics_shaders::ShaderConstants;
use wgpu_profiler::GpuTimerQueryResult;
use winit::{dpi::PhysicalSize, event::WindowEvent};

use crate::app::compute_pipeline::RaymarchComputePipeline;

mod compute_pipeline;

pub struct Raymarcher {
    pipeline: RaymarchComputePipeline,
    camera: Camera,

    voxel_buffer_capacity: u32,
    live_buffer_capacity: u32,
}

const SPEED: f32 = 0.8;
const ROTATION_SPEED: f32 = 3.;
const FOV: f32 = 70f32.to_radians();

impl Game for Raymarcher {
    fn new(state: &mut GameState) -> Result<Self> {
        let aspect_ratio = state.surface_size.width as f32 / state.surface_size.height as f32;

        let mut camera = Camera::new(SPEED, ROTATION_SPEED, FOV, aspect_ratio);
        camera.pos = vec3(0., 1., 0.);

        let voxel_buffer_capacity = 2u32.pow(24);
        let live_buffer_capacity = 2u32.pow(20);

        Ok(Self {
            pipeline: RaymarchComputePipeline::new(
                &state.device,
                state.surface_format,
                state.surface_size,
                voxel_buffer_capacity,
                live_buffer_capacity,
            )?,
            camera,
            voxel_buffer_capacity,
            live_buffer_capacity,
        })
    }

    fn update(&mut self, state: &mut GameState) -> Result<()> {
        self.camera.update(state);

        Ok(())
    }

    fn ui(&mut self, state: &GameState, ctx: &egui::Context) {
        egui::Window::new("Stats").show(ctx, |ui| {
            time_ui(ui, state);
            ui.separator();
            ui.label(format!(
                "voxels: {:} / {:}",
                self.pipeline.live_count(),
                self.live_buffer_capacity
            ));
            ui.label(format!("missed: {:}", self.pipeline.miss_count()));
            ui.separator();
            gpu_timings_ui(ui, &state.gpu_timings, 0);
        });
    }

    fn render(&mut self, state: &GameState, frame: &mut Frame) -> Result<()> {
        let constants = ShaderConstants {
            camera: self.camera.as_shader_camera(),
            frame: state.timer.frame() as u32,
            surface_width: state.surface_size.width,
            surface_height: state.surface_size.height,
            voxels_capacity: self.voxel_buffer_capacity,
        };
        self.pipeline.update(&state.queue, &constants);

        self.pipeline.draw(&state, frame);
        Ok(())
    }

    fn window_event(&mut self, _state: &mut GameState, event: &WindowEvent) -> Result<()> {
        match event {
            WindowEvent::Resized(new) => self.on_resize(new),
            _ => (),
        }

        Ok(())
    }
}

impl Raymarcher {
    fn on_resize(&mut self, size: &PhysicalSize<u32>) {
        self.camera.aspect_ratio = size.width as f32 / size.height as f32;
    }
}

fn time_ui(ui: &mut egui::Ui, state: &GameState) {
    ui.label(format!("time: {:.2}s", state.timer.elapsed()));
    ui.label(format!("fps: {:.0}", 1. / state.timer.frame_time()));
    ui.label(format!(
        "frame time: {:.2}ms",
        state.timer.frame_time() * 1000.,
    ));
}

fn gpu_timings_ui(ui: &mut egui::Ui, results: &[GpuTimerQueryResult], depth: usize) {
    for result in results {
        let indent = "  ".repeat(depth);
        let time = match &result.time {
            Some(t) => format!("{:.3}ms", (t.end - t.start) * 1000.0),
            None => "-".to_string(),
        };
        ui.monospace(format!("{indent}{}: {time}", result.label));
        gpu_timings_ui(ui, &result.nested_queries, depth + 1);
    }
}
