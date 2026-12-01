use std::time::Duration;

use crate::components::Camera;
use anyhow::Result;
use chrono_engine::{Frame, Game, GameState};
use glam::vec3;
use shaders::ShaderConstants;
use wgpu_profiler::GpuTimerQueryResult;
use winit::event::WindowEvent;

use crate::app::pipeline::RaymarchPipeline;

const FOV: f32 = 70f32.to_radians();
const VOXEL_BUFFER_CAPACITY: u32 = 2u32.pow(24);
const LIVE_BUFFER_CAPACITY: u32 = 2u32.pow(20);

pub struct Benchmarker {
    pipeline: RaymarchPipeline,
    camera: Camera,
}

impl Game for Benchmarker {
    fn new(state: &mut GameState) -> Result<Self> {
        let aspect_ratio = state.surface_size.width as f32 / state.surface_size.height as f32;

        let camera = Camera::new(FOV, aspect_ratio);

        Ok(Self {
            pipeline: RaymarchPipeline::new(
                &state.device,
                state.surface_format,
                state.surface_size,
                VOXEL_BUFFER_CAPACITY,
                LIVE_BUFFER_CAPACITY,
            )?,
            camera,
        })
    }

    fn update(&mut self, state: &mut GameState) -> Result<()> {
        let t = state.timer.elapsed() / 5.;

        self.camera
            .look_at(vec3(t.sin() * 4., 1., t.cos() * 4.), vec3(0., 0., 0.));

        Ok(())
    }

    fn ui(&mut self, state: &GameState, ctx: &egui::Context) {
        egui::Window::new("Stats").show(ctx, |ui| {
            time_ui(ui, state);
            ui.separator();
            ui.label(format!(
                "voxels: {:} / {:}",
                self.pipeline.live_count(),
                LIVE_BUFFER_CAPACITY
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
            voxels_capacity: VOXEL_BUFFER_CAPACITY,
        };
        self.pipeline.update(&state.queue, &constants);

        self.pipeline.draw(&state, frame);

        Ok(())
    }

    fn window_event(&mut self, _state: &mut GameState, event: &WindowEvent) -> Result<()> {
        Ok(())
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

        let time = match timer_query_duration_s(result) {
            Some(duration) => format!("{:.3}ms", duration * 1000.),
            None => "-".to_string(),
        };
        ui.monospace(format!("{indent}{}: {time}", result.label));

        gpu_timings_ui(ui, &result.nested_queries, depth + 1);
    }
}

fn timer_query_duration_s(q: &GpuTimerQueryResult) -> Option<f32> {
    q.time.clone().map(|t| t.end as f32 - t.start as f32)
}
