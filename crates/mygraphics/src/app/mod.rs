use anyhow::Result;
use glam::{uvec3, vec3};
use mygraphics::{
    components::Camera,
    engine::{Frame, Game, GameState, Timer},
};
use mygraphics_shaders::ShaderConstants;
use winit::{dpi::PhysicalSize, event::WindowEvent};

use crate::app::compute_pipeline::RaymarchComputePipeline;

mod compute_pipeline;
mod raymarch_pipeline;

pub struct Raymarcher {
    pipeline: RaymarchComputePipeline,
    camera: Camera,
}

const SPEED: f32 = 0.8;
const ROTATION_SPEED: f32 = 3.;
const FOV: f32 = 90f32.to_radians();

impl Game for Raymarcher {
    fn new(state: &mut GameState) -> Result<Self> {
        let aspect_ratio = state.surface_size.width as f32 / state.surface_size.height as f32;

        let mut camera = Camera::new(SPEED, ROTATION_SPEED, FOV, aspect_ratio);
        camera.pos = vec3(0., 1., 0.);

        Ok(Self {
            pipeline: RaymarchComputePipeline::new(
                &state.device,
                uvec3(128, 128, 128),
                state.surface_format,
                state.surface_size,
            )?,
            camera,
        })
    }

    fn update(&mut self, state: &mut GameState) -> Result<()> {
        self.camera.update(state);

        Ok(())
    }

    fn ui(&mut self, state: &GameState, ctx: &egui::Context) {
        stats_window(ctx, &state.timer);
    }

    fn render(&mut self, state: &GameState, frame: &mut Frame) -> Result<()> {
        let constants = ShaderConstants {
            camera: self.camera.as_shader_camera(),
            time: state.timer.elapsed(),
            surface_width: state.surface_size.width,
            surface_height: state.surface_size.height,
            _pad0: 0.,
        };
        self.pipeline.update(&state.queue, &constants);

        self.pipeline.draw(&state.device, frame);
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

fn stats_window(ctx: &egui::Context, timer: &Timer) {
    egui::Window::new("Stats").show(ctx, |ui| {
        ui.label(format!("frame: {}", timer.frame()));
        ui.label(format!("time: {:.2}s", timer.elapsed()));
        ui.label(format!(
            "frame time: {:.2}ms ({:.0} fps)",
            timer.frame_time() * 1000.,
            1. / timer.frame_time()
        ));
    });
}
