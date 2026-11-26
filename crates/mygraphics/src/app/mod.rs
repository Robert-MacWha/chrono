use anyhow::Result;
use glam::vec3;
use mygraphics::{
    components::Camera,
    engine::{Frame, Game, GameState, Timer},
};
use mygraphics_shaders::ShaderConstants;
use wgpu::Color;

use crate::app::raymarch_pipeline::RaymarchPipeline;

mod raymarch_pipeline;

pub struct Raymarcher {
    pipeline: RaymarchPipeline,
    camera: Camera,
}

const SPEED: f32 = 0.8;
const ROTATE_SPEED: f32 = 3.;
const FOV: f32 = 90f32.to_radians();

impl Game for Raymarcher {
    fn new(state: &mut GameState) -> Result<Self> {
        let mut camera = Camera::new(SPEED, ROTATE_SPEED, FOV);
        camera.pos = vec3(0., 1., 0.);
        Ok(Self {
            pipeline: RaymarchPipeline::new(&state.device, state.surface_format)?,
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
        let size = frame.view.texture().size();
        let aspect_ratio = size.width as f32 / size.height as f32;
        let constants = ShaderConstants {
            camera: self.camera.as_shader_camera(aspect_ratio),
            time: state.timer.elapsed(),
            _pad: Default::default(),
        };
        self.pipeline.update(&state.queue, &constants);

        let mut pass = frame.render_pass("raymarch", Some(Color::BLACK));
        self.pipeline.draw(&mut pass);
        Ok(())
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
