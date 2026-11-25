use anyhow::Result;
use glam::vec3;
use mygraphics::engine::{Frame, Game, GameState, Timer};
use mygraphics_shaders::{ShaderConstants, camera::Camera};
use wgpu::Color;

use crate::app::raymarch_pipeline::RaymarchPipeline;

mod raymarch_pipeline;

pub struct Raymarcher {
    pipeline: RaymarchPipeline,
}

impl Game for Raymarcher {
    fn new(state: &mut GameState) -> Result<Self> {
        Ok(Self {
            pipeline: RaymarchPipeline::new(&state.device, state.surface_format)?,
        })
    }

    fn ui(&mut self, state: &GameState, ctx: &egui::Context) {
        stats_window(ctx, &state.timer);
    }

    fn render(&mut self, state: &GameState, frame: &mut Frame) -> Result<()> {
        let size = frame.view.texture().size();
        let constants = ShaderConstants {
            camera: Camera {
                pos: vec3(0., 2., -5.),
                dir: vec3(0.2, -0.5, 1.),
                fov: 70f32.to_radians(),
                aspect_ratio: size.width as f32 / size.height as f32,
            },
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
