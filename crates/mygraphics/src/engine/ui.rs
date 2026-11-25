use egui_wgpu::ScreenDescriptor;
use wgpu::{Device, TextureFormat};
use winit::{event::WindowEvent, window::Window};

use crate::engine::{frame::Frame, game_state::GameState};

/// egui input handling and rendering.
pub struct Ui {
    state: egui_winit::State,
    renderer: egui_wgpu::Renderer,
}

impl Ui {
    pub fn new(window: &Window, device: &Device, format: TextureFormat) -> Self {
        let state = egui_winit::State::new(
            egui::Context::default(),
            egui::ViewportId::ROOT,
            window,
            Some(window.scale_factor() as f32),
            None,
            Some(device.limits().max_texture_dimension_2d as usize),
        );
        let renderer = egui_wgpu::Renderer::new(device, format, Default::default());
        Self { state, renderer }
    }

    pub fn on_window_event(&mut self, window: &Window, event: &WindowEvent) {
        // We redraw every frame regardless, so egui's repaint hint is unused.
        let _ = self.state.on_window_event(window, event);
    }

    /// Runs the UI built by `f` and draws it on top of the frame.
    pub fn draw(
        &mut self,
        window: &Window,
        game: &GameState,
        frame: &mut Frame,
        f: impl FnMut(&egui::Context),
    ) {
        let GameState { device, queue, .. } = game;

        let input = self.state.take_egui_input(window);
        let mut output = self.state.egui_ctx().run_pass(input, f);
        self.state
            .handle_platform_output(window, std::mem::take(&mut output.platform_output));

        let size = frame.view.texture().size();
        let screen = ScreenDescriptor {
            size_in_pixels: [size.width, size.height],
            pixels_per_point: output.pixels_per_point,
        };
        let primitives = self
            .state
            .egui_ctx()
            .tessellate(output.shapes, output.pixels_per_point);

        for (id, deltas) in output.textures_delta.set.drain() {
            for delta in deltas {
                self.renderer.update_texture(device, queue, id, &delta);
            }
        }

        // Only non-empty when using egui paint callbacks. Submitting now puts
        // them ahead of the frame's encoder, which is submitted in end_frame.
        let cmds =
            self.renderer
                .update_buffers(device, queue, &mut frame.encoder, &primitives, &screen);
        queue.submit(cmds);

        let mut rpass = frame.render_pass("ui", None).forget_lifetime();
        self.renderer.render(&mut rpass, &primitives, &screen);
        drop(rpass);

        for id in output.textures_delta.free.drain() {
            self.renderer.free_texture(&id);
        }
    }
}
