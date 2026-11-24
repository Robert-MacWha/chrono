use crate::wgpu_renderer::renderer::MyRenderer;
use crate::wgpu_renderer::swapchain::MySwapchainManager;
use anyhow::Context;
use glam::vec3;
use mygraphics_shaders::ShaderConstants;
use mygraphics_shaders::camera::Camera;
use pollster::block_on;
use std::sync::Arc;
use std::time::Instant;
use winit::event_loop::EventLoop;
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::{ElementState, KeyEvent, WindowEvent},
    event_loop::ActiveEventLoop,
    keyboard::{Key, NamedKey},
    window::{Window, WindowId},
};

mod render_pipeline;
mod renderer;
mod swapchain;

pub fn main() -> anyhow::Result<()> {
    env_logger::init();
    let event_loop = EventLoop::new()?;
    let mut app = App::default();
    event_loop.run_app(&mut app)?;
    Ok(())
}

#[derive(Default)]
pub struct App(Option<State>);

struct State {
    timer: FrameTimer,
    egui_state: egui_winit::State,
    window: Arc<Window>,
    renderer: MyRenderer,
    swapchain: MySwapchainManager<'static>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.0.is_none() {
            self.0 = Some(block_on(State::new(event_loop)).unwrap());
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        let state = self.0.as_mut().unwrap();
        state.window_event(event_loop, id, event).unwrap();
    }
}

impl State {
    async fn new(event_loop: &ActiveEventLoop) -> anyhow::Result<Self> {
        let window = Arc::new(
            event_loop.create_window(
                Window::default_attributes()
                    .with_title("Rust GPU - wgpu")
                    .with_inner_size(LogicalSize::new(1280, 720)),
            )?,
        );

        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle_from_env(
                Box::new(event_loop.owned_display_handle()),
            ));
        let surface = instance.create_surface(window.clone())?;
        let adapter =
            wgpu::util::initialize_adapter_from_env_or_default(&instance, Some(&surface)).await?;

        let required_features = wgpu::Features::IMMEDIATES;
        let required_limits = wgpu::Limits {
            max_immediate_size: 128,
            ..Default::default()
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: None,
                required_features,
                required_limits,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: Default::default(),
            })
            .await
            .context("Failed to create device")?;

        let swapchain = MySwapchainManager::new(
            instance.clone(),
            adapter.clone(),
            device.clone(),
            queue.clone(),
            window.clone(),
            surface,
        );
        let renderer = MyRenderer::new(device, queue, swapchain.format())?;
        let egui_state = egui_winit::State::new(
            egui::Context::default(),
            egui::ViewportId::ROOT,
            &*window,
            Some(window.scale_factor() as f32),
            None,
            Some(renderer.device.limits().max_texture_dimension_2d as usize),
        );
        Ok(Self {
            timer: FrameTimer::new(),
            egui_state,
            window,
            swapchain,
            renderer,
        })
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _id: WindowId,
        event: WindowEvent,
    ) -> anyhow::Result<()> {
        // We redraw every frame regardless, so egui's repaint hint is unused.
        let _ = self.egui_state.on_window_event(&self.window, &event);

        match event {
            WindowEvent::RedrawRequested => {
                self.timer.tick();
                self.swapchain.render(|render_target| {
                    let aspect_ratio = render_target.texture().width() as f32
                        / render_target.texture().height() as f32;
                    let ui = run_ui(&mut self.egui_state, &self.window, &self.timer);

                    self.renderer.render(
                        &ShaderConstants {
                            camera: Camera {
                                // pos: vec3(0., 4., -10.),
                                pos: vec3(0., 2., -5.),
                                dir: vec3(0.2, -0.5, 1.),
                                fov: 70f32.to_radians(),
                                aspect_ratio,
                            },
                            time: self.timer.elapsed(),
                            _pad: Default::default(),
                        },
                        render_target,
                        self.egui_state.egui_ctx(),
                        ui,
                    )
                })?;
                self.window.request_redraw();
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        logical_key: Key::Named(NamedKey::Escape),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            }
            | WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(_) => self.swapchain.should_recreate(),
            _ => (),
        }
        Ok(())
    }
}

fn run_ui(
    egui_state: &mut egui_winit::State,
    window: &Window,
    timer: &FrameTimer,
) -> egui::FullOutput {
    let input = egui_state.take_egui_input(window);
    let mut output = egui_state.egui_ctx().run_pass(input, |ctx| {
        egui::Window::new("Stats").show(ctx, |ui| {
            ui.label(format!("frame: {}", timer.frame));
            ui.label(format!("time: {:.2}s", timer.elapsed()));
            ui.label(format!(
                "frame time: {:.2}ms ({:.0} fps)",
                timer.frame_time * 1000.,
                1. / timer.frame_time
            ));
        });
    });
    egui_state.handle_platform_output(window, std::mem::take(&mut output.platform_output));
    output
}

struct FrameTimer {
    start: Instant,
    last_frame: Instant,
    frame: u64,
    /// Smoothed seconds per frame.
    frame_time: f32,
}

impl FrameTimer {
    fn new() -> Self {
        let now = Instant::now();
        Self {
            start: now,
            last_frame: now,
            frame: 0,
            frame_time: 0.,
        }
    }

    /// Call once at the start of every frame.
    fn tick(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32();
        self.last_frame = now;
        self.frame += 1;
        // Exponential moving average so the readout doesn't flicker.
        self.frame_time += (dt - self.frame_time) * 0.05;
    }

    /// Seconds since startup.
    fn elapsed(&self) -> f32 {
        self.start.elapsed().as_secs_f32()
    }
}
