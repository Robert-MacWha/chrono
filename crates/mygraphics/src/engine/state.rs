use std::sync::Arc;

use anyhow::{Context, Result};
use wgpu::{CommandEncoderDescriptor, SurfaceTexture, TextureViewDescriptor};
use wgpu_profiler::{GpuProfiler, GpuProfilerSettings};
use winit::{dpi::LogicalSize, event::WindowEvent, event_loop::ActiveEventLoop, window::Window};

use crate::engine::{
    InputManager, frame::Frame, game_state::GameState, swapchain::SwapchainManager, timer::Timer,
    ui::Ui,
};

/// Engine-owned state. `game` is the part exposed to the application.
pub struct State {
    pub game: GameState,
    pub window: Arc<Window>,
    swapchain: SwapchainManager<'static>,
    ui: Ui,
}

impl State {
    pub async fn new(event_loop: &ActiveEventLoop) -> Result<Self> {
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

        let adapter_limits = adapter.limits();
        let required_features = wgpu::Features::IMMEDIATES
            | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
            | wgpu::Features::FLOAT32_FILTERABLE
            | wgpu::Features::TIMESTAMP_QUERY
            | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES
            | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        let required_limits = wgpu::Limits {
            max_immediate_size: 128,
            max_buffer_size: adapter_limits.max_buffer_size,
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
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

        let swapchain =
            SwapchainManager::new(instance, adapter, device.clone(), window.clone(), surface);
        let ui = Ui::new(&window, &device, swapchain.format());
        let profiler = GpuProfiler::new(
            &device,
            GpuProfilerSettings {
                enable_timer_queries: true,
                enable_debug_groups: true,
                max_num_pending_frames: 3,
            },
        )
        .unwrap();

        Ok(Self {
            game: GameState {
                device,
                queue,
                surface_format: swapchain.format(),
                surface_size: window.inner_size(),
                timer: Timer::new(),
                input_manager: InputManager::new(),
                profiler,
                gpu_timings: Vec::new(),
            },
            window,
            swapchain,
            ui,
        })
    }

    pub fn on_window_event(&mut self, event: &WindowEvent) {
        self.ui.on_window_event(&self.window, event);
        self.game.input_manager.on_window_event(event);
    }

    pub fn resized(&mut self) {
        self.swapchain.should_recreate();
    }

    pub fn tick(&mut self) {
        self.game.timer.tick();
    }

    /// Acquires the next swapchain image.
    ///
    /// Returns `None` when there is nothing to draw to this frame.
    pub fn begin_frame(&mut self) -> Result<Option<(SurfaceTexture, Frame)>> {
        let Some(surface_texture) = self.swapchain.acquire()? else {
            return Ok(None);
        };

        let view = surface_texture.texture.create_view(&TextureViewDescriptor {
            format: Some(self.game.surface_format),
            ..Default::default()
        });
        let encoder = self
            .game
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("frame"),
            });

        Ok(Some((surface_texture, Frame { view, encoder })))
    }

    /// Runs and draws the egui UI built by `f`.
    pub fn draw_ui(&mut self, frame: &mut Frame, mut f: impl FnMut(&GameState, &egui::Context)) {
        self.ui
            .draw(&self.window, &self.game, frame, |ctx| f(&self.game, ctx));
    }

    /// Submits the frame's commands and presents it.
    pub fn end_frame(&mut self, surface_texture: SurfaceTexture, mut frame: Frame) {
        let game = &mut self.game;
        game.profiler.resolve_queries(&mut frame.encoder);
        game.queue.submit([frame.encoder.finish()]);
        game.queue.present(surface_texture);

        game.profiler.end_frame().expect("profiler scope left open");
        if let Some(results) = game
            .profiler
            .process_finished_frame(game.queue.get_timestamp_period())
        {
            self.game.gpu_timings = results;
        }
    }
}
