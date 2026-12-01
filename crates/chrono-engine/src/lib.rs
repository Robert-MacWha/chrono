use anyhow::Result;
use pollster::block_on;
use winit::{
    application::ApplicationHandler,
    event::{ElementState, KeyEvent, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{Key, NamedKey},
    window::WindowId,
};

pub use frame::Frame;
pub use game::Game;
pub use game_state::GameState;
pub use input_manager::InputManager;
pub use timer::Timer;

use state::State;

mod frame;
mod game;
mod game_state;
mod input_manager;
mod state;
mod swapchain;
mod timer;
mod ui;

struct Engine<G: Game>(Option<Running<G>>);

struct Running<G: Game> {
    state: State,
    game: G,
}

impl<G: Game> ApplicationHandler for Engine<G> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.0.is_some() {
            return;
        }

        let mut state = block_on(State::new(event_loop)).unwrap();
        let game = G::new(&mut state.game).unwrap();
        self.0 = Some(Running { state, game });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(running) = self.0.as_mut() else {
            return;
        };
        running.window_event(event_loop, event).unwrap();
    }
}

impl<G: Game> Running<G> {
    fn window_event(&mut self, event_loop: &ActiveEventLoop, event: WindowEvent) -> Result<()> {
        self.state.on_window_event(&event);

        if let WindowEvent::RedrawRequested = event {
            self.redraw()?;
            self.state.window.request_redraw();
            return Ok(());
        }

        self.game.window_event(&mut self.state.game, &event)?;
        match event {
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
            WindowEvent::Resized(_) => self.state.resized(),
            _ => (),
        }
        Ok(())
    }

    fn redraw(&mut self) -> Result<()> {
        let Running { state, game } = self;
        state.tick();
        game.update(&mut state.game)?;

        let Some((surface_texture, mut frame)) = state.begin_frame()? else {
            return Ok(());
        };
        game.render(&state.game, &mut frame)?;
        state.draw_ui(&mut frame, |game_state, ctx| game.ui(game_state, ctx));
        state.end_frame(surface_texture, frame);
        Ok(())
    }
}

/// Opens a window and drives `G` until it closes.
pub fn run<G: Game>() -> Result<()> {
    env_logger::init();
    let event_loop = EventLoop::new()?;
    event_loop.run_app(&mut Engine::<G>(None))?;
    Ok(())
}
