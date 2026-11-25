use anyhow::Result;
use winit::event::WindowEvent;

use crate::engine::{frame::Frame, game_state::GameState};

pub trait Game: Sized {
    fn new(state: &mut GameState) -> Result<Self>;

    fn update(&mut self, _state: &mut GameState) -> Result<()> {
        Ok(())
    }

    fn render(&mut self, state: &GameState, frame: &mut Frame) -> Result<()>;

    fn ui(&mut self, _state: &GameState, _ctx: &egui::Context) {}

    /// Called for every window event other than redraws.
    fn window_event(&mut self, _state: &mut GameState, _event: &WindowEvent) -> Result<()> {
        Ok(())
    }
}
