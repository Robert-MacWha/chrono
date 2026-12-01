use std::collections::HashSet;

use winit::{
    event::WindowEvent,
    keyboard::{KeyCode, PhysicalKey},
};

pub struct InputManager {
    keys: HashSet<KeyCode>,
}

impl InputManager {
    pub fn new() -> Self {
        InputManager {
            keys: HashSet::default(),
        }
    }

    pub(crate) fn on_window_event(&mut self, event: &WindowEvent) {
        let WindowEvent::KeyboardInput { event, .. } = event else {
            return;
        };

        let PhysicalKey::Code(key) = event.physical_key else {
            return;
        };

        if event.state.is_pressed() {
            let _ = self.keys.insert(key);
        } else {
            self.keys.remove(&key);
        }
    }

    pub fn is_pressed(&self, key: &KeyCode) -> bool {
        self.keys.contains(key)
    }
}
