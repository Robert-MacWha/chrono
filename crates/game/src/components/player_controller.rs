use chrono_engine::GameState;
use glam::Vec3;
use winit::keyboard::KeyCode;

pub struct PlayerController {
    pub pos: Vec3,
    pub dir: Vec3,
    pub speed: f32,
    pub rotation_speed: f32,
}

impl PlayerController {
    pub fn new(speed: f32, rotation_speed: f32) -> Self {
        PlayerController {
            speed,
            rotation_speed,

            pos: Vec3::ZERO,
            dir: Vec3::Z,
        }
    }

    pub fn update(&mut self, state: &GameState) {
        let mut speed = self.speed * state.timer.delta_time();
        let rotate_speed = self.rotation_speed * state.timer.delta_time();

        if state.input_manager.is_pressed(&KeyCode::ControlLeft) {
            speed *= 2.;
        }

        if state.input_manager.is_pressed(&KeyCode::KeyQ) {
            self.dir = self.dir.rotate_y(-rotate_speed);
        }

        if state.input_manager.is_pressed(&KeyCode::KeyE) {
            self.dir = self.dir.rotate_y(rotate_speed);
        }

        let forward = self.dir * speed;
        let right = self.dir.cross(Vec3::Y).normalize() * speed;
        if state.input_manager.is_pressed(&KeyCode::KeyW) {
            self.pos += forward;
        }

        if state.input_manager.is_pressed(&KeyCode::KeyS) {
            self.pos -= forward;
        }

        if state.input_manager.is_pressed(&KeyCode::KeyA) {
            self.pos += right;
        }

        if state.input_manager.is_pressed(&KeyCode::KeyD) {
            self.pos -= right;
        }

        if state.input_manager.is_pressed(&KeyCode::Space) {
            self.pos.y += speed;
        }

        if state.input_manager.is_pressed(&KeyCode::ShiftLeft) {
            self.pos.y -= speed;
        }
    }
}
