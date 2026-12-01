use std::env;

mod app;
mod components;

pub fn main() -> anyhow::Result<()> {
    let args: Vec<String> = env::args().collect();

    match args.as_slice() {
        [_, cmd] if cmd == "bench" || cmd == "benchmark" => {
            chrono_engine::run::<app::Benchmarker>()
        }
        _ => chrono_engine::run::<app::Raymarcher>(),
    }
}
