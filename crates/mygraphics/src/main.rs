mod app;

pub fn main() -> anyhow::Result<()> {
    mygraphics::engine::run::<app::Raymarcher>()
}
