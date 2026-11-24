use crate::wgpu_renderer::render_pipeline::MyRenderPipeline;
use egui_wgpu::ScreenDescriptor;
use mygraphics_shaders::ShaderConstants;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::wgt::CommandEncoderDescriptor;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, Buffer, BufferBinding, BufferBindingType,
    BufferUsages, Color, CommandBuffer, CommandEncoder, Device, LoadOp, Operations, Queue,
    RenderPassColorAttachment, RenderPassDescriptor, ShaderStages, StoreOp, TextureFormat,
    TextureView,
};

pub struct MyRenderer {
    pub device: Device,
    pub queue: Queue,
    global_bind_group_layout: GlobalBindGroupLayout,
    pipeline: MyRenderPipeline,
    ui_renderer: egui_wgpu::Renderer,
}

#[derive(Debug, Clone)]
pub struct GlobalBindGroupLayout(pub BindGroupLayout);

#[derive(Debug, Clone)]
pub struct GlobalBindGroup(pub BindGroup);

impl MyRenderer {
    pub fn new(device: Device, queue: Queue, out_format: TextureFormat) -> anyhow::Result<Self> {
        let global_bind_group_layout = GlobalBindGroupLayout::new(&device);
        let pipeline = MyRenderPipeline::new(&device, &global_bind_group_layout, out_format)?;
        let ui_renderer = egui_wgpu::Renderer::new(&device, out_format, Default::default());

        Ok(Self {
            global_bind_group_layout,
            pipeline,
            ui_renderer,
            device,
            queue,
        })
    }

    pub fn render(
        &mut self,
        shader_constants: &ShaderConstants,
        output: TextureView,
        ui_ctx: &egui::Context,
        ui: egui::FullOutput,
    ) -> anyhow::Result<()> {
        let global_bind_group = self
            .global_bind_group_layout
            .create(&self.device, shader_constants);

        let mut cmd = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("main draw"),
            });

        let mut rpass = cmd.begin_render_pass(&RenderPassDescriptor {
            label: Some("main renderpass"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &output,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        self.pipeline.draw(&mut rpass, &global_bind_group);
        drop(rpass);

        let ui_cmds = self.draw_ui(&mut cmd, &output, ui_ctx, ui);
        self.queue
            .submit(ui_cmds.into_iter().chain(std::iter::once(cmd.finish())));
        Ok(())
    }

    /// Draws the egui output on top of `output`.  Returns command buffers that
    /// must be submitted before `cmd`.
    fn draw_ui(
        &mut self,
        cmd: &mut CommandEncoder,
        output: &TextureView,
        ui_ctx: &egui::Context,
        mut ui: egui::FullOutput,
    ) -> Vec<CommandBuffer> {
        let size = output.texture().size();
        let screen = ScreenDescriptor {
            size_in_pixels: [size.width, size.height],
            pixels_per_point: ui.pixels_per_point,
        };
        let primitives = ui_ctx.tessellate(ui.shapes, ui.pixels_per_point);

        for (id, deltas) in ui.textures_delta.set.drain() {
            for delta in deltas {
                self.ui_renderer
                    .update_texture(&self.device, &self.queue, id, &delta);
            }
        }
        let ui_cmds =
            self.ui_renderer
                .update_buffers(&self.device, &self.queue, cmd, &primitives, &screen);

        let mut rpass = cmd
            .begin_render_pass(&RenderPassDescriptor {
                label: Some("ui renderpass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: output,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            })
            .forget_lifetime();
        self.ui_renderer.render(&mut rpass, &primitives, &screen);
        drop(rpass);

        for id in ui.textures_delta.free.drain() {
            self.ui_renderer.free_texture(&id);
        }
        ui_cmds
    }
}

impl GlobalBindGroupLayout {
    pub fn new(device: &Device) -> Self {
        Self(device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("GlobalBindGroupLayout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        }))
    }

    pub fn create(&self, device: &Device, shader_constants: &ShaderConstants) -> GlobalBindGroup {
        let shader_constants = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("ShaderConstants"),
            contents: bytemuck::bytes_of(shader_constants),
            usage: BufferUsages::STORAGE,
        });
        self.create_from_buffer(device, &shader_constants)
    }

    pub fn create_from_buffer(
        &self,
        device: &Device,
        shader_constants: &Buffer,
    ) -> GlobalBindGroup {
        GlobalBindGroup(device.create_bind_group(&BindGroupDescriptor {
            label: Some("GlobalBindGroup"),
            layout: &self.0,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer(BufferBinding {
                    buffer: shader_constants,
                    offset: 0,
                    size: None,
                }),
            }],
        }))
    }
}
