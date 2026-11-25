use mygraphics_shaders::ShaderConstants;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, Buffer, BufferBindingType, BufferDescriptor, BufferUsages,
    ColorTargetState, ColorWrites, Device, FragmentState, FrontFace, MultisampleState,
    PipelineLayoutDescriptor, PolygonMode, PrimitiveState, PrimitiveTopology, Queue, RenderPass,
    RenderPipeline, RenderPipelineDescriptor, ShaderStages, TextureFormat, VertexState,
    include_wgsl,
};

/// Fullscreen-triangle raymarcher driven by a `ShaderConstants` storage buffer.
pub struct RaymarchPipeline {
    pipeline: RenderPipeline,
    constants: Buffer,
    bind_group: BindGroup,
}

impl RaymarchPipeline {
    pub fn new(device: &Device, out_format: TextureFormat) -> anyhow::Result<Self> {
        let module = device.create_shader_module(include_wgsl!(env!("SHADER_WGSL_PATH")));

        let bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("raymarch globals layout"),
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
        });
        let constants = device.create_buffer(&BufferDescriptor {
            label: Some("ShaderConstants"),
            size: size_of::<ShaderConstants>() as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("raymarch globals"),
            layout: &bind_group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: constants.as_entire_binding(),
            }],
        });

        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("raymarch layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: size_of::<ShaderConstants>() as u32,
        });

        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("raymarch"),
            layout: Some(&layout),
            vertex: VertexState {
                module: &module,
                entry_point: Some("main_vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module: &module,
                entry_point: Some("main_fs"),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format: out_format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        Ok(Self {
            pipeline,
            constants,
            bind_group,
        })
    }

    pub fn update(&self, queue: &Queue, constants: &ShaderConstants) {
        queue.write_buffer(&self.constants, 0, bytemuck::bytes_of(constants));
    }

    pub fn draw(&self, pass: &mut RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}
