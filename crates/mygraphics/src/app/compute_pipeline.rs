use anyhow::Result;
use mygraphics::engine::Frame;
use mygraphics_shaders::ShaderConstants;
use wgpu::{
    AddressMode, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, Buffer, BufferBindingType,
    BufferDescriptor, BufferUsages, ComputePass, ComputePipeline, ComputePipelineDescriptor,
    Device, Extent3d, FilterMode, PipelineLayoutDescriptor, Queue, Sampler, SamplerBindingType,
    ShaderModule, ShaderStages, StorageTextureAccess, TextureDimension, TextureFormat,
    TextureSampleType, TextureUsages, TextureView, TextureViewDimension, include_wgsl,
    util::TextureBlitter,
    wgt::{SamplerDescriptor, TextureDescriptor},
};
use winit::dpi::PhysicalSize;

#[allow(unused)]
pub struct RaymarchComputePipeline {
    constants: Buffer,

    accumulation_view: TextureView,
    output_view: TextureView,
    render_pass: RenderPass,

    blitter: TextureBlitter,
}

pub struct RenderPass {
    pipeline: ComputePipeline,
    bind_group: BindGroup,
}

impl RaymarchComputePipeline {
    pub fn new(
        device: &Device,
        out_format: TextureFormat,
        out_size: PhysicalSize<u32>,
    ) -> Result<Self> {
        let module = device.create_shader_module(include_wgsl!(env!("SHADER_WGSL_PATH")));

        let constants = device.create_buffer(&BufferDescriptor {
            label: None,
            size: size_of::<ShaderConstants>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let accumulation_texture = device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d {
                width: out_size.width,
                height: out_size.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba32Float,
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let accumulation_view = accumulation_texture.create_view(&Default::default());

        let output_texture = device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d {
                width: out_size.width,
                height: out_size.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let output_view = output_texture.create_view(&Default::default());

        let render_pass = RenderPass::new(
            device,
            &module,
            &constants,
            &accumulation_view,
            &output_view,
        );

        let blitter = TextureBlitter::new(device, out_format);

        Ok(Self {
            constants,
            accumulation_view,
            output_view,
            render_pass,
            blitter,
        })
    }

    /// Resizes the render pipeline's output texture
    pub fn resize(
        &mut self,
        device: &Device,
        out_format: TextureFormat,
        out_size: PhysicalSize<u32>,
    ) {
        todo!()
    }

    /// Updates the ShaderConstants for this pipeline
    pub fn update(&self, queue: &Queue, constants: &ShaderConstants) {
        queue.write_buffer(&self.constants, 0, bytemuck::bytes_of(constants));
    }

    pub fn draw(&mut self, device: &Device, frame: &mut Frame) {
        let mut pass = frame.compute_pass("raymarch");

        self.render_pass
            .draw(&mut pass, self.output_view.texture().size());
        drop(pass);

        // Blit rendered texture to screen
        self.blitter
            .copy(device, &mut frame.encoder, &self.output_view, &frame.view);
    }
}

impl RenderPass {
    pub fn new(
        device: &Device,
        module: &ShaderModule,
        constants: &Buffer,
        accumulation_view: &TextureView,
        output_view: &TextureView,
    ) -> RenderPass {
        let bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::StorageTexture {
                        access: StorageTextureAccess::ReadWrite,
                        format: TextureFormat::Rgba32Float,
                        view_dimension: TextureViewDimension::D2,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::StorageTexture {
                        access: StorageTextureAccess::ReadWrite,
                        format: TextureFormat::Rgba8Unorm,
                        view_dimension: TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let ppl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("render"),
            layout: Some(&ppl),
            module,
            entry_point: Some("render"),
            compilation_options: Default::default(),
            cache: None,
        });

        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &bind_group_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer(constants.as_entire_buffer_binding()),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(accumulation_view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(output_view),
                },
            ],
        });

        RenderPass {
            pipeline,
            bind_group,
        }
    }

    fn draw(&mut self, pass: &mut ComputePass<'_>, output_size: Extent3d) {
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_pipeline(&self.pipeline);

        const SDF_WORKGROUP_DIM: u32 = 4;
        pass.dispatch_workgroups(
            output_size.width.div_ceil(SDF_WORKGROUP_DIM),
            output_size.height.div_ceil(SDF_WORKGROUP_DIM),
            1,
        );
    }
}
