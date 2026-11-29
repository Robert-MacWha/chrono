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
    baked_distance_view: TextureView,
    baked_color_view: TextureView,
    sampler: Sampler,
    output_view: TextureView,

    bake_pass: BakePass,
    render_pass: RenderPass,

    blitter: TextureBlitter,
}

pub struct BakePass {
    pipeline: ComputePipeline,
    bind_group: BindGroup,

    baked: bool,
}

pub struct RenderPass {
    pipeline: ComputePipeline,
    bind_group: BindGroup,
}

impl RaymarchComputePipeline {
    pub fn new(
        device: &Device,
        baked_sdf_size: u32,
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

        let baked_distance_texture = device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d {
                width: baked_sdf_size,
                height: baked_sdf_size,
                depth_or_array_layers: baked_sdf_size,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D3,
            format: TextureFormat::R16Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let baked_distance_view = baked_distance_texture.create_view(&Default::default());

        let baked_color_texture = device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d {
                width: baked_sdf_size,
                height: baked_sdf_size,
                depth_or_array_layers: baked_sdf_size,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D3,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let baked_color_view = baked_color_texture.create_view(&Default::default());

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

        let sampler = device.create_sampler(&SamplerDescriptor {
            label: None,
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });

        let bake_pass = BakePass::new(
            device,
            &module,
            &constants,
            &baked_distance_view,
            &baked_color_view,
        );
        let render_pass = RenderPass::new(
            device,
            &module,
            &constants,
            &baked_distance_view,
            &baked_color_view,
            &sampler,
            &output_view,
        );

        let blitter = TextureBlitter::new(device, out_format);

        Ok(Self {
            baked_distance_view,
            baked_color_view,
            sampler,
            output_view,
            constants,
            bake_pass,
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

        self.bake_pass
            .draw(&mut pass, self.baked_distance_view.texture().size());
        self.render_pass
            .draw(&mut pass, self.output_view.texture().size());
        drop(pass);

        // Blit rendered texture to screen
        self.blitter
            .copy(device, &mut frame.encoder, &self.output_view, &frame.view);
    }
}

impl BakePass {
    pub fn new(
        device: &Device,
        module: &ShaderModule,
        constants: &Buffer,
        baked_distance_view: &TextureView,
        baked_color_view: &TextureView,
    ) -> BakePass {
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
                        format: TextureFormat::R16Float,
                        view_dimension: TextureViewDimension::D3,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::StorageTexture {
                        access: StorageTextureAccess::ReadWrite,
                        format: TextureFormat::Rgba8Unorm,
                        view_dimension: TextureViewDimension::D3,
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
            label: Some("bake"),
            layout: Some(&ppl),
            module,
            entry_point: Some("bake_sdf"),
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
                    resource: BindingResource::TextureView(baked_distance_view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(baked_color_view),
                },
            ],
        });

        BakePass {
            pipeline,
            bind_group,
            baked: false,
        }
    }

    fn draw(&mut self, pass: &mut ComputePass<'_>, baked_sdf_size: Extent3d) {
        if self.baked {
            return;
        }

        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_pipeline(&self.pipeline);

        const SDF_WORKGROUP_DIM: u32 = 4;
        pass.dispatch_workgroups(
            baked_sdf_size.width.div_ceil(SDF_WORKGROUP_DIM),
            baked_sdf_size.width.div_ceil(SDF_WORKGROUP_DIM),
            baked_sdf_size.width.div_ceil(SDF_WORKGROUP_DIM),
        );

        self.baked = true;
    }
}

impl RenderPass {
    pub fn new(
        device: &Device,
        module: &ShaderModule,
        constants: &Buffer,
        baked_distance_view: &TextureView,
        baked_color_view: &TextureView,
        sampler: &Sampler,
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
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 4,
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
                    resource: BindingResource::TextureView(baked_distance_view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(baked_color_view),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::Sampler(sampler),
                },
                BindGroupEntry {
                    binding: 4,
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
