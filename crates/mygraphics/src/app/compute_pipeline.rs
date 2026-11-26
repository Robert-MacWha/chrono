use anyhow::Result;
use glam::UVec3;
use mygraphics::engine::Frame;
use mygraphics_shaders::ShaderConstants;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, Buffer, BufferBindingType,
    BufferDescriptor, BufferUsages, ComputePipeline, ComputePipelineDescriptor, Device, Extent3d,
    PipelineLayoutDescriptor, Queue, ShaderStages, StorageTextureAccess, TextureDimension,
    TextureFormat, TextureUsages, TextureView, TextureViewDimension, include_wgsl,
    util::TextureBlitter, wgt::TextureDescriptor,
};
use winit::dpi::PhysicalSize;

pub struct RaymarchComputePipeline {
    // Renders the SDF 3d texture
    sdf: ComputePipeline,

    // Renders the SDF to the output_texture
    render: ComputePipeline,

    // 3d texture containing the SDF acceleration structure
    sdf_texture: TextureView,

    // Final output
    output_texture: TextureView,
    constants: Buffer,
    bind_group: BindGroup,

    blitter: TextureBlitter,
}

impl RaymarchComputePipeline {
    pub fn new(
        device: &Device,
        sdf_size: UVec3,
        out_format: TextureFormat,
        out_size: PhysicalSize<u32>,
    ) -> Result<Self> {
        let module = device.create_shader_module(include_wgsl!(env!("SHADER_WGSL_PATH")));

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
                        format: TextureFormat::R32Uint,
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

        let sdf_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("sdf"),
            layout: Some(&ppl),
            module: &module,
            entry_point: Some("prepare_sdf"),
            compilation_options: Default::default(),
            cache: None,
        });
        let render_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("render"),
            layout: Some(&ppl),
            module: &module,
            entry_point: Some("render"),
            compilation_options: Default::default(),
            cache: None,
        });
        let blitter = TextureBlitter::new(device, out_format);

        let constants = device.create_buffer(&BufferDescriptor {
            label: None,
            size: size_of::<ShaderConstants>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let sdf_texture = device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d {
                width: sdf_size.x,
                height: sdf_size.y,
                depth_or_array_layers: sdf_size.z,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D3,
            format: TextureFormat::R32Uint,
            usage: TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let sdf_texture_view = sdf_texture.create_view(&Default::default());

        let render_texture = device.create_texture(&TextureDescriptor {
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
        let render_texture_view = render_texture.create_view(&Default::default());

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
                    resource: BindingResource::TextureView(&sdf_texture_view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(&render_texture_view),
                },
            ],
        });

        Ok(Self {
            sdf: sdf_pipeline,
            render: render_pipeline,
            sdf_texture: sdf_texture_view,
            output_texture: render_texture_view,
            constants,
            bind_group,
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
        pass.set_bind_group(0, &self.bind_group, &[]);

        // Generate SDF cache
        const SDF_WORKGROUP_DIM: u32 = 4;
        pass.set_pipeline(&self.sdf);
        pass.dispatch_workgroups(
            self.sdf_texture
                .texture()
                .width()
                .div_ceil(SDF_WORKGROUP_DIM),
            self.sdf_texture
                .texture()
                .height()
                .div_ceil(SDF_WORKGROUP_DIM),
            self.sdf_texture
                .texture()
                .depth_or_array_layers()
                .div_ceil(SDF_WORKGROUP_DIM),
        );

        // Render SDF
        const RENDER_WORKGROUP_DIM: u32 = 8;
        pass.set_pipeline(&self.render);
        pass.dispatch_workgroups(
            self.output_texture
                .texture()
                .width()
                .div_ceil(RENDER_WORKGROUP_DIM),
            self.output_texture
                .texture()
                .height()
                .div_ceil(RENDER_WORKGROUP_DIM),
            1,
        );
        drop(pass);

        // Blit rendered texture to screen
        self.blitter.copy(
            device,
            &mut frame.encoder,
            &self.output_texture,
            &frame.view,
        );
    }
}
