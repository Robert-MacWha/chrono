use std::sync::{
    Arc,
    atomic::{AtomicU32, Ordering},
};

use anyhow::Result;
use chrono_engine::{Frame, GameState};
use glam::{Vec3A, Vec4};
use shaders::ShaderConstants;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, Buffer, BufferBindingType,
    BufferDescriptor, BufferUsages, ComputePass, ComputePipeline, ComputePipelineDescriptor,
    Device, Extent3d, PipelineLayoutDescriptor, PollType, Queue, ShaderModule, ShaderStages,
    StorageTextureAccess, TextureDimension, TextureFormat, TextureUsages, TextureView,
    TextureViewDimension, include_wgsl,
    util::{DownloadBuffer, TextureBlitter},
    wgt::TextureDescriptor,
};
use winit::dpi::PhysicalSize;

#[allow(unused)]
pub struct RaymarchPipeline {
    constants: Buffer,

    // (uv -> voxel_slot)
    screen_to_voxel_view: TextureView,
    // HashSet(voxel_slot)
    voxels_buffer: Buffer,
    // HashMap(slot -> last seen frame)
    last_seen_buffer: Buffer,

    // Count of live voxels
    // [workgroups, 1, 1, count]
    live_count_buffer: Buffer,
    // Count of missed slots
    miss_count_buffer: Buffer,
    // List of live voxels, containing their slot
    live_list_buffer: Buffer,

    // HashMap(slot -> (position))
    voxel_position_buffer: Buffer,
    // HashMap(slot -> accumulated color)
    voxel_accumulator_buffer: Buffer,
    // HashMap(slot -> color)
    voxel_color_buffer: Buffer,

    output_view: TextureView,

    screen_to_voxel_pass: ScreenToVoxelPass,
    voxel_shade_pass: VoxelShadePass,
    voxel_resolve_pass: VoxelResolvePass,
    render_pass: RenderPass,

    blitter: TextureBlitter,

    live_count: Arc<AtomicU32>,
    miss_count: Arc<AtomicU32>,
}

pub struct ScreenToVoxelPass {
    pipeline: ComputePipeline,
    bind_group: BindGroup,
}

pub struct VoxelShadePass {
    pipeline: ComputePipeline,
    bind_group: BindGroup,
}

pub struct VoxelResolvePass {
    pipeline: ComputePipeline,
    bind_group: BindGroup,
}

pub struct RenderPass {
    pipeline: ComputePipeline,
    bind_group: BindGroup,
}

impl RaymarchPipeline {
    pub fn new(
        device: &Device,
        out_format: TextureFormat,
        out_size: PhysicalSize<u32>,
        voxel_buffer_capacity: u32,
        live_buffer_capacity: u32,
    ) -> Result<Self> {
        let module = device.create_shader_module(include_wgsl!(env!("SHADER_WGSL_PATH")));

        let constants = device.create_buffer(&BufferDescriptor {
            label: None,
            size: size_of::<ShaderConstants>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let screen_to_voxel_texture = device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d {
                width: out_size.width,
                height: out_size.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::R32Uint,
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let screen_to_voxel_view = screen_to_voxel_texture.create_view(&Default::default());

        let voxels_buffer = device.create_buffer(&BufferDescriptor {
            label: None,
            size: (voxel_buffer_capacity as usize * size_of::<u32>()) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let last_seen_buffer = device.create_buffer(&BufferDescriptor {
            label: None,
            size: (voxel_buffer_capacity as usize * size_of::<u32>()) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let live_count_buffer = device.create_buffer(&BufferDescriptor {
            label: None,
            size: (4 * size_of::<u32>()) as u64,
            usage: BufferUsages::STORAGE
                | BufferUsages::COPY_SRC
                | BufferUsages::COPY_DST
                | BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let miss_count_buffer = device.create_buffer(&BufferDescriptor {
            label: None,
            size: (size_of::<u32>()) as u64,
            usage: BufferUsages::STORAGE
                | BufferUsages::COPY_SRC
                | BufferUsages::COPY_DST
                | BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });

        let live_list_buffer = device.create_buffer(&BufferDescriptor {
            label: None,
            size: (live_buffer_capacity as usize * size_of::<u32>()) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let voxel_position_buffer = device.create_buffer(&BufferDescriptor {
            label: None,
            size: (voxel_buffer_capacity as usize * size_of::<Vec3A>()) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let voxel_accumulator_buffer = device.create_buffer(&BufferDescriptor {
            label: None,
            size: (voxel_buffer_capacity as usize * size_of::<u32>() * 4) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let voxel_color_buffer = device.create_buffer(&BufferDescriptor {
            label: None,
            size: (voxel_buffer_capacity as usize * size_of::<Vec4>()) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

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

        let screen_to_voxel_pass = ScreenToVoxelPass::new(
            device,
            &module,
            &constants,
            &screen_to_voxel_view,
            &voxels_buffer,
            &last_seen_buffer,
            &live_count_buffer,
            &miss_count_buffer,
            &live_list_buffer,
            &voxel_position_buffer,
            &voxel_color_buffer,
        );
        let voxel_shade_pass = VoxelShadePass::new(
            device,
            &module,
            &constants,
            &voxels_buffer,
            &live_count_buffer,
            &live_list_buffer,
            &voxel_position_buffer,
            &voxel_accumulator_buffer,
            &voxel_color_buffer,
        );
        let voxel_resolve_pass = VoxelResolvePass::new(
            device,
            &module,
            &live_count_buffer,
            &live_list_buffer,
            &voxel_accumulator_buffer,
            &voxel_color_buffer,
        );
        let render_pass = RenderPass::new(
            device,
            &module,
            &constants,
            &screen_to_voxel_view,
            &voxel_color_buffer,
            &output_view,
        );

        let blitter = TextureBlitter::new(device, out_format);

        Ok(Self {
            constants,
            screen_to_voxel_view,
            voxels_buffer,
            last_seen_buffer,
            live_count_buffer,
            miss_count_buffer,
            live_list_buffer,
            voxel_position_buffer,
            voxel_accumulator_buffer,
            voxel_color_buffer,
            output_view,
            screen_to_voxel_pass,
            voxel_shade_pass,
            voxel_resolve_pass,
            render_pass,
            blitter,
            live_count: Arc::default(),
            miss_count: Arc::default(),
        })
    }

    /// Returns the number of live voxels
    pub fn live_count(&self) -> u32 {
        self.live_count.load(Ordering::Relaxed)
    }

    /// Returns the number of missed voxel slots
    pub fn miss_count(&self) -> u32 {
        self.miss_count.load(Ordering::Relaxed)
    }

    /// Resizes the render pipeline's output texture
    #[expect(unused)]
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

    pub fn draw(&mut self, state: &GameState, frame: &mut Frame) {
        self.load_live_count(&state.device, &state.queue);
        self.load_miss_count(&state.device, &state.queue);

        // Clear per-frame accumulator buffer
        frame
            .encoder
            .clear_buffer(&self.voxel_accumulator_buffer, 0, None);
        // Clear live count
        state.queue.write_buffer(
            &self.live_count_buffer,
            0,
            bytemuck::cast_slice(&[0u32, 1, 1, 0]),
        );

        // Run render passes
        {
            let mut scope = state.profiler.scope("raymarch", &mut frame.encoder);
            {
                let mut pass = scope.scoped_compute_pass("screen_to_voxel");
                self.screen_to_voxel_pass
                    .draw(&mut pass, self.output_view.texture().size());
            }
            {
                let mut pass = scope.scoped_compute_pass("shade_voxel");
                self.voxel_shade_pass
                    .draw(&mut pass, &self.live_count_buffer);
            }
            {
                let mut pass = scope.scoped_compute_pass("resolve_voxel");
                self.voxel_resolve_pass
                    .draw(&mut pass, &self.live_count_buffer);
            }
            {
                let mut pass = scope.scoped_compute_pass("render");
                self.render_pass
                    .draw(&mut pass, self.output_view.texture().size());
            }
        }

        // Blit rendered texture to screen
        self.blitter.copy(
            &state.device,
            &mut frame.encoder,
            &self.output_view,
            &frame.view,
        );
    }

    fn load_live_count(&self, device: &Device, queue: &Queue) {
        let count = self.live_count.clone();
        DownloadBuffer::read_buffer(
            device,
            queue,
            &self.live_count_buffer.slice(12..16),
            move |result| {
                if let Ok(bytes) = result {
                    count.store(bytemuck::pod_read_unaligned(&bytes), Ordering::Relaxed);
                }
            },
        );
        let _ = device.poll(PollType::Poll);
    }

    fn load_miss_count(&self, device: &Device, queue: &Queue) {
        let count = self.miss_count.clone();
        DownloadBuffer::read_buffer(
            device,
            queue,
            &self.miss_count_buffer.slice(0..4),
            move |result| {
                if let Ok(bytes) = result {
                    count.store(bytemuck::pod_read_unaligned(&bytes), Ordering::Relaxed);
                }
            },
        );
        let _ = device.poll(PollType::Poll);
    }
}

impl ScreenToVoxelPass {
    pub fn new(
        device: &Device,
        module: &ShaderModule,
        constants: &Buffer,
        screen_to_voxel_view: &TextureView,
        voxels_buffer: &Buffer,
        last_seen_buffer: &Buffer,
        live_count_buffer: &Buffer,
        miss_count_buffer: &Buffer,
        live_list_buffer: &Buffer,
        voxel_position_buffer: &Buffer,
        voxel_color_buffer: &Buffer,
    ) -> ScreenToVoxelPass {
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
                        view_dimension: TextureViewDimension::D2,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 5,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 6,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 7,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 8,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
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
            label: Some("screen_to_voxel"),
            layout: Some(&ppl),
            module,
            entry_point: Some("screen_to_voxel"),
            compilation_options: Default::default(),
            cache: None,
        });

        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &bind_group_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: constants.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(screen_to_voxel_view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: voxels_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: last_seen_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: live_count_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: miss_count_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 6,
                    resource: live_list_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 7,
                    resource: voxel_position_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 8,
                    resource: voxel_color_buffer.as_entire_binding(),
                },
            ],
        });

        ScreenToVoxelPass {
            pipeline,
            bind_group,
        }
    }

    fn draw(&mut self, pass: &mut ComputePass<'_>, output_size: Extent3d) {
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_pipeline(&self.pipeline);

        const SDF_WORKGROUP_DIM: u32 = 8;
        pass.dispatch_workgroups(
            output_size.width.div_ceil(SDF_WORKGROUP_DIM),
            output_size.height.div_ceil(SDF_WORKGROUP_DIM),
            1,
        );
    }
}

impl VoxelShadePass {
    pub fn new(
        device: &Device,
        module: &ShaderModule,
        constants: &Buffer,
        voxels_buffer: &Buffer,
        live_count_buffer: &Buffer,
        live_list_buffer: &Buffer,
        voxel_position_buffer: &Buffer,
        voxel_accumulator_buffer: &Buffer,
        voxel_color_buffer: &Buffer,
    ) -> VoxelShadePass {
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
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 5,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 6,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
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
            label: Some("shade_voxel"),
            layout: Some(&ppl),
            module,
            entry_point: Some("shade_voxel"),
            compilation_options: Default::default(),
            cache: None,
        });

        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &bind_group_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: constants.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: voxels_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: live_count_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: live_list_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: voxel_position_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: voxel_accumulator_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 6,
                    resource: voxel_color_buffer.as_entire_binding(),
                },
            ],
        });

        VoxelShadePass {
            pipeline,
            bind_group,
        }
    }

    fn draw(&mut self, pass: &mut ComputePass<'_>, live_count_buffer: &Buffer) {
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_pipeline(&self.pipeline);

        pass.dispatch_workgroups_indirect(live_count_buffer, 0);
    }
}

impl VoxelResolvePass {
    pub fn new(
        device: &Device,
        module: &ShaderModule,
        live_count_buffer: &Buffer,
        live_list_buffer: &Buffer,
        voxel_accumulator_buffer: &Buffer,
        voxel_color_buffer: &Buffer,
    ) -> VoxelResolvePass {
        let bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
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
            label: Some("resolve_voxel"),
            layout: Some(&ppl),
            module,
            entry_point: Some("resolve_voxel"),
            compilation_options: Default::default(),
            cache: None,
        });

        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &bind_group_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: live_count_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: live_list_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: voxel_accumulator_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: voxel_color_buffer.as_entire_binding(),
                },
            ],
        });

        VoxelResolvePass {
            pipeline,
            bind_group,
        }
    }

    fn draw(&mut self, pass: &mut ComputePass<'_>, live_count_buffer: &Buffer) {
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_pipeline(&self.pipeline);

        pass.dispatch_workgroups_indirect(live_count_buffer, 0);
    }
}

impl RenderPass {
    pub fn new(
        device: &Device,
        module: &ShaderModule,
        constants: &Buffer,
        screen_to_voxel_view: &TextureView,
        voxel_color_buffer: &Buffer,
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
                        format: TextureFormat::R32Uint,
                        view_dimension: TextureViewDimension::D2,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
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
                    resource: constants.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(screen_to_voxel_view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: voxel_color_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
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

        const SDF_WORKGROUP_DIM: u32 = 8;
        pass.dispatch_workgroups(
            output_size.width.div_ceil(SDF_WORKGROUP_DIM),
            output_size.height.div_ceil(SDF_WORKGROUP_DIM),
            1,
        );
    }
}
