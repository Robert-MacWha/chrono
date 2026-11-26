use wgpu::{
    Color, CommandEncoder, ComputePass, ComputePassDescriptor, LoadOp, Operations, RenderPass,
    RenderPassColorAttachment, RenderPassDescriptor, StoreOp, TextureView,
};

/// A swapchain image being drawn to.
pub struct Frame {
    pub view: TextureView,
    pub encoder: CommandEncoder,
}

impl Frame {
    /// Begins a render pass targeting the swapchain image.
    ///
    /// `clear: None` keeps the existing contents.
    pub fn render_pass(&mut self, label: &str, clear: Option<Color>) -> RenderPass<'_> {
        self.encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &self.view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: clear.map_or(LoadOp::Load, LoadOp::Clear),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    /// Begins a compute pass
    pub fn compute_pass(&mut self, label: &str) -> ComputePass<'_> {
        self.encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        })
    }
}
