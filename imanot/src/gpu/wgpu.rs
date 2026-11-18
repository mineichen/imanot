//! WebGPU, Vulkan, Metal, DX12 and WebGL2 through `egui-wgpu`.

use std::{
    collections::HashMap,
    num::NonZeroU32,
    sync::{
        Arc, Mutex, OnceLock, PoisonError, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use egui_wgpu::wgpu;
use futures::FutureExt as _;

use super::{
    GpuBackend, ReadbackRequest, Shader, ShaderCode, ShaderId,
    image::{self, ImageFrame, TextureLayout},
    mask::{HEADER_SIZE, INSTANCE_SIZE, MaskFrame, UNIFORM_SIZE, VERTICES_PER_INSTANCE},
    readback::{readback_size, unpadded},
    sealed,
};

/// eframe's `wgpu` renderer. Needs [`Wgpu::register`] once.
pub struct Wgpu;

impl sealed::Sealed for Wgpu {}

impl Wgpu {
    /// Prepares the renderer of `render_state` to draw imanot's content.
    /// Call it once, when eframe hands out the render state (the
    /// `CreationContext` of the app).
    ///
    /// A paint callback must match egui's render pass, which egui-wgpu
    /// doesn't tell its callbacks: pass the options eframe was configured
    /// with (multisampling and depth buffer).
    pub fn register(render_state: &egui_wgpu::RenderState, options: &egui_wgpu::RendererOptions) {
        Self::register_renderer(
            &render_state.device,
            render_state.target_format,
            options,
            &mut render_state.renderer.write(),
        );
    }

    /// Like [`Wgpu::register`], for an [`egui_wgpu::Renderer`] without
    /// eframe: created with `target_format` and `options`.
    pub fn register_renderer(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        options: &egui_wgpu::RendererOptions,
        renderer: &mut egui_wgpu::Renderer,
    ) {
        let resources = &mut renderer.callback_resources;
        resources.insert(MaskPipeline::new(device, target_format, options));
        resources.insert(ImagePipelines::new(device, target_format, options));
    }
}

impl GpuBackend for Wgpu {
    type MaskBuffer = WgpuMasks;
    type ImageBuffer = WgpuImage;

    fn mask_callback(buffer: Arc<WgpuMasks>, frame: MaskFrame) -> egui::PaintCallback {
        egui_wgpu::Callback::new_paint_callback(frame.rect, MaskCallback { buffer, frame })
    }

    fn image_callback(buffer: Arc<WgpuImage>, frame: ImageFrame) -> egui::PaintCallback {
        egui_wgpu::Callback::new_paint_callback(frame.rect, ImageCallback { buffer, frame })
    }

    fn readback_callback(
        buffer: Arc<WgpuImage>,
        frame: ImageFrame,
        request: ReadbackRequest,
    ) -> egui::PaintCallback {
        egui_wgpu::Callback::new_paint_callback(
            frame.rect,
            ReadbackCallback {
                buffer,
                frame,
                request: Mutex::new(Some(request)),
            },
        )
    }

    /// wgpu frees the texture once it is dropped and no longer in use
    fn release_callback(_buffer: Arc<WgpuImage>, _rect: egui::Rect) -> Option<egui::PaintCallback> {
        None
    }
}

const UNREGISTERED: &str = "imanot can't draw: call imanot::gpu::Wgpu::register first";

/// Logs that [`Wgpu::register`] wasn't called, once
fn log_unregistered() {
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if !LOGGED.swap(true, Ordering::Relaxed) {
        log::error!("{UNREGISTERED}");
    }
}

/// Whether the calls within an error scope succeeded. Errors are fatal unless
/// captured, but a large image may not fit and the code of a shader may have
/// errors. Known right away natively, later on the web (WebGPU): what failed
/// must not be used, as it would fail egui's render pass.
#[derive(Clone)]
struct Check(Arc<OnceLock<Result<(), String>>>);

impl Check {
    /// Of `scope`, an error is logged as `{what}: {error}`. On the web, `ctx`
    /// is repainted once it's known.
    fn pop(scope: wgpu::ErrorScopeGuard, what: String, ctx: &egui::Context) -> Self {
        let check = Self(Arc::default());
        let outcome = check.0.clone();
        let resolve = move |error: Option<wgpu::Error>| {
            let result = error.map_or(Ok(()), |error| {
                let error = format!("{what}: {error}");
                log::error!("{error}");
                Err(error)
            });
            // Resolved once
            let _ = outcome.set(result);
        };
        let mut future = Box::pin(scope.pop());
        match (&mut future).now_or_never() {
            Some(error) => resolve(error),
            None => {
                #[cfg(target_arch = "wasm32")]
                {
                    let ctx = ctx.clone();
                    wasm_bindgen_futures::spawn_local(async move {
                        resolve(future.await);
                        ctx.request_repaint();
                    });
                }
                // Native error scopes are resolved right away
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let _ = ctx;
                    resolve(futures::executor::block_on(future));
                }
            }
        }
        check
    }

    /// `Ok(true)` if the calls succeeded, `Ok(false)` while it's not known
    fn state(&self) -> Result<bool, String> {
        match self.0.get() {
            None => Ok(false),
            Some(Ok(())) => Ok(true),
            Some(Err(e)) => Err(e.clone()),
        }
    }
}

/// The viewport `paint` gets, see `egui_wgpu::Renderer::render`
fn viewport(
    rect: egui::Rect,
    screen: &egui_wgpu::ScreenDescriptor,
) -> egui::epaint::ViewportInPixels {
    egui::PaintCallbackInfo {
        viewport: rect,
        clip_rect: rect,
        pixels_per_point: screen.pixels_per_point,
        screen_size_px: screen.size_in_pixels,
    }
    .viewport_in_pixels()
}

/// Buffers of one [`State`](crate::State)'s masks, created by the first paint.
#[derive(Default)]
pub struct WgpuMasks(Mutex<Option<MaskBuffers>>);

struct MaskBuffers {
    uniforms: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    /// Possibly larger than the instances, see [`create_instance_buffer`]
    instances: wgpu::Buffer,
    /// [`MaskFrame::revision`] of the uploaded instances and layers
    uploaded: Option<u64>,
    /// Start of `uniforms`, which only changes with pan, zoom, hover,
    /// settings and the number of layers
    uploaded_header: Option<[u8; HEADER_SIZE]>,
}

impl MaskBuffers {
    fn new(device: &wgpu::Device, pipeline: &MaskPipeline, frame: &MaskFrame) -> Self {
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("imanot_mask_uniforms"),
            size: UNIFORM_SIZE as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("imanot_mask_bind_group"),
            layout: &pipeline.bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            }],
        });
        Self {
            uniforms,
            bind_group,
            instances: create_instance_buffer(device, frame.instances().len()),
            uploaded: None,
            uploaded_header: None,
        }
    }

    fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &MaskFrame,
        header: [u8; HEADER_SIZE],
    ) {
        if self.uploaded_header != Some(header) {
            queue.write_buffer(&self.uniforms, 0, &header);
            self.uploaded_header = Some(header);
        }
        if self.uploaded == Some(frame.revision) {
            return;
        }
        let instances = frame.instances();
        let (size, len) = (self.instances.size(), instances.len() as u64);
        // Too small, or wasting GPU memory after the masks shrank
        if size < len || size > len + len / 2 {
            self.instances = create_instance_buffer(device, instances.len());
        }
        queue.write_buffer(&self.instances, 0, instances);
        queue.write_buffer(&self.uniforms, HEADER_SIZE as u64, frame.layers());
        self.uploaded = Some(frame.revision);
    }
}

fn create_instance_buffer(device: &wgpu::Device, len: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("imanot_mask_instances"),
        // A little room to grow as masks are edited, not to recreate the
        // buffer for every stroke
        size: (len + len / 8).max(INSTANCE_SIZE).next_multiple_of(4) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

struct MaskCallback {
    buffer: Arc<WgpuMasks>,
    frame: MaskFrame,
}

impl egui_wgpu::CallbackTrait for MaskCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(pipeline) = resources.get::<MaskPipeline>() else {
            log_unregistered();
            return Vec::new();
        };
        let viewport = viewport(self.frame.rect, screen);
        let Some(header) = self.frame.header(&viewport, screen.pixels_per_point) else {
            return Vec::new();
        };
        let mut buffers = self.buffer.0.lock().unwrap_or_else(PoisonError::into_inner);
        let buffers =
            buffers.get_or_insert_with(|| MaskBuffers::new(device, pipeline, &self.frame));
        buffers.update(device, queue, &self.frame, header);
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        let buffers = self.buffer.0.lock().unwrap_or_else(PoisonError::into_inner);
        let (Some(pipeline), Some(buffers)) = (resources.get::<MaskPipeline>(), buffers.as_ref())
        else {
            return;
        };
        // Uploaded by `prepare`, unless it had nothing to draw
        if buffers.uploaded != Some(self.frame.revision) {
            return;
        }
        render_pass.set_pipeline(&pipeline.pipeline);
        render_pass.set_bind_group(0, &buffers.bind_group, &[]);
        render_pass.set_vertex_buffer(0, buffers.instances.slice(..));
        render_pass.draw(0..VERTICES_PER_INSTANCE, 0..self.frame.instance_count());
    }
}

/// Same render pass as egui's own pipeline, so the same attachments
fn depth_stencil(options: &egui_wgpu::RendererOptions) -> Option<wgpu::DepthStencilState> {
    options
        .depth_stencil_format
        .map(|format| wgpu::DepthStencilState {
            format,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        })
}

fn multisample(options: &egui_wgpu::RendererOptions) -> wgpu::MultisampleState {
    wgpu::MultisampleState {
        count: options.msaa_samples.max(1),
        mask: !0,
        alpha_to_coverage_enabled: false,
    }
}

/// Into `target_format` with premultiplied alpha, like egui's own shapes
fn color_target(target_format: wgpu::TextureFormat) -> wgpu::ColorTargetState {
    wgpu::ColorTargetState {
        format: target_format,
        blend: Some(wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::OneMinusDstAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        }),
        write_mask: wgpu::ColorWrites::ALL,
    }
}

/// The fragment entry point for `target_format`, like egui's own shapes
fn fragment_entry_point(target_format: wgpu::TextureFormat) -> &'static str {
    if target_format.is_srgb() {
        "fs_main_linear_framebuffer"
    } else {
        "fs_main_gamma_framebuffer"
    }
}

/// Shared by all states drawn by one renderer, see [`Wgpu::register`].
struct MaskPipeline {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl MaskPipeline {
    fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        options: &egui_wgpu::RendererOptions,
    ) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("imanot_mask"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader/mask.wgsl").into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("imanot_mask_bind_group_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(UNIFORM_SIZE as u64),
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("imanot_mask_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("imanot_mask_pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: INSTANCE_SIZE as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    // The fields of `Instance`: `x`, then `y`
                    attributes: &wgpu::vertex_attr_array![0 => Uint16x4, 1 => Uint16x2],
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..wgpu::PrimitiveState::default()
            },
            depth_stencil: depth_stencil(options),
            multisample: multisample(options),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(fragment_entry_point(target_format)),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(color_target(target_format))],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            bind_group_layout,
        }
    }
}

/// The texture and buffers of one [`State`](crate::State)'s image, created by
/// the first paint.
#[derive(Default)]
pub struct WgpuImage(Mutex<Option<ImageBuffers>>);

struct ImageBuffers {
    uniforms: wgpu::Buffer,
    /// Or why the pixels don't fit (logged once). Set by the first upload.
    texture: Option<Result<ImageTexture, String>>,
    /// [`ImageFrame::revision`] of the uploaded pixels (or of those which
    /// didn't fit)
    uploaded: Option<u64>,
    /// The uniform block of the shader drawing, set by the first upload
    shader_uniforms: Option<ShaderUniforms>,
}

/// The uniform block of a shader, group 1 of its pipeline
struct ShaderUniforms {
    /// Of the size the shader's settings write
    buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    /// The hash of the uploaded block
    uploaded: u64,
}

struct ImageTexture {
    /// Holds the pixels, see [`TextureLayout`]
    texture: wgpu::Texture,
    layout: TextureLayout,
    /// The uniforms and the texture
    bind_group: wgpu::BindGroup,
    /// Whether there was memory for the texture, and whether the bind group
    /// is valid
    checks: [Check; 2],
}

impl ImageTexture {
    /// `Ok(true)` if it can be used, `Ok(false)` while that's not known
    fn state(&self) -> Result<bool, String> {
        let [memory, valid] = &self.checks;
        Ok(memory.state()? && valid.state()?)
    }
}

impl ImageBuffers {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            uniforms: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("imanot_image_uniforms"),
                size: image::UNIFORM_SIZE as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            texture: None,
            uploaded: None,
            shader_uniforms: None,
        }
    }

    /// Uploads the shader's uniforms of `frame` unless they are already, into
    /// a buffer of their size bound by `layout` (see
    /// [`ImagePipelines::shader_bind_group_layout`])
    fn upload_shader_uniforms(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        frame: &ImageFrame,
    ) {
        let block = frame.shader_uniforms();
        let key = block.hash();
        let size = shader_uniforms_size(frame);
        match &mut self.shader_uniforms {
            Some(current) if current.buffer.size() == size => {
                if current.uploaded != key {
                    queue.write_buffer(&current.buffer, 0, block.bytes());
                    current.uploaded = key;
                }
            }
            // Of another size, the bind group (and its layout) as well
            slot => {
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("imanot_shader_uniforms"),
                    size,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&buffer, 0, block.bytes());
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("imanot_shader_uniforms"),
                    layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    }],
                });
                *slot = Some(ShaderUniforms {
                    buffer,
                    bind_group,
                    uploaded: key,
                });
            }
        }
    }

    /// The bind group of the shader's uniforms of `frame`, if they are
    /// uploaded
    fn shader_bind_group(&self, frame: &ImageFrame) -> Option<&wgpu::BindGroup> {
        let key = frame.shader_uniforms().hash();
        self.shader_uniforms
            .as_ref()
            .filter(|uniforms| uniforms.uploaded == key)
            .map(|uniforms| &uniforms.bind_group)
    }

    /// Uploads the pixels of `frame` unless they are already, into a texture
    /// of their size. Its layout, `None` while it's not known whether there
    /// was memory for it, or why the pixels don't fit.
    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bind_group_layout: &wgpu::BindGroupLayout,
        frame: &ImageFrame,
    ) -> Result<Option<TextureLayout>, String> {
        if self.uploaded != Some(frame.revision()) {
            self.uploaded = Some(frame.revision());
            let layout =
                TextureLayout::new(frame.image(), device.limits().max_texture_dimension_2d)
                    .map_err(|e| e.to_string());
            let current = match &self.texture {
                Some(Ok(texture)) if texture.state().is_ok() => Some(texture.layout),
                _ => None,
            };
            if current.is_none() || current != layout.as_ref().ok().copied() {
                // Before creating the new one: the GPU needs to hold one image only
                self.texture = None;
                let texture = layout
                    .map(|layout| {
                        self.create_texture(device, bind_group_layout, layout, frame.ctx())
                    })
                    .map_err(|e| format!("The image can't be drawn: {e}"));
                if let Err(e) = &texture {
                    log::error!("{e}");
                }
                self.texture = Some(texture);
            }
            // Not into an invalid texture, which would be an error. Into one
            // that may turn out invalid on the web, which only logs one.
            if let Some(Ok(texture)) = &self.texture
                && texture.state().is_ok()
            {
                let layout = texture.layout;
                for rows in layout.uploads(frame.image()) {
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &texture.texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d {
                                x: 0,
                                y: rows.y,
                                z: 0,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        rows.bytes(),
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(layout.row_bytes() as u32),
                            rows_per_image: Some(rows.count),
                        },
                        wgpu::Extent3d {
                            width: layout.width,
                            height: rows.count,
                            depth_or_array_layers: 1,
                        },
                    );
                }
            }
        }
        match &self.texture {
            Some(Ok(texture)) => Ok(texture.state()?.then_some(texture.layout)),
            Some(Err(e)) => Err(e.clone()),
            None => Err("Not uploaded".to_owned()),
        }
    }

    fn create_texture(
        &self,
        device: &wgpu::Device,
        bind_group_layout: &wgpu::BindGroupLayout,
        layout: TextureLayout,
        ctx: &egui::Context,
    ) -> ImageTexture {
        // A large image may not fit. Then the view and the bind group are
        // invalid as well.
        let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let valid = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("imanot_image"),
            size: wgpu::Extent3d {
                width: layout.width,
                height: layout.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            // The bytes of the pixels, four per texel
            format: wgpu::TextureFormat::Rgba8Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("imanot_image_bind_group"),
            layout: bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        let what = "The image can't be drawn";
        // The inner scope first
        let valid = Check::pop(valid, what.to_owned(), ctx);
        let memory = Check::pop(memory, what.to_owned(), ctx);
        ImageTexture {
            texture,
            layout,
            bind_group,
            checks: [memory, valid],
        }
    }
}

struct ImageCallback {
    buffer: Arc<WgpuImage>,
    frame: ImageFrame,
}

impl egui_wgpu::CallbackTrait for ImageCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if READBACKS_IN_FLIGHT.load(Ordering::Relaxed) > 0 {
            // Maps their buffers once the GPU is done (a no-op on the web,
            // where the browser does), until then another frame polls
            let _ = device.poll(wgpu::PollType::Poll);
            self.frame.ctx().request_repaint();
        }
        let Some(pipelines) = resources.get_mut::<ImagePipelines>() else {
            log_unregistered();
            self.frame.failed(UNREGISTERED);
            return Vec::new();
        };
        match pipelines.prepare(device, &self.frame, false) {
            Ok(true) => {}
            // Drawn once the pipeline is known to work, see `Check`
            Ok(false) => return Vec::new(),
            Err(e) => {
                self.frame.shader_failed(e);
                return Vec::new();
            }
        }
        let mut buffers = self.buffer.0.lock().unwrap_or_else(PoisonError::into_inner);
        let buffers = buffers.get_or_insert_with(|| ImageBuffers::new(device));
        let layout = match buffers.upload(device, queue, &pipelines.bind_group_layout, &self.frame)
        {
            Ok(Some(layout)) => layout,
            // Like the pipeline
            Ok(None) => return Vec::new(),
            Err(e) => {
                self.frame.failed(e);
                return Vec::new();
            }
        };
        // Made with the pipeline
        if let Some(shader_layout) = pipelines.shader_bind_group_layout(&self.frame) {
            buffers.upload_shader_uniforms(device, queue, shader_layout, &self.frame);
        }
        let viewport = viewport(self.frame.rect, screen);
        if let Some(uniforms) = self
            .frame
            .uniforms(&layout, &viewport, screen.pixels_per_point)
        {
            queue.write_buffer(&buffers.uniforms, 0, &uniforms);
        }
        self.frame.drawn();
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        let buffers = self.buffer.0.lock().unwrap_or_else(PoisonError::into_inner);
        let (Some(pipelines), Some(buffers)) =
            (resources.get::<ImagePipelines>(), buffers.as_ref())
        else {
            return;
        };
        // Uploaded by `prepare`, unless it had nothing to draw. Only what is
        // known to work, anything else would fail the render pass.
        let (Some(pipeline), Some(Ok(texture)), Some(shader_uniforms), true) = (
            pipelines.working(&self.frame, false),
            &buffers.texture,
            buffers.shader_bind_group(&self.frame),
            buffers.uploaded == Some(self.frame.revision()),
        ) else {
            return;
        };
        if texture.state() != Ok(true) {
            return;
        }
        render_pass.set_pipeline(pipeline);
        render_pass.set_bind_group(0, &texture.bind_group, &[]);
        render_pass.set_bind_group(1, shader_uniforms, &[]);
        render_pass.draw(0..image::VERTICES, 0..1);
    }
}

/// Shared by all states drawn by one renderer, see [`Wgpu::register`]: what
/// image pipelines have in common, and the pipelines of each shader.
struct ImagePipelines {
    /// Group 0: imanot's uniforms and the texture
    bind_group_layout: wgpu::BindGroupLayout,
    /// By bytes of the shader's uniform block (group 1), created by the first
    /// pipeline binding as many
    shader_layouts: HashMap<u64, ShaderLayout>,
    /// Of egui's render pass
    target: PipelineTarget,
    /// By shader and bytes of its uniforms, created by its first frame
    pipelines: HashMap<(ShaderId, u64), ShaderPipeline>,
    /// Into a texture to read back, like `pipelines`, created by the first
    /// readback
    readback: HashMap<(ShaderId, u64), ShaderPipeline>,
}

/// For the uniforms a shader's settings write: a shader whose block is larger
/// fails validation when its pipeline is created (not later, when drawing
/// would fail egui's render pass)
struct ShaderLayout {
    /// Group 1, one uniform buffer of exactly as many bytes
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
}

impl ShaderLayout {
    fn new(device: &wgpu::Device, image: &wgpu::BindGroupLayout, size: u64) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("imanot_shader_uniforms_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(size),
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("imanot_image_pipeline_layout"),
            bind_group_layouts: &[Some(image), Some(&bind_group_layout)],
            immediate_size: 0,
        });
        Self {
            bind_group_layout,
            pipeline_layout,
        }
    }
}

/// Bytes of the shader's uniforms of `frame`, as bound
fn shader_uniforms_size(frame: &ImageFrame) -> u64 {
    frame.shader_uniforms().bytes().len() as u64
}

/// What a pipeline draws into
struct PipelineTarget {
    format: wgpu::TextureFormat,
    depth_stencil: Option<wgpu::DepthStencilState>,
    multisample: wgpu::MultisampleState,
}

/// Of the texture the image is read back from: gamma space colors as they
/// are, like `fs_main_gamma_framebuffer` writes them
const READBACK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

struct ShaderPipeline {
    /// Dead once the shader is dropped, the pipeline is dropped then
    shader: Weak<ShaderCode>,
    pipeline: wgpu::RenderPipeline,
    /// Whether the code compiled (an error is logged once)
    check: Check,
}

impl ImagePipelines {
    fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        options: &egui_wgpu::RendererOptions,
    ) -> Self {
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("imanot_image_bind_group_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(image::UNIFORM_SIZE as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        Self {
            bind_group_layout,
            shader_layouts: HashMap::new(),
            target: PipelineTarget {
                format: target_format,
                depth_stencil: depth_stencil(options),
                multisample: multisample(options),
            },
            pipelines: HashMap::new(),
            readback: HashMap::new(),
        }
    }

    /// Creates the pipeline of the shader of `frame` unless it was already,
    /// for egui's render pass or `readback`. Whether it works, `Ok(false)`
    /// while that's not known (see [`Check`]).
    fn prepare(
        &mut self,
        device: &wgpu::Device,
        frame: &ImageFrame,
        readback: bool,
    ) -> Result<bool, String> {
        // Of shaders dropped since, no frame draws with them anymore
        for pipelines in [&mut self.pipelines, &mut self.readback] {
            pipelines.retain(|_, entry| entry.shader.strong_count() > 0);
        }
        let shader = frame.shader();
        let size = shader_uniforms_size(frame);
        let max = device.limits().max_uniform_buffer_binding_size;
        if size > u64::from(max) {
            return Err(format!(
                "Shader {:?} can't draw: its settings write {size} bytes of uniforms, the GPU binds at most {max}",
                shader.name()
            ));
        }
        let image_layout = &self.bind_group_layout;
        let layout = self
            .shader_layouts
            .entry(size)
            .or_insert_with(|| ShaderLayout::new(device, image_layout, size));
        let readback_target;
        let (pipelines, target) = if readback {
            readback_target = PipelineTarget {
                format: READBACK_FORMAT,
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
            };
            (&mut self.readback, &readback_target)
        } else {
            (&mut self.pipelines, &self.target)
        };
        let entry = pipelines.entry((shader.id(), size)).or_insert_with(|| {
            create_pipeline(device, &layout.pipeline_layout, target, shader, frame.ctx())
        });
        entry.check.state()
    }

    /// The pipeline of the shader of `frame` (and the bytes of its uniforms)
    /// for egui's render pass or `readback`, if it is known to work
    fn working(&self, frame: &ImageFrame, readback: bool) -> Option<&wgpu::RenderPipeline> {
        let pipelines = if readback {
            &self.readback
        } else {
            &self.pipelines
        };
        pipelines
            .get(&(frame.shader().id(), shader_uniforms_size(frame)))
            .filter(|entry| entry.check.state() == Ok(true))
            .map(|entry| &entry.pipeline)
    }

    /// Of group 1 for the uniforms of `frame`, once [`ImagePipelines::prepare`]
    /// made it
    fn shader_bind_group_layout(&self, frame: &ImageFrame) -> Option<&wgpu::BindGroupLayout> {
        self.shader_layouts
            .get(&shader_uniforms_size(frame))
            .map(|layout| &layout.bind_group_layout)
    }
}

fn create_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    target: &PipelineTarget,
    shader: &Shader,
    ctx: &egui::Context,
) -> ShaderPipeline {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("imanot_image"),
        source: wgpu::ShaderSource::Wgsl(image::wgsl_source(shader.code()).into()),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("imanot_image_pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            ..wgpu::PrimitiveState::default()
        },
        depth_stencil: target.depth_stencil.clone(),
        multisample: target.multisample,
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(fragment_entry_point(target.format)),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(color_target(target.format))],
        }),
        multiview_mask: None,
        cache: None,
    });
    ShaderPipeline {
        shader: shader.liveness(),
        pipeline,
        check: Check::pop(scope, format!("Shader {:?} can't draw", shader.name()), ctx),
    }
}

/// Readbacks whose buffer isn't mapped yet: the frames poll the device for
/// them, see [`ReadbackCallback`]
static READBACKS_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

/// Reads back the image for `request`: draws it into a texture of its own and
/// copies that into a buffer, which egui-wgpu submits with its frame. The
/// buffer is mapped once the GPU is done, natively by a later frame polling
/// the device, on the web by the browser.
struct ReadbackCallback {
    buffer: Arc<WgpuImage>,
    frame: ImageFrame,
    /// Taken by `prepare`
    request: Mutex<Option<ReadbackRequest>>,
}

impl egui_wgpu::CallbackTrait for ReadbackCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let request = self
            .request
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let Some(request) = request else {
            return Vec::new();
        };
        let Some(pipelines) = resources.get_mut::<ImagePipelines>() else {
            log_unregistered();
            request.fail(UNREGISTERED);
            return Vec::new();
        };
        match pipelines.prepare(device, &self.frame, true) {
            Ok(true) => {}
            // Waits for the next frame, see `Check`
            Ok(false) => return Vec::new(),
            Err(e) => {
                request.fail(e);
                return Vec::new();
            }
        }
        let mut buffers = self.buffer.0.lock().unwrap_or_else(PoisonError::into_inner);
        let buffers = buffers.get_or_insert_with(|| ImageBuffers::new(device));
        let layout = match buffers.upload(device, queue, &pipelines.bind_group_layout, &self.frame)
        {
            Ok(Some(layout)) => layout,
            // Like the pipeline
            Ok(None) => return Vec::new(),
            Err(e) => {
                request.fail(e);
                return Vec::new();
            }
        };
        // Uploaded by the image callback of the frame already, unless it's
        // out of sight
        if let Some(shader_layout) = pipelines.shader_bind_group_layout(&self.frame) {
            buffers.upload_shader_uniforms(device, queue, shader_layout, &self.frame);
        }
        let (Some(pipeline), Some(Ok(texture)), Some(shader_uniforms)) = (
            pipelines.working(&self.frame, true),
            &buffers.texture,
            buffers.shader_bind_group(&self.frame),
        ) else {
            return Vec::new();
        };
        match self.encode(
            device,
            queue,
            pipeline,
            &pipelines.bind_group_layout,
            texture,
            shader_uniforms,
            &layout,
        ) {
            Ok(read) => {
                READBACKS_IN_FLIGHT.fetch_add(1, Ordering::Relaxed);
                // Natively, a later frame maps the buffer
                self.frame.ctx().request_repaint();
                vec![read.finish(request, self.frame.ctx().clone())]
            }
            Err(e) => {
                request.fail(e);
                Vec::new()
            }
        }
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        _render_pass: &mut wgpu::RenderPass<'static>,
        _resources: &egui_wgpu::CallbackResources,
    ) {
    }
}

/// The buffer a readback is copied into, mapped once the GPU is done
struct Read {
    encoder: wgpu::CommandEncoder,
    buffer: wgpu::Buffer,
    size: [NonZeroU32; 2],
    /// Bytes of a row in `buffer`, padded as copies need
    padded_row: u32,
}

impl ReadbackCallback {
    /// The commands drawing the image into a texture of its own and copying it
    /// into the buffer of [`Read`], or why that's not possible
    fn encode(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipeline: &wgpu::RenderPipeline,
        bind_group_layout: &wgpu::BindGroupLayout,
        texture: &ImageTexture,
        shader_uniforms: &wgpu::BindGroup,
        layout: &TextureLayout,
    ) -> Result<Read, String> {
        let (width, height) = self.frame.image().dimensions();
        let (width, height) =
            readback_size(width, height, device.limits().max_texture_dimension_2d);
        let uniforms = self
            .frame
            .readback_uniforms(layout, width, height)
            .ok_or_else(|| "The image can't be read back: too large".to_owned())?;
        let padded_row = (width.get() * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let extent = wgpu::Extent3d {
            width: width.get(),
            height: height.get(),
            depth_or_array_layers: 1,
        };
        // A large image may not fit, then everything made of it is invalid
        let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let valid = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("imanot_readback_uniforms"),
            size: image::UNIFORM_SIZE as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&uniform_buffer, 0, &uniforms);
        let pixels = texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("imanot_readback_bind_group"),
            layout: bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&pixels),
                },
            ],
        });
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("imanot_readback"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: READBACK_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("imanot_readback_buffer"),
            size: u64::from(padded_row) * u64::from(height.get()),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let what = "The image can't be read back";
        let valid = Check::pop(valid, what.to_owned(), self.frame.ctx());
        let memory = Check::pop(memory, what.to_owned(), self.frame.ctx());
        // Natively known by now. On the web it's not, an error is logged then.
        memory.state()?;
        valid.state()?;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("imanot_readback"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("imanot_readback"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        // Premultiplied colors on transparent black are
                        // what they show on black
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..wgpu::RenderPassDescriptor::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_bind_group(1, shader_uniforms, &[]);
            pass.draw(0..image::VERTICES, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height.get()),
                },
            },
            extent,
        );
        let read = Read {
            encoder,
            buffer,
            size: [width, height],
            padded_row,
        };
        Ok(read)
    }
}

impl Read {
    /// The commands, mapping the buffer once they are done to answer
    /// `request`
    fn finish(self, request: ReadbackRequest, ctx: egui::Context) -> wgpu::CommandBuffer {
        let Self {
            encoder,
            buffer,
            size: [width, height],
            padded_row,
        } = self;
        let mapped = buffer.clone();
        encoder.map_buffer_on_submit(&buffer, wgpu::MapMode::Read, .., move |result| {
            READBACKS_IN_FLIGHT.fetch_sub(1, Ordering::Relaxed);
            match result {
                Ok(()) => {
                    // One copy, without the padding of the rows
                    let pixels = mapped
                        .slice(..)
                        .get_mapped_range()
                        .map_err(|e| format!("The image can't be read back: {e}"))
                        .and_then(|view| unpadded(&view, padded_row as usize, width, height));
                    mapped.unmap();
                    request.answer(pixels);
                }
                Err(e) => request.fail(format!("The image can't be read back: {e}")),
            }
            ctx.request_repaint();
        });
        encoder.finish()
    }
}
