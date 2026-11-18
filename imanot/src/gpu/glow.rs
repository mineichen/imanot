//! OpenGL (desktop) and WebGL2 through `egui_glow`.

use std::{
    cell::RefCell,
    collections::HashMap,
    num::NonZeroU32,
    sync::{Arc, Mutex, MutexGuard, PoisonError, Weak},
};

use egui_glow::{
    ShaderVersion,
    glow::{self, HasContext as _},
};

use super::{
    GpuBackend, ReadbackRequest, Shader, ShaderCode, ShaderId,
    image::{self, ImageFrame, TextureLayout, UniformBlock},
    mask::{HEADER_SIZE, INSTANCE_SIZE, MaskFrame, UNIFORM_SIZE, VERTICES_PER_INSTANCE},
    readback::{display_pixels, readback_size},
    sealed,
};

const MASK_VERTEX: &str = include_str!("shader/mask.vert");
const MASK_FRAGMENT: &str = include_str!("shader/mask.frag");
/// Binding point of the `MaskUniforms` block
const MASK_UNIFORMS_BINDING: u32 = 0;
/// Binding point of the `ImageUniforms` block
const IMAGE_UNIFORMS_BINDING: u32 = 1;
/// Binding point of the `ShaderUniforms` block, the shader's own (if any)
const SHADER_UNIFORMS_BINDING: u32 = 2;
/// Texture unit of the image, not the one of egui's textures
const IMAGE_TEXTURE_UNIT: u32 = 1;

/// eframe's `glow` renderer: OpenGL 3.3 on desktop, WebGL2 on the web.
/// Needs no setup.
pub struct Glow;

impl sealed::Sealed for Glow {}

impl GpuBackend for Glow {
    type MaskBuffer = GlowMasks;
    type ImageBuffer = GlowImage;

    fn mask_callback(buffer: Arc<GlowMasks>, frame: MaskFrame) -> egui::PaintCallback {
        egui::PaintCallback {
            rect: frame.rect,
            callback: Arc::new(egui_glow::CallbackFn::new(move |info, painter| {
                buffer.paint(painter.gl(), &info, &frame);
            })),
        }
    }

    fn image_callback(buffer: Arc<GlowImage>, frame: ImageFrame) -> egui::PaintCallback {
        egui::PaintCallback {
            rect: frame.rect,
            callback: Arc::new(egui_glow::CallbackFn::new(move |info, painter| {
                buffer.paint(painter.gl(), &info, &frame);
            })),
        }
    }

    /// Reads back right away, `glReadPixels` waits for the GPU
    fn readback_callback(
        buffer: Arc<GlowImage>,
        frame: ImageFrame,
        request: ReadbackRequest,
    ) -> egui::PaintCallback {
        // Called once, but `CallbackFn` is `Fn`
        let request = Mutex::new(Some(request));
        egui::PaintCallback {
            rect: frame.rect,
            callback: Arc::new(egui_glow::CallbackFn::new(move |_info, painter| {
                if let Some(request) = lock(&request).take() {
                    buffer.read_back(painter, &frame, request);
                }
            })),
        }
    }

    /// A drop only hands the GL objects over to [`ORPHANS`], which no paint
    /// may delete while no image is shown
    fn release_callback(buffer: Arc<GlowImage>, rect: egui::Rect) -> Option<egui::PaintCallback> {
        Some(egui::PaintCallback {
            rect,
            callback: Arc::new(egui_glow::CallbackFn::new(move |_info, painter| {
                buffer.release(painter.gl());
            })),
        })
    }
}

/// GL objects of one [`State`](crate::State)'s masks, created by its first
/// paint: its buffers and the vertex array reading them. The program is shared
/// by all states on a context, see [`ContextId::with_known`].
///
/// A drop has no GL context to delete them with, so it hands them over to
/// [`ORPHANS`]: the next paint on their context deletes them.
#[derive(Default)]
pub struct GlowMasks(Mutex<Objects<MaskObjects>>);

/// The GL objects of one [`State`](crate::State)'s image, created by its first
/// paint: the texture holding the pixels and the uniform buffer. Dropped like
/// [`GlowMasks`].
#[derive(Default)]
pub struct GlowImage(Mutex<Objects<ImageObjects>>);

#[derive(Default)]
enum Objects<T> {
    #[default]
    NotCreated,
    Created(T),
    /// Logged once, nothing is drawn
    Failed(String),
    /// Deleted for good, see [`Glow::release_callback`]
    Released,
}

/// GL objects of dropped buffers, waiting for a paint on their context.
static ORPHANS: Mutex<Vec<Orphan>> = Mutex::new(Vec::new());

enum Orphan {
    Masks(MaskObjects),
    Image(ImageObjects),
}

impl Orphan {
    fn context(&self) -> ContextId {
        match self {
            Self::Masks(objects) => objects.context,
            Self::Image(objects) => objects.context,
        }
    }

    /// # Safety
    /// `gl` is the context the objects were made on, and current.
    unsafe fn delete(&self, gl: &glow::Context) {
        // SAFETY: See the function docs
        unsafe {
            match self {
                Self::Masks(objects) => objects.delete(gl),
                Self::Image(objects) => objects.delete(gl),
            }
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Drop for GlowMasks {
    fn drop(&mut self) {
        let objects = self.0.get_mut().unwrap_or_else(PoisonError::into_inner);
        if let Objects::Created(objects) = std::mem::take(objects) {
            lock(&ORPHANS).push(Orphan::Masks(objects));
        }
    }
}

impl Drop for GlowImage {
    fn drop(&mut self) {
        let objects = self.0.get_mut().unwrap_or_else(PoisonError::into_inner);
        if let Objects::Created(mut objects) = std::mem::take(objects) {
            // Not to wait for the deletion, which may never come
            for read in &mut objects.reads {
                if let Some(request) = read.request.take() {
                    request.fail("The image is no longer drawn");
                }
            }
            lock(&ORPHANS).push(Orphan::Image(objects));
        }
    }
}

/// Locks `objects` and makes sure they were created on `context`, by `create`
/// unless that failed before (logged once).
fn objects_on<'a, T>(
    objects: &'a Mutex<Objects<T>>,
    context: ContextId,
    of: impl Fn(&T) -> ContextId,
    orphan: impl FnOnce(T) -> Orphan,
    create: impl FnOnce() -> Result<T, String>,
    what: &str,
) -> MutexGuard<'a, Objects<T>> {
    let mut objects = lock(objects);
    if let Objects::Created(created) = &*objects
        && of(created) != context
    {
        // Made on a context eframe replaced since: their names mean
        // nothing (or something else) here
        if let Objects::Created(stale) = std::mem::take(&mut *objects) {
            lock(&ORPHANS).push(orphan(stale));
        }
    }
    if matches!(*objects, Objects::NotCreated) {
        *objects = match create() {
            Ok(created) => Objects::Created(created),
            Err(e) => {
                let e = format!("{what} can't be drawn: {e}");
                log::error!("{e}");
                Objects::Failed(e)
            }
        };
    }
    objects
}

impl GlowMasks {
    fn paint(&self, gl: &Arc<glow::Context>, info: &egui::PaintCallbackInfo, frame: &MaskFrame) {
        let (context, program) = ContextId::with_known(gl, |id, known| (id, known.mask_program));
        delete_orphans(gl, context);
        let (Some(program), Some(header)) = (
            program,
            frame.header(&info.viewport_in_pixels(), info.pixels_per_point),
        ) else {
            return;
        };
        let mut objects = objects_on(
            &self.0,
            context,
            |objects| objects.context,
            Orphan::Masks,
            || MaskObjects::new(gl, context),
            "Masks",
        );
        if let Objects::Created(objects) = &mut *objects {
            objects.draw(gl, program, frame, &header);
        }
    }
}

/// Why [`GlowImage::with_uploaded`] didn't call back
enum NotDrawn {
    /// Whatever the shader
    Image(String),
    /// The shader can't be compiled, another one may draw the image
    Shader(String),
    /// Released: no paint draws anymore
    Released,
}

impl GlowImage {
    fn paint(&self, gl: &Arc<glow::Context>, info: &egui::PaintCallbackInfo, frame: &ImageFrame) {
        let drawn = self.with_uploaded(gl, frame, |objects, drawing, texture, layout| {
            if let Some(uniforms) =
                frame.uniforms(layout, &info.viewport_in_pixels(), info.pixels_per_point)
            {
                objects.draw(gl, drawing, texture, &uniforms, frame);
            }
            // SAFETY: GL calls on the context the objects were created with,
            // which is current while it paints
            if unsafe { objects.finish_reads(gl) } {
                // Until the GPU is done with them
                frame.ctx().request_repaint();
            }
        });
        match drawn {
            Ok(()) => frame.drawn(),
            Err(NotDrawn::Image(e)) => frame.failed(e),
            Err(NotDrawn::Shader(e)) => frame.shader_failed(e),
            Err(NotDrawn::Released) => {}
        }
    }

    /// Draws the image of `frame` into a framebuffer of its own and starts
    /// reading it back for `request`, see [`ImageObjects::start_read`]
    fn read_back(
        &self,
        painter: &egui_glow::Painter,
        frame: &ImageFrame,
        request: ReadbackRequest,
    ) {
        let gl = painter.gl();
        let mut request = Some(request);
        let drawn = self.with_uploaded(gl, frame, |objects, drawing, texture, layout| {
            let Some(request) = request.take() else {
                return;
            };
            let (width, height) = frame.image().dimensions();
            let (width, height) = readback_size(width, height, drawing.max_texture_side);
            let Some(uniforms) = frame.readback_uniforms(layout, width, height) else {
                return request.fail("The image can't be read back: too large");
            };
            // SAFETY: GL calls on the context the objects were created with,
            // which is current while it paints
            unsafe {
                let restore = painted_framebuffer(painter);
                objects.start_read(
                    gl,
                    drawing,
                    texture,
                    &uniforms,
                    frame,
                    [width, height],
                    request,
                );
                gl.bind_framebuffer(glow::FRAMEBUFFER, restore);
            }
            // Finished by a later frame
            frame.ctx().request_repaint();
        });
        // Otherwise started, or waiting for the next frame
        if let (Err(NotDrawn::Image(e) | NotDrawn::Shader(e)), Some(request)) = (drawn, request) {
            request.fail(e);
        }
    }

    /// Calls `draw` with the objects holding the pixels of `frame` (uploaded
    /// unless they are already), how to draw them, their texture and its
    /// layout. Or tells why it can't.
    fn with_uploaded(
        &self,
        gl: &Arc<glow::Context>,
        frame: &ImageFrame,
        draw: impl FnOnce(&mut ImageObjects, &ImageDrawing, glow::Texture, &TextureLayout),
    ) -> Result<(), NotDrawn> {
        let (context, drawing) = ContextId::with_known(gl, |id, known| {
            (id, known.image_drawing(gl, frame.shader()))
        });
        delete_orphans(gl, context);
        let drawing = drawing?;
        // Not to read past the end of the buffer
        drawing
            .check_uniforms(frame.shader_uniforms(), frame.shader())
            .map_err(NotDrawn::Shader)?;
        let mut objects = objects_on(
            &self.0,
            context,
            |objects| objects.context,
            Orphan::Image,
            || ImageObjects::new(gl, context),
            "Images",
        );
        let objects = match &mut *objects {
            Objects::Created(objects) => objects,
            Objects::Failed(e) => return Err(NotDrawn::Image(e.clone())),
            // Not painted after the release
            Objects::NotCreated | Objects::Released => return Err(NotDrawn::Released),
        };
        let (texture, layout) = objects
            .upload(gl, frame, drawing.max_texture_side)
            .map_err(NotDrawn::Image)?;
        draw(objects, &drawing, texture, &layout);
        Ok(())
    }

    /// Deletes the GL objects right away, see [`Glow::release_callback`]. GL
    /// keeps them for the draws issued already. Later paints draw nothing.
    fn release(&self, gl: &Arc<glow::Context>) {
        let context = ContextId::of(gl);
        if let Objects::Created(objects) = std::mem::replace(&mut *lock(&self.0), Objects::Released)
        {
            if objects.context == context {
                // SAFETY: Made on this context, which is current while it paints
                unsafe { objects.delete(gl) };
            } else {
                lock(&ORPHANS).push(Orphan::Image(objects));
            }
        }
        delete_orphans(gl, context);
    }
}

/// The framebuffer egui paints into, bound while `painter` paints
///
/// # Safety
/// The context of `painter` is current.
unsafe fn painted_framebuffer(painter: &egui_glow::Painter) -> Option<glow::Framebuffer> {
    // WebGL: egui's, glow can't name the canvas' default framebuffer (`null`)
    // when asked which one is bound, it panics
    #[cfg(target_arch = "wasm32")]
    {
        painter.intermediate_fbo()
    }
    // Asked, also for apps painting egui into a framebuffer of their own
    #[cfg(not(target_arch = "wasm32"))]
    // SAFETY: See the function docs
    unsafe {
        painter
            .gl()
            .get_parameter_framebuffer(glow::FRAMEBUFFER_BINDING)
    }
}

/// Deletes the orphans made on `context` and forgets those of dropped
/// contexts, which took their objects along.
fn delete_orphans(gl: &glow::Context, context: ContextId) {
    let mut orphans = lock(&ORPHANS);
    if orphans.is_empty() {
        return;
    }
    orphans.retain(|orphan| {
        if orphan.context() == context {
            // SAFETY: Made on this context, which is current while it paints
            unsafe { orphan.delete(gl) };
            false
        } else {
            !orphan.context().is_dropped()
        }
    });
}

/// A GL context, by the address of its `Arc`. That address can't be reused by
/// a later context, as [`CONTEXTS`] keeps the allocation alive.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ContextId(usize);

thread_local! {
    /// The contexts imanot painted on (eframe has one per process). Only the
    /// allocation is kept, the context itself is dropped as usual.
    static CONTEXTS: RefCell<Vec<KnownContext>> = const { RefCell::new(Vec::new()) };
}

/// What all states drawing on a context share, deleted with the context.
struct KnownContext {
    context: Weak<glow::Context>,
    /// `None` if it can't be linked (logged once): the masks are not drawn then.
    mask_program: Option<glow::Program>,
    /// Created by the first image paint, or why that failed (logged once)
    images: Option<Result<ImageContext, String>>,
}

impl ContextId {
    fn of(gl: &Arc<glow::Context>) -> Self {
        Self(Arc::as_ptr(gl) as usize)
    }

    /// Calls `f` with the id of `gl` and what is known about it, which the
    /// first call sets up.
    fn with_known<R>(gl: &Arc<glow::Context>, f: impl FnOnce(Self, &mut KnownContext) -> R) -> R {
        let id = Self::of(gl);
        CONTEXTS.with_borrow_mut(|contexts| {
            let index = contexts
                .iter()
                .position(|known| id.is(&known.context))
                .unwrap_or_else(|| {
                    let mask_program = link_mask_program(gl)
                        .inspect_err(|e| log::error!("Masks can't be drawn: {e}"))
                        .ok();
                    contexts.push(KnownContext {
                        context: Arc::downgrade(gl),
                        mask_program,
                        images: None,
                    });
                    contexts.len() - 1
                });
            f(id, &mut contexts[index])
        })
    }

    fn is(self, context: &Weak<glow::Context>) -> bool {
        context.as_ptr() as usize == self.0
    }

    /// Unknown contexts (used by another thread) count as alive.
    fn is_dropped(self) -> bool {
        CONTEXTS.with_borrow(|contexts| {
            contexts
                .iter()
                .any(|known| self.is(&known.context) && known.context.strong_count() == 0)
        })
    }
}

#[cfg(test)]
thread_local! {
    /// Replaces the `#version` header of the image shaders of contexts this
    /// thread paints on first, e.g. to test GLSL 1.40 on a newer context.
    pub(super) static IMAGE_HEADER: std::cell::Cell<Option<&'static str>> =
        const { std::cell::Cell::new(None) };
}

/// Shared by the images of all states on a context
struct ImageContext {
    /// `#version` and precision statements
    header: &'static str,
    /// The quad has no attributes, but core profiles only draw with a vertex
    /// array bound
    vertex_array: glow::VertexArray,
    max_texture_side: u32,
    /// Bytes of a uniform block at most, at least 16 KiB
    max_uniform_block: usize,
    /// Whether it has sync objects (OpenGL 3.2, ES 3.0), to read back without
    /// waiting for the GPU
    sync: bool,
    /// By shader, linked by its first use
    programs: HashMap<ShaderId, ShaderProgram>,
}

struct ShaderProgram {
    /// Dead once the shader is dropped, the program is deleted then
    shader: Weak<ShaderCode>,
    /// Or why it can't be linked (logged once)
    program: Result<ImageProgram, String>,
}

#[derive(Clone, Copy)]
struct ImageProgram {
    program: glow::Program,
    /// Of its `ShaderUniforms` block, 0 without one
    uniforms_size: usize,
}

/// What [`ImageObjects::draw`] needs of the context
struct ImageDrawing {
    program: ImageProgram,
    vertex_array: glow::VertexArray,
    max_texture_side: u32,
    max_uniform_block: usize,
    sync: bool,
}

impl ImageDrawing {
    /// Why the shader can't draw with `uniforms`, which its settings wrote:
    /// its block needs more, or the GPU binds less
    fn check_uniforms(&self, uniforms: &UniformBlock, shader: &Shader) -> Result<(), String> {
        let (written, needed) = (uniforms.bytes().len(), self.program.uniforms_size);
        if written > self.max_uniform_block {
            return Err(format!(
                "Shader {:?} can't draw: its settings write {written} bytes of uniforms, the GPU binds at most {}",
                shader.name(),
                self.max_uniform_block
            ));
        }
        if needed > written {
            return Err(format!(
                "Shader {:?} can't draw: its ShaderUniforms take {needed} bytes, its settings write {written}",
                shader.name()
            ));
        }
        Ok(())
    }
}

impl KnownContext {
    /// How to draw an image with `shader`, or why that's not possible
    /// (logged once).
    fn image_drawing(
        &mut self,
        gl: &glow::Context,
        shader: &Shader,
    ) -> Result<ImageDrawing, NotDrawn> {
        let images = self
            .images
            .get_or_insert_with(|| {
                ImageContext::new(gl).map_err(|e| {
                    let e = format!("Images can't be drawn: {e}");
                    log::error!("{e}");
                    e
                })
            })
            .as_mut()
            .map_err(|e| NotDrawn::Image(e.clone()))?;
        // Of shaders dropped since, no frame draws with them anymore
        images.programs.retain(|_, entry| {
            let alive = entry.shader.strong_count() > 0;
            if let (false, Ok(program)) = (alive, &entry.program) {
                // SAFETY: Linked on this context, which is current while it paints
                unsafe { gl.delete_program(program.program) };
            }
            alive
        });
        let entry = images
            .programs
            .entry(shader.id())
            .or_insert_with(|| ShaderProgram {
                shader: shader.liveness(),
                program: link_image_program(gl, images.header, shader.code()).map_err(|e| {
                    let e = format!("Shader {:?} can't draw: {e}", shader.name());
                    log::error!("{e}");
                    e
                }),
            });
        let program = entry
            .program
            .as_ref()
            .map_err(|e| NotDrawn::Shader(e.clone()))?;
        Ok(ImageDrawing {
            program: *program,
            vertex_array: images.vertex_array,
            max_texture_side: images.max_texture_side,
            max_uniform_block: images.max_uniform_block,
            sync: images.sync,
        })
    }
}

impl ImageContext {
    fn new(gl: &glow::Context) -> Result<Self, String> {
        let version = gl.version();
        // E.g. llvmpipe: drawing on the CPU, which may be slow for large windows
        // SAFETY: The painter's context is current while it paints
        let renderer = unsafe { gl.get_parameter_string(glow::RENDERER) };
        log::info!("Images are drawn by {renderer}, OpenGL {version:?}");
        let header = if version.is_embedded {
            (version.major >= 3)
                .then_some(
                    "#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp usampler2D;\n",
                )
        } else if (version.major, version.minor) >= (3, 3) {
            Some("#version 330\n")
        } else if (version.major, version.minor) >= (3, 1) {
            // Integer textures, uniform blocks and `gl_VertexID`, the shaders
            // decode floats themselves
            Some("#version 140\n")
        } else {
            None
        };
        #[cfg(test)]
        let header = IMAGE_HEADER.get().or(header);
        let header = header.ok_or_else(|| {
            format!("OpenGL {version:?} is not supported, needs 3.1 or ES 3.0 (WebGL2)")
        })?;
        // SAFETY: GL calls on the painter's context, which is current while it paints
        unsafe {
            Ok(Self {
                header,
                vertex_array: gl.create_vertex_array()?,
                max_texture_side: u32::try_from(gl.get_parameter_i32(glow::MAX_TEXTURE_SIZE))
                    .unwrap_or_default(),
                max_uniform_block: usize::try_from(
                    gl.get_parameter_i32(glow::MAX_UNIFORM_BLOCK_SIZE),
                )
                .unwrap_or_default(),
                sync: version.is_embedded || (version.major, version.minor) >= (3, 2),
                programs: HashMap::new(),
            })
        }
    }
}

struct MaskObjects {
    /// The context the objects were made on
    context: ContextId,
    vertex_array: glow::VertexArray,
    instances: glow::Buffer,
    uniforms: glow::Buffer,
    /// [`MaskFrame::revision`] of the uploaded instances and layers
    uploaded: Option<u64>,
    /// Start of `uniforms`, which only changes with pan, zoom, hover,
    /// settings and the number of layers
    uploaded_header: Option<[u8; HEADER_SIZE]>,
}

impl MaskObjects {
    fn new(gl: &glow::Context, context: ContextId) -> Result<Self, String> {
        // SAFETY: GL calls on the painter's context, which is current while it paints
        unsafe {
            let vertex_array = gl.create_vertex_array()?;
            let instances = gl.create_buffer()?;
            let uniforms = gl.create_buffer()?;

            gl.bind_vertex_array(Some(vertex_array));
            // The fields of `Instance`, one per instance: `x`, then `y`.
            // Locations: see `link_mask_program`
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(instances));
            let stride = INSTANCE_SIZE as i32;
            gl.vertex_attrib_pointer_i32(0, 4, glow::UNSIGNED_SHORT, stride, 0);
            gl.vertex_attrib_pointer_i32(1, 2, glow::UNSIGNED_SHORT, stride, 8);
            for location in [0, 1] {
                gl.enable_vertex_attrib_array(location);
                gl.vertex_attrib_divisor(location, 1);
            }
            gl.bind_vertex_array(None);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);

            // Allocated once, `draw` only overwrites it
            gl.bind_buffer(glow::UNIFORM_BUFFER, Some(uniforms));
            gl.buffer_data_size(
                glow::UNIFORM_BUFFER,
                UNIFORM_SIZE as i32,
                glow::DYNAMIC_DRAW,
            );
            gl.bind_buffer(glow::UNIFORM_BUFFER, None);

            Ok(Self {
                context,
                vertex_array,
                instances,
                uniforms,
                uploaded: None,
                uploaded_header: None,
            })
        }
    }

    /// # Safety
    /// `gl` is the context the objects were made on, and current.
    unsafe fn delete(&self, gl: &glow::Context) {
        // SAFETY: See the function docs
        unsafe {
            gl.delete_vertex_array(self.vertex_array);
            gl.delete_buffer(self.instances);
            gl.delete_buffer(self.uniforms);
        }
    }

    fn draw(
        &mut self,
        gl: &glow::Context,
        program: glow::Program,
        frame: &MaskFrame,
        header: &[u8; HEADER_SIZE],
    ) {
        // SAFETY: GL calls on the context the objects were created with, see `paint`
        unsafe {
            if self.uploaded != Some(frame.revision) {
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.instances));
                // Sized to the instances, no GPU memory to spare
                gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, frame.instances(), glow::STATIC_DRAW);
                gl.bind_buffer(glow::ARRAY_BUFFER, None);
                gl.bind_buffer(glow::UNIFORM_BUFFER, Some(self.uniforms));
                gl.buffer_sub_data_u8_slice(
                    glow::UNIFORM_BUFFER,
                    HEADER_SIZE as i32,
                    frame.layers(),
                );
                self.uploaded = Some(frame.revision);
            }
            if self.uploaded_header.as_ref() != Some(header) {
                gl.bind_buffer(glow::UNIFORM_BUFFER, Some(self.uniforms));
                gl.buffer_sub_data_u8_slice(glow::UNIFORM_BUFFER, 0, header);
                self.uploaded_header = Some(*header);
            }
            gl.bind_buffer_base(
                glow::UNIFORM_BUFFER,
                MASK_UNIFORMS_BINDING,
                Some(self.uniforms),
            );

            gl.use_program(Some(program));
            gl.bind_vertex_array(Some(self.vertex_array));
            blend_premultiplied(gl);
            gl.draw_arrays_instanced(
                glow::TRIANGLE_STRIP,
                0,
                VERTICES_PER_INSTANCE as i32,
                frame.instance_count() as i32,
            );
            // egui restores its own state, but doesn't know about these
            gl.bind_vertex_array(None);
            gl.bind_buffer_base(glow::UNIFORM_BUFFER, MASK_UNIFORMS_BINDING, None);
            gl.bind_buffer(glow::UNIFORM_BUFFER, None);
        }
    }
}

/// Premultiplied alpha, like egui
///
/// # Safety
/// `gl` is current.
unsafe fn blend_premultiplied(gl: &glow::Context) {
    // SAFETY: See the function docs
    unsafe {
        gl.enable(glow::BLEND);
        gl.blend_equation(glow::FUNC_ADD);
        gl.blend_func_separate(
            glow::ONE,
            glow::ONE_MINUS_SRC_ALPHA,
            glow::ONE_MINUS_DST_ALPHA,
            glow::ONE,
        );
    }
}

/// The texture holding the pixels, or why they don't fit
type Uploaded = Result<(glow::Texture, TextureLayout), String>;

struct ImageObjects {
    /// The context the objects were made on
    context: ContextId,
    uniforms: glow::Buffer,
    /// [`ImageFrame::revision`] of the uploaded pixels, held by the texture
    /// (see [`TextureLayout`]), or why they don't fit (logged once). Set by
    /// the first upload.
    texture: Option<(u64, Uploaded)>,
    /// The `ShaderUniforms` block of the shader drawing
    shader_uniforms: glow::Buffer,
    /// The hash of the uploaded block
    uploaded_shader_uniforms: Option<u64>,
    /// Readbacks waiting for the GPU, see [`ImageObjects::finish_reads`]
    reads: Vec<PendingRead>,
}

/// The texture format holding the bytes of the pixels, four per texel:
/// internal format and type of the components
const TEXEL_FORMAT: (u32, u32) = (glow::RGBA8UI, glow::UNSIGNED_BYTE);

impl ImageObjects {
    fn new(gl: &glow::Context, context: ContextId) -> Result<Self, String> {
        // SAFETY: GL calls on the painter's context, which is current while it paints
        unsafe {
            let uniforms = gl.create_buffer()?;
            // Allocated once, `draw` only overwrites it
            gl.bind_buffer(glow::UNIFORM_BUFFER, Some(uniforms));
            gl.buffer_data_size(
                glow::UNIFORM_BUFFER,
                image::UNIFORM_SIZE as i32,
                glow::DYNAMIC_DRAW,
            );
            gl.bind_buffer(glow::UNIFORM_BUFFER, None);
            let shader_uniforms = match gl.create_buffer() {
                Ok(buffer) => buffer,
                Err(e) => {
                    gl.delete_buffer(uniforms);
                    return Err(e);
                }
            };
            Ok(Self {
                context,
                uniforms,
                texture: None,
                shader_uniforms,
                uploaded_shader_uniforms: None,
                reads: Vec::new(),
            })
        }
    }

    /// # Safety
    /// `gl` is the context the objects were made on, and current.
    unsafe fn delete(&self, gl: &glow::Context) {
        // SAFETY: See the function docs
        unsafe {
            gl.delete_buffer(self.uniforms);
            gl.delete_buffer(self.shader_uniforms);
            for read in &self.reads {
                read.delete(gl);
            }
            if let Some((_, Ok((texture, _)))) = self.texture {
                gl.delete_texture(texture);
            }
        }
    }

    /// Uploads the pixels of `frame` unless they are already, into a texture
    /// of their size. The texture and its layout, or why the pixels don't fit.
    fn upload(
        &mut self,
        gl: &glow::Context,
        frame: &ImageFrame,
        max_texture_side: u32,
    ) -> Uploaded {
        match &self.texture {
            Some((revision, texture)) if *revision == frame.revision() => texture.clone(),
            // SAFETY: GL calls on the context the objects were created with, see `paint`
            _ => unsafe { self.upload_new(gl, frame, max_texture_side) },
        }
    }

    /// # Safety
    /// `gl` is the context the objects were made on, and current.
    unsafe fn upload_new(
        &mut self,
        gl: &glow::Context,
        frame: &ImageFrame,
        max_texture_side: u32,
    ) -> Uploaded {
        let layout = TextureLayout::new(frame.image(), max_texture_side).map_err(|e| e.to_string());
        // SAFETY: See the function docs
        unsafe {
            let texture = match self.texture.take() {
                Some((_, Ok((texture, current)))) if layout.as_ref() == Ok(&current) => {
                    Ok((texture, current))
                }
                old => {
                    // Before creating the new one: the GPU needs to hold one image only
                    if let Some((_, Ok((texture, _)))) = old {
                        gl.delete_texture(texture);
                    }
                    let texture = layout
                        .and_then(|layout| {
                            create_texture(gl, &layout).map(|texture| (texture, layout))
                        })
                        .map_err(|e| format!("The image can't be drawn: {e}"));
                    if let Err(e) = &texture {
                        log::error!("{e}");
                    }
                    texture
                }
            };
            self.texture = Some((frame.revision(), texture.clone()));
            if let Ok((texture, layout)) = texture {
                let (_, ty) = TEXEL_FORMAT;
                gl.active_texture(glow::TEXTURE0 + IMAGE_TEXTURE_UNIT);
                gl.bind_texture(glow::TEXTURE_2D, Some(texture));
                // Rows are a multiple of 4 bytes, but egui sets 1 anyway
                gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
                for rows in layout.uploads(frame.image()) {
                    gl.tex_sub_image_2d(
                        glow::TEXTURE_2D,
                        0,
                        0,
                        rows.y as i32,
                        layout.width as i32,
                        rows.count as i32,
                        glow::RGBA_INTEGER,
                        ty,
                        glow::PixelUnpackData::Slice(Some(rows.bytes())),
                    );
                }
                gl.bind_texture(glow::TEXTURE_2D, None);
                gl.active_texture(glow::TEXTURE0);
            }
            texture
        }
    }

    fn draw(
        &mut self,
        gl: &glow::Context,
        drawing: &ImageDrawing,
        texture: glow::Texture,
        uniforms: &[u8; image::UNIFORM_SIZE],
        frame: &ImageFrame,
    ) {
        // SAFETY: GL calls on the context the objects were created with, see `paint`
        unsafe {
            gl.bind_buffer(glow::UNIFORM_BUFFER, Some(self.uniforms));
            gl.buffer_sub_data_u8_slice(glow::UNIFORM_BUFFER, 0, uniforms);
            let block = frame.shader_uniforms();
            if self.uploaded_shader_uniforms != Some(block.hash()) {
                gl.bind_buffer(glow::UNIFORM_BUFFER, Some(self.shader_uniforms));
                // Sized to the block, which may differ by shader
                gl.buffer_data_u8_slice(glow::UNIFORM_BUFFER, block.bytes(), glow::DYNAMIC_DRAW);
                self.uploaded_shader_uniforms = Some(block.hash());
            }
            gl.bind_buffer(glow::UNIFORM_BUFFER, None);
            gl.bind_buffer_base(
                glow::UNIFORM_BUFFER,
                IMAGE_UNIFORMS_BINDING,
                Some(self.uniforms),
            );
            gl.bind_buffer_base(
                glow::UNIFORM_BUFFER,
                SHADER_UNIFORMS_BINDING,
                Some(self.shader_uniforms),
            );
            gl.use_program(Some(drawing.program.program));
            gl.bind_vertex_array(Some(drawing.vertex_array));
            gl.active_texture(glow::TEXTURE0 + IMAGE_TEXTURE_UNIT);
            gl.bind_texture(glow::TEXTURE_2D, Some(texture));
            blend_premultiplied(gl);
            gl.draw_arrays(glow::TRIANGLE_STRIP, 0, image::VERTICES as i32);
            // egui restores its own state, but doesn't know about these
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.active_texture(glow::TEXTURE0);
            gl.bind_vertex_array(None);
            gl.bind_buffer_base(glow::UNIFORM_BUFFER, IMAGE_UNIFORMS_BINDING, None);
            gl.bind_buffer_base(glow::UNIFORM_BUFFER, SHADER_UNIFORMS_BINDING, None);
            gl.bind_buffer(glow::UNIFORM_BUFFER, None);
        }
    }

    /// Draws the image with `uniforms` (for the whole image, see
    /// [`ImageFrame::readback_uniforms`]) into a framebuffer of `size`, and
    /// starts reading it into a pack buffer: without waiting for the GPU,
    /// [`ImageObjects::finish_reads`] answers `request` once it's done. Leaves
    /// its framebuffer bound, for the caller to bind egui's again.
    ///
    /// # Safety
    /// `gl` is the context the objects were made on, and current.
    unsafe fn start_read(
        &mut self,
        gl: &glow::Context,
        drawing: &ImageDrawing,
        texture: glow::Texture,
        uniforms: &[u8; image::UNIFORM_SIZE],
        frame: &ImageFrame,
        [width, height]: [NonZeroU32; 2],
        request: ReadbackRequest,
    ) {
        let too_large = "The image can't be read back: too large";
        let bytes = u64::from(width.get()) * u64::from(height.get()) * 4;
        let (Ok(gl_width), Ok(gl_height), Ok(bytes)) = (
            i32::try_from(width.get()),
            i32::try_from(height.get()),
            i32::try_from(bytes),
        ) else {
            return request.fail(too_large);
        };
        // SAFETY: See the function docs
        unsafe {
            // Errors of earlier calls would be taken for those of the readback
            let _ = take_errors(gl);
            let objects = (
                gl.create_renderbuffer(),
                gl.create_framebuffer(),
                gl.create_buffer(),
            );
            let (Ok(renderbuffer), Ok(framebuffer), Ok(buffer)) = objects else {
                let (renderbuffer, framebuffer, buffer) = objects;
                renderbuffer.map(|r| gl.delete_renderbuffer(r)).ok();
                framebuffer.map(|f| gl.delete_framebuffer(f)).ok();
                buffer.map(|b| gl.delete_buffer(b)).ok();
                return request.fail("The image can't be read back: no GL objects");
            };
            gl.bind_renderbuffer(glow::RENDERBUFFER, Some(renderbuffer));
            gl.renderbuffer_storage(glow::RENDERBUFFER, glow::RGBA8, gl_width, gl_height);
            gl.bind_renderbuffer(glow::RENDERBUFFER, None);
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(framebuffer));
            gl.framebuffer_renderbuffer(
                glow::FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::RENDERBUFFER,
                Some(renderbuffer),
            );
            let complete =
                gl.check_framebuffer_status(glow::FRAMEBUFFER) == glow::FRAMEBUFFER_COMPLETE;
            let mut fence = None;
            if complete {
                // egui clips its callbacks, and restores both afterwards
                gl.disable(glow::SCISSOR_TEST);
                gl.viewport(0, 0, gl_width, gl_height);
                gl.clear_color(0.0, 0.0, 0.0, 0.0);
                gl.clear(glow::COLOR_BUFFER_BIT);
                self.draw(gl, drawing, texture, uniforms, frame);
                gl.bind_buffer(glow::PIXEL_PACK_BUFFER, Some(buffer));
                gl.buffer_data_size(glow::PIXEL_PACK_BUFFER, bytes, glow::STREAM_READ);
                // Into the buffer: returns right away. Rows of 4 byte pixels
                // need no packing.
                gl.read_pixels(
                    0,
                    0,
                    gl_width,
                    gl_height,
                    glow::RGBA,
                    glow::UNSIGNED_BYTE,
                    glow::PixelPackData::BufferOffset(0),
                );
                gl.bind_buffer(glow::PIXEL_PACK_BUFFER, None);
                if drawing.sync {
                    fence = gl
                        .fence_sync(glow::SYNC_GPU_COMMANDS_COMPLETE, 0)
                        .ok()
                        .map(Fence);
                }
                gl.flush();
            }
            let error = take_errors(gl);
            // GL keeps them for the commands issued
            gl.delete_framebuffer(framebuffer);
            gl.delete_renderbuffer(renderbuffer);
            let read = PendingRead {
                request: Some(request),
                buffer,
                fence,
                size: [width, height],
            };
            match (complete, error) {
                (true, None) => self.reads.push(read),
                (false, _) => read.fail(gl, "no framebuffer of its size"),
                (true, Some(error)) => read.fail(gl, &format!("GL error {error:#x}")),
            }
        }
    }

    /// Answers the reads the GPU is done with. Whether others wait for it.
    ///
    /// # Safety
    /// `gl` is the context the objects were made on, and current.
    unsafe fn finish_reads(&mut self, gl: &glow::Context) -> bool {
        for read in std::mem::take(&mut self.reads) {
            // SAFETY: See the function docs
            let done = read.fence.map_or(glow::ALREADY_SIGNALED, |fence| unsafe {
                gl.client_wait_sync(fence.0, 0, 0)
            });
            match done {
                glow::TIMEOUT_EXPIRED => self.reads.push(read),
                // SAFETY: See the function docs
                glow::ALREADY_SIGNALED | glow::CONDITION_SATISFIED => unsafe { read.finish(gl) },
                // SAFETY: See the function docs
                _ => unsafe { read.fail(gl, "the GPU failed") },
            }
        }
        !self.reads.is_empty()
    }
}

/// The image read into a pack buffer, waiting for the GPU, see
/// [`ImageObjects::start_read`]
struct PendingRead {
    /// `None` once answered
    request: Option<ReadbackRequest>,
    /// Holds the pixels once the GPU is done
    buffer: glow::Buffer,
    /// Signaled once the GPU is done. `None` without sync objects (OpenGL
    /// 3.1): the next frame takes the pixels then, waiting for the GPU if it
    /// isn't done yet.
    fence: Option<Fence>,
    size: [NonZeroU32; 2],
}

/// Copies the bound pack buffer into `bytes`: by `getBufferSubData` on
/// WebGL2, which can't map buffers, by mapping it elsewhere, as OpenGL ES has
/// no `glGetBufferSubData`
///
/// # Safety
/// `gl` is current, a pack buffer of at least `bytes.len()` is bound.
unsafe fn copy_pack_buffer(gl: &glow::Context, bytes: &mut [u8]) {
    // SAFETY: See the function docs
    unsafe {
        #[cfg(target_arch = "wasm32")]
        gl.get_buffer_sub_data(glow::PIXEL_PACK_BUFFER, 0, bytes);
        #[cfg(not(target_arch = "wasm32"))]
        {
            let Ok(length) = i32::try_from(bytes.len()) else {
                return;
            };
            let mapped =
                gl.map_buffer_range(glow::PIXEL_PACK_BUFFER, 0, length, glow::MAP_READ_BIT);
            // A failed mapping is a GL error, taken by the caller
            if !mapped.is_null() {
                bytes.copy_from_slice(std::slice::from_raw_parts(mapped, bytes.len()));
                gl.unmap_buffer(glow::PIXEL_PACK_BUFFER);
            }
        }
    }
}

/// A GL sync object, like the names of the other GL objects only used with
/// its context while it paints
#[derive(Clone, Copy)]
struct Fence(glow::Fence);

// SAFETY: A handle only used on the thread painting with its context (where
// it was made), like the names of the other GL objects kept across frames
unsafe impl Send for Fence {}
// SAFETY: See `Send`
unsafe impl Sync for Fence {}

impl PendingRead {
    /// Takes the pixels out of the buffer to answer the request
    ///
    /// # Safety
    /// `gl` is the context the buffer was made on, and current.
    unsafe fn finish(mut self, gl: &glow::Context) {
        let [width, height] = self.size;
        let row_bytes = width.get() as usize * 4;
        let mut rgba = vec![0; row_bytes * height.get() as usize];
        // SAFETY: See the function docs
        let error = unsafe {
            let _ = take_errors(gl);
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, Some(self.buffer));
            copy_pack_buffer(gl, &mut rgba);
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, None);
            take_errors(gl)
        };
        // SAFETY: See the function docs
        unsafe { self.delete(gl) };
        let Some(request) = self.request.take() else {
            return;
        };
        // GL's rows are from bottom to top, swapped in place
        let (top, bottom) = rgba.split_at_mut(row_bytes * (height.get() as usize / 2));
        for (top, bottom) in top
            .chunks_exact_mut(row_bytes)
            .zip(bottom.rchunks_exact_mut(row_bytes))
        {
            top.swap_with_slice(bottom);
        }
        match error {
            None => request.answer(display_pixels(rgba, width, height)),
            Some(error) => {
                request.fail(format!("The image can't be read back: GL error {error:#x}"));
            }
        }
    }

    /// # Safety
    /// `gl` is the context the buffer was made on, and current.
    unsafe fn fail(mut self, gl: &glow::Context, why: &str) {
        // SAFETY: See the function docs
        unsafe { self.delete(gl) };
        if let Some(request) = self.request.take() {
            request.fail(format!("The image can't be read back: {why}"));
        }
    }

    /// # Safety
    /// `gl` is the context the buffer was made on, and current.
    unsafe fn delete(&self, gl: &glow::Context) {
        // SAFETY: See the function docs
        unsafe {
            gl.delete_buffer(self.buffer);
            if let Some(fence) = self.fence {
                gl.delete_sync(fence.0);
            }
        }
    }
}

/// A texture of `layout`, its pixels undefined
///
/// # Safety
/// `gl` is current.
unsafe fn create_texture(
    gl: &glow::Context,
    layout: &TextureLayout,
) -> Result<glow::Texture, String> {
    let (internal_format, ty) = TEXEL_FORMAT;
    // SAFETY: See the function docs
    unsafe {
        // Errors of earlier calls (egui doesn't check them in release builds)
        // would be taken for those of the allocation
        let _ = take_errors(gl);
        let texture = gl.create_texture()?;
        gl.active_texture(glow::TEXTURE0 + IMAGE_TEXTURE_UNIT);
        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
        // Integer textures are only complete without filtering, with the one
        // level they have
        for (parameter, value) in [
            (glow::TEXTURE_MIN_FILTER, glow::NEAREST),
            (glow::TEXTURE_MAG_FILTER, glow::NEAREST),
            (glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE),
            (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE),
            (glow::TEXTURE_MAX_LEVEL, 0),
        ] {
            gl.tex_parameter_i32(glow::TEXTURE_2D, parameter, value as i32);
        }
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            internal_format as i32,
            layout.width as i32,
            layout.height as i32,
            0,
            glow::RGBA_INTEGER,
            ty,
            glow::PixelUnpackData::Slice(None),
        );
        let error = take_errors(gl);
        gl.bind_texture(glow::TEXTURE_2D, None);
        gl.active_texture(glow::TEXTURE0);
        if let Some(error) = error {
            gl.delete_texture(texture);
            let reason = if error == glow::OUT_OF_MEMORY {
                "No GPU memory".to_owned()
            } else {
                format!("GL error {error:#x}")
            };
            return Err(format!(
                "{reason} for a texture of {}x{}",
                layout.width, layout.height
            ));
        }
        Ok(texture)
    }
}

/// Clears the error flags (there may be several), returns the first one.
///
/// # Safety
/// `gl` is current.
unsafe fn take_errors(gl: &glow::Context) -> Option<u32> {
    let mut first = None;
    // Bounded: a lost context may report errors forever
    for _ in 0..16 {
        // SAFETY: See the function docs
        match unsafe { gl.get_error() } {
            glow::NO_ERROR => break,
            error => {
                first.get_or_insert(error);
            }
        }
    }
    first
}

fn link_mask_program(gl: &glow::Context) -> Result<glow::Program, String> {
    let version = ShaderVersion::get(gl);
    // Integer attributes, `gl_VertexID` and uniform blocks
    if !matches!(version, ShaderVersion::Gl140 | ShaderVersion::Es300) {
        return Err(format!(
            "{version:?} is not supported, needs GLSL 1.40 or ES 3.00"
        ));
    }
    // Highp is mandatory for both stages in ES 3.00
    let precision = if version.is_embedded() {
        "precision highp float;\nprecision highp int;\n"
    } else {
        ""
    };
    let header = format!("{}{precision}", version.version_declaration());
    let program = link(
        gl,
        [
            format!("{header}{MASK_VERTEX}"),
            format!("{header}{MASK_FRAGMENT}"),
        ],
        // Explicit, `layout(location)` would need GLSL 3.30 on desktop
        &[(0, "a_runs_x"), (1, "a_runs_y")],
    )
    .map_err(|e| format!("Mask {e}"))?;
    // SAFETY: GL calls on the painter's context, which is current while it paints
    unsafe {
        let Some(block) = gl.get_uniform_block_index(program, "MaskUniforms") else {
            gl.delete_program(program);
            return Err("Mask program has no MaskUniforms".to_owned());
        };
        gl.uniform_block_binding(program, block, MASK_UNIFORMS_BINDING);
    }
    Ok(program)
}

fn link_image_program(
    gl: &glow::Context,
    header: &str,
    code: &ShaderCode,
) -> Result<ImageProgram, String> {
    let program = link(gl, image::glsl_sources(header, code), &[])?;
    // SAFETY: GL calls on the painter's context, which is current while it paints
    unsafe {
        let Some(block) = gl.get_uniform_block_index(program, "ImageUniforms") else {
            gl.delete_program(program);
            return Err("The program has no ImageUniforms".to_owned());
        };
        gl.uniform_block_binding(program, block, IMAGE_UNIFORMS_BINDING);
        // The shader's own, if it has one
        let uniforms_size = match gl.get_uniform_block_index(program, "ShaderUniforms") {
            Some(block) => {
                gl.uniform_block_binding(program, block, SHADER_UNIFORMS_BINDING);
                let size = gl.get_active_uniform_block_parameter_i32(
                    program,
                    block,
                    glow::UNIFORM_BLOCK_DATA_SIZE,
                );
                usize::try_from(size).unwrap_or_default()
            }
            None => 0,
        };
        // Unused by shaders which don't read the pixels
        if let Some(texels) = gl.get_uniform_location(program, "imanot_texels") {
            // egui binds its own program again after the paint callback
            gl.use_program(Some(program));
            gl.uniform_1_i32(Some(&texels), IMAGE_TEXTURE_UNIT as i32);
        }
        Ok(ImageProgram {
            program,
            uniforms_size,
        })
    }
}

/// The program of the vertex and the fragment shader in `sources`, with the
/// attributes at the given locations.
fn link(
    gl: &glow::Context,
    sources: [String; 2],
    attributes: &[(u32, &str)],
) -> Result<glow::Program, String> {
    // SAFETY: GL calls on the painter's context, which is current while it paints
    unsafe {
        let program = gl.create_program()?;
        let mut shaders = Vec::new();
        let mut compiled = Ok(());
        for (kind, source) in [glow::VERTEX_SHADER, glow::FRAGMENT_SHADER]
            .into_iter()
            .zip(sources)
        {
            let shader = gl.create_shader(kind)?;
            gl.shader_source(shader, &source);
            gl.compile_shader(shader);
            if !gl.get_shader_compile_status(shader) {
                let stage = if kind == glow::VERTEX_SHADER {
                    "vertex"
                } else {
                    "fragment"
                };
                compiled = Err(format!(
                    "{stage} shader: {}",
                    gl.get_shader_info_log(shader)
                ));
                // Not attached, detaching it would be an error
                gl.delete_shader(shader);
                break;
            }
            gl.attach_shader(program, shader);
            shaders.push(shader);
        }
        if compiled.is_ok() {
            for &(location, name) in attributes {
                gl.bind_attrib_location(program, location, name);
            }
            gl.link_program(program);
        }
        // The attached ones
        for shader in shaders {
            gl.detach_shader(program, shader);
            gl.delete_shader(shader);
        }
        if let Err(e) = compiled {
            gl.delete_program(program);
            return Err(e);
        }
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            return Err(format!("program: {log}"));
        }
        Ok(program)
    }
}
