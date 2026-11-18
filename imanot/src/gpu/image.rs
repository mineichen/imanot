//! Images drawn by an [`ImageShader`](super::ImageShader), the part all
//! backends share.
//!
//! The pixels go to the GPU as they are in memory, there is no conversion
//! (e.g. to RGBA8) on the CPU: the bytes of the channels are the components of
//! the texels of one texture (RGBA of unsigned 8 bit integers, four bytes per
//! texel). Each channel starts at a row of its own: channels may differ in
//! their primitive, elements per pixel and size. The rows wrap around, the
//! size of the texture is unrelated to the image's. So an image takes the GPU
//! memory its pixels take in RAM, plus less than a row of texels per channel.
//! Shaders read the elements with `imanot_load`, which knows the layout (see
//! [`TextureLayout`]).
//!
//! The image is a single quad covering the viewport of the paint callback,
//! which is the visible part of the image. Its fragments know their position
//! in image pixels and ask the shader for the color of the pixel there, or of
//! the four pixels around for bilinear filtering while zoomed out. The texture
//! is only uploaded when the image changes, see [`LoadedImage`].

use std::{
    num::NonZeroU32,
    sync::{Arc, Mutex, PoisonError},
};

use egui::{Rect, epaint::ViewportInPixels, layers::ShapeIdx};
use imbuf::DynamicImage;

#[cfg(any(feature = "glow", feature = "wgpu"))]
use super::ShaderCode;
use super::{GpuBackend, ReadbackRequest, Shader, ShaderId};
use crate::{ImageError, LoadedImage};

/// The uniform block of the shaders, before the shader's own.
#[cfg(feature = "glow")]
const UNIFORMS_GLSL: &str = include_str!("shader/image_uniforms.glsl");
#[cfg(feature = "glow")]
const VERTEX_GLSL: &str = include_str!("shader/image.vert");
#[cfg(feature = "glow")]
const FRAGMENT_GLSL: &str = include_str!("shader/image.frag");
#[cfg(feature = "wgpu")]
const IMAGE_WGSL: &str = include_str!("shader/image.wgsl");

/// Channels of an image the GPU stores at most, see `imanot_channels`
pub(crate) const MAX_CHANNELS: usize = 4;

#[cfg(test)]
thread_local! {
    /// Images whose pixels this thread wrote into a texture, see
    /// [`TextureLayout::uploads`]. The backends upload on the thread painting.
    pub(super) static UPLOADS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The `ImageUniforms` block of the shaders, see `shader/image_uniforms.glsl`
/// and `shader/image.wgsl` for what the fields hold. Vectors of 16 bytes, so
/// std140 and WGSL lay them out alike.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ImageUniforms {
    clip_to_pixel: [f32; 4],
    image: [u32; 4],
    draw: [f32; 4],
    channels: [[u32; 4]; MAX_CHANNELS],
}

/// Bytes of [`ImageUniforms`]
pub(super) const UNIFORM_SIZE: usize = size_of::<ImageUniforms>();

/// The uniform block of a shader's code for a frame, as its settings wrote
/// it (see [`ShaderSettings::write_uniforms`](super::ShaderSettings::write_uniforms)).
/// Clones are cheap and share the bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct UniformBlock {
    /// Padded with zeros to a multiple of 16 bytes, at least 16: no GPU binds
    /// empty buffers, WGSL rounds the size of structs up to their alignment
    bytes: Arc<[u8]>,
    /// Of the bytes the settings wrote: the block changed if it did
    hash: u64,
}

impl UniformBlock {
    pub(crate) fn new(written: &[u8]) -> Self {
        let mut hasher = std::hash::DefaultHasher::new();
        std::hash::Hash::hash(written, &mut hasher);
        let mut bytes = written.to_vec();
        bytes.resize(written.len().next_multiple_of(16).max(16), 0);
        Self {
            bytes: bytes.into(),
            hash: std::hash::Hasher::finish(&hasher),
        }
    }

    pub(crate) fn hash(&self) -> u64 {
        self.hash
    }

    #[cfg_attr(
        not(any(feature = "glow", feature = "wgpu")),
        allow(dead_code, reason = "Only used by the backends")
    )]
    pub(super) fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}
/// Vertices of the quad, a triangle strip
pub(super) const VERTICES: u32 = 4;

/// Vertex and fragment shader for [`Glow`](super::Glow), `header` being the
/// `#version` line (and precision statements).
#[cfg(feature = "glow")]
pub(super) fn glsl_sources(header: &str, code: &ShaderCode) -> [String; 2] {
    [
        format!("{header}{UNIFORMS_GLSL}{VERTEX_GLSL}"),
        // Errors in the code of the shader report its own line numbers
        format!(
            "{header}{UNIFORMS_GLSL}{FRAGMENT_GLSL}\n#line 1 1\n{}",
            code.glsl_code()
        ),
    ]
}

/// The shader module for [`Wgpu`](super::Wgpu)
#[cfg(feature = "wgpu")]
pub(super) fn wgsl_source(code: &ShaderCode) -> String {
    format!("{IMAGE_WGSL}\n{}", code.wgsl_code())
}

/// Where the pixels of an image are in its texture, see the module docs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TextureLayout {
    /// Of the texture, in texels of four bytes
    pub(super) width: u32,
    pub(super) height: u32,
    /// The first `channel_count`
    channels: [ChannelLayout; MAX_CHANNELS],
    channel_count: usize,
}

/// A channel of an image in its texture, see `imanot_channels`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ChannelLayout {
    /// In pixels
    width: u32,
    height: u32,
    elements: u8,
    /// Of an element: 1, 2 or 4
    bytes: u8,
    /// Whether the elements are `f32`, otherwise unsigned integers
    float: bool,
    /// The texture row its bytes start at
    first_row: u32,
}

impl ChannelLayout {
    /// Of `imanot_channels`
    fn uniform(&self) -> [u32; 4] {
        let format =
            u32::from(self.elements) | u32::from(self.bytes) << 8 | u32::from(self.float) << 16;
        [self.width, self.height, format, self.first_row]
    }
}

impl TextureLayout {
    /// The texture for `image`, whose sides are at most `max_side` texels.
    /// Fails for more than [`MAX_CHANNELS`] channels, and for elements of
    /// other than 8, 16 or 32 bits.
    pub(crate) fn new(image: &LoadedImage, max_side: u32) -> Result<Self, ImageError> {
        if image.len() > MAX_CHANNELS {
            return Err(ImageError::TooManyChannels(image.len()));
        }
        let (width, height) = image.dimensions();
        let too_large = || ImageError::TooLarge {
            width,
            height,
            channels: image.describe(),
            max_texture_side: max_side,
        };
        let mut channels = [ChannelLayout::default(); MAX_CHANNELS];
        let mut texels = [0u64; MAX_CHANNELS];
        for ((layout, texels), channel) in channels.iter_mut().zip(&mut texels).zip(image.iter()) {
            let pixel = channel.pixel_layout();
            let bytes = match pixel.primitive_bit_size.get() {
                bits @ (8 | 16 | 32) => (bits / 8) as u8,
                bits => return Err(ImageError::ElementBits(bits)),
            };
            let (width, height) = channel.dimensions();
            let channel_bytes = u64::from(width.get())
                * u64::from(height.get())
                * u64::from(pixel.elements.get())
                * u64::from(bytes);
            // The shaders index the bytes of a channel with 32 bits
            if channel_bytes > u64::from(u32::MAX) {
                return Err(too_large());
            }
            *texels = channel_bytes.div_ceil(4);
            *layout = ChannelLayout {
                width: width.get(),
                height: height.get(),
                elements: pixel.elements.get(),
                bytes,
                float: channel.type_hint() == "f32",
                first_row: 0,
            };
        }
        let texels = &texels[..image.len()];
        let max_side = u64::from(max_side.max(1));
        let rows = |width: u64| texels.iter().map(|t| t.div_ceil(width)).sum::<u64>();
        // As narrow as the rows fit: less than a row is wasted per channel
        let mut texture_width = texels.iter().sum::<u64>().div_ceil(max_side).max(1);
        while texture_width <= max_side && rows(texture_width) > max_side {
            texture_width += 1;
        }
        if texture_width > max_side {
            return Err(too_large());
        }
        let mut first_row = 0;
        for (layout, texels) in channels.iter_mut().zip(texels) {
            // Fits, there are at most `max_side` rows
            layout.first_row = first_row as u32;
            first_row += texels.div_ceil(texture_width);
        }
        Ok(Self {
            width: texture_width as u32,
            height: first_row as u32,
            channels,
            channel_count: image.len(),
        })
    }

    /// Bytes of a row of the texture
    pub(super) fn row_bytes(&self) -> usize {
        self.width as usize * 4
    }

    /// Of `imanot_channels`
    fn channel_uniforms(&self) -> [[u32; 4]; MAX_CHANNELS] {
        let mut uniforms = [[0; 4]; MAX_CHANNELS];
        for (uniform, channel) in uniforms
            .iter_mut()
            .zip(&self.channels[..self.channel_count])
        {
            *uniform = channel.uniform();
        }
        uniforms
    }

    /// What to write into the texture for `image`, which has this layout: the
    /// full rows of each channel straight from its buffer, its last row
    /// padded with zeros.
    pub(super) fn uploads<'a>(&self, image: &'a DynamicImage) -> impl Iterator<Item = Rows<'a>> {
        #[cfg(test)]
        UPLOADS.set(UPLOADS.get() + 1);
        let row_bytes = self.row_bytes();
        let first_rows = self.channels.map(|channel| channel.first_row);
        image.iter().zip(first_rows).flat_map(move |(data, first)| {
            let bytes = data.buffer_flat_bytes();
            let full = bytes.len() / row_bytes;
            let (full_bytes, rest) = bytes.split_at(full * row_bytes);
            let full_rows = (full > 0).then_some(Rows {
                y: first,
                count: full as u32,
                data: RowData::Image(full_bytes),
            });
            let last_row = (!rest.is_empty()).then(|| {
                let mut padded = vec![0; row_bytes];
                padded[..rest.len()].copy_from_slice(rest);
                Rows {
                    y: first + full as u32,
                    count: 1,
                    data: RowData::Padded(padded),
                }
            });
            full_rows.into_iter().chain(last_row)
        })
    }
}

/// Rows `y..y + count` of a texture, see [`TextureLayout::uploads`]
pub(super) struct Rows<'a> {
    pub(super) y: u32,
    pub(super) count: u32,
    data: RowData<'a>,
}

enum RowData<'a> {
    Image(&'a [u8]),
    Padded(Vec<u8>),
}

impl Rows<'_> {
    pub(super) fn bytes(&self) -> &[u8] {
        match &self.data {
            RowData::Image(bytes) => bytes,
            RowData::Padded(bytes) => bytes,
        }
    }
}

/// Draws the image of a [`State`](crate::State). Type-erased, so the state
/// isn't generic over its backend.
pub(crate) trait ImageDrawer {
    /// Puts `image` into `slot`, which is below the masks and the tools,
    /// drawn by the shader of `drawing` with its uniforms. Why the backend
    /// can't draw it is shown instead, as without `drawing` (all shaders for
    /// the image are broken). Reads it back for `readback`, if any.
    fn paint(
        &mut self,
        painter: &egui::Painter,
        slot: ShapeIdx,
        image_rect: Rect,
        image: &LoadedImage,
        drawing: Option<(&Shader, &UniformBlock)>,
        readback: Option<ReadbackRequest>,
    );

    /// The shaders the backend couldn't compile since the last call, see
    /// [`ImageShaders`](super::ImageShaders)
    fn take_broken_shaders(&mut self) -> Vec<ShaderId>;

    /// Frees the GPU memory of the image, once the frames drawing it are
    /// done: by a paint callback of `painter` (on top of the image), if the
    /// backend needs one. For when no image is shown.
    fn release(&mut self, painter: &egui::Painter);

    /// Whether it holds what the backend keeps on the GPU
    #[cfg(test)]
    fn holds_buffer(&self) -> bool;
}

pub(crate) struct GpuImage<B: GpuBackend> {
    /// What the backend keeps on the GPU, `None` until something is drawn
    buffer: Option<Arc<B::ImageBuffer>>,
    /// Told by the paint callbacks
    report: Arc<Mutex<DrawReport>>,
}

/// What the paint callbacks of a [`GpuImage`] tell it. They run after the
/// frame was built, so the state learns about it with the next frame (which
/// they request).
#[derive(Default)]
struct DrawReport {
    /// Why the backend can't draw the image, shown instead
    error: Option<DrawError>,
    /// Shaders the backend can't compile, for the state to choose others
    broken: Vec<ShaderId>,
}

#[derive(PartialEq)]
struct DrawError {
    /// [`LoadedImage::id`] of the image
    image: u64,
    /// Its shader if it can't be compiled, then another one may draw the image
    shader: Option<ShaderId>,
    message: String,
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<B: GpuBackend> GpuImage<B> {
    pub(crate) fn new() -> Self {
        Self {
            buffer: None,
            report: Arc::default(),
        }
    }
}

impl<B: GpuBackend> ImageDrawer for GpuImage<B> {
    fn paint(
        &mut self,
        painter: &egui::Painter,
        slot: ShapeIdx,
        image_rect: Rect,
        image: &LoadedImage,
        drawing: Option<(&Shader, &UniformBlock)>,
        readback: Option<ReadbackRequest>,
    ) {
        // The backend's viewport: no larger than needed, as zooming in makes
        // the image rect huge.
        let rect = painter.clip_rect().intersect(image_rect);
        if !rect.is_positive() {
            // Out of sight: a readback waits for the image to come into sight
            return;
        }
        match drawing {
            Some((shader, uniforms)) => {
                let frame = ImageFrame {
                    image: image.clone(),
                    shader: shader.clone(),
                    rect,
                    image_rect,
                    uniforms: uniforms.clone(),
                    report: self.report.clone(),
                    ctx: painter.ctx().clone(),
                };
                let buffer = self.buffer.get_or_insert_with(Arc::default).clone();
                if let Some(request) = readback {
                    // After the image callback in `slot`, which uploads the pixels
                    painter.add(B::readback_callback(buffer.clone(), frame.clone(), request));
                }
                painter.set(slot, B::image_callback(buffer, frame));
            }
            None => {
                if let Some(request) = readback {
                    request.fail(format!("No shader draws images of {}", image.describe()));
                }
            }
        }
        let report = lock(&self.report);
        // A broken shader was replaced by another one, unless there is none
        if let Some(error) = report.error.as_ref().filter(|error| {
            error.image == image.id() && (error.shader.is_none() || drawing.is_none())
        }) {
            paint_error(painter, rect, &error.message);
        }
    }

    fn take_broken_shaders(&mut self) -> Vec<ShaderId> {
        std::mem::take(&mut lock(&self.report).broken)
    }

    fn release(&mut self, painter: &egui::Painter) {
        let Some(buffer) = self.buffer.take() else {
            return;
        };
        if let Some(callback) = B::release_callback(buffer, painter.clip_rect()) {
            painter.add(callback);
        }
    }

    #[cfg(test)]
    fn holds_buffer(&self) -> bool {
        self.buffer.is_some()
    }
}

/// `message` within `rect`, where the image would be
fn paint_error(painter: &egui::Painter, rect: Rect, message: &str) {
    let color = painter.ctx().global_style().visuals.error_fg_color;
    let galley = painter.layout(
        message.to_owned(),
        egui::FontId::proportional(14.0),
        color,
        (rect.width() - 16.0).max(16.0),
    );
    let centered = rect.center() - galley.size() / 2.0;
    // Its start at least, if it doesn't fit
    let top = centered.y.max(rect.top() + 8.0);
    painter.galley(egui::pos2(centered.x, top), galley, color);
}

/// What a backend needs to draw the image of one frame.
#[derive(Clone)]
pub struct ImageFrame {
    /// Shared with the state, uploaded if its id changed
    image: LoadedImage,
    shader: Shader,
    /// Where to draw, the paint callback's rect: the visible part of the image
    pub(super) rect: Rect,
    /// Where the whole image is, in points
    image_rect: Rect,
    /// The shader's own uniforms
    uniforms: UniformBlock,
    /// Of the [`GpuImage`] painting the frame
    report: Arc<Mutex<DrawReport>>,
    /// To show what the backend reports, with another frame
    ctx: egui::Context,
}

impl ImageFrame {
    /// The backend drew the image (or nothing but because there is nothing
    /// to draw, e.g. the image is out of sight)
    #[cfg_attr(
        not(any(feature = "glow", feature = "wgpu")),
        allow(dead_code, reason = "Only used by the backends")
    )]
    pub(super) fn drawn(&self) {
        self.report(None, false);
    }

    /// The backend can't draw the image, `message` tells why (and is logged
    /// by the backend, once)
    #[cfg_attr(
        not(any(feature = "glow", feature = "wgpu")),
        allow(dead_code, reason = "Only used by the backends")
    )]
    pub(super) fn failed(&self, message: impl Into<String>) {
        self.report(Some(message.into()), false);
    }

    /// The backend can't compile the shader, `message` tells why (logged by
    /// the backend, once)
    #[cfg_attr(
        not(any(feature = "glow", feature = "wgpu")),
        allow(dead_code, reason = "Only used by the backends")
    )]
    pub(super) fn shader_failed(&self, message: impl Into<String>) {
        self.report(Some(message.into()), true);
    }

    fn report(&self, message: Option<String>, shader_failed: bool) {
        let error = message.map(|message| DrawError {
            image: self.revision(),
            shader: shader_failed.then(|| self.shader.id()),
            message,
        });
        let mut report = lock(&self.report);
        let new_broken = shader_failed && !report.broken.contains(&self.shader.id());
        if new_broken {
            report.broken.push(self.shader.id());
        }
        if report.error != error || new_broken {
            report.error = error;
            drop(report);
            self.ctx.request_repaint();
        }
    }

    /// Changes with the pixels: upload them if it changed.
    #[cfg_attr(
        not(any(feature = "glow", feature = "wgpu")),
        allow(dead_code, reason = "Only read by the backends")
    )]
    pub(super) fn revision(&self) -> u64 {
        self.image.id()
    }

    #[cfg_attr(
        not(any(feature = "glow", feature = "wgpu")),
        allow(dead_code, reason = "Only read by the backends")
    )]
    pub(super) fn image(&self) -> &LoadedImage {
        &self.image
    }

    /// The uniform block of the shader: upload it if its hash changed (for
    /// the same shader)
    #[cfg_attr(
        not(any(feature = "glow", feature = "wgpu")),
        allow(dead_code, reason = "Only read by the backends")
    )]
    pub(super) fn shader_uniforms(&self) -> &UniformBlock {
        &self.uniforms
    }

    #[cfg_attr(
        not(any(feature = "glow", feature = "wgpu")),
        allow(dead_code, reason = "Only read by the backends")
    )]
    pub(super) fn shader(&self) -> &Shader {
        &self.shader
    }

    #[cfg_attr(not(feature = "wgpu"), allow(dead_code, reason = "Only used by wgpu"))]
    pub(super) fn ctx(&self) -> &egui::Context {
        &self.ctx
    }

    /// The `ImageUniforms` block of the shaders, for the viewport the backend
    /// draws into (the callback rect, rounded to pixels and clamped to the
    /// screen by egui). `None` if there is nothing to draw.
    pub(super) fn uniforms(
        &self,
        layout: &TextureLayout,
        viewport: &ViewportInPixels,
        pixels_per_point: f32,
    ) -> Option<[u8; UNIFORM_SIZE]> {
        self.uniform_values(layout, viewport, pixels_per_point)
            .map(bytemuck::cast)
    }

    /// The `ImageUniforms` block drawing the whole image into a target of
    /// `width` x `height` pixels, to read it back
    #[cfg_attr(
        not(any(feature = "glow", feature = "wgpu")),
        allow(dead_code, reason = "Only used by the backends")
    )]
    pub(super) fn readback_uniforms(
        &self,
        layout: &TextureLayout,
        width: NonZeroU32,
        height: NonZeroU32,
    ) -> Option<[u8; UNIFORM_SIZE]> {
        let size = egui::vec2(width.get() as f32, height.get() as f32);
        let whole = Self {
            image_rect: Rect::from_min_size(egui::Pos2::ZERO, size),
            ..self.clone()
        };
        let viewport = ViewportInPixels {
            left_px: 0,
            top_px: 0,
            from_bottom_px: 0,
            width_px: i32::try_from(width.get()).ok()?,
            height_px: i32::try_from(height.get()).ok()?,
        };
        whole.uniforms(layout, &viewport, 1.0)
    }

    fn uniform_values(
        &self,
        layout: &TextureLayout,
        viewport: &ViewportInPixels,
        pixels_per_point: f32,
    ) -> Option<ImageUniforms> {
        let image_size = self.image_rect.size() * pixels_per_point;
        if viewport.width_px <= 0
            || viewport.height_px <= 0
            || image_size.x <= 0.0
            || image_size.y <= 0.0
        {
            return None;
        }

        let (width, height): (NonZeroU32, NonZeroU32) = self.image.dimensions();
        let image_min = self.image_rect.min * pixels_per_point;
        // Image pixels per pixel of the render target
        let scale = [
            width.get() as f32 / image_size.x,
            height.get() as f32 / image_size.y,
        ];
        let half = [
            viewport.width_px as f32 / 2.0,
            viewport.height_px as f32 / 2.0,
        ];
        // Clip space: x to the right and y upwards, both in -1..1
        let clip_to_pixel = [
            half[0] * scale[0],
            -half[1] * scale[1],
            (viewport.left_px as f32 + half[0] - image_min.x) * scale[0],
            (viewport.top_px as f32 + half[1] - image_min.y) * scale[1],
        ];
        // Several image pixels per pixel on screen
        let bilinear = scale[0].max(scale[1]) > 1.0;
        Some(ImageUniforms {
            clip_to_pixel,
            image: [
                width.get(),
                height.get(),
                // At most `MAX_CHANNELS`, see `TextureLayout::new`
                layout.channel_count as u32,
                layout.width,
            ],
            draw: [f32::from(u8::from(bilinear)), 0.0, 0.0, 0.0],
            channels: layout.channel_uniforms(),
        })
    }
}

#[cfg(test)]
mod tests {
    use egui::{pos2, vec2};
    use imbuf::Image;

    use super::*;
    use crate::{TestResult, gpu::GrayShader};

    fn loaded<T>(width: u32, height: u32) -> TestResult<LoadedImage>
    where
        T: imbuf::PixelType + Default,
        T::Primitive: bytemuck::Pod,
    {
        let pixels = vec![T::default(); (width * height) as usize];
        let [width, height] = [width, height].map(|v| NonZeroU32::new(v).expect("Not zero"));
        Ok(LoadedImage::new(Image::<T, 1>::new_vec(
            pixels, width, height,
        )?))
    }

    /// The texture `layout` of `image` holds after its uploads
    fn uploaded(layout: &TextureLayout, image: &LoadedImage) -> Vec<u8> {
        let mut texture = vec![0xAA; layout.height as usize * layout.row_bytes()];
        for rows in layout.uploads(image) {
            assert_eq!(rows.bytes().len(), rows.count as usize * layout.row_bytes());
            let start = rows.y as usize * layout.row_bytes();
            texture[start..start + rows.bytes().len()].copy_from_slice(rows.bytes());
        }
        texture
    }

    /// What `imanot_load` of the shaders reads from `texture` (see
    /// `image.frag`): the bits of `element` of `pixel` (in the first channel)
    /// in `channel`
    fn load(
        layout: &TextureLayout,
        texture: &[u8],
        image: (u32, u32),
        channel: usize,
        (x, y): (u32, u32),
        element: u32,
    ) -> u32 {
        let [width, height, format, first_row] = layout.channel_uniforms()[channel];
        let (x, y) = if (width, height) == image {
            (x, y)
        } else {
            let scaled = |at: u32, size: u32, image: u32| {
                ((at as f32 * size as f32 / image as f32) as u32).min(size - 1)
            };
            (scaled(x, width, image.0), scaled(y, height, image.1))
        };
        let (elements, bytes) = (format & 0xff, (format >> 8) & 0xff);
        let byte = ((y * width + x) * elements + element) * bytes;
        let texel = byte >> 2;
        let at = (texel / layout.width + first_row) as usize * layout.row_bytes()
            + (texel % layout.width) as usize * 4;
        let t = |i: usize| u32::from(texture[at + i]);
        match (bytes, byte & 3) {
            (4, _) => t(0) | t(1) << 8 | t(2) << 16 | t(3) << 24,
            (2, 0) => t(0) | t(1) << 8,
            (2, _) => t(2) | t(3) << 8,
            (_, offset) => t(offset as usize),
        }
    }

    #[test]
    fn small_images_take_one_row_of_texels() -> TestResult {
        let layout = TextureLayout::new(&loaded::<[u8; 3]>(5, 2)?, 8192)?;
        // 30 bytes in 8 texels, the last one half filled
        assert_eq!((layout.width, layout.height), (1, 8));
        assert_eq!(layout.channel_uniforms()[0], [5, 2, 3 | 1 << 8, 0]);
        Ok(())
    }

    #[test]
    fn rows_wrap_and_waste_less_than_a_row() -> TestResult {
        // 4000 x 3000 gray u16: 6 million texels in rows of at most 8192
        let image = loaded::<u16>(4000, 3000)?;
        let layout = TextureLayout::new(&image, 8192)?;
        assert!(layout.width <= 8192 && layout.height <= 8192, "{layout:?}");
        let texels = u64::from(layout.width) * u64::from(layout.height);
        let wasted = texels - 6_000_000;
        assert!(wasted < u64::from(layout.width), "{layout:?}");
        assert_eq!(layout.channel_uniforms()[0], [4000, 3000, 1 | 2 << 8, 0]);
        Ok(())
    }

    #[test]
    fn images_wider_than_a_texture_fit_as_well() -> TestResult {
        let layout = TextureLayout::new(&loaded::<u8>(20_000, 3)?, 8192)?;
        assert!(layout.width <= 8192 && layout.height <= 8192, "{layout:?}");
        Ok(())
    }

    #[test]
    fn images_fill_the_largest_texture() -> TestResult {
        // 64 bytes: 16 texels of 4x4
        let layout = TextureLayout::new(&loaded::<[u8; 4]>(4, 4)?, 4)?;
        assert_eq!((layout.width, layout.height), (4, 4));
        let layout = TextureLayout::new(&loaded::<f32>(4, 4)?, 4)?;
        assert_eq!((layout.width, layout.height), (4, 4));
        assert!(TextureLayout::new(&loaded::<[u8; 4]>(4, 5)?, 4).is_err());
        Ok(())
    }

    #[test]
    fn channels_start_in_their_own_row() -> TestResult {
        let planar = Image::<u8, 3>::new_vec(
            (0..3 * 6).collect(),
            NonZeroU32::new(3).ok_or("Not zero")?,
            NonZeroU32::new(2).ok_or("Not zero")?,
        )?;
        let image = LoadedImage::new(planar);
        let layout = TextureLayout::new(&image, 3)?;
        // 6 bytes per channel: 2 texels in 1 row of 2
        assert_eq!((layout.width, layout.height), (2, 3));
        let uploads: Vec<_> = layout
            .uploads(&image)
            .map(|rows| (rows.y, rows.count, rows.bytes().to_vec()))
            .collect();
        assert_eq!(
            uploads,
            [
                (0, 1, vec![0, 1, 2, 3, 4, 5, 0, 0]),
                (1, 1, vec![6, 7, 8, 9, 10, 11, 0, 0]),
                (2, 1, vec![12, 13, 14, 15, 16, 17, 0, 0]),
            ]
        );
        let texture = uploaded(&layout, &image);
        assert_eq!(load(&layout, &texture, (3, 2), 2, (2, 1), 0), 17);
        assert!(
            TextureLayout::new(&image, 2).is_err(),
            "6 texels don't fit 2x2"
        );
        Ok(())
    }

    #[test]
    fn uploads_put_every_element_where_the_shaders_read_it() -> TestResult {
        let (width, height) = (7, 5);
        let pixels: Vec<[u16; 3]> = (0..width * height)
            .map(|i| [0, 1, 2].map(|e| (i * 3 + e) as u16))
            .collect();
        let image = LoadedImage::new(Image::<[u16; 3], 1>::new_vec(
            pixels,
            NonZeroU32::new(width).ok_or("Not zero")?,
            NonZeroU32::new(height).ok_or("Not zero")?,
        )?);
        // 210 bytes: 53 texels in rows of 7, the last one partly filled
        let layout = TextureLayout::new(&image, 8)?;
        assert_eq!((layout.width, layout.height), (7, 8));
        let texture = uploaded(&layout, &image);
        for y in 0..height {
            for x in 0..width {
                for element in 0..3 {
                    let expected = (y * width + x) * 3 + element;
                    let loaded = load(&layout, &texture, (width, height), 0, (x, y), element);
                    assert_eq!(loaded, expected, "{x},{y}.{element}");
                }
            }
        }
        Ok(())
    }

    /// E.g. a depth image with a smaller intensity image of another type
    #[test]
    fn channels_may_differ_in_primitive_and_size() -> TestResult {
        let depth: Vec<f32> = (0..16).map(|v| v as f32 * 0.5).collect();
        let intensity: Vec<u16> = vec![10, 20, 30, 40];
        let image = LoadedImage::new(DynamicImage::from_channels(
            imbuf::DynamicImageChannel::new_vec(
                depth,
                NonZeroU32::new(4).ok_or("Not zero")?,
                NonZeroU32::new(4).ok_or("Not zero")?,
            )?,
            [imbuf::DynamicImageChannel::new_vec(
                intensity,
                NonZeroU32::new(2).ok_or("Not zero")?,
                NonZeroU32::new(2).ok_or("Not zero")?,
            )?],
        ));
        let layout = TextureLayout::new(&image, 8)?;
        // 16 texels of depth, 2 of intensity
        assert_eq!(
            layout.channel_uniforms()[0],
            [4, 4, 1 | 4 << 8 | 1 << 16, 0]
        );
        let [_, _, format, first_row] = layout.channel_uniforms()[1];
        assert_eq!(format, 1 | 2 << 8, "Unsigned 16 bit");
        assert_eq!(first_row, 16_u32.div_ceil(layout.width));
        let texture = uploaded(&layout, &image);
        for (x, y) in [(0, 0), (3, 1), (2, 3)] {
            let depth = load(&layout, &texture, (4, 4), 0, (x, y), 0);
            assert_eq!(f32::from_bits(depth), (y * 4 + x) as f32 * 0.5);
            let intensity = load(&layout, &texture, (4, 4), 1, (x, y), 0);
            assert_eq!(intensity, [10, 20, 30, 40][(y / 2 * 2 + x / 2) as usize]);
        }
        Ok(())
    }

    #[test]
    fn at_most_four_channels_and_elements_of_whole_bytes_up_to_four() -> TestResult {
        let five = Image::<u8, 5>::new_vec(vec![1; 5], NonZeroU32::MIN, NonZeroU32::MIN)?;
        assert!(matches!(
            TextureLayout::new(&LoadedImage::new(five), 8192),
            Err(ImageError::TooManyChannels(5))
        ));
        assert!(matches!(
            TextureLayout::new(&loaded::<f64>(1, 1)?, 8192),
            Err(ImageError::ElementBits(64))
        ));
        Ok(())
    }

    #[test]
    fn uniforms_map_the_viewport_onto_the_image() -> TestResult {
        let image = loaded::<u8>(20, 10)?;
        let image_rect = Rect::from_min_size(pos2(10.0, 20.0), vec2(100.0, 50.0));
        let shader = Shader::new(GrayShader);
        let frame = ImageFrame {
            image: image.clone(),
            shader,
            rect: image_rect,
            image_rect,
            uniforms: UniformBlock::new(&[]),
            report: Arc::default(),
            ctx: egui::Context::default(),
        };
        let layout = TextureLayout::new(&image, 8192)?;
        // The right half of the image, with 2 pixels per point
        let viewport = ViewportInPixels {
            left_px: 120,
            top_px: 40,
            from_bottom_px: 0,
            width_px: 100,
            height_px: 100,
        };
        let uniforms = frame
            .uniform_values(&layout, &viewport, 2.0)
            .ok_or("Has an area")?;
        let [x_scale, y_scale, x_offset, y_offset] = uniforms.clip_to_pixel;
        let pixel = |x: f32, y: f32| (x * x_scale + x_offset, y * y_scale + y_offset);
        assert_eq!(pixel(-1.0, 1.0), (10.0, 0.0), "Top left of the viewport");
        assert_eq!(pixel(1.0, -1.0), (20.0, 10.0), "Bottom right");
        assert_eq!(uniforms.image, [20, 10, 1, layout.width]);
        assert_eq!(uniforms.channels[0], [20, 10, 1 | 1 << 8, 0]);
        assert_eq!(
            uniforms.draw[0], 0.0,
            "Zoomed in: 10 pixels per image pixel"
        );
        let bytes = frame
            .uniforms(&layout, &viewport, 2.0)
            .ok_or("Has an area")?;
        assert_eq!(bytes, bytemuck::cast::<_, [u8; UNIFORM_SIZE]>(uniforms));

        let zoomed_out = frame
            .uniform_values(&layout, &viewport, 0.1)
            .ok_or("Has an area")?;
        assert_eq!(zoomed_out.draw[0], 1.0, "Bilinear");

        let empty = ViewportInPixels {
            width_px: 0,
            ..viewport
        };
        assert!(frame.uniforms(&layout, &empty, 2.0).is_none());
        Ok(())
    }

    /// The fields of [`ImageUniforms`], in order, as the shaders declare them
    #[test]
    #[cfg(all(feature = "glow", feature = "wgpu"))]
    fn shaders_declare_the_uniforms_alike() {
        // GLSL, WGSL, vectors of 16 bytes
        let channels = (
            format!("uvec4 imanot_channels[{MAX_CHANNELS}]"),
            format!("channels: array<vec4<u32>, {MAX_CHANNELS}>"),
            MAX_CHANNELS,
        );
        let fields = [
            (
                "vec4 imanot_clip_to_pixel".into(),
                "clip_to_pixel: vec4<f32>".into(),
                1,
            ),
            ("uvec4 imanot_image".into(), "image: vec4<u32>".into(), 1),
            ("vec4 imanot_draw".into(), "draw: vec4<f32>".into(), 1),
            channels,
        ];
        let vectors: usize = fields.iter().map(|(_, _, vectors)| vectors).sum();
        assert_eq!(UNIFORM_SIZE, vectors * 16);
        let (mut glsl_at, mut wgsl_at) = (0, 0);
        for (glsl, wgsl, _) in &fields {
            let glsl_found = UNIFORMS_GLSL[glsl_at..].find(&format!("{glsl};"));
            let wgsl_found = IMAGE_WGSL[wgsl_at..].find(&format!("{wgsl},"));
            glsl_at += glsl_found.unwrap_or_else(|| panic!("{glsl} after the previous field"));
            wgsl_at += wgsl_found.unwrap_or_else(|| panic!("{wgsl} after the previous field"));
        }
        // No other fields, the block's own `};` aside
        assert_eq!(UNIFORMS_GLSL.matches(';').count() - 1, fields.len());
    }

    #[test]
    fn shader_uniforms_are_padded_to_16_bytes_and_never_empty() {
        let sizes = |written: usize| UniformBlock::new(&vec![7; written]).bytes().len();
        assert_eq!(
            [0, 1, 12, 16, 17].map(sizes),
            [16, 16, 16, 16, 32],
            "Written bytes -> bound bytes"
        );
        let block = UniformBlock::new(&[1, 2, 3]);
        assert_eq!(block.bytes()[..4], [1, 2, 3, 0], "Padded with zeros");
    }

    #[test]
    fn errors_are_shown_until_the_image_is_drawn() -> TestResult {
        let image = loaded::<u8>(2, 2)?;
        let shader = Shader::new(GrayShader);
        let report = Arc::new(Mutex::new(DrawReport::default()));
        let frame = ImageFrame {
            image: image.clone(),
            shader: shader.clone(),
            rect: Rect::ZERO,
            image_rect: Rect::ZERO,
            uniforms: UniformBlock::new(&[]),
            report: report.clone(),
            ctx: egui::Context::default(),
        };
        let error =
            |report: &DrawReport| report.error.as_ref().map(|e| (e.shader, e.message.clone()));

        frame.failed("Too large");
        assert_eq!(error(&lock(&report)), Some((None, "Too large".to_owned())));
        assert!(lock(&report).broken.is_empty());

        frame.shader_failed("Doesn't compile");
        assert_eq!(
            error(&lock(&report)),
            Some((Some(shader.id()), "Doesn't compile".to_owned()))
        );
        assert_eq!(lock(&report).broken, [shader.id()]);

        frame.drawn();
        assert_eq!(error(&lock(&report)), None);
        Ok(())
    }
}
