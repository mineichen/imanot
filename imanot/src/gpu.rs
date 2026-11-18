//! Drawing on the GPU, with the renderer eframe uses.
//!
//! egui only knows textured triangles. The image and its masks are drawn by
//! backend specific paint callbacks instead: the image by an [`ImageShader`]
//! straight from its pixels as they are in memory (see [`shader`]), the masks
//! from their ranges without a texture. A [`State`](crate::State) is created
//! for one [`GpuBackend`] and only draws with it:
//!
//! ```ignore
//! // eframe's `glow` renderer (the default)
//! let state = State::new::<imanot::gpu::Glow>(&cc.egui_ctx, tools);
//! ```
//!
//! Each backend is behind the cargo feature of the same name. Several can be
//! enabled at once, the [`State`](crate::State) decides which one it uses.

use std::sync::Arc;

#[cfg(feature = "glow")]
mod glow;
#[cfg_attr(
    not(any(feature = "glow", feature = "wgpu")),
    allow(dead_code, reason = "Only read by the backends")
)]
mod image;
#[cfg_attr(
    not(any(feature = "glow", feature = "wgpu")),
    allow(dead_code, reason = "Only read by the backends")
)]
mod mask;
mod readback;
pub mod shader;
#[cfg(all(test, any(feature = "glow", feature = "wgpu")))]
mod tests;
#[cfg(feature = "wgpu")]
mod wgpu;

#[cfg(feature = "glow")]
pub use self::glow::Glow;
#[cfg(feature = "wgpu")]
pub use self::wgpu::Wgpu;
pub use readback::{DisplayPixels, DisplayReader, DisplayedImage};
pub use shader::{
    GrayShader, ImageShader, ImageShaders, LimitSettings, LimitUniforms, RgbShader, Shader,
    ShaderCode, ShaderId, ShaderSettings, ShaderUniforms,
};

pub(crate) use image::{GpuImage, ImageDrawer, TextureLayout, UniformBlock};
pub(crate) use mask::{GpuMasks, MaskPainter};
pub(crate) use readback::{DisplayRequests, ReadbackRequest, display_channel};

/// A renderer imanot can draw with: [`Glow`] or [`Wgpu`], matching the
/// renderer of eframe. Only implemented within imanot.
pub trait GpuBackend: sealed::Sealed + 'static {
    /// What a [`State`](crate::State) keeps on the GPU to draw its masks:
    /// the buffer holding the ranges and whatever the backend needs to draw
    /// them. Created empty, the GPU objects are created by the first paint.
    type MaskBuffer: Default + Send + Sync + 'static;

    /// What a [`State`](crate::State) keeps on the GPU to draw its image:
    /// the texture holding the pixels and whatever the backend needs to draw
    /// them. Created empty, the GPU objects are created by the first paint.
    type ImageBuffer: Default + Send + Sync + 'static;

    /// The paint callback drawing `frame` with `buffer`.
    fn mask_callback(buffer: Arc<Self::MaskBuffer>, frame: mask::MaskFrame) -> egui::PaintCallback;

    /// The paint callback drawing `frame` with `buffer`.
    fn image_callback(
        buffer: Arc<Self::ImageBuffer>,
        frame: image::ImageFrame,
    ) -> egui::PaintCallback;

    /// The paint callback reading back the image of `frame` for `request`:
    /// drawn into a texture of its own (see [`readback::readback_size`]),
    /// without masks and tools. Painted after the image callback of the same
    /// frame, which uploaded the pixels into `buffer`.
    fn readback_callback(
        buffer: Arc<Self::ImageBuffer>,
        frame: image::ImageFrame,
        request: ReadbackRequest,
    ) -> egui::PaintCallback;

    /// The paint callback (within `rect`) freeing what `buffer` holds on the
    /// GPU, painted after the callbacks drawing with it. `None` if dropping
    /// `buffer` frees it.
    fn release_callback(
        buffer: Arc<Self::ImageBuffer>,
        rect: egui::Rect,
    ) -> Option<egui::PaintCallback>;
}

mod sealed {
    pub trait Sealed {}
}

/// Draws nothing: for tests, which never paint. The callbacks tell what they
/// would draw: `"image:<name of the shader>"` (a `String`) or `"masks"` (a
/// `&str`).
#[cfg(test)]
pub(crate) struct Headless;

#[cfg(test)]
impl sealed::Sealed for Headless {}

#[cfg(test)]
impl GpuBackend for Headless {
    type MaskBuffer = ();
    type ImageBuffer = ();

    fn mask_callback(_buffer: Arc<()>, frame: mask::MaskFrame) -> egui::PaintCallback {
        egui::PaintCallback {
            rect: frame.rect,
            callback: Arc::new("masks"),
        }
    }

    fn image_callback(_buffer: Arc<()>, frame: image::ImageFrame) -> egui::PaintCallback {
        egui::PaintCallback {
            rect: frame.rect,
            callback: Arc::new(format!("image:{}", frame.shader().name())),
        }
    }

    /// Answers right away, with black pixels of the size of the image
    fn readback_callback(
        _buffer: Arc<()>,
        frame: image::ImageFrame,
        request: ReadbackRequest,
    ) -> egui::PaintCallback {
        let (width, height) = request.original().dimensions();
        let rgba = vec![0; width.get() as usize * height.get() as usize * 4];
        request.answer(readback::display_pixels(rgba, width, height));
        egui::PaintCallback {
            rect: frame.rect,
            callback: Arc::new("readback"),
        }
    }

    fn release_callback(_buffer: Arc<()>, _rect: egui::Rect) -> Option<egui::PaintCallback> {
        None
    }
}
