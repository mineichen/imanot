//! Shaders drawing images: plugins of a [`State`](crate::State).
//!
//! The pixels of an image go to the GPU as they are, e.g. one byte per pixel
//! for gray `u8`, two for gray `u16`. An [`ImageShader`] tells the color of
//! each pixel: imanot calls its `pixel_color` function, which reads the pixel
//! with the functions below. Everything else is done by imanot: placing the
//! image, filtering (nearest neighbor while zoomed in, bilinear while zoomed
//! out), blending and color spaces.
//!
//! The GPU stores images of up to 4 channels, with elements of 8, 16 or 32
//! bits. Channels may differ in their size, primitive and elements per pixel,
//! e.g. a depth image of `f32` and a smaller one of `u16` intensities.
//!
//! A shader has code for each backend (see [`ShaderCode`]): GLSL for
//! [`Glow`](super::Glow) and WGSL for [`Wgpu`](super::Wgpu). Only the code of
//! the enabled backends is kept, and only that of the backend used is
//! compiled.
//!
//! # Uniforms
//!
//! A shader declares a uniform block of its own, with whatever it needs. Its
//! [`ShaderSettings`] write the block, see
//! [`ShaderSettings::write_uniforms`]: as bytes laid out like the
//! declaration (std140 for GLSL, the uniform layout of WGSL), e.g. those of a
//! `#[repr(C)]` struct of 4 byte scalars. Mind the alignment of vectors
//! (`vec3` like `vec4`) and arrays (16 bytes per element) if there are any.
//! The block may be up to 16 KiB, but no larger than what the settings write:
//! a shader whose block is larger is broken (another one draws the image, see
//! [`ImageShaders`]). Shaders without settings write nothing.
//!
//! # GLSL
//!
//! GLSL 3.00 ES on WebGL2, 3.30 (or 1.40 on old drivers) on desktops. The
//! block is the one named `ShaderUniforms`, without an instance name (GLSL
//! 1.40 has none), so its members are global names:
//!
//! ```glsl
//! layout(std140) uniform ShaderUniforms {
//!     float gray_offset;
//!     float gray_scale;
//! };
//!
//! // Gamma space RGBA (like egui's colors), not premultiplied, 0..1
//! vec4 pixel_color(uvec2 pixel) {
//!     uint bits = imanot_load(0u, pixel, 0u);
//!     if (!imanot_is_number(0u, bits)) {
//!         return vec4(0.0);
//!     }
//!     float gray = clamp((imanot_number(0u, bits) - gray_offset) * gray_scale, 0.0, 1.0);
//!     return vec4(vec3(gray), 1.0);
//! }
//! ```
//!
//! - `uint imanot_load(uint channel, uvec2 pixel, uint element)`: the bits of
//!   an element, zero-extended to 32. `pixel` is one of the image (its first
//!   channel): channels of another size are read at the same place.
//! - `float imanot_number(uint channel, uint bits)`: the bits as number,
//!   according to the primitive of `channel` (`f32` or an unsigned integer)
//! - `bool imanot_is_number(uint channel, uint bits)`: `false` for NaN and
//!   infinite floats
//! - `uvec4 imanot_image`: width and height of the image, its channels (at
//!   most 4)
//! - `uvec4 imanot_channels[4]`: of each channel its width, height and
//!   format: elements per pixel, bytes per element `<< 8`, `1 << 16` for
//!   floats
//!
//! # WGSL
//!
//! The block is the binding 0 of group 1:
//!
//! ```wgsl
//! struct Gray {
//!     offset: f32,
//!     scale: f32,
//! }
//!
//! @group(1) @binding(0) var<uniform> gray: Gray;
//!
//! fn pixel_color(pixel: vec2<u32>) -> vec4<f32> {
//!     let bits = imanot_load(0u, pixel, 0u);
//!     if !imanot_is_number(0u, bits) {
//!         return vec4<f32>(0.0);
//!     }
//!     let gray = clamp((imanot_number(0u, bits) - gray.offset) * gray.scale, 0.0, 1.0);
//!     return vec4<f32>(vec3<f32>(gray), 1.0);
//! }
//! ```
//!
//! The same functions, `imanot.image` and `imanot.channels` instead.

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    fmt,
    num::NonZeroU32,
    sync::{
        Arc, OnceLock, Weak,
        atomic::{AtomicU64, Ordering},
    },
};

use imbuf::{DynamicImage, DynamicImageChannel};

use crate::{Limits, LoadedImage, full_range, percentile_range};

/// Draws the images it supports, see the [module docs](self).
///
/// Add it to the [`ImageShaders`] of a [`State`](crate::State).
pub trait ImageShader: Send + Sync + 'static {
    /// To tell shaders apart, e.g. to choose one
    fn name(&self) -> &str;

    /// Whether it draws `image`, e.g. by the
    /// [`pixel_layout`](imbuf::DynamicImageChannel::pixel_layout) and the
    /// [`type_hint`](imbuf::DynamicImageChannel::type_hint) of its channels.
    ///
    /// [`ImageShaders`] remember the shader chosen for images alike: of the
    /// same number of channels, and per channel the same elements, bits per
    /// element, type hint and size relative to the first channel. So it should
    /// only depend on those, not on the pixels or the size of the image. (A
    /// remembered shader no longer supporting an image isn't used for it.)
    fn supports(&self, image: &DynamicImage) -> bool;

    /// Its code, called once by [`Shader::new`]
    fn code(&self) -> ShaderCode;

    /// Its settings for images like `image`, which is the first of them it
    /// draws. [`ImageShaders`] keep them for further images alike (see
    /// [`ImageShader::supports`]), and show them with
    /// [`ImageShaders::settings`]. None by default, writing no uniforms.
    fn settings(&self, image: &LoadedImage) -> Box<dyn ShaderSettings> {
        let _ = image;
        Box::new(NoSettings)
    }
}

/// The settings of an [`ImageShader`] for images alike, e.g. the
/// [`Limits`] of [`GrayShader`]. Made by [`ImageShader::settings`], [`Any`](std::any::Any) to
/// downcast them to their type.
pub trait ShaderSettings: std::any::Any {
    /// `image` is drawn with the settings from now on, e.g. to find automatic
    /// limits for it. Called once per image before it's drawn, but not for the
    /// one the settings were made for.
    fn update_image(&mut self, image: &LoadedImage) {
        let _ = image;
    }

    /// Writes the uniform block of the shader's code (see the
    /// [module docs](self)) into `uniforms`, which hold nothing yet.
    ///
    /// Called each frame, so it should be cheap: imanot uploads the block to
    /// the GPU only when its bytes changed, and the display changed then (see
    /// [`Tool::display_changed`](crate::Tool::display_changed)). Writes
    /// nothing by default.
    fn write_uniforms(&self, uniforms: &mut ShaderUniforms) {
        let _ = uniforms;
    }

    /// Controls to change the settings, for the shown `image`. Nothing by
    /// default.
    fn ui(&mut self, ui: &mut egui::Ui, image: &LoadedImage) {
        let _ = (ui, image);
    }
}

/// Of shaders without settings
struct NoSettings;

impl ShaderSettings for NoSettings {}

/// The uniform block of an [`ImageShader`]'s code as bytes, written by its
/// [`ShaderSettings::write_uniforms`]: laid out like the code declares it
/// (see the [module docs](self)).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShaderUniforms(Vec<u8>);

impl ShaderUniforms {
    /// Holds the bytes of `value` from now on, e.g. of a `#[repr(C)]` struct
    /// laid out like the block
    pub fn write<T: bytemuck::NoUninit>(&mut self, value: &T) {
        self.write_bytes(bytemuck::bytes_of(value));
    }

    /// Holds `bytes` from now on
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.0.clear();
        self.0.extend_from_slice(bytes);
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

/// The code of an [`ImageShader`], defining `pixel_color` for each backend.
/// Made by [`shader_code!`](crate::shader_code), which leaves out the code of
/// disabled backends.
///
/// Only the code of the enabled backends is kept: [`ShaderCode::glsl`]
/// drops its code without the `glow` feature, [`ShaderCode::wgsl`] without
/// `wgpu`. So a shader provides the code for every backend, whichever are
/// enabled (by any crate). Their argument is still compiled though, e.g. an
/// `include_str!` is in the binary unless the optimizer drops it, which
/// [`shader_code!`](crate::shader_code) avoids for files.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShaderCode {
    #[cfg(feature = "glow")]
    glsl: Cow<'static, str>,
    #[cfg(feature = "wgpu")]
    wgsl: Cow<'static, str>,
}

impl ShaderCode {
    /// No code, for no backend: add it with [`ShaderCode::glsl`] and
    /// [`ShaderCode::wgsl`]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// With `code` for [`Glow`](super::Glow), dropped without the `glow`
    /// feature
    #[must_use]
    pub fn glsl(self, code: impl Into<Cow<'static, str>>) -> Self {
        #[cfg(feature = "glow")]
        return Self {
            glsl: code.into(),
            ..self
        };
        #[cfg(not(feature = "glow"))]
        {
            let _ = code;
            self
        }
    }

    /// With `code` for [`Wgpu`](super::Wgpu), dropped without the `wgpu`
    /// feature
    #[must_use]
    pub fn wgsl(self, code: impl Into<Cow<'static, str>>) -> Self {
        #[cfg(feature = "wgpu")]
        return Self {
            wgsl: code.into(),
            ..self
        };
        #[cfg(not(feature = "wgpu"))]
        {
            let _ = code;
            self
        }
    }

    /// For [`Glow`](super::Glow), empty if the shader has none
    #[cfg(feature = "glow")]
    pub(super) fn glsl_code(&self) -> &str {
        &self.glsl
    }

    /// For [`Wgpu`](super::Wgpu), empty if the shader has none
    #[cfg(feature = "wgpu")]
    pub(super) fn wgsl_code(&self) -> &str {
        &self.wgsl
    }
}

/// The [`ShaderCode`](crate::gpu::ShaderCode) of an
/// [`ImageShader`](crate::gpu::ImageShader), from files: GLSL for
/// [`Glow`](crate::gpu::Glow), WGSL for [`Wgpu`](crate::gpu::Wgpu). The
/// paths are relative to the file calling the macro, like those of
/// `include_str!`.
///
/// ```ignore
/// let code = imanot::shader_code! {
///     glsl: "shader/pixel.glsl",
///     wgsl: "shader/pixel.wgsl",
/// };
/// ```
///
/// The file of a backend whose feature imanot is built without isn't
/// included: it's not in a binary without its backend, not even in a debug
/// build. Either may be left out, e.g. by a shader only drawing with one
/// backend. Code that isn't in a file is passed to
/// [`ShaderCode::glsl`](crate::gpu::ShaderCode::glsl) and
/// [`ShaderCode::wgsl`](crate::gpu::ShaderCode::wgsl).
#[macro_export]
macro_rules! shader_code {
    (glsl: $glsl:expr, wgsl: $wgsl:expr $(,)?) => {
        $crate::__shader_code_wgsl!(
            $crate::__shader_code_glsl!($crate::gpu::ShaderCode::new(), include_str!($glsl)),
            include_str!($wgsl)
        )
    };
    (glsl: $glsl:expr $(,)?) => {
        $crate::__shader_code_glsl!($crate::gpu::ShaderCode::new(), include_str!($glsl))
    };
    (wgsl: $wgsl:expr $(,)?) => {
        $crate::__shader_code_wgsl!($crate::gpu::ShaderCode::new(), include_str!($wgsl))
    };
}

// Chosen by the features of imanot, not of the crate using `shader_code!`

#[cfg(feature = "glow")]
#[doc(hidden)]
#[macro_export]
macro_rules! __shader_code_glsl {
    ($code:expr, $glsl:expr) => {
        $code.glsl($glsl)
    };
}

#[cfg(not(feature = "glow"))]
#[doc(hidden)]
#[macro_export]
macro_rules! __shader_code_glsl {
    ($code:expr, $glsl:expr) => {
        $code
    };
}

#[cfg(feature = "wgpu")]
#[doc(hidden)]
#[macro_export]
macro_rules! __shader_code_wgsl {
    ($code:expr, $wgsl:expr) => {
        $code.wgsl($wgsl)
    };
}

#[cfg(not(feature = "wgpu"))]
#[doc(hidden)]
#[macro_export]
macro_rules! __shader_code_wgsl {
    ($code:expr, $wgsl:expr) => {
        $code
    };
}

/// Identifies a [`Shader`], unique within the process.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ShaderId(u64);

/// An [`ImageShader`] with its code. Clones are cheap and share the same
/// [`ShaderId`], so the backends compile it once. Create a shader once and
/// clone it, e.g. into the [`ImageShaders`] of several states: each
/// [`Shader::new`] is compiled anew. The backends free what they compiled for
/// a shader once all of its clones are dropped.
#[derive(Clone)]
pub struct Shader {
    id: ShaderId,
    shader: Arc<dyn ImageShader>,
    code: Arc<ShaderCode>,
}

impl Shader {
    pub fn new(shader: impl ImageShader) -> Self {
        Self::from_arc(Arc::new(shader))
    }

    /// From a shader kept elsewhere as well, e.g. to change its settings
    pub fn from_arc(shader: Arc<dyn ImageShader>) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        Self {
            id: ShaderId(NEXT_ID.fetch_add(1, Ordering::Relaxed)),
            code: Arc::new(shader.code()),
            shader,
        }
    }

    #[must_use]
    pub fn id(&self) -> ShaderId {
        self.id
    }

    #[must_use]
    pub fn name(&self) -> &str {
        self.shader.name()
    }

    #[must_use]
    pub fn supports(&self, image: &DynamicImage) -> bool {
        self.shader.supports(image)
    }

    #[must_use]
    pub fn shader(&self) -> &Arc<dyn ImageShader> {
        &self.shader
    }

    #[cfg_attr(
        not(any(feature = "glow", feature = "wgpu")),
        allow(dead_code, reason = "Only used by the backends")
    )]
    pub(crate) fn code(&self) -> &ShaderCode {
        &self.code
    }

    /// Dead once all clones are dropped: the backends free what they
    /// compiled for it then
    #[cfg_attr(
        not(any(feature = "glow", feature = "wgpu")),
        allow(dead_code, reason = "Only used by the backends")
    )]
    pub(crate) fn liveness(&self) -> Weak<ShaderCode> {
        Arc::downgrade(&self.code)
    }
}

impl fmt::Debug for Shader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Shader")
            .field("id", &self.id)
            .field("name", &self.name())
            .finish_non_exhaustive()
    }
}

/// The shaders of a [`State`](crate::State), which one draws which images,
/// and their settings.
///
/// The first time an image is shown, the first shader supporting it is chosen.
/// Another one can be chosen with [`ImageShaders::choose`]. The choice is
/// remembered for all images alike (see [`ImageShader::supports`]): whatever
/// is shown in between, the next such image is drawn by the same shader. So
/// are the settings of each shader, see [`ImageShaders::settings`].
///
/// A shader whose code the backend can't compile (e.g. it has none for the
/// backend) is never chosen again: the next shader supporting the image draws
/// it instead.
pub struct ImageShaders {
    shaders: Vec<Shader>,
    chosen: BTreeMap<ImageKey, ShaderId>,
    /// Of each shader for images alike, made by the first of them it draws
    settings: BTreeMap<(ImageKey, ShaderId), Settings>,
    /// Those the backend couldn't compile
    broken: BTreeSet<ShaderId>,
}

struct Settings {
    settings: Box<dyn ShaderSettings>,
    /// [`LoadedImage::id`] of the image they were last updated for
    image: u64,
}

impl fmt::Debug for ImageShaders {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImageShaders")
            .field("shaders", &self.shaders)
            .field("chosen", &self.chosen)
            .field("broken", &self.broken)
            .finish_non_exhaustive()
    }
}

/// What [`ImageShaders`] remember a choice by: what shaders tell images apart
/// by, see [`ImageShader::supports`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ImageKey(Vec<ChannelKey>);

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ChannelKey {
    elements: u8,
    primitive_bits: usize,
    type_hint: &'static str,
    /// Width and height relative to the first channel, as reduced fractions
    relative_size: [(u32, u32); 2],
}

impl ImageKey {
    fn of(image: &DynamicImage) -> Self {
        let (width, height) = image.first().dimensions();
        Self(
            image
                .iter()
                .map(|channel: &DynamicImageChannel| {
                    let layout = channel.pixel_layout();
                    let (channel_width, channel_height) = channel.dimensions();
                    ChannelKey {
                        elements: layout.elements.get(),
                        primitive_bits: layout.primitive_bit_size.get(),
                        type_hint: channel.type_hint(),
                        relative_size: [ratio(channel_width, width), ratio(channel_height, height)],
                    }
                })
                .collect(),
        )
    }
}

/// `numerator / denominator`, reduced
fn ratio(numerator: NonZeroU32, denominator: NonZeroU32) -> (u32, u32) {
    let (mut a, mut b) = (numerator.get(), denominator.get());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    (numerator.get() / a, denominator.get() / a)
}

/// [`GrayShader`] and [`RgbShader`], the same for all states: the backends
/// compile them once
impl Default for ImageShaders {
    fn default() -> Self {
        static GRAY: OnceLock<Shader> = OnceLock::new();
        static RGB: OnceLock<Shader> = OnceLock::new();
        let mut shaders = Self::empty();
        shaders.add(GRAY.get_or_init(|| Shader::new(GrayShader)).clone());
        shaders.add(RGB.get_or_init(|| Shader::new(RgbShader)).clone());
        shaders
    }
}

impl ImageShaders {
    /// Without the default shaders
    #[must_use]
    pub fn empty() -> Self {
        Self {
            shaders: Vec::new(),
            chosen: BTreeMap::new(),
            settings: BTreeMap::new(),
            broken: BTreeSet::new(),
        }
    }

    /// Adds `shader` after the others: it is only chosen by default for images
    /// no other shader supports.
    pub fn add(&mut self, shader: Shader) -> ShaderId {
        let id = shader.id();
        self.shaders.push(shader);
        id
    }

    /// Adds `shader` before the others: it is chosen by default for the
    /// images it supports, unless another shader was chosen already.
    pub fn add_first(&mut self, shader: Shader) -> ShaderId {
        let id = shader.id();
        self.shaders.insert(0, shader);
        id
    }

    pub fn iter(&self) -> impl Iterator<Item = &Shader> {
        self.shaders.iter()
    }

    #[must_use]
    pub fn get(&self, id: ShaderId) -> Option<&Shader> {
        self.shaders.iter().find(|shader| shader.id() == id)
    }

    /// Those drawing `image`, without the broken ones (see the type docs)
    pub fn supporting<'a>(&'a self, image: &'a DynamicImage) -> impl Iterator<Item = &'a Shader> {
        self.shaders
            .iter()
            .filter(move |shader| self.draws(shader, image))
    }

    /// The shader drawing `image`: the one chosen for such images, otherwise
    /// the first one supporting it, which is chosen by that. `None` if no
    /// shader supports it.
    pub fn chosen(&mut self, image: &DynamicImage) -> Option<&Shader> {
        let index = self.chosen_index(&ImageKey::of(image), image)?;
        self.shaders.get(index)
    }

    /// The shader drawing `image` (see [`ImageShaders::chosen`]) and its
    /// settings for images alike: made by [`ImageShader::settings`] for the
    /// first of them, and updated for `image` unless they were already (see
    /// [`ShaderSettings::update_image`]). E.g. to show
    /// [`ShaderSettings::ui`] next to the choice of the shader.
    pub fn settings(&mut self, image: &LoadedImage) -> Option<(&Shader, &mut dyn ShaderSettings)> {
        let key = ImageKey::of(image);
        let index = self.chosen_index(&key, image)?;
        let shader = &self.shaders[index];
        let entry = self
            .settings
            .entry((key, shader.id()))
            .or_insert_with(|| Settings {
                settings: shader.shader().settings(image),
                image: image.id(),
            });
        if entry.image != image.id() {
            entry.settings.update_image(image);
            entry.image = image.id();
        }
        Some((shader, &mut *entry.settings))
    }

    /// Draws images like `image` with the shader `id` from now on. `false`
    /// (and no change) if there is no such shader, it doesn't support `image`,
    /// or it is broken (see the type docs).
    pub fn choose(&mut self, image: &DynamicImage, id: ShaderId) -> bool {
        let known = self.position(id, image).is_some();
        if known {
            self.chosen.insert(ImageKey::of(image), id);
        }
        known
    }

    /// The backend couldn't compile shader `id`: others are chosen instead
    pub(crate) fn set_broken(&mut self, id: ShaderId) {
        self.broken.insert(id);
    }

    /// Of the shader drawing `image`, whose key is `key`, see
    /// [`ImageShaders::chosen`]
    fn chosen_index(&mut self, key: &ImageKey, image: &DynamicImage) -> Option<usize> {
        let remembered = self.chosen.get(key).copied();
        if let Some(index) = remembered.and_then(|id| self.position(id, image)) {
            return Some(index);
        }
        let index = self
            .shaders
            .iter()
            .position(|shader| self.draws(shader, image))?;
        self.chosen.insert(key.clone(), self.shaders[index].id());
        Some(index)
    }

    /// Of shader `id`, if it draws `image`
    fn position(&self, id: ShaderId, image: &DynamicImage) -> Option<usize> {
        self.shaders
            .iter()
            .position(|shader| shader.id() == id && self.draws(shader, image))
    }

    fn draws(&self, shader: &Shader, image: &DynamicImage) -> bool {
        !self.broken.contains(&shader.id()) && shader.supports(image)
    }
}

/// The only channel of `image` if it has one of `elements` per pixel of `u8`,
/// `u16` or `f32`: what the default shaders draw
fn default_channel(image: &DynamicImage, elements: impl Fn(u8) -> bool) -> bool {
    let [channel] = &**image else {
        return false;
    };
    elements(channel.pixel_layout().elements.get())
        && matches!(channel.type_hint(), "u8" | "u16" | "f32")
}

/// The settings of [`GrayShader`] and [`RgbShader`]: their [`Limits`], found
/// by `auto` while they are automatic
pub struct LimitSettings {
    pub limits: Limits,
    /// Of the first channel
    auto: fn(&DynamicImageChannel) -> crate::ValueRange,
}

impl LimitSettings {
    /// Automatic limits, found by `auto` for every image (starting with
    /// `image`)
    pub fn new(image: &DynamicImage, auto: fn(&DynamicImageChannel) -> crate::ValueRange) -> Self {
        Self {
            limits: Limits::Auto(auto(image.first())),
            auto,
        }
    }
}

impl LimitSettings {
    /// The uniform block of the shaders
    #[must_use]
    pub fn uniforms(&self) -> LimitUniforms {
        let [offset, scale] = self.limits.normalization();
        LimitUniforms { offset, scale }
    }
}

/// The uniform block of [`GrayShader`] and [`RgbShader`], written by their
/// [`LimitSettings`]: `(value - offset) * scale` is shown, clamped to `0..=1`
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LimitUniforms {
    pub offset: f32,
    pub scale: f32,
}

impl ShaderSettings for LimitSettings {
    fn update_image(&mut self, image: &LoadedImage) {
        self.limits.update(|| (self.auto)(image.first()));
    }

    fn write_uniforms(&self, uniforms: &mut ShaderUniforms) {
        uniforms.write(&self.uniforms());
    }

    /// The limits, for luma images only (one channel, one element per pixel):
    /// the colors of RGB images are shown as they are
    fn ui(&mut self, ui: &mut egui::Ui, image: &LoadedImage) {
        let luma = matches!(&**image.dynamic_image(), [channel] if channel.pixel_layout().elements.get() == 1);
        if luma {
            let auto = self.auto;
            self.limits.ui(ui, || auto(image.first()));
        }
    }
}

/// Interleaved gray images (alpha is left out) of `u8`, `u16` and `f32`.
/// Black and white are its [`Limits`]: by default the 5th and 95th percentile
/// of each image (see [`percentile_range`]), stretching the contrast. Invalid
/// numbers (NaN, infinite) are transparent.
#[derive(Clone, Copy, Debug, Default)]
pub struct GrayShader;

impl ImageShader for GrayShader {
    fn name(&self) -> &str {
        "Gray"
    }

    fn supports(&self, image: &DynamicImage) -> bool {
        default_channel(image, |elements| matches!(elements, 1 | 2))
    }

    fn code(&self) -> ShaderCode {
        crate::shader_code! {
            glsl: "shader/gray.glsl",
            wgsl: "shader/gray.wgsl",
        }
    }

    fn settings(&self, image: &LoadedImage) -> Box<dyn ShaderSettings> {
        Box::new(LimitSettings::new(image, percentile_range))
    }
}

/// Interleaved RGB images (alpha is left out) of `u8`, `u16` and `f32`.
/// Black and white are its [`Limits`]: by default the smallest and largest
/// integer, or 0 and 1 for `f32` (see [`full_range`]), nothing is computed
/// from the pixels. Invalid numbers (NaN, infinite) are transparent.
#[derive(Clone, Copy, Debug, Default)]
pub struct RgbShader;

impl ImageShader for RgbShader {
    fn name(&self) -> &str {
        "RGB"
    }

    fn supports(&self, image: &DynamicImage) -> bool {
        default_channel(image, |elements| matches!(elements, 3 | 4))
    }

    fn code(&self) -> ShaderCode {
        crate::shader_code! {
            glsl: "shader/rgb.glsl",
            wgsl: "shader/rgb.wgsl",
        }
    }

    fn settings(&self, image: &LoadedImage) -> Box<dyn ShaderSettings> {
        Box::new(LimitSettings::new(image, full_range))
    }
}

#[cfg(test)]
mod tests {
    use imbuf::{Image, PixelType};

    use super::*;

    /// Supports what `GrayShader` does
    struct OtherGray;

    impl ImageShader for OtherGray {
        fn name(&self) -> &str {
            "Other gray"
        }
        fn supports(&self, image: &DynamicImage) -> bool {
            GrayShader.supports(image)
        }
        fn code(&self) -> ShaderCode {
            ShaderCode::default()
        }
    }

    /// An interleaved image of `T` with `width` x `height` pixels
    fn image<T: PixelType + Default>(width: u32, height: u32) -> DynamicImage
    where
        T::Primitive: bytemuck::Pod,
    {
        let [width, height] = [width, height].map(|v| NonZeroU32::new(v).expect("Not zero"));
        let pixels = vec![T::default(); (width.get() * height.get()) as usize];
        Image::<T, 1>::new_vec(pixels, width, height)
            .expect("Fits")
            .into()
    }

    fn channel<T: PixelType + Default>(width: u32, height: u32) -> DynamicImageChannel
    where
        T::Primitive: bytemuck::Pod,
    {
        image::<T>(width, height).first().clone()
    }

    #[test]
    fn the_first_supporting_shader_is_chosen() {
        let mut shaders = ImageShaders::default();
        let other = shaders.add(Shader::new(OtherGray));
        let gray = image::<u16>(2, 2);
        let rgb = image::<[u8; 3]>(2, 2);
        let planar: DynamicImage =
            Image::<u8, 3>::new_vec(vec![1, 2, 3], NonZeroU32::MIN, NonZeroU32::MIN)
                .expect("Fits")
                .into();

        assert_eq!(shaders.chosen(&gray).map(Shader::name), Some("Gray"));
        assert_eq!(shaders.chosen(&rgb).map(Shader::name), Some("RGB"));
        assert!(shaders.chosen(&planar).is_none());
        let names: Vec<_> = shaders.supporting(&gray).map(Shader::name).collect();
        assert_eq!(names, ["Gray", "Other gray"]);
        assert!(!shaders.choose(&rgb, other), "Doesn't support RGB");
        assert_eq!(shaders.chosen(&rgb).map(Shader::name), Some("RGB"));
    }

    #[test]
    fn a_choice_is_remembered_for_alike_images_only() {
        let mut shaders = ImageShaders::default();
        let other = shaders.add(Shader::new(OtherGray));
        let gray16 = image::<u16>(4, 3);
        let gray8 = image::<u8>(4, 3);
        let rgb = image::<[u8; 3]>(4, 3);

        assert!(shaders.choose(&gray16, other));
        assert_eq!(shaders.chosen(&rgb).map(Shader::name), Some("RGB"));
        let larger_gray16 = image::<u16>(40, 30);
        assert_eq!(
            shaders.chosen(&larger_gray16).map(Shader::id),
            Some(other),
            "The size of the image doesn't matter"
        );
        assert_eq!(shaders.chosen(&gray8).map(Shader::name), Some("Gray"));
    }

    #[test]
    fn channels_of_another_relative_size_are_told_apart() {
        let half = DynamicImage::from_channels(channel::<f32>(4, 4), [channel::<u16>(2, 2)]);
        let larger_half = DynamicImage::from_channels(channel::<f32>(8, 6), [channel::<u16>(4, 3)]);
        let full = DynamicImage::from_channels(channel::<f32>(4, 4), [channel::<u16>(4, 4)]);
        assert_eq!(ImageKey::of(&half), ImageKey::of(&larger_half));
        assert_ne!(ImageKey::of(&half), ImageKey::of(&full));
        let float = image::<f32>(2, 2);
        let unsigned = image::<u32>(2, 2);
        assert_eq!(
            float.first().pixel_layout(),
            unsigned.first().pixel_layout()
        );
        assert_ne!(
            ImageKey::of(&float),
            ImageKey::of(&unsigned),
            "By type hint"
        );
    }

    #[test]
    fn a_shader_added_first_is_the_default_for_new_images_only() {
        let mut shaders = ImageShaders::default();
        let gray8 = image::<u8>(2, 2);
        let gray16 = image::<u16>(2, 2);
        assert_eq!(shaders.chosen(&gray8).map(Shader::name), Some("Gray"));

        let other = shaders.add_first(Shader::new(OtherGray));
        assert_eq!(shaders.chosen(&gray8).map(Shader::name), Some("Gray"));
        assert_eq!(shaders.chosen(&gray16).map(Shader::id), Some(other));
    }

    #[test]
    fn broken_shaders_are_replaced_by_the_next_supporting_one() {
        let mut shaders = ImageShaders::empty();
        let other = shaders.add(Shader::new(OtherGray));
        let gray = shaders.add(Shader::new(GrayShader));
        let image = image::<u8>(2, 2);
        assert_eq!(shaders.chosen(&image).map(Shader::id), Some(other));

        shaders.set_broken(other);
        assert_eq!(shaders.chosen(&image).map(Shader::id), Some(gray));
        assert!(!shaders.choose(&image, other));
        let names: Vec<_> = shaders.supporting(&image).map(Shader::name).collect();
        assert_eq!(names, ["Gray"]);

        shaders.set_broken(gray);
        assert!(shaders.chosen(&image).is_none());
    }

    #[test]
    fn the_default_shaders_are_shared_by_all_states() {
        let ids = |shaders: ImageShaders| shaders.iter().map(Shader::id).collect::<Vec<_>>();
        assert_eq!(ids(ImageShaders::default()), ids(ImageShaders::default()));
    }

    #[test]
    fn default_shaders_draw_gray_and_rgb_of_u8_u16_and_f32() {
        let (gray, rgb) = (GrayShader, RgbShader);
        for image in [
            image::<u8>(1, 1),
            image::<u16>(1, 1),
            image::<f32>(1, 1),
            image::<[u8; 2]>(1, 1),
        ] {
            assert!(gray.supports(&image) && !rgb.supports(&image), "{image:?}");
        }
        for image in [
            image::<[u8; 3]>(1, 1),
            image::<[u16; 3]>(1, 1),
            image::<[f32; 3]>(1, 1),
            image::<[u8; 4]>(1, 1),
        ] {
            assert!(rgb.supports(&image) && !gray.supports(&image), "{image:?}");
        }
        for image in [
            image::<i16>(1, 1),
            image::<u32>(1, 1),
            image::<f64>(1, 1),
            image::<[u8; 5]>(1, 1),
        ] {
            assert!(!rgb.supports(&image) && !gray.supports(&image), "{image:?}");
        }
    }

    fn loaded(values: Vec<u16>) -> LoadedImage {
        let width = NonZeroU32::new(values.len() as u32).expect("Not empty");
        LoadedImage::new(Image::<u16, 1>::new_vec(values, width, NonZeroU32::MIN).expect("Fits"))
    }

    /// Offset and scale the settings of the shader drawing `image` write, as
    /// imanot calls them
    fn limits(shaders: &mut ImageShaders, image: &LoadedImage) -> [f32; 2] {
        let (_, settings) = shaders.settings(image).expect("Drawn");
        let mut uniforms = ShaderUniforms::default();
        settings.write_uniforms(&mut uniforms);
        let LimitUniforms { offset, scale } = bytemuck::pod_read_unaligned(uniforms.as_bytes());
        [offset, scale]
    }

    #[test]
    fn automatic_limits_are_found_for_every_image_explicit_ones_kept() {
        let mut shaders = ImageShaders::default();
        // 5th percentile 10, 95th 190
        let first = loaded((0..20).map(|v| v * 10).collect());
        let [offset, scale] = limits(&mut shaders, &first);
        assert_eq!((offset, scale), (10.0, 1.0 / 180.0));

        let second = loaded((0..20).map(|v| 1000 + v).collect());
        assert_eq!(limits(&mut shaders, &second)[0], 1001.0, "Auto");

        let (_, settings) = shaders.settings(&second).expect("Drawn");
        let settings = (settings as &mut dyn std::any::Any)
            .downcast_mut::<LimitSettings>()
            .expect("Of the gray shader");
        settings.limits = Limits::Explicit(crate::ValueRange {
            low: 0.0,
            high: 2.0,
        });
        assert_eq!(limits(&mut shaders, &first), [0.0, 0.5], "Kept");

        let rgb = LoadedImage::new(image::<[u8; 3]>(1, 1));
        assert_eq!(
            limits(&mut shaders, &rgb),
            [0.0, 1.0 / 255.0],
            "Of another kind of images"
        );
    }

    #[test]
    fn each_shader_has_settings_of_its_own() {
        let mut shaders = ImageShaders::default();
        let other = shaders.add(Shader::new(OtherGray));
        let image = loaded(vec![1, 2, 3]);
        assert_eq!(
            shaders.settings(&image).map(|(s, _)| s.name()),
            Some("Gray")
        );
        assert!(shaders.choose(&image, other));
        let (shader, settings) = shaders.settings(&image).expect("Drawn");
        assert_eq!(shader.id(), other);
        let mut uniforms = ShaderUniforms::default();
        settings.write_uniforms(&mut uniforms);
        assert!(uniforms.as_bytes().is_empty(), "No settings, no uniforms");
    }
}
