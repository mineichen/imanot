//! Renders images through egui's own renderers, as eframe does, and checks
//! the pixels on screen: with glow on a headless EGL context (OpenGL 3.3 core,
//! OpenGL ES 3.0 like WebGL2, and GLSL 1.40), with wgpu on any adapter (into a
//! gamma and an sRGB render target). A software renderer is enough, e.g. Mesa's
//! llvmpipe (EGL) and lavapipe (Vulkan).
//!
//! The images which were shown before imanot drew them with shaders must look
//! as before: they are compared with the `adjust` image of the former
//! `load_image`. The others are compared with [`display_rgb8`].
//!
//! Without EGL or a wgpu adapter, a test says so and passes.

use std::num::NonZeroU32;

use egui::{Pos2, Rect, pos2, vec2};
use imbuf::{DynamicImage, Image, PixelType};
use imbuf_image::ImageIntoImbuf;

use super::{ImageShader, Shader, ShaderCode, ShaderSettings, ShaderUniforms};
use crate::{
    HistoryStrategy, ImageData, ImageId, ImageLoadOk, LoadedImage, PixelAreaStack, State, Tools,
    display_rgb8,
};

/// Of the screen, in pixels as in points
const SCREEN: [u32; 2] = [96, 64];
/// What the screen is cleared to: where nothing is drawn
const CLEAR: [u8; 3] = [255, 0, 255];

/// RGBA8 pixels of the screen, rows from the top
struct Screenshot {
    pixels: Vec<[u8; 4]>,
}

impl Screenshot {
    fn at(&self, position: Pos2) -> [u8; 4] {
        let (x, y) = (position.x as usize, position.y as usize);
        self.pixels[y * SCREEN[0] as usize + x]
    }
}

/// What egui hands to a renderer to paint a frame showing an image
struct Frame {
    textures: Vec<egui::TexturesDelta>,
    primitives: Vec<egui::ClippedPrimitive>,
    /// Where the image is on screen
    image_rect: Rect,
}

/// Shows `image` with `state`: the frame painting it.
fn show(state: &mut State, image: impl Into<DynamicImage>) -> Frame {
    state.set_image(ImageData::new(
        ImageId::from("image"),
        ImageLoadOk::new(image),
        PixelAreaStack::default(),
        HistoryStrategy::Reset,
    ));
    // The first frame installs the image, the second paints it
    let frame = run(state, 2);
    if frame.image_rect == Rect::NOTHING {
        match &state.image_state {
            crate::ImageState::Error(e) => panic!("The image isn't shown: {e}"),
            _ => panic!("The image isn't shown"),
        }
    }
    frame
}

/// Runs `count` frames of `state` in a new context: the last one, its image
/// rect is `NOTHING` without an image.
fn run(state: &mut State, count: usize) -> Frame {
    run_sized(state, count, vec2(SCREEN[0] as f32, SCREEN[1] as f32))
}

/// Like [`run`], with a window of `size` points: drawn into the top left of
/// the screen
fn run_sized(state: &mut State, count: usize, size: egui::Vec2) -> Frame {
    let ctx = egui::Context::default();
    let mut textures = Vec::new();
    let mut shapes = Vec::new();
    let mut image_rect = None;
    for _ in 0..count {
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
            ..Default::default()
        };
        let mut output = ctx.run_ui(input, |ui| {
            image_rect = state.ui(ui).inner.map(|i| i.image_painter.image_rect());
        });
        textures.push(std::mem::take(&mut output.textures_delta));
        shapes = std::mem::take(&mut output.shapes);
    }
    Frame {
        textures,
        primitives: ctx.tessellate(shapes, 1.0),
        image_rect: image_rect.unwrap_or(Rect::NOTHING),
    }
}

/// The screen position of the center of `pixel` of an image of `size`
fn center_of(frame: &Frame, (x, y): (u32, u32), size: (u32, u32)) -> Pos2 {
    let rect = frame.image_rect;
    pos2(
        rect.min.x + (x as f32 + 0.5) * rect.width() / size.0 as f32,
        rect.min.y + (y as f32 + 0.5) * rect.height() / size.1 as f32,
    )
}

/// An image to show and how it has to look: the color of each pixel, `None`
/// where it is transparent (the cleared screen shows).
struct Case {
    name: &'static str,
    image: DynamicImage,
    expected: Vec<Option<[u8; 3]>>,
}

const WIDTH: u32 = 12;
const HEIGHT: u32 = 8;

/// Spread over the range, but not in order
fn values(count: usize, max: f64) -> impl Iterator<Item = f64> {
    (0..count).map(move |i| ((i * 7919 + 13) % 101) as f64 / 100.0 * max)
}

/// As shown before imanot drew images with shaders: the `adjust` image of
/// `load_image`, which stretched the contrast of gray images and converted
/// everything to RGB8.
fn legacy(image: &image::DynamicImage) -> Vec<Option<[u8; 3]>> {
    let adjust = match image {
        image::DynamicImage::ImageLuma8(i) => {
            image::DynamicImage::ImageLuma8(legacy_contrast(i)).to_rgb8()
        }
        image::DynamicImage::ImageLuma16(i) => {
            image::DynamicImage::ImageLuma16(legacy_contrast(i)).to_rgb8()
        }
        other => other.to_rgb8(),
    };
    adjust.pixels().map(|pixel| Some(pixel.0)).collect()
}

/// `fix_image_contrast` of the former `load_image`
fn legacy_contrast<T: image::Primitive + Ord>(
    i: &image::ImageBuffer<image::Luma<T>, Vec<T>>,
) -> image::ImageBuffer<image::Luma<T>, Vec<T>>
where
    f32: From<T>,
{
    let mut pixels = i.pixels().map(|image::Luma([p])| p).collect::<Vec<_>>();
    pixels.sort_unstable();
    let five_percent_pos = pixels.len() / 20;
    let lower: f32 = (*pixels[five_percent_pos]).into();
    let upper: f32 = (*pixels[five_percent_pos * 19]).into();
    let max_pixel_value: f32 = T::DEFAULT_MAX_VALUE.into();
    if lower == upper {
        return i.clone();
    }
    let range = max_pixel_value / (upper - lower);
    image::ImageBuffer::from_raw(
        i.width(),
        i.height(),
        i.pixels()
            .map(|image::Luma([p])| {
                let as_f: f32 = (*p).into();
                num_traits::cast::NumCast::from(
                    ((as_f - lower) * range).clamp(0.0, max_pixel_value),
                )
                .expect("Clamped")
            })
            .collect(),
    )
    .expect("Same size")
}

/// The images imanot showed before, as it showed them
fn legacy_cases() -> Vec<Case> {
    let count = (WIDTH * HEIGHT) as usize;
    let gray8: Vec<u8> = values(count, 255.0).map(|v| v as u8).collect();
    let gray16: Vec<u16> = values(count, 4000.0).map(|v| 1000 + v as u16).collect();
    let rgb8: Vec<u8> = values(count * 3, 255.0).map(|v| v as u8).collect();
    let rgba8: Vec<u8> = values(count * 4, 255.0).map(|v| v as u8).collect();
    let rgb16: Vec<u16> = values(count * 3, 65535.0).map(|v| v as u16).collect();
    let rgb32: Vec<f32> = values(count * 3, 1.2).map(|v| v as f32 - 0.1).collect();
    let images: [(&str, image::DynamicImage); 6] = [
        (
            "gray u8",
            image::GrayImage::from_raw(WIDTH, HEIGHT, gray8)
                .expect("Fits")
                .into(),
        ),
        (
            "gray u16",
            image::ImageBuffer::<image::Luma<u16>, _>::from_raw(WIDTH, HEIGHT, gray16)
                .expect("Fits")
                .into(),
        ),
        (
            "rgb u8",
            image::RgbImage::from_raw(WIDTH, HEIGHT, rgb8)
                .expect("Fits")
                .into(),
        ),
        (
            "rgba u8",
            image::RgbaImage::from_raw(WIDTH, HEIGHT, rgba8)
                .expect("Fits")
                .into(),
        ),
        (
            "rgb u16",
            image::ImageBuffer::<image::Rgb<u16>, _>::from_raw(WIDTH, HEIGHT, rgb16)
                .expect("Fits")
                .into(),
        ),
        (
            "rgb f32",
            image::Rgb32FImage::from_raw(WIDTH, HEIGHT, rgb32)
                .expect("Fits")
                .into(),
        ),
    ];
    images
        .into_iter()
        .map(|(name, image)| Case {
            name,
            expected: legacy(&image),
            // As the storages provide them
            image: image.into_imbuf_dynamic().expect("Converts"),
        })
        .collect()
}

fn interleaved<T: PixelType>(pixels: Vec<T>) -> DynamicImage
where
    T::Primitive: bytemuck::Pod,
{
    let [width, height] = [WIDTH, HEIGHT].map(|v| NonZeroU32::new(v).expect("Not zero"));
    Image::<T, 1>::new_vec(pixels, width, height)
        .expect("Fits")
        .into()
}

/// As [`display_rgb8`] shows it
fn displayed(image: &DynamicImage) -> Vec<Option<[u8; 3]>> {
    let loaded = LoadedImage::new(image.clone());
    display_rgb8(&loaded)
        .expect("Shown by the default shaders")
        .into_vec()
        .into_iter()
        .map(Some)
        .collect()
}

/// Images imanot didn't show before
fn new_cases() -> Vec<Case> {
    let count = (WIDTH * HEIGHT) as usize;
    let mut depth: Vec<f32> = values(count, 2.5).map(|v| 0.5 + v as f32).collect();
    // Invalid depths, transparent
    for invalid in [3, 50] {
        depth[invalid] = f32::NAN;
    }
    depth[51] = f32::INFINITY;
    let depth = interleaved(depth);
    let mut depth_expected = displayed(&depth);
    for invalid in [3, 50, 51] {
        depth_expected[invalid] = None;
    }
    let gray_alpha = interleaved::<[u8; 2]>(values(count, 255.0).map(|v| [v as u8, 128]).collect());
    vec![
        Case {
            name: "gray f32 with invalid depths",
            expected: depth_expected,
            image: depth,
        },
        Case {
            name: "gray with alpha u8",
            expected: displayed(&gray_alpha),
            image: gray_alpha,
        },
    ]
}

/// A shader of a test, drawing planar RGB8 (3 channels), red scaled by its
/// uniforms
struct PlanarRgb;

impl ImageShader for PlanarRgb {
    fn name(&self) -> &str {
        "Planar RGB"
    }

    fn supports(&self, image: &DynamicImage) -> bool {
        image.len() == 3
            && image.iter().all(|channel| {
                channel.pixel_layout().elements.get() == 1 && channel.type_hint() == "u8"
            })
    }

    fn code(&self) -> ShaderCode {
        ShaderCode::new()
            .glsl("layout(std140) uniform ShaderUniforms {
                float red_scale;
            };
            vec4 pixel_color(uvec2 pixel) {
                vec3 rgb = vec3(imanot_load(0u, pixel, 0u), imanot_load(1u, pixel, 0u), imanot_load(2u, pixel, 0u)) / 255.0;
                return vec4(rgb * vec3(red_scale, 1.0, 1.0), 1.0);
            }")
            .wgsl("struct Scale {
                red: f32,
            }
            @group(1) @binding(0) var<uniform> scale: Scale;
            fn pixel_color(pixel: vec2<u32>) -> vec4<f32> {
                let rgb = vec3<f32>(vec3<u32>(imanot_load(0u, pixel, 0u), imanot_load(1u, pixel, 0u), imanot_load(2u, pixel, 0u))) / 255.0;
                return vec4<f32>(rgb * vec3<f32>(scale.red, 1.0, 1.0), 1.0);
            }")
    }

    fn settings(&self, _image: &LoadedImage) -> Box<dyn ShaderSettings> {
        Box::new(HalfRed)
    }
}

/// Settings of [`PlanarRgb`]: red scaled by 0.5
struct HalfRed;

impl ShaderSettings for HalfRed {
    fn write_uniforms(&self, uniforms: &mut ShaderUniforms) {
        uniforms.write(&0.5_f32);
    }
}

fn plugin_case() -> Case {
    let count = (WIDTH * HEIGHT) as usize;
    let planes: Vec<u8> = values(count * 3, 255.0).map(|v| v as u8).collect();
    let [width, height] = [WIDTH, HEIGHT].map(|v| NonZeroU32::new(v).expect("Not zero"));
    let image = Image::<u8, 3>::new_vec(planes.clone(), width, height).expect("Fits");
    Case {
        name: "planar RGB by a shader of the test",
        image: image.into(),
        expected: (0..count)
            .map(|i| {
                let red = (f32::from(planes[i]) * 0.5).round() as u8;
                Some([red, planes[count + i], planes[2 * count + i]])
            })
            .collect(),
    }
}

/// A shader of the test drawing the second channel of images whose first one
/// is gray `f32` and the second gray `u16` of half the size: as gray, the
/// largest `u16` white
struct SecondChannel;

impl ImageShader for SecondChannel {
    fn name(&self) -> &str {
        "Second channel"
    }

    fn supports(&self, image: &DynamicImage) -> bool {
        let [first, second] = &**image else {
            return false;
        };
        first.type_hint() == "f32" && second.type_hint() == "u16"
    }

    fn code(&self) -> ShaderCode {
        ShaderCode::new()
            .glsl("vec4 pixel_color(uvec2 pixel) {
                return vec4(vec3(imanot_number(1u, imanot_load(1u, pixel, 0u)) / 65535.0), 1.0);
            }")
            .wgsl("fn pixel_color(pixel: vec2<u32>) -> vec4<f32> {
                return vec4<f32>(vec3<f32>(imanot_number(1u, imanot_load(1u, pixel, 0u)) / 65535.0), 1.0);
            }")
    }
}

/// Channels of different primitives and sizes, e.g. depth and intensity
fn mixed_channels_case() -> Case {
    let (count, half) = ((WIDTH * HEIGHT) as usize, (WIDTH / 2, HEIGHT / 2));
    let depth: Vec<f32> = values(count, 10.0).map(|v| v as f32).collect();
    let intensity: Vec<u16> = values((half.0 * half.1) as usize, 65535.0)
        .map(|v| v as u16)
        .collect();
    let nz = |v: u32| NonZeroU32::new(v).expect("Not zero");
    let image = DynamicImage::from_channels(
        imbuf::DynamicImageChannel::new_vec(depth, nz(WIDTH), nz(HEIGHT)).expect("Fits"),
        [
            imbuf::DynamicImageChannel::new_vec(intensity.clone(), nz(half.0), nz(half.1))
                .expect("Fits"),
        ],
    );
    Case {
        name: "second channel of half the size by a shader of the test",
        image,
        expected: (0..count as u32)
            .map(|i| {
                let (x, y) = (i % WIDTH, i / WIDTH);
                let value = intensity[(y / 2 * half.0 + x / 2) as usize];
                let gray = (f32::from(value) / 65535.0 * 255.0).round() as u8;
                Some([gray; 3])
            })
            .collect(),
    }
}

/// Renders a frame, see the backends below
type Render<'a> = dyn FnMut(Frame) -> (Frame, Screenshot) + 'a;

/// Saves `screenshot` as PNG into the directory `IMANOT_SCREENSHOTS`, if set:
/// to look at what the backends render.
fn save(label: &str, name: &str, screenshot: &Screenshot) {
    let Some(directory) = std::env::var_os("IMANOT_SCREENSHOTS") else {
        return;
    };
    let file =
        std::path::Path::new(&directory).join(format!("{label} {name}.png").replace(' ', "_"));
    let bytes = screenshot.pixels.iter().flatten().copied().collect();
    image::RgbaImage::from_raw(SCREEN[0], SCREEN[1], bytes)
        .expect("The size of the screen")
        .save(&file)
        .unwrap_or_else(|e| panic!("{file:?} can't be saved: {e}"));
}

/// Shows each case with a state of `new_state` and checks the screen
fn check_cases(label: &str, new_state: impl Fn() -> State, render: &mut Render<'_>) {
    let mut failures = Vec::new();
    let mut cases = legacy_cases();
    cases.extend(new_cases());
    cases.push(plugin_case());
    cases.push(mixed_channels_case());
    for case in cases {
        let mut state = new_state();
        state.shaders.add(Shader::new(PlanarRgb));
        state.shaders.add(Shader::new(SecondChannel));
        let (frame, screenshot) = render(show(&mut state, case.image));
        save(label, case.name, &screenshot);
        failures.extend(wrong_pixels(case.name, &frame, &screenshot, &case.expected));
    }
    assert!(
        failures.is_empty(),
        "{} wrong pixels:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The pixels of an image of `WIDTH`x`HEIGHT` on `screenshot` which don't
/// look as `expected`
fn wrong_pixels(
    name: &str,
    frame: &Frame,
    screenshot: &Screenshot,
    expected: &[Option<[u8; 3]>],
) -> Vec<String> {
    let mut failures = Vec::new();
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let position = center_of(frame, (x, y), (WIDTH, HEIGHT));
            let [r, g, b, a] = screenshot.at(position);
            let expected = expected[(y * WIDTH + x) as usize].unwrap_or(CLEAR);
            let close = [r, g, b]
                .iter()
                .zip(expected)
                .all(|(&actual, expected)| actual.abs_diff(expected) <= 1);
            if !close || a != 255 {
                failures.push(format!(
                    "{name}: pixel {x},{y} is {:?}, expected {expected:?}",
                    [r, g, b, a]
                ));
            }
        }
    }
    failures
}

/// Reads back what each case looks like: as on screen, but black where
/// nothing is drawn (invalid numbers), at the size of the image
fn check_readback(label: &str, new_state: impl Fn() -> State, render: &mut Render<'_>) {
    use futures::FutureExt as _;

    let mut failures = Vec::new();
    let mut cases = legacy_cases();
    cases.extend(new_cases());
    cases.push(plugin_case());
    cases.push(mixed_channels_case());
    for case in cases {
        let mut state = new_state();
        state.shaders.add(Shader::new(PlanarRgb));
        state.shaders.add(Shader::new(SecondChannel));
        render(show(&mut state, case.image));
        let mut read = state.display_reader().read().boxed();
        // Read back by the next frame. wgpu maps the buffer once the GPU is
        // done, which a later frame polls.
        let mut displayed = None;
        for _ in 0..10 {
            render(run(&mut state, 1));
            displayed = (&mut read).now_or_never();
            if displayed.is_some() {
                break;
            }
        }
        let displayed = match displayed {
            Some(Ok(displayed)) => displayed,
            Some(Err(e)) => {
                failures.push(format!("{}: {e}", case.name));
                continue;
            }
            None => {
                failures.push(format!("{}: not read back", case.name));
                continue;
            }
        };
        let (width, height) = displayed.pixels.dimensions();
        assert_eq!((width.get(), height.get()), (WIDTH, HEIGHT), "{label}");
        for (i, (actual, expected)) in displayed.iter_rgb().zip(&case.expected).enumerate() {
            let expected = expected.unwrap_or([0; 3]);
            let close = actual
                .iter()
                .zip(expected)
                .all(|(&actual, expected)| actual.abs_diff(expected) <= 1);
            if !close {
                failures.push(format!(
                    "{}: read back pixel {} is {actual:?}, expected {expected:?}",
                    case.name, i
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{label}: {} wrong pixels read back:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Can't be compiled: it has no code, for no backend
struct Broken;

impl ImageShader for Broken {
    fn name(&self) -> &str {
        "Broken"
    }

    fn supports(&self, image: &DynamicImage) -> bool {
        crate::gpu::GrayShader.supports(image)
    }

    fn code(&self) -> ShaderCode {
        ShaderCode::default()
    }
}

/// A shader the backend can't compile is replaced by the next one supporting
/// the format. Without one, why is shown in place of the image.
fn check_broken_shaders(label: &str, new_state: impl Fn() -> State, render: &mut Render<'_>) {
    let count = (WIDTH * HEIGHT) as usize;
    let gray = || interleaved::<u8>(values(count, 255.0).map(|v| v as u8).collect());
    let mut state = new_state();
    let broken = state.shaders.add_first(Shader::new(Broken));
    let (frame, screenshot) = render(show(&mut state, gray()));
    let clear = vec![None; count];
    let failures = wrong_pixels("broken", &frame, &screenshot, &clear);
    assert!(failures.is_empty(), "Nothing drawn: {failures:?}");

    // Told by the backend, the next frame draws with the gray shader
    let (frame, screenshot) = render(run(&mut state, 1));
    save(label, "broken shader replaced", &screenshot);
    let failures = wrong_pixels("replaced", &frame, &screenshot, &displayed(&gray()));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    let gray = gray();
    assert!(state.shaders.supporting(&gray).all(|s| s.id() != broken));
    let gray = || gray.clone();

    let mut state = new_state();
    state.shaders = crate::gpu::ImageShaders::empty();
    state.shaders.add(Shader::new(Broken));
    render(show(&mut state, gray()));
    let (frame, screenshot) = render(run(&mut state, 1));
    save(label, "no shader left", &screenshot);
    let rect = frame.image_rect;
    let message = (rect.min.y as u32..rect.max.y as u32)
        .flat_map(|y| (rect.min.x as u32..rect.max.x as u32).map(move |x| (x, y)))
        .any(|(x, y)| screenshot.at(pos2(x as f32, y as f32))[..3] != CLEAR);
    assert!(message, "The error is shown where the image would be");
}

/// Declares uniforms of 32 bytes, its settings write them if it `.0`:
/// mid gray, otherwise nothing
struct WantsUniforms(bool);

/// Settings of [`WantsUniforms`]
struct Writes(bool);

impl ShaderSettings for Writes {
    fn write_uniforms(&self, uniforms: &mut ShaderUniforms) {
        if self.0 {
            uniforms.write(&[[0.25_f32; 4]; 2]);
        }
    }
}

impl ImageShader for WantsUniforms {
    fn name(&self) -> &str {
        "Wants uniforms"
    }

    fn supports(&self, image: &DynamicImage) -> bool {
        crate::gpu::GrayShader.supports(image)
    }

    fn code(&self) -> ShaderCode {
        ShaderCode::new()
            .glsl(
                "layout(std140) uniform ShaderUniforms {
                vec4 first;
                vec4 second;
            };
            vec4 pixel_color(uvec2 pixel) {
                return vec4(first.rgb + second.rgb, 1.0);
            }",
            )
            .wgsl(
                "struct Wanted {
                first: vec4<f32>,
                second: vec4<f32>,
            }
            @group(1) @binding(0) var<uniform> wanted: Wanted;
            fn pixel_color(pixel: vec2<u32>) -> vec4<f32> {
                return vec4<f32>(wanted.first.rgb + wanted.second.rgb, 1.0);
            }",
            )
    }

    fn settings(&self, _image: &LoadedImage) -> Box<dyn ShaderSettings> {
        Box::new(Writes(self.0))
    }
}

/// A shader whose uniform block is larger than what its settings write is
/// broken, the next one supporting the image draws it: without reading past
/// the end of the buffer, or failing the frame (wgpu)
fn check_uniforms_larger_than_written(
    label: &str,
    new_state: impl Fn() -> State,
    render: &mut Render<'_>,
) {
    let count = (WIDTH * HEIGHT) as usize;
    let gray = interleaved::<u8>(values(count, 255.0).map(|v| v as u8).collect());

    // The shader works, given its uniforms
    let mut state = new_state();
    state.shaders.add_first(Shader::new(WantsUniforms(true)));
    let (frame, screenshot) = render(show(&mut state, gray.clone()));
    save(label, "uniforms written", &screenshot);
    let mid_gray = vec![Some([128; 3]); count];
    let failures = wrong_pixels("written", &frame, &screenshot, &mid_gray);
    assert!(failures.is_empty(), "{label}: {}", failures.join("\n"));

    let mut state = new_state();
    let wants = state.shaders.add_first(Shader::new(WantsUniforms(false)));
    render(show(&mut state, gray.clone()));
    let (frame, screenshot) = render(run(&mut state, 1));
    save(label, "uniforms larger than written", &screenshot);
    let failures = wrong_pixels("replaced", &frame, &screenshot, &displayed(&gray));
    assert!(failures.is_empty(), "{label}: {}", failures.join("\n"));
    assert!(
        state.shaders.supporting(&gray).all(|s| s.id() != wants),
        "{label}: broken"
    );
}

/// Settings changing their uniforms change the image, the next frame draws
/// with them as well
fn check_uniform_updates(label: &str, new_state: impl Fn() -> State, render: &mut Render<'_>) {
    let count = (WIDTH * HEIGHT) as usize;
    let values: Vec<u8> = values(count, 255.0).map(|v| v as u8).collect();
    let mut state = new_state();
    render(show(&mut state, interleaved::<u8>(values.clone())));
    let crate::ImageState::Loaded(shown) = &state.image_state else {
        panic!("Gray is shown");
    };
    let shown = shown.image.original.clone();
    let (_, settings) = state.shaders.settings(&shown).expect("Drawn");
    let settings = (settings as &mut dyn std::any::Any)
        .downcast_mut::<crate::gpu::LimitSettings>()
        .expect("Of the gray shader");
    // Half as bright
    settings.limits = crate::Limits::Explicit(crate::ValueRange {
        low: 0.0,
        high: 510.0,
    });
    let expected: Vec<_> = values
        .iter()
        .map(|&v| Some([(f32::from(v) / 2.0).round() as u8; 3]))
        .collect();
    for (frame, name) in [(1, "changed limits"), (2, "unchanged since")] {
        let (frame, screenshot) = render(run(&mut state, frame));
        save(label, name, &screenshot);
        let failures = wrong_pixels(name, &frame, &screenshot, &expected);
        assert!(failures.is_empty(), "{label}: {}", failures.join("\n"));
    }
}

/// Zoomed out, a pixel on screen is between several of the image: bilinear,
/// like egui samples its textures
fn check_zoomed_out(label: &str, new_state: impl Fn() -> State, render: &mut Render<'_>) {
    let (width, height) = (SCREEN[0] * 3, SCREEN[1] * 3);
    let count = (width * height) as usize;
    let rgb: Vec<[u8; 3]> = (0..count)
        .map(|i| {
            let (x, y) = (i as u32 % width, i as u32 / width);
            [(x * 2) as u8, (y * 3) as u8, ((x + y) % 7 * 30) as u8]
        })
        .collect();
    let [w, h] = [width, height].map(|v| NonZeroU32::new(v).expect("Not zero"));
    let image = Image::<[u8; 3], 1>::new_vec(rgb.clone(), w, h).expect("Fits");
    let (frame, screenshot) = render(show(&mut new_state(), image));
    save(label, "zoomed out", &screenshot);
    let rect = frame.image_rect;
    assert!(rect.width() < width as f32, "Zoomed out: {rect:?}");
    let mut failures = Vec::new();
    for (sx, sy) in [(5, 5), (20, 30), (47, 31), (70, 12), (90, 60)] {
        let screen = pos2(sx as f32 + 0.5, sy as f32 + 0.5);
        if !rect.contains(screen) {
            continue;
        }
        // The image position of the screen pixel's center, between pixel centers
        let position =
            (screen - rect.min) / rect.size() * vec2(width as f32, height as f32) - vec2(0.5, 0.5);
        let origin = position.floor();
        let f = position - origin;
        let at = |dx: f32, dy: f32| {
            let x = (origin.x + dx).clamp(0.0, (width - 1) as f32) as u32;
            let y = (origin.y + dy).clamp(0.0, (height - 1) as f32) as u32;
            rgb[(y * width + x) as usize].map(f32::from)
        };
        let expected: [f32; 3] = std::array::from_fn(|c| {
            let top = at(0.0, 0.0)[c] * (1.0 - f.x) + at(1.0, 0.0)[c] * f.x;
            let bottom = at(0.0, 1.0)[c] * (1.0 - f.x) + at(1.0, 1.0)[c] * f.x;
            top * (1.0 - f.y) + bottom * f.y
        });
        let actual = screenshot.at(screen);
        if (0..3).any(|c| (f32::from(actual[c]) - expected[c]).abs() > 2.0) {
            failures.push(format!("{sx},{sy} is {actual:?}, expected {expected:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Resizing the window only moves and scales the image: its pixels are
/// uploaded once, by the first frame drawing it, not by every size
fn check_resize(label: &str, new_state: impl Fn() -> State, render: &mut Render<'_>) {
    let (width, height) = (WIDTH * 4, HEIGHT * 4);
    let rgb: Vec<[u8; 3]> = (0..width * height)
        .map(|i| [(i % 251) as u8, (i % 13 * 19) as u8, 200])
        .collect();
    let [w, h] = [width, height].map(|v| NonZeroU32::new(v).expect("Not zero"));
    let image = Image::<[u8; 3], 1>::new_vec(rgb.clone(), w, h).expect("Fits");
    let mut state = new_state();
    let before = super::image::UPLOADS.get();
    render(show(&mut state, image));
    assert_eq!(
        super::image::UPLOADS.get() - before,
        1,
        "{label}: first frame"
    );
    // Shrinking, growing, odd sizes, back to the screen
    let sizes = [
        (90.0, 60.0),
        (73.0, 41.0),
        (50.0, 50.0),
        (31.0, 17.0),
        (96.0, 64.0),
        (61.0, 63.0),
    ];
    let mut screenshot = None;
    let mut frame = None;
    for (x, y) in sizes {
        let (f, s) = render(run_sized(&mut state, 1, vec2(x, y)));
        (frame, screenshot) = (Some(f), Some(s));
    }
    assert_eq!(
        super::image::UPLOADS.get() - before,
        1,
        "{label}: resizing uploaded the pixels again"
    );
    // Still drawn, at its new place
    let (frame, screenshot) = (frame.expect("Rendered"), screenshot.expect("Rendered"));
    save(label, "resized", &screenshot);
    let (x, y) = (width / 2, height / 2);
    let expected = rgb[(y * width + x) as usize];
    let actual = screenshot.at(center_of(&frame, (x, y), (width, height)));
    assert_eq!(actual[..3], expected, "{label}: the center after resizing");
}

#[cfg(feature = "glow")]
mod glow {
    use std::sync::Arc;

    use egui_glow::glow::{self, HasContext as _};
    use khronos_egl as egl;

    use super::*;
    use crate::gpu::Glow;

    /// A headless context, current on this thread while it lives
    struct EglContext {
        egl: egl::DynamicInstance<egl::EGL1_5>,
        display: egl::Display,
        context: egl::Context,
        gl: Arc<glow::Context>,
    }

    #[derive(Clone, Copy, Debug)]
    enum Api {
        /// OpenGL 3.3 core
        Desktop,
        /// OpenGL ES 3.0, like WebGL2
        Es,
    }

    impl EglContext {
        fn new(api: Api) -> Result<Self, String> {
            // SAFETY: libEGL is the EGL library
            let egl = unsafe { egl::DynamicInstance::<egl::EGL1_5>::load_required() }
                .map_err(|e| format!("No EGL 1.5: {e}"))?;
            // Mesa renders without any window system, e.g. with llvmpipe
            const PLATFORM_SURFACELESS_MESA: egl::Enum = 0x31DD;
            // SAFETY: The surfaceless platform takes the default display
            let display = unsafe {
                egl.get_platform_display(
                    PLATFORM_SURFACELESS_MESA,
                    egl::DEFAULT_DISPLAY,
                    &[egl::ATTRIB_NONE],
                )
            }
            .map_err(|e| format!("No surfaceless display: {e}"))?;
            egl.initialize(display)
                .map_err(|e| format!("EGL doesn't initialize: {e}"))?;
            let (api_enum, renderable, attributes) = match api {
                Api::Desktop => (
                    egl::OPENGL_API,
                    egl::OPENGL_BIT,
                    vec![
                        egl::CONTEXT_MAJOR_VERSION,
                        3,
                        egl::CONTEXT_MINOR_VERSION,
                        3,
                        egl::CONTEXT_OPENGL_PROFILE_MASK,
                        egl::CONTEXT_OPENGL_CORE_PROFILE_BIT,
                        egl::NONE,
                    ],
                ),
                Api::Es => (
                    egl::OPENGL_ES_API,
                    egl::OPENGL_ES3_BIT,
                    vec![
                        egl::CONTEXT_MAJOR_VERSION,
                        3,
                        egl::CONTEXT_MINOR_VERSION,
                        0,
                        egl::NONE,
                    ],
                ),
            };
            egl.bind_api(api_enum).map_err(|e| e.to_string())?;
            // No window surfaces (the default) without a window system
            let config = egl
                .choose_first_config(
                    display,
                    &[
                        egl::RENDERABLE_TYPE,
                        renderable,
                        egl::SURFACE_TYPE,
                        egl::PBUFFER_BIT,
                        egl::NONE,
                    ],
                )
                .map_err(|e| e.to_string())?
                .ok_or("No EGL config")?;
            let context = egl
                .create_context(display, config, None, &attributes)
                .map_err(|e| format!("No {api:?} context: {e}"))?;
            // Surfaceless, the tests render into a framebuffer object
            egl.make_current(display, None, None, Some(context))
                .map_err(|e| e.to_string())?;
            // SAFETY: The functions of the current context
            let gl = unsafe {
                glow::Context::from_loader_function(|name| {
                    egl.get_proc_address(name)
                        .map_or(std::ptr::null(), |f| f as *const _)
                })
            };
            Ok(Self {
                egl,
                display,
                context,
                gl: Arc::new(gl),
            })
        }

        /// Renders like eframe's glow integration, into an RGBA8 framebuffer
        fn render(&self, mut frame: Frame) -> (Frame, Screenshot) {
            let gl = &self.gl;
            let mut painter =
                egui_glow::Painter::new(gl.clone(), "", None, false).expect("egui's painter works");
            let [width, height] = SCREEN.map(|v| v as i32);
            let mut bytes = vec![0; (width * height * 4) as usize];
            // SAFETY: The context is current
            unsafe {
                let framebuffer = gl.create_framebuffer().expect("Framebuffer");
                gl.bind_framebuffer(glow::FRAMEBUFFER, Some(framebuffer));
                let renderbuffer = gl.create_renderbuffer().expect("Renderbuffer");
                gl.bind_renderbuffer(glow::RENDERBUFFER, Some(renderbuffer));
                gl.renderbuffer_storage(glow::RENDERBUFFER, glow::RGBA8, width, height);
                gl.framebuffer_renderbuffer(
                    glow::FRAMEBUFFER,
                    glow::COLOR_ATTACHMENT0,
                    glow::RENDERBUFFER,
                    Some(renderbuffer),
                );
                let [r, g, b] = CLEAR.map(|v| f32::from(v) / 255.0);
                gl.clear_color(r, g, b, 1.0);
                gl.clear(glow::COLOR_BUFFER_BIT);

                for mut delta in std::mem::take(&mut frame.textures) {
                    for (id, image_deltas) in delta.set.drain() {
                        for image_delta in image_deltas {
                            painter.set_texture(id, &image_delta);
                        }
                    }
                    for id in delta.free.drain() {
                        painter.free_texture(id);
                    }
                }
                painter.paint_primitives(SCREEN, 1.0, &frame.primitives);

                gl.read_pixels(
                    0,
                    0,
                    width,
                    height,
                    glow::RGBA,
                    glow::UNSIGNED_BYTE,
                    glow::PixelPackData::Slice(Some(&mut bytes)),
                );
                assert_eq!(gl.get_error(), glow::NO_ERROR);
                gl.bind_framebuffer(glow::FRAMEBUFFER, None);
                gl.delete_framebuffer(framebuffer);
                gl.delete_renderbuffer(renderbuffer);
            }
            painter.destroy();
            // GL's rows start at the bottom
            let pixels = bytes
                .as_chunks::<4>()
                .0
                .as_chunks::<{ SCREEN[0] as usize }>()
                .0
                .iter()
                .rev()
                .flatten()
                .copied()
                .collect();
            (frame, Screenshot { pixels })
        }
    }

    impl Drop for EglContext {
        fn drop(&mut self) {
            // The display is shared by the tests running in parallel, it stays
            let _ = self.egl.make_current(self.display, None, None, None);
            let _ = self.egl.destroy_context(self.display, self.context);
        }
    }

    fn check(api: Api, header: Option<&'static str>) {
        let context = match EglContext::new(api) {
            Ok(context) => context,
            Err(e) => {
                eprintln!("Skipped, no OpenGL: {e}");
                return;
            }
        };
        // SAFETY: The context is current
        let version = unsafe { context.gl.get_parameter_string(glow::VERSION) };
        eprintln!("Renders with OpenGL {version}");
        crate::gpu::glow::IMAGE_HEADER.set(header);
        let label = format!("glow {api:?}{}", header.map_or("", str::trim));
        let new_state = || State::new::<Glow>(&egui::Context::default(), Tools::default());
        let mut render = |frame| context.render(frame);
        check_cases(&label, new_state, &mut render);
        check_zoomed_out(&label, new_state, &mut render);
        check_broken_shaders(&label, new_state, &mut render);
        check_uniforms_larger_than_written(&label, new_state, &mut render);
        check_uniform_updates(&label, new_state, &mut render);
        check_readback(&label, new_state, &mut render);
        check_resize(&label, new_state, &mut render);
        check_release(&context, new_state);
    }

    /// Once no image is shown, its texture is deleted by that very frame:
    /// none may follow
    fn check_release(context: &EglContext, new_state: impl Fn() -> State) {
        let mut state = new_state();
        let gray = interleaved::<u8>(vec![7; (WIDTH * HEIGHT) as usize]);
        context.render(show(&mut state, gray));
        // No shader draws planar u16
        let [width, height] = [WIDTH, HEIGHT].map(|v| NonZeroU32::new(v).expect("Not zero"));
        let planar =
            Image::<u16, 3>::new_vec(vec![0; (WIDTH * HEIGHT * 3) as usize], width, height)
                .expect("Fits");
        state.set_image(ImageData::new(
            ImageId::from("planar"),
            ImageLoadOk::new(planar),
            PixelAreaStack::default(),
            HistoryStrategy::Reset,
        ));
        context.render(run(&mut state, 1));
        assert!(matches!(state.image_state, crate::ImageState::Error(_)));
        // egui's painter deleted its own ones
        let textures: Vec<u32> = (1..1024)
            .filter(|&name| {
                let texture = glow::NativeTexture(NonZeroU32::new(name).expect("Not zero"));
                // SAFETY: The context is current
                unsafe { context.gl.is_texture(texture) }
            })
            .collect();
        assert_eq!(textures, [0u32; 0], "Textures left");
    }

    /// Milliseconds per frame painting `shapes` into a framebuffer of
    /// `screen`, waiting for the GPU
    fn paint_time(
        context: &EglContext,
        screen: [u32; 2],
        mut output: egui::FullOutput,
        ctx: &egui::Context,
        frames: u32,
    ) -> f64 {
        let gl = &context.gl;
        let mut painter =
            egui_glow::Painter::new(gl.clone(), "", None, false).expect("egui's painter works");
        let primitives = ctx.tessellate(std::mem::take(&mut output.shapes), 1.0);
        let callbacks = primitives
            .iter()
            .filter(|p| matches!(p.primitive, egui::epaint::Primitive::Callback(_)))
            .count();
        eprintln!(
            "{} primitives, {callbacks} paint callbacks",
            primitives.len()
        );
        let [width, height] = screen.map(|v| v as i32);
        // SAFETY: The context is current
        unsafe {
            let framebuffer = gl.create_framebuffer().expect("Framebuffer");
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(framebuffer));
            let renderbuffer = gl.create_renderbuffer().expect("Renderbuffer");
            gl.bind_renderbuffer(glow::RENDERBUFFER, Some(renderbuffer));
            gl.renderbuffer_storage(glow::RENDERBUFFER, glow::RGBA8, width, height);
            gl.framebuffer_renderbuffer(
                glow::FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::RENDERBUFFER,
                Some(renderbuffer),
            );
            for (id, image_deltas) in output.textures_delta.set.drain() {
                for image_delta in image_deltas {
                    painter.set_texture(id, &image_delta);
                }
            }
            // The first frame uploads
            painter.paint_primitives(screen, 1.0, &primitives);
            gl.finish();
            let start = std::time::Instant::now();
            for _ in 0..frames {
                gl.clear(glow::COLOR_BUFFER_BIT);
                painter.paint_primitives(screen, 1.0, &primitives);
                gl.finish();
            }
            let elapsed = start.elapsed().as_secs_f64() * 1000.0 / f64::from(frames);
            output.drop_without_applying_deltas();
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            gl.delete_framebuffer(framebuffer);
            gl.delete_renderbuffer(renderbuffer);
            painter.destroy();
            elapsed
        }
    }

    /// Frame times of a large image on a large screen, e.g. on a software
    /// renderer: `cargo test --release --all-features frame_times -- --ignored --nocapture`
    #[test]
    #[ignore = "A benchmark"]
    fn frame_times() {
        let context = match EglContext::new(Api::Desktop) {
            Ok(context) => context,
            Err(e) => return eprintln!("Skipped, no OpenGL: {e}"),
        };
        // SAFETY: The context is current
        eprintln!("{}", unsafe {
            context.gl.get_parameter_string(glow::RENDERER)
        });
        let screen = [1920, 1080];
        let input = || egui::RawInput {
            screen_rect: Some(Rect::from_min_size(
                Pos2::ZERO,
                vec2(screen[0] as f32, screen[1] as f32),
            )),
            // egui's default is 2048
            max_texture_side: Some(16384),
            ..Default::default()
        };
        let nz = |v: u32| NonZeroU32::new(v).expect("Not zero");
        let (width, height) = (4000, 3000);
        let values: Vec<u16> = (0..width * height)
            .map(|i| (i % 4096) as u16 * 16)
            .collect();
        let image: DynamicImage = Image::<u16, 1>::new_vec(values, nz(width), nz(height))
            .expect("Fits")
            .into();

        let ctx = egui::Context::default();
        let mut state = State::new::<Glow>(&ctx, Tools::default());
        state.set_image(ImageData::new(
            ImageId::from("image"),
            ImageLoadOk::new(image.clone()),
            PixelAreaStack::default(),
            HistoryStrategy::Reset,
        ));
        let mut output = None;
        for _ in 0..3 {
            output = Some(ctx.run_ui(input(), |ui| {
                state.ui(ui);
            }));
        }
        assert!(
            matches!(state.image_state, crate::ImageState::Loaded(_)),
            "Shown"
        );
        let imanot = paint_time(&context, screen, output.expect("Ran"), &ctx, 20);
        eprintln!("imanot, {width}x{height} u16 fit into {screen:?}: {imanot:.1} ms per frame");

        // As before: an RGBA8 texture of egui, sampled by the GPU
        let rgb = display_rgb8(&LoadedImage::new(image)).expect("Gray");
        let pixels: Vec<egui::Color32> = rgb
            .into_vec()
            .into_iter()
            .map(|[r, g, b]| egui::Color32::from_rgb(r, g, b))
            .collect();
        let color_image = egui::ColorImage::new([width as usize, height as usize], pixels);
        let ctx = egui::Context::default();
        let texture = ctx.load_texture("image", color_image, egui::TextureOptions::LINEAR);
        let output = ctx.run_ui(input(), |ui| {
            ui.add(egui::Image::new(&texture).shrink_to_fit());
        });
        let egui = paint_time(&context, screen, output, &ctx, 20);
        eprintln!("egui texture, the same: {egui:.1} ms per frame");
    }

    #[test]
    fn images_render_on_desktop_opengl() {
        check(Api::Desktop, None);
    }

    #[test]
    fn images_render_on_opengl_es_like_webgl2() {
        check(Api::Es, None);
    }

    /// GLSL 1.40 has no bit casts: the shaders decode floats themselves
    #[test]
    fn images_render_with_glsl_140() {
        check(Api::Desktop, Some("#version 140\n"));
    }
}

#[cfg(feature = "wgpu")]
mod wgpu {
    use egui_wgpu::wgpu;

    use super::*;
    use crate::gpu::Wgpu;

    fn device() -> Result<(wgpu::Device, wgpu::Queue), String> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = futures::executor::block_on(
            instance.request_adapter(&wgpu::RequestAdapterOptions::default()),
        )
        .map_err(|e| e.to_string())?;
        eprintln!("Renders with {:?}", adapter.get_info());
        futures::executor::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .map_err(|e| e.to_string())
    }

    /// Renders like eframe's wgpu integration, into a `format` target
    fn render(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        mut frame: Frame,
    ) -> (Frame, Screenshot) {
        let options = egui_wgpu::RendererOptions {
            msaa_samples: 1,
            depth_stencil_format: None,
            dithering: false,
            ..Default::default()
        };
        let mut renderer = egui_wgpu::Renderer::new(device, format, options);
        Wgpu::register_renderer(device, format, &options, &mut renderer);
        for mut delta in std::mem::take(&mut frame.textures) {
            for (id, image_deltas) in delta.set.drain() {
                for image_delta in image_deltas {
                    renderer.update_texture(device, queue, id, &image_delta);
                }
            }
            for id in delta.free.drain() {
                renderer.free_texture(&id);
            }
        }
        let [width, height] = SCREEN;
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: SCREEN,
            pixels_per_point: 1.0,
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let mut commands =
            renderer.update_buffers(device, queue, &mut encoder, &frame.primitives, &screen);
        {
            let [r, g, b] = CLEAR.map(|v| f64::from(v) / 255.0);
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        // Linear for sRGB targets, which only hold 0 and 1 here
                        load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            renderer.render(&mut pass.forget_lifetime(), &frame.primitives, &screen);
        }
        let row = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row * height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            size,
        );
        commands.push(encoder.finish());
        queue.submit(commands);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |result| {
            result.expect("The buffer maps");
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("The GPU finishes");
        let bytes = buffer
            .slice(..)
            .get_mapped_range()
            .expect("Mapped")
            .to_vec();
        let pixels = bytes
            .chunks_exact(row as usize)
            .flat_map(|row| row[..width as usize * 4].as_chunks::<4>().0.to_vec())
            .collect();
        (frame, Screenshot { pixels })
    }

    fn check(format: wgpu::TextureFormat) {
        let (device, queue) = match device() {
            Ok(device) => device,
            Err(e) => {
                eprintln!("Skipped, no wgpu adapter: {e}");
                return;
            }
        };
        let label = format!("wgpu {format:?}");
        let new_state = || State::new::<Wgpu>(&egui::Context::default(), Tools::default());
        let mut render = |frame| render(&device, &queue, format, frame);
        check_cases(&label, new_state, &mut render);
        check_zoomed_out(&label, new_state, &mut render);
        check_broken_shaders(&label, new_state, &mut render);
        check_uniforms_larger_than_written(&label, new_state, &mut render);
        check_uniform_updates(&label, new_state, &mut render);
        check_readback(&label, new_state, &mut render);
        check_resize(&label, new_state, &mut render);
    }

    #[test]
    fn images_render_with_wgpu_into_a_gamma_target() {
        check(wgpu::TextureFormat::Rgba8Unorm);
    }

    /// The shaders write linear colors, which the target converts
    #[test]
    fn images_render_with_wgpu_into_an_srgb_target() {
        check(wgpu::TextureFormat::Rgba8UnormSrgb);
    }
}
