//! Which values shaders show at the ends of their scale (e.g. black and
//! white): the [`Limits`] of their settings.

use egui::Ui;
use imbuf::DynamicImageChannel;

use super::{ValueRange, value_range};

/// The smallest and largest value of the primitive of `channel` (`u8`,
/// `u16`), 0 and 1 for `f32` and others: what
/// [`RgbShader`](crate::gpu::RgbShader) shows as black and white by default.
#[must_use]
pub fn full_range(channel: &DynamicImageChannel) -> ValueRange {
    let high = match channel.type_hint() {
        "u8" => f64::from(u8::MAX),
        "u16" => f64::from(u16::MAX),
        _ => 1.0,
    };
    ValueRange { low: 0.0, high }
}

/// The 5th and 95th percentile of the first element of `channel` (see
/// [`value_range`]), or its [`full_range`] if those are the same: how
/// [`GrayShader`](crate::gpu::GrayShader) stretches the contrast by default.
/// Takes a few milliseconds.
#[must_use]
pub fn percentile_range(channel: &DynamicImageChannel) -> ValueRange {
    match value_range(channel) {
        Some(range) if range.high > range.low => range,
        _ => full_range(channel),
    }
}

/// The values a shader shows at the ends of its scale, e.g. black and white:
/// a setting of [`GrayShader`](crate::gpu::GrayShader),
/// [`RgbShader`](crate::gpu::RgbShader) and shaders of their own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Limits {
    /// Found for every image, see [`Limits::update`]
    Auto(ValueRange),
    /// Chosen by the user, kept for further images
    Explicit(ValueRange),
}

impl Limits {
    #[must_use]
    pub fn range(&self) -> ValueRange {
        match *self {
            Self::Auto(range) | Self::Explicit(range) => range,
        }
    }

    #[must_use]
    pub fn is_auto(&self) -> bool {
        matches!(self, Self::Auto(_))
    }

    /// For a new image: automatic limits are found anew by `auto`, explicit
    /// ones are kept
    pub fn update(&mut self, auto: impl FnOnce() -> ValueRange) {
        if self.is_auto() {
            *self = Self::Auto(auto());
        }
    }

    /// Offset and scale for the shaders: `(value - offset) * scale` is 0 at
    /// the lower and 1 at the upper limit. Limits which are equal (or
    /// reversed) show values as either end.
    #[must_use]
    pub fn normalization(&self) -> [f32; 2] {
        let ValueRange { low, high } = self.range();
        let width = high - low;
        let scale = if width > 0.0 {
            ((1.0 / width) as f32).min(f32::MAX)
        } else {
            f32::MAX
        };
        [low as f32, scale]
    }

    /// A checkbox "Auto" and the two limits, which can only be edited unless
    /// auto. Checking "Auto" finds them anew by `auto`, editing them makes
    /// them explicit.
    pub fn ui(&mut self, ui: &mut Ui, auto: impl FnOnce() -> ValueRange) -> egui::Response {
        let ValueRange { mut low, mut high } = self.range();
        let mut is_auto = self.is_auto();
        let response = ui
            .checkbox(&mut is_auto, "Auto")
            .on_hover_text("Find the limits for every image");
        // Fine enough for the values in between
        let speed = ((high - low).abs() / 500.0).max(f64::EPSILON);
        let editable = !self.is_auto();
        let (low_response, high_response) = ui
            .add_enabled_ui(editable, |ui| {
                (
                    ui.add(egui::DragValue::new(&mut low).speed(speed))
                        .on_hover_text("Shown as the lower end, e.g. black"),
                    ui.add(egui::DragValue::new(&mut high).speed(speed))
                        .on_hover_text("Shown as the upper end, e.g. white"),
                )
            })
            .inner;
        self.edited(is_auto, ValueRange { low, high }, auto);
        response | low_response | high_response
    }

    /// What the controls of [`Limits::ui`] change: "Auto" checked or not,
    /// and the limits `edited` while they are editable
    fn edited(&mut self, is_auto: bool, edited: ValueRange, auto: impl FnOnce() -> ValueRange) {
        *self = match (self.is_auto(), is_auto) {
            // Checked: found anew
            (false, true) => Self::Auto(auto()),
            // Unchecked: the automatic ones, to be edited
            (true, false) => Self::Explicit(self.range()),
            // Not editable
            (true, true) => *self,
            (false, false) => Self::Explicit(edited),
        };
    }
}

/// The image as [`GrayShader`](crate::gpu::GrayShader) and
/// [`RgbShader`](crate::gpu::RgbShader) show it with their default settings,
/// to compare what the GPU draws with. Invalid numbers (NaN, infinite) are
/// black. `None` for images neither of them draws.
#[cfg(test)]
pub(crate) fn display_rgb8(image: &crate::LoadedImage) -> Option<imbuf::Image<[u8; 3], 1>> {
    use crate::gpu::{GrayShader, ImageShader, RgbShader};

    let gray = GrayShader.supports(image);
    if !gray && !RgbShader.supports(image) {
        return None;
    }
    let limits = Limits::Auto(if gray {
        percentile_range(image.first())
    } else {
        full_range(image.first())
    });
    let [offset, scale] = limits.normalization();
    let shade = |value: f32| -> u8 {
        if value.is_finite() {
            // Like the GPU writes 8 bit colors
            (((value - offset) * scale).clamp(0.0, 1.0) * 255.0).round() as u8
        } else {
            0
        }
    };
    let channel = image.first();
    let elements = usize::from(channel.pixel_layout().elements.get());
    let pixels: Vec<[u8; 3]> = match channel.type_hint() {
        "u8" => shade_pixels::<u8>(channel, elements, shade),
        "u16" => shade_pixels::<u16>(channel, elements, shade),
        "f32" => shade_pixels::<f32>(channel, elements, shade),
        _ => None,
    }?;
    let (width, height) = image.dimensions();
    imbuf::Image::new_vec(pixels, width, height).ok()
}

/// Gray (1 or 2 elements) or RGB (3 or 4 elements), alpha is left out
#[cfg(test)]
fn shade_pixels<T: imbuf::PixelTypePrimitive + bytemuck::Pod + Into<f32>>(
    channel: &DynamicImageChannel,
    elements: usize,
    shade: impl Fn(f32) -> u8,
) -> Option<Vec<[u8; 3]>> {
    let values = channel.buffer_flat::<T>().ok()?;
    Some(
        values
            .chunks_exact(elements)
            .map(|pixel| {
                if elements < 3 {
                    [shade(pixel[0].into()); 3]
                } else {
                    [0, 1, 2].map(|i| shade(pixel[i].into()))
                }
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use imbuf::{Image, PixelType};

    use super::*;
    use crate::{LoadedImage, TestResult};

    fn loaded<T: PixelType>(pixels: Vec<T>) -> TestResult<LoadedImage>
    where
        T::Primitive: bytemuck::Pod,
    {
        let width = NonZeroU32::new(pixels.len() as u32).ok_or("Not empty")?;
        Ok(LoadedImage::new(Image::<T, 1>::new_vec(
            pixels,
            width,
            NonZeroU32::MIN,
        )?))
    }

    fn shown(image: &LoadedImage) -> TestResult<Vec<[u8; 3]>> {
        Ok(display_rgb8(image).ok_or("Shown")?.into_vec())
    }

    #[test]
    fn gray_is_stretched_between_its_percentiles() -> TestResult {
        // 5th percentile 10, 95th 190
        let values: Vec<u16> = (0..20).map(|v| v * 10).collect();
        let shown = shown(&loaded(values)?)?;
        assert_eq!(shown[0], [0; 3], "Below the range");
        assert_eq!(shown[1], [0; 3]);
        assert_eq!(shown[10], [128; 3], "(100 - 10) / 180 * 255 = 127.5");
        assert_eq!(shown[19], [255; 3]);
        Ok(())
    }

    #[test]
    fn rgb_uses_the_range_of_the_primitive() -> TestResult {
        let rgb = loaded(vec![[0u16, 32896, 65535]])?;
        assert_eq!(shown(&rgb)?, [[0, 128, 255]]);
        let rgba = loaded(vec![[0.0f32, 0.5, 2.0, 0.0]])?;
        assert_eq!(shown(&rgba)?, [[0, 128, 255]], "Clamped, alpha left out");
        Ok(())
    }

    #[test]
    fn invalid_numbers_are_black() -> TestResult {
        let mut values: Vec<f32> = (0..20).map(|v| v as f32).collect();
        values[3] = f32::NAN;
        assert_eq!(shown(&loaded(values)?)?[3], [0; 3]);
        Ok(())
    }

    #[test]
    fn constant_gray_uses_the_range_of_the_primitive() -> TestResult {
        assert_eq!(shown(&loaded(vec![51u8; 30])?)?[0], [51; 3]);
        Ok(())
    }

    #[test]
    fn images_the_default_shaders_dont_draw_are_not_shown() -> TestResult {
        let planar = Image::<u8, 3>::new_vec(vec![1, 2, 3], NonZeroU32::MIN, NonZeroU32::MIN)?;
        assert!(display_rgb8(&LoadedImage::new(planar)).is_none());
        let signed = Image::<i16, 1>::new_vec(vec![-1], NonZeroU32::MIN, NonZeroU32::MIN)?;
        assert!(display_rgb8(&LoadedImage::new(signed)).is_none());
        Ok(())
    }

    #[test]
    fn only_automatic_limits_are_updated() {
        let first = ValueRange {
            low: 1.0,
            high: 2.0,
        };
        let second = ValueRange {
            low: 3.0,
            high: 4.0,
        };
        let mut auto = Limits::Auto(first);
        auto.update(|| second);
        assert_eq!(auto, Limits::Auto(second));

        let mut explicit = Limits::Explicit(first);
        explicit.update(|| panic!("Explicit limits are kept, not found"));
        assert_eq!(explicit, Limits::Explicit(first));
    }

    #[test]
    fn limits_map_onto_zero_to_one() {
        let limits = Limits::Explicit(ValueRange {
            low: 10.0,
            high: 20.0,
        });
        let [offset, scale] = limits.normalization();
        assert_eq!((10.0 - offset) * scale, 0.0);
        assert_eq!((20.0 - offset) * scale, 1.0);

        let equal = Limits::Explicit(ValueRange {
            low: 5.0,
            high: 5.0,
        });
        let [offset, scale] = equal.normalization();
        assert!(scale.is_finite());
        assert_eq!(((4.0 - offset) * scale).clamp(0.0, 1.0), 0.0);
        assert_eq!(((6.0 - offset) * scale).clamp(0.0, 1.0), 1.0);
    }

    #[test]
    fn editing_limits_makes_them_explicit_and_auto_finds_them_anew() {
        let range = |low, high| ValueRange { low, high };
        let found = range(0.0, 100.0);
        let mut limits = Limits::Auto(found);
        limits.edited(true, range(1.0, 2.0), || panic!("Still auto"));
        assert_eq!(limits, Limits::Auto(found), "Not editable");

        limits.edited(false, found, || panic!("Unchecked"));
        assert_eq!(limits, Limits::Explicit(found), "Unchecked keeps them");
        limits.edited(false, range(10.0, 90.0), || panic!("Explicit"));
        assert_eq!(limits, Limits::Explicit(range(10.0, 90.0)), "Edited");

        limits.edited(true, range(10.0, 90.0), || range(5.0, 6.0));
        assert_eq!(limits, Limits::Auto(range(5.0, 6.0)), "Checked finds them");
    }

    #[test]
    fn the_controls_show_without_changing_the_limits() {
        let ctx = egui::Context::default();
        let found = ValueRange {
            low: 0.0,
            high: 100.0,
        };
        for mut limits in [Limits::Auto(found), Limits::Explicit(found)] {
            let before = limits;
            ctx.run_ui(egui::RawInput::default(), |ui| {
                limits.ui(ui, || panic!("Not checked"));
            })
            .drop_without_applying_deltas();
            assert_eq!(limits, before);
        }
    }
}
