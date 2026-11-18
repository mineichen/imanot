//! A shader of the app, added to imanot's own ones: it shows that crates can
//! draw images with shaders of their own, with settings of their own.

use imanot::{
    DynamicImage, Limits, LoadedImage, ValueRange,
    gpu::{ImageShader, ShaderCode, ShaderSettings, ShaderUniforms},
    percentile_range,
};
use imbuf::DynamicImageChannel;

/// Gray values as hues: the hue goes around the hue circle `cycles` times
/// between its limits (by default the 5th and the 95th percentile of the
/// values), so values differing slightly get clearly different colors, e.g.
/// small bumps in depth images. Invalid numbers (NaN, infinite) are
/// transparent.
///
/// Of images with two channels (e.g. depth and intensity), the one chosen in
/// its settings is shown.
pub struct RainbowShader;

/// Channels the shader chooses from at most
const MAX_CHANNELS: usize = 2;

impl ImageShader for RainbowShader {
    fn name(&self) -> &str {
        "Rainbow"
    }

    /// One or two channels of gray `u8`, `u16` or `f32`, each of any size
    fn supports(&self, image: &DynamicImage) -> bool {
        (1..=MAX_CHANNELS).contains(&image.len())
            && image.iter().all(|channel| {
                channel.pixel_layout().elements.get() == 1
                    && matches!(channel.type_hint(), "u8" | "u16" | "f32")
            })
    }

    fn code(&self) -> ShaderCode {
        imanot::shader_code! {
            glsl: "shader/rainbow.glsl",
            wgsl: "shader/rainbow.wgsl",
        }
    }

    fn settings(&self, image: &LoadedImage) -> Box<dyn ShaderSettings> {
        Box::new(RainbowSettings::new(image))
    }
}

/// The settings of [`RainbowShader`]
pub struct RainbowSettings {
    /// The one shown
    channel: usize,
    /// Of each channel: the hue goes around `cycles` times between them.
    /// Those of channels not shown are found once they are.
    limits: Vec<Limits>,
    pub cycles: f32,
}

impl RainbowSettings {
    pub const DEFAULT_CYCLES: f32 = 2.0;

    /// Showing the first channel of `image`, with automatic limits
    fn new(image: &LoadedImage) -> Self {
        let limit = Limits::Auto(percentile_range(image.first()));

        Self {
            channel: 0,
            limits: vec![limit],
            cycles: Self::DEFAULT_CYCLES,
        }
    }

    /// Shows `channel` of `image`, finding its limits unless they are
    /// explicit. For channels `image` doesn't have, its first one is shown.
    pub fn show_channel(&mut self, image: &DynamicImage, channel: usize) {
        let channel = if channel < image.len() { channel } else { 0 };
        let Some(data) = image.get(channel) else {
            return;
        };
        if self.limits.len() <= channel {
            // Of channels not shown yet: automatic, so found once they are
            let unknown = Limits::Auto(ValueRange {
                low: 0.0,
                high: 1.0,
            });
            self.limits.resize(channel + 1, unknown);
        }
        self.channel = channel;
        self.limits[channel].update(|| percentile_range(data));
    }

    /// Of the channel shown
    pub fn limits(&self) -> Limits {
        self.limits[self.channel]
    }

    /// The uniform block of the shader
    pub fn uniforms(&self) -> RainbowUniforms {
        let ValueRange { low, high } = self.limits().range();
        let width = high - low;
        let turns = if width > 0.0 {
            f64::from(self.cycles) / width
        } else {
            0.0
        };
        RainbowUniforms {
            low: low as f32,
            turns: turns as f32,
            // At most `MAX_CHANNELS`
            channel: self.channel as u32,
        }
    }
}

/// The uniform block of [`RainbowShader`], see `shader/rainbow.glsl`
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RainbowUniforms {
    /// The value of hue 0
    pub low: f32,
    /// Turns of the hue circle per value
    pub turns: f32,
    /// The one shown
    pub channel: u32,
}

/// E.g. `2: u16 (320x240)`, counting from 1
fn channel_name(index: usize, channel: &DynamicImageChannel) -> String {
    let (width, height) = channel.dimensions();
    format!("{}: {} ({width}x{height})", index + 1, channel.type_hint())
}

impl ShaderSettings for RainbowSettings {
    fn update_image(&mut self, image: &LoadedImage) {
        self.show_channel(image, self.channel);
    }

    fn write_uniforms(&self, uniforms: &mut ShaderUniforms) {
        uniforms.write(&self.uniforms());
    }

    fn ui(&mut self, ui: &mut egui::Ui, image: &LoadedImage) {
        if image.len() > 1 {
            let mut channel = self.channel;
            let selected = image
                .get(channel)
                .map(|data| channel_name(channel, data))
                .unwrap_or_default();
            egui::ComboBox::from_label("Channel")
                .selected_text(selected)
                .show_ui(ui, |ui| {
                    for (i, data) in image.iter().enumerate() {
                        ui.selectable_value(&mut channel, i, channel_name(i, data));
                    }
                });
            if channel != self.channel {
                self.show_channel(image, channel);
            }
        }
        if let (Some(data), Some(limits)) =
            (image.get(self.channel), self.limits.get_mut(self.channel))
        {
            limits.ui(ui, || percentile_range(data));
        }
        ui.add(
            egui::Slider::new(&mut self.cycles, 1.0..=1024.0)
                .logarithmic(true)
                .text("Cycles"),
        )
        .on_hover_text("Turns of the hue circle from the lower to the upper limit");
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use imanot::Image;
    use imbuf::PixelType;

    use super::*;

    fn image<T: PixelType + Default>() -> DynamicImage
    where
        T::Primitive: bytemuck::Pod,
    {
        Image::<T, 1>::new_vec(vec![T::default()], NonZeroU32::MIN, NonZeroU32::MIN)
            .expect("Fits")
            .into()
    }

    fn loaded(values: Vec<u16>) -> LoadedImage {
        let width = NonZeroU32::new(values.len() as u32).expect("Not empty");
        let image = Image::<u16, 1>::new_vec(values, width, NonZeroU32::MIN).expect("Fits");
        LoadedImage::new(image)
    }

    /// Depth `f32` of 40x20 values, intensity `u16` of half the size
    fn depth_and_intensity() -> LoadedImage {
        let depth: Vec<f32> = (0..800).map(|v| v as f32 / 400.0).collect();
        let intensity: Vec<u16> = (0..200).map(|v| 1000 + v).collect();
        LoadedImage::new(DynamicImage::from_channels(
            DynamicImageChannel::new_vec(
                depth,
                NonZeroU32::new(40).expect("40"),
                NonZeroU32::new(20).expect("20"),
            )
            .expect("Fits"),
            [DynamicImageChannel::new_vec(
                intensity,
                NonZeroU32::new(20).expect("20"),
                NonZeroU32::new(10).expect("10"),
            )
            .expect("Fits")],
        ))
    }

    #[test]
    fn draws_up_to_two_gray_channels() {
        let shader = RainbowShader;
        assert!(shader.supports(&image::<u8>()));
        assert!(shader.supports(&image::<u16>()));
        assert!(shader.supports(&image::<f32>()));
        assert!(shader.supports(&depth_and_intensity()));
        assert!(!shader.supports(&image::<[u8; 3]>()));
        assert!(!shader.supports(&image::<i32>()));
        let three =
            Image::<u8, 3>::new_vec(vec![1, 2, 3], NonZeroU32::MIN, NonZeroU32::MIN).expect("Fits");
        assert!(!shader.supports(&three.into()));
    }

    #[test]
    fn the_hue_goes_around_cycles_times_within_the_limits() {
        // 5th percentile 1050, 95th 1950
        let image = loaded((0..20).map(|v| 1000 + v * 50).collect());
        let mut settings = RainbowSettings::new(&image);
        settings.cycles = 10.0;
        let RainbowUniforms {
            low,
            turns,
            channel,
        } = settings.uniforms();
        assert_eq!((low, channel), (1050.0, 0));
        assert!(((1950.0 - low) * turns - 10.0).abs() < 1e-4, "{turns}");

        settings.limits[0] = Limits::Explicit(ValueRange {
            low: 0.0,
            high: 100.0,
        });
        settings.update_image(&loaded(vec![7; 30]));
        let RainbowUniforms { low, turns, .. } = settings.uniforms();
        assert_eq!((low, turns), (0.0, 0.1), "Explicit limits are kept");
    }

    /// Through the trait, as imanot calls it
    #[test]
    fn constant_images_cycle_over_the_values_of_the_primitive() {
        let settings = RainbowShader.settings(&loaded(vec![7; 30]));
        let mut uniforms = ShaderUniforms::default();
        settings.write_uniforms(&mut uniforms);
        let RainbowUniforms { low, turns, .. } = bytemuck::pod_read_unaligned(uniforms.as_bytes());
        assert_eq!(low, 0.0);
        assert!((turns * 65535.0 - RainbowSettings::DEFAULT_CYCLES).abs() < 1e-3);
    }

    #[test]
    fn each_channel_has_limits_of_its_own() {
        let image = depth_and_intensity();
        let mut settings = RainbowSettings::new(&image);
        let depth = settings.limits();
        assert!(depth.range().high <= 2.0, "{depth:?}");

        settings.show_channel(&image, 1);
        assert_eq!(settings.channel, 1);
        assert_eq!(settings.uniforms().channel, 1, "The shader shows channel 1");
        assert!(
            settings.limits().range().low >= 1000.0,
            "Found for the intensity"
        );

        settings.show_channel(&image, 2);
        assert_eq!(settings.channel, 0, "No third channel: the first is shown");
        assert_eq!(settings.limits(), depth);
    }

    #[test]
    fn images_with_fewer_channels_show_the_first_one_with_its_limits() {
        let mut settings = RainbowSettings::new(&loaded(vec![1; 30]));
        let two = depth_and_intensity();
        settings.show_channel(&two, 1);
        assert_eq!(settings.channel, 1);

        // 5th percentile 1050, 95th 1950
        let one = loaded((0..20).map(|v| 1000 + v * 50).collect());
        settings.update_image(&one);
        assert_eq!(settings.channel, 0);
        assert_eq!(
            settings.limits(),
            Limits::Auto(percentile_range(one.first()))
        );
    }
}
