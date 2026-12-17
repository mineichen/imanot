//! The images a [`State`](crate::State) shows: any [`DynamicImage`]. They are
//! drawn by the [`ImageShader`](crate::gpu::ImageShader) chosen for them, see
//! [`ImageShaders`](crate::gpu::ImageShaders).

use std::{
    fmt::{self, Display, Formatter},
    num::NonZeroU32,
    ops::Deref,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering as AtomicOrdering},
    },
};

use imbuf::{DynamicImage, DynamicImageChannel};

mod display;
mod stats;

#[cfg(test)]
pub(crate) use display::display_rgb8;
pub use display::{Limits, full_range, percentile_range};
pub use stats::{ValueRange, value_range};

/// The image of a [`State`](crate::State), any [`DynamicImage`]. Derefs to it.
/// Whether it can be drawn is told when it is shown, by the
/// [`ImageShaders`](crate::gpu::ImageShaders) and the GPU.
///
/// Clones are cheap, they share the pixels (e.g. to process them in another
/// thread).
#[derive(Clone)]
pub struct LoadedImage(Arc<Loaded>);

struct Loaded {
    /// Unique for each [`LoadedImage::new`]: tells the GPU to upload
    id: u64,
    image: DynamicImage,
}

impl LoadedImage {
    pub fn new(image: impl Into<DynamicImage>) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        Self(Arc::new(Loaded {
            id: NEXT_ID.fetch_add(1, AtomicOrdering::Relaxed),
            image: image.into(),
        }))
    }

    /// Its channels for messages, e.g. `[u8; 3]` for interleaved RGB8 or
    /// `f32, u16 (320x240)` for a depth channel and one of half its size.
    #[must_use]
    pub fn describe(&self) -> String {
        let first = self.first().dimensions();
        self.iter()
            .map(|channel| {
                let mut text = match channel.pixel_layout().elements.get() {
                    1 => channel.type_hint().to_owned(),
                    elements => format!("[{}; {elements}]", channel.type_hint()),
                };
                if channel.dimensions() != first {
                    let (width, height) = channel.dimensions();
                    text += &format!(" ({width}x{height})");
                }
                text
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Unique for every image created by [`LoadedImage::new`], shared by
    /// clones: tells whether two are the same image
    #[must_use]
    pub fn id(&self) -> u64 {
        self.0.id
    }

    /// Of the first channel
    #[must_use]
    pub fn width(&self) -> NonZeroU32 {
        self.first().width()
    }

    /// Of the first channel
    #[must_use]
    pub fn height(&self) -> NonZeroU32 {
        self.first().height()
    }

    /// Of the first channel, which is the size of the image on screen
    #[must_use]
    pub fn dimensions(&self) -> (NonZeroU32, NonZeroU32) {
        self.first().dimensions()
    }

    /// The values of the pixel at `x`, `y` (of all channels and elements),
    /// `None` outside of the image. Displays them comma separated. Channels of
    /// another size than the first one show their pixel at the same place.
    #[must_use]
    pub fn pixel(&self, x: u32, y: u32) -> Option<PixelValues<'_>> {
        let (width, height) = self.dimensions();
        (x < width.get() && y < height.get()).then_some(PixelValues { image: self, x, y })
    }

    /// The image itself, e.g. to keep it beyond the [`LoadedImage`]
    #[must_use]
    pub fn dynamic_image(&self) -> &DynamicImage {
        &self.0.image
    }
}

impl Deref for LoadedImage {
    type Target = DynamicImage;

    fn deref(&self) -> &Self::Target {
        &self.0.image
    }
}

impl fmt::Debug for LoadedImage {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let (width, height) = self.dimensions();
        f.debug_struct("LoadedImage")
            .field("channels", &self.describe())
            .field("width", &width)
            .field("height", &height)
            .finish_non_exhaustive()
    }
}

/// A successfully loaded image, as a loader hands it to a
/// [`State`](crate::State) (see [`ImageData`](crate::ImageData)): the image
/// and what the loader tells about it. Tools get it with
/// [`Tool::update_image`](crate::Tool::update_image).
///
/// Clones are cheap, they share the pixels.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ImageLoadOk {
    /// The pixels as loaded, drawn by the shader chosen for them
    pub original: LoadedImage,
}

impl ImageLoadOk {
    pub fn new(image: impl Into<DynamicImage>) -> Self {
        LoadedImage::new(image).into()
    }
}

impl From<LoadedImage> for ImageLoadOk {
    fn from(original: LoadedImage) -> Self {
        Self { original }
    }
}

/// The values of a pixel, see [`LoadedImage::pixel`]. Displays the elements
/// of all channels comma separated, e.g. `12, 34, 56` for RGB.
///
/// Format options apply to each number, e.g. `{:.2}` rounds floats and keeps
/// integers as they are.
#[derive(Clone, Copy)]
pub struct PixelValues<'a> {
    image: &'a LoadedImage,
    /// In the first channel
    x: u32,
    y: u32,
}

impl Display for PixelValues<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let (width, height) = self.image.dimensions();
        // The same place in a channel of `channel_size`
        let scaled = |at: u32, size: NonZeroU32, channel_size: NonZeroU32| {
            (u64::from(at) * u64::from(channel_size.get()) / u64::from(size.get())) as usize
        };
        let mut first = true;
        for channel in self.image.iter() {
            let (channel_width, channel_height) = channel.dimensions();
            let index = scaled(self.y, height, channel_height) * channel_width.get() as usize
                + scaled(self.x, width, channel_width);
            for element in pixel_elements(channel, index) {
                if !first {
                    f.write_str(", ")?;
                }
                first = false;
                write_element(f, channel.type_hint(), element)?;
            }
        }
        Ok(())
    }
}

impl fmt::Debug for PixelValues<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "[{self}]")
    }
}

/// The bytes of each element of pixel `index` of `channel`, none for elements
/// of a fraction of a byte
fn pixel_elements(channel: &DynamicImageChannel, index: usize) -> impl Iterator<Item = &[u8]> {
    let layout = channel.pixel_layout();
    let bits = layout.primitive_bit_size.get();
    let size = bits / 8;
    let pixel = size * usize::from(layout.elements.get());
    let bytes = if bits.is_multiple_of(8) {
        channel
            .buffer_flat_bytes()
            .get(index * pixel..(index + 1) * pixel)
            .unwrap_or_default()
    } else {
        &[]
    };
    bytes.chunks_exact(size.max(1))
}

/// `bytes` of one element of `primitive`, as a number with the options of `f`
/// if imanot knows it
fn write_element(f: &mut Formatter<'_>, primitive: &str, bytes: &[u8]) -> fmt::Result {
    macro_rules! number {
        ($($name:literal => $type:ty),*) => {
            match primitive {
                $($name => {
                    if let Ok(bytes) = bytes.try_into() {
                        return Display::fmt(&<$type>::from_ne_bytes(bytes), f);
                    }
                })*
                _ => {}
            }
        };
    }
    number!("u8" => u8, "u16" => u16, "f32" => f32);
    // Unknown, as the number they are in memory
    f.write_str("0x")?;
    let mut write_byte = |byte: &u8| write!(f, "{byte:02x}");
    if cfg!(target_endian = "little") {
        bytes.iter().rev().try_for_each(&mut write_byte)
    } else {
        bytes.iter().try_for_each(write_byte)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use imbuf::{DynamicImageChannel, Image};

    use super::*;
    use crate::TestResult;

    const NZ_2: NonZeroU32 = NonZeroU32::new(2).expect("2 is not zero");

    #[test]
    fn channels_are_described_by_their_primitive_and_size() -> TestResult {
        let rgb = Image::<[u8; 3], 1>::new_vec(vec![[1, 2, 3]], NonZeroU32::MIN, NonZeroU32::MIN)?;
        assert_eq!(LoadedImage::new(rgb).describe(), "[u8; 3]");

        let mixed = DynamicImage::from_channels(
            DynamicImageChannel::new_vec(vec![1.0f32; 4], NZ_2, NZ_2)?,
            [DynamicImageChannel::new_vec(
                vec![1u16],
                NonZeroU32::MIN,
                NonZeroU32::MIN,
            )?],
        );
        assert_eq!(LoadedImage::new(mixed).describe(), "f32, u16 (1x1)");
        Ok(())
    }

    #[test]
    fn pixels_display_their_values_comma_separated() -> TestResult {
        let rgb = Image::<[u8; 3], 1>::new_vec(vec![[1, 2, 3], [4, 5, 6]], NZ_2, NonZeroU32::MIN)?;
        let image = LoadedImage::new(rgb);
        assert_eq!(
            image.pixel(1, 0).map(|p| p.to_string()).as_deref(),
            Some("4, 5, 6")
        );
        assert!(image.pixel(2, 0).is_none());
        assert!(image.pixel(0, 1).is_none());

        let depth = Image::<f32, 1>::new_vec(vec![0.25, -1.5], NonZeroU32::MIN, NZ_2)?;
        let image = LoadedImage::new(depth);
        assert_eq!(
            image.pixel(0, 1).map(|p| p.to_string()).as_deref(),
            Some("-1.5")
        );

        let planar = Image::<u16, 2>::new_vec(vec![7, 8], NonZeroU32::MIN, NonZeroU32::MIN)?;
        let image = LoadedImage::new(planar);
        assert_eq!(
            image.pixel(0, 0).map(|p| p.to_string()).as_deref(),
            Some("7, 8")
        );
        Ok(())
    }

    #[test]
    fn format_options_apply_to_each_value_of_a_pixel() -> TestResult {
        let mixed = DynamicImage::from_channels(
            DynamicImageChannel::new_vec(vec![-30966.662f32], NonZeroU32::MIN, NonZeroU32::MIN)?,
            [DynamicImageChannel::new_vec(
                vec![9u16],
                NonZeroU32::MIN,
                NonZeroU32::MIN,
            )?],
        );
        let image = LoadedImage::new(mixed);
        let pixel = image.pixel(0, 0).expect("Inside of the image");
        assert_eq!(format!("{pixel:.2}"), "-30966.66, 9");
        assert_eq!(format!("{pixel}"), "-30966.662, 9");
        assert_eq!(format!("{pixel:>4.0}"), "-30967,    9");
        Ok(())
    }

    #[test]
    fn smaller_channels_show_their_pixel_at_the_same_place() -> TestResult {
        let mixed = DynamicImage::from_channels(
            DynamicImageChannel::new_vec(vec![0.5f32, 1.5, 2.5, 3.5], NZ_2, NZ_2)?,
            [DynamicImageChannel::new_vec(
                vec![9u16],
                NonZeroU32::MIN,
                NonZeroU32::MIN,
            )?],
        );
        let image = LoadedImage::new(mixed);
        assert_eq!(
            image.pixel(1, 1).map(|p| p.to_string()).as_deref(),
            Some("3.5, 9")
        );
        Ok(())
    }
}
