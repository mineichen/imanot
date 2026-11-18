//! Statistics of the values of an image, e.g. to stretch its contrast.

use imbuf::{DynamicImageChannel, PixelTypePrimitive};

/// Values of large images are sampled, which is accurate enough to show them
/// and keeps it fast: about a millisecond, at most.
const MAX_SAMPLES: usize = 1 << 20;

/// Where most values of an element are: its 5th and 95th percentile. NaN and
/// infinite values are left out. See [`value_range`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ValueRange {
    pub low: f64,
    pub high: f64,
}

/// The [`ValueRange`] of the first element of `channel`. `None` without
/// numbers, or if `channel` is neither of `u8`, `u16` nor `f32`.
pub fn value_range(channel: &DynamicImageChannel) -> Option<ValueRange> {
    match channel.type_hint() {
        "u8" => histogram_range(samples::<u8>(channel)?),
        "u16" => histogram_range(samples::<u16>(channel)?),
        "f32" => sorted_range(samples::<f32>(channel)?.map(f64::from)),
        _ => None,
    }
}

/// The first element of evenly spread pixels, of all if there are few
fn samples<T: PixelTypePrimitive + bytemuck::Pod>(
    channel: &DynamicImageChannel,
) -> Option<impl Iterator<Item = T> + '_> {
    let elements = usize::from(channel.pixel_layout().elements.get());
    let stride = sample_stride(channel.len(), channel.width().get() as usize);
    let values = channel.buffer_flat::<T>().ok()?;
    Some(values.iter().step_by(elements * stride).copied())
}

/// Pixels from one sample to the next, for at most [`MAX_SAMPLES`] of `pixels`
/// in rows of `width`. No common divisor with `width`, so the samples are in
/// every column rather than e.g. only in even ones (of a Bayer pattern).
fn sample_stride(pixels: usize, width: usize) -> usize {
    fn gcd(mut a: usize, mut b: usize) -> usize {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    }
    let mut stride = pixels.div_ceil(MAX_SAMPLES).max(1);
    while stride > 1 && gcd(stride, width) != 1 {
        stride += 1;
    }
    stride
}

/// Of `u8` and `u16` values, which are counted rather than sorted
fn histogram_range<T: Copy + Into<usize> + Into<f64>>(
    values: impl Iterator<Item = T>,
) -> Option<ValueRange> {
    let mut bins = vec![0u32; 1 << (size_of::<T>() * 8)];
    for value in values {
        bins[Into::<usize>::into(value)] += 1;
    }
    let count: u64 = bins.iter().map(|&n| u64::from(n)).sum();
    // The value with `rank` smaller ones (in the sorted values)
    let at = |rank: u64| {
        let mut seen = 0;
        let bin = bins
            .iter()
            .position(|&n| {
                seen += u64::from(n);
                seen > rank
            })
            .expect("rank < count");
        bin as f64
    };
    let (low, high) = ranks(count)?;
    Some(ValueRange {
        low: at(low),
        high: at(high),
    })
}

fn sorted_range(values: impl Iterator<Item = f64>) -> Option<ValueRange> {
    let mut values: Vec<f64> = values.filter(|v| v.is_finite()).collect();
    let (low, high) = ranks(values.len() as u64)?;
    let mut at = |rank: u64| {
        *values
            .select_nth_unstable_by(rank as usize, f64::total_cmp)
            .1
    };
    Some(ValueRange {
        low: at(low),
        high: at(high),
    })
}

/// Ranks of the 5th and 95th percentile of `count` values, as imanot always
/// stretched the contrast of gray images
fn ranks(count: u64) -> Option<(u64, u64)> {
    let five_percent = count / 20;
    (count > 0).then_some((five_percent, five_percent * 19))
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use imbuf::{DynamicImage, Image, PixelType};

    use super::*;
    use crate::TestResult;

    fn range_of<T: PixelType>(values: Vec<T>) -> TestResult<Option<ValueRange>>
    where
        T::Primitive: bytemuck::Pod,
    {
        let width = NonZeroU32::new(values.len() as u32).ok_or("Not empty")?;
        let image = DynamicImage::from(Image::<T, 1>::new_vec(values, width, NonZeroU32::MIN)?);
        Ok(value_range(image.first()))
    }

    #[test]
    fn percentiles_of_every_primitive() -> TestResult {
        let expected = Some(ValueRange {
            low: 5.0,
            high: 95.0,
        });
        // Shuffled, so the order doesn't matter
        let values = || (0..100).map(|i| (i * 37) % 100);
        assert_eq!(range_of(values().map(|v| v as u8).collect())?, expected);
        assert_eq!(range_of(values().map(|v| v as u16).collect())?, expected);
        assert_eq!(range_of(values().map(|v| v as f32).collect())?, expected);
        assert_eq!(
            range_of(values().map(|v| v as u32).collect())?,
            None,
            "Not shown by imanot's shaders"
        );
        Ok(())
    }

    #[test]
    fn non_numbers_are_left_out() -> TestResult {
        let mut values: Vec<f32> = (0..20).map(|v| v as f32).collect();
        values.extend([f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
        assert_eq!(
            range_of(values)?,
            Some(ValueRange {
                low: 1.0,
                high: 19.0
            })
        );
        assert_eq!(range_of(vec![f32::NAN; 3])?, None);
        Ok(())
    }

    #[test]
    fn few_values_have_a_range_without_width_like_before() -> TestResult {
        assert_eq!(
            range_of(vec![3u8, 1, 2])?,
            Some(ValueRange {
                low: 1.0,
                high: 1.0
            })
        );
        Ok(())
    }

    #[test]
    fn only_the_first_element_counts() -> TestResult {
        let pixels: Vec<[u8; 2]> = (0..100).map(|v| [v as u8, 200]).collect();
        let width = NonZeroU32::new(100).ok_or("Not zero")?;
        let image = DynamicImage::from(Image::<[u8; 2], 1>::new_vec(
            pixels,
            width,
            NonZeroU32::MIN,
        )?);
        assert_eq!(value_range(image.first()).map(|r| r.high), Some(95.0));
        Ok(())
    }

    #[test]
    fn large_images_are_sampled() -> TestResult {
        let side = NonZeroU32::new(2048).ok_or("Not zero")?;
        let values: Vec<u16> = (0..2048 * 2048).map(|i| (i % 1000) as u16).collect();
        let image = DynamicImage::from(Image::<u16, 1>::new_vec(values, side, side)?);
        let range = value_range(image.first()).ok_or("Has numbers")?;
        assert!((range.low - 50.0).abs() <= 5.0, "{range:?}");
        assert!((range.high - 950.0).abs() <= 5.0, "{range:?}");
        Ok(())
    }

    /// Like a Bayer pattern: the odd columns are bright
    #[test]
    fn samples_are_in_every_column() -> TestResult {
        let (width, height) = (2048, 1024);
        assert_eq!(sample_stride(width * height, width), 3, "2 would be even");
        let values: Vec<u16> = (0..width * height).map(|i| (i % 2 * 1000) as u16).collect();
        let image = DynamicImage::from(Image::<u16, 1>::new_vec(
            values,
            NonZeroU32::new(width as u32).ok_or("Not zero")?,
            NonZeroU32::new(height as u32).ok_or("Not zero")?,
        )?);
        let range = value_range(image.first()).ok_or("Has numbers")?;
        assert_eq!((range.low, range.high), (0.0, 1000.0));
        assert_eq!(sample_stride(100, 7), 1, "Few pixels are all taken");
        Ok(())
    }
}
