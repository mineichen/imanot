//! Decoding image files into imbuf's [`DynamicImage`]: the one place the app
//! decodes them (with `imbuf-tiff` and `imbuf-image`, which uses the `image`
//! crate). Everything else works with imbuf images, so another decoder (e.g.
//! for raw images) only replaces this module.

use std::io::{self, ErrorKind};

use imanot::DynamicImage;

/// Extensions of the files [`decode`] reads
pub(super) const EXTENSIONS: [&str; 5] = ["jpeg", "jpg", "png", "tiff", "tif"];

/// The image in `bytes`, by its content, not the extension. TIFFs keep their
/// samples as they are (e.g. gray `f32`) and each page becomes a channel, see
/// `imbuf_tiff::load_from_memory`. Other formats, and TIFFs it doesn't
/// support (e.g. CMYK), are decoded by the `image` crate.
pub(super) fn decode(bytes: &[u8]) -> io::Result<DynamicImage> {
    match imbuf_tiff::load_from_memory(bytes) {
        Err(e) if e.kind() == ErrorKind::Unsupported => imbuf_image::load_from_memory(bytes)
            .map_err(|e| io::Error::new(ErrorKind::InvalidData, e)),
        decoded => decoded,
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    /// A TIFF of `width` x `height` pixels of `C`
    fn tiff<C: tiff::encoder::colortype::ColorType>(
        width: u32,
        height: u32,
        samples: &[C::Inner],
    ) -> io::Result<Vec<u8>>
    where
        [C::Inner]: tiff::encoder::TiffValue,
    {
        let mut tiff = Cursor::new(Vec::new());
        tiff::encoder::TiffEncoder::new(&mut tiff)
            .and_then(|mut encoder| encoder.write_image::<C>(width, height, samples))
            .map_err(io::Error::other)?;
        Ok(tiff.into_inner())
    }

    #[test]
    fn gray_f32_tiffs_keep_their_samples() -> io::Result<()> {
        let tiff = tiff::<tiff::encoder::colortype::Gray32Float>(2, 1, &[0.25, -1.5])?;
        let decoded = decode(&tiff)?;
        let channel = decoded.first();
        assert_eq!(channel.type_hint(), "f32");
        assert_eq!(channel.pixel_layout().elements.get(), 1);
        assert_eq!(
            channel.buffer_flat::<f32>().map_err(io::Error::other)?,
            [0.25, -1.5]
        );
        Ok(())
    }

    #[test]
    fn other_formats_are_decoded_by_the_image_crate() -> io::Result<()> {
        let mut png = Cursor::new(Vec::new());
        image::RgbImage::from_raw(2, 1, vec![1, 2, 3, 4, 5, 6])
            .ok_or_else(|| io::Error::other("Fits"))?
            .write_to(&mut png, image::ImageFormat::Png)
            .map_err(io::Error::other)?;
        let decoded = decode(png.get_ref())?;
        let channel = decoded.first();
        assert_eq!(channel.type_hint(), "u8");
        assert_eq!(channel.pixel_layout().elements.get(), 3);
        assert_eq!(
            channel.buffer_flat::<u8>().map_err(io::Error::other)?,
            [1, 2, 3, 4, 5, 6]
        );
        Ok(())
    }

    /// `imbuf-tiff` loads samples as they are, CMYK isn't
    #[test]
    fn tiffs_imbuf_tiff_does_not_support_are_decoded_by_the_image_crate() -> io::Result<()> {
        let cmyk = tiff::<tiff::encoder::colortype::CMYK8>(1, 1, &[0, 0, 0, 0])?;
        let unsupported = imbuf_tiff::load_from_memory(&cmyk).map(|_| ());
        assert_eq!(
            unsupported.map_err(|e| e.kind()),
            Err(ErrorKind::Unsupported)
        );
        let decoded = decode(&cmyk)?;
        assert_eq!(decoded.first().type_hint(), "u8", "By the image crate");
        Ok(())
    }

    #[test]
    fn neither_decoder_knowing_the_data_is_invalid_data() {
        let error = decode(b"not an image").map(|_| ());
        assert_eq!(error.map_err(|e| e.kind()), Err(ErrorKind::InvalidData));
    }
}
