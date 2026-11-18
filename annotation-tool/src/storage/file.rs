use std::{
    fs::DirEntry,
    io::{self, Error as IoError, ErrorKind, Read, Write},
    num::{NonZero, NonZeroU32},
    ops::Range,
    path::PathBuf,
    str::FromStr,
};

use bytemuck::{AnyBitPattern, NoUninit};
use futures::{FutureExt, future::BoxFuture};
use imanot::{ImageData, ImageId, ImageLoadOk, PixelArea, PixelAreaStack};
use imask::{ImageDimension, ImaskSet, PipelineResult, Roi, SortedRanges};

use itertools::{Either, Itertools};
use log::{info, warn};

use super::{ImageListTaskItem, Storage};
use decode::{EXTENSIONS, decode};

mod decode;

/// Start of the mask files
const PREAMBLE: [u8; 5] = *b"annot";
/// Of the mask files written
const VERSION: u16 = 2;

#[derive(PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Kind {
    Mask,
    Image,
}

impl FromStr for Kind {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "masks" => Ok(Self::Mask),
            image if EXTENSIONS.contains(&image) => Ok(Self::Image),
            _ => Err(()),
        }
    }
}

pub struct FileStorage {
    base: String,
}
impl FileStorage {
    pub fn new(base: impl Into<String>) -> Self {
        Self { base: base.into() }
    }

    fn list_images_blocking(path: PathBuf) -> std::io::Result<Vec<ImageListTaskItem>> {
        Ok(visit_directory_files(path)
            .filter_map(|x| {
                let x = x.ok()?;
                let path = x.path();
                let kind = path
                    .extension()?
                    .to_str()
                    .and_then(|s| Kind::from_str(s).ok())?;
                // Files belong together if they only differ in the extension.
                // The directory is part of the key: the tree is scanned
                // recursively and the same name may exist in several folders.
                Some((path.with_extension(""), kind, path.to_str()?.into()))
            })
            .sorted_unstable()
            .chunk_by(|x| x.0.clone()) // Pitty...
            .into_iter()
            .filter_map(|(key, mut members)| {
                let name = || {
                    key.file_name()
                        .expect("exists_if_extension_exists")
                        .to_string_lossy()
                        .to_string()
                };
                let (_, kind, id) = members.next().expect("Needs one item to form a group");
                match (kind, members.next()) {
                    (Kind::Mask, None) => None,
                    (Kind::Mask, Some((_, Kind::Mask, _))) => {
                        unreachable!("Same directory and stem, so the same `.masks` file twice")
                    }
                    // Takeing any image is fine, ignore the rest
                    (Kind::Mask, Some((_, Kind::Image, id))) => Some(ImageListTaskItem {
                        id,
                        name: name(),
                        has_masks: true,
                    }),
                    (Kind::Image, _) => Some(ImageListTaskItem {
                        id,
                        name: name(),
                        has_masks: false,
                    }),
                }
            })
            .collect::<Vec<_>>())
    }
    fn get_image_path(&self) -> PathBuf {
        self.base.as_str().into()
    }

    fn get_mask_path(id: &ImageId) -> std::io::Result<PathBuf> {
        let file_path = std::path::Path::new(&**id);

        let filename = file_path
            .file_stem()
            .and_then(|x| x.to_str())
            .ok_or_else(|| std::io::Error::other("File has no filename"))?;
        let images_path = file_path
            .parent()
            .ok_or_else(|| std::io::Error::other("Base musten't be a root-dir"))?;

        Ok(images_path.join(format!("{filename}.masks")))
    }
}

impl Storage for FileStorage {
    // uri -> Display
    fn list_images(&self) -> BoxFuture<'static, std::io::Result<Vec<ImageListTaskItem>>> {
        let (tx, rx) = futures::channel::oneshot::channel();
        let image_path = self.get_image_path();

        let handle = std::thread::spawn(|| {
            let r = Self::list_images_blocking(image_path);
            tx.send(r)
        });
        async move {
            let r = rx.await.map_err(IoError::other).and_then(|a| a);
            handle
                .join()
                .expect("Listing thread does not panic")
                .expect("Channel cant be gone");
            r
        }
        .boxed()
    }

    fn load_image(&self, id: &ImageId) -> BoxFuture<'static, std::io::Result<ImageData>> {
        fn load_internal<TLen: Copy + NoUninit + AnyBitPattern + Default>(
            f: std::fs::File,
            image_width: NonZeroU32,
            image_height: NonZeroU32,
            file_version: u16,
        ) -> io::Result<Vec<PixelArea>>
        where
            u32: From<TLen>,
        {
            let mut f = brotli::Decompressor::new(f, 4096);
            let mut pixel_range_bytes = [0; 2];
            let mut all = Vec::new();
            let mut starts = Vec::<u32>::new();
            let mut lens = Vec::<TLen>::new();
            let image = Roi::from_dimensions(image_width, image_height);
            // Of the file, also the ones without pixels within the image
            let mut layer = 0usize;

            fn read_u32<T: Read>(mut r: T) -> io::Result<u32> {
                let mut buf = [0; 4];
                r.read_exact(&mut buf)?;
                Ok(u32::from_le_bytes(buf))
            }
            fn read_nz_u32<T: Read>(r: T, reason: &str) -> io::Result<NonZero<u32>> {
                let data = read_u32(r)?;
                NonZero::new(data).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, reason))
            }

            while f.read_exact(&mut pixel_range_bytes).is_ok() {
                let pixel_range_len = u16::from_le_bytes(pixel_range_bytes) as usize;
                if pixel_range_len == 0 {
                    continue;
                }
                let bounds = if file_version == 1 {
                    image
                } else {
                    let offset_x = read_u32(&mut f)?;
                    let offset_y = read_u32(&mut f)?;
                    let width = read_nz_u32(&mut f, "NonZero width")?;
                    let height = read_nz_u32(&mut f, "NonZero height")?;
                    let x_end = offset_x.checked_add(width.get()).ok_or(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "x + width overflows",
                    ))?;

                    let y_end = offset_y.checked_add(height.get()).ok_or(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "y + height overflows",
                    ))?;
                    Roi::new(offset_x..x_end, offset_y..y_end)
                };

                starts.resize(pixel_range_len, 0);
                lens.resize(pixel_range_len, Default::default());
                f.read_exact(bytemuck::cast_slice_mut(&mut starts))?;
                f.read_exact(bytemuck::cast_slice_mut(&mut lens))?;
                let pixels = layer_pixels(&starts, &lens, bounds, image).map_err(|e| {
                    io::Error::new(ErrorKind::InvalidData, format!("Layer {layer}: {e}"))
                })?;
                match pixels {
                    Some(pixels) => {
                        let color = imanot::random_color_from_seed(all.len() as u16);
                        all.push(PixelArea::from_ranges(pixels, color));
                    }
                    None => warn!("Layer {layer}: No pixels within the image, dropped"),
                }
                layer += 1;
            }

            Ok(all)
        }

        /// The pixels of a layer within the `image`, `None` if there are none.
        ///
        /// The ranges `start..start + len` are positions within `bounds`
        /// (`y * width + x`) as `SortedRanges::iter_roi` writes them: ordered
        /// and a range may continue in the next row. Pixels beyond the bounds
        /// or the image, e.g. of an image replaced by a smaller one, are
        /// clipped.
        fn layer_pixels<TLen: Copy>(
            starts: &[u32],
            lens: &[TLen],
            bounds: Roi<u32>,
            image: Roi<u32>,
        ) -> Result<Option<SortedRanges<u32>>, String>
        where
            u32: From<TLen>,
        {
            let ranges = starts.iter().zip(lens).map(|(&start, &len)| {
                let start = u64::from(start);
                start..start + u64::from(u32::from(len))
            });
            // Positions beyond the bounds continue in the rows below
            let end = ranges.clone().next_back().map_or(0, |last| last.end);
            let rows = end.div_ceil(u64::from(bounds.width().get()));
            let y_end = u32::try_from(u64::from(bounds.y.start) + rows)
                .map_err(|_| format!("Pixels up to {end} beyond the rows of 32 bits"))?
                .max(bounds.y.end);
            let covering = Roi::new(bounds.x.start..bounds.x.end, bounds.y.start..y_end);
            // Fails for empty, unordered or overlapping ranges
            let pixels = SortedRanges::try_from_ordered_iter(ranges.with_roi(covering))
                .map_err(|e| e.to_string())?;
            let Some(visible) = bounds.intersection(&image) else {
                return Ok(None);
            };
            // Usually the ranges lie within, they are returned as is then
            pixels
                .clip_inplace(visible)
                .allow_empty()
                .map_err(|e| e.to_string())
        }

        let id = id.clone();
        async move {
            let image_bytes = std::fs::read(&*id)?;
            let mask_path = Self::get_mask_path(&id)?;

            let image = ImageLoadOk::new(decode(&image_bytes)?);
            let (image_width, image_height) = image.original.dimensions();
            let masks = match std::fs::File::open(&mask_path) {
                Ok(mut f) => {
                    let mut preamble = [0; PREAMBLE.len()];
                    f.read_exact(&mut preamble)?;
                    if preamble != PREAMBLE {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            "Invalid preamble",
                        ));
                    }
                    let mut version_bytes = [0; 2];
                    f.read_exact(&mut version_bytes)?;
                    let file_version = u16::from_le_bytes(version_bytes);
                    match file_version {
                        1 => load_internal::<u16>(f, image_width, image_height, file_version),
                        2 => load_internal::<u32>(f, image_width, image_height, file_version),
                        x => Err(io::Error::new(
                            io::ErrorKind::Unsupported,
                            format!("Unsupported version {x}"),
                        )),
                    }
                    // Tells which file it is, e.g. to move it away
                    .map_err(|e| {
                        io::Error::new(e.kind(), format!("{}: {e}", mask_path.display()))
                    })?
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Default::default(),
                Err(e) => return Err(e),
            };
            Ok(ImageData::new(
                id,
                image,
                PixelAreaStack::from(masks),
                imanot::HistoryStrategy::Reset,
            ))
        }
        .boxed()
    }

    fn store_masks(
        &self,
        id: &ImageId,
        masks: &PixelAreaStack,
    ) -> BoxFuture<'static, io::Result<()>> {
        let path = Self::get_mask_path(id);
        let masks = masks.clone();
        async move {
            info!("Store at: {path:?}");
            let path = path?;
            if masks.is_empty() {
                match std::fs::remove_file(path) {
                    Ok(_) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e),
                }
            } else {
                let mut f = std::fs::File::create(path)?;
                f.write_all(&PREAMBLE)?;
                f.write_all(&VERSION.to_le_bytes())?;

                let mut f = brotli::CompressorWriter::new(f, 4096, 11, 22);
                for (_layer, sub) in masks.iter() {
                    if sub.range_len() > u16::MAX as usize {
                        return Err(std::io::Error::new(
                            ErrorKind::InvalidData,
                            format!(
                                "Version1 allows for MAX {} subgroups, got {}",
                                u16::MAX,
                                sub.range_len()
                            ),
                        ));
                    }
                    let sub_len = sub.range_len() as u16;

                    f.write_all(&sub_len.to_le_bytes())?;
                    let bounds = sub.pixels.roi();
                    f.write_all(&bounds.x.start.to_le_bytes())?;
                    f.write_all(&bounds.y.start.to_le_bytes())?;
                    f.write_all(&bounds.width().get().to_le_bytes())?;
                    f.write_all(&bounds.height().get().to_le_bytes())?;
                    for subgroup in sub.pixels.iter_roi::<Range<u32>>() {
                        f.write_all(&subgroup.start.to_le_bytes())?;
                    }
                    for subgroup in sub.pixels.iter_roi::<Range<u32>>() {
                        f.write_all(&subgroup.end.saturating_sub(subgroup.start).to_le_bytes())?;
                    }
                }

                f.flush()?;
            }
            Ok(())
        }
        .boxed()
    }
}

pub fn visit_directory_files(
    path: impl Into<PathBuf>,
) -> impl Iterator<Item = std::io::Result<DirEntry>> {
    type Entries = Box<dyn Iterator<Item = std::io::Result<DirEntry>>>;
    fn one_level(path: PathBuf) -> Either<std::iter::Once<std::io::Result<DirEntry>>, Entries> {
        let entries = match std::fs::read_dir(path) {
            Ok(entries) => entries,
            Err(e) => return Either::Left(std::iter::once(Err(e))),
        };
        Either::Right(Box::new(entries.flat_map(|entry| {
            match entry.and_then(|entry| Ok((entry.file_type()?.is_dir(), entry))) {
                Ok((true, dir)) => one_level(dir.path()),
                file => Either::Left(std::iter::once(file.map(|(_, entry)| entry))),
            }
        })))
    }
    one_level(path.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An image of 10x6 pixels in a new directory, the masks are next to it
    struct Annotated {
        _dir: tempfile::TempDir,
        id: ImageId,
        storage: FileStorage,
    }

    impl Annotated {
        fn new() -> io::Result<Self> {
            let dir = tempfile::tempdir()?;
            let image_path = dir.path().join("image.png");
            image::GrayImage::new(10, 6)
                .save(&image_path)
                .map_err(io::Error::other)?;
            Ok(Self {
                id: ImageId::from(image_path.to_str().expect("UTF-8")),
                storage: FileStorage::new(dir.path().to_str().expect("UTF-8")),
                _dir: dir,
            })
        }

        /// A mask file of `version` with `layers` written as is
        fn write_masks(&self, version: u16, layers: &[u8]) -> io::Result<()> {
            let mut file = std::fs::File::create(FileStorage::get_mask_path(&self.id)?)?;
            file.write_all(&PREAMBLE)?;
            file.write_all(&version.to_le_bytes())?;
            let mut file = brotli::CompressorWriter::new(file, 4096, 11, 22);
            file.write_all(layers)?;
            file.flush()
        }

        fn load(&self) -> io::Result<Vec<SortedRanges<u32>>> {
            let loaded = futures::executor::block_on(self.storage.load_image(&self.id))?;
            Ok(loaded
                .masks
                .iter()
                .map(|(_, area)| area.pixels.clone())
                .collect())
        }
    }

    /// Stores `masks` for an image of 10x6 pixels and loads them again
    fn round_trip(masks: Vec<SortedRanges<u32>>) -> io::Result<Vec<SortedRanges<u32>>> {
        let annotated = Annotated::new()?;
        let stack = PixelAreaStack::from(
            masks
                .into_iter()
                .map(|pixels| PixelArea::from_ranges(pixels, [255, 0, 0, 255]))
                .collect::<Vec<_>>(),
        );
        futures::executor::block_on(annotated.storage.store_masks(&annotated.id, &stack))?;
        annotated.load()
    }

    /// A layer of version 1: positions in the image, lengths of 16 bits
    fn layer_v1(ranges: &[(u32, u16)]) -> Vec<u8> {
        let mut bytes = (ranges.len() as u16).to_le_bytes().to_vec();
        bytes.extend(ranges.iter().flat_map(|(start, _)| start.to_le_bytes()));
        bytes.extend(ranges.iter().flat_map(|(_, len)| len.to_le_bytes()));
        bytes
    }

    /// A layer of version 2: the bounds `[x, y, width, height]`, positions
    /// within them, lengths of 32 bits
    fn layer_v2(bounds: [u32; 4], ranges: &[(u32, u32)]) -> Vec<u8> {
        let mut bytes = (ranges.len() as u16).to_le_bytes().to_vec();
        bytes.extend(bounds.iter().flat_map(|value| value.to_le_bytes()));
        bytes.extend(ranges.iter().flat_map(|(start, _)| start.to_le_bytes()));
        bytes.extend(ranges.iter().flat_map(|(_, len)| len.to_le_bytes()));
        bytes
    }

    /// The ranges are written ordered, other ones are invalid
    #[test]
    fn invalid_ranges_are_an_error_naming_the_file() -> io::Result<()> {
        let annotated = Annotated::new()?;
        for (ranges, reason) in [
            (&[(20, 3), (2, 4)][..], "Unordered"),
            (&[(2, 4), (4, 1)][..], "Overlapping"),
            (&[(3, 0)][..], "Empty"),
        ] {
            annotated.write_masks(1, &layer_v1(ranges))?;
            let error = annotated.load().expect_err(reason);
            assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{reason}");
            let message = error.to_string();
            assert!(message.contains("image.masks"), "{reason}: {message}");
            assert!(message.contains("Layer 0"), "{reason}: {message}");
        }
        Ok(())
    }

    #[test]
    fn pixels_beyond_the_bounds_of_their_layer_are_clipped() -> io::Result<()> {
        let annotated = Annotated::new()?;
        // Pixels 3..8 within bounds of 2x2 pixels, the rows 2 and 3 are beyond
        annotated.write_masks(2, &layer_v2([0, 0, 2, 2], &[(3, 5)]))?;
        let expected = SortedRanges::try_from_ordered_iter(
            std::iter::once(3u32..4).with_roi(Roi::new(0u32..2, 0..2)),
        )?;
        assert_eq!(annotated.load()?, [expected]);
        Ok(())
    }

    /// E.g. the masks of an image which was replaced by a smaller one
    #[test]
    fn masks_beyond_the_image_are_clipped() -> io::Result<()> {
        let annotated = Annotated::new()?;
        let layers = [
            // (9, 0), (9, 1) and (10, 1), one column beyond 10x6
            layer_v2([9, 0, 2, 2], &[(0, 1), (2, 2)]),
            // Entirely beyond, dropped
            layer_v2([10, 0, 2, 2], &[(0, 1)]),
            // Within the image, as is
            layer_v2([8, 4, 2, 2], &[(0, 1)]),
        ];
        annotated.write_masks(2, &layers.concat())?;
        let expected = [
            // (9, 0) and (9, 1) merge to a single range
            SortedRanges::try_from_ordered_iter(
                std::iter::once(0u32..2).with_roi(Roi::new(9u32..10, 0..2)),
            )?,
            SortedRanges::try_from_ordered_iter(
                std::iter::once(0u32..1).with_roi(Roi::new(8u32..10, 4..6)),
            )?,
        ];
        assert_eq!(annotated.load()?, expected);
        Ok(())
    }

    /// The ranges of a mask are stored within its bounds, where they may
    /// continue in the next row: a rectangle is a single range
    #[test]
    fn masks_with_ranges_over_several_rows_survive_a_round_trip() -> io::Result<()> {
        let rect: SortedRanges<u32> = Roi::new(2u16..5, 1..4).into();
        // 2..4 is the right pixel of the bounds in row 0 and the left in row 1
        let wrapping = SortedRanges::try_from_ordered_iter(
            [0u32..1, 2..4, 5..6].with_roi(Roi::new(4u32..7, 2..4)),
        )?;
        assert_eq!(rect.len(), 1, "One range over all rows");
        let masks = vec![rect, wrapping];
        assert_eq!(round_trip(masks.clone())?, masks);
        Ok(())
    }

    #[test]
    fn same_names_in_different_directories_are_listed_separately() {
        let dir = tempfile::tempdir().expect("Temp dir is created");
        let root = dir.path();
        for sub in ["a", "b"] {
            std::fs::create_dir(root.join(sub)).expect("Dir is created");
        }
        // The very same names twice, one of them with masks, plus masks without an image
        for file in [
            "a/foo.png",
            "a/foo.masks",
            "b/foo.png",
            "b/foo.masks",
            "b/lonely.masks",
            "a/bar.jpg",
            "readme.txt",
        ] {
            std::fs::write(root.join(file), b"").expect("File is written");
        }

        let mut items =
            FileStorage::list_images_blocking(root.to_path_buf()).expect("Listing works");
        items.sort_by(|x, y| x.id.cmp(&y.id));

        let listed: Vec<_> = items
            .iter()
            .map(|i| {
                let relative = std::path::Path::new(&*i.id)
                    .strip_prefix(root)
                    .expect("Below root");
                (relative.to_owned(), i.name.as_str(), i.has_masks)
            })
            .collect();
        assert_eq!(
            listed,
            [
                (PathBuf::from("a/bar.jpg"), "bar", false),
                (PathBuf::from("a/foo.png"), "foo", true),
                (PathBuf::from("b/foo.png"), "foo", true),
            ]
        );
    }
}
