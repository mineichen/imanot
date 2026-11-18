use std::num::NonZeroU32;

use crate::{History, HistoryStrategy, ImageId, ImageLoadOk, MaskImage, PixelAreaStack};

pub enum ImageState {
    NotLoaded,
    Loaded(ImageStateLoaded),
    Error(String),
}

pub struct ImageStateLoaded {
    pub id: ImageId,
    /// As the loader handed it over. Its `original` is drawn by the shader
    /// chosen for its format, see [`ImageShaders`](crate::gpu::ImageShaders)
    pub image: ImageLoadOk,
    pub masks: MaskImage,
}

impl ImageStateLoaded {
    /// Images are loaded by [`State::set_image`](crate::State::set_image),
    /// which checks whether the GPU can hold them and a shader draws them.
    pub(crate) fn new(id: ImageId, image: ImageLoadOk, masks: PixelAreaStack) -> Self {
        let (width, height) = image.original.dimensions();
        Self {
            id,
            image,
            masks: MaskImage::new(
                [width.get() as usize, height.get() as usize],
                masks,
                History::default(),
            ),
        }
    }

    /// Replaces the displayed image by `image`, which the GPU can hold.
    ///
    /// This is where the mask policy for an incoming image lives:
    /// [`HistoryStrategy::Keep`] retains masks and history, but only while the
    /// image dimensions match, because the masks are bound to them.
    pub(crate) fn replace(
        &mut self,
        id: ImageId,
        image: ImageLoadOk,
        masks: PixelAreaStack,
        history_strategy: HistoryStrategy,
    ) {
        let (width, height) = image.original.dimensions();
        let size = [width.get() as usize, height.get() as usize];
        self.id = id;
        self.image = image;
        match history_strategy {
            HistoryStrategy::Keep if self.masks.size() == size => {
                self.masks.replace_base_layers(masks);
            }
            HistoryStrategy::Keep | HistoryStrategy::Reset => {
                self.masks = MaskImage::new(size, masks, History::default());
            }
        }
    }
}

/// Why an image can't be shown
#[derive(Debug, thiserror::Error)]
pub(crate) enum ImageError {
    /// The GPU can't hold it: its pixels are stored as they are, four
    /// elements per texel of a texture of at most `max_texture_side`² texels.
    /// `channels` of [`LoadedImage::describe`](crate::LoadedImage::describe).
    #[error(
        "Image too large: {width}x{height} pixels of {channels} exceed a texture of {max_texture_side}x{max_texture_side}"
    )]
    TooLarge {
        width: NonZeroU32,
        height: NonZeroU32,
        channels: String,
        max_texture_side: u32,
    },
    /// Of [`LoadedImage::describe`](crate::LoadedImage::describe)
    #[error("No shader draws images of {0}")]
    NoShader(String),
    #[error("The GPU stores images of at most 4 channels, not {0}")]
    TooManyChannels(usize),
    #[error("The GPU only stores elements of 8, 16 or 32 bits, not {0}")]
    ElementBits(usize),
}
