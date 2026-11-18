use std::io;

use futures::future::BoxFuture;
use imanot::{ImageData, ImageId, PixelAreaStack};

use crate::ImageListTaskItem;

#[cfg(not(target_arch = "wasm32"))]
pub mod file;
pub mod in_memory;

pub trait Storage {
    fn list_images(&self) -> BoxFuture<'static, std::io::Result<Vec<ImageListTaskItem>>>;
    fn load_image(&self, id: &ImageId) -> BoxFuture<'static, std::io::Result<ImageData>>;
    fn store_masks(
        &self,
        id: &ImageId,
        masks: &PixelAreaStack,
    ) -> BoxFuture<'static, io::Result<()>>;
}
