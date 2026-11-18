//! Reading back what the image of a [`State`](crate::State) looks like:
//! drawn by its shader with its settings, without masks and tools.

use std::{
    future::Future,
    num::NonZeroU32,
    sync::{Arc, mpsc},
};

use futures::channel::oneshot;
use imbuf::Image;

use crate::LoadedImage;

/// Reads back the image of a [`State`](crate::State) as it is displayed:
/// drawn by its shader with its settings, but without masks and tools. E.g.
/// for a model which segments what the user sees. Tools get it with
/// [`Tool::display_changed`](crate::Tool::display_changed), apps with
/// [`State::display_reader`](crate::State::display_reader).
///
/// Clones are cheap and read the same display, from any thread.
#[derive(Clone)]
pub struct DisplayReader {
    /// To the frames of the [`State`](crate::State)
    requests: mpsc::Sender<Sender>,
    /// Of the [`State`](crate::State), to run a frame for each request
    ctx: egui::Context,
}

/// The requests of the [`DisplayReader`]s of a [`State`](crate::State),
/// answered by its frames. Once it's dropped, they fail.
pub(crate) struct DisplayRequests {
    receiver: mpsc::Receiver<Sender>,
    /// Requests dropped unanswered are sent back through it, see
    /// [`ReadbackRequest`]
    requeue: mpsc::Sender<Sender>,
}

/// To answer one read
type Sender = oneshot::Sender<Result<DisplayedImage, String>>;

/// A reader of the display drawn with `ctx`, and the requests it sends
pub(crate) fn display_channel(ctx: egui::Context) -> (DisplayReader, DisplayRequests) {
    let (sender, receiver) = mpsc::channel();
    let reader = DisplayReader {
        requests: sender.clone(),
        ctx,
    };
    let requests = DisplayRequests {
        receiver,
        requeue: sender,
    };
    (reader, requests)
}

/// Pixels a backend read back: RGBA8 as drawn onto transparent black, which
/// is what premultiplied colors show on black, rows from top to bottom
pub type DisplayPixels = Image<[u8; 4], 1>;

/// `rgba` (RGBA8, rows from the top, without padding) as [`DisplayPixels`].
/// Fails if its length doesn't match the size.
#[cfg_attr(
    not(any(feature = "glow", feature = "wgpu", test)),
    allow(dead_code, reason = "Only used by the backends")
)]
pub(crate) fn display_pixels(
    rgba: Vec<u8>,
    width: NonZeroU32,
    height: NonZeroU32,
) -> Result<DisplayPixels, String> {
    Image::new_vec_flat(rgba, width, height)
        .map_err(|e| format!("The image can't be read back: {e}"))
}

/// `padded` (RGBA8, rows from the top of `row_bytes` each, the bytes after
/// `width * 4` padding) without its padding, in one copy. Fails if it holds
/// fewer bytes than the sizes claim.
#[cfg_attr(
    not(any(feature = "wgpu", test)),
    allow(dead_code, reason = "Only used by the wgpu backend")
)]
pub(crate) fn unpadded(
    padded: &[u8],
    row_bytes: usize,
    width: NonZeroU32,
    height: NonZeroU32,
) -> Result<DisplayPixels, String> {
    let pixel_bytes = width.get() as usize * 4;
    let rows = height.get() as usize;
    if row_bytes < pixel_bytes || padded.len() < row_bytes * rows {
        return Err("The image can't be read back: too few pixels".to_owned());
    }
    let mut rgba = Vec::with_capacity(pixel_bytes * rows);
    for row in padded.chunks_exact(row_bytes).take(rows) {
        rgba.extend_from_slice(&row[..pixel_bytes]);
    }
    display_pixels(rgba, width, height)
}

/// The image of a [`State`](crate::State) as it is displayed, see
/// [`DisplayReader::read`]. Clones are cheap and share the pixels.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DisplayedImage {
    /// The image as loaded
    pub original: LoadedImage,
    /// What it looks like: of the size of `original`, unless that exceeds
    /// the largest texture of the GPU. Then it's scaled down, keeping the
    /// aspect ratio.
    pub pixels: Arc<DisplayPixels>,
}

impl DisplayedImage {
    /// The pixels as RGB (alpha left out), row by row from the top
    pub fn iter_rgb(&self) -> impl ExactSizeIterator<Item = [u8; 3]> + Clone + '_ {
        self.pixels.buffer().iter().map(|&[r, g, b, _]| [r, g, b])
    }
}

impl std::fmt::Debug for DisplayReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DisplayReader").finish_non_exhaustive()
    }
}

impl DisplayReader {
    /// What the shown image looks like, read back by the next frame (which
    /// is requested). Fails if no image is shown, no shader draws it, the
    /// GPU can't, or the [`State`](crate::State) is gone.
    pub fn read(&self) -> impl Future<Output = Result<DisplayedImage, String>> + Send + 'static {
        let (sender, receiver) = oneshot::channel();
        // Without the `State`, `sender` is dropped: `receiver` is canceled
        if self.requests.send(sender).is_ok() {
            self.ctx.request_repaint();
        }
        async move {
            receiver
                .await
                .unwrap_or_else(|_| Err("The display is gone".to_owned()))
        }
    }
}

impl DisplayRequests {
    /// The requests waiting for a frame, to read back `original` (as it
    /// looks by now). `None` if there are none.
    pub(crate) fn take(&self, original: &LoadedImage) -> Option<ReadbackRequest> {
        let senders: Vec<_> = self
            .receiver
            .try_iter()
            .filter(|sender| !sender.is_canceled())
            .collect();
        if senders.is_empty() {
            return None;
        }
        Some(ReadbackRequest {
            senders,
            original: original.clone(),
            requeue: self.requeue.clone(),
        })
    }

    /// Fails the requests waiting for a frame, e.g. as no image is shown
    pub(crate) fn fail_waiting(&self, message: &str) {
        for sender in self.receiver.try_iter() {
            let _ = sender.send(Err(message.to_owned()));
        }
    }
}

/// Requests to read back the image, fulfilled (or failed) by the backend. If
/// it drops them unanswered (e.g. as the image is out of sight), they wait for
/// the next frame again.
pub struct ReadbackRequest {
    senders: Vec<Sender>,
    original: LoadedImage,
    /// To the [`DisplayRequests`] they came from
    requeue: mpsc::Sender<Sender>,
}

impl ReadbackRequest {
    #[cfg(test)]
    pub(crate) fn original(&self) -> &LoadedImage {
        &self.original
    }

    /// Answers with `pixels`, shared by the readers
    #[cfg_attr(
        not(any(feature = "glow", feature = "wgpu", test)),
        allow(dead_code, reason = "Only used by the backends")
    )]
    pub(crate) fn fulfill(mut self, pixels: DisplayPixels) {
        let displayed = DisplayedImage {
            pixels: Arc::new(pixels),
            original: self.original.clone(),
        };
        for sender in std::mem::take(&mut self.senders) {
            let _ = sender.send(Ok(displayed.clone()));
        }
    }

    /// Answers with `pixels`, or with why they can't be read back
    #[cfg_attr(
        not(any(feature = "glow", feature = "wgpu", test)),
        allow(dead_code, reason = "Only used by the backends")
    )]
    pub(crate) fn answer(self, pixels: Result<DisplayPixels, String>) {
        match pixels {
            Ok(pixels) => self.fulfill(pixels),
            Err(e) => self.fail(e),
        }
    }

    /// Answers with why it can't be read back
    pub(crate) fn fail(mut self, message: impl Into<String>) {
        let message = message.into();
        for sender in std::mem::take(&mut self.senders) {
            let _ = sender.send(Err(message.clone()));
        }
    }
}

impl Drop for ReadbackRequest {
    fn drop(&mut self) {
        // Without requesting a frame: one is run whenever something changes,
        // e.g. the image comes into sight. Without the `State`, the senders
        // are dropped: the reads fail.
        for sender in std::mem::take(&mut self.senders) {
            let _ = self.requeue.send(sender);
        }
    }
}

/// The size an image of `width` x `height` pixels is read back at, into a
/// texture whose sides are at most `max_side`: its own, or scaled down
/// keeping the aspect ratio
#[cfg_attr(
    not(any(feature = "glow", feature = "wgpu")),
    allow(dead_code, reason = "Only used by the backends")
)]
pub(crate) fn readback_size(
    width: NonZeroU32,
    height: NonZeroU32,
    max_side: u32,
) -> (NonZeroU32, NonZeroU32) {
    let max_side = NonZeroU32::new(max_side).unwrap_or(NonZeroU32::MIN);
    let longest = width.max(height);
    if longest <= max_side {
        return (width, height);
    }
    let scale = |side: NonZeroU32| {
        let scaled = u64::from(side.get()) * u64::from(max_side.get()) / u64::from(longest.get());
        // At most `max_side`, at least one pixel
        NonZeroU32::new(scaled as u32).unwrap_or(NonZeroU32::MIN)
    };
    (scale(width), scale(height))
}

#[cfg(test)]
mod tests {
    use futures::FutureExt as _;

    use super::*;

    fn nz(value: u32) -> NonZeroU32 {
        NonZeroU32::new(value).expect("Not zero")
    }

    /// 2 x 3 pixels in rows of 12 bytes (4 of padding): pixel `i` (in memory
    /// order) is `[i, 10 + i, 20 + i]`
    fn padded() -> Vec<u8> {
        let mut rgba = Vec::new();
        for row in 0..3u8 {
            for x in 0..2u8 {
                let i = row * 2 + x;
                rgba.extend([i, 10 + i, 20 + i, 255]);
            }
            rgba.extend([0xAA; 4]);
        }
        rgba
    }

    fn image() -> LoadedImage {
        LoadedImage::new(Image::<u8, 1>::new_vec(vec![1, 2], nz(2), nz(1)).expect("Fits"))
    }

    fn channel() -> (DisplayReader, DisplayRequests) {
        display_channel(egui::Context::default())
    }

    #[test]
    fn reads_fail_once_the_display_is_gone() {
        let (reader, requests) = channel();
        let waiting = reader.read();
        let taken = reader.read();
        let request = requests.take(&image()).expect("Requested");
        let unsent = reader.read();
        drop(requests);
        // Dropped unanswered after the `State`
        drop(request);
        let late = reader.read();
        for read in [waiting, taken, unsent, late] {
            assert_eq!(
                read.now_or_never().map(|r| r.map(|_| ())),
                Some(Err("The display is gone".to_owned()))
            );
        }
    }

    #[test]
    fn requests_are_answered_by_the_next_frame() {
        let (reader, requests) = channel();
        let mut first = reader.read().boxed();
        let second = reader.read().boxed();
        assert!((&mut first).now_or_never().is_none());

        let request = requests.take(&image()).expect("Requested");
        assert!(requests.take(&image()).is_none(), "All taken");
        let pixels = display_pixels(vec![1, 2, 3, 255, 4, 5, 6, 255], nz(2), nz(1));
        request.fulfill(pixels.expect("Fits"));
        for read in [first, second] {
            let displayed = read.now_or_never().expect("Answered").expect("Read");
            let rgb: Vec<_> = displayed.iter_rgb().collect();
            assert_eq!(rgb, [[1, 2, 3], [4, 5, 6]]);
        }
    }

    #[test]
    fn padding_is_taken_off_the_rows() {
        let pixels = unpadded(&padded(), 12, nz(2), nz(3)).expect("Enough bytes");
        assert_eq!(pixels.dimensions(), (nz(2), nz(3)));
        let expected: Vec<[u8; 4]> = (0..6).map(|i| [i, 10 + i, 20 + i, 255]).collect();
        assert_eq!(pixels.buffer(), expected);
        // Rows of a buffer larger than needed are left out
        let mut larger = padded();
        larger.extend([0xBB; 12]);
        let pixels = unpadded(&larger, 12, nz(2), nz(3)).expect("Enough bytes");
        assert_eq!(pixels.buffer(), expected);
    }

    #[test]
    fn too_few_bytes_fail() {
        assert!(
            unpadded(&padded(), 12, nz(2), nz(4)).is_err(),
            "Rows missing"
        );
        assert!(
            unpadded(&padded(), 4, nz(2), nz(3)).is_err(),
            "Rows too short"
        );
        assert!(display_pixels(vec![0; 4], nz(1), nz(2)).is_err());
    }

    #[test]
    fn requests_fail_if_the_backend_read_too_few_pixels() {
        let (reader, requests) = channel();
        let read = reader.read();
        let request = requests.take(&image()).expect("Requested");
        request.answer(display_pixels(vec![0; 4], nz(1), nz(2)));
        assert!(matches!(read.now_or_never(), Some(Err(_))));
    }

    #[test]
    fn unanswered_requests_wait_for_the_next_frame() {
        let (reader, requests) = channel();
        let read = reader.read();
        drop(requests.take(&image()));
        let request = requests.take(&image()).expect("Waiting again");
        request.fail("No shader");
        assert_eq!(
            read.now_or_never().map(|r| r.map(|_| ())),
            Some(Err("No shader".to_owned()))
        );
    }

    #[test]
    fn requests_fail_without_an_image() {
        let (reader, requests) = channel();
        let read = reader.read();
        requests.fail_waiting("No image is shown");
        assert!(matches!(read.now_or_never(), Some(Err(_))));
    }

    #[test]
    fn large_images_are_scaled_down_keeping_the_aspect_ratio() {
        assert_eq!(readback_size(nz(100), nz(50), 8192), (nz(100), nz(50)));
        assert_eq!(
            readback_size(nz(16384), nz(4096), 8192),
            (nz(8192), nz(2048))
        );
        assert_eq!(readback_size(nz(20_000), nz(1), 8192), (nz(8192), nz(1)));
    }
}
