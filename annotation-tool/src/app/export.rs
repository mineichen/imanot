//! Exporting the image as it is displayed (by its shader with its settings,
//! without masks) as PNG: saved where a dialog asks for natively, downloaded
//! by the web app. Encoded straight from what the GPU read back: the PNG is
//! the only other buffer of the size of the image.

use std::{
    io::{self, BufWriter, Write as _},
    num::NonZeroU32,
    sync::Arc,
    task::{Context, Poll, Wake, Waker},
};

use futures::future::LocalBoxFuture;
use imanot::{
    ImageState,
    gpu::{DisplayPixels, DisplayedImage},
};

/// The name of exports whose source has none, see [`file_name`]
const FALLBACK_NAME: &str = "export.png";

#[cfg(not(target_arch = "wasm32"))]
const HOVER: &str = "Save the image as displayed, as PNG";
#[cfg(target_arch = "wasm32")]
const HOVER: &str = "Download the image as displayed, as PNG";

/// A button exporting the displayed image
#[derive(Default)]
pub(super) struct Exporter {
    /// The export asked for: reading back the display, encoding and saving it
    export: Option<LocalBoxFuture<'static, Result<(), String>>>,
    /// Of the last export
    error: Option<String>,
}

impl Exporter {
    /// The button, exporting the image `state` displays
    pub(super) fn ui(&mut self, ui: &mut egui::Ui, state: &imanot::State) {
        let button = ui
            .add_enabled(self.export.is_none(), egui::Button::new("Export"))
            .on_hover_text(HOVER);
        if button.clicked() {
            self.error = None;
            let name = match &state.image_state {
                ImageState::Loaded(loaded) => file_name(&loaded.id),
                _ => FALLBACK_NAME.to_owned(),
            };
            self.export = Some(Box::pin(export(state.display_reader().read(), name)));
        }
        if let Some(export) = &mut self.export {
            // No frames while it waits, e.g. for the dialog
            let waker = Waker::from(Arc::new(Repaint(ui.ctx().clone())));
            match export.as_mut().poll(&mut Context::from_waker(&waker)) {
                Poll::Pending => {
                    ui.spinner();
                }
                Poll::Ready(exported) => {
                    self.export = None;
                    self.error = exported.err();
                }
            }
        }
        if let Some(error) = &self.error {
            ui.colored_label(ui.visuals().error_fg_color, error);
        }
    }
}

/// Wakes an export by a frame, which polls it
struct Repaint(egui::Context);

impl Wake for Repaint {
    fn wake(self: Arc<Self>) {
        self.0.request_repaint();
    }
}

/// The name exporting the image `id` suggests: its file name (of a path or
/// URL) as PNG, e.g. `a.png` for `scans/a.tiff`
fn file_name(id: &str) -> String {
    let path = if id.contains("://") {
        // Without query or fragment
        id.split(['?', '#']).next().unwrap_or(id)
    } else {
        id
    };
    let name = path.rsplit(['/', '\\']).next().unwrap_or(path);
    let stem = name.rsplit_once('.').map_or(name, |(stem, _)| stem);
    if stem.is_empty() {
        FALLBACK_NAME.to_owned()
    } else {
        format!("{stem}.png")
    }
}

/// Encodes the image as `reading` reads it back, and saves it as `name`
async fn export(
    reading: impl Future<Output = Result<DisplayedImage, String>>,
    name: String,
) -> Result<(), String> {
    let displayed = reading.await?;
    let png = to_png(&displayed.pixels)?;
    // Before the PNG is saved
    drop(displayed);
    save(png, &name).await
}

/// Writes `png` where the user picks, suggesting `name`. Cancelling isn't an
/// error.
#[cfg(not(target_arch = "wasm32"))]
async fn save(png: Vec<u8>, name: &str) -> Result<(), String> {
    let Some(file) = rfd::AsyncFileDialog::new()
        .set_title("Export")
        .set_file_name(name)
        .add_filter("PNG", &["png"])
        .save_file()
        .await
    else {
        return Ok(());
    };
    let path = file.path().to_owned();
    // Off the UI thread. Not by `FileHandle::write`, which copies the PNG.
    let (sender, receiver) = futures::channel::oneshot::channel();
    std::thread::spawn(move || {
        let written = std::fs::write(&path, png)
            .map_err(|e| format!("The image can't be saved to {}: {e}", path.display()));
        // Unless the app quit
        let _ = sender.send(written);
    });
    receiver
        .await
        .unwrap_or_else(|_| Err("The image wasn't saved".to_owned()))
}

/// Lets the browser download `png` as `name`, right away
#[cfg(target_arch = "wasm32")]
#[expect(
    clippy::needless_pass_by_value,
    reason = "Like the native `save`, which moves it to a thread"
)]
fn save(png: Vec<u8>, name: &str) -> std::future::Ready<Result<(), String>> {
    std::future::ready(download(name, &png))
}

/// `pixels` as PNG of RGB8
fn to_png(pixels: &DisplayPixels) -> Result<Vec<u8>, String> {
    let rgb = pixels.buffer().iter().map(|&[r, g, b, _]| [r, g, b]);
    encode(pixels.dimensions(), rgb).map_err(|e| format!("The image can't be exported: {e}"))
}

/// Streams `pixels`, row by row from the top, into the encoder
fn encode(
    (width, height): (NonZeroU32, NonZeroU32),
    mut pixels: impl Iterator<Item = [u8; 3]>,
) -> io::Result<Vec<u8>> {
    let mut file = Vec::new();
    let mut encoder = png::Encoder::new(&mut file, width.get(), height.get());
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    let mut stream = writer.stream_writer()?;
    // To the encoder in chunks, not pixel by pixel
    let mut chunks = BufWriter::with_capacity(64 * 1024, &mut stream);
    pixels.try_for_each(|pixel| chunks.write_all(&pixel))?;
    chunks.flush()?;
    drop(chunks);
    stream.finish()?;
    // The end of the file
    writer.finish()?;
    Ok(file)
}

/// Lets the browser download `png` as `name`
#[cfg(target_arch = "wasm32")]
fn download(name: &str, png: &[u8]) -> Result<(), String> {
    use eframe::wasm_bindgen::{JsCast as _, JsValue, closure::Closure};

    let failed = |e: JsValue| format!("The image can't be downloaded: {e:?}");
    let window = web_sys::window().ok_or("No window")?;
    let document = window.document().ok_or("No document")?;
    // SAFETY: Nothing allocates in Rust before the blob copied the bytes,
    // which would invalidate the view into the memory of the module
    let bytes = unsafe { js_sys::Uint8Array::view(png) };
    let options = web_sys::BlobPropertyBag::new();
    options.set_type("image/png");
    let blob = web_sys::Blob::new_with_u8_array_sequence_and_options(
        &js_sys::Array::of1(&bytes),
        &options,
    )
    .map_err(failed)?;
    let url = web_sys::Url::create_object_url_with_blob(&blob).map_err(failed)?;
    let anchor = document
        .create_element("a")
        .map_err(failed)?
        .dyn_into::<web_sys::HtmlAnchorElement>()
        .map_err(|_| "No link element".to_owned())?;
    anchor.set_href(&url);
    anchor.set_download(name);
    anchor.click();
    // Not right away, the browser may not have started the download yet.
    // Until then the blob holds a copy of the PNG.
    let revoke = Closure::once_into_js(move || {
        let _ = web_sys::Url::revoke_object_url(&url);
    });
    window
        .set_timeout_with_callback_and_timeout_and_arguments_0(revoke.unchecked_ref(), 60_000)
        .map_err(failed)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exports_are_named_after_their_source() {
        for (id, name) in [
            ("scans/a.tiff", "a.png"),
            (r"C:\scans\a.b.jpg", "a.b.png"),
            ("chessboard", "chessboard.png"),
            ("a.png", "a.png"),
            ("https://host/x/a.jpg?size=2#top", "a.png"),
            ("dir/a#1.tiff", "a#1.png"),
            ("", FALLBACK_NAME),
            ("dir/", FALLBACK_NAME),
        ] {
            assert_eq!(file_name(id), name, "{id}");
        }
    }

    #[test]
    fn pngs_hold_the_pixels_from_the_top() {
        // 2x2 pixels `[row, column, 7]`
        let mut rgba = Vec::new();
        for row in 0..2u8 {
            for column in 0..2u8 {
                rgba.push([row, column, 7, 255]);
            }
        }
        let two = NonZeroU32::new(2).expect("Two");
        let pixels = DisplayPixels::new_vec(rgba, two, two).expect("Fits");
        let png = to_png(&pixels).expect("Encoded");
        let decoded = image::load_from_memory(&png).expect("A PNG").into_rgb8();
        assert_eq!(decoded.dimensions(), (2, 2));
        assert_eq!(decoded.into_raw(), [0, 0, 7, 0, 1, 7, 1, 0, 7, 1, 1, 7]);
    }
}
