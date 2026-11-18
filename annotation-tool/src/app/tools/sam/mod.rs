use imanot::{
    ImageLoadOk, MaskActionBuilder, RectSelection, Tool, ToolContext, gpu::DisplayReader,
};
use imask::{ImaskSet, SortedRanges};

use debounced::Debounced;
use inference::{InferenceError, SamEmbeddings};

mod debounced;
mod inference;
mod native_ort;

pub use native_ort::SamSession;

/// Segments what the user sees: the image as displayed (by its shader with
/// its settings, without masks), encoded whenever that changes
pub struct SamTool {
    session: SamSession,
    /// Repainted once an encoding is done, to decode a selection waiting
    ctx: egui::Context,
    /// Encodes the display, started by the first one
    encoder: Option<Debounced<Encoded>>,
    rect_selection: RectSelection,
    // If selection starts, before embeddings are ready
    last_pos: Option<[[usize; 2]; 2]>,
}

/// The embeddings of a displayed image
struct Encoded {
    /// [`LoadedImage::id`](imanot::LoadedImage::id) of the image
    image: u64,
    embeddings: SamEmbeddings,
}

impl SamTool {
    /// Segmenting with `session`, in the frames of `ctx`
    pub fn new(session: SamSession, ctx: egui::Context) -> Self {
        Self {
            session,
            ctx,
            encoder: None,
            rect_selection: RectSelection::default(),
            last_pos: None,
        }
    }
}

/// Reads back the display and encodes it, `None` if either fails (logged)
fn encode(session: &SamSession, display: &DisplayReader) -> Option<Encoded> {
    let displayed = futures::executor::block_on(display.read())
        .inspect_err(|e| log::warn!("SAM can't read the display: {e}"))
        .ok()?;
    let (width, height) = displayed.pixels.dimensions();
    if (width, height) != displayed.original.dimensions() {
        log::warn!("SAM can't encode images larger than the largest texture of the GPU");
        return None;
    }
    // A copy of the full image, as the resizing for the encoder needs one: in
    // one allocation, straight from what the GPU read back
    let rgb: Vec<[u8; 3]> = displayed.iter_rgb().collect();
    let rgb = image::RgbImage::from_raw(width.get(), height.get(), rgb.into_flattened())?;
    let image = displayed.original.id();
    let start = std::time::Instant::now();
    let encoded = session
        .encode(rgb)
        .inspect_err(|e| log::warn!("SAM can't encode the display: {e}"))
        .ok()
        .map(|embeddings| Encoded { image, embeddings });
    log::debug!("SAM encoded image {image} in {:?}", start.elapsed());
    encoded
}

impl Tool for SamTool {
    fn update_image(&mut self, _image: &ImageLoadOk) {
        self.last_pos = None;
    }

    /// Encodes the display once the running encoding (if any) is done: while
    /// a limit is dragged, the display changes every frame
    fn display_changed(&mut self, display: &DisplayReader) {
        let (session, ctx) = (&self.session, &self.ctx);
        self.encoder
            .get_or_insert_with(|| {
                let (session, display, ctx) = (session.clone(), display.clone(), ctx.clone());
                Debounced::start("SAM encoder", ctx, move || encode(&session, &display))
            })
            .request();
    }

    fn handle_interaction(&mut self, mut ctx: ToolContext) {
        if let Some(rect_result) = self.rect_selection.drag_finished(&mut ctx) {
            self.last_pos = Some(rect_result.bounds());
        }
        let (Some([[top_x, top_y], [bottom_x, bottom_y]]), Some(encoder)) =
            (self.last_pos, &self.encoder)
        else {
            return;
        };
        // Otherwise decoded by the frame the encoder repaints once it's done
        let image = ctx.image.image.original.id();
        // Of the shown image, though possibly of former settings (e.g. limits)
        let decoded = encoder.latest(|encoded| {
            (encoded.image == image).then(|| {
                self.session.decode_prompt(
                    top_x as f32,
                    top_y as f32,
                    bottom_x as f32,
                    bottom_y as f32,
                    &encoded.embeddings,
                )
            })
        });
        let Some(Some(decoded)) = decoded else {
            // Not encoded yet
            return;
        };
        self.last_pos = None;
        let new_mask = match decoded {
            Ok(new_mask) => new_mask,
            Err(e) => {
                log::error!("SAM can't decode the selection: {e}");
                return;
            }
        };
        let (width, height) = ctx.image.image.original.dimensions();
        let new_mask = new_mask.with_bounds(width, height);
        if let Ok(ranges) = SortedRanges::try_from_ordered_iter(new_mask) {
            ctx.image.masks.keep_overlapping(false).add(ranges);
        }
    }
}
