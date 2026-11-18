//! Drawing the image of a [`State`](crate::State) and its masks with the GPU
//! backend chosen for it: the image by the shader chosen for it, with the
//! uniforms its settings write, the masks right above it. Reading back the
//! image as displayed, see [`DisplayReader`].

use egui::{Rect, layers::ShapeIdx};

use crate::{
    ImageError, ImagePainter, ImageStateLoaded, LoadedImage,
    gpu::{
        DisplayReader, DisplayRequests, GpuBackend, GpuImage, GpuMasks, ImageDrawer, ImageShaders,
        MaskPainter, ShaderId, ShaderUniforms, TextureLayout, UniformBlock, display_channel,
    },
};

/// Draws the image of a [`State`](crate::State): by the shader chosen for it
/// (see [`State::shaders`](crate::State::shaders)), with the uniforms its
/// settings write (see
/// [`ShaderSettings::write_uniforms`](crate::gpu::ShaderSettings::write_uniforms)),
/// and its masks right above it.
pub(super) struct Drawing {
    /// Draws the image with the backend chosen in [`State::new`](crate::State::new)
    image: Box<dyn ImageDrawer>,
    /// Draws the masks with the same backend
    masks: Box<dyn MaskPainter>,
    /// The [`LoadedImage::id`] the last frame showed, and the shader drawing
    /// it with the hash of its uniforms (`None` if none draws it). `None`
    /// without an image.
    last_shown: Option<(u64, Option<(ShaderId, u64)>)>,
    /// Reads back the image drawn, see [`Drawing::display_reader`]
    display: DisplayReader,
    /// Of `display` and its clones, answered by reading back the image
    /// painted
    requests: DisplayRequests,
}

/// Where a frame draws the image and its masks: reserved before the tools
/// draw, so both are below whatever they draw. Filled once the tools ran, so
/// the masks show this very frame's hover and edits.
#[derive(Clone, Copy)]
pub(super) struct Slots {
    image: ShapeIdx,
    masks: ShapeIdx,
}

impl Slots {
    /// Reserved in `painter`, in the order they are drawn
    pub(super) fn reserve(painter: &egui::Painter) -> Self {
        Self {
            image: painter.add(egui::Shape::Noop),
            masks: painter.add(egui::Shape::Noop),
        }
    }
}

impl Drawing {
    /// Drawing with backend `B`, in the frames of `ctx`
    pub(super) fn new<B: GpuBackend>(ctx: &egui::Context) -> Self {
        let (display, requests) = display_channel(ctx.clone());
        Self {
            image: Box::new(GpuImage::<B>::new()),
            masks: Box::new(GpuMasks::<B>::new()),
            last_shown: None,
            display,
            requests,
        }
    }

    /// Reads back the image as it is displayed, see
    /// [`State::display_reader`](crate::State::display_reader)
    pub(super) fn display_reader(&self) -> &DisplayReader {
        &self.display
    }

    /// Fails if `image` can't be drawn: no shader of `shaders` supports it,
    /// or its pixels don't fit into a texture of egui's renderer in `ctx`.
    /// The first image of its kind chooses its shader.
    pub(super) fn check(
        image: &LoadedImage,
        shaders: &mut ImageShaders,
        ctx: &egui::Context,
    ) -> Result<(), ImageError> {
        if shaders.chosen(image).is_none() {
            return Err(ImageError::NoShader(image.describe()));
        }
        let max_side = ctx.input(|i| i.max_texture_side);
        let max_side = u32::try_from(max_side).unwrap_or(u32::MAX);
        TextureLayout::new(image, max_side).map(drop)
    }

    /// Told by the backend after the last frame: other shaders draw the
    /// images of those it couldn't compile
    pub(super) fn take_broken_shaders(&mut self, shaders: &mut ImageShaders) {
        for broken in self.image.take_broken_shaders() {
            shaders.set_broken(broken);
        }
    }

    /// Puts `loaded` into `slots` of `painter`: the image drawn by the shader
    /// of `shaders` chosen for it, with the uniforms its settings write, and
    /// its masks. Reads the image back for the readers waiting. Whether the
    /// display changed.
    pub(super) fn paint(
        &mut self,
        painter: &ImagePainter,
        slots: Slots,
        loaded: &ImageStateLoaded,
        shaders: &mut ImageShaders,
    ) -> bool {
        let changed = self.paint_image(
            painter.painter(),
            slots.image,
            painter.image_rect(),
            &loaded.image.original,
            shaders,
        );
        self.masks.paint(
            painter.painter(),
            slots.masks,
            painter.image_rect(),
            &loaded.masks,
        );
        changed
    }

    /// Whether the display changed, see [`Drawing::paint`]
    fn paint_image(
        &mut self,
        painter: &egui::Painter,
        slot: ShapeIdx,
        image_rect: Rect,
        image: &LoadedImage,
        shaders: &mut ImageShaders,
    ) -> bool {
        // Chosen when the image was installed, unless shaders were changed
        // since. `None` if those drawing it turned out broken.
        let drawing = shaders.settings(image).map(|(shader, settings)| {
            let mut uniforms = ShaderUniforms::default();
            settings.write_uniforms(&mut uniforms);
            (shader, UniformBlock::new(uniforms.as_bytes()))
        });
        let uniforms = drawing
            .as_ref()
            .map(|(shader, block)| (shader.id(), block.hash()));
        let changed =
            self.last_shown.replace((image.id(), uniforms)) != Some((image.id(), uniforms));
        self.image.paint(
            painter,
            slot,
            image_rect,
            image,
            drawing.as_ref().map(|(shader, block)| (*shader, block)),
            self.requests.take(image),
        );
        changed
    }

    /// Frees the GPU memory of the image (on top of what `painter` painted,
    /// e.g. the old image): no image is shown. Fails the readers waiting.
    /// Whether that changed the display.
    pub(super) fn release(&mut self, painter: &egui::Painter) -> bool {
        self.image.release(painter);
        self.requests.fail_waiting("No image is shown");
        self.last_shown.take().is_some()
    }

    /// Whether it holds what the backend keeps on the GPU for the image
    #[cfg(test)]
    pub(super) fn holds_buffer(&self) -> bool {
        self.image.holds_buffer()
    }
}

#[cfg(test)]
mod tests {
    //! Drawing through [`State::ui`], with the headless backend

    use std::{
        num::NonZeroU32,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use imask::SortedRanges;

    use crate::{
        DynamicImage, HistoryStrategy, Image, ImageData, ImageId, ImageLoadOk, ImageState,
        MaskDefaultActions, PanTool, PixelAreaStack, State, Tool, ToolContext, Tools,
        gpu::{GrayShader, ImageShader, Shader, ShaderCode},
        state::tests::{Harness, drawn, gray, image, too_large},
    };

    /// Draws what [`GrayShader`] draws
    struct OtherGray;

    impl ImageShader for OtherGray {
        fn name(&self) -> &str {
            "Other gray"
        }
        fn supports(&self, image: &DynamicImage) -> bool {
            GrayShader.supports(image)
        }
        fn code(&self) -> ShaderCode {
            ShaderCode::default()
        }
    }

    #[test]
    fn an_image_exceeding_the_texture_limit_errors_without_touching_the_tools() {
        let mut h = Harness::new();
        h.show("a");

        h.state.set_image(too_large("large"));
        h.frame();

        assert!(matches!(h.state.image_state, ImageState::Error(_)));
        assert_eq!(h.installs(), 1);
    }

    #[test]
    fn images_wider_than_a_texture_are_shown_as_their_pixels_fit_into_one() {
        let mut h = Harness::new();
        h.state
            .set_image(image("wide", 1 << 20, HistoryStrategy::Reset));
        h.frame();

        assert_eq!(h.shown_id().as_deref(), Some("wide"));
    }

    #[test]
    fn an_image_no_shader_draws_is_an_error() {
        let mut h = Harness::new();
        h.show("a");
        let planar = Image::<u8, 3>::new_vec(vec![1, 2, 3], NonZeroU32::MIN, NonZeroU32::MIN)
            .expect("Buffer matches dimensions");
        h.state.set_image(ImageData::new(
            ImageId::from("planar"),
            ImageLoadOk::new(planar),
            PixelAreaStack::default(),
            HistoryStrategy::Reset,
        ));
        h.frame();

        let ImageState::Error(e) = &h.state.image_state else {
            panic!("No shader draws planar images");
        };
        assert_eq!(e, "No shader draws images of u8, u8, u8");
        assert_eq!(h.installs(), 1);
    }

    #[test]
    fn the_shader_chosen_for_an_image_draws_the_next_alike_image_whatever_came_between() {
        let ctx = egui::Context::default();
        let mut state = State::new::<crate::gpu::Headless>(&ctx, Tools::default());
        let other = state.shaders.add(Shader::new(OtherGray));
        let show = |state: &mut State, image: ImageData| {
            state.set_image(image);
            drawn(&ctx, state);
            drawn(&ctx, state)
        };

        assert_eq!(show(&mut state, gray("a", vec![1, 2])), ["image:Gray"]);
        let ImageState::Loaded(shown) = &state.image_state else {
            panic!("Gray is shown");
        };
        let shown = shown.image.original.clone();
        assert!(state.shaders.choose(&shown, other));
        assert_eq!(drawn(&ctx, &mut state), ["image:Other gray"]);
        assert_eq!(
            show(&mut state, image("b", 2, HistoryStrategy::Reset)),
            ["image:RGB"]
        );
        assert_eq!(
            show(&mut state, gray("c", vec![3, 4])),
            ["image:Other gray"]
        );
    }

    #[test]
    fn the_gpu_holds_no_image_while_none_is_shown() {
        let ctx = egui::Context::default();
        let mut state = State::new::<crate::gpu::Headless>(&ctx, Tools::default());
        state.set_image(gray("a", vec![1, 2]));
        drawn(&ctx, &mut state);
        drawn(&ctx, &mut state);
        assert!(state.drawing.holds_buffer());

        state.set_image(too_large("large"));
        drawn(&ctx, &mut state);
        assert!(matches!(state.image_state, ImageState::Error(_)));
        assert!(!state.drawing.holds_buffer());
    }

    /// Counts [`Tool::display_changed`]
    struct DisplayTool(Arc<AtomicUsize>);

    impl Tool for DisplayTool {
        fn handle_interaction(&mut self, _ctx: ToolContext) {}
        fn display_changed(&mut self, _display: &crate::gpu::DisplayReader) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn tools_are_told_about_every_change_of_the_display() {
        use crate::gpu::LimitSettings;

        let ctx = egui::Context::default();
        let changes = Arc::new(AtomicUsize::new(0));
        let tools = Tools::new(
            Box::new(DisplayTool(changes.clone())),
            Box::new(DisplayTool(changes.clone())),
        );
        let mut state = State::new::<crate::gpu::Headless>(&ctx, tools);
        let count = || changes.load(Ordering::SeqCst);

        state.set_image(gray("a", vec![1, 2]));
        drawn(&ctx, &mut state);
        drawn(&ctx, &mut state);
        assert_eq!(count(), 2, "Both tools, by the frame showing the image");
        drawn(&ctx, &mut state);
        assert_eq!(count(), 2, "Nothing changed");

        let ImageState::Loaded(shown) = &state.image_state else {
            panic!("Gray is shown");
        };
        let shown = shown.image.original.clone();
        let (_, settings) = state.shaders.settings(&shown).expect("Drawn");
        let settings = (settings as &mut dyn std::any::Any)
            .downcast_mut::<LimitSettings>()
            .expect("Of the gray shader");
        settings.limits = crate::Limits::Explicit(crate::ValueRange {
            low: 0.0,
            high: 10.0,
        });
        drawn(&ctx, &mut state);
        assert_eq!(count(), 4, "Other limits");

        state.set_image(too_large("large"));
        drawn(&ctx, &mut state);
        assert_eq!(count(), 6, "No image");
    }

    #[test]
    fn tools_set_while_an_image_is_shown_are_told_by_the_next_frame() {
        let ctx = egui::Context::default();
        let mut state = State::new::<crate::gpu::Headless>(&ctx, Tools::default());
        let changes = Arc::new(AtomicUsize::new(0));
        let count = || changes.load(Ordering::SeqCst);
        let tool = || Box::new(DisplayTool(changes.clone()));

        state.tools.primary().set(tool(), None);
        drawn(&ctx, &mut state);
        assert_eq!(count(), 0, "No image shown");

        state.set_image(gray("a", vec![1, 2]));
        drawn(&ctx, &mut state);
        drawn(&ctx, &mut state);
        assert_eq!(count(), 1, "By the frame showing the first image");

        let ImageState::Loaded(shown) = &state.image_state else {
            panic!("Gray is shown");
        };
        let shown = shown.image.clone();
        state.tools.secondary().set(tool(), Some(&shown));
        assert_eq!(count(), 1, "Not before the next frame");
        drawn(&ctx, &mut state);
        assert_eq!(count(), 2, "The new tool only");
        drawn(&ctx, &mut state);
        assert_eq!(count(), 2, "Once");
    }

    #[test]
    fn the_display_is_read_back_by_the_next_frame() {
        use futures::FutureExt as _;

        let ctx = egui::Context::default();
        let mut state = State::new::<crate::gpu::Headless>(&ctx, Tools::default());
        let read = state.display_reader().read();
        drawn(&ctx, &mut state);
        assert!(
            matches!(read.now_or_never(), Some(Err(_))),
            "No image is shown"
        );

        state.set_image(gray("a", vec![1, 2]));
        drawn(&ctx, &mut state);
        drawn(&ctx, &mut state);
        let mut read = state.display_reader().read().boxed();
        assert!((&mut read).now_or_never().is_none(), "Waits for a frame");
        let drawn = drawn(&ctx, &mut state);
        assert!(drawn.contains(&"readback".to_owned()), "{drawn:?}");
        let displayed = read.now_or_never().expect("Read").expect("Shown");
        assert_eq!(
            displayed.iter_rgb().collect::<Vec<_>>(),
            [[0; 3]; 2],
            "Of the headless backend"
        );
    }

    /// Adds a mask layer in the first frame it runs and always draws an overlay
    struct EditTool {
        edited: bool,
    }

    impl Tool for EditTool {
        fn handle_interaction(&mut self, ctx: ToolContext) {
            if !self.edited {
                self.edited = true;
                ctx.image
                    .masks
                    .add(SortedRanges::from(imask::Span::new(0..5, 0)));
            }
            ctx.painter
                .painter()
                .circle_filled(Harness::CENTER, 3.0, egui::Color32::RED);
        }
    }

    #[test]
    fn masks_are_drawn_between_image_and_tools_including_the_frames_edits() {
        let ctx = egui::Context::default();
        let tool = EditTool { edited: false };
        let mut state = State::new::<crate::gpu::Headless>(
            &ctx,
            Tools::new(Box::new(tool), Box::new(PanTool::default())),
        );
        state.set_image(image("a", 10, HistoryStrategy::Reset));
        assert_eq!(
            drawn(&ctx, &mut state),
            [] as [&str; 0],
            "Image is installed after the frame"
        );
        assert_eq!(drawn(&ctx, &mut state), ["image:RGB", "masks", "tool"]);
    }
}
