use std::io;

use crate::storage::Storage;
use egui::{self, InnerResponse, UiBuilder};
use imanot::{
    AsyncRefTask, AsyncTask, ImageData, ImageState, ImageViewerInteraction, State, Tools,
    gpu::{ImageShaders, Shader},
};

use image_selector::ImageSelector;
use rainbow::RainbowShader;
use tools::ToolRegistry;

mod config;
mod export;
mod image_selector;
mod mask_generator;
mod menu;
#[cfg(not(target_arch = "wasm32"))]
mod native;
mod rainbow;
mod tools;
#[cfg(target_arch = "wasm32")]
mod web;

pub(crate) use config::Config;
pub(crate) use mask_generator::MaskGenerator;
#[cfg(not(target_arch = "wasm32"))]
pub use native::run_native;
#[cfg(target_arch = "wasm32")]
pub use web::run_web;

type ImageLoadTask = AsyncTask<io::Result<ImageData>>;

#[cfg(not(any(feature = "glow", feature = "wgpu")))]
compile_error!("Enable a renderer: the `glow` or `wgpu` feature");

/// A state drawing with the renderer eframe picked.
fn new_state(cc: &eframe::CreationContext<'_>, tools: Tools) -> State {
    #[cfg(feature = "glow")]
    if cc.gl.is_some() {
        return State::new::<imanot::gpu::Glow>(&cc.egui_ctx, tools);
    }
    #[cfg(feature = "wgpu")]
    if let Some(render_state) = &cc.wgpu_render_state {
        // Has to match eframe's configuration of egui's renderer. The app
        // keeps eframe's defaults: no multisampling, no depth buffer.
        imanot::gpu::Wgpu::register(render_state, &eframe::egui_wgpu::RendererOptions::default());
        return State::new::<imanot::gpu::Wgpu>(&cc.egui_ctx, tools);
    }
    unreachable!("eframe renders with glow or wgpu")
}

pub(crate) struct ImageViewerApp {
    storage: Box<dyn Storage>,
    selector: ImageSelector,
    /// Image selected by the user, handed to `state` as soon as it is loaded
    image_loader: Option<ImageLoadTask>,
    state: State,
    tool_registry: ToolRegistry,
    save_job: AsyncRefTask<Result<(), String>>,
    mask_generator: MaskGenerator,
    exporter: export::Exporter,
}
impl ImageViewerApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        storage: Box<dyn Storage>,
        tool_registry: ToolRegistry,
        mask_generator: MaskGenerator,
    ) -> Self {
        let url_loader = Some(AsyncTask::new(storage.list_images()));
        let mut state = new_state(
            cc,
            Tools::new(tool_registry.new_primary(), tool_registry.new_secondary()),
        );
        // After imanot's own shaders: gray images are drawn gray, unless the
        // user picks the rainbow

        state.shaders.add(Shader::new(RainbowShader));

        Self {
            storage,
            selector: ImageSelector::new(url_loader),
            image_loader: None,
            state,
            tool_registry,
            save_job: AsyncRefTask::new_ready(Ok(())),
            mask_generator,
            exporter: export::Exporter::default(),
        }
    }

    /// Picks the shader drawing the shown image (if there is a choice), which
    /// is remembered for further images alike, and shows its settings (e.g.
    /// the limits of the gray shader)
    fn shader_ui(&mut self, ui: &mut egui::Ui) {
        let ImageState::Loaded(loaded) = &self.state.image_state else {
            return;
        };
        let image = &loaded.image.original;
        let shaders = &mut self.state.shaders;
        ui.horizontal(|ui| {
            if shaders.supporting(image).nth(1).is_some() {
                shader_choice(shaders, ui, image);
            }
            if let Some((_, settings)) = shaders.settings(image) {
                settings.ui(ui, image);
            }
        });
    }
}

fn shader_choice(shaders: &mut ImageShaders, ui: &mut egui::Ui, image: &imanot::LoadedImage) {
    let Some(chosen) = shaders.chosen(image) else {
        return;
    };
    let (chosen_id, chosen_name) = (chosen.id(), chosen.name().to_owned());
    let mut selected = chosen_id;
    egui::ComboBox::from_label("Shader")
        .selected_text(chosen_name)
        .show_ui(ui, |ui| {
            for shader in shaders.supporting(image) {
                ui.selectable_value(&mut selected, shader.id(), shader.name());
            }
        })
        .response
        .on_hover_text(format!("Draws images of {}", image.describe()));
    if selected != chosen_id {
        shaders.choose(image, selected);
    }
}

impl eframe::App for ImageViewerApp {
    /// Opaque: the UI draws no background of its own, and eframe's default
    /// clear color is translucent. With glow on Wayland, the compositor shows
    /// what is behind the window through it (wgpu ignores the alpha).
    fn clear_color(&self, visuals: &egui::Visuals) -> [f32; 4] {
        visuals.panel_fill.to_normalized_gamma_f32()
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        // Ctrl/Cmd+Plus/Minus is reserved for image zoom
        // so disable egui's own global UI-scale shortcut on the same keys.
        ui.ctx().options_mut(|o| o.zoom_with_keyboard = false);
        ui.input(|i| {
            if i.modifiers.command {
                if i.key_pressed(egui::Key::Plus) {
                    self.state.viewer.modify_zoom(|x| x / 1.1);
                } else if i.key_pressed(egui::Key::Minus) {
                    self.state.viewer.modify_zoom(|x| x / (1.0 / 1.1));
                }
            }
        });

        ui.heading("Image pixel selector");
        self.menu_ui(ui);
        self.shader_ui(ui);
        self.selector.update();

        let response = ui.reserve_bottom_space(80., |ui| self.state.ui(ui));
        if let Some(x) = response.inner {
            let ImageViewerInteraction {
                original_image_size,
                cursor_image_pos,
                ..
            } = x;
            ui.label(format!(
                "Original Size: ({original_image_size:?}), \navail: {:?}, \nspacing: {:?}",
                original_image_size,
                ui.spacing().item_spacing
            ));

            if let Some((x, y)) = cursor_image_pos {
                // Comma separated, e.g. `12, 34, 56` for RGB
                let values = match &self.state.image_state {
                    ImageState::Loaded(loaded) => u32::try_from(x)
                        .ok()
                        .zip(u32::try_from(y).ok())
                        .and_then(|(x, y)| loaded.image.original.pixel(x, y))
                        .map(|values| format!(": {values}")),
                    _ => None,
                };
                ui.label(format!(
                    "Pixel ({x}, {y}){}",
                    values.as_deref().unwrap_or_default()
                ));
            }
        }
    }
}

trait UiExt {
    fn reserve_bottom_space<T>(&mut self, size: f32, inner: impl FnOnce(&mut egui::Ui) -> T) -> T;
}

impl UiExt for egui::Ui {
    fn reserve_bottom_space<T>(&mut self, size: f32, inner: impl FnOnce(&mut egui::Ui) -> T) -> T {
        let mut available = self.available_rect_before_wrap();
        available.max.y = (available.max.y - size).max(0.);

        let r = self.scope_builder(UiBuilder::new().max_rect(available), inner);

        let InnerResponse { inner, .. } = r;
        inner
    }
}
