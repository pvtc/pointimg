//! Entry point of the pointimg GUI.
//!
//! Architecture:
//! - Main thread = egui thread (mandatory on macOS/Windows)
//! - Filter compute in a separate thread via `std::thread::spawn`
//! - Communication: `Arc<Mutex<Option<DynamicImage>>>` + `AtomicBool` computing
//!   + cancel token
//! - Preview density map: computed outside the GUI thread and published when ready
//! - Progressive preview: for Voronoi/K-means, each iteration publishes an
//!   intermediate result
//! - Cached dots: stored in App after every full compute, used for
//!   the SVG export
//!
//! Breakdown:
//! - [`convert`]: conversion of `image` images → egui textures
//! - `format`: human formatting (durations) + generation guard
//! - [`io`]: atomic writes and validation of output paths
//! - [`app`]: application state and high-level logic (loading, undo/redo)
//! - [`compute`]: compute workers of the filter and of the density map
//! - [`save`]: result exports (preset, image, SVG)
//! - [`ui`]: egui rendering (header, control panel, central area)

mod app;
mod compute;
mod convert;
mod exports;
mod format;
mod io;
mod notify;
mod palette;
mod prefs;
#[cfg(test)]
mod ranges;
mod save;
mod sliders;
mod ui;

use eframe::egui;
use image::{DynamicImage, GrayImage as ImgGrayImage, RgbImage, RgbaImage};
use pointimg::filter::Dot;
pub(crate) use pointimg::frontend::{Quality, ViewMode};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

fn main() -> eframe::Result {
    env_logger::init();
    use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};

    // GPU backend: on Linux we force Vulkan + GL (fallback for Wayland/EGL
    // depending on the NVIDIA/AMD/Intel driver). On macOS we let wgpu choose
    // Metal automatically. On Windows, the default backend (DX12/Vulkan)
    // works natively.
    #[cfg(target_os = "linux")]
    let backends = wgpu::Backends::VULKAN | wgpu::Backends::GL;
    #[cfg(not(target_os = "linux"))]
    let backends = wgpu::Backends::PRIMARY;

    let mut wgpu_setup = WgpuSetupCreateNew::without_display_handle();
    wgpu_setup.instance_descriptor.backends = backends;
    let wgpu_options = WgpuConfiguration {
        wgpu_setup: WgpuSetup::CreateNew(wgpu_setup),
        ..Default::default()
    };

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("pointimg")
            .with_inner_size([1280.0, 820.0])
            .with_min_inner_size([860.0, 560.0])
            .with_drag_and_drop(true)
            .with_icon(window_icon()),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options,
        ..Default::default()
    };
    // Path given as an argument: `pointimg-gui photo.jpg`. The window does not
    // exist yet here, loading waits for the first frame — that is
    // `App::pending_open` that takes care of it.
    pointimg::frontend::init_i18n();
    let requested = pending_open_from_args();
    eframe::run_native(
        "pointimg",
        options,
        Box::new(move |cc| {
            configure_fonts(&cc.egui_ctx);
            let mut app = App::new();
            app.pending_open = requested;
            Ok(Box::new(app))
        }),
    )
}

/// Adds the bundled Hack font as a fallback to the proportional family.
///
/// Ubuntu-Light and the emoji fonts have no arrow glyphs: the command-palette
/// hints (`←`, `→`) and the undo labels (`Grid → Voronoi`) were rendered as
/// tofu boxes. Hack is already shipped by epaint and covers U+2190–U+2193, so
/// adding it last costs no asset and changes nothing else — earlier fonts keep
/// precedence for every glyph they already have.
fn configure_fonts(ctx: &egui::Context) {
    ctx.set_fonts(font_definitions_with_arrows());
}

fn font_definitions_with_arrows() -> egui::FontDefinitions {
    let mut fonts = egui::FontDefinitions::default();
    if fonts.font_data.contains_key("Hack")
        && let Some(family) = fonts.families.get_mut(&egui::FontFamily::Proportional)
        && !family.iter().any(|name| name == "Hack")
    {
        family.push("Hack".to_owned());
    }
    fonts
}

/// Window icon, read into the binary.
///
/// egui has no icon theme: unlike GTK, which looks for `pointimg` in the
/// desktop theme, the pixels must be provided. The PNG is embedded — that is
/// the cost of 20 kB — rather than read from disk, so as not to depend on the
/// installation directory.
///
/// The master SVG is in `assets/logo/`; the PNGs are derived from it by
/// `packaging/icons/regenerate.sh`.
fn window_icon() -> egui::IconData {
    let png = include_bytes!("../../assets/logo/pointimg-256.png");
    match image::load_from_memory_with_format(png, image::ImageFormat::Png) {
        Ok(image) => {
            let image = image.into_rgba8();
            let (width, height) = image.dimensions();
            egui::IconData {
                rgba: image.into_raw(),
                width,
                height,
            }
        }
        Err(e) => {
            // A missing icon must not prevent the application from
            // starting: we report it and open without it.
            log::warn!(
                "{}",
                pointimg::frontend::gettext("icône de fenêtre illisible : {e}")
                    .replace("{e}", &e.to_string())
            );
            egui::IconData {
                rgba: Vec::new(),
                width: 0,
                height: 0,
            }
        }
    }
}

/// Image or folder paths received on the command line.
///
/// egui does not handle D-Bus activation like GTK: only the command line is
/// read here, which covers `pointimg-gui photo.jpg` and the desktop's file
/// associations.
fn pending_open_from_args() -> Option<PathBuf> {
    std::env::args_os()
        .skip(1)
        .map(PathBuf::from)
        .find(|path| pointimg::frontend::is_supported_image(path) || path.is_dir())
}

/// History entry: the parameters of a past state + its label.
pub(crate) struct HistoryEntry {
    pub params: pointimg::filter::FilterParams,
    /// "Algorithm: Grid → Voronoi", "Number of points: 800 → 1500"…
    pub label: String,
}

/// Decoded source image produced by the background loader.
pub(crate) struct LoadedImage {
    pub path: PathBuf,
    pub image: DynamicImage,
    pub original_dimensions: (u32, u32),
    pub profile_converted: bool,
    pub was_resized: bool,
    pub source_size: Option<u64>,
}

/// Slot filled by the background image loader.
type LoadSlot = Arc<Mutex<Option<(u64, Result<LoadedImage, String>)>>>;
/// Slot filled by the background exporter.
pub(crate) type SaveResultSlot = Arc<Mutex<Option<(PathBuf, bool, Result<(), String>)>>>;

/// Image and numeric density maps published together by one worker.
///
/// Both entries carry their generation: the image can be consumed by the UI
/// without consuming the numeric cache needed by the next filter compute.
#[derive(Default)]
pub(crate) struct DensitySlot {
    result: Option<(u64, ImgGrayImage, f32)>,
    data: Option<(u64, f32, Arc<Vec<f32>>)>,
}

impl DensitySlot {
    pub(crate) fn clear(&mut self) {
        self.result = None;
        self.data = None;
    }

    /// Returns the cache only if it belongs to the current request and scale.
    pub(crate) fn data_for(&self, generation: u64, scale: f32) -> Option<Arc<Vec<f32>>> {
        self.data
            .as_ref()
            .filter(|(published, published_scale, _)| {
                *published == generation && (*published_scale - scale).abs() < f32::EPSILON
            })
            .map(|(_, _, data)| Arc::clone(data))
    }

    /// Takes the display image while leaving the numeric cache available.
    pub(crate) fn take_result(&mut self, generation: u64) -> Option<ImgGrayImage> {
        match self.result.take() {
            Some((published, image, _)) if published == generation => Some(image),
            _ => None,
        }
    }

    /// Atomically publishes both maps, rejecting obsolete workers.
    pub(crate) fn publish(
        &mut self,
        generation: u64,
        current_generation: u64,
        image: ImgGrayImage,
        data: Arc<Vec<f32>>,
        scale: f32,
    ) -> bool {
        if generation != current_generation
            || self
                .result
                .as_ref()
                .is_some_and(|(published, _, _)| *published > generation)
            || self
                .data
                .as_ref()
                .is_some_and(|(published, _, _)| *published > generation)
        {
            return false;
        }
        self.result = Some((generation, image, scale));
        self.data = Some((generation, scale, data));
        true
    }
}

/// Application state: shares the type between the `app`, `compute`,
/// `save` and `ui` modules (one `impl App` per module for its part of logic).
pub(crate) struct App {
    pub params: pointimg::filter::FilterParams,

    // Original source image (DynamicImage to support RGBA)
    pub src_dynamic: Option<DynamicImage>,
    // Source image converted to RGB8 (cached, recomputed if bg_color changes)
    pub src_rgb: Option<RgbImage>,
    pub src_path: Option<PathBuf>,
    /// Identifies the last requested image load. An obsolete loader publishes
    /// nothing.
    pub load_generation: Arc<AtomicU64>,
    /// Result slot for the last completed background load.
    pub load_slot: LoadSlot,
    /// Size of the source file in bytes, to compare the export to the original.
    pub source_size: Option<u64>,
    /// Last save directory (then offered to the dialogs).
    pub last_dir: Option<PathBuf>,
    /// Images of the current folder, for `←`/`→` navigation.
    pub folder_images: Vec<PathBuf>,
    pub folder_index: Option<usize>,
    pub src_texture: Option<egui::TextureHandle>,

    // Filter result (also updated at every intermediate preview).
    // Stored in RGBA to support transparent mode (alpha channel preserved).
    // The inner `Arc` lets the export size measurement borrow the image without
    // copying it (it weighs up to ~33 MB) — the same pattern as the density
    // cache stored in `density_slot`.
    pub result: Arc<Mutex<Option<Arc<RgbaImage>>>>,
    pub result_texture: Option<egui::TextureHandle>,
    pub result_revision: Arc<AtomicU64>,
    pub result_texture_revision: u64,
    /// Revision of the current parameters and of the parameters that produced
    /// the displayed result. Exports are allowed only when both match.
    pub params_revision: Arc<AtomicU64>,
    pub result_params_revision: Arc<AtomicU64>,

    // Dots of the last completed compute (used for the SVG export)
    pub last_dots: Arc<Mutex<Option<Vec<Dot>>>>,

    // Preview density map, computed outside the GUI thread.
    pub density_image: Option<ImgGrayImage>,
    pub density_texture: Option<egui::TextureHandle>,
    /// Density image and numeric cache, published atomically with their
    /// generation and scale (1.0 = full resolution).
    pub density_slot: Arc<Mutex<DensitySlot>>,

    // Progress (iter_current, iter_total)
    pub progress: Arc<Mutex<(usize, usize)>>,

    // Compute in progress?
    pub computing: Arc<AtomicBool>,
    // Cancel token
    pub cancel: Arc<AtomicBool>,
    /// The last cancellation was an explicit "Stop" from the user, not the
    /// cancel-and-restart used by a parameter change. A user cancellation must
    /// leave the result stopped (and the "Annulation…" status visible) instead
    /// of being turned into a new compute by `handle_cancel_and_debounce`.
    pub user_cancelled: bool,
    /// The last worker reported an error (invalid parameters, etc.). A failed
    /// preview must not schedule the automatic full-resolution pass: that pass
    /// would fail again and loop forever.
    pub compute_failed: bool,
    // Identifies the last requested compute. Obsolete workers publish nothing.
    pub compute_generation: Arc<AtomicU64>,
    // Identifies the last requested density map.
    pub density_generation: Arc<AtomicU64>,
    /// Cancels the previous density worker when a newer map is requested.
    pub density_cancel: Arc<AtomicBool>,

    // Error from the compute thread
    pub compute_error: Arc<Mutex<Option<String>>>,

    // Compute time of the last finished render
    pub last_compute_ms: Option<u64>,
    pub compute_start: Option<Instant>,

    // Last instant at which a parameter changed, used for debounce.
    pub last_param_change: Option<Instant>,

    // Quick preview mode + automatic finalization.
    pub quality: Quality,
    /// Finalization pass in progress (full resolution despite quick mode).
    pub final_pass: bool,
    /// Is the displayed result in full resolution? Shared with the worker,
    /// which publishes it at the end of the compute.
    pub result_is_final: Arc<AtomicBool>,
    /// Instant at which to trigger the finalization.
    pub finalize_at: Option<Instant>,

    // Undo/redo: history of the committed FilterParams.
    pub history: Vec<HistoryEntry>,
    pub future: Vec<HistoryEntry>,
    // `last_committed` is the "live" version at the time of the last commit
    // (serves to avoid pushing 50 consecutive entries on the same slider).
    pub last_committed: Option<pointimg::filter::FilterParams>,
    // Flag: a change has just been detected, but the debounce is in
    // progress. When the compute finishes (and with no new commit planned),
    // the current state is pushed into the history.
    pub pending_commit: bool,
    /// The density map needs recomputing (the variance changed). It goes with
    /// the filter debounce: without that, every pixel of a slider drag would
    /// launch a density map compute over the whole image.
    pub density_pending: bool,

    // Export size, measured by real encoding in a worker thread
    // (see `exports.rs`). `export_sizes_revision` is the revision of the
    // result for which the displayed measurement was made.
    pub export_sizes: Option<pointimg::export::ExportSizes>,
    pub export_sizes_revision: u64,
    pub export_sizes_generation: Arc<AtomicU64>,
    pub export_sizes_computing: Arc<AtomicBool>,
    pub export_sizes_slot: Arc<Mutex<Option<(u64, pointimg::export::ExportSizes)>>>,

    /// Result of the last completed background export: path, whether it was
    /// an SVG export, and success/error message. Encoding is slow for WebP and
    /// must not block the UI thread.
    pub save_result_slot: SaveResultSlot,

    // Display mode
    pub view_mode: ViewMode,

    // Zoom level (1.0 = 100 %)
    pub zoom: f32,
    // Whether the preview should fit the available panel.
    pub zoom_fit: bool,
    // Zoom actually applied ("Fit" mode: deduced from the viewport).
    pub effective_zoom: f32,
    // Position of the comparison handle (0 = all the way to the right).
    pub compare_split: f32,

    // Status message
    pub status: String,
    // Window title (file name), to avoid sending it again on every frame.
    pub window_title: String,
    /// Ephemeral notifications (errors, confirmations).
    pub toasts: notify::Toasts,
    /// Command palette open (`Ctrl+K`) and its search text.
    pub palette: Option<String>,
    /// Path given on the command line, loaded on the first frame: the window
    /// does not exist yet when `main` receives it.
    pub pending_open: Option<PathBuf>,
    /// Interface scale applied to the egui style (1.0 = comfortable).
    pub ui_scale: f32,
    /// Theme forced by the user; `None` follows the system preference.
    pub ui_theme: Option<egui::Theme>,
    /// Interface language.
    pub ui_locale: pointimg::frontend::Locale,
    /// Persisted interface preferences (scale, theme).
    pub prefs: Option<prefs::InterfacePrefs>,
    /// Preset thumbnails, decoded and uploaded to the GPU only once.
    ///
    /// They were rebuilt on every frame (nine `read_dir`, nine PNG decodes of
    /// ~130 kB and nine texture uploads), which a panel redrawn several times
    /// per second cannot afford. `None` as long as loading has not happened —
    /// that is what distinguishes "not done yet" from "done and empty".
    pub preset_thumbnails: Option<Vec<Option<egui::TextureHandle>>>,
    /// Scale for which the style has been applied (avoids redoing it on
    /// every frame).
    pub applied_style: Option<f32>,
}

impl Default for App {
    fn default() -> Self {
        Self {
            params: pointimg::filter::FilterParams::default(),
            src_dynamic: None,
            src_rgb: None,
            src_path: None,
            load_generation: Default::default(),
            load_slot: Default::default(),
            last_dir: None,
            folder_images: Vec::new(),
            folder_index: None,
            src_texture: None,
            result: Default::default(),
            result_texture: None,
            result_revision: Default::default(),
            result_texture_revision: 0,
            params_revision: Default::default(),
            result_params_revision: Default::default(),
            last_dots: Default::default(),
            density_image: None,
            density_texture: None,
            density_slot: Default::default(),
            progress: Default::default(),
            computing: Default::default(),
            cancel: Default::default(),
            user_cancelled: false,
            compute_failed: false,
            compute_generation: Default::default(),
            density_generation: Default::default(),
            density_cancel: Default::default(),
            compute_error: Default::default(),
            last_compute_ms: None,
            compute_start: None,
            last_param_change: None,
            quality: Quality::Half,
            final_pass: false,
            result_is_final: Arc::new(AtomicBool::new(true)),
            finalize_at: None,
            history: Vec::new(),
            future: Vec::new(),
            last_committed: None,
            pending_commit: false,
            density_pending: false,
            source_size: None,
            export_sizes: None,
            export_sizes_revision: 0,
            export_sizes_generation: Arc::new(AtomicU64::new(0)),
            export_sizes_computing: Arc::new(AtomicBool::new(false)),
            export_sizes_slot: Arc::new(Mutex::new(None)),
            save_result_slot: Arc::new(Mutex::new(None)),
            view_mode: ViewMode::Compare,
            zoom: 1.0,
            zoom_fit: true,
            effective_zoom: 1.0,
            compare_split: 0.5,
            status: pointimg::frontend::gettext(
                "Ouvrez une image pour commencer (ou faites glisser un fichier).",
            )
            .to_string(),
            window_title: String::new(),
            toasts: notify::Toasts::new(),
            palette: None,
            pending_open: None,
            ui_scale: 1.0,
            ui_theme: None,
            ui_locale: pointimg::frontend::Locale::default(),
            prefs: None,
            preset_thumbnails: None,
            applied_style: None,
        }
    }
}

impl App {
    /// Builds the application by rereading the interface preferences saved at
    /// the previous launch.
    pub fn new() -> Self {
        let mut app = Self::default();
        if let Some(prefs) = prefs::InterfacePrefs::load() {
            if let Some(scale) = prefs.scale() {
                app.ui_scale = scale.clamp(0.85, 1.6);
            }
            // A missing key means "follow the system".
            app.ui_theme = prefs.theme();
            app.ui_locale = prefs
                .locale()
                .unwrap_or_else(pointimg::frontend::detect_system_locale);
            pointimg::frontend::set_locale(app.ui_locale);
            app.prefs = Some(prefs);
        } else {
            app.ui_locale = pointimg::frontend::detect_system_locale();
            pointimg::frontend::set_locale(app.ui_locale);
        }
        app
    }

    /// Saves an interface preference (immediately: quitting right after the
    /// change loses nothing).
    pub fn persist_display_preferences(&mut self) {
        if let Some(prefs) = &mut self.prefs {
            prefs.save(self.ui_scale, self.ui_theme, self.ui_locale);
        }
    }

    /// Applies the chosen theme to the context. "Auto" hands control back to
    /// egui, which then follows the system preference.
    pub(crate) fn apply_theme(&self, ctx: &egui::Context) {
        let preference = match self.ui_theme {
            Some(egui::Theme::Dark) => egui::ThemePreference::Dark,
            Some(egui::Theme::Light) => egui::ThemePreference::Light,
            None => egui::ThemePreference::System,
        };
        // Writing the options on every render would ask for another render: we
        // only touch the context if the preference has really changed.
        if ctx.options(|options| options.theme_preference) != preference {
            ctx.set_theme(preference);
        }
    }

    /// Invalidates every artifact derived from the previous parameter set.
    pub(crate) fn invalidate_result(&mut self) {
        self.result_is_final.store(false, Ordering::Release);
        *self.last_dots.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.export_sizes = None;
        self.export_sizes_generation.fetch_add(1, Ordering::AcqRel);
        self.export_sizes_computing.store(false, Ordering::Release);
    }

    /// Records a parameter change and immediately closes the export window.
    pub(crate) fn invalidate_for_params_change(&mut self) {
        self.params_revision.fetch_add(1, Ordering::AcqRel);
        self.invalidate_result();
    }

    pub(crate) fn result_matches_current_params(&self) -> bool {
        self.result_params_revision.load(Ordering::Acquire)
            == self.params_revision.load(Ordering::Acquire)
    }

    /// A setting change: arming the debounce + history.
    pub(crate) fn on_params_changed(&mut self, ctx: &egui::Context) {
        self.invalidate_for_params_change();
        if self.src_rgb.is_none() {
            return;
        }
        self.last_param_change = Some(Instant::now());
        self.pending_commit = true;
        // A modification cancels the pending finalization: it is the new
        // setting that will be passed to full resolution.
        self.finalize_at = None;
        ctx.request_repaint();
    }

    /// Changes the preview quality and restarts a compute.
    pub(crate) fn set_quality(&mut self, quality: Quality, ctx: &egui::Context) {
        if self.quality == quality {
            return;
        }
        self.quality = quality;
        self.final_pass = false;
        self.finalize_at = None;
        if self.src_rgb.is_some() {
            self.start_compute(ctx);
        }
    }

    /// Recomputes in full resolution without changing the chosen mode (
    /// Recompute button, Space, automatic finalization).
    pub(crate) fn request_full_compute(&mut self, ctx: &egui::Context) {
        if self.src_rgb.is_none() {
            return;
        }
        if self.computing.load(Ordering::Relaxed) {
            // A recompute supersedes a pending "Stop": a new result is wanted.
            self.user_cancelled = false;
            self.cancel.store(true, Ordering::Relaxed);
        }
        self.final_pass = true;
        self.finalize_at = None;
        self.start_compute(ctx);
    }

    /// Is the compute in progress in full resolution?
    pub(crate) fn computes_full_resolution(&self) -> bool {
        self.quality.is_full() || self.final_pass
    }

    /// Numeric density cache for the current request and resolution.
    pub(crate) fn density_data_for_scale(&self, scale: f32) -> Option<Arc<Vec<f32>>> {
        let generation = self.density_generation.load(Ordering::Acquire);
        self.density_slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .data_for(generation, scale)
    }

    /// Source image used for a compute, downsampled in quick mode.
    pub(crate) fn compute_source(&self) -> Option<RgbImage> {
        let src = self.src_rgb.as_ref()?;
        if self.final_pass {
            return Some(src.clone());
        }
        // The downsampling is shared with GTK: a preview must show the same
        // pixels on both sides.
        Some(pointimg::frontend::downsample(src, self.quality.scale()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The embedded icon must be decodable, otherwise the window opens without
    /// an icon and nothing signals it to the user.
    #[test]
    fn licone_de_fenetre_est_decodable() {
        let icon = window_icon();
        assert_eq!(icon.width, 256);
        assert_eq!(icon.height, 256);
        assert_eq!(icon.rgba.len(), 256 * 256 * 4);
        // The center of the big cyan dot, at (163, 169) on the 512 grid,
        // i.e. (81, 84) in 256. The top-left corner is transparent: the
        // circle does not go through it.
        let x = 81 * 4;
        let y = 84 * icon.width as usize * 4;
        let centre = &icon.rgba[x + y..x + y + 4];
        assert_eq!(
            centre,
            &[0x00, 0xAE, 0xEF, 0xFF],
            "le centre du logo devrait être le cyan du point principal"
        );
        // And the corner, itself, must be transparent: a desktop icon must not
        // set an opaque square.
        assert_eq!(&icon.rgba[..4], &[0, 0, 0, 0]);
    }

    #[test]
    fn parameter_revision_blocks_stale_exports_even_after_a_late_worker() {
        let mut app = App::default();
        *app.result.lock().unwrap() = Some(Arc::new(RgbaImage::new(1, 1)));
        app.result_is_final.store(true, Ordering::Release);
        assert!(app.has_final_result());

        app.invalidate_for_params_change();
        assert!(!app.has_final_result());
        assert!(!app.result_matches_current_params());

        // A worker that captured the old parameters must not reopen the export
        // window merely by publishing its result after the setting changed.
        app.result_params_revision.store(0, Ordering::Release);
        app.result_is_final.store(true, Ordering::Release);
        assert!(!app.has_final_result());

        app.result_params_revision.store(
            app.params_revision.load(Ordering::Acquire),
            Ordering::Release,
        );
        assert!(app.has_final_result());
    }

    #[test]
    fn clipboard_color_image_keeps_transparency() {
        let img = RgbaImage::from_fn(3, 1, |x, _| match x {
            0 => image::Rgba([0, 0, 0, 0]),
            1 => image::Rgba([200, 100, 50, 255]),
            _ => image::Rgba([255, 255, 255, 128]),
        });
        let color_image = crate::convert::rgba_to_color_image(&img);
        assert_eq!(color_image.resolution(), [3, 1]);
        let pixels = color_image.pixels();
        assert_eq!(pixels[0].to_srgba_unmultiplied(), [0, 0, 0, 0]);
        assert_eq!(pixels[1].to_srgba_unmultiplied(), [200, 100, 50, 255]);
        assert_eq!(pixels[2].to_srgba_unmultiplied()[3], 128);
    }

    #[test]
    fn proportional_family_falls_back_to_a_font_with_arrows() {
        let fonts = font_definitions_with_arrows();
        let proportional = &fonts.families[&egui::FontFamily::Proportional];
        assert!(
            proportional.iter().any(|name| name == "Hack"),
            "la famille proportionnelle doit contenir Hack pour ←/→ : {proportional:?}"
        );
        assert!(
            fonts.font_data.contains_key("Hack"),
            "les données de police Hack doivent être présentes"
        );
    }
}
