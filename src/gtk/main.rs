//! GTK4 / libadwaita interface of pointimg.
//!
//! Architecture:
//! - The GTK main thread owns the application state (`State`, behind
//!   `Rc<RefCell<..>>`) and all the widgets (`Widgets`).
//! - The filter and density map computations run in dedicated threads and
//!   publish their results through an `async-channel` channel.
//! - A local future (via `glib::MainContext::spawn_local`) consumes the
//!   channel on the main thread and updates the interface.
//!
//! Breakdown:
//! - [`ui`]: building the window and the shortcuts.
//! - [`actions`]: workers, loading/export, presets, undo/redo, computes.
//! - [`controls`]: building and laying out the widgets.
//! - [`sections`]: state → widgets synchronization, section visibility.
//! - [`preview`]: textures, zoom, previews, status bar.
//! - [`compare`]: before/after comparison by sweeping.
//! - [`wire`]: GTK signals → state, menus and keyboard shortcuts.

mod actions;
mod compare;
mod confirm;
mod controls;
mod exports;
mod files;
mod prefs;
mod preview;
#[cfg(test)]
mod ranges;
mod recent;
mod sections;
mod shortcuts;
mod ui;
mod wire;

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use gtk::glib;
use gtk::prelude::*;

use image::{DynamicImage, GrayImage, RgbImage, RgbaImage};
use pointimg::export::ExportSizes;
use pointimg::filter::{Dot, FilterParams};
use pointimg::frontend::{Quality, ViewMode};

const APP_ID: &str = "org.pointimg.Pointimg";

/// Messages sent by the workers to the GTK thread.
pub(crate) enum Msg {
    Progress {
        generation: u64,
        done: usize,
        total: usize,
    },
    Preview {
        generation: u64,
        image: RgbaImage,
    },
    Done {
        generation: u64,
        params_revision: u64,
        image: RgbaImage,
        dots: Vec<Dot>,
        elapsed_ms: u64,
        full_resolution: bool,
    },
    Failed {
        generation: u64,
        message: String,
        cancelled: bool,
    },
    Density {
        generation: u64,
        image: GrayImage,
        data: Arc<Vec<f32>>,
        /// Scale of the image used (the density map depends on it).
        scale: f32,
    },
    /// Image decoded by the background loader.
    Loaded {
        generation: u64,
        result: Result<LoadedImage, String>,
    },
    /// Measured export sizes (real encoding, off the main thread).
    ExportSizes {
        generation: u64,
        sizes: ExportSizes,
    },
    /// Completion of a background raster or SVG export.
    Saved {
        path: PathBuf,
        svg: bool,
        result: Result<(), String>,
    },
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

/// Shared application state between the modules.
pub(crate) struct State {
    pub params: FilterParams,
    /// Incremented on every effective parameter change.
    pub params_revision: u64,
    /// Parameter revision captured by the displayed worker result.
    pub result_params_revision: u64,

    pub src_dynamic: Option<DynamicImage>,
    /// Flattened source, shared instead of cloned: the comparison pane
    /// refreshes it several times per second.
    pub src_rgb: Option<Arc<RgbImage>>,
    pub src_path: Option<PathBuf>,
    /// Last folder used to open/save (then offered by the file dialogs).
    pub last_dir: Option<PathBuf>,
    /// Images of the current folder (`←`/`→` navigation), if the file was
    /// opened through "Ouvrir un dossier".
    pub folder_images: Vec<PathBuf>,
    pub folder_index: Option<usize>,
    /// Original size before any downsampling, for the tooltip.
    pub source_was_resized: bool,

    pub result: Option<Arc<RgbaImage>>,
    pub last_dots: Option<Vec<Dot>>,
    /// Source file size in bytes (reference for the export size).
    pub source_size: Option<u64>,
    /// Export size measured by real encoding, and its computation state.
    /// (see `exports.rs`)
    pub export_sizes: Option<ExportSizes>,
    /// Revision of the result: the export measurement is redone when it
    /// changes.
    pub result_revision: u64,
    pub export_sizes_revision: u64,
    pub export_sizes_generation: Arc<AtomicU64>,
    pub export_sizes_computing: Arc<AtomicBool>,
    pub density_image: Option<GrayImage>,
    pub density_data: Option<Arc<Vec<f32>>>,
    /// Scale at which `density_data` was computed: the density map is only
    /// reusable by a compute of the same resolution.
    pub density_scale: f32,

    pub view_mode: ViewMode,
    pub zoom: f64,
    pub zoom_fit: bool,
    /// Zoom actually applied ("Ajuster" mode: computed from the viewport).
    pub effective_zoom: f64,
    pub status: String,
    pub last_compute_ms: Option<u64>,
    pub compute_start: Option<Instant>,

    pub history: Vec<FilterParams>,
    pub future: Vec<FilterParams>,
    pub last_committed: Option<FilterParams>,
    pub pending_commit: bool,
    /// Prevents widget callbacks from reacting to a programmatic update
    /// (undo, preset loading).
    pub updating: bool,
    pub debounce: Option<glib::SourceId>,
    /// A variance change waiting for the shared filter debounce.
    pub density_pending: bool,

    pub computing: bool,
    pub user_cancelled: bool,
    pub restart_pending: bool,

    /// Mode chosen by the user (fast or full resolution).
    pub quality: Quality,
    /// Finalization pass in progress: the displayed render is at full
    /// resolution even if fast preview is the mode being used.
    pub final_pass: bool,
    /// Is the displayed result at full resolution?
    pub result_is_final: bool,
    /// Finalization timer: returns to full resolution when the user stops
    /// adjusting the settings.
    pub finalize_pending: Option<glib::SourceId>,

    pub cancel: Arc<AtomicBool>,
    pub generation: Arc<AtomicU64>,
    pub density_generation: Arc<AtomicU64>,
    /// Cancels the previous density worker when a newer map is requested.
    pub density_cancel: Arc<AtomicBool>,
    /// Identifies the last requested image load; an obsolete loader's result is
    /// discarded.
    pub load_generation: u64,
    pub tx: async_channel::Sender<Msg>,

    // Cache of the preview textures.
    pub src_texture: Option<gtk::gdk::Texture>,
    pub result_texture: Option<gtk::gdk::Texture>,
    pub density_texture: Option<gtk::gdk::Texture>,
}

impl State {
    fn new(tx: async_channel::Sender<Msg>) -> Self {
        Self {
            params: FilterParams::default(),
            params_revision: 0,
            result_params_revision: 0,
            src_dynamic: None,
            src_rgb: None,
            src_path: None,
            source_size: None,
            export_sizes: None,
            result_revision: 0,
            export_sizes_revision: 0,
            export_sizes_generation: Arc::new(AtomicU64::new(0)),
            export_sizes_computing: Arc::new(AtomicBool::new(false)),
            last_dir: None,
            folder_images: Vec::new(),
            folder_index: None,
            source_was_resized: false,
            result: None,
            last_dots: None,
            density_image: None,
            density_data: None,
            density_scale: 0.0,
            view_mode: ViewMode::Compare,
            zoom: 1.0,
            zoom_fit: true,
            effective_zoom: 1.0,
            status: pointimg::frontend::gettext(
                "Ouvrez une image pour commencer (ou glissez-déposez un fichier).",
            )
            .to_string(),
            last_compute_ms: None,
            compute_start: None,
            history: Vec::new(),
            future: Vec::new(),
            last_committed: None,
            pending_commit: false,
            updating: false,
            debounce: None,
            density_pending: false,
            computing: false,
            user_cancelled: false,
            restart_pending: false,
            quality: Quality::Half,
            final_pass: false,
            result_is_final: true,
            finalize_pending: None,
            cancel: Arc::new(AtomicBool::new(false)),
            generation: Arc::new(AtomicU64::new(0)),
            density_generation: Arc::new(AtomicU64::new(0)),
            density_cancel: Arc::new(AtomicBool::new(false)),
            load_generation: 0,
            tx,
            src_texture: None,
            result_texture: None,
            density_texture: None,
        }
    }

    /// Marks the displayed result as stale and cancels any export measurement.
    ///
    /// This does not advance `params_revision`: starting another compute for
    /// the same settings only invalidates the result, not the parameters.
    pub fn invalidate_result(&mut self) {
        self.result_is_final = false;
        self.export_sizes = None;
        self.export_sizes_generation.fetch_add(1, Ordering::AcqRel);
        self.export_sizes_computing.store(false, Ordering::Release);
    }

    /// Records an effective parameter change and invalidates dependent results.
    fn params_changed(&mut self) {
        self.params_revision += 1;
        self.invalidate_result();
        if self.result.is_some() {
            self.status = pointimg::frontend::msg::stale().to_string();
        }
    }

    /// Replaces the parameters, returning whether they really changed.
    pub fn set_params(&mut self, params: FilterParams) -> bool {
        if self.params == params {
            return false;
        }
        self.params = params;
        self.params_changed();
        true
    }

    /// Applies a parameter mutation, returning whether it really changed them.
    pub fn modify_params(&mut self, modify: impl FnOnce(&mut FilterParams)) -> bool {
        let before = self.params.clone();
        modify(&mut self.params);
        if self.params == before {
            return false;
        }
        self.params_changed();
        true
    }

    /// Whether the displayed result was produced with the current parameters.
    pub fn result_matches_current_params(&self) -> bool {
        self.result_params_revision == self.params_revision
    }

    /// Only a current, full-resolution result may leave the application.
    pub fn can_export_result(&self) -> bool {
        self.result.is_some() && self.result_is_final && self.result_matches_current_params()
    }

    /// Publishes a worker result, keeping an obsolete one as a stale preview.
    pub fn accept_result(
        &mut self,
        image: RgbaImage,
        dots: Vec<Dot>,
        params_revision: u64,
        elapsed_ms: u64,
        full_resolution: bool,
    ) -> bool {
        // Stop may race with a worker's final send. Never turn that result
        // into the displayed/exportable image once cancellation is visible.
        if self.cancel.load(Ordering::SeqCst) {
            return false;
        }
        self.result = Some(Arc::new(image));
        self.last_dots = Some(dots);
        self.result_params_revision = params_revision;
        self.computing = false;
        self.compute_start = None;
        self.last_compute_ms = Some(elapsed_ms);
        self.result_revision += 1;

        let matches_params = self.result_matches_current_params();
        self.result_is_final = full_resolution && matches_params;
        // A stale full-resolution result must not disarm the full pass needed
        // for the newer parameters.
        if full_resolution && matches_params {
            self.final_pass = false;
        }
        self.status = if !matches_params {
            pointimg::frontend::msg::stale().to_string()
        } else if full_resolution {
            pointimg::frontend::gettext("Calcul terminé.").to_string()
        } else {
            pointimg::frontend::gettext("Aperçu calculé — finalisation en cours…").to_string()
        };
        matches_params
    }

    /// The displayed result no longer matches the current settings.
    pub fn result_is_stale(&self) -> bool {
        (self.result.is_some() && (!self.result_is_final || !self.result_matches_current_params()))
            || self.computing
    }

    /// Is the running compute at full resolution?
    pub fn computes_full_resolution(&self) -> bool {
        self.quality.is_full() || self.final_pass
    }

    /// Changes the preview quality. A new mode cancels any pending automatic
    /// finalization and returns to the chosen resolution even if a full pass
    /// was running (same behavior as the egui `set_quality`).
    pub fn set_quality(&mut self, quality: Quality) -> bool {
        if self.quality == quality {
            return false;
        }
        self.quality = quality;
        self.final_pass = false;
        if let Some(id) = self.finalize_pending.take() {
            id.remove();
        }
        true
    }

    /// Full source shared with the compute workers.
    ///
    /// Downsampling is deliberately performed inside the worker: resizing a
    /// large image on the GTK thread freezes the controls during slider drags.
    pub fn compute_source(&self) -> Option<Arc<RgbImage>> {
        self.src_rgb.as_ref().map(Arc::clone)
    }

    /// Index of the current image in the folder navigation.
    pub fn folder_position(&self) -> Option<(usize, usize)> {
        self.folder_index
            .map(|index| (index + 1, self.folder_images.len()))
    }
}

/// Formats a duration in milliseconds in a readable way.
pub(crate) use pointimg::frontend::{format_duration, format_memory};

/// The open window, accessible from the `open` signal.
///
/// `GApplication` has only one window: the `activate` signal builds it, the
/// `open` signal (paths received as an argument or from another program) then
/// loads the files into it. These handles connect the two.
type WindowHandles = (
    Rc<RefCell<State>>,
    Rc<RefCell<Option<Rc<controls::Widgets>>>>,
);

fn main() -> glib::ExitCode {
    env_logger::init();
    pointimg::frontend::init_i18n();
    if let Some(locale) = prefs::load_locale() {
        pointimg::frontend::set_locale(locale);
    } else {
        pointimg::frontend::set_locale(pointimg::frontend::detect_system_locale());
    }

    let app = adw::Application::builder()
        .application_id(APP_ID)
        // `HANDLES_OPEN`: the path is transmitted by the `open` signal rather
        // than by `activate`. That is what allows both
        // `pointimg-gtk photo.jpg` and opening from the file
        // manager (D-Bus activation), which go through the same path.
        .flags(gtk::gio::ApplicationFlags::HANDLES_OPEN)
        .build();
    let (tx, rx) = async_channel::unbounded::<Msg>();

    // `activate` builds the window, `open` must then load files into it. The
    // bridge between the two signals: `activate` is emitted synchronously, so
    // the filling takes place before `app.activate()` returns below.
    let handles: Rc<RefCell<Option<WindowHandles>>> = Rc::new(RefCell::new(None));
    let handles_for_activate = Rc::clone(&handles);

    app.connect_activate(move |app| {
        if app.active_window().is_some() {
            return;
        }
        let state = Rc::new(RefCell::new(State::new(tx.clone())));
        let (window, widgets) = ui::build_ui(app, Rc::clone(&state));
        let widgets_cell: Rc<RefCell<Option<Rc<controls::Widgets>>>> =
            Rc::new(RefCell::new(Some(Rc::clone(&widgets))));
        *handles_for_activate.borrow_mut() = Some((Rc::clone(&state), Rc::clone(&widgets_cell)));

        let rx = rx.clone();
        let state_rx = Rc::clone(&state);
        let widgets_rx = Rc::clone(&widgets_cell);
        glib::MainContext::default().spawn_local(async move {
            while let Ok(msg) = rx.recv().await {
                let widgets = widgets_rx.borrow().clone();
                if let Some(widgets) = widgets {
                    actions::handle_message(msg, &state_rx, &widgets);
                }
            }
        });

        window.present();
    });

    // Files (and folders) passed as an argument, or chosen in another
    // program. The first one is opened in the window, the next ones fill it
    // in turn — same behaviour as a drag and drop.
    app.connect_open(move |app, files, _hint| {
        app.activate();
        let borrowed = handles.borrow();
        let Some((state, widgets_cell)) = borrowed.as_ref() else {
            return;
        };
        let Some(widgets) = widgets_cell.borrow().clone() else {
            return;
        };
        let paths: Vec<PathBuf> = files.iter().filter_map(|file| file.path()).collect();
        for path in paths {
            if path.is_dir() {
                actions::open_folder(path, state, &widgets);
            } else {
                actions::load_image(path, state, &widgets);
            }
        }
    });

    // `run_with_args_os` rather than `run()`: it is the one that will transmit
    // the command line paths to the `open` signal.
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    app.run_with_args_os(&args)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_state() -> State {
        let (tx, _rx) = async_channel::unbounded();
        State::new(tx)
    }

    fn mark_result_final(state: &mut State) {
        state.result = Some(Arc::new(RgbaImage::new(2, 2)));
        state.result_is_final = true;
        state.result_params_revision = state.params_revision;
    }

    #[test]
    fn parameter_changes_invalidate_result_and_export_measurements() {
        let mut state = test_state();
        mark_result_final(&mut state);
        state.export_sizes = Some(ExportSizes::default());
        state.export_sizes_computing.store(true, Ordering::Release);
        let old_export_generation = state.export_sizes_generation.load(Ordering::Acquire);

        let mut params = state.params.clone();
        params.num_points += 1;
        assert!(state.set_params(params));

        assert_eq!(state.params_revision, 1);
        assert!(!state.result_is_final);
        assert!(!state.result_matches_current_params());
        assert!(state.export_sizes.is_none());
        assert!(!state.export_sizes_computing.load(Ordering::Acquire));
        assert_ne!(
            state.export_sizes_generation.load(Ordering::Acquire),
            old_export_generation
        );
    }

    #[test]
    fn one_parameter_mutation_advances_the_revision_once() {
        let mut state = test_state();
        mark_result_final(&mut state);

        assert!(state.modify_params(|params| {
            params.num_points += 1;
            params.gamma_correct = !params.gamma_correct;
        }));

        assert_eq!(state.params_revision, 1);
        assert!(!state.result_is_final);
        assert!(!state.result_matches_current_params());
    }

    #[test]
    fn unchanged_parameters_leave_the_result_valid() {
        let mut state = test_state();
        mark_result_final(&mut state);
        state.export_sizes = Some(ExportSizes::default());
        state.export_sizes_computing.store(true, Ordering::Release);
        let old_export_generation = state.export_sizes_generation.load(Ordering::Acquire);

        assert!(!state.set_params(state.params.clone()));
        assert!(!state.modify_params(|_params| {}));

        assert_eq!(state.params_revision, 0);
        assert!(state.result_is_final);
        assert!(state.result_matches_current_params());
        assert!(state.export_sizes.is_some());
        assert!(state.export_sizes_computing.load(Ordering::Acquire));
        assert_eq!(
            state.export_sizes_generation.load(Ordering::Acquire),
            old_export_generation
        );
    }

    #[test]
    fn obsolete_worker_result_is_only_a_stale_preview() {
        let mut state = test_state();
        mark_result_final(&mut state);
        state.final_pass = true;
        let captured_revision = state.params_revision;

        let mut params = state.params.clone();
        params.rng_seed = Some(7);
        assert!(state.set_params(params));
        assert!(!state.accept_result(
            RgbaImage::new(2, 2),
            Vec::new(),
            captured_revision,
            12,
            true,
        ));

        assert_eq!(state.result_params_revision, captured_revision);
        assert!(!state.result_is_final);
        assert!(!state.can_export_result());
        assert!(state.result_is_stale());
        assert!(state.final_pass);

        let current_revision = state.params_revision;
        assert!(state.accept_result(RgbaImage::new(2, 2), Vec::new(), current_revision, 15, true,));
        assert!(state.result_is_final);
        assert!(state.can_export_result());
        assert!(!state.final_pass);
    }

    #[test]
    fn export_guard_requires_a_current_final_result() {
        let mut state = test_state();
        assert!(!state.can_export_result());

        mark_result_final(&mut state);
        assert!(state.can_export_result());

        let mut params = state.params.clone();
        params.transparent = true;
        assert!(state.set_params(params));
        assert!(!state.can_export_result());

        // Even an obsolete worker reporting full resolution cannot reopen it.
        state.result_is_final = true;
        assert!(!state.can_export_result());
    }

    #[test]
    fn cancelled_worker_cannot_publish_a_final_result() {
        let mut state = test_state();
        state.computing = true;
        state.cancel.store(true, Ordering::SeqCst);

        assert!(!state.accept_result(
            RgbaImage::new(2, 2),
            Vec::new(),
            state.params_revision,
            10,
            true,
        ));
        assert!(state.result.is_none());
        assert!(state.last_dots.is_none());
        assert!(
            state.computing,
            "the cancellation handler closes the worker"
        );
        assert!(!state.can_export_result());
    }

    #[test]
    fn quality_change_cancels_a_running_full_pass() {
        let mut state = test_state();
        state.quality = Quality::Half;
        state.final_pass = true;
        assert!(state.set_quality(Quality::Quarter));
        assert_eq!(state.quality, Quality::Quarter);
        assert!(!state.final_pass, "le mode rapide doit reprendre la main");
        assert!(
            !state.set_quality(Quality::Quarter),
            "même qualité : aucun changement"
        );
    }

    #[test]
    fn clipboard_rgba_bytes_keep_transparency() {
        let img = RgbaImage::from_fn(2, 1, |x, _| {
            if x == 0 {
                image::Rgba([10, 20, 30, 0])
            } else {
                image::Rgba([40, 50, 60, 128])
            }
        });
        assert_eq!(
            crate::preview::rgba_clipboard_bytes(&img),
            vec![10, 20, 30, 0, 40, 50, 60, 128]
        );
    }

    #[test]
    fn compute_source_shares_the_full_image_without_ui_downsampling() {
        let mut state = test_state();
        let source = Arc::new(RgbImage::new(8, 6));
        state.src_rgb = Some(Arc::clone(&source));
        state.quality = Quality::Half;
        state.final_pass = false;

        let shared = state.compute_source().expect("source chargée");
        assert!(Arc::ptr_eq(&shared, &source));
        assert_eq!(shared.dimensions(), (8, 6));
    }
}
