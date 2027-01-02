//! Application logic: compute workers, loading, undo/redo, presets.

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use gtk::glib;
use gtk::prelude::*;

use image::{ImageReader, RgbImage};
use pointimg::filter::{self, Algorithm, FilterParams};
use pointimg::frontend;
pub(crate) use pointimg::frontend::{
    IMAGE_EXTENSIONS as SUPPORTED_IMAGE_EXTENSIONS, is_supported_image as supported_image,
};

use crate::controls::{ResetTarget, Widgets};
use crate::preview;
use crate::sections;
use crate::{Msg, State};

pub(crate) use crate::files::{
    choose_load_preset, choose_open_folder, choose_open_image, choose_save_image,
    choose_save_preset, choose_save_svg,
};

/// Delay before returning to full resolution when the user stops adjusting
/// the settings.
const FINALIZE_DELAY: Duration = Duration::from_millis(900);

/// Called on every parameter change: schedules a recompute after a short
/// delay (debounce). Does nothing if the image is not loaded yet.
///
/// Writers record the change with [`State::set_params`] or
/// [`State::modify_params`] first, so invalidation does not wait for debounce.
pub(crate) fn on_params_changed(state: &Rc<RefCell<State>>, widgets: &Rc<Widgets>) {
    if state.borrow().updating {
        return;
    }
    if state.borrow().src_rgb.is_none() {
        return;
    }
    // A real parameter change is new intent and supersedes an earlier Stop.
    state.borrow_mut().user_cancelled = false;
    if let Some(id) = state.borrow_mut().debounce.take() {
        id.remove();
    }
    if let Some(id) = state.borrow_mut().finalize_pending.take() {
        id.remove();
    }
    state.borrow_mut().pending_commit = true;
    // Disable exports during the debounce, not only when the worker starts.
    preview::refresh_actions(state, widgets);
    preview::update_status_labels(state, widgets);
    let timer_state = Rc::clone(state);
    let timer_widgets = Rc::clone(widgets);
    let id = glib::timeout_add_local_once(Duration::from_millis(250), move || {
        timer_state.borrow_mut().debounce = None;
        if timer_state.borrow().user_cancelled {
            return;
        }
        // Density and filter share one debounce: a spin/slider drag launches
        // neither worker until the value has stayed still for a moment.
        if timer_state.borrow().density_pending {
            start_density(&timer_state);
        }
        request_compute(&timer_state, &timer_widgets);
    });
    state.borrow_mut().debounce = Some(id);
}

/// Requests a compute: cancels the one in progress and restarts it, or starts.
pub(crate) fn request_compute(state: &Rc<RefCell<State>>, widgets: &Rc<Widgets>) {
    if state.borrow().computing {
        let mut st = state.borrow_mut();
        // An explicit recompute (including a new parameter value) supersedes
        // Stop; otherwise the cancellation guard would swallow this restart.
        st.user_cancelled = false;
        st.restart_pending = true;
        drop(st);
        state.borrow().cancel.store(true, Ordering::SeqCst);
        return;
    }
    start_compute(state, widgets);
}

/// Recomputes immediately at full resolution (Recalculer button, Space).
///
/// The mode chosen by the user is not modified: it is the compute that
/// switches to full resolution, as automatic finalization does.
pub(crate) fn request_full_compute(state: &Rc<RefCell<State>>, widgets: &Rc<Widgets>) {
    {
        let mut st = state.borrow_mut();
        st.final_pass = true;
        if let Some(id) = st.finalize_pending.take() {
            id.remove();
        }
    }
    request_compute(state, widgets);
}

/// Cancellation requested by the user.
pub(crate) fn cancel_compute(state: &Rc<RefCell<State>>, widgets: &Rc<Widgets>) {
    let pending = {
        let st = state.borrow();
        st.computing
            || st.restart_pending
            || st.debounce.is_some()
            || st.finalize_pending.is_some()
            || st.density_pending
    };
    if !pending {
        return;
    }
    {
        let mut st = state.borrow_mut();
        st.user_cancelled = true;
        st.restart_pending = false;
        st.density_pending = false;
        st.density_cancel.store(true, Ordering::SeqCst);
        if let Some(id) = st.debounce.take() {
            id.remove();
        }
        if let Some(id) = st.finalize_pending.take() {
            id.remove();
        }
        st.status = if st.computing {
            frontend::gettext("Annulation…").to_string()
        } else {
            frontend::gettext("Calcul annulé.").to_string()
        };
    }
    state.borrow().cancel.store(true, Ordering::SeqCst);
    preview::refresh_actions(state, widgets);
    preview::update_status_labels(state, widgets);
}

pub(crate) fn start_compute(state: &Rc<RefCell<State>>, widgets: &Rc<Widgets>) {
    let (src, params, params_revision, density, cancel, generation, tx, full, scale) = {
        let mut st = state.borrow_mut();
        st.invalidate_result();
        let full = st.computes_full_resolution();
        let Some(src) = st.compute_source() else {
            return;
        };
        // The density map is only valid at the resolution where it was
        // computed: a 1/2 preview followed by a full-resolution final pass
        // must recompute its own.
        let scale = frontend::compute_scale(st.final_pass, st.quality);
        let density = if (st.density_scale - scale).abs() < f32::EPSILON {
            st.density_data.clone()
        } else {
            None
        };
        let generation = st.generation.fetch_add(1, Ordering::AcqRel) + 1;
        st.computing = true;
        st.user_cancelled = false;
        st.restart_pending = false;
        st.compute_start = Some(Instant::now());
        st.status = if full {
            frontend::msg::computing()
        } else {
            frontend::gettext("Aperçu rapide en cours…").to_string()
        };
        st.last_dots = None;
        (
            src,
            st.params.clone(),
            st.params_revision,
            density,
            Arc::clone(&st.cancel),
            generation,
            st.tx.clone(),
            full,
            scale,
        )
    };
    cancel.store(false, Ordering::SeqCst);

    std::thread::spawn(move || {
        run_worker(
            src,
            params,
            params_revision,
            density,
            cancel,
            generation,
            tx,
            full,
            scale,
        )
    });

    preview::refresh_actions(state, widgets);
    preview::update_status_labels(state, widgets);
    preview::refresh_compare(state, widgets);
}

/// Schedules finalization at full resolution after a short period of
/// inactivity.
fn schedule_finalize(state: &Rc<RefCell<State>>, widgets: &Rc<Widgets>) {
    // A full pass explicitly requested (or already armed through
    // `restart_pending`) replaces the automatic finalization: don't queue a
    // second one that would recompute the same image twice.
    if state.borrow().computes_full_resolution()
        || state.borrow().computing
        || state.borrow().user_cancelled
    {
        return;
    }
    if let Some(id) = state.borrow_mut().finalize_pending.take() {
        id.remove();
    }
    let timer_state = Rc::clone(state);
    let timer_widgets = Rc::clone(widgets);
    let id = glib::timeout_add_local_once(FINALIZE_DELAY, move || {
        timer_state.borrow_mut().finalize_pending = None;
        if timer_state.borrow().user_cancelled {
            return;
        }
        request_full_compute(&timer_state, &timer_widgets);
    });
    state.borrow_mut().finalize_pending = Some(id);
}

/// Marks the density map dirty; the shared filter debounce starts it later.
///
/// The cached map is invalidated immediately (and any in-flight density
/// worker is rejected through the generation): a compute launched before the
/// debounce ends must not reuse a map computed with the previous variance.
pub(crate) fn queue_density(state: &Rc<RefCell<State>>) {
    if state.borrow().src_rgb.is_none() {
        return;
    }
    let mut st = state.borrow_mut();
    st.density_pending = true;
    st.density_data = None;
    st.density_scale = 0.0;
    st.density_generation.fetch_add(1, Ordering::AcqRel);
    st.density_cancel.store(true, Ordering::SeqCst);
}

/// Prepares the worker input without blocking the GTK thread on a resize.
fn worker_source(src: Arc<RgbImage>, scale: f32) -> Arc<RgbImage> {
    if scale >= 1.0 {
        src
    } else {
        Arc::new(frontend::downsample(src.as_ref(), scale))
    }
}

/// Recomputes the density map in a separate thread.
pub(crate) fn start_density(state: &Rc<RefCell<State>>) {
    let Some(src) = state.borrow().compute_source() else {
        return;
    };
    let sensitivity = state.borrow().params.variance_sensitivity;
    let (generation, tx, scale, density_generation, density_cancel) = {
        let mut st = state.borrow_mut();
        let generation = st.density_generation.fetch_add(1, Ordering::AcqRel) + 1;
        st.density_cancel.store(true, Ordering::SeqCst);
        let density_cancel = Arc::new(AtomicBool::new(false));
        st.density_cancel = Arc::clone(&density_cancel);
        st.density_pending = false;
        st.density_image = None;
        st.density_data = None;
        st.density_scale = 0.0;
        st.density_texture = None;
        (
            generation,
            st.tx.clone(),
            frontend::compute_scale(st.final_pass, st.quality),
            Arc::clone(&st.density_generation),
            density_cancel,
        )
    };
    std::thread::spawn(move || {
        // A queued request can be superseded before this thread gets CPU.
        if density_generation.load(Ordering::Acquire) != generation {
            return;
        }
        let src = worker_source(src, scale);
        let (w, h) = src.dimensions();
        let data = match filter::compute_density_map_with_cancel(
            src.as_ref(),
            sensitivity,
            &density_cancel,
        ) {
            Ok(data) => data,
            Err(_) => return,
        };
        if density_generation.load(Ordering::Acquire) != generation {
            return;
        }
        let image = filter::density_to_image(&data, w, h);
        let _ = tx.send_blocking(Msg::Density {
            generation,
            image,
            data: Arc::new(data),
            scale,
        });
    });
}

/// Loads an image from disk.
pub(crate) fn load_image(path: PathBuf, state: &Rc<RefCell<State>>, widgets: &Rc<Widgets>) {
    // If the image belongs to the current folder, we move onto it.
    let index = {
        let st = state.borrow();
        st.folder_images
            .iter()
            .position(|candidate| candidate == &path)
    };
    if let Some(index) = index {
        state.borrow_mut().folder_index = Some(index);
    }

    let (generation, tx) = {
        let mut st = state.borrow_mut();
        st.load_generation += 1;
        st.status = frontend::gettext("Chargement de l'image…").to_string();
        (st.load_generation, st.tx.clone())
    };
    preview::update_status_labels(state, widgets);
    // Decoding (and the ICC transform) can freeze the interface for a large
    // image; it runs off the GTK thread and is published through the channel.
    std::thread::spawn(move || {
        let result = load_from_disk(&path);
        let _ = tx.send_blocking(Msg::Loaded { generation, result });
    });
}

/// Message shared by the two dimension-reading failures of `load_from_disk`.
fn dimensions_error(error: impl std::fmt::Display) -> String {
    frontend::gettext("Erreur lecture dimensions : {e}").replace("{e}", &error.to_string())
}

/// Reads and decodes an image for the background loader.
fn load_from_disk(path: &std::path::Path) -> Result<crate::LoadedImage, String> {
    let dimensions = ImageReader::open(path)
        .map_err(dimensions_error)?
        .into_dimensions()
        .map_err(dimensions_error)?;
    if dimensions.0 == 0 || dimensions.1 == 0 {
        return Err(frontend::msg::empty_image(dimensions.0, dimensions.1));
    }
    let (image, profile_converted, was_resized) = pointimg::color::decode_to_srgb(path, "auto")
        .map_err(|e| {
            frontend::gettext("Erreur de chargement : {e}").replace("{e}", &e.to_string())
        })?;
    Ok(crate::LoadedImage {
        path: path.to_path_buf(),
        image,
        original_dimensions: dimensions,
        profile_converted,
        was_resized,
        source_size: std::fs::metadata(path).ok().map(|meta| meta.len()),
    })
}

/// Applies a decoded image on the GTK thread.
pub(crate) fn finish_load(
    loaded: crate::LoadedImage,
    state: &Rc<RefCell<State>>,
    widgets: &Rc<Widgets>,
) {
    let crate::LoadedImage {
        path,
        image,
        original_dimensions,
        profile_converted,
        was_resized,
        source_size,
    } = loaded;
    let (orig_w, orig_h) = original_dimensions;
    {
        let mut st = state.borrow_mut();
        st.generation.fetch_add(1, Ordering::AcqRel);
        st.cancel.store(true, Ordering::SeqCst);
        st.computing = false;
        st.restart_pending = false;
        st.user_cancelled = false;
        if let Some(id) = st.finalize_pending.take() {
            id.remove();
        }
        // A new image must not inherit a full-resolution pass requested for
        // the previous one: its old worker is rejected by the generation
        // guard, so nothing else would clear this flag.
        st.final_pass = false;
        let rgb = filter::flatten_to_rgb(&image, st.params.bg_color);
        let dims = rgb.dimensions();
        st.src_dynamic = Some(image);
        st.src_rgb = Some(Arc::new(rgb));
        st.src_path = Some(path.clone());
        // Desktop recent document: this is what feeds the "Recent images"
        // group of the welcome state at the next launch.
        crate::recent::remember(&path);
        // Size of the original file: reference for the export size.
        st.source_size = source_size;
        st.export_sizes = None;
        st.src_texture = None;
        st.result = None;
        st.result_texture = None;
        st.result_is_final = true;
        st.last_dots = None;
        st.density_image = None;
        st.density_data = None;
        st.density_texture = None;
        st.history.clear();
        st.future.clear();
        st.last_committed = Some(st.params.clone());
        st.source_was_resized = was_resized;
        st.status = if was_resized {
            {
                let mut s = frontend::gettext(
                    "Image réduite de {orig_w}x{orig_h} à {}x{} pour respecter la mémoire.",
                )
                .to_string();
                s = s.replace("{orig_w}", &orig_w.to_string());
                s = s.replace("{orig_h}", &orig_h.to_string());
                s = s.replacen("{}", &dims.0.to_string(), 1);
                s = s.replacen("{}", &dims.1.to_string(), 1);
                s
            }
        } else if profile_converted {
            frontend::gettext("Profil ICC converti vers sRGB.").to_string()
        } else {
            frontend::gettext("Image chargée : {}").replace("{}", &path.display().to_string())
        };
    }
    preview::refresh_preview(state, widgets);
    preview::refresh_actions(state, widgets);
    preview::update_status_labels(state, widgets);
    start_density(state);
    start_compute(state, widgets);
}

/// Opens a folder: loads the first image and enables navigation.
pub(crate) fn open_folder(path: PathBuf, state: &Rc<RefCell<State>>, widgets: &Rc<Widgets>) {
    // Folder scan and messages shared with egui (see `frontend`).
    let images = match frontend::collect_folder_images(&path) {
        Ok(images) => images,
        Err(e) => {
            preview::notify_error(state, widgets, &e.to_string());
            return;
        }
    };
    {
        let mut st = state.borrow_mut();
        st.last_dir = Some(path);
        st.folder_images = images;
        st.folder_index = Some(0);
    }
    let first = state.borrow().folder_images[0].clone();
    load_image(first, state, widgets);
}

/// Next / previous image in the current folder.
pub(crate) fn step_folder(delta: i32, state: &Rc<RefCell<State>>, widgets: &Rc<Widgets>) {
    let target = {
        let st = state.borrow();
        let (Some(index), len) = (st.folder_index, st.folder_images.len()) else {
            return;
        };
        if len < 2 {
            return;
        }
        let next = (index as i32 + delta).rem_euclid(len as i32) as usize;
        st.folder_images[next].clone()
    };
    load_image(target, state, widgets);
}

/// Rebuilds `src_rgb` from `src_dynamic` (useful when the background color changes).
pub(crate) fn refresh_src_rgb(state: &Rc<RefCell<State>>, widgets: &Rc<Widgets>) {
    // Keep the borrow scoped: cloning the `DynamicImage` here copied up to
    // ~32 MB on every undo/reset/background change.
    let rgb = {
        let st = state.borrow();
        let Some(img) = st.src_dynamic.as_ref() else {
            return;
        };
        Arc::new(filter::flatten_to_rgb(img, st.params.bg_color))
    };
    {
        let mut st = state.borrow_mut();
        st.src_rgb = Some(rgb);
        st.src_texture = None;
        st.density_image = None;
        st.density_data = None;
        st.density_texture = None;
    }
    preview::refresh_source_texture(state, widgets);
    preview::refresh_density_texture(state, widgets);
    preview::apply_zoom(state, widgets);
    preview::refresh_compare(state, widgets);
    start_density(state);
}

fn commit_history(st: &mut State) {
    let cur = st.params.clone();
    if let Some(last) = &st.last_committed
        && last == &cur
    {
        return;
    }
    if st.history.len() >= 50 {
        st.history.remove(0);
    }
    if let Some(previous) = st.last_committed.take() {
        st.history.push(previous);
    }
    st.last_committed = Some(cur);
    st.future.clear();
}

pub(crate) fn undo(state: &Rc<RefCell<State>>, widgets: &Rc<Widgets>) {
    {
        let mut st = state.borrow_mut();
        if st.pending_commit {
            commit_history(&mut st);
            st.pending_commit = false;
        }
    }
    let previous = state.borrow_mut().history.pop();
    let Some(previous) = previous else {
        preview::notify(state, widgets, &frontend::msg::nothing_to_undo());
        return;
    };
    {
        let mut st = state.borrow_mut();
        if let Some(current) = st.last_committed.take() {
            st.future.push(current);
        }
        st.last_committed = Some(previous.clone());
        st.set_params(previous);
    }
    sections::sync_widgets(state, widgets);
    sections::update_sections(widgets, &state.borrow().params);
    refresh_src_rgb(state, widgets);
    request_compute(state, widgets);
    preview::notify(state, widgets, &frontend::msg::undone());
}

pub(crate) fn redo(state: &Rc<RefCell<State>>, widgets: &Rc<Widgets>) {
    let next = state.borrow_mut().future.pop();
    let Some(next) = next else {
        preview::notify(state, widgets, &frontend::msg::nothing_to_redo());
        return;
    };
    {
        let mut st = state.borrow_mut();
        if let Some(current) = st.last_committed.take() {
            st.history.push(current);
        }
        st.last_committed = Some(next.clone());
        st.set_params(next);
    }
    sections::sync_widgets(state, widgets);
    sections::update_sections(widgets, &state.borrow().params);
    refresh_src_rgb(state, widgets);
    request_compute(state, widgets);
    preview::notify(state, widgets, &frontend::msg::redone());
}

/// Restores the default values of a section, **without touching the
/// others**: we start from the current settings and only replace the fields
/// of the targeted section.
fn with_section_defaults(current: &FilterParams, target: ResetTarget) -> FilterParams {
    let default = FilterParams::default();
    let mut params = current.clone();
    match target {
        ResetTarget::All | ResetTarget::Presets => return default,
        ResetTarget::Algorithm => {
            params.algorithm = default.algorithm;
            params.num_points = default.num_points;
            params.cols = default.cols;
            params.min_radius_ratio = default.min_radius_ratio;
            params.max_radius_ratio = default.max_radius_ratio;
            params.iterations = default.iterations;
            params.variance_sensitivity = default.variance_sensitivity;
            params.max_boost = default.max_boost;
            params.grid_angle_deg = default.grid_angle_deg;
            params.halftone = default.halftone;
            params.screening = default.screening;
            params.halftone_frequency = default.halftone_frequency;
            params.halftone_min_radius_ratio = default.halftone_min_radius_ratio;
            params.halftone_max_dot_ratio = default.halftone_max_dot_ratio;
        }
        ResetTarget::Shape => {
            params.dot_shape = default.dot_shape;
            params.palette_size = default.palette_size;
            params.dithering = default.dithering;
        }
        ResetTarget::Render => {
            params.bg_color = default.bg_color;
            params.transparent = default.transparent;
            params.gamma_correct = default.gamma_correct;
            params.rng_seed = default.rng_seed;
        }
    }
    params
}

/// Restores the default settings. Goes through the history to stay undoable
/// (Ctrl+Z).
pub(crate) fn reset_params(state: &Rc<RefCell<State>>, widgets: &Rc<Widgets>) {
    if state.borrow().params == FilterParams::default() {
        preview::notify(state, widgets, &frontend::msg::already_default());
        return;
    }
    {
        let mut st = state.borrow_mut();
        st.set_params(FilterParams::default());
        st.pending_commit = false;
        commit_history(&mut st);
    }
    sections::sync_widgets(state, widgets);
    sections::update_sections(widgets, &state.borrow().params);
    refresh_src_rgb(state, widgets);
    request_compute(state, widgets);
    preview::notify(state, widgets, frontend::gettext("Réglages réinitialisés."));
}

/// Restores a single section (↺ button in the group header).
pub(crate) fn reset_section(
    target: ResetTarget,
    state: &Rc<RefCell<State>>,
    widgets: &Rc<Widgets>,
) {
    if target == ResetTarget::All {
        reset_params(state, widgets);
        return;
    }
    let defaults = with_section_defaults(&state.borrow().params, target);
    let before = state.borrow().params.clone();
    if before == defaults {
        preview::notify(
            state,
            widgets,
            frontend::gettext("Section déjà par défaut."),
        );
        return;
    }
    {
        let mut st = state.borrow_mut();
        st.set_params(defaults.clone());
        st.pending_commit = false;
        commit_history(&mut st);
    }
    // The displayed preset is no longer "custom" only when the section that
    // defines it has changed: we fall back to the neutral entry.
    sections::sync_widgets(state, widgets);
    sections::update_sections(widgets, &state.borrow().params);
    refresh_src_rgb(state, widgets);
    request_compute(state, widgets);
    preview::notify(state, widgets, frontend::gettext("Section réinitialisée."));
}

/// Applies a built-in preset (undoable, like any other change).
pub(crate) fn apply_preset(index: usize, state: &Rc<RefCell<State>>, widgets: &Rc<Widgets>) {
    let presets = filter::builtin_presets();
    let Some(preset) = presets.get(index) else {
        return;
    };
    let params = preset.params.clone();
    {
        let mut st = state.borrow_mut();
        if !st.set_params(params) {
            return;
        }
        st.pending_commit = false;
        commit_history(&mut st);
    }
    sections::sync_widgets(state, widgets);
    sections::update_sections(widgets, &state.borrow().params);
    // The preset row carries the subtitle, the active state of the
    // thumbnails and the caption: without this call, clicking a thumbnail
    // would display nothing.
    crate::files::update_preset_row(state, widgets);
    refresh_src_rgb(state, widgets);
    request_compute(state, widgets);
    preview::notify(
        state,
        widgets,
        &frontend::gettext("Preset « {} » appliqué.").replace("{}", preset.name),
    );
}

/// Applies the parameters of a preset loaded from a file.
pub(crate) fn apply_preset_params(
    params: FilterParams,
    label: &str,
    state: &Rc<RefCell<State>>,
    widgets: &Rc<Widgets>,
) {
    {
        let mut st = state.borrow_mut();
        st.set_params(params);
        st.pending_commit = false;
        commit_history(&mut st);
    }
    sections::sync_widgets(state, widgets);
    sections::update_sections(widgets, &state.borrow().params);
    refresh_src_rgb(state, widgets);
    request_compute(state, widgets);
    preview::notify(state, widgets, label);
}

/// Draws a new random seed and recomputes.
pub(crate) fn vary_seed(state: &Rc<RefCell<State>>, widgets: &Rc<Widgets>) {
    // Same draw as in egui: a single definition, in `frontend`.
    let seed = frontend::random_seed();
    {
        let mut st = state.borrow_mut();
        st.modify_params(|params| params.rng_seed = Some(seed));
        st.pending_commit = true;
    }
    sections::sync_widgets(state, widgets);
    on_params_changed(state, widgets);
}

/// Copies the current result to the clipboard.
pub(crate) fn copy_to_clipboard(state: &Rc<RefCell<State>>, widgets: &Rc<Widgets>) {
    let (result, final_result) = {
        let st = state.borrow();
        (st.result.clone(), st.can_export_result())
    };
    let Some(result) = result else {
        preview::notify(state, widgets, &frontend::msg::nothing_to_copy());
        return;
    };
    // Same guard as the export: a fast preview is not a deliverable image,
    // whether the copy comes from the menu or from Ctrl+C.
    if !final_result {
        preview::notify_error(
            state,
            widgets,
            frontend::gettext("Rendu en pleine résolution en cours — réessayez dans un instant."),
        );
        return;
    }
    let texture = preview::rgba_to_texture(&result);
    // The clipboard is a service of the display: we go through the window to
    // be sure of being on the right display.
    widgets
        .window
        .toast_overlay
        .clipboard()
        .set_texture(&texture);
    preview::notify(state, widgets, &frontend::msg::copied());
}

// ─── Worker messages ─────────────────────────────────────────────────────────

/// Retrieves a message from a worker and updates the interface.
pub(crate) fn handle_message(msg: Msg, state: &Rc<RefCell<State>>, widgets: &Rc<Widgets>) {
    match msg {
        Msg::Loaded { generation, result } => {
            if state.borrow().load_generation != generation {
                return;
            }
            match result {
                Ok(loaded) => finish_load(loaded, state, widgets),
                Err(e) => preview::notify_error(state, widgets, &e),
            }
        }
        Msg::Progress {
            generation,
            done,
            total,
        } => {
            if !is_current(state, generation) {
                return;
            }
            if total > 0 {
                widgets
                    .window
                    .progress
                    .set_fraction(done as f64 / total as f64);
                widgets
                    .window
                    .progress
                    .set_text(Some(&format!("{done}/{total}")));
            }
        }
        Msg::Preview { generation, image } => {
            if !can_publish_result(state, generation) {
                return;
            }
            state.borrow_mut().result = Some(Arc::new(image));
            state.borrow_mut().result_is_final = false;
            preview::refresh_result_texture(state, widgets);
            preview::apply_zoom(state, widgets);
            preview::refresh_compare(state, widgets);
        }
        Msg::Done {
            generation,
            params_revision,
            image,
            dots,
            elapsed_ms,
            full_resolution,
        } => {
            if !can_publish_result(state, generation) {
                // Cancellation can race with the worker's final send. Close
                // the worker through the same path as `Cancelled`, rather than
                // leaving `computing` true or publishing the late image.
                handle_compute_failure(generation, String::new(), true, state, widgets);
                return;
            }
            {
                let mut st = state.borrow_mut();
                st.accept_result(image, dots, params_revision, elapsed_ms, full_resolution);
                if st.pending_commit {
                    commit_history(&mut st);
                    st.pending_commit = false;
                }
            }
            preview::refresh_result_texture(state, widgets);
            preview::apply_zoom(state, widgets);
            preview::refresh_compare(state, widgets);
            preview::refresh_actions(state, widgets);
            // Export size: only on the final render. The worker will
            // publish its result through the channel.
            let tx = state.borrow().tx.clone();
            crate::exports::refresh(state, &tx);
            preview::update_status_labels(state, widgets);
            maybe_restart(state, widgets);
            if !full_resolution {
                schedule_finalize(state, widgets);
            }
        }
        Msg::Failed {
            generation,
            message,
            cancelled,
        } => handle_compute_failure(generation, message, cancelled, state, widgets),
        Msg::Density {
            generation,
            image,
            data,
            scale,
        } => {
            if state.borrow().density_generation.load(Ordering::Acquire) != generation {
                return;
            }
            {
                let mut st = state.borrow_mut();
                st.density_image = Some(image);
                st.density_data = Some(data);
                st.density_scale = scale;
                st.density_texture = None;
            }
            preview::refresh_density_texture(state, widgets);
            preview::apply_zoom(state, widgets);
        }
        Msg::ExportSizes { generation, sizes } => {
            if state
                .borrow()
                .export_sizes_generation
                .load(Ordering::Acquire)
                != generation
            {
                return;
            }
            {
                let mut st = state.borrow_mut();
                st.export_sizes = Some(sizes);
                st.export_sizes_computing.store(false, Ordering::Release);
            }
            preview::update_status_labels(state, widgets);
        }
        Msg::Saved { path, svg, result } => match result {
            Ok(()) => {
                crate::files::remember_dir(state, &path);
                let message = if svg {
                    frontend::gettext("SVG sauvegardé : {}")
                } else {
                    frontend::gettext("Sauvegardé : {}")
                };
                preview::notify(
                    state,
                    widgets,
                    &message.replace("{}", &path.display().to_string()),
                );
            }
            Err(e) => {
                let message = if svg {
                    frontend::gettext("Erreur d'écriture SVG : {e}").replace("{e}", &e)
                } else {
                    frontend::gettext("Erreur de sauvegarde : {e}").replace("{e}", &e)
                };
                preview::notify_error(state, widgets, &message);
            }
        },
    }
}

fn is_current(state: &Rc<RefCell<State>>, generation: u64) -> bool {
    state.borrow().generation.load(Ordering::Acquire) == generation
}

fn can_publish_result(state: &Rc<RefCell<State>>, generation: u64) -> bool {
    let st = state.borrow();
    st.generation.load(Ordering::Acquire) == generation && !st.cancel.load(Ordering::SeqCst)
}

fn handle_compute_failure(
    generation: u64,
    message: String,
    cancelled: bool,
    state: &Rc<RefCell<State>>,
    widgets: &Rc<Widgets>,
) {
    if !is_current(state, generation) {
        return;
    }
    let mut error = None;
    {
        let mut st = state.borrow_mut();
        st.computing = false;
        st.compute_start = None;
        // A cancelled preview must not disarm a full pass requested
        // in the meantime; `maybe_restart` needs that flag.
        if !st.restart_pending {
            st.final_pass = false;
        }
        if cancelled && st.user_cancelled {
            st.status = frontend::gettext("Calcul annulé.").to_string();
        } else if !cancelled {
            st.status = message.clone();
            error = Some(message);
        }
        // Keep the Stop flag until `maybe_restart` has applied its guard.
    }
    preview::refresh_actions(state, widgets);
    preview::update_status_labels(state, widgets);
    if let Some(error) = error {
        preview::notify_error(state, widgets, &error);
    }
    maybe_restart(state, widgets);
    state.borrow_mut().user_cancelled = false;
}

fn take_restart_request(st: &mut State) -> bool {
    if st.user_cancelled {
        st.restart_pending = false;
        false
    } else {
        std::mem::take(&mut st.restart_pending)
    }
}

fn maybe_restart(state: &Rc<RefCell<State>>, widgets: &Rc<Widgets>) {
    let restart = take_restart_request(&mut state.borrow_mut());
    if restart {
        // `final_pass` is kept across the stale result that ended the
        // previous worker: `start_compute` reads it to choose the resolution
        // of this new compute.
        start_compute(state, widgets);
    }
}

/// Body of the compute thread.
#[allow(clippy::too_many_arguments)]
fn run_worker(
    src: Arc<RgbImage>,
    params: FilterParams,
    params_revision: u64,
    density: Option<Arc<Vec<f32>>>,
    cancel: Arc<AtomicBool>,
    generation: u64,
    tx: async_channel::Sender<Msg>,
    full_resolution: bool,
    scale: f32,
) {
    let src = worker_source(src, scale);
    let started = Instant::now();
    let elapsed = || started.elapsed().as_millis() as u64;

    if params.transparent || params.algorithm == Algorithm::Halftone {
        match filter::apply_rgba_with_cancel(src.as_ref(), &params, &cancel) {
            Ok((image, dots)) => {
                let msg = if cancel.load(Ordering::SeqCst) {
                    Msg::Failed {
                        generation,
                        message: frontend::gettext("Annulé").to_string(),
                        cancelled: true,
                    }
                } else {
                    Msg::Done {
                        generation,
                        params_revision,
                        image,
                        dots,
                        elapsed_ms: elapsed(),
                        full_resolution,
                    }
                };
                let _ = tx.send_blocking(msg);
            }
            Err(e) => {
                let _ = tx.send_blocking(Msg::Failed {
                    generation,
                    message: frontend::gettext("Erreur : {e}").replace("{e}", &e.to_string()),
                    cancelled: cancel.load(Ordering::SeqCst) || filter::is_cancelled(&e),
                });
            }
        }
        return;
    }

    let mut last_preview = Instant::now();
    let mut publish = |iter: usize, total: usize, preview: &RgbImage| {
        if cancel.load(Ordering::SeqCst) {
            return;
        }
        let _ = tx.send_blocking(Msg::Progress {
            generation,
            done: iter,
            total,
        });
        if iter == total || last_preview.elapsed() >= Duration::from_millis(100) {
            let _ = tx.send_blocking(Msg::Preview {
                generation,
                image: frontend::rgb_to_rgba_opaque(preview),
            });
            last_preview = Instant::now();
        }
    };

    // Defensive check: a stale cache from another resolution or image must
    // never make a render fail with "density map invalide".
    let expected_len = (src.width() as usize).saturating_mul(src.height() as usize);
    let result = if let Some(density) = density
        .as_deref()
        .filter(|density| density.len() == expected_len)
    {
        filter::apply_with_progress_cached(src.as_ref(), &params, &cancel, density, &mut publish)
    } else {
        filter::apply_with_progress(src.as_ref(), &params, &cancel, &mut publish)
    };

    match result {
        Ok((dst, dots)) => {
            let cancelled = cancel.load(Ordering::SeqCst);
            let _ = tx.send_blocking(if cancelled {
                Msg::Failed {
                    generation,
                    message: String::new(),
                    cancelled: true,
                }
            } else {
                Msg::Done {
                    generation,
                    params_revision,
                    image: frontend::rgb_to_rgba_opaque(&dst),
                    dots,
                    elapsed_ms: elapsed(),
                    full_resolution,
                }
            });
        }
        Err(e) => {
            let _ = tx.send_blocking(Msg::Failed {
                generation,
                message: frontend::gettext("Erreur : {e}").replace("{e}", &e.to_string()),
                cancelled: cancel.load(Ordering::SeqCst) || filter::is_cancelled(&e),
            });
        }
    }
}

/// SVG export of the current dots (used by the menu and the shortcuts).
pub(crate) fn save_svg_quick(state: &Rc<RefCell<State>>, widgets: &Rc<Widgets>) {
    let Some(path) =
        state.borrow().src_path.as_ref().map(|source| {
            source.with_file_name(frontend::derived_export_name(Some(source), "svg"))
        })
    else {
        preview::notify(state, widgets, &frontend::msg::open_first());
        return;
    };
    // No file chooser: the confirmation happens here. Same reason for cloning
    // the path as above.
    let (destination, s, w) = (path.clone(), Rc::clone(state), Rc::clone(widgets));
    crate::confirm::confirm_overwrite(widgets, &path, move || {
        crate::files::save_svg(destination, &s, &w)
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::assert_matches;

    /// Partial resets must touch only their own section.
    #[test]
    fn reset_targets_are_scoped() {
        let default = FilterParams::default();
        let tuned = FilterParams {
            algorithm: Algorithm::Grid,
            num_points: 4242,
            dot_shape: filter::DotShape::Square,
            palette_size: Some(5),
            bg_color: [1, 2, 3],
            gamma_correct: true,
            rng_seed: Some(7),
            transparent: true,
            ..FilterParams::default()
        };

        let algorithm = with_section_defaults(&tuned, ResetTarget::Algorithm);
        assert_eq!(algorithm.num_points, default.num_points);
        assert_eq!(
            algorithm.dot_shape, tuned.dot_shape,
            "la forme est conservée"
        );
        assert_eq!(algorithm.bg_color, tuned.bg_color, "le fond est conservé");

        let shape = with_section_defaults(&tuned, ResetTarget::Shape);
        assert_eq!(shape.dot_shape, default.dot_shape);
        assert_eq!(shape.palette_size, default.palette_size);
        assert_eq!(
            shape.num_points, tuned.num_points,
            "la densité est conservée"
        );

        let render = with_section_defaults(&tuned, ResetTarget::Render);
        assert_eq!(render.bg_color, default.bg_color);
        assert_eq!(render.gamma_correct, default.gamma_correct);
        assert_eq!(render.rng_seed, default.rng_seed);
        assert_eq!(
            render.algorithm, tuned.algorithm,
            "l'algorithme est conservé"
        );
    }

    /// Built-in presets must stay acceptable to the pipeline.
    #[test]
    fn halftone_presets_carry_a_mode() {
        for preset in filter::builtin_presets() {
            if preset.params.algorithm == Algorithm::Halftone {
                assert_matches!(
                    preset.params.halftone,
                    filter::HalftoneMode::Cmyk { .. } | filter::HalftoneMode::Dominant { .. }
                );
            }
        }
    }

    #[test]
    fn folder_navigation_wraps() {
        // `step_folder` does nothing without a folder: here we check the
        // index computation used by navigation.
        let len = 3usize;
        let index = 2usize;
        for delta in [1, -1] {
            let next = (index as i32 + delta).rem_euclid(len as i32) as usize;
            assert!(next < len);
        }
        assert_eq!((2i32 + 1).rem_euclid(3) as usize, 0);
        assert_eq!((0i32 - 1).rem_euclid(3) as usize, 2);
    }

    #[test]
    fn variance_ticks_only_mark_density_for_the_shared_debounce() {
        let (tx, _rx) = async_channel::unbounded();
        let state = Rc::new(RefCell::new(State::new(tx)));
        queue_density(&state);
        assert!(!state.borrow().density_pending, "aucune image chargée");

        state.borrow_mut().src_rgb = Some(Arc::new(RgbImage::new(8, 6)));
        state.borrow_mut().density_data = Some(Arc::new(vec![0.5; 48]));
        state.borrow_mut().density_scale = 1.0;
        queue_density(&state);
        queue_density(&state);
        assert!(state.borrow().density_pending);
        assert!(
            state.borrow().density_data.is_none(),
            "le cache de densité doit être invalidé dès le changement de sensibilité"
        );
        assert_eq!(state.borrow().density_scale, 0.0);
        assert_eq!(
            state.borrow().density_generation.load(Ordering::Acquire),
            2,
            "chaque changement invalide les anciens workers, aucun worker n'est lancé avant le debounce"
        );
        assert!(state.borrow().density_cancel.load(Ordering::SeqCst));
    }

    #[test]
    fn workers_downsample_only_when_needed() {
        let source = Arc::new(RgbImage::new(8, 6));
        let full = worker_source(Arc::clone(&source), 1.0);
        assert!(Arc::ptr_eq(&full, &source));

        let preview = worker_source(source, 0.5);
        assert_eq!(preview.dimensions(), (4, 3));
    }

    #[test]
    fn stop_blocks_a_pending_restart() {
        let (tx, _rx) = async_channel::unbounded();
        let mut state = State::new(tx);
        state.restart_pending = true;
        assert!(take_restart_request(&mut state));
        assert!(!state.restart_pending);

        state.restart_pending = true;
        state.user_cancelled = true;
        assert!(!take_restart_request(&mut state));
        assert!(!state.restart_pending);
    }

    #[test]
    fn result_publication_rejects_cancellation_and_old_generations() {
        let (tx, _rx) = async_channel::unbounded();
        let state = Rc::new(RefCell::new(State::new(tx)));
        state.borrow().generation.store(3, Ordering::Release);

        assert!(can_publish_result(&state, 3));
        assert!(!can_publish_result(&state, 2));
        state.borrow().cancel.store(true, Ordering::SeqCst);
        assert!(!can_publish_result(&state, 3));
    }
}
