//! High-level application state: loading, undo/redo history.

use eframe::egui;
use image::ImageReader;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use super::App;
use super::HistoryEntry;
use super::LoadSlot;
use super::format::describe_parameter_change;
use super::io;
use pointimg::filter::{self, FilterParams};
use pointimg::frontend;
use pointimg::frontend::{IMAGE_EXTENSIONS, describe_image_size};

impl App {
    // ─── Images ──────────────────────────────────────────────────────────────

    pub(crate) fn choose_image(&mut self, ctx: &egui::Context) {
        let mut dialog =
            rfd::FileDialog::new().add_filter(frontend::gettext("Images"), &IMAGE_EXTENSIONS);
        if let Some(folder) = self.initial_folder() {
            dialog = dialog.set_directory(folder);
        }
        if let Some(path) = dialog.pick_file() {
            self.load_image(path, ctx);
        }
    }

    pub(crate) fn choose_folder(&mut self, ctx: &egui::Context) {
        let mut dialog = rfd::FileDialog::new();
        if let Some(folder) = self.initial_folder() {
            dialog = dialog.set_directory(folder);
        }
        if let Some(path) = dialog.pick_folder() {
            self.open_folder(path, ctx);
        }
    }

    /// Folder offered by default: that of the last image or export.
    fn initial_folder(&self) -> Option<PathBuf> {
        self.last_dir.clone().or_else(|| {
            self.src_path
                .as_ref()
                .and_then(|p| p.parent().map(Path::to_path_buf))
        })
    }

    /// Loads the first image of a folder and enables `←`/`→` navigation.
    pub(crate) fn open_folder(&mut self, path: PathBuf, ctx: &egui::Context) {
        // The sweep and its messages come from `frontend`, shared with GTK.
        let images = match frontend::collect_folder_images(&path) {
            Ok(images) => images,
            Err(e) => {
                self.notify_error(e.to_string());
                return;
            }
        };
        self.last_dir = Some(path);
        self.folder_images = images;
        self.folder_index = Some(0);
        let first = self.folder_images[0].clone();
        self.load_image(first, ctx);
    }

    /// Next (`delta > 0`) or previous image in the current folder.
    pub(crate) fn step_folder(&mut self, delta: i32, ctx: &egui::Context) {
        let target = {
            let (Some(index), len) = (self.folder_index, self.folder_images.len()) else {
                return;
            };
            if len < 2 {
                return;
            }
            let next = (index as i32 + delta).rem_euclid(len as i32) as usize;
            self.folder_images[next].clone()
        };
        self.load_image(target, ctx);
    }

    pub(crate) fn folder_position(&self) -> Option<(usize, usize)> {
        self.folder_index
            .map(|index| (index + 1, self.folder_images.len()))
    }

    /// Short description of the current image ("1400×1050 · 1.5 Mpx").
    pub(crate) fn image_info(&self) -> Option<String> {
        let src = self.src_rgb.as_ref()?;
        Some(describe_image_size(src.width(), src.height()))
    }

    pub(crate) fn load_image(&mut self, path: PathBuf, ctx: &egui::Context) {
        if let Some(index) = self
            .folder_images
            .iter()
            .position(|candidate| candidate == &path)
        {
            self.folder_index = Some(index);
        }
        let generation = self.load_generation.fetch_add(1, Ordering::AcqRel) + 1;
        // Clear under the same lock used by publishers. Together with the
        // generation check in `publish_load_result`, an older loader can no
        // longer overwrite a newer request in the check-then-write window.
        *self.load_slot.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.status = frontend::gettext("Chargement de l'image…").to_string();
        let slot = Clone::clone(&self.load_slot);
        let load_generation = Clone::clone(&self.load_generation);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let result = load_from_disk(&path);
            publish_load_result(&slot, &load_generation, generation, result);
            ctx.request_repaint();
        });
    }

    /// Applies a decoded image once the background loader has finished.
    pub(crate) fn poll_load_result(&mut self, ctx: &egui::Context) {
        let outcome = self
            .load_slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let Some((generation, result)) = outcome else {
            return;
        };
        if generation != self.load_generation.load(Ordering::Acquire) {
            return;
        }
        match result {
            Ok(loaded) => self.finish_load(loaded, ctx),
            Err(e) => self.notify_error(e),
        }
    }

    fn finish_load(&mut self, loaded: super::LoadedImage, ctx: &egui::Context) {
        let super::LoadedImage {
            path,
            image,
            original_dimensions,
            profile_converted,
            was_resized,
            source_size,
        } = loaded;
        // Invalidate workers before replacing the source. An old worker may
        // still be unwinding, but it must not publish its result.
        self.compute_generation.fetch_add(1, Ordering::AcqRel);
        // A new image invalidates any pending Stop: the loader starts its own
        // compute right after this.
        self.user_cancelled = false;
        self.cancel.store(true, Ordering::Release);
        self.finalize_at = None;
        self.final_pass = false;
        let rgb = filter::flatten_to_rgb(&image, self.params.bg_color);
        self.density_image = None;
        self.density_texture = None;
        self.src_dynamic = Some(image);
        self.src_rgb = Some(rgb);
        self.src_path = Some(path.clone());
        // Recent image: the welcome state offers it on the next launch.
        // GTK reads the same information in the desktop manager; egui has
        // no equivalent and keeps its own list.
        if let Some(prefs) = self.prefs.as_mut() {
            prefs.push_recent(&path);
        }
        // Size of the original file: it is the reference against which the
        // export size is compared.
        self.source_size = source_size;
        self.export_sizes = None;
        self.src_texture = None;
        self.result_texture = None;
        *self.result.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.result_revision.fetch_add(1, Ordering::Release);
        *self.last_dots.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.history.clear();
        self.future.clear();
        self.last_committed = Some(self.params.clone());
        self.status = if was_resized {
            frontend::gettext(
                "Image chargée et réduite de {}x{} à {}x{} pour respecter la mémoire.",
            )
            .replacen("{}", &original_dimensions.0.to_string(), 1)
            .replacen("{}", &original_dimensions.1.to_string(), 1)
            .replacen(
                "{}",
                &self
                    .src_rgb
                    .as_ref()
                    .map_or(0, |image| image.width())
                    .to_string(),
                1,
            )
            .replacen(
                "{}",
                &self
                    .src_rgb
                    .as_ref()
                    .map_or(0, |image| image.height())
                    .to_string(),
                1,
            )
        } else if profile_converted {
            frontend::gettext("Profil ICC converti vers sRGB.").to_string()
        } else {
            frontend::gettext("Image chargée : {}").replace("{}", &path.display().to_string())
        };
        self.start_density_compute(ctx);
        self.start_compute(ctx);
    }

    // ─── Presets ─────────────────────────────────────────────────────────────

    /// User-requested cancellation (Stop button, `Esc`, palette command).
    ///
    /// Unlike the cancel-and-restart of a parameter change, no new compute is
    /// launched when the worker stops: `user_cancelled` tells
    /// `handle_cancel_and_debounce` to leave the result alone.
    pub(crate) fn cancel_compute(&mut self) {
        let computing = self.computing.load(Ordering::Relaxed);
        // Like GTK, Stop also cancels the waiting work: a pending debounce,
        // the automatic finalization and the density recomputation.
        let pending = computing
            || self.last_param_change.is_some()
            || self.finalize_at.is_some()
            || self.density_pending;
        if !pending {
            return;
        }
        self.user_cancelled = true;
        self.status = if computing {
            frontend::gettext("Annulation…").to_string()
        } else {
            frontend::gettext("Calcul annulé.").to_string()
        };
        // Synchronize with the worker's final check-and-write. The worker
        // holds this lock while publishing; raising cancellation under the
        // same lock makes the boundary unambiguous.
        let _publication = self.result.lock().unwrap_or_else(|e| e.into_inner());
        self.cancel.store(true, Ordering::Release);
        // Neither the debounce, the pending finalization nor a stale density
        // map may resurrect a compute the user explicitly stopped.
        self.last_param_change = None;
        self.finalize_at = None;
        self.density_pending = false;
        self.density_cancel.store(true, Ordering::Release);
    }

    /// Cancels then restarts the current compute (the new compute takes over).
    pub(crate) fn trigger_compute(&mut self, ctx: &egui::Context) {
        if self.computing.load(Ordering::Relaxed) {
            // Cancel the compute in progress, then restart. This is not a user
            // "Stop": the pending result must still be replaced.
            self.user_cancelled = false;
            self.cancel.store(true, Ordering::Relaxed);
            // The cached dots belong to the previous parameter set and must not
            // be offered for SVG export while the replacement is pending.
            *self.last_dots.lock().unwrap_or_else(|e| e.into_inner()) = None;
            return;
        }
        self.start_compute(ctx);
    }

    /// Applies a built-in preset ( undoable like any other change).
    pub(crate) fn apply_preset(&mut self, index: usize, ctx: &egui::Context) {
        let Some(preset) = filter::builtin_presets().into_iter().nth(index) else {
            return;
        };
        if self.params == preset.params {
            return;
        }
        self.params = preset.params;
        self.commit_history();
        self.refresh_src_rgb(ctx);
        self.on_params_changed(ctx);
        self.notify(frontend::gettext("Preset « {} » appliqué.").replace("{}", preset.name));
    }

    /// Index of the preset matching the current settings exactly.
    pub(crate) fn preset_index(&self) -> Option<usize> {
        frontend::matching_preset_index(&self.params)
    }

    pub(crate) fn cycle_preset(&mut self, delta: i32, ctx: &egui::Context) {
        let total = filter::builtin_presets().len() as i32;
        if total == 0 {
            return;
        }
        // `-1` stands for "Personnalisé"; `rem_euclid(total)` wraps both ends,
        // so the preset after the last one is the first one again.
        let current = self.preset_index().map_or(-1, |index| index as i32);
        let next = (current + delta).rem_euclid(total);
        self.apply_preset(next as usize, ctx);
    }

    /// Draws a new random seed and restarts the compute.
    pub(crate) fn vary_seed(&mut self, ctx: &egui::Context) {
        // Same draw as GTK, hence a single definition (see `frontend`).
        self.params.rng_seed = Some(frontend::random_seed());
        self.on_params_changed(ctx);
    }

    // ─── Presets (files) ─────────────────────────────────────────────────────

    pub(crate) fn load_preset(&mut self, path: PathBuf, ctx: &egui::Context) {
        match frontend::load_preset(&path) {
            Ok(params) => {
                self.params = params;
                self.refresh_src_rgb(ctx);
                self.on_params_changed(ctx);
                self.notify(
                    frontend::gettext("Preset chargé : {}")
                        .replace("{}", &path.display().to_string()),
                );
            }
            Err(e) => self.notify_error(
                frontend::gettext("Erreur chargement preset : {e}").replace("{e}", &e.to_string()),
            ),
        }
    }

    pub(crate) fn save_preset(&mut self, path: PathBuf) {
        let path = frontend::ensure_toml_extension(path);
        if !io::confirm_overwrite(&path) {
            self.notify(frontend::msg::save_cancelled());
            return;
        }
        match frontend::save_preset(&path, &self.params) {
            Ok(()) => self.notify(
                frontend::gettext("Preset sauvegardé : {}")
                    .replace("{}", &path.display().to_string()),
            ),
            Err(e) => self.notify_error(
                frontend::gettext("Erreur sauvegarde preset : {e}").replace("{e}", &e.to_string()),
            ),
        }
    }

    // ─── History ─────────────────────────────────────────────────────────────

    /// Commit of a new state into the history (undo stack). The redo stack is
    /// reset to zero. We avoid pushing consecutive identical entries
    /// (e.g.: endless drag of the same slider).
    pub(crate) fn commit_history(&mut self) {
        let cur = self.params.clone();
        if let Some(last) = &self.last_committed
            && last == &cur
        {
            return;
        }
        // Ceiling at 50 entries (FIFO).
        if self.history.len() >= 50 {
            self.history.remove(0);
        }
        if let Some(p) = self.last_committed.take() {
            let label = describe_parameter_change(&p, &cur);
            self.history.push(HistoryEntry { params: p, label });
        }
        self.last_committed = Some(cur);
        self.future.clear();
    }

    /// `Ctrl+Z`: restores the previous FilterParams.
    pub(crate) fn undo(&mut self, ctx: &egui::Context) {
        if self.pending_commit {
            self.commit_history();
            self.pending_commit = false;
        }
        let Some(prev) = self.history.pop() else {
            self.notify(frontend::msg::nothing_to_undo());
            return;
        };
        if let Some(prev_committed) = self.last_committed.take() {
            self.future.push(HistoryEntry {
                params: prev_committed,
                label: frontend::gettext("État annulé").to_string(),
            });
        }
        self.last_committed = Some(prev.params.clone());
        self.params = prev.params;
        // `bg_color` may differ: the flattened source must match the restored
        // parameters (same rebuild as `apply_preset`/`reset_params`).
        self.refresh_src_rgb(ctx);
        if self.computing.load(Ordering::Relaxed) {
            self.cancel.store(true, Ordering::Relaxed);
        }
        self.on_params_changed(ctx);
        self.notify(frontend::msg::undone());
    }

    /// `Ctrl+Y` (or `Ctrl+Shift+Z`): restores the next state.
    pub(crate) fn redo(&mut self, ctx: &egui::Context) {
        let Some(next) = self.future.pop() else {
            self.notify(frontend::msg::nothing_to_redo());
            return;
        };
        if let Some(prev_committed) = self.last_committed.take() {
            self.history.push(HistoryEntry {
                params: prev_committed,
                label: frontend::gettext("État rétabli").to_string(),
            });
        }
        self.last_committed = Some(next.params.clone());
        self.params = next.params;
        // `bg_color` may differ: rebuild the flattened source as for undo.
        self.refresh_src_rgb(ctx);
        if self.computing.load(Ordering::Relaxed) {
            self.cancel.store(true, Ordering::Relaxed);
        }
        self.on_params_changed(ctx);
        self.notify(frontend::msg::redone());
    }

    /// Resets every setting to its default. Goes through the history so it stays
    /// undoable (`Ctrl+Z`).
    pub(crate) fn reset_params(&mut self, ctx: &egui::Context) {
        if self.params == FilterParams::default() {
            self.notify(frontend::msg::already_default());
            return;
        }
        self.params = FilterParams::default();
        self.commit_history();
        // `bg_color` changed: the flattened source must be rebuilt.
        self.refresh_src_rgb(ctx);
        self.on_params_changed(ctx);
        self.notify(frontend::gettext("Réglages réinitialisés."));
    }

    // ─── Zoom ────────────────────────────────────────────────────────────────

    pub(crate) fn current_zoom(&self) -> f32 {
        if self.zoom_fit {
            self.effective_zoom
        } else {
            self.zoom
        }
    }

    /// Changes the zoom while leaving "Fit" mode.
    pub(crate) fn set_zoom(&mut self, value: f32) {
        self.zoom = value.clamp(frontend::ZOOM_MIN, frontend::ZOOM_MAX);
        self.zoom_fit = false;
    }

    // ─── Misc ────────────────────────────────────────────────────────────────

    /// Rebuilds `src_rgb` from `src_dynamic` if bg_color has changed.
    pub(crate) fn refresh_src_rgb(&mut self, ctx: &egui::Context) {
        if let Some(img) = &self.src_dynamic {
            let new_rgb = filter::flatten_to_rgb(img, self.params.bg_color);
            self.density_image = None;
            self.density_texture = None;
            self.src_rgb = Some(new_rgb);
            self.src_texture = None;
            self.start_density_compute(ctx);
        }
    }
}

/// Publishes a load only while its generation is still the newest.
///
/// The current-generation check and the write share the slot lock. A request
/// increments the counter before clearing that same slot, so either an old
/// writer runs first and is cleared, or it observes the new counter and is
/// rejected.
fn publish_load_result(
    slot: &LoadSlot,
    current_generation: &std::sync::atomic::AtomicU64,
    generation: u64,
    result: Result<super::LoadedImage, String>,
) -> bool {
    let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
    let is_newest = slot
        .as_ref()
        .is_none_or(|(published, _)| generation >= *published);
    if !is_newest || current_generation.load(Ordering::Acquire) != generation {
        return false;
    }
    *slot = Some((generation, result));
    true
}

/// Reads and decodes an image for the background loader.
///
/// The dimensions are read before the full decode so that an empty image is
/// rejected with a precise message, and so the status can report the original
/// size even when the pipeline downsizes the image.
fn load_from_disk(path: &Path) -> Result<super::LoadedImage, String> {
    let dimensions = ImageReader::open(path)
        .map_err(|e| {
            frontend::gettext("Erreur lecture dimensions : {e}").replace("{e}", &e.to_string())
        })?
        .into_dimensions()
        .map_err(|e| {
            frontend::gettext("Erreur lecture dimensions : {e}").replace("{e}", &e.to_string())
        })?;
    if dimensions.0 == 0 || dimensions.1 == 0 {
        return Err(frontend::msg::empty_image(dimensions.0, dimensions.1));
    }
    let (image, profile_converted, was_resized) = pointimg::color::decode_to_srgb(path, "auto")
        .map_err(|e| frontend::gettext("Erreur chargement : {e}").replace("{e}", &e.to_string()))?;
    Ok(super::LoadedImage {
        path: path.to_path_buf(),
        image,
        original_dimensions: dimensions,
        profile_converted,
        was_resized,
        source_size: std::fs::metadata(path).ok().map(|meta| meta.len()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::GenericImageView;

    #[test]
    fn background_loader_reads_dimensions_and_pixels() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("source.png");
        image::RgbImage::from_pixel(32, 24, image::Rgb([12, 34, 56]))
            .save(&path)
            .unwrap();

        let loaded = load_from_disk(&path).expect("image valide");
        assert_eq!(loaded.original_dimensions, (32, 24));
        assert_eq!(loaded.image.dimensions(), (32, 24));
        assert!(!loaded.was_resized);
        assert!(loaded.source_size.unwrap() > 0);
    }

    #[test]
    fn background_loader_reports_a_readable_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("missing.png");
        let error = load_from_disk(&path).err().expect("erreur attendue");
        assert!(!error.is_empty(), "le chargeur doit expliquer l'échec");
    }

    #[test]
    fn cancel_stops_pending_debounce_finalization_and_density() {
        let mut app = App {
            src_rgb: Some(image::RgbImage::new(4, 4)),
            last_param_change: Some(std::time::Instant::now()),
            finalize_at: Some(std::time::Instant::now()),
            density_pending: true,
            ..App::default()
        };

        app.cancel_compute();

        assert!(app.user_cancelled);
        assert!(app.last_param_change.is_none());
        assert!(app.finalize_at.is_none());
        assert!(!app.density_pending);
        assert!(app.cancel.load(Ordering::Acquire));
        assert!(app.density_cancel.load(Ordering::Acquire));

        // With nothing pending, the command stays a no-op.
        app.cancel.store(false, Ordering::Release);
        app.user_cancelled = false;
        app.cancel_compute();
        assert!(!app.user_cancelled);
    }

    #[test]
    fn load_publication_rejects_an_obsolete_generation() {
        let current = std::sync::atomic::AtomicU64::new(1);
        let slot: LoadSlot = Default::default();

        assert!(publish_load_result(
            &slot,
            &current,
            1,
            Err("first".to_string()),
        ));
        current.store(2, Ordering::Release);
        assert!(publish_load_result(
            &slot,
            &current,
            2,
            Err("second".to_string()),
        ));

        // Simulate an older worker finishing after the newer publication.
        assert!(!publish_load_result(
            &slot,
            &current,
            1,
            Err("stale".to_string()),
        ));
        let published = slot.lock().unwrap();
        let (generation, result) = published.as_ref().expect("résultat publié");
        assert_eq!(*generation, 2);
        assert!(matches!(result, Err(message) if message == "second"));
    }
}
