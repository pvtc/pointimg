//! Compute workers: filter and density map, outside the GUI thread.

use eframe::egui;
use image::RgbImage;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::App;
use super::convert::rgb_to_rgba_opaque;
use super::format::generation_is_current;
use pointimg::filter::{self, Algorithm, FilterParams};
use pointimg::frontend;

/// Set of communication channels shared between the GUI thread and a compute
/// worker (freezes the `Arc::clone`s of `start_compute`).
struct ComputeChannels {
    result: Arc<Mutex<Option<Arc<image::RgbaImage>>>>,
    result_revision: Arc<std::sync::atomic::AtomicU64>,
    result_params_revision: Arc<AtomicU64>,
    last_dots: Arc<Mutex<Option<Vec<filter::Dot>>>>,
    progress: Arc<Mutex<(usize, usize)>>,
    computing: Arc<std::sync::atomic::AtomicBool>,
    cancel: Arc<std::sync::atomic::AtomicBool>,
    status_err: Arc<Mutex<Option<String>>>,
    result_is_final: Arc<std::sync::atomic::AtomicBool>,
}

impl App {
    /// Starts a compute. In quick preview mode the image is downsampled;
    /// `full_resolution` tells whether the result will be exportable as is.
    pub(crate) fn start_compute(&mut self, ctx: &egui::Context) {
        // Any request for a new compute supersedes a pending "Stop": only the
        // explicit cancellation path (`cancel_compute`) keeps the flag set.
        self.user_cancelled = false;
        self.invalidate_result();
        if self.computing.load(Ordering::Acquire) {
            self.cancel.store(true, Ordering::Release);
            return;
        }
        let full_resolution = self.computes_full_resolution();
        let Some(src) = self.compute_source() else {
            return;
        };
        let params = self.params.clone();
        let params_revision = Arc::clone(&self.params_revision);
        let expected_params_revision = params_revision.load(Ordering::Acquire);
        // The density map is only reusable by a compute of the same resolution.
        // Like GTK, the final pass uses the full-resolution scale (1.0).
        let scale = frontend::compute_scale(self.final_pass, self.quality);
        let density_data = if (self.density_scale - scale).abs() < f32::EPSILON {
            Arc::clone(&self.density_data)
        } else {
            Arc::new(Mutex::new(None))
        };
        let compute_generation = Arc::clone(&self.compute_generation);
        let ctx = ctx.clone();
        let generation = compute_generation.fetch_add(1, Ordering::AcqRel) + 1;
        let channels = ComputeChannels {
            result: Arc::clone(&self.result),
            result_revision: Arc::clone(&self.result_revision),
            result_params_revision: Arc::clone(&self.result_params_revision),
            last_dots: Arc::clone(&self.last_dots),
            progress: Arc::clone(&self.progress),
            computing: Arc::clone(&self.computing),
            cancel: Arc::clone(&self.cancel),
            status_err: Arc::clone(&self.compute_error),
            result_is_final: Arc::clone(&self.result_is_final),
        };

        channels.computing.store(true, Ordering::Relaxed);
        channels.cancel.store(false, Ordering::Relaxed);
        *self.progress.lock().unwrap_or_else(|e| e.into_inner()) = (0, params.iterations);
        self.status = if full_resolution {
            frontend::msg::computing().to_string()
        } else {
            frontend::gettext("Aperçu rapide en cours…").to_string()
        };
        self.compute_start = Some(Instant::now());
        self.last_param_change = None;

        std::thread::spawn(move || {
            run_compute_worker(
                src,
                params,
                channels,
                density_data,
                compute_generation,
                generation,
                params_revision,
                expected_params_revision,
                full_resolution,
                ctx,
            );
        });
    }

    pub(crate) fn start_density_compute(&mut self, ctx: &egui::Context) {
        let Some(src) = self.compute_source() else {
            return;
        };
        // Same rule as `start_compute`: the final pass works on the full image.
        // The worker publishes this scale with its result so that the map can
        // later be reused only by computes of the same resolution.
        let scale = frontend::compute_scale(self.final_pass, self.quality);
        let sensitivity = self.params.variance_sensitivity;
        let result = Arc::clone(&self.density_result);
        let data = Arc::clone(&self.density_data);
        let density_generation = Arc::clone(&self.density_generation);
        let ctx = ctx.clone();
        let generation = density_generation.fetch_add(1, Ordering::AcqRel) + 1;
        *result.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *data.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.density_scale = 0.0;
        std::thread::spawn(move || {
            let (w, h) = src.dimensions();
            let density = filter::compute_density_map(&src, sensitivity);
            if density_generation.load(Ordering::Acquire) == generation {
                // Build the image before moving `density` into the `Arc`: avoids
                // a full clone of the density map (up to ~33 MB).
                let image = filter::density_to_image(&density, w, h);
                *data.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(density));
                *result.lock().unwrap_or_else(|e| e.into_inner()) = Some((image, scale));
                ctx.request_repaint();
            }
        });
    }
}

/// Body of the compute worker (executed outside the GUI thread).
#[allow(clippy::too_many_arguments)]
fn run_compute_worker(
    src: RgbImage,
    params: FilterParams,
    channels: ComputeChannels,
    density_data: Arc<Mutex<Option<Arc<Vec<f32>>>>>,
    compute_generation: Arc<std::sync::atomic::AtomicU64>,
    generation: u64,
    params_revision: Arc<AtomicU64>,
    expected_params_revision: u64,
    full_resolution: bool,
    ctx: egui::Context,
) {
    let iters = params.iterations;
    // The displayed result is no longer considered final while a quick preview
    // is in flight: the export stays blocked until the full resolution pass.
    let ComputeChannels {
        result,
        result_revision,
        result_params_revision,
        last_dots,
        progress,
        computing,
        cancel,
        status_err,
        result_is_final,
    } = channels;
    // Throttle preview cloning to at most once per 100ms to avoid
    // cloning a full image (potentially 36MB on 4K) at every iteration
    let mut last_preview = Instant::now();
    let preview_interval = Duration::from_millis(100);

    // A failure is only surfaced if this generation still owns the result and
    // the user did not cancel it in the meantime.
    let report_failure = |error: &dyn std::fmt::Display| {
        if generation_is_current(&compute_generation, generation) && !cancel.load(Ordering::Relaxed)
        {
            *status_err.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(frontend::gettext("Erreur : {e}").replace("{e}", &error.to_string()));
        }
    };

    // Halftone + transparent: no progressive preview, we call apply_rgba once
    // and convert to RGBA for storage.
    if params.transparent || params.algorithm == Algorithm::Halftone {
        let res = filter::apply_rgba(&src, &params);
        match res {
            Ok((dst_rgba, dots)) => {
                // `apply_rgba` has no cancel token: without this check the
                // result of a cancelled compute would still be published (as
                // in the GTK worker). A generation change alone is not enough
                // when the user just pressed Stop.
                if generation_is_current(&compute_generation, generation)
                    && !cancel.load(Ordering::Relaxed)
                    && params_revision.load(Ordering::Acquire) == expected_params_revision
                {
                    // Publish at least once so that the GUI sees a preview.
                    *progress.lock().unwrap_or_else(|e| e.into_inner()) = (1, 1);
                    *result.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(dst_rgba));
                    result_revision.fetch_add(1, Ordering::Release);
                    result_params_revision.store(expected_params_revision, Ordering::Release);
                    *last_dots.lock().unwrap_or_else(|e| e.into_inner()) = Some(dots);
                    result_is_final.store(full_resolution, Ordering::Release);
                }
            }
            Err(e) => report_failure(&e),
        }
        computing.store(false, Ordering::Release);
        ctx.request_repaint();
        return;
    }

    let publish_preview = |iter: usize,
                           total: usize,
                           preview: &RgbImage,
                           result: &Arc<Mutex<Option<Arc<image::RgbaImage>>>>,
                           result_revision: &Arc<std::sync::atomic::AtomicU64>,
                           last_preview: &mut Instant,
                           ctx: &egui::Context| {
        if !generation_is_current(&compute_generation, generation) {
            return;
        }
        *progress.lock().unwrap_or_else(|e| e.into_inner()) = (iter, total);
        let now = Instant::now();
        // Always clone on last iteration, throttle intermediate previews
        if iter == total || now.duration_since(*last_preview) >= preview_interval {
            *result.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(Arc::new(rgb_to_rgba_opaque(preview)));
            result_revision.fetch_add(1, Ordering::Release);
            *last_preview = now;
            ctx.request_repaint();
        }
    };

    let cached_density = density_data
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    // A cached map is only usable at the exact resolution of this compute.
    // Even with the shared scale bookkeeping, a stale worker may publish a
    // map computed for another image/quality; ignoring it is cheaper and
    // safer than failing the whole render.
    let expected_len = (src.width() as usize).saturating_mul(src.height() as usize);
    let res = if let Some(density) = cached_density
        .as_deref()
        .filter(|density| density.len() == expected_len)
    {
        filter::apply_with_progress_cached(
            &src,
            &params,
            &cancel,
            density,
            |iter, total, preview: &RgbImage| {
                publish_preview(
                    iter,
                    total,
                    preview,
                    &result,
                    &result_revision,
                    &mut last_preview,
                    &ctx,
                );
            },
        )
    } else {
        filter::apply_with_progress(&src, &params, &cancel, |iter, total, preview: &RgbImage| {
            publish_preview(
                iter,
                total,
                preview,
                &result,
                &result_revision,
                &mut last_preview,
                &ctx,
            );
        })
    };
    match res {
        Ok((dst, dots)) => {
            if generation_is_current(&compute_generation, generation)
                && params_revision.load(Ordering::Acquire) == expected_params_revision
            {
                *result.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(Arc::new(rgb_to_rgba_opaque(&dst)));
                result_revision.fetch_add(1, Ordering::Release);
                result_params_revision.store(expected_params_revision, Ordering::Release);
                *progress.lock().unwrap_or_else(|e| e.into_inner()) = (iters, iters);
                *last_dots.lock().unwrap_or_else(|e| e.into_inner()) = Some(dots);
                result_is_final.store(full_resolution, Ordering::Release);
            }
        }
        Err(e) => report_failure(&e),
    }
    computing.store(false, Ordering::Release);
    ctx.request_repaint();
}
