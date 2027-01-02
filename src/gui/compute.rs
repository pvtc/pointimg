//! Compute workers: filter and density map, outside the GUI thread.

use eframe::egui;
use image::RgbImage;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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
    /// Drops the cached density map and invalidates any in-flight density
    /// worker. Called as soon as a setting that shapes the map (the variance
    /// sensitivity) changes, so a compute launched before the debounce cannot
    /// reuse a map computed with the previous value.
    pub(crate) fn invalidate_density(&mut self) {
        self.density_generation.fetch_add(1, Ordering::AcqRel);
        self.density_cancel.store(true, Ordering::Release);
        self.density_slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    pub(crate) fn start_compute(&mut self, ctx: &egui::Context) {
        // Any request for a new compute supersedes a pending "Stop": only the
        // explicit cancellation path (`cancel_compute`) keeps the flag set.
        self.user_cancelled = false;
        self.compute_failed = false;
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
        let density_data = self.density_data_for_scale(scale);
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
        let slot = Arc::clone(&self.density_slot);
        let density_generation = Arc::clone(&self.density_generation);
        self.density_cancel.store(true, Ordering::Release);
        let density_cancel = Arc::new(AtomicBool::new(false));
        self.density_cancel = Arc::clone(&density_cancel);
        let ctx = ctx.clone();
        let generation = density_generation.fetch_add(1, Ordering::AcqRel) + 1;
        slot.lock().unwrap_or_else(|e| e.into_inner()).clear();
        std::thread::spawn(move || {
            let (w, h) = src.dimensions();
            let density =
                match filter::compute_density_map_with_cancel(&src, sensitivity, &density_cancel) {
                    Ok(density) => density,
                    Err(_) => return,
                };
            // Avoid building an obsolete display image when a newer request
            // was started while the numeric map was being computed.
            if density_generation.load(Ordering::Acquire) != generation {
                return;
            }
            let image = filter::density_to_image(&density, w, h);
            let published = slot.lock().unwrap_or_else(|e| e.into_inner()).publish(
                generation,
                density_generation.load(Ordering::Acquire),
                image,
                Arc::new(density),
                scale,
            );
            if published {
                ctx.request_repaint();
            }
        });
    }
}

/// Guards every final or intermediate publication from one compute.
fn can_publish_compute_result(
    compute_generation: &AtomicU64,
    generation: u64,
    cancel: &AtomicBool,
    params_revision: &AtomicU64,
    expected_params_revision: u64,
) -> bool {
    generation_is_current(compute_generation, generation)
        && !cancel.load(Ordering::Acquire)
        && params_revision.load(Ordering::Acquire) == expected_params_revision
}

/// Body of the compute worker (executed outside the GUI thread).
#[allow(clippy::too_many_arguments)]
fn run_compute_worker(
    src: RgbImage,
    params: FilterParams,
    channels: ComputeChannels,
    density_data: Option<Arc<Vec<f32>>>,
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

    // Final publication and Stop share the result lock. If Stop gets the lock
    // first, the cancellation token is visible to this check; if the worker
    // gets it first, the result was complete before Stop was requested.
    let publish_final =
        |dst_rgba: image::RgbaImage, dots: Vec<filter::Dot>, progress_value: (usize, usize)| {
            let mut slot = result.lock().unwrap_or_else(|e| e.into_inner());
            if !can_publish_compute_result(
                &compute_generation,
                generation,
                &cancel,
                &params_revision,
                expected_params_revision,
            ) {
                return;
            }
            *slot = Some(Arc::new(dst_rgba));
            result_revision.fetch_add(1, Ordering::Release);
            result_params_revision.store(expected_params_revision, Ordering::Release);
            *progress.lock().unwrap_or_else(|e| e.into_inner()) = progress_value;
            *last_dots.lock().unwrap_or_else(|e| e.into_inner()) = Some(dots);
            result_is_final.store(full_resolution, Ordering::Release);
        };

    // Halftone + transparent: no progressive preview, we call the cancellable
    // RGBA path once and store its result only if the request is still valid.
    if params.transparent || params.algorithm == Algorithm::Halftone {
        let res = filter::apply_rgba_with_cancel(&src, &params, &cancel);
        match res {
            Ok((dst_rgba, dots)) => publish_final(dst_rgba, dots, (1, 1)),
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
        if !can_publish_compute_result(
            &compute_generation,
            generation,
            &cancel,
            &params_revision,
            expected_params_revision,
        ) {
            return;
        }
        *progress.lock().unwrap_or_else(|e| e.into_inner()) = (iter, total);
        let now = Instant::now();
        // Always clone on last iteration, throttle intermediate previews
        if iter == total || now.duration_since(*last_preview) >= preview_interval {
            let image = Arc::new(rgb_to_rgba_opaque(preview));
            let mut slot = result.lock().unwrap_or_else(|e| e.into_inner());
            // Recheck under the publication lock: Stop uses the same lock when
            // raising the token, so no preview can cross that boundary.
            if !can_publish_compute_result(
                &compute_generation,
                generation,
                &cancel,
                &params_revision,
                expected_params_revision,
            ) {
                return;
            }
            *slot = Some(image);
            result_revision.fetch_add(1, Ordering::Release);
            *last_preview = now;
            ctx.request_repaint();
        }
    };

    let cached_density = density_data;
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
        Ok((dst, dots)) => publish_final(rgb_to_rgba_opaque(&dst), dots, (iters, iters)),
        Err(e) => report_failure(&e),
    }
    computing.store(false, Ordering::Release);
    ctx.request_repaint();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DensitySlot;

    #[test]
    fn result_publication_requires_a_current_uncancelled_request() {
        let generation = AtomicU64::new(4);
        let cancel = AtomicBool::new(false);
        let params_revision = AtomicU64::new(7);

        assert!(can_publish_compute_result(
            &generation,
            4,
            &cancel,
            &params_revision,
            7,
        ));
        assert!(!can_publish_compute_result(
            &generation,
            3,
            &cancel,
            &params_revision,
            7,
        ));

        cancel.store(true, Ordering::Release);
        assert!(!can_publish_compute_result(
            &generation,
            4,
            &cancel,
            &params_revision,
            7,
        ));

        cancel.store(false, Ordering::Release);
        assert!(!can_publish_compute_result(
            &generation,
            4,
            &cancel,
            &params_revision,
            6,
        ));
    }

    #[test]
    fn invalidating_density_drops_the_cache_and_rejects_old_workers() {
        let mut app = App::default();
        let current = app.density_generation.load(Ordering::Acquire);
        let data = Arc::new(vec![0.5f32; 4]);
        assert!(app.density_slot.lock().unwrap().publish(
            current,
            current,
            image::GrayImage::new(2, 2),
            Arc::clone(&data),
            1.0
        ));
        assert!(app.density_data_for_scale(1.0).is_some());

        app.invalidate_density();
        assert!(app.density_data_for_scale(1.0).is_none());
        assert!(app.density_cancel.load(Ordering::Acquire));
        let new_generation = app.density_generation.load(Ordering::Acquire);
        assert!(new_generation > current);

        // A worker from the old generation can no longer publish, even if it
        // finished after the invalidation.
        assert!(!app.density_slot.lock().unwrap().publish(
            current,
            new_generation,
            image::GrayImage::new(2, 2),
            data,
            1.0
        ));
        assert!(app.density_data_for_scale(1.0).is_none());
    }

    #[test]
    fn density_publication_is_atomic_and_generation_guarded() {
        let current = AtomicU64::new(1);
        let mut slot = DensitySlot::default();
        let first = Arc::new(vec![0.25, 0.75]);

        assert!(slot.publish(
            1,
            current.load(Ordering::Acquire),
            image::GrayImage::new(1, 2),
            Arc::clone(&first),
            0.5,
        ));
        // Consuming the display image must not consume the numeric cache.
        assert!(slot.take_result(1).is_some());
        assert!(Arc::ptr_eq(&slot.data_for(1, 0.5).unwrap(), &first));
        assert!(slot.data_for(1, 1.0).is_none());

        current.store(2, Ordering::Release);
        assert!(!slot.publish(
            1,
            current.load(Ordering::Acquire),
            image::GrayImage::new(1, 2),
            first,
            0.5,
        ));
        assert!(slot.take_result(2).is_none());
        assert!(slot.data_for(2, 0.5).is_none());

        let second = Arc::new(vec![0.5]);
        assert!(slot.publish(
            2,
            current.load(Ordering::Acquire),
            image::GrayImage::new(1, 1),
            Arc::clone(&second),
            1.0,
        ));
        assert!(slot.take_result(2).is_some());
        assert!(Arc::ptr_eq(&slot.data_for(2, 1.0).unwrap(), &second));
    }
}
