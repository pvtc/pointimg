use crate::filter::cancelled;
use anyhow::Result;
use image::{GrayImage, Luma, RgbImage};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

/// Average density of a rectangular zone of the density map.
pub(crate) fn zone_density(
    density: &[f32],
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    img_w: u32,
    img_h: u32,
) -> f32 {
    let x_end = x0.saturating_add(w).min(img_w);
    let y_end = y0.saturating_add(h).min(img_h);
    if x0 >= x_end || y0 >= y_end {
        return 1.0;
    }
    let mut sum = 0.0f32;
    let mut n = 0u32;
    for py in y0..y_end {
        let row_start = py as usize * img_w as usize;
        for px in x0..x_end {
            sum += density[row_start + px as usize];
            n += 1;
        }
    }
    if n > 0 { sum / n as f32 } else { 1.0 }
}

// ─── Density map ─────────────────────────────────────────────────────────────
//
// Local variance in a 9×9 neighborhood, normalized 0→1.
// sensitivity=0 → everything to 1 (uniform), sensitivity=1 → pure variance.
//
// A luminance SAT is sufficient for detail redistribution and uses two tables
// instead of six RGB tables. Keep f64 because global prefix sums can be large
// on the maximum supported image and are later subtracted to get local sums.

/// Local detail map (0 = uniform, 1 = detailed), normalized.
///
/// Local 9×9 variant in sum of squares, computed with integral tables.
/// Employs the WGSL shader when the `gpu` feature is enabled, `POINTIMG_GPU=1`
/// is set and a usable adapter exists; otherwise the CPU/SAT path.
pub fn compute_density_map(src: &RgbImage, sensitivity: f32) -> Vec<f32> {
    let never_cancel = AtomicBool::new(false);
    compute_density_map_with_cancel(src, sensitivity, &never_cancel)
        .expect("a disabled cancellation token cannot interrupt density computation")
}

/// Cooperative cancellation-aware density computation for interactive workers.
pub fn compute_density_map_with_cancel(
    src: &RgbImage,
    sensitivity: f32,
    cancel: &AtomicBool,
) -> Result<Vec<f32>> {
    if cancel.load(Ordering::Relaxed) {
        return Err(cancelled());
    }
    #[cfg(feature = "gpu")]
    if let Some(density) = crate::filter::gpu::compute_density_map(src, sensitivity) {
        if cancel.load(Ordering::Relaxed) {
            return Err(cancelled());
        }
        return Ok(density);
    }
    compute_density_map_cpu_with_cancel(src, sensitivity, cancel)
}

/// Normalizes a raw local variance into a density map (curve shared between
/// the CPU and GPU paths to guarantee their parity).
///
/// The normalization happens **in place**: on an image at the ceiling this
/// avoids a second full-resolution `Vec<f32>` allocation (~33 MB) coexisting
/// with the first one.
///
/// The max reduction and the curve are computed in parallel: `f32::max` is
/// exact and associative, and each element goes through the very same scalar
/// operations, so the result is bit-for-bit identical to the sequential loop.
pub(crate) fn normalize_variance(mut raw: Vec<f32>, sensitivity: f32) -> Vec<f32> {
    // Keep a small floor to preserve contrast on nearly uniform images.
    let max_var = raw
        .par_iter()
        .copied()
        .reduce(|| 0.0f32, f32::max)
        .max(1e-6);
    raw.par_iter_mut().for_each(|value| {
        let norm = (*value / max_var).sqrt();
        // sensitivity=0 -> 1.0 everywhere; sensitivity=1 -> pure norm
        *value = 1.0 - sensitivity * (1.0 - norm);
    });
    raw
}

/// Rows per block for the blocked SAT construction.
///
/// Fixed rather than derived from the thread count: the floating-point
/// summation order (hence the exact density values) must not depend on how
/// many threads rayon happens to use.
const SAT_BLOCK_ROWS: usize = 64;

/// Historical CPU path (Summed-Area Tables), always available.
pub fn compute_density_map_cpu(src: &RgbImage, sensitivity: f32) -> Vec<f32> {
    let never_cancel = AtomicBool::new(false);
    compute_density_map_cpu_with_cancel(src, sensitivity, &never_cancel)
        .expect("a disabled cancellation token cannot interrupt CPU density computation")
}

fn compute_density_map_cpu_with_cancel(
    src: &RgbImage,
    sensitivity: f32,
    cancel: &AtomicBool,
) -> Result<Vec<f32>> {
    let (width, height) = src.dimensions();
    let radius: usize = 4;
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        // Empty image: no pixel to query. Returning early also avoids
        // `par_chunks_mut(0)` panicking in the per-pixel query loop.
        return Ok(Vec::new());
    }
    let n_pixels = w * h;
    let stride = w + 1;

    // Summed-area tables make each neighborhood query constant-time.
    // 2 tables: luminance sum and luminance sum-of-squares.
    // SAT uses (w+1)x(h+1) layout with zero padding row/col for branchless queries.
    // Replaces the O(81) per-pixel loop with O(1) per-pixel after O(n) precomputation.
    let sat_len = (w + 1) * (h + 1);
    let mut sat_l = vec![0f64; sat_len];
    let mut sat_l2 = vec![0f64; sat_len];

    // ── SAT construction, in parallel row blocks ────────────────────────────
    //
    // A prefix sum is sequential along both axes, but it splits by blocks: the
    // local SAT of each block of rows is independent, and once the block
    // totals are prefix-summed (in block order, sequentially) each block just
    // receives a per-column offset. The block size is constant, so the result
    // is independent of the number of threads.
    let interrupted = AtomicBool::new(false);
    let blocks = h.div_ceil(SAT_BLOCK_ROWS);
    let mut totals_l = vec![0f64; blocks * stride];
    let mut totals_l2 = vec![0f64; blocks * stride];
    let (_padding_l, rows_l) = sat_l.split_at_mut(stride);
    let (_padding_l2, rows_l2) = sat_l2.split_at_mut(stride);
    let raw = src.as_raw();
    rows_l
        .par_chunks_mut(SAT_BLOCK_ROWS * stride)
        .zip(rows_l2.par_chunks_mut(SAT_BLOCK_ROWS * stride))
        .zip(
            totals_l
                .par_chunks_mut(stride)
                .zip(totals_l2.par_chunks_mut(stride)),
        )
        .enumerate()
        .for_each(|(b, ((band_l, band_l2), (total_l, total_l2)))| {
            if cancel.load(Ordering::Relaxed) || interrupted.load(Ordering::Relaxed) {
                interrupted.store(true, Ordering::Relaxed);
                return;
            }
            let y0 = b * SAT_BLOCK_ROWS;
            let band_rows = band_l.len() / stride;
            for y in 0..band_rows {
                let source = &raw[(y0 + y) * w * 3..(y0 + y + 1) * w * 3];
                let (above_l, current_l) = band_l.split_at_mut(y * stride);
                let (above_l2, current_l2) = band_l2.split_at_mut(y * stride);
                let row_l = &mut current_l[..stride];
                let row_l2 = &mut current_l2[..stride];
                let mut run_l = 0f64;
                let mut run_l2 = 0f64;
                for (x, p) in source.as_chunks::<3>().0.iter().enumerate() {
                    let luminance =
                        0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64;
                    run_l += luminance;
                    run_l2 += luminance * luminance;
                    row_l[x + 1] = run_l;
                    row_l2[x + 1] = run_l2;
                }
                if y > 0 {
                    let above_l = &above_l[(y - 1) * stride..y * stride];
                    let above_l2 = &above_l2[(y - 1) * stride..y * stride];
                    for x in 1..=w {
                        row_l[x] += above_l[x];
                        row_l2[x] += above_l2[x];
                    }
                }
            }
            let last = (band_rows - 1) * stride;
            total_l.copy_from_slice(&band_l[last..last + stride]);
            total_l2.copy_from_slice(&band_l2[last..last + stride]);
        });

    if interrupted.load(Ordering::Relaxed) || cancel.load(Ordering::Relaxed) {
        return Err(cancelled());
    }

    // Per-block offsets: prefix of the block totals, in block order.
    let mut offsets_l = vec![0f64; blocks * stride];
    let mut offsets_l2 = vec![0f64; blocks * stride];
    let mut running_l = vec![0f64; stride];
    let mut running_l2 = vec![0f64; stride];
    for b in 0..blocks {
        offsets_l[b * stride..(b + 1) * stride].copy_from_slice(&running_l);
        offsets_l2[b * stride..(b + 1) * stride].copy_from_slice(&running_l2);
        for x in 1..=w {
            running_l[x] += totals_l[b * stride + x];
            running_l2[x] += totals_l2[b * stride + x];
        }
    }

    // Apply the offsets to every block.
    rows_l
        .par_chunks_mut(SAT_BLOCK_ROWS * stride)
        .zip(rows_l2.par_chunks_mut(SAT_BLOCK_ROWS * stride))
        .zip(
            offsets_l
                .par_chunks(stride)
                .zip(offsets_l2.par_chunks(stride)),
        )
        .for_each(|((band_l, band_l2), (offset_l, offset_l2))| {
            if interrupted.load(Ordering::Relaxed) || cancel.load(Ordering::Relaxed) {
                interrupted.store(true, Ordering::Relaxed);
                return;
            }
            for y in 0..band_l.len() / stride {
                let row_l = &mut band_l[y * stride..(y + 1) * stride];
                let row_l2 = &mut band_l2[y * stride..(y + 1) * stride];
                for x in 1..=w {
                    row_l[x] += offset_l[x];
                    row_l2[x] += offset_l2[x];
                }
            }
        });

    if interrupted.load(Ordering::Relaxed) {
        return Err(cancelled());
    }

    // Query helper: sum over rect [x0,y0]..[x1,y1] inclusive (0-indexed pixel coords)
    let sat_query = |sat: &[f64], x0: usize, y0: usize, x1: usize, y1: usize| -> f64 {
        sat[(y1 + 1) * stride + (x1 + 1)]
            - sat[y0 * stride + (x1 + 1)]
            - sat[(y1 + 1) * stride + x0]
            + sat[y0 * stride + x0]
    };

    // ── Compute variance per pixel using SAT (O(1) per pixel) ───────────
    // Parallel over rows rather than pixels: `par_chunks_mut` gives the row
    // index directly (no `idx % w` / `idx / w` per pixel) and each row writes
    // a contiguous slice of the output.
    let mut raw_var = vec![0f32; n_pixels];
    raw_var.par_chunks_mut(w).enumerate().for_each(|(py, row)| {
        if py.is_multiple_of(64)
            && (cancel.load(Ordering::Relaxed) || interrupted.load(Ordering::Relaxed))
        {
            interrupted.store(true, Ordering::Relaxed);
            return;
        }
        let y0 = py.saturating_sub(radius);
        let y1 = (py + radius).min(h - 1);
        for (px, out) in row.iter_mut().enumerate() {
            let x0 = px.saturating_sub(radius);
            let x1 = (px + radius).min(w - 1);
            let n = ((x1 - x0 + 1) * (y1 - y0 + 1)) as f64;
            let sum = sat_query(&sat_l, x0, y0, x1, y1);
            let sum_squared = sat_query(&sat_l2, x0, y0, x1, y1);
            *out = (sum_squared / n - (sum / n).powi(2)).max(0.0) as f32;
        }
    });

    if interrupted.load(Ordering::Relaxed) || cancel.load(Ordering::Relaxed) {
        return Err(cancelled());
    }
    Ok(normalize_variance(raw_var, sensitivity))
}

/// Returns the normalized density map as a grayscale image.
/// Useful for previewing in the GUI.
pub fn compute_density_image(src: &RgbImage, sensitivity: f32) -> GrayImage {
    let (w, h) = src.dimensions();
    let density = compute_density_map(src, sensitivity);
    density_to_image(&density, w, h)
}

/// Renders the density map as a grayscale image (GUI preview).
pub fn density_to_image(density: &[f32], w: u32, h: u32) -> GrayImage {
    GrayImage::from_fn(w, h, |x, y| {
        let v = density[(y * w + x) as usize];
        // Rounding consistent with the other u8 conversions of the project.
        Luma([(v.clamp(0.0, 1.0) * 255.0).round() as u8])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn density_map_of_an_empty_image_is_empty_instead_of_panicking() {
        for (w, h) in [(0u32, 0u32), (0, 5), (5, 0)] {
            let src = RgbImage::new(w, h);
            assert!(compute_density_map_cpu(&src, 0.7).is_empty(), "{w}x{h}");
            assert!(compute_density_map(&src, 0.7).is_empty(), "{w}x{h}");
        }
    }

    #[test]
    fn density_computation_honors_a_cancellation_token() {
        let src = RgbImage::from_fn(128, 128, |x, y| {
            Rgb([(x * 7) as u8, (y * 11) as u8, ((x + y) * 3) as u8])
        });
        let cancel = AtomicBool::new(true);
        let error = compute_density_map_with_cancel(&src, 0.7, &cancel).unwrap_err();
        assert!(crate::filter::is_cancelled(&error));
    }

    /// The blocked SAT (local tables + per-block offsets) must reproduce the
    /// direct definition: the variance of the 9×9 clamped window, pixel by
    /// pixel. This is what catches a wrong block offset or a shared boundary
    /// row, which a uniform image would not see.
    #[test]
    fn blocked_sat_matches_a_naive_local_variance() {
        let (w, h) = (37u32, 29u32);
        let src = RgbImage::from_fn(w, h, |x, y| {
            Rgb([
                (x * 7 + y * 3) as u8,
                (x * 11 + y * 5) as u8,
                (x * 13 + y * 17) as u8,
            ])
        });
        let sensitivity = 0.7;
        let density = compute_density_map_cpu(&src, sensitivity);

        let radius = 4u32;
        let mut raw = vec![0f32; (w * h) as usize];
        for py in 0..h {
            for px in 0..w {
                // Clamped *rectangle*, the historical window contract: the
                // window shrinks at the borders instead of replicating the
                // edge pixels.
                let y0 = py.saturating_sub(radius);
                let y1 = (py + radius).min(h - 1);
                let x0 = px.saturating_sub(radius);
                let x1 = (px + radius).min(w - 1);
                let (mut sum, mut sum_sq, mut n) = (0f64, 0f64, 0f64);
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        let p = src.get_pixel(x, y);
                        let l = 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64;
                        sum += l;
                        sum_sq += l * l;
                        n += 1.0;
                    }
                }
                raw[(py * w + px) as usize] = (sum_sq / n - (sum / n).powi(2)).max(0.0) as f32;
            }
        }
        let expected = normalize_variance(raw, sensitivity);
        for (i, (actual, expected)) in density.iter().zip(&expected).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-5,
                "pixel {i}: {actual} vs {expected}"
            );
        }
    }

    /// The block size is fixed, so the floating-point summation order (and
    /// hence every density value) must be bit-for-bit identical whatever the
    /// number of rayon threads.
    #[test]
    fn density_map_does_not_depend_on_the_thread_count() {
        let src = RgbImage::from_fn(123, 77, |x, y| {
            Rgb([(x * 3) as u8, (y * 5) as u8, ((x ^ y) * 7) as u8])
        });
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool de test")
                .install(|| compute_density_map_cpu(&src, 0.7))
        };
        let serial = run(1);
        let parallel = run(4);
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&serial), bits(&parallel));
    }
}
