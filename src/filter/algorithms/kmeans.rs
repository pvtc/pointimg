use crate::filter::params::{Dot, FilterParams};
use crate::filter::render::{radius_for_dot, render, soft_cap_radius};
use crate::filter::sampling::{lcg_next, make_rng_seed, nearest_neighbor_radii};
use crate::filter::seedgrid::SeedGrid;
use crate::filter::util::luminance;
use anyhow::Result;

use crate::filter::Previews;
use crate::filter::cancelled;
use image::RgbImage;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

// ─── Algorithm 2: spatial K-means ────────────────────────────────────────────

/// K-means++ initialization: choose initial centers to maximize diversity.
///
/// Instead of random sampling, picks centers with probability proportional
/// to D(x)² where D(x) is the distance to the nearest existing center.
/// This gives better initial clusters and faster convergence.
fn kmeans_plus_plus_init(src: &RgbImage, density: &[f32], k: usize, seed: u64) -> Vec<[f32; 5]> {
    let (width, height) = src.dimensions();
    let n_pixels = (width * height) as usize;
    if n_pixels == 0 || k == 0 {
        return Vec::new();
    }

    let mut rng = seed;
    let mut centers: Vec<[f32; 5]> = Vec::with_capacity(k);
    let mut distances: Vec<f32> = vec![f32::MAX; n_pixels];

    // Pick first center randomly (weighted by density)
    let total_density: f64 = density.iter().map(|&d| d as f64).sum();
    let first_idx = if total_density <= 0.0 {
        (lcg_next(&mut rng) * n_pixels as f32) as usize % n_pixels
    } else {
        let target = lcg_next(&mut rng) as f64 * total_density;
        let mut cumsum = 0.0f64;
        let mut idx = 0;
        for (i, &d) in density.iter().enumerate() {
            cumsum += d as f64;
            if cumsum >= target {
                idx = i;
                break;
            }
        }
        idx
    };

    let px = (first_idx % width as usize) as f32;
    let py = (first_idx / width as usize) as f32;
    let p = src.get_pixel(px as u32, py as u32);
    centers.push([px, py, p[0] as f32, p[1] as f32, p[2] as f32]);

    // Update distances
    for (i, dist) in distances.iter_mut().enumerate() {
        let x = (i % width as usize) as f32;
        let y = (i / width as usize) as f32;
        let dx = x - px;
        let dy = y - py;
        *dist = dx * dx + dy * dy;
    }

    // Pick remaining centers
    for _ in 1..k {
        // Compute sum of D(x)² * density(x)
        let total: f64 = distances
            .iter()
            .zip(density.iter())
            .map(|(&d, &dens)| (d as f64) * (dens as f64))
            .sum();

        if total <= 0.0 {
            // All points have zero distance (all centers chosen), pick randomly
            let idx = (lcg_next(&mut rng) * n_pixels as f32) as usize % n_pixels;
            let x = (idx % width as usize) as f32;
            let y = (idx / width as usize) as f32;
            let p = src.get_pixel(x as u32, y as u32);
            centers.push([x, y, p[0] as f32, p[1] as f32, p[2] as f32]);
            continue;
        }

        // Pick next center with probability proportional to D(x)² * density(x)
        let target = lcg_next(&mut rng) as f64 * total;
        let mut cumsum = 0.0f64;
        let mut next_idx = 0;
        for (i, (&d, &dens)) in distances.iter().zip(density.iter()).enumerate() {
            cumsum += (d as f64) * (dens as f64);
            if cumsum >= target {
                next_idx = i;
                break;
            }
        }

        let x = (next_idx % width as usize) as f32;
        let y = (next_idx / width as usize) as f32;
        let p = src.get_pixel(x as u32, y as u32);
        centers.push([x, y, p[0] as f32, p[1] as f32, p[2] as f32]);

        // Update distances with the new center
        for (i, dist) in distances.iter_mut().enumerate() {
            let px_i = (i % width as usize) as f32;
            let py_i = (i / width as usize) as f32;
            let dx = px_i - x;
            let dy = py_i - y;
            let d = dx * dx + dy * dy;
            if d < *dist {
                *dist = d;
            }
        }
    }

    centers
}

/// Iterates Lloyd k-means and returns the final centers (x, y, r, g, b).
///
/// Optimizations over the naive loop:
/// - k-means++ initialization for better initial clusters;
/// - normalized positions/colors precomputed (LUT) outside of the loop;
/// - 5D distance unrolled, scalarized (no `zip` iterator);
/// - nearest-center search via `SeedGrid` with a lower bound on the squared
///   spatial distance (exact: ties broken by the smallest index, like
///   `Iterator::min_by`);
/// - accumulation in fixed row chunks combined in index order, so the f64
///   sums are deterministic whatever the number of threads;
/// - early stop once the centers reach a bit-for-bit fixed point (the
///   remaining iterations would be no-ops).
///
/// `on_iter(iter, centers)` is called after each effective iteration.
fn run_kmeans<F>(
    src: &RgbImage,
    density: &[f32],
    params: &FilterParams,
    cancel: &AtomicBool,
    mut on_iter: F,
) -> Result<Vec<[f32; 5]>>
where
    F: FnMut(usize, &[[f32; 5]]),
{
    let (width, height) = src.dimensions();
    let k = params.num_points;
    let iters = params.iterations;

    // Use k-means++ initialization for better results
    let mut centers: Vec<[f32; 5]> = kmeans_plus_plus_init(src, density, k, make_rng_seed(params));

    let w_f = width as f32;
    let h_f = height as f32;
    let norm_x = 1.0 / w_f;
    let norm_y = 1.0 / h_f;

    // LUTs: normalized positions and colors, constant from one image to the
    // next and from one iteration to the next, computed once outside the loop.
    let xn: Vec<f32> = (0..width).map(|px| px as f32 / w_f).collect();
    let yn: Vec<f32> = (0..height).map(|py| py as f32 / h_f).collect();
    let mut norm_lut = [0f32; 256];
    for (i, v) in norm_lut.iter_mut().enumerate() {
        *v = i as f32 / 255.0;
    }
    let raw = src.as_raw();
    let stride = width as usize * 3;

    // Fixed row chunks (one per thread) → deterministic reduction.
    let n_chunks = rayon::current_num_threads().max(1);
    let chunk_rows = (height as usize).div_ceil(n_chunks);
    let n_chunks = (height as usize).div_ceil(chunk_rows.max(1));

    // Pre-allocate reusable buffers to avoid per-iteration allocations.
    let mut positions: Vec<(f32, f32)> = vec![(0.0, 0.0); k];
    let mut centers_norm: Vec<[f32; 5]> = vec![[0.0; 5]; k];

    for iter in 0..iters {
        if cancel.load(Ordering::Relaxed) {
            return Err(cancelled());
        }

        // Update positions and normalized centers in place (reused buffers).
        for (i, c) in centers.iter().enumerate() {
            positions[i] = (c[0], c[1]);
            centers_norm[i] = [
                c[0] / w_f,
                c[1] / h_f,
                c[2] / 255.0,
                c[3] / 255.0,
                c[4] / 255.0,
            ];
        }
        let grid = SeedGrid::new(&positions, width, height);

        let partials: Vec<(Vec<[f64; 5]>, Vec<u64>)> = (0..n_chunks)
            .into_par_iter()
            .map(|chunk| {
                let y0 = chunk * chunk_rows;
                let y1 = y0.saturating_add(chunk_rows).min(height as usize);
                let mut sums = vec![[0f64; 5]; k];
                let mut counts = vec![0u64; k];
                for (rel_py, &fy) in yn[y0..y1].iter().enumerate() {
                    let py = y0 + rel_py;
                    let row_start = py * stride;
                    let row = &raw[row_start..row_start + stride];
                    for (px, p) in row.as_chunks::<3>().0.iter().enumerate() {
                        let fx = xn[px];
                        let fr = norm_lut[p[0] as usize];
                        let fg = norm_lut[p[1] as usize];
                        let fb = norm_lut[p[2] as usize];
                        let best = grid.nearest_by(
                            px as f32,
                            py as f32,
                            norm_x,
                            norm_y,
                            &positions,
                            |i| {
                                let cn = &centers_norm[i];
                                let dx = fx - cn[0];
                                let dy = fy - cn[1];
                                let dr = fr - cn[2];
                                let dg = fg - cn[3];
                                let db = fb - cn[4];
                                dx * dx + dy * dy + dr * dr + dg * dg + db * db
                            },
                        );
                        sums[best][0] += px as f64;
                        sums[best][1] += py as f64;
                        sums[best][2] += p[0] as f64;
                        sums[best][3] += p[1] as f64;
                        sums[best][4] += p[2] as f64;
                        counts[best] += 1;
                    }
                }
                (sums, counts)
            })
            .collect();

        // Combination of the chunks in index order (deterministic).
        let mut sums = vec![[0f64; 5]; k];
        let mut counts = vec![0u64; k];
        for (ps, pc) in partials {
            for i in 0..k {
                for j in 0..5 {
                    sums[i][j] += ps[i][j];
                }
                counts[i] += pc[i];
            }
        }

        // Center update + detection of the (bit-for-bit) fixed point.
        let mut converged = true;
        for (i, c) in centers.iter_mut().enumerate() {
            let n = counts[i] as f64;
            if n > 0.0 {
                let new = [
                    (sums[i][0] / n) as f32,
                    (sums[i][1] / n) as f32,
                    (sums[i][2] / n) as f32,
                    (sums[i][3] / n) as f32,
                    (sums[i][4] / n) as f32,
                ];
                for j in 0..5 {
                    if new[j].to_bits() != c[j].to_bits() {
                        converged = false;
                        break;
                    }
                }
                *c = new;
            }
        }

        on_iter(iter, &centers);

        // Fixed point reached: the remaining iterations would be identical.
        if converged {
            break;
        }
    }
    Ok(centers)
}

// (the canonical version is dots_kmeans_progressive, used via apply_with_progress)

pub(crate) fn dots_kmeans_progressive<F>(
    src: &RgbImage,
    density: &[f32],
    params: &FilterParams,
    cancel: &AtomicBool,
    previews: Previews,
    on_progress: &mut F,
) -> Result<(RgbImage, Vec<Dot>)>
where
    F: FnMut(usize, usize, Option<&RgbImage>),
{
    let (width, height) = src.dimensions();
    let img_min = width.min(height) as f32;
    let iters = params.iterations;

    let mut last: Option<(RgbImage, Vec<Dot>)> = None;
    let centers = run_kmeans(src, density, params, cancel, |iter, centers| {
        if previews == Previews::None {
            // Same choice as in Voronoi: progress without an image.
            on_progress(iter + 1, iters, None);
            return;
        }
        // Preview + dots after each effective iteration.
        let dots = dots_from_kmeans_centers(centers, density, width, height, img_min, params);
        let preview = render(src, &dots, params);
        on_progress(iter + 1, iters, Some(&preview));
        last = Some((preview, dots));
    })?;

    if let Some((img, dots)) = last {
        return Ok((img, dots));
    }

    // Fallback (iters == 0)
    let dots = dots_from_kmeans_centers(&centers, density, width, height, img_min, params);
    let img = render(src, &dots, params);
    Ok((img, dots))
}

/// K-means dot computation without rendering.
pub(crate) fn compute_dots_kmeans(
    src: &RgbImage,
    density: &[f32],
    params: &FilterParams,
    cancel: &AtomicBool,
) -> Result<Vec<Dot>> {
    compute_dots_kmeans_with_iterations(src, density, params, cancel, &mut |_, _| {})
}

/// K-means dots with progress callbacks but no raster render.
pub(crate) fn compute_dots_kmeans_with_iterations(
    src: &RgbImage,
    density: &[f32],
    params: &FilterParams,
    cancel: &AtomicBool,
    on_iter: &mut impl FnMut(usize, usize),
) -> Result<Vec<Dot>> {
    let (width, height) = src.dimensions();
    let img_min = width.min(height) as f32;
    let iters = params.iterations;

    let centers = run_kmeans(src, density, params, cancel, |iter, _| {
        on_iter(iter + 1, iters);
    })?;
    Ok(dots_from_kmeans_centers(
        &centers, density, width, height, img_min, params,
    ))
}

/// Builds the Dots from the K-means centers.
/// Extracted to deduplicate the code between preview and final result.
pub(crate) fn dots_from_kmeans_centers(
    centers: &[[f32; 5]],
    density: &[f32],
    width: u32,
    height: u32,
    img_min: f32,
    params: &FilterParams,
) -> Vec<Dot> {
    // Voronoi caps its radii at 0.8× the half-nearest-neighbour distance;
    // K-means had no cap at all and could allocate a whole quadrant to one
    // dot. Three times that spacing keeps the familiar dot sizes while
    // compressing the extreme overlaps progressively (`soft_cap_radius`).
    let caps = nearest_neighbor_radii(&centers.iter().map(|c| (c[0], c[1])).collect::<Vec<_>>());
    centers
        .iter()
        .enumerate()
        .filter(|(_, c)| c[0] >= 0.0 && c[0] < width as f32 && c[1] >= 0.0 && c[1] < height as f32)
        .map(|(index, c)| {
            let avg = [c[2] as u8, c[3] as u8, c[4] as u8];
            let lum = luminance(avg[0], avg[1], avg[2]);
            let cx = (c[0] as u32).min(width - 1);
            let cy = (c[1] as u32).min(height - 1);
            let d = density[(cy * width + cx) as usize];
            let radius = radius_for_dot(lum, d, img_min, params);
            Dot {
                x: c[0],
                y: c[1],
                color: avg,
                radius: soft_cap_radius(radius, caps[index] * 3.0),
            }
        })
        .collect()
}
