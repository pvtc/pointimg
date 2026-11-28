use crate::filter::params::{Dot, FilterParams};
use crate::filter::render::render;
use crate::filter::sampling::{build_dots_from_seeds, importance_sample, make_rng_seed};
use crate::filter::seedgrid::SeedGrid;
use anyhow::Result;

use crate::filter::Previews;
use crate::filter::cancelled;
use image::RgbImage;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

// ─── Algorithm 3: Voronoi / Lloyd ────────────────────────────────────────────
// (the canonical version is dots_voronoi_progressive, used via apply_with_progress)

/// Iterates the weighted Lloyd algorithm and returns the final seeds.
///
/// `on_iter(iter, seeds)` is called after each effective iteration. The
/// computation is shared between the progressive path (previews) and the
/// direct path.
fn run_lloyd<F>(
    src: &RgbImage,
    density: &[f32],
    params: &FilterParams,
    cancel: &AtomicBool,
    mut on_iter: F,
) -> Result<Vec<(f32, f32)>>
where
    F: FnMut(usize, &[(f32, f32)]),
{
    let (width, height) = src.dimensions();
    let k = params.num_points;
    let iters = params.iterations;

    let mut seeds: Vec<(f32, f32)> =
        importance_sample(density, width, height, k, make_rng_seed(params))
            .into_iter()
            .map(|(x, y)| (x as f32 + 0.5, y as f32 + 0.5))
            .collect();

    let power = 1.0 + params.variance_sensitivity * 3.0;
    // Parallel: one `powf` per pixel on 8.4 Mpx cost ~100 ms single-threaded,
    // for a result where every element is independent. The collection order is
    // preserved (`into_par_iter().collect()` preserves the index), so the
    // vector is identical to the serial version.
    let lloyd_weights: Vec<f64> = density
        .par_iter()
        .map(|&d| (d as f64).powf(power as f64))
        .collect();

    for iter in 0..iters {
        // ── Check the cancel BEFORE the heavy par_iter ─────────────────────────
        if cancel.load(Ordering::Relaxed) {
            return Err(cancelled());
        }

        let grid = SeedGrid::new(&seeds, width, height);

        let (sum_x, sum_y, sum_w) = (0..height)
            .into_par_iter()
            .fold(
                || (vec![0f64; k], vec![0f64; k], vec![0f64; k]),
                |(mut sx, mut sy, mut sw), py| {
                    for px in 0..width {
                        let fx = px as f32 + 0.5;
                        let fy = py as f32 + 0.5;
                        let best = grid.nearest(fx, fy, &seeds);
                        let w = lloyd_weights[(py * width + px) as usize];
                        sx[best] += fx as f64 * w;
                        sy[best] += fy as f64 * w;
                        sw[best] += w;
                    }
                    (sx, sy, sw)
                },
            )
            .reduce(
                || (vec![0f64; k], vec![0f64; k], vec![0f64; k]),
                |(mut ax, mut ay, mut aw), (bx, by, bw)| {
                    for i in 0..k {
                        ax[i] += bx[i];
                        ay[i] += by[i];
                        aw[i] += bw[i];
                    }
                    (ax, ay, aw)
                },
            );

        for i in 0..k {
            if sum_w[i] > 0.0 {
                seeds[i] = ((sum_x[i] / sum_w[i]) as f32, (sum_y[i] / sum_w[i]) as f32);
            }
        }

        on_iter(iter, &seeds);
    }

    Ok(seeds)
}

pub(crate) fn dots_voronoi_progressive<F>(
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
    let iters = params.iterations;

    // Keep the last iteration's result to avoid recomputing it.
    let mut last: Option<(RgbImage, Vec<Dot>)> = None;
    let seeds = run_lloyd(src, density, params, cancel, |iter, seeds| {
        if previews == Previews::None {
            // No rendering, but progress is still announced: the CLI uses it to
            // print "Iteration n/total" on stderr. An empty `last` defers the
            // render until after the loop, and only once.
            on_progress(iter + 1, iters, None);
            return;
        }
        let dots = build_dots_from_seeds(src, density, seeds, params);
        let preview = render(src, &dots, params);
        on_progress(iter + 1, iters, Some(&preview));
        last = Some((preview, dots));
    })?;

    if let Some(result) = last {
        return Ok(result);
    }

    // Fallback (iters == 0)
    let dots = build_dots_from_seeds(src, density, &seeds, params);
    let img = render(src, &dots, params);
    Ok((img, dots))
}

/// Voronoi dot computation without rendering.
pub(crate) fn compute_dots_voronoi(
    src: &RgbImage,
    density: &[f32],
    params: &FilterParams,
    cancel: &AtomicBool,
) -> Result<Vec<Dot>> {
    compute_dots_voronoi_with_iterations(src, density, params, cancel, &mut |_, _| {})
}

/// Voronoi dots with progress callbacks but no raster render.
///
/// The CLI uses this for SVG and RGBA exports, where an intermediate RGB
/// image would be discarded.
pub(crate) fn compute_dots_voronoi_with_iterations(
    src: &RgbImage,
    density: &[f32],
    params: &FilterParams,
    cancel: &AtomicBool,
    on_iter: &mut impl FnMut(usize, usize),
) -> Result<Vec<Dot>> {
    let iters = params.iterations;
    let seeds = run_lloyd(src, density, params, cancel, |iter, _| {
        on_iter(iter + 1, iters);
    })?;
    Ok(build_dots_from_seeds(src, density, &seeds, params))
}
