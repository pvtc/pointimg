//! Multi-channel halftone mode (classic CMYK rosette or dominant colors).
//!
//! The partitioning algorithms produce a cloud of dots whose radii are
//! modulated by the local density, with colors close to the zonal average. The
//! halftone mode, on the contrary, splits the image into **N ink channels**
//! (Cyan, Magenta, Yellow, Black — or N dominant colors extracted by k-means),
//! then places an **independent rotated screen per channel**. The dots of a
//! channel have the full color of their ink (e.g. Cyan = [0, 255, 255]) and a
//! radius proportional to the ink coverage at their position.
//!
//! The final compositor stacks the channels in **multiply** mode (a
//! transmission mask), not an additive "over", so as to reproduce the
//! subtractive mixing of inks on white paper correctly.

use crate::filter::cancelled;
use crate::filter::params::Dot;
use crate::filter::util::update_centers;
use anyhow::Result;
use image::{ImageBuffer, Pixel, Rgb, Rgb32FImage, RgbImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

// ─── Public API types (they live here, referenced by params.rs) ───────────────

/// Ink channel separation mode. `Off` keeps the historical pipeline.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub enum HalftoneMode {
    /// Historical pipeline: 1 dot per zone, mean color. Default.
    #[default]
    Off,
    /// 4 channels Cyan, Magenta, Yellow, Black with the classic angles 15°/75°/0°/45°.
    Cmyk {
        /// Angles [cyan, magenta, yellow, black] in degrees.
        angles: [f32; 4],
    },
    /// N channels extracted via k-means over the pixels of the source image.
    Dominant {
        /// Number of dominant channels (≥ 2).
        n: usize,
        /// Base angle in degrees. The following channels are placed at
        /// `base + i × 180° / n` (uniform spacing avoiding moiré).
        base_angle_deg: f32,
    },
}

/// Screening mode (placement of the dots per channel).
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize)]
pub enum Screening {
    /// AM: regular grid rotated per channel (rosette).
    #[default]
    Am,
    /// FM: stochastic blue noise, variable density.
    Fm,
}

// ─── Internal types (channels, config) ────────────────────────────────────────

/// Ink channel ready to be screened.
pub(crate) struct InkChannel {
    /// Full color of the ink (will be the `Dot::color`).
    pub color: [u8; 3],
    /// AM screen angle in degrees (ignored in FM).
    pub angle_deg: f32,
    /// Per-pixel coverage quantized on 8 bits (0..=255), in the order
    /// `(y * width + x)`. `u8` storage divides the memory of the coverage maps
    /// by 4 compared to `f32`, which is critical for dominant mode (up to
    /// `n` full-resolution maps).
    pub coverage: Vec<u8>,
}

/// Quantifies a floating coverage ∈ [0, 1] onto 8 bits.
#[inline]
fn cov_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

// ─── Centralized halftone parameters ──────────────────────────────────────────

/// View over the halftone fields of `FilterParams` to avoid CLI plumbing.
pub struct HalftoneConfig<'a> {
    pub mode: &'a HalftoneMode,
    pub screening: Screening,
    /// AM screen frequency in "cells per min(W,H)" (× ratio).
    /// 60 → about 60 dots along the smallest dimension (60 lpp screen).
    pub screen_frequency: f32,
    #[allow(dead_code)]
    pub dot_shape: crate::filter::params::DotShape,
    /// Minimum halftone dot radius (fraction of `min(W,H)`). The effective
    /// minimum is capped at the effective maximum for the current screen step.
    pub min_radius_ratio: f32,
    /// Maximum halftone dot radius (fraction of the screen step). The effective
    /// maximum is capped at one screen step (half a step in FM mode).
    pub max_dot_ratio: f32,
    /// RNG seed for FM screening (determinism).
    pub rng_seed: Option<u64>,
}

// ─── Public entry point ───────────────────────────────────────────────────────

/// Produces the whole set of halftone dots (all channels together) to paint in
/// the order in which they were generated. For the multiply render, the order
/// does not matter (commutative blending).
///
/// Every dot carries the color of its channel: when rendering, multiply will
/// simulate the subtractive absorption.
pub(crate) fn dots_halftone(src: &RgbImage, cfg: &HalftoneConfig) -> Vec<Dot> {
    let never_cancel = AtomicBool::new(false);
    dots_halftone_with_cancel(src, cfg, &never_cancel)
        .expect("a disabled cancellation token cannot interrupt halftone placement")
}

/// Halftone placement with cancellation checks between pixels, rows and inks.
pub(crate) fn dots_halftone_with_cancel(
    src: &RgbImage,
    cfg: &HalftoneConfig,
    cancel: &AtomicBool,
) -> Result<Vec<Dot>> {
    let channels = match cfg.mode {
        HalftoneMode::Off => return Ok(Vec::new()),
        HalftoneMode::Cmyk { angles } => separate_cmyk(src, *angles, cancel)?,
        HalftoneMode::Dominant { n, base_angle_deg } => {
            separate_dominant(src, *n, *base_angle_deg, cfg.rng_seed, cancel)?
        }
    };
    screen_channels(src.width(), src.height(), channels, cfg, cancel)
}

/// Screens every ink channel in parallel.
///
/// Each channel owns its coverage map and writes an independent dot list;
/// collecting in channel order preserves the historical global dot order.
fn screen_channels(
    width: u32,
    height: u32,
    channels: Vec<InkChannel>,
    cfg: &HalftoneConfig,
    cancel: &AtomicBool,
) -> Result<Vec<Dot>> {
    let screened: Vec<Vec<Dot>> = channels
        .into_par_iter()
        .map(|channel| -> Result<Vec<Dot>> {
            if cancel.load(Ordering::Relaxed) {
                return Err(cancelled());
            }
            match cfg.screening {
                Screening::Am => {
                    screen_am_dimensions_with_cancel(width, height, channel, cfg, cancel)
                }
                Screening::Fm => {
                    screen_fm_dimensions_with_cancel(width, height, channel, cfg, cancel)
                }
            }
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(screened.into_iter().flatten().collect())
}

/// High-precision CMYK separation for gamma-corrected halftone rendering.
/// Dominant-color screening keeps the historical RGB8 path for now because its
/// palette extraction is intentionally defined in display RGB space.
pub(crate) fn dots_halftone_linear(src: &Rgb32FImage, cfg: &HalftoneConfig) -> Vec<Dot> {
    let never_cancel = AtomicBool::new(false);
    dots_halftone_linear_with_cancel(src, cfg, &never_cancel)
        .expect("a disabled cancellation token cannot interrupt linear halftone placement")
}

pub(crate) fn dots_halftone_linear_with_cancel(
    src: &Rgb32FImage,
    cfg: &HalftoneConfig,
    cancel: &AtomicBool,
) -> Result<Vec<Dot>> {
    let HalftoneMode::Cmyk { angles } = cfg.mode else {
        if cancel.load(Ordering::Relaxed) {
            return Err(cancelled());
        }
        let rgb = RgbImage::from_fn(src.width(), src.height(), |x, y| {
            let p = src.get_pixel(x, y);
            Rgb([
                (p[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                (p[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                (p[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            ])
        });
        return dots_halftone_with_cancel(&rgb, cfg, cancel);
    };
    let channels = separate_cmyk_linear(src, *angles, cancel)?;
    screen_channels(src.width(), src.height(), channels, cfg, cancel)
}

// ─── CMYK separation ─────────────────────────────────────────────────────────

/// RGB → CMYK conversion. `K = min(1-R, 1-G, 1-B) = 1 - max(R,G,B)` already is
/// the neutral component (the classic under-color removal), and C/M/Y are
/// normalized by the remaining headroom `1-K`; one of them is therefore always
/// zero, so no second removal is applied to CMY.
fn separate_cmyk(src: &RgbImage, angles: [f32; 4], cancel: &AtomicBool) -> Result<Vec<InkChannel>> {
    separate_cmyk_impl(src, angles, cancel, |p| {
        [
            p[0] as f32 / 255.0,
            p[1] as f32 / 255.0,
            p[2] as f32 / 255.0,
        ]
    })
}

/// Same separation on a linear-light `f32` image (gamma-corrected pipeline).
fn separate_cmyk_linear(
    src: &Rgb32FImage,
    angles: [f32; 4],
    cancel: &AtomicBool,
) -> Result<Vec<InkChannel>> {
    separate_cmyk_impl(src, angles, cancel, |p| {
        [
            p[0].clamp(0.0, 1.0),
            p[1].clamp(0.0, 1.0),
            p[2].clamp(0.0, 1.0),
        ]
    })
}

/// Shared CMYK separation over any pixel type; `to_rgb` returns one pixel as
/// RGB floats already normalized to `[0, 1]`.
fn separate_cmyk_impl<P>(
    src: &ImageBuffer<P, Vec<P::Subpixel>>,
    angles: [f32; 4],
    cancel: &AtomicBool,
    to_rgb: impl Fn(&P) -> [f32; 3] + Sync,
) -> Result<Vec<InkChannel>>
where
    P: Pixel,
    P::Subpixel: Sync,
{
    let (w, h) = src.dimensions();
    let n = (w as usize) * (h as usize);

    let mut c_cov = vec![0u8; n];
    let mut m_cov = vec![0u8; n];
    let mut y_cov = vec![0u8; n];
    let mut k_cov = vec![0u8; n];

    if w > 0 && h > 0 {
        let interrupted = AtomicBool::new(false);
        let channel_count = P::CHANNEL_COUNT as usize;
        let row_len = w as usize * channel_count;
        c_cov
            .par_chunks_mut(w as usize)
            .zip(m_cov.par_chunks_mut(w as usize))
            .zip(y_cov.par_chunks_mut(w as usize))
            .zip(k_cov.par_chunks_mut(w as usize))
            .zip(src.as_raw().par_chunks(row_len))
            .for_each(|((((c_row, m_row), y_row), k_row), row)| {
                if cancel.load(Ordering::Relaxed) || interrupted.load(Ordering::Relaxed) {
                    interrupted.store(true, Ordering::Relaxed);
                    return;
                }
                for (x, pixel) in row.chunks(channel_count).enumerate() {
                    let [r, g, b] = to_rgb(P::from_slice(pixel));
                    let k_inv = r.max(g).max(b);
                    let k = 1.0 - k_inv; // "natural" black coverage (max RGB)
                    // `scale` normalizes the CMY components by `1 - k = max(r,g,b)`.
                    // - On pure black (k = 1.0), CMY is not needed → 0.
                    // - On a saturated color (cyan = (0,1,1)), max=1 → scale=1.0, and c=1.
                    //   The previous formula tested `k_inv < 1.0`, which skipped pure cyan.
                    let scale = if k < 1.0 { 1.0 / k_inv.max(1e-6) } else { 0.0 };
                    // K already carries the neutral component, so the channel reaching
                    // max(r,g,b) gives exactly 0 here: min(c,m,y) is always 0 and a second
                    // "UCR" pass on CMY would be a provable no-op.
                    let c = ((1.0 - r - k) * scale).clamp(0.0, 1.0);
                    let m = ((1.0 - g - k) * scale).clamp(0.0, 1.0);
                    let y = ((1.0 - b - k) * scale).clamp(0.0, 1.0);
                    c_row[x] = cov_u8(c);
                    m_row[x] = cov_u8(m);
                    y_row[x] = cov_u8(y);
                    k_row[x] = cov_u8(k);
                }
            });
        if interrupted.load(Ordering::Relaxed) || cancel.load(Ordering::Relaxed) {
            return Err(cancelled());
        }
    }

    Ok(vec![
        InkChannel {
            color: [0, 255, 255],
            angle_deg: angles[0],
            coverage: c_cov,
        },
        InkChannel {
            color: [255, 0, 255],
            angle_deg: angles[1],
            coverage: m_cov,
        },
        InkChannel {
            color: [255, 255, 0],
            angle_deg: angles[2],
            coverage: y_cov,
        },
        InkChannel {
            color: [0, 0, 0],
            angle_deg: angles[3],
            coverage: k_cov,
        },
    ])
}

// ─── Dominant color separation (k-means) ──────────────────────────────────────

/// Deduplicates the pixel colors. Returns the unique colors (in order of
/// appearance) and, for every pixel, the index of its unique color.
///
/// The closest center only depends on the color: deduplicating avoids
/// repeating `n` multiplications per pixel (a large gain on flat graphic
/// images), without changing the result.
///
/// The order of appearance and the index of each color are preserved.
///
/// The library `HashMap` is enough: a hand-rolled open-addressing table
/// measured no gain (1.23 s on both sides on a 900×700 photo), the cost of
/// `Dominant` mode lying in the screening and not in the hashing.
fn unique_pixel_colors(src: &RgbImage) -> (Vec<[u8; 3]>, Vec<u32>) {
    use std::collections::HashMap;
    use std::hash::BuildHasherDefault;
    let n_pixels = (src.width() as usize) * (src.height() as usize);
    let mut unique: Vec<[u8; 3]> = Vec::new();
    let mut mapping: Vec<u32> = Vec::with_capacity(n_pixels);
    // Capacity ceiling: avoids reserving millions of entries at once.
    let mut index_of: HashMap<[u8; 3], u32, BuildHasherDefault<ColorHasher>> =
        HashMap::with_capacity_and_hasher(n_pixels.min(1 << 16), BuildHasherDefault::default());
    for p in src.pixels() {
        let color = [p[0], p[1], p[2]];
        let idx = *index_of.entry(color).or_insert_with(|| {
            unique.push(color);
            (unique.len() - 1) as u32
        });
        mapping.push(idx);
    }
    (unique, mapping)
}

/// Small non-cryptographic hasher for the internal pixel-color map.
///
/// `HashMap`'s default SipHash costs a significant share of Dominant mode on a
/// photo with hundreds of thousands of unique colors. The map is private and
/// keyed by 24-bit RGB values, so FNV-1a is plenty and deterministic.
#[derive(Default)]
struct ColorHasher(u64);

impl std::hash::Hasher for ColorHasher {
    fn finish(&self) -> u64 {
        if self.0 == 0 {
            0xcbf2_9ce4_8422_2325
        } else {
            self.0
        }
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut hash = if self.0 == 0 {
            0xcbf2_9ce4_8422_2325
        } else {
            self.0
        };
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.0 = hash;
    }
}

/// K-means over a list of unique colors, with per-pixel accumulation in the
/// original order (stable f64 sums). `mapping[pixel]` gives the index of the
/// unique color of the pixel.
fn compute_dominant_centers_dedup(
    unique: &[[u8; 3]],
    mapping: &[u32],
    n: usize,
    rng_seed: Option<u64>,
) -> Vec<[u8; 3]> {
    use rayon::prelude::*;
    let n_unique = unique.len();
    let n_pixels = mapping.len();
    if n_pixels == 0 || n == 0 || n_unique == 0 {
        return Vec::new();
    }
    // Number of pixels carrying each unique color. Accumulating over unique
    // colors weighted by their count gives the same exact sums as walking
    // every pixel (the values are integers summed in f64, well below 2^53),
    // in O(unique) instead of O(pixels) per iteration.
    let mut pixels_per_unique = vec![0u64; n_unique];
    for &u in mapping {
        pixels_per_unique[u as usize] += 1;
    }

    // Initialization: uniform sampling of the unique colors as centers
    let step = (n_unique / n.max(1)).max(1);
    let mut centers: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            let c = unique[(i * step).min(n_unique - 1)];
            [c[0] as f32, c[1] as f32, c[2] as f32]
        })
        .collect();

    // K-means (max 10 iterations, early stop). Reuses the pattern of
    // `render::compute_centers` but applied to the source pixels.
    for _ in 0..10 {
        // Best center per unique color: a single search per color.
        let best_per_unique: Vec<u32> = unique
            .par_iter()
            .map(|c| nearest_center(&centers, &[c[0] as f32, c[1] as f32, c[2] as f32]) as u32)
            .collect();

        // All the sums are exact integers in f64, so the parallel reduction
        // is deterministic whatever the thread split.
        let (sums, counts) = (0..n_unique)
            .into_par_iter()
            .fold(
                || (vec![[0f64; 3]; n], vec![0u64; n]),
                |(mut sums, mut counts), ui| {
                    let pixel_count = pixels_per_unique[ui];
                    if pixel_count == 0 {
                        return (sums, counts);
                    }
                    let best = best_per_unique[ui] as usize;
                    let c = unique[ui];
                    let weight = pixel_count as f64;
                    sums[best][0] += c[0] as f64 * weight;
                    sums[best][1] += c[1] as f64 * weight;
                    sums[best][2] += c[2] as f64 * weight;
                    counts[best] += pixel_count;
                    (sums, counts)
                },
            )
            .reduce(
                || (vec![[0f64; 3]; n], vec![0u64; n]),
                |(mut s, mut c), (bs, bc)| {
                    for i in 0..n {
                        for j in 0..3 {
                            s[i][j] += bs[i][j];
                        }
                        c[i] += bc[i];
                    }
                    (s, c)
                },
            );

        if update_centers(&mut centers, &sums, &counts, 1.0) {
            break;
        }
    }
    let _ = rng_seed; // (reserved for a k-means++ init if one wants the variance)
    centers
        .iter()
        .map(|c| [c[0] as u8, c[1] as u8, c[2] as u8])
        .collect()
}

#[inline]
fn nearest_center(centers: &[[f32; 3]], p: &[f32; 3]) -> usize {
    let mut best = 0usize;
    let mut best_dist = f32::INFINITY;
    for (i, c) in centers.iter().enumerate() {
        let dr = c[0] - p[0];
        let dg = c[1] - p[1];
        let db = c[2] - p[2];
        let d = dr * dr + dg * dg + db * db;
        if d < best_dist {
            best_dist = d;
            best = i;
            if d == 0.0 {
                break;
            }
        }
    }
    best
}

fn separate_dominant(
    src: &RgbImage,
    n: usize,
    base_angle_deg: f32,
    _rng_seed: Option<u64>,
    cancel: &AtomicBool,
) -> Result<Vec<InkChannel>> {
    let (w, h) = src.dimensions();
    let n_pixels = (w as usize) * (h as usize);
    let n = n.max(2);

    let (unique, mapping) = unique_pixel_colors(src);
    let colors = compute_dominant_centers_dedup(&unique, &mapping, n, _rng_seed);
    if colors.is_empty() {
        return Ok(Vec::new());
    }
    let centers_f: Vec<[f32; 3]> = colors
        .iter()
        .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
        .collect();

    // Best center per unique color (one search per color).
    let best_per_unique: Vec<u32> = unique
        .iter()
        .map(|c| nearest_center(&centers_f, &[c[0] as f32, c[1] as f32, c[2] as f32]) as u32)
        .collect();

    // Per-channel coverage: "hard assign" to the closest center, weighted by
    // similarity (1 - normalized_distance). u8 maps (÷4 memory).
    //
    // The coverage of a pixel only depends on its unique color (hence on the
    // center it was assigned to): compute it once per unique color instead of
    // repeating the same float math for every pixel of a flat area.
    let max_color_dist = 255.0 * 255.0 * 1.5; // maximum expected distance
    let coverage_per_unique: Vec<u8> = unique
        .iter()
        .enumerate()
        .map(|(ui, p)| {
            let c = centers_f[best_per_unique[ui] as usize];
            let prgb = [p[0] as f32, p[1] as f32, p[2] as f32];
            let dist_sq =
                (c[0] - prgb[0]).powi(2) + (c[1] - prgb[1]).powi(2) + (c[2] - prgb[2]).powi(2);
            // Similarity ∈ [0, 1]: 1 when identical, ~0 at the antipodes.
            let sim = 1.0 - (dist_sq / max_color_dist).clamp(0.0, 1.0);
            // Boost the similarity so that an assignment close to the real
            // pixel gives a reasonable coverage (otherwise everything is too
            // weak).
            let cov = (sim * 1.3).clamp(0.0, 1.0);
            cov_u8(cov)
        })
        .collect();
    let mut coverages: Vec<Vec<u8>> = (0..n).map(|_| vec![0u8; n_pixels]).collect();
    for (idx, &u) in mapping.iter().enumerate() {
        if idx.is_multiple_of(4096) && cancel.load(Ordering::Relaxed) {
            return Err(cancelled());
        }
        let ui = u as usize;
        coverages[best_per_unique[ui] as usize][idx] = coverage_per_unique[ui];
    }

    // Angles spread uniformly per channel to avoid moiré.
    let angles = (0..n)
        .map(|i| base_angle_deg + (i as f32) * 180.0 / n as f32)
        .collect::<Vec<_>>();

    Ok((0..n)
        .map(|i| InkChannel {
            color: colors[i],
            angle_deg: angles[i],
            coverage: std::mem::take(&mut coverages[i]),
        })
        .collect())
}

// ─── AM screening (rosette) ──────────────────────────────────────────────────
//
// For every channel, a rotated grid centered on the image is generated at the
// `screen_frequency` step, then one dot is emitted per grid intersection.
// The radius is proportional to the mean coverage inside the cell.

/// Screen step in pixels, bounded by the image scale.
///
/// The lower bound keeps cells addressable; the upper bound prevents a tiny
/// but valid frequency from creating image-sized radii and unbounded sampling.
fn screen_step(img_min: f32, frequency: f32) -> f32 {
    (img_min / frequency).clamp(2.0, img_min.max(2.0))
}

/// Effective AM/FM radius bounds in pixels. The two user ratios have different
/// units, so comparing them directly is meaningless: at a high screen frequency
/// `min_ratio × min(W,H)` can be much larger than `max_dot_ratio × step`.
/// Clamp the minimum to the maximum *after* converting both to pixels, and keep
/// the maximum within the screen/canvas scale.
fn screen_radius_bounds(
    img_min: f32,
    step: f32,
    cfg: &HalftoneConfig,
    max_step_fraction: f32,
) -> (f32, f32) {
    let img_min = img_min.max(0.0);
    let step = step.max(0.0);
    let min_ratio = if cfg.min_radius_ratio.is_finite() {
        cfg.min_radius_ratio.max(0.0)
    } else {
        0.0
    };
    let max_ratio = if cfg.max_dot_ratio.is_finite() {
        cfg.max_dot_ratio.max(0.0)
    } else {
        0.0
    };
    let radius_limit = step.min(img_min).max(1.0) * max_step_fraction.clamp(0.0, 1.0);
    let r_max = (max_ratio * step).min(radius_limit).max(0.0);
    let r_min = (min_ratio * img_min).min(r_max);
    (r_min, r_max)
}

#[inline]
fn radius_for_coverage(coverage: f32, r_min: f32, r_max: f32) -> f32 {
    r_min + (r_max - r_min) * coverage.clamp(0.0, 1.0)
}

#[cfg(test)]
fn screen_am_dimensions(w: u32, h: u32, channel: InkChannel, cfg: &HalftoneConfig) -> Vec<Dot> {
    screen_am_dimensions_impl(w, h, channel, cfg, None)
        .expect("AM screening without a cancellation token cannot fail")
}

#[allow(clippy::too_many_lines)]
fn screen_am_dimensions_with_cancel(
    w: u32,
    h: u32,
    channel: InkChannel,
    cfg: &HalftoneConfig,
    cancel: &AtomicBool,
) -> Result<Vec<Dot>> {
    screen_am_dimensions_impl(w, h, channel, cfg, Some(cancel))
}

fn screen_am_dimensions_impl(
    w: u32,
    h: u32,
    channel: InkChannel,
    cfg: &HalftoneConfig,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<Dot>> {
    let img_min = w.min(h) as f32;
    // Screen step in pixels: the higher the frequency → the smaller the cell.
    let step = screen_step(img_min, cfg.screen_frequency);
    // Grid bounds in rotated space (wide enough to cover the whole image).
    let half_diag = ((w as f32).hypot(h as f32)) / 2.0 + step;
    let extent = (half_diag / step).ceil() as i32 + 1;

    let cx = w as f32 / 2.0;
    let cy = h as f32 / 2.0;
    let ang = channel.angle_deg * std::f32::consts::PI / 180.0;
    let (ux, uy) = (ang.cos(), ang.sin());
    let (vx, vy) = (-uy, ux);

    // Min/max radius in pixels, after converting the ratios' different units.
    let (r_min, r_max) = screen_radius_bounds(img_min, step, cfg, 1.0);

    // Sampling cell = 1×1 pixel in image space (not step×step), because the
    // coverage map indexed by (x_pix, y_pix) is read directly. In practice the
    // average is taken over a disk of radius ≈ step/2 around the center.

    let mut dots = Vec::new();
    for j in -extent..=extent {
        if cancel.is_some_and(|token| token.load(Ordering::Relaxed)) {
            return Err(cancelled());
        }
        for i in -extent..=extent {
            // Coordinates in the rotated frame (centered on the image).
            let sx = i as f32 * step;
            let sy = j as f32 * step;
            // Position in image space.
            let px = cx + sx * ux + sy * vx;
            let py = cy + sx * uy + sy * vy;
            if px < 0.0 || py < 0.0 || px >= w as f32 || py >= h as f32 {
                continue;
            }
            // Mean coverage in a disk of radius step/2 around (px, py).
            let cov = sample_coverage_disk(&channel.coverage, w, h, px, py, step * 0.5);
            if cov <= 0.005 {
                continue;
            }
            let radius = radius_for_coverage(cov, r_min, r_max);
            // Anti-suppression of the too small ones.
            if radius < 0.5 {
                continue;
            }
            dots.push(Dot {
                x: px,
                y: py,
                color: channel.color,
                radius,
            });
        }
    }
    Ok(dots)
}

/// Mean of `coverage` (quantized to u8) inside a disk centered on `(px, py)`
/// of radius `r`. Returns a value ∈ [0, 1].
fn sample_coverage_disk(coverage: &[u8], w: u32, h: u32, px: f32, py: f32, r: f32) -> f32 {
    let r_i = r.ceil() as i64;
    if r_i <= 0 {
        let ix = px as u32 % w;
        let iy = py as u32 % h;
        return coverage[(iy * w + ix) as usize] as f32 / 255.0;
    }
    let r2 = r * r;
    let mut sum = 0u32;
    let mut n = 0u32;
    let cx_i = px as i64;
    let cy_i = py as i64;
    let iw = i64::from(w);
    let ih = i64::from(h);

    // Intersect the disk's integer bounding box with the image before doing
    // any distance work. Distances stay in i64 even for a pathological radius.
    let dx_min = (-r_i).max(-cx_i);
    let dx_max = r_i.min(iw - 1 - cx_i);
    let dy_min = (-r_i).max(-cy_i);
    let dy_max = r_i.min(ih - 1 - cy_i);
    let fallback = || {
        let ix = (px as u32).min(w - 1);
        let iy = (py as u32).min(h - 1);
        coverage[(iy * w + ix) as usize] as f32 / 255.0
    };
    if dx_min > dx_max || dy_min > dy_max {
        return fallback();
    }

    for dy in dy_min..=dy_max {
        let py_i = cy_i + dy;
        for dx in dx_min..=dx_max {
            let distance_sq = dx * dx + dy * dy;
            // Keep the historical f32 boundary comparison while avoiding the
            // i32 overflow of squaring large offsets.
            if distance_sq as f32 > r2 {
                continue;
            }
            let px_i = cx_i + dx;
            sum += coverage[(py_i as u32 * w + px_i as u32) as usize] as u32;
            n += 1;
        }
    }
    if n > 0 {
        sum as f32 / (n as f32 * 255.0)
    } else {
        fallback()
    }
}

// ─── FM screening (stochastic) ───────────────────────────────────────────────
//
// Pragmatic variant of "frequency-modulated" screening: the rotated grid is kept
// (as in AM), but the coverage is examined at every point and the dot is emitted
// only with probability ≈ coverage. The radius is nearly constant (= r_max), it
// is the **density** of the dots that encodes the ink coverage (unlike in AM,
// where it is the **size** that encodes). The sub-pixel jitter breaks the
// regular look of the grid → direct effect → a more organic, less moiréd render.

fn screen_fm_dimensions_with_cancel(
    w: u32,
    h: u32,
    channel: InkChannel,
    cfg: &HalftoneConfig,
    cancel: &AtomicBool,
) -> Result<Vec<Dot>> {
    screen_fm_dimensions_impl(w, h, channel, cfg, Some(cancel))
}

fn screen_fm_dimensions_impl(
    w: u32,
    h: u32,
    channel: InkChannel,
    cfg: &HalftoneConfig,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<Dot>> {
    let img_min = w.min(h) as f32;
    let step = screen_step(img_min, cfg.screen_frequency);
    let half_diag = ((w as f32).hypot(h as f32)) / 2.0 + step;
    let extent = (half_diag / step).ceil() as i32 + 1;

    let cx = w as f32 / 2.0;
    let cy = h as f32 / 2.0;
    let ang = channel.angle_deg * std::f32::consts::PI / 180.0;
    let (ux, uy) = (ang.cos(), ang.sin());
    let (vx, vy) = (-uy, ux);

    let (r_min, r_max) = screen_radius_bounds(img_min, step, cfg, 0.5);

    // Deterministic RNG per (channel, seed). A simple derivation from the seed
    // and from the channel color to get independent placements.
    let seed = cfg
        .rng_seed
        .unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0xdeadbeef)
        })
        .wrapping_mul(0x9E3779B97F4A7C15)
        .wrapping_add(
            (channel.color[0] as u64) << 40
                | (channel.color[1] as u64) << 24
                | channel.color[2] as u64,
        );
    let mut rng: u64 = seed;

    let mut dots = Vec::new();
    for j in -extent..=extent {
        if cancel.is_some_and(|token| token.load(Ordering::Relaxed)) {
            return Err(cancelled());
        }
        for i in -extent..=extent {
            // Coordinates in the rotated frame (centered on the image).
            let sx = i as f32 * step;
            let sy = j as f32 * step;
            // Position in image space.
            let px = cx + sx * ux + sy * vx;
            let py = cy + sx * uy + sy * vy;
            if px < 0.0 || py < 0.0 || px >= w as f32 || py >= h as f32 {
                continue;
            }
            let cov = sample_coverage_disk(&channel.coverage, w, h, px, py, step * 0.5);
            if cov <= 0.005 {
                continue;
            }
            // Stochastic acceptance: the dot is emitted with probability = cov.
            let thr = lcg_next(&mut rng);
            if thr > cov {
                continue;
            }
            // Light sub-pixel jitter to break the regularity of the grid.
            let jx = (lcg_next(&mut rng) - 0.5) * step * 0.4;
            let jy = (lcg_next(&mut rng) - 0.5) * step * 0.4;
            // Radius nearly constant (slight variation for naturalness).
            let r = radius_for_coverage(0.7 + 0.3 * lcg_next(&mut rng), r_min, r_max);
            if r < 0.5 {
                continue;
            }
            dots.push(Dot {
                x: px + jx,
                y: py + jy,
                color: channel.color,
                radius: r,
            });
        }
    }
    Ok(dots)
}

/// LCG dedicated to FM screening (independent of the crate's
/// sampling::lcg_next to avoid breaking encapsulation). Same algorithm.
fn lcg_next(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 32) as f32) / (u32::MAX as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::params::{Algorithm, FilterParams};

    /// Historical small-radius sampler, used to pin normal rendering behavior.
    fn sample_coverage_disk_reference(
        coverage: &[u8],
        w: u32,
        h: u32,
        px: f32,
        py: f32,
        r: f32,
    ) -> f32 {
        let r_i = r.ceil() as i32;
        let r2 = r * r;
        let cx_i = px as i32;
        let cy_i = py as i32;
        let mut sum = 0u32;
        let mut n = 0u32;
        for dy in -r_i..=r_i {
            let py_i = cy_i + dy;
            if py_i < 0 || py_i >= h as i32 {
                continue;
            }
            for dx in -r_i..=r_i {
                if (dx * dx + dy * dy) as f32 > r2 {
                    continue;
                }
                let px_i = cx_i + dx;
                if px_i < 0 || px_i >= w as i32 {
                    continue;
                }
                sum += coverage[(py_i as u32 * w + px_i as u32) as usize] as u32;
                n += 1;
            }
        }
        sum as f32 / (n as f32 * 255.0)
    }

    #[test]
    fn cmyk_separation_matches_the_direct_pixel_formula() {
        let src = RgbImage::from_fn(9, 7, |x, y| {
            image::Rgb([(x * 29) as u8, (y * 37) as u8, ((x + y) * 19) as u8])
        });
        let cancel = AtomicBool::new(false);
        let channels = separate_cmyk(&src, [0.0; 4], &cancel).unwrap();
        assert_eq!(channels.len(), 4);
        for (idx, pixel) in src.pixels().enumerate() {
            let [r, g, b] = [
                pixel[0] as f32 / 255.0,
                pixel[1] as f32 / 255.0,
                pixel[2] as f32 / 255.0,
            ];
            let k_inv = r.max(g).max(b);
            let k = 1.0 - k_inv;
            let scale = if k < 1.0 { 1.0 / k_inv.max(1e-6) } else { 0.0 };
            let expected = [
                cov_u8(((1.0 - r - k) * scale).clamp(0.0, 1.0)),
                cov_u8(((1.0 - g - k) * scale).clamp(0.0, 1.0)),
                cov_u8(((1.0 - b - k) * scale).clamp(0.0, 1.0)),
                cov_u8(k),
            ];
            for (channel, value) in expected.iter().enumerate() {
                assert_eq!(
                    channels[channel].coverage[idx], *value,
                    "canal {channel}, pixel {idx}"
                );
            }
        }
    }

    #[test]
    fn dominant_separation_assigns_each_pixel_to_its_best_channel() {
        let colors = [[255u8, 0, 0], [0, 255, 0], [0, 0, 255]];
        let src = RgbImage::from_fn(23, 17, |x, y| {
            image::Rgb(colors[((x / 7) + (y / 5)) as usize % colors.len()])
        });
        let cancel = AtomicBool::new(false);
        let channels = separate_dominant(&src, 3, 0.0, None, &cancel).unwrap();
        assert_eq!(channels.len(), 3);
        let channel_colors: std::collections::HashSet<_> =
            channels.iter().map(|c| c.color).collect();
        assert_eq!(channel_colors.len(), 3, "trois encres distinctes");
        for idx in 0..(src.width() * src.height()) as usize {
            let nonzero: Vec<usize> = channels
                .iter()
                .enumerate()
                .filter(|(_, c)| c.coverage[idx] != 0)
                .map(|(i, _)| i)
                .collect();
            assert_eq!(nonzero.len(), 1, "pixel {idx} : {nonzero:?}");
            assert_eq!(
                channels[nonzero[0]].coverage[idx], 255,
                "une couleur présente dans la source doit avoir une couverture pleine"
            );
        }
    }

    #[test]
    fn parallel_channel_screening_preserves_channel_and_dot_order() {
        let src = RgbImage::from_fn(29, 23, |x, y| {
            image::Rgb([(x * 17) as u8, (y * 23) as u8, ((x + y) * 11) as u8])
        });
        let angles = [15.0, 75.0, 0.0, 45.0];
        for screening in [Screening::Am, Screening::Fm] {
            let mode = HalftoneMode::Cmyk { angles };
            let cfg = HalftoneConfig {
                mode: &mode,
                screening,
                screen_frequency: 12.0,
                dot_shape: crate::filter::params::DotShape::Circle,
                min_radius_ratio: 0.002,
                max_dot_ratio: 0.85,
                rng_seed: Some(5),
            };
            let cancel = AtomicBool::new(false);

            // Sequential reference: channels in order, each channel's dots in
            // generation order.
            let mut reference = Vec::new();
            for channel in separate_cmyk(&src, angles, &cancel).unwrap() {
                let dots = match screening {
                    Screening::Am => screen_am_dimensions(29, 23, channel, &cfg),
                    Screening::Fm => {
                        screen_fm_dimensions_with_cancel(29, 23, channel, &cfg, &cancel).unwrap()
                    }
                };
                reference.extend(dots);
            }

            let actual = screen_channels(
                29,
                23,
                separate_cmyk(&src, angles, &cancel).unwrap(),
                &cfg,
                &cancel,
            )
            .unwrap();
            assert_eq!(actual.len(), reference.len(), "{screening:?}");
            for (actual, expected) in actual.iter().zip(&reference) {
                assert_eq!(actual.x.to_bits(), expected.x.to_bits(), "{screening:?}");
                assert_eq!(actual.y.to_bits(), expected.y.to_bits(), "{screening:?}");
                assert_eq!(
                    actual.radius.to_bits(),
                    expected.radius.to_bits(),
                    "{screening:?}"
                );
                assert_eq!(actual.color, expected.color, "{screening:?}");
            }
        }
    }

    #[test]
    fn coverage_clipping_preserves_the_normal_disk() {
        let (w, h) = (7u32, 5u32);
        let coverage: Vec<u8> = (0..w * h).map(|i| ((i * 37 + 11) % 256) as u8).collect();
        for (px, py, r) in [(3.2, 2.4, 2.75), (0.4, 0.7, 1.5), (6.5, 4.2, 2.0)] {
            assert_eq!(
                sample_coverage_disk(&coverage, w, h, px, py, r),
                sample_coverage_disk_reference(&coverage, w, h, px, py, r),
                "échantillonnage changé en ({px}, {py}), r={r}"
            );
        }
    }

    #[test]
    fn coverage_sampling_clips_a_pathological_radius_to_the_image() {
        let (w, h) = (8u32, 6u32);
        let coverage: Vec<u8> = (0..w * h).map(|i| ((i * 53 + 7) % 256) as u8).collect();
        let actual = sample_coverage_disk(&coverage, w, h, 3.5, 2.5, 100_000.0);
        let sum: u32 = coverage.iter().map(|&value| u32::from(value)).sum();
        let expected = sum as f32 / ((w * h) as f32 * 255.0);
        assert_eq!(actual, expected);
    }

    #[test]
    fn screen_step_is_bounded_without_changing_normal_cells() {
        assert_eq!(screen_step(64.0, 60.0), 2.0);
        assert_eq!(screen_step(1.0, 60.0), 2.0);
        assert_eq!(screen_step(32.0, 0.0001), 32.0);
    }

    #[test]
    fn high_frequency_extreme_minimum_radius_stays_within_the_screen_step() {
        let mode = HalftoneMode::Cmyk { angles: [0.0; 4] };
        let cfg = HalftoneConfig {
            mode: &mode,
            screening: Screening::Am,
            screen_frequency: 60.0,
            dot_shape: crate::filter::params::DotShape::Circle,
            min_radius_ratio: 1.0,
            max_dot_ratio: 1.0,
            rng_seed: Some(1),
        };
        let step = screen_step(1000.0, cfg.screen_frequency);
        let channel = InkChannel {
            color: [0, 0, 0],
            angle_deg: 0.0,
            coverage: vec![255; 1000 * 1000],
        };
        let dots = screen_am_dimensions(1000, 1000, channel, &cfg);

        assert!(!dots.is_empty());
        assert!(dots.iter().all(|dot| dot.radius <= step + 1e-4));
        assert!(dots.iter().all(|dot| dot.radius >= step - 1e-4));
        // The pathological minimum used to reverse the interpolation. It now
        // collapses to the maximum, so coverage can only be non-decreasing.
        let radii = [0.0, 0.25, 0.5, 1.0].map(|cov| radius_for_coverage(cov, step, step));
        assert!(radii.windows(2).all(|pair| pair[0] <= pair[1]));
    }

    #[test]
    fn halftone_radius_and_rendered_coverage_increase_with_ink_coverage() {
        let mode = HalftoneMode::Cmyk { angles: [0.0; 4] };
        let cfg = HalftoneConfig {
            mode: &mode,
            screening: Screening::Am,
            screen_frequency: 10.0,
            dot_shape: crate::filter::params::DotShape::Circle,
            min_radius_ratio: 0.0,
            max_dot_ratio: 1.0,
            rng_seed: Some(1),
        };
        let step = screen_step(100.0, cfg.screen_frequency);
        let (r_min, r_max) = screen_radius_bounds(100.0, step, &cfg, 1.0);
        let radii = [0.0, 0.25, 0.5, 1.0].map(|cov| radius_for_coverage(cov, r_min, r_max));
        assert!(radii.windows(2).all(|pair| pair[0] < pair[1]));

        let src = RgbImage::from_pixel(100, 100, Rgb([255, 255, 255]));
        let params = FilterParams {
            transparent: true,
            ..FilterParams::default()
        };
        let covered = [32u8, 128, 255].map(|coverage| {
            let channel = InkChannel {
                color: [0, 0, 0],
                angle_deg: 0.0,
                coverage: vec![coverage; 100 * 100],
            };
            let dots = screen_am_dimensions(100, 100, channel, &cfg);
            let out = crate::filter::render::render_halftone(&src, &dots, &params);
            out.pixels().filter(|pixel| pixel[3] > 0).count()
        });
        assert!(
            covered.windows(2).all(|pair| pair[0] < pair[1]),
            "couverture rendue non croissante : {covered:?}"
        );
    }

    #[test]
    fn very_low_am_frequency_renders_without_leaving_the_image() {
        let src = RgbImage::from_pixel(64, 32, Rgb([0, 0, 0]));
        let params = FilterParams {
            algorithm: Algorithm::Halftone,
            halftone: HalftoneMode::Cmyk {
                angles: [15.0, 75.0, 0.0, 45.0],
            },
            halftone_frequency: 0.0001,
            rng_seed: Some(3),
            ..FilterParams::default()
        };
        let (out, _) =
            crate::filter::apply_rgba(&src, &params).expect("halftone à fréquence basse");
        assert_eq!(out.dimensions(), (64, 32));
        assert!(
            out.pixels()
                .any(|pixel| pixel[0] != 255 || pixel[1] != 255 || pixel[2] != 255),
            "un écran noir doit produire de l'encre"
        );
    }
}
