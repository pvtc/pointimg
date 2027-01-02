use crate::filter::cancelled;
use crate::filter::params::{Dot, DotShape, FilterParams};
use crate::filter::util::update_centers;
use anyhow::Result;
use image::{Rgb, RgbImage, Rgba, RgbaImage};
use rayon::prelude::*;
use std::f32::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};

// ─── Common render ────────────────────────────────────────────────────────────

// ─── Anti-aliasing ───────────────────────────────────────────────────────────

/// Supersampling factor: 4×4 = 16 sub-pixels per pixel.
/// Quality/perf compromise: covers 16 opacity levels per edge pixel.
const AA_SS: u32 = 4;
const AA_TOTAL: u32 = AA_SS * AA_SS;
const AA_STEP: f32 = 1.0 / AA_SS as f32;

/// Coverage (in sixteenths of a pixel) of a pixel by a convex shape,
/// in local coords `(lx, ly)` centered on the dot.
///
/// Pretest of the 4 corners of the pixel: for a convex shape,
///   - 4 corners inside ⇒ fully covered pixel (fast path).
///   - otherwise ⇒ 4×4 supersampling.
///
/// Four outside corners plus an outside centroid do **not** prove that a convex
/// shape misses the pixel: a thin ellipse or polygon can cross between those
/// five probes and still contain sub-pixel samples.
///
/// `cx`, `cy`: float position of the dot center in image coords.
#[inline]
fn coverage_aa<F>(px: i32, py: i32, cx: f32, cy: f32, inside: F) -> u32
where
    F: Fn(f32, f32) -> bool,
{
    let lx_lo = px as f32 - 0.5 - cx;
    let lx_hi = lx_lo + 1.0;
    let ly_lo = py as f32 - 0.5 - cy;
    let ly_hi = ly_lo + 1.0;

    let c00 = inside(lx_lo, ly_lo);
    let c10 = inside(lx_hi, ly_lo);
    let c01 = inside(lx_lo, ly_hi);
    let c11 = inside(lx_hi, ly_hi);

    if c00 && c10 && c01 && c11 {
        return AA_TOTAL;
    }
    let mut count = 0u32;
    for sy in 0..AA_SS {
        let ly = ly_lo + (sy as f32 + 0.5) * AA_STEP;
        for sx in 0..AA_SS {
            let lx = lx_lo + (sx as f32 + 0.5) * AA_STEP;
            if inside(lx, ly) {
                count += 1;
                if count == AA_TOTAL {
                    return AA_TOTAL;
                }
            }
        }
    }
    count
}

pub(crate) fn render(src: &RgbImage, dots: &[Dot], params: &FilterParams) -> RgbImage {
    let (w, h) = src.dimensions();
    let bg_rgb = params.bg_color;
    let mut dst = RgbImage::from_pixel(w, h, Rgb(bg_rgb));
    if w == 0 || h == 0 {
        return dst;
    }

    // With a palette + dithering, the original average colors of the dots are
    // kept and the rendered image is post-quantized with the chosen algorithm.
    let quantized: Vec<Dot>;
    let palette_centers: Vec<[u8; 3]>;
    let (dots_to_draw, dither_palette): (&[Dot], &[[u8; 3]]) = match params.palette_size {
        Some(n_colors) if params.dithering.is_on() => {
            let n = n_colors.max(2);
            palette_centers = quantize_palette_centers(dots, n);
            (dots, &palette_centers[..])
        }
        Some(n_colors) => {
            quantized = quantize_dots(dots, n_colors.max(2));
            (&quantized, &[][..])
        }
        None => (dots, &[][..]),
    };

    // Sort: the biggest dots first (background), the small ones last (foreground)
    let mut sorted: Vec<&Dot> = dots_to_draw.iter().collect();
    sorted.sort_unstable_by(|a, b| b.radius.total_cmp(&a.radius));

    draw_sorted_bands_rgb(&mut dst, &sorted, params.dot_shape);

    if !dither_palette.is_empty() {
        crate::filter::dither::apply(&mut dst, dither_palette, params.dithering);
    }
    dst
}

/// Half-extent (in pixels) of the square bounding box searched around a dot
/// center: the shape's largest radius plus one pixel of anti-aliasing margin.
#[inline]
fn dot_bbox(r_f: f32, shape: DotShape) -> i32 {
    match shape {
        DotShape::Ellipse { aspect, .. } => {
            let b = (r_f / aspect.max(0.01)).max(1.0);
            (r_f.max(b).ceil() as i32) + 1
        }
        _ => (r_f.ceil() as i32) + 1,
    }
}

/// Rows a dot can paint: its bounding box clipped to the image.
///
/// The banded renderers precompute it once per dot, so a band can skip the
/// dots that fall entirely outside it without redoing the geometry.
fn dot_y_range(dot: &Dot, shape: DotShape, img_h: u32) -> (i32, i32) {
    let b = dot_bbox(dot.radius, shape) as f32;
    let py_min = ((dot.y - b).ceil() as i32).max(0);
    let py_max = ((dot.y + b).floor() as i32).min(img_h as i32 - 1);
    (py_min, py_max)
}

/// Per band, the indices of the dots whose vertical extent intersects it, in
/// the order of the input (hence in global draw order).
///
/// Without it, every band scans the whole dot list: O(bands × dots) calls to
/// the drawing prologue even though a dot usually touches a single band. The
/// lists preserve order, so each band replays exactly the same dots as before,
/// in the same order: the output is unchanged.
fn band_buckets(
    ranges: impl Iterator<Item = (i32, i32)>,
    n_bands: usize,
    band_rows: usize,
) -> Vec<Vec<usize>> {
    let mut buckets = vec![Vec::new(); n_bands];
    for (index, (py_min, py_max)) in ranges.enumerate() {
        if py_max < py_min {
            continue;
        }
        // Ranges are image-clipped by `dot_y_range`, but the helper stays
        // total: a negative row simply belongs to the first band, and a row
        // past the last band to the last one.
        let first = (py_min.max(0) as usize / band_rows).min(n_bands - 1);
        let last = (py_max.max(0) as usize / band_rows).min(n_bands - 1);
        for bucket in &mut buckets[first..=last] {
            bucket.push(index);
        }
    }
    buckets
}

/// Draws the dots in parallel horizontal bands (by radius). Each band applies
/// the dots in the global order (decreasing radius) while bounding the pixels
/// to its own lines — a result identical to sequential drawing.
fn draw_sorted_bands_rgb(dst: &mut RgbImage, sorted: &[&Dot], shape: DotShape) {
    let (w, h) = dst.dimensions();
    let stride = w as usize * 3;
    let n_threads = rayon::current_num_threads().max(1);
    let target_bands = (n_threads * 4).min(h as usize).max(1);
    // Compute band_rows, then derive the ACTUAL number of bands that
    // par_chunks_mut will produce. Using target_bands directly can cause
    // ceil(h / band_rows) != target_bands, leaving some buckets unrendered.
    let band_rows = (h as usize).div_ceil(target_bands);
    let n_bands = (h as usize).div_ceil(band_rows);
    let buckets = band_buckets(
        sorted.iter().map(|dot| dot_y_range(dot, shape, h)),
        n_bands,
        band_rows,
    );
    let raw: &mut [u8] = dst.as_mut();
    raw.par_chunks_mut(band_rows * stride)
        .enumerate()
        .for_each(|(b, band)| {
            let y0 = b * band_rows;
            let y1 = y0.saturating_add(band_rows).min(h as usize);
            for &index in &buckets[b] {
                let dot = sorted[index];
                if dot.radius <= 0.0 {
                    continue;
                }
                let color = dot.color;
                draw_dot_clipped(
                    w,
                    h,
                    dot.x,
                    dot.y,
                    dot.radius,
                    shape,
                    (y0 as u32, y1 as u32),
                    // `impl FnMut` rather than `&mut dyn FnMut`: the closure
                    // is monomorphized with the call, so `(py - y0) * stride`
                    // is hoisted out of the loop over `px` and the call is no
                    // longer indirect. Identical output, one call fewer per
                    // blended pixel.
                    &mut |px: u32, py: u32, cov: u32| {
                        let off = (py as usize - y0) * stride + px as usize * 3;
                        blend_rgb_band(band, off, color, cov);
                    },
                );
            }
        });
}

/// RGB blend of a pixel (same formula as the sequential path).
#[inline]
fn blend_rgb_band(band: &mut [u8], off: usize, color: [u8; 3], coverage: u32) {
    debug_assert!(coverage > 0 && coverage <= AA_TOTAL);
    if coverage == AA_TOTAL {
        band[off..off + 3].copy_from_slice(&color);
        return;
    }
    let a = coverage as f32 / AA_TOTAL as f32;
    let inv = 1.0 - a;
    let p = &mut band[off..off + 3];
    for c in 0..3 {
        let v = p[c] as f32 * inv + color[c] as f32 * a + 0.5;
        p[c] = if v > 255.0 { 255 } else { v as u8 };
    }
}

/// Draws an anti-aliased dot according to the chosen shape, bounded to the
/// lines `y_clip = (y0, y1)` (out-of-clip lines ignored → band drawing).
///
/// `(cx_f, cy_f)`: center in pixels (float, preserves the sub-pixel position).
/// `r_f`: radius in pixels (float).
/// `blend(px, py, coverage)` paints the touched pixel (coverage ∈ (0, AA_TOTAL]).
#[allow(clippy::too_many_arguments)]
fn draw_dot_clipped(
    img_w: u32,
    img_h: u32,
    cx_f: f32,
    cy_f: f32,
    r_f: f32,
    shape: DotShape,
    y_clip: (u32, u32),
    blend: &mut impl FnMut(u32, u32, u32),
) {
    let b = dot_bbox(r_f, shape) as f32;
    let (iw, ih) = (img_w as i32, img_h as i32);

    let px_min = (cx_f - b).ceil() as i32;
    let px_max = (cx_f + b).floor() as i32;
    let py_min = (cy_f - b).ceil() as i32;
    let py_max = (cy_f + b).floor() as i32;
    // Clip to the y_clip band then to the image bounds.
    let px0 = px_min.max(0);
    let px1 = px_max.min(iw - 1);
    let py0 = py_min.max(y_clip.0 as i32).max(0);
    let py1 = py_max.min(y_clip.1 as i32 - 1).min(ih - 1);
    if px0 > px1 || py0 > py1 {
        return;
    }

    match shape {
        DotShape::Circle => {
            let r2 = r_f * r_f;
            for py in py0..=py1 {
                for px in px0..=px1 {
                    let cov = coverage_aa(px, py, cx_f, cy_f, |lx, ly| lx * lx + ly * ly <= r2);
                    if cov > 0 {
                        blend(px as u32, py as u32, cov);
                    }
                }
            }
        }
        DotShape::Square => {
            for py in py0..=py1 {
                for px in px0..=px1 {
                    let cov = coverage_aa(px, py, cx_f, cy_f, |lx, ly| {
                        lx.abs() <= r_f && ly.abs() <= r_f
                    });
                    if cov > 0 {
                        blend(px as u32, py as u32, cov);
                    }
                }
            }
        }
        DotShape::Ellipse { aspect, angle_deg } => {
            let a = r_f;
            let b_axis = (r_f / aspect.max(0.01)).max(1.0);
            let ang = angle_deg * PI / 180.0;
            let (cos_a, sin_a) = (ang.cos(), ang.sin());
            for py in py0..=py1 {
                for px in px0..=px1 {
                    let cov = coverage_aa(px, py, cx_f, cy_f, |lx, ly| {
                        // Inverse rotation: frame of the ellipse.
                        let rx = lx * cos_a + ly * sin_a;
                        let ry = -lx * sin_a + ly * cos_a;
                        (rx / a).powi(2) + (ry / b_axis).powi(2) <= 1.0
                    });
                    if cov > 0 {
                        blend(px as u32, py as u32, cov);
                    }
                }
            }
        }
        DotShape::RegularPolygon { sides } => {
            let n = sides.max(3) as usize;
            for py in py0..=py1 {
                for px in px0..=px1 {
                    let cov = coverage_aa(px, py, cx_f, cy_f, |lx, ly| {
                        point_in_regular_polygon(lx, ly, r_f, n)
                    });
                    if cov > 0 {
                        blend(px as u32, py as u32, cov);
                    }
                }
            }
        }
    }
}

/// Tests whether (px, py) is inside a regular polygon with `n` sides of radius `r`.
///
/// Vertices follow the SVG convention: the first one sits at `-π/2` (top),
/// then every `2π/n` (see `svg::render_svg_from_dots`). Rotating the query
/// point by `+π/2` maps those vertices onto the `k·2π/n` directions used by
/// the sector test below, keeping the raster and SVG shapes in sync.
pub(crate) fn point_in_regular_polygon(px: f32, py: f32, r: f32, n: usize) -> bool {
    let d = (px * px + py * py).sqrt();
    if d > r {
        return false;
    }
    if d == 0.0 {
        return true;
    }
    let angle = py.atan2(px) + PI / 2.0;
    let sector_angle = 2.0 * PI / n as f32;
    let sector = ((angle % sector_angle) + sector_angle) % sector_angle;
    let apothem_angle = sector - sector_angle / 2.0;
    let apothem = r * (PI / n as f32).cos();
    let dist_to_edge = apothem / apothem_angle.cos().abs();
    d <= dist_to_edge
}

#[inline]
fn color_distance_sq(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    dr * dr + dg * dg + db * db
}

/// Deterministic farthest-point initialization (the deterministic form of
/// k-means++). Start with the most frequent color, then repeatedly choose the
/// unique color farthest from every chosen center. Ties keep the first color in
/// order of appearance, so no RNG or hash iteration order can affect a preset.
fn diverse_initial_centers(
    unique_colors: &[[u8; 3]],
    dot_to_unique: &[usize],
    n: usize,
) -> Vec<[f32; 3]> {
    let mut frequencies = vec![0usize; unique_colors.len()];
    for &idx in dot_to_unique {
        frequencies[idx] += 1;
    }
    let mut first = 0usize;
    for idx in 1..unique_colors.len() {
        if frequencies[idx] > frequencies[first] {
            first = idx;
        }
    }
    let color = unique_colors[first];
    let mut centers = vec![[color[0] as f32, color[1] as f32, color[2] as f32]];
    let mut nearest = vec![f32::INFINITY; unique_colors.len()];

    while centers.len() < n {
        let last = centers.last().expect("initial center exists");
        for (idx, &color) in unique_colors.iter().enumerate() {
            let candidate = [color[0] as f32, color[1] as f32, color[2] as f32];
            nearest[idx] = nearest[idx].min(color_distance_sq(last, &candidate));
        }
        let mut best = 0usize;
        let mut best_distance = f32::NEG_INFINITY;
        for (idx, &distance) in nearest.iter().enumerate() {
            if distance > best_distance {
                best = idx;
                best_distance = distance;
            }
        }
        let color = unique_colors[best];
        centers.push([color[0] as f32, color[1] as f32, color[2] as f32]);
    }
    centers
}

/// Reseeds empty clusters onto unique colors farthest from the currently
/// occupied centers. Already reseeded centers participate in later distance
/// searches, preventing two empty clusters from receiving the same color.
fn reinitialize_empty_centers(centers: &mut [[f32; 3]], unique_colors: &[[u8; 3]], counts: &[u64]) {
    let mut occupied = counts.iter().map(|&count| count > 0).collect::<Vec<_>>();
    for empty in 0..centers.len() {
        if occupied[empty] {
            continue;
        }
        let mut best = 0usize;
        let mut best_distance = f32::NEG_INFINITY;
        for (idx, &color) in unique_colors.iter().enumerate() {
            let candidate = [color[0] as f32, color[1] as f32, color[2] as f32];
            let distance = centers
                .iter()
                .zip(&occupied)
                .filter(|(_, is_occupied)| **is_occupied)
                .map(|(center, _)| color_distance_sq(center, &candidate))
                .fold(f32::INFINITY, f32::min);
            if distance > best_distance {
                best = idx;
                best_distance = distance;
            }
        }
        if best_distance.is_finite() && best_distance > 0.0 {
            let color = unique_colors[best];
            centers[empty] = [color[0] as f32, color[1] as f32, color[2] as f32];
            occupied[empty] = true;
        }
    }
}

/// K-means over the colors of the `dots`, returning up to `n` centers in f32.
/// Common factor between `quantize_dots` (nearest-color mapping) and
/// `quantize_palette_centers` (centers alone, for dithering).
fn compute_centers(dots: &[Dot], n: usize) -> Vec<[f32; 3]> {
    if dots.is_empty() || n == 0 {
        return Vec::new();
    }
    // The colors of the dots do not change between iterations: they are
    // deduplicated once and the closest center is searched only once per
    // unique color. The distance only depends on the color, so the result
    // stays bit-for-bit identical to a per-dot search, but repeating `n`
    // multiplications for identical colors is avoided.
    let (unique_colors, dot_to_unique) = unique_dot_colors(dots);
    compute_centers_from_unique(&unique_colors, &dot_to_unique, dots, n)
}

/// K-means over the deduplicated dot colors. Shared by [`compute_centers`] and
/// [`quantize_dots`], which already deduplicated the colors to remap them: the
/// expensive deduplication (a hash map over every dot) is only run once.
fn compute_centers_from_unique(
    unique_colors: &[[u8; 3]],
    dot_to_unique: &[usize],
    dots: &[Dot],
    n: usize,
) -> Vec<[f32; 3]> {
    if unique_colors.is_empty() || n == 0 {
        return Vec::new();
    }
    if n >= unique_colors.len() {
        return unique_colors
            .iter()
            .map(|&color| [color[0] as f32, color[1] as f32, color[2] as f32])
            .collect();
    }
    let mut centers = diverse_initial_centers(unique_colors, dot_to_unique, n);

    // Pre-allocate accumulation buffers to avoid per-iteration allocations.
    let mut sums = vec![[0f64; 3]; n];
    let mut counts = vec![0u64; n];

    // Stop early when the color centers have converged.
    for _ in 0..10 {
        // Best center per unique color: increasing scan, the first minimum
        // wins (the behavior of `min_by` on the center index), with an early
        // exit on an exact match. Every color is independent, so the search
        // runs in parallel and the collection keeps the index order.
        let best_per_unique: Vec<usize> = unique_colors
            .par_iter()
            .map(|&color| {
                let candidate = [color[0] as f32, color[1] as f32, color[2] as f32];
                let mut best = 0usize;
                let mut best_dist = f32::INFINITY;
                for (i, c) in centers.iter().enumerate() {
                    let d = color_distance_sq(c, &candidate);
                    if d < best_dist {
                        best_dist = d;
                        best = i;
                        if d == 0.0 {
                            break;
                        }
                    }
                }
                best
            })
            .collect();

        // Reset buffers in place instead of reallocating.
        sums.fill([0.0; 3]);
        counts.fill(0);
        // Accumulation in the original order of the dots to preserve the f64
        // sum exactly (hence the bit-for-bit result).
        for (dot, &unique_idx) in dots.iter().zip(dot_to_unique) {
            let best = best_per_unique[unique_idx];
            sums[best][0] += dot.color[0] as f64;
            sums[best][1] += dot.color[1] as f64;
            sums[best][2] += dot.color[2] as f64;
            counts[best] += 1;
        }

        let has_empty = counts.contains(&0);
        let converged = update_centers(&mut centers, &sums, &counts, 0.5);
        if has_empty {
            reinitialize_empty_centers(&mut centers, unique_colors, &counts);
        } else if converged {
            break;
        }
    }
    centers
}

/// Deduplicates the colors of the dots. Returns the list of unique colors (in
/// order of appearance) and, for every dot, the index of its unique color.
fn unique_dot_colors(dots: &[Dot]) -> (Vec<[u8; 3]>, Vec<usize>) {
    use std::collections::HashMap;
    let mut index_of: HashMap<[u8; 3], usize> = HashMap::with_capacity(dots.len());
    let mut unique = Vec::new();
    let mut mapping = Vec::with_capacity(dots.len());
    for dot in dots {
        let color = dot.color;
        let idx = *index_of.entry(color).or_insert_with(|| {
            unique.push(color);
            unique.len() - 1
        });
        mapping.push(idx);
    }
    (unique, mapping)
}

/// Palette centers in u8 (useful for Floyd-Steinberg dithering).
pub(crate) fn quantize_palette_centers(dots: &[Dot], n: usize) -> Vec<[u8; 3]> {
    if n == 0 || dots.is_empty() {
        return Vec::new();
    }
    if n >= dots.len() {
        // K-means has nothing to reduce in this case. Keep every available
        // color, in order of appearance, so dithering is not silently disabled.
        return unique_dot_colors(dots).0;
    }
    compute_centers(dots, n)
        .iter()
        .map(|c| [c[0] as u8, c[1] as u8, c[2] as u8])
        .collect()
}

/// Quantizes the colors of the dots to `n` colors via simple k-means over RGB,
/// then remaps every dot to its closest center (nearest-color).
pub(crate) fn quantize_dots(dots: &[Dot], n: usize) -> Vec<Dot> {
    if dots.is_empty() || n >= dots.len() {
        return dots.to_vec();
    }
    // Deduplicate the dot colors so the nearest-center search runs once per
    // unique color: several dots sharing a color must always get the same
    // palette entry anyway, and the result stays bit-for-bit identical.
    let (unique_colors, dot_to_unique) = unique_dot_colors(dots);
    if n >= unique_colors.len() {
        return dots.to_vec();
    }
    let centers = compute_centers_from_unique(&unique_colors, &dot_to_unique, dots, n);

    let remap: Vec<[u8; 3]> = unique_colors
        .par_iter()
        .map(|color| {
            centers
                .iter()
                .min_by(|a, b| {
                    let distance = |c: &[f32; 3]| {
                        (c[0] - color[0] as f32).powi(2)
                            + (c[1] - color[1] as f32).powi(2)
                            + (c[2] - color[2] as f32).powi(2)
                    };
                    distance(a).total_cmp(&distance(b))
                })
                .map(|c| [c[0] as u8, c[1] as u8, c[2] as u8])
                .unwrap_or(*color)
        })
        .collect();

    // Remap every dot to the color of its closest center
    dots.iter()
        .zip(&dot_to_unique)
        .map(|(dot, &unique)| Dot {
            color: remap[unique],
            ..*dot
        })
        .collect()
}

// ─── Radius computation ──────────────────────────────────────────────────────

pub(crate) fn radius_for_dot(
    lum: f32,
    local_density: f32, // 0=uniform 1=detailed
    img_min_side: f32,
    params: &FilterParams,
) -> f32 {
    let r_min = params.min_radius_ratio * img_min_side;
    let r_max = params.max_radius_ratio * img_min_side;

    // Halftone: dark → large (lum=0 → r_max, lum=1 → r_min)
    let r_lum = r_max - (r_max - r_min) * lum;

    // Uniformity: flat zone → pushed even larger
    let uniformity = 1.0 - local_density;
    let boost = 1.0 + uniformity * params.variance_sensitivity * (params.max_boost - 1.0);
    (r_lum * boost).min(params.max_boost * r_max)
}

/// Compresses a radius that exceeds `cap`, without clipping it abruptly.
///
/// Radii at or below `cap` are left untouched; above it the excess decays
/// exponentially, so the result tends towards `cap` while the transition is
/// smooth (the derivative is continuous at `cap`). Grid and Voronoi use a
/// hard nearest-neighbour/grid cap; Quadtree and K-means historically had no
/// cap at all, where a hard one would shrink every dot several-fold and change
/// the look of the presets. This keeps ordinary dots nearly identical and only
/// reins in the pathological overlaps.
pub(crate) fn soft_cap_radius(r: f32, cap: f32) -> f32 {
    if cap <= 0.0 || r <= 0.0 {
        return r;
    }
    // r / (1 + (r/cap)^4)^(1/4): monotone, ≈ r well below the cap, and tends
    // towards `cap` from below. An exponential decay of the *excess* was
    // rejected: it decreased again past r = 2·cap, so raising `max_boost`
    // could paradoxically make the dots smaller.
    let ratio = r / cap;
    r / (1.0 + ratio.powi(4)).powf(0.25)
}

// ─── RGBA rendering (transparent background) ─────────────────────────────────

/// RGBA variant of `render`. When `params.transparent`, the initial background
/// is transparent (alpha 0); the pixels not covered by a dot stay transparent.
/// Otherwise the initial background is `bg_color` opaque (identical to `render`
/// but in RGBA).
pub fn render_rgba(src: &RgbImage, dots: &[Dot], params: &FilterParams) -> RgbaImage {
    let never_cancel = AtomicBool::new(false);
    render_rgba_impl(src, dots, params, Some(&never_cancel))
        .expect("a disabled cancellation token cannot interrupt RGBA rendering")
}

/// Cancellation-aware RGBA renderer used by the interactive frontends.
pub(crate) fn render_rgba_with_cancel(
    src: &RgbImage,
    dots: &[Dot],
    params: &FilterParams,
    cancel: &AtomicBool,
) -> Result<RgbaImage> {
    render_rgba_impl(src, dots, params, Some(cancel))
}

fn render_rgba_impl(
    src: &RgbImage,
    dots: &[Dot],
    params: &FilterParams,
    cancel: Option<&AtomicBool>,
) -> Result<RgbaImage> {
    if cancel.is_some_and(|token| token.load(Ordering::Relaxed)) {
        return Err(cancelled());
    }
    let (w, h) = src.dimensions();
    let bg_pixel = if params.transparent {
        Rgba([
            params.bg_color[0],
            params.bg_color[1],
            params.bg_color[2],
            0,
        ])
    } else {
        Rgba([
            params.bg_color[0],
            params.bg_color[1],
            params.bg_color[2],
            255,
        ])
    };
    let mut dst = RgbaImage::from_pixel(w, h, bg_pixel);
    if w == 0 || h == 0 {
        return Ok(dst);
    }

    let quantized: Vec<Dot>;
    let palette_centers: Vec<[u8; 3]>;
    let (dots_to_draw, dither_palette): (&[Dot], &[[u8; 3]]) = match params.palette_size {
        Some(n_colors) if params.dithering.is_on() => {
            palette_centers = quantize_palette_centers(dots, n_colors.max(2));
            (dots, &palette_centers)
        }
        Some(n_colors) => {
            quantized = quantize_dots(dots, n_colors.max(2));
            (&quantized, &[])
        }
        None => (dots, &[]),
    };

    let mut sorted: Vec<&Dot> = dots_to_draw.iter().collect();
    sorted.sort_unstable_by(|a, b| b.radius.total_cmp(&a.radius));

    draw_sorted_bands_rgba(&mut dst, &sorted, params.dot_shape, cancel)?;

    if !dither_palette.is_empty() {
        // The dithering works on RGB; the already computed alpha is preserved.
        // Raw-buffer conversion instead of per-pixel get_pixel/put_pixel.
        let mut rgb_raw = Vec::with_capacity((w as usize) * (h as usize) * 3);
        for pixel in dst.as_raw().as_chunks::<4>().0 {
            rgb_raw.extend_from_slice(&pixel[..3]);
        }
        let mut rgb =
            RgbImage::from_raw(w, h, rgb_raw).expect("RGB buffer sized like the RGBA one");
        let never_cancel = AtomicBool::new(false);
        crate::filter::dither::apply_with_cancel(
            &mut rgb,
            dither_palette,
            params.dithering,
            cancel.unwrap_or(&never_cancel),
        )?;
        for (out, dithered) in dst
            .as_mut()
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(rgb.as_raw().as_chunks::<3>().0)
        {
            if out[3] != 0 {
                out[..3].copy_from_slice(dithered);
            }
        }
    }
    Ok(dst)
}

/// Draws the RGBA dots in parallel horizontal bands (by radius).
/// Each band applies the dots in the global order (decreasing radius) while
/// bounding the pixels to its own lines — a result identical to sequential
/// drawing.
fn draw_sorted_bands_rgba(
    dst: &mut RgbaImage,
    sorted: &[&Dot],
    shape: DotShape,
    cancel: Option<&AtomicBool>,
) -> Result<()> {
    if cancel.is_some_and(|token| token.load(Ordering::Relaxed)) {
        return Err(cancelled());
    }
    let interrupted = AtomicBool::new(false);
    let (w, h) = dst.dimensions();
    let stride = w as usize * 4;
    let n_threads = rayon::current_num_threads().max(1);
    let target_bands = (n_threads * 4).min(h as usize).max(1);
    let band_rows = (h as usize).div_ceil(target_bands);
    let n_bands = (h as usize).div_ceil(band_rows);
    let buckets = band_buckets(
        sorted.iter().map(|dot| dot_y_range(dot, shape, h)),
        n_bands,
        band_rows,
    );
    let raw: &mut [u8] = dst.as_mut();
    raw.par_chunks_mut(band_rows * stride)
        .enumerate()
        .for_each(|(b, band)| {
            if interrupted.load(Ordering::Relaxed)
                || cancel.is_some_and(|token| token.load(Ordering::Relaxed))
            {
                interrupted.store(true, Ordering::Relaxed);
                return;
            }
            let y0 = b * band_rows;
            let y1 = y0.saturating_add(band_rows).min(h as usize);
            for &index in &buckets[b] {
                if interrupted.load(Ordering::Relaxed)
                    || cancel.is_some_and(|token| token.load(Ordering::Relaxed))
                {
                    interrupted.store(true, Ordering::Relaxed);
                    return;
                }
                let dot = sorted[index];
                if dot.radius <= 0.0 {
                    continue;
                }
                let color = dot.color;
                draw_dot_clipped(
                    w,
                    h,
                    dot.x,
                    dot.y,
                    dot.radius,
                    shape,
                    (y0 as u32, y1 as u32),
                    &mut |px: u32, py: u32, cov: u32| {
                        let off = (py as usize - y0) * stride + px as usize * 4;
                        blend_rgba_band(band, off, color, cov);
                    },
                );
            }
        });
    if interrupted.load(Ordering::Relaxed) {
        Err(cancelled())
    } else {
        Ok(())
    }
}

/// RGBA blend ("over" operator on alpha) of a pixel (same formula as the
/// sequential path).
#[inline]
fn blend_rgba_band(band: &mut [u8], off: usize, color: [u8; 3], coverage: u32) {
    debug_assert!(coverage > 0 && coverage <= AA_TOTAL);
    if coverage == AA_TOTAL {
        band[off..off + 3].copy_from_slice(&color);
        band[off + 3] = 255;
        return;
    }
    let src_a = coverage as f32 / AA_TOTAL as f32;
    let p = &mut band[off..off + 4];
    let dst_a = p[3] as f32 / 255.0;
    let out_a = src_a + dst_a * (1.0 - src_a);
    if out_a <= 0.0 {
        return;
    }
    let inv_out = 1.0 / out_a;
    let blend_w = dst_a * (1.0 - src_a) * inv_out;
    let src_w = src_a * inv_out;
    for c in 0..3 {
        let v = color[c] as f32 * src_w + p[c] as f32 * blend_w + 0.5;
        p[c] = if v > 255.0 { 255 } else { v as u8 };
    }
    p[3] = (out_a * 255.0 + 0.5) as u8;
}

// ─── Halftone rendering (multiply composite, ink-over-ink) ────────────────────

/// Paints a dot on an RGBA band in **multiply** mode: every already painted
/// pixel is multiplied by the transmission mask of the ink (modulated by the
/// alpha coverage).
///
/// This simulates the subtractive mixing of inks: starting from white paper,
/// two successive inks make each of them absorb a complementary part. Unlike
/// "over" mode, the result of Magenta + Yellow is truly Red and not a
/// yellow/magenta stacking.
fn blend_multiply_coverage(
    band: &mut [u8],
    off: usize,
    ink: [u8; 3],
    coverage: u32,
    transparent: bool,
) {
    debug_assert!(coverage > 0 && coverage <= AA_TOTAL);
    // alpha in [0, 1] = fraction of the pixel covered by the dot.
    let a = coverage as f32 / AA_TOTAL as f32;
    let p = &mut band[off..off + 4];

    if !transparent {
        // Opaque paper: keep the historical multiply exactly (alpha 255).
        if a >= 1.0 {
            // Multiply pleine : dst[i] = dst[i] * mask[i] / 255.
            p[0] = ((p[0] as u32 * ink[0] as u32) / 255) as u8;
            p[1] = ((p[1] as u32 * ink[1] as u32) / 255) as u8;
            p[2] = ((p[2] as u32 * ink[2] as u32) / 255) as u8;
            p[3] = 255;
            return;
        }
        for c in 0..3 {
            let dst_v = p[c] as f32;
            let mask = ink[c] as f32 / 255.0;
            // dst_after_full_ink = dst_v * mask
            // blended = dst_v * (1 - a) + dst_after_full_ink * a
            //         = dst_v * (1 - a + a * mask)
            let factor = 1.0 - a + a * mask;
            let v = dst_v * factor + 0.5;
            p[c] = if v > 255.0 { 255 } else { v as u8 };
        }
        p[3] = 255;
        return;
    }

    // Transparent paper: the ink covers a fraction `a` of the pixel. Compose
    // the alpha in source-over (out_a = a + dst_a·(1-a)), then un-premultiply
    // the RGB so the color stays correct even when dst_a < 255. A pixel that
    // is only touched by 1/16 of a dot keeps alpha ≈ 16 instead of becoming
    // fully opaque. With dst_a = 1 the formula reduces to the opaque case.
    let dst_a = p[3] as f32 / 255.0;
    let out_a = a + dst_a * (1.0 - a);
    if out_a <= 0.0 {
        return;
    }
    let inv_out = 1.0 / out_a;
    for c in 0..3 {
        let dst_v = p[c] as f32;
        let mask = ink[c] as f32 / 255.0;
        // Fully-inked color = dst color multiplied by the ink transmission
        // (the multiply of the opaque path), used as the source of the
        // source-over composite.
        let inked = dst_v * mask;
        let premul = a * inked + dst_a * (1.0 - a) * dst_v;
        let v = premul * inv_out + 0.5;
        p[c] = if v > 255.0 { 255 } else { v as u8 };
    }
    p[3] = (out_a * 255.0 + 0.5) as u8;
}

/// Draws one halftone dot into a parallel band `[y0, y1)` of the canvas.
///
/// The geometry (bounding box, anti-aliasing, clipping) is shared with the RGB
/// path through [`draw_dot_clipped`]: only the compositing differs (multiply
/// instead of "over").
#[allow(clippy::too_many_arguments)]
fn draw_dot_halftone_band(
    img_w: u32,
    img_h: u32,
    band: &mut [u8],
    stride: usize,
    y0: u32,
    y1: u32,
    cx_f: f32,
    cy_f: f32,
    r_f: f32,
    ink: [u8; 3],
    shape: DotShape,
    transparent: bool,
    cancel: &AtomicBool,
) -> Result<()> {
    draw_dot_clipped(
        img_w,
        img_h,
        cx_f,
        cy_f,
        r_f,
        shape,
        (y0, y1),
        &mut |px: u32, py: u32, cov: u32| {
            // Checked per blended pixel: a relaxed load is negligible next to
            // the coverage computation, and a single dot can cover the whole
            // canvas at a very low screen frequency.
            if cancel.load(Ordering::Relaxed) {
                return;
            }
            let off = (py as usize - y0 as usize) * stride + px as usize * 4;
            blend_multiply_coverage(band, off, ink, cov, transparent);
        },
    );
    if cancel.load(Ordering::Relaxed) {
        Err(cancelled())
    } else {
        Ok(())
    }
}

/// Draws halftone dots in parallel horizontal bands.
///
/// Multiply compositing is per pixel, so a band only touches its own rows; and
/// every band still applies the dots in the global generation order, which
/// keeps the rounded `u8` multiply bit-for-bit identical to the sequential
/// loop (a multiply is mathematically commutative, but the intermediate
/// rounding is not).
fn draw_halftone_bands(
    dst: &mut RgbaImage,
    dots: &[Dot],
    shape: DotShape,
    transparent: bool,
    cancel: &AtomicBool,
) -> Result<()> {
    let (w, h) = dst.dimensions();
    let stride = w as usize * 4;
    let n_threads = rayon::current_num_threads().max(1);
    let target_bands = (n_threads * 4).min(h as usize).max(1);
    let band_rows = (h as usize).div_ceil(target_bands);
    let n_bands = (h as usize).div_ceil(band_rows);
    let buckets = band_buckets(
        dots.iter().map(|dot| dot_y_range(dot, shape, h)),
        n_bands,
        band_rows,
    );
    let interrupted = AtomicBool::new(false);
    let raw: &mut [u8] = dst.as_mut();
    raw.par_chunks_mut(band_rows * stride)
        .enumerate()
        .for_each(|(b, band)| {
            let y0 = b * band_rows;
            let y1 = y0.saturating_add(band_rows).min(h as usize);
            for &index in &buckets[b] {
                if interrupted.load(Ordering::Relaxed) || cancel.load(Ordering::Relaxed) {
                    interrupted.store(true, Ordering::Relaxed);
                    return;
                }
                let dot = &dots[index];
                if dot.radius <= 0.0 {
                    continue;
                }
                let drawn = draw_dot_halftone_band(
                    w,
                    h,
                    band,
                    stride,
                    y0 as u32,
                    y1 as u32,
                    dot.x,
                    dot.y,
                    dot.radius,
                    dot.color,
                    shape,
                    transparent,
                    cancel,
                );
                if drawn.is_err() {
                    interrupted.store(true, Ordering::Relaxed);
                    return;
                }
            }
        });
    if interrupted.load(Ordering::Relaxed) || cancel.load(Ordering::Relaxed) {
        Err(cancelled())
    } else {
        Ok(())
    }
}

/// Halftone rendering: starts from the paper (bg_color, or white if
/// multiplicative), and applies every dot in multiply mode. The order does not
/// matter (commutative). The uncovered pixels stay paper.
pub fn render_halftone(src: &RgbImage, dots: &[Dot], params: &FilterParams) -> RgbaImage {
    let never_cancel = AtomicBool::new(false);
    render_halftone_impl(src, dots, params, &never_cancel)
        .expect("a disabled cancellation token cannot interrupt halftone rendering")
}

/// Cancellation-aware halftone compositor.
pub(crate) fn render_halftone_with_cancel(
    src: &RgbImage,
    dots: &[Dot],
    params: &FilterParams,
    cancel: &AtomicBool,
) -> Result<RgbaImage> {
    render_halftone_impl(src, dots, params, cancel)
}

fn render_halftone_impl(
    src: &RgbImage,
    dots: &[Dot],
    params: &FilterParams,
    cancel: &AtomicBool,
) -> Result<RgbaImage> {
    if cancel.load(Ordering::Relaxed) {
        return Err(cancelled());
    }
    let (w, h) = src.dimensions();
    // Paper: in halftone white is the default starting point (multiply does not
    // work on black). If the user has explicitly requested a color, it is used.
    let paper = if params.transparent {
        Rgba([255, 255, 255, 0])
    } else {
        Rgba([
            params.bg_color[0],
            params.bg_color[1],
            params.bg_color[2],
            255,
        ])
    };
    let mut dst = RgbaImage::from_pixel(w, h, paper);
    if w == 0 || h == 0 {
        return Ok(dst);
    }

    // Multiply compositing is per pixel: the dots are drawn in parallel bands,
    // each band replaying the global dot order (see `draw_halftone_bands`).
    draw_halftone_bands(&mut dst, dots, params.dot_shape, params.transparent, cancel)?;
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_aa_does_not_skip_a_fine_circle_between_the_old_probes() {
        let r2 = 0.25f32.powi(2);
        let coverage = coverage_aa(0, 0, 0.25, 0.25, |lx, ly| lx * lx + ly * ly <= r2);
        // The four corners and the pixel center are outside, but the four
        // sub-samples nearest (0.25, 0.25) are inside.
        assert_eq!(coverage, 4);
    }

    #[test]
    fn coverage_aa_does_not_skip_a_fine_ellipse_between_the_old_probes() {
        let (a, b) = (0.35f32, 0.18f32);
        let coverage = coverage_aa(0, 0, 0.25, 0.25, |lx, ly| {
            (lx / a).powi(2) + (ly / b).powi(2) <= 1.0
        });
        assert_eq!(coverage, 4);
    }

    #[test]
    fn soft_cap_is_monotone_and_tends_towards_the_cap() {
        assert_eq!(soft_cap_radius(5.0, 0.0), 5.0);
        // Well below the cap the radius is virtually untouched.
        assert!((soft_cap_radius(3.0, 10.0) - 3.0).abs() < 0.01);
        // The function never exceeds the cap and keeps increasing with r.
        let mut previous = 0.0;
        for r in [1.0, 5.0, 10.0, 20.0, 50.0, 100.0, 1000.0] {
            let capped = soft_cap_radius(r, 10.0);
            assert!(capped <= 10.0, "got {capped} for r={r}");
            assert!(capped > previous, "not monotone at r={r}: {capped}");
            previous = capped;
        }
        // The asymptote is close enough to the cap to keep the spacing
        // semantics, while the knee leaves ordinary dots nearly unchanged.
        assert!(previous > 9.99);
        assert!(soft_cap_radius(10.0, 10.0) > 8.0);
    }

    /// Per-dot assignment reference used to verify that deduplicating the
    /// assignment search stays bit-for-bit identical. Initialization and empty
    /// cluster reseeding are shared deliberately; this test targets the sums.
    fn compute_centers_reference(dots: &[Dot], n: usize) -> Vec<[f32; 3]> {
        if dots.is_empty() || n == 0 {
            return Vec::new();
        }
        let (unique_colors, dot_to_unique) = unique_dot_colors(dots);
        if n >= unique_colors.len() {
            return unique_colors
                .iter()
                .map(|&color| [color[0] as f32, color[1] as f32, color[2] as f32])
                .collect();
        }
        let mut centers = diverse_initial_centers(&unique_colors, &dot_to_unique, n);

        // Pre-allocate accumulation buffers to avoid per-iteration allocations.
        let mut sums = vec![[0f64; 3]; n];
        let mut counts = vec![0u64; n];

        for _ in 0..10 {
            // Reset buffers in place instead of reallocating.
            sums.fill([0.0; 3]);
            counts.fill(0);
            for dot in dots {
                let candidate = [
                    dot.color[0] as f32,
                    dot.color[1] as f32,
                    dot.color[2] as f32,
                ];
                let best = centers
                    .iter()
                    .enumerate()
                    .map(|(i, center)| (i, color_distance_sq(center, &candidate)))
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                sums[best][0] += dot.color[0] as f64;
                sums[best][1] += dot.color[1] as f64;
                sums[best][2] += dot.color[2] as f64;
                counts[best] += 1;
            }

            let has_empty = counts.contains(&0);
            let converged = update_centers(&mut centers, &sums, &counts, 0.5);
            if has_empty {
                reinitialize_empty_centers(&mut centers, &unique_colors, &counts);
            } else if converged {
                break;
            }
        }
        centers
    }

    fn dot(x: f32, y: f32, color: [u8; 3]) -> Dot {
        Dot {
            x,
            y,
            color,
            radius: 1.0,
        }
    }

    #[test]
    fn deduplicated_centers_match_reference_bit_for_bit() {
        // Colors drawn from a small palette → many duplicates, which exercises
        // the deduplication.
        let palette: [[u8; 3]; 8] = [
            [0, 0, 0],
            [255, 255, 255],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [128, 128, 128],
            [200, 30, 90],
            [10, 220, 30],
        ];
        let mut state = 0x1234_5678u64;
        let dots: Vec<Dot> = (0..500)
            .map(|i| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let color = palette[(state >> 33) as usize % palette.len()];
                dot(i as f32, i as f32, color)
            })
            .collect();

        for n in [2usize, 3, 7, 16] {
            let optimized = compute_centers(&dots, n);
            let reference = compute_centers_reference(&dots, n);
            assert_eq!(optimized.len(), reference.len(), "taille pour n={n}");
            for (a, b) in optimized.iter().zip(&reference) {
                assert_eq!(a, b, "centres divergents pour n={n}");
            }
        }
    }

    #[test]
    fn palette_four_keeps_black_red_green_and_blue() {
        let mut dots = Vec::with_capacity(999);
        for _ in 0..750 {
            dots.push(dot(0.0, 0.0, [0, 0, 0]));
        }
        for _ in 0..83 {
            dots.push(dot(1.0, 0.0, [255, 0, 0]));
            dots.push(dot(2.0, 0.0, [0, 255, 0]));
            dots.push(dot(3.0, 0.0, [0, 0, 255]));
        }
        assert_eq!(dots.len(), 999);

        let quantized = quantize_dots(&dots, 4);
        let colors = quantized
            .iter()
            .map(|dot| dot.color)
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(
            colors,
            [[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255]]
                .into_iter()
                .collect()
        );

        let first = compute_centers(&dots, 4);
        let second = compute_centers(&dots, 4);
        for (a, b) in first.iter().zip(&second) {
            assert_eq!(
                [a[0].to_bits(), a[1].to_bits(), a[2].to_bits()],
                [b[0].to_bits(), b[1].to_bits(), b[2].to_bits()],
                "initialisation non déterministe"
            );
        }
    }

    #[test]
    fn diverse_initialization_is_deterministic_with_more_colors_than_centers() {
        let dots = (0..64u8)
            .map(|value| {
                dot(
                    value as f32,
                    value as f32,
                    [value, value.wrapping_mul(3), value.wrapping_mul(7)],
                )
            })
            .collect::<Vec<_>>();
        let first = compute_centers(&dots, 4);
        let second = compute_centers(&dots, 4);
        assert_eq!(first.len(), 4);
        for (a, b) in first.iter().zip(&second) {
            assert_eq!(
                [a[0].to_bits(), a[1].to_bits(), a[2].to_bits()],
                [b[0].to_bits(), b[1].to_bits(), b[2].to_bits()]
            );
        }
        for i in 0..first.len() {
            for j in i + 1..first.len() {
                assert!(color_distance_sq(&first[i], &first[j]) > 0.0);
            }
        }
    }

    #[test]
    fn empty_clusters_are_reseeded_on_distinct_far_colors() {
        let unique = [
            [0, 0, 0],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 255],
        ];
        let mut centers = vec![[0.0f32; 3]; 4];
        reinitialize_empty_centers(&mut centers, &unique, &[2, 0, 0, 0]);

        for i in 0..centers.len() {
            for j in i + 1..centers.len() {
                assert!(
                    color_distance_sq(&centers[i], &centers[j]) > 0.0,
                    "clusters vides réinitialisés sur la même couleur : {centers:?}"
                );
            }
        }
    }

    #[test]
    fn palette_centers_keep_available_colors_when_no_reduction_is_needed() {
        let red = dot(0.0, 0.0, [255, 0, 0]);
        let blue = dot(1.0, 0.0, [0, 0, 255]);
        assert_eq!(
            quantize_palette_centers(&[red.clone(), blue.clone()], 2),
            vec![[255, 0, 0], [0, 0, 255]]
        );
        let duplicate = dot(2.0, 0.0, [255, 0, 0]);
        assert_eq!(
            quantize_palette_centers(&[red, blue, duplicate], 3),
            vec![[255, 0, 0], [0, 0, 255]],
            "les couleurs uniques restent dans leur ordre d'apparition"
        );
    }

    #[test]
    fn band_buckets_hold_exactly_the_intersecting_dots_in_order() {
        // Mixed ranges: before the image, a single row, a full-height dot,
        // inside one band, and a range straddling band boundaries.
        let ranges = [(-3, 2), (5, 5), (0, 100), (10, 12), (40, 40), (7, 9)];
        let (n_bands, band_rows) = (8usize, 13usize);
        let buckets = band_buckets(ranges.iter().copied(), n_bands, band_rows);
        assert_eq!(buckets.len(), n_bands);
        for (b, bucket) in buckets.iter().enumerate() {
            let y0 = (b * band_rows) as i32;
            let y1 = ((b + 1) * band_rows) as i32 - 1;
            for (i, &(py_min, py_max)) in ranges.iter().enumerate() {
                let intersects = py_max >= py_min && py_max >= y0 && py_min <= y1;
                assert_eq!(bucket.contains(&i), intersects, "bande {b}, point {i}");
            }
            // Global order is preserved inside every band.
            assert!(bucket.windows(2).all(|pair| pair[0] < pair[1]));
        }
    }

    #[test]
    fn halftone_render_is_independent_of_the_thread_count() {
        // The bands only change which rows a thread owns; the per-pixel dot
        // order (hence the rounded multiply) must stay identical.
        let src = RgbImage::from_fn(96, 61, |x, y| {
            Rgb([(x * 5) as u8, (y * 7) as u8, ((x ^ y) * 3) as u8])
        });
        let dots: Vec<Dot> = (0..200)
            .map(|i| Dot {
                x: (i * 13 % 96) as f32 + 0.25,
                y: (i * 29 % 61) as f32 + 0.5,
                radius: 1.0 + (i % 7) as f32,
                color: [
                    (i * 11 % 256) as u8,
                    (i * 3 % 256) as u8,
                    (i * 17 % 256) as u8,
                ],
            })
            .collect();
        let params = FilterParams {
            transparent: true,
            ..FilterParams::default()
        };
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool de test")
                .install(|| render_halftone(&src, &dots, &params))
        };
        assert_eq!(run(1).as_raw(), run(8).as_raw());
    }

    #[test]
    fn rgba_dithering_with_two_dots_stays_in_the_available_colors() {
        const RED: [u8; 3] = [255, 0, 0];
        const BLUE: [u8; 3] = [0, 0, 255];
        let bg = [240, 235, 225];
        let src = RgbImage::from_pixel(8, 6, Rgb([0, 0, 0]));
        let dots = vec![
            Dot {
                radius: 1.35,
                ..dot(2.0, 3.0, RED)
            },
            Dot {
                radius: 1.35,
                ..dot(5.0, 3.0, BLUE)
            },
        ];
        let params = FilterParams {
            palette_size: Some(2),
            dithering: crate::filter::dither::Dithering::Bayer4,
            bg_color: bg,
            transparent: true,
            ..FilterParams::default()
        };
        let out = render_rgba(&src, &dots, &params);
        let mut saw_background = false;
        let mut saw_red = false;
        let mut saw_blue = false;
        for pixel in out.pixels() {
            let rgb = [pixel[0], pixel[1], pixel[2]];
            if pixel[3] == 0 {
                assert_eq!(rgb, bg, "le fond transparent conserve ses RGB");
                saw_background = true;
            } else {
                assert!(
                    rgb == RED || rgb == BLUE,
                    "couleur tramée hors palette : {rgb:?}, alpha {}",
                    pixel[3]
                );
                saw_red |= rgb == RED;
                saw_blue |= rgb == BLUE;
            }
        }
        assert!(saw_background && saw_red && saw_blue, "motif incomplet");
    }

    #[test]
    fn unique_dot_colors_groups_identical_colors() {
        let dots = vec![
            dot(0.0, 0.0, [1, 2, 3]),
            dot(1.0, 1.0, [4, 5, 6]),
            dot(2.0, 2.0, [1, 2, 3]),
        ];
        let (unique, mapping) = unique_dot_colors(&dots);
        assert_eq!(unique, vec![[1, 2, 3], [4, 5, 6]]);
        assert_eq!(mapping, vec![0, 1, 0]);
    }

    /// The deduplicated remap must stay bit-for-bit identical to a per-dot
    /// nearest-center search.
    #[test]
    fn deduplicated_quantize_dots_matches_the_per_dot_reference() {
        let palette: [[u8; 3]; 6] = [
            [0, 0, 0],
            [255, 255, 255],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [128, 128, 128],
        ];
        let mut state = 0x9e37_79b9u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            state
        };
        let dots: Vec<Dot> = (0..300)
            .map(|i| {
                let c = palette[(next() >> 33) as usize % palette.len()];
                dot(i as f32, (i * 2) as f32, c)
            })
            .collect();

        for n in [2usize, 3, 5] {
            let actual = quantize_dots(&dots, n);
            let centers = compute_centers(&dots, n);
            let expected: Vec<Dot> = dots
                .iter()
                .map(|dot| {
                    let best_color = centers
                        .iter()
                        .min_by(|a, b| {
                            let distance = |c: &[f32; 3]| {
                                (c[0] - dot.color[0] as f32).powi(2)
                                    + (c[1] - dot.color[1] as f32).powi(2)
                                    + (c[2] - dot.color[2] as f32).powi(2)
                            };
                            distance(a).total_cmp(&distance(b))
                        })
                        .map(|c| [c[0] as u8, c[1] as u8, c[2] as u8])
                        .unwrap_or(dot.color);
                    Dot {
                        color: best_color,
                        ..*dot
                    }
                })
                .collect();
            assert_eq!(actual.len(), expected.len());
            for (a, e) in actual.iter().zip(&expected) {
                assert_eq!(a.color, e.color, "n={n}");
                assert_eq!(a.x.to_bits(), e.x.to_bits());
                assert_eq!(a.y.to_bits(), e.y.to_bits());
                assert_eq!(a.radius.to_bits(), e.radius.to_bits());
            }
        }
    }

    #[test]
    fn renderers_accept_empty_images() {
        let params = FilterParams::default();
        for (w, h) in [(0u32, 0u32), (0, 4), (4, 0)] {
            let src = RgbImage::new(w, h);
            assert_eq!(render(&src, &[], &params).dimensions(), (w, h));
            assert_eq!(render_rgba(&src, &[], &params).dimensions(), (w, h));
            assert_eq!(render_halftone(&src, &[], &params).dimensions(), (w, h));
        }
    }
}
