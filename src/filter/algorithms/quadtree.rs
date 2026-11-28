use crate::filter::params::{Dot, FilterParams};
use crate::filter::render::{radius_for_dot, soft_cap_radius};
use crate::filter::sampling::nearest_neighbor_radii;
use crate::filter::util::luminance;
use image::RgbImage;

// ─── Algorithm 4: adaptive quadtree ──────────────────────────────────────────
//
// Integral tables (summed-area tables) in u64 integers: every sum or sum of
// squares query over a rectangle is O(1), instead of walking all the pixels of
// the node at each subdivision. Integer arithmetic is exact (no floating
// rounding along the way), and the variance has a closed form:
// Σ(p−a)² = Σp² − 2a·Σp + n·a².

/// RGB integral tables: sums and sums of squares, (w+1)×(h+1) layout with a
/// row/column of zeros for branchless queries.
struct IntegralImage {
    sums: Vec<[u64; 3]>,
    squares: Vec<[u64; 3]>,
    stride: usize,
    img_w: u32,
    img_h: u32,
}

impl IntegralImage {
    fn build(src: &RgbImage) -> Self {
        let (w, h) = src.dimensions();
        let stride = w as usize + 1;
        let len = stride * (h as usize + 1);
        let mut sums = vec![[0u64; 3]; len];
        let mut squares = vec![[0u64; 3]; len];
        let raw = src.as_raw();
        let row_stride = w as usize * 3;
        for y in 0..h as usize {
            let row_start = y * row_stride;
            let row = &raw[row_start..row_start + row_stride];
            for (x, p) in row.as_chunks::<3>().0.iter().enumerate() {
                let idx = (y + 1) * stride + (x + 1);
                let left = idx - 1;
                let up = idx - stride;
                let diag = up - 1;
                for c in 0..3 {
                    let v = p[c] as u64;
                    sums[idx][c] = v + sums[left][c] + sums[up][c] - sums[diag][c];
                    squares[idx][c] = v * v + squares[left][c] + squares[up][c] - squares[diag][c];
                }
            }
        }
        Self {
            sums,
            squares,
            stride,
            img_w: w,
            img_h: h,
        }
    }

    /// Sum over the rectangle [x0, x1) × [y0, y1). Wrap-around arithmetic:
    /// the result is exact mod 2⁶⁴, and the true result is >= 0.
    #[inline]
    fn rect_query(
        table: &[[u64; 3]],
        stride: usize,
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
    ) -> [u64; 3] {
        let a = table[y1 * stride + x1];
        let b = table[y0 * stride + x1];
        let c = table[y1 * stride + x0];
        let d = table[y0 * stride + x0];
        [
            a[0].wrapping_sub(b[0])
                .wrapping_sub(c[0])
                .wrapping_add(d[0]),
            a[1].wrapping_sub(b[1])
                .wrapping_sub(c[1])
                .wrapping_add(d[1]),
            a[2].wrapping_sub(b[2])
                .wrapping_sub(c[2])
                .wrapping_add(d[2]),
        ]
    }

    /// RGB sums and pixel count of the rectangle (clamped to the image).
    fn rect_sums(&self, x: u32, y: u32, w: u32, h: u32) -> ([u64; 3], u64) {
        let x0 = x as usize;
        let y0 = y as usize;
        let x1 = ((x + w) as usize).min(self.img_w as usize);
        let y1 = ((y + h) as usize).min(self.img_h as usize);
        let n = (x1 - x0) as u64 * (y1 - y0) as u64;
        (Self::rect_query(&self.sums, self.stride, x0, y0, x1, y1), n)
    }

    /// Σ(p − avg)² over the rectangle, avg = per-channel truncated mean (u8),
    /// in exact integers: Σp² − 2a·Σp + n·a² per channel.
    fn rect_var_num(&self, x: u32, y: u32, w: u32, h: u32, avg: &[u8; 3]) -> (u64, u64) {
        let x0 = x as usize;
        let y0 = y as usize;
        let x1 = ((x + w) as usize).min(self.img_w as usize);
        let y1 = ((y + h) as usize).min(self.img_h as usize);
        let sums = Self::rect_query(&self.sums, self.stride, x0, y0, x1, y1);
        let squares = Self::rect_query(&self.squares, self.stride, x0, y0, x1, y1);
        let n = (x1 - x0) as u64 * (y1 - y0) as u64;
        let mut num = 0u64;
        for c in 0..3 {
            let a = avg[c] as u64;
            num = num
                .wrapping_add(squares[c])
                .wrapping_add(n.wrapping_mul(a.wrapping_mul(a)))
                .wrapping_sub(2u64.wrapping_mul(a).wrapping_mul(sums[c]));
        }
        (num, n)
    }
}

pub(crate) fn dots_quadtree(src: &RgbImage, params: &FilterParams) -> Vec<Dot> {
    let (width, height) = src.dimensions();
    let ii = IntegralImage::build(src);
    let mut dots = Vec::new();
    let min_cell = ((width * height) as f32 / params.num_points as f32).sqrt() as u32 / 2;
    let min_cell = min_cell.max(2);
    let threshold = 800.0 * (1.0 - params.variance_sensitivity * 0.8);
    let img_min = width.min(height) as f32;
    subdivide(
        &ii, 0, 0, width, height, min_cell, threshold, img_min, params, &mut dots,
    );

    // Cell size is not bounded by the neighbour spacing: a dot emitted by a
    // small, detailed cell could still be enlarged until it covered several
    // other cells. A generous *soft* cap — six times the half-nearest-neighbour
    // distance, against 0.8× in Voronoi — leaves ordinary dots virtually
    // unchanged and only compresses the pathological ones, so the presets keep
    // their overall look.
    let centers: Vec<(f32, f32)> = dots.iter().map(|d| (d.x, d.y)).collect();
    let caps = nearest_neighbor_radii(&centers);
    for (dot, cap) in dots.iter_mut().zip(caps) {
        dot.radius = soft_cap_radius(dot.radius, cap * 6.0);
    }
    dots
}

/// Maps a leaf's RGB variance onto the density contract (0 = uniform,
/// 1 = detailed). The subdivision threshold is the natural contrast scale:
/// leaves below it retain their measured detail, while high-contrast leaves
/// created only because `min_cell` was reached saturate at one.
#[inline]
fn normalized_local_density(variance: f32, threshold: f32) -> f32 {
    if !variance.is_finite() || variance <= 0.0 || !threshold.is_finite() || threshold <= 0.0 {
        return 0.0;
    }
    (variance / threshold).sqrt().clamp(0.0, 1.0)
}

#[allow(clippy::too_many_arguments)]
fn subdivide(
    ii: &IntegralImage,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    min_cell: u32,
    threshold: f32,
    img_min: f32,
    params: &FilterParams,
    dots: &mut Vec<Dot>,
) {
    // Emit a dot for 1×1 cells instead of silently dropping them.
    if w == 0 || h == 0 {
        return;
    }
    let (sums, n) = ii.rect_sums(x, y, w, h);
    if n == 0 {
        return;
    }
    let avg = [
        (sums[0] / n) as u8,
        (sums[1] / n) as u8,
        (sums[2] / n) as u8,
    ];

    let (var_num, var_n) = ii.rect_var_num(x, y, w, h, &avg);
    let variance = var_num as f32 / var_n as f32;
    if w == 1 || h == 1 || variance < threshold || w <= min_cell || h <= min_cell {
        let lum = luminance(avg[0], avg[1], avg[2]);
        // Density describes contrast, not cell size. A small cell in a detailed
        // region must not receive the uniform-area boost simply because its
        // dimensions are a small fraction of the canvas.
        let local_density = normalized_local_density(variance, threshold);
        dots.push(Dot {
            x: x as f32 + w as f32 / 2.0,
            y: y as f32 + h as f32 / 2.0,
            color: avg,
            radius: radius_for_dot(lum, local_density, img_min, params).max(1.0),
        });
    } else {
        let hw = w / 2;
        let hh = h / 2;
        subdivide(ii, x, y, hw, hh, min_cell, threshold, img_min, params, dots);
        subdivide(
            ii,
            x + hw,
            y,
            w - hw,
            hh,
            min_cell,
            threshold,
            img_min,
            params,
            dots,
        );
        subdivide(
            ii,
            x,
            y + hh,
            hw,
            h - hh,
            min_cell,
            threshold,
            img_min,
            params,
            dots,
        );
        subdivide(
            ii,
            x + hw,
            y + hh,
            w - hw,
            h - hh,
            min_cell,
            threshold,
            img_min,
            params,
            dots,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::params::Algorithm;
    use image::{Rgb, RgbImage};

    #[test]
    fn density_tracks_local_contrast_instead_of_cell_size() {
        let src = RgbImage::from_fn(64, 64, |x, _| {
            if x < 32 {
                if x % 2 == 0 {
                    Rgb([0, 0, 0])
                } else {
                    Rgb([255, 255, 255])
                }
            } else {
                Rgb([128, 128, 128])
            }
        });
        let ii = IntegralImage::build(&src);
        let threshold = 352.0;
        let density_of = |x, y, w, h| {
            let (sums, n) = ii.rect_sums(x, y, w, h);
            let avg = [
                (sums[0] / n) as u8,
                (sums[1] / n) as u8,
                (sums[2] / n) as u8,
            ];
            let (var_num, var_n) = ii.rect_var_num(x, y, w, h, &avg);
            normalized_local_density(var_num as f32 / var_n as f32, threshold)
        };

        // Equal-sized leaves: the checkerboard is detailed, the gray zone is
        // uniform, and both have the same mean luminance.
        let detailed = density_of(0, 0, 16, 16);
        let uniform = density_of(32, 0, 16, 16);
        assert_eq!(uniform, 0.0);
        assert!(detailed > 0.9, "zone détaillée sous-estimée : {detailed}");

        let params = FilterParams {
            algorithm: Algorithm::Quadtree,
            ..FilterParams::default()
        };
        let detailed_radius = radius_for_dot(luminance(128, 128, 128), detailed, 64.0, &params);
        let uniform_radius = radius_for_dot(luminance(128, 128, 128), uniform, 64.0, &params);
        assert!(
            uniform_radius > detailed_radius,
            "le boost uniforme ne doit pas s'appliquer à la zone détaillée"
        );
    }

    #[test]
    fn normalized_density_is_bounded_and_monotone() {
        assert_eq!(normalized_local_density(0.0, 100.0), 0.0);
        assert_eq!(normalized_local_density(25.0, 100.0), 0.5);
        assert_eq!(normalized_local_density(100.0, 100.0), 1.0);
        assert_eq!(normalized_local_density(10_000.0, 100.0), 1.0);
        assert_eq!(normalized_local_density(f32::NAN, 100.0), 0.0);
    }
}
