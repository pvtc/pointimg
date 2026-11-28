use crate::filter::density::zone_density;
use crate::filter::params::{Dot, FilterParams};
use crate::filter::render::{radius_for_dot, soft_cap_radius};
use crate::filter::util::{luminance, pixel_sum};
use image::RgbImage;
use std::f32::consts::PI;

// ─── Algorithm 1: Grid ────────────────────────────────────────────────────────

pub(crate) fn dots_grid(src: &RgbImage, density: &[f32], params: &FilterParams) -> Vec<Dot> {
    let (width, height) = src.dimensions();
    let img_min = width.min(height) as f32;
    let cell = (width / params.cols).max(1);
    let cols = width / cell;
    let rows = height.div_ceil(cell);

    // Rotation center = image center (device coords 0..W, 0..H).
    let cx = width as f32 / 2.0;
    let cy = height as f32 / 2.0;
    let angle = params.grid_angle_deg * PI / 180.0;
    let (cos_a, sin_a) = (angle.cos(), angle.sin());
    let rotated = params.grid_angle_deg.abs() > 1e-6;
    let r_nn_cap = cell as f32 * 0.5 * (1.0 - params.grid_gap);

    let cell_dot =
        |x0: u32, y0: u32, cell_w: u32, cell_h: u32, dot_x: f32, dot_y: f32| -> Option<Dot> {
            if cell_w == 0 || cell_h == 0 {
                return None;
            }
            let (sr, sg, sb, n) = pixel_sum(src, x0, y0, cell_w, cell_h);
            if n == 0 {
                return None;
            }
            let avg = [(sr / n) as u8, (sg / n) as u8, (sb / n) as u8];
            let lum = luminance(avg[0], avg[1], avg[2]);
            let d = zone_density(density, x0, y0, cell_w, cell_h, width, height);
            Some(Dot {
                x: dot_x,
                y: dot_y,
                color: avg,
                // `grid_gap` is the empty fraction of a cell: 0.2 (the default)
                // gives the historical 0.4 × cell cap. The dots can now touch
                // (gap 0) or shrink to a thin stipple (gap 0.9).
                radius: soft_cap_radius(radius_for_dot(lum, d, img_min, params), r_nn_cap),
            })
        };

    let mut dots = Vec::new();
    if !rotated {
        // Keep the historical lattice exactly when it divides the canvas. A
        // final partial row/column is a real cell, not discarded padding.
        for row in 0..rows {
            for col in 0..cols {
                let x0 = col * cell;
                let y0 = row * cell;
                // `cols = width / cell` can leave a horizontal remainder. The
                // final column absorbs it so no right-edge pixels are dropped.
                let cell_w = (width - x0).min(cell + width % cell);
                let cell_h = (height - y0).min(cell);
                let dot = cell_dot(
                    x0,
                    y0,
                    cell_w,
                    cell_h,
                    x0 as f32 + cell_w as f32 / 2.0,
                    y0 as f32 + cell_h as f32 / 2.0,
                );
                if let Some(dot) = dot {
                    dots.push(dot);
                }
            }
        }
        return dots;
    }

    // Generate the lattice over the canvas expressed in the rotated frame.
    // Merely rotating the old in-image centers leaves the corners and edges
    // empty whenever the pivot moves those centers out of the canvas.
    let corners = [
        (-cx, -cy),
        (width as f32 - cx, -cy),
        (-cx, height as f32 - cy),
        (width as f32 - cx, height as f32 - cy),
    ];
    let mut min_sx = f32::INFINITY;
    let mut max_sx = f32::NEG_INFINITY;
    let mut min_sy = f32::INFINITY;
    let mut max_sy = f32::NEG_INFINITY;
    for (dx, dy) in corners {
        let sx = dx * cos_a + dy * sin_a;
        let sy = -dx * sin_a + dy * cos_a;
        min_sx = min_sx.min(sx);
        max_sx = max_sx.max(sx);
        min_sy = min_sy.min(sy);
        max_sy = max_sy.max(sy);
    }
    let cell_f = cell as f32;
    let i_min = (min_sx / cell_f).floor() as i32 - 1;
    let i_max = (max_sx / cell_f).ceil() as i32 + 1;
    let j_min = (min_sy / cell_f).floor() as i32 - 1;
    let j_max = (max_sy / cell_f).ceil() as i32 + 1;
    let margin = r_nn_cap + 0.5;

    for j in j_min..=j_max {
        for i in i_min..=i_max {
            let sx = i as f32 * cell_f;
            let sy = j as f32 * cell_f;
            let dot_x = cx + sx * cos_a - sy * sin_a;
            let dot_y = cy + sx * sin_a + sy * cos_a;
            if dot_x < -margin
                || dot_y < -margin
                || dot_x > width as f32 + margin
                || dot_y > height as f32 + margin
            {
                continue;
            }

            // Inverse-rotate the center and sample the corresponding unrotated
            // cell. Floor/ceil preserves the whole cell when its center is
            // fractional; clipping supplies a non-empty rectangular border cell.
            let source_x = cx + sx * cos_a + sy * sin_a;
            let source_y = cy - sx * sin_a + sy * cos_a;
            let half = cell_f / 2.0;
            let x_lo = (source_x - half).floor();
            let y_lo = (source_y - half).floor();
            let x_hi = (source_x + half).ceil();
            let y_hi = (source_y + half).ceil();
            let outside_source =
                x_hi <= 0.0 || y_hi <= 0.0 || x_lo >= width as f32 || y_lo >= height as f32;
            // On a thin or strongly rotated canvas, a lattice point can touch
            // an image edge while its inverse-rotated source cell lies wholly
            // outside. Sample the nearest border cell instead of leaving that
            // edge of the rotated grid empty.
            let (sample_x, sample_y) = if outside_source {
                (
                    source_x.clamp(0.0, width as f32 - 1.0),
                    source_y.clamp(0.0, height as f32 - 1.0),
                )
            } else {
                (source_x, source_y)
            };
            let x_lo = (sample_x - half).floor();
            let y_lo = (sample_y - half).floor();
            let x_hi = (sample_x + half).ceil();
            let y_hi = (sample_y + half).ceil();
            let x0 = x_lo.max(0.0) as u32;
            let y0 = y_lo.max(0.0) as u32;
            let x1 = x_hi.min(width as f32) as u32;
            let y1 = y_hi.min(height as f32) as u32;
            let dot = cell_dot(x0, y0, x1 - x0, y1 - y0, dot_x, dot_y);
            if let Some(dot) = dot {
                dots.push(dot);
            }
        }
    }
    dots
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::params::Algorithm;

    fn params(cols: u32) -> FilterParams {
        FilterParams {
            algorithm: Algorithm::Grid,
            cols,
            min_radius_ratio: 0.01,
            max_radius_ratio: 0.02,
            grid_gap: 0.0,
            ..FilterParams::default()
        }
    }

    #[test]
    fn thin_canvas_uses_a_partial_row_instead_of_becoming_empty() {
        let src = RgbImage::from_pixel(100, 5, image::Rgb([40, 80, 120]));
        let density = vec![0.5; 100 * 5];
        let dots = dots_grid(&src, &density, &params(10));

        assert_eq!(dots.len(), 10);
        assert!(dots.iter().all(|dot| dot.y == 2.5));
        assert!(dots.iter().all(|dot| dot.color == [40, 80, 120]));
    }

    #[test]
    fn right_and_bottom_border_pixels_are_sampled() {
        // 100×25 with ten columns: the last row is only five pixels high.
        let src = RgbImage::from_fn(100, 25, |_, y| {
            if y >= 20 {
                image::Rgb([210, 20, 30])
            } else {
                image::Rgb([10, 40, 70])
            }
        });
        let density = vec![0.5; 100 * 25];
        let dots = dots_grid(&src, &density, &params(10));
        assert_eq!(dots.len(), 30);
        assert_eq!(
            dots.iter().filter(|dot| dot.color == [210, 20, 30]).count(),
            10
        );

        // 105×20 with twelve requested columns gives cell=8 and thirteen
        // actual columns. The last cell absorbs the remaining pixel (x=104).
        let src = RgbImage::from_fn(105, 20, |x, _| {
            if x >= 96 {
                image::Rgb([20, 220, 30])
            } else {
                image::Rgb([0, 0, 0])
            }
        });
        let density = vec![0.5; 105 * 20];
        let dots = dots_grid(&src, &density, &params(12));
        assert_eq!(dots.len(), 13 * 3);
        let right = dots.iter().filter(|dot| dot.x == 100.5).collect::<Vec<_>>();
        assert_eq!(right.len(), 3, "la colonne de bord doit être complète");
        assert!(right.iter().all(|dot| dot.color == [20, 220, 30]));

        // The exact 105×20 / ten-column case covers both complete dimensions.
        let dots = dots_grid(&src, &density, &params(10));
        assert_eq!(dots.len(), 20);
        assert!(dots.iter().any(|dot| dot.x > 95.0));
        assert!(dots.iter().any(|dot| dot.y >= 15.0));
    }

    #[test]
    fn unrotated_grid_preserves_the_historical_lattice_bit_for_bit() {
        let src = RgbImage::from_fn(64, 48, |x, y| {
            image::Rgb([
                (x * 17 + y * 3) as u8,
                (x * 5 + y * 11) as u8,
                (x * 13 + y * 7) as u8,
            ])
        });
        let density = (0..64 * 48)
            .map(|i| ((i * 37) % 101) as f32 / 100.0)
            .collect::<Vec<_>>();
        let params = params(8);
        let cell = 8;
        let rows = 48 / cell;
        let cols = 64 / cell;
        let img_min = 48.0f32;
        let cap = cell as f32 * 0.5 * (1.0 - params.grid_gap);

        let mut reference = Vec::new();
        for row in 0..rows {
            for col in 0..cols {
                let x0 = col * cell;
                let y0 = row * cell;
                let (sr, sg, sb, n) = pixel_sum(&src, x0, y0, cell, cell);
                let avg = [(sr / n) as u8, (sg / n) as u8, (sb / n) as u8];
                let lum = luminance(avg[0], avg[1], avg[2]);
                let d = zone_density(&density, x0, y0, cell, cell, 64, 48);
                reference.push(Dot {
                    x: x0 as f32 + cell as f32 / 2.0,
                    y: y0 as f32 + cell as f32 / 2.0,
                    color: avg,
                    radius: soft_cap_radius(radius_for_dot(lum, d, img_min, &params), cap),
                });
            }
        }

        let actual = dots_grid(&src, &density, &params);
        assert_eq!(actual.len(), reference.len());
        for (actual, expected) in actual.iter().zip(&reference) {
            assert_eq!(actual.x.to_bits(), expected.x.to_bits());
            assert_eq!(actual.y.to_bits(), expected.y.to_bits());
            assert_eq!(actual.color, expected.color);
            assert_eq!(actual.radius.to_bits(), expected.radius.to_bits());
        }
    }

    #[test]
    fn rotated_grid_generates_dots_along_every_canvas_edge() {
        let src = RgbImage::from_fn(105, 20, |x, y| {
            image::Rgb([(x * 2) as u8, (y * 9) as u8, ((x + y) * 3) as u8])
        });
        let density = vec![0.5; 105 * 20];
        let params = FilterParams {
            grid_angle_deg: 37.0,
            ..params(10)
        };
        let dots = dots_grid(&src, &density, &params);
        assert!(!dots.is_empty());
        assert!(
            dots.iter()
                .all(|dot| dot.x.is_finite() && dot.y.is_finite())
        );
        assert!(dots.iter().any(|dot| dot.x <= 10.0), "bord gauche absent");
        assert!(dots.iter().any(|dot| dot.x >= 95.0), "bord droit absent");
        assert!(dots.iter().any(|dot| dot.y <= 5.0), "bord haut absent");
        assert!(dots.iter().any(|dot| dot.y >= 15.0), "bord bas absent");
    }
}
