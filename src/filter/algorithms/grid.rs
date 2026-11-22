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
    let rows = height / cell;

    // Rotation center = image center (device coords 0..W, 0..H).
    let cx = width as f32 / 2.0;
    let cy = height as f32 / 2.0;
    let angle = params.grid_angle_deg * PI / 180.0;
    let (cos_a, sin_a) = (angle.cos(), angle.sin());
    let rotated = params.grid_angle_deg.abs() > 1e-6;

    (0..rows)
        .flat_map(|row| (0..cols).map(move |col| (row, col)))
        .filter_map(|(row, col)| {
            let x0 = col * cell;
            let y0 = row * cell;
            let (sr, sg, sb, n) = pixel_sum(src, x0, y0, cell, cell);
            if n == 0 {
                return None;
            }
            let avg = [(sr / n) as u8, (sg / n) as u8, (sb / n) as u8];
            let lum = luminance(avg[0], avg[1], avg[2]);
            let d = zone_density(density, x0, y0, cell, cell, width, height);
            // `grid_gap` is the empty fraction of a cell: 0.2 (the default)
            // gives the historical 0.4 × cell cap. The dots can now touch
            // (gap 0) or shrink to a thin stipple (gap 0.9).
            let r_nn_cap = cell as f32 * 0.5 * (1.0 - params.grid_gap);
            // Cell center.
            let cell_cx = x0 as f32 + cell as f32 / 2.0;
            let cell_cy = y0 as f32 + cell as f32 / 2.0;
            // Rotation around the image center (halftone screen effect).
            let (dot_x, dot_y) = if rotated {
                let dx = cell_cx - cx;
                let dy = cell_cy - cy;
                (cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a)
            } else {
                (cell_cx, cell_cy)
            };
            Some(Dot {
                x: dot_x,
                y: dot_y,
                color: avg,
                // A hard cap flattened every dot to the same radius as soon
                // as the boost was high enough, making `max_radius_ratio` and
                // `max_boost` ineffective. Compress the excess smoothly: the
                // spacing stays bounded, but the luminance and boost remain
                // visible in the dot sizes.
                radius: soft_cap_radius(radius_for_dot(lum, d, img_min, params), r_nn_cap),
            })
        })
        .collect()
}
