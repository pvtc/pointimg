use image::{DynamicImage, GenericImageView, RgbImage};

use super::halftone::HalftoneMode;
use super::params::{Algorithm, FilterParams, MAX_IMAGE_DIMENSION, MAX_IMAGE_PIXELS};

/// Estimates the peak working-set size of the CPU pipeline.
/// This is deliberately conservative: it includes source, density, integral
/// tables (2 f64 for the density map + 6 u64 for the quadtree), result
/// buffers and a fixed decoder/GUI overhead.
pub fn estimate_memory_bytes(width: u32, height: u32) -> u64 {
    estimate_memory_base(width, height, 0)
}

/// Like [`estimate_memory_bytes`], but takes the halftone coverage maps into
/// account: 4 bytes/pixel in CMYK (`u8` × 4 channels), `n` in dominant mode.
/// Without this, the estimate displayed by the GUI badly underestimates the
/// dominant mode.
pub fn estimate_memory_bytes_for(width: u32, height: u32, params: &FilterParams) -> u64 {
    let extra_per_pixel = if params.algorithm == Algorithm::Halftone {
        match &params.halftone {
            HalftoneMode::Cmyk { .. } => 4,
            HalftoneMode::Dominant { n, .. } => (*n).min(32) as u64,
            HalftoneMode::Off => 0,
        }
    } else {
        0
    };
    estimate_memory_base(width, height, extra_per_pixel)
}

fn estimate_memory_base(width: u32, height: u32, extra_per_pixel: u64) -> u64 {
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    pixels
        .saturating_mul(3 + 4 + 16 + 48 + 4 + 4 + extra_per_pixel)
        .saturating_add(64 * 1024 * 1024)
}

/// Resizes an image so it satisfies the pipeline limits while preserving its
/// aspect ratio. Returns the resized image and whether a resize occurred.
pub fn resize_to_limits(img: DynamicImage) -> (DynamicImage, bool) {
    let (width, height) = img.dimensions();
    if width == 0 || height == 0 {
        return (img, false);
    }
    let pixel_scale = (MAX_IMAGE_PIXELS as f64 / (u64::from(width) * u64::from(height)) as f64)
        .sqrt()
        .min(1.0);
    let dimension_scale = (f64::from(MAX_IMAGE_DIMENSION) / f64::from(width))
        .min(f64::from(MAX_IMAGE_DIMENSION) / f64::from(height))
        .min(1.0);
    let scale = pixel_scale.min(dimension_scale);
    if scale >= 1.0 {
        return (img, false);
    }
    let new_width = (f64::from(width) * scale).floor().max(1.0) as u32;
    let new_height = (f64::from(height) * scale).floor().max(1.0) as u32;
    (
        img.resize(new_width, new_height, image::imageops::FilterType::Triangle),
        true,
    )
}

pub(crate) fn luminance(r: u8, g: u8, b: u8) -> f32 {
    (0.2126 * r as f32 + 0.7152 * g as f32 + 0.0722 * b as f32) / 255.0
}

pub(crate) fn pixel_sum(src: &RgbImage, x0: u32, y0: u32, w: u32, h: u32) -> (u64, u64, u64, u64) {
    let (iw, ih) = src.dimensions();
    let x_end = x0.saturating_add(w).min(iw);
    let y_end = y0.saturating_add(h).min(ih);
    if x0 >= x_end || y0 >= y_end {
        return (0, 0, 0, 0);
    }
    let stride = iw as usize * 3;
    let raw = src.as_raw();
    let (mut sr, mut sg, mut sb, mut n) = (0u64, 0u64, 0u64, 0u64);
    for py in y0..y_end {
        let row_start = py as usize * stride;
        let row = &raw[row_start..row_start + stride];
        for px in x0..x_end {
            let offset = px as usize * 3;
            sr += row[offset] as u64;
            sg += row[offset + 1] as u64;
            sb += row[offset + 2] as u64;
            n += 1;
        }
    }
    (sr, sg, sb, n)
}

/// Flattens any `DynamicImage` to RGB8 by compositing alpha over `bg`.
/// The conversion goes through RGBA8 first to treat every alpha-bearing
/// format uniformly (RGBA16, LumaA8, etc.), not just `ImageRgba8`.
pub fn flatten_to_rgb(img: &DynamicImage, bg: [u8; 3]) -> RgbImage {
    // Composite only when the source actually contains an alpha channel.
    if !img.color().has_alpha() {
        return img.to_rgb8();
    }
    // Convert to RGBA8 so compositing is uniform, then share the CLI/GUI
    // compositing routine (rounding, not truncation).
    crate::frontend::flatten_rgba_on_bg(&img.to_rgba8(), bg)
}

/// Folds one k-means iteration's sums into `centers` (in place) and reports
/// convergence: `true` when no center moved by more than `threshold_sq`
/// (squared RGB distance).
///
/// Shared by the dot-color quantizer (`render`) and the dominant-color
/// separation (`halftone`), which only differ by their threshold.
pub(crate) fn update_centers(
    centers: &mut [[f32; 3]],
    sums: &[[f64; 3]],
    counts: &[u64],
    threshold_sq: f32,
) -> bool {
    let mut converged = true;
    for (center, (sum, &count)) in centers.iter_mut().zip(sums.iter().zip(counts)) {
        let count = count as f64;
        if count > 0.0 {
            let new_center = [
                (sum[0] / count) as f32,
                (sum[1] / count) as f32,
                (sum[2] / count) as f32,
            ];
            let shift = (new_center[0] - center[0]).powi(2)
                + (new_center[1] - center[1]).powi(2)
                + (new_center[2] - center[2]).powi(2);
            if shift > threshold_sq {
                converged = false;
            }
            *center = new_center;
        }
    }
    converged
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halftone_memory_accounts_for_coverage_maps() {
        let base = estimate_memory_bytes(1000, 1000);
        let mut params = FilterParams {
            algorithm: Algorithm::Halftone,
            ..FilterParams::default()
        };

        params.halftone = HalftoneMode::Dominant {
            n: 8,
            base_angle_deg: 0.0,
        };
        assert_eq!(
            estimate_memory_bytes_for(1000, 1000, &params) - base,
            1_000_000 * 8
        );

        params.halftone = HalftoneMode::Cmyk { angles: [0.0; 4] };
        assert_eq!(
            estimate_memory_bytes_for(1000, 1000, &params) - base,
            1_000_000 * 4
        );

        // Outside halftone, no extra cost.
        params.algorithm = Algorithm::Grid;
        assert_eq!(estimate_memory_bytes_for(1000, 1000, &params), base);
    }

    #[test]
    fn flatten_to_rgb_rounds_alpha_compositing() {
        let img = DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
            1,
            1,
            image::Rgba([255, 0, 0, 128]),
        ));
        let out = flatten_to_rgb(&img, [255, 255, 255]);
        assert_eq!(out.get_pixel(0, 0)[0], 255);
        // Red at ~50% over white: rounds to 127/128, never truncated to 126.
        assert!(out.get_pixel(0, 0)[1] >= 127);
    }
}
