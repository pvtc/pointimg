//! Palette quantization: the SVG rendering reduces the number of colors.

use pointimg::filter::{self, Algorithm, DotShape, FilterParams};
use std::sync::atomic::AtomicBool;

fn gradient_rgb(w: u32, h: u32) -> image::RgbImage {
    image::RgbImage::from_fn(w, h, |x, y| {
        image::Rgb([
            (x * 255 / w.max(1)) as u8,
            (y * 255 / h.max(1)) as u8,
            ((x + y) * 255 / (w + h).max(1)) as u8,
        ])
    })
}

/// Counts the distinct `fill="#rrggbb"` values in an SVG.
fn distinct_fill_colors(svg: &str) -> usize {
    svg.lines()
        .filter_map(|l| {
            let rest = l.strip_prefix("  <")?;
            let rest = rest.strip_prefix("circle")?;
            rest.find("fill=\"").map(|i| {
                let s = &rest[i + 6..i + 6 + 7];
                s.to_string()
            })
        })
        .collect::<std::collections::HashSet<_>>()
        .len()
}

#[test]
fn palette_reduces_distinct_colors_in_svg() {
    let img = gradient_rgb(120, 120);
    let cancel = AtomicBool::new(false);

    let base = FilterParams {
        algorithm: Algorithm::Grid,
        cols: 16,
        dot_shape: DotShape::Circle,
        rng_seed: Some(1),
        ..FilterParams::default()
    };
    let quantized = FilterParams {
        palette_size: Some(4),
        ..base.clone()
    };

    let (w, h) = img.dimensions();
    let (_, dots) = filter::apply_with_progress(&img, &base, &cancel, |_, _, _| {}).unwrap();
    let svg_full = filter::render_svg_from_dots(w, h, &dots, &base).unwrap();
    let svg_pal = filter::render_svg_from_dots(w, h, &dots, &quantized).unwrap();

    let n_full = distinct_fill_colors(&svg_full);
    let n_pal = distinct_fill_colors(&svg_pal);
    assert!(
        n_pal <= 4,
        "palette=4 doit produire ≤ 4 fill distincts, got {n_pal}"
    );
    assert!(
        n_pal < n_full,
        "palette doit réduire les fill : {n_pal} vs {n_full}"
    );
}

/// With `--gamma`, the raster path quantizes in linear space before encoding
/// back to sRGB. The SVG must use those very colors: quantizing its already
/// sRGB dots produced a different palette in the two exports of the same image.
#[test]
fn gamma_palette_svg_colors_are_the_raster_colors() {
    use std::collections::HashSet;

    let img = gradient_rgb(120, 120);
    let params = FilterParams {
        algorithm: Algorithm::Grid,
        cols: 16,
        gamma_correct: true,
        palette_size: Some(4),
        rng_seed: Some(1),
        ..FilterParams::default()
    };

    let (raster, _) = filter::apply_rgba(&img, &params).unwrap();
    let png_colors: HashSet<String> = raster
        .pixels()
        .map(|p| format!("#{:02x}{:02x}{:02x}", p[0], p[1], p[2]))
        .collect();
    let svg = filter::render_svg(&img, &params).unwrap();
    let svg_colors: HashSet<String> = svg
        .lines()
        .filter(|line| !line.starts_with("  <rect width="))
        .filter_map(|line| {
            let start = line.find("fill=\"#")? + 6;
            Some(line[start..start + 7].to_string())
        })
        .collect();

    assert!(
        svg_colors.len() > 1,
        "la palette doit produire plusieurs couleurs"
    );
    for color in &svg_colors {
        assert!(
            png_colors.contains(color),
            "couleur SVG {color} absente du PNG (quantification gamma divergente)"
        );
    }
}

#[test]
fn halftone_palette_quantizes_raster_and_svg_dots_alike() {
    use pointimg::filter::HalftoneMode;
    use std::collections::HashSet;

    let img = gradient_rgb(64, 64);
    let params = FilterParams {
        algorithm: Algorithm::Halftone,
        halftone: HalftoneMode::Cmyk {
            angles: [15.0, 75.0, 0.0, 45.0],
        },
        palette_size: Some(3),
        rng_seed: Some(7),
        ..FilterParams::default()
    };

    // Raster: the dots returned alongside the image must already be quantized.
    let (_, raster_dots) = filter::apply_rgba(&img, &params).unwrap();
    // SVG: `render_svg` recomputes the dots then applies the same quantizer.
    let svg = filter::render_svg(&img, &params).unwrap();

    let hex = |c: [u8; 3]| format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2]);
    let raster_colors: HashSet<String> = raster_dots.iter().map(|d| hex(d.color)).collect();
    let svg_colors: HashSet<String> = svg
        .lines()
        // The first `<rect width=… height=…>` is the opaque paper, not a dot.
        .filter(|line| !line.starts_with("  <rect width="))
        .filter_map(|line| {
            let start = line.find("fill=\"#")? + 6;
            Some(line[start..start + 7].to_string())
        })
        .collect();

    assert_eq!(
        raster_colors, svg_colors,
        "les encres raster et SVG doivent être quantifiées avec la même palette"
    );
    assert!(
        !raster_colors.is_empty() && raster_colors.len() <= 3,
        "palette=3 doit donner entre 1 et 3 couleurs, got {}",
        raster_colors.len()
    );
}
