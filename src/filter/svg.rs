use crate::filter::HalftoneMode;
use crate::filter::gamma;
use crate::filter::params::{Algorithm, Dot, DotShape, FilterParams, validate_params};
use crate::filter::render::quantize_dots;
use crate::filter::util::flatten_to_rgb;
use anyhow::{Result, anyhow};
use image::{DynamicImage, RgbImage};
use std::f32::consts::PI;
use std::fmt::{Arguments, Write};

/// Writes into a `String` while ignoring the error (writing there is infallible).
#[inline]
fn write_str(out: &mut String, args: Arguments<'_>) {
    let _ = out.write_fmt(args);
}

/// Renders the dots to SVG (a character string).
/// Every dot becomes an SVG element according to `params.dot_shape`.
///
/// Accepts precomputed dots to avoid running the filter twice.
pub fn render_svg_from_dots(w: u32, h: u32, dots: &[Dot], params: &FilterParams) -> Result<String> {
    if w == 0 || h == 0 {
        return Err(anyhow!(crate::frontend::gettext("Image vide")));
    }
    validate_params(w, h, params)?;
    if dots.iter().any(|dot| {
        !dot.x.is_finite() || !dot.y.is_finite() || !dot.radius.is_finite() || dot.radius <= 0.0
    }) {
        return Err(anyhow!(crate::frontend::gettext(
            "Le rendu SVG contient un point invalide"
        )));
    }

    // Avoid cloning dots when no quantization is needed.
    let quantized: Vec<Dot>;
    let dots_final: &[Dot] = if let Some(n_colors) = params.palette_size {
        let n_colors = n_colors.max(2);
        if params.gamma_correct {
            // With `--gamma` the raster pipeline computes and quantizes in
            // linear space, then re-encodes to sRGB. Quantizing the already
            // sRGB dot colors here produced a different palette in the SVG.
            // Go through linear space as the raster path does, then come back
            // to sRGB for the `fill` attributes.
            let linear: Vec<Dot> = dots
                .iter()
                .map(|dot| Dot {
                    color: gamma::srgb_to_linear_rgb(dot.color),
                    ..*dot
                })
                .collect();
            quantized = quantize_dots(&linear, n_colors)
                .into_iter()
                .map(|dot| Dot {
                    color: gamma::linear_to_srgb_rgb(dot.color),
                    ..dot
                })
                .collect();
        } else {
            quantized = quantize_dots(dots, n_colors);
        }
        &quantized
    } else {
        dots
    };

    // Pre-size the buffer: roughly one short element per dot avoids repeated
    // reallocations on large point clouds.
    let mut svg = String::with_capacity(128 + dots_final.len() * 96);
    write_str(
        &mut svg,
        format_args!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\">\n"
        ),
    );
    // In transparent mode, no background <rect> is emitted: the areas not
    // covered by a dot stay transparent (useful for SVG compositing).
    if !params.transparent {
        let [br, bg_c, bb] = params.bg_color;
        write_str(
            &mut svg,
            format_args!(
                "  <rect width=\"{w}\" height=\"{h}\" fill=\"#{br:02x}{bg_c:02x}{bb:02x}\"/>\n"
            ),
        );
    }

    let mut sorted: Vec<&Dot> = dots_final.iter().collect();
    sorted.sort_unstable_by(|a, b| b.radius.total_cmp(&a.radius));

    // Halftone inks are subtractive: the raster render composites them with
    // `multiply`, not with source-over. Without this group, overlapping CMYK
    // dots would show the last ink instead of the ink mixture (magenta over
    // yellow would stay magenta instead of becoming red). `isolation` keeps
    // the blend inside this group so it multiplies the paper background, not
    // whatever the SVG is later placed on.
    let multiply = params.algorithm == Algorithm::Halftone && params.halftone != HalftoneMode::Off;
    if multiply {
        svg.push_str("  <g style=\"mix-blend-mode:multiply;isolation:isolate\">\n");
    }

    for dot in sorted {
        let r = dot.radius;
        if r < 0.5 {
            continue;
        }
        let [cr, cg, cb] = dot.color;
        match params.dot_shape {
            DotShape::Circle => {
                write_str(
                    &mut svg,
                    format_args!(
                        "  <circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"{:.1}\" fill=\"#{cr:02x}{cg:02x}{cb:02x}\"/>\n",
                        dot.x, dot.y, r
                    ),
                );
            }
            DotShape::Square => {
                let s = r * 2.0;
                write_str(
                    &mut svg,
                    format_args!(
                        "  <rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"#{cr:02x}{cg:02x}{cb:02x}\"/>\n",
                        dot.x - r,
                        dot.y - r,
                        s,
                        s
                    ),
                );
            }
            DotShape::Ellipse { aspect, angle_deg } => {
                let rx = r;
                let ry = (r / aspect.max(0.01)).max(0.5);
                write_str(
                    &mut svg,
                    format_args!(
                        "  <ellipse cx=\"{:.1}\" cy=\"{:.1}\" rx=\"{:.1}\" ry=\"{:.1}\" transform=\"rotate({:.1},{:.1},{:.1})\" fill=\"#{cr:02x}{cg:02x}{cb:02x}\"/>\n",
                        dot.x, dot.y, rx, ry, angle_deg, dot.x, dot.y
                    ),
                );
            }
            DotShape::RegularPolygon { sides } => {
                let n = sides.max(3) as usize;
                svg.push_str("  <polygon points=\"");
                for i in 0..n {
                    if i > 0 {
                        svg.push(' ');
                    }
                    let a = 2.0 * PI * i as f32 / n as f32 - PI / 2.0;
                    write_str(
                        &mut svg,
                        format_args!("{:.1},{:.1}", dot.x + r * a.cos(), dot.y + r * a.sin()),
                    );
                }
                write_str(
                    &mut svg,
                    format_args!("\" fill=\"#{cr:02x}{cg:02x}{cb:02x}\"/>\n"),
                );
            }
        }
    }
    if multiply {
        svg.push_str("  </g>\n");
    }
    svg.push_str("</svg>\n");
    Ok(svg)
}

/// Renders the dots to SVG from an `RgbImage` (recomputes the dots).
/// For CLI saving — prefer `render_svg_from_dots` in the GUI.
pub fn render_svg(src: &RgbImage, params: &FilterParams) -> Result<String> {
    let (w, h) = src.dimensions();
    if w == 0 || h == 0 {
        return Err(anyhow!(crate::frontend::gettext("Image vide")));
    }
    let dots = crate::filter::compute_dots(src, params)?;
    render_svg_from_dots(w, h, &dots, params)
}

/// Renders the dots to SVG from a `DynamicImage` (supports RGBA).
pub fn render_svg_dynamic(src: &DynamicImage, params: &FilterParams) -> Result<String> {
    let rgb = flatten_to_rgb(src, params.bg_color);
    render_svg(&rgb, params)
}
