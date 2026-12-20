use anyhow::{Result, anyhow};
use clap::ValueEnum;
use serde::{Deserialize, Deserializer, Serialize};

use super::dither::Dithering;

use crate::filter::halftone::{HalftoneConfig, HalftoneMode, Screening};

const PRESET_FORMAT_VERSION: u32 = 1;
/// Maximum length of an image side accepted by the pipeline (pixels).
pub const MAX_IMAGE_DIMENSION: u32 = 65_535;
/// Maximum number of pixels accepted by the pipeline (8388608 = 2048×4096).
pub const MAX_IMAGE_PIXELS: u64 = 8 * 1024 * 1024;

#[derive(Deserialize, Serialize)]
struct PresetDocument {
    preset_version: u32,
    params: FilterParams,
}

/// Reads `dithering` while accepting the two historical spellings.
///
/// `dithering = true` (0.1 presets) means [`Dithering::FloydSteinberg`], and
/// `false` like the absence of the key means [`Dithering::Off`]; algorithm
/// names are accepted as they are written in a preset.
fn deserialize_dithering<'de, D>(deserializer: D) -> Result<Dithering, D::Error>
where
    D: Deserializer<'de>,
{
    /// Visitor accepting a boolean or a string.
    struct Visitor;

    impl serde::de::Visitor<'_> for Visitor {
        type Value = Dithering;

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("un algorithme de dithering (ou l'ancien booléen)")
        }

        fn visit_bool<E: serde::de::Error>(self, value: bool) -> Result<Dithering, E> {
            Ok(if value {
                Dithering::FloydSteinberg
            } else {
                Dithering::Off
            })
        }

        fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Dithering, E> {
            match value {
                "off" | "Off" => Ok(Dithering::Off),
                "floyd-steinberg" | "FloydSteinberg" | "floyd_steinberg" => {
                    Ok(Dithering::FloydSteinberg)
                }
                "riemersma" | "Riemersma" => Ok(Dithering::Riemersma),
                "bayer4" | "Bayer4" => Ok(Dithering::Bayer4),
                "bayer8" | "Bayer8" => Ok(Dithering::Bayer8),
                other => Err(E::unknown_variant(other, &["dithering"])),
            }
        }
    }

    deserializer.deserialize_any(Visitor)
}

/// Dot placement algorithm.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize, ValueEnum)]
pub enum Algorithm {
    /// Regular grid of `cols` × `rows` cells.
    Grid,
    /// Spatial k-means over (x, y, r, g, b).
    Kmeans,
    /// Lloyd stippling weighted by the density map.
    Voronoi,
    /// Recursive subdivision by contrast (integral tables).
    Quadtree,
    /// Multi-channel halftone (CMYK rosette or dominant colors).
    /// The sub-parameters (`HalftoneMode`, `Screening`, `halftone_frequency`,
    /// …) live on `FilterParams`. When this algorithm is selected, the other
    /// placement parameters (`num_points`, `cols`, `iterations`,
    /// `variance_sensitivity`, `max_boost`, `grid_angle_deg`) are ignored.
    Halftone,
}

/// Shape of the drawn dots.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub enum DotShape {
    /// Filled disk (historical behavior)
    #[default]
    Circle,
    /// Filled square, side = 2×radius
    Square,
    /// Ellipse, `aspect` = width/height ratio ∈ (0, 10], `angle_deg` = rotation in degrees
    Ellipse {
        /// Width/height ratio (0, 10].
        aspect: f32,
        /// Rotation in degrees.
        angle_deg: f32,
    },
    /// Regular polygon with `sides` sides (3 = triangle, 4 = diamond, 6 = hexagon, …)
    RegularPolygon {
        /// Number of sides (3 to 12).
        sides: u8,
    },
}

/// Default fraction of a Grid cell left empty between two dots.
///
/// 0.2 reproduces the historical `cell × 0.4` radius cap. Kept as a named
/// function so older presets, which have no `grid_gap` key, deserialize to
/// exactly the same rendering as before the setting existed.
fn default_grid_gap() -> f32 {
    0.2
}

/// All the filter settings, serializable into a TOML preset.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FilterParams {
    /// Placement algorithm.
    pub algorithm: Algorithm,
    /// Target number of dots (Kmeans / Voronoi / Quadtree)
    pub num_points: usize,
    /// Number of columns (Grid only)
    pub cols: u32,
    /// Minimum radius: fraction of min(width, height) — e.g. 0.002 = 0.2% of the image
    pub min_radius_ratio: f32,
    /// Maximum radius: fraction of min(width, height) — e.g. 0.08 = 8% of the image
    pub max_radius_ratio: f32,
    /// RGB background color — single source of truth
    pub bg_color: [u8; 3],
    /// Number of iterations for Voronoi / Kmeans
    pub iterations: usize,
    /// Sensitivity to local variance (0 = ignored, 1 = strong redistribution)
    pub variance_sensitivity: f32,
    /// Maximum size multiplier in uniform areas (1.0 = no boost)
    pub max_boost: f32,
    /// RNG seed for reproducibility (None = clock-based random)
    pub rng_seed: Option<u64>,
    /// Number of colors for quantization (None = no quantization)
    pub palette_size: Option<usize>,
    /// Shape of the dots
    pub dot_shape: DotShape,
    /// Transparent background on output (RGBA, alpha 0 between the dots).
    /// When true, `bg_color` is ignored for the final render (uncovered areas
    /// stay transparent). It is still used to flatten the source image to RGB
    /// (computing the average dot colors).
    pub transparent: bool,
    /// Gamma correction of the average dot colors. When true, the averages are
    /// taken in linear space (sRGB→linear→average→sRGB), which avoids the
    /// "too dark" bias on contrasted areas (e.g. the edge of a gradient).
    /// Cost: 2 passes over the image (source linearization + dst re-encoding).
    pub gamma_correct: bool,
    /// Dithering algorithm applied when quantizing the palette. When it is
    /// active (and `palette_size` is `Some(n)`), the final rendered image is
    /// post-quantized with the chosen screening — an "offset print" or
    /// "pixel art" effect. Ignored when `palette_size` is `None`.
    ///
    /// Old presets write `dithering = true`: it is read as
    /// [`Dithering::FloydSteinberg`] (cf. `deserialize_dithering`).
    #[serde(default, deserialize_with = "deserialize_dithering")]
    pub dithering: Dithering,
    /// Grid rotation angle (degrees), applied to the Grid algorithm only.
    /// The dots are placed on a grid pivoted around the image center, an
    /// experimental "halftone screen" effect. The color stays the average of
    /// the un-rotated cell. 0 = no rotation (default).
    pub grid_angle_deg: f32,
    /// Fraction of a Grid cell left empty between two dots, from 0 (touching)
    /// to 0.9 (tiny dots). The dot radius is capped at
    /// `cell × (1 - grid_gap) / 2`. Grid only; ignored by the other algorithms.
    #[serde(default = "default_grid_gap")]
    pub grid_gap: f32,
    /// Multi-channel halftone mode (CMYK rosette, dominant colors, or off).
    pub halftone: HalftoneMode,
    /// Screening (AM placement on a rotated grid, or FM blue noise).
    pub screening: Screening,
    /// AM screen frequency in "cells per min(W,H)". 60 → 60 dots along the
    /// smallest dimension (~60 lpp screen at 1 dpi).
    pub halftone_frequency: f32,
    /// Minimum halftone dot radius (fraction of `min(W,H)`). At rendering time
    /// this is capped at the effective maximum for the current screen step.
    pub halftone_min_radius_ratio: f32,
    /// Maximum halftone dot radius (fraction of the screen step). The effective
    /// maximum is capped at one step in AM mode and half a step in FM mode.
    pub halftone_max_dot_ratio: f32,
}

impl FilterParams {
    /// Builds a `HalftoneConfig` ready to hand to the halftone engine.
    pub fn halftone_config(&self) -> HalftoneConfig<'_> {
        HalftoneConfig {
            mode: &self.halftone,
            screening: self.screening,
            screen_frequency: self.halftone_frequency,
            dot_shape: self.dot_shape,
            min_radius_ratio: self.halftone_min_radius_ratio,
            max_dot_ratio: self.halftone_max_dot_ratio,
            rng_seed: self.rng_seed,
        }
    }

    /// Serializes the parameters into a TOML string, ready to write into a file.
    ///
    /// ```
    /// use pointimg::filter::{Algorithm, FilterParams};
    ///
    /// let params = FilterParams { algorithm: Algorithm::Quadtree, ..Default::default() };
    /// let toml = params.to_toml_string().unwrap();
    /// let back = FilterParams::from_toml_str(&toml).unwrap();
    /// assert_eq!(back.algorithm, Algorithm::Quadtree);
    /// ```
    pub fn to_toml_string(&self) -> Result<String> {
        // Presets are also created without an input image. Validate all
        // parameter-level constraints using a minimal valid image size.
        validate_params(1, 1, self)?;
        toml::to_string_pretty(&PresetDocument {
            preset_version: PRESET_FORMAT_VERSION,
            params: self.clone(),
        })
        .map_err(|e| {
            anyhow!(
                crate::frontend::gettext("erreur de sérialisation presets : {e}")
                    .replace("{e}", &e.to_string())
            )
        })
    }

    /// Rebuilds the parameters from a TOML string.
    pub fn from_toml_str(s: &str) -> Result<Self> {
        let value: toml::Value =
            toml::from_str(s).map_err(|e| anyhow!("preset TOML invalide : {e}"))?;

        // The version belongs to both layouts. Checking it on the raw TOML
        // value avoids accepting a future flat preset as if its defaults were
        // the current ones (the nested document alone used to be checked).
        if let Some(version) = value.get("preset_version") {
            let got = version
                .as_integer()
                .map(|n| n.to_string())
                .unwrap_or_else(|| version.to_string());
            if got != PRESET_FORMAT_VERSION.to_string() {
                return Err(anyhow!(
                    crate::frontend::gettext(
                        "version de preset {} non supportée (version actuelle : {})"
                    )
                    .replacen("{}", &got, 1)
                    .replacen("{}", &PRESET_FORMAT_VERSION.to_string(), 1)
                ));
            }
        }

        if value
            .as_table()
            .is_some_and(|table| table.contains_key("params"))
        {
            // Report the error from the nested document: falling back to a
            // flat parse blamed `algorithm` at line 1 for a typo in
            // `[params]`.
            let document: PresetDocument = toml::from_str(s).map_err(|e| {
                anyhow!(
                    crate::frontend::gettext("table [params] invalide : {}")
                        .replace("{}", &e.to_string())
                )
            })?;
            let params = document.params;
            validate_params(1, 1, &params)?;
            return Ok(params);
        }

        // Flat presets, without the `document` wrapper, stay readable. They
        // obey the same parameter constraints as newly created presets.
        let params: Self = toml::from_str(s).map_err(|e| anyhow!("preset TOML invalide : {e}"))?;
        validate_params(1, 1, &params)?;
        Ok(params)
    }
}

impl Default for FilterParams {
    fn default() -> Self {
        Self {
            algorithm: Algorithm::Voronoi,
            num_points: 800,
            cols: 80,
            min_radius_ratio: 0.003,
            max_radius_ratio: 0.06,
            bg_color: [255, 255, 255],
            iterations: 10,
            variance_sensitivity: 0.7,
            max_boost: 2.5,
            rng_seed: None,
            palette_size: None,
            dot_shape: DotShape::Circle,
            transparent: false,
            gamma_correct: false,
            dithering: Dithering::Off,
            grid_angle_deg: 0.0,
            grid_gap: default_grid_gap(),
            halftone: HalftoneMode::Off,
            screening: Screening::Am,
            halftone_frequency: 60.0,
            halftone_min_radius_ratio: 0.002,
            halftone_max_dot_ratio: 0.85,
        }
    }
}

/// A dot produced by the filter
#[derive(Clone, Debug)]
pub struct Dot {
    /// Center position in pixels.
    pub x: f32,
    /// Center position in pixels.
    pub y: f32,
    /// Average RGB8 color of the covered area.
    pub color: [u8; 3],
    /// Radius in pixels.
    pub radius: f32,
}

/// Checks the image dimensions then all the parameters.
///
/// Invalid parameters (negative, non-finite, out-of-bounds values) are
/// rejected here before any computation, by the GUIs and the CLI alike.
///
/// Seven named checks instead of a series of 156 inline `if`s. The order of the
/// checks and the messages are unchanged, character for character: only the
/// grouping changes, and each check becomes testable on its own.
/// Dot radii: ordered, positive, and at the scale of the image.
fn validate_radii(p: &FilterParams) -> Result<()> {
    if p.min_radius_ratio <= 0.0 {
        return Err(anyhow!(crate::frontend::gettext(
            "min_radius_ratio doit etre > 0"
        )));
    }
    if p.max_radius_ratio < p.min_radius_ratio {
        return Err(anyhow!(
            crate::frontend::gettext("max_radius_ratio ({}) doit etre >= min_radius_ratio ({})")
                .replacen("{}", &p.max_radius_ratio.to_string(), 1)
                .replacen("{}", &p.min_radius_ratio.to_string(), 1)
        ));
    }
    // A radius larger than the image scale is not meaningful.
    if p.max_radius_ratio > 1.0 {
        return Err(anyhow!(
            crate::frontend::gettext("max_radius_ratio ({}) doit etre <= 1.0")
                .replace("{}", &p.max_radius_ratio.to_string())
        ));
    }
    // Grid gap: 0 leaves the dots touching, 0.9 leaves almost nothing. A NaN
    // fails the range check as well, but `validate_finite` reports it first.
    if !(0.0..=0.9).contains(&p.grid_gap) {
        return Err(anyhow!(
            crate::frontend::gettext("grid_gap doit etre entre 0 et 0.9, got {}")
                .replace("{}", &p.grid_gap.to_string())
        ));
    }
    Ok(())
}

/// Placement: number of dots, grid, iterations.
fn validate_density(p: &FilterParams) -> Result<()> {
    if p.num_points == 0 {
        return Err(anyhow!(crate::frontend::gettext(
            "num_points doit etre > 0"
        )));
    }
    if p.num_points > 100_000 {
        return Err(anyhow!(crate::frontend::gettext(
            "num_points doit etre <= 100000"
        )));
    }
    if matches!(p.algorithm, Algorithm::Kmeans | Algorithm::Voronoi) && p.num_points > 50_000 {
        return Err(anyhow!(crate::frontend::gettext(
            "num_points doit etre <= 50000 pour K-means/Voronoi"
        )));
    }
    if p.cols == 0 {
        return Err(anyhow!(crate::frontend::gettext("cols doit etre > 0")));
    }
    if p.cols > 8192 {
        return Err(anyhow!(crate::frontend::gettext("cols doit etre <= 8192")));
    }
    if p.iterations > 100 {
        return Err(anyhow!(crate::frontend::gettext(
            "iterations doit etre <= 100"
        )));
    }
    Ok(())
}

/// Palette and sensitivity to variance.
fn validate_palette(p: &FilterParams) -> Result<()> {
    if let Some(n) = p.palette_size
        && n < 2
    {
        return Err(anyhow!(
            crate::frontend::gettext("palette_size doit etre >= 2, got {}")
                .replace("{}", &n.to_string())
        ));
    }
    if p.palette_size.is_some_and(|n| n > 256) {
        return Err(anyhow!(crate::frontend::gettext(
            "palette_size doit etre <= 256"
        )));
    }
    if !(0.0..=1.0).contains(&p.variance_sensitivity) {
        return Err(anyhow!(
            crate::frontend::gettext("variance_sensitivity doit etre dans [0, 1], got {}")
                .replace("{}", &p.variance_sensitivity.to_string())
        ));
    }
    if p.max_boost < 1.0 {
        return Err(anyhow!(
            crate::frontend::gettext("max_boost doit etre >= 1.0, got {}")
                .replace("{}", &p.max_boost.to_string())
        ));
    }
    Ok(())
}

/// Settings specific to halftone.
fn validate_halftone(p: &FilterParams) -> Result<()> {
    if p.algorithm == Algorithm::Halftone && p.halftone == HalftoneMode::Off {
        return Err(anyhow!(crate::frontend::gettext(
            "l'algorithme Halftone nécessite un mode cmyk ou dominant"
        )));
    }
    // Each dominant channel owns a full-resolution coverage map. An unbounded
    // `n` (e.g. `dominant-1000000`) would allocate gigabytes. The GUI spin row
    // and `estimate_memory_bytes_for` both cap it at 32 — enforce the same
    // bound here so presets cannot bypass it.
    if let HalftoneMode::Dominant { n, .. } = &p.halftone
        && !(2..=32).contains(n)
    {
        return Err(anyhow!(
            crate::frontend::gettext("halftone_dominant_n doit etre entre 2 et 32, got {}")
                .replace("{}", &n.to_string())
        ));
    }
    if p.halftone_frequency <= 0.0 {
        return Err(anyhow!(
            crate::frontend::gettext("halftone_frequency doit etre > 0, got {}")
                .replace("{}", &p.halftone_frequency.to_string())
        ));
    }
    if p.halftone_min_radius_ratio < 0.0 {
        return Err(anyhow!(
            crate::frontend::gettext("halftone_min_radius_ratio doit etre >= 0, got {}")
                .replace("{}", &p.halftone_min_radius_ratio.to_string())
        ));
    }
    if p.halftone_max_dot_ratio <= 0.0 {
        return Err(anyhow!(
            crate::frontend::gettext("halftone_max_dot_ratio doit etre > 0, got {}")
                .replace("{}", &p.halftone_max_dot_ratio.to_string())
        ));
    }
    // Upper bounds: a halftone radius is not capped by the nearest-neighbor,
    // unlike the pointillist algorithms. Arbitrarily large values (e.g.
    // `--halftone-max-dot 1e9`) would produce dots covering the whole image →
    // a pathologically slow render. The minimum/maximum ratios themselves use
    // different units, so their ordering is safely resolved in pixel space by
    // the halftone engine rather than rejected here.
    if p.halftone_min_radius_ratio > 1.0 {
        return Err(anyhow!(
            crate::frontend::gettext("halftone_min_radius_ratio doit etre <= 1.0, got {}")
                .replace("{}", &p.halftone_min_radius_ratio.to_string())
        ));
    }
    if p.halftone_max_dot_ratio > 10.0 {
        return Err(anyhow!(
            crate::frontend::gettext("halftone_max_dot_ratio doit etre <= 10.0, got {}")
                .replace("{}", &p.halftone_max_dot_ratio.to_string())
        ));
    }
    Ok(())
}

/// Dot shape.
fn validate_shapes(p: &FilterParams) -> Result<()> {
    if let DotShape::RegularPolygon { sides } = p.dot_shape
        && !(3..=12).contains(&sides)
    {
        return Err(anyhow!(
            crate::frontend::gettext("polygon_sides doit etre entre 3 et 12, got {}")
                .replace("{}", &sides.to_string())
        ));
    }
    if let DotShape::Ellipse { aspect, .. } = p.dot_shape
        && (aspect <= 0.0 || aspect > 10.0)
    {
        return Err(anyhow!(
            crate::frontend::gettext("ellipse_aspect doit etre dans (0, 10], got {}")
                .replace("{}", &aspect.to_string())
        ));
    }
    Ok(())
}

/// No infinite or NaN value: they would travel through the whole pipeline
/// unseen, and come out as black pixels or random artifacts.
fn validate_finite(p: &FilterParams) -> Result<()> {
    fn check(name: &str, value: f32) -> Result<()> {
        if !value.is_finite() {
            return Err(anyhow!(
                crate::frontend::gettext("{} doit etre fini, got {}")
                    .replacen("{}", name, 1)
                    .replacen("{}", &value.to_string(), 1)
            ));
        }
        Ok(())
    }

    for (name, value) in [
        ("min_radius_ratio", p.min_radius_ratio),
        ("max_radius_ratio", p.max_radius_ratio),
        ("variance_sensitivity", p.variance_sensitivity),
        ("max_boost", p.max_boost),
        ("grid_angle_deg", p.grid_angle_deg),
        ("grid_gap", p.grid_gap),
        ("halftone_frequency", p.halftone_frequency),
        ("halftone_min_radius_ratio", p.halftone_min_radius_ratio),
        ("halftone_max_dot_ratio", p.halftone_max_dot_ratio),
    ] {
        check(name, value)?;
    }
    // Ellipse options go into trigonometry and into the SVG `rotate()`:
    // `validate_shapes` only range-checks the aspect, and every comparison
    // with NaN is false, so a NaN angle reached the renderer and silently
    // produced an empty image (or a `rotate(NaN)` in the SVG).
    if let DotShape::Ellipse { aspect, angle_deg } = p.dot_shape {
        check("ellipse_aspect", aspect)?;
        check("ellipse_angle_deg", angle_deg)?;
    }
    // Screen angles go straight into trigonometric functions: a NaN would
    // produce dots with NaN coordinates (lost channels in raster, SVG error).
    match &p.halftone {
        HalftoneMode::Cmyk { angles } => {
            for (i, angle) in angles.iter().enumerate() {
                check(&format!("halftone_cmyk_angles[{i}]"), *angle)?;
            }
        }
        HalftoneMode::Dominant { base_angle_deg, .. } => {
            check("halftone_base_angle_deg", *base_angle_deg)?
        }
        HalftoneMode::Off => {}
    }
    Ok(())
}

/// Checks everything a render refuses to accept.
///
/// Seven named checks instead of a series of 156 inline `if`s. The order of the
/// checks and the messages are unchanged, character for character: only the
/// grouping changes, and each check becomes testable on its own.
pub fn validate_params(w: u32, h: u32, params: &FilterParams) -> Result<()> {
    validate_image_dimensions(w, h)?;
    validate_radii(params)?;
    validate_density(params)?;
    validate_palette(params)?;
    validate_halftone(params)?;
    validate_shapes(params)?;
    validate_finite(params)
}

/// Validates the dimensions before decoding the image into memory.
pub fn validate_image_dimensions(w: u32, h: u32) -> Result<()> {
    if w == 0 || h == 0 {
        return Err(anyhow!(crate::frontend::msg::empty_image(w, h)));
    }
    if w > MAX_IMAGE_DIMENSION || h > MAX_IMAGE_DIMENSION {
        return Err(anyhow!(
            crate::frontend::gettext("Image trop grande ({}x{}), maximum autorise: {}x{}")
                .replacen("{}", &w.to_string(), 1)
                .replacen("{}", &h.to_string(), 1)
                .replacen("{}", &MAX_IMAGE_DIMENSION.to_string(), 1)
                .replacen("{}", &MAX_IMAGE_DIMENSION.to_string(), 1)
        ));
    }
    let pixels = (w as u64) * (h as u64);
    if pixels > MAX_IMAGE_PIXELS {
        return Err(anyhow!(
            crate::frontend::gettext("Image trop grande ({} pixels), maximum: {} pixels")
                .replacen("{}", &pixels.to_string(), 1)
                .replacen("{}", &MAX_IMAGE_PIXELS.to_string(), 1)
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A complete preset whose `dithering` line is replaced (or removed when
    /// `line` is empty).
    fn preset_with_dithering(line: &str) -> String {
        let base = FilterParams::default().to_toml_string().unwrap();
        base.lines()
            .filter(|current| !current.starts_with("dithering"))
            .map(|current| {
                if current == "[params]" && !line.is_empty() {
                    format!("{current}\n{line}")
                } else {
                    current.to_string()
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// 0.1 presets wrote `dithering = true`: they must keep producing
    /// Floyd-Steinberg rather than failing to load.
    #[test]
    fn legacy_boolean_dithering_is_still_read() {
        let legacy = preset_with_dithering("dithering = true");
        let params = FilterParams::from_toml_str(&legacy).expect("preset 0.1");
        assert_eq!(params.dithering, Dithering::FloydSteinberg);
    }

    #[test]
    fn dithering_names_round_trip() {
        for (name, expected) in [
            ("off", Dithering::Off),
            ("floyd-steinberg", Dithering::FloydSteinberg),
            ("riemersma", Dithering::Riemersma),
            ("bayer4", Dithering::Bayer4),
            ("bayer8", Dithering::Bayer8),
        ] {
            let text = preset_with_dithering(&format!("dithering = \"{name}\""));
            let params = FilterParams::from_toml_str(&text)
                .unwrap_or_else(|e| panic!("dithering = {name} : {e}"));
            assert_eq!(params.dithering, expected, "{name}");
            // And the written form must stay readable.
            let written = params.to_toml_string().unwrap();
            assert!(
                written.contains(&format!("dithering = \"{name}\"")),
                "écriture : {written}"
            );
        }
    }

    #[test]
    fn missing_dithering_defaults_to_off() {
        let text = preset_with_dithering("");
        let params = FilterParams::from_toml_str(&text).expect("preset sans dithering");
        assert_eq!(params.dithering, Dithering::Off);
    }

    /// The same parameters in the current nested layout and the legacy flat
    /// layout, without going through the validating serializer.
    fn preset_layouts(params: &FilterParams) -> [String; 2] {
        [
            toml::to_string_pretty(&PresetDocument {
                preset_version: PRESET_FORMAT_VERSION,
                params: params.clone(),
            })
            .unwrap(),
            toml::to_string_pretty(params).unwrap(),
        ]
    }

    #[test]
    fn valid_flat_presets_remain_readable() {
        let params = FilterParams::default();
        let text = toml::to_string_pretty(&params).unwrap();
        assert_eq!(FilterParams::from_toml_str(&text).unwrap(), params);
    }

    #[test]
    fn nested_and_flat_presets_reject_a_zero_minimum_radius() {
        let params = FilterParams {
            min_radius_ratio: 0.0,
            ..FilterParams::default()
        };
        for text in preset_layouts(&params) {
            let error = FilterParams::from_toml_str(&text).expect_err("rayon nul accepté");
            assert!(error.to_string().contains("min_radius_ratio"), "{error}");
        }
    }

    #[test]
    fn nested_and_flat_presets_reject_an_invalid_palette() {
        for size in [1usize, 257] {
            let params = FilterParams {
                palette_size: Some(size),
                ..FilterParams::default()
            };
            for text in preset_layouts(&params) {
                let error = FilterParams::from_toml_str(&text)
                    .expect_err(&format!("palette_size={size} accepté"));
                assert!(error.to_string().contains("palette_size"), "{error}");
            }
        }
    }
}
