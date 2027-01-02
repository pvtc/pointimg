//! Helpers shared between the binaries (CLI, egui and GTK4).
//!
//! The `pointimg`, `pointimg-gui` and `pointimg-gtk` binaries are distinct
//! crates and cannot share `pub(crate)` code. This module therefore exposes
//! the common helpers — formatting, normalization of the output paths, atomic
//! writes, RGBA export and presets — from the library.
//!
//! It is public because the binaries need it, but it is not part of the stable
//! API of `pointimg`.

use crate::filter::{self, FilterParams};
use image::{RgbImage, RgbaImage};
use rayon::prelude::*;
use std::fs::{File, OpenOptions};
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

// ─── Elements shared by the two interfaces ───────────────────────────────────

/// Image extensions accepted by the two interfaces (opening, folder,
/// drag-and-drop).
/// Extensions recognized by the interfaces.
///
/// `gif` appears here because the CLI already accepted it (`main.rs` kept its
/// own list, one entry ahead) and because `image::open` decodes it: an animated
/// GIF gives its first frame, which is exactly the promise of a still-image
/// render. A single list, so no more divergence possible between the
/// interfaces and the CLI.
pub const IMAGE_EXTENSIONS: [&str; 8] = ["png", "jpg", "jpeg", "webp", "bmp", "gif", "tif", "tiff"];

/// True when the path points to an image file known to the interfaces.
pub fn is_supported_image(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| IMAGE_EXTENSIONS.contains(&extension.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

/// Describes an image for the interface ("1400×1050 · 1.5 Mpx").
pub fn describe_image_size(width: u32, height: u32) -> String {
    let megapixels = f64::from(width) * f64::from(height) / 1_000_000.0;
    format!("{width}×{height} · {megapixels:.1} Mpx")
}

/// Display mode of the preview area, common to both interfaces.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ViewMode {
    /// Source and result overlaid, separated by a slider.
    Compare,
    /// Source and result side by side.
    Side,
    /// Result only.
    ResultOnly,
    /// Source only.
    SourceOnly,
    /// Local detail map.
    DensityMap,
}

/// Number of display modes (cycled by `Tab` and by the menu).
pub const VIEW_COUNT: u32 = 5;

/// Position of the mode in the dropdown lists.
pub fn view_index(mode: ViewMode) -> u32 {
    match mode {
        ViewMode::Compare => 0,
        ViewMode::Side => 1,
        ViewMode::ResultOnly => 2,
        ViewMode::SourceOnly => 3,
        ViewMode::DensityMap => 4,
    }
}

/// Mode matching a dropdown list position.
///
/// Falls back on the first mode explicitly, rather than through a `_ =>` that
/// would hide a list that got out of sync with [`VIEW_COUNT`].
pub fn view_from_index(index: u32) -> ViewMode {
    match index {
        1 => ViewMode::Side,
        2 => ViewMode::ResultOnly,
        3 => ViewMode::SourceOnly,
        4 => ViewMode::DensityMap,
        // Zero being the first mode, the rule and the boundary case coincide.
        _ => ViewMode::Compare,
    }
}

// ─── Variant tables ──────────────────────────────────────────────────────────
//
// The dropdown lists of the two interfaces span the same enums. Each
// conversion direction used to be written in every interface, with a `_ =>`
// for the "impossible case" — and those cases did happen:
// `algorithm_from_index` fell back on `Halftone`, which moreover requires an
// ink mode, so a list got out of sync with its enum and produced a failed
// render; `dithering_from_index` fell back on `Off`, so a shifted list
// disabled dithering without saying so.
//
// The tables below are the only list. Both directions follow from them, and
// an unknown index gives `None`: the caller decides explicitly what to do,
// instead of inheriting a variant chosen by a `_`.

/// Order of the placement algorithms in the dropdown lists.
pub const ALGORITHMS: [filter::Algorithm; 5] = [
    filter::Algorithm::Grid,
    filter::Algorithm::Kmeans,
    filter::Algorithm::Voronoi,
    filter::Algorithm::Quadtree,
    filter::Algorithm::Halftone,
];

/// Position of an algorithm. `None` if it is not in the table — which cannot
/// happen for an enum variant, and which a test verifies.
pub fn algorithm_index(algorithm: filter::Algorithm) -> Option<u32> {
    ALGORITHMS
        .iter()
        .position(|entree| *entree == algorithm)
        .map(|index| index as u32)
}

/// Algorithm at that position, or `None` if the position does not exist.
pub fn algorithm_of(index: u32) -> Option<filter::Algorithm> {
    ALGORITHMS.get(index as usize).copied()
}

/// A setting whose effect depends on the selected algorithm, dot shape or
/// halftone mode.
///
/// Both interfaces use [`setting_applies`] to grey out — rather than hide —
/// the controls that cannot change the current render. Keeping this policy in
/// one place prevents egui and GTK from disagreeing about what is relevant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Setting {
    /// `variance_sensitivity`, `max_boost` and the pointillist min/max radii.
    Density,
    /// `cols` and `grid_angle_deg`: only the Grid walks a lattice.
    GridGeometry,
    /// `num_points`: unused by Grid and by Halftone.
    PointCount,
    /// Lloyd `iterations`: only K-means and Voronoi.
    Iterations,
    /// `rng_seed`: placement of K-means/Voronoi seeds, FM blue-noise screening
    /// for halftone. Quadtree and Grid are deterministic; AM has no RNG.
    Seed,
    /// The whole placement family (all of the above): unused by Halftone.
    Pointillist,
    /// The halftone-specific group.
    Halftone,
    /// Ellipse aspect and rotation.
    EllipseOptions,
    /// Polygon side count.
    PolygonOptions,
}

/// Whether `setting` can change the rendering with these parameters.
pub fn setting_applies(p: &FilterParams, setting: Setting) -> bool {
    use filter::Algorithm;
    match setting {
        Setting::Density => matches!(
            p.algorithm,
            Algorithm::Grid | Algorithm::Kmeans | Algorithm::Voronoi | Algorithm::Quadtree
        ),
        Setting::GridGeometry => p.algorithm == Algorithm::Grid,
        Setting::PointCount => matches!(
            p.algorithm,
            Algorithm::Kmeans | Algorithm::Voronoi | Algorithm::Quadtree
        ),
        Setting::Iterations => matches!(p.algorithm, Algorithm::Kmeans | Algorithm::Voronoi),
        Setting::Seed => match p.algorithm {
            Algorithm::Grid | Algorithm::Quadtree => false,
            Algorithm::Kmeans | Algorithm::Voronoi => true,
            Algorithm::Halftone => p.screening == filter::Screening::Fm,
        },
        Setting::Pointillist => p.algorithm != Algorithm::Halftone,
        Setting::Halftone => p.algorithm == Algorithm::Halftone,
        Setting::EllipseOptions => matches!(p.dot_shape, filter::DotShape::Ellipse { .. }),
        Setting::PolygonOptions => {
            matches!(p.dot_shape, filter::DotShape::RegularPolygon { .. })
        }
    }
}

/// Ensures that selecting the Halftone algorithm always carries an ink mode.
///
/// Both interfaces force `HalftoneMode::Cmyk` (the classic rosette) when the
/// user picks Halftone while no mode has been chosen yet; without it the
/// pipeline rejects the settings with "l'algorithme Halftone nécessite un mode
/// cmyk ou dominant". An existing mode (CMJN or dominant) is left untouched.
pub fn ensure_halftone_mode(params: &mut FilterParams) {
    if params.algorithm == filter::Algorithm::Halftone
        && params.halftone == filter::HalftoneMode::Off
    {
        params.halftone = filter::HalftoneMode::Cmyk {
            angles: [15.0, 75.0, 0.0, 45.0],
        };
    }
}

/// Order of the dithering algorithms in the dropdown lists.
pub const DITHERINGS: [filter::Dithering; 5] = [
    filter::Dithering::Off,
    filter::Dithering::FloydSteinberg,
    filter::Dithering::Riemersma,
    filter::Dithering::Bayer4,
    filter::Dithering::Bayer8,
];

/// Position of a dithering. See [`algorithm_index`].
pub fn dithering_index(dithering: filter::Dithering) -> Option<u32> {
    DITHERINGS
        .iter()
        .position(|entree| *entree == dithering)
        .map(|index| index as u32)
}

/// Dithering at that position, or `None`.
pub fn dithering_of(index: u32) -> Option<filter::Dithering> {
    DITHERINGS.get(index as usize).copied()
}

/// Order of the quality levels.
pub const QUALITIES: [Quality; 3] = [Quality::Half, Quality::Quarter, Quality::Full];

/// Position of a quality level. See [`algorithm_index`].
pub fn quality_index(quality: Quality) -> Option<u32> {
    QUALITIES
        .iter()
        .position(|entree| *entree == quality)
        .map(|index| index as u32)
}

/// Quality level at that position, or `None`.
pub fn quality_of(index: u32) -> Option<Quality> {
    QUALITIES.get(index as usize).copied()
}

/// Compute resolution chosen by the user.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Quality {
    /// Preview at 1/2 then automatic final render at rest.
    Half,
    /// Preview at 1/4 then automatic final render at rest.
    Quarter,
    /// Always at full resolution.
    Full,
}

impl Quality {
    /// Downsampling factor applied to the source image.
    pub fn scale(self) -> f32 {
        match self {
            Quality::Half => 0.5,
            Quality::Quarter => 0.25,
            Quality::Full => 1.0,
        }
    }

    /// Does the mode correspond to a full-resolution computation?
    pub fn is_full(self) -> bool {
        self == Quality::Full
    }
}

/// Scale of the image a compute (and its density map) works on.
///
/// A final pass always uses the full source, even in Half/Quarter preview
/// mode. Computing this value in one place is what keeps a density map paired
/// with the resolution it was computed at: a mismatch makes the cached-path
/// check fail with "density map invalide".
pub fn compute_scale(final_pass: bool, quality: Quality) -> f32 {
    if final_pass { 1.0 } else { quality.scale() }
}

/// Distribution of a value along a slider.
///
/// A linear track would be unusable on the setting ranges of pointimg:
/// the minimum radius (0.0005) and the maximum one (1.0) are three orders of
/// magnitude apart, and the halftone range (0 → 10) is dominated by zero.
/// Both interfaces use it to place the handle — and to deduce the value of a
/// click on the rail, GTK having no logarithmic slider.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Curve {
    /// Proportional to the range, for already uniform ranges (0 → 1).
    Linear,
    /// Logarithm, for entirely positive ranges (0.0005 → 1.0).
    Log,
    /// Square root, for ranges that start at 0 (0 → 10): the logarithm is
    /// undefined there, and the linear one confines the useful values to the
    /// first tenth of the rail.
    Sqrt,
}

impl Curve {
    /// Relative position (0 → 1) of a value inside the range.
    ///
    /// Values outside the range are brought back inside the bounds — including
    /// a negative or zero value passed to [`Curve::Log`], for which the
    /// logarithm would be undefined.
    pub fn position(self, value: f64, start: f64, end: f64) -> f64 {
        let t = match self {
            Curve::Linear => (value - start) / (end - start),
            Curve::Log => (value.max(0.0).ln() - start.ln()) / (end.ln() - start.ln()),
            Curve::Sqrt => (value / end).max(0.0).sqrt(),
        };
        t.clamp(0.0, 1.0)
    }

    /// Value of the range matching a relative position (0 → 1).
    pub fn value(self, position: f64, start: f64, end: f64) -> f64 {
        let t = position.clamp(0.0, 1.0);
        match self {
            Curve::Linear => start + t * (end - start),
            Curve::Log => (start.ln() + t * (end.ln() - start.ln())).exp(),
            Curve::Sqrt => t * t * end,
        }
        .clamp(start.min(end), end.max(start))
    }
}

/// Sample image offered in the welcome state.
///
/// Looks for the few images shipped with the project next to the binary (use
/// from the sources); returns `None` for an installation that does not
/// contain them, in which case the interface hides the button.
pub fn sample_image() -> Option<PathBuf> {
    const NAMES: [&str; 3] = [
        "pexels-ruyan-ayten-153760-4190725.jpg",
        "pexels-kofishelbyfotos-38152015.jpg",
        "kilauea25_0.jpeg",
    ];
    let exe = std::env::current_exe().ok()?;
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(dir) = exe.parent() {
        roots.push(dir.to_path_buf());
        if let Some(parent) = dir.parent() {
            roots.push(parent.to_path_buf());
            if let Some(grand) = parent.parent() {
                roots.push(grand.to_path_buf());
            }
        }
    }
    roots.push(std::env::current_dir().unwrap_or_default());
    for root in roots {
        for name in NAMES {
            for candidate in [
                root.join("assets/examples").join(name),
                root.join("examples").join(name),
            ] {
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

/// Thumbnail of the preset `index`, if it is present.
///
/// The thumbnails are generated by `cargo run --example preset_thumbnails`,
/// which renders each built-in preset on a sample image. They are optional:
/// an installation without the `assets/presets` folder simply displays the
/// lists without an image.
///
/// This is only a *file lookup*: each interface then decides on its own
/// widgets — a grid in egui, `ActionRow`s in GTK.
pub fn preset_thumbnail(index: usize) -> Option<PathBuf> {
    let prefix = format!("{index:02}-");
    let dir = asset_dir("presets")?;
    let entree = std::fs::read_dir(&dir).ok()?;
    let mut trouvee: Option<PathBuf> = None;
    for chemin in entree.flatten() {
        let nom = chemin.file_name().to_string_lossy().into_owned();
        if nom.starts_with(&prefix) && nom.ends_with(".png") {
            // A single file per prefix: the first one will do.
            if trouvee.is_none() {
                trouvee = Some(chemin.path());
            }
        }
    }
    trouvee
}

/// Draws a random seed.
///
/// Both interfaces need it for "Varier la graine", and the identical formula
/// on both sides (`RandomState` on the clock): a seed drawn differently
/// from one interface to the next would make no sense, and two copies leave
/// room for a divergence.
pub fn random_seed() -> u64 {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u64(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos() as u64)
            .unwrap_or(0),
    );
    hasher.finish()
}

/// Export file name derived from the source image: `photo.jpg` →
/// `photo-pointimg.png`.
///
/// The formula used to be written in five places (two `default_name`, two
/// quick exports, a quick SVG). The `pointimg.<ext>` fallback is explicitly
/// parachuted in: an image with no name must not make the export fail.
pub fn derived_export_name(src: Option<&Path>, extension: &str) -> String {
    src.and_then(|path| path.file_stem())
        .and_then(|stem| stem.to_str())
        .map(|stem| format!("{stem}-pointimg.{extension}"))
        .unwrap_or_else(|| format!("pointimg.{extension}"))
}

/// Index of the built-in preset matching these settings exactly.
///
/// This is the question "ai-je personnalisé un preset ?", asked three
/// times in each interface. A single definition prevents a fourth call from
/// reinventing the comparison.
pub fn matching_preset_index(params: &FilterParams) -> Option<usize> {
    filter::builtin_presets()
        .iter()
        .position(|preset| preset.params == *params)
}

/// Bounds of the preview zoom. Same span on both sides: why offer
/// 8× on one side and 32× on the other for the same wheel gesture?
/// Smallest preview zoom: 2 % of the real size.
pub const ZOOM_MIN: f32 = 0.02;
/// Largest preview zoom: 16×.
pub const ZOOM_MAX: f32 = 16.0;

/// Zoom factor for the keyboard and the buttons.
///
/// Wheel zoom remains specific to GTK (egui has none), so its factor is not
/// here — there is nothing to share as long as it does not exist on one side.
pub const ZOOM_STEP: f32 = 1.25;

/// Messages displayed by the two interfaces, word for word.
///
/// These are not widgets: they are strings. Duplicating them guarantees that
/// one day one will say "Rien à annuler." and the other "Aucune annulation
/// possible", for the same action. Each interface then chooses its way of
/// displaying it (status line on one side, ephemeral notification on the
/// other).
pub mod msg {
    /// A computation is in progress.
    pub fn computing() -> String {
        super::gettext("Calcul en cours…").to_string()
    }
    /// The displayed render predates the last setting change.
    pub fn stale() -> String {
        super::gettext("aperçu obsolète — recalcul en cours").to_string()
    }
    /// The full-resolution pass follows the reduced preview.
    pub fn finalizing() -> String {
        super::gettext("pleine résolution…").to_string()
    }
    /// No previous state to restore.
    pub fn nothing_to_undo() -> String {
        super::gettext("Rien à annuler.").to_string()
    }
    /// An undo has just been applied.
    pub fn undone() -> String {
        super::gettext("Annulé.").to_string()
    }
    /// No undone state to redo.
    pub fn nothing_to_redo() -> String {
        super::gettext("Rien à rétablir.").to_string()
    }
    /// A redo has just been applied.
    pub fn redone() -> String {
        super::gettext("Rétabli.").to_string()
    }
    /// The settings are already the default ones.
    pub fn already_default() -> String {
        super::gettext("Réglages déjà par défaut.").to_string()
    }
    /// No image is loaded.
    pub fn open_first() -> String {
        super::gettext("Ouvrez d'abord une image.").to_string()
    }
    /// No render to copy.
    pub fn nothing_to_copy() -> String {
        super::gettext("Aucun résultat à copier.").to_string()
    }
    /// The render is in the clipboard.
    pub fn copied() -> String {
        super::gettext("Image copiée dans le presse-papiers.").to_string()
    }
    /// The user gave up on overwriting a file.
    pub fn save_cancelled() -> String {
        super::gettext("Sauvegarde annulée.").to_string()
    }
    /// The decoded image has no pixels (shared by the CLI and both GUIs).
    pub fn empty_image(width: u32, height: u32) -> String {
        super::gettext("Image vide ({}x{})")
            .replacen("{}", &width.to_string(), 1)
            .replacen("{}", &height.to_string(), 1)
    }
}

/// Looks for an assets folder near the binary then in the current directory.
///
/// Same search as [`sample_image`]: a run from the sources finds `assets/`, an
/// installation finds a folder next to the binary.
fn asset_dir(nom: &str) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(dir) = exe.parent() {
        roots.push(dir.to_path_buf());
        let mut courant = dir.to_path_buf();
        for _ in 0..3 {
            let Some(parent) = courant.parent() else {
                break;
            };
            courant = parent.to_path_buf();
            roots.push(courant.clone());
        }
    }
    roots.push(std::env::current_dir().unwrap_or_default());
    for root in roots {
        let candidat = root.join("assets").join(nom);
        if candidat.is_dir() {
            return Some(candidat);
        }
    }
    None
}

/// Subsamples an image for a quick preview.
///
/// Same filter (`Triangle`) and same rounding on both sides: two previews of
/// the same image must show the same pixels, otherwise comparing what a
/// setting produces in one interface against the other would make no sense.
/// The scale >= 1 and the finalization pass return the image as is (clone
/// included).
pub fn downsample(src: &RgbImage, scale: f32) -> RgbImage {
    if scale >= 1.0 {
        return src.clone();
    }
    let (w, h) = src.dimensions();
    let target_w = ((f64::from(w) * f64::from(scale)).round() as u32).max(1);
    let target_h = ((f64::from(h) * f64::from(scale)).round() as u32).max(1);
    image::imageops::resize(
        src,
        target_w,
        target_h,
        image::imageops::FilterType::Triangle,
    )
}

/// Images of a folder, sorted by name, or the error that explains why empty.
///
/// The scan used to be written twice, down to the error messages — a folder
/// without an image had to state the same thing in the two interfaces. Only
/// the way of displaying it remains specific to each one.
pub fn collect_folder_images(dir: &Path) -> Result<Vec<PathBuf>, FolderError> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Err(FolderError::Unreadable(dir.to_path_buf()));
    };
    let mut images: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|candidate| is_supported_image(candidate))
        .collect();
    images.sort();
    if images.is_empty() {
        return Err(FolderError::Empty(dir.to_path_buf()));
    }
    Ok(images)
}

/// Why a folder gave no images.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FolderError {
    /// The folder could not be read.
    Unreadable(PathBuf),
    /// The folder is readable but contains no recognized image.
    Empty(PathBuf),
}

impl std::fmt::Display for FolderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FolderError::Unreadable(dir) => write!(
                f,
                "{}",
                gettext("Dossier illisible : {}").replace("{}", &dir.display().to_string())
            ),
            FolderError::Empty(dir) => write!(
                f,
                "{}",
                gettext("Aucune image dans {}").replace("{}", &dir.display().to_string())
            ),
        }
    }
}

// ─── Transparency checker ────────────────────────────────────────────────────

/// Side of one cell of the transparency checker, in pixels.
pub const CHECKER_SIZE: u32 = 8;
/// Light gray of a cell.
pub const CHECKER_LIGHT: f32 = 240.0;
/// Dark gray of a cell.
pub const CHECKER_DARK: f32 = 200.0;

/// Checker gray under the pixel `(x, y)`.
///
/// The two interfaces and the comparison panel share the same definition:
/// they must display the same checker for the same image. The two shades are
/// named according to their brightness, not to their position: the first cell
/// stays dark (200) and the second light (240), as before the rename.
#[inline]
pub fn checker_shade(x: u32, y: u32) -> f32 {
    if (x / CHECKER_SIZE + y / CHECKER_SIZE).is_multiple_of(2) {
        CHECKER_DARK
    } else {
        CHECKER_LIGHT
    }
}

/// Composites an RGBA pixel on the checker, and returns the opaque
/// `[r, g, b]`.
///
/// The order of the bytes on output belongs to each interface: egui stacks
/// `Color32`s, GTK R8g8b8a8 bytes, cairo BGRX. The *color* itself is unique —
/// it is the only thing this module imposes.
#[inline]
pub fn composite_on_checker(pixel: [u8; 4], x: u32, y: u32) -> [u8; 3] {
    let alpha = f32::from(pixel[3]) / 255.0;
    let inv = 1.0 - alpha;
    let bg = checker_shade(x, y);
    [
        (f32::from(pixel[0]) * alpha + bg * inv + 0.5) as u8,
        (f32::from(pixel[1]) * alpha + bg * inv + 0.5) as u8,
        (f32::from(pixel[2]) * alpha + bg * inv + 0.5) as u8,
    ]
}

// ─── Formatting ──────────────────────────────────────────────────────────────

/// Formats a duration in milliseconds in a readable way.
pub fn format_duration(ms: u64) -> String {
    if ms < 1000 {
        format!("{ms}ms")
    } else if ms < 60_000 {
        format!("{:.1}s", ms as f64 / 1000.0)
    } else {
        let secs = ms / 1000;
        let hours = secs / 3600;
        let minutes = (secs % 3600) / 60;
        let seconds = secs % 60;
        if hours > 0 {
            format!("{hours}h {minutes}m {seconds}s")
        } else {
            format!("{minutes}m {seconds}s")
        }
    }
}

/// Formats a memory size in bytes in a readable way.
pub fn format_memory(bytes: u64) -> String {
    if bytes >= 1024 * 1024 * 1024 {
        gettext("{:.1} Go").replacen(
            "{:.1}",
            &format!("{:.1}", bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
            1,
        )
    } else {
        gettext("{} Mo").replacen("{}", &(bytes / (1024 * 1024)).to_string(), 1)
    }
}

/// Formats a file size with the useful precision: "381 kB", "2.1 MB".
/// [`format_memory`] stays in whole units for the memory estimates, where the
/// figure is approximate anyway.
pub fn format_bytes(bytes: u64) -> String {
    const KO: f64 = 1024.0;
    const MO: f64 = 1024.0 * 1024.0;
    const GO: f64 = 1024.0 * 1024.0 * 1024.0;
    let value = bytes as f64;
    if value >= GO {
        gettext("{:.1} Go").replacen("{:.1}", &format!("{:.1}", value / GO), 1)
    } else if value >= MO {
        gettext("{:.1} Mo").replacen("{:.1}", &format!("{:.1}", value / MO), 1)
    } else if value >= KO {
        gettext("{:.0} Ko").replacen("{:.0}", &format!("{:.0}", value / KO), 1)
    } else {
        gettext("{} o").replacen("{}", &bytes.to_string(), 1)
    }
}

/// True when the expected worker generation is still the current generation.
pub fn generation_is_current(generation: &AtomicU64, expected: u64) -> bool {
    generation.load(Ordering::Acquire) == expected
}

/// Describes in one sentence the most notable parameter change, for the
/// undo/redo labels.
pub fn describe_parameter_change(before: &FilterParams, after: &FilterParams) -> String {
    if before.algorithm != after.algorithm {
        return gettext("Algorithme : {} → {}")
            .replacen("{}", &format!("{:?}", before.algorithm), 1)
            .replacen("{}", &format!("{:?}", after.algorithm), 1);
    }
    if before.num_points != after.num_points {
        return gettext("Nombre de points : {} → {}")
            .replacen("{}", &before.num_points.to_string(), 1)
            .replacen("{}", &after.num_points.to_string(), 1);
    }
    if before.cols != after.cols {
        return gettext("Colonnes : {} → {}")
            .replacen("{}", &before.cols.to_string(), 1)
            .replacen("{}", &after.cols.to_string(), 1);
    }
    if before.iterations != after.iterations {
        return gettext("Itérations : {} → {}")
            .replacen("{}", &before.iterations.to_string(), 1)
            .replacen("{}", &after.iterations.to_string(), 1);
    }
    if before.dot_shape != after.dot_shape {
        return gettext("Forme des points modifiée").to_string();
    }
    if before.palette_size != after.palette_size {
        return gettext("Palette modifiée").to_string();
    }
    if before.bg_color != after.bg_color || before.transparent != after.transparent {
        return gettext("Fond modifié").to_string();
    }
    if before.gamma_correct != after.gamma_correct {
        return gettext("Correction gamma modifiée").to_string();
    }
    if before.halftone != after.halftone || before.screening != after.screening {
        return gettext("Paramètres halftone modifiés").to_string();
    }
    gettext("Paramètres modifiés").to_string()
}

// ─── Output paths ────────────────────────────────────────────────────────────

fn with_allowed_extension(mut path: PathBuf, default_ext: &str, allowed: &[&str]) -> PathBuf {
    let keep = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| allowed.contains(&e.to_lowercase().as_str()))
        .unwrap_or(false);
    if !keep {
        path.set_extension(default_ext);
    }
    path
}

/// Normalizes the extension of an image output path: a recognized extension
/// is kept, otherwise `default_ext` is applied.
pub fn ensure_image_extension(path: PathBuf, default_ext: &str) -> PathBuf {
    with_allowed_extension(
        path,
        default_ext,
        // SVG is deliberately absent: this helper normalizes *raster* export
        // paths, and `save_rgba_image` cannot encode SVG. A typed `.svg` name
        // therefore falls back to the default raster extension instead of
        // reaching the encoder and failing there.
        &[
            "png", "jpg", "jpeg", "webp", "bmp", "gif", "tif", "tiff", "avif",
        ],
    )
}

/// Forces the `.svg` extension (an SVG export must not land in a `.png`).
pub fn ensure_svg_extension(path: PathBuf) -> PathBuf {
    with_allowed_extension(path, "svg", &["svg"])
}

/// Forces the `.toml` extension (presets).
pub fn ensure_toml_extension(path: PathBuf) -> PathBuf {
    with_allowed_extension(path, "toml", &["toml"])
}

/// True when the output format (deduced from the extension) preserves alpha.
pub fn extension_preserves_alpha(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(preserves_alpha_extension)
}

/// Single list of the alpha-capable extensions, shared by the path-based
/// check and the in-memory encoder so the two cannot diverge.
fn preserves_alpha_extension(extension: &str) -> bool {
    matches!(
        extension.to_ascii_lowercase().as_str(),
        "png" | "webp" | "tif" | "tiff" | "avif"
    )
}

// ─── Image conversions ───────────────────────────────────────────────────────

/// Composites an RGBA image on an opaque background (formats without alpha:
/// JPEG, BMP). Rounds instead of truncating, like the CLI's compositing.
///
/// Every pixel is independent: processed in parallel on the raw buffers,
/// with the exact same per-pixel formula (bit-for-bit identical result).
pub fn flatten_rgba_on_bg(img: &RgbaImage, bg: [u8; 3]) -> RgbImage {
    let (w, h) = img.dimensions();
    let mut out = RgbImage::new(w, h);
    out.as_mut()
        .par_chunks_mut(3)
        .zip(img.as_raw().par_chunks(4))
        .for_each(|(dst, p)| {
            let a = p[3] as f32 / 255.0;
            let inv = 1.0 - a;
            dst[0] = (p[0] as f32 * a + bg[0] as f32 * inv).round() as u8;
            dst[1] = (p[1] as f32 * a + bg[1] as f32 * inv).round() as u8;
            dst[2] = (p[2] as f32 * a + bg[2] as f32 * inv).round() as u8;
        });
    out
}

/// Converts an `RgbImage` into an opaque `RgbaImage` (alpha = 255 everywhere).
pub fn rgb_to_rgba_opaque(img: &RgbImage) -> RgbaImage {
    let (w, h) = img.dimensions();
    let mut out = RgbaImage::new(w, h);
    out.as_mut()
        .par_chunks_mut(4)
        .zip(img.as_raw().par_chunks(3))
        .for_each(|(dst, p)| {
            dst[0] = p[0];
            dst[1] = p[1];
            dst[2] = p[2];
            dst[3] = 255;
        });
    out
}

/// Drops the alpha channel of an `RgbaImage` without a full `DynamicImage`
/// round trip (used by the non-alpha encoders).
fn rgba_to_rgb(img: &RgbaImage) -> RgbImage {
    let (w, h) = img.dimensions();
    let mut out = RgbImage::new(w, h);
    out.as_mut()
        .par_chunks_mut(3)
        .zip(img.as_raw().par_chunks(4))
        .for_each(|(dst, p)| {
            dst[0] = p[0];
            dst[1] = p[1];
            dst[2] = p[2];
        });
    out
}

// ─── Atomic writes ───────────────────────────────────────────────────────────

/// Temporary path adjacent to `path`, unique per process/call.
pub fn temporary_path(path: &Path) -> PathBuf {
    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("output");
    let ext = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("png");
    let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
    let timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    path.with_file_name(format!(
        ".{name}.pointimg-{}-{timestamp}-{id}.tmp.{ext}",
        std::process::id()
    ))
}

/// Replaces `to` with `from` without unlinking the destination first.
pub fn replace_file(from: &Path, to: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::{
            MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH, MoveFileExW,
        };

        let from: Vec<u16> = from
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let to: Vec<u16> = to
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: both wide strings are NUL-terminated and stay alive until
        // the API returns. MoveFileExW performs the replacement itself.
        let replaced = unsafe {
            MoveFileExW(
                from.as_ptr(),
                to.as_ptr(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
        };
        if replaced == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(not(windows))]
    std::fs::rename(from, to)
}

/// An exclusively created temporary file, removed on drop unless committed.
///
/// Keeping the descriptor open lets byte/text writes avoid reopening the path.
/// It also makes cleanup uniform for write, permission and rename failures.
struct TemporaryFile {
    path: PathBuf,
    file: Option<File>,
    remove_on_drop: bool,
}

impl TemporaryFile {
    fn create(path: PathBuf) -> std::io::Result<Self> {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;

            options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
        }
        let file = options.open(&path)?;
        Ok(Self {
            path,
            file: Some(file),
            remove_on_drop: true,
        })
    }

    fn file_mut(&mut self) -> &mut File {
        self.file.as_mut().expect("temporary file still open")
    }

    fn commit(
        mut self,
        target: &Path,
        permissions: Option<std::fs::Permissions>,
    ) -> std::io::Result<()> {
        self.file_mut().flush()?;
        if let Some(permissions) = permissions {
            self.file
                .as_ref()
                .expect("temporary file still open")
                .set_permissions(permissions)?;
        }
        // Close before MoveFileExW on Windows; rename does not need the handle.
        drop(self.file.take());
        replace_file(&self.path, target)?;
        // Do not let Drop remove a path another process may have recreated.
        self.remove_on_drop = false;
        Ok(())
    }
}

impl Drop for TemporaryFile {
    fn drop(&mut self) {
        if self.remove_on_drop {
            // Windows cannot unlink an open file, so close it before cleanup.
            drop(self.file.take());
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Unix permissions of an existing destination, captured before replacement.
/// Other platforms keep the default permissions of a newly created file.
fn destination_permissions(path: &Path) -> Option<std::fs::Permissions> {
    #[cfg(unix)]
    {
        std::fs::metadata(path)
            .ok()
            .map(|metadata| metadata.permissions())
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

/// Writes to a temporary file, then replaces the target atomically.
///
/// The temporary is created with `create_new` (and `O_NOFOLLOW` on Unix), so
/// an existing file or symlink is an error rather than something to truncate.
/// New Unix temporaries start at mode 0600; an existing destination's Unix
/// permissions are restored before rename. RAII cleanup covers every failure.
///
/// The skeleton used to be copied three times (image, bytes, text). The
/// copies differed by the type of error they return — `image::ImageError`
/// for the first two, `std::io::Error` for text — and only the first one
/// reported the write error as is: a change of this cleanup (for example
/// keeping the folder of a failure) would not be applied to more than one
/// copy. The type of error is therefore a parameter, and the three public
/// entry points keep their signature.
fn atomic_write<E, F>(
    path: &Path,
    write: F,
    on_rename_error: fn(std::io::Error) -> E,
) -> Result<(), E>
where
    F: FnOnce(&Path, &mut File) -> Result<(), E>,
{
    // All the save entry points (CLI and both GUIs) go through here: creating
    // the parent here means `-o "out/{stem}.png"` works even when `out/`
    // does not exist yet, and the temporary file has a folder to live in.
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && let Err(error) = std::fs::create_dir_all(parent)
    {
        return Err(on_rename_error(error));
    }
    let tmp = temporary_path(path);
    atomic_write_at(path, &tmp, write, on_rename_error)
}

/// Transaction with an explicit temporary path, also used to test collisions.
fn atomic_write_at<E, F>(
    path: &Path,
    temporary: &Path,
    write: F,
    on_rename_error: fn(std::io::Error) -> E,
) -> Result<(), E>
where
    F: FnOnce(&Path, &mut File) -> Result<(), E>,
{
    let permissions = destination_permissions(path);
    let mut tmp = TemporaryFile::create(temporary.to_path_buf()).map_err(on_rename_error)?;
    let file = tmp.file.as_mut().expect("temporary file still open");
    write(&tmp.path, file)?;
    tmp.commit(path, permissions).map_err(on_rename_error)
}

/// Writes an image through the exclusively opened temporary descriptor.
///
/// This is the secure variant for encoders that accept `Write + Seek`: no path
/// is reopened between temporary creation and commit.
pub fn atomic_image_save_to<F>(path: &Path, save: F) -> image::ImageResult<()>
where
    F: FnOnce(&mut File) -> image::ImageResult<()>,
{
    atomic_write(path, |_, file| save(file), image::ImageError::IoError)
}

/// Writes an image via a temporary file then an atomic replacement.
/// The temporary file is deleted in case of error.
///
/// The callback receives a path for compatibility with path-only image
/// encoders. Prefer [`atomic_image_save_to`] or [`atomic_bytes_write`] when
/// possible, because they retain the exclusively opened descriptor.
pub fn atomic_image_save<F>(path: &Path, save: F) -> image::ImageResult<()>
where
    F: FnOnce(&Path) -> image::ImageResult<()>,
{
    atomic_write(path, |tmp, _| save(tmp), image::ImageError::IoError)
}

/// Writes bytes via a temporary file then an atomic replacement.
pub fn atomic_bytes_write(path: &Path, bytes: &[u8]) -> image::ImageResult<()> {
    atomic_write(
        path,
        |_, file| file.write_all(bytes).map_err(image::ImageError::IoError),
        image::ImageError::IoError,
    )
}

/// Writes text via a temporary file then an atomic replacement.
pub fn atomic_text_write(path: &Path, contents: &str) -> std::io::Result<()> {
    atomic_write(
        path,
        |_, file| file.write_all(contents.as_bytes()),
        |error| error,
    )
}

// ─── High-level export ───────────────────────────────────────────────────────

/// Saves an RGBA result while respecting the capabilities of the format:
/// PNG/WebP/TIFF preserve alpha; JPEG/BMP composite on `bg` when the
/// render is transparent, otherwise simply convert to RGB.
pub fn save_rgba_image(
    path: &Path,
    img: &RgbaImage,
    transparent: bool,
    bg: [u8; 3],
) -> image::ImageResult<()> {
    // The export goes through in-memory encoding: it is the same code as
    // [`measure_export_sizes`], so the announced size is that of the file
    // really written.
    let bytes = encode_rgba_image(path, img, transparent, bg)?;
    atomic_bytes_write(path, &bytes)
}

/// Encodes an RGBA result in the format designated by the extension of
/// `path`, in memory.
///
/// Formats without alpha (JPEG, BMP): compositing on `bg` when the render is
/// transparent, simple conversion to RGB otherwise. Formats with alpha (PNG,
/// WebP, TIFF, AVIF): image kept as is.
pub fn encode_rgba_image(
    path: &Path,
    img: &RgbaImage,
    transparent: bool,
    bg: [u8; 3],
) -> image::ImageResult<Vec<u8>> {
    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default();
    encode_rgba_extension(extension, img, transparent, bg)
}

/// Same thing, from the extension alone (without the dot): this is what
/// the measurement of the sizes needs, since no path has been chosen yet.
pub fn encode_rgba_extension(
    extension: &str,
    img: &RgbaImage,
    transparent: bool,
    bg: [u8; 3],
) -> image::ImageResult<Vec<u8>> {
    let format = image_format(extension)?;
    let alpha = format_preserves_alpha(extension);
    let mut buffer = Vec::new();
    let mut cursor = Cursor::new(&mut buffer);
    if alpha {
        img.write_to(&mut cursor, format)?;
    } else if transparent {
        flatten_rgba_on_bg(img, bg).write_to(&mut cursor, format)?;
    } else {
        rgba_to_rgb(img).write_to(&mut cursor, format)?;
    }
    Ok(buffer)
}

/// `image` format matching an extension (without the dot).
fn image_format(extension: &str) -> image::ImageResult<image::ImageFormat> {
    match extension.to_ascii_lowercase().as_str() {
        "png" => Ok(image::ImageFormat::Png),
        "jpg" | "jpeg" => Ok(image::ImageFormat::Jpeg),
        "webp" => Ok(image::ImageFormat::WebP),
        "bmp" => Ok(image::ImageFormat::Bmp),
        "gif" => Ok(image::ImageFormat::Gif),
        "tif" | "tiff" => Ok(image::ImageFormat::Tiff),
        "avif" => Ok(image::ImageFormat::Avif),
        _ => Err(image::ImageError::IoError(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            gettext("format d'export non pris en charge : {}").replace("{}", extension),
        ))),
    }
}

fn format_preserves_alpha(extension: &str) -> bool {
    // `image_format` lowercases the extension; this predicate must agree with
    // it, otherwise `photo.PNG` is encoded as a PNG and silently flattened
    // onto the background (losing transparency).
    preserves_alpha_extension(extension)
}

/// Serializes `params` as TOML and writes it atomically.
pub fn save_preset(path: &Path, params: &FilterParams) -> Result<(), String> {
    let contents = params.to_toml_string().map_err(|e| e.to_string())?;
    atomic_text_write(path, &contents).map_err(|e| e.to_string())
}

/// Reads and deserializes a TOML preset.
pub fn load_preset(path: &Path) -> Result<FilterParams, String> {
    let contents = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    FilterParams::from_toml_str(&contents).map_err(|e| e.to_string())
}

// ─── Internationalisation (gettext, pure Rust) ───────────────────────────────

use gettext::Catalog;
use std::sync::OnceLock;

/// Interface language supported by the application.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Locale {
    /// English.
    #[default]
    En,
    /// French.
    Fr,
}

impl Locale {
    /// Short code used in preferences and the system environment.
    pub fn code(self) -> &'static str {
        match self {
            Locale::En => "en",
            Locale::Fr => "fr",
        }
    }

    /// Parses a code; anything that is not `fr*` becomes English.
    pub fn from_code(code: &str) -> Self {
        let code = code.trim().to_ascii_lowercase();
        if code.starts_with("fr") {
            Locale::Fr
        } else {
            Locale::En
        }
    }
}

/// Guesses the language from the environment.
pub fn detect_system_locale() -> Locale {
    for var in ["LC_ALL", "LC_MESSAGES", "LANG"] {
        if let Ok(value) = std::env::var(var) {
            let value = value.to_ascii_lowercase();
            if value.starts_with("fr") {
                return Locale::Fr;
            }
            if !value.is_empty() && value != "c" && value != "posix" {
                return Locale::En;
            }
        }
    }
    Locale::En
}

/// Embedded English catalogue (compiled .mo).
static ENGLISH_MO: &[u8] = include_bytes!("../locales/en/LC_MESSAGES/pointimg.mo");

/// Parsed English catalogue, initialised once.
static ENGLISH_CATALOG: OnceLock<Catalog> = OnceLock::new();

fn english_catalog() -> Option<&'static Catalog> {
    ENGLISH_CATALOG.get_or_init(|| {
        Catalog::parse(Cursor::new(ENGLISH_MO)).unwrap_or_else(|_| Catalog::empty())
    });
    ENGLISH_CATALOG.get()
}

static LOCALE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Currently selected interface language.
pub fn locale() -> Locale {
    match LOCALE.load(Ordering::Relaxed) {
        1 => Locale::Fr,
        _ => Locale::En,
    }
}

/// Changes the active language.
pub fn set_locale(locale: Locale) {
    LOCALE.store(
        match locale {
            Locale::En => 0,
            Locale::Fr => 1,
        },
        Ordering::Relaxed,
    );
}

/// Initialises the i18n layer (pure Rust, no system dependencies).
pub fn init_i18n() {
    // Parse the embedded catalogue once.
    let _ = english_catalog();
    // Follow the environment by default; prefs may override later.
    set_locale(detect_system_locale());
}

/// Translates a source string (French msgid) into the current language.
/// Returns a `&'static str`: the msgid itself in French, the catalogue entry
/// in English (or the msgid if no entry exists).
pub fn gettext(msgid: &'static str) -> &'static str {
    match locale() {
        Locale::Fr => msgid,
        Locale::En => english_catalog()
            .map(|c| c.gettext(msgid))
            .filter(|s| *s != msgid)
            .unwrap_or(msgid),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::Algorithm;

    #[test]
    fn curve_round_trips_over_its_range() {
        for (curve, (start, end)) in [
            (Curve::Linear, (-180.0_f64, 180.0)),
            (Curve::Log, (0.0005_f64, 1.0_f64)),
            (Curve::Sqrt, (0.0, 10.0)),
        ] {
            for value in [start, (start + end) / 2.0, end] {
                let back = curve.value(curve.position(value, start, end), start, end);
                assert!(
                    (back - value).abs() <= end * 1e-6,
                    "{curve:?} : {value} est revenu {back}"
                );
            }
        }
    }

    #[test]
    fn curve_positions_are_clamped() {
        assert_eq!(Curve::Log.position(-1.0, 0.0005, 1.0), 0.0);
        assert_eq!(Curve::Log.position(99.0, 0.0005, 1.0), 1.0);
        assert_eq!(Curve::Sqrt.value(2.0, 0.0, 10.0), 10.0);
    }

    #[test]
    fn log_curve_spreads_small_values() {
        // 0.06 in 0.0005 → 1.0: halfway up the three orders of magnitude,
        // where the linear one would glue it to the edge of the slider.
        let position = Curve::Log.position(0.06, 0.0005, 1.0);
        assert!((0.55..=0.7).contains(&position), "position : {position}");
    }

    #[test]
    fn sqrt_curve_uses_the_first_tenth() {
        // 0.85 on 0 → 10: 29 % of the slider instead of 8 %.
        let position = Curve::Sqrt.position(0.85, 0.0, 10.0);
        assert!((0.28..=0.3).contains(&position), "position : {position}");
    }

    #[test]
    fn history_labels_changed_algorithm() {
        let before = FilterParams::default();
        let after = FilterParams {
            algorithm: Algorithm::Grid,
            ..before.clone()
        };
        let change = describe_parameter_change(&before, &after);
        assert!(change.contains("Grid"), "{change}");
        assert!(change.contains('→'), "{change}");
    }

    #[test]
    fn memory_format_is_human_readable() {
        let expected = gettext("{} Mo").replace("{}", "8");
        assert_eq!(format_memory(8 * 1024 * 1024), expected);
    }

    #[test]
    fn duration_format_scales() {
        assert_eq!(format_duration(500), "500ms");
        assert_eq!(format_duration(1500), "1.5s");
        assert_eq!(format_duration(125_000), "2m 5s");
        assert_eq!(format_duration(3_600_000), "1h 0m 0s");
        assert_eq!(format_duration(3_661_000), "1h 1m 1s");
    }

    #[test]
    fn stale_worker_generation_is_rejected() {
        let generation = AtomicU64::new(7);
        assert!(generation_is_current(&generation, 7));
        generation.store(8, Ordering::Release);
        assert!(!generation_is_current(&generation, 7));
    }

    /// Every table must contain every variant of its enum, exactly once,
    /// and the two directions of the conversions must agree. Adding a variant
    /// without listing it makes this test fail — it is the only safeguard
    /// against a shifted list, which a `_ =>` would let through in silence.
    #[test]
    fn les_tables_couvrent_toutes_leurs_variantes() {
        use filter::{Algorithm, Dithering};
        for algorithm in [
            Algorithm::Grid,
            Algorithm::Kmeans,
            Algorithm::Voronoi,
            Algorithm::Quadtree,
            Algorithm::Halftone,
        ] {
            let index = algorithm_index(algorithm).expect("variante absente de la table");
            assert_eq!(algorithm_of(index), Some(algorithm), "aller-retour cassé");
            // A single occurrence: twice the same variant would shift everything.
            assert_eq!(
                ALGORITHMS.iter().filter(|a| **a == algorithm).count(),
                1,
                "{algorithm:?} figure plus d'une fois"
            );
        }
        for dithering in [
            Dithering::Off,
            Dithering::FloydSteinberg,
            Dithering::Riemersma,
            Dithering::Bayer4,
            Dithering::Bayer8,
        ] {
            let index = dithering_index(dithering).expect("variante absente de la table");
            assert_eq!(dithering_of(index), Some(dithering), "aller-retour cassé");
            assert_eq!(
                DITHERINGS.iter().filter(|d| **d == dithering).count(),
                1,
                "{dithering:?} figure plus d'une fois"
            );
        }
        for quality in [Quality::Half, Quality::Quarter, Quality::Full] {
            let index = quality_index(quality).expect("variante absente de la table");
            assert_eq!(quality_of(index), Some(quality), "aller-retour cassé");
            assert_eq!(QUALITIES.iter().filter(|q| **q == quality).count(), 1);
        }
        // And an out-of-bounds index returns nothing, instead of choosing.
        assert_eq!(algorithm_of(99), None);
        assert_eq!(dithering_of(99), None);
        assert_eq!(quality_of(99), None);
    }

    /// The policy used by both GUIs to grey out irrelevant controls. An
    /// exhaustive expectation table makes adding an algorithm a deliberate
    /// decision rather than a silently relevant/wrong widget.
    #[test]
    fn selecting_halftone_gets_the_classic_cmyk_mode() {
        let mut params = FilterParams {
            algorithm: filter::Algorithm::Halftone,
            ..FilterParams::default()
        };
        assert_eq!(params.halftone, filter::HalftoneMode::Off);
        ensure_halftone_mode(&mut params);
        assert_eq!(
            params.halftone,
            filter::HalftoneMode::Cmyk {
                angles: [15.0, 75.0, 0.0, 45.0]
            }
        );

        // An existing dominant mode is kept, and other algorithms are untouched.
        let mut dominant = FilterParams {
            algorithm: filter::Algorithm::Halftone,
            halftone: filter::HalftoneMode::Dominant {
                n: 4,
                base_angle_deg: 10.0,
            },
            ..FilterParams::default()
        };
        ensure_halftone_mode(&mut dominant);
        assert_eq!(
            dominant.halftone,
            filter::HalftoneMode::Dominant {
                n: 4,
                base_angle_deg: 10.0
            }
        );
        let mut voronoi = FilterParams::default();
        ensure_halftone_mode(&mut voronoi);
        assert_eq!(voronoi.halftone, filter::HalftoneMode::Off);
    }

    #[test]
    fn la_pertinence_des_reglages_suit_lalgorithme() {
        use filter::{Algorithm, DotShape, Screening};
        let expected = [
            // algorithm, density, grid, points, iterations, seed, pointillist, halftone
            (
                Algorithm::Grid,
                true,
                true,
                false,
                false,
                false,
                true,
                false,
            ),
            (
                Algorithm::Kmeans,
                true,
                false,
                true,
                true,
                true,
                true,
                false,
            ),
            (
                Algorithm::Voronoi,
                true,
                false,
                true,
                true,
                true,
                true,
                false,
            ),
            (
                Algorithm::Quadtree,
                true,
                false,
                true,
                false,
                false,
                true,
                false,
            ),
            (
                Algorithm::Halftone,
                false,
                false,
                false,
                false,
                true, // FM blue noise is seeded
                false,
                true,
            ),
        ];
        for (algorithm, density, grid, points, iterations, seed, pointillist, halftone) in expected
        {
            let mut p = FilterParams {
                algorithm,
                screening: Screening::Fm,
                ..FilterParams::default()
            };
            assert_eq!(
                setting_applies(&p, Setting::Density),
                density,
                "{algorithm:?}"
            );
            assert_eq!(
                setting_applies(&p, Setting::GridGeometry),
                grid,
                "{algorithm:?}"
            );
            assert_eq!(
                setting_applies(&p, Setting::PointCount),
                points,
                "{algorithm:?}"
            );
            assert_eq!(
                setting_applies(&p, Setting::Iterations),
                iterations,
                "{algorithm:?}"
            );
            assert_eq!(setting_applies(&p, Setting::Seed), seed, "{algorithm:?}");
            assert_eq!(
                setting_applies(&p, Setting::Pointillist),
                pointillist,
                "{algorithm:?}"
            );
            assert_eq!(
                setting_applies(&p, Setting::Halftone),
                halftone,
                "{algorithm:?}"
            );

            // AM screening has no RNG: only the FM blue noise uses the seed.
            p.screening = Screening::Am;
            if algorithm == Algorithm::Halftone {
                assert!(!setting_applies(&p, Setting::Seed));
            }
        }

        let mut p = FilterParams::default();
        assert!(!setting_applies(&p, Setting::EllipseOptions));
        assert!(!setting_applies(&p, Setting::PolygonOptions));
        p.dot_shape = DotShape::Ellipse {
            aspect: 1.5,
            angle_deg: 0.0,
        };
        assert!(setting_applies(&p, Setting::EllipseOptions));
        assert!(!setting_applies(&p, Setting::PolygonOptions));
        p.dot_shape = DotShape::RegularPolygon { sides: 6 };
        assert!(!setting_applies(&p, Setting::EllipseOptions));
        assert!(setting_applies(&p, Setting::PolygonOptions));
    }

    #[test]
    fn compute_scale_ignore_la_qualite_sur_un_passage_final() {
        assert_eq!(compute_scale(false, Quality::Half), 0.5);
        assert_eq!(compute_scale(false, Quality::Quarter), 0.25);
        assert_eq!(compute_scale(false, Quality::Full), 1.0);
        for quality in [Quality::Half, Quality::Quarter, Quality::Full] {
            assert_eq!(compute_scale(true, quality), 1.0);
        }
    }

    #[test]
    fn view_index_round_trips() {
        for view in [
            ViewMode::Compare,
            ViewMode::Side,
            ViewMode::ResultOnly,
            ViewMode::SourceOnly,
            ViewMode::DensityMap,
        ] {
            assert_eq!(view_from_index(view_index(view)), view);
        }
    }

    #[test]
    fn quality_scales_and_flags_full_resolution() {
        assert_eq!(Quality::Half.scale(), 0.5);
        assert_eq!(Quality::Quarter.scale(), 0.25);
        assert_eq!(Quality::Full.scale(), 1.0);
        assert!(Quality::Full.is_full());
        assert!(!Quality::Half.is_full());
    }

    #[test]
    fn supported_images_are_recognized_by_extension() {
        assert!(is_supported_image(Path::new("photo.JPG")));
        assert!(is_supported_image(Path::new("scan.tiff")));
        assert!(!is_supported_image(Path::new("notes.txt")));
        assert!(!is_supported_image(Path::new("sans_extension")));
    }

    #[test]
    fn image_size_is_described_with_megapixels() {
        assert_eq!(describe_image_size(1400, 1050), "1400×1050 · 1.5 Mpx");
    }

    #[test]
    fn image_extension_is_normalized() {
        assert_eq!(
            ensure_image_extension(PathBuf::from("out.jpg"), "png"),
            PathBuf::from("out.jpg")
        );
        // `gif` is in `IMAGE_EXTENSIONS`: normalization must not add `.png`.
        assert_eq!(
            ensure_image_extension(PathBuf::from("out.gif"), "png"),
            PathBuf::from("out.gif")
        );
        assert_eq!(
            ensure_image_extension(PathBuf::from("out.GIF"), "png"),
            PathBuf::from("out.GIF")
        );
        assert_eq!(
            ensure_image_extension(PathBuf::from("out"), "png"),
            PathBuf::from("out.png")
        );
        assert_eq!(
            ensure_image_extension(PathBuf::from("out.xyz"), "png"),
            PathBuf::from("out.png")
        );
        // Raster export does not support SVG: it must not be kept as is.
        assert_eq!(
            ensure_image_extension(PathBuf::from("out.svg"), "png"),
            PathBuf::from("out.png")
        );
        // Recognized extensions are kept with their original case.
        assert_eq!(
            ensure_image_extension(PathBuf::from("out.PNG"), "png"),
            PathBuf::from("out.PNG")
        );
    }

    #[test]
    fn in_memory_encoder_preserves_alpha_for_uppercase_extensions() {
        let img = RgbaImage::from_pixel(2, 2, image::Rgba([255, 0, 0, 128]));
        for extension in ["png", "PNG", "Png", "webp", "WEBP", "tif", "TIFF"] {
            let bytes = encode_rgba_extension(extension, &img, true, [255, 255, 255])
                .expect("encodage de test");
            let decoded = image::load_from_memory(&bytes)
                .expect("décodage de test")
                .to_rgba8();
            assert_eq!(
                decoded.get_pixel(0, 0)[3],
                128,
                "{extension} a perdu son canal alpha"
            );
        }
    }

    #[test]
    fn gif_encoder_round_trips_and_matches_extension_normalization() {
        let img = RgbaImage::from_pixel(2, 2, image::Rgba([10, 20, 30, 255]));
        for extension in ["gif", "GIF"] {
            assert_eq!(
                ensure_image_extension(PathBuf::from(format!("out.{extension}")), "png"),
                PathBuf::from(format!("out.{extension}"))
            );
            let bytes = encode_rgba_extension(extension, &img, false, [255, 255, 255])
                .expect("encodage GIF de test");
            let decoded = image::load_from_memory(&bytes).expect("décodage GIF de test");
            assert_eq!((decoded.width(), decoded.height()), (2, 2));
            assert_eq!(
                image::guess_format(&bytes).unwrap(),
                image::ImageFormat::Gif
            );
        }
    }

    #[test]
    fn svg_and_toml_extensions_are_forced() {
        assert_eq!(
            ensure_svg_extension(PathBuf::from("out.png")),
            PathBuf::from("out.svg")
        );
        assert_eq!(
            ensure_toml_extension(PathBuf::from("preset.json")),
            PathBuf::from("preset.toml")
        );
    }

    #[test]
    fn alpha_capable_formats_detected() {
        assert!(extension_preserves_alpha(Path::new("a.PNG")));
        assert!(extension_preserves_alpha(Path::new("a.webp")));
        assert!(!extension_preserves_alpha(Path::new("a.jpg")));
        assert!(!extension_preserves_alpha(Path::new("a.bmp")));
    }

    #[test]
    fn flatten_composites_on_background() {
        let img = RgbaImage::from_pixel(1, 1, image::Rgba([255, 0, 0, 128]));
        let flat = flatten_rgba_on_bg(&img, [255, 255, 255]);
        // Red at 50% on white → light pink, never truncated downwards.
        assert_eq!(flat.get_pixel(0, 0)[0], 255);
        assert!(flat.get_pixel(0, 0)[1] >= 127);
    }

    /// The parallel raw-buffer conversions must match the per-pixel formulas
    /// bit for bit, and the two alpha predicates must stay in sync.
    #[test]
    fn raw_image_conversions_match_the_per_pixel_reference() {
        use image::{Rgb, Rgba};

        let rgba = RgbaImage::from_fn(53, 31, |x, y| {
            Rgba([
                (x * 7 + y * 3) as u8,
                (y * 11 + x) as u8,
                ((x ^ y) * 5) as u8,
                ((x * 13 + y * 17) % 256) as u8,
            ])
        });
        let bg = [19u8, 140, 233];
        let reference_flat = RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
            let p = rgba.get_pixel(x, y);
            let a = p[3] as f32 / 255.0;
            let inv = 1.0 - a;
            Rgb([
                (p[0] as f32 * a + bg[0] as f32 * inv).round() as u8,
                (p[1] as f32 * a + bg[1] as f32 * inv).round() as u8,
                (p[2] as f32 * a + bg[2] as f32 * inv).round() as u8,
            ])
        });
        assert_eq!(
            flatten_rgba_on_bg(&rgba, bg).as_raw(),
            reference_flat.as_raw()
        );

        let reference_rgb = RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
            let p = rgba.get_pixel(x, y);
            Rgb([p[0], p[1], p[2]])
        });
        assert_eq!(rgba_to_rgb(&rgba).as_raw(), reference_rgb.as_raw());

        let reference_rgba =
            RgbaImage::from_fn(reference_rgb.width(), reference_rgb.height(), |x, y| {
                let p = reference_rgb.get_pixel(x, y);
                Rgba([p[0], p[1], p[2], 255])
            });
        assert_eq!(
            rgb_to_rgba_opaque(&reference_rgb).as_raw(),
            reference_rgba.as_raw()
        );

        for extension in [
            "png", "PNG", "webp", "WEBP", "tif", "TIFF", "avif", "jpg", "jpeg", "bmp", "gif", "",
        ] {
            let path = std::path::PathBuf::from(format!("out.{extension}"));
            assert_eq!(
                extension_preserves_alpha(&path),
                format_preserves_alpha(extension),
                "{extension}"
            );
        }
    }

    #[test]
    fn preset_round_trip() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "pointimg-preset-test-{}-{}.toml",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let params = FilterParams {
            algorithm: Algorithm::Grid,
            cols: 42,
            ..FilterParams::default()
        };
        save_preset(&path, &params).unwrap();
        let loaded = load_preset(&path).unwrap();
        assert_eq!(loaded.algorithm, Algorithm::Grid);
        assert_eq!(loaded.cols, 42);
        let _ = std::fs::remove_file(path);
    }

    /// The checker alternates over a period of two cells, and the composite
    /// follows the alpha: opaque = the pixel, transparent = the gray of the
    /// cell.
    #[test]
    fn le_damier_alterne_et_suit_lalpha() {
        // Along the same row, the background color changes from one cell to
        // the next.
        // The first cell is dark, the second light (the constants are named
        // after their brightness, not after their position).
        assert_eq!(checker_shade(0, 0), CHECKER_DARK);
        assert_eq!(checker_shade(CHECKER_SIZE, 0), CHECKER_LIGHT);
        assert_eq!(checker_shade(0, 0), checker_shade(2 * CHECKER_SIZE, 0));
        // And along a column too: the formula combines both axes.
        assert_eq!(
            checker_shade(0, 0),
            checker_shade(CHECKER_SIZE, CHECKER_SIZE)
        );
        assert_eq!(
            checker_shade(CHECKER_SIZE, 0),
            checker_shade(0, CHECKER_SIZE)
        );

        // Opaque: the pixel itself, the checker does not show through.
        assert_eq!(
            composite_on_checker([10, 200, 30, 255], 0, 0),
            [10, 200, 30],
            "un pixel opaque ne dépend pas du damier"
        );
        // Transparent: exactly the gray of the cell.
        assert_eq!(composite_on_checker([9, 9, 9, 0], 0, 0).len(), 3);
        assert_eq!(
            composite_on_checker([9, 9, 9, 0], CHECKER_SIZE, 0),
            [
                CHECKER_LIGHT as u8,
                CHECKER_LIGHT as u8,
                CHECKER_LIGHT as u8
            ]
        );
        // Semi-transparent: between the two, whatever the channel.
        let demi = composite_on_checker([0, 0, 0, 128], 0, 0);
        assert!(
            demi[0] > 0 && demi[0] < CHECKER_DARK as u8,
            "un pixel à moitié opaque doit tomber entre le noir et le gris clair, pas à {}",
            demi[0]
        );
        // The three channels undergo the same treatment.
        assert_eq!(demi[0], demi[1]);
        assert_eq!(demi[1], demi[2]);
    }

    /// The derived export name gives the same thing with or without a source
    /// file, and falls back cleanly when there is none.
    #[test]
    fn le_nom_derive_suit_le_repli() {
        use std::path::Path;
        assert_eq!(
            derived_export_name(Some(Path::new("/photos/vacances.jpg")), "png"),
            "vacances-pointimg.png"
        );
        assert_eq!(derived_export_name(None, "svg"), "pointimg.svg");
        // A file name without extension: the stem is enough.
        assert_eq!(
            derived_export_name(Some(Path::new("/tmp/photo")), "png"),
            "photo-pointimg.png"
        );
    }

    /// A readable folder with no known image is not "unreadable": the
    /// two messages are distinct, and the two interfaces display them as is.
    #[test]
    fn un_dossier_vide_se_distingue_dun_dossier_illisible() {
        let dir = std::env::temp_dir().join(format!(
            "pointimg-folder-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("notes.txt"), b"pas une image").unwrap();

        let e = collect_folder_images(&dir).unwrap_err();
        assert_eq!(
            e,
            FolderError::Empty(dir.clone()),
            "du texte n'est pas une image"
        );
        let expected = gettext("Aucune image dans {}").replace("{}", &dir.display().to_string());
        assert_eq!(
            e.to_string(),
            expected,
            "le message doit expliquer le vide, pas l'illisibilité"
        );

        assert!(collect_folder_images(&dir.join("inexistant")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Downsampling respects the requested scale, and does not move
    /// when the scale does not reduce anything.
    #[test]
    fn le_sous_echantillonnage_respecte_lechelle() {
        let img = RgbImage::new(200, 100);
        assert_eq!(downsample(&img, 1.0).dimensions(), (200, 100));
        assert_eq!(downsample(&img, 2.0).dimensions(), (200, 100));
        let reduit = downsample(&img, 0.5);
        assert_eq!(reduit.dimensions(), (100, 50));
        // Never a zero dimension, even at an absurd scale.
        assert_eq!(downsample(&img, 0.0001).dimensions(), (1, 1));
    }

    /// The three atomic writes share the same cleanup: a temporary
    /// must never survive a failure, and the replacement must have happened.
    #[test]
    fn les_ecritures_atomiques_nettoyent_leur_temporaire() {
        let dir = std::env::temp_dir().join(format!(
            "pointimg-atomic-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cible = dir.join("texte.txt");

        atomic_text_write(&cible, "bonjour").expect("écriture");
        assert_eq!(std::fs::read_to_string(&cible).unwrap(), "bonjour");
        assert_eq!(
            std::fs::read_dir(&dir).unwrap().count(),
            1,
            "le temporaire a disparu après le remplacement"
        );

        // Overwriting: the replacement must have happened, not only the
        // creation.
        atomic_text_write(&cible, "au revoir").expect("réécriture");
        assert_eq!(std::fs::read_to_string(&cible).unwrap(), "au revoir");

        // Write failure after a partial write: the exact temporary must go,
        // and the previous destination must remain untouched.
        let vide = dir.join("vide.bin");
        let tmp = dir.join("ecriture-ratee.tmp");
        let echec: image::ImageResult<()> = atomic_write_at(
            &vide,
            &tmp,
            |_, file| {
                file.write_all(b"partiel")
                    .map_err(image::ImageError::IoError)?;
                Err(image::ImageError::IoError(std::io::Error::other("refusé")))
            },
            image::ImageError::IoError,
        );
        assert!(echec.is_err());
        assert!(!tmp.exists(), "le temporaire partiel doit être supprimé");
        assert!(!vide.exists(), "une écriture échouée ne crée pas la cible");
        assert_eq!(
            std::fs::read_dir(&dir).unwrap().count(),
            1,
            "un temporaire d'un échec doit être supprimé"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn atomic_text_write_preserve_les_permissions_0600() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let cible = dir.path().join("prive.txt");
        std::fs::write(&cible, "avant").unwrap();
        std::fs::set_permissions(&cible, std::fs::Permissions::from_mode(0o600)).unwrap();

        atomic_text_write(&cible, "après").expect("réécriture");

        assert_eq!(std::fs::read_to_string(&cible).unwrap(), "après");
        assert_eq!(
            std::fs::metadata(&cible).unwrap().permissions().mode() & 0o777,
            0o600,
            "le remplacement ne doit pas élargir les permissions"
        );
    }

    #[cfg(unix)]
    #[test]
    fn atomic_text_write_cree_un_nouveau_fichier_en_0600() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let cible = dir.path().join("nouveau.txt");

        atomic_text_write(&cible, "contenu").expect("écriture");

        assert_eq!(
            std::fs::metadata(&cible).unwrap().permissions().mode() & 0o777,
            0o600,
            "un nouveau fichier doit rester privé"
        );
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_refuse_un_symlink_temporaire_preplante() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let cible = dir.path().join("texte.txt");
        let victime = dir.path().join("victime.txt");
        let tmp = dir.path().join(".texte.txt.pointimg.tmp.txt");
        std::fs::write(&victime, "secret").unwrap();
        symlink(&victime, &tmp).unwrap();
        let mut callback_called = false;

        let result: std::io::Result<()> = atomic_write_at(
            &cible,
            &tmp,
            |temporary, _| {
                callback_called = true;
                // Mimic an encoder reopening its path: a pre-planted link must
                // never reach this callback, let alone be followed by it.
                std::fs::write(temporary, "attaque")?;
                Ok(())
            },
            |error| error,
        );

        assert_eq!(
            result.unwrap_err().kind(),
            std::io::ErrorKind::AlreadyExists
        );
        assert!(!callback_called, "un temporaire existant doit être refusé");
        assert_eq!(std::fs::read_to_string(&victime).unwrap(), "secret");
        assert!(
            std::fs::symlink_metadata(&tmp)
                .unwrap()
                .file_type()
                .is_symlink(),
            "un échec de création ne doit pas supprimer le lien préexistant"
        );
        assert!(!cible.exists(), "la cible ne doit pas être remplacée");
    }

    /// An export path may point into a folder that does not exist yet: the
    /// shared atomic helper creates the parents for the CLI and both GUIs.
    #[test]
    fn ecriture_atomique_cree_les_dossiers_parents() {
        let dir = std::env::temp_dir().join(format!(
            "pointimg-parents-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let cible = dir.join("a/b/c.txt");
        atomic_text_write(&cible, "contenu").expect("écriture dans un dossier inexistant");
        assert_eq!(std::fs::read_to_string(&cible).unwrap(), "contenu");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
