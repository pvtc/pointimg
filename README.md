# pointimg

[![Release](https://github.com/pvtc/pointimg/actions/workflows/release.yml/badge.svg)](https://github.com/pvtc/pointimg/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-2024-orange.svg)](https://www.rust-lang.org)
[![MSRV 1.100](https://img.shields.io/badge/MSRV-1.100-blue.svg)](https://www.rust-lang.org)

A pointillist filter that transforms images into compositions of colored dots of varying sizes. Each dot takes the average color of its zone and its radius is modulated by local luminance and variance.

## Features

- **5 algorithms**: Grid, K-means, Voronoi (weighted Lloyd), Adaptive Quadtree, Halftone (CMYK rosette / dominant colors)
- **4 dot shapes**: Circle, Square, Ellipse (aspect + rotation), Regular Polygon (3-12 sides)
- **Density map**: automatic redistribution of dots based on local detail
- **Export PNG and SVG** vector
- **Two interactive GUIs**: egui/wgpu (default) and GTK4/libadwaita, with progressive preview and drag & drop
- **CLI** with all parameters accessible
- **Reduced palette** option (color quantization)
- **Customizable background**: white, black, any color `#rrggbb`, or `transparent` (RGBA output)
- **Gamma correction** option: averages are computed in linear color space; CMYK halftone keeps an `f32` path while other algorithms remain RGB8
- **Anti-aliased rendering**: 4×4 supersampled dots (no staircase edges)
- **Batch processing**: glob/directory input, per-file output pattern (`{n}`, `{stem}`, `{name}`)
- **Fast preview**: downscale source before pipeline via `--preview WxH`
- **Presets**: load/save versioned `FilterParams` as TOML (legacy flat presets remain readable)
- **Four dithering algorithms** on the quantized palette: Floyd-Steinberg, Riemersma (long tail, fewer worms) and ordered Bayer 4×4 / 8×8 screens for the pixel-art look — `--dithering [MODE]`
- **Halftone screen angle**: rotate the Grid lattice via `--grid-angle`
- **CMYK rosette** & **N-colors dominant** halftone (`--halftone cmyk|dominant-N`) — true ink-over-ink multiply compositing, AM rotating-screen or FM stochastic-blue-noise screening
- **Output formats**: PNG/JPEG/BMP/TIFF/WebP/GIF by default; AVIF via `--features avif`
- **SVG export**: true vector dots; halftone inks use `mix-blend-mode: multiply`. Dithering is a raster pass and is not reproduced in SVG (a warning is emitted)
- **Color profiles**: `--input-profile` accepts `auto` (embedded profile, otherwise sRGB), `srgb`, `display-p3` and `.icc` paths. `--output-profile` accepts only `srgb` (default), `auto` (no profile embedded) or a path to an `.icc` file — there is no `display-p3` keyword for output (use an explicit `.icc` file). It is rejected for SVG exports and for an explicit ICC profile in BMP/GIF/AVIF, which the current encoder cannot tag
- **Optional GPU density pass**: build with `--features gpu`, enable with
  `POINTIMG_GPU=1`; CPU/SAT fallback remains automatic

## Examples

| Source                                                                                       | Result (Voronoi, 1200 points)                 |
| -------------------------------------------------------------------------------------------- | --------------------------------------------- |
| [`pexels-kofishelbyfotos-38152015.jpg`](assets/examples/pexels-kofishelbyfotos-38152015.jpg) | ![Voronoi result](assets/examples/result.png) |

Sample test images: [`kilauea25_0.jpeg`](assets/examples/kilauea25_0.jpeg),
[`pexels-kofishelbyfotos-38152015.jpg`](assets/examples/pexels-kofishelbyfotos-38152015.jpg),
[`pexels-ruyan-ayten-153760-4190725.jpg`](assets/examples/pexels-ruyan-ayten-153760-4190725.jpg).

## Installation

### Pre-built binaries

Download binaries from the [Releases](https://github.com/pvtc/pointimg/releases) page for your platform:
- Linux x86_64 (CLI and both GUIs), Linux ARM64 (CLI; the GUIs can be built from source)
- macOS (Intel, Apple Silicon, Universal; egui GUI and CLI)
- Windows (x86_64; egui GUI and CLI)

On Linux, the GTK4 front-end also has a Flatpak manifest
(`packaging/flatpak/`), which is the portable option when the distribution does
not ship GTK 4.14+ / libadwaita 1.5+.

### Build from source

```bash
cargo build --release
```

The default build produces the library and the CLI. The available binaries are:
- `pointimg` -- CLI tool (default build)
- `pointimg-gui` -- GUI application (egui/wgpu, requires Vulkan or OpenGL; `--features gui`)
- `pointimg-gtk` -- GUI application (GTK4/libadwaita; `--features gtk`)

To build the egui GUI (no GTK dependency):

```bash
cargo build --release --features gui --bin pointimg-gui
```

To build the GTK4 GUI (requires GTK 4.14+ and libadwaita 1.5+ development packages):

```bash
cargo build --release --no-default-features --features gtk --bin pointimg-gtk
```

`cargo install pointimg` installs the CLI only; add `--features gui` for the
egui front-end. The library likewise pulls no GUI dependency unless the `gui`
or `gtk` feature is enabled.

## CLI Usage

```bash
# Voronoi, 1500 points, white background
pointimg -i photo.jpg -o result.png --algorithm voronoi --num-points 1500

# Use an input color profile (embedded profiles are detected automatically)
pointimg -i photo-p3.jpg -o result.png --input-profile display-p3

# Convert to and embed an output ICC profile
pointimg -i photo.jpg -o result.png --output-profile display-p3.icc

# Grid, black background
pointimg -i photo.jpg -o result.png --algorithm grid --cols 60 --bg black

# Grid with an explicit gap between the dots (0 = touching, 0.9 = tiny)
pointimg -i photo.jpg -o result.png --algorithm grid --cols 60 --grid-gap 0.5

# Custom hex background
pointimg -i photo.jpg -o result.png --bg "#1a1a2e"

# Square shape
pointimg -i photo.jpg -o result.png --shape square

# Hexagons
pointimg -i photo.jpg -o result.png --shape polygon --polygon-sides 6

# SVG export
pointimg -i photo.jpg --svg --algorithm voronoi --num-points 2000

# Transparent background (RGBA output, alpha 0 between dots)
pointimg -i photo.jpg -o result.png --bg transparent

# Gamma correction (perceptual averages)
pointimg -i photo.jpg -o result.png --gamma

# Batch processing (glob or directory) + per-file pattern
pointimg -i "photos/*.jpg" -o "out/{stem}_{n}.png" --algorithm grid --cols 50

# Fast preview (downscale source first)
pointimg -i big.jpg -o preview.png --preview 300x300

# Palette + Floyd-Steinberg dithering (--dithering alone)
pointimg -i photo.jpg -o result.png --palette 8 --dithering

# Palette + ordered Bayer screen (pixel-art look)
pointimg -i photo.jpg -o result.png --palette 2 --dithering bayer8

# Halftone screen angle (Grid)
pointimg -i photo.jpg -o result.png --algorithm grid --cols 60 --grid-angle 30

# Save / recall presets as TOML
pointimg --save-preset out.toml --algorithm voronoi --num-points 1500 --gamma
pointimg --preset out.toml -i photo.jpg -o result.png

# WebP out-of-the-box ; AVIF requires `cargo build --features avif`
pointimg -i photo.jpg -o result.webp

# CMYK rosette halftone (true ink multiply, 4 channels at 15°/75°/0°/45°)
pointimg -i photo.jpg -o rosette.png --halftone cmyk --halftone-freq 60

# Halftone using the N most dominant colors (instead of CMYK)
pointimg -i photo.jpg -o dominants.png --halftone dominant-6 --halftone-freq 80

# Stochastic FM screening (blue-noise density) instead of AM rotated grid
pointimg -i photo.jpg -o stochastic.png --halftone cmyk --screening fm
```

Run `pointimg --help` for the complete list of options.

### Resource limits and parameter scope

For safety, images are limited to 8,388,608 pixels and 65,535 pixels per side.
The pipeline also rejects invalid or non-finite values before processing: up to
100,000 points (50,000 for K-means/Voronoi), 8,192 grid columns, 100 iterations,
and a palette of 2 to 256 colors. `num_points`, `iterations`, `variance_sensitivity`, and `max_boost` are
used by K-means/Voronoi/Quadtree; `cols`, `grid-angle` and `grid-gap` are
Grid-only (`grid-gap` sets the empty fraction of a cell, from 0 = touching dots
to 0.9; default 0.2). Grid dot radii are capped by that spacing, but the boost
and radius settings still change dots below the cap. The halftone frequency
and halftone radii apply only to
the halftone algorithm. In the GUIs, settings that cannot affect the selected
algorithm stay visible but are greyed out.

Images exceeding 8,388,608 pixels or 65,535 pixels per side are automatically
downscaled while preserving aspect ratio, with a warning in the GUI and CLI
logs. The estimated working memory is shown in the GUI.

Presets written by current versions contain `preset_version = 1` and a nested
`[params]` table. Presets written by older versions with parameters at the TOML
root remain supported. Unknown future versions are rejected explicitly rather
than being interpreted with potentially different defaults.

## GUI Usage

Both front-ends (egui and GTK4) offer the same capabilities:

- **Actions always visible**: open, folder, presets, recalculate, undo/redo,
  export, copy — nothing important is buried below the fold any more.
- **Before/after comparison**: the default view draws the source and the result
  in the same image, separated by a draggable handle (double-click to recenter).
- **Fast preview**: settings are computed on a half- or quarter-size image by
  default, then a full-resolution pass runs as soon as you stop tweaking. The
  displayed render is flagged as stale until the final one is ready, and export
  stays disabled until then.
- **Built-in presets**: a list of validated starting points (classic
  pointillism, fine stippling, flat graphic colors, CMYK rosette, FM screen,
  moiré, mosaic, dots, transparent overlays) on top of TOML files. Each one has a
  **thumbnail rendered from it**, so presets are chosen by their result rather
  than by their name — the images live in `assets/presets/` and are regenerated
  with `cargo run --example preset_thumbnails`. Without them both front-ends
  fall back to a plain list of names.
- **Measured export size**: the status bar reports the real weight of every
  format (obtained by encoding the render, not estimated) and the gain over the
  source file — `source 3.8 MB · PNG −63 %`.
- **Typed values**: every setting can be typed, with the ranges the engine
  actually accepts (up to 100,000 points, 8,192 columns, 256 palette colors), and
  the wide ones also have a slider (point count, radii — including a “min / max”
  pair adjustable in one gesture, on a logarithmic or square-root scale depending
  on the range).
- **Folder navigation**: open a folder, then use `←`/`→` to move between images.
- **Window title and status bar** naming the file, its dimensions and the
  compute state; errors surface as notifications that last long enough to be
  read, rather than a status line overwritten by the next frame.
- **Open from the command line or the file manager**: `pointimg-gtk photo.jpg`
  opens that image, a directory starts folder navigation. Desktop entries are
  in `packaging/`.
- **Recent images**: the GTK front-end lists them from `GtkRecentManager`, the
  same list every GNOME application shows; egui keeps its own.
- **A resizable settings panel**: fold it below 900 px (GTK) and bring it back
  from the header. On egui the four sections fold individually and stay folded
  across launches.
- **Interface comfort** (egui): 85–160 % scale and automatic, light or dark
  theme from the settings panel — both settings are remembered across launches;
  below 640 px the side-by-side view stacks automatically.

### egui (default)

```bash
pointimg-gui
```

The settings panel is four collapsible sections, and `Ctrl+K` opens a command
palette listing every action with its shortcut.

### GTK4 / libadwaita (optional)

```bash
cargo run --no-default-features --features gtk --bin pointimg-gtk
```

The GTK front-end is built on `adw::PreferencesPage`: one row per setting,
always-visible groups, actions in the header bar, `adw::Toast` notifications
and a shortcuts window (`Ctrl+?`). The application menu hangs off a hamburger
button; the panel folds over the preview below 900 px.

### Keyboard shortcuts

| Shortcut              | Action                                |
| --------------------- | ------------------------------------- |
| `Ctrl+O`              | Open an image                         |
| `Ctrl+Shift+O`        | Open a folder of images               |
| `←` / `→`             | Previous / next image of the folder   |
| `Ctrl+S`              | Export the image                      |
| `Ctrl+Shift+S`        | Export as SVG                         |
| `Ctrl+E`              | Export next to the source (no dialog) |
| `Ctrl+C`              | Copy the image to the clipboard       |
| `Ctrl+P`              | Next preset                           |
| `Alt+Up` / `Alt+Down` | Previous / next preset (GTK4)         |
| `Ctrl+Z` / `Ctrl+Y`   | Undo / Redo                           |
| `Ctrl+R`              | Reset all settings                    |
| `Space`               | Recalculate (at full resolution)      |
| `Escape`              | Cancel the running compute (GTK4)     |
| `Tab` / `Shift+Tab`   | Next / previous view                  |
| `+` / `-`             | Zoom in / out                         |
| `0` / `1`             | Fit to window / 100 %                 |
| `Ctrl+K`              | Command palette (egui)                |
| `Ctrl+wheel`          | Zoom (GTK4)                           |
| `F11`                 | Fullscreen (GTK4)                     |
| `Ctrl+?`              | Shortcuts window (GTK4)               |

Images exceeding 8,388,608 pixels or 65,535 pixels per side are automatically
downscaled while preserving aspect ratio, with a warning in the GUI and CLI
logs. The estimated working memory is shown in the status bar and is explicitly
flagged above 1.5 GB. The CLI additionally offers `--preview WxH` for faster
non-GUI processing.

## Tests

```bash
cargo test --features gui,gpu,avif   # suite complète (GUI + GPU + AVIF)
cargo test                           # CLI + bibliothèque, sans dépendances GUI
cargo clippy --features gui,gpu,avif --all-targets -- -D warnings
cargo bench                          # criterion benchmarks (benches/filter.rs)

# Métadonnées livrées
desktop-file-validate packaging/*.desktop
appstreamcli validate --no-net packaging/*.metainfo.xml
flatpak-builder --show-manifest packaging/flatpak/io.github.pvtc.pointimg-gtk.yml > /dev/null
```

> La feature `gtk` est exclue : elle exige GTK4/libadwaita installés. Pour la
> tester : `cargo test --no-default-features --features gtk`.

## Debugging

Enable debug logging with the `RUST_LOG` environment variable:

```bash
RUST_LOG=debug cargo run --release -- -i photo.jpg -o result.png
```

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed technical documentation.

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
