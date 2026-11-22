//! Color-profile aware image loading.
//!
//! The filter works in sRGB, but input files may carry an ICC profile. This
//! module converts tagged RGB/RGBA input to sRGB before alpha compositing.

use anyhow::{Context, Result, anyhow};
use image::{
    DynamicImage, ImageBuffer, ImageDecoder, ImageReader, Limits, Pixel, Rgb, RgbImage, Rgba,
    RgbaImage,
};
use moxcms::{ColorProfile, Layout, TransformOptions};
use std::path::Path;

/// Decodes an image file and converts it to sRGB space.
///
/// `profile_spec` is one of `auto` (embedded profile, otherwise sRGB), `srgb`,
/// `display-p3` or a path to an `.icc` file. The image is brought down to the
/// pipeline limits before the ICC transform.
///
/// Returns `(image, was_converted, was_resized)`: the two booleans tell whether
/// a colorimetric conversion actually took place and whether the image was
/// resized.
pub fn decode_to_srgb(path: &Path, profile_spec: &str) -> Result<(DynamicImage, bool, bool)> {
    let mut reader = ImageReader::open(path)
        .with_context(|| {
            crate::frontend::gettext("Impossible de lire '{}'")
                .replace("{}", &path.display().to_string())
        })?
        .with_guessed_format()
        .with_context(|| {
            crate::frontend::gettext("Format inconnu pour '{}'")
                .replace("{}", &path.display().to_string())
        })?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(131_072);
    limits.max_image_height = Some(131_072);
    limits.max_alloc = Some(512 * 1024 * 1024);
    reader.limits(limits);
    let mut decoder = reader
        .into_decoder()
        .context(crate::frontend::gettext("Impossible de créer le décodeur"))?;
    let embedded = decoder
        .icc_profile()
        .context(crate::frontend::gettext("Profil ICC invalide"))?;
    let image = DynamicImage::from_decoder(decoder).with_context(|| {
        crate::frontend::gettext("Impossible de décoder '{}'")
            .replace("{}", &path.display().to_string())
    })?;

    // Resize before the f32 ICC transform so oversized inputs cannot create
    // several full-size working buffers at once.
    let (image, was_resized) = crate::filter::resize_to_limits(image);
    let profile = profile_from_spec(profile_spec, embedded.as_deref())?;
    // A real conversion only happens when an embedded profile exists or when a
    // non-sRGB source profile is requested. With the default `auto` and no
    // embedded profile the image is already sRGB: do not report a conversion.
    let spec = profile_spec.to_ascii_lowercase();
    let uses_non_srgb = !matches!(spec.as_str(), "auto" | "srgb");
    let was_converted = embedded.is_some() || uses_non_srgb;
    convert_to_srgb(image, &profile).map(|image| (image, was_converted, was_resized))
}

/// Resolves the output profile. `srgb`/`auto` return `None` (no tagging);
/// otherwise the ICC file is read and returned with the bytes to embed.
pub fn output_profile_from_spec(spec: &str) -> Result<Option<(ColorProfile, Vec<u8>)>> {
    if spec.eq_ignore_ascii_case("srgb") || spec.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let bytes = std::fs::read(spec).with_context(|| {
        crate::frontend::gettext("Impossible de lire le profil ICC de sortie '{}'")
            .replace("{}", spec)
    })?;
    let profile = ColorProfile::new_from_slice(&bytes).map_err(|e| {
        anyhow!(
            crate::frontend::gettext("Profil ICC de sortie invalide '{}' : {e:?}")
                .replace("{}", spec)
                .replace("{e:?}", &format!("{e:?}"))
        )
    })?;
    Ok(Some((profile, bytes)))
}

/// Builds a `ColorProfile` from a specification: `auto` (embedded profile when
/// present), `srgb`, `display-p3` or an `.icc` path.
pub fn profile_from_spec(spec: &str, embedded: Option<&[u8]>) -> Result<ColorProfile> {
    // Only the keywords are case-insensitive. `spec` itself is a path when it
    // is not one of them: lowercasing it would lose the real file name.
    let keyword = spec.to_ascii_lowercase();
    match keyword.as_str() {
        "auto" => match embedded {
            Some(bytes) => ColorProfile::new_from_slice(bytes).map_err(|e| {
                anyhow!(
                    crate::frontend::gettext("Profil ICC embarqué invalide : {e:?}")
                        .replace("{e:?}", &format!("{e:?}"))
                )
            }),
            None => Ok(ColorProfile::new_srgb()),
        },
        "srgb" => Ok(ColorProfile::new_srgb()),
        "display-p3" | "display_p3" | "p3" => Ok(ColorProfile::new_display_p3()),
        _ => {
            let bytes = std::fs::read(spec).with_context(|| {
                crate::frontend::gettext("Impossible de lire le profil ICC '{}'")
                    .replace("{}", spec)
            })?;
            ColorProfile::new_from_slice(&bytes).map_err(|e| {
                anyhow!(
                    crate::frontend::gettext("Profil ICC invalide '{}' : {e:?}")
                        .replace("{}", spec)
                        .replace("{e:?}", &format!("{e:?}"))
                )
            })
        }
    }
}

fn convert_to_srgb(image: DynamicImage, profile: &ColorProfile) -> Result<DynamicImage> {
    let destination = ColorProfile::new_srgb();
    convert_image(image, profile, &destination)
}

/// Converts an image from sRGB space to `profile`.
pub fn convert_from_srgb(image: DynamicImage, profile: &ColorProfile) -> Result<DynamicImage> {
    let source = ColorProfile::new_srgb();
    convert_image(image, &source, profile)
}

fn convert_image(
    image: DynamicImage,
    source_profile: &ColorProfile,
    destination_profile: &ColorProfile,
) -> Result<DynamicImage> {
    if image.color().has_alpha() {
        let source = image.to_rgba8();
        let converted = transform_rgba(&source, source_profile, destination_profile)?;
        Ok(DynamicImage::ImageRgba8(converted))
    } else {
        let source = image.to_rgb8();
        let converted = transform_rgb(&source, source_profile, destination_profile)?;
        Ok(DynamicImage::ImageRgb8(converted))
    }
}

/// Pixels handled per ICC transform call. Caps the peak memory of the
/// intermediate `f32` buffers instead of reserving two full-image buffers
/// (24 bytes/pixel for RGB, 32 for RGBA).
const COLOR_CHUNK_PIXELS: usize = 64 * 1024;

fn transform_rgb(
    source: &RgbImage,
    profile: &ColorProfile,
    destination: &ColorProfile,
) -> Result<RgbImage> {
    transform_rgb_chunked(source, profile, destination, COLOR_CHUNK_PIXELS)
}

fn transform_rgb_chunked(
    source: &RgbImage,
    profile: &ColorProfile,
    destination: &ColorProfile,
    chunk_pixels: usize,
) -> Result<RgbImage> {
    transform_chunked::<Rgb<u8>, 3>(source, profile, destination, chunk_pixels, Layout::Rgb)
}

/// Shared chunked ICC transform: works for any `u8` pixel type with `CHANNELS`
/// interleaved sub-pixels (3 for RGB, 4 for RGBA).
fn transform_chunked<P, const CHANNELS: usize>(
    source: &ImageBuffer<P, Vec<u8>>,
    profile: &ColorProfile,
    destination: &ColorProfile,
    chunk_pixels: usize,
    layout: Layout,
) -> Result<ImageBuffer<P, Vec<u8>>>
where
    P: Pixel<Subpixel = u8>,
{
    let transform = profile
        .create_transform_f32(layout, destination, layout, TransformOptions::default())
        .map_err(|e| {
            anyhow!(
                crate::frontend::gettext(
                    "Impossible de créer la transformation colorimétrique : {e:?}"
                )
                .replace("{e:?}", &format!("{e:?}"))
            )
        })?;
    // `saturating_mul`: lets the tests use `usize::MAX` as "all at once"
    // without overflowing; the cap by `source.len()` avoids an absurd vector
    // capacity.
    let chunk_len = chunk_pixels
        .max(1)
        .saturating_mul(CHANNELS)
        .max(CHANNELS)
        .min(source.len().max(CHANNELS));
    let mut input: Vec<f32> = Vec::with_capacity(chunk_len);
    let mut output: Vec<f32> = vec![0.0; chunk_len];
    let mut bytes = Vec::with_capacity(source.len());
    for chunk in source.as_raw().chunks(chunk_len) {
        let len = (chunk.len() / CHANNELS) * CHANNELS;
        input.clear();
        input.extend(chunk.iter().map(|&value| value as f32 / 255.0));
        output.resize(len, 0.0);
        transform.transform(&input, &mut output).map_err(|e| {
            anyhow!(
                crate::frontend::gettext("Transformation colorimétrique échouée : {e:?}")
                    .replace("{e:?}", &format!("{e:?}"))
            )
        })?;
        bytes.extend(
            output[..len]
                .iter()
                .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8),
        );
    }
    ImageBuffer::from_raw(source.width(), source.height(), bytes).ok_or_else(|| {
        anyhow!(crate::frontend::gettext(
            "Taille d'image invalide après conversion colorimétrique"
        ))
    })
}

fn transform_rgba(
    source: &RgbaImage,
    profile: &ColorProfile,
    destination: &ColorProfile,
) -> Result<RgbaImage> {
    transform_rgba_chunked(source, profile, destination, COLOR_CHUNK_PIXELS)
}

fn transform_rgba_chunked(
    source: &RgbaImage,
    profile: &ColorProfile,
    destination: &ColorProfile,
    chunk_pixels: usize,
) -> Result<RgbaImage> {
    transform_chunked::<Rgba<u8>, 4>(source, profile, destination, chunk_pixels, Layout::Rgba)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::GenericImageView;

    #[test]
    fn srgb_profile_is_accepted() {
        assert!(profile_from_spec("srgb", None).is_ok());
        assert!(profile_from_spec("display-p3", None).is_ok());
        assert!(profile_from_spec("SRGB", None).is_ok());
        assert!(profile_from_spec("Display-P3", None).is_ok());
    }

    #[test]
    fn profile_path_keeps_its_case() {
        // A path is not a keyword: lowercasing it would make a mixed-case file
        // name impossible to open. Only the keyword test is case-insensitive.
        let dir = std::env::temp_dir().join(format!("pointimg-icc-case-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("Profil_Mixte.ICC");
        let bytes = ColorProfile::new_srgb().encode().unwrap();
        std::fs::write(&path, &bytes).unwrap();
        let spec = path.to_str().unwrap().to_string();
        assert!(
            spec.chars().any(|c| c.is_ascii_uppercase()),
            "le chemin doit contenir des majuscules : {spec}"
        );
        let result = profile_from_spec(&spec, None);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
        assert!(
            result.is_ok(),
            "chemin avec majuscules illisible : {result:?}"
        );
    }

    #[test]
    fn srgb_conversion_preserves_dimensions_and_alpha() {
        let image = DynamicImage::ImageRgba8(RgbaImage::from_pixel(2, 3, Rgba([20, 40, 80, 128])));
        let converted = convert_to_srgb(image, &ColorProfile::new_srgb()).unwrap();
        assert_eq!(converted.dimensions(), (2, 3));
        assert!(converted.color().has_alpha());
    }

    #[test]
    fn chunked_rgb_transform_matches_single_shot() {
        let source = RgbImage::from_fn(200, 130, |x, y| {
            Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
        });
        let srgb = ColorProfile::new_srgb();
        let p3 = ColorProfile::new_display_p3();
        // A tiny chunk forces many calls; `usize::MAX` does everything in one
        // go. The two must produce exactly the same bytes.
        let chunked = transform_rgb_chunked(&source, &srgb, &p3, 1).unwrap();
        let single = transform_rgb_chunked(&source, &srgb, &p3, usize::MAX).unwrap();
        assert_eq!(chunked.as_raw(), single.as_raw());
    }

    #[test]
    fn chunked_rgba_transform_matches_single_shot() {
        let source = RgbaImage::from_fn(90, 70, |x, y| {
            Rgba([
                (x % 256) as u8,
                (y % 256) as u8,
                ((x * y) % 256) as u8,
                ((x + y) % 256) as u8,
            ])
        });
        let srgb = ColorProfile::new_srgb();
        let p3 = ColorProfile::new_display_p3();
        let chunked = transform_rgba_chunked(&source, &srgb, &p3, 3).unwrap();
        let single = transform_rgba_chunked(&source, &srgb, &p3, usize::MAX).unwrap();
        assert_eq!(chunked.as_raw(), single.as_raw());
    }
}
