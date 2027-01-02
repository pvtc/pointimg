//! Color-profile aware image loading.
//!
//! The filter works in sRGB, but input files may carry an ICC profile. This
//! module converts tagged RGB/RGBA and grayscale input to sRGB before alpha
//! compositing.

use anyhow::{Context, Result, anyhow};
use image::{
    DynamicImage, GenericImageView, ImageBuffer, ImageDecoder, ImageReader, Limits, Luma, LumaA,
    Pixel, Primitive,
};
#[cfg(test)]
use image::{RgbImage, RgbaImage};
use moxcms::{ColorProfile, DataColorSpace, Layout, TransformOptions};
use std::borrow::Cow;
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
    // A real conversion only happens when an embedded profile is trusted
    // (`auto`) or when a non-sRGB source profile is requested. With `auto` and
    // no embedded profile, or an explicit `srgb`, the image is already in the
    // target space: skip the identity ICC transform (and its f32 buffers).
    let spec = profile_spec.to_ascii_lowercase();
    let uses_non_srgb = !matches!(spec.as_str(), "auto" | "srgb");
    let was_converted = uses_non_srgb || (spec == "auto" && embedded.is_some());
    if !was_converted {
        // Keep the RGB8/RGBA8 shape the transform path returns, without
        // paying for the identity ICC pass. 8-bit Luma(Gray) inputs only need
        // the trivial channel expansion; deeper pixel formats still go through
        // the historical transform so their 16-bit scaling is unchanged.
        let image = match image {
            DynamicImage::ImageRgb8(_) | DynamicImage::ImageRgba8(_) => image,
            DynamicImage::ImageLuma8(_) => DynamicImage::ImageRgb8(image.to_rgb8()),
            DynamicImage::ImageLumaA8(_) => DynamicImage::ImageRgba8(image.to_rgba8()),
            other => {
                let profile = profile_from_spec("srgb", None)?;
                convert_to_srgb(other, &profile)?
            }
        };
        return Ok((image, false, was_resized));
    }
    let profile = profile_from_spec(profile_spec, embedded.as_deref())?;
    convert_to_srgb(image, &profile).map(|image| (image, true, was_resized))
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
    let has_alpha = image.color().has_alpha();
    let source_layout = match &image {
        DynamicImage::ImageLuma8(_) | DynamicImage::ImageLuma16(_) => Layout::Gray,
        DynamicImage::ImageLumaA8(_) | DynamicImage::ImageLumaA16(_) => Layout::GrayAlpha,
        DynamicImage::ImageRgba8(_)
        | DynamicImage::ImageRgba16(_)
        | DynamicImage::ImageRgba32F(_) => Layout::Rgba,
        _ => Layout::Rgb,
    };
    // Untagged grayscale files still resolve to the RGB sRGB profile. moxcms
    // validates the profile color space against the layout, so give it the
    // equivalent gray matrix-shaper profile instead of expanding the pixels.
    let source_profile = profile_for_layout(source_profile, source_layout);
    let destination_layout = if destination_profile.color_space == DataColorSpace::Gray {
        if has_alpha {
            Layout::GrayAlpha
        } else {
            Layout::Gray
        }
    } else if has_alpha {
        Layout::Rgba
    } else {
        Layout::Rgb
    };

    let (width, height) = image.dimensions();
    let bytes = match image {
        DynamicImage::ImageLuma8(source) => transform_buffer(
            &source,
            &source_profile,
            destination_profile,
            COLOR_CHUNK_PIXELS,
            Layout::Gray,
            destination_layout,
        )?,
        DynamicImage::ImageLumaA8(source) => transform_buffer(
            &source,
            &source_profile,
            destination_profile,
            COLOR_CHUNK_PIXELS,
            Layout::GrayAlpha,
            destination_layout,
        )?,
        DynamicImage::ImageLuma16(source) => transform_buffer(
            &source,
            &source_profile,
            destination_profile,
            COLOR_CHUNK_PIXELS,
            Layout::Gray,
            destination_layout,
        )?,
        DynamicImage::ImageLumaA16(source) => transform_buffer(
            &source,
            &source_profile,
            destination_profile,
            COLOR_CHUNK_PIXELS,
            Layout::GrayAlpha,
            destination_layout,
        )?,
        DynamicImage::ImageRgb8(source) => transform_buffer(
            &source,
            &source_profile,
            destination_profile,
            COLOR_CHUNK_PIXELS,
            Layout::Rgb,
            destination_layout,
        )?,
        DynamicImage::ImageRgba8(source) => transform_buffer(
            &source,
            &source_profile,
            destination_profile,
            COLOR_CHUNK_PIXELS,
            Layout::Rgba,
            destination_layout,
        )?,
        DynamicImage::ImageRgb16(source) => transform_buffer(
            &source,
            &source_profile,
            destination_profile,
            COLOR_CHUNK_PIXELS,
            Layout::Rgb,
            destination_layout,
        )?,
        DynamicImage::ImageRgba16(source) => transform_buffer(
            &source,
            &source_profile,
            destination_profile,
            COLOR_CHUNK_PIXELS,
            Layout::Rgba,
            destination_layout,
        )?,
        _ => {
            let source = if has_alpha {
                DynamicImage::ImageRgba8(image.to_rgba8())
            } else {
                DynamicImage::ImageRgb8(image.to_rgb8())
            };
            return convert_image(source, &source_profile, destination_profile);
        }
    };
    dynamic_image_from_raw(width, height, bytes, destination_layout)
}

/// Adapts an RGB profile used for an untagged grayscale image to the gray
/// matrix-shaper equivalent expected by moxcms. A real Gray ICC profile is
/// left untouched.
fn profile_for_layout<'a>(profile: &'a ColorProfile, layout: Layout) -> Cow<'a, ColorProfile> {
    if matches!(layout, Layout::Gray | Layout::GrayAlpha)
        && profile.color_space == DataColorSpace::Rgb
    {
        let mut gray = profile.clone();
        gray.color_space = DataColorSpace::Gray;
        gray.gray_trc = profile.red_trc.clone();
        gray.red_trc = None;
        gray.green_trc = None;
        gray.blue_trc = None;
        Cow::Owned(gray)
    } else {
        Cow::Borrowed(profile)
    }
}

fn dynamic_image_from_raw(
    width: u32,
    height: u32,
    bytes: Vec<u8>,
    layout: Layout,
) -> Result<DynamicImage> {
    match layout {
        Layout::Rgb => Ok(DynamicImage::ImageRgb8(image_from_raw(
            width, height, bytes,
        )?)),
        Layout::Rgba => Ok(DynamicImage::ImageRgba8(image_from_raw(
            width, height, bytes,
        )?)),
        Layout::Gray => {
            let gray: ImageBuffer<Luma<u8>, Vec<u8>> = image_from_raw(width, height, bytes)?;
            Ok(DynamicImage::ImageRgb8(
                DynamicImage::ImageLuma8(gray).to_rgb8(),
            ))
        }
        Layout::GrayAlpha => {
            let gray: ImageBuffer<LumaA<u8>, Vec<u8>> = image_from_raw(width, height, bytes)?;
            Ok(DynamicImage::ImageRgba8(
                DynamicImage::ImageLumaA8(gray).to_rgba8(),
            ))
        }
        _ => unreachable!("unsupported pipeline layout"),
    }
}

/// Pixels handled per ICC transform call. Caps the peak memory of the
/// intermediate `f32` buffers instead of reserving two full-image buffers.
const COLOR_CHUNK_PIXELS: usize = 64 * 1024;

#[cfg(test)]
fn transform_rgb_chunked(
    source: &RgbImage,
    profile: &ColorProfile,
    destination: &ColorProfile,
    chunk_pixels: usize,
) -> Result<RgbImage> {
    let bytes = transform_buffer(
        source,
        profile,
        destination,
        chunk_pixels,
        Layout::Rgb,
        Layout::Rgb,
    )?;
    image_from_raw(source.width(), source.height(), bytes)
}

/// Shared chunked ICC transform. Integer samples are normalized without an
/// intermediate u8 conversion, so 16-bit gray input keeps its precision until
/// the transform result is quantized for the pipeline.
fn transform_buffer<P, T>(
    source: &ImageBuffer<P, Vec<T>>,
    profile: &ColorProfile,
    destination: &ColorProfile,
    chunk_pixels: usize,
    source_layout: Layout,
    destination_layout: Layout,
) -> Result<Vec<u8>>
where
    P: Pixel<Subpixel = T>,
    T: Primitive + Into<f32>,
{
    let transform = profile
        .create_transform_f32(
            source_layout,
            destination,
            destination_layout,
            TransformOptions::default(),
        )
        .map_err(|e| {
            anyhow!(
                crate::frontend::gettext(
                    "Impossible de créer la transformation colorimétrique : {e:?}"
                )
                .replace("{e:?}", &format!("{e:?}"))
            )
        })?;
    let source_channels = source_layout.channels();
    let destination_channels = destination_layout.channels();
    // `saturating_mul`: lets the tests use `usize::MAX` as "all at once"
    // without overflowing; the cap by `source.len()` avoids an absurd vector
    // capacity.
    let chunk_len = chunk_pixels
        .max(1)
        .saturating_mul(source_channels)
        .max(source_channels)
        .min(source.len().max(source_channels));
    let mut input: Vec<f32> = Vec::with_capacity(chunk_len);
    let mut output: Vec<f32> = vec![0.0; chunk_len];
    let mut bytes = Vec::with_capacity(source.len());
    let max_value = T::DEFAULT_MAX_VALUE.into();
    for chunk in source.as_raw().chunks(chunk_len) {
        let len = (chunk.len() / source_channels) * source_channels;
        let output_len = (len / source_channels) * destination_channels;
        input.clear();
        input.extend(
            chunk[..len]
                .iter()
                .map(|&value| (value.into() / max_value).clamp(0.0, 1.0)),
        );
        output.resize(output_len, 0.0);
        transform.transform(&input, &mut output).map_err(|e| {
            anyhow!(
                crate::frontend::gettext("Transformation colorimétrique échouée : {e:?}")
                    .replace("{e:?}", &format!("{e:?}"))
            )
        })?;
        bytes.extend(
            output[..output_len]
                .iter()
                .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8),
        );
    }
    Ok(bytes)
}

fn image_from_raw<P>(width: u32, height: u32, bytes: Vec<u8>) -> Result<ImageBuffer<P, Vec<u8>>>
where
    P: Pixel<Subpixel = u8>,
{
    ImageBuffer::from_raw(width, height, bytes).ok_or_else(|| {
        anyhow!(crate::frontend::gettext(
            "Taille d'image invalide après conversion colorimétrique"
        ))
    })
}

#[cfg(test)]
fn transform_rgba_chunked(
    source: &RgbaImage,
    profile: &ColorProfile,
    destination: &ColorProfile,
    chunk_pixels: usize,
) -> Result<RgbaImage> {
    let bytes = transform_buffer(
        source,
        profile,
        destination,
        chunk_pixels,
        Layout::Rgba,
        Layout::Rgba,
    )?;
    image_from_raw(source.width(), source.height(), bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GenericImageView, Rgb, Rgba};

    #[test]
    fn decode_to_srgb_skips_the_identity_transform_for_srgb_sources() {
        let dir = std::env::temp_dir().join(format!("pointimg-decode-srgb-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("srgb.png");
        let source = RgbImage::from_fn(17, 11, |x, y| {
            Rgb([(x * 13) as u8, (y * 17) as u8, ((x + y) * 7) as u8])
        });
        source.save(&path).unwrap();
        for spec in ["auto", "srgb"] {
            let (decoded, converted, resized) = decode_to_srgb(&path, spec).unwrap();
            assert!(!converted, "{spec} : aucune conversion réelle attendue");
            assert!(!resized);
            assert_eq!(decoded.to_rgb8().as_raw(), source.as_raw(), "{spec}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn decode_to_srgb_expands_gray_sources_to_rgb() {
        let dir = std::env::temp_dir().join(format!("pointimg-decode-gray-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("gray.png");
        image::GrayImage::from_fn(9, 5, |x, y| Luma([((x * 29 + y * 17) % 256) as u8]))
            .save(&path)
            .unwrap();
        let (decoded, converted, resized) = decode_to_srgb(&path, "auto").unwrap();
        assert!(!converted);
        assert!(!resized);
        let DynamicImage::ImageRgb8(rgb) = decoded else {
            panic!("une image grise doit rester élargie en RGB8");
        };
        for (p, pixel) in rgb
            .pixels()
            .zip(image::open(&path).unwrap().to_rgb8().pixels())
        {
            assert_eq!(p, pixel);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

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

    fn gray_icc_profile() -> ColorProfile {
        let bytes = ColorProfile::new_gray_with_gamma(1.0).encode().unwrap();
        let profile = ColorProfile::new_from_slice(&bytes).unwrap();
        assert_eq!(profile.color_space, DataColorSpace::Gray);
        assert!(profile.gray_trc.is_some());
        profile
    }

    fn expected_gray_to_srgb(profile: &ColorProfile, input: &[f32], has_alpha: bool) -> Vec<u8> {
        let source_layout = if has_alpha {
            Layout::GrayAlpha
        } else {
            Layout::Gray
        };
        let destination_layout = if has_alpha { Layout::Rgba } else { Layout::Rgb };
        let transform = profile
            .create_transform_f32(
                source_layout,
                &ColorProfile::new_srgb(),
                destination_layout,
                TransformOptions::default(),
            )
            .unwrap();
        let mut output =
            vec![0.0; input.len() / source_layout.channels() * destination_layout.channels()];
        transform.transform(input, &mut output).unwrap();
        output
            .iter()
            .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect()
    }

    #[test]
    fn gray_icc_converts_8_bit_luma_to_rgb() {
        let profile = gray_icc_profile();
        let values = [0u8, 64, 128, 255];
        let source = image::GrayImage::from_raw(2, 2, values.to_vec()).unwrap();
        let converted = convert_to_srgb(DynamicImage::ImageLuma8(source), &profile).unwrap();

        assert_eq!(converted.dimensions(), (2, 2));
        let DynamicImage::ImageRgb8(rgb) = converted else {
            panic!("une image grise doit rejoindre le pipeline en RGB u8");
        };
        let input: Vec<f32> = values
            .iter()
            .map(|&value| value as f32 / u8::MAX as f32)
            .collect();
        assert_eq!(
            rgb.as_raw().as_slice(),
            expected_gray_to_srgb(&profile, &input, false)
        );
        for pixel in rgb.pixels() {
            assert_eq!(pixel.0[0], pixel.0[1]);
            assert_eq!(pixel.0[1], pixel.0[2]);
        }
    }

    #[test]
    fn gray_icc_converts_16_bit_luma_without_premature_quantization() {
        let profile = gray_icc_profile();
        let values = [0u16, 0x1234, 0x8000, 0xffff];
        let source = ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(2, 2, values.to_vec()).unwrap();
        let converted = convert_to_srgb(DynamicImage::ImageLuma16(source), &profile).unwrap();

        assert_eq!(converted.dimensions(), (2, 2));
        let DynamicImage::ImageRgb8(rgb) = converted else {
            panic!("une image grise 16 bits doit rejoindre le pipeline en RGB u8");
        };
        let input: Vec<f32> = values
            .iter()
            .map(|&value| value as f32 / u16::MAX as f32)
            .collect();
        assert_eq!(
            rgb.as_raw().as_slice(),
            expected_gray_to_srgb(&profile, &input, false)
        );
    }

    #[test]
    fn gray_icc_converts_8_bit_luma_alpha_and_preserves_alpha() {
        let profile = gray_icc_profile();
        let values = [0u8, 0, 64, 128, 128, 255, 255, 32];
        let source = image::GrayAlphaImage::from_raw(2, 2, values.to_vec()).unwrap();
        let converted = convert_to_srgb(DynamicImage::ImageLumaA8(source), &profile).unwrap();

        assert_eq!(converted.dimensions(), (2, 2));
        let DynamicImage::ImageRgba8(rgba) = converted else {
            panic!("une image grise avec alpha doit rejoindre le pipeline en RGBA u8");
        };
        let input: Vec<f32> = values
            .iter()
            .map(|&value| value as f32 / u8::MAX as f32)
            .collect();
        assert_eq!(
            rgba.as_raw().as_slice(),
            expected_gray_to_srgb(&profile, &input, true)
        );
        assert_eq!(
            rgba.pixels().map(|pixel| pixel.0[3]).collect::<Vec<_>>(),
            [0, 128, 255, 32]
        );
    }

    #[test]
    fn gray_icc_converts_16_bit_luma_alpha_and_preserves_alpha() {
        let profile = gray_icc_profile();
        let values = [0u16, 0, 0x1234, 0x8000, 0x8000, 0xffff, 0xffff, 0x1234];
        let source = ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(2, 2, values.to_vec()).unwrap();
        let converted = convert_to_srgb(DynamicImage::ImageLumaA16(source), &profile).unwrap();

        assert_eq!(converted.dimensions(), (2, 2));
        let DynamicImage::ImageRgba8(rgba) = converted else {
            panic!("une image grise 16 bits avec alpha doit rejoindre le pipeline en RGBA u8");
        };
        let input: Vec<f32> = values
            .iter()
            .map(|&value| value as f32 / u16::MAX as f32)
            .collect();
        assert_eq!(
            rgba.as_raw().as_slice(),
            expected_gray_to_srgb(&profile, &input, true)
        );
        assert_eq!(
            rgba.pixels().map(|pixel| pixel.0[3]).collect::<Vec<_>>(),
            [0, 128, 255, 18]
        );
    }

    #[test]
    fn implicit_srgb_profile_is_adapted_for_gray_images() {
        let srgb = ColorProfile::new_srgb();
        let luma8 = image::GrayImage::from_raw(2, 1, vec![32, 224]).unwrap();
        let luma16 =
            ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(2, 1, vec![0x1234, 0xabcd]).unwrap();
        let luma_alpha8 = image::GrayAlphaImage::from_raw(2, 1, vec![32, 17, 224, 201]).unwrap();
        let luma_alpha16 = ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(
            2,
            1,
            vec![0x1234, 0x1111, 0xabcd, 0xeeee],
        )
        .unwrap();

        for (image, has_alpha, expected_alpha) in [
            (DynamicImage::ImageLuma8(luma8), false, None),
            (DynamicImage::ImageLuma16(luma16), false, None),
            (
                DynamicImage::ImageLumaA8(luma_alpha8),
                true,
                Some([17, 201]),
            ),
            (
                DynamicImage::ImageLumaA16(luma_alpha16),
                true,
                Some([17, 238]),
            ),
        ] {
            let converted = convert_to_srgb(image, &srgb).unwrap();
            assert_eq!(converted.dimensions(), (2, 1));
            match converted {
                DynamicImage::ImageRgb8(rgb) => {
                    assert!(!has_alpha);
                    for pixel in rgb.pixels() {
                        assert_eq!(pixel.0[0], pixel.0[1]);
                        assert_eq!(pixel.0[1], pixel.0[2]);
                    }
                }
                DynamicImage::ImageRgba8(rgba) => {
                    assert!(has_alpha);
                    for pixel in rgba.pixels() {
                        assert_eq!(pixel.0[0], pixel.0[1]);
                        assert_eq!(pixel.0[1], pixel.0[2]);
                    }
                    assert_eq!(
                        rgba.pixels().map(|pixel| pixel.0[3]).collect::<Vec<_>>(),
                        expected_alpha.unwrap()
                    );
                }
                other => panic!("type de pipeline inattendu : {other:?}"),
            }
        }
    }

    #[test]
    fn gray_destination_is_expanded_back_to_pipeline_rgb() {
        let profile = gray_icc_profile();
        let source = RgbImage::from_pixel(2, 3, Rgb([128, 128, 128]));
        let converted = convert_from_srgb(DynamicImage::ImageRgb8(source), &profile).unwrap();

        assert_eq!(converted.dimensions(), (2, 3));
        let DynamicImage::ImageRgb8(rgb) = converted else {
            panic!("la sortie Gray doit être développée en RGB u8");
        };
        for pixel in rgb.pixels() {
            assert_eq!(pixel.0[0], pixel.0[1]);
            assert_eq!(pixel.0[1], pixel.0[2]);
        }
    }

    #[test]
    fn chunked_gray_alpha_transform_matches_single_shot() {
        let source = ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(
            19,
            2,
            (0..76).map(|index| (index * 997) as u16).collect(),
        )
        .unwrap();
        let profile = gray_icc_profile();
        let srgb = ColorProfile::new_srgb();
        let chunked =
            transform_buffer(&source, &profile, &srgb, 1, Layout::GrayAlpha, Layout::Rgba).unwrap();
        let single = transform_buffer(
            &source,
            &profile,
            &srgb,
            usize::MAX,
            Layout::GrayAlpha,
            Layout::Rgba,
        )
        .unwrap();
        assert_eq!(chunked, single);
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
