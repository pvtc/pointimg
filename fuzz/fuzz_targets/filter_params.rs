#![no_main]

use libfuzzer_sys::fuzz_target;
use pointimg::filter::{self, Algorithm, FilterParams};

fuzz_target!(|data: &[u8]| {
    if data.len() < 16 {
        return;
    }

    // Derive algorithm from first byte
    let algo_byte = data[0] % 5;
    let algorithm = match algo_byte {
        0 => Algorithm::Grid,
        1 => Algorithm::Kmeans,
        2 => Algorithm::Voronoi,
        3 => Algorithm::Quadtree,
        _ => Algorithm::Halftone,
    };

    // Derive num_points from next 2 bytes (bounded)
    let num_points = ((data[1] as usize) << 8 | data[2] as usize) % 5000 + 1;

    // Derive iterations from next byte (bounded)
    let iterations = data[3] as usize % 20 + 1;

    // Derive cols from next 2 bytes (bounded)
    let cols = ((data[4] as u32) << 8 | data[5] as u32) % 200 + 1;

    // Derive variance_sensitivity from next 2 bytes (0.0 to 1.0)
    let variance_sensitivity = (data[6] as f32 / 255.0).min(1.0);

    // Derive rng_seed from next 8 bytes
    let rng_seed = u64::from_le_bytes(data[7..15].try_into().unwrap());

    let params = FilterParams {
        algorithm,
        num_points,
        iterations,
        cols,
        variance_sensitivity,
        rng_seed: Some(rng_seed),
        ..FilterParams::default()
    };

    // Create a small test image from remaining data
    let img_data = &data[15..];
    if img_data.is_empty() {
        return;
    }
    let w = 8u32;
    let h = 8u32;
    let mut img = image::RgbImage::new(w, h);
    for (i, pixel) in img.as_mut().chunks_exact_mut(3).enumerate() {
        if i * 3 + 2 >= img_data.len() {
            break;
        }
        pixel[0] = img_data[i * 3];
        pixel[1] = img_data[i * 3 + 1];
        pixel[2] = img_data[i * 3 + 2];
    }

    // Exercise the filter pipeline
    let _ = filter::apply(&img, &params);
});
