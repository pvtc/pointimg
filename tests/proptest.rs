//! Property-based tests for pointimg invariants.
//!
//! These tests use `proptest` to verify that the filter maintains its
//! correctness properties across a wide range of random inputs.

use image::RgbImage;
use pointimg::filter::{self, Algorithm, FilterParams};
use proptest::prelude::*;

/// Generate a random RGB image of given dimensions.
fn arbitrary_image(w: u32, h: u32) -> impl Strategy<Value = RgbImage> {
    prop::collection::vec(
        prop::array::uniform3(0u8..=255),
        (w * h) as usize,
    )
    .prop_map(move |pixels| {
        RgbImage::from_raw(w, h, pixels.into_iter().flatten().collect()).unwrap()
    })
}

/// Crop an image to the given dimensions (top-left corner).
fn crop_image(img: &RgbImage, w: u32, h: u32) -> RgbImage {
    let (iw, ih) = img.dimensions();
    let w = w.min(iw);
    let h = h.min(ih);
    RgbImage::from_fn(w, h, |x, y| *img.get_pixel(x, y))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(30))]

    #[test]
    fn test_output_dimensions_match_input(
        (w, h) in (16u32..=128u32, 16u32..=128u32),
        img in arbitrary_image(128, 128),
        algorithm in prop::sample::select(vec![
            Algorithm::Grid,
            Algorithm::Kmeans,
            Algorithm::Voronoi,
            Algorithm::Quadtree,
        ]),
    ) {
        let cropped = crop_image(&img, w, h);
        let (cw, ch) = cropped.dimensions();
        
        // Use conservative parameters that work for any image size
        let mut params = FilterParams::default();
        params.algorithm = algorithm;
        params.num_points = 50;
        params.cols = 10;
        params.iterations = 3;
        
        let result = filter::apply(&cropped, &params);
        prop_assert!(result.is_ok(), "Filter failed: {:?}", result.err());
        let output = result.unwrap();
        prop_assert_eq!(output.dimensions(), (cw, ch), "Output dimensions must match input");
    }

    #[test]
    fn test_density_map_in_unit_interval(
        (w, h) in (16u32..=128u32, 16u32..=128u32),
        img in arbitrary_image(128, 128),
    ) {
        let cropped = crop_image(&img, w, h);
        let (cw, ch) = cropped.dimensions();
        
        let density = filter::compute_density_map(&cropped, 0.7);
        prop_assert_eq!(density.len(), (cw * ch) as usize, "Density map size must match pixel count");
        
        for (i, &d) in density.iter().enumerate() {
            prop_assert!(d >= 0.0 && d <= 1.0, 
                "Density value at index {} must be in [0,1], got {}", i, d);
        }
    }

    #[test]
    fn test_reproducibility_with_seed(
        (w, h) in (16u32..=64u32, 16u32..=64u32),
        img in arbitrary_image(64, 64),
        algorithm in prop::sample::select(vec![
            Algorithm::Kmeans,
            Algorithm::Voronoi,
        ]),
    ) {
        let cropped = crop_image(&img, w, h);
        
        let mut params = FilterParams::default();
        params.algorithm = algorithm;
        params.num_points = 30;
        params.iterations = 3;
        params.rng_seed = Some(42);
        
        let result1 = filter::apply(&cropped, &params);
        let result2 = filter::apply(&cropped, &params);
        
        prop_assert!(result1.is_ok() && result2.is_ok(), "Both runs should succeed");
        let out1 = result1.unwrap();
        let out2 = result2.unwrap();
        
        prop_assert_eq!(out1.dimensions(), out2.dimensions());
        prop_assert_eq!(out1.as_raw(), out2.as_raw(), 
            "Same seed must produce identical output");
    }

    #[test]
    fn test_different_seeds_produce_different_results(
        (w, h) in (32u32..=64u32, 32u32..=64u32),
        img in arbitrary_image(64, 64),
    ) {
        let cropped = crop_image(&img, w, h);
        
        let mut params = FilterParams::default();
        params.algorithm = Algorithm::Voronoi;
        params.num_points = 30;
        params.iterations = 3;
        
        params.rng_seed = Some(42);
        let result1 = filter::apply(&cropped, &params).unwrap();
        
        params.rng_seed = Some(123);
        let result2 = filter::apply(&cropped, &params).unwrap();
        
        // With different seeds, results should almost always differ
        let differ = result1.as_raw() != result2.as_raw();
        prop_assert!(differ, "Different seeds should produce different results");
    }
}
