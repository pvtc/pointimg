//! Regression tests: compare filter outputs against reference images.
//!
//! These tests ensure that changes to the filter don't unexpectedly alter
//! the visual output. Reference images are stored in `tests/references/`.
//!
//! To update references (after intentional changes):
//! ```bash
//! POINTIMG_UPDATE_REFERENCES=1 cargo test --test regression
//! ```

use image::{Rgb, RgbImage};
use pointimg::filter::{self, Algorithm, FilterParams};
use std::path::Path;
use std::sync::atomic::AtomicBool;

const REFERENCES_DIR: &str = "tests/references";

/// Create a standard test image (checkerboard + gradient).
fn test_image() -> RgbImage {
    let (w, h) = (200u32, 200u32);
    RgbImage::from_fn(w, h, |x, y| {
        let dx = (x / 20) % 4;
        let dy = (y / 20) % 4;
        match (dx + dy) % 4 {
            0 => Rgb([255, 0, 0]),
            1 => Rgb([0, 255, 0]),
            2 => Rgb([0, 0, 255]),
            _ => Rgb([
                (x as u8).wrapping_add(y as u8),
                (x as u8).wrapping_sub(y as u8),
                128,
            ]),
        }
    })
}

/// Create a uniform test image.
fn uniform_image() -> RgbImage {
    RgbImage::from_pixel(100, 100, Rgb([128, 128, 128]))
}

/// Load or create a reference image.
fn load_or_create_reference(name: &str, actual: &RgbImage) -> RgbImage {
    let path = Path::new(REFERENCES_DIR).join(format!("{}.png", name));
    std::fs::create_dir_all(REFERENCES_DIR).ok();

    if std::env::var("POINTIMG_UPDATE_REFERENCES").is_ok() || !path.exists() {
        actual.save(&path).expect("failed to save reference");
        eprintln!("Reference created/updated: {}", path.display());
        return actual.clone();
    }

    image::open(&path)
        .expect("failed to load reference")
        .to_rgb8()
}

/// Compare two images with a tolerance for anti-aliasing differences.
fn images_match(expected: &RgbImage, actual: &RgbImage, tolerance: u8) -> bool {
    if expected.dimensions() != actual.dimensions() {
        return false;
    }
    let (w, h) = expected.dimensions();
    for y in 0..h {
        for x in 0..w {
            let e = expected.get_pixel(x, y);
            let a = actual.get_pixel(x, y);
            for c in 0..3 {
                let diff = (e[c] as i32 - a[c] as i32).unsigned_abs();
                if diff > tolerance as u32 {
                    return false;
                }
            }
        }
    }
    true
}

#[test]
fn regression_grid_default() {
    let img = test_image();
    let params = FilterParams {
        algorithm: Algorithm::Grid,
        cols: 20,
        rng_seed: Some(42),
        ..FilterParams::default()
    };
    let cancel = AtomicBool::new(false);
    let (output, _) =
        filter::apply_with_progress(&img, &params, &cancel, |_, _, _| {}).expect("filter failed");

    let reference = load_or_create_reference("grid_default", &output);
    assert!(
        images_match(&reference, &output, 2),
        "Grid default output differs from reference"
    );
}

#[test]
fn regression_voronoi_default() {
    let img = test_image();
    let params = FilterParams {
        algorithm: Algorithm::Voronoi,
        num_points: 200,
        iterations: 5,
        rng_seed: Some(42),
        ..FilterParams::default()
    };
    let cancel = AtomicBool::new(false);
    let (output, _) =
        filter::apply_with_progress(&img, &params, &cancel, |_, _, _| {}).expect("filter failed");

    let reference = load_or_create_reference("voronoi_default", &output);
    assert!(
        images_match(&reference, &output, 2),
        "Voronoi default output differs from reference"
    );
}

#[test]
fn regression_kmeans_default() {
    let img = test_image();
    let params = FilterParams {
        algorithm: Algorithm::Kmeans,
        num_points: 100,
        iterations: 5,
        rng_seed: Some(42),
        ..FilterParams::default()
    };
    let cancel = AtomicBool::new(false);
    let (output, _) =
        filter::apply_with_progress(&img, &params, &cancel, |_, _, _| {}).expect("filter failed");

    let reference = load_or_create_reference("kmeans_default", &output);
    assert!(
        images_match(&reference, &output, 2),
        "K-means default output differs from reference"
    );
}

#[test]
fn regression_quadtree_default() {
    let img = test_image();
    let params = FilterParams {
        algorithm: Algorithm::Quadtree,
        num_points: 200,
        rng_seed: Some(42),
        ..FilterParams::default()
    };
    let cancel = AtomicBool::new(false);
    let (output, _) =
        filter::apply_with_progress(&img, &params, &cancel, |_, _, _| {}).expect("filter failed");

    let reference = load_or_create_reference("quadtree_default", &output);
    assert!(
        images_match(&reference, &output, 2),
        "Quadtree default output differs from reference"
    );
}

#[test]
fn regression_uniform_image() {
    let img = uniform_image();
    let params = FilterParams {
        algorithm: Algorithm::Voronoi,
        num_points: 50,
        rng_seed: Some(42),
        ..FilterParams::default()
    };
    let cancel = AtomicBool::new(false);
    let (output, _) =
        filter::apply_with_progress(&img, &params, &cancel, |_, _, _| {}).expect("filter failed");

    let reference = load_or_create_reference("uniform_voronoi", &output);
    assert!(
        images_match(&reference, &output, 2),
        "Uniform image output differs from reference"
    );
}

#[test]
fn regression_different_shapes() {
    let img = test_image();
    let shapes = [
        ("circle", pointimg::filter::DotShape::Circle),
        ("square", pointimg::filter::DotShape::Square),
        (
            "ellipse",
            pointimg::filter::DotShape::Ellipse {
                aspect: 1.5,
                angle_deg: 30.0,
            },
        ),
        (
            "polygon",
            pointimg::filter::DotShape::RegularPolygon { sides: 6 },
        ),
    ];

    for (name, shape) in shapes {
        let params = FilterParams {
            algorithm: Algorithm::Grid,
            cols: 15,
            dot_shape: shape,
            rng_seed: Some(42),
            ..FilterParams::default()
        };
        let cancel = AtomicBool::new(false);
        let (output, _) = filter::apply_with_progress(&img, &params, &cancel, |_, _, _| {})
            .expect("filter failed");

        let reference = load_or_create_reference(&format!("shape_{}", name), &output);
        assert!(
            images_match(&reference, &output, 2),
            "Shape {} output differs from reference",
            name
        );
    }
}
