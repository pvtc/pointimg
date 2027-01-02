//! Criterion benches for the pointimg algorithms.
//!
//! Run with: `cargo bench` (compiles then runs criterion).

use criterion::{Criterion, criterion_group, criterion_main};
use image::RgbImage;
use pointimg::filter::{self, Algorithm, FilterParams};
use std::hint::black_box;
use std::sync::atomic::AtomicBool;

/// 400×400 test image: multi-color checkerboard + gradient to get
/// a varied density of detail.
fn bench_image() -> RgbImage {
    let (w, h) = (400u32, 400u32);
    RgbImage::from_fn(w, h, |x, y| {
        let dx = (x / 40) % 4;
        let dy = (y / 40) % 4;
        match (dx + dy) % 4 {
            0 => image::Rgb([255, 0, 0]),
            1 => image::Rgb([0, 255, 0]),
            2 => image::Rgb([0, 0, 255]),
            _ => image::Rgb([
                (x as u8).wrapping_add(y as u8),
                (x as u8).wrapping_sub(y as u8),
                128,
            ]),
        }
    })
}

fn default_for(algo: Algorithm) -> FilterParams {
    FilterParams {
        algorithm: algo,
        num_points: 1000,
        cols: 60,
        iterations: 5,
        rng_seed: Some(99),
        ..FilterParams::default()
    }
}

fn bench_apply(c: &mut Criterion) {
    let img = bench_image();

    let mut group = c.benchmark_group("apply");
    group.throughput(criterion::Throughput::Elements(
        (img.width() * img.height()) as u64,
    ));
    for algo in [
        Algorithm::Grid,
        Algorithm::Kmeans,
        Algorithm::Voronoi,
        Algorithm::Quadtree,
    ] {
        let params = default_for(algo);
        group.bench_function(format!("{algo:?}"), |b| {
            b.iter(|| {
                let p = black_box(&params);
                filter::apply(black_box(&img), p).unwrap();
            });
        });
    }
    group.finish();
}

fn bench_halftone(c: &mut Criterion) {
    let img = bench_image();
    let params = FilterParams {
        algorithm: Algorithm::Halftone,
        halftone: filter::HalftoneMode::Cmyk {
            angles: [15.0, 75.0, 0.0, 45.0],
        },
        screening: filter::Screening::Am,
        halftone_frequency: 60.0,
        rng_seed: Some(99),
        ..FilterParams::default()
    };
    let mut group = c.benchmark_group("halftone");
    group.throughput(criterion::Throughput::Elements(
        (img.width() * img.height()) as u64,
    ));
    group.bench_function("cmyk-am", |b| {
        b.iter(|| filter::apply(black_box(&img), black_box(&params)).unwrap());
    });

    let dominant = FilterParams {
        algorithm: Algorithm::Halftone,
        halftone: filter::HalftoneMode::Dominant {
            n: 6,
            base_angle_deg: 15.0,
        },
        screening: filter::Screening::Am,
        halftone_frequency: 60.0,
        rng_seed: Some(99),
        ..FilterParams::default()
    };
    group.bench_function("dominant-6-am", |b| {
        b.iter(|| filter::apply(black_box(&img), black_box(&dominant)).unwrap());
    });
    group.finish();
}

fn bench_rgba_palette_dither(c: &mut Criterion) {
    let img = bench_image();
    let params = FilterParams {
        algorithm: Algorithm::Grid,
        cols: 60,
        palette_size: Some(8),
        dithering: filter::Dithering::FloydSteinberg,
        transparent: true,
        ..FilterParams::default()
    };
    let mut group = c.benchmark_group("rgba");
    group.throughput(criterion::Throughput::Elements(
        (img.width() * img.height()) as u64,
    ));
    group.bench_function("palette-dither", |b| {
        b.iter(|| filter::apply_rgba(black_box(&img), black_box(&params)).unwrap());
    });

    // Ordered dithering is the other parallel path (no error propagation).
    let ordered = FilterParams {
        dithering: filter::Dithering::Bayer8,
        ..params.clone()
    };
    group.bench_function("palette-bayer8", |b| {
        b.iter(|| filter::apply_rgba(black_box(&img), black_box(&ordered)).unwrap());
    });

    let riemersma = FilterParams {
        dithering: filter::Dithering::Riemersma,
        ..params
    };
    group.bench_function("palette-riemersma", |b| {
        b.iter(|| filter::apply_rgba(black_box(&img), black_box(&riemersma)).unwrap());
    });
    group.finish();
}

fn bench_gamma(c: &mut Criterion) {
    let img = bench_image();
    let params = FilterParams {
        algorithm: Algorithm::Grid,
        cols: 60,
        gamma_correct: true,
        rng_seed: Some(99),
        ..FilterParams::default()
    };
    let mut group = c.benchmark_group("gamma");
    group.throughput(criterion::Throughput::Elements(
        (img.width() * img.height()) as u64,
    ));
    group.bench_function("grid-gamma", |b| {
        b.iter(|| filter::apply(black_box(&img), black_box(&params)).unwrap());
    });
    group.finish();
}

fn bench_density_map(c: &mut Criterion) {
    let img = bench_image();
    c.bench_function("compute_density_image", |b| {
        b.iter(|| filter::compute_density_image(black_box(&img), 0.7));
    });
}

fn bench_memory_estimate(c: &mut Criterion) {
    let params = FilterParams {
        algorithm: Algorithm::Halftone,
        halftone: filter::HalftoneMode::Dominant {
            n: 8,
            base_angle_deg: 0.0,
        },
        ..FilterParams::default()
    };
    c.bench_function("estimated_working_memory_8mp", |b| {
        b.iter(|| filter::estimate_memory_bytes_for(4096, 2048, black_box(&params)));
    });
}

fn bench_svg(c: &mut Criterion) {
    let img = bench_image();
    let cancel = AtomicBool::new(false);
    let params = default_for(Algorithm::Voronoi);
    let (_, dots) = filter::apply_with_progress(&img, &params, &cancel, |_, _, _| {}).unwrap();
    let (w, h) = img.dimensions();

    c.bench_function("render_svg_from_dots", |b| {
        b.iter(|| {
            filter::render_svg_from_dots(w, h, black_box(&dots), black_box(&params)).unwrap();
        });
    });
}

// ─── Additional benchmarks ───────────────────────────────────────────────────

/// Large 1024×1024 image for stress-testing performance.
fn large_bench_image() -> RgbImage {
    let (w, h) = (1024u32, 1024u32);
    RgbImage::from_fn(w, h, |x, y| {
        let dx = (x / 64) % 4;
        let dy = (y / 64) % 4;
        match (dx + dy) % 4 {
            0 => image::Rgb([255, 100, 50]),
            1 => image::Rgb([50, 255, 100]),
            2 => image::Rgb([100, 50, 255]),
            _ => image::Rgb([(x as u8).wrapping_mul(3), (y as u8).wrapping_mul(5), 128]),
        }
    })
}

/// Uniform image (single color) - minimal density variation.
fn uniform_bench_image() -> RgbImage {
    RgbImage::from_pixel(400, 400, image::Rgb([128, 128, 128]))
}

/// Noisy image - maximum density variation.
fn noisy_bench_image() -> RgbImage {
    let (w, h) = (400u32, 400u32);
    let mut rng: u64 = 0x12345678;
    RgbImage::from_fn(w, h, |_, _| {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let r = (rng >> 32) as u8;
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let g = (rng >> 32) as u8;
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let b = (rng >> 32) as u8;
        image::Rgb([r, g, b])
    })
}

fn bench_large_image(c: &mut Criterion) {
    let img = large_bench_image();
    let mut group = c.benchmark_group("large_image_1024");
    group.throughput(criterion::Throughput::Elements(
        (img.width() * img.height()) as u64,
    ));
    group.sample_size(10);

    for algo in [Algorithm::Grid, Algorithm::Kmeans, Algorithm::Voronoi] {
        let params = FilterParams {
            algorithm: algo,
            num_points: 2000,
            cols: 100,
            iterations: 5,
            rng_seed: Some(99),
            ..FilterParams::default()
        };
        group.bench_function(format!("{algo:?}"), |b| {
            b.iter(|| {
                filter::apply(black_box(&img), black_box(&params)).unwrap();
            });
        });
    }
    group.finish();
}

fn bench_image_types(c: &mut Criterion) {
    let mut group = c.benchmark_group("image_types");

    // Uniform image
    let uniform = uniform_bench_image();
    let params = default_for(Algorithm::Voronoi);
    group.bench_function("uniform_voronoi", |b| {
        b.iter(|| filter::apply(black_box(&uniform), black_box(&params)).unwrap());
    });

    // Noisy image
    let noisy = noisy_bench_image();
    group.bench_function("noisy_voronoi", |b| {
        b.iter(|| filter::apply(black_box(&noisy), black_box(&params)).unwrap());
    });

    // Density map on different image types
    group.bench_function("density_uniform", |b| {
        b.iter(|| filter::compute_density_image(black_box(&uniform), 0.7));
    });
    group.bench_function("density_noisy", |b| {
        b.iter(|| filter::compute_density_image(black_box(&noisy), 0.7));
    });

    group.finish();
}

fn bench_kmeans_iterations(c: &mut Criterion) {
    let img = bench_image();
    let mut group = c.benchmark_group("kmeans_iterations");

    for iters in [1, 3, 5, 10] {
        let params = FilterParams {
            algorithm: Algorithm::Kmeans,
            num_points: 500,
            iterations: iters,
            rng_seed: Some(99),
            ..FilterParams::default()
        };
        group.bench_function(format!("iters_{iters}"), |b| {
            b.iter(|| filter::apply(black_box(&img), black_box(&params)).unwrap());
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_apply,
    bench_halftone,
    bench_rgba_palette_dither,
    bench_gamma,
    bench_density_map,
    bench_memory_estimate,
    bench_svg,
    bench_large_image,
    bench_image_types,
    bench_kmeans_iterations
);
criterion_main!(benches);
