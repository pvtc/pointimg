//! CPU/GPU parity of the density map (feature `gpu`).
//!
//! The test disables itself cleanly if no GPU adapter is available
//! (desktop without a GPU, missing drivers): it first checks `gpu_available()`.
//! It compares `gpu::compute_density_map_raw` directly against the CPU path.
//! When `POINTIMG_GPU` is set — as the dedicated CI job does — a missing
//! adapter is a failure instead of a skip, so the job cannot go green without
//! actually comparing the two paths.

use image::RgbImage;
use pointimg::filter::{compute_density_map_cpu, gpu};

fn gradient_image(w: u32, h: u32) -> RgbImage {
    RgbImage::from_fn(w, h, |x, y| {
        let block = ((x / 7 + y / 5) % 4) as u8;
        let v = block * 60 + ((x * 3 + y * 5) % 64) as u8;
        image::Rgb([v, 255u8.saturating_sub(v), v / 2])
    })
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn wgpu_backend_is_compiled_in() {
    // `wgpu::Instance::new` panics when the `gpu` feature was built without
    // any backend feature; without this test the regression only surfaced as
    // a panic inside the parity test, on a single platform.
    assert!(
        !wgpu::Instance::enabled_backend_features().is_empty(),
        "la feature gpu ne compile aucun backend wgpu"
    );
}

#[test]
fn gpu_density_map_matches_cpu() {
    if !gpu::gpu_available() {
        assert!(
            std::env::var_os("POINTIMG_GPU").is_none(),
            "POINTIMG_GPU est défini mais aucun adaptateur GPU n'est disponible"
        );
        eprintln!("skip : aucun adaptateur GPU disponible");
        return;
    }
    let img = gradient_image(128, 96);
    for sensitivity in [0.0f32, 0.7, 1.0] {
        let cpu = compute_density_map_cpu(&img, sensitivity);
        let gpu_map = gpu::compute_density_map_raw(&img, sensitivity)
            .expect("le chemin GPU doit fonctionner quand un adaptateur est présent");
        assert_eq!(cpu.len(), gpu_map.len());
        let diff = max_abs_diff(&cpu, &gpu_map);
        assert!(
            diff < 2e-3,
            "density map CPU/GPU divergente (sensitivity={sensitivity}, max diff={diff})"
        );
    }
}
