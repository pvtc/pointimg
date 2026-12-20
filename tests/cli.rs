//! End-to-end tests of the `pointimg` binary.
//!
//! The pipeline is already covered through the library; these tests cover the
//! part that only exists in `main.rs`: argument parsing, input expansion,
//! output-path patterns, batch processing and preset files.

use assert_cmd::Command;
use image::GenericImageView;
use predicates::prelude::*;
use std::path::{Path, PathBuf};

fn write_image(path: &Path, color: [u8; 3]) {
    image::RgbImage::from_pixel(32, 24, image::Rgb(color))
        .save(path)
        .expect("écriture de l'image de test");
}

fn write_rgba_image(path: &Path, color: [u8; 4]) {
    image::RgbaImage::from_pixel(32, 24, image::Rgba(color))
        .save(path)
        .expect("écriture de l'image RGBA de test");
}

fn command() -> Command {
    Command::cargo_bin("pointimg").expect("binaire pointimg")
}

#[test]
fn grid_gap_is_exposed_and_changes_the_render() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.png");
    write_image(&input, [200, 100, 50]);
    let a = dir.path().join("touching.svg");
    let b = dir.path().join("sparse.svg");

    command()
        .args([
            "--input",
            input.to_str().unwrap(),
            "--output",
            a.to_str().unwrap(),
            "--algorithm",
            "grid",
            "--cols",
            "4",
            "--grid-gap",
            "0",
            "--svg",
        ])
        .assert()
        .success();
    command()
        .args([
            "--input",
            input.to_str().unwrap(),
            "--output",
            b.to_str().unwrap(),
            "--algorithm",
            "grid",
            "--cols",
            "4",
            "--grid-gap",
            "0.8",
            "--svg",
        ])
        .assert()
        .success();

    let svg_a = std::fs::read_to_string(&a).unwrap();
    let svg_b = std::fs::read_to_string(&b).unwrap();
    assert_ne!(
        svg_a, svg_b,
        "les deux espacements doivent donner des dots différents"
    );

    command()
        .args([
            "--input",
            input.to_str().unwrap(),
            "--output",
            dir.path().join("bad.svg").to_str().unwrap(),
            "--algorithm",
            "grid",
            "--grid-gap",
            "2",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("grid_gap"));
}

#[test]
fn help_lists_the_core_options() {
    command()
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("--algorithm"))
        .stdout(predicate::str::contains("--num-points"))
        .stdout(predicate::str::contains("--preset"))
        // The output pattern is described in words: a literal `{n}` used to
        // be swallowed by clap and left a stray backtick alone on a line.
        .stdout(predicate::str::contains("index"));
}

#[test]
fn renders_one_image_with_the_requested_dimensions() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.png");
    let output = dir.path().join("output.png");
    write_image(&input, [30, 90, 160]);

    command()
        .args([
            "--input",
            input.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
            "--algorithm",
            "grid",
            "--cols",
            "4",
            "--seed",
            "42",
        ])
        .assert()
        .success();

    let rendered = image::open(&output).expect("sortie lisible");
    assert_eq!(rendered.dimensions(), (32, 24));
}

#[test]
fn preview_composites_transparency_like_the_full_pipeline() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.png");
    let output = dir.path().join("preview.png");
    // Fully transparent red: the only visible color is the white background
    // once alpha is honored. Downscaling the RGBA image before compositing
    // used to drop the alpha and render the hidden red.
    write_rgba_image(&input, [255, 0, 0, 0]);

    command()
        .args([
            "--input",
            input.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
            "--algorithm",
            "grid",
            "--cols",
            "4",
            "--bg",
            "white",
            "--preview",
            "8x6",
        ])
        .assert()
        .success();

    let rendered = image::open(&output).expect("sortie lisible").to_rgb8();
    assert_eq!(rendered.dimensions(), (8, 6));
    for pixel in rendered.pixels() {
        assert!(
            pixel[0] > 200 && pixel[1] > 200 && pixel[2] > 200,
            "le fond demandé doit composer l'alpha avant l'aperçu, pixel {pixel:?}"
        );
    }
}

#[test]
fn batch_output_gets_an_index_when_the_pattern_has_no_token() {
    let dir = tempfile::tempdir().unwrap();
    let inputs = dir.path().join("inputs");
    std::fs::create_dir(&inputs).unwrap();
    write_image(&inputs.join("a.png"), [255, 0, 0]);
    write_image(&inputs.join("b.png"), [0, 255, 0]);

    let output = dir.path().join("out.png");
    command()
        .args([
            "--input",
            inputs.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
            "--algorithm",
            "grid",
            "--cols",
            "3",
        ])
        .assert()
        .success();

    let mut produced: Vec<PathBuf> = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().and_then(|e| e.to_str()) == Some("png"))
        .collect();
    produced.sort();
    assert_eq!(produced.len(), 2, "deux fichiers attendus : {produced:?}");
    assert!(produced[0].ends_with("out_0.png"), "{produced:?}");
    assert!(produced[1].ends_with("out_1.png"), "{produced:?}");
}

#[test]
fn batch_parallel_mode_renders_every_file() {
    let dir = tempfile::tempdir().unwrap();
    let inputs = dir.path().join("inputs");
    std::fs::create_dir(&inputs).unwrap();
    for (name, color) in [
        ("a.png", [255, 0, 0]),
        ("b.png", [0, 255, 0]),
        ("c.png", [0, 0, 255]),
    ] {
        write_image(&inputs.join(name), color);
    }

    command()
        .args([
            "--input",
            inputs.to_str().unwrap(),
            "--output",
            dir.path().join("{stem}.png").to_str().unwrap(),
            "--algorithm",
            "voronoi",
            "--num-points",
            "16",
            "--iterations",
            "2",
            "--seed",
            "7",
            "--jobs",
            "2",
        ])
        .assert()
        .success();

    for name in ["a.png", "b.png", "c.png"] {
        assert!(
            dir.path().join(name).is_file(),
            "sortie manquante pour {name}"
        );
    }
}

#[test]
fn preset_is_versioned_and_can_be_replayed() {
    let dir = tempfile::tempdir().unwrap();
    let preset = dir.path().join("preset.toml");
    let input = dir.path().join("input.png");
    let output = dir.path().join("output.png");
    write_image(&input, [10, 20, 30]);

    command()
        .args([
            "--save-preset",
            preset.to_str().unwrap(),
            "--algorithm",
            "grid",
            "--cols",
            "7",
        ])
        .assert()
        .success();

    let contents = std::fs::read_to_string(&preset).unwrap();
    assert!(
        contents.contains("preset_version = 1"),
        "preset versionné attendu : {contents}"
    );

    command()
        .args([
            "--preset",
            preset.to_str().unwrap(),
            "--input",
            input.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
        ])
        .assert()
        .success();
    assert!(output.is_file());
}

#[test]
fn preset_write_is_deferred_until_preflight_succeeds() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.png");
    let output = dir.path().join("out.png");
    let preset = dir.path().join("preset.toml");
    write_image(&input, [10, 20, 30]);

    command()
        .args([
            "--input",
            input.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
            "--save-preset",
            preset.to_str().unwrap(),
            "--preview",
            "not-a-size",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("--preview"));
    assert!(
        !preset.exists(),
        "un preview invalide ne doit pas écrire le preset"
    );

    command()
        .args([
            "--input",
            input.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
            "--save-preset",
            preset.to_str().unwrap(),
            "--svg",
            "--output-profile",
            "display-p3",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("--output-profile"));
    assert!(
        !preset.exists(),
        "un profil SVG invalide ne doit pas écrire le preset"
    );
    assert!(
        !output.exists(),
        "aucun rendu ne doit précéder le précontrôle"
    );
}

#[test]
fn preset_cannot_overwrite_an_input_or_a_planned_output() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.png");
    let output = dir.path().join("out.png");
    write_image(&input, [10, 20, 30]);
    let original = std::fs::read(&input).unwrap();

    command()
        .args([
            "--input",
            input.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
            "--save-preset",
            input.to_str().unwrap(),
            "--algorithm",
            "grid",
            "--cols",
            "3",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("collision"))
        .stderr(predicate::str::contains("input.png"));
    assert_eq!(
        std::fs::read(&input).unwrap(),
        original,
        "la source ne doit jamais être remplacée par un preset"
    );

    // The output does not exist yet: its normalized parent identity must still
    // match the absolute preset path.
    command()
        .current_dir(dir.path())
        .args([
            "--input",
            input.to_str().unwrap(),
            "--output",
            "./out.png",
            "--save-preset",
            output.to_str().unwrap(),
            "--algorithm",
            "grid",
            "--cols",
            "3",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("collision"))
        .stderr(predicate::str::contains("out.png"));
    assert!(
        !output.exists(),
        "le preset ne doit pas créer la sortie prévue"
    );
}

#[test]
fn missing_input_and_invalid_preview_fail_cleanly() {
    command()
        .arg("--output")
        .arg("unused.png")
        .assert()
        .failure()
        .stderr(predicate::str::contains("--input"));

    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.png");
    write_image(&input, [1, 2, 3]);
    command()
        .args([
            "--input",
            input.to_str().unwrap(),
            "--output",
            dir.path().join("out.png").to_str().unwrap(),
            "--preview",
            "not-a-size",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("--preview"));
}

#[test]
fn the_real_cause_is_reported_for_single_and_batch_failures() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.png");
    write_image(&input, [20, 40, 60]);

    // Mono-file: `error.to_string()` used to keep only the outer context.
    command()
        .args([
            "--input",
            input.to_str().unwrap(),
            "--output",
            dir.path().join("out.png").to_str().unwrap(),
            "--min-radius",
            "0",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("min_radius"));

    // Batch: the final error used to be only a count of failed files.
    let inputs = dir.path().join("inputs");
    std::fs::create_dir(&inputs).unwrap();
    write_image(&inputs.join("a.png"), [10, 20, 30]);
    write_image(&inputs.join("b.png"), [30, 20, 10]);
    command()
        .args([
            "--input",
            inputs.to_str().unwrap(),
            "--output",
            dir.path().join("{stem}.png").to_str().unwrap(),
            "--min-radius",
            "0",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("a.png"))
        .stderr(predicate::str::contains("b.png"))
        .stderr(predicate::str::contains("min_radius"));
}

#[test]
fn a_dot_in_an_output_directory_is_not_an_extension() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("photo.jpg");
    write_image(&input, [70, 80, 90]);

    // `--svg` used to write `out.svg` at the root instead of `out.dir/x.svg`.
    command()
        .args([
            "--input",
            input.to_str().unwrap(),
            "--output",
            dir.path().join("out.dir/x").to_str().unwrap(),
            "--algorithm",
            "grid",
            "--cols",
            "3",
            "--svg",
        ])
        .assert()
        .success();
    assert!(dir.path().join("out.dir/x.svg").is_file());
    assert!(!dir.path().join("out.svg").exists());

    let inputs = dir.path().join("inputs");
    std::fs::create_dir(&inputs).unwrap();
    write_image(&inputs.join("a.png"), [1, 2, 3]);
    write_image(&inputs.join("b.png"), [3, 2, 1]);

    // Two files, no per-file token: the index goes before the extension of
    // the *file name*, and the missing output folder is created.
    command()
        .args([
            "--input",
            inputs.to_str().unwrap(),
            "--output",
            dir.path().join("out.dir/all.png").to_str().unwrap(),
            "--algorithm",
            "grid",
            "--cols",
            "3",
        ])
        .assert()
        .success();
    assert!(dir.path().join("out.dir/all_0.png").is_file());
    assert!(dir.path().join("out.dir/all_1.png").is_file());

    // Same thing with `--svg`.
    command()
        .args([
            "--input",
            inputs.to_str().unwrap(),
            "--output",
            dir.path().join("svg.dir/all.png").to_str().unwrap(),
            "--algorithm",
            "grid",
            "--cols",
            "3",
            "--svg",
        ])
        .assert()
        .success();
    assert!(dir.path().join("svg.dir/all_0.svg").is_file());
    assert!(dir.path().join("svg.dir/all_1.svg").is_file());
}

#[test]
fn preset_version_is_checked_in_flat_and_nested_documents() {
    let dir = tempfile::tempdir().unwrap();

    // A flat preset with an unknown version used to be accepted: the version
    // was only checked in the nested `[params]` format.
    let flat = dir.path().join("flat.toml");
    std::fs::write(
        &flat,
        "preset_version = 999\nalgorithm = \"grid\"\ncols = 4\n",
    )
    .unwrap();
    command()
        .arg("--preset")
        .arg(flat.to_str().unwrap())
        .assert()
        .failure()
        .stderr(predicate::str::contains("999"))
        .stderr(predicate::str::contains("version"));

    // A malformed nested document used to fall back to a flat parse, whose
    // "missing field `algorithm`" blamed the wrong place.
    let nested = dir.path().join("nested.toml");
    std::fs::write(&nested, "[params]\ncols = 4\n").unwrap();
    command()
        .arg("--preset")
        .arg(nested.to_str().unwrap())
        .assert()
        .failure()
        .stderr(predicate::str::contains("[params]"));
}

#[test]
fn colliding_batch_outputs_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let inputs = dir.path().join("inputs");
    std::fs::create_dir(&inputs).unwrap();
    write_image(&inputs.join("x.jpg"), [200, 10, 10]);
    write_image(&inputs.join("x.png"), [10, 200, 10]);

    command()
        .args([
            "--input",
            inputs.to_str().unwrap(),
            "--output",
            dir.path().join("{stem}.png").to_str().unwrap(),
            "--algorithm",
            "grid",
            "--cols",
            "3",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("x.jpg"))
        .stderr(predicate::str::contains("x.png"))
        // French says "collision", English says "colliding".
        .stderr(predicate::str::contains("collision").or(predicate::str::contains("colliding")));
}

#[test]
fn batch_output_cannot_overwrite_any_input() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("in.png");
    let old_output = dir.path().join("out_0.png");
    write_image(&input, [10, 20, 30]);
    write_image(&old_output, [40, 50, 60]);
    let original_input = std::fs::read(&input).unwrap();
    let original_output = std::fs::read(&old_output).unwrap();

    command()
        .args([
            "--input",
            &format!("{}/*.png", dir.path().display()),
            "--output",
            dir.path().join("out.png").to_str().unwrap(),
            "--algorithm",
            "grid",
            "--cols",
            "3",
            "--jobs",
            "1",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("collision"))
        .stderr(predicate::str::contains("out_0.png"));
    assert_eq!(
        std::fs::read(&input).unwrap(),
        original_input,
        "aucune entrée ne doit être modifiée"
    );
    assert_eq!(
        std::fs::read(&old_output).unwrap(),
        original_output,
        "l'ancien out_0.png est aussi une entrée du glob"
    );
    assert!(!dir.path().join("out_1.png").exists());
}

#[test]
fn jobs_are_bounded_and_the_cpu_count_is_logged() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.png");
    write_image(&input, [10, 20, 30]);

    command()
        .args([
            "--input",
            input.to_str().unwrap(),
            "--output",
            dir.path().join("out.png").to_str().unwrap(),
            "--jobs",
            "999999",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("--jobs"));

    let inputs = dir.path().join("inputs");
    std::fs::create_dir(&inputs).unwrap();
    write_image(&inputs.join("a.png"), [1, 2, 3]);
    write_image(&inputs.join("b.png"), [3, 2, 1]);
    command()
        .args([
            "--input",
            inputs.to_str().unwrap(),
            "--output",
            dir.path().join("out.png").to_str().unwrap(),
            "--algorithm",
            "grid",
            "--cols",
            "3",
            "--jobs",
            "2",
            "-v",
        ])
        .assert()
        .success()
        .stderr(predicate::str::contains("CPU(s)"));
}

#[test]
fn globs_only_accept_supported_images() {
    let dir = tempfile::tempdir().unwrap();
    let inputs = dir.path().join("inputs");
    std::fs::create_dir(&inputs).unwrap();
    write_image(&inputs.join("a.png"), [10, 20, 30]);
    write_image(&inputs.join("b.jpg"), [30, 20, 10]);
    let notes = inputs.join("notes.txt");
    std::fs::write(&notes, "pas une image").unwrap();

    command()
        .args([
            "--input",
            &format!("{}/*", inputs.display()),
            "--output",
            dir.path().join("{stem}.png").to_str().unwrap(),
            "--algorithm",
            "grid",
            "--cols",
            "3",
        ])
        .assert()
        .success();

    assert!(dir.path().join("a.png").is_file());
    assert!(dir.path().join("b.png").is_file());
    assert_eq!(std::fs::read_to_string(notes).unwrap(), "pas une image");
}

#[test]
fn svg_refuses_an_explicit_output_profile_before_reading_an_icc_file() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.png");
    write_image(&input, [10, 20, 30]);

    command()
        .args([
            "--input",
            input.to_str().unwrap(),
            "--output",
            dir.path().join("out.svg").to_str().unwrap(),
            "--svg",
            "--output-profile",
            "display-p3",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("--output-profile"))
        .stderr(predicate::str::contains("ICC").not());

    // `srgb` is the default and must stay accepted in SVG.
    command()
        .args([
            "--input",
            input.to_str().unwrap(),
            "--output",
            dir.path().join("out.svg").to_str().unwrap(),
            "--svg",
            "--output-profile",
            "srgb",
            "--algorithm",
            "grid",
            "--cols",
            "3",
        ])
        .assert()
        .success();
    assert!(dir.path().join("out.svg").is_file());
}

#[test]
fn explicit_icc_is_rejected_before_reading_it_for_unsupported_formats() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.png");
    let preset = dir.path().join("preset.toml");
    let invalid_profile = dir.path().join("invalid.icc");
    let missing_profile = dir.path().join("missing.icc");
    write_image(&input, [10, 20, 30]);
    std::fs::write(&invalid_profile, b"not an ICC profile").unwrap();

    for format in ["bmp", "gif", "avif"] {
        for profile in [&invalid_profile, &missing_profile] {
            let output = dir.path().join(format!("out.{format}"));
            command()
                .args([
                    "--input",
                    input.to_str().unwrap(),
                    "--output",
                    output.to_str().unwrap(),
                    "--output-profile",
                    profile.to_str().unwrap(),
                    "--save-preset",
                    preset.to_str().unwrap(),
                ])
                .assert()
                .failure()
                .stderr(predicate::str::contains("--output-profile"))
                .stderr(predicate::str::contains("ICC"))
                .stderr(predicate::str::contains(format.to_ascii_uppercase()))
                .stderr(predicate::str::contains(profile.to_str().unwrap()).not());
            assert!(
                !output.exists(),
                "le format {format} doit être refusé avant l'encodage"
            );
            assert!(
                !preset.exists(),
                "le preset doit attendre le contrôle du profil"
            );
        }
    }

    // The two non-custom keywords remain valid for a format without ICC
    // support: they request no output tagging rather than an explicit profile.
    for (name, profile) in [("srgb.bmp", "srgb"), ("auto.bmp", "auto")] {
        let output = dir.path().join(name);
        command()
            .args([
                "--input",
                input.to_str().unwrap(),
                "--output",
                output.to_str().unwrap(),
                "--output-profile",
                profile,
                "--algorithm",
                "grid",
                "--cols",
                "3",
            ])
            .assert()
            .success();
        assert!(output.is_file(), "{profile} doit rester autorisé en BMP");
    }
}

#[test]
fn shape_options_reject_the_wrong_shape() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.png");
    write_image(&input, [10, 20, 30]);

    command()
        .args([
            "--input",
            input.to_str().unwrap(),
            "--output",
            dir.path().join("out.png").to_str().unwrap(),
            "--shape",
            "circle",
            "--polygon-sides",
            "5",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("--polygon-sides"));

    command()
        .args([
            "--input",
            input.to_str().unwrap(),
            "--output",
            dir.path().join("out.png").to_str().unwrap(),
            "--shape",
            "polygon",
            "--polygon-sides",
            "2",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("polygon_sides"));
}
