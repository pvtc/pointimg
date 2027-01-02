use crate::filter::params::Dot;
use crate::filter::params::FilterParams;
use crate::filter::render::radius_for_dot;
use crate::filter::seedgrid::SeedGrid;
use crate::filter::util::luminance;
use image::RgbImage;
use rayon::prelude::*;

pub(crate) fn make_rng_seed(params: &FilterParams) -> u64 {
    params.rng_seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0xdeadbeef_cafebabe)
    })
}

pub(crate) fn importance_sample(
    weights: &[f32],
    width: u32,
    height: u32,
    k: usize,
    seed: u64,
) -> Vec<(u32, u32)> {
    if width == 0 || height == 0 || k == 0 {
        return Vec::new();
    }
    let total: f64 = weights.iter().map(|&w| w as f64).sum();
    if total <= 0.0 {
        let mut rng: u64 = seed;
        return (0..k)
            .map(|_| {
                // Clamp coordinates so they never reach the exclusive upper bound.
                let x = ((lcg_next(&mut rng) * width as f32) as u32).min(width - 1);
                let y = ((lcg_next(&mut rng) * height as f32) as u32).min(height - 1);
                (x, y)
            })
            .collect();
    }

    let step = total / k as f64;
    let mut rng: u64 = seed;
    let mut result = Vec::with_capacity(k);

    let n_pixels = (width as usize) * (height as usize);
    if n_pixels == 0 {
        return result;
    }
    // More points requested than pixels: spread them over all the pixels.
    // Otherwise the (monotone) CDF search crushes all the excess points onto
    // the last pixel, which degenerates the Lloyd/k-means.
    if k >= n_pixels {
        return (0..k)
            .map(|i| {
                let base = (i * n_pixels / k) % n_pixels;
                let px = (base % width as usize) as f32;
                let py = (base / width as usize) as f32;
                let jx = lcg_next(&mut rng);
                let jy = lcg_next(&mut rng);
                let fx = (px + jx).clamp(0.0, width as f32 - 0.01);
                let fy = (py + jy).clamp(0.0, height as f32 - 0.01);
                (fx as u32, fy as u32)
            })
            .collect();
    }

    let mut cdf = 0.0f64;
    let mut pixel_idx: usize = 0;

    for i in 0..k {
        let jitter = lcg_next(&mut rng) as f64 - 0.5;
        let target = (i as f64 + 0.5 + jitter * 0.9) * step;
        let target = target.clamp(0.0, total - 1e-9);

        while pixel_idx < n_pixels && cdf + weights[pixel_idx] as f64 <= target {
            cdf += weights[pixel_idx] as f64;
            pixel_idx += 1;
        }
        let idx = pixel_idx.min(n_pixels - 1);
        let px = (idx as u32) % width;
        let py = (idx as u32) / width;
        // Add sub-pixel jitter to reduce clustering when k is large.
        let jx = lcg_next(&mut rng);
        let jy = lcg_next(&mut rng);
        let fx = (px as f32 + jx).min(width as f32 - 0.01);
        let fy = (py as f32 + jy).min(height as f32 - 0.01);
        result.push((fx as u32, fy as u32));
    }

    result
}

/// Builds the Dots from the final seeds.
///
/// Builds dots in parallel with rayon.
pub(crate) fn build_dots_from_seeds(
    src: &RgbImage,
    density: &[f32],
    seeds: &[(f32, f32)],
    params: &FilterParams,
) -> Vec<Dot> {
    let (width, height) = src.dimensions();
    let img_min = width.min(height) as f32;
    let k = seeds.len();

    let grid = SeedGrid::new(seeds, width, height);
    let raw = src.as_raw();
    let stride = width as usize * 3;

    // Parallel accumulation: every thread accumulates its own partial vectors
    let (sum_r, sum_g, sum_b, sum_d, counts) = (0..height)
        .into_par_iter()
        .fold(
            || {
                (
                    vec![0u64; k],
                    vec![0u64; k],
                    vec![0u64; k],
                    vec![0f64; k],
                    vec![0u64; k],
                )
            },
            |(mut sr, mut sg, mut sb, mut sd, mut cnt), py| {
                let row_start = py as usize * stride;
                let row = &raw[row_start..row_start + stride];
                let density_row =
                    &density[py as usize * width as usize..(py as usize + 1) * width as usize];
                for (px, (p, &d)) in row
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .zip(density_row.iter())
                    .enumerate()
                {
                    let fx = px as f32 + 0.5;
                    let fy = py as f32 + 0.5;
                    let best = grid.nearest(fx, fy, seeds);
                    sr[best] += p[0] as u64;
                    sg[best] += p[1] as u64;
                    sb[best] += p[2] as u64;
                    sd[best] += d as f64;
                    cnt[best] += 1;
                }
                (sr, sg, sb, sd, cnt)
            },
        )
        .reduce(
            || {
                (
                    vec![0u64; k],
                    vec![0u64; k],
                    vec![0u64; k],
                    vec![0f64; k],
                    vec![0u64; k],
                )
            },
            |(mut ar, mut ag, mut ab, mut ad, mut ac), (br, bg_vals, bb, bd, bc)| {
                for i in 0..k {
                    ar[i] += br[i];
                    ag[i] += bg_vals[i];
                    ab[i] += bb[i];
                    ad[i] += bd[i];
                    ac[i] += bc[i];
                }
                (ar, ag, ab, ad, ac)
            },
        );

    // Caps describe the geometry of occupied positions, not the number of
    // seeds sharing a position. Duplicate seeds must retain a non-zero cap;
    // only distinct positions determine the nearest-neighbour distance.
    let mut position_of_seed = Vec::with_capacity(k);
    let mut distinct_positions = Vec::with_capacity(k);
    let mut distinct_index = std::collections::HashMap::with_capacity(k);
    // f32 has no Hash/Eq implementation. Bit keys give exact deduplication;
    // normalize signed zero because both signs denote the same position.
    let position_key = |x: f32, y: f32| {
        let x = if x == 0.0 { 0.0 } else { x };
        let y = if y == 0.0 { 0.0 } else { y };
        (x.to_bits(), y.to_bits())
    };
    for &(x, y) in seeds {
        let index = *distinct_index.entry(position_key(x, y)).or_insert_with(|| {
            distinct_positions.push((x, y));
            distinct_positions.len() - 1
        });
        position_of_seed.push(index);
    }
    let distinct_caps = nearest_neighbor_radii(&distinct_positions);
    let nn_radii: Vec<f32> = position_of_seed
        .iter()
        .map(|&index| distinct_caps[index])
        .collect();

    seeds
        .iter()
        .enumerate()
        .filter(|(i, _)| counts[*i] > 0)
        .map(|(i, &(x, y))| {
            let n = counts[i];
            let avg = [
                (sum_r[i] / n) as u8,
                (sum_g[i] / n) as u8,
                (sum_b[i] / n) as u8,
            ];
            let lum = luminance(avg[0], avg[1], avg[2]);
            let avg_density = (sum_d[i] / n as f64) as f32;
            let r_uncapped = radius_for_dot(lum, avg_density, img_min, params);
            let r_nn_cap = nn_radii[i] * 0.8;
            let mut radius = r_uncapped.min(r_nn_cap);
            if distinct_positions.len() == 1 {
                // With every seed on one position there is no spacing cap.
                // Keep the occupied dot visible even on a 1×1 image: the 4×4
                // anti-alias grid's nearest sample is ~0.177 px from center.
                radius = radius.max(0.25);
            }
            Dot {
                x,
                y,
                color: avg,
                radius,
            }
        })
        .collect()
}

/// One node of a balanced two-dimensional kd-tree.
///
/// The split axis alternates at every level, so even fully aligned seeds keep
/// logarithmic tree depth instead of degenerating into a quadratic scan.
struct KdNode {
    seed: usize,
    left: Option<Box<KdNode>>,
    right: Option<Box<KdNode>>,
}

impl KdNode {
    fn build(seeds: &[(f32, f32)], indices: &mut [usize], depth: usize) -> Option<Box<Self>> {
        if indices.is_empty() {
            return None;
        }
        let axis = depth % 2;
        let mid = indices.len() / 2;
        indices.select_nth_unstable_by(mid, |&a, &b| {
            let coordinate = |index: usize| {
                if axis == 0 {
                    seeds[index].0
                } else {
                    seeds[index].1
                }
            };
            coordinate(a).total_cmp(&coordinate(b))
        });

        let seed = indices[mid];
        let (left, right_with_node) = indices.split_at_mut(mid);
        Some(Box::new(Self {
            seed,
            left: Self::build(seeds, left, depth + 1),
            right: Self::build(seeds, &mut right_with_node[1..], depth + 1),
        }))
    }

    fn nearest_sq(
        &self,
        seeds: &[(f32, f32)],
        query: (f32, f32),
        query_index: usize,
        depth: usize,
        best: &mut f32,
    ) {
        if *best == 0.0 {
            return;
        }
        let (sx, sy) = seeds[self.seed];
        if self.seed != query_index {
            let dx = sx - query.0;
            let dy = sy - query.1;
            let distance = dx * dx + dy * dy;
            if distance < *best {
                *best = distance;
            }
        }

        let delta = if depth.is_multiple_of(2) {
            query.0 - sx
        } else {
            query.1 - sy
        };
        let (near, far) = if delta < 0.0 {
            (&self.left, &self.right)
        } else {
            (&self.right, &self.left)
        };
        if let Some(node) = near {
            node.nearest_sq(seeds, query, query_index, depth + 1, best);
        }
        if *best == 0.0 {
            return;
        }
        // The split-plane distance is a lower bound for the far subtree. The
        // negated comparison also keeps NaN coordinates from pruning candidates.
        let plane_distance_sq = delta * delta;
        if plane_distance_sq
            .partial_cmp(&*best)
            .is_none_or(|ordering| ordering.is_lt())
            && let Some(node) = far
        {
            node.nearest_sq(seeds, query, query_index, depth + 1, best);
        }
    }
}

pub(crate) fn nearest_neighbor_radii(seeds: &[(f32, f32)]) -> Vec<f32> {
    let k = seeds.len();
    if k <= 1 {
        return vec![f32::MAX; k];
    }

    let mut indices: Vec<usize> = (0..k).collect();
    let root = KdNode::build(seeds, &mut indices, 0);
    (0..k)
        .map(|index| {
            let mut best = f32::MAX;
            if let Some(node) = &root {
                node.nearest_sq(seeds, seeds[index], index, 0, &mut best);
            }
            best.sqrt() * 0.5
        })
        .collect()
}

pub(crate) fn lcg_next(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    // Use the full upper 32 bits to produce a value in [0.0, 1.0].
    ((*state >> 32) as f32) / (u32::MAX as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn importance_sample_more_points_than_pixels_spreads() {
        // 4×4 pixels but 40 points requested: no pixel should concentrate all
        // the seeds.
        let weights = vec![1.0f32; 16];
        let seeds = importance_sample(&weights, 4, 4, 40, 7);
        assert_eq!(seeds.len(), 40);
        let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
        for seed in &seeds {
            *counts.entry(*seed).or_insert(0) += 1;
        }
        let max = counts.values().copied().max().unwrap_or(0);
        assert!(max <= 5, "un pixel concentre {max} graines");
    }

    #[test]
    fn importance_sample_normal_case_count() {
        let weights = vec![1.0f32; 64];
        let seeds = importance_sample(&weights, 8, 8, 8, 1);
        assert_eq!(seeds.len(), 8);
    }

    #[test]
    fn importance_sample_empty_dimensions_or_zero_points_is_empty() {
        assert!(importance_sample(&[], 0, 5, 4, 1).is_empty());
        assert!(importance_sample(&[], 5, 0, 4, 1).is_empty());
        assert!(importance_sample(&[1.0; 4], 2, 2, 0, 1).is_empty());
    }

    fn brute_force_neighbor_radii(seeds: &[(f32, f32)]) -> Vec<f32> {
        if seeds.len() <= 1 {
            return vec![f32::MAX; seeds.len()];
        }
        (0..seeds.len())
            .map(|i| {
                let mut best = f32::MAX;
                for (j, &other) in seeds.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    let dx = seeds[i].0 - other.0;
                    let dy = seeds[i].1 - other.1;
                    let distance = dx * dx + dy * dy;
                    if distance < best {
                        best = distance;
                    }
                }
                best.sqrt() * 0.5
            })
            .collect()
    }

    #[test]
    fn neighbor_radii_match_brute_force_including_duplicates() {
        let mut state = 0x9e37_79b9u64;
        let mut random = Vec::with_capacity(160);
        for i in 0..160 {
            if i > 0 && i % 11 == 0 {
                random.push(random[i - 1]);
            } else {
                random.push((
                    (lcg_next(&mut state) - 0.5) * 1000.0,
                    (lcg_next(&mut state) - 0.5) * 1000.0,
                ));
            }
        }
        let cases: [Vec<(f32, f32)>; 5] = [
            Vec::new(),
            vec![(1.0, 2.0)],
            vec![(0.0, 0.0), (0.0, 0.0), (3.0, 4.0), (3.0, 4.0), (0.0, 0.0)],
            (0..40).map(|i| (7.0, i as f32 * 2.0)).collect(),
            random,
        ];
        for seeds in cases {
            assert_eq!(
                nearest_neighbor_radii(&seeds),
                brute_force_neighbor_radii(&seeds),
                "écart avec le brute force pour {} graines",
                seeds.len()
            );
        }
    }

    #[test]
    fn neighbor_radii_handle_thousands_of_vertically_aligned_seeds() {
        let seeds: Vec<(f32, f32)> = (0..4096).map(|i| (12.5, i as f32 * 0.75)).collect();
        let radii = nearest_neighbor_radii(&seeds);
        assert_eq!(radii.len(), seeds.len());
        assert!(
            radii.iter().all(|&radius| radius == 0.375),
            "chaque graine voisine est à 0,75 px"
        );
    }

    #[test]
    fn duplicate_only_voronoi_seeds_keep_a_visible_dot_on_one_pixel() {
        use std::sync::atomic::AtomicBool;

        let src = RgbImage::from_pixel(1, 1, image::Rgb([0, 0, 0]));
        let params = FilterParams {
            num_points: 2,
            iterations: 0,
            rng_seed: Some(9),
            variance_sensitivity: 0.0,
            max_boost: 1.0,
            ..FilterParams::default()
        };
        let cancel = AtomicBool::new(false);
        let (out, dots) = crate::filter::apply_with_progress(&src, &params, &cancel, |_, _, _| {})
            .expect("Voronoi sur un pixel");
        assert!(dots.iter().any(|dot| dot.radius > 0.0), "aucun dot visible");
        assert_eq!(out.dimensions(), (1, 1));
        assert_ne!(out.get_pixel(0, 0).0, [255, 255, 255], "sortie blanche");
    }
}
