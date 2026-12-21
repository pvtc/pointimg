// ─── Spatial index for nearest-seed ─────────────────────────────────────────
//
// Uses a kd-tree for O(log n) nearest-neighbor queries, replacing the
// previous grid-based spiral search which degraded to O(√n) on dense scenes.

/// A 2D kd-tree for nearest-neighbor search.
pub(crate) struct SeedGrid {
    /// Nodes stored in a flat array. Each node has:
    /// - `point_idx`: index into the seeds slice
    /// - `left`, `right`: child indices (or `NONE`)
    /// - `axis`: 0 for x-split, 1 for y-split
    nodes: Vec<Node>,
    root: usize,
}

const NONE: usize = usize::MAX;

#[derive(Clone, Copy)]
struct Node {
    point_idx: usize,
    left: usize,
    right: usize,
    axis: u8, // 0 = x, 1 = y
}

impl SeedGrid {
    pub(crate) fn new(seeds: &[(f32, f32)], _img_w: u32, _img_h: u32) -> Self {
        let k = seeds.len();
        if k == 0 {
            // Return a dummy tree with one node pointing to index 0.
            // Callers are expected to handle empty seeds gracefully.
            return SeedGrid {
                nodes: vec![Node {
                    point_idx: 0,
                    left: NONE,
                    right: NONE,
                    axis: 0,
                }],
                root: 0,
            };
        }

        let mut indices: Vec<usize> = (0..k).collect();
        let mut nodes = Vec::with_capacity(k);
        let root = build_kd_tree(seeds, &mut indices, 0, &mut nodes);
        SeedGrid { nodes, root }
    }

    /// Returns the index of the seed closest to (fx, fy).
    pub(crate) fn nearest(&self, fx: f32, fy: f32, seeds: &[(f32, f32)]) -> usize {
        if seeds.is_empty() {
            return 0;
        }
        let mut best_idx = self.nodes[self.root].point_idx;
        let mut best_dist = f32::MAX;
        self.search_nearest(self.root, fx, fy, seeds, &mut best_idx, &mut best_dist);
        best_idx
    }

    fn search_nearest(
        &self,
        node_idx: usize,
        fx: f32,
        fy: f32,
        seeds: &[(f32, f32)],
        best_idx: &mut usize,
        best_dist: &mut f32,
    ) {
        if node_idx == NONE {
            return;
        }
        let node = &self.nodes[node_idx];
        let (sx, sy) = seeds[node.point_idx];
        let d = (fx - sx).powi(2) + (fy - sy).powi(2);
        if d < *best_dist || (d == *best_dist && node.point_idx < *best_idx) {
            *best_dist = d;
            *best_idx = node.point_idx;
        }

        // Determine which side of the splitting plane the query point is on.
        let (diff, first, second) = if node.axis == 0 {
            (fx - sx, node.left, node.right)
        } else {
            (fy - sy, node.left, node.right)
        };

        // Search the side containing the query point first.
        let (near, far) = if diff < 0.0 {
            (first, second)
        } else {
            (second, first)
        };
        self.search_nearest(near, fx, fy, seeds, best_idx, best_dist);

        // Search the other side only if the splitting plane is close enough.
        if diff * diff < *best_dist {
            self.search_nearest(far, fx, fy, seeds, best_idx, best_dist);
        }
    }

    /// Seed minimizing `dist(i)`, with early stopping based on a lower bound
    /// of the spatial distance. `dist` must be >= the squared spatial
    /// distance (in whatever units) for the bound to be valid.
    ///
    /// `norm_x`/`norm_y`: factors converting the grid units (pixels) into the
    /// spatial units of `dist` (e.g. normalized k-means: `1/width`,
    /// `1/height`).
    ///
    /// Ties on equal distances are broken by the smallest index, the same
    /// "first minimum" semantics as `Iterator::min_by`.
    pub(crate) fn nearest_by<F>(
        &self,
        fx: f32,
        fy: f32,
        norm_x: f32,
        norm_y: f32,
        seeds: &[(f32, f32)],
        dist: F,
    ) -> usize
    where
        F: Fn(usize) -> f32,
    {
        if seeds.is_empty() {
            return 0;
        }
        let mut best_idx = self.nodes[self.root].point_idx;
        let mut best_dist = f32::MAX;
        self.search_nearest_by(
            self.root,
            fx,
            fy,
            norm_x,
            norm_y,
            seeds,
            &dist,
            &mut best_idx,
            &mut best_dist,
        );
        best_idx
    }

    #[allow(clippy::too_many_arguments)]
    fn search_nearest_by<F>(
        &self,
        node_idx: usize,
        fx: f32,
        fy: f32,
        norm_x: f32,
        norm_y: f32,
        seeds: &[(f32, f32)],
        dist: &F,
        best_idx: &mut usize,
        best_dist: &mut f32,
    ) where
        F: Fn(usize) -> f32,
    {
        if node_idx == NONE {
            return;
        }
        let node = &self.nodes[node_idx];
        let (sx, sy) = seeds[node.point_idx];
        let d = dist(node.point_idx);
        if d < *best_dist || (d == *best_dist && node.point_idx < *best_idx) {
            *best_dist = d;
            *best_idx = node.point_idx;
        }

        // Determine which side of the splitting plane the query point is on.
        // Scale the query and node positions by norm_x/norm_y to match
        // the units of the dist callback.
        let (diff, first, second) = if node.axis == 0 {
            ((fx - sx) * norm_x, node.left, node.right)
        } else {
            ((fy - sy) * norm_y, node.left, node.right)
        };

        // Search the side containing the query point first.
        let (near, far) = if diff < 0.0 {
            (first, second)
        } else {
            (second, first)
        };
        self.search_nearest_by(
            near, fx, fy, norm_x, norm_y, seeds, dist, best_idx, best_dist,
        );

        // Search the other side only if the splitting plane is close enough.
        // The squared normalized distance along the split axis must be
        // compared to the best full distance found so far.
        if diff * diff < *best_dist {
            self.search_nearest_by(
                far, fx, fy, norm_x, norm_y, seeds, dist, best_idx, best_dist,
            );
        }
    }
}

/// Build a kd-tree from a list of point indices.
/// Returns the index of the root node in the `nodes` array.
fn build_kd_tree(
    seeds: &[(f32, f32)],
    indices: &mut [usize],
    depth: usize,
    nodes: &mut Vec<Node>,
) -> usize {
    if indices.is_empty() {
        return NONE;
    }

    let axis = depth % 2; // Alternate between x and y

    // Sort indices by the current axis
    indices.sort_by(|&a, &b| {
        let pa = seeds[a];
        let pb = seeds[b];
        if axis == 0 {
            pa.0.partial_cmp(&pb.0).unwrap()
        } else {
            pa.1.partial_cmp(&pb.1).unwrap()
        }
    });

    let mid = indices.len() / 2;
    let point_idx = indices[mid];

    // Reserve space for this node
    let node_idx = nodes.len();
    nodes.push(Node {
        point_idx,
        left: NONE,
        right: NONE,
        axis: axis as u8,
    });

    // Recursively build left and right subtrees.
    // Exclude the median element from both sides.
    if mid > 0 {
        let left = build_kd_tree(seeds, &mut indices[..mid], depth + 1, nodes);
        nodes[node_idx].left = left;
    }
    if mid + 1 < indices.len() {
        let right = build_kd_tree(seeds, &mut indices[mid + 1..], depth + 1, nodes);
        nodes[node_idx].right = right;
    }

    node_idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kd_tree_basic() {
        let seeds = vec![(0.0, 0.0), (10.0, 10.0), (5.0, 5.0), (2.0, 8.0), (8.0, 2.0)];
        let grid = SeedGrid::new(&seeds, 100, 100);

        // Query near (0,0) should return index 0
        assert_eq!(grid.nearest(1.0, 1.0, &seeds), 0);
        // Query near (10,10) should return index 1
        assert_eq!(grid.nearest(9.0, 9.0, &seeds), 1);
        // Query near (5,5) should return index 2
        assert_eq!(grid.nearest(5.1, 5.1, &seeds), 2);
    }

    #[test]
    fn test_kd_tree_empty() {
        let seeds: Vec<(f32, f32)> = vec![];
        let grid = SeedGrid::new(&seeds, 100, 100);
        assert_eq!(grid.nearest(5.0, 5.0, &seeds), 0);
    }

    #[test]
    fn test_kd_tree_single() {
        let seeds = vec![(5.0, 5.0)];
        let grid = SeedGrid::new(&seeds, 100, 100);
        assert_eq!(grid.nearest(0.0, 0.0, &seeds), 0);
        assert_eq!(grid.nearest(10.0, 10.0, &seeds), 0);
    }

    #[test]
    fn test_kd_tree_tie_breaking() {
        // Two points equidistant from query - should return smaller index
        let seeds = vec![(0.0, 2.0), (0.0, -2.0)];
        let grid = SeedGrid::new(&seeds, 100, 100);
        // Query at (0,0): both are distance 4.0, should return index 0
        assert_eq!(grid.nearest(0.0, 0.0, &seeds), 0);
    }

    #[test]
    fn test_kd_tree_nearest_by() {
        let seeds = vec![(0.0, 0.0), (10.0, 10.0), (5.0, 5.0)];
        let grid = SeedGrid::new(&seeds, 100, 100);
        // dist callback that returns squared spatial distance
        let result = grid.nearest_by(1.0, 1.0, 1.0, 1.0, &seeds, |i| {
            let (sx, sy) = seeds[i];
            (1.0 - sx).powi(2) + (1.0 - sy).powi(2)
        });
        assert_eq!(result, 0);
    }
}
