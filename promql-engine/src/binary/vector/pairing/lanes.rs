//! Build samples for `VectorBinop`. A long range is not evidence that a
//! series lived for that long. Keep short rows as points; keep the direct
//! step lookup for small grids and for rows covering most of the grid.

use datafusion::common::HashMap;

use super::{Labels, NONE};

struct Point {
    step: u32,
    row: u32,
    value: f64,
}

enum Lane {
    Dense(usize),
    Sparse(Vec<Point>),
}

#[derive(Default)]
pub(super) struct Lanes {
    groups: Vec<Lane>,
    rows: Vec<u32>,
    values: Vec<f64>,
    sparse_bytes: usize,
    pub(super) duplicates: HashMap<usize, [u32; 2]>,
}

impl Lanes {
    pub(super) fn open(&mut self) {
        // A probe-only signature under fill never allocates any samples.
        self.groups.push(Lane::Sparse(Vec::new()));
    }

    fn store(&mut self, base: usize, step: usize, row: u32, value: f64, labels: &Labels) {
        let at = base + step;
        if self.rows[at] == NONE {
            self.rows[at] = row;
            self.values[at] = value;
        } else {
            collide(labels, &mut self.duplicates, step, &mut self.rows[at], row);
        }
    }

    pub(super) fn insert(
        &mut self,
        group: u32,
        row: u32,
        start: usize,
        values: &[f64],
        labels: &Labels,
        steps: usize,
    ) {
        // Avoid per-series allocations for a lane of at most 4 KiB (e.g.
        // a day at 5m). Longer grids start sparse and promote once, even
        // when a dense series arrives as many small, out-of-order chunks.
        const SMALL_GRID: usize = 4096 / (size_of::<u32>() + size_of::<f64>());
        let lane = &mut self.groups[group as usize];
        let base = match lane {
            Lane::Dense(base) => *base,
            Lane::Sparse(points)
                if steps > SMALL_GRID && points.len() + values.len() < steps.div_ceil(2) =>
            {
                let old = points.capacity();
                points.extend(values.iter().enumerate().map(|(i, &value)| Point {
                    step: (start + i) as u32,
                    row,
                    value,
                }));
                self.sparse_bytes += (points.capacity() - old) * size_of::<Point>();
                return;
            }
            Lane::Sparse(points) => {
                let base = self.rows.len();
                self.rows.resize(base + steps, NONE);
                self.values.resize(base + steps, f64::NAN);
                let points = std::mem::take(points);
                *lane = Lane::Dense(base);
                self.sparse_bytes -= points.capacity() * size_of::<Point>();
                for point in points {
                    self.store(base, point.step as usize, point.row, point.value, labels);
                }
                base
            }
        };
        for (i, &value) in values.iter().enumerate() {
            self.store(base, start + i, row, value, labels);
        }
    }

    // Chunks can arrive in any order. Sorting once avoids quadratic
    // insertion for a sparse series arriving in reverse time order.
    pub(super) fn seal(&mut self, labels: &Labels, canonical: &[u32]) {
        for lane in &mut self.groups {
            let Lane::Sparse(points) = lane else { continue };
            points.sort_unstable_by_key(|point| point.step);
            points.dedup_by(|later, first| {
                if later.step != first.step {
                    return false;
                }
                collide(
                    labels,
                    &mut self.duplicates,
                    first.step as usize,
                    &mut first.row,
                    later.row,
                );
                true
            });
            for point in points {
                point.row = canonical[point.row as usize];
            }
        }
        for row in &mut self.rows {
            if *row != NONE {
                *row = canonical[*row as usize];
            }
        }
    }

    pub(super) fn dense_base(&self, group: u32) -> Option<usize> {
        match self.groups[group as usize] {
            Lane::Dense(base) => Some(base),
            Lane::Sparse(_) => None,
        }
    }

    pub(super) fn get(&self, group: u32, step: usize) -> Option<(u32, f64)> {
        match &self.groups[group as usize] {
            Lane::Dense(base) => {
                let at = base + step;
                (self.rows[at] != NONE).then(|| (self.rows[at], self.values[at]))
            }
            Lane::Sparse(points) => {
                let i = points
                    .binary_search_by_key(&(step as u32), |p| p.step)
                    .ok()?;
                Some((points[i].row, points[i].value))
            }
        }
    }

    pub(super) fn visit(&self, group: u32, steps: usize, mut visit: impl FnMut(usize, u32, f64)) {
        match &self.groups[group as usize] {
            Lane::Dense(base) => {
                for step in 0..steps {
                    let at = base + step;
                    if self.rows[at] != NONE {
                        visit(step, self.rows[at], self.values[at]);
                    }
                }
            }
            Lane::Sparse(points) => {
                for point in points {
                    visit(point.step as usize, point.row, point.value);
                }
            }
        }
    }

    pub(super) fn size(&self) -> usize {
        self.groups.capacity() * size_of::<Lane>()
            + self.sparse_bytes
            + self.rows.capacity() * size_of::<u32>()
            + self.values.capacity() * size_of::<f64>()
            + self.duplicates.allocation_size()
    }
}

/// Keep the least row in the lane so even a third contender can form the
/// least pair. A duplicate step is either rejected or never probed, so the
/// sample value stored there will never contribute to a successful result.
fn collide(
    labels: &Labels,
    duplicates: &mut HashMap<usize, [u32; 2]>,
    step: usize,
    first: &mut u32,
    mut next: u32,
) {
    if labels.row(next).lt(labels.row(*first)) {
        std::mem::swap(first, &mut next);
    }
    let pair = [*first, next];
    let best = duplicates.entry(step).or_insert(pair);
    if pair != *best
        && pair
            .into_iter()
            .flat_map(|i| labels.row(i))
            .lt(best.iter().flat_map(|&i| labels.row(i)))
    {
        *best = pair;
    }
}
