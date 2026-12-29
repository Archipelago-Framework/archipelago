use numpy::{PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

fn best_move(distances: &[f64], tour: &[usize]) -> Option<(usize, usize)> {
    let n = tour.len();
    let edges: Vec<f64> = (0..n).map(|i| distances[tour[i] * n + tour[(i + 1) % n]]).collect();
    let mut best = None;
    let mut best_gain = 1e-9;

    for i in 0..n - 2 {
        let (a, b) = (tour[i], tour[i + 1]);
        let (from_a, from_b) = (&distances[a * n..][..n], &distances[b * n..][..n]);
        let end = if i == 0 { n - 1 } else { n };
        for j in i + 2..end {
            let (c, d) = (tour[j], tour[(j + 1) % n]);
            let removed = edges[i] + edges[j];
            let gain = removed - from_a[c] - from_b[d];
            // A gain this small next to the edges it removes can be pure rounding error, and taking those can loop the climb forever.
            if gain > best_gain && gain > 1e-15 * removed {
                best_gain = gain;
                best = Some((i, j));
            }
        }
    }
    best
}

#[pyfunction]
pub(crate) fn tour_climb(py: Python<'_>, distances: PyReadonlyArray2<'_, f64>, mut tour: Vec<usize>) -> PyResult<Vec<usize>> {
    // as_slice only checks that the array is contiguous, so a misaligned one has to be caught here.
    if !distances.is_contiguous() || !distances.data().is_aligned() {
        return Err(PyValueError::new_err("expected an aligned, contiguous matrix"));
    }
    let n = tour.len();
    if n < 4 || distances.dims() != [n, n] {
        return Err(PyValueError::new_err("expected a matching square matrix and at least four cities"));
    }
    let distances = distances.as_slice()?;
    let mut seen = vec![false; n];
    for &city in &tour {
        if city >= n || seen[city] {
            return Err(PyValueError::new_err("expected a permutation of the city indices"));
        }
        seen[city] = true;
    }
    // Reversing a section only keeps its length on a symmetric matrix; on others the climb can loop forever.
    if (0..n).any(|i| (0..i).any(|j| distances[i * n + j] != distances[j * n + i])) {
        return Err(PyValueError::new_err("expected a symmetric matrix"));
    }

    Ok(py.allow_threads(move || {
        while let Some((i, j)) = best_move(distances, &tour) {
            tour[i + 1..=j].reverse();
            if let Some(start) = tour.iter().position(|&city| city == 0) {
                tour.rotate_left(start);
            }
            if tour[1] > tour[n - 1] {
                tour[1..].reverse();
            }
        }
        tour
    }))
}
