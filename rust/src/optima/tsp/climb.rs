use numpy::{ndarray::ArrayView2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

fn best_move(distances: ArrayView2<'_, f64>, tour: &[usize]) -> Option<(usize, usize)> {
    let n = tour.len();
    let mut best = None;
    let mut best_gain = 1e-9;

    for i in 0..n - 2 {
        let (a, b) = (tour[i], tour[i + 1]);
        let end = if i == 0 { n - 1 } else { n };
        for j in i + 2..end {
            let (c, d) = (tour[j], tour[(j + 1) % n]);
            let gain = distances[[a, b]] + distances[[c, d]] - distances[[a, c]] - distances[[b, d]];
            if gain > best_gain {
                best_gain = gain;
                best = Some((i, j));
            }
        }
    }
    best
}

#[pyfunction]
pub(crate) fn tour_climb(py: Python<'_>, distances: PyReadonlyArray2<'_, f64>, mut tour: Vec<usize>) -> PyResult<Vec<usize>> {
    // as_array counts strides in whole f64 steps, so it would silently read the wrong values from a packed array.
    if !distances.is_contiguous() || !distances.data().is_aligned() {
        return Err(PyValueError::new_err("expected an aligned, contiguous matrix"));
    }
    let distances = distances.as_array();
    let n = tour.len();
    if n < 4 || distances.dim() != (n, n) {
        return Err(PyValueError::new_err("expected a matching square matrix and at least four cities"));
    }
    let mut seen = vec![false; n];
    for &city in &tour {
        if city >= n || seen[city] {
            return Err(PyValueError::new_err("expected a permutation of the city indices"));
        }
        seen[city] = true;
    }
    // Reversing a section only keeps its length on a symmetric matrix; on others the climb can loop forever.
    if (0..n).any(|i| (0..i).any(|j| distances[[i, j]] != distances[[j, i]])) {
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
