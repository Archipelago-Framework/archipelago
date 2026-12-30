use super::state::{Snapshot, State};
use crate::numeric::check_layout;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

type Batch<'py> = (Vec<usize>, Vec<Snapshot>, Bound<'py, PyDict>);

#[pyfunction]
pub(crate) fn denstream_batch<'py>(
    points: &Bound<'py, PyArray2<f64>>,
    weights: PyReadonlyArray1<'_, f64>,
    times: PyReadonlyArray1<'_, f64>,
    params: (f64, f64, f64, f64),
    nearest: Py<PyAny>,
    radius: Py<PyAny>,
) -> PyResult<Batch<'py>> {
    let py = points.py();
    check_layout(points)?;
    check_layout(&weights)?;
    check_layout(&times)?;
    let (weights, times) = (weights.as_array(), times.as_array());
    let n = points.shape()[0];
    if weights.len() != n || times.len() != n {
        return Err(PyValueError::new_err("expected one weight and timestamp per point"));
    }
    let (epsilon, lambda, threshold, period) = params;
    let start = times.first().copied().unwrap_or_default();
    let mut state = State::new(py, points.shape()[1], (start, lambda, period), threshold, nearest, radius);
    let mut labels = Vec::with_capacity(n);
    for (i, (&weight, &now)) in weights.iter().zip(times).enumerate() {
        let row = points.get_item(i)?;
        let (label, _) = state.insert(row.downcast::<PyArray1<f64>>()?, now, weight, epsilon, None)?;
        labels.push(label);
        state.prune(py, now)?;
    }
    if let Some(&end) = times.last() {
        state.rescale(py, end)?;
    }
    Ok((labels, state.snapshot(py)?, state.counts(py)?))
}
