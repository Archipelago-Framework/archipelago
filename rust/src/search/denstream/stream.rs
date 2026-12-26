use super::state::{Snapshot, State};
use numpy::PyArray1;
use pyo3::prelude::*;
use std::collections::HashMap;

#[pyclass]
pub(crate) struct DenStream {
    state: State,
    fed: HashMap<i64, usize>,
    now: f64,
}

#[pymethods]
impl DenStream {
    #[new]
    fn new(py: Python<'_>, dimension: usize, lambda: f64, period: f64, threshold: f64, nearest: Py<PyAny>, radius: Py<PyAny>) -> Self {
        Self {
            state: State::new(py, dimension, (0.0, lambda, period), threshold, nearest, radius),
            fed: HashMap::new(),
            now: 0.0,
        }
    }

    fn insert(
        &mut self,
        point: &Bound<'_, PyArray1<f64>>,
        now: f64,
        epsilon: f64,
        cached: Option<usize>,
        group: Option<i64>,
    ) -> PyResult<(usize, &'static str, Option<Vec<usize>>)> {
        let (target, how) = if let Some(index) = cached.and_then(|label| self.state.position(label)) {
            (Some(index), "cache")
        } else if let Some(index) = group.and_then(|g| self.fed.get(&g)).and_then(|&label| self.state.position(label)) {
            (Some(index), "group")
        } else {
            (None, "search")
        };
        let (label, created) = self.state.insert(point, now, 1.0, epsilon, target)?;
        self.now = now;
        if let Some(group) = group {
            self.fed.insert(group, label);
        }
        let gone = self.state.prune(point.py(), now)?;
        Ok((label, if created { "new" } else { how }, gone))
    }

    fn alive(&self, label: usize) -> bool {
        self.state.position(label).is_some()
    }

    fn set_decay(&mut self, py: Python<'_>, lambda: f64, period: f64) -> PyResult<()> {
        self.state.change_decay(py, self.now, lambda, period)
    }

    fn weights(&self, py: Python<'_>) -> PyResult<std::collections::BTreeMap<usize, f64>> {
        let scale = self.state.scale(py, self.now)?;
        Ok(self.state.clusters.iter().map(|c| (c.label, c.weight * scale)).collect())
    }

    fn clusters(&self, py: Python<'_>) -> PyResult<Vec<Snapshot>> {
        self.state.snapshot(py)
    }

    fn counts(&self) -> HashMap<&'static str, usize> {
        self.state.counts()
    }
}
