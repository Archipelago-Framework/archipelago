use numpy::ndarray::Dimension;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{IntoPyDict, PyDict, PyFloat},
};

pub(super) struct Cluster {
    pub label: usize,
    pub weight: f64,
    linear: Py<PyArray1<f64>>,
    square: f64,
    created: f64,
}

pub(super) struct State {
    pub clusters: Vec<Cluster>,
    centres: Py<PyArray2<f64>>,
    try_nearest: bool,
    nearest: Py<PyAny>,
    radius: Py<PyAny>,
    threshold: f64,
    lambda: f64,
    reference: f64,
    period: f64,
    next_prune: f64,
    created: usize,
    potential: usize,
    outlier: usize,
}

// LLVM can replace 2.0.powf(x) with exp2(x), which rounds differently from Python.
fn power(py: Python<'_>, exponent: f64) -> PyResult<f64> {
    PyFloat::new(py, 2.0).pow(exponent, py.None())?.extract()
}

fn faded(weight: f64, threshold: f64, numerator: f64, denominator: f64) -> bool {
    let cutoff = if denominator == 0.0 { threshold } else { numerator / denominator };
    weight < threshold && weight < cutoff
}

pub(super) type Snapshot = (usize, f64, Py<PyArray1<f64>>, f64, f64);

fn clear_nearest(centres: &[f64], point: &[f64]) -> Option<usize> {
    if point.is_empty() || centres.is_empty() {
        return None;
    }
    // Both paths sum the same rounded squares. Each term passes through at most k = d - 1
    // additions per reduction. Their ratio is bounded below by (1 - u)^(2k) >= 1 - k*EPSILON,
    // where u = EPSILON/2. The same bound holds in reverse.
    let factor = 1.0 - (point.len() - 1) as f64 * f64::EPSILON;
    if factor <= 0.0 {
        return None;
    }
    let mut index = 0;
    let (mut best, mut second) = (f64::INFINITY, f64::INFINITY);
    for (i, centre) in centres.chunks_exact(point.len()).enumerate() {
        let distance: f64 = centre.iter().zip(point).map(|(a, b)| (a - b) * (a - b)).sum();
        if !distance.is_finite() || distance.is_subnormal() {
            return None;
        }
        if distance < best {
            second = best;
            best = distance;
            index = i;
        } else if distance < second {
            second = distance;
        }
    }
    // Round the endpoints outwards and compare norms, since sqrt can turn a gap into a tie.
    let upper = (best / factor).next_up();
    let lower = (second * factor).next_down();
    (lower > 0.0 && upper.sqrt() < lower.sqrt()).then_some(index)
}

impl State {
    pub fn new(py: Python<'_>, dimension: usize, timing: (f64, f64, f64), threshold: f64, nearest: Py<PyAny>, radius: Py<PyAny>) -> Self {
        let (reference, lambda, period) = timing;
        Self {
            clusters: Vec::new(),
            centres: PyArray2::zeros(py, [64, dimension], false).unbind(),
            try_nearest: true,
            nearest,
            radius,
            threshold,
            lambda,
            reference,
            period,
            next_prune: reference + period,
            created: 0,
            potential: 0,
            outlier: 0,
        }
    }

    // Labels come in signed: Python treats a negative one as a cluster that isn't there.
    pub fn position(&self, label: i64) -> Option<usize> {
        let label = usize::try_from(label).ok()?;
        self.clusters.binary_search_by_key(&label, |c| c.label).ok()
    }

    pub fn scale(&self, py: Python<'_>, now: f64) -> PyResult<f64> {
        power(py, -self.lambda * (now - self.reference))
    }

    fn search(&self, point: &Bound<'_, PyArray1<f64>>, weight: f64, epsilon: f64) -> PyResult<Option<usize>> {
        if self.clusters.is_empty() {
            return Ok(None);
        }
        let py = point.py();
        let accepts = |index: usize| {
            let c = self.clusters.get(index).ok_or_else(|| PyValueError::new_err("invalid candidate index"))?;
            self.radius
                .call1(py, (c.weight, &c.linear, c.square, point, weight, epsilon))?
                .is_truthy(py)
        };
        let live = self.clusters.len();
        let first = if self.try_nearest {
            let centres = self.centres.bind(py).try_readonly()?;
            let point = point.try_readonly()?;
            let rows = &centres.as_slice()?[..live * point.len()];
            point.as_slice().ok().and_then(|row| clear_nearest(rows, row))
        } else {
            None
        };
        if let Some(index) = first {
            if accepts(index)? {
                return Ok(first);
            }
        }
        let order = self.nearest.call1(py, (&self.centres, live, point))?;
        for &index in order.downcast_bound::<PyArray1<isize>>(py)?.try_readonly()?.as_slice()? {
            let index = index as usize;
            if Some(index) != first && accepts(index)? {
                return Ok(Some(index));
            }
        }
        Ok(None)
    }

    pub fn insert(
        &mut self,
        point: &Bound<'_, PyArray1<f64>>,
        now: f64,
        weight: f64,
        epsilon: f64,
        preferred: Option<usize>,
    ) -> PyResult<(usize, bool)> {
        let py = point.py();
        let (capacity, dimension) = self.centres.bind(py).dims().into_pattern();
        if point.len() != dimension {
            return Err(PyValueError::new_err("point dimension does not match DenStream"));
        }
        let inflated = weight * power(py, self.lambda * (now - self.reference))?;
        let target = match preferred {
            Some(index) => Some(index),
            None => {
                let found = self.search(point, inflated, epsilon)?;
                // Avoid two scans per point when observations keep forming new clusters.
                self.try_nearest = found.is_some();
                found
            }
        };
        let square = point.matmul(point)?.extract::<f64>()?;
        let index = if let Some(index) = target {
            if self.clusters[index].weight * self.scale(py, now)? >= self.threshold {
                self.potential += 1;
            } else {
                self.outlier += 1;
            }
            index
        } else {
            let index = self.clusters.len();
            if index == capacity {
                let larger = PyArray2::zeros(py, [capacity * 2, dimension], false);
                larger.try_readwrite()?.as_slice_mut()?[..capacity * dimension].copy_from_slice(self.centres.bind(py).try_readonly()?.as_slice()?);
                self.centres = larger.unbind();
            }
            self.clusters.push(Cluster {
                label: self.created,
                weight: 0.0,
                linear: PyArray1::zeros(py, dimension, false).unbind(),
                square: 0.0,
                created: now,
            });
            self.created += 1;
            index
        };
        let c = &mut self.clusters[index];
        c.weight += inflated;
        c.square += square * inflated;
        let mut centres = self.centres.bind(py).try_readwrite()?;
        let mut linear = c.linear.bind(py).try_readwrite()?;
        let point = point.try_readonly()?;
        for ((sum, centre), x) in linear
            .as_slice_mut()?
            .iter_mut()
            .zip(centres.as_array_mut().row_mut(index))
            .zip(point.as_array())
        {
            *sum += x * inflated;
            *centre = *sum / c.weight;
        }
        Ok((c.label, target.is_none()))
    }

    pub fn rescale(&mut self, py: Python<'_>, now: f64) -> PyResult<()> {
        let scale = self.scale(py, now)?;
        for c in &mut self.clusters {
            c.weight *= scale;
            c.square *= scale;
            for x in c.linear.bind(py).try_readwrite()?.as_slice_mut()? {
                *x *= scale;
            }
        }
        self.reference = now;
        Ok(())
    }

    pub fn change_decay(&mut self, py: Python<'_>, now: f64, lambda: f64, period: f64) -> PyResult<()> {
        self.rescale(py, now)?;
        self.lambda = lambda;
        self.period = period;
        self.next_prune = now + period;
        Ok(())
    }

    pub fn prune(&mut self, py: Python<'_>, now: f64) -> PyResult<Option<Vec<usize>>> {
        if now < self.next_prune {
            return Ok(None);
        }
        let mut gone = Vec::new();
        let scale = self.scale(py, now)?;
        let denominator = power(py, -self.lambda * self.period)? - 1.0;
        for c in &self.clusters {
            let weight = c.weight * scale;
            if weight >= self.threshold {
                continue;
            }
            let numerator = power(py, -self.lambda * (now - c.created + self.period))? - 1.0;
            if faded(weight, self.threshold, numerator, denominator) {
                gone.push(c.label);
            }
        }
        let mut removed = gone.iter().peekable();
        self.clusters.retain(|c| removed.next_if_eq(&&c.label).is_none());
        self.rescale(py, now)?;
        self.next_prune = now + self.period;
        let mut centres = self.centres.bind(py).try_readwrite()?;
        for (c, row) in self.clusters.iter().zip(centres.as_array_mut().rows_mut()) {
            for (centre, sum) in row.into_iter().zip(c.linear.bind(py).try_readonly()?.as_slice()?) {
                *centre = sum / c.weight;
            }
        }
        Ok(Some(gone))
    }

    pub fn snapshot(&self, py: Python<'_>) -> PyResult<Vec<Snapshot>> {
        self.clusters
            .iter()
            .map(|c| {
                Ok((
                    c.label,
                    c.weight,
                    c.linear.bind(py).try_readonly()?.as_array().to_owned().into_pyarray(py).unbind(),
                    c.square,
                    c.created,
                ))
            })
            .collect()
    }

    // A dict in the Python code's order, since the dashboard lists the counts in the order they arrive.
    pub fn counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        [
            ("micro_clusters_created", self.created),
            ("micro_clusters_pruned", self.created - self.clusters.len()),
            ("merges_into_potential", self.potential),
            ("merges_into_outlier", self.outlier),
            ("micro_clusters_surviving", self.clusters.len()),
        ]
        .into_py_dict(py)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_unambiguous_minima_skip_numpy() {
        assert_eq!(clear_nearest(&[3.0, 1.0, 2.0], &[0.0]), Some(1));
        assert_eq!(clear_nearest(&[-1.0, 1.0], &[0.0]), None);
        assert_eq!(clear_nearest(&[1.0, 1.0 + f64::EPSILON], &[0.0]), None);
        assert_eq!(clear_nearest(&[0.0, 1e-160], &[0.0]), None);
        assert_eq!(clear_nearest(&[0.0, f64::MAX], &[0.0]), None);
    }

    #[test]
    fn allow_resolvable_gaps_but_defer_rounded_ties() {
        let mut centres = [0.0; 128];
        centres[0] = 1.0;
        centres[64] = 1.0 + 128.0 * f64::EPSILON;
        assert_eq!(clear_nearest(&centres, &[0.0; 64]), Some(0));
        centres[64] = 1.0;
        centres[65] = f64::EPSILON.sqrt();
        assert_eq!(clear_nearest(&centres, &[0.0; 64]), None);
        assert_eq!(clear_nearest(&[1e-155, 2e-155], &[0.0]), None);
    }

    #[test]
    fn prune_only_below_cutoff() {
        assert!(!faded(1.0, 5.0, -0.2, -0.2));
        assert!(faded(1.0, 5.0, -0.3, -0.2));
        assert!(!faded(5.0, 5.0, -0.7, -0.1));
        assert!(faded(0.4, 0.5, 0.0, 0.0));
    }
}
