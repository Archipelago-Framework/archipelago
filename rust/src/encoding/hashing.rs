use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1};
use pyo3::prelude::*;

// encoding/hashing.py's feature_hash: signed hashing of element ids into dimension bins, scaled to unit length.
// The bins hold whole numbers, so their sum of squares doesn't depend on the order it is added in.
pub(crate) fn feature_hash(ids: &[u64], dimension: usize, seed: u64) -> Vec<f64> {
    let mut vector = vec![0.0; dimension];
    for &id in ids {
        let mixed = id.wrapping_mul(0x9E3779B97F4A7C15) ^ seed;
        vector[(mixed % dimension as u64) as usize] += if mixed >> 63 == 1 { -1.0 } else { 1.0 };
    }
    let norm = vector.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm > 0.0 {
        vector.iter_mut().for_each(|v| *v /= norm);
    }
    vector
}

pub(crate) fn sorted_unique(mut ids: Vec<u64>) -> Vec<u64> {
    ids.sort_unstable();
    ids.dedup();
    ids
}

// MinHash keys for many sets at once, as MinHasher.signature computes each: min over the set of (a * id + b) mod p, wrapping at 64 bits like numpy's uint64.
// An empty set gets p in every column.
#[pyfunction]
pub fn minhash<'py>(
    py: Python<'py>,
    sets: Vec<PyReadonlyArray1<'py, u64>>,
    a: PyReadonlyArray1<'py, u64>,
    b: PyReadonlyArray1<'py, u64>,
    prime: u64,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let (a, b) = (a.as_slice()?, b.as_slice()?);
    let sets: Vec<&[u64]> = sets.iter().map(|s| s.as_slice()).collect::<Result<_, _>>()?;
    let keys = py.allow_threads(|| {
        let mut keys = vec![prime as i64; sets.len() * a.len()];
        for (row, ids) in keys.chunks_exact_mut(a.len()).zip(&sets) {
            for (key, (&a, &b)) in row.iter_mut().zip(a.iter().zip(b)) {
                if let Some(lowest) = ids.iter().map(|&id| id.wrapping_mul(a).wrapping_add(b) % prime).min() {
                    *key = lowest as i64;
                }
            }
        }
        keys
    });
    Ok(numpy::ndarray::Array2::from_shape_vec((sets.len(), a.len()), keys)
        .unwrap()
        .into_pyarray(py))
}
