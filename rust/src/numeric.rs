use numpy::{ndarray::Dimension, PyArray, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

// numpy's pairwise summation for float64 (blocks of 128, 8 accumulators), so sums match np.add.reduce
pub fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(0.0, |sum, &v| sum + v);
    }
    if n > 128 {
        let half = n / 2 - (n / 2) % 8;
        return pairwise_sum(&a[..half]) + pairwise_sum(&a[half..]);
    }
    let mut r = [0.0f64; 8];
    r.copy_from_slice(&a[..8]);
    let unrolled = n - n % 8;
    for block in a[8..unrolled].as_chunks::<8>().0 {
        for (acc, v) in r.iter_mut().zip(block) {
            *acc += v;
        }
    }
    let mut sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for v in &a[unrolled..] {
        sum += v;
    }
    sum
}

pub fn check_layout<D: Dimension>(array: &Bound<'_, PyArray<f64, D>>) -> PyResult<()> {
    let step = size_of::<f64>() as isize;
    if array.strides().iter().any(|stride| stride % step != 0) || !array.data().is_aligned() {
        return Err(PyValueError::new_err("expected an aligned float64 array, not a packed one"));
    }
    Ok(())
}
