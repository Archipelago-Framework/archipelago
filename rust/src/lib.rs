use pyo3::prelude::*;

mod encoding {
    pub mod features;
    pub mod hashing;
}

#[pymodule]
fn archipelago_kernels(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encoding::hashing::minhash, m)?)?;
    m.add_function(wrap_pyfunction!(encoding::features::tree_features, m)?)?;
    m.add_function(wrap_pyfunction!(encoding::features::tour_features, m)?)?;
    Ok(())
}
