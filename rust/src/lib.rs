use pyo3::prelude::*;

mod encoding {
    pub mod hashing;
}

#[pymodule]
fn archipelago_kernels(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encoding::hashing::minhash, m)?)?;
    Ok(())
}
