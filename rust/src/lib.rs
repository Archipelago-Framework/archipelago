use pyo3::prelude::*;

mod numeric;

mod encoding {
    pub mod features;
    pub mod hashing;
}

mod optima {
    pub mod gp {
        mod climb;
        mod convert;
        mod kernel;
        mod tree;
        mod value;

        pub use kernel::GpKernel;
    }

    pub mod tsp {
        mod climb;

        pub(crate) use climb::tour_climb;
    }
}

#[pymodule]
fn archipelago_kernels(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(optima::tsp::tour_climb, m)?)?;
    m.add_class::<optima::gp::GpKernel>()?;
    m.add_function(wrap_pyfunction!(encoding::hashing::minhash, m)?)?;
    m.add_function(wrap_pyfunction!(encoding::features::tree_features, m)?)?;
    m.add_function(wrap_pyfunction!(encoding::features::tour_features, m)?)?;
    Ok(())
}
