use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyString, PyTuple};

use super::kernel::GpKernel;
use super::tree::Node;

// Trees cross between Python and Rust as gp.py's nested tuples: (operation, *children), a str variable or a float constant.
impl GpKernel {
    pub(super) fn node_from_py(&self, object: &Bound<'_, PyAny>) -> PyResult<Node> {
        if let Ok(name) = object.downcast::<PyString>() {
            let name = name.to_str()?;
            let index = self
                .variables
                .iter()
                .position(|v| v == name)
                .ok_or_else(|| PyKeyError::new_err(name.to_string()))?;
            return Ok(Node::Var(index));
        }
        if let Ok(constant) = object.downcast::<PyFloat>() {
            return Ok(Node::Const(constant.value()));
        }
        let call = object.downcast::<PyTuple>()?;
        let name: String = call.get_item(0)?.extract()?;
        let op = self
            .names
            .iter()
            .position(|n| *n == name)
            .ok_or_else(|| PyKeyError::new_err(name.clone()))?;
        let children = (1..call.len())
            .map(|i| self.node_from_py(&call.get_item(i)?))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Node::Op(op, children))
    }

    pub(super) fn node_to_py<'py>(&self, py: Python<'py>, node: &Node) -> PyResult<Bound<'py, PyAny>> {
        Ok(match node {
            Node::Var(i) => PyString::new(py, &self.variables[*i]).into_any(),
            Node::Const(c) => PyFloat::new(py, *c).into_any(),
            Node::Op(op, children) => {
                let mut items = vec![PyString::new(py, &self.names[*op]).into_any()];
                for child in children {
                    items.push(self.node_to_py(py, child)?);
                }
                PyTuple::new(py, items)?.into_any()
            }
        })
    }
}
