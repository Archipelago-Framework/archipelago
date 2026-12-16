use std::sync::Arc;

use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;

use super::tree::{py_repr, Node};
use super::value::{apply, Primitive, Value};
use crate::numeric::pairwise_sum;

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Metric {
    Rmse,
    Mse,
    Mae,
}

// The values of a tree's nodes, so an edit only recomputes the path from the edited node to the root.
pub(super) struct Cached {
    pub(super) value: Value,
    pub(super) children: Vec<Cached>,
}

// The GP local search of analyses/optima/gp.py: scores trees and climbs them by steepest single-node edits.
#[pyclass(frozen)]
pub struct GpKernel {
    pub(super) columns: Vec<Arc<Vec<f64>>>,
    pub(super) y: Vec<f64>,
    pub(super) metric: Metric,
    pub(super) invalid: f64,
    pub(super) names: Vec<String>,
    pub(super) primitives: Vec<Primitive>,
    pub(super) arity: Vec<usize>,
    pub(super) variables: Vec<String>,
}

impl GpKernel {
    pub(super) fn apply(&self, op: usize, args: &[&Value]) -> Value {
        apply(self.primitives[op], args)
    }

    pub(super) fn evaluate(&self, node: &Node) -> Value {
        match node {
            Node::Var(i) => Value::Rows(Arc::clone(&self.columns[*i])),
            Node::Const(c) => Value::Scalar(*c),
            Node::Op(op, children) => {
                let values: Vec<Value> = children.iter().map(|c| self.evaluate(c)).collect();
                self.apply(*op, &values.iter().collect::<Vec<_>>())
            }
        }
    }

    pub(super) fn cache(&self, node: &Node) -> Cached {
        match node {
            Node::Op(op, children) => {
                let children: Vec<Cached> = children.iter().map(|c| self.cache(c)).collect();
                let value = self.apply(*op, &children.iter().map(|c| &c.value).collect::<Vec<_>>());
                Cached { value, children }
            }
            leaf => Cached {
                value: self.evaluate(leaf),
                children: vec![],
            },
        }
    }

    // The root's value when the node at path takes the given value.
    pub(super) fn propagate(&self, tree: &Node, cached: &Cached, path: &[usize], value: Value) -> Value {
        let Some((&head, rest)) = path.split_first() else {
            return value;
        };
        let Node::Op(op, children) = tree else { unreachable!() };
        let child = self.propagate(&children[head], &cached.children[head], rest, value);
        let args: Vec<&Value> = cached
            .children
            .iter()
            .enumerate()
            .map(|(i, c)| if i == head { &child } else { &c.value })
            .collect();
        self.apply(*op, &args)
    }

    // score_rows in gp.py: the mean is numpy's pairwise sum divided by the row count.
    pub(super) fn score_value(&self, value: &Value, buffer: &mut Vec<f64>) -> f64 {
        buffer.clear();
        match value {
            Value::Scalar(s) => {
                if !s.is_finite() {
                    return self.invalid;
                }
                buffer.extend(self.y.iter().map(|y| s - y));
            }
            Value::Rows(rows) => {
                if !rows.iter().all(|x| x.is_finite()) {
                    return self.invalid;
                }
                buffer.extend(rows.iter().zip(&self.y).map(|(p, y)| p - y));
            }
        }
        match self.metric {
            Metric::Mae => buffer.iter_mut().for_each(|r| *r = r.abs()),
            _ => buffer.iter_mut().for_each(|r| *r *= *r),
        }
        let mut result = pairwise_sum(buffer) / self.y.len() as f64;
        if self.metric == Metric::Rmse {
            result = result.sqrt();
        }
        if result.is_finite() {
            result
        } else {
            self.invalid
        }
    }

    pub(super) fn text(&self, node: &Node) -> String {
        match node {
            Node::Var(i) => self.variables[*i].clone(),
            Node::Const(c) => py_repr(*c),
            Node::Op(op, children) => {
                let parts: Vec<String> = children.iter().map(|c| self.text(c)).collect();
                format!("{}({})", self.names[*op], parts.join(","))
            }
        }
    }
}

#[pymethods]
impl GpKernel {
    #[new]
    fn new(
        columns: Vec<Vec<f64>>,
        y: Vec<f64>,
        metric: &str,
        invalid: f64,
        names: Vec<String>,
        arity: Vec<usize>,
        variables: Vec<String>,
    ) -> PyResult<Self> {
        let metric = match metric {
            "rmse" => Metric::Rmse,
            "mse" => Metric::Mse,
            "mae" => Metric::Mae,
            _ => return Err(PyValueError::new_err(format!("unknown metric {metric:?}"))),
        };
        let primitives = names
            .iter()
            .map(|n| Primitive::from_name(n).ok_or_else(|| PyKeyError::new_err(n.clone())))
            .collect::<PyResult<_>>()?;
        Ok(GpKernel {
            columns: columns.into_iter().map(Arc::new).collect(),
            y,
            metric,
            invalid,
            names,
            primitives,
            arity,
            variables,
        })
    }

    fn score(&self, tree: &Bound<'_, PyAny>) -> PyResult<f64> {
        let node = self.node_from_py(tree)?;
        Ok(self.score_value(&self.evaluate(&node), &mut Vec::with_capacity(self.y.len())))
    }

    fn climb<'py>(&self, py: Python<'py>, tree: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let node = self.node_from_py(tree)?;
        let climbed = py.allow_threads(|| self.climb_tree(node));
        self.node_to_py(py, &climbed)
    }
}
