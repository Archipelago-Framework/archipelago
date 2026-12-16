use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::hashing::{feature_hash, sorted_unique};

// A genome's feature vector and its sorted element ids.
type Features<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<u64>>);

// The tokens of encoding/features.py's _TOKEN regex on ASCII text: a name, a number or a bracket or comma, skipping anything else.
fn tokens(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        let c = bytes[i];
        if c.is_ascii_alphabetic() || c == b'_' {
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
        } else if c.is_ascii_digit() || (c == b'-' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'.' {
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
        } else if matches!(c, b'(' | b')' | b',') {
            i += 1;
        } else {
            i += 1;
            continue;
        }
        out.push(&text[start..i]);
    }
    out
}

// encoding/features.py's subtree_shingles: every subtree of the expression as its own string.
fn shingles(tokens: &[&str], position: &mut usize, depth: usize, out: &mut Vec<String>) -> PyResult<String> {
    if depth > 10_000 {
        return Err(PyValueError::new_err("expression nests too deeply"));
    }
    let Some(&head) = tokens.get(*position) else {
        return Ok(String::new());
    };
    *position += 1;
    let node = if tokens.get(*position) == Some(&"(") {
        *position += 1;
        let mut args = Vec::new();
        while tokens.get(*position).is_some_and(|t| *t != ")") {
            args.push(shingles(tokens, position, depth + 1, out)?);
            if tokens.get(*position) == Some(&",") {
                *position += 1;
            }
        }
        if *position < tokens.len() {
            *position += 1;
        }
        format!("{head}({})", args.join(","))
    } else {
        head.to_string()
    };
    out.push(node.clone());
    Ok(node)
}

// ExpressionTreeAdapter.encode for ASCII text: the subtree shingles' blake2b ids and their feature hash.
#[pyfunction]
pub fn tree_features<'py>(py: Python<'py>, text: &str, seed: u64, dimension: usize) -> PyResult<Features<'py>> {
    let tokens = tokens(text);
    let mut found = Vec::new();
    shingles(&tokens, &mut 0, 0, &mut found)?;
    let mut salt = [0u8; 16];
    salt[..8].copy_from_slice(&seed.to_le_bytes());
    let mut params = blake2b_simd::Params::new();
    params.hash_length(8).salt(&salt);
    let ids = sorted_unique(
        found
            .iter()
            .map(|s| u64::from_le_bytes(params.hash(s.as_bytes()).as_bytes().try_into().unwrap()))
            .collect(),
    );
    Ok((feature_hash(&ids, dimension, seed).into_pyarray(py), ids.into_pyarray(py)))
}

// PermutationAdapter.encode: a tour's undirected edges as ids and their feature hash.
#[pyfunction]
pub fn tour_features<'py>(py: Python<'py>, tour: Vec<i64>, num_cities: i64, seed: u64, dimension: usize) -> Features<'py> {
    let ids = sorted_unique(
        (0..tour.len())
            .map(|i| {
                let (a, b) = (tour[i], tour[(i + 1) % tour.len()]);
                a.min(b).wrapping_mul(num_cities).wrapping_add(a.max(b)) as u64
            })
            .collect(),
    );
    (feature_hash(&ids, dimension, seed).into_pyarray(py), ids.into_pyarray(py))
}
