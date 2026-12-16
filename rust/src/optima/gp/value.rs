use std::sync::Arc;

// A subtree's value: a scalar for a constant subtree, otherwise one value per training row.
#[derive(Clone)]
pub(super) enum Value {
    Scalar(f64),
    Rows(Arc<Vec<f64>>),
}

#[derive(Clone, Copy)]
pub(super) enum Primitive {
    Sin,
    Cos,
    Exp,
    Log,
    Neg,
    Sqrt,
    Square,
    Abs,
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
}

impl Primitive {
    pub(super) fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "sin" => Self::Sin,
            "cos" => Self::Cos,
            "exp" => Self::Exp,
            "log" => Self::Log,
            "neg" => Self::Neg,
            "sqrt" => Self::Sqrt,
            "square" => Self::Square,
            "abs" => Self::Abs,
            "add" => Self::Add,
            "sub" => Self::Sub,
            "mul" => Self::Mul,
            "div" => Self::Div,
            "min" => Self::Min,
            "max" => Self::Max,
            _ => return None,
        })
    }
}

#[inline(always)]
fn map1(x: &Value, f: impl Fn(f64) -> f64) -> Value {
    match x {
        Value::Scalar(x) => Value::Scalar(f(*x)),
        Value::Rows(xs) => Value::Rows(Arc::new(xs.iter().map(|&x| f(x)).collect())),
    }
}

#[inline(always)]
fn map2(a: &Value, b: &Value, f: impl Fn(f64, f64) -> f64) -> Value {
    match (a, b) {
        (Value::Scalar(a), Value::Scalar(b)) => Value::Scalar(f(*a, *b)),
        (Value::Scalar(a), Value::Rows(bs)) => Value::Rows(Arc::new(bs.iter().map(|&b| f(*a, b)).collect())),
        (Value::Rows(xs), Value::Scalar(b)) => Value::Rows(Arc::new(xs.iter().map(|&a| f(a, *b)).collect())),
        (Value::Rows(xs), Value::Rows(bs)) => Value::Rows(Arc::new(xs.iter().zip(bs.iter()).map(|(&a, &b)| f(a, b)).collect())),
    }
}

// Each primitive works like its numpy expression in analyses/optima/gp.py.
pub(super) fn apply(primitive: Primitive, args: &[&Value]) -> Value {
    match primitive {
        Primitive::Sin => map1(args[0], f64::sin),
        Primitive::Cos => map1(args[0], f64::cos),
        Primitive::Exp => map1(args[0], |x| x.clamp(-60.0, 60.0).exp()),
        Primitive::Log => map1(args[0], |x| if x.abs() < 1e-12 { 0.0 } else { x.abs().ln() }),
        Primitive::Neg => map1(args[0], |x| -x),
        Primitive::Sqrt => map1(args[0], |x| x.abs().sqrt()),
        Primitive::Square => map1(args[0], |x| x * x),
        Primitive::Abs => map1(args[0], f64::abs),
        Primitive::Add => map2(args[0], args[1], |a, b| a + b),
        Primitive::Sub => map2(args[0], args[1], |a, b| a - b),
        Primitive::Mul => map2(args[0], args[1], |a, b| a * b),
        Primitive::Div => map2(args[0], args[1], |a, b| if b.abs() < 1e-12 { 1.0 } else { a / b }),
        Primitive::Min => map2(args[0], args[1], |a, b| if a < b || a.is_nan() { a } else { b }),
        Primitive::Max => map2(args[0], args[1], |a, b| if a > b || a.is_nan() { a } else { b }),
    }
}
