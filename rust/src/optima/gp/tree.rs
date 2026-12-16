#[derive(Clone, PartialEq)]
pub(super) enum Node {
    Var(usize),
    Const(f64),
    Op(usize, Vec<Node>),
}

// Python's repr(float), which the climb's tie-break sorts on.
pub(super) fn py_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let scientific = format!("{:e}", x);
    let (mantissa, exponent) = scientific.split_once('e').unwrap();
    let exponent: i32 = exponent.parse().unwrap();
    let sign = if mantissa.starts_with('-') { "-" } else { "" };
    let digits: String = mantissa.chars().filter(|c| c.is_ascii_digit()).collect();
    if (-4..16).contains(&exponent) {
        let point = exponent + 1;
        let body = if point <= 0 {
            format!("0.{}{}", "0".repeat((-point) as usize), digits)
        } else if point as usize >= digits.len() {
            format!("{}{}.0", digits, "0".repeat(point as usize - digits.len()))
        } else {
            format!("{}.{}", &digits[..point as usize], &digits[point as usize..])
        };
        format!("{sign}{body}")
    } else {
        let mantissa = if digits.len() == 1 {
            digits.clone()
        } else {
            format!("{}.{}", &digits[..1], &digits[1..])
        };
        let exponent_sign = if exponent < 0 { "-" } else { "+" };
        format!("{sign}{mantissa}e{exponent_sign}{:02}", exponent.abs())
    }
}

pub(super) fn collect_constants(node: &Node, out: &mut Vec<f64>) {
    match node {
        Node::Const(c) => out.push(*c),
        Node::Op(_, children) => children.iter().for_each(|c| collect_constants(c, out)),
        Node::Var(_) => {}
    }
}

pub(super) fn replace(tree: &Node, path: &[usize], branch: &Node) -> Node {
    let Some((&head, rest)) = path.split_first() else {
        return branch.clone();
    };
    let Node::Op(op, children) = tree else { unreachable!() };
    let mut children = children.clone();
    children[head] = replace(&children[head], rest, branch);
    Node::Op(*op, children)
}
