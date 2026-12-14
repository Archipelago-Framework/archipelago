use rayon::prelude::*;

use super::kernel::{Cached, GpKernel};
use super::tree::{collect_constants, replace, Node};
use super::value::Value;

#[derive(Clone, Copy)]
enum Edit {
    Swap(usize),
    Promote(usize),
    Leaf(usize),
}

impl GpKernel {
    // Every node with its path, in the order gp.py's _paths visits them.
    fn sites<'a>(node: &'a Node, cached: &'a Cached, path: &mut Vec<usize>, out: &mut Vec<(Vec<usize>, &'a Node, &'a Cached)>) {
        out.push((path.clone(), node, cached));
        if let Node::Op(_, children) = node {
            for (i, (child, child_cached)) in children.iter().zip(&cached.children).enumerate() {
                path.push(i);
                Self::sites(child, child_cached, path, out);
                path.pop();
            }
        }
    }

    // The single-node edits at one node, in the order gp.py tries them: swap the operation, promote a child, or swap a leaf.
    fn edits(&self, node: &Node, leaves: &[Node]) -> Vec<Edit> {
        match node {
            Node::Op(op, children) => (0..self.names.len())
                .filter(|&other| self.arity[other] == children.len() && other != *op)
                .map(Edit::Swap)
                .chain((0..children.len()).map(Edit::Promote))
                .collect(),
            leaf => (0..leaves.len()).filter(|&i| leaves[i] != *leaf).map(Edit::Leaf).collect(),
        }
    }

    // The edited node's value, from the values already cached below it.
    fn edit_value(&self, edit: Edit, cached: &Cached, leaves: &[Node]) -> Value {
        match edit {
            Edit::Swap(op) => self.apply(op, &cached.children.iter().map(|c| &c.value).collect::<Vec<_>>()),
            Edit::Promote(i) => cached.children[i].value.clone(),
            Edit::Leaf(i) => self.evaluate(&leaves[i]),
        }
    }

    fn edited_node(node: &Node, edit: Edit, leaves: &[Node]) -> Node {
        match (edit, node) {
            (Edit::Swap(op), Node::Op(_, children)) => Node::Op(op, children.clone()),
            (Edit::Promote(i), Node::Op(_, children)) => children[i].clone(),
            (Edit::Leaf(i), _) => leaves[i].clone(),
            _ => unreachable!(),
        }
    }

    pub(super) fn climb_tree(&self, tree: Node) -> Node {
        let mut constants = Vec::new();
        collect_constants(&tree, &mut constants);
        constants.retain(|c| ![-1.0, 0.0, 1.0].contains(c));
        constants.sort_by(|a, b| a.partial_cmp(b).unwrap());
        constants.dedup();
        let mut leaves: Vec<Node> = (0..self.variables.len()).map(Node::Var).collect();
        leaves.extend([-1.0, 0.0, 1.0].into_iter().chain(constants).map(Node::Const));

        let mut current = tree;
        loop {
            let cached = self.cache(&current);
            let current_score = self.score_value(&cached.value, &mut Vec::with_capacity(self.y.len()));
            let mut sites = Vec::new();
            Self::sites(&current, &cached, &mut Vec::new(), &mut sites);
            let edits: Vec<(usize, Edit)> = sites
                .iter()
                .enumerate()
                .flat_map(|(site, (_, node, _))| self.edits(node, &leaves).into_iter().map(move |edit| (site, edit)))
                .collect();
            // Each edit is scored on its own, and the choice below doesn't depend on order, so threads don't change the result.
            let scores: Vec<f64> = edits
                .par_iter()
                .map_init(
                    || Vec::with_capacity(self.y.len()),
                    |buffer, &(site, edit)| {
                        let (path, _, site_cached) = &sites[site];
                        let value = self.propagate(&current, &cached, path, self.edit_value(edit, site_cached, &leaves));
                        self.score_value(&value, buffer)
                    },
                )
                .collect();
            let lowest = scores.iter().copied().fold(f64::INFINITY, f64::min);
            if edits.is_empty() || lowest >= current_score - 1e-12 {
                return current;
            }
            let mut best: Option<(String, Node)> = None;
            for (&(site, edit), score) in edits.iter().zip(&scores) {
                if *score == lowest {
                    let (path, node, _) = &sites[site];
                    let edited = replace(&current, path, &Self::edited_node(node, edit, &leaves));
                    let text = self.text(&edited);
                    if best.as_ref().is_none_or(|(best_text, _)| text < *best_text) {
                        best = Some((text, edited));
                    }
                }
            }
            current = best.unwrap().1;
        }
    }
}
