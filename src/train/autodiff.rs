//! 反向自动微分：GradFn 节点图 + AccumulateGrad 叶子累积。
//!
//! 对照 PyTorch autograd：前向执行时同步记录反向节点（`grad_fn`），
//! 输出张量持有入边；叶子参数挂 `AccumulateGrad` 节点，上游梯度流入后
//! 累加进参数 `.grad`；引擎按拓扑逆序从根（loss）向叶子传播链式法则。
//! 图每次迭代重建，支持任意控制流（骨架阶段节点由 `record` 逐条登记）。

use crate::contract::{ExecutionContext, KernelRegistry};
use crate::prof::operator::OpKind;
use crate::prof::parameter::ParameterSet;
use crate::std::error::{FrameError, Result};
use crate::std::shape::MemoryLayout;
use crate::tensor::{first_view, TensorView};
use std::collections::HashMap;

/// 局部反向函数：与前向算子同族的 adjoint 契约
/// （见 [`crate::prof::operator::Adjoint`]）。
///
/// 保留 `GradFn` 命名作为反向图侧别名；前向内核经 `Operator::adjoint` 挂出同一实现。
pub use crate::prof::operator::Adjoint as GradFn;

/// 反向图边：指向某节点的第 `slot` 个输出。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GradEdge {
    pub node: usize,
    pub slot: usize,
}

/// 反向图节点；节点下标即图身份（见 [`GradEdge::node`]）。
pub struct GradNode {
    func: Box<dyn GradFn>,
    inputs: Vec<GradEdge>,
    saved: Vec<TensorView>,
    /// 叶子参数名：非空时本节点为 `AccumulateGrad`，梯度累积进该参数。
    leaf_param: Option<String>,
}

/// 反向图：节点按前向记录顺序排列，逆序即反向拓扑序。
#[derive(Default)]
pub struct GradGraph {
    nodes: Vec<GradNode>,
    roots: Vec<GradEdge>,
}

impl GradGraph {
    /// 记录一个普通算子反向节点，返回节点 id（节点下标）。
    pub fn record(
        &mut self,
        func: Box<dyn GradFn>,
        inputs: Vec<GradEdge>,
        saved: Vec<TensorView>,
    ) -> usize {
        let id = self.nodes.len();
        self.nodes.push(GradNode {
            func,
            inputs,
            saved,
            leaf_param: None,
        });
        id
    }

    /// 记录叶子累积节点（AccumulateGrad），绑定参数名。
    pub fn record_leaf(&mut self, param_name: String) -> usize {
        let id = self.nodes.len();
        self.nodes.push(GradNode {
            func: Box::new(AccumulateGrad),
            inputs: Vec::new(),
            saved: Vec::new(),
            leaf_param: Some(param_name),
        });
        id
    }

    pub fn set_root(&mut self, edge: GradEdge) {
        self.roots.push(edge);
    }

    /// 反向传播：从根梯度出发，逆序遍历节点，把梯度累积到叶子参数。
    ///
    /// 多路径汇聚的梯度经注册表 `Add` 内核逐元素累加；叶子参数已有梯度时同样累加，
    /// 不再取首份或覆盖丢弃。
    pub fn backward(
        &self,
        root_grad: &[TensorView],
        params: &mut ParameterSet,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
    ) -> Result<()> {
        // node_id -> 各输出槽位已收到的上游梯度列表（多路径汇聚时按分量累加）。
        if root_grad.len() != self.roots.len() {
            return Err(FrameError::InvalidState(format!(
                "backward root grad count {} != graph roots {}",
                root_grad.len(),
                self.roots.len()
            )));
        }
        let mut grads: HashMap<usize, Vec<Vec<TensorView>>> = HashMap::new();
        for (edge, g) in self.roots.iter().zip(root_grad.iter()) {
            let slots = grads.entry(edge.node).or_default();
            if slots.len() <= edge.slot {
                slots.resize_with(edge.slot + 1, Vec::new);
            }
            slots[edge.slot].push(g.clone());
        }

        for (index, node) in self.nodes.iter().enumerate().rev() {
            let incoming = grads.remove(&index).unwrap_or_default();
            let grad_out: Vec<TensorView> = incoming
                .into_iter()
                .map(|list| accumulate(list, ctx, registry))
                .collect::<Result<Vec<_>>>()?;

            if let Some(param_name) = &node.leaf_param {
                // AccumulateGrad：梯度累积进叶子参数槽；已有梯度经 Add 内核叠加。
                if let Some(p) = params.get_mut(param_name) {
                    let g = grad_out.into_iter().next().ok_or_else(|| {
                        FrameError::InvalidState("empty leaf gradient branch".into())
                    })?;
                    match p.grad().cloned() {
                        Some(existing) => {
                            let summed = add_views(ctx, registry, existing, g)?;
                            p.set_grad(Some(summed));
                        }
                        None => p.set_grad(Some(g)),
                    }
                }
                continue;
            }

            let grad_inputs = node.func.apply(&grad_out, &node.saved)?;
            for (edge, g) in node.inputs.iter().zip(grad_inputs) {
                let slots = grads.entry(edge.node).or_default();
                if slots.len() <= edge.slot {
                    slots.resize_with(edge.slot + 1, Vec::new);
                }
                slots[edge.slot].push(g);
            }
        }
        Ok(())
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
}

/// 叶子累积节点：吸收上游梯度，不再向下游传播。
struct AccumulateGrad;

impl GradFn for AccumulateGrad {
    fn name(&self) -> &str {
        "AccumulateGrad"
    }

    fn apply(&self, _grad_out: &[TensorView], _saved: &[TensorView]) -> Result<Vec<TensorView>> {
        Ok(Vec::new())
    }
}

/// 逐元素相加两个同形同精度视图；形状 / 精度不符提前报错，不静默广播或降级。
fn add_views(
    ctx: &dyn ExecutionContext,
    registry: &dyn KernelRegistry,
    a: TensorView,
    b: TensorView,
) -> Result<TensorView> {
    if a.shape() != b.shape() {
        return Err(FrameError::shape_mismatch(
            a.shape().dims(),
            b.shape().dims(),
        ));
    }
    if a.dtype() != b.dtype() {
        return Err(FrameError::UnsupportedDtype(b.dtype().as_str()));
    }
    let outs = registry.run(OpKind::Add, ctx, &[a, b], MemoryLayout::RowMajor)?;
    first_view(outs, "gradient accumulate")
}

/// 同一输出的多条上游梯度经 Add 内核逐元素累加；空分支报内部状态错误。
fn accumulate(
    list: Vec<TensorView>,
    ctx: &dyn ExecutionContext,
    registry: &dyn KernelRegistry,
) -> Result<TensorView> {
    let mut iter = list.into_iter();
    let mut acc = iter
        .next()
        .ok_or_else(|| FrameError::InvalidState("empty gradient branch".into()))?;
    for g in iter {
        acc = add_views(ctx, registry, acc, g)?;
    }
    Ok(acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prof::parameter::ParameterSet;
    use crate::test::{fixture_cpu_ctx, fixture_f32, fixture_reference_registry};

    struct NoopAdjoint;

    impl GradFn for NoopAdjoint {
        fn name(&self) -> &str {
            "noop"
        }

        fn apply(
            &self,
            _grad_out: &[TensorView],
            _saved: &[TensorView],
        ) -> Result<Vec<TensorView>> {
            Ok(Vec::new())
        }
    }

    crate::rstest!(graph_record_counts_leaf_and_op_nodes, [] {
        let mut graph = GradGraph::default();
        let leaf = graph.record_leaf("x".into());
        let node = graph.record(
            Box::new(NoopAdjoint),
            vec![GradEdge { node: leaf, slot: 0 }],
            vec![],
        );
        assert_eq!(graph.node_count(), 2);
        let _ = node;
    });

    crate::rstest!(backward_rejects_root_grad_count_mismatch, [] {
        let mut graph = GradGraph::default();
        let nx = graph.record_leaf("x".into());
        let node = graph.record(
            Box::new(NoopAdjoint),
            vec![GradEdge { node: nx, slot: 0 }],
            vec![],
        );
        graph.set_root(GradEdge { node, slot: 0 });

        let mut params = ParameterSet::new(Vec::new());
        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();
        let two = [
            fixture_f32(&[1], &[1.0]),
            fixture_f32(&[1], &[2.0]),
        ];
        assert!(graph.backward(&two, &mut params, &ctx, &registry).is_err());
    });
}
