//! 反向自动微分：GradFn 节点图 + AccumulateGrad 叶子累积。
//!
//! 对照 PyTorch autograd：前向执行时同步记录反向节点（`grad_fn`），
//! 输出张量持有入边；叶子参数挂 `AccumulateGrad` 节点，上游梯度流入后
//! 累加进参数 `.grad`；引擎按拓扑逆序从根（loss）向叶子传播链式法则。
//! 图每次迭代重建，支持任意控制流（骨架阶段节点由 `record` 逐条登记）。

use crate::pipeline::context::Context;
use crate::prof::parameter::ParameterSet;
use crate::std::error::Result;
use crate::tensor::TensorView;
use std::collections::HashMap;

/// 局部反向函数：给定上游梯度与前向保存的中间量，算出对各输入的梯度。
pub trait GradFn: Send + Sync {
    fn name(&self) -> &str;

    /// `grad_out`：本节点各输出的上游梯度；`saved`：前向保存的输入/中间量。
    /// 返回对各输入的梯度（顺序与节点入边一致）。
    fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>>;
}

/// 反向图边：指向某节点的第 `slot` 个输出。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GradEdge {
    pub node: usize,
    pub slot: usize,
}

/// 反向图节点。
pub struct GradNode {
    pub id: usize,
    pub func: Box<dyn GradFn>,
    pub inputs: Vec<GradEdge>,
    pub saved: Vec<TensorView>,
    /// 叶子参数名：非空时本节点为 `AccumulateGrad`，梯度累积进该参数。
    pub leaf_param: Option<String>,
}

/// 反向图：节点按前向记录顺序排列，逆序即反向拓扑序。
#[derive(Default)]
pub struct GradGraph {
    nodes: Vec<GradNode>,
    roots: Vec<GradEdge>,
}

impl GradGraph {
    /// 记录一个普通算子反向节点，返回节点 id。
    pub fn record(
        &mut self,
        func: Box<dyn GradFn>,
        inputs: Vec<GradEdge>,
        saved: Vec<TensorView>,
    ) -> usize {
        let id = self.nodes.len();
        self.nodes.push(GradNode {
            id,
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
            id,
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
    pub fn backward(
        &self,
        root_grad: &[TensorView],
        params: &mut ParameterSet,
        _ctx: &Context,
    ) -> Result<()> {
        // node_id -> 各输出槽位已收到的上游梯度列表（多路径汇聚时按分量累加）。
        let mut grads: HashMap<usize, Vec<Vec<TensorView>>> = HashMap::new();
        for (edge, g) in self.roots.iter().zip(root_grad.iter()) {
            grads.entry(edge.node).or_default().resize_with(1, Vec::new);
            grads.entry(edge.node).or_default()[edge.slot].push(g.clone());
        }

        for node in self.nodes.iter().rev() {
            let incoming = grads.remove(&node.id).unwrap_or_default();
            let grad_out: Vec<TensorView> = incoming
                .into_iter()
                .map(accumulate)
                .collect::<Result<Vec<_>>>()?;

            if let Some(param_name) = &node.leaf_param {
                // AccumulateGrad：梯度写入叶子参数槽（真实逐元素相加走内核）。
                if let Some(p) = params.get_mut(param_name) {
                    if let Some(g) = grad_out.into_iter().next() {
                        p.set_grad(Some(g));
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

/// 同一输出的多条上游梯度累加；骨架阶段保留首份，逐元素加法由注册内核完成。
fn accumulate(list: Vec<TensorView>) -> Result<TensorView> {
    list.into_iter()
        .next()
        .ok_or_else(|| crate::std::error::FrameError::InvalidState("empty gradient branch".into()))
}
