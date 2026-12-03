//! 自动图录制器：前向执行时同步把算子反向节点登记进 [`GradGraph`]。
//!
//! 对标 PyTorch `grad_fn` tape 与 Burn `AutodiffRecorder`：录制器持有待填图，一次选核既跑
//! 前向又取回内核 [`Adjoint`](crate::prof::operator::Adjoint)；入边由编排侧显式传入，输出边
//! 随节点回传。无反向钩子的算子登记为不反传的空节点，前向结果照常返回，推理轨不受影响。
//!
//! 分层：本模块只面向中立端口（[`KernelRegistry`] / [`ExecutionContext`] /
//! [`TensorView`]），不回引层装配或具体后端实现。

use crate::api::{ExecutionContext, KernelRegistry, Recorder};
use crate::dtype::DType;
use crate::identity::DeviceId;
use crate::prof::operator::OpKind;
use crate::prof::parameter::Parameter;
use crate::shape::{MemoryLayout, Shape};
use crate::std::error::{FrameError, Result};
use crate::storage::Storage;
use crate::tensor::{first_view, TensorView};

use super::{GradEdge, GradFn, GradGraph};

/// 不向下游反传的空反向节点：无 adjoint 钩子的算子 / 冻结输入占位，图拓扑保持完整。
struct NoopGrad;

impl GradFn for NoopGrad {
    fn name(&self) -> &str {
        "noop"
    }

    fn apply(&self, _grad_out: &[TensorView], _saved: &[TensorView]) -> Result<Vec<TensorView>> {
        Ok(Vec::new())
    }
}

/// 录制器：包装一张待填 [`GradGraph`]，按前向顺序登记叶子 / 算子节点 / 图根。
///
/// 图随每次训练步重建，录制器不跨步复用；边身份即节点下标 + 输出槽位，与 [`GradGraph`] 一致。
pub struct Trace {
    graph: GradGraph,
}

impl Default for Trace {
    fn default() -> Self {
        Self::new()
    }
}

impl Trace {
    pub fn new() -> Self {
        Self {
            graph: GradGraph::default(),
        }
    }

    /// 登记参数为 AccumulateGrad 叶子，返回其输出槽边。
    ///
    /// 可训练参数进入反传链；冻结参数不回流梯度，登记为不反传占位节点，前向值照常参与计算。
    pub fn leaf(&mut self, param: &Parameter) -> GradEdge {
        if param.requires_grad() {
            let node = self.graph.record_leaf(param.name().to_owned());
            GradEdge { node, slot: 0 }
        } else {
            let node = self
                .graph
                .record(Box::new(NoopGrad), Vec::new(), Vec::new());
            GradEdge { node, slot: 0 }
        }
    }

    /// 前向常量输入边：特征 / 常量不回流梯度，仅占图拓扑槽位，下游算子入边可对齐。
    pub fn constant(&mut self) -> GradEdge {
        let node = self
            .graph
            .record(Box::new(NoopGrad), Vec::new(), Vec::new());
        GradEdge { node, slot: 0 }
    }

    /// 跑一次前向并把反向节点登记进图；返回输出视图与其输出槽边。
    ///
    /// `inputs` 与 `input_edges` 一一对应；saved 快照为前向输入视图，供 adjoint 反传取用。
    /// 选中内核挂有 adjoint 时登记真实反向规则，否则退化为不反传空节点。
    pub fn forward_op<R: KernelRegistry + ?Sized>(
        &mut self,
        ctx: &dyn ExecutionContext,
        registry: &R,
        kind: OpKind,
        inputs: &[TensorView],
        input_edges: &[GradEdge],
    ) -> Result<(TensorView, GradEdge)> {
        let dtype = inputs.first().map(|t| t.dtype()).unwrap_or(DType::F32);
        let kernel = registry.select(
            kind.clone(),
            ctx.device(),
            dtype,
            MemoryLayout::RowMajor,
            inputs,
        )?;
        let adjoint = kernel.adjoint();
        let outputs = kernel.forward(ctx, inputs)?;
        let out = first_view(outputs, "trace op")?;
        let saved = inputs.to_vec();
        let func = adjoint.unwrap_or_else(|| Box::new(NoopGrad));
        let node = self.graph.record(func, input_edges.to_vec(), saved);
        Ok((out, GradEdge { node, slot: 0 }))
    }

    /// 把输出边登记为图根（损失输出）；根梯度在 [`GradGraph::backward`] 按登记顺序喂入。
    pub fn set_root(&mut self, edge: GradEdge) {
        self.graph.set_root(edge);
    }

    /// 交出已登记图；录制器在此之后不再可用。
    pub fn into_graph(self) -> GradGraph {
        self.graph
    }

    /// 已登记节点数（对账 / 自检锚点）。
    pub fn node_count(&self) -> usize {
        self.graph.node_count()
    }
}

impl Recorder for Trace {
    fn record_leaf(&mut self, param: &Parameter) -> crate::api::Edge {
        self.leaf(param).node
    }

    fn constant(&mut self) -> crate::api::Edge {
        self.constant().node
    }

    fn apply(
        &mut self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        kind: OpKind,
        inputs: &[TensorView],
        edges: &[crate::api::Edge],
    ) -> crate::std::error::Result<(TensorView, crate::api::Edge)> {
        let input_edges: Vec<GradEdge> = edges
            .iter()
            .map(|&node| GradEdge { node, slot: 0 })
            .collect();
        let (out, edge) = self.forward_op(ctx, registry, kind, inputs, &input_edges)?;
        Ok((out, edge.node))
    }

    fn set_root(&mut self, edge: crate::api::Edge) {
        self.set_root(GradEdge {
            node: edge,
            slot: 0,
        });
    }
}

/// 主机 f32 梯度列表装配为连续 F32 视图：损失梯度 `Vec<f32>` 接图根的适配入口。
///
/// 元素数与形状逐元素对账，不符报形状错误；设备取当前执行设备（主机参考轨为 CPU）。
pub fn gradient_view(dims: &[usize], elems: Vec<f32>, device: DeviceId) -> Result<TensorView> {
    let numel: usize = dims.iter().product();
    if numel != elems.len() {
        return Err(FrameError::shape_mismatch(dims, &[elems.len()]));
    }
    let storage = Storage::from_host_f32(elems, device);
    TensorView::contiguous(storage, Shape::new(dims))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prof::operator::OpKind;
    use crate::prof::parameter::{Parameter, ParameterSet};
    use crate::test::{
        assert_close, fixture_cpu_ctx, fixture_f32, fixture_reference_registry, read_f32,
    };
    use crate::train::LossConfig;
    use crate::train::LossKind;

    crate::rstest!(trace_linear_mse_backpropagates_weight_and_bias, [] {
        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();

        // 单样本 M=1：x[1,2]、W[2,2]、b[2]。
        let x = fixture_f32(&[1, 2], &[1.0, 2.0]);
        let w_view = fixture_f32(&[2, 2], &[1.0, 3.0, 2.0, 4.0]);
        let b_view = fixture_f32(&[2], &[0.5, -0.5]);
        let target = fixture_f32(&[2], &[1.0, 2.0]);

        let w = Parameter::trainable("w", w_view);
        let b = Parameter::trainable("b", b_view);
        let mut params = ParameterSet::new(vec![w, b]);

        let mut trace = Trace::new();
        let x_edge = trace.constant();
        let w_edge = trace.leaf(params.get("w").expect("w"));
        let b_edge = trace.leaf(params.get("b").expect("b"));

        let (z, z_edge) = trace
            .forward_op(
                &ctx,
                &registry,
                OpKind::Matmul,
                &[
                    x.clone(),
                    params.get("w").expect("w").tensor().clone(),
                ],
                &[x_edge, w_edge],
            )
            .expect("matmul forward");
        let (y, y_edge) = trace
            .forward_op(
                &ctx,
                &registry,
                OpKind::Add,
                &[z, params.get("b").expect("b").tensor().clone()],
                &[z_edge, b_edge],
            )
            .expect("bias add forward");
        trace.set_root(y_edge);

        let pred = read_f32(&y);
        let target_v = read_f32(&target);
        let loss = LossConfig::default();
        let grad = loss
            .regression_grad(&pred, &target_v)
            .expect("mse root grad");
        let root = gradient_view(&[1, 2], grad, ctx.device()).expect("root grad view");

        let graph = trace.into_graph();
        graph
            .backward(&[root], &mut params, &ctx, &registry)
            .expect("backward");

        // dY = y − t = [4.5, 8.5]（MSE、N=2）；dW[k,j] = x[k]·dY[j]。
        let dw = read_f32(params.get("w").expect("w").grad().expect("w grad"));
        assert_close(&dw, &[4.5, 8.5, 9.0, 17.0], 1e-5, "dW");
        // db[j] = Σ_M dY[j]，M=1 即 dY[j]。
        let db = read_f32(params.get("b").expect("b").grad().expect("b grad"));
        assert_close(&db, &[4.5, 8.5], 1e-5, "db");
    });

    crate::rstest!(trace_linear_batch_reduces_bias_and_accumulates_weight, [] {
        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();

        // 两样本 M=2：x[2,2]、W[2,2]、b[2]，验证 bias 跨行归约与 dW 跨样本累加。
        let x = fixture_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let w_view = fixture_f32(&[2, 2], &[1.0, 3.0, 2.0, 4.0]);
        let b_view = fixture_f32(&[2], &[0.5, -0.5]);
        let target = fixture_f32(&[2, 2], &[1.0, 2.0, 1.0, 2.0]);

        let w = Parameter::trainable("w", w_view);
        let b = Parameter::trainable("b", b_view);
        let mut params = ParameterSet::new(vec![w, b]);

        let mut trace = Trace::new();
        let x_edge = trace.constant();
        let w_edge = trace.leaf(params.get("w").expect("w"));
        let b_edge = trace.leaf(params.get("b").expect("b"));

        let (z, z_edge) = trace
            .forward_op(
                &ctx,
                &registry,
                OpKind::Matmul,
                &[
                    x.clone(),
                    params.get("w").expect("w").tensor().clone(),
                ],
                &[x_edge, w_edge],
            )
            .expect("matmul forward");
        let (y, y_edge) = trace
            .forward_op(
                &ctx,
                &registry,
                OpKind::Add,
                &[z, params.get("b").expect("b").tensor().clone()],
                &[z_edge, b_edge],
            )
            .expect("bias add forward");
        trace.set_root(y_edge);

        let pred = read_f32(&y);
        let target_v = read_f32(&target);
        let loss = LossConfig::default();
        let grad = loss
            .regression_grad(&pred, &target_v)
            .expect("mse root grad");
        let root = gradient_view(&[2, 2], grad, ctx.device()).expect("root grad view");

        let graph = trace.into_graph();
        graph
            .backward(&[root], &mut params, &ctx, &registry)
            .expect("backward");

        // MSE n=4，dY=0.5·(y−t)；dW 跨两样本累加，db 按行归约到偏置形状。
        let dw = read_f32(params.get("w").expect("w").grad().expect("w grad"));
        assert_close(&dw, &[18.0, 38.0, 25.5, 53.5], 1e-3, "dW batch");
        let db = read_f32(params.get("b").expect("b").grad().expect("b grad"));
        assert_close(&db, &[7.5, 15.5], 1e-3, "db batch");
    });

    crate::rstest!(trace_cross_entropy_root_grad_backpropagates_linear, [] {
        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();

        let x = fixture_f32(&[1, 2], &[1.0, 2.0]);
        let w_view = fixture_f32(&[2, 2], &[1.0, 3.0, 2.0, 4.0]);
        let b_view = fixture_f32(&[2], &[0.5, -0.5]);
        let w = Parameter::trainable("w", w_view);
        let b = Parameter::trainable("b", b_view);
        let mut params = ParameterSet::new(vec![w, b]);

        let mut trace = Trace::new();
        let x_edge = trace.constant();
        let w_edge = trace.leaf(params.get("w").expect("w"));
        let b_edge = trace.leaf(params.get("b").expect("b"));

        let (z, z_edge) = trace
            .forward_op(
                &ctx,
                &registry,
                OpKind::Matmul,
                &[x.clone(), params.get("w").expect("w").tensor().clone()],
                &[x_edge, w_edge],
            )
            .expect("matmul forward");
        let (y, y_edge) = trace
            .forward_op(
                &ctx,
                &registry,
                OpKind::Add,
                &[z, params.get("b").expect("b").tensor().clone()],
                &[z_edge, b_edge],
            )
            .expect("bias add forward");
        trace.set_root(y_edge);

        let pred = read_f32(&y);
        let loss = LossConfig {
            kind: LossKind::CrossEntropy,
            ..Default::default()
        };
        let dy = loss.classification_grad(&pred, 0).expect("ce root grad");
        let root = gradient_view(&[1, 2], dy.clone(), ctx.device()).expect("root view");

        let graph = trace.into_graph();
        graph
            .backward(&[root], &mut params, &ctx, &registry)
            .expect("backward");

        // 单样本链式法则：dW[i,j] = x[i]·dY[j]，db[j] = dY[j]。
        let dw = read_f32(params.get("w").expect("w").grad().expect("w grad"));
        assert_close(
            &dw,
            &[dy[0], dy[1], 2.0 * dy[0], 2.0 * dy[1]],
            1e-4,
            "dW ce",
        );
        let db = read_f32(params.get("b").expect("b").grad().expect("b grad"));
        assert_close(&db, &dy, 1e-4, "db ce");
    });

    crate::rstest!(trace_sequence_ce_root_grad_reduces_batch, [] {
        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();

        // 两样本 M=2、词表 V=2；tokens 长度 3 → 两个预测位置。
        let x = fixture_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let w_view = fixture_f32(&[2, 2], &[1.0, 3.0, 2.0, 4.0]);
        let b_view = fixture_f32(&[2], &[0.5, -0.5]);
        let w = Parameter::trainable("w", w_view);
        let b = Parameter::trainable("b", b_view);
        let mut params = ParameterSet::new(vec![w, b]);

        let mut trace = Trace::new();
        let x_edge = trace.constant();
        let w_edge = trace.leaf(params.get("w").expect("w"));
        let b_edge = trace.leaf(params.get("b").expect("b"));

        let (z, z_edge) = trace
            .forward_op(
                &ctx,
                &registry,
                OpKind::Matmul,
                &[x.clone(), params.get("w").expect("w").tensor().clone()],
                &[x_edge, w_edge],
            )
            .expect("matmul forward");
        let (y, y_edge) = trace
            .forward_op(
                &ctx,
                &registry,
                OpKind::Add,
                &[z, params.get("b").expect("b").tensor().clone()],
                &[z_edge, b_edge],
            )
            .expect("bias add forward");
        trace.set_root(y_edge);

        let pred = read_f32(&y);
        let tokens = [0u32, 1, 0];
        let loss = LossConfig {
            kind: LossKind::SequenceCe,
            ..Default::default()
        };
        let dy = loss
            .sequence_grad(&pred, &tokens, 2)
            .expect("sequence ce root grad");
        let root = gradient_view(&[2, 2], dy.clone(), ctx.device()).expect("root view");

        let graph = trace.into_graph();
        graph
            .backward(&[root], &mut params, &ctx, &registry)
            .expect("backward");

        // 批链式法则：dW[i,j] = Σ_m x[m,i]·dY[m,j]，db[j] = Σ_m dY[m,j]。
        let xv = read_f32(&x);
        let expect_db: Vec<f32> = (0..2).map(|j| dy[j] + dy[2 + j]).collect();
        let mut expect_dw = Vec::with_capacity(4);
        for i in 0..2 {
            for j in 0..2 {
                let mut s = 0.0f32;
                for m in 0..2 {
                    s += xv[m * 2 + i] * dy[m * 2 + j];
                }
                expect_dw.push(s);
            }
        }
        let dw = read_f32(params.get("w").expect("w").grad().expect("w grad"));
        assert_close(&dw, &expect_dw, 1e-3, "dW sequence");
        let db = read_f32(params.get("b").expect("b").grad().expect("b grad"));
        assert_close(&db, &expect_db, 1e-3, "db sequence");
    });

    crate::rstest!(trace_kl_distill_root_grad_backpropagates_student, [] {
        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();

        let x = fixture_f32(&[1, 2], &[1.0, 2.0]);
        let w_view = fixture_f32(&[2, 2], &[1.0, 3.0, 2.0, 4.0]);
        let b_view = fixture_f32(&[2], &[0.5, -0.5]);
        let teacher = fixture_f32(&[2], &[0.1, 0.2]);
        let w = Parameter::trainable("w", w_view);
        let b = Parameter::trainable("b", b_view);
        let mut params = ParameterSet::new(vec![w, b]);

        let mut trace = Trace::new();
        let x_edge = trace.constant();
        let w_edge = trace.leaf(params.get("w").expect("w"));
        let b_edge = trace.leaf(params.get("b").expect("b"));

        let (z, z_edge) = trace
            .forward_op(
                &ctx,
                &registry,
                OpKind::Matmul,
                &[x.clone(), params.get("w").expect("w").tensor().clone()],
                &[x_edge, w_edge],
            )
            .expect("matmul forward");
        let (y, y_edge) = trace
            .forward_op(
                &ctx,
                &registry,
                OpKind::Add,
                &[z, params.get("b").expect("b").tensor().clone()],
                &[z_edge, b_edge],
            )
            .expect("bias add forward");
        trace.set_root(y_edge);

        let student = read_f32(&y);
        let teacher_v = read_f32(&teacher);
        let loss = LossConfig {
            kind: LossKind::KlDiv,
            ..Default::default()
        };
        let dy = loss
            .distill_grad_student(&student, &teacher_v, 2)
            .expect("kl root grad");
        let root = gradient_view(&[1, 2], dy.clone(), ctx.device()).expect("root view");

        let graph = trace.into_graph();
        graph
            .backward(&[root], &mut params, &ctx, &registry)
            .expect("backward");

        let dw = read_f32(params.get("w").expect("w").grad().expect("w grad"));
        assert_close(
            &dw,
            &[dy[0], dy[1], 2.0 * dy[0], 2.0 * dy[1]],
            1e-4,
            "dW kl",
        );
        let db = read_f32(params.get("b").expect("b").grad().expect("b grad"));
        assert_close(&db, &dy, 1e-4, "db kl");
    });
}
