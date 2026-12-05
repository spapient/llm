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

use super::{GradEdge, GradFn, GradGraph, LossConfig};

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

    /// 登记损失节点并把其输出设为图根：前向返回标量损失（日志 / 监控口径），
    /// 反向由 [`LossAdjoint`] 按 [`LossConfig`] 解析梯度自动接 pred 入边——对标
    /// PyTorch `loss.backward()` 的图登记形态，调用方不再手工装配根梯度。
    pub fn loss(
        &mut self,
        config: &LossConfig,
        pred: &TensorView,
        pred_edge: GradEdge,
        target: LossTarget,
    ) -> Result<(f32, GradEdge)> {
        if pred.dtype() != DType::F32 {
            return Err(FrameError::UnsupportedDtype(pred.dtype().as_str()));
        }
        let bytes = pred
            .storage()
            .host_bytes()
            .ok_or_else(|| FrameError::InvalidState("trace loss: pred not on host".into()))?;
        let elems: Vec<f32> = (0..pred.numel_checked()?)
            .map(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
            .collect();
        let scalar = match &target {
            LossTarget::Regression(target) => {
                config.regression(&elems, target)?.scalar().unwrap_or(0.0)
            }
            LossTarget::Classification(class) => config.classification(&elems, *class)?,
            LossTarget::Sequence { tokens, vocab } => config.sequence(&elems, tokens, *vocab)?,
            LossTarget::Distill { teacher, vocab } => config.distill(&elems, teacher, *vocab)?,
        };
        let node = self.graph.record(
            Box::new(LossAdjoint {
                config: config.clone(),
                target,
            }),
            vec![pred_edge],
            vec![pred.clone()],
        );
        let edge = GradEdge { node, slot: 0 };
        // 损失是训练步终根：替换掉此前登记的旧根（如 fixture 前向输出边）。
        self.graph.clear_roots();
        self.graph.set_root(edge);
        Ok((scalar, edge))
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

/// 损失目标载荷（分域）：登记损失节点时按域捕获目标数据，反传时走
/// [`LossConfig`] 解析梯度，不依赖调用方手工交付梯度向量。
#[derive(Clone, Debug)]
pub enum LossTarget {
    /// 回归目标（与 pred 同形逐元素）。
    Regression(Vec<f32>),
    /// 分类目标：单样本类别下标。
    Classification(usize),
    /// 序列 CE 目标：标签序列（长度 rows+1）+ 词表宽度。
    Sequence { tokens: Vec<u32>, vocab: usize },
    /// 散度蒸馏目标：教师 logits 行（与 pred 同形）+ 词表宽度。
    Distill { teacher: Vec<f32>, vocab: usize },
}

/// 损失反向节点：`saved[0]` 为前向 pred 视图，反传时按域调用 [`LossConfig`] 解析
/// 梯度，装配为与 pred 同形同设备的视图回传。损失不再需要调用方手工交付
/// `gradient_view + set_root` 组合。
struct LossAdjoint {
    config: LossConfig,
    target: LossTarget,
}

impl LossAdjoint {
    /// 按域算出对 pred 的梯度（`Vec<f32>`，展平）。
    fn grad_for(&self, pred: &[f32]) -> Result<Vec<f32>> {
        match &self.target {
            LossTarget::Regression(target) => self.config.regression_grad(pred, target),
            LossTarget::Classification(class) => self.config.classification_grad(pred, *class),
            LossTarget::Sequence { tokens, vocab } => {
                self.config.sequence_grad(pred, tokens, *vocab)
            }
            LossTarget::Distill { teacher, vocab } => {
                self.config.distill_grad_student(pred, teacher, *vocab)
            }
        }
    }
}

impl GradFn for LossAdjoint {
    fn name(&self) -> &str {
        "loss"
    }

    fn apply(&self, _grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
        let pred = saved
            .first()
            .ok_or_else(|| FrameError::InvalidState("loss adjoint: pred missing".into()))?;
        if pred.dtype() != DType::F32 {
            return Err(FrameError::UnsupportedDtype(pred.dtype().as_str()));
        }
        let bytes = pred
            .storage()
            .host_bytes()
            .ok_or_else(|| FrameError::InvalidState("loss adjoint: pred not on host".into()))?;
        let elems: Vec<f32> = (0..pred.numel_checked()?)
            .map(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
            .collect();
        let grad = self.grad_for(&elems)?;
        Ok(vec![gradient_view(
            pred.shape().dims(),
            grad,
            pred.device(),
        )?])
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
    use crate::context::Context;
    use crate::prof::operator::OpKind;
    use crate::prof::parameter::{Parameter, ParameterSet};
    use crate::registry::Dispatcher;
    use crate::tensor::TensorView;
    use crate::test::{
        assert_close, fixture_cpu_ctx, fixture_f32, fixture_reference_registry, read_f32,
    };
    use crate::train::{LossConfig, LossKind};

    /// 线性层夹具：追踪 `y = x·W + b`（W=[1,3;2,4]、b=[0.5,−0.5] 为叶子，批量随 `x`）。
    /// 调用方由 `y` 算出根梯度，再经 [`Self::backward`] 反传取回 `(dW, db)`。
    struct Linear {
        trace: Trace,
        params: ParameterSet,
        y: TensorView,
        ctx: Context,
        registry: Dispatcher,
    }

    impl Linear {
        fn new(x: &TensorView) -> Self {
            let ctx = fixture_cpu_ctx();
            let registry = fixture_reference_registry();
            let params = ParameterSet::new(vec![
                Parameter::trainable("w", fixture_f32(&[2, 2], &[1.0, 3.0, 2.0, 4.0])),
                Parameter::trainable("b", fixture_f32(&[2], &[0.5, -0.5])),
            ]);
            let (w, b) = (params.get("w").expect("w"), params.get("b").expect("b"));
            let mut trace = Trace::new();
            let x_edge = trace.constant();
            let w_edge = trace.leaf(w);
            let b_edge = trace.leaf(b);
            let (z, z_edge) = trace
                .forward_op(
                    &ctx,
                    &registry,
                    OpKind::Matmul,
                    &[x.clone(), w.tensor().clone()],
                    &[x_edge, w_edge],
                )
                .expect("matmul forward");
            let (y, y_edge) = trace
                .forward_op(
                    &ctx,
                    &registry,
                    OpKind::Add,
                    &[z, b.tensor().clone()],
                    &[z_edge, b_edge],
                )
                .expect("bias add forward");
            trace.set_root(y_edge);
            Self {
                trace,
                params,
                y,
                ctx,
                registry,
            }
        }

        /// 注入形状为 `root_shape` 的根梯度并反传，返回 `(dW, db)`。
        fn backward(mut self, dy: Vec<f32>, root_shape: &[usize]) -> (Vec<f32>, Vec<f32>) {
            let root = gradient_view(root_shape, dy, self.ctx.device()).expect("root grad view");
            self.trace
                .into_graph()
                .backward(&[root], &mut self.params, &self.ctx, &self.registry)
                .expect("backward");
            (
                read_f32(self.params.get("w").expect("w").grad().expect("w grad")),
                read_f32(self.params.get("b").expect("b").grad().expect("b grad")),
            )
        }
    }

    crate::rstest!(trace_loss_node_matches_manual_root_gradient, [] {
        // 损失节点自动挂图：LossTarget::Regression 登记 + 标量根梯度 1.0 反传，
        // 与既有手工解析梯度路径（trace_linear_mse_backpropagates_weight_and_bias）数值一致。
        let mut lin = Linear::new(&fixture_f32(&[1, 2], &[1.0, 2.0]));
        let (scalar, _loss_edge) = lin
            .trace
            .loss(
                &LossConfig::default(),
                &lin.y,
                GradEdge {
                    node: lin.trace.node_count() - 1,
                    slot: 0,
                },
                LossTarget::Regression(vec![1.0, 2.0]),
            )
            .expect("loss node registers");
        // 手工口径标量对账：MSE([4.5,8.5] vs [1,2]) = (3.5²+6.5²)/2。
        let manual = LossConfig::default()
            .regression(&read_f32(&lin.y), &[1.0, 2.0])
            .expect("manual loss");
        assert_eq!(scalar, manual.scalar().unwrap());
        let graph = std::mem::take(&mut lin.trace).into_graph();
        let root = gradient_view(&[1], vec![1.0], lin.ctx.device()).expect("scalar root");
        graph
            .backward(&[root], &mut lin.params, &lin.ctx, &lin.registry)
            .expect("auto backward");
        let (dw, db) = (
            read_f32(lin.params.get("w").expect("w").grad().expect("w grad")),
            read_f32(lin.params.get("b").expect("b").grad().expect("b grad")),
        );
        // 手工路径同图同参：dW=[4.5,8.5,9.0,17.0]、db=[4.5,8.5]（MSE、N=2 口径）。
        assert_close(&dw, &[4.5, 8.5, 9.0, 17.0], 1e-5, "dW via loss node");
        assert_close(&db, &[4.5, 8.5], 1e-5, "db via loss node");
    });

    crate::rstest!(trace_loss_distill_js_registers_and_backpropagates, [] {
        // JS 蒸馏损失节点：学生=Linear 输出 [2]、教师 logits，反向梯度与
        // js_div_grad_student 解析口径一致（LossKind::JsDiv 全链贯通）。
        let mut lin = Linear::new(&fixture_f32(&[1, 2], &[1.0, 2.0]));
        let y_before = read_f32(&lin.y);
        let cfg = LossConfig {
            kind: LossKind::JsDiv,
            ..Default::default()
        };
        let (scalar, _edge) = lin
            .trace
            .loss(
                &cfg,
                &lin.y,
                GradEdge {
                    node: lin.trace.node_count() - 1,
                    slot: 0,
                },
                LossTarget::Distill {
                    teacher: vec![0.2, -0.4],
                    vocab: 2,
                },
            )
            .expect("js loss node");
        assert!(scalar >= 0.0, "js divergence non-negative: {scalar}");
        let graph = std::mem::take(&mut lin.trace).into_graph();
        let root = gradient_view(&[1], vec![1.0], lin.ctx.device()).expect("scalar root");
        graph
            .backward(&[root], &mut lin.params, &lin.ctx, &lin.registry)
            .expect("js backward");
        let gb = read_f32(lin.params.get("b").expect("b").grad().expect("b grad"));
        let expect = crate::train::loss::js_div_grad_student(&y_before, &[0.2, -0.4], 2, 1.0)
            .expect("analytic js grad");
        // bias 梯度 = 上游梯度直接透传（bias 加法链），逐元素对拍。
        assert_close(&gb, &expect, 1e-5, "js bias grad via loss node");
    });

    crate::rstest!(trace_linear_mse_backpropagates_weight_and_bias, [] {
        // 单样本 M=1：x[1,2]、W[2,2]、b[2]。
        let lin = Linear::new(&fixture_f32(&[1, 2], &[1.0, 2.0]));
        let grad = LossConfig::default()
            .regression_grad(&read_f32(&lin.y), &[1.0, 2.0])
            .expect("mse root grad");
        let (dw, db) = lin.backward(grad, &[1, 2]);
        // dY = y − t = [4.5, 8.5]（MSE、N=2）；dW[k,j] = x[k]·dY[j]。
        assert_close(&dw, &[4.5, 8.5, 9.0, 17.0], 1e-5, "dW");
        // db[j] = Σ_M dY[j]，M=1 即 dY[j]。
        assert_close(&db, &[4.5, 8.5], 1e-5, "db");
    });

    crate::rstest!(trace_linear_batch_reduces_bias_and_accumulates_weight, [] {
        // 两样本 M=2：x[2,2]，验证 bias 跨行归约与 dW 跨样本累加。
        let lin = Linear::new(&fixture_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]));
        let grad = LossConfig::default()
            .regression_grad(&read_f32(&lin.y), &[1.0, 2.0, 1.0, 2.0])
            .expect("mse root grad");
        let (dw, db) = lin.backward(grad, &[2, 2]);
        // MSE n=4，dY=0.5·(y−t)；dW 跨两样本累加，db 按行归约到偏置形状。
        assert_close(&dw, &[18.0, 38.0, 25.5, 53.5], 1e-3, "dW batch");
        assert_close(&db, &[7.5, 15.5], 1e-3, "db batch");
    });

    crate::rstest!(trace_cross_entropy_root_grad_backpropagates_linear, [] {
        let lin = Linear::new(&fixture_f32(&[1, 2], &[1.0, 2.0]));
        let dy = LossConfig {
            kind: LossKind::CrossEntropy,
            ..Default::default()
        }
        .classification_grad(&read_f32(&lin.y), 0)
        .expect("ce root grad");
        let (dw, db) = lin.backward(dy.clone(), &[1, 2]);
        // 单样本链式法则：dW[i,j] = x[i]·dY[j]，db[j] = dY[j]。
        assert_close(
            &dw,
            &[dy[0], dy[1], 2.0 * dy[0], 2.0 * dy[1]],
            1e-4,
            "dW ce",
        );
        assert_close(&db, &dy, 1e-4, "db ce");
    });

    crate::rstest!(trace_sequence_ce_root_grad_reduces_batch, [] {
        // 两样本 M=2、词表 V=2；tokens 长度 3 → 两个预测位置。
        let x = fixture_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let lin = Linear::new(&x);
        let dy = LossConfig {
            kind: LossKind::SequenceCe,
            ..Default::default()
        }
        .sequence_grad(&read_f32(&lin.y), &[0u32, 1, 0], 2)
        .expect("sequence ce root grad");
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
        let (dw, db) = lin.backward(dy, &[2, 2]);
        assert_close(&dw, &expect_dw, 1e-3, "dW sequence");
        assert_close(&db, &expect_db, 1e-3, "db sequence");
    });

    crate::rstest!(trace_kl_distill_root_grad_backpropagates_student, [] {
        let lin = Linear::new(&fixture_f32(&[1, 2], &[1.0, 2.0]));
        let dy = LossConfig {
            kind: LossKind::KlDiv,
            ..Default::default()
        }
        .distill_grad_student(&read_f32(&lin.y), &[0.1, 0.2], 2)
        .expect("kl root grad");
        let (dw, db) = lin.backward(dy.clone(), &[1, 2]);
        assert_close(
            &dw,
            &[dy[0], dy[1], 2.0 * dy[0], 2.0 * dy[1]],
            1e-4,
            "dW kl",
        );
        assert_close(&db, &dy, 1e-4, "db kl");
    });
}
