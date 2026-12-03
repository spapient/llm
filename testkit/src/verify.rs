//! 跨内核对拍 harness：同一输入分别跑 oracle 参考内核与候选内核，逐张量按容差核对。
//!
//! 分层口径：
//! - [`all_matched`] 是不绑定张量布局的纯裁决原语，留 lib 可复用；
//! - oracle 侧构造、双跑与逐张量对账是装配入口（挂参考注册表、吃 `TensorView` 公共边界），
//!   仅测试树 `#[cfg(test)]` 调用，不进 lib 公开面。
//! - 双跑只共享输入视图与上下文，不共享中间状态；产出经
//!   [`compare`](llm::reference::compare) 逐张量对账，容差按精度取档。
//! - 本 harness 不绑定具体后端：新增硬件内核后，把候选 `Arc<dyn Kernel>` 传入即可对拍，
//!   上层装配与测试组织方式不变。

use llm::reference::CompareReport;

#[cfg(test)]
use crate::unit::{f32_view, read_f32};
#[cfg(test)]
use llm::api::Kernel;
#[cfg(test)]
use llm::context::Context;
#[cfg(test)]
use llm::identity::DeviceId;
#[cfg(test)]
use llm::profile::ToleranceSpec;
#[cfg(test)]
use llm::reference::compare;
#[cfg(test)]
use llm::reference::register_reference;
#[cfg(test)]
use llm::registry::Dispatcher;
#[cfg(test)]
use llm::std::error::{FrameError, Result};
#[cfg(test)]
use llm::tensor::TensorView;

/// 构造只挂参考档回退内核的调度器（oracle 侧）。装配入口，仅测试树调用。
#[cfg(test)]
pub(crate) fn reference_dispatcher() -> Dispatcher {
    let mut dispatcher = Dispatcher::new();
    register_reference(&mut dispatcher, DeviceId::cpu());
    dispatcher
}

/// 双跑同一算子：oracle 与候选各 forward 一次，输出按位置逐张量比对。装配入口，仅测试树调用。
#[cfg(test)]
pub(crate) fn dual_run(
    ctx: &Context,
    oracle: &dyn Kernel,
    candidate: &dyn Kernel,
    inputs: &[TensorView],
    tolerance: Option<ToleranceSpec>,
) -> Result<Vec<CompareReport>> {
    let expected = oracle.forward(ctx, inputs)?;
    let actual = candidate.forward(ctx, inputs)?;
    compare_outputs(&expected, &actual, tolerance)
}

/// 输出列表逐张量对账：数量先校验，再逐元素走容差核对。装配入口，仅测试树调用。
#[cfg(test)]
pub(crate) fn compare_outputs(
    expected: &[TensorView],
    actual: &[TensorView],
    tolerance: Option<ToleranceSpec>,
) -> Result<Vec<CompareReport>> {
    if expected.len() != actual.len() {
        return Err(FrameError::InvalidState(format!(
            "output count mismatch: oracle {} vs candidate {}",
            expected.len(),
            actual.len()
        )));
    }
    expected
        .iter()
        .zip(actual)
        .map(|(expected, actual)| compare(expected, actual, tolerance))
        .collect()
}

/// 全部输出张量均在容差内。
pub fn all_matched(reports: &[CompareReport]) -> bool {
    reports.iter().all(|report| report.matched)
}

// ── 参考栈链路 harness：gradcheck / tiny net；场景取 `verify.toml` 档案，算法固定在本执行器 ──

#[cfg(test)]
use llm::dtype::DType;
#[cfg(test)]
use llm::prof::operator::OpKind;
#[cfg(test)]
use llm::prof::parameter::{Parameter, ParameterSet};
#[cfg(test)]
use llm::shape::MemoryLayout;
#[cfg(test)]
use llm::shape::Shape;
#[cfg(test)]
use llm::storage::Storage;
#[cfg(test)]
use llm::train::autodiff::{GradEdge, GradGraph};

/// gradcheck 场景：链路权重 / 形状 / 差分步长与对账容差，由 `verify.toml [gradcheck]` 装配。
#[cfg(test)]
struct GradcheckConfig {
    row: Vec<usize>,
    w_dims: Vec<usize>,
    gamma_dims: Vec<usize>,
    x: Vec<f32>,
    w: Vec<f32>,
    b: Vec<f32>,
    gamma: Vec<f32>,
    eps: f32,
    atol: f32,
    rtol: f32,
    cases: Vec<GradcheckCase>,
}

/// 单条 gradcheck 用例：是否断开 matmul→W 反向边；期望是否应判失配。
#[cfg(test)]
pub(crate) struct GradcheckCase {
    pub name: String,
    pub break_w_edge: bool,
    pub expect_mismatch: bool,
}

#[cfg(test)]
impl GradcheckConfig {
    fn load() -> std::result::Result<Self, String> {
        let root = crate::gate::harness_table("verify")?;
        let table =
            crate::gate::table_at(&root, "gradcheck").ok_or("verify: missing [gradcheck]")?;
        let chain = table
            .get("chain")
            .and_then(|v| v.as_table())
            .ok_or("gradcheck: missing [chain]")?;
        let gate = table
            .get("gate")
            .and_then(|v| v.as_table())
            .ok_or("gradcheck: missing [gate]")?;
        let dims = |t: &toml::Table, k: &str| -> Option<Vec<usize>> {
            crate::gate::i64_array(t, k).map(|v| v.into_iter().map(|n| n as usize).collect())
        };
        let cases = table
            .get("cases")
            .and_then(|v| v.as_array())
            .ok_or("gradcheck: missing [[cases]]")?
            .iter()
            .map(|item| {
                let c = item
                    .as_table()
                    .ok_or_else(|| "case must be a table".to_string())?;
                Ok(GradcheckCase {
                    name: crate::gate::text_at_opt(c, "name").unwrap_or_default(),
                    break_w_edge: crate::gate::bool_at(c, "break_w_edge").unwrap_or(false),
                    expect_mismatch: crate::gate::bool_at(c, "expect_mismatch").unwrap_or(false),
                })
            })
            .collect::<std::result::Result<Vec<_>, String>>()?;
        Ok(Self {
            row: dims(chain, "row").ok_or("chain.row")?,
            w_dims: dims(chain, "w_dims").ok_or("chain.w_dims")?,
            gamma_dims: dims(chain, "gamma_dims").ok_or("chain.gamma_dims")?,
            x: crate::gate::f32_array(chain, "x").ok_or("chain.x")?,
            w: crate::gate::f32_array(chain, "w").ok_or("chain.w")?,
            b: crate::gate::f32_array(chain, "b").ok_or("chain.b")?,
            gamma: crate::gate::f32_array(chain, "gamma").ok_or("chain.gamma")?,
            eps: crate::gate::f64_at(gate, "eps").ok_or("gate.eps")? as f32,
            atol: crate::gate::f64_at(gate, "atol").ok_or("gate.atol")? as f32,
            rtol: crate::gate::f64_at(gate, "rtol").ok_or("gate.rtol")? as f32,
            cases,
        })
    }
}

/// 链路静态参数快照：前向重算与扰动差分共用同一份基线。
#[cfg(test)]
#[derive(Clone)]
struct Chain {
    x: Vec<f32>,
    w: Vec<f32>,
    b: Vec<f32>,
    gamma: Vec<f32>,
}

#[cfg(test)]
impl Chain {
    fn param_mut(&mut self, name: &str) -> &mut Vec<f32> {
        match name {
            "w" => &mut self.w,
            "b" => &mut self.b,
            "gamma" => &mut self.gamma,
            other => panic!("unknown gradcheck param: {other}"),
        }
    }

    fn param_elems(&self, name: &str) -> &[f32] {
        match name {
            "w" => &self.w,
            "b" => &self.b,
            "gamma" => &self.gamma,
            other => panic!("unknown gradcheck param: {other}"),
        }
    }
}

/// 单条解析 / 数值梯度对账不符分量。
#[cfg(test)]
#[derive(Clone, Debug, PartialEq)]
pub struct Mismatch {
    pub param: String,
    pub index: usize,
    pub analytic: f32,
    pub numeric: f32,
}

/// gradcheck 报告：`mismatches` 为空即通过。
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub struct GradCheckReport {
    pub mismatches: Vec<Mismatch>,
}

#[cfg(test)]
impl GradCheckReport {
    pub fn passed(&self) -> bool {
        self.mismatches.is_empty()
    }
}

/// 跑一步参考内核前向，取首个输出视图。
#[cfg(test)]
fn run_step(
    registry: &Dispatcher,
    ctx: &Context,
    kind: OpKind,
    inputs: &[TensorView],
) -> Result<TensorView> {
    let outputs = registry.run(kind, ctx, inputs, MemoryLayout::RowMajor)?;
    outputs
        .into_iter()
        .next()
        .ok_or_else(|| FrameError::InvalidState("kernel returned no output".into()))
}

/// 链路前向损失：固定快照下重算整条链，返回首分量概率。
#[cfg(test)]
fn forward_loss(
    registry: &Dispatcher,
    ctx: &Context,
    cfg: &GradcheckConfig,
    chain: &Chain,
) -> Result<f32> {
    let x = f32_view(&cfg.row, &chain.x);
    let w = f32_view(&cfg.w_dims, &chain.w);
    let b = f32_view(&cfg.row, &chain.b);
    let gamma = f32_view(&cfg.gamma_dims, &chain.gamma);

    let h = run_step(registry, ctx, OpKind::Matmul, &[x, w])?;
    let y = run_step(registry, ctx, OpKind::Add, &[h, b])?;
    let z = run_step(registry, ctx, OpKind::Silu, &[y])?;
    let n = run_step(registry, ctx, OpKind::RmsNorm, &[z, gamma])?;
    let p = run_step(registry, ctx, OpKind::Softmax, &[n])?;

    let elems = read_f32(&p)?;
    Ok(elems[0])
}

/// 记录整条反传图并执行一次反向；`break_w_edge` 故意摘除 matmul→W 的入边，用于红灯用例。
#[cfg(test)]
fn analytic_grads(
    registry: &Dispatcher,
    ctx: &Context,
    cfg: &GradcheckConfig,
    chain: &Chain,
    break_w_edge: bool,
) -> Result<ParameterSet> {
    let x = f32_view(&cfg.row, &chain.x);
    let w = f32_view(&cfg.w_dims, &chain.w);
    let b = f32_view(&cfg.row, &chain.b);
    let gamma = f32_view(&cfg.gamma_dims, &chain.gamma);

    let mut graph = GradGraph::default();
    let x_leaf = graph.record_leaf("x".into());
    let w_leaf = graph.record_leaf("w".into());
    let b_leaf = graph.record_leaf("b".into());
    let g_leaf = graph.record_leaf("gamma".into());

    let mat_kernel = registry.select(
        OpKind::Matmul,
        ctx.device(),
        DType::F32,
        MemoryLayout::RowMajor,
        &[x.clone(), w.clone()],
    )?;
    let h = mat_kernel
        .forward(ctx, &[x.clone(), w.clone()])?
        .swap_remove(0);
    let mat_adjoint = mat_kernel
        .adjoint()
        .ok_or_else(|| FrameError::InvalidState("matmul adjoint missing".into()))?;
    let mat_inputs = if break_w_edge {
        vec![GradEdge {
            node: x_leaf,
            slot: 0,
        }]
    } else {
        vec![
            GradEdge {
                node: x_leaf,
                slot: 0,
            },
            GradEdge {
                node: w_leaf,
                slot: 0,
            },
        ]
    };
    let h_node = graph.record(mat_adjoint, mat_inputs, vec![x.clone(), w.clone()]);

    let add_kernel = registry.select(
        OpKind::Add,
        ctx.device(),
        DType::F32,
        MemoryLayout::RowMajor,
        &[h.clone(), b.clone()],
    )?;
    let y = add_kernel
        .forward(ctx, &[h.clone(), b.clone()])?
        .swap_remove(0);
    let add_adjoint = add_kernel
        .adjoint()
        .ok_or_else(|| FrameError::InvalidState("add adjoint missing".into()))?;
    let y_node = graph.record(
        add_adjoint,
        vec![
            GradEdge {
                node: h_node,
                slot: 0,
            },
            GradEdge {
                node: b_leaf,
                slot: 0,
            },
        ],
        vec![h.clone(), b.clone()],
    );

    let silu_kernel = registry.select(
        OpKind::Silu,
        ctx.device(),
        DType::F32,
        MemoryLayout::RowMajor,
        std::slice::from_ref(&y),
    )?;
    let z = silu_kernel
        .forward(ctx, std::slice::from_ref(&y))?
        .swap_remove(0);
    let silu_adjoint = silu_kernel
        .adjoint()
        .ok_or_else(|| FrameError::InvalidState("silu adjoint missing".into()))?;
    let z_node = graph.record(
        silu_adjoint,
        vec![GradEdge {
            node: y_node,
            slot: 0,
        }],
        vec![y.clone()],
    );

    let rms_kernel = registry.select(
        OpKind::RmsNorm,
        ctx.device(),
        DType::F32,
        MemoryLayout::RowMajor,
        &[z.clone(), gamma.clone()],
    )?;
    let n = rms_kernel
        .forward(ctx, &[z.clone(), gamma.clone()])?
        .swap_remove(0);
    let rms_adjoint = rms_kernel
        .adjoint()
        .ok_or_else(|| FrameError::InvalidState("rmsnorm adjoint missing".into()))?;
    let n_node = graph.record(
        rms_adjoint,
        vec![
            GradEdge {
                node: z_node,
                slot: 0,
            },
            GradEdge {
                node: g_leaf,
                slot: 0,
            },
        ],
        vec![z.clone(), gamma.clone()],
    );

    let softmax_kernel = registry.select(
        OpKind::Softmax,
        ctx.device(),
        DType::F32,
        MemoryLayout::RowMajor,
        std::slice::from_ref(&n),
    )?;
    let p = softmax_kernel
        .forward(ctx, std::slice::from_ref(&n))?
        .swap_remove(0);
    let softmax_adjoint = softmax_kernel
        .adjoint()
        .ok_or_else(|| FrameError::InvalidState("softmax adjoint missing".into()))?;
    let p_node = graph.record(
        softmax_adjoint,
        vec![GradEdge {
            node: n_node,
            slot: 0,
        }],
        vec![p.clone()],
    );

    graph.set_root(GradEdge {
        node: p_node,
        slot: 0,
    });

    let mut params = if break_w_edge {
        ParameterSet::new(vec![
            Parameter::trainable("b", b),
            Parameter::trainable("gamma", gamma),
        ])
    } else {
        ParameterSet::new(vec![
            Parameter::trainable("w", w),
            Parameter::trainable("b", b),
            Parameter::trainable("gamma", gamma),
        ])
    };

    let root_grad = f32_view(&cfg.row, &[1.0, 0.0]);
    graph.backward(&[root_grad], &mut params, ctx, registry)?;
    Ok(params)
}

/// 单参数单元素中心差分数值梯度。
#[cfg(test)]
fn numeric_grad(
    registry: &Dispatcher,
    ctx: &Context,
    cfg: &GradcheckConfig,
    chain: &Chain,
    name: &str,
    index: usize,
) -> f32 {
    let mut plus = chain.clone();
    let mut minus = chain.clone();
    plus.param_mut(name)[index] += cfg.eps;
    minus.param_mut(name)[index] -= cfg.eps;

    let loss_plus =
        forward_loss(registry, ctx, cfg, &plus).expect("central-difference forward (+ε)");
    let loss_minus =
        forward_loss(registry, ctx, cfg, &minus).expect("central-difference forward (−ε)");
    (loss_plus - loss_minus) / (2.0 * cfg.eps)
}

/// 组装参考调度器与上下文，跑完整 gradcheck 对账。
#[cfg(test)]
pub(crate) fn run_gradcheck(break_w_edge: bool) -> Result<GradCheckReport> {
    let cfg = GradcheckConfig::load().map_err(FrameError::InvalidState)?;
    let registry = reference_dispatcher();
    let ctx = Context::from_profile(&crate::unit::fixture_profile());
    let chain = Chain {
        x: cfg.x.clone(),
        w: cfg.w.clone(),
        b: cfg.b.clone(),
        gamma: cfg.gamma.clone(),
    };
    let params = analytic_grads(&registry, &ctx, &cfg, &chain, break_w_edge)?;

    let mut mismatches = Vec::new();
    for name in ["w", "b", "gamma"] {
        let analytic = match params.get(name).and_then(|p| p.grad()) {
            Some(g) => read_f32(g)?,
            None => vec![0.0; chain.param_elems(name).len()],
        };
        for (index, &a) in analytic.iter().enumerate() {
            let numeric = numeric_grad(&registry, &ctx, &cfg, &chain, name, index);
            if (a - numeric).abs() > cfg.atol + cfg.rtol * numeric.abs() {
                mismatches.push(Mismatch {
                    param: name.to_string(),
                    index,
                    analytic: a,
                    numeric,
                });
            }
        }
    }
    Ok(GradCheckReport { mismatches })
}

/// gradcheck 档案用例清单（测试驱动遍历）。
#[cfg(test)]
pub(crate) fn gradcheck_cases() -> std::result::Result<Vec<GradcheckCase>, String> {
    Ok(GradcheckConfig::load()?.cases)
}

/// tiny net 场景：形状 / 权重，由 `verify.toml [tiny_net]` 装配。
#[cfg(test)]
struct TinyNetConfig {
    vocab: usize,
    seq: usize,
    d: usize,
    norm_eps: f32,
    embed: Vec<f32>,
    ids: Vec<i32>,
    weight: Vec<f32>,
    bias: Vec<f32>,
    gamma: Vec<f32>,
}

#[cfg(test)]
impl TinyNetConfig {
    fn load() -> std::result::Result<Self, String> {
        let root = crate::gate::harness_table("verify")?;
        let table = crate::gate::table_at(&root, "tiny_net").ok_or("verify: missing [tiny_net]")?;
        let shape = table
            .get("shape")
            .and_then(|v| v.as_table())
            .ok_or("tiny_net: missing [shape]")?;
        let weights = table
            .get("weights")
            .and_then(|v| v.as_table())
            .ok_or("tiny_net: missing [weights]")?;
        let usize_at = |t: &toml::Table, k: &str| -> Option<usize> {
            t.get(k).and_then(|v| v.as_integer()).map(|n| n as usize)
        };
        Ok(Self {
            vocab: usize_at(shape, "vocab").ok_or("shape.vocab")?,
            seq: usize_at(shape, "seq").ok_or("shape.seq")?,
            d: usize_at(shape, "d").ok_or("shape.d")?,
            norm_eps: crate::gate::f64_at(shape, "norm_eps").ok_or("shape.norm_eps")? as f32,
            embed: crate::gate::f32_array(weights, "embed").ok_or("weights.embed")?,
            ids: crate::gate::i64_array(weights, "ids")
                .ok_or("weights.ids")?
                .into_iter()
                .map(|n| n as i32)
                .collect(),
            weight: crate::gate::f32_array(weights, "weight").ok_or("weights.weight")?,
            bias: crate::gate::f32_array(weights, "bias").ok_or("weights.bias")?,
            gamma: crate::gate::f32_array(weights, "gamma").ok_or("weights.gamma")?,
        })
    }
}

/// I32 索引视图：引用档 embedding 首槽只吃 I32，字节按小端落盘。
#[cfg(test)]
fn ids_view(ids: &[i32]) -> TensorView {
    let bytes: Vec<u8> = ids.iter().flat_map(|&id| i32::to_le_bytes(id)).collect();
    let storage = Storage::from_host(bytes, DType::I32, DeviceId::cpu());
    TensorView::contiguous(storage, Shape::new(&[ids.len()])).expect("i32 contiguous view")
}

/// 逐层对账：候选视图与 oracle 向量按同形状装配后走参考容差裁决。
#[cfg(test)]
fn check_layer(name: &str, candidate: &TensorView, oracle: &[f32]) -> Result<()> {
    let dims = candidate.shape().dims().to_vec();
    let oracle_view = f32_view(&dims, oracle);
    let report = compare(&oracle_view, candidate, None)?;
    if report.matched {
        Ok(())
    } else {
        Err(FrameError::InvalidState(format!(
            "tiny-net layer {name} diverges from golden oracle"
        )))
    }
}

// ---- 独立标量 oracle：与参考内核实现互不依赖，逐层复用同一组权重。 ----

#[cfg(test)]
fn oracle_gather(cfg: &TinyNetConfig) -> Vec<f32> {
    cfg.ids
        .iter()
        .flat_map(|&id| {
            let row = (id as usize) * cfg.d;
            cfg.embed[row..row + cfg.d].to_vec()
        })
        .collect()
}

#[cfg(test)]
fn oracle_matmul(cfg: &TinyNetConfig, a: &[f32], w: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; cfg.seq * cfg.d];
    for i in 0..cfg.seq {
        for j in 0..cfg.d {
            out[i * cfg.d + j] = (0..cfg.d)
                .map(|k| a[i * cfg.d + k] * w[k * cfg.d + j])
                .sum();
        }
    }
    out
}

#[cfg(test)]
fn oracle_add(a: &[f32], bias: &[f32]) -> Vec<f32> {
    a.iter().zip(bias).map(|(x, b)| x + b).collect()
}

#[cfg(test)]
fn oracle_silu(a: &[f32]) -> Vec<f32> {
    a.iter().map(|&x| x / (1.0 + (-x).exp())).collect()
}

#[cfg(test)]
fn oracle_rmsnorm(cfg: &TinyNetConfig, a: &[f32], gamma: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; cfg.seq * cfg.d];
    for row in 0..cfg.seq {
        let chunk = &a[row * cfg.d..row * cfg.d + cfg.d];
        let mean_sq: f32 = chunk.iter().map(|v| v * v).sum::<f32>() / cfg.d as f32;
        let inv_rms = 1.0 / (mean_sq + cfg.norm_eps).sqrt();
        for (j, v) in chunk.iter().enumerate() {
            out[row * cfg.d + j] = v * inv_rms * gamma[j];
        }
    }
    out
}

#[cfg(test)]
fn oracle_softmax(cfg: &TinyNetConfig, a: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; cfg.seq * cfg.d];
    for row in 0..cfg.seq {
        let chunk = &a[row * cfg.d..row * cfg.d + cfg.d];
        let max = chunk.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = chunk.iter().map(|v| (v - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for (j, e) in exps.iter().enumerate() {
            out[row * cfg.d + j] = e / sum;
        }
    }
    out
}

/// 跑完整 tiny 串联网络：候选侧逐层前向，每层与独立 oracle 对账；任一层失配即回带原因。
#[cfg(test)]
pub(crate) fn run_tiny_net(ctx: &Context, registry: &Dispatcher) -> Result<()> {
    let cfg = TinyNetConfig::load().map_err(FrameError::InvalidState)?;

    let ids = ids_view(&cfg.ids);
    let embed_table = f32_view(&[cfg.vocab, cfg.d], &cfg.embed);
    let emb = run_step(registry, ctx, OpKind::Embedding, &[ids, embed_table])?;
    let oracle_emb = oracle_gather(&cfg);
    check_layer("embedding", &emb, &oracle_emb)?;

    let weight = f32_view(&[cfg.d, cfg.d], &cfg.weight);
    let h = run_step(registry, ctx, OpKind::Matmul, &[emb, weight])?;
    let oracle_h = oracle_matmul(&cfg, &oracle_emb, &cfg.weight);
    check_layer("matmul", &h, &oracle_h)?;

    let bias = f32_view(&[cfg.seq, cfg.d], &cfg.bias);
    let y = run_step(registry, ctx, OpKind::Add, &[h, bias])?;
    let oracle_y = oracle_add(&oracle_h, &cfg.bias);
    check_layer("add", &y, &oracle_y)?;

    let z = run_step(registry, ctx, OpKind::Silu, &[y])?;
    let oracle_z = oracle_silu(&oracle_y);
    check_layer("silu", &z, &oracle_z)?;

    let gamma = f32_view(&[cfg.d], &cfg.gamma);
    let n = run_step(registry, ctx, OpKind::RmsNorm, &[z, gamma])?;
    let oracle_n = oracle_rmsnorm(&cfg, &oracle_z, &cfg.gamma);
    check_layer("rmsnorm", &n, &oracle_n)?;

    let p = run_step(registry, ctx, OpKind::Softmax, &[n])?;
    let oracle_p = oracle_softmax(&cfg, &oracle_n);
    check_layer("softmax", &p, &oracle_p)?;

    let final_elems = read_f32(&p)?;
    for row in 0..cfg.seq {
        let sum: f32 = final_elems[row * cfg.d..row * cfg.d + cfg.d].iter().sum();
        if (sum - 1.0).abs() > 1e-4 {
            return Err(FrameError::InvalidState(format!(
                "softmax row {row} sums to {sum}, not 1"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unit::{f32_view, f32_view_on};
    use llm::api::ExecutionContext;
    use llm::api::{OpKey, Operator};
    use llm::dtype::DType;
    use llm::prof::operator::{OpDef, OpKind};
    use llm::rstest;
    use llm::shape::MemoryLayout;

    fn ctx() -> Context {
        Context::from_profile(&crate::unit::fixture_profile())
    }

    rstest!(reference_dual_run_self_matches, [] {
        let ctx = ctx();
        let registry = reference_dispatcher();
        let a = f32_view(&[3], &[1.0, 2.0, 3.0]);
        let b = f32_view(&[3], &[4.0, 5.0, 6.0]);
        let oracle = registry
            .select(
                OpKind::Add,
                ctx.device(),
                DType::F32,
                MemoryLayout::RowMajor,
                &[a.clone(), b.clone()],
            )
            .expect("reference add kernel");
        let reports = dual_run(&ctx, oracle.as_ref(), oracle.as_ref(), &[a, b], None)
            .expect("dual run");
        assert!(all_matched(&reports));
    });

    // 逐族自洽双跑：oracle 对同一输入跑两遍，覆盖各数值族的选核 → 前向 → 逐张量对账通路。
    // 锁住各族输出形状与编解码闭环，作为未来接入硬件 / 库候选内核时的族覆盖基线；
    // Embedding 首输入为 I32 索引，混精度下钻属既定边界，其查表通路由主 crate 参考档单测覆盖。
    rstest!(reference_self_matches_across_families, [] {
        let ctx = ctx();
        let registry = reference_dispatcher();

        let families: Vec<(OpKind, Vec<TensorView>)> = vec![
            (
                OpKind::Matmul,
                vec![
                    f32_view(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                    f32_view(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                ],
            ),
            (
                OpKind::Add,
                vec![
                    f32_view(&[3], &[1.0, 2.0, 3.0]),
                    f32_view(&[3], &[4.0, 5.0, 6.0]),
                ],
            ),
            (
                OpKind::Mul,
                vec![
                    f32_view(&[3], &[1.0, 2.0, 3.0]),
                    f32_view(&[3], &[4.0, 5.0, 6.0]),
                ],
            ),
            (OpKind::Silu, vec![f32_view(&[3], &[1.0, 2.0, 3.0])]),
            (
                OpKind::RmsNorm,
                vec![
                    f32_view(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                    f32_view(&[3], &[1.0, 1.0, 1.0]),
                ],
            ),
            (
                OpKind::LayerNorm,
                vec![
                    f32_view(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                    f32_view(&[3], &[1.0, 1.0, 1.0]),
                ],
            ),
            (
                OpKind::Softmax,
                vec![f32_view(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])],
            ),
            (OpKind::Gelu, vec![f32_view(&[3], &[1.0, 2.0, 3.0])]),
        ];

        for (kind, inputs) in families {
            let oracle = registry
                .select(
                    kind.clone(),
                    ctx.device(),
                    DType::F32,
                    MemoryLayout::RowMajor,
                    &inputs,
                )
                .expect("reference kernel");
            let reports = dual_run(&ctx, oracle.as_ref(), oracle.as_ref(), &inputs, None)
                .expect("dual run");
            assert!(!reports.is_empty(), "family {kind:?} produced no output");
            assert!(all_matched(&reports), "family {kind:?} self dual run mismatched");
        }
    });

    rstest!(drifted_candidate_reported, [] {
        let expected = f32_view(&[3], &[0.0, 0.0, 0.0]);
        let drifted = f32_view(&[3], &[0.5, 0.5, 0.5]);
        // 候选产出整体抬高 0.5，超出 f32 默认容差，应判失配并定位到首个元素。
        let reports = compare_outputs(&[expected], &[drifted], None).expect("compare");
        assert!(!all_matched(&reports));
        assert_eq!(reports[0].first.as_ref().expect("mismatch").index, 0);
    });

    rstest!(configured_tolerance_widens_mismatch, [] {
        let expected = f32_view(&[3], &[0.0, 0.0, 0.0]);
        let drifted = f32_view(&[3], &[0.5, 0.5, 0.5]);
        // 默认窄容差：0.5 偏离失配。
        let narrow = compare_outputs(
            std::slice::from_ref(&expected),
            std::slice::from_ref(&drifted),
            None,
        )
        .expect("compare");
        assert!(!all_matched(&narrow));
        // 显式放宽 `atol`：同一漂移落入容差判匹配，证明配置容差真实进入比对链路。
        let wide = compare_outputs(
            std::slice::from_ref(&expected),
            std::slice::from_ref(&drifted),
            Some(ToleranceSpec {
                atol: 1.0,
                rtol: 0.0,
            }),
        )
        .expect("compare");
        assert!(all_matched(&wide));
    });

    /// 确定性偏置候选：首输入逐元素加固定偏置；用于走完整 `dual_run` 链路，
    /// 验证 harness 能把独立候选内核相对 oracle 的数值偏离判成失配（而非只自对自）。
    struct BiasKernel {
        def: OpDef,
        key: OpKey,
        bias: f32,
    }

    impl BiasKernel {
        fn new(device: DeviceId, layout: MemoryLayout, bias: f32) -> Self {
            let kind = OpKind::Add;
            let def = OpDef::new(kind.clone(), "verify_bias");
            let key = OpKey {
                kind,
                device,
                dtype: DType::F32,
                layout,
            };
            Self { def, key, bias }
        }
    }

    impl Operator for BiasKernel {
        fn def(&self) -> &OpDef {
            &self.def
        }

        fn forward(
            &self,
            _ctx: &dyn ExecutionContext,
            inputs: &[TensorView],
        ) -> Result<Vec<TensorView>> {
            let input = inputs
                .first()
                .ok_or_else(|| FrameError::InvalidState("bias kernel needs an input".into()))?;
            let bytes = input
                .storage()
                .host_bytes()
                .ok_or_else(|| FrameError::InvalidState("foreign device storage".into()))?;
            let numel = input.numel_checked()?;
            let mut out = Vec::with_capacity(numel);
            for index in 0..numel {
                let value = input.dtype().decode_host_f64(bytes, index)? as f32 + self.bias;
                out.push(value);
            }
            let view = f32_view_on(input.device(), input.shape().dims(), &out)?;
            Ok(vec![view])
        }
    }

    impl Kernel for BiasKernel {
        fn key(&self) -> OpKey {
            self.key.clone()
        }
    }

    rstest!(biased_candidate_reported_by_dual_run, [] {
        let ctx = ctx();
        let registry = reference_dispatcher();
        let a = f32_view(&[3], &[1.0, 2.0, 3.0]);
        let b = f32_view(&[3], &[4.0, 5.0, 6.0]);
        let oracle = registry
            .select(
                OpKind::Add,
                ctx.device(),
                DType::F32,
                MemoryLayout::RowMajor,
                &[a.clone(), b.clone()],
            )
            .expect("reference add kernel");
        let candidate = BiasKernel::new(ctx.device(), MemoryLayout::RowMajor, 0.5);
        // oracle 产出 a+b，候选只对 a 加偏置；双跑后输出应超出默认容差并定位失配。
        let reports = dual_run(&ctx, oracle.as_ref(), &candidate, &[a, b], None)
            .expect("dual run");
        assert!(!all_matched(&reports));
        assert!(reports[0].first.is_some());
    });

    // ── 参考栈链路：gradcheck 档案用例 + tiny net 金标准前向 ──

    rstest!(gradcheck_cases_match_numeric, [] {
        for case in super::gradcheck_cases().expect("gradcheck config loads") {
            let report = super::run_gradcheck(case.break_w_edge).expect("gradcheck harness");
            assert_eq!(
                report.passed(),
                !case.expect_mismatch,
                "gradcheck case {}",
                case.name
            );
        }
    });

    rstest!(tiny_net_forward_matches_golden, [] {
        let ctx = ctx();
        let registry = reference_dispatcher();
        super::run_tiny_net(&ctx, &registry)
            .expect("tiny net matches golden oracle layer by layer");
    });

    rstest!(compare_outputs_reports_count_mismatch, [] {
        let expected = vec![f32_view(&[2], &[1.0, 2.0])];
        let actual = vec![
            f32_view(&[2], &[1.0, 2.0]),
            f32_view(&[2], &[3.0, 4.0]),
        ];
        let err = compare_outputs(&expected, &actual, None).expect_err("count mismatch");
        assert!(err.to_string().contains("output count mismatch"));
    });

    rstest!(all_matched_empty_report_is_clean, [] {
        assert!(all_matched(&[]));
    });

    rstest!(gradcheck_report_passes_on_empty_mismatches, [] {
        let clean = GradCheckReport { mismatches: vec![] };
        assert!(clean.passed());
        let drifted = GradCheckReport {
            mismatches: vec![Mismatch {
                param: "w".into(),
                index: 0,
                analytic: 1.0,
                numeric: 2.0,
            }],
        };
        assert!(!drifted.passed());
    });
}
