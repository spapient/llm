//! 优化器：SGD（含动量 / Nesterov）与 AdamW（解耦权重衰减）。
//!
//! AdamW 对照 LOSHCHILOV & HUTTER (2019) 与 PyTorch `torch.optim.AdamW`：
//! 权重衰减与预条件器解耦——先对参数做均匀乘性收缩 `θ ← θ(1−ηλ)`，
//! 一阶/二阶矩只由数据梯度 `g` 估计，不再把衰减混进动量/方差。
//!
//! 骨架阶段：状态生命周期、参数分组、衰减顺序与偏差校正系数是真实实现；
//! 逐元素张量运算下沉到注册的优化器内核（通过 dispatcher），此处标记边界。

use crate::device::DeviceId;
use crate::dtype::DType;
use crate::pipeline::context::Context;
use crate::pipeline::dispatch::KernelRegistry;
use crate::prof::operator::OpKind;
use crate::prof::parameter::ParameterSet;
use crate::std::error::{FrameError, Result};
use crate::std::scalar::Float;
use crate::std::shape::{MemoryLayout, Shape};
use crate::storage::Storage;
use crate::tensor::TensorView;
use std::collections::HashMap;

/// 清空参数集梯度槽（擦除态 / 单态 trait 共用，避免默认实现重复）。
fn zero_grad_all(params: &mut ParameterSet) {
    for p in params.iter_mut() {
        p.zero_grad();
    }
}

/// 优化器契约：每个 step 经注册表派发逐元素更新；zero_grad 清空梯度槽。
///
/// 注册表抽象让更新内核可按设备 / 精度替换：优化器只面向 [`KernelRegistry`]，
/// 不绑定具体后端内核；状态生命周期与偏差校正由本层持有，张量运算下沉到内核。
pub trait Optimizer: Send + Sync {
    fn step(
        &mut self,
        params: &mut ParameterSet,
        ctx: &Context,
        registry: &dyn KernelRegistry,
    ) -> Result<()>;

    fn zero_grad(&mut self, params: &mut ParameterSet) {
        zero_grad_all(params);
    }

    fn name(&self) -> &str;
}

/// 标量泛型优化器：更新数学只依赖 `E` 的浮点能力（加减、乘、超越函数与单位元）。
///
/// 擦除 [`Optimizer`] 面向注册表 / 检查点；本 trait 在装配边界按精度单态化，状态与
/// 逐元素内核绑定到具体 `E`，避免把浮点特有的 eps / 偏差校正用到整数精度上。
pub trait ParameterOptimizer<E: Float>: Send + Sync {
    fn step(
        &mut self,
        params: &mut ParameterSet,
        ctx: &Context,
        registry: &dyn KernelRegistry,
    ) -> Result<()>;

    fn zero_grad(&mut self, params: &mut ParameterSet) {
        zero_grad_all(params);
    }

    fn name(&self) -> &str;
}

/// 构造标量（0 维）主机视图，作为逐元素内核的广播因子。
fn scalar_view(value: f32, device: DeviceId) -> Result<TensorView> {
    let storage = Storage::from_host(value.to_le_bytes().to_vec(), DType::F32, device);
    TensorView::contiguous(storage, Shape::new(&[]))
}

/// 取注册表执行的首个输出；无输出时返回不变量错误。
fn first_output(outs: Vec<TensorView>, label: &str) -> Result<TensorView> {
    outs.into_iter()
        .next()
        .ok_or_else(|| FrameError::InvalidState(format!("{label} produced no output")))
}

// ── SGD ──────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug)]
pub struct SgdConfig {
    pub lr: f32,
    pub momentum: f32,
    pub dampening: f32,
    pub weight_decay: f32,
    pub nesterov: bool,
}

impl Default for SgdConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            momentum: 0.0,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
        }
    }
}

pub struct Sgd {
    config: SgdConfig,
}

impl Sgd {
    pub fn new(config: SgdConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &SgdConfig {
        &self.config
    }
}

impl Optimizer for Sgd {
    fn step(
        &mut self,
        params: &mut ParameterSet,
        ctx: &Context,
        registry: &dyn KernelRegistry,
    ) -> Result<()> {
        let cfg = self.config;
        if cfg.momentum != 0.0 || cfg.weight_decay != 0.0 || cfg.nesterov {
            return Err(FrameError::NotImplemented(
                "sgd momentum / weight-decay / nesterov update kernel",
            ));
        }
        for p in params.iter_mut() {
            if !p.requires_grad() {
                continue;
            }
            let Some(grad) = p.grad().cloned() else {
                continue;
            };
            // p ← p − η·g：先按 −η 缩放梯度，再与参数相加；两个逐元素内核经注册表派发。
            let factor = scalar_view(-cfg.lr, ctx.device())?;
            let scaled = registry.run(OpKind::Mul, ctx, &[grad, factor], MemoryLayout::RowMajor)?;
            let delta = first_output(scaled, "grad scale")?;
            let updated = registry.run(
                OpKind::Add,
                ctx,
                &[p.tensor().clone(), delta],
                MemoryLayout::RowMajor,
            )?;
            p.set_tensor(first_output(updated, "sgd update")?);
        }
        Ok(())
    }

    fn name(&self) -> &str {
        "SGD"
    }
}

// ── AdamW（解耦权重衰减）──────────────────────────────────────────────

#[derive(Clone, Copy, Debug)]
pub struct AdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub amsgrad: bool,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            amsgrad: false,
        }
    }
}

/// 每参数优化器状态。
#[derive(Clone, Debug)]
pub struct AdamWState {
    pub m: Option<TensorView>,
    pub v: Option<TensorView>,
    pub vmax: Option<TensorView>,
    pub step: u64,
}

pub struct AdamW {
    config: AdamWConfig,
    state: HashMap<String, AdamWState>,
}

impl AdamW {
    pub fn new(config: AdamWConfig) -> Self {
        Self {
            config,
            state: HashMap::new(),
        }
    }

    pub fn state(&self, param_name: &str) -> Option<&AdamWState> {
        self.state.get(param_name)
    }
}

/// 偏差校正系数 `1 − β^t`。
fn bias_correction(beta: f32, step: u64) -> f32 {
    1.0 - beta.powi(step as i32)
}

impl Optimizer for AdamW {
    fn step(
        &mut self,
        params: &mut ParameterSet,
        _ctx: &Context,
        _registry: &dyn KernelRegistry,
    ) -> Result<()> {
        let cfg = self.config;
        for p in params.iter_mut() {
            if !p.requires_grad() {
                continue;
            }
            let Some(grad) = p.grad().cloned() else {
                continue;
            };
            let entry = self
                .state
                .entry(p.name().to_string())
                .or_insert(AdamWState {
                    m: None,
                    v: None,
                    vmax: None,
                    step: 0,
                });
            entry.step += 1;
            let t = entry.step;
            let bc1 = bias_correction(cfg.beta1, t);
            let bc2 = bias_correction(cfg.beta2, t);

            // 状态生命周期与偏差校正系数是真实计算；矩估计 / 预条件器 / 参数步长所需的
            // 逐元素内核（平方、除、开方、收缩）尚未在参考档登记，到此显式停在边界，
            // 不再以 `let _ =` 静默丢弃。
            let _ = (bc1, bc2, cfg.eps, cfg.amsgrad, cfg.weight_decay);
            let _ = entry.m.replace(grad.clone());
            let _ = entry.v.replace(grad);
            return Err(FrameError::NotImplemented(
                "adamW moment/preconditioner update kernel",
            ));
        }
        Ok(())
    }

    fn name(&self) -> &str {
        "AdamW"
    }
}

/// 优化器状态快照（检查点保存/恢复用）。
#[derive(Clone, Debug, Default)]
pub struct OptimizerSnapshot {
    pub kind: String,
    pub params: HashMap<String, AdamWState>,
}

impl OptimizerSnapshot {
    pub fn capture(opt: &AdamW) -> Self {
        Self {
            kind: "AdamW".into(),
            params: opt.state.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::context::Context;
    use crate::pipeline::dispatch::{Dispatcher, Operator};
    use crate::pipeline::reference::register_reference;
    use crate::prof::operator::OpDef;
    use crate::prof::parameter::Parameter;
    use crate::std::shape::Shape;
    use crate::storage::Storage;
    use crate::train::autodiff::GradFn;

    fn host_f32(dims: &[usize], elems: &[f32]) -> TensorView {
        let mut bytes = Vec::with_capacity(elems.len() * 4);
        for e in elems {
            bytes.extend_from_slice(&e.to_le_bytes());
        }
        let storage = Storage::from_host(bytes, DType::F32, DeviceId::cpu());
        TensorView::contiguous(storage, Shape::new(dims)).expect("view")
    }

    fn read_f32(view: &TensorView) -> Vec<f32> {
        let bytes = view.storage().host_bytes().expect("host bytes");
        (0..view.numel_checked().expect("numel"))
            .map(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
            .collect()
    }

    fn reference_registry() -> Dispatcher {
        let mut registry = Dispatcher::new();
        register_reference(&mut registry, DeviceId::cpu());
        registry
    }

    crate::rstest!(sgd_plain_step_dispatches_update, [] {
        let param = Parameter::trainable(
            "w",
            host_f32(&[2], &[1.0, 2.0]),
        );
        let mut params = ParameterSet::new(vec![param]);
        params
            .get_mut("w")
            .expect("param")
            .set_grad(Some(host_f32(&[2], &[0.5, 1.0])));

        let registry = reference_registry();
        let ctx = Context::new(DeviceId::cpu(), crate::device::framework::Framework::native());
        let mut sgd = Sgd::new(SgdConfig {
            lr: 0.1,
            ..Default::default()
        });
        sgd.step(&mut params, &ctx, &registry)
            .expect("plain sgd dispatches update");

        let next = read_f32(params.get("w").expect("param").tensor());
        assert!((next[0] - 0.95).abs() < 1e-6);
        assert!((next[1] - 1.9).abs() < 1e-6);
    });

    crate::rstest!(adamw_unimplemented_boundary_explicit, [] {
        let param = Parameter::trainable("w", host_f32(&[2], &[1.0, 2.0]));
        let mut params = ParameterSet::new(vec![param]);
        params
            .get_mut("w")
            .expect("param")
            .set_grad(Some(host_f32(&[2], &[0.5, 1.0])));

        let registry = reference_registry();
        let ctx = Context::new(DeviceId::cpu(), crate::device::framework::Framework::native());
        let mut adamw = AdamW::new(AdamWConfig::default());
        let result = adamw.step(&mut params, &ctx, &registry);
        assert!(matches!(
            result,
            Err(FrameError::NotImplemented(_))
        ));
    });

    struct DummyAdjoint;

    impl GradFn for DummyAdjoint {
        fn name(&self) -> &str {
            "dummy"
        }

        fn apply(
            &self,
            _grad_out: &[TensorView],
            _saved: &[TensorView],
        ) -> Result<Vec<TensorView>> {
            Ok(Vec::new())
        }
    }

    struct KernelWithAdjoint {
        def: OpDef,
    }

    impl crate::pipeline::dispatch::Operator for KernelWithAdjoint {
        fn def(&self) -> &OpDef {
            &self.def
        }

        fn forward(
            &self,
            _ctx: &dyn crate::exec::ExecutionContext,
            _inputs: &[TensorView],
        ) -> Result<Vec<TensorView>> {
            Ok(Vec::new())
        }

        fn adjoint(&self) -> Option<Box<dyn GradFn>> {
            Some(Box::new(DummyAdjoint))
        }
    }

    crate::rstest!(operator_exposes_adjoint_hook, [] {
        let kernel = KernelWithAdjoint {
            def: OpDef::new(crate::prof::operator::OpKind::Add, "with_adjoint"),
        };
        let adjoint = kernel.adjoint().expect("adjoint attached");
        assert_eq!(adjoint.name(), "dummy");
    });
}
