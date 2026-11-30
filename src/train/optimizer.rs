//! 优化器：SGD（含动量 / Nesterov）与 AdamW（解耦权重衰减）。
//!
//! AdamW 对照 LOSHCHILOV & HUTTER (2019) 与 PyTorch `torch.optim.AdamW`：
//! 权重衰减与预条件器解耦——先对参数做均匀乘性收缩 `θ ← θ(1−ηλ)`，
//! 一阶/二阶矩只由数据梯度 `g` 估计，不再把衰减混进动量/方差。
//!
//! 状态生命周期、矩估计 / 衰减顺序与偏差校正系数由本层真实持有；逐元素张量
//! 运算下沉到注册的优化器内核（通过 dispatcher）。参数分组与状态持久化留后续。

use crate::contract::{ExecutionContext, KernelRegistry};
use crate::device::DeviceId;
use crate::dtype::DType;
use crate::prof::operator::OpKind;
use crate::prof::parameter::ParameterSet;
use crate::std::error::Result;
use crate::std::shape::Shape;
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
        ctx: &dyn ExecutionContext,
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

/// 与视图同形的零张量（优化器状态缓冲初始化用）；宽度按视图精度取，量化子字节类型按 1B 兜底。
fn zero_like(view: &TensorView) -> Result<TensorView> {
    let numel = view.numel_checked()?;
    let width = view.dtype().scalar_bytes().max(1);
    let bytes = vec![0u8; numel * width];
    let storage = Storage::from_host(bytes, view.dtype(), view.device());
    TensorView::contiguous(storage, view.shape().clone())
}

/// 经注册表按标量乘缩放张量；标签进错误定位。
fn scale_view(
    ctx: &dyn ExecutionContext,
    registry: &dyn KernelRegistry,
    x: &TensorView,
    value: f32,
    label: &str,
) -> Result<TensorView> {
    let factor = scalar_view(value, ctx.device())?;
    crate::pipeline::run_one(ctx, registry, OpKind::Scale, &[x.clone(), factor], label)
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

/// SGD 每参数动量缓冲（速度项）。
#[derive(Clone, Debug, Default)]
struct SgdState {
    velocity: Option<TensorView>,
}

pub struct Sgd {
    config: SgdConfig,
    state: HashMap<String, SgdState>,
}

impl Sgd {
    pub fn new(config: SgdConfig) -> Self {
        Self {
            config,
            state: HashMap::new(),
        }
    }

    pub fn config(&self) -> &SgdConfig {
        &self.config
    }
}

impl Optimizer for Sgd {
    fn step(
        &mut self,
        params: &mut ParameterSet,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
    ) -> Result<()> {
        let cfg = self.config;
        for p in params.iter_mut() {
            if !p.requires_grad() {
                continue;
            }
            let Some(grad) = p.grad().cloned() else {
                continue;
            };
            let param = p.tensor().clone();

            // 耦合权重衰减：g ← g + λ·p（对齐 PyTorch SGD 的 weight_decay 口径）。
            let mut g = grad;
            if cfg.weight_decay != 0.0 {
                let wd_term = scale_view(ctx, registry, &param, cfg.weight_decay, "sgd wd")?;
                g = crate::pipeline::run_one(
                    ctx,
                    registry,
                    OpKind::Add,
                    &[g, wd_term],
                    "sgd wd grad",
                )?;
            }

            // 动量缓冲：v ← μ·v + (1−dampening)·g；动量为零时直通梯度。
            let entry = self.state.entry(p.name().to_string()).or_default();
            let buf = if cfg.momentum != 0.0 {
                let vel = entry.velocity.get_or_insert(zero_like(&param)?).clone();
                let vel_scaled = scale_view(ctx, registry, &vel, cfg.momentum, "momentum vel")?;
                let g_scaled = scale_view(ctx, registry, &g, 1.0 - cfg.dampening, "momentum grad")?;
                let next = crate::pipeline::run_one(
                    ctx,
                    registry,
                    OpKind::Add,
                    &[vel_scaled, g_scaled],
                    "momentum buf",
                )?;
                entry.velocity = Some(next.clone());
                next
            } else {
                g.clone()
            };

            // Nesterov：方向 = g + μ·v；否则方向取缓冲本身。
            let direction = if cfg.nesterov && cfg.momentum != 0.0 {
                let mom = scale_view(ctx, registry, &buf, cfg.momentum, "nesterov")?;
                crate::pipeline::run_one(
                    ctx,
                    registry,
                    OpKind::Add,
                    &[g, mom],
                    "nesterov direction",
                )?
            } else {
                buf
            };

            let step = scale_view(ctx, registry, &direction, cfg.lr, "sgd step")?;
            let updated =
                crate::pipeline::run_one(ctx, registry, OpKind::Sub, &[param, step], "sgd update")?;
            p.set_tensor(updated);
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
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
    ) -> Result<()> {
        let cfg = self.config;
        for p in params.iter_mut() {
            if !p.requires_grad() {
                continue;
            }
            let Some(grad) = p.grad().cloned() else {
                continue;
            };
            let param = p.tensor().clone();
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

            let m = entry.m.get_or_insert(zero_like(&param)?).clone();
            let v = entry.v.get_or_insert(zero_like(&param)?).clone();

            // 一阶 / 二阶矩：m ← β1·m + (1−β1)·g；v ← β2·v + (1−β2)·g²。
            let g2 = crate::pipeline::run_one(
                ctx,
                registry,
                OpKind::Mul,
                &[grad.clone(), grad.clone()],
                "adamw g²",
            )?;
            let new_m = {
                let m_scaled = scale_view(ctx, registry, &m, cfg.beta1, "adamw m β")?;
                let g_scaled = scale_view(ctx, registry, &grad, 1.0 - cfg.beta1, "adamw m (1−β)")?;
                crate::pipeline::run_one(
                    ctx,
                    registry,
                    OpKind::Add,
                    &[m_scaled, g_scaled],
                    "adamw m",
                )?
            };
            let new_v = {
                let v_scaled = scale_view(ctx, registry, &v, cfg.beta2, "adamw v β")?;
                let g2_scaled = scale_view(ctx, registry, &g2, 1.0 - cfg.beta2, "adamw v (1−β)")?;
                crate::pipeline::run_one(
                    ctx,
                    registry,
                    OpKind::Add,
                    &[v_scaled, g2_scaled],
                    "adamw v",
                )?
            };
            entry.m = Some(new_m.clone());
            entry.v = Some(new_v.clone());

            // 偏差校正：m̂ = m/(1−β1^t)，v̂ = v/(1−β2^t)。
            let bc1 = bias_correction(cfg.beta1, t);
            let bc2 = bias_correction(cfg.beta2, t);
            let mhat = scale_view(ctx, registry, &new_m, 1.0 / bc1, "adamw m̂")?;
            let vhat = scale_view(ctx, registry, &new_v, 1.0 / bc2, "adamw v̂")?;

            // AMSGrad：维护 vmax = max(vmax, v̂)，以 vmax 替代 v̂ 进入预条件器。
            let vhat = if cfg.amsgrad {
                let prev = entry.vmax.get_or_insert(zero_like(&param)?).clone();
                let capped = crate::pipeline::run_one(
                    ctx,
                    registry,
                    OpKind::Maximum,
                    &[prev, vhat],
                    "amsgrad vmax",
                )?;
                entry.vmax = Some(capped.clone());
                capped
            } else {
                vhat
            };

            // 预条件器：1/(√v̂ + ε)；参数步长 = m̂·预条件器。
            let sq = crate::pipeline::run_one(ctx, registry, OpKind::Sqrt, &[vhat], "adamw sqrt")?;
            let eps_view = scalar_view(cfg.eps, ctx.device())?;
            let denom = crate::pipeline::run_one(
                ctx,
                registry,
                OpKind::Add,
                &[sq, eps_view],
                "adamw denom",
            )?;
            let precond = crate::pipeline::run_one(
                ctx,
                registry,
                OpKind::Recip,
                &[denom],
                "adamw preconditioner",
            )?;
            let step = crate::pipeline::run_one(
                ctx,
                registry,
                OpKind::Mul,
                &[mhat, precond],
                "adamw step",
            )?;

            // 解耦权重衰减：先乘性收缩参数，再减学习率步长；衰减不进矩估计。
            let decayed = if cfg.weight_decay != 0.0 {
                scale_view(
                    ctx,
                    registry,
                    &param,
                    1.0 - cfg.lr * cfg.weight_decay,
                    "adamw decay",
                )?
            } else {
                param
            };
            let lr_step = scale_view(ctx, registry, &step, cfg.lr, "adamw lr step")?;
            let updated = crate::pipeline::run_one(
                ctx,
                registry,
                OpKind::Sub,
                &[decayed, lr_step],
                "adamw update",
            )?;
            p.set_tensor(updated);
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
    use crate::context::Context;
    use crate::contract::Operator;
    use crate::prof::operator::OpDef;
    use crate::prof::parameter::Parameter;
    use crate::test::{fixture_f32, fixture_reference_registry, read_f32};
    use crate::train::autodiff::GradFn;

    crate::rstest!(sgd_plain_step_dispatches_update, [] {
        let param = Parameter::trainable(
            "w",
            fixture_f32(&[2], &[1.0, 2.0]),
        );
        let mut params = ParameterSet::new(vec![param]);
        params
            .get_mut("w")
            .expect("param")
            .set_grad(Some(fixture_f32(&[2], &[0.5, 1.0])));

        let registry = fixture_reference_registry();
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

    crate::rstest!(sgd_weight_decay_couples_to_gradient, [] {
        let param = Parameter::trainable("w", fixture_f32(&[2], &[1.0, 2.0]));
        let mut params = ParameterSet::new(vec![param]);
        params
            .get_mut("w")
            .expect("param")
            .set_grad(Some(fixture_f32(&[2], &[0.5, 1.0])));

        let registry = fixture_reference_registry();
        let ctx = Context::new(DeviceId::cpu(), crate::device::framework::Framework::native());
        let mut sgd = Sgd::new(SgdConfig {
            lr: 0.1,
            weight_decay: 0.1,
            ..Default::default()
        });
        sgd.step(&mut params, &ctx, &registry)
            .expect("sgd with weight decay steps");

        let next = read_f32(params.get("w").expect("param").tensor());
        // g′ = g + λ·p = [0.6, 1.2]；p ← p − η·g′ = [0.94, 1.88]。
        assert!((next[0] - 0.94).abs() < 1e-6);
        assert!((next[1] - 1.88).abs() < 1e-6);
    });

    crate::rstest!(sgd_momentum_first_step_matches_velocity, [] {
        let param = Parameter::trainable("w", fixture_f32(&[2], &[1.0, 2.0]));
        let mut params = ParameterSet::new(vec![param]);
        params
            .get_mut("w")
            .expect("param")
            .set_grad(Some(fixture_f32(&[2], &[0.5, 1.0])));

        let registry = fixture_reference_registry();
        let ctx = Context::new(DeviceId::cpu(), crate::device::framework::Framework::native());
        let mut sgd = Sgd::new(SgdConfig {
            lr: 0.1,
            momentum: 0.9,
            ..Default::default()
        });
        sgd.step(&mut params, &ctx, &registry)
            .expect("sgd momentum steps");

        let next = read_f32(params.get("w").expect("param").tensor());
        // 首步缓冲初值为零：v = g；p ← p − η·v。
        assert!((next[0] - 0.95).abs() < 1e-6);
        assert!((next[1] - 1.9).abs() < 1e-6);
    });

    crate::rstest!(adamw_first_step_matches_preconditioned_update, [] {
        let param = Parameter::trainable("w", fixture_f32(&[2], &[1.0, 2.0]));
        let mut params = ParameterSet::new(vec![param]);
        params
            .get_mut("w")
            .expect("param")
            .set_grad(Some(fixture_f32(&[2], &[0.5, 1.0])));

        let registry = fixture_reference_registry();
        let ctx = Context::new(DeviceId::cpu(), crate::device::framework::Framework::native());
        let mut adamw = AdamW::new(AdamWConfig::default());
        adamw
            .step(&mut params, &ctx, &registry)
            .expect("adamw steps");

        let next = read_f32(params.get("w").expect("param").tensor());
        // 首步校正后 m̂=[0.5,1.0]、v̂=[0.25,1.0]；预条件步长 ≈[1,1]，
        // 解耦衰减后 p ← p·(1−ηλ) − η·step ≈ [0.99899, 1.99898]。
        assert!((next[0] - 0.99899).abs() < 1e-5);
        assert!((next[1] - 1.99898).abs() < 1e-5);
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

    impl crate::contract::Operator for KernelWithAdjoint {
        fn def(&self) -> &OpDef {
            &self.def
        }

        fn forward(
            &self,
            _ctx: &dyn crate::contract::ExecutionContext,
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
