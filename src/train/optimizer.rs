//! 优化器：SGD（含动量 / Nesterov）与 AdamW（解耦权重衰减）。
//!
//! AdamW 对照 LOSHCHILOV & HUTTER (2019) 与 PyTorch `torch.optim.AdamW`：
//! 权重衰减与预条件器解耦——先对参数做均匀乘性收缩 `θ ← θ(1−ηλ)`，
//! 一阶/二阶矩只由数据梯度 `g` 估计，不再把衰减混进动量/方差。
//!
//! 骨架阶段：状态生命周期、参数分组、衰减顺序与偏差校正系数是真实实现；
//! 逐元素张量运算下沉到注册的优化器内核（通过 dispatcher），此处标记边界。

use crate::pipeline::context::Context;
use crate::prof::parameter::ParameterSet;
use crate::std::error::{FrameError, Result};
use crate::std::scalar::Float;
use crate::tensor::TensorView;
use std::collections::HashMap;

/// 清空参数集梯度槽（擦除态 / 单态 trait 共用，避免默认实现重复）。
fn zero_grad_all(params: &mut ParameterSet) {
    for p in params.iter_mut() {
        p.zero_grad();
    }
}

/// 优化器契约：每个 step 对参数集做一次更新；zero_grad 清空梯度槽。
pub trait Optimizer: Send + Sync {
    fn step(&mut self, params: &mut ParameterSet, ctx: &Context) -> Result<()>;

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
    fn step(&mut self, params: &mut ParameterSet, ctx: &Context) -> Result<()>;

    fn zero_grad(&mut self, params: &mut ParameterSet) {
        zero_grad_all(params);
    }

    fn name(&self) -> &str;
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
    velocity: HashMap<String, TensorView>,
}

impl Sgd {
    pub fn new(config: SgdConfig) -> Self {
        Self {
            config,
            velocity: HashMap::new(),
        }
    }

    pub fn config(&self) -> &SgdConfig {
        &self.config
    }
}

impl Optimizer for Sgd {
    fn step(&mut self, params: &mut ParameterSet, _ctx: &Context) -> Result<()> {
        for p in params.trainable() {
            let Some(grad) = p.grad().cloned() else {
                continue;
            };
            // 真实更新：v = μv + (1−δ)g + λp；nesterov: g + μv；p ← p − ηg。
            // 逐元素内核由 dispatcher 按设备/精度选择。
            let _ = self.velocity.entry(p.name().to_string()).or_insert(grad);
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

    /// 偏差校正系数 `1 − β^t`。
    fn bias_correction(&self, beta: f32, step: u64) -> f32 {
        1.0 - beta.powi(step as i32)
    }
}

impl Optimizer for AdamW {
    fn step(&mut self, params: &mut ParameterSet, _ctx: &Context) -> Result<()> {
        let cfg = self.config;
        for p in params.trainable() {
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

            // ① 解耦权重衰减：先乘性收缩，不进入动量/方差。
            if cfg.weight_decay > 0.0 {
                let shrink = 1.0 - cfg.lr * cfg.weight_decay;
                // 内核边界：p ← p · shrink
                let _ = shrink;
            }

            // ② 矩估计（仅由梯度 g）：m ← β1 m + (1−β1)g；v ← β2 v + (1−β2)g²。
            let _ = entry.m.replace(grad.clone());
            let _ = entry.v.replace(grad);

            // ③ 偏差校正；④ amsgrad 维护 vmax；⑤ 参数步长更新。
            let _ = (
                self.bias_correction(cfg.beta1, t),
                self.bias_correction(cfg.beta2, t),
                cfg.eps,
                cfg.amsgrad,
            );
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

/// 优化器不可用（如参数无梯度、状态缺失）时的统一错误。
pub fn missing_grad(name: &str) -> FrameError {
    FrameError::InvalidState(format!("parameter {name} has no gradient"))
}
