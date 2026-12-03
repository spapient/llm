//! 优化器：SGD（含动量 / Nesterov）与 AdamW（解耦权重衰减）。
//!
//! AdamW 对照 LOSHCHILOV & HUTTER (2019) 与 PyTorch `torch.optim.AdamW`：
//! 权重衰减与预条件器解耦——先对参数做均匀乘性收缩 `θ ← θ(1−ηλ)`，
//! 一阶/二阶矩只由数据梯度 `g` 估计，不再把衰减混进动量/方差。
//!
//! 状态生命周期、矩估计 / 衰减顺序与偏差校正系数由本层真实持有；逐元素张量
//! 运算下沉到注册的优化器内核（通过 dispatcher）。参数分组与状态持久化留后续。

use crate::api::{ExecutionContext, KernelRunner};
use crate::device::DeviceId;
use crate::dtype::DType;
use crate::prof::operator::OpKind;
use crate::prof::parameter::{GradEntry, ParameterSet};
use crate::shape::Shape;
use crate::std::error::{FrameError, Result};
use crate::std::toml::{self, extract_or, Table};
use crate::storage::Storage;
use crate::tensor::TensorView;
use std::collections::HashMap;

/// 优化器契约：每个 step 经注册表派发逐元素更新；zero_grad 清空梯度槽。
///
/// 注册表抽象让更新内核可按设备 / 精度替换：优化器只面向 [`KernelRunner`] 执行面，
/// 不绑定具体后端内核；状态生命周期与偏差校正由本层持有，张量运算下沉到内核。
pub trait Optimizer: Send + Sync {
    fn step(
        &mut self,
        params: &mut ParameterSet,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
    ) -> Result<()>;

    fn zero_grad(&mut self, params: &mut ParameterSet) {
        for p in params.iter_mut() {
            p.zero_grad();
        }
    }

    /// 当前基线学习率（调度器回填 / 监控对账用）。
    fn current_lr(&self) -> f32;

    /// 回填本步学习率；调度器在 [`step`](Self::step) 前按全局步数计算后调用。
    fn set_lr(&mut self, lr: f32);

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
    registry: &dyn KernelRunner,
    x: &TensorView,
    value: f32,
    label: &str,
) -> Result<TensorView> {
    let factor = scalar_view(value, ctx.device())?;
    crate::pipeline::run_one(ctx, registry, OpKind::Scale, &[x.clone(), factor], label)
}

/// 指数滑动平均：`new = coeff_old·old + coeff_grad·grad`（动量缓冲 / 一阶矩 / 二阶矩共用）。
fn ema_update(
    ctx: &dyn ExecutionContext,
    registry: &dyn KernelRunner,
    old: &TensorView,
    coeff_old: f32,
    grad: &TensorView,
    coeff_grad: f32,
    label: &str,
) -> Result<TensorView> {
    let old_scaled = scale_view(ctx, registry, old, coeff_old, label)?;
    let grad_scaled = scale_view(ctx, registry, grad, coeff_grad, label)?;
    crate::pipeline::run_one(
        ctx,
        registry,
        OpKind::Add,
        &[old_scaled, grad_scaled],
        label,
    )
}

// ── SGD ──────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq)]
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

/// SGD 档案段允许的键（`kind` 由外层分派透传，子层白名单一并放行）。
const SGD_KEYS: &[&str] = &[
    "kind",
    "lr",
    "momentum",
    "dampening",
    "weight_decay",
    "nesterov",
];

impl SgdConfig {
    /// 从档案表装配；缺失字段回退 [`Default`]，未知键报 [`FrameError::Format`]。
    pub fn from_table(table: &Table, owner: &str) -> Result<Self> {
        toml::reject_unknown(table, SGD_KEYS, owner)?;
        let default = Self::default();
        Ok(Self {
            lr: extract_or(table, "lr", default.lr),
            momentum: extract_or(table, "momentum", default.momentum),
            dampening: extract_or(table, "dampening", default.dampening),
            weight_decay: extract_or(table, "weight_decay", default.weight_decay),
            nesterov: extract_or(table, "nesterov", default.nesterov),
        })
    }

    /// 不变量校验：学习率为正；动量 / 阻尼 ∈ [0,1]；权重衰减非负。
    pub fn validate(&self) -> Result<()> {
        if self.lr <= 0.0 {
            return Err(FrameError::InvalidState("sgd lr must be > 0".into()));
        }
        if !(0.0..=1.0).contains(&self.momentum) {
            return Err(FrameError::InvalidState(
                "sgd momentum must be in [0, 1]".into(),
            ));
        }
        if !(0.0..=1.0).contains(&self.dampening) {
            return Err(FrameError::InvalidState(
                "sgd dampening must be in [0, 1]".into(),
            ));
        }
        if self.weight_decay < 0.0 {
            return Err(FrameError::InvalidState(
                "sgd weight_decay must be >= 0".into(),
            ));
        }
        Ok(())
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
}

impl Optimizer for Sgd {
    fn step(
        &mut self,
        params: &mut ParameterSet,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
    ) -> Result<()> {
        let cfg = self.config;
        for entry in params.grad_entries() {
            let GradEntry {
                param: p,
                grad,
                tensor: param,
            } = entry;
            let mut g = grad;

            // 耦合权重衰减：g ← g + λ·p（对齐 PyTorch SGD 的 weight_decay 口径）。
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
            let slot = self.state.entry(p.name().to_string()).or_default();
            let buf = if cfg.momentum != 0.0 {
                let vel = slot.velocity.get_or_insert(zero_like(&param)?).clone();
                let next = ema_update(
                    ctx,
                    registry,
                    &vel,
                    cfg.momentum,
                    &g,
                    1.0 - cfg.dampening,
                    "momentum buf",
                )?;
                slot.velocity = Some(next.clone());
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

    fn current_lr(&self) -> f32 {
        self.config.lr
    }

    fn set_lr(&mut self, lr: f32) {
        self.config.lr = lr;
    }

    fn name(&self) -> &str {
        "SGD"
    }
}

// ── AdamW（解耦权重衰减）──────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq)]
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

/// AdamW 档案段允许的键（`kind` 由外层分派透传，子层白名单一并放行）。
const ADAMW_KEYS: &[&str] = &[
    "kind",
    "lr",
    "beta1",
    "beta2",
    "eps",
    "weight_decay",
    "amsgrad",
];

impl AdamWConfig {
    /// 从档案表装配；缺失字段回退 [`Default`]，未知键报 [`FrameError::Format`]。
    pub fn from_table(table: &Table, owner: &str) -> Result<Self> {
        toml::reject_unknown(table, ADAMW_KEYS, owner)?;
        let default = Self::default();
        Ok(Self {
            lr: extract_or(table, "lr", default.lr),
            beta1: extract_or(table, "beta1", default.beta1),
            beta2: extract_or(table, "beta2", default.beta2),
            eps: extract_or(table, "eps", default.eps),
            weight_decay: extract_or(table, "weight_decay", default.weight_decay),
            amsgrad: extract_or(table, "amsgrad", default.amsgrad),
        })
    }

    /// 不变量校验：学习率 / ε 为正；β₁/β₂ ∈ [0,1)；权重衰减非负。
    pub fn validate(&self) -> Result<()> {
        if self.lr <= 0.0 {
            return Err(FrameError::InvalidState("adamw lr must be > 0".into()));
        }
        if !(0.0..1.0).contains(&self.beta1) {
            return Err(FrameError::InvalidState(
                "adamw beta1 must be in [0, 1)".into(),
            ));
        }
        if !(0.0..1.0).contains(&self.beta2) {
            return Err(FrameError::InvalidState(
                "adamw beta2 must be in [0, 1)".into(),
            ));
        }
        if self.eps <= 0.0 {
            return Err(FrameError::InvalidState("adamw eps must be > 0".into()));
        }
        if self.weight_decay < 0.0 {
            return Err(FrameError::InvalidState(
                "adamw weight_decay must be >= 0".into(),
            ));
        }
        Ok(())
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

/// 快照口径的单参数状态；按优化器 kind 分派，SGD 与 AdamW 状态同表承载。
#[derive(Clone, Debug)]
pub enum OptimizerParamState {
    /// SGD 动量速度项。
    Sgd { velocity: Option<TensorView> },
    /// AdamW 一阶 / 二阶矩、vmax 与步数（装箱以收敛枚举体积）。
    AdamW(Box<AdamWState>),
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
}

/// 偏差校正系数 `1 − β^t`；步数饱和到 `i32` 上界，避免 `as i32` 溢出回绕。
fn bias_correction(beta: f32, step: u64) -> f32 {
    let step = step.min(i32::MAX as u64) as i32;
    1.0 - beta.powi(step)
}

impl Optimizer for AdamW {
    fn step(
        &mut self,
        params: &mut ParameterSet,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
    ) -> Result<()> {
        let cfg = self.config;
        for entry in params.grad_entries() {
            let GradEntry {
                param: p,
                grad,
                tensor: param,
            } = entry;
            let state = self
                .state
                .entry(p.name().to_string())
                .or_insert(AdamWState {
                    m: None,
                    v: None,
                    vmax: None,
                    step: 0,
                });
            state.step += 1;
            let t = state.step;

            let m = state.m.get_or_insert(zero_like(&param)?).clone();
            let v = state.v.get_or_insert(zero_like(&param)?).clone();

            // 一阶 / 二阶矩：m ← β1·m + (1−β1)·g；v ← β2·v + (1−β2)·g²。
            let g2 = crate::pipeline::run_one(
                ctx,
                registry,
                OpKind::Mul,
                &[grad.clone(), grad.clone()],
                "adamw g²",
            )?;
            let new_m = ema_update(
                ctx,
                registry,
                &m,
                cfg.beta1,
                &grad,
                1.0 - cfg.beta1,
                "adamw m",
            )?;
            let new_v = ema_update(
                ctx,
                registry,
                &v,
                cfg.beta2,
                &g2,
                1.0 - cfg.beta2,
                "adamw v",
            )?;
            state.m = Some(new_m.clone());
            state.v = Some(new_v.clone());

            // 偏差校正：m̂ = m/(1−β1^t)，v̂ = v/(1−β2^t)。
            let bc1 = bias_correction(cfg.beta1, t);
            let bc2 = bias_correction(cfg.beta2, t);
            let mhat = scale_view(ctx, registry, &new_m, 1.0 / bc1, "adamw m̂")?;
            let vhat = scale_view(ctx, registry, &new_v, 1.0 / bc2, "adamw v̂")?;

            // AMSGrad：维护 vmax = max(vmax, v̂)，以 vmax 替代 v̂ 进入预条件器。
            let vhat = if cfg.amsgrad {
                let prev = state.vmax.get_or_insert(zero_like(&param)?).clone();
                let capped = crate::pipeline::run_one(
                    ctx,
                    registry,
                    OpKind::Maximum,
                    &[prev, vhat],
                    "amsgrad vmax",
                )?;
                state.vmax = Some(capped.clone());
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

    fn current_lr(&self) -> f32 {
        self.config.lr
    }

    fn set_lr(&mut self, lr: f32) {
        self.config.lr = lr;
    }

    fn name(&self) -> &str {
        "AdamW"
    }
}

// ── 优化器配置：族枚举 + 配置对象 + 工厂 ──────────────────────────────

/// 优化器族：封闭内置集合；新增族须追加变体、名表与 [`OptimizerConfig::build`] 臂。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum OptimizerKind {
    /// 随机梯度下降（含动量 / Nesterov）。
    Sgd,
    /// AdamW（解耦权重衰减）；档案缺省族。
    #[default]
    AdamW,
}

crate::name_enum!(OptimizerKind {
    Sgd => "sgd",
    AdamW => "adamw",
});

/// 优化器配置：族选择 + 对应族超参；档案装配与不变量校验在此收敛，实例化经
/// [`build`](Self::build) 产出 [`Optimizer`] 对象，配置层不持有运行状态。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OptimizerConfig {
    Sgd(SgdConfig),
    AdamW(AdamWConfig),
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self::AdamW(AdamWConfig::default())
    }
}

impl OptimizerConfig {
    /// 档案段允许的键并集（族内精确白名单由 [`SgdConfig`] / [`AdamWConfig`] 各自拦截）。
    const KEYS: &'static [&str] = &[
        "kind",
        "lr",
        "momentum",
        "dampening",
        "weight_decay",
        "nesterov",
        "beta1",
        "beta2",
        "eps",
        "amsgrad",
    ];

    /// 所属优化器族。
    pub fn kind(&self) -> OptimizerKind {
        match self {
            Self::Sgd(_) => OptimizerKind::Sgd,
            Self::AdamW(_) => OptimizerKind::AdamW,
        }
    }

    /// 基线学习率（调度器乘子作用的锚点）。
    pub fn base_lr(&self) -> f32 {
        match self {
            Self::Sgd(config) => config.lr,
            Self::AdamW(config) => config.lr,
        }
    }

    /// 从档案表装配：先解析 `kind`，再分派到对应族配置；未知族 / 键报 [`FrameError::Format`]。
    pub fn from_table(table: &Table, owner: &str) -> Result<Self> {
        toml::reject_unknown(table, Self::KEYS, owner)?;
        let kind =
            toml::enum_opt(table, "kind", owner, OptimizerKind::from_name)?.unwrap_or_default();
        Ok(match kind {
            OptimizerKind::Sgd => Self::Sgd(SgdConfig::from_table(table, owner)?),
            OptimizerKind::AdamW => Self::AdamW(AdamWConfig::from_table(table, owner)?),
        })
    }

    /// 委托族配置做不变量校验。
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Sgd(config) => config.validate(),
            Self::AdamW(config) => config.validate(),
        }
    }

    /// 实例化优化器：配置 → [`Optimizer`] 对象；状态缓冲在 `step` 时按需惰性分配。
    pub fn build(self) -> Result<Box<dyn Optimizer>> {
        Ok(match self {
            Self::Sgd(config) => Box::new(Sgd::new(config)),
            Self::AdamW(config) => Box::new(AdamW::new(config)),
        })
    }
}

/// 优化器状态快照（检查点保存/恢复用）；`params` 按参数名承载各 kind 的状态。
#[derive(Clone, Debug, Default)]
pub struct OptimizerSnapshot {
    pub kind: String,
    pub params: HashMap<String, OptimizerParamState>,
}

impl OptimizerSnapshot {
    /// 捕获 AdamW 全量矩状态。
    pub fn capture_adamw(opt: &AdamW) -> Self {
        Self {
            kind: "AdamW".into(),
            params: opt
                .state
                .iter()
                .map(|(name, state)| {
                    (
                        name.clone(),
                        OptimizerParamState::AdamW(Box::new(state.clone())),
                    )
                })
                .collect(),
        }
    }

    /// 捕获 SGD 动量速度项。
    pub fn capture_sgd(opt: &Sgd) -> Self {
        Self {
            kind: "SGD".into(),
            params: opt
                .state
                .iter()
                .map(|(name, state)| {
                    (
                        name.clone(),
                        OptimizerParamState::Sgd {
                            velocity: state.velocity.clone(),
                        },
                    )
                })
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::Operator;
    use crate::prof::operator::OpDef;
    use crate::prof::parameter::Parameter;
    use crate::registry::Dispatcher;
    use crate::test::{fixture_cpu_ctx, fixture_f32, fixture_reference_registry, read_f32};
    use crate::train::autodiff::GradFn;

    /// 两元素可训练参数（权重 `[1.0, 2.0]`、梯度 `[0.5, 1.0]`）+ 参考注册表 / CPU 上下文；
    /// 四个优化器步入口共用同一夹具，用例只声明配置与期望步长。
    fn two_param_case() -> (ParameterSet, crate::context::Context, Dispatcher) {
        let param = Parameter::trainable("w", fixture_f32(&[2], &[1.0, 2.0]));
        let mut params = ParameterSet::new(vec![param]);
        params
            .get_mut("w")
            .expect("param")
            .set_grad(Some(fixture_f32(&[2], &[0.5, 1.0])));
        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        (params, ctx, registry)
    }

    crate::rstest!(optimizer_config_parses_sgd_and_builds, [] {
        let table = crate::std::toml::parse(
            r#"
            kind = "sgd"
            lr = 0.01
            momentum = 0.9
            weight_decay = 0.0001
            nesterov = true
            "#,
        )
        .expect("toml");
        let cfg = OptimizerConfig::from_table(&table, "train.optimizer").expect("sgd cfg");
        assert_eq!(cfg.kind(), OptimizerKind::Sgd);
        let OptimizerConfig::Sgd(sgd) = cfg else {
            panic!("expected sgd");
        };
        assert_eq!(sgd.lr, 0.01);
        assert_eq!(sgd.momentum, 0.9);
        assert!(sgd.nesterov);
        cfg.validate().expect("sgd inside range");
        let opt = cfg.build().expect("build sgd");
        assert_eq!(opt.name(), "SGD");
    });

    crate::rstest!(optimizer_config_defaults_to_adamw, [] {
        let table = crate::std::toml::parse("").expect("empty toml");
        let cfg = OptimizerConfig::from_table(&table, "train.optimizer").expect("default cfg");
        assert_eq!(cfg.kind(), OptimizerKind::AdamW);
        cfg.validate().expect("adamw default inside range");
        let opt = cfg.build().expect("build adamw");
        assert_eq!(opt.name(), "AdamW");
    });

    crate::rstest!(optimizer_config_adamw_fields_roundtrip, [] {
        let table = crate::std::toml::parse(
            r#"
            kind = "adamw"
            lr = 0.0005
            beta1 = 0.8
            beta2 = 0.95
            eps = 1e-6
            weight_decay = 0.02
            amsgrad = true
            "#,
        )
        .expect("toml");
        let cfg = OptimizerConfig::from_table(&table, "train.optimizer").expect("adamw cfg");
        let OptimizerConfig::AdamW(adamw) = cfg else {
            panic!("expected adamw");
        };
        assert_eq!(adamw.lr, 0.0005);
        assert_eq!(adamw.beta1, 0.8);
        assert_eq!(adamw.beta2, 0.95);
        assert_eq!(adamw.eps, 1e-6);
        assert!(adamw.amsgrad);
        cfg.validate().expect("adamw inside range");
    });

    crate::rstest!(optimizer_config_rejects_unknown_kind_and_key, [] {
        let bad_kind = crate::std::toml::parse(r#"kind = "rmsprop""#).expect("toml");
        assert!(OptimizerConfig::from_table(&bad_kind, "train.optimizer").is_err());
        let bad_key = crate::std::toml::parse(r#"momentum = 0.9"#).expect("toml");
        // 未指定 kind（默认 adamw）下出现 SGD 专属键，族内白名单拦截。
        assert!(OptimizerConfig::from_table(&bad_key, "train.optimizer").is_err());
    });

    crate::rstest!(sgd_config_rejects_out_of_range, [] {
        let mut cfg = SgdConfig {
            lr: -1.0,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
        cfg.lr = 1e-3;
        cfg.momentum = 1.5;
        assert!(cfg.validate().is_err());
    });

    crate::rstest!(adamw_config_rejects_out_of_range, [] {
        let mut cfg = AdamWConfig {
            beta2: 1.2,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
        cfg.beta2 = 0.999;
        cfg.eps = 0.0;
        assert!(cfg.validate().is_err());
    });

    crate::rstest!(sgd_plain_step_dispatches_update, [] {
        let (mut params, ctx, registry) = two_param_case();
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
        let (mut params, ctx, registry) = two_param_case();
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
        let (mut params, ctx, registry) = two_param_case();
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

    crate::rstest!(sgd_nesterov_augments_direction_with_momentum, [] {
        let (mut params, ctx, registry) = two_param_case();
        let mut sgd = Sgd::new(SgdConfig {
            lr: 0.1,
            momentum: 0.9,
            nesterov: true,
            ..Default::default()
        });
        sgd.step(&mut params, &ctx, &registry)
            .expect("nesterov steps");

        let next = read_f32(params.get("w").expect("param").tensor());
        // 首步 v = g；Nesterov 方向 = g + μ·v = (1+μ)·g；p ← p − η·dir。
        // dir = [0.95, 1.9]；p = [0.905, 1.81]。
        assert!((next[0] - 0.905).abs() < 1e-6);
        assert!((next[1] - 1.81).abs() < 1e-6);
    });

    crate::rstest!(optimizer_zero_grad_clears_gradient_slot, [] {
        let (mut params, _ctx, _registry) = two_param_case();
        let mut sgd = Sgd::new(SgdConfig::default());
        assert!(params.get("w").expect("param").grad().is_some());
        sgd.zero_grad(&mut params);
        assert!(params.get("w").expect("param").grad().is_none());
    });

    crate::rstest!(adamw_first_step_matches_preconditioned_update, [] {
        let (mut params, ctx, registry) = two_param_case();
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

    crate::rstest!(adamw_amsgrad_runs_two_steps_and_snapshots_state, [] {
        let (mut params, ctx, registry) = two_param_case();
        let mut adamw = AdamW::new(AdamWConfig {
            amsgrad: true,
            ..Default::default()
        });
        adamw
            .step(&mut params, &ctx, &registry)
            .expect("amsgrad step 1");
        adamw
            .step(&mut params, &ctx, &registry)
            .expect("amsgrad step 2");

        let snap = OptimizerSnapshot::capture_adamw(&adamw);
        assert_eq!(snap.kind, "AdamW");
        let OptimizerParamState::AdamW(state) = &snap.params["w"] else {
            panic!("expected AdamW state")
        };
        assert_eq!(state.step, 2);
        assert!(state.vmax.is_some());
    });

    crate::rstest!(sgd_snapshot_captures_momentum_velocity, [] {
        let (mut params, ctx, registry) = two_param_case();
        let mut sgd = Sgd::new(SgdConfig {
            lr: 0.1,
            momentum: 0.9,
            ..Default::default()
        });
        sgd.step(&mut params, &ctx, &registry)
            .expect("momentum step");

        let snap = OptimizerSnapshot::capture_sgd(&sgd);
        assert_eq!(snap.kind, "SGD");
        let OptimizerParamState::Sgd { velocity } = &snap.params["w"] else {
            panic!("expected SGD state")
        };
        assert!(velocity.is_some());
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

    impl crate::api::Operator for KernelWithAdjoint {
        fn def(&self) -> &OpDef {
            &self.def
        }

        fn forward(
            &self,
            _ctx: &dyn crate::api::ExecutionContext,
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
