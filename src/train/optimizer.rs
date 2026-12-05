//! 优化器：SGD（含动量 / Nesterov）与 AdamW（解耦权重衰减）。
//!
//! AdamW 对照 LOSHCHILOV & HUTTER (2019) 与 PyTorch `torch.optim.AdamW`：
//! 权重衰减与预条件器解耦——先对参数做均匀乘性收缩 `θ ← θ(1−ηλ)`，
//! 一阶/二阶矩只由数据梯度 `g` 估计，不再把衰减混进动量/方差。
//!
//! 状态生命周期、矩估计 / 衰减顺序与偏差校正系数由本层真实持有；逐元素张量
//! 运算下沉到注册的优化器内核（通过 dispatcher）。参数分组（组内 lr 乘子 /
//! 权重衰减覆盖）与状态快照回填（`snapshot` / `hydrate` 续训口径）本层持有。

use crate::api::{ExecutionContext, KernelRunner};
use crate::dtype::DType;
use crate::identity::DeviceId;
use crate::prof::operator::OpKind;
use crate::prof::parameter::{GradEntry, ParameterSet};
use crate::shape::Shape;
use crate::std::error::{FrameError, Result};
use crate::std::toml::{self, extract, extract_or, Table};
use crate::storage::Storage;
use crate::tensor::TensorView;
use std::collections::{HashMap, HashSet};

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

    /// 捕获全量状态快照（检查点保存口径）。
    fn snapshot(&self) -> OptimizerSnapshot;

    /// 从状态快照回填本优化器状态（kind 标签不匹配报错）；回填后续跑与连续训练轨迹一致。
    fn restore(&mut self, snapshot: &OptimizerSnapshot) -> Result<()>;
}

/// 不变量断言：`ok` 为假即报 `{owner} {field} must be {rule}`；NaN 上的比较为假，一并拒绝。
fn require(ok: bool, owner: &str, field: &str, rule: &str) -> Result<()> {
    if !ok {
        return Err(FrameError::InvalidState(format!(
            "{owner} {field} must be {rule}"
        )));
    }
    Ok(())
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
    crate::api::run_one(ctx, registry, OpKind::Scale, &[x.clone(), factor], label)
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
    crate::api::run_one(
        ctx,
        registry,
        OpKind::Add,
        &[old_scaled, grad_scaled],
        label,
    )
}

// ── 参数分组 ─────────────────────────────────────────────────────────

/// 参数分组：按参数名精确匹配；组内 `lr_mult` 乘基线 lr（与调度器乘子复合，见
/// [`Trainer`](super::Trainer) 口径），`weight_decay` 绝对覆盖基线（偏置 / 归一化层
/// 置零权重衰减的典型用法）。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParamGroup {
    /// 组内参数名（与参数树注册名一致）；不得为空、不得跨组重复。
    pub names: Vec<String>,
    /// 学习率乘子；`None` 用基线。
    pub lr_mult: Option<f32>,
    /// 权重衰减覆盖；`None` 用基线。
    pub weight_decay: Option<f32>,
}

/// 参数组档案段允许的键。
const GROUP_KEYS: &[&str] = &["names", "lr_mult", "weight_decay"];

impl ParamGroup {
    /// 从 `[[train.param_groups]]` 条目装配；`names` 必填非空，未知键报 [`FrameError::Format`]。
    pub fn from_table(table: &Table, owner: &str) -> Result<Self> {
        toml::reject_unknown(table, GROUP_KEYS, owner)?;
        let names = toml::extract_array::<String>(table, "names");
        if names.is_empty() {
            return Err(FrameError::Format(format!("{owner} missing names")));
        }
        Ok(Self {
            names,
            lr_mult: extract(table, "lr_mult"),
            weight_decay: extract(table, "weight_decay"),
        })
    }

    /// 单组不变量：名字非空；lr 乘子为正；权重衰减非负。
    pub fn validate(&self) -> Result<()> {
        if self.names.is_empty() {
            return Err(FrameError::InvalidState(
                "param_group names is empty".into(),
            ));
        }
        if let Some(m) = self.lr_mult {
            require(m > 0.0, "param_group", "lr_mult", "> 0")?;
        }
        if let Some(w) = self.weight_decay {
            require(w >= 0.0, "param_group", "weight_decay", ">= 0")?;
        }
        Ok(())
    }
}

/// 全组不变量：逐组校验 + 参数名跨组唯一（同参双组即歧义，直接拒绝）。
pub fn validate_param_groups(groups: &[ParamGroup]) -> Result<()> {
    let mut seen = HashSet::new();
    for group in groups {
        group.validate()?;
        for name in &group.names {
            if !seen.insert(name.clone()) {
                return Err(FrameError::InvalidState(format!(
                    "param group duplicate name {name}"
                )));
            }
        }
    }
    Ok(())
}

/// 按参数名解析组覆盖，返回有效 `(lr, weight_decay)`；未命中即基线。
fn resolve_group(groups: &[ParamGroup], name: &str, base_lr: f32, base_wd: f32) -> (f32, f32) {
    for group in groups {
        if group.names.iter().any(|n| n == name) {
            return (
                base_lr * group.lr_mult.unwrap_or(1.0),
                group.weight_decay.unwrap_or(base_wd),
            );
        }
    }
    (base_lr, base_wd)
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

    /// 不变量校验：学习率为正；动量 / 阻尼 ∈ \[0,1\]；权重衰减非负。
    pub fn validate(&self) -> Result<()> {
        let must = |ok, field: &str, rule: &str| require(ok, "sgd", field, rule);
        let closed = 0.0..=1.0;
        must(self.lr > 0.0, "lr", "> 0")?;
        must(closed.contains(&self.momentum), "momentum", "in [0, 1]")?;
        must(closed.contains(&self.dampening), "dampening", "in [0, 1]")?;
        must(self.weight_decay >= 0.0, "weight_decay", ">= 0")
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
    /// 参数分组覆盖；空即全量基线。
    groups: Vec<ParamGroup>,
}

impl Sgd {
    pub fn new(config: SgdConfig) -> Self {
        Self {
            config,
            state: HashMap::new(),
            groups: Vec::new(),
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

            // 参数组覆盖：有效 lr 与权重衰减按组解析，其余超参全量基线。
            let (lr, wd) = resolve_group(&self.groups, p.name(), cfg.lr, cfg.weight_decay);

            // 耦合权重衰减：g ← g + λ·p（对齐 PyTorch SGD 的 weight_decay 口径）。
            if wd != 0.0 {
                let wd_term = scale_view(ctx, registry, &param, wd, "sgd wd")?;
                g = crate::api::run_one(ctx, registry, OpKind::Add, &[g, wd_term], "sgd wd grad")?;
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
                crate::api::run_one(ctx, registry, OpKind::Add, &[g, mom], "nesterov direction")?
            } else {
                buf
            };

            let step = scale_view(ctx, registry, &direction, lr, "sgd step")?;
            let updated =
                crate::api::run_one(ctx, registry, OpKind::Sub, &[param, step], "sgd update")?;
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

    fn snapshot(&self) -> OptimizerSnapshot {
        OptimizerSnapshot::capture_sgd(self)
    }

    fn restore(&mut self, snapshot: &OptimizerSnapshot) -> Result<()> {
        if snapshot.kind != "SGD" {
            return Err(FrameError::InvalidState(format!(
                "optimizer snapshot kind {} does not match SGD",
                snapshot.kind
            )));
        }
        for (name, state) in &snapshot.params {
            match state {
                OptimizerParamState::Sgd { velocity } => {
                    self.state.insert(
                        name.clone(),
                        SgdState {
                            velocity: velocity.clone(),
                        },
                    );
                }
                other => {
                    return Err(FrameError::InvalidState(format!(
                        "sgd snapshot holds non-sgd state {other:?}"
                    )))
                }
            }
        }
        Ok(())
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

    /// 不变量校验：学习率 / ε 为正；β₁/β₂ ∈ \[0,1)；权重衰减非负。
    pub fn validate(&self) -> Result<()> {
        let must = |ok, field: &str, rule: &str| require(ok, "adamw", field, rule);
        must(self.lr > 0.0, "lr", "> 0")?;
        must((0.0..1.0).contains(&self.beta1), "beta1", "in [0, 1)")?;
        must((0.0..1.0).contains(&self.beta2), "beta2", "in [0, 1)")?;
        must(self.eps > 0.0, "eps", "> 0")?;
        must(self.weight_decay >= 0.0, "weight_decay", ">= 0")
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
    /// 参数分组覆盖；空即全量基线。
    groups: Vec<ParamGroup>,
}

impl AdamW {
    pub fn new(config: AdamWConfig) -> Self {
        Self {
            config,
            state: HashMap::new(),
            groups: Vec::new(),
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
            let g2 = crate::api::run_one(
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
                let capped = crate::api::run_one(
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
            let sq = crate::api::run_one(ctx, registry, OpKind::Sqrt, &[vhat], "adamw sqrt")?;
            let eps_view = scalar_view(cfg.eps, ctx.device())?;
            let denom =
                crate::api::run_one(ctx, registry, OpKind::Add, &[sq, eps_view], "adamw denom")?;
            let precond = crate::api::run_one(
                ctx,
                registry,
                OpKind::Recip,
                &[denom],
                "adamw preconditioner",
            )?;
            let step =
                crate::api::run_one(ctx, registry, OpKind::Mul, &[mhat, precond], "adamw step")?;

            // 参数组覆盖：有效 lr 与权重衰减按组解析；解耦衰减不进矩估计。
            let (lr, wd) = resolve_group(&self.groups, p.name(), cfg.lr, cfg.weight_decay);
            let decayed = if wd != 0.0 {
                scale_view(ctx, registry, &param, 1.0 - lr * wd, "adamw decay")?
            } else {
                param
            };
            let lr_step = scale_view(ctx, registry, &step, lr, "adamw lr step")?;
            let updated = crate::api::run_one(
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

    fn snapshot(&self) -> OptimizerSnapshot {
        OptimizerSnapshot::capture_adamw(self)
    }

    fn restore(&mut self, snapshot: &OptimizerSnapshot) -> Result<()> {
        if snapshot.kind != "AdamW" {
            return Err(FrameError::InvalidState(format!(
                "optimizer snapshot kind {} does not match AdamW",
                snapshot.kind
            )));
        }
        for (name, state) in &snapshot.params {
            match state {
                OptimizerParamState::AdamW(adam) => {
                    self.state.insert(name.clone(), (**adam).clone());
                }
                other => {
                    return Err(FrameError::InvalidState(format!(
                        "adamw snapshot holds non-adamw state {other:?}"
                    )))
                }
            }
        }
        Ok(())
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
        // 外层先按两族白名单的并集拦未知键，再分派族内精确白名单（由 SgdConfig / AdamWConfig 各自拦截）。
        toml::reject_unknown(table, &[SGD_KEYS, ADAMW_KEYS].concat(), owner)?;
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
        self.build_with_groups(Vec::new())
    }

    /// 带参数分组的实例化；分组只影响 `step` 的有效 lr 与权重衰减。
    pub fn build_with_groups(self, groups: Vec<ParamGroup>) -> Result<Box<dyn Optimizer>> {
        Ok(match self {
            Self::Sgd(config) => Box::new(Sgd {
                config,
                state: HashMap::new(),
                groups,
            }),
            Self::AdamW(config) => Box::new(AdamW {
                config,
                state: HashMap::new(),
                groups,
            }),
        })
    }

    /// 从状态快照重建优化器并回填状态（kind 标签不一致报错）；分组经
    /// [`build_with_groups`](Self::build_with_groups) 注入，快照只承载参数状态。
    pub fn hydrate(&self, snapshot: &OptimizerSnapshot) -> Result<Box<dyn Optimizer>> {
        let mut opt = self.build()?;
        opt.restore(snapshot)?;
        Ok(opt)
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
        Self::capture(opt.name(), &opt.state, |state| {
            OptimizerParamState::AdamW(Box::new(state.clone()))
        })
    }

    /// 捕获 SGD 动量速度项。
    pub fn capture_sgd(opt: &Sgd) -> Self {
        Self::capture(opt.name(), &opt.state, |state| OptimizerParamState::Sgd {
            velocity: state.velocity.clone(),
        })
    }

    /// 按 kind 归拢每参数状态；kind 标签即优化器的 [`name`](Optimizer::name)。
    fn capture<S>(
        kind: &str,
        state: &HashMap<String, S>,
        into: impl Fn(&S) -> OptimizerParamState,
    ) -> Self {
        Self {
            kind: kind.into(),
            params: state
                .iter()
                .map(|(name, state)| (name.clone(), into(state)))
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

    crate::rstest!(optimizer_validate_rejects_nan_hyperparams, [] {
        // NaN 上的“正 / 非负”比较为假：学习率、ε、权重衰减为 NaN 时不得静默通过校验。
        assert!(
            SgdConfig {
                lr: f32::NAN,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            SgdConfig {
                weight_decay: f32::NAN,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            AdamWConfig {
                lr: f32::NAN,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            AdamWConfig {
                eps: f32::NAN,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            AdamWConfig {
                weight_decay: f32::NAN,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(SgdConfig::default().validate().is_ok());
        assert!(AdamWConfig::default().validate().is_ok());
    });

    /// 双参数夹具：`w = [1.0]`（grad 0.5）与 `b = [2.0]`（grad 1.0）+ 参考注册表 / CPU 上下文。
    fn two_param_group_case() -> (ParameterSet, crate::context::Context, Dispatcher) {
        let w = Parameter::trainable("w", fixture_f32(&[1], &[1.0]));
        let b = Parameter::trainable("b", fixture_f32(&[1], &[2.0]));
        let mut params = ParameterSet::new(vec![w, b]);
        params
            .get_mut("w")
            .expect("param")
            .set_grad(Some(fixture_f32(&[1], &[0.5])));
        params
            .get_mut("b")
            .expect("param")
            .set_grad(Some(fixture_f32(&[1], &[1.0])));
        (params, fixture_cpu_ctx(), fixture_reference_registry())
    }

    crate::rstest!(sgd_param_group_overrides_lr_and_wd, [] {
        // 组 ["w"]：lr_mult 2.0（有效 lr 0.2）+ wd 0.0；"b" 走基线 lr 0.1 / wd 0.01。
        let groups = vec![ParamGroup {
            names: vec!["w".into()],
            lr_mult: Some(2.0),
            weight_decay: Some(0.0),
        }];
        let cfg = OptimizerConfig::Sgd(SgdConfig {
            lr: 0.1,
            weight_decay: 0.01,
            ..Default::default()
        });
        let mut sgd = cfg.build_with_groups(groups).expect("build");
        let (mut params, ctx, registry) = two_param_group_case();
        sgd.step(&mut params, &ctx, &registry).expect("step");
        // w：1.0 − 0.2·0.5 = 0.9；b：g' = 1.0 + 0.01·2.0 = 1.02 → 2.0 − 0.1·1.02 = 1.898。
        assert_eq!(read_f32(params.get("w").expect("w").tensor()), &[0.9]);
        let b = read_f32(params.get("b").expect("b").tensor())[0];
        assert!((b - 1.898).abs() < 1e-6, "b = {b}");
    });

    crate::rstest!(adamw_param_group_lr_mult_scales_step, [] {
        // lr 0.1、β(0.9, 0.999)、wd 0：步 1 预条件步长 = m̂/(√v̂+ε) = 1.0（g=0.5）。
        // "w" 组 lr_mult 2.0 → 1.0 − 0.2·1.0 = 0.8；"b" 基线 → 2.0 − 0.1·1.0 = 1.9。
        let groups = vec![ParamGroup {
            names: vec!["w".into()],
            lr_mult: Some(2.0),
            weight_decay: None,
        }];
        let cfg = OptimizerConfig::AdamW(AdamWConfig {
            lr: 0.1,
            weight_decay: 0.0,
            ..Default::default()
        });
        let mut adam = cfg.build_with_groups(groups).expect("build");
        let (mut params, ctx, registry) = two_param_group_case();
        adam.step(&mut params, &ctx, &registry).expect("step");
        let w = read_f32(params.get("w").expect("w").tensor())[0];
        let b = read_f32(params.get("b").expect("b").tensor())[0];
        assert!((w - 0.8).abs() < 1e-5, "w = {w}");
        assert!((b - 1.9).abs() < 1e-5, "b = {b}");
    });

    crate::rstest!(snapshot_hydrate_preserves_sgd_trajectory, [] {
        // momentum 0.9 / lr 0.1 / wd 0：步 1 v=[0.5,1.0]→p=[0.95,1.9]；步 2 v=[0.95,1.9]。
        let cfg = OptimizerConfig::Sgd(SgdConfig {
            lr: 0.1,
            momentum: 0.9,
            ..Default::default()
        });
        let mut a = cfg.build().expect("build");
        let (mut params_a, ctx, registry) = two_param_case();
        a.step(&mut params_a, &ctx, &registry).expect("step 1");
        let snap = a.snapshot();
        let mut b = cfg.hydrate(&snap).expect("hydrate");
        // 快照只承载优化器状态：新参数集（检查点权重同口径）从步 1 后的权重出发续跑。
        let after1 = read_f32(params_a.get("w").expect("w").tensor()).to_vec();
        let w = Parameter::trainable("w", fixture_f32(&[2], &after1));
        let mut params_b = ParameterSet::new(vec![w]);
        params_b
            .get_mut("w")
            .expect("param")
            .set_grad(Some(fixture_f32(&[2], &[0.5, 1.0])));
        // 连续轨迹 vs 快照重建轨迹：步 2 一致。
        a.step(&mut params_a, &ctx, &registry).expect("step 2 a");
        b.step(&mut params_b, &ctx, &registry).expect("step 2 b");
        assert_eq!(
            read_f32(params_a.get("w").expect("w").tensor()),
            read_f32(params_b.get("w").expect("w").tensor())
        );
        // 手工核算：v2=[0.95,1.9] → p2=[0.95−0.095, 1.9−0.19]=[0.855,1.71]。
        assert_eq!(
            read_f32(params_b.get("w").expect("w").tensor()),
            &[0.855, 1.71]
        );
        // 状态回填本身可检：从同一快照再 hydrate 一例，恢复的 v1 对新参数集直接生效
        // → [1.0−0.1·0.95, 2.0−0.1·1.9] = [0.905, 1.81]。
        let mut c = cfg.hydrate(&snap).expect("hydrate c");
        let (mut params_c, _, _) = two_param_case();
        c.step(&mut params_c, &ctx, &registry).expect("step on fresh params");
        assert_eq!(
            read_f32(params_c.get("w").expect("w").tensor()),
            &[0.905, 1.81]
        );
    });

    crate::rstest!(snapshot_kind_or_state_mismatch_rejected, [] {
        let sgd_snap = OptimizerSnapshot {
            kind: "SGD".into(),
            ..Default::default()
        };
        let adam_cfg = OptimizerConfig::AdamW(AdamWConfig::default());
        assert!(adam_cfg.hydrate(&sgd_snap).is_err());
        let mixed = OptimizerSnapshot {
            kind: "AdamW".into(),
            params: [(
                "w".to_string(),
                OptimizerParamState::Sgd { velocity: None },
            )]
            .into(),
        };
        assert!(adam_cfg.hydrate(&mixed).is_err());
    });

    crate::rstest!(param_group_table_roundtrip_and_validate, [] {
        let table = crate::std::toml::parse(r#"names = ["w", "b"]
lr_mult = 0.5
"#)
            .expect("toml");
        let group = ParamGroup::from_table(&table, "train.param_groups").expect("group");
        assert_eq!(group.names, vec!["w", "b"]);
        assert_eq!(group.lr_mult, Some(0.5));
        assert!(group.weight_decay.is_none());
        group.validate().expect("inside range");
        // 缺 names / 未知键拒绝。
        let missing = crate::std::toml::parse(r#"lr_mult = 0.5
    "#).expect("toml");
        assert!(ParamGroup::from_table(&missing, "train.param_groups").is_err());
        let unknown = crate::std::toml::parse(r#"names = ["w"]
k = 1
"#).expect("toml");
        assert!(ParamGroup::from_table(&unknown, "train.param_groups").is_err());
        // 单组不变量：空名、非正 lr 乘子、负 wd。
        assert!(ParamGroup::default().validate().is_err());
        assert!(ParamGroup {
            names: vec!["w".into()],
            lr_mult: Some(0.0),
            weight_decay: None,
        }
        .validate()
        .is_err());
        assert!(ParamGroup {
            names: vec!["w".into()],
            lr_mult: None,
            weight_decay: Some(-0.1),
        }
        .validate()
        .is_err());
        // 跨组重复名拒绝。
        let dup = [
            ParamGroup {
                names: vec!["w".into()],
                ..Default::default()
            },
            ParamGroup {
                names: vec!["w".into()],
                ..Default::default()
            },
        ];
        assert!(validate_param_groups(&dup).is_err());
        assert!(validate_param_groups(&[]).is_ok());
    });
}
