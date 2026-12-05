//! 损失函数：主机 f32 序列上的纯函数损失与对 pred / logits 的成对梯度。
//!
//! 本层只持有中性数值口径，不绑定设备 / 后端上下文；张量门面经 `TensorView`
//! 读主机序列后调用此处。交叉熵 / 散度按数值稳定 log-softmax 实现（先减行内最大值
//! 再取指数与对数），避免大 logit 直接 `exp` 上溢；标量累加用 `f64` 进位，防长序列
//! 中途舍入漂移。
//!
//! 聚合口径对齐 PyTorch `reduction`：[`Reduction::Mean`] 取逐元素均值、
//! [`Reduction::Sum`] 求和、[`Reduction::None`] 返回逐元素向量。
//!
//! 分层约定：叶子纯函数持公式与梯度（成对前反向），[`LossConfig`] 只做族选择、
//! 归约口径、线性权重与族超参的档案装配与分域分派；组合器 [`LossSet`] 只对同域
//! 分量做加权聚合，不揉合不同输入签名。

use crate::std::error::{FrameError, Result};
use crate::std::reduce::softmax;
use crate::std::toml::{self, extract_or, table_array, Table};

/// 损失聚合方式。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Reduction {
    /// 逐元素均值（默认）。
    #[default]
    Mean,
    /// 逐元素求和。
    Sum,
    /// 不归约：返回逐元素 / 逐分量向量。
    None,
}

crate::name_enum!(Reduction {
    Mean => "mean",
    Sum => "sum",
    None => "none",
});

/// 损失结果：标量聚合或逐元素向量。
#[derive(Clone, Debug, PartialEq)]
pub enum LossOutput {
    /// 聚合后的标量损失。
    Scalar(f32),
    /// 逐元素损失（`Reduction::None`）。
    Elements(Vec<f32>),
}

impl LossOutput {
    /// 标量损失；逐元素输出返回 `None`。
    pub fn scalar(&self) -> Option<f32> {
        match self {
            LossOutput::Scalar(value) => Some(*value),
            LossOutput::Elements(_) => None,
        }
    }

    /// 逐元素损失；标量输出返回 `None`。
    pub fn elements(&self) -> Option<&[f32]> {
        match self {
            LossOutput::Elements(values) => Some(values),
            LossOutput::Scalar(_) => None,
        }
    }
}

/// 损失族：封闭内置集合；新增损失族须在此追加变体、对齐名表、域判定与分派臂，
/// 档案不能注入未知实现。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LossKind {
    /// 均方误差（回归，p=2）。
    #[default]
    Mse,
    /// 平均绝对误差（回归，p=1）。
    Mae,
    /// Lp 范数误差（回归，`lp_power` 定阶）。
    Lp,
    /// Huber 稳健损失（回归，`huber_delta` 定阈值）。
    Huber,
    /// 交叉熵（分类，单行 logits + 类别下标）。
    CrossEntropy,
    /// 序列交叉熵（next-token：`[rows, vocab]` logits + 标签序列）。
    SequenceCe,
    /// KL 散度蒸馏（学生 / 教师两行 logits，`temperature` 定退火）。
    KlDiv,
    /// Jensen-Shannon 散度（对称散度，学生 / 教师两行 logits）。
    JsDiv,
}

crate::name_enum!(LossKind {
    Mse => "mse",
    Mae => "mae",
    Lp => "lp",
    Huber => "huber",
    CrossEntropy => "cross_entropy",
    SequenceCe => "sequence_ce",
    KlDiv => "kl_div",
    JsDiv => "js_div",
});

impl LossKind {
    /// 所属输入域（穷尽匹配）：回归 / 单样本分类 / 序列 / 散度。门面守卫与错误文案共用
    /// 同一个域名；域内各族共享输入签名与梯度口径。
    fn domain(self) -> &'static str {
        match self {
            Self::Mse | Self::Mae | Self::Lp | Self::Huber => "regression",
            Self::CrossEntropy => "classification",
            Self::SequenceCe => "sequence",
            Self::KlDiv | Self::JsDiv => "distill",
        }
    }
}

/// 损失配置：族选择 + 归约口径 + 线性权重 + 族超参。公式与梯度仍由叶子纯函数持有，
/// 本结构只做档案装配、不变量校验与分域分派；与算子画像的 `OpKind` + `OperatorConfig`
/// 同一范式。
#[derive(Clone, Debug, PartialEq)]
pub struct LossConfig {
    pub kind: LossKind,
    pub reduction: Reduction,
    /// 线性组合权重；标量损失与梯度按此缩放，逐元素态透传不二次缩放。默认 1.0。
    pub weight: f32,
    /// 标签平滑 α（分类 / 序列 CE）：目标分布 `(1−α)·onehot + α/C`；α∈\[0,1\]。
    pub smoothing: Option<f32>,
    /// 类权重向量（分类 CE）；缺省类别取权重 1.0。
    pub class_weights: Vec<f32>,
    /// 序列 CE 忽略的 pad token 下标；这些位置不进损失与梯度。
    pub pad_tokens: Vec<usize>,
    /// Huber 阈值 δ（回归）；缺省 1.0。
    pub huber_delta: Option<f32>,
    /// Lp 阶数 p（回归）；缺省 2.0，要求 p≥1。
    pub lp_power: Option<f32>,
    /// 蒸馏温度 T（KL / JS）；缺省 1.0，要求 T>0。
    pub temperature: Option<f32>,
}

impl Default for LossConfig {
    fn default() -> Self {
        Self {
            kind: LossKind::Mse,
            reduction: Reduction::Mean,
            weight: 1.0,
            smoothing: None,
            class_weights: Vec::new(),
            pad_tokens: Vec::new(),
            huber_delta: None,
            lp_power: None,
            temperature: None,
        }
    }
}

/// 损失档案段允许的键；其余键在装配期拒绝，避免拼写漂移被静默吞掉。
const LOSS_KEYS: &[&str] = &[
    "kind",
    "reduction",
    "weight",
    "smoothing",
    "class_weights",
    "pad_tokens",
    "huber_delta",
    "lp_power",
    "temperature",
];

impl LossConfig {
    /// 从档案表装配；缺失字段回退 [`Default`]，未知族 / 归约 / 键名报 [`FrameError::Format`]。
    pub fn from_table(table: &Table, owner: &str) -> Result<Self> {
        toml::reject_unknown(table, LOSS_KEYS, owner)?;
        let default = Self::default();
        let kind =
            toml::enum_opt(table, "kind", owner, LossKind::from_name)?.unwrap_or(default.kind);
        let reduction = toml::enum_opt(table, "reduction", owner, Reduction::from_name)?
            .unwrap_or(default.reduction);
        let weight = extract_or(table, "weight", default.weight);
        let smoothing = toml::extract::<f32>(table, "smoothing");
        let huber_delta = toml::extract::<f32>(table, "huber_delta");
        let lp_power = toml::extract::<f32>(table, "lp_power");
        let temperature = toml::extract::<f32>(table, "temperature");
        let class_weights = toml::extract_array::<f32>(table, "class_weights");
        let pad_tokens = toml::extract_array::<usize>(table, "pad_tokens");
        Ok(Self {
            kind,
            reduction,
            weight,
            smoothing,
            class_weights,
            pad_tokens,
            huber_delta,
            lp_power,
            temperature,
        })
    }

    /// 不变量校验：逐项核对取值域（`None` 超参视为缺省合法；NaN 不满足任何取值域，
    /// 一并拒绝）；族相关一致性在分域门面取默认值时兜底。
    pub fn validate(&self) -> Result<()> {
        in_domain("weight", self.weight >= 0.0, ">= 0")?;
        in_domain(
            "smoothing",
            self.smoothing.is_none_or(|a| (0.0..=1.0).contains(&a)),
            "in [0, 1]",
        )?;
        self.class_weights
            .iter()
            .try_for_each(|&w| in_domain("class_weights", w >= 0.0, ">= 0"))?;
        in_domain(
            "huber_delta",
            self.huber_delta.is_none_or(|d| d >= 0.0),
            ">= 0",
        )?;
        in_domain("lp_power", self.lp_power.is_none_or(|p| p >= 1.0), ">= 1")?;
        in_domain(
            "temperature",
            self.temperature.is_none_or(|t| t > 0.0),
            "> 0",
        )?;
        Ok(())
    }

    // ── 分域门面：前向 ──────────────────────────────────────────────

    /// 回归损失：对等长 `pred` / `target` 序列计算；族不符报 [`FrameError::Format`]。
    pub fn regression(&self, pred: &[f32], target: &[f32]) -> Result<LossOutput> {
        let output = match self.regression_leaf()? {
            RegressionLeaf::Lp(power) => lp_loss(pred, target, power, self.reduction)?,
            RegressionLeaf::Huber(delta) => huber_loss(pred, target, delta, self.reduction)?,
        };
        Ok(self.scale(output))
    }

    /// 分类损失：单样本 logits 行 + 类别下标；族不符报 [`FrameError::Format`]。
    pub fn classification(&self, logits: &[f32], class: usize) -> Result<f32> {
        self.require("classification")?;
        let value = cross_entropy_weighted(
            logits,
            class,
            self.smoothing.unwrap_or(0.0),
            &self.class_weights,
        )?;
        Ok(self.weight * value)
    }

    /// 序列交叉熵：`logits` 为 `[rows, vocab]` 行优先，`tokens` 长度 `rows + 1`；
    /// 返回按有效（非 pad）位置归一的均值；族不符报 [`FrameError::Format`]。
    pub fn sequence(&self, logits: &[f32], tokens: &[u32], vocab: usize) -> Result<f32> {
        self.require("sequence")?;
        let value = sequence_ce(
            logits,
            tokens,
            vocab,
            self.smoothing.unwrap_or(0.0),
            &self.pad_tokens,
        )?;
        Ok(self.weight * value)
    }

    /// 散度蒸馏：学生 / 教师两行同形 logits；族不符报 [`FrameError::Format`]。
    pub fn distill(&self, student: &[f32], teacher: &[f32], vocab: usize) -> Result<f32> {
        let temp = self.temperature.unwrap_or(1.0);
        let value = match self.kind {
            LossKind::KlDiv => kl_div(student, teacher, vocab, temp)?,
            LossKind::JsDiv => js_div(student, teacher, vocab, temp)?,
            _ => return Err(self.not_a("distill")),
        };
        Ok(self.weight * value)
    }

    // ── 分域门面：成对梯度（Mean 口径，按权重缩放）────────────────────

    /// 回归损失对 pred 的梯度；族不符报 [`FrameError::Format`]。
    pub fn regression_grad(&self, pred: &[f32], target: &[f32]) -> Result<Vec<f32>> {
        let grad = match self.regression_leaf()? {
            RegressionLeaf::Lp(power) => lp_grad(pred, target, power)?,
            RegressionLeaf::Huber(delta) => huber_grad(pred, target, delta)?,
        };
        Ok(grad.into_iter().map(|g| g * self.weight).collect())
    }

    /// 分类损失对 logits 的梯度；族不符报 [`FrameError::Format`]。
    pub fn classification_grad(&self, logits: &[f32], class: usize) -> Result<Vec<f32>> {
        self.require("classification")?;
        let grad = cross_entropy_grad_weighted(
            logits,
            class,
            self.smoothing.unwrap_or(0.0),
            &self.class_weights,
        )?;
        Ok(grad.into_iter().map(|g| g * self.weight).collect())
    }

    /// 序列 CE 对 `[rows, vocab]` logits 的展平梯度；pad 位为零。
    pub fn sequence_grad(&self, logits: &[f32], tokens: &[u32], vocab: usize) -> Result<Vec<f32>> {
        self.require("sequence")?;
        let grad = sequence_ce_grad(
            logits,
            tokens,
            vocab,
            self.smoothing.unwrap_or(0.0),
            &self.pad_tokens,
        )?;
        Ok(grad.into_iter().map(|g| g * self.weight).collect())
    }

    /// 散度对学生 logits 的梯度（JS 梯度交由 autodiff 图反传，叶子不写解析臂）。
    pub fn distill_grad_student(
        &self,
        student: &[f32],
        teacher: &[f32],
        vocab: usize,
    ) -> Result<Vec<f32>> {
        let temp = self.temperature.unwrap_or(1.0);
        let grad = match self.kind {
            LossKind::KlDiv => kl_div_grad_student(student, teacher, vocab, temp)?,
            LossKind::JsDiv => js_div_grad_student(student, teacher, vocab, temp)?,
            _ => return Err(self.not_a("distill")),
        };
        Ok(grad.into_iter().map(|g| g * self.weight).collect())
    }

    // ── 域守卫 ─────────────────────────────────────────────────────

    /// 回归族解析：族差异与缺省超参只在此解析一次，前向与梯度读同一口径
    /// （口径不会分叉）；非回归族按域名报错。
    fn regression_leaf(&self) -> Result<RegressionLeaf> {
        Ok(match self.kind {
            LossKind::Mse => RegressionLeaf::Lp(2.0),
            LossKind::Mae => RegressionLeaf::Lp(1.0),
            LossKind::Lp => RegressionLeaf::Lp(self.lp_power.unwrap_or(2.0)),
            LossKind::Huber => RegressionLeaf::Huber(self.huber_delta.unwrap_or(1.0)),
            LossKind::CrossEntropy | LossKind::SequenceCe | LossKind::KlDiv | LossKind::JsDiv => {
                return Err(self.not_a("regression"))
            }
        })
    }

    /// 域守卫：族与门面的输入签名不同域时，按域名报格式错误。
    fn require(&self, domain: &str) -> Result<()> {
        (self.kind.domain() == domain)
            .then_some(())
            .ok_or_else(|| self.not_a(domain))
    }

    /// “族不属于该域”的格式错误；门面守卫与分派臂的兜底臂共用同一文案。
    fn not_a(&self, domain: &str) -> FrameError {
        FrameError::Format(format!(
            "loss {} is not a {domain} loss",
            self.kind.as_str()
        ))
    }

    /// 标量输出乘权重；逐元素态透传（归约前不二次缩放）。
    fn scale(&self, output: LossOutput) -> LossOutput {
        match output {
            LossOutput::Scalar(value) => LossOutput::Scalar(self.weight * value),
            elements => elements,
        }
    }
}

// ── 组合器：同域多分量加权聚合 ──────────────────────────────────────

/// 多损失组合器：分量配置清单 + 聚合口径。各分量前向值由调用方按其域分别算好后传入，
/// 组合器只做加权聚合与分量保留，不触碰不同域的输入签名。
#[derive(Clone, Debug, PartialEq)]
pub struct LossSet {
    pub items: Vec<LossConfig>,
    pub reduction: Reduction,
}

/// 组合器档案段允许的键。
const SET_KEYS: &[&str] = &["reduction", "items"];

impl Default for LossSet {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            reduction: Reduction::Mean,
        }
    }
}

impl LossSet {
    /// 从档案表装配：`[[losses]]` 逐条解析为 [`LossConfig`]；可选 `reduction`。
    pub fn from_table(table: &Table, owner: &str) -> Result<Self> {
        toml::reject_unknown(table, SET_KEYS, owner)?;
        let reduction =
            toml::enum_opt(table, "reduction", owner, Reduction::from_name)?.unwrap_or_default();
        let items = table_array(table, "items")
            .into_iter()
            .map(|entry| LossConfig::from_table(entry, &format!("{owner}.items")))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { items, reduction })
    }

    /// 逐分量不变量校验。
    pub fn validate(&self) -> Result<()> {
        for item in &self.items {
            item.validate()?;
        }
        Ok(())
    }

    /// 分量加权值：`weight · component`，顺序与 [`items`](Self::items) 对齐，供日志保留。
    pub fn weighted(&self, components: &[f32]) -> Result<Vec<f32>> {
        self.check_components(components)?;
        Ok(self
            .items
            .iter()
            .zip(components)
            .map(|(cfg, &c)| cfg.weight * c)
            .collect())
    }

    /// 加权聚合：`Mean` 取加权分量均值、`Sum` 求和、`None` 返回加权分量向量；
    /// 归约语义与逐元素损失共用 `reduce`。
    pub fn aggregate(&self, components: &[f32]) -> Result<LossOutput> {
        Ok(reduce(self.weighted(components)?, self.reduction))
    }

    fn check_components(&self, components: &[f32]) -> Result<()> {
        if components.len() != self.items.len() {
            return Err(FrameError::shape_mismatch(
                &[self.items.len()],
                &[components.len()],
            ));
        }
        Ok(())
    }
}

// ── 通用校验 / 归约辅助 ─────────────────────────────────────────────

/// 单条配置取值域断言：谓词不成立即报 `loss {name} must be {requirement}`。
fn in_domain(name: &str, ok: bool, requirement: &str) -> Result<()> {
    ok.then_some(())
        .ok_or_else(|| FrameError::InvalidState(format!("loss {name} must be {requirement}")))
}

/// 校验预测 / 目标等长且非空，返回元素数；不符返回 [`FrameError::ShapeMismatch`]。
fn check_pair(pred: &[f32], target: &[f32]) -> Result<usize> {
    if pred.is_empty() {
        return Err(FrameError::shape_mismatch(&[0], &[]));
    }
    if pred.len() != target.len() {
        return Err(FrameError::shape_mismatch(&[pred.len()], &[target.len()]));
    }
    Ok(pred.len())
}

/// 校验两行学生 / 教师同形非空，返回元素数；`vocab` 仅作语义标注。
fn check_pair_values(a: &[f32], b: &[f32], vocab: usize) -> Result<usize> {
    if a.is_empty() || vocab == 0 {
        return Err(FrameError::shape_mismatch(&[vocab], &[a.len()]));
    }
    if a.len() != b.len() {
        return Err(FrameError::shape_mismatch(&[a.len()], &[b.len()]));
    }
    Ok(a.len())
}

/// 按归约方式聚合逐元素损失。
fn reduce(elements: Vec<f32>, reduction: Reduction) -> LossOutput {
    match reduction {
        Reduction::None => LossOutput::Elements(elements),
        Reduction::Sum => LossOutput::Scalar(elements.iter().sum::<f32>()),
        Reduction::Mean => {
            let n = elements.len() as f32;
            LossOutput::Scalar(elements.iter().sum::<f32>() / n.max(1.0))
        }
    }
}

/// 数值稳定 log-sum-exp：`max + ln Σ exp(x − max)`，`f64` 进位。
fn log_sum_exp(values: &[f32]) -> f32 {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = values.iter().map(|v| (v - max).exp() as f64).sum();
    (max as f64 + sum.ln()) as f32
}

// ── 回归叶子：Lp / Huber ───────────────────────────────────────────

/// 回归叶子及其已解析超参：MSE / MAE 是 Lp 的 p=2 / p=1 特例。
#[derive(Clone, Copy)]
enum RegressionLeaf {
    Lp(f32),
    Huber(f32),
}

/// Lp 逐元素残差：`|p − t|^p`；p=2 走平方特例、p=1 走绝对值特例。
fn lp_element(residual: f32, power: f32) -> f32 {
    match power {
        2.0 => residual * residual,
        1.0 => residual.abs(),
        _ => residual.abs().powf(power),
    }
}

/// Lp 误差：`|pred − target|^power` 按归约方式聚合。
pub fn lp_loss(
    pred: &[f32],
    target: &[f32],
    power: f32,
    reduction: Reduction,
) -> Result<LossOutput> {
    check_pair(pred, target)?;
    let elements: Vec<f32> = pred
        .iter()
        .zip(target)
        .map(|(p, t)| lp_element(p - t, power))
        .collect();
    Ok(reduce(elements, reduction))
}

/// Lp 对 pred 的梯度（Mean 口径）：`p·sign(r)·|r|^{p−1} / n`；p=1 时 `|r|^0=1`。
pub fn lp_grad(pred: &[f32], target: &[f32], power: f32) -> Result<Vec<f32>> {
    let n = check_pair(pred, target)?;
    let scale = power / n as f32;
    Ok(pred
        .iter()
        .zip(target)
        .map(|(p, t)| {
            let r = p - t;
            let base = if power == 1.0 {
                1.0
            } else {
                r.abs().powf(power - 1.0)
            };
            scale * r.signum() * base
        })
        .collect())
}

/// Huber 逐元素残差：`|r|≤δ → 0.5r²`；否则 `δ(|r| − 0.5δ)`。
fn huber_element(residual: f32, delta: f32) -> f32 {
    let abs = residual.abs();
    if abs <= delta {
        0.5 * residual * residual
    } else {
        delta * (abs - 0.5 * delta)
    }
}

/// Huber 稳健损失按归约方式聚合；`delta < 0` 拒绝。
pub fn huber_loss(
    pred: &[f32],
    target: &[f32],
    delta: f32,
    reduction: Reduction,
) -> Result<LossOutput> {
    check_pair(pred, target)?;
    if delta.is_nan() || delta < 0.0 {
        return Err(FrameError::InvalidState("huber delta must be >= 0".into()));
    }
    let elements: Vec<f32> = pred
        .iter()
        .zip(target)
        .map(|(p, t)| huber_element(p - t, delta))
        .collect();
    Ok(reduce(elements, reduction))
}

/// Huber 对 pred 的梯度（Mean 口径）：`clip(r, −δ, δ) / n`。
pub fn huber_grad(pred: &[f32], target: &[f32], delta: f32) -> Result<Vec<f32>> {
    let n = check_pair(pred, target)?;
    if delta.is_nan() || delta < 0.0 {
        return Err(FrameError::InvalidState("huber delta must be >= 0".into()));
    }
    let scale = 1.0 / n as f32;
    Ok(pred
        .iter()
        .zip(target)
        .map(|(p, t)| scale * (p - t).clamp(-delta, delta))
        .collect())
}

// ── 回归兼容别名（MSE / MAE 委托 Lp 族）─────────────────────────────

/// 均方误差：`mean / sum / none` 的 `(pred − target)²`。
pub fn mse(pred: &[f32], target: &[f32], reduction: Reduction) -> Result<LossOutput> {
    lp_loss(pred, target, 2.0, reduction)
}

/// 平均绝对误差：`|pred − target|` 按归约方式聚合。
pub fn mae(pred: &[f32], target: &[f32], reduction: Reduction) -> Result<LossOutput> {
    lp_loss(pred, target, 1.0, reduction)
}

/// MSE 对 pred 的梯度（Mean 口径）：`2(p − t) / n`。
pub fn mse_grad(pred: &[f32], target: &[f32]) -> Result<Vec<f32>> {
    lp_grad(pred, target, 2.0)
}

/// MAE 对 pred 的梯度（Mean 口径）：`sign(p − t) / n`。
pub fn mae_grad(pred: &[f32], target: &[f32]) -> Result<Vec<f32>> {
    lp_grad(pred, target, 1.0)
}

// ── 分类叶子：单行交叉熵（平滑 + 类权重）─────────────────────────────

/// 单样本交叉熵（基础口径）：`−log_softmax(logits)[class]`；`class` 越界返回形状错误。
pub fn cross_entropy(logits: &[f32], class: usize) -> Result<f32> {
    check_class(logits, class)?;
    Ok(-logits[class] + log_sum_exp(logits))
}

/// 校验单行 logits 非空且类别在域内，返回类别数。
fn check_class(logits: &[f32], class: usize) -> Result<usize> {
    if logits.is_empty() {
        return Err(FrameError::shape_mismatch(&[0], &[]));
    }
    if class >= logits.len() {
        return Err(FrameError::shape_mismatch(&[class], &[logits.len()]));
    }
    Ok(logits.len())
}

/// 目标分布：标签平滑后 `q_i = (1−α)·[i=class] + α/C`。
fn smoothed_target(class: usize, classes: usize, alpha: f32) -> Vec<f32> {
    let uniform = alpha / classes as f32;
    (0..classes)
        .map(|i| {
            if i == class {
                1.0 - alpha + uniform
            } else {
                uniform
            }
        })
        .collect()
}

/// 加权交叉熵：类权重 `w_i` 按目标分布质量归一（分母 `Σ w_i·q_i`），平滑目标分布。
fn cross_entropy_weighted(
    logits: &[f32],
    class: usize,
    alpha: f32,
    weights: &[f32],
) -> Result<f32> {
    let classes = check_class(logits, class)?;
    let target = smoothed_target(class, classes, alpha);
    let weight_of = |i: usize| weights.get(i).copied().unwrap_or(1.0);
    let mass: f64 = (0..classes)
        .map(|i| weight_of(i) as f64 * target[i] as f64)
        .sum();
    if mass <= 0.0 {
        return Err(FrameError::InvalidState(
            "class weights mass must be > 0".into(),
        ));
    }
    let weighted: f64 = softmax(logits)
        .iter()
        .zip(&target)
        .enumerate()
        .map(|(i, (&p, &q))| -(weight_of(i) as f64) * (q as f64) * (p.max(f32::MIN).ln() as f64))
        .sum();
    Ok((weighted / mass) as f32)
}

/// 加权交叉熵对 logits 的梯度：`w_i·(probs_i − q_i) / mass`。
fn cross_entropy_grad_weighted(
    logits: &[f32],
    class: usize,
    alpha: f32,
    weights: &[f32],
) -> Result<Vec<f32>> {
    let classes = check_class(logits, class)?;
    let target = smoothed_target(class, classes, alpha);
    let weight_of = |i: usize| weights.get(i).copied().unwrap_or(1.0);
    let mass: f64 = (0..classes)
        .map(|i| weight_of(i) as f64 * target[i] as f64)
        .sum();
    if mass <= 0.0 {
        return Err(FrameError::InvalidState(
            "class weights mass must be > 0".into(),
        ));
    }
    let inv = 1.0 / mass as f32;
    Ok(softmax(logits)
        .iter()
        .zip(&target)
        .enumerate()
        .map(|(i, (&p, &q))| inv * weight_of(i) * (p - q))
        .collect())
}

/// 交叉熵对 logits 的基础梯度：`softmax(logits) − onehot[class]`。
pub fn cross_entropy_grad(logits: &[f32], class: usize) -> Result<Vec<f32>> {
    cross_entropy_grad_weighted(logits, class, 0.0, &[])
}

// ── 序列叶子：next-token 交叉熵 ─────────────────────────────────────

/// 校验序列布局并统计有效位：`vocab > 0`、`tokens.len() ≥ 2`、`logits.len() == rows·vocab`、
/// 标签在域内、pad 之外至少一个有效位；返回 `(rows, labels, valid)`。
fn check_sequence(
    logits: &[f32],
    tokens: &[u32],
    vocab: usize,
    pad_tokens: &[usize],
) -> Result<(usize, Vec<usize>, usize)> {
    if vocab == 0 {
        return Err(FrameError::InvalidState(
            "sequence_ce: vocab is zero".into(),
        ));
    }
    if tokens.len() < 2 {
        return Err(FrameError::shape_mismatch(&[2], &[tokens.len()]));
    }
    let rows = tokens.len() - 1;
    if logits.len() != rows * vocab {
        return Err(FrameError::shape_mismatch(&[rows * vocab], &[logits.len()]));
    }
    if tokens.iter().any(|&t| t as usize >= vocab) {
        return Err(FrameError::shape_mismatch(&[vocab], &[]));
    }
    let labels: Vec<usize> = tokens[1..].iter().map(|&t| t as usize).collect();
    let valid = labels.iter().filter(|l| !pad_tokens.contains(l)).count();
    if valid == 0 {
        return Err(FrameError::InvalidState(
            "sequence_ce: no non-pad positions".into(),
        ));
    }
    Ok((rows, labels, valid))
}

/// 序列交叉熵均值：逐位置单行 CE，pad 位置跳过并按有效位置归一；`f64` 累加。
pub fn sequence_ce(
    logits: &[f32],
    tokens: &[u32],
    vocab: usize,
    alpha: f32,
    pad_tokens: &[usize],
) -> Result<f32> {
    let (_rows, labels, valid) = check_sequence(logits, tokens, vocab, pad_tokens)?;
    let mut total: f64 = 0.0;
    for (row, &label) in labels.iter().enumerate() {
        if pad_tokens.contains(&label) {
            continue;
        }
        let start = row * vocab;
        let row_logits = &logits[start..start + vocab];
        total += cross_entropy_weighted(row_logits, label, alpha, &[])? as f64;
    }
    Ok((total / valid as f64) as f32)
}

/// 序列 CE 展平梯度 `[rows, vocab]`：有效位为单行 CE 梯度 / 有效数，pad 位为零。
pub fn sequence_ce_grad(
    logits: &[f32],
    tokens: &[u32],
    vocab: usize,
    alpha: f32,
    pad_tokens: &[usize],
) -> Result<Vec<f32>> {
    let (rows, labels, valid) = check_sequence(logits, tokens, vocab, pad_tokens)?;
    let mut grad = vec![0.0f32; rows * vocab];
    for (row, &label) in labels.iter().enumerate() {
        if pad_tokens.contains(&label) {
            continue;
        }
        let start = row * vocab;
        let row_logits = &logits[start..start + vocab];
        let row_grad = cross_entropy_grad_weighted(row_logits, label, alpha, &[])?;
        grad[start..start + vocab].copy_from_slice(&row_grad);
    }
    let inv = 1.0 / valid as f32;
    grad.iter_mut().for_each(|g| *g *= inv);
    Ok(grad)
}

/// 序列困惑度：`exp(均值交叉熵)`；非有限损失返回 NaN 由调用方判失败。
pub fn perplexity(logits: &[f32], tokens: &[u32], vocab: usize) -> Result<f32> {
    let total = sequence_ce(logits, tokens, vocab, 0.0, &[])?;
    if !total.is_finite() {
        Ok(f32::NAN)
    } else {
        Ok(total.exp())
    }
}

// ── 散度叶子：KL / JS 蒸馏 ──────────────────────────────────────────

/// KL 散度单元素项：`a·(ln a − ln b)`；`a≤0` 按 0 处理（`0·ln 0` 极限），`b` 取 `MIN` 防 `ln(0)`。
fn kl_term(a: f32, b: f32) -> f64 {
    if a <= 0.0 {
        0.0
    } else {
        (a * (a.ln() - b.max(f32::MIN).ln())) as f64
    }
}

/// 退火 softmax：`softmax(x / T)`。
fn annealed_softmax(logits: &[f32], temp: f32) -> Vec<f32> {
    let scaled: Vec<f32> = logits.iter().map(|&x| x / temp).collect();
    softmax(&scaled)
}

/// 退火分布对：校验学生 / 教师同形非空与 `T > 0`（NaN 温度一并拒绝，错误文案带
/// `family` 名），返回 `(q, p) = (softmax(s/T), softmax(t/T))`。
fn annealed_pair(
    family: &str,
    student: &[f32],
    teacher: &[f32],
    vocab: usize,
    temp: f32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    check_pair_values(student, teacher, vocab)?;
    if temp.is_nan() || temp <= 0.0 {
        return Err(FrameError::InvalidState(format!(
            "{family} temperature must be > 0"
        )));
    }
    Ok((
        annealed_softmax(student, temp),
        annealed_softmax(teacher, temp),
    ))
}

/// KL 散度和 `Σ a·ln(a/b)`（`f64` 进位）；散度叶子与梯度共用。
fn kl_sum(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&ai, &bi)| kl_term(ai, bi)).sum()
}

/// KL 散度蒸馏：`T² · mean Σ q·(ln q − ln p)`，`q=softmax(s/T)`、`p=softmax(t/T)`。
pub fn kl_div(student: &[f32], teacher: &[f32], vocab: usize, temp: f32) -> Result<f32> {
    let (q, p) = annealed_pair("kl", student, teacher, vocab, temp)?;
    let n = student.len() as f64;
    let t2 = (temp * temp) as f64;
    Ok((t2 * kl_sum(&q, &p) / n) as f32)
}

/// KL 对学生 logits 的梯度（Mean 口径）：`T/n · qᵢ·(ln(qᵢ/pᵢ) − KL)`。
///
/// 令 `z=s/T`、`q=softmax(z)`；`dKL/dzᵢ = qᵢ(ln(qᵢ/pᵢ) − KL)`，经 `z=s/T` 链导回 `s`。
pub fn kl_div_grad_student(
    student: &[f32],
    teacher: &[f32],
    vocab: usize,
    temp: f32,
) -> Result<Vec<f32>> {
    let (q, p) = annealed_pair("kl", student, teacher, vocab, temp)?;
    let kl = kl_sum(&q, &p);
    let scale = temp / student.len() as f32;
    Ok(q.iter()
        .zip(&p)
        .map(|(&qi, &pi)| {
            if qi <= 0.0 {
                0.0
            } else {
                let log_ratio = qi.ln() - pi.max(f32::MIN).ln();
                scale * qi * (log_ratio - kl as f32)
            }
        })
        .collect())
}

/// Jensen-Shannon 散度：`0.5·KL(q‖m) + 0.5·KL(p‖m)`，`m=0.5(q+p)`，按元素均值。
pub fn js_div(student: &[f32], teacher: &[f32], vocab: usize, temp: f32) -> Result<f32> {
    let (q, p) = annealed_pair("js", student, teacher, vocab, temp)?;
    let m: Vec<f32> = q.iter().zip(&p).map(|(&qi, &pi)| 0.5 * (qi + pi)).collect();
    let n = student.len() as f64;
    let value = 0.5 * kl_sum(&q, &m) + 0.5 * kl_sum(&p, &m);
    Ok((value / n) as f32)
}

/// Jensen-Shannon 散度对学生 logits 的梯度（Mean 口径）：
/// `∂J/∂sᵢ = 1/(T·n) · qᵢ · (gᵢ − Σⱼ qⱼ·gⱼ)`，其中
/// `gᵢ = ½·(ln(qᵢ/mᵢ) − ½·qᵢ/mᵢ − ½·pᵢ/mᵢ)`（常数项在 softmax 链式的期望化中自动消去）。
/// `q=softmax(s/T)`、`p=softmax(t/T)`、`m=½(q+p)`；`qᵢ=0` 臂贡献 0（`0·ln 0` 约定）。
pub fn js_div_grad_student(
    student: &[f32],
    teacher: &[f32],
    vocab: usize,
    temp: f32,
) -> Result<Vec<f32>> {
    let (q, p) = annealed_pair("js", student, teacher, vocab, temp)?;
    let m: Vec<f32> = q.iter().zip(&p).map(|(&qi, &pi)| 0.5 * (qi + pi)).collect();
    let g: Vec<f32> = q
        .iter()
        .zip(&p)
        .zip(&m)
        .map(|((&qi, &pi), &mi)| {
            if qi <= 0.0 {
                0.0
            } else {
                let ratio = qi / mi;
                0.5 * (ratio.ln() - 0.5 * ratio - 0.5 * pi / mi)
            }
        })
        .collect();
    let gbar: f32 = q.iter().zip(&g).map(|(&qi, &gi)| qi * gi).sum();
    let scale = 1.0 / (temp * student.len() as f32);
    Ok(q.iter()
        .zip(&g)
        .map(|(&qi, &gi)| scale * qi * (gi - gbar))
        .collect())
}

// ── 梯度裁剪 ───────────────────────────────────────────────────────

/// L2 范数梯度裁剪：范数超 `max_norm` 时按比例收缩；返回裁剪前范数。
///
/// `max_norm <= 0` 拒绝（阈值非正属配置错误，不在静默直通）；零范数直通。
pub fn clip_grad_norm(grad: &mut [f32], max_norm: f32) -> Result<f32> {
    if max_norm <= 0.0 {
        return Err(FrameError::InvalidState("clip max_norm must be > 0".into()));
    }
    let norm: f32 = grad.iter().map(|&g| g * g).sum::<f32>().sqrt();
    if norm > max_norm && norm > 0.0 {
        let scale = max_norm / norm;
        grad.iter_mut().for_each(|g| *g *= scale);
    }
    Ok(norm)
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(js_div_grad_matches_finite_difference, [] {
        // 中心差分对拍：JS 散度梯度与数值微分一致（对数个 logits 行交叉验证）。
        let student = [0.8, -0.4, 1.2, -1.0];
        let teacher = [0.2, 0.6, -0.3, 0.9];
        let temp = 2.0;
        let vocab = 4;
        let grad = js_div_grad_student(&student, &teacher, vocab, temp).expect("js grad");
        let eps = 1e-3f32;
        for i in 0..student.len() {
            let mut up = student;
            let mut dn = student;
            up[i] += eps;
            dn[i] -= eps;
            let (lu, ld) = (
                js_div(&up, &teacher, vocab, temp).expect("js up"),
                js_div(&dn, &teacher, vocab, temp).expect("js dn"),
            );
            let num = (lu - ld) / (2.0 * eps);
            assert!(
                (grad[i] - num).abs() < 5e-3,
                "js grad[{i}] analytic {} vs numeric {num}",
                grad[i]
            );
        }
    });

    crate::rstest!(js_div_grad_is_symmetric_under_swap_until_annealing, [] {
        // JS 对称性：q=p 时梯度为零（最优解在匹配点）；任意点梯度分量和为零（概率归一）。
        let same = [1.0, -2.0, 0.5];
        let grad = js_div_grad_student(&same, &same, 3, 1.0).expect("js grad");
        for g in grad {
            assert!(g.abs() < 1e-5, "zero at q=p: {g}");
        }
        let (a, b) = ([1.0, -1.0, 0.0], [0.0, 1.0, -2.0]);
        let ga = js_div_grad_student(&a, &b, 3, 1.0).expect("js grad");
        let sum: f32 = ga.iter().sum();
        assert!(sum.abs() < 1e-5, "gradient sums to zero: {sum}");
    });

    crate::rstest!(distill_grad_student_js_wires_through_config, [] {
        // config 层 JsDiv 臂接通解析梯度（不再是 NotImplemented），且与直接调用一致（含权重）。
        let cfg = LossConfig {
            kind: LossKind::JsDiv,
            weight: 2.0,
            ..Default::default()
        };
        let (student, teacher) = ([0.8, -0.4, 1.2], [0.2, 0.6, -0.3]);
        let via_config = cfg.distill_grad_student(&student, &teacher, 3).expect("js via config");
        let direct = js_div_grad_student(&student, &teacher, 3, 1.0).expect("js direct");
        for (c, d) in via_config.iter().zip(direct.iter()) {
            assert!((c - 2.0 * d).abs() < 1e-6, "{c} != 2*{d}");
        }
    });

    crate::rstest!(mse_mean_matches_reference, [] {
        let pred = [1.0, 2.0, 3.0, 4.0];
        let target = [1.0, 1.0, 1.0, 1.0];
        let loss = mse(&pred, &target, Reduction::Mean).expect("mse");
        assert_eq!(loss.scalar(), Some(3.5));
    });

    crate::rstest!(mse_sum_and_none_reductions, [] {
        let pred = [1.0, 2.0];
        let target = [1.0, 1.0];
        let sum = mse(&pred, &target, Reduction::Sum).expect("mse sum");
        assert_eq!(sum.scalar(), Some(1.0));
        let none = mse(&pred, &target, Reduction::None).expect("mse none");
        assert_eq!(none.elements(), Some(&[0.0, 1.0][..]));
    });

    crate::rstest!(mae_mean_abs_difference, [] {
        let pred = [3.0, 0.0];
        let target = [1.0, 2.0];
        let loss = mae(&pred, &target, Reduction::Mean).expect("mae");
        assert_eq!(loss.scalar(), Some(2.0));
    });

    crate::rstest!(lp_power_two_and_one_match_mse_mae, [] {
        let pred = [3.0, 0.0];
        let target = [1.0, 2.0];
        let l2 = lp_loss(&pred, &target, 2.0, Reduction::Mean).expect("lp2");
        let m = mse(&pred, &target, Reduction::Mean).expect("mse");
        assert_eq!(l2.scalar(), m.scalar());
        let l1 = lp_loss(&pred, &target, 1.0, Reduction::Mean).expect("lp1");
        let a = mae(&pred, &target, Reduction::Mean).expect("mae");
        assert_eq!(l1.scalar(), a.scalar());
    });

    crate::rstest!(huber_blends_quadratic_and_linear, [] {
        // 残差 0（二次段 0）与 3（线性段 δ·(3−0.5δ)，δ=1）：均值 (0 + 2.5)/2。
        let pred = [1.0, 4.0];
        let target = [1.0, 1.0];
        let loss = huber_loss(&pred, &target, 1.0, Reduction::Mean).expect("huber");
        assert!((loss.scalar().unwrap() - 1.25).abs() < 1e-6);
    });

    crate::rstest!(huber_grad_is_clipped_residual, [] {
        let pred = [3.0, 0.0];
        let target = [1.0, 2.0];
        let grad = huber_grad(&pred, &target, 1.0).expect("huber grad");
        // r=[2,-2]，clip 到 ±1：[1,-1]/2。
        assert_eq!(grad, vec![0.5, -0.5]);
    });

    crate::rstest!(cross_entropy_perfect_class_is_nonnegative, [] {
        let logits = [10.0, 0.0, -1.0];
        let loss = cross_entropy(&logits, 0).expect("ce");
        assert!((0.0..1e-3).contains(&loss), "ce perfect: {loss}");
    });

    crate::rstest!(cross_entropy_matches_log_softmax, [] {
        let logits = [2.0, 1.0, 0.0];
        let loss = cross_entropy(&logits, 2).expect("ce");
        let lse = log_sum_exp(&logits);
        assert!((loss - (lse - 0.0)).abs() < 1e-5);
    });

    crate::rstest!(cross_entropy_rejects_empty_and_oversize_class, [] {
        assert!(cross_entropy(&[], 0).is_err());
        assert!(cross_entropy(&[1.0, 2.0], 3).is_err());
    });

    crate::rstest!(smoothing_does_not_zero_perfect_confidence, [] {
        let logits = [10.0, 0.0];
        let plain = cross_entropy_weighted(&logits, 0, 0.0, &[]).expect("plain");
        let smooth = cross_entropy_weighted(&logits, 0, 0.1, &[]).expect("smooth");
        // 平滑后目标不为 onehot，完美样本仍带少量不确定性损失。
        assert!(smooth > plain);
    });

    crate::rstest!(class_weights_scale_target_class, [] {
        let logits = [1.0, 1.0];
        // 类别 0 权重 2、类别 1 权重 1；等 logits 下两类别损失应相等（对称）。
        let w = [2.0, 1.0];
        let l0 = cross_entropy_weighted(&logits, 0, 0.0, &w).expect("w0");
        let l1 = cross_entropy_weighted(&logits, 1, 0.0, &w).expect("w1");
        assert!((l0 - l1).abs() < 1e-6);
    });

    crate::rstest!(pair_rejects_length_mismatch, [] {
        assert!(mse(&[1.0], &[1.0, 2.0], Reduction::Mean).is_err());
        assert!(mae(&[], &[], Reduction::Mean).is_err());
    });

    crate::rstest!(mse_grad_mean_scaled_residual, [] {
        let pred = [3.0, 3.0];
        let target = [1.0, 1.0];
        let grad = mse_grad(&pred, &target).expect("mse grad");
        assert_eq!(grad, vec![2.0, 2.0]);
    });

    crate::rstest!(ce_grad_subtracts_one_hot, [] {
        let logits = [2.0, 1.0, 0.0];
        let grad = cross_entropy_grad(&logits, 0).expect("ce grad");
        let probs = softmax(&logits);
        assert!((grad[0] - (probs[0] - 1.0)).abs() < 1e-6);
        assert!((grad[1] - probs[1]).abs() < 1e-6);
        assert!((grad[2] - probs[2]).abs() < 1e-6);
    });

    crate::rstest!(ce_grad_rejects_oversize_class, [] {
        assert!(cross_entropy_grad(&[1.0], 2).is_err());
    });

    crate::rstest!(mae_grad_is_signum_over_n, [] {
        let grad = mae_grad(&[3.0, 0.0], &[1.0, 2.0]).expect("mae grad");
        assert_eq!(grad, vec![0.5, -0.5]);
    });

    crate::rstest!(sequence_ce_perfect_tokens_is_small, [] {
        // 两位置、三词表；logits 在目标类上占优。
        let logits = [
            10.0, 0.0, -1.0, // 位置 0 目标 0
            -1.0, 10.0, 0.0, // 位置 1 目标 1
        ];
        let tokens = [0u32, 0, 1];
        let loss = sequence_ce(&logits, &tokens, 3, 0.0, &[]).expect("sequence ce");
        assert!(loss < 1e-2, "sequence ce: {loss}");
    });

    crate::rstest!(sequence_ce_skips_pad_positions, [] {
        let logits = [
            10.0, 0.0, // 位置 0 目标 0（有效，低损失）
            10.0, 0.0, // 位置 1 pad=1，但 logits 偏向类别 0（错配高损失）
        ];
        let tokens = [0u32, 0, 1];
        let valid = sequence_ce(&logits, &tokens, 2, 0.0, &[]).expect("valid");
        let padded = sequence_ce(&logits, &tokens, 2, 0.0, &[1]).expect("padded");
        assert!(padded < valid);
    });

    crate::rstest!(sequence_grad_pad_positions_are_zero, [] {
        let logits = [10.0, 0.0, 0.0, 10.0];
        let tokens = [0u32, 0, 1];
        let grad = sequence_ce_grad(&logits, &tokens, 2, 0.0, &[1]).expect("seq grad");
        // 第二行（pad）梯度全零。
        assert_eq!(&grad[2..4], &[0.0, 0.0]);
    });

    crate::rstest!(perplexity_is_exp_of_mean_ce, [] {
        let logits = [2.0, 1.0, 0.0, 0.0, 1.0, 2.0];
        let tokens = [0u32, 0, 2];
        let ce = sequence_ce(&logits, &tokens, 3, 0.0, &[]).expect("ce");
        let ppl = perplexity(&logits, &tokens, 3).expect("ppl");
        assert!((ppl - ce.exp()).abs() < 1e-5);
    });

    crate::rstest!(kl_div_self_is_zero, [] {
        let stu = [2.0, 0.5, -1.0, 0.0];
        let kl = kl_div(&stu, &stu, 4, 1.0).expect("kl self");
        assert!(kl.abs() < 1e-5, "kl self: {kl}");
    });

    crate::rstest!(kl_grad_matches_finite_difference, [] {
        let vocab = 5usize;
        let stu = [0.3f32, -1.2, 0.7, 2.0, -0.4];
        let tea = [0.2, 0.9, -0.3, 1.4, 0.1];
        let temp = 1.7f32;
        let got = kl_div_grad_student(&stu, &tea, vocab, temp).expect("kl grad");
        let eps = 1e-3f32;
        for i in 0..vocab {
            let mut hi = stu;
            let mut lo = stu;
            hi[i] += eps;
            lo[i] -= eps;
            let h = kl_div(&hi, &tea, vocab, temp).expect("hi");
            let l = kl_div(&lo, &tea, vocab, temp).expect("lo");
            let want = (h - l) / (2.0 * eps);
            assert!((got[i] - want).abs() < 3e-3, "i={}: {} vs {}", i, got[i], want);
        }
    });

    crate::rstest!(js_div_symmetric_and_nonnegative, [] {
        let a = [0.3f32, -1.2, 0.7, 2.0];
        let b = [0.2, 0.9, -0.3, 1.4];
        let ab = js_div(&a, &b, 4, 1.0).expect("js a-b");
        let ba = js_div(&b, &a, 4, 1.0).expect("js b-a");
        assert!(ab >= 0.0 && ba >= 0.0);
        assert!((ab - ba).abs() < 1e-6);
    });

    crate::rstest!(clip_grad_norm_scales_over_limit, [] {
        let mut grad = [3.0f32, 4.0];
        let before = clip_grad_norm(&mut grad, 5.0).expect("clip");
        assert!((before - 5.0).abs() < 1e-6);
        let after: f32 = grad.iter().map(|g| g * g).sum::<f32>().sqrt();
        assert!((after - 5.0).abs() < 1e-6);
    });

    crate::rstest!(clip_rejects_nonpositive_norm, [] {
        let mut grad = [1.0f32];
        assert!(clip_grad_norm(&mut grad, 0.0).is_err());
    });

    crate::rstest!(loss_kind_name_roundtrip, [] {
        for (kind, name) in [
            (LossKind::Mse, "mse"),
            (LossKind::Mae, "mae"),
            (LossKind::Lp, "lp"),
            (LossKind::Huber, "huber"),
            (LossKind::CrossEntropy, "cross_entropy"),
            (LossKind::SequenceCe, "sequence_ce"),
            (LossKind::KlDiv, "kl_div"),
            (LossKind::JsDiv, "js_div"),
        ] {
            assert_eq!(kind.as_str(), name);
            assert_eq!(LossKind::from_name(name), Some(kind));
        }
        assert_eq!(LossKind::from_name("l1"), None);
    });

    crate::rstest!(reduction_name_roundtrip, [] {
        for (reduction, name) in [
            (Reduction::Mean, "mean"),
            (Reduction::Sum, "sum"),
            (Reduction::None, "none"),
        ] {
            assert_eq!(reduction.as_str(), name);
            assert_eq!(Reduction::from_name(name), Some(reduction));
        }
        assert_eq!(Reduction::from_name("median"), None);
    });

    crate::rstest!(loss_config_from_table_falls_back_to_default, [] {
        let table = crate::std::toml::parse("").expect("empty toml");
        let cfg = LossConfig::from_table(&table, "train.loss").expect("default cfg");
        assert_eq!(cfg.kind, LossKind::Mse);
        assert_eq!(cfg.reduction, Reduction::Mean);
        assert_eq!(cfg.weight, 1.0);
    });

    crate::rstest!(loss_config_from_table_explicit, [] {
        let table = crate::std::toml::parse(
            r#"
            kind = "mae"
            reduction = "sum"
            weight = 0.5
            smoothing = 0.1
            class_weights = [1.0, 2.0]
            pad_tokens = [0]
            huber_delta = 1.0
            lp_power = 1.5
            temperature = 2.0
            "#,
        )
        .expect("toml");
        let cfg = LossConfig::from_table(&table, "train.loss").expect("explicit cfg");
        assert_eq!(cfg.kind, LossKind::Mae);
        assert_eq!(cfg.reduction, Reduction::Sum);
        assert_eq!(cfg.weight, 0.5);
        assert_eq!(cfg.smoothing, Some(0.1));
        assert_eq!(cfg.class_weights, vec![1.0, 2.0]);
        assert_eq!(cfg.pad_tokens, vec![0]);
        assert_eq!(cfg.huber_delta, Some(1.0));
        assert_eq!(cfg.lp_power, Some(1.5));
        assert_eq!(cfg.temperature, Some(2.0));
        cfg.validate().expect("inside range");
    });

    crate::rstest!(loss_config_rejects_unknown_kind_and_key, [] {
        let bad_kind = crate::std::toml::parse(r#"kind = "l1""#).expect("toml");
        assert!(LossConfig::from_table(&bad_kind, "train.loss").is_err());
        let bad_key = crate::std::toml::parse(r#"weight = 1.0
    smooth = 0.1"#)
            .expect("toml");
        assert!(LossConfig::from_table(&bad_key, "train.loss").is_err());
    });

    crate::rstest!(loss_config_rejects_out_of_range_params, [] {
        let mut cfg = LossConfig {
            smoothing: Some(1.5),
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
        cfg.smoothing = None;
        cfg.lp_power = Some(0.5);
        assert!(cfg.validate().is_err());
        cfg.lp_power = None;
        cfg.temperature = Some(0.0);
        assert!(cfg.validate().is_err());
    });

    crate::rstest!(regression_dispatch_scales_weight, [] {
        let cfg = LossConfig {
            weight: 2.0,
            ..Default::default()
        };
        let loss = cfg
            .regression(&[3.0, 3.0], &[1.0, 1.0])
            .expect("regression");
        assert_eq!(loss.scalar(), Some(8.0));

        let mae = LossConfig {
            kind: LossKind::Mae,
            weight: 1.0,
            ..Default::default()
        };
        let mae_loss = mae.regression(&[3.0, 0.0], &[1.0, 2.0]).expect("mae");
        assert_eq!(mae_loss.scalar(), Some(2.0));
    });

    crate::rstest!(classification_dispatch_scales_weight, [] {
        let cfg = LossConfig {
            kind: LossKind::CrossEntropy,
            weight: 2.0,
            ..Default::default()
        };
        let logits = [2.0, 1.0, 0.0];
        let raw = cross_entropy(&logits, 2).expect("raw ce");
        let value = cfg.classification(&logits, 2).expect("classification");
        assert!((value - 2.0 * raw).abs() < 1e-6);
    });

    crate::rstest!(domain_mismatch_is_rejected, [] {
        let ce = LossConfig {
            kind: LossKind::CrossEntropy,
            ..Default::default()
        };
        assert!(ce.regression(&[1.0], &[1.0]).is_err());
        let mse = LossConfig::default();
        assert!(mse.classification(&[1.0], 0).is_err());
        assert!(mse.sequence(&[1.0], &[0, 1], 1).is_err());
        assert!(mse.distill(&[1.0], &[1.0], 1).is_err());
    });

    crate::rstest!(gradients_scaled_by_weight, [] {
        let cfg = LossConfig {
            weight: 2.0,
            ..Default::default()
        };
        let grad = cfg
            .regression_grad(&[3.0, 3.0], &[1.0, 1.0])
            .expect("regression grad");
        assert_eq!(grad, vec![4.0, 4.0]);

        let ce = LossConfig {
            kind: LossKind::CrossEntropy,
            weight: 2.0,
            ..Default::default()
        };
        let logits = [2.0, 1.0, 0.0];
        let raw = cross_entropy_grad(&logits, 0).expect("raw grad");
        let grad = ce.classification_grad(&logits, 0).expect("ce grad");
        grad.iter()
            .zip(raw.iter())
            .for_each(|(g, r)| assert!((g - 2.0 * r).abs() < 1e-6));
    });

    crate::rstest!(loss_config_rejects_negative_weight, [] {
        let cfg = LossConfig {
            weight: -1.0,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    });

    crate::rstest!(loss_set_weighted_and_aggregate, [] {
        let items = vec![
            LossConfig {
                weight: 2.0,
                ..Default::default()
            },
            LossConfig {
                weight: 0.5,
                ..Default::default()
            },
        ];
        let set = LossSet {
            items,
            reduction: Reduction::Mean,
        };
        let weighted = set.weighted(&[3.0, 4.0]).expect("weighted");
        assert_eq!(weighted, vec![6.0, 2.0]);
        let agg = set.aggregate(&[3.0, 4.0]).expect("aggregate");
        assert_eq!(agg.scalar(), Some(4.0)); // (6+2)/2
    });

    crate::rstest!(loss_set_rejects_component_count_mismatch, [] {
        let set = LossSet::default();
        assert!(set.aggregate(&[1.0]).is_err());
    });

    crate::rstest!(loss_set_from_table_parses_entries, [] {
        let table = crate::std::toml::parse(
            r#"
            reduction = "sum"
            [[items]]
            kind = "mse"
            weight = 1.0
            [[items]]
            kind = "kl_div"
            temperature = 2.0
            weight = 0.25
            "#,
        )
        .expect("toml");
        let set = LossSet::from_table(&table, "train.losses").expect("set");
        assert_eq!(set.reduction, Reduction::Sum);
        assert_eq!(set.items.len(), 2);
        assert_eq!(set.items[1].temperature, Some(2.0));
        set.validate().expect("set valid");
    });
}
