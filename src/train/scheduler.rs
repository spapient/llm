//! 学习率调度器：global step → 乘子的纯函数映射，配置档案驱动。
//!
//! 对照 PyTorch `LRScheduler`：本层不持有优化器引用、不写回参数组、无私有可变
//! `last_epoch`；步数由 [`Trainer`](super::Trainer) 显式传入，规避 epoch/step 口径
//! 耦合与「调度器先于优化器步进跳过首值」的历史坑。范式对齐 Burn 配置化调度器
//! （Constant / Linear / Cosine / Step / Warmup + Exponential / Noam），乘子统一
//! 作用于优化器基线学习率 `factor · base_lr`；多调度器组合经 [`Composed`](Self::Composed)
//! （乘 / 均归约）与 [`Sequential`](Self::Sequential)（非重叠分段）嵌套装配。

use crate::std::error::{FrameError, Result};
use crate::std::toml::{self, enum_opt, extract_or, table_array, Table};

/// 调度器契约：给定全局步数返回乘到基线 lr 上的因子；纯函数、无内部可变状态。
pub trait LrScheduler: Send + Sync {
    /// 第 `step` 步（从 0 起）的学习率乘子。
    fn factor(&self, step: u64) -> f32;

    /// 调度器族名（日志 / 对账锚点）。
    fn name(&self) -> &str;
}

/// 调度器族：封闭内置集合；新增族须追加变体、名表与 [`LrSchedulerConfig::build`] 臂。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LrScheduleKind {
    /// 恒定乘子 1.0（缺省）。
    #[default]
    Constant,
    /// 线性插值 `start → end`（按 `total` 步饱和）。
    Linear,
    /// 余弦退火到 `min_factor`。
    Cosine,
    /// 每 `step_size` 步乘一次 `gamma`。
    Step,
    /// 线性 0 → 1 预热。
    Warmup,
    /// 每步乘常数 `gamma`：`gamma^step`。
    Exponential,
    /// 逆平方根预热（Noam）：峰值归一到 `warmup` 步为 1.0。
    Noam,
    /// 多子调度器按归约（乘 / 均）合成。
    Composed,
    /// 非重叠分段：按步数选段内子调度器。
    Sequential,
}

crate::name_enum!(LrScheduleKind {
    Constant => "constant",
    Linear => "linear",
    Cosine => "cosine",
    Step => "step",
    Warmup => "warmup",
    Exponential => "exponential",
    Noam => "noam",
    Composed => "composed",
    Sequential => "sequential",
});

/// 组合器归约口径：子乘子逐分量相乘或取算术平均。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CombineOp {
    /// 逐分量相乘（缺省）。
    #[default]
    Multiply,
    /// 算术平均。
    Mean,
}

crate::name_enum!(CombineOp {
    Multiply => "multiply",
    Mean => "mean",
});

/// 调度器配置：族选择 + 对应族超参；档案装配与不变量校验在此收敛，实例化经
/// [`build`](Self::build) 产出 [`LrScheduler`] 对象，配置层不持有运行状态。
///
/// 组合器变体携带子配置清单，故本枚举非 `Copy`（子配置按值归属组合器）。
#[derive(Clone, Debug, PartialEq, Default)]
pub enum LrSchedulerConfig {
    /// 恒定乘子 1.0。
    #[default]
    Constant,
    /// 线性插值：`factor = start + (end − start)·min(1, step/total)`。
    Linear { start: f32, end: f32, total: u64 },
    /// 余弦退火：`factor = min + ½(1−min)(1 + cos(π·step/total))`。
    Cosine { min_factor: f32, total: u64 },
    /// 阶梯衰减：`factor = gamma^⌊step/step_size⌋`。
    Step { gamma: f32, step_size: u64 },
    /// 线性预热：`factor = min(1, step/steps)`。
    Warmup { steps: u64 },
    /// 指数衰减：`factor = gamma^step`。
    Exponential { gamma: f32 },
    /// Noam 逆平方根：峰值归一到 `warmup` 步为 1.0；`model_dim` 对齐标准定义、仅作档案语义与校验。
    Noam { model_dim: u64, warmup: u64 },
    /// 多子调度器归约合成。
    Composed {
        inner: Vec<LrSchedulerConfig>,
        op: CombineOp,
    },
    /// 非重叠分段：按步数选段；`until` 为段结束步数（左闭右开），末段兜底越界步数。
    Sequential { segments: Vec<SegmentConfig> },
}

/// 分段条目：`until` 之前归 `inner` 子调度器。
#[derive(Clone, Debug, PartialEq)]
pub struct SegmentConfig {
    /// 段结束步数（不含）；下一段 `until` 须严格更大。
    pub until: u64,
    /// 段内子调度器。
    pub inner: Box<LrSchedulerConfig>,
}

impl LrSchedulerConfig {
    /// 档案段允许的键并集（族内精确取值在装配后 [`validate`](Self::validate) 拦截）。
    const KEYS: &'static [&str] = &[
        "kind",
        "start",
        "end",
        "total",
        "min_factor",
        "gamma",
        "step_size",
        "steps",
        "model_dim",
        "warmup",
        "op",
        "children",
        "segments",
        "until",
    ];

    /// 所属调度器族。
    pub fn kind(&self) -> LrScheduleKind {
        match self {
            Self::Constant => LrScheduleKind::Constant,
            Self::Linear { .. } => LrScheduleKind::Linear,
            Self::Cosine { .. } => LrScheduleKind::Cosine,
            Self::Step { .. } => LrScheduleKind::Step,
            Self::Warmup { .. } => LrScheduleKind::Warmup,
            Self::Exponential { .. } => LrScheduleKind::Exponential,
            Self::Noam { .. } => LrScheduleKind::Noam,
            Self::Composed { .. } => LrScheduleKind::Composed,
            Self::Sequential { .. } => LrScheduleKind::Sequential,
        }
    }

    /// 从档案表装配：先解析组合器段（`children` / `segments` 嵌套表数组），否则按 `kind`
    /// 分派到对应单族超参；未知族 / 键报 [`FrameError::Format`]。
    pub fn from_table(table: &Table, owner: &str) -> Result<Self> {
        toml::reject_unknown(table, Self::KEYS, owner)?;
        let config = if table.contains_key("children") {
            let inner = table_array(table, "children")
                .into_iter()
                .map(|entry| Self::from_table(entry, &format!("{owner}.children")))
                .collect::<Result<Vec<_>>>()?;
            let op = enum_opt(table, "op", owner, CombineOp::from_name)?.unwrap_or_default();
            Self::Composed { inner, op }
        } else if table.contains_key("segments") {
            let segments = table_array(table, "segments")
                .into_iter()
                .map(|entry| Self::segment_from_table(entry, owner))
                .collect::<Result<Vec<_>>>()?;
            Self::Sequential { segments }
        } else {
            let kind =
                enum_opt(table, "kind", owner, LrScheduleKind::from_name)?.unwrap_or_default();
            match kind {
                LrScheduleKind::Constant => Self::Constant,
                LrScheduleKind::Linear => Self::Linear {
                    start: extract_or(table, "start", 0.0),
                    end: extract_or(table, "end", 1.0),
                    total: extract_or(table, "total", 0),
                },
                LrScheduleKind::Cosine => Self::Cosine {
                    min_factor: extract_or(table, "min_factor", 0.0),
                    total: extract_or(table, "total", 0),
                },
                LrScheduleKind::Step => Self::Step {
                    gamma: extract_or(table, "gamma", 1.0),
                    step_size: extract_or(table, "step_size", 1),
                },
                LrScheduleKind::Warmup => Self::Warmup {
                    steps: extract_or(table, "steps", 0),
                },
                LrScheduleKind::Exponential => Self::Exponential {
                    gamma: extract_or(table, "gamma", 1.0),
                },
                LrScheduleKind::Noam => Self::Noam {
                    model_dim: extract_or(table, "model_dim", 1),
                    warmup: extract_or(table, "warmup", 0),
                },
                LrScheduleKind::Composed | LrScheduleKind::Sequential => {
                    return Err(FrameError::InvalidState(format!(
                        "{owner}: '{}' requires a 'children' or 'segments' array",
                        kind.as_str()
                    )))
                }
            }
        };
        config.validate()?;
        Ok(config)
    }

    /// 分段条目装配：取 `until`，剩余键作为段内子调度器配置。
    fn segment_from_table(entry: &Table, owner: &str) -> Result<SegmentConfig> {
        let until: u64 = extract_or(entry, "until", 0);
        let mut inner_table = entry.clone();
        inner_table.remove("until");
        let inner = Box::new(Self::from_table(
            &inner_table,
            &format!("{owner}.segments"),
        )?);
        Ok(SegmentConfig { until, inner })
    }

    /// 不变量校验：乘子端点非负；余弦下界 ∈ [0,1]；阶梯 `gamma>0` 且 `step_size≥1`；
    /// 组合器子配置非空、逐条校验；分段 `until` 严格递增。
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Constant => Ok(()),
            Self::Linear { start, end, .. } => {
                if *start < 0.0 || *end < 0.0 {
                    return Err(FrameError::InvalidState(
                        "linear schedule start/end must be >= 0".into(),
                    ));
                }
                Ok(())
            }
            Self::Cosine { min_factor, .. } => {
                if !(0.0..=1.0).contains(min_factor) {
                    return Err(FrameError::InvalidState(
                        "cosine min_factor must be in [0, 1]".into(),
                    ));
                }
                Ok(())
            }
            Self::Step { gamma, step_size } => {
                if *gamma <= 0.0 {
                    return Err(FrameError::InvalidState("step gamma must be > 0".into()));
                }
                if *step_size == 0 {
                    return Err(FrameError::InvalidState(
                        "step step_size must be >= 1".into(),
                    ));
                }
                Ok(())
            }
            Self::Warmup { .. } => Ok(()),
            Self::Exponential { gamma } => {
                if *gamma <= 0.0 {
                    return Err(FrameError::InvalidState(
                        "exponential gamma must be > 0".into(),
                    ));
                }
                Ok(())
            }
            Self::Noam { model_dim, warmup } => {
                if *model_dim == 0 {
                    return Err(FrameError::InvalidState(
                        "noam model_dim must be >= 1".into(),
                    ));
                }
                if *warmup == 0 {
                    return Err(FrameError::InvalidState("noam warmup must be >= 1".into()));
                }
                Ok(())
            }
            Self::Composed { inner, .. } => {
                if inner.is_empty() {
                    return Err(FrameError::InvalidState(
                        "composed scheduler needs at least one child".into(),
                    ));
                }
                inner.iter().try_for_each(|child| child.validate())
            }
            Self::Sequential { segments } => {
                if segments.is_empty() {
                    return Err(FrameError::InvalidState(
                        "sequential scheduler needs at least one segment".into(),
                    ));
                }
                segments
                    .iter()
                    .try_fold(None, |prev: Option<u64>, segment| {
                        if let Some(prev) = prev {
                            if segment.until <= prev {
                                return Err(FrameError::InvalidState(
                                    "sequential segment until must be strictly increasing".into(),
                                ));
                            }
                        }
                        segment.inner.validate()?;
                        Ok(Some(segment.until))
                    })?;
                Ok(())
            }
        }
    }

    /// 实例化调度器：配置 → [`LrScheduler`] 对象；无运行状态缓冲。组合器递归装配子调度器。
    pub fn build(self) -> Result<Box<dyn LrScheduler>> {
        Ok(match self {
            Self::Constant => Box::new(ConstantSchedule),
            Self::Linear { start, end, total } => Box::new(LinearSchedule { start, end, total }),
            Self::Cosine { min_factor, total } => Box::new(CosineSchedule { min_factor, total }),
            Self::Step { gamma, step_size } => Box::new(StepSchedule { gamma, step_size }),
            Self::Warmup { steps } => Box::new(WarmupSchedule { steps }),
            Self::Exponential { gamma } => Box::new(ExponentialSchedule { gamma }),
            Self::Noam {
                model_dim: _,
                warmup,
            } => Box::new(NoamSchedule { warmup }),
            Self::Composed { inner, op } => {
                let children = inner
                    .into_iter()
                    .map(|child| child.build())
                    .collect::<Result<Vec<_>>>()?;
                Box::new(ComposedSchedule {
                    inner: children,
                    op,
                })
            }
            Self::Sequential { segments } => {
                let children = segments
                    .into_iter()
                    .map(|segment| Ok((segment.until, segment.inner.build()?)))
                    .collect::<Result<Vec<_>>>()?;
                Box::new(SequentialSchedule { segments: children })
            }
        })
    }
}

// ── 各族纯函数实现 ─────────────────────────────────────────────────────

struct ConstantSchedule;

impl LrScheduler for ConstantSchedule {
    fn factor(&self, _step: u64) -> f32 {
        1.0
    }

    fn name(&self) -> &str {
        "constant"
    }
}

struct LinearSchedule {
    start: f32,
    end: f32,
    total: u64,
}

impl LrScheduler for LinearSchedule {
    fn factor(&self, step: u64) -> f32 {
        let t = if self.total == 0 {
            0.0
        } else {
            step.min(self.total) as f32 / self.total as f32
        };
        self.start + (self.end - self.start) * t
    }

    fn name(&self) -> &str {
        "linear"
    }
}

struct CosineSchedule {
    min_factor: f32,
    total: u64,
}

impl LrScheduler for CosineSchedule {
    fn factor(&self, step: u64) -> f32 {
        let t = if self.total == 0 {
            0.0
        } else {
            step.min(self.total) as f32 / self.total as f32
        };
        let min = self.min_factor;
        min + 0.5 * (1.0 - min) * (1.0 + (std::f32::consts::PI * t).cos())
    }

    fn name(&self) -> &str {
        "cosine"
    }
}

struct StepSchedule {
    gamma: f32,
    step_size: u64,
}

impl LrScheduler for StepSchedule {
    fn factor(&self, step: u64) -> f32 {
        let decays = (step / self.step_size).min(i32::MAX as u64) as i32;
        self.gamma.powi(decays)
    }

    fn name(&self) -> &str {
        "step"
    }
}

struct WarmupSchedule {
    steps: u64,
}

impl LrScheduler for WarmupSchedule {
    fn factor(&self, step: u64) -> f32 {
        if self.steps == 0 {
            1.0
        } else {
            step.min(self.steps) as f32 / self.steps as f32
        }
    }

    fn name(&self) -> &str {
        "warmup"
    }
}

struct ExponentialSchedule {
    gamma: f32,
}

impl LrScheduler for ExponentialSchedule {
    fn factor(&self, step: u64) -> f32 {
        let decays = step.min(i32::MAX as u64) as i32;
        self.gamma.powi(decays)
    }

    fn name(&self) -> &str {
        "exponential"
    }
}

/// Noam 逆平方根（峰值归一）：`factor = min(step/warmup, sqrt(warmup/step))`；
/// `step=0` 取 0，`step=warmup` 为 1.0，之后按 `1/√(step/warmup)` 衰减。
///
/// 标准 Noam 绝对式含 `model_dim^{-0.5}`；本仓乘子统一以峰值归一到 1.0 作用于基线 lr，
/// 故形状只依赖 `warmup`，`model_dim` 在配置层保留以对齐标准定义与后续绝对 lr 口径。
struct NoamSchedule {
    warmup: u64,
}

impl LrScheduler for NoamSchedule {
    fn factor(&self, step: u64) -> f32 {
        if step == 0 || self.warmup == 0 {
            return 0.0;
        }
        let warmup = self.warmup as f32;
        let ramp = step as f32 / warmup;
        let decay = (warmup / step as f32).sqrt();
        ramp.min(decay)
    }

    fn name(&self) -> &str {
        "noam"
    }
}

struct ComposedSchedule {
    inner: Vec<Box<dyn LrScheduler>>,
    op: CombineOp,
}

impl LrScheduler for ComposedSchedule {
    fn factor(&self, step: u64) -> f32 {
        match self.op {
            CombineOp::Multiply => self.inner.iter().map(|child| child.factor(step)).product(),
            CombineOp::Mean => {
                let sum = self
                    .inner
                    .iter()
                    .map(|child| child.factor(step))
                    .sum::<f32>();
                sum / self.inner.len().max(1) as f32
            }
        }
    }

    fn name(&self) -> &str {
        "composed"
    }
}

struct SequentialSchedule {
    /// `(until, inner)`：`step < until` 归该段；末段兜底越界步数。
    segments: Vec<(u64, Box<dyn LrScheduler>)>,
}

impl LrScheduler for SequentialSchedule {
    fn factor(&self, step: u64) -> f32 {
        let active = self
            .segments
            .iter()
            .find(|(until, _)| step < *until)
            .or_else(|| self.segments.last());
        match active {
            Some((_, inner)) => inner.factor(step),
            None => 1.0,
        }
    }

    fn name(&self) -> &str {
        "sequential"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::std::toml::{extract, parse};

    fn factor_of(cfg: &LrSchedulerConfig, step: u64) -> f32 {
        cfg.clone().build().expect("schedule builds").factor(step)
    }

    crate::rstest!(constant_schedule_holds_factor_one, [] {
        for step in [0, 1, 7, 100] {
            assert!((factor_of(&LrSchedulerConfig::Constant, step) - 1.0).abs() < 1e-6);
        }
    });

    crate::rstest!(linear_schedule_interpolates_and_saturates, [] {
        let cfg = LrSchedulerConfig::Linear {
            start: 0.0,
            end: 1.0,
            total: 2,
        };
        assert!((factor_of(&cfg, 0) - 0.0).abs() < 1e-6);
        assert!((factor_of(&cfg, 1) - 0.5).abs() < 1e-6);
        assert!((factor_of(&cfg, 2) - 1.0).abs() < 1e-6);
        assert!((factor_of(&cfg, 3) - 1.0).abs() < 1e-6);
    });

    crate::rstest!(cosine_schedule_anneals_to_zero, [] {
        let cfg = LrSchedulerConfig::Cosine {
            min_factor: 0.0,
            total: 2,
        };
        assert!((factor_of(&cfg, 0) - 1.0).abs() < 1e-6);
        assert!((factor_of(&cfg, 1) - 0.5).abs() < 1e-6);
        assert!((factor_of(&cfg, 2) - 0.0).abs() < 1e-6);
    });

    crate::rstest!(step_schedule_decays_every_interval, [] {
        let cfg = LrSchedulerConfig::Step {
            gamma: 0.5,
            step_size: 2,
        };
        assert!((factor_of(&cfg, 0) - 1.0).abs() < 1e-6);
        assert!((factor_of(&cfg, 1) - 1.0).abs() < 1e-6);
        assert!((factor_of(&cfg, 2) - 0.5).abs() < 1e-6);
        assert!((factor_of(&cfg, 3) - 0.5).abs() < 1e-6);
        assert!((factor_of(&cfg, 4) - 0.25).abs() < 1e-6);
    });

    crate::rstest!(warmup_schedule_ramps_to_one, [] {
        let cfg = LrSchedulerConfig::Warmup { steps: 2 };
        assert!((factor_of(&cfg, 0) - 0.0).abs() < 1e-6);
        assert!((factor_of(&cfg, 1) - 0.5).abs() < 1e-6);
        assert!((factor_of(&cfg, 2) - 1.0).abs() < 1e-6);
        assert!((factor_of(&cfg, 3) - 1.0).abs() < 1e-6);
    });

    crate::rstest!(scheduler_from_table_assembles_family, [] {
        let table = parse("[train.scheduler]\nkind = \"cosine\"\nmin_factor = 0.1\ntotal = 100\n")
            .expect("toml valid");
        let train = extract::<&Table>(&table, "train").expect("train section");
        let entry = extract::<&Table>(train, "scheduler").expect("scheduler section");
        let cfg = LrSchedulerConfig::from_table(entry, "train.scheduler").expect("parse");
        assert_eq!(cfg.kind(), LrScheduleKind::Cosine);
        assert_eq!(
            cfg,
            LrSchedulerConfig::Cosine {
                min_factor: 0.1,
                total: 100
            }
        );
    });

    crate::rstest!(scheduler_rejects_unknown_key_and_bad_invariant, [] {
        let bad_key = parse("[train.scheduler]\nkind = \"step\"\nbogus = 1\n").expect("toml");
        let train = extract::<&Table>(&bad_key, "train").expect("train section");
        let entry = extract::<&Table>(train, "scheduler").expect("scheduler section");
        assert!(LrSchedulerConfig::from_table(entry, "train.scheduler").is_err());

        let bad_gamma = parse("[train.scheduler]\nkind = \"step\"\ngamma = 0\nstep_size = 2\n")
            .expect("toml");
        let train = extract::<&Table>(&bad_gamma, "train").expect("train section");
        let entry = extract::<&Table>(train, "scheduler").expect("scheduler section");
        assert!(LrSchedulerConfig::from_table(entry, "train.scheduler").is_err());
    });

    crate::rstest!(exponential_decays_per_step, [] {
        let cfg = LrSchedulerConfig::Exponential { gamma: 0.5 };
        assert!((factor_of(&cfg, 0) - 1.0).abs() < 1e-6);
        assert!((factor_of(&cfg, 1) - 0.5).abs() < 1e-6);
        assert!((factor_of(&cfg, 2) - 0.25).abs() < 1e-6);
    });

    crate::rstest!(noam_ramps_then_decays, [] {
        let cfg = LrSchedulerConfig::Noam {
            model_dim: 1,
            warmup: 2,
        };
        assert!((factor_of(&cfg, 0) - 0.0).abs() < 1e-6);
        assert!((factor_of(&cfg, 1) - 0.5).abs() < 1e-6);
        assert!((factor_of(&cfg, 2) - 1.0).abs() < 1e-6);
        assert!((factor_of(&cfg, 4) - (2.0_f32 / 4.0).sqrt()).abs() < 1e-6);
    });

    crate::rstest!(composed_multiply_and_mean, [] {
        let warmup = LrSchedulerConfig::Warmup { steps: 2 };
        let constant = LrSchedulerConfig::Constant;
        let mul = LrSchedulerConfig::Composed {
            inner: vec![warmup.clone(), constant.clone()],
            op: CombineOp::Multiply,
        };
        // 乘恒定 1.0 等同 warmup：步 1 = 0.5。
        assert!((factor_of(&mul, 1) - 0.5).abs() < 1e-6);
        let mean = LrSchedulerConfig::Composed {
            inner: vec![warmup, constant],
            op: CombineOp::Mean,
        };
        // 步 1：(0.5 + 1.0) / 2 = 0.75。
        assert!((factor_of(&mean, 1) - 0.75).abs() < 1e-6);
    });

    crate::rstest!(sequential_switches_at_boundary, [] {
        let cfg = LrSchedulerConfig::Sequential {
            segments: vec![
                SegmentConfig {
                    until: 2,
                    inner: Box::new(LrSchedulerConfig::Warmup { steps: 2 }),
                },
                SegmentConfig {
                    until: u64::MAX,
                    inner: Box::new(LrSchedulerConfig::Constant),
                },
            ],
        };
        assert!((factor_of(&cfg, 0) - 0.0).abs() < 1e-6);
        assert!((factor_of(&cfg, 1) - 0.5).abs() < 1e-6);
        // step 2 越出首段，切到末段恒定 1.0。
        assert!((factor_of(&cfg, 2) - 1.0).abs() < 1e-6);
        assert!((factor_of(&cfg, 5) - 1.0).abs() < 1e-6);
    });

    crate::rstest!(composed_from_table_parses_children, [] {
        let table = parse(
            r#"
[train.scheduler]
op = "mean"
[[train.scheduler.children]]
kind = "warmup"
steps = 2
[[train.scheduler.children]]
kind = "constant"
"#,
        )
        .expect("toml");
        let train = extract::<&Table>(&table, "train").expect("train section");
        let entry = extract::<&Table>(train, "scheduler").expect("scheduler section");
        let cfg = LrSchedulerConfig::from_table(entry, "train.scheduler").expect("parse");
        assert_eq!(cfg.kind(), LrScheduleKind::Composed);
        match cfg {
            LrSchedulerConfig::Composed { inner, op } => {
                assert_eq!(inner.len(), 2);
                assert_eq!(op, CombineOp::Mean);
            }
            other => panic!("expected composed, got {other:?}"),
        }
    });

    crate::rstest!(sequential_from_table_parses_segments, [] {
        let table = parse(
            r#"
[[train.scheduler.segments]]
until = 2
kind = "warmup"
steps = 2
[[train.scheduler.segments]]
until = 1000
kind = "constant"
"#,
        )
        .expect("toml");
        let train = extract::<&Table>(&table, "train").expect("train section");
        let entry = extract::<&Table>(train, "scheduler").expect("scheduler section");
        let cfg = LrSchedulerConfig::from_table(entry, "train.scheduler").expect("parse");
        assert_eq!(cfg.kind(), LrScheduleKind::Sequential);
        match cfg {
            LrSchedulerConfig::Sequential { segments } => {
                assert_eq!(segments.len(), 2);
                assert_eq!(segments[0].inner.kind(), LrScheduleKind::Warmup);
                assert_eq!(segments[1].inner.kind(), LrScheduleKind::Constant);
            }
            other => panic!("expected sequential, got {other:?}"),
        }
    });

    crate::rstest!(composed_and_sequential_reject_invalid, [] {
        let empty_composed = LrSchedulerConfig::Composed {
            inner: vec![],
            op: CombineOp::Multiply,
        };
        assert!(empty_composed.validate().is_err());

        let empty_seq = LrSchedulerConfig::Sequential { segments: vec![] };
        assert!(empty_seq.validate().is_err());

        let non_monotonic = LrSchedulerConfig::Sequential {
            segments: vec![
                SegmentConfig {
                    until: 5,
                    inner: Box::new(LrSchedulerConfig::Constant),
                },
                SegmentConfig {
                    until: 3,
                    inner: Box::new(LrSchedulerConfig::Constant),
                },
            ],
        };
        assert!(non_monotonic.validate().is_err());
    });
}
