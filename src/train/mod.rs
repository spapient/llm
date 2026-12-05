//! 训练子系统：自动微分反向图、优化器、检查点。
//!
//! 集合通信契约属并行基础设施，下沉到中立模块 [`crate::api`]，供流水 / 数据 / 张量
//! 并行共用，训练子系统不反向持有通信定义。

pub mod autodiff;
pub mod checkpoint;
pub mod loss;
pub mod metric;
pub mod optimizer;
pub mod scheduler;
pub mod trace;
pub mod trainer;

pub use autodiff::{GradEdge, GradFn, GradGraph};
pub use checkpoint::{Checkpoint, CheckpointIo};
pub use loss::{
    clip_grad_norm, cross_entropy, cross_entropy_grad, huber_grad, huber_loss, js_div, kl_div,
    kl_div_grad_student, lp_grad, lp_loss, mae, mae_grad, mse, mse_grad, perplexity, sequence_ce,
    sequence_ce_grad, LossConfig, LossKind, LossOutput, LossSet, Reduction,
};
pub use metric::{
    accuracy, auc, f1, mae_metric, mse_metric, precision, recall, top_k_accuracy, Average,
    MetricConfig,
};
pub use optimizer::{
    validate_param_groups, AdamW, AdamWConfig, AdamWState, Optimizer, OptimizerConfig,
    OptimizerKind, OptimizerParamState, OptimizerSnapshot, ParamGroup, Sgd, SgdConfig,
};
pub use scheduler::{CombineOp, LrScheduleKind, LrScheduler, LrSchedulerConfig, SegmentConfig};
pub use trace::{gradient_view, Trace};
pub use trainer::{TrainStep, Trainer};

/// 训练子系统配置：损失（单族 + 可选组合器）、优化器档案与可选学习率调度器。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrainConfig {
    pub loss: LossConfig,
    /// 多分量组合清单；`None` 时仅用 [`loss`](Self::loss)。
    pub set: Option<LossSet>,
    pub optimizer: OptimizerConfig,
    /// 学习率调度档案；`None` 时优化器基线 lr 恒定。
    pub scheduler: Option<LrSchedulerConfig>,
    /// 评估指标档案（top-k 等）；缺段回退默认。
    pub metrics: MetricConfig,
    /// 参数分组覆盖（组内 lr 乘子 / 权重衰减）；空即全量基线。
    pub param_groups: Vec<ParamGroup>,
}

impl TrainConfig {
    /// 逐子配置不变量校验。
    pub fn validate(&self) -> crate::std::error::Result<()> {
        self.loss.validate()?;
        if let Some(set) = &self.set {
            set.validate()?;
        }
        self.optimizer.validate()?;
        if let Some(scheduler) = &self.scheduler {
            scheduler.validate()?;
        }
        self.metrics.validate()?;
        validate_param_groups(&self.param_groups)?;
        Ok(())
    }
}
