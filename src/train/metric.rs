//! 评估指标：分类（准确率 / top-k / F1 系 / AUC）与回归（MSE / MAE）的纯函数集，
//! 输入为主机 f32 序列；回归指标复用 [`super::loss`] 同一数学，不做第二份实现。
//!
//! logits 按行优先展平为 `[batch, classes]`，标签为类别下标；指标只做统计，不绑定
//! 设备 / 后端上下文；张量门面经 `TensorView` 读主机序列后调用此处。
//! 评估参数（top-k 的 k）经 [`MetricConfig`] 档案驱动，随 `[train.metrics]` 装载。

use crate::std::error::{FrameError, Result};
use crate::std::reduce::argmax;
use crate::std::toml::{self, extract_or, Table};

use super::loss::{mae, mse, Reduction};

/// 校验 `[batch, classes]` 布局与标签对齐，返回批大小。
fn check_layout(logits: &[f32], classes: usize, targets: &[usize]) -> Result<usize> {
    if classes == 0 {
        return Err(FrameError::InvalidState("metric: classes is zero".into()));
    }
    if logits.is_empty() || !logits.len().is_multiple_of(classes) {
        return Err(FrameError::shape_mismatch(&[classes], &[logits.len()]));
    }
    let batch = logits.len() / classes;
    if targets.len() != batch {
        return Err(FrameError::shape_mismatch(&[batch], &[targets.len()]));
    }
    if targets.iter().any(|&t| t >= classes) {
        return Err(FrameError::shape_mismatch(&[classes], &[]));
    }
    Ok(batch)
}

/// 顶层准确率：argmax 预测与标签一致的样本比例，返回 `[0, 1]`。
pub fn accuracy(logits: &[f32], classes: usize, targets: &[usize]) -> Result<f32> {
    let batch = check_layout(logits, classes, targets)?;
    // 不变量：`check_layout` 已校验 `classes > 0`，每行切块长度非空，argmax 必为 Some。
    let correct = logits
        .chunks(classes)
        .zip(targets)
        .filter(|(row, &target)| argmax(row).expect("row non-empty") == target)
        .count();
    Ok(correct as f32 / batch as f32)
}

/// top-k 命中率：标签出现在每行前 `k` 个最大 logit 内即计命中。
///
/// `k >= classes` 时每行必然命中；`k = 0` 拒绝。返回命中率 `[0, 1]`。
pub fn top_k_accuracy(logits: &[f32], classes: usize, targets: &[usize], k: usize) -> Result<f32> {
    if k == 0 {
        return Err(FrameError::InvalidState("metric: top-k is zero".into()));
    }
    let batch = check_layout(logits, classes, targets)?;
    let effective = k.min(classes);
    let mut correct = 0usize;
    for (row, &target) in logits.chunks(classes).zip(targets) {
        let target_value = row[target];
        // 统计严格大于标签 logit 的类别数；小于 `effective` 即落在前 k。
        let greater = row.iter().filter(|&&v| v > target_value).count();
        if greater < effective {
            correct += 1;
        }
    }
    Ok(correct as f32 / batch as f32)
}

/// F1 系聚合口径：二分类只对正类（label 1）计；多分类逐类平均（macro）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Average {
    /// 二分类：正类（label 1）口径，要求 `classes == 2`。
    Binary,
    /// 多分类：逐类 precision / recall / F1 的算术平均（macro），要求 `classes >= 2`。
    Macro,
}

/// 单类混淆计数。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Confusion {
    tp: usize,
    fp: usize,
    fn_: usize,
}

impl Confusion {
    /// `(precision, recall, f1)`；分母为零的分量计 0（含 0/0），F1 在 p+r=0 时计 0。
    fn prf(self) -> (f32, f32, f32) {
        let p = if self.tp + self.fp == 0 {
            0.0
        } else {
            self.tp as f32 / (self.tp + self.fp) as f32
        };
        let r = if self.tp + self.fn_ == 0 {
            0.0
        } else {
            self.tp as f32 / (self.tp + self.fn_) as f32
        };
        let f = if p + r == 0.0 {
            0.0
        } else {
            2.0 * p * r / (p + r)
        };
        (p, r, f)
    }
}

/// 逐类混淆计数：每行 argmax 为预测类，对照标签累加 TP / FP / FN。
fn confusion_counts(logits: &[f32], classes: usize, targets: &[usize]) -> Result<Vec<Confusion>> {
    check_layout(logits, classes, targets)?;
    let mut counts = vec![Confusion::default(); classes];
    for (row, &t) in logits.chunks(classes).zip(targets) {
        let pred = argmax(row).expect("row non-empty");
        for (c, slot) in counts.iter_mut().enumerate() {
            if pred == c {
                if t == c {
                    slot.tp += 1;
                } else {
                    slot.fp += 1;
                }
            } else if t == c {
                slot.fn_ += 1;
            }
        }
    }
    Ok(counts)
}

/// 校验聚合口径与类别数匹配，返回目标单类或逐类统计。
fn prf_target(
    logits: &[f32],
    classes: usize,
    targets: &[usize],
    average: Average,
) -> Result<(Vec<Confusion>, Option<usize>)> {
    match average {
        Average::Binary if classes != 2 => Err(FrameError::InvalidState(
            "metric: binary average requires classes == 2".into(),
        )),
        Average::Macro if classes < 2 => Err(FrameError::InvalidState(
            "metric: macro average requires classes >= 2".into(),
        )),
        _ => {
            let counts = confusion_counts(logits, classes, targets)?;
            let slot = matches!(average, Average::Binary).then_some(1);
            Ok((counts, slot))
        }
    }
}

fn macro_mean(pick: impl Fn(&Confusion) -> f32, counts: &[Confusion]) -> f32 {
    counts.iter().map(pick).sum::<f32>() / counts.len() as f32
}

/// precision：预测为正的样本中真正比例。`Average` 见 [`Average`] 口径。
pub fn precision(
    logits: &[f32],
    classes: usize,
    targets: &[usize],
    average: Average,
) -> Result<f32> {
    let (counts, slot) = prf_target(logits, classes, targets, average)?;
    Ok(match slot {
        Some(c) => counts[c].prf().0,
        None => macro_mean(|c| c.prf().0, &counts),
    })
}

/// recall：真实正类中被检出的比例。`Average` 见 [`Average`] 口径。
pub fn recall(logits: &[f32], classes: usize, targets: &[usize], average: Average) -> Result<f32> {
    let (counts, slot) = prf_target(logits, classes, targets, average)?;
    Ok(match slot {
        Some(c) => counts[c].prf().1,
        None => macro_mean(|c| c.prf().1, &counts),
    })
}

/// F1：precision 与 recall 的调和平均。`Average` 见 [`Average`] 口径。
pub fn f1(logits: &[f32], classes: usize, targets: &[usize], average: Average) -> Result<f32> {
    let (counts, slot) = prf_target(logits, classes, targets, average)?;
    Ok(match slot {
        Some(c) => counts[c].prf().2,
        None => macro_mean(|c| c.prf().2, &counts),
    })
}

/// 二分类 AUC（ROC 下面积，Mann-Whitney U 秩和口径）：分数越高越倾向正类。
///
/// 并列分数取平均秩（等价于平局计 0.5 分）；标签须取 `{0, 1}` 且两类均非空；
/// 非有限分数拒绝（确定性口径，不做静默跳过）。返回 `[0, 1]`。
pub fn auc(scores: &[f32], targets: &[u32]) -> Result<f32> {
    if scores.is_empty() || scores.len() != targets.len() {
        return Err(FrameError::shape_mismatch(
            &[targets.len()],
            &[scores.len()],
        ));
    }
    let n_pos = targets.iter().filter(|&&t| t == 1).count();
    let n_neg = targets.len() - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return Err(FrameError::InvalidState(
            "metric: auc requires both classes present".into(),
        ));
    }
    if scores.iter().any(|s| !s.is_finite()) {
        return Err(FrameError::InvalidState(
            "metric: auc rejects non-finite scores".into(),
        ));
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| {
        scores[a]
            .partial_cmp(&scores[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    // 并列分数取平均秩。
    let mut ranks = vec![0.0f32; scores.len()];
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        while j + 1 < order.len() && scores[order[j + 1]] == scores[order[i]] {
            j += 1;
        }
        let avg = (i + j) as f32 / 2.0 + 1.0;
        for &k in &order[i..=j] {
            ranks[k] = avg;
        }
        i = j + 1;
    }
    let r_pos: f32 = ranks
        .iter()
        .zip(targets)
        .filter(|(_, &t)| t == 1)
        .map(|(r, _)| *r)
        .sum();
    let u = r_pos - n_pos as f32 * (n_pos as f32 + 1.0) / 2.0;
    Ok(u / (n_pos as f32 * n_neg as f32))
}

/// 回归指标 MSE（mean 口径）：复用 [`super::loss::mse`] 同一数学，不重复实现。
pub fn mse_metric(pred: &[f32], target: &[f32]) -> Result<f32> {
    mse(pred, target, Reduction::Mean)?
        .scalar()
        .ok_or_else(|| FrameError::InvalidState("metric: mean mse must be scalar".into()))
}

/// 回归指标 MAE（mean 口径）：复用 [`super::loss::mae`] 同一数学，不重复实现。
pub fn mae_metric(pred: &[f32], target: &[f32]) -> Result<f32> {
    mae(pred, target, Reduction::Mean)?
        .scalar()
        .ok_or_else(|| FrameError::InvalidState("metric: mean mae must be scalar".into()))
}

/// 指标档案键白名单：拼写漂移照旧拒绝。
const METRIC_KEYS: &[&str] = &["top_k"];

/// 评估指标配置：档案驱动（`[train.metrics]`），当前只含 top-k 评估的 k 值。
#[derive(Clone, Debug, PartialEq)]
pub struct MetricConfig {
    /// top-k 命中率评估的 `k`；`0` 非法（top-k 不可关闭为 0）。
    pub top_k: usize,
}

impl Default for MetricConfig {
    fn default() -> Self {
        Self { top_k: 1 }
    }
}

impl MetricConfig {
    /// 域校验：`top_k >= 1`。
    pub fn validate(&self) -> Result<()> {
        if self.top_k == 0 {
            return Err(FrameError::InvalidState(
                "metric: eval top_k is zero".into(),
            ));
        }
        Ok(())
    }

    /// 从 `[train.metrics]` 段装载；缺段回退 [`MetricConfig::default`]。
    pub fn from_table(table: &Table, path: &str) -> Result<Self> {
        toml::reject_unknown(table, METRIC_KEYS, path)?;
        let default = Self::default();
        Ok(Self {
            top_k: extract_or(table, "top_k", default.top_k),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(accuracy_counts_exact_matches, [] {
        // 两行三列：行 0 命中类别 1，行 1 命中类别 0。
        let logits = [0.1, 0.9, -0.2, 0.8, 0.2, 0.1];
        let targets = [1, 0];
        let acc = accuracy(&logits, 3, &targets).expect("accuracy");
        assert_eq!(acc, 1.0);
    });

    crate::rstest!(accuracy_partial_match_ratio, [] {
        let logits = [0.9, 0.1, 0.1, 0.2, 0.8, 0.1];
        let targets = [1, 1]; // 行 0 预测 0、行 1 预测 1：1/2。
        let acc = accuracy(&logits, 3, &targets).expect("accuracy");
        assert_eq!(acc, 0.5);
    });

    crate::rstest!(top_k_keeps_label_in_head, [] {
        let logits = [0.9, 0.8, 0.1, 0.2, 0.1, 0.7];
        let targets = [1, 2]; // 行 0 类别 1 第 2；行 1 类别 2 第 2。
        let top2 = top_k_accuracy(&logits, 3, &targets, 2).expect("top-2");
        assert_eq!(top2, 1.0);
        let top1 = top_k_accuracy(&logits, 3, &targets, 1).expect("top-1");
        assert_eq!(top1, 0.5);
    });

    crate::rstest!(top_k_at_or_above_classes_is_perfect, [] {
        let logits = [0.1, 0.9];
        let targets = [0]; // argmax 为 1，top-2 仍命中。
        let acc = top_k_accuracy(&logits, 2, &targets, 5).expect("top-k");
        assert_eq!(acc, 1.0);
    });

    crate::rstest!(metric_rejects_bad_layout, [] {
        assert!(accuracy(&[], 3, &[]).is_err());
        assert!(accuracy(&[0.1, 0.2], 3, &[0]).is_err());
        assert!(accuracy(&[0.1, 0.2, 0.3], 3, &[0, 1]).is_err());
        assert!(accuracy(&[0.1, 0.2, 0.3], 3, &[5]).is_err());
        assert!(top_k_accuracy(&[0.1, 0.2], 2, &[0], 0).is_err());
    });

    crate::rstest!(binary_f1_perfect_and_imperfect, [] {
        // 两行两列：预测 [1, 0]、标签 [1, 0]：TP=1 FP=0 FN=0 → 全 1。
        let logits = [0.1, 0.9, 0.8, 0.2];
        let targets = [1, 0];
        assert_eq!(precision(&logits, 2, &targets, Average::Binary).unwrap(), 1.0);
        assert_eq!(recall(&logits, 2, &targets, Average::Binary).unwrap(), 1.0);
        assert_eq!(f1(&logits, 2, &targets, Average::Binary).unwrap(), 1.0);
        // 预测 [1, 1]、标签 [1, 0]：TP=1 FP=1 FN=0 → p=0.5 r=1.0 f=2/3。
        let logits = [0.1, 0.9, 0.1, 0.9];
        assert_eq!(precision(&logits, 2, &targets, Average::Binary).unwrap(), 0.5);
        assert_eq!(recall(&logits, 2, &targets, Average::Binary).unwrap(), 1.0);
        let f = f1(&logits, 2, &targets, Average::Binary).unwrap();
        assert!((f - 2.0 / 3.0).abs() < 1e-6);
    });

    crate::rstest!(macro_f1_matches_hand_computed_confusion, [] {
        // 三行三类：预测 [0, 1, 2]、标签 [0, 0, 2]。
        // c0: TP=1 FP=0 FN=1 → p=1 r=1/2 f=2/3；c1: TP=0 FP=1 FN=0 → 全 0；
        // c2: TP=1 FP=0 FN=0 → 全 1。macro F1 = (2/3+0+1)/3 = 5/9。
        let logits = [0.9, 0.1, 0.1, 0.1, 0.9, 0.1, 0.1, 0.1, 0.9];
        let targets = [0, 0, 2];
        let f = f1(&logits, 3, &targets, Average::Macro).unwrap();
        assert!((f - 5.0 / 9.0).abs() < 1e-6);
        assert!((precision(&logits, 3, &targets, Average::Macro).unwrap() - 2.0 / 3.0).abs() < 1e-6);
        assert!((recall(&logits, 3, &targets, Average::Macro).unwrap() - 0.5).abs() < 1e-6);
    });

    crate::rstest!(f1_zero_denominator_is_zero_and_average_mismatch_rejected, [] {
        // 全部预测 0、标签 [0, 0]：正类混淆全 0 → 0/0 计 0，不 NaN。
        let logits = [0.9, 0.1, 0.9, 0.1];
        assert_eq!(precision(&logits, 2, &[0, 0], Average::Binary).unwrap(), 0.0);
        assert_eq!(recall(&logits, 2, &[0, 0], Average::Binary).unwrap(), 0.0);
        assert_eq!(f1(&logits, 2, &[0, 0], Average::Binary).unwrap(), 0.0);
        // 口径不匹配：Binary 需 2 类，Macro 需 ≥2 类。
        assert!(precision(&[0.9, 0.1, 0.2], 3, &[0], Average::Binary).is_err());
        assert!(recall(&[0.9], 1, &[0], Average::Macro).is_err());
    });

    crate::rstest!(auc_matches_hand_computed_ranks, [] {
        // 正类分数均高于负类：全胜 → 1.0。
        assert_eq!(auc(&[0.3, 0.1, 0.2], &[1, 0, 1]).unwrap(), 1.0);
        // 完全打平：平均秩 → 0.5。
        assert_eq!(auc(&[0.5, 0.5], &[0, 1]).unwrap(), 0.5);
        // 正类 0.35 胜 0.1、负于 0.4；0.8 全胜：3/4 = 0.75。
        let a = auc(&[0.1, 0.4, 0.35, 0.8], &[0, 0, 1, 1]).unwrap();
        assert!((a - 0.75).abs() < 1e-6);
        // 域拒绝：缺类、长度不齐、非有限分数。
        assert!(auc(&[0.1, 0.2], &[1, 1]).is_err());
        assert!(auc(&[0.1], &[0, 1]).is_err());
        assert!(auc(&[f32::NAN, 0.1], &[0, 1]).is_err());
    });

    crate::rstest!(regression_metrics_reuse_loss_math, [] {
        assert_eq!(mse_metric(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]).unwrap(), 0.0);
        assert_eq!(mse_metric(&[2.0, 2.0, 2.0], &[1.0, 1.0, 1.0]).unwrap(), 1.0);
        assert_eq!(mae_metric(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]).unwrap(), 0.0);
        assert_eq!(mae_metric(&[2.0, 0.0], &[1.0, 1.0]).unwrap(), 1.0);
        assert!(mse_metric(&[1.0], &[1.0, 2.0]).is_err());
    });

    crate::rstest!(metric_config_roundtrips_and_validates, [] {
        let table = crate::std::toml::parse("").expect("empty toml");
        let cfg = MetricConfig::from_table(&table, "train.metrics").expect("default");
        assert_eq!(cfg.top_k, 1);
        let table = crate::std::toml::parse(r#"top_k = 5"#).expect("toml");
        let cfg = MetricConfig::from_table(&table, "train.metrics").expect("explicit");
        assert_eq!(cfg.top_k, 5);
        assert!(cfg.validate().is_ok());
        assert!(MetricConfig { top_k: 0 }.validate().is_err());
        let bad = crate::std::toml::parse(r#"k = 5"#).expect("toml");
        assert!(MetricConfig::from_table(&bad, "train.metrics").is_err());
    });
}
