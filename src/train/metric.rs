//! 分类评估指标：准确率与 top-k 命中率，主机 f32 序列上的纯函数。
//!
//! 输入 logits 按行优先展平为 `[batch, classes]`；标签为类别下标。指标只做统计，
//! 不绑定设备 / 后端上下文；张量门面经 `TensorView` 读主机序列后调用此处。

use crate::std::error::{FrameError, Result};

/// 行内 argmax 下标；平局取下标最小者（确定性口径，对齐采样器 argmax）。
fn argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .fold(None, |acc: Option<(usize, f32)>, (i, &v)| match acc {
            Some((bi, bv)) if bv >= v => Some((bi, bv)),
            _ => Some((i, v)),
        })
        .map(|(i, _)| i)
        // 不变量：上游 `check_layout` 已校验 `classes > 0`，每行切块长度非空，fold 必为 Some。
        .expect("row non-empty")
}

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
    let correct = logits
        .chunks(classes)
        .zip(targets)
        .filter(|(row, &target)| argmax(row) == target)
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
}
