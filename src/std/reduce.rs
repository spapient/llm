//! 主机 f32 序列归约：最大值下标与数值稳定 softmax，评估 / 采样 / 损失共用的单一
//! 事实源。只做逐元素与标量运算，不触碰设备与张量；张量形状的 softmax 属参考内核层，
//! 不在本模块。

/// 最大值下标；平局取下标最小者（确定性口径）。空序列无最大值，返回 `None`，由调用
/// 方按自身契约处置：有上游非空校验的 `expect`，对外报错的映射为状态错误。
///
/// NaN 不保序：比较为假时让位于当前元素（末位 NaN 即胜出），与既有评估 / 采样口径一致。
pub fn argmax(vals: &[f32]) -> Option<usize> {
    vals.iter()
        .enumerate()
        .fold(None, |acc: Option<(usize, f32)>, (i, &v)| match acc {
            Some((bi, bv)) if bv >= v => Some((bi, bv)),
            _ => Some((i, v)),
        })
        .map(|(i, _)| i)
}

/// 数值稳定 softmax，结果写回调用方暂存 `out`（覆盖旧内容）；容量足够时不分配，
/// 供逐 token 采样等热路径每线程复用。先减最大值再取指数；全 -inf / 下溢退化为均匀。
pub fn softmax_into(vals: &[f32], out: &mut Vec<f32>) {
    let max = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    out.clear();
    out.extend(vals.iter().map(|v| (v - max).exp()));
    let sum: f32 = out.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        out.fill(1.0 / vals.len() as f32);
        return;
    }
    for e in out.iter_mut() {
        *e /= sum;
    }
}

/// 数值稳定 softmax：先减最大值再取指数；全 -inf / 下溢时退化为均匀分布。
pub fn softmax(vals: &[f32]) -> Vec<f32> {
    let mut out = Vec::new();
    softmax_into(vals, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 位模式视图：钉死不依赖 libm 舍入的输出（下溢零、次正规尾、精确 0.5）。
    fn bits(vals: &[f32]) -> Vec<u32> {
        vals.iter().map(|v| v.to_bits()).collect()
    }

    crate::rstest!(argmax_takes_lowest_index_on_ties_and_none_on_empty, [] {
        assert_eq!(argmax(&[0.1, 0.9, -0.2]), Some(1));
        assert_eq!(argmax(&[0.5, -1.0, 0.25, 0.75, 0.1]), Some(3));
        assert_eq!(argmax(&[0.9, 0.9, 0.9]), Some(0));
        assert_eq!(argmax(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), Some(0));
        assert_eq!(argmax(&[-0.0, 0.0]), Some(0));
        assert_eq!(argmax(&[]), None);
        // NaN 不保序：比较为假时让位于当前元素，末位 NaN 即胜出。
        assert_eq!(argmax(&[1.0, f32::NAN, 2.0]), Some(2));
        assert_eq!(argmax(&[1.0, 2.0, f32::NAN]), Some(2));
    });

    crate::rstest!(softmax_is_normalized_stable_and_falls_back_to_uniform, [] {
        // 常规：和为 1、保持序、与解析值对齐。
        let probs = softmax(&[2.0, 1.0, -2.0]);
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(probs[0] > probs[1] && probs[1] > probs[2]);
        assert!((probs[0] - 0.721_399_2).abs() < 1e-6);
        // 稳定性：先减最大值，大 logit 不溢出；两侧极值只下溢不上溢。位级钉死不依赖
        // libm 舍入：exp(-200) 下溢为 +0，exp(-100) 落次正规区，exp(100) 必溢出。
        let probs = softmax(&[1e30, 0.0]);
        assert!(probs.iter().all(|v| v.is_finite()) && probs[0] > 0.99);
        assert_eq!(
            bits(&softmax(&[-100.0, 0.0, 100.0])),
            [0x0000_0000, 0x0000_001b, 0x3f80_0000]
        );
        // 最大值为负时初值须为 -inf：否则差值整体偏移、下溢为零而误入均匀退化。
        assert_eq!(
            bits(&softmax(&[-1e30, f32::NEG_INFINITY])),
            [0x3f80_0000, 0x0000_0000]
        );
        // 退化：和为 NaN（inf − inf）或非正（全 -inf）时均匀；相等值精确；空序列。
        assert_eq!(
            bits(&softmax(&[f32::INFINITY, 1.0])),
            vec![0x3f00_0000; 2]
        );
        assert_eq!(softmax(&[f32::NEG_INFINITY; 3]), vec![1.0 / 3.0; 3]);
        assert_eq!(softmax(&[0.5; 4]), vec![0.25; 4]);
        assert!(softmax(&[]).is_empty());
    });

    crate::rstest!(softmax_into_writes_scratch_and_matches_softmax, [] {
        // 暂存接口与分配接口逐位一致；覆盖旧内容、收缩长度。
        let mut scratch = vec![9.9; 4];
        softmax_into(&[2.0, 1.0, -2.0], &mut scratch);
        assert_eq!(scratch, softmax(&[2.0, 1.0, -2.0]));
        softmax_into(&[0.0], &mut scratch);
        assert_eq!(scratch, softmax(&[0.0]));
        softmax_into(&[f32::NEG_INFINITY; 3], &mut scratch);
        assert_eq!(scratch, softmax(&[f32::NEG_INFINITY; 3]));
    });
}
