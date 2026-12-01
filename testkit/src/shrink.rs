//! 缩减原语与可缩减属性契约：失败输入自动最小化为**最小可复现用例**。
//!
//! 对齐 proptest / Hypothesis / QuickCheck 的核心价值：随机找到的失败往往是一坨复杂输入，
//! 直接报出来无法定位；缩减（shrinking）在不改变「仍失败」的前提下逐步简化输入——
//! 整数向 0 收、浮点向 0 收并抹掉符号、列表删元素、维度向 1 收——直到再简化就不再失败，
//! 得到最小 witness。配合 [`crate::prop`] 的语料库回灌，witness 落盘后成为永久回归用例。
//!
//! 设计要点：
//! - [`Shrink`] 为每个原语给出**单调更小**的候选序列（父候选自身也是合法值，可继续递归）；
//! - 引擎用「二分 + 贪心」策略：先删一半元素这类粗粒度步骤，再逐元素细修，避免指数爆炸；
//! - 缩减只认 `check` 的 `Err`，不解读错误内容，故对任何不变量通用。

/// 可缩减的属性：生成、校验与缩减三件套，由 [`crate::prop::shrink_run`] 驱动。
pub trait Shrinkable {
    /// 随机生成的输入类型。
    type Value: Clone + std::fmt::Debug;

    /// 不变量名（失败报告定位用）。
    fn name(&self) -> &str;

    /// 从确定性 PRNG 生成一个输入。
    fn generate(&self, rng: &mut crate::rng::Rng) -> Self::Value;

    /// 校验不变量；违背返回描述。
    fn check(&self, value: &Self::Value) -> Result<(), String>;

    /// 列出比 `value` **更小**的候选（可为空表示已最小）。候选顺序即缩减优先级。
    fn shrink(&self, value: &Self::Value) -> Vec<Self::Value>;
}

// ── 标量缩减 ─────────────────────────────────────────────────────────

/// 无符号整数向 0 收缩：先取半、再减常量、最后归零。
pub fn shrink_u64(value: u64) -> Vec<u64> {
    let mut out = Vec::new();
    if value == 0 {
        return out;
    }
    out.push(value / 2);
    if value > 1 {
        out.push(value - 1);
    }
    out.push(0);
    out.dedup();
    out
}

/// 有符号整数向 0 收缩：保留符号，绝对值取半，再退到 0 与 ±1。
pub fn shrink_i64(value: i64) -> Vec<i64> {
    if value == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    out.push(value / 2);
    out.push(value.signum());
    out.push(0);
    out.dedup();
    out
}

/// 浮点向 0 收缩并抹平「脏」尾数：取半、取整、归零。
pub fn shrink_f64(value: f64) -> Vec<f64> {
    if value == 0.0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    out.push(value / 2.0);
    let truncated = value.trunc();
    if truncated != value {
        out.push(truncated);
    }
    out.push(0.0);
    out.dedup();
    out
}

/// 布尔向 `false` 收缩。
pub fn shrink_bool(value: bool) -> Vec<bool> {
    if value {
        vec![false]
    } else {
        Vec::new()
    }
}

// ── 容器缩减 ─────────────────────────────────────────────────────────

/// 列表缩减：先**二分删段**（前半 / 后半 / 逐半对半），再对每个保留元素尝试递归缩减。
///
/// `elem` 为元素自身的缩减函数；返回候选按「粗 → 细」排序，引擎取第一个仍失败的继续。
pub fn shrink_vec<T: Clone + std::fmt::Debug>(
    items: &[T],
    elem: impl Fn(&T) -> Vec<T>,
) -> Vec<Vec<T>> {
    let len = items.len();
    if len == 0 {
        return Vec::new();
    }
    let mut out: Vec<Vec<T>> = Vec::new();
    // 1) 整段删除：前半、后半（粗粒度，最常一步到位）
    let half = len / 2;
    if half > 0 {
        out.push(items[..half].to_vec());
        out.push(items[half..].to_vec());
    }
    // 2) 逐元素删除（细粒度）
    for i in 0..len {
        let mut candidate = Vec::with_capacity(len - 1);
        candidate.extend_from_slice(&items[..i]);
        candidate.extend_from_slice(&items[i + 1..]);
        out.push(candidate);
    }
    // 3) 逐元素递归缩减
    for i in 0..len {
        for smaller in elem(&items[i]) {
            let mut candidate = items.to_vec();
            candidate[i] = smaller;
            out.push(candidate);
        }
    }
    out
}

/// 形状维度缩减：每维向 1 收（维数为 1 的张量是最简形态）。
///
/// 候选含 `d / 2`（粗）、`d - 1`（细，让 7 能收到 6 这类「恰好边界」）与 `1`（极值）；
/// 整体保持秩 ≥ 1，不把形状削成空。
pub fn shrink_dims(dims: &[usize]) -> Vec<Vec<usize>> {
    shrink_vec(dims, |d| {
        if *d <= 1 {
            Vec::new()
        } else if *d == 2 {
            vec![1]
        } else {
            vec![d / 2, d - 1, 1]
        }
    })
    .into_iter()
    .filter(|d| !d.is_empty())
    .collect()
}

/// 字节串缩减：二分截断、逐字节清零、逐字节删除。模糊靶的最小复现由此得到。
pub fn shrink_bytes(data: &[u8]) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = Vec::new();
    let len = data.len();
    if len == 0 {
        return out;
    }
    let half = len / 2;
    if half > 0 {
        out.push(data[..half].to_vec());
        out.push(data[half..].to_vec());
    }
    for i in 0..len {
        if data[i] != 0 {
            let mut candidate = data.to_vec();
            candidate[i] = 0;
            out.push(candidate);
        }
        let mut candidate = Vec::with_capacity(len - 1);
        candidate.extend_from_slice(&data[..i]);
        candidate.extend_from_slice(&data[i + 1..]);
        out.push(candidate);
    }
    out
}

/// 通用缩减驱动：从 `initial` 出发，反复取第一个仍失败的更小候选，直到无可缩减。
///
/// `budget` 限制总校验次数，防止对抗性缩减函数无限迭代；返回 (最小 witness, 实际缩减步数)。
pub fn minimize<V: Clone + std::fmt::Debug>(
    initial: V,
    mut candidates: impl FnMut(&V) -> Vec<V>,
    mut fails: impl FnMut(&V) -> bool,
    budget: usize,
) -> (V, usize) {
    let mut current = initial;
    let mut steps = 0usize;
    let mut checks = 0usize;
    'outer: loop {
        let list = candidates(&current);
        if list.is_empty() {
            return (current, steps);
        }
        for candidate in list {
            if checks >= budget {
                return (current, steps);
            }
            checks += 1;
            if fails(&candidate) {
                current = candidate;
                steps += 1;
                continue 'outer;
            }
        }
        return (current, steps);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm2::rstest;

    rstest!(u64_shrinks_monotonically, [] {
        for v in [0u64, 1, 2, 3, 7, 100, u64::MAX] {
            for c in shrink_u64(v) {
                assert!(c <= v, "candidate {c} not smaller than {v}");
            }
        }
        assert!(shrink_u64(0).is_empty());
    });

    rstest!(i64_keeps_sign_toward_zero, [] {
        for c in shrink_i64(-9) {
            assert!(c.abs() <= 9 && c <= 0);
        }
        assert!(shrink_i64(0).is_empty());
    });

    rstest!(f64_shrinks_toward_zero, [] {
        for c in shrink_f64(3.75) {
            assert!(c.abs() <= 3.75);
        }
        assert!(shrink_f64(0.0).is_empty());
    });

    rstest!(vec_removes_halves_then_elements, [] {
        let items = vec![1, 2, 3, 4];
        let out = shrink_vec(&items, |x| shrink_u64(*x));
        assert!(out.contains(&vec![1, 2]), "front half");
        assert!(out.contains(&vec![3, 4]), "back half");
        assert!(out.contains(&vec![2, 3, 4]), "single removal");
        assert!(out.contains(&vec![0, 2, 3, 4]), "element shrunk");
        for c in &out {
            assert!(c.len() <= items.len());
        }
    });

    rstest!(dims_shrink_toward_one, [] {
        let out = shrink_dims(&[8, 4]);
        assert!(out.contains(&vec![4, 4]));
        assert!(out.contains(&vec![1, 4]));
        assert!(out.contains(&vec![8]));
        for c in &out {
            assert!(!c.is_empty(), "shape never shrinks to rank 0");
        }
    });

    rstest!(dims_step_down_hits_exact_boundary, [] {
        assert!(shrink_dims(&[7, 1]).contains(&vec![6, 1]), "7 steps down to 6");
        assert!(shrink_dims(&[2, 3]).contains(&vec![1, 3]), "2 steps down to 1");
    });

    rstest!(bytes_shrink_removes_and_zeroes, [] {
        let data = b"GGUF\x01\x02\x03\x04";
        let out = shrink_bytes(data);
        assert!(out.contains(&b"GGUF".to_vec()), "front half");
        assert!(out.contains(&b"\x01\x02\x03\x04".to_vec()), "back half");
        assert!(
            out.contains(&b"GUF\x01\x02\x03\x04".to_vec()),
            "single byte delete"
        );
        assert!(out.iter().all(|c| c.len() <= data.len()), "never grows");
        assert!(out.iter().any(|c| c.len() < data.len()));
    });

    // witness 须「含 ≥3 个 1 且长度 > 4」；最小化应把它削到恰 3 个 1
    rstest!(minimize_finds_minimal_witness, [] {
        let (witness, steps) = minimize(
            vec![1usize, 1, 1, 1, 1, 1, 1],
            |v| shrink_vec(v, |_| Vec::new()),
            |v| v.iter().filter(|&&x| x == 1).count() >= 3 && v.len() > 4,
            1000,
        );
        assert_eq!(witness.len(), 5, "minimal length keeping the failure");
        assert!(steps > 0);
    });

    rstest!(minimize_respects_budget, [] {
        let (_, steps) = minimize(
            vec![1usize; 64],
            |v| shrink_vec(v, |_| Vec::new()),
            |_| true,
            3,
        );
        assert!(steps <= 3, "budget caps total checks");
    });
}
