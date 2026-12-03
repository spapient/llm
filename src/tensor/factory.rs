//! 主机侧张量工厂：常量填充与参考档随机张量。
//!
//! 工厂产出 CPU 主机连续 F32 视图；随机序列经 [`Rng`] 端口取源，种子固定即可复现。
//! 设备侧随机初始化（显存初始化算子）为后端适配点，不在本层。

use crate::device::DeviceId;
use crate::shape::Shape;
use crate::std::error::{FrameError, Result};
use crate::std::rng::Rng;
use crate::storage::Storage;
use crate::tensor::TensorView;

/// 由 f32 元素列表装配 CPU 主机连续视图。
fn f32_view(elems: Vec<f32>, dims: &[usize]) -> Result<TensorView> {
    let storage = Storage::from_host_f32(elems, DeviceId::cpu());
    TensorView::contiguous(storage, Shape::new(dims))
}

/// 全零张量。
pub fn zeros(dims: &[usize]) -> Result<TensorView> {
    let numel = Shape::new(dims).numel_checked()?;
    f32_view(vec![0.0; numel], dims)
}

/// 全一张量。
pub fn ones(dims: &[usize]) -> Result<TensorView> {
    let numel = Shape::new(dims).numel_checked()?;
    f32_view(vec![1.0; numel], dims)
}

/// 定值填充张量。
pub fn full(dims: &[usize], value: f32) -> Result<TensorView> {
    let numel = Shape::new(dims).numel_checked()?;
    f32_view(vec![value; numel], dims)
}

/// 均匀分布 `[0, 1)` 张量；随机源由调用方持有。
pub fn rand_uniform(dims: &[usize], rng: &dyn Rng) -> Result<TensorView> {
    let numel = Shape::new(dims).numel_checked()?;
    let elems = (0..numel).map(|_| rng.next_f32()).collect();
    f32_view(elems, dims)
}

/// 标准正态张量（Box–Muller）：均值 0、方差 1；成对产出，奇数末元素取余弦分支。
pub fn rand_normal(dims: &[usize], rng: &dyn Rng) -> Result<TensorView> {
    let numel = Shape::new(dims).numel_checked()?;
    let mut elems = Vec::with_capacity(numel);
    while elems.len() < numel {
        let mut u1 = rng.next_f32();
        if u1 <= f32::MIN_POSITIVE {
            u1 = f32::MIN_POSITIVE;
        }
        let u2 = rng.next_f32();
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = std::f32::consts::TAU * u2;
        elems.push(radius * angle.cos());
        if elems.len() < numel {
            elems.push(radius * angle.sin());
        }
    }
    f32_view(elems, dims)
}

/// 伯努利张量：元素为 `0.0` / `1.0`，取 1 的概率为 `prob ∈ [0, 1]`。
pub fn rand_bernoulli(dims: &[usize], prob: f32, rng: &dyn Rng) -> Result<TensorView> {
    if !(0.0..=1.0).contains(&prob) {
        return Err(FrameError::InvalidState(format!(
            "bernoulli prob {prob} out of [0,1]"
        )));
    }
    let numel = Shape::new(dims).numel_checked()?;
    let elems = (0..numel)
        .map(|_| if rng.next_f32() < prob { 1.0 } else { 0.0 })
        .collect();
    f32_view(elems, dims)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::std::rng::XorShift64;
    use crate::test::read_f32;

    crate::rstest!(zeros_fills_all_zero, [] {
        let v = zeros(&[2, 3]).expect("zeros");
        assert_eq!(v.shape().dims(), &[2, 3]);
        assert_eq!(v.dtype(), crate::dtype::DType::F32);
        assert!(v.is_contiguous());
        assert!(v.device().is_cpu());
        assert!(read_f32(&v).iter().all(|&x| x == 0.0));
    });

    crate::rstest!(ones_and_full_fill_constant, [] {
        let ones = ones(&[4]).expect("ones");
        assert!(read_f32(&ones).iter().all(|&x| x == 1.0));
        let full = full(&[2, 2], -1.5).expect("full");
        assert!(read_f32(&full).iter().all(|&x| x == -1.5));
    });

    crate::rstest!(uniform_values_in_unit_interval, [] {
        let rng = XorShift64::new(7);
        let v = rand_uniform(&[4096], &rng).expect("uniform");
        let elems = read_f32(&v);
        assert!(elems.iter().all(|&x| (0.0..1.0).contains(&x)));
        let mean = elems.iter().sum::<f32>() / elems.len() as f32;
        assert!((mean - 0.5).abs() < 0.1, "uniform mean drifted: {mean}");
    });

    crate::rstest!(normal_matches_standard_shape, [] {
        let rng = XorShift64::new(11);
        let v = rand_normal(&[4096], &rng).expect("normal");
        let elems = read_f32(&v);
        let n = elems.len() as f32;
        let mean = elems.iter().sum::<f32>() / n;
        let var = elems.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n;
        assert!(mean.abs() < 0.15, "normal mean drifted: {mean}");
        assert!((0.6..1.6).contains(&var), "normal variance drifted: {var}");
    });

    crate::rstest!(bernoulli_is_binary_and_matches_probability, [] {
        let rng = XorShift64::new(23);
        let v = rand_bernoulli(&[4096], 0.5, &rng).expect("bernoulli");
        let elems = read_f32(&v);
        assert!(elems.iter().all(|&x| x == 0.0 || x == 1.0));
        let ones = elems.iter().filter(|&&x| x == 1.0).count() as f32 / elems.len() as f32;
        assert!((ones - 0.5).abs() < 0.08, "bernoulli frequency drifted: {ones}");
    });

    crate::rstest!(bernoulli_rejects_prob_out_of_range, [] {
        let rng = XorShift64::default();
        assert!(rand_bernoulli(&[4], 1.2, &rng).is_err());
        assert!(rand_bernoulli(&[4], -0.1, &rng).is_err());
    });

    crate::rstest!(same_seed_reproduces_random_tensor, [] {
        let a = rand_uniform(&[64], &XorShift64::new(42)).expect("a");
        let b = rand_uniform(&[64], &XorShift64::new(42)).expect("b");
        assert_eq!(read_f32(&a), read_f32(&b));
        let c = rand_uniform(&[64], &XorShift64::new(43)).expect("c");
        assert_ne!(read_f32(&a), read_f32(&c));
    });

    crate::rstest!(zero_dim_shape_yields_empty_view, [] {
        let v = zeros(&[0]).expect("zeros empty");
        assert_eq!(v.numel_checked().expect("numel"), 0);
        assert!(read_f32(&v).is_empty());
    });
}
