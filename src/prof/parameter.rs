//! 可训练参数：张量 + 梯度标记 + 梯度槽。
//!
//! 对应 PyTorch leaf tensor 的 `requires_grad` 与 `.grad`；反向图把叶子接到
//! `AccumulateGrad` 节点，梯度累积进这里的 `grad` 槽。

use crate::tensor::TensorView;

#[derive(Debug, Clone)]
pub struct Parameter {
    name: String,
    tensor: TensorView,
    requires_grad: bool,
    grad: Option<TensorView>,
}

impl Parameter {
    /// 可训练参数（进入反向图）。
    pub fn trainable(name: impl Into<String>, tensor: TensorView) -> Self {
        Self::new(name, tensor, true)
    }

    /// 冻结参数（推理权重 / 不参与反传）。
    pub fn frozen(name: impl Into<String>, tensor: TensorView) -> Self {
        Self::new(name, tensor, false)
    }

    fn new(name: impl Into<String>, tensor: TensorView, requires_grad: bool) -> Self {
        Self {
            name: name.into(),
            tensor,
            requires_grad,
            grad: None,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn tensor(&self) -> &TensorView {
        &self.tensor
    }

    pub fn requires_grad(&self) -> bool {
        self.requires_grad
    }

    pub fn grad(&self) -> Option<&TensorView> {
        self.grad.as_ref()
    }

    /// 覆盖写入梯度（梯度累积由 autodiff 的 AccumulateGrad 完成，不在此相加）。
    pub fn set_grad(&mut self, grad: Option<TensorView>) {
        self.grad = grad;
    }

    /// 覆盖写入参数张量（优化器步长更新回写用）。
    pub fn set_tensor(&mut self, tensor: TensorView) {
        self.tensor = tensor;
    }

    pub fn zero_grad(&mut self) {
        self.grad = None;
    }
}

/// 优化步遍历条目：可变参数句柄 + 已克隆梯度 + 参数视图。
pub struct GradEntry<'a> {
    pub param: &'a mut Parameter,
    pub grad: TensorView,
    pub tensor: TensorView,
}

/// 参数集合：优化器按名取状态，检查点按名存取。
#[derive(Debug, Default)]
pub struct ParameterSet {
    params: Vec<Parameter>,
}

impl ParameterSet {
    pub fn new(params: Vec<Parameter>) -> Self {
        Self { params }
    }

    /// 只读遍历全部参数。
    pub fn iter(&self) -> impl Iterator<Item = &Parameter> {
        self.params.iter()
    }

    /// 可变遍历全部参数。
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut Parameter> {
        self.params.iter_mut()
    }

    /// 遍历「可训练且已挂梯度」的参数；冻结参数与无梯度参数在此统一跳过，
    /// 优化器 / 反向累加各自不再重复同一道资格判断。
    pub fn grad_entries(&mut self) -> impl Iterator<Item = GradEntry<'_>> {
        self.params.iter_mut().filter_map(|p| {
            if !p.requires_grad() {
                return None;
            }
            let grad = p.grad().cloned()?;
            let tensor = p.tensor().clone();
            Some(GradEntry {
                param: p,
                grad,
                tensor,
            })
        })
    }

    /// 按名只读查找（线性扫描；参数表规模小，哈希索引留 P2）。
    pub fn get(&self, name: &str) -> Option<&Parameter> {
        self.params.iter().find(|p| p.name() == name)
    }

    /// 按名可变查找（线性扫描；哈希索引留 P2）。
    pub fn get_mut(&mut self, name: &str) -> Option<&mut Parameter> {
        self.params.iter_mut().find(|p| p.name() == name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::{fixture_f32, read_f32};

    /// 编译期守卫：`T: Send + Sync`；参数集在训练循环与线程池间共享。
    fn assert_send_sync<T: Send + Sync>() {}

    crate::rstest!(parameter_set_is_send_sync, [] {
        assert_send_sync::<ParameterSet>();
    });

    crate::rstest!(parameter_trainable_flag_and_grad_slot, [] {
        let train = Parameter::trainable("w", fixture_f32(&[2], &[1.0, 2.0]));
        let frozen = Parameter::frozen("b", fixture_f32(&[2], &[0.0, 0.0]));
        assert!(train.requires_grad());
        assert!(!frozen.requires_grad());
        assert!(train.grad().is_none());

        let mut train = train;
        train.set_grad(Some(fixture_f32(&[2], &[0.1, 0.2])));
        assert!(train.grad().is_some());
        train.zero_grad();
        assert!(train.grad().is_none());
    });

    crate::rstest!(parameter_set_lookup_and_mutate, [] {
        let mut set = ParameterSet::new(vec![
            Parameter::trainable("w", fixture_f32(&[2], &[1.0, 2.0])),
            Parameter::frozen("b", fixture_f32(&[2], &[0.0, 0.0])),
        ]);
        assert!(set.get("w").is_some());
        assert!(set.get("missing").is_none());

        set.get_mut("w")
            .expect("w")
            .set_tensor(fixture_f32(&[2], &[5.0, 6.0]));
        assert_eq!(read_f32(set.get("w").expect("w").tensor()), &[5.0, 6.0]);
    });

    crate::rstest!(grad_entries_skips_frozen_and_missing_grad, [] {
        let mut w = Parameter::trainable("w", fixture_f32(&[2], &[1.0, 2.0]));
        w.set_grad(Some(fixture_f32(&[2], &[0.1, 0.2])));
        let no_grad = Parameter::trainable("v", fixture_f32(&[2], &[3.0, 4.0]));
        let frozen = Parameter::frozen("b", fixture_f32(&[2], &[0.0, 0.0]));
        let mut set = ParameterSet::new(vec![w, no_grad, frozen]);
        assert_eq!(set.grad_entries().count(), 1);
    });
}
