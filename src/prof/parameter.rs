//! 可训练参数：张量 + 梯度标记 + 梯度槽。
//!
//! 对应 PyTorch leaf tensor 的 `requires_grad` 与 `.grad`；反向图把叶子接到
//! `AccumulateGrad` 节点，梯度累积进这里的 `grad` 槽。

use crate::std::error::Result;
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
        Self {
            name: name.into(),
            tensor,
            requires_grad: true,
            grad: None,
        }
    }

    /// 冻结参数（推理权重 / 不参与反传）。
    pub fn frozen(name: impl Into<String>, tensor: TensorView) -> Self {
        Self {
            name: name.into(),
            tensor,
            requires_grad: false,
            grad: None,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn tensor(&self) -> &TensorView {
        &self.tensor
    }

    pub fn into_tensor(self) -> TensorView {
        self.tensor
    }

    pub fn requires_grad(&self) -> bool {
        self.requires_grad
    }

    pub fn grad(&self) -> Option<&TensorView> {
        self.grad.as_ref()
    }

    pub fn grad_mut(&mut self) -> &mut Option<TensorView> {
        &mut self.grad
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

    /// 名称带前缀重组（模块树扁平化时使用）。
    pub fn with_prefix(mut self, prefix: &str) -> Self {
        self.name = crate::prof::join_path(prefix, &self.name);
        self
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

    pub fn iter(&self) -> impl Iterator<Item = &Parameter> {
        self.params.iter()
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut Parameter> {
        self.params.iter_mut()
    }

    pub fn trainable(&self) -> impl Iterator<Item = &Parameter> {
        self.params.iter().filter(|p| p.requires_grad)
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

    pub fn get(&self, name: &str) -> Option<&Parameter> {
        self.params.iter().find(|p| p.name() == name)
    }

    pub fn get_mut(&mut self, name: &str) -> Option<&mut Parameter> {
        self.params.iter_mut().find(|p| p.name() == name)
    }

    /// 校验参数形状与待加载权重一致。骨架期为占位钩子：实质形状比对在模块树
    /// [`Module::load`](crate::prof::module::Module::load) 回填时按名匹配完成；
    /// 逐参数一致性断言留待后端 Kernel 写入前补齐。
    pub fn validate_shapes(&self) -> Result<()> {
        Ok(())
    }
}
