//! 具名参数归属袋：模块身份 + 直接持有的参数。
//!
//! 叶子节点嵌入 [`ParamBag`]，参数名 / 遍历 / state dict 递归只写一份；
//! 组合节点在此之上再挂子模块（见 [`crate::prof::module::ModuleTree`]）。
//!
//! [`ParamBag`] 是参数的唯一所有者；嵌入方其余字段只存登记下标，不复制
//! [`Parameter`] 实例，保证梯度槽与张量写-back 落到同一份参数上。

use crate::prof::module::Module;
use crate::prof::parameter::Parameter;

/// 模块身份 + 直接持有的参数；嵌入后委托 [`Module`] 参数侧方法。
#[derive(Debug, Default)]
pub struct ParamBag {
    name: String,
    params: Vec<Parameter>,
}

impl ParamBag {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            params: Vec::new(),
        }
    }

    /// 登记一条直接持有的参数，返回其在参数表中的下标（嵌入方据此取只读 / 可变引用）。
    pub fn add_param(&mut self, param: Parameter) -> usize {
        let index = self.params.len();
        self.params.push(param);
        index
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn params(&self) -> &[Parameter] {
        &self.params
    }

    pub fn param(&self, index: usize) -> &Parameter {
        &self.params[index]
    }

    pub fn param_mut(&mut self, index: usize) -> &mut Parameter {
        &mut self.params[index]
    }

    pub fn parameters(&self) -> Vec<&Parameter> {
        self.params.iter().collect()
    }

    pub fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        self.params.iter_mut().collect()
    }
}

impl Module for ParamBag {
    fn name(&self) -> &str {
        &self.name
    }

    fn parameters(&self) -> Vec<&Parameter> {
        self.parameters()
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        self.parameters_mut()
    }
}
