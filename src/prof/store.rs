//! 模块参数存储：模块身份 + 直接持有的参数。
//!
//! 叶子节点嵌入 [`ParamStore`]，参数遍历 / state dict 递归只写一份；组合节点在此
//! 之上再挂子模块（见 [`crate::prof::module::ModuleTree`]）。
//!
//! [`ParamStore`] 是参数的唯一所有者；嵌入方其余字段只存 `add_param` 返回的登记
//! 下标，不复制 [`Parameter`] 实例，保证梯度槽与张量写回落到同一份参数上。

use crate::prof::module::Module;
use crate::prof::parameter::Parameter;

/// 模块身份 + 直接持有的参数；嵌入后委托 [`Module`] 参数侧方法。
#[derive(Debug, Default)]
pub struct ParamStore {
    name: String,
    params: Vec<Parameter>,
}

impl ParamStore {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            params: Vec::new(),
        }
    }

    /// 登记一条参数，返回其在参数表中的下标（嵌入方据此取只读引用）。
    pub fn add_param(&mut self, param: Parameter) -> usize {
        let index = self.params.len();
        self.params.push(param);
        index
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// 按下标取只读参数（下标由 [`add_param`](Self::add_param) 返回）。
    pub fn param(&self, index: usize) -> &Parameter {
        &self.params[index]
    }

    pub fn parameters(&self) -> Vec<&Parameter> {
        self.params.iter().collect()
    }

    pub fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        self.params.iter_mut().collect()
    }
}

impl Module for ParamStore {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::fixture_f32;

    crate::rstest!(store_add_param_index_and_slice, [] {
        let mut store = ParamStore::new("net");
        let i0 = store.add_param(Parameter::trainable("w", fixture_f32(&[2], &[1.0, 2.0])));
        let i1 = store.add_param(Parameter::frozen("b", fixture_f32(&[2], &[0.0, 0.0])));
        assert_eq!((i0, i1), (0, 1));
        assert_eq!(store.name(), "net");
        assert_eq!(store.param(i0).name(), "w");
        assert_eq!(store.parameters().len(), 2);
        assert_eq!(store.parameters_mut().len(), 2);
    });
}
