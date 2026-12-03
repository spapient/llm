//! 叶子参数存储桥：持 `store: ParamStore` 字段的叶子层经 [`LeafStore`] 暴露取出器，
//! blanket 自动补 [`Module`] 参数遍历，各叶子层不再重复四行委托样板。组合容器不实现本轨，
//! 走显式 `children` 遍历。

use crate::prof::module::Module;
use crate::prof::parameter::Parameter;
use crate::prof::store::ParamStore;

/// 存储持叶子层：模块名与参数遍历统一委托 [`ParamStore`]。
pub(crate) trait LeafStore {
    fn store(&self) -> &ParamStore;
    fn store_mut(&mut self) -> &mut ParamStore;
}

impl<T: LeafStore + Send + Sync> Module for T {
    fn name(&self) -> &str {
        self.store().name()
    }

    fn parameters(&self) -> Vec<&Parameter> {
        self.store().parameters()
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        self.store_mut().parameters_mut()
    }
}
