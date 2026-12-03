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

/// 为持 `store: ParamStore` 字段的叶子层生成 [`LeafStore`] 取出器实现；字段名固定 `store`。
#[macro_export]
macro_rules! leaf_store {
    ($struct:ident) => {
        impl LeafStore for $struct {
            fn store(&self) -> &ParamStore {
                &self.store
            }

            fn store_mut(&mut self) -> &mut ParamStore {
                &mut self.store
            }
        }
    };
}

/// 为持固定子层字段清单的容器层生成 [`Module`] 委托：名取 `store`，子层按字段清单做
/// 只读 / 可变遍历。动态子层 `Vec` 的容器（如 `Sequential`）子层随队列增减，仍手写迭代。
#[macro_export]
macro_rules! container_store {
    ($struct:ident, [$($field:ident),+ $(,)?]) => {
        impl $crate::prof::module::Module for $struct {
            fn name(&self) -> &str {
                self.store.name()
            }

            fn children(&self) -> Vec<&dyn $crate::prof::module::Module> {
                vec![ $( &*self.$field ),+ ]
            }

            fn children_mut(&mut self) -> Vec<&mut (dyn $crate::prof::module::Module + '_)> {
                vec![ $( &mut *self.$field ),+ ]
            }
        }
    };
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
