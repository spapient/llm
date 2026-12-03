//! nn 测试共享恒等桩层：回传输入视图，持一个可被递归收集的参数。仅 `cfg(test)`。

use crate::api::{ExecutionContext, KernelRunner};
use crate::leaf_store;
use crate::nn::kind::LayerKind;
use crate::nn::layer::Layer;
use crate::nn::store::LeafStore;
use crate::prof::parameter::Parameter;
use crate::prof::store::ParamStore;
use crate::std::error::Result;
use crate::tensor::TensorView;
use crate::test::fixture_f32;

pub(crate) struct StubLayer {
    store: ParamStore,
}

impl StubLayer {
    pub(crate) fn new(name: &str) -> Self {
        let mut store = ParamStore::new(name);
        let weight = Parameter::trainable("w", fixture_f32(&[2], &[1.0, 2.0]));
        store.add_param(weight);
        Self { store }
    }
}

impl Layer for StubLayer {
    fn kind(&self) -> LayerKind {
        LayerKind::Custom("stub".into())
    }

    fn forward_one(
        &self,
        _ctx: &dyn ExecutionContext,
        _registry: &dyn KernelRunner,
        x: &TensorView,
    ) -> Result<TensorView> {
        Ok(x.clone())
    }
}

leaf_store!(StubLayer);
