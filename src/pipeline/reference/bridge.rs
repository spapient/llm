//! 装配桥：把单态 [`ReferenceKernel`] 接到擦除态 [`Kernel`] 注册表，并登记参考档回退实现。

use super::kernels::{
    RefAdd, RefEmbedding, RefGelu, RefLayerNorm, RefMatmul, RefMaximum, RefMul, RefRecip,
    RefRmsNorm,
    RefScale, RefSilu, RefSoftmax, RefSqrt, RefSub, ReferenceKernel,
};
use crate::config::KernelStrategy;
use crate::device::DeviceId;
use crate::dtype::DType;
use crate::exec::ExecutionContext;
use crate::pipeline::dispatch::{Dispatcher, Kernel, OpKey, Operator};
use crate::prof::operator::{Adjoint, OpDef};
use crate::std::error::{FrameError, Result};
use crate::std::shape::MemoryLayout;
use crate::tensor::TensorView;
use std::sync::Arc;

/// 装配桥：把单态 [`ReferenceKernel`] 接到擦除态 [`Kernel`] 注册表。
///
/// 泛型参数 `H` 在内核构造期单态化；`dyn Kernel` vtable 只见 `Operator::forward` 擦除签名，
/// 主机字节与标量类型不泄漏到上层。
pub(crate) struct HostKernel<H: ReferenceKernel> {
    op: H,
    def: OpDef,
    key: OpKey,
}

impl<H: ReferenceKernel> HostKernel<H> {
    pub(crate) fn new(op: H, device: DeviceId, dtype: DType, layout: MemoryLayout) -> Self {
        let key = OpKey {
            kind: op.kind(),
            device,
            dtype,
            layout,
        };
        let def = OpDef::new(op.kind(), op.name());
        Self { op, def, key }
    }
}

impl<H: ReferenceKernel> Operator for HostKernel<H> {
    fn def(&self) -> &OpDef {
        &self.def
    }

    fn forward(
        &self,
        ctx: &dyn ExecutionContext,
        inputs: &[TensorView],
    ) -> Result<Vec<TensorView>> {
        match inputs.first().map(TensorView::dtype).unwrap_or(DType::F32) {
            DType::F32 => self.op.run_typed::<f32>(inputs, ctx),
            DType::F64 => self.op.run_typed::<f64>(inputs, ctx),
            other => Err(FrameError::UnsupportedDtype(other.as_str())),
        }
    }

    fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
        self.op.adjoint()
    }
}

impl<H: ReferenceKernel> Kernel for HostKernel<H> {
    fn key(&self) -> OpKey {
        self.key.clone()
    }

    fn strategy(&self) -> KernelStrategy {
        KernelStrategy::Reference
    }
}

/// 把主机参考内核登记为各算子族回退实现。
///
/// 参考档在策略链中作为对拍基准：硬件 / 库内核同键命中时优先，未命中精确键回退到本实现。
/// 上层 `Dispatcher` 只见 [`Kernel`] 抽象，新增参考算子只需在本清单追加一项装配。
pub fn register_reference(dispatcher: &mut Dispatcher, device: DeviceId) {
    let layout = MemoryLayout::RowMajor;
    let dtype = DType::F32;
    let kernels: Vec<Arc<dyn Kernel>> = vec![
        Arc::new(HostKernel::new(RefMatmul, device.clone(), dtype, layout)),
        Arc::new(HostKernel::new(RefAdd, device.clone(), dtype, layout)),
        Arc::new(HostKernel::new(RefSub, device.clone(), dtype, layout)),
        Arc::new(HostKernel::new(RefMul, device.clone(), dtype, layout)),
        Arc::new(HostKernel::new(RefScale, device.clone(), dtype, layout)),
        Arc::new(HostKernel::new(RefSqrt, device.clone(), dtype, layout)),
        Arc::new(HostKernel::new(RefRecip, device.clone(), dtype, layout)),
        Arc::new(HostKernel::new(RefMaximum, device.clone(), dtype, layout)),
        Arc::new(HostKernel::new(RefSilu, device.clone(), dtype, layout)),
        Arc::new(HostKernel::new(RefRmsNorm, device.clone(), dtype, layout)),
        Arc::new(HostKernel::new(RefLayerNorm, device.clone(), dtype, layout)),
        Arc::new(HostKernel::new(RefSoftmax, device.clone(), dtype, layout)),
        Arc::new(HostKernel::new(RefGelu, device.clone(), dtype, layout)),
        Arc::new(HostKernel::new(RefEmbedding, device.clone(), dtype, layout)),
    ];
    for kernel in kernels {
        dispatcher.register_fallback(kernel.kind(), kernel);
    }
}
