//! 单元测试层共享夹具与断言（lib 内部，仅 `cfg(test)` 编译）。
//!
//! 业务模块的 `#[cfg(test)] mod tests` 只写用例断言；反复出现的 CPU 存储 / 连续视图构造
//! 收敛到本层，避免每个模块各抄一份桩夹具。夹具一律落在主机 CPU 参考路径，不触设备侧句柄。

use crate::device::DeviceId;
use crate::dtype::DType;
use crate::std::error::Result;
use crate::std::shape::Shape;
use crate::storage::Storage;
use crate::tensor::TensorView;
use std::sync::Arc;

/// 主机 CPU 存储：按元素数 × 单元素字节申请；量化类型按 1B 下限估算。
pub fn fixture_storage(dims: &[usize], dtype: DType) -> Result<Arc<Storage>> {
    let numel: usize = dims.iter().product();
    let bytes = numel * dtype.scalar_bytes().max(1);
    Storage::alloc(bytes, dtype, DeviceId::cpu(), 1)
}

/// 主机连续行主序视图（F32）。
pub fn fixture_view(dims: &[usize]) -> Result<TensorView> {
    let storage = fixture_storage(dims, DType::F32)?;
    TensorView::contiguous(storage, Shape::new(dims))
}

/// 断言视图形状与期望维度逐维一致。
pub fn assert_dims(view: &TensorView, expected: &[usize]) {
    assert_eq!(view.shape().dims(), expected);
}
