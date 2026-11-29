//! 测试登记原语与 lib 测试树共享夹具。
//!
//! - [`rstest!`]：唯一测试入口宏——所有用例只经本宏生成，测试源码禁止裸写 `#[test]`；
//!   参数由调用方字面量直接传入，宏只负责登记入口。
//! - 共享夹具（`#[cfg(test)]`）：主机 CPU 存储 / 连续视图构造与维度断言，收敛自各业务模块
//!   的 `#[cfg(test)] mod tests`；夹具一律落主机 CPU 参考路径，不触设备侧句柄。
//!
//! 跨层 harness（基准 / 属性 / 模糊 / 回路 / 覆盖率）外置到工作区成员 crate `testkit`，
//! 单向依赖本 crate；本文件只保留 lib 测试树自包含所需的最小原语。
//!
//! 用法（示意，不参与编译）：
//! ```text
//! rstest!(shape_numel, [[2, 3, 4], 24] {
//!     let shape = Shape::new(&[2, 3, 4]);
//!     assert_eq!(shape.numel_checked().expect("numel"), 24);
//! });
//! ```

#[macro_export]
macro_rules! rstest {
    ($name:ident, [$( $arg:expr ),*] $body:block) => {
        #[test]
        fn $name() {
            let _ = ($( $arg ),*);
            $body
        }
    };
}

#[cfg(test)]
use crate::device::DeviceId;
#[cfg(test)]
use crate::dtype::DType;
#[cfg(test)]
use crate::std::error::Result;
#[cfg(test)]
use crate::std::shape::Shape;
#[cfg(test)]
use crate::storage::Storage;
#[cfg(test)]
use crate::tensor::TensorView;
#[cfg(test)]
use std::sync::Arc;

/// 主机 CPU 存储：按元素数 × 单元素字节申请；量化类型按 1B 下限估算。
#[cfg(test)]
fn fixture_storage(dims: &[usize], dtype: DType) -> Result<Arc<Storage>> {
    let numel: usize = dims.iter().product();
    let bytes = numel * dtype.scalar_bytes().max(1);
    Storage::alloc(bytes, dtype, DeviceId::cpu(), 1)
}

/// 主机连续行主序视图（F32）。
#[cfg(test)]
pub(crate) fn fixture_view(dims: &[usize]) -> Result<TensorView> {
    let storage = fixture_storage(dims, DType::F32)?;
    TensorView::contiguous(storage, Shape::new(dims))
}

/// 断言视图形状与期望维度逐维一致。
#[cfg(test)]
pub(crate) fn assert_dims(view: &TensorView, expected: &[usize]) {
    assert_eq!(view.shape().dims(), expected);
}
