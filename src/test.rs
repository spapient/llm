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
use crate::device::registry::{DeviceArchive, DriverArchive, FirmwareArchive, FrameworkArchive};
#[cfg(test)]
use crate::device::DeviceId;
#[cfg(test)]
use crate::dtype::DType;
#[cfg(test)]
use crate::meta::archive_paths;
#[cfg(test)]
use crate::reference::register_reference;
#[cfg(test)]
use crate::registry::Dispatcher;
#[cfg(test)]
use crate::std::error::{FrameError, Result};
#[cfg(test)]
use crate::std::shape::Shape;
#[cfg(test)]
use crate::std::toml::load_table;
#[cfg(test)]
use crate::storage::Storage;
#[cfg(test)]
use crate::tensor::TensorView;
#[cfg(test)]
use std::sync::Arc;

/// 随仓设备 / 栈 / 驱动 / 固件档案夹具：测试与装配入口共享同一路径事实源，断言回查条目
/// 自身字段，不在测试里内联第二份设备画像。
#[cfg(test)]
pub(crate) fn fixture_archives() -> Result<(
    DeviceArchive,
    FrameworkArchive,
    DriverArchive,
    FirmwareArchive,
)> {
    fn load(path: &std::path::Path) -> Result<crate::std::toml::Table> {
        let text = path.to_str().ok_or_else(|| {
            FrameError::Format(format!("{}: archive path not utf-8", path.display()))
        })?;
        load_table(text)
    }
    let paths = archive_paths();
    Ok((
        DeviceArchive::from_table(&load(&paths.device)?)?,
        FrameworkArchive::from_table(&load(&paths.framework)?)?,
        DriverArchive::from_table(&load(&paths.driver)?)?,
        FirmwareArchive::from_table(&load(&paths.firmware)?)?,
    ))
}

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

/// 主机连续 F32 视图：按小端元素列表构造（测试夹具，不触设备侧句柄）。
#[cfg(test)]
pub(crate) fn fixture_f32(dims: &[usize], elems: &[f32]) -> TensorView {
    let mut bytes = Vec::with_capacity(elems.len() * 4);
    for e in elems {
        bytes.extend_from_slice(&e.to_le_bytes());
    }
    let storage = Storage::from_host(bytes, DType::F32, DeviceId::cpu());
    TensorView::contiguous(storage, Shape::new(dims)).expect("view")
}

/// 读回连续 F32 视图的小端元素列表（测试夹具）。
#[cfg(test)]
pub(crate) fn read_f32(view: &TensorView) -> Vec<f32> {
    let bytes = view.storage().host_bytes().expect("host bytes");
    (0..view.numel_checked().expect("numel"))
        .map(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
        .collect()
}

/// splitmix64 伪随机字节源：固定种子，失败 witness 可回查（测试夹具）。
#[cfg(test)]
pub(crate) fn splitmix_bytes(seed: u64) -> impl FnMut() -> u8 {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        (z ^ (z >> 31)) as u8
    }
}

/// 主机 CPU 参考注册表：登记全部参考内核，供测试经擦除 `&dyn KernelRegistry` 派发。
#[cfg(test)]
pub(crate) fn fixture_reference_registry() -> Dispatcher {
    let mut registry = Dispatcher::new();
    register_reference(&mut registry, DeviceId::cpu());
    registry
}
