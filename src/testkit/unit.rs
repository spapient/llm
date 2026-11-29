//! 单元测试层共享夹具与断言。
//!
//! 业务模块的 `#[cfg(test)] mod tests` 只写用例断言；反复出现的 CPU 存储 / 连续视图构造
//! 收敛到本层，避免每个模块各抄一份桩夹具。夹具一律落在主机 CPU 参考路径，不触设备侧句柄。

use crate::config::ProfileConfig;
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

/// 随仓算子 TOML 档案文本；基准 / 模糊 / 回路用例共用同一份装载入口。
pub fn fixture_operators_text() -> String {
    let path = format!(
        "{}/.cargo/device/operators.toml",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read_to_string(&path).expect("operators.toml readable")
}

/// 随仓设备档案装配出的画像配置；基准 / 回路用例共用同一份装载入口。
pub fn fixture_profile() -> ProfileConfig {
    let path = format!("{}/.cargo/device/device.toml", env!("CARGO_MANIFEST_DIR"));
    ProfileConfig::load_device_file(&path).expect("profile loads")
}
