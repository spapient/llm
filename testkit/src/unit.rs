//! 主机 CPU 共享夹具：存储 / 连续视图构造与随仓档案装载入口。
//!
//! 夹具一律落在主机 CPU 参考路径，不触设备侧句柄；档案相对仓根 `.cargo/device/` 定位
//! （本 crate 是根目录同级工作区成员，清单目录的上一级即仓根）。

use llm2::config::ProfileConfig;
use llm2::device::DeviceId;
use llm2::dtype::DType;
use llm2::std::error::Result;
use llm2::std::shape::Shape;
use llm2::storage::Storage;
use llm2::tensor::TensorView;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// 仓根目录：清单目录的上一级。
fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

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

/// 随仓算子 TOML 档案文本；基准 / 模糊 / 回路用例共用同一份装载入口。
pub fn fixture_operators_text() -> String {
    let path = workspace_root().join(".cargo/device/operators.toml");
    std::fs::read_to_string(path).expect("operators.toml readable")
}

/// 随仓设备档案装配出的画像配置；基准 / 回路用例共用同一份装载入口。
pub fn fixture_profile() -> ProfileConfig {
    let path = workspace_root().join(".cargo/device/device.toml");
    ProfileConfig::load_device_file(path.to_str().expect("profile path")).expect("profile loads")
}
