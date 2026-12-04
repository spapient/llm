//! 主机 CPU 共享夹具：存储 / 连续视图构造与随仓档案装载入口。
//!
//! 夹具一律落在主机 CPU 参考路径，不触设备侧句柄；档案路径回查主 crate 项目配置锚点
//! （`llm::meta::archive_paths`），本 crate 不各自拼目录段。

use llm::dtype::DType;
use llm::identity::DeviceId;
use llm::meta::archive_paths;
use llm::profile::ProfileConfig;
use llm::shape::Shape;
use llm::std::error::{FrameError, Result};
use llm::storage::Storage;
use llm::tensor::TensorView;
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

/// 随仓算子 TOML 档案文本；基准 / 模糊 / 回路用例共用同一份装载入口。
pub fn fixture_operators_text() -> String {
    let path = archive_paths().operators.clone();
    std::fs::read_to_string(path).expect("operators.toml readable")
}

/// 随仓设备档案装配出的画像配置；基准 / 回路用例共用同一份装载入口。
pub fn fixture_profile() -> ProfileConfig {
    ProfileConfig::load_shipped().expect("profile loads")
}

/// 由 f32 元素向量在指定设备装配主机连续视图；元素数须与形状乘积一致。
/// 装配细节（`Storage::from_host_f32` + 连续视图）只收敛在本入口，夹具层不重复组装。
pub fn f32_view_on(device: DeviceId, dims: &[usize], elems: &[f32]) -> Result<TensorView> {
    let storage = Storage::from_host_f32(elems.to_vec(), device);
    TensorView::contiguous(storage, Shape::new(dims))
}

/// 由 f32 元素向量装配主机 CPU 连续视图；元素数须与形状乘积一致。
pub fn f32_view(dims: &[usize], elems: &[f32]) -> TensorView {
    f32_view_on(DeviceId::cpu(), dims, elems).expect("f32 contiguous view")
}

/// f32 权重经 codec 打包为量化权重主机视图：元素数须为块长整数倍，字节按块布局落盘。
pub fn quant_weight_on(dtype: DType, elems: &[f32], dims: &[usize]) -> Result<TensorView> {
    let storage = Storage::from_host(
        llm::dtype::codec::quantize(dtype, elems)?,
        dtype,
        DeviceId::cpu(),
    );
    TensorView::contiguous(storage, Shape::new(dims))
}

/// 读回主机连续视图的元素（行主序），按视图 dtype 经公开解码入口转 f32；
/// 非主机 / 不支持的打包精度 / 越界返回 [`FrameError`]。本侧不假设具体字节序与位宽。
pub fn read_f32(view: &TensorView) -> Result<Vec<f32>> {
    let bytes = view
        .storage()
        .host_bytes()
        .ok_or_else(|| FrameError::InvalidState("foreign storage not readable on host".into()))?;
    let numel = view.numel_checked()?;
    let dtype = view.dtype();
    (0..numel)
        .map(|i| dtype.decode_host_f64(bytes, i).map(|v| v as f32))
        .collect()
}
