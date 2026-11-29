//! 精度配置：计算 / 权重存储 / KV 缓存精度可分别指定。

use crate::dtype::DType;

/// 计算精度 / 权重存储精度 / KV 缓存精度可分别指定（推理常用 bf16 计算、
/// fp8 或 int8 存 KV）。
#[derive(Clone, Copy, Debug)]
pub struct PrecisionConfig {
    pub compute: DType,
    pub storage: DType,
    pub kv_cache: DType,
}

impl Default for PrecisionConfig {
    fn default() -> Self {
        Self {
            compute: DType::F32,
            storage: DType::F32,
            kv_cache: DType::F16,
        }
    }
}
