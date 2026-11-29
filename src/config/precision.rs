//! 精度配置：计算 / 权重存储 / KV 缓存精度可分别指定。

use crate::dtype::DType;
use crate::std::error::{FrameError, Result};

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

impl crate::config::Config for PrecisionConfig {
    fn validate(&self) -> Result<()> {
        // 激活量在浮点域执行；计算精度挂整数 / 布尔没有超越函数与除法语义。
        if !self.compute.is_float() {
            return Err(FrameError::InvalidState(format!(
                "compute dtype {} must be floating point",
                self.compute.as_str()
            )));
        }
        if matches!(self.storage, DType::Bool) {
            return Err(FrameError::InvalidState(
                "storage dtype must not be bool".into(),
            ));
        }
        // KV 缓存走浮点 / fp8 路径；整型与块量化类型不进缓存张量。
        if !self.kv_cache.is_float() {
            return Err(FrameError::InvalidState(format!(
                "kv_cache dtype {} must be floating point or fp8",
                self.kv_cache.as_str()
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    crate::rstest!(precision_default_valid, [] {
        let cfg = PrecisionConfig::default();
        cfg.validate().expect("default precision valid");
    });

    crate::rstest!(precision_rejects_non_float_compute, [] {
        let cfg = PrecisionConfig {
            compute: DType::I32,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    });

    crate::rstest!(precision_rejects_bool_storage, [] {
        let cfg = PrecisionConfig {
            storage: DType::Bool,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    });

    crate::rstest!(precision_rejects_int_kv, [] {
        let cfg = PrecisionConfig {
            kv_cache: DType::I8,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    });
}
