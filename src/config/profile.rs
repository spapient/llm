//! 运行画像子配置：引擎预算、计算 / 存储 / KV 精度、三维并行、量化方案。
//!
//! 均为 [`crate::config::ProfileConfig`] 持有的可校验标量子配置；各自实现
//! [`crate::config::Config::validate`] 内部不变量，跨配置一致性由 `ProfileConfig::resolve` 对账。

use crate::dtype::DType;
use crate::std::error::{FrameError, Result};

/// 引擎运行预算：批大小、序列长度、KV 块大小、显存利用率、每步 token 预算。
#[derive(Clone, Copy, Debug)]
pub struct EngineConfig {
    pub max_batch_size: usize,
    pub max_seq_len: usize,
    pub block_size: usize,
    /// 0..1，参照 vLLM `gpu_memory_utilization`。
    pub gpu_memory_utilization: f32,
    /// 单步调度允许进入批的新 token 上限（连续批处理预算）。
    pub token_budget: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_batch_size: 32,
            max_seq_len: 4096,
            block_size: 16,
            gpu_memory_utilization: 0.9,
            token_budget: 8192,
        }
    }
}

impl crate::config::Config for EngineConfig {
    fn validate(&self) -> Result<()> {
        if self.block_size == 0 {
            return Err(FrameError::InvalidState("block_size must be > 0".into()));
        }
        if self.max_batch_size == 0 || self.max_seq_len == 0 {
            return Err(FrameError::InvalidState(
                "max_batch_size / max_seq_len must be > 0".into(),
            ));
        }
        if self.max_seq_len < self.block_size {
            return Err(FrameError::InvalidState(
                "max_seq_len must be >= block_size".into(),
            ));
        }
        if self.gpu_memory_utilization <= 0.0 || self.gpu_memory_utilization > 1.0 {
            return Err(FrameError::InvalidState(
                "gpu_memory_utilization must be in (0,1]".into(),
            ));
        }
        if self.token_budget == 0 {
            return Err(FrameError::InvalidState("token_budget must be > 0".into()));
        }
        Ok(())
    }
}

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

/// 并行维度标记，用于切分注解与通信组归类。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParallelDim {
    Data,
    Tensor,
    Pipeline,
}

/// 三维并行配置：数据 / 张量 / 流水。rank/world 为各维度内坐标与规模。
#[derive(Clone, Copy, Debug, Default)]
pub struct ParallelConfig {
    pub data_rank: u32,
    pub data_world: u32,
    pub tensor_rank: u32,
    pub tensor_world: u32,
    pub pipeline_stage: u32,
    pub pipeline_world: u32,
}

impl ParallelConfig {
    pub fn is_data_parallel(&self) -> bool {
        self.data_world > 1
    }

    pub fn is_tensor_parallel(&self) -> bool {
        self.tensor_world > 1
    }

    pub fn is_pipeline_parallel(&self) -> bool {
        self.pipeline_world > 1
    }
}

impl crate::config::Config for ParallelConfig {
    fn validate(&self) -> Result<()> {
        if self.data_rank >= self.data_world.max(1)
            || self.tensor_rank >= self.tensor_world.max(1)
            || self.pipeline_stage >= self.pipeline_world.max(1)
        {
            return Err(FrameError::InvalidState(
                "parallel rank out of range".into(),
            ));
        }
        Ok(())
    }
}

/// 量化方案。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum QuantScheme {
    #[default]
    None,
    Int8PerTensor,
    Int8PerChannel,
    GroupWiseQ4,
    GroupWiseQ6,
    Fp8E4M3,
    Fp8E5M2,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct QuantConfig {
    pub scheme: QuantScheme,
    pub group_size: usize,
}

impl QuantScheme {
    /// 方案允许的权重存储精度族；`None` 表示方案不限定存储精度。
    fn storage_family(self) -> Option<&'static [DType]> {
        match self {
            QuantScheme::None => None,
            QuantScheme::Int8PerTensor | QuantScheme::Int8PerChannel => {
                Some(&[DType::I8, DType::Q8_0])
            }
            QuantScheme::GroupWiseQ4 => Some(&[DType::Q4_0, DType::Q4_K]),
            QuantScheme::GroupWiseQ6 => Some(&[DType::Q6_K]),
            QuantScheme::Fp8E4M3 => Some(&[DType::F8E4M3]),
            QuantScheme::Fp8E5M2 => Some(&[DType::F8E5M2]),
        }
    }

    /// 该方案是否依赖分组块大小（group-wise K-quant 路径）。
    const fn is_group_wise(self) -> bool {
        matches!(self, QuantScheme::GroupWiseQ4 | QuantScheme::GroupWiseQ6)
    }
}

impl QuantConfig {
    /// 权重存储精度与量化方案是否同族；方案不限定精度时恒为通过。
    pub fn storage_matches(&self, storage: DType) -> bool {
        match self.scheme.storage_family() {
            Some(family) => family.contains(&storage),
            None => true,
        }
    }
}

impl crate::config::Config for QuantConfig {
    fn validate(&self) -> Result<()> {
        if self.scheme.is_group_wise() && self.group_size == 0 {
            return Err(FrameError::InvalidState(
                "group-wise quantization requires group_size > 0".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    crate::rstest!(engine_default_valid, [] {
        EngineConfig::default().validate().expect("default engine valid");
    });

    crate::rstest!(engine_rejects_zero_utilization, [] {
        let cfg = EngineConfig {
            gpu_memory_utilization: 0.0,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    });

    crate::rstest!(engine_rejects_seq_smaller_than_block, [] {
        let cfg = EngineConfig {
            max_seq_len: 8,
            block_size: 16,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    });

    crate::rstest!(precision_default_valid, [] {
        PrecisionConfig::default()
            .validate()
            .expect("default precision valid");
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

    crate::rstest!(quant_groupwise_requires_group_size, [] {
        let cfg = QuantConfig {
            scheme: QuantScheme::GroupWiseQ4,
            group_size: 0,
        };
        assert!(cfg.validate().is_err());
    });

    crate::rstest!(quant_groupwise_with_size_valid, [] {
        let cfg = QuantConfig {
            scheme: QuantScheme::GroupWiseQ6,
            group_size: 64,
        };
        cfg.validate().expect("groupwise with size valid");
    });

    crate::rstest!(quant_storage_family_match, [] {
        let int8 = QuantConfig {
            scheme: QuantScheme::Int8PerChannel,
            group_size: 0,
        };
        assert!(int8.storage_matches(DType::I8));
        assert!(!int8.storage_matches(DType::F32));

        let q4 = QuantConfig {
            scheme: QuantScheme::GroupWiseQ4,
            group_size: 64,
        };
        assert!(q4.storage_matches(DType::Q4_K));

        let none = QuantConfig::default();
        assert!(none.storage_matches(DType::F32));
    });
}
