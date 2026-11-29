//! 引擎运行预算：批大小、序列长度、KV 块大小、显存利用率、每步 token 预算。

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
}
