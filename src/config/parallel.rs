//! 三维并行配置：数据 / 张量 / 流水。

use crate::std::error::{FrameError, Result};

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
