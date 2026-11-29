//! 采样配置与采样器契约。

use crate::std::error::Result;
use crate::tensor::TensorView;

#[derive(Clone, Debug)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub max_new_tokens: usize,
    pub stop: Vec<u32>,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            max_new_tokens: 128,
            stop: Vec::new(),
        }
    }
}

/// 采样器：logits → 下一个 token id。
pub trait Sampler: Send + Sync {
    fn sample(&self, logits: &TensorView, cfg: &SamplingConfig) -> Result<u32>;
}

/// 贪心：取 argmax。
pub struct GreedySampler;

impl Sampler for GreedySampler {
    fn sample(&self, _logits: &TensorView, _cfg: &SamplingConfig) -> Result<u32> {
        Err(crate::std::error::FrameError::NotImplemented(
            "greedy sampling kernel",
        ))
    }
}

/// top-p（nucleus）采样。
pub struct TopPSampler;

impl Sampler for TopPSampler {
    fn sample(&self, _logits: &TensorView, _cfg: &SamplingConfig) -> Result<u32> {
        Err(crate::std::error::FrameError::NotImplemented(
            "top-p sampling kernel",
        ))
    }
}
