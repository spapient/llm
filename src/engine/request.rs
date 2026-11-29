//! 推理请求与其生命周期状态。

use crate::engine::sampler::SamplingConfig;

/// 请求状态机：等待 → 运行 / 等待显存 → 完成 / 中止。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestState {
    Waiting,
    Running,
    WaitingForMem,
    Finished,
    Aborted,
}

/// 一个生成请求：prompt token 序列 + 已生成输出 + 调度元信息。
///
/// 分页 KV 块表由 [`crate::engine::paged_kv::PagedKvManager`] 按请求 id 托管，
/// 不在请求上重复保存，避免双份状态漂移。
#[derive(Clone, Debug)]
pub struct Request {
    pub id: u64,
    pub prompt: Vec<u32>,
    pub output: Vec<u32>,
    pub max_new_tokens: usize,
    pub state: RequestState,
    /// 前缀缓存命中长度（cache-aware 调度排序依据）。
    pub prefix_match_len: usize,
    /// 调度优先级（policy=Priority 时使用）。
    pub priority: f32,
    pub sampling: SamplingConfig,
}

impl Request {
    pub fn new(id: u64, prompt: Vec<u32>, max_new_tokens: usize, sampling: SamplingConfig) -> Self {
        Self {
            id,
            prompt,
            output: Vec::new(),
            max_new_tokens,
            state: RequestState::Waiting,
            prefix_match_len: 0,
            priority: 0.0,
            sampling,
        }
    }

    /// 已处理 token 数（prompt + 已生成）。
    pub fn total_tokens(&self) -> usize {
        self.prompt.len() + self.output.len()
    }

    pub fn is_finished(&self) -> bool {
        self.state == RequestState::Finished || self.output.len() >= self.max_new_tokens
    }

    pub fn append_token(&mut self, token: u32) {
        self.output.push(token);
    }
}
