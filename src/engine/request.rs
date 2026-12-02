//! 推理请求与其生命周期状态。

use crate::engine::sampler::SamplingConfig;

/// 请求状态机：等待 → 运行 → 完成；`WaitingForMem` / `Aborted` 为显存压力与取消路径预留，
/// 当前骨架尚未写入迁移逻辑（P2）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestState {
    Waiting,
    Running,
    /// 预留：批次因 KV 显存不足暂留等待（P2 写入调度器迁移）。
    WaitingForMem,
    Finished,
    /// 预留：外部取消或抢占（P2 接入）。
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

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(request_total_tokens_and_finish_by_output_len, [] {
        let mut req = Request::new(1, vec![1, 2], 3, SamplingConfig::default());
        assert_eq!(req.total_tokens(), 2);
        assert!(!req.is_finished());

        req.append_token(3);
        assert_eq!(req.total_tokens(), 3);
        assert!(!req.is_finished());

        req.append_token(4);
        assert_eq!(req.total_tokens(), 4);
        assert!(!req.is_finished());

        req.append_token(5);
        assert_eq!(req.total_tokens(), 5);
        assert!(req.is_finished());
    });

    crate::rstest!(finished_state_short_circuits_completion, [] {
        let mut req = Request::new(1, vec![1], 5, SamplingConfig::default());
        assert!(!req.is_finished());
        // 外部显式置 Finished（抢占 / 终止）优先于输出长度判定。
        req.state = RequestState::Finished;
        assert!(req.is_finished());
    });

    crate::rstest!(new_request_defaults_to_waiting_with_empty_output, [] {
        let req = Request::new(7, vec![1, 2], 4, SamplingConfig::default());
        assert_eq!(req.state, RequestState::Waiting);
        assert!(req.output.is_empty());
        assert_eq!(req.priority, 0.0);
        assert_eq!(req.prefix_match_len, 0);
        assert_eq!(req.max_new_tokens, 4);
    });
}
