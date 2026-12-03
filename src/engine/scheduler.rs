//! 连续批处理调度器：每步按 token 预算把 waiting / running 混成一个批次。
//!
//! 对照 vLLM 连续批处理与 SGLang cache-aware 调度：
//! - running 请求每步走 decode；waiting 请求按策略进入 prefill；
//! - 批大小与新 token 数双重预算约束；
//! - `CacheAwareLongestPrefix` 按前缀命中长度降序，提升 radix 前缀缓存命中率，
//!   避免无关请求交替导致缓存抖动。

use crate::engine::paged_kv::PagedKvManager;
use crate::engine::request::{Request, RequestState};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchedulePolicy {
    /// 先到先服务。
    Fcfs,
    /// 按优先级。
    Priority,
    /// 最长共享前缀优先。
    CacheAwareLongestPrefix,
}

#[derive(Clone, Copy, Debug)]
pub struct SchedulerConfig {
    pub max_batch: usize,
    pub token_budget: usize,
    pub policy: SchedulePolicy,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_batch: 32,
            token_budget: 8192,
            policy: SchedulePolicy::Fcfs,
        }
    }
}

/// 一步调度产出的批次：prefill（首步）与 decode（续算）分组。
#[derive(Clone, Debug, Default)]
pub struct Batch {
    pub prefill: Vec<u64>,
    pub decode: Vec<u64>,
}

pub struct Scheduler {
    waiting: Vec<Request>,
    running: Vec<Request>,
    finished: Vec<Request>,
    config: SchedulerConfig,
}

impl Scheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            waiting: Vec::new(),
            running: Vec::new(),
            finished: Vec::new(),
            config,
        }
    }

    /// 取出上一步调度判定结束的请求（引擎据此回收 KV 与状态）。
    pub fn take_finished(&mut self) -> Vec<Request> {
        std::mem::take(&mut self.finished)
    }

    pub fn submit(&mut self, mut req: Request) {
        req.state = RequestState::Waiting;
        self.waiting.push(req);
    }

    pub fn get_mut(&mut self, id: u64) -> Option<&mut Request> {
        self.running
            .iter_mut()
            .find(|r| r.id == id)
            .or_else(|| self.waiting.iter_mut().find(|r| r.id == id))
    }

    /// 执行一步调度：混合 running decode 与 waiting prefill。
    pub fn schedule(&mut self, kv: &PagedKvManager) -> Batch {
        let decode = self.recycle_running();
        self.sort_waiting();
        let prefill = self.admit_waiting(kv, decode.len());
        Batch { prefill, decode }
    }

    /// ① running 续算分拣：已完成的移入 finished（KV 由引擎回收），其余留在 running 进 decode。
    fn recycle_running(&mut self) -> Vec<u64> {
        let mut decode = Vec::new();
        let mut kept = Vec::new();
        for mut req in self.running.drain(..) {
            if req.is_finished() {
                req.state = RequestState::Finished;
                self.finished.push(req);
            } else {
                req.state = RequestState::Running;
                decode.push(req.id);
                kept.push(req);
            }
        }
        self.running = kept;
        decode
    }

    /// ② 候选 waiting 按调度策略排序。
    fn sort_waiting(&mut self) {
        match self.config.policy {
            SchedulePolicy::Fcfs => {}
            SchedulePolicy::Priority => {
                self.waiting.sort_by(|a, b| {
                    b.priority
                        .partial_cmp(&a.priority)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            }
            SchedulePolicy::CacheAwareLongestPrefix => {
                self.waiting
                    .sort_by_key(|r| std::cmp::Reverse(r.prefix_match_len));
            }
        }
    }

    /// ③ 预算准入：按批大小 + token 预算 + KV 余量把 waiting 准入进 prefill；
    /// 入队即完成的直接交接回收，未准入的留回 waiting。
    fn admit_waiting(&mut self, kv: &PagedKvManager, decode_len: usize) -> Vec<u64> {
        let mut prefill = Vec::new();
        let mut admitted = Vec::new();
        let mut remaining = Vec::new();
        let mut used_tokens = decode_len;

        for mut req in self.waiting.drain(..) {
            // 入队即达完成条件（如 max_new = 0）的请求不进批次，直接交接回收。
            if req.is_finished() {
                req.state = RequestState::Finished;
                self.finished.push(req);
                continue;
            }
            let fits_batch = (self.running.len() + prefill.len()) < self.config.max_batch;
            let fits_budget = used_tokens + req.prompt.len() <= self.config.token_budget;
            if fits_batch && fits_budget && kv.available() > 0 {
                used_tokens += req.prompt.len();
                prefill.push(req.id);
                admitted.push(req);
            } else {
                remaining.push(req);
            }
        }

        self.waiting = remaining;
        self.running.extend(admitted);
        prefill
    }

    /// 状态快照（调试 / 监控用）。
    pub fn status(&self) -> HashMap<&'static str, usize> {
        let mut m = HashMap::new();
        m.insert("waiting", self.waiting.len());
        m.insert("running", self.running.len());
        m.insert("finished", self.finished.len());
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;
    use crate::engine::paged_kv::{PagedKvConfig, PagedKvManager};
    use crate::engine::request::Request;
    use crate::engine::sampler::SamplingConfig;

    fn kv_pool(blocks: usize) -> PagedKvManager {
        PagedKvManager::new(PagedKvConfig {
            block_size: 16,
            num_blocks: blocks,
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 1,
            dtype: DType::F32,
        })
    }

    fn request(id: u64, prompt: Vec<u32>, max_new: usize) -> Request {
        Request::new(id, prompt, max_new, SamplingConfig::default())
    }

    crate::rstest!(prefill_then_decode_groups_split_across_steps, [] {
        let mut scheduler = Scheduler::new(SchedulerConfig::default());
        scheduler.submit(request(1, vec![1, 2, 3], 4));
        scheduler.submit(request(2, vec![4, 5], 4));

        let first = scheduler.schedule(&kv_pool(8));
        assert_eq!(first.prefill.len(), 2);
        assert_eq!(first.decode.len(), 0);

        let second = scheduler.schedule(&kv_pool(8));
        assert_eq!(second.prefill.len(), 0);
        assert_eq!(second.decode.len(), 2);
    });

    crate::rstest!(max_batch_cap_leaves_rest_waiting, [] {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch: 1,
            token_budget: 8192,
            policy: SchedulePolicy::Fcfs,
        });
        scheduler.submit(request(1, vec![1, 2], 4));
        scheduler.submit(request(2, vec![3, 4], 4));

        let batch = scheduler.schedule(&kv_pool(8));
        assert_eq!(batch.prefill.len(), 1);
        assert_eq!(scheduler.status()["waiting"], 1);
    });

    crate::rstest!(token_budget_admits_only_fitting_prompt, [] {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch: 32,
            token_budget: 2,
            policy: SchedulePolicy::Fcfs,
        });
        scheduler.submit(request(1, vec![1, 2], 4));
        scheduler.submit(request(2, vec![3, 4, 5], 4));

        let batch = scheduler.schedule(&kv_pool(8));
        assert_eq!(batch.prefill.len(), 1);
        assert_eq!(scheduler.status()["waiting"], 1);
    });

    crate::rstest!(finished_request_handed_to_finished_list, [] {
        let mut scheduler = Scheduler::new(SchedulerConfig::default());
        // max_new = 0：请求入队即达到完成条件。
        scheduler.submit(request(1, vec![1], 0));
        let _ = scheduler.schedule(&kv_pool(8));

        let finished = scheduler.take_finished();
        assert_eq!(finished.len(), 1);
        assert_eq!(finished[0].id, 1);
        assert_eq!(finished[0].state, RequestState::Finished);
    });

    crate::rstest!(cache_aware_policy_orders_by_prefix_length, [] {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch: 32,
            token_budget: 8192,
            policy: SchedulePolicy::CacheAwareLongestPrefix,
        });
        let mut short = request(1, vec![1, 2], 4);
        short.prefix_match_len = 1;
        let mut long = request(2, vec![3, 4], 4);
        long.prefix_match_len = 7;
        scheduler.submit(short);
        scheduler.submit(long);

        let batch = scheduler.schedule(&kv_pool(8));
        assert_eq!(batch.prefill, vec![2, 1]);
    });

    crate::rstest!(priority_policy_orders_by_priority_desc, [] {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch: 32,
            token_budget: 8192,
            policy: SchedulePolicy::Priority,
        });
        let mut low = request(1, vec![1], 4);
        low.priority = 0.2;
        let mut high = request(2, vec![2], 4);
        high.priority = 0.9;
        scheduler.submit(low);
        scheduler.submit(high);

        let batch = scheduler.schedule(&kv_pool(8));
        assert_eq!(batch.prefill, vec![2, 1]);
    });

    crate::rstest!(kv_exhausted_leaves_request_waiting, [] {
        let mut scheduler = Scheduler::new(SchedulerConfig::default());
        scheduler.submit(request(1, vec![1, 2], 4));

        // KV 池无空闲块：预算通过但缓存不可用，请求留在 waiting，不强行 admitted。
        let batch = scheduler.schedule(&kv_pool(0));
        assert!(batch.prefill.is_empty());
        assert_eq!(scheduler.status()["waiting"], 1);
    });

    crate::rstest!(get_mut_locates_submitted_request, [] {
        let mut scheduler = Scheduler::new(SchedulerConfig::default());
        scheduler.submit(request(1, vec![1], 4));

        let found = scheduler.get_mut(1).expect("submitted request located");
        assert_eq!(found.id, 1);
        found.priority = 0.7;
        assert!(scheduler.get_mut(99).is_none());
    });

    crate::rstest!(finished_running_request_handed_to_finished_list, [] {
        let mut scheduler = Scheduler::new(SchedulerConfig::default());
        scheduler.submit(request(1, vec![1], 1));

        let first = scheduler.schedule(&kv_pool(8));
        assert_eq!(first.prefill, vec![1]);

        // 续算补齐到 max_new：第二步调度判定完成，从 running 移入 finished。
        scheduler
            .get_mut(1)
            .expect("running request")
            .append_token(7);
        let second = scheduler.schedule(&kv_pool(8));
        assert!(!second.decode.contains(&1));

        let finished = scheduler.take_finished();
        assert_eq!(finished.len(), 1);
        assert_eq!(finished[0].id, 1);
        assert_eq!(finished[0].state, RequestState::Finished);
    });

    crate::rstest!(status_reports_waiting_running_finished_counts, [] {
        let mut scheduler = Scheduler::new(SchedulerConfig::default());
        scheduler.submit(request(1, vec![1], 4));
        scheduler.submit(request(2, vec![2], 4));
        assert_eq!(scheduler.status()["waiting"], 2);

        let _ = scheduler.schedule(&kv_pool(8));
        assert_eq!(scheduler.status()["waiting"], 0);
        assert_eq!(scheduler.status()["running"], 2);
        assert_eq!(scheduler.status()["finished"], 0);
    });
}
