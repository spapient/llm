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
    pub all: Vec<u64>,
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
        // ① running 续算；已完成的移出（KV 由引擎释放）。
        let mut decode = Vec::new();
        let mut kept_running = Vec::new();
        for mut req in self.running.drain(..) {
            if req.is_finished() {
                req.state = RequestState::Finished;
                self.finished.push(req);
            } else {
                req.state = RequestState::Running;
                decode.push(req.id);
                kept_running.push(req);
            }
        }
        self.running = kept_running;

        // ② 候选 waiting 按策略排序。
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

        // ③ 预算约束：批大小 + 新 token 数。
        let mut prefill = Vec::new();
        let mut used_tokens = decode.len();
        let mut admitted = Vec::new();
        let mut remaining_waiting = Vec::new();

        for req in self.waiting.drain(..) {
            let fits_batch = (self.running.len() + prefill.len()) < self.config.max_batch;
            let fits_budget = used_tokens + req.prompt.len() <= self.config.token_budget;
            if fits_batch && fits_budget && kv.available() > 0 {
                used_tokens += req.prompt.len();
                prefill.push(req.id);
                admitted.push(req);
            } else {
                remaining_waiting.push(req);
            }
        }

        self.waiting = remaining_waiting;
        self.running.extend(admitted);

        let mut all = decode.clone();
        all.extend(prefill.iter().copied());
        Batch {
            prefill,
            decode,
            all,
        }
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
