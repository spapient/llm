//! 推理引擎：请求接入 → 调度 → 分页 KV → 流水执行 → 采样 → 输出。
//!
//! 组件对照 vLLM anatomy：请求处理器（tokenizer）、调度器（waiting/running 队列与策略）、
//! KV 缓存管理器（块池、块表、引用计数）、模型执行器（`DevicePipeline`）、
//! 输出处理器（sampler 与 detokenize）。

pub mod paged_kv;
pub mod request;
pub mod sampler;
pub mod scheduler;
pub mod tokenizer;

use crate::engine::paged_kv::{PagedKvConfig, PagedKvManager};
use crate::engine::request::Request;
use crate::engine::sampler::{sampler_for, Sampler, SamplingConfig};
use crate::engine::scheduler::{Scheduler, SchedulerConfig};
use crate::engine::tokenizer::Tokenizer;
use crate::pipeline::DevicePipeline;
use crate::profile::EngineConfig;
use crate::std::error::{FrameError, Result};
use crate::weight::WeightBag;

/// 单步输出：新 token + 文本片段 + 是否结束。
#[derive(Clone, Debug)]
pub struct EngineOutput {
    pub request_id: u64,
    pub token: u32,
    pub text: String,
    pub finished: bool,
}

#[allow(dead_code)]
pub struct Engine {
    config: EngineConfig,
    scheduler: Scheduler,
    kv: PagedKvManager,
    pipeline: DevicePipeline,
    sampler: Box<dyn Sampler>,
    tokenizer: Box<dyn Tokenizer>,
    weights: WeightBag,
    next_id: u64,
}

impl Engine {
    pub fn new(
        config: EngineConfig,
        kv: PagedKvManager,
        pipeline: DevicePipeline,
        tokenizer: Box<dyn Tokenizer>,
        weights: WeightBag,
    ) -> Self {
        let scheduler_config = SchedulerConfig {
            max_batch: config.max_batch_size,
            token_budget: config.token_budget,
            policy: crate::engine::scheduler::SchedulePolicy::CacheAwareLongestPrefix,
        };
        Self {
            config,
            scheduler: Scheduler::new(scheduler_config),
            kv,
            pipeline,
            sampler: sampler_for(&SamplingConfig::default()),
            tokenizer,
            weights,
            next_id: 1,
        }
    }

    /// 便捷构造：按引擎预算推导 KV 块数（真实实现先 profiling forward 再定块数）。
    /// 预算由上层画像档案装配后传入，不在骨架内回退硬编码默认值。
    #[allow(clippy::too_many_arguments)]
    pub fn with_default_kv(
        config: EngineConfig,
        pipeline: DevicePipeline,
        tokenizer: Box<dyn Tokenizer>,
        weights: WeightBag,
        kv_dtype: crate::dtype::DType,
        num_kv_heads: usize,
        head_dim: usize,
        num_layers: usize,
    ) -> Result<Self> {
        let blocks = Self::estimate_blocks(&config, num_kv_heads, head_dim, num_layers, kv_dtype)?;
        let kv_config = Self::kv_config(
            &config,
            num_kv_heads,
            head_dim,
            num_layers,
            kv_dtype,
            blocks,
        );
        Ok(Self::new(
            config,
            PagedKvManager::new(kv_config),
            pipeline,
            tokenizer,
            weights,
        ))
    }

    /// 主机占位总显存：档案未回填 `memory_bytes` 探测值时使用；实测探测留 P2。
    const HOST_PLACEHOLDER_BYTES: u64 = 1024 * 1024 * 1024;

    fn kv_config(
        config: &EngineConfig,
        heads: usize,
        head_dim: usize,
        layers: usize,
        dtype: crate::dtype::DType,
        num_blocks: usize,
    ) -> PagedKvConfig {
        PagedKvConfig {
            block_size: config.block_size,
            num_blocks,
            num_layers: layers,
            num_kv_heads: heads,
            head_dim,
            dtype,
        }
    }

    fn estimate_blocks(
        config: &EngineConfig,
        heads: usize,
        head_dim: usize,
        layers: usize,
        dtype: crate::dtype::DType,
    ) -> Result<usize> {
        let block_bytes =
            Self::kv_config(config, heads, head_dim, layers, dtype, 0).block_bytes()?;
        if block_bytes == 0 {
            return Err(FrameError::InvalidState(
                "paged kv block_bytes must be > 0".into(),
            ));
        }
        // 可用预算 = 探测总显存 × 利用率；权重 / 激活扣减留 P2 profiling 回填。
        let total = config.memory_bytes.unwrap_or(Self::HOST_PLACEHOLDER_BYTES);
        let usable = (total as f64 * config.gpu_memory_utilization as f64) as u64;
        Ok((usable / block_bytes as u64).max(1) as usize)
    }

    /// 接入文本请求，返回请求 id。
    pub fn submit(&mut self, prompt: &str, sampling: SamplingConfig) -> Result<u64> {
        let prompt_ids = self.tokenizer.encode(prompt)?;
        let id = self.next_id;
        self.next_id += 1;
        let req = Request::new(id, prompt_ids, sampling.max_new_tokens, sampling);
        self.scheduler.submit(req);
        Ok(id)
    }

    /// 加载 / 替换权重包。
    pub fn load_weights(&mut self, bag: WeightBag) {
        self.weights = bag;
    }

    /// 执行一步：调度 → 分配 KV → 前向 → 采样 → 回收结束请求。
    pub fn step(&mut self) -> Result<Vec<EngineOutput>> {
        let batch = self.scheduler.schedule(&self.kv);

        // prefill 阶段按 prompt 长度分配 KV 块。
        for &id in &batch.prefill {
            if let Some(req) = self.scheduler.get_mut(id) {
                self.kv.alloc(id, req.prompt.len())?;
            }
        }

        // 执行边界（P2）：logits = pipeline.forward(batch)；token = sampler.sample(logits)，
        // 解码文本经 tokenizer.decode 回填。骨架期不产真实 token，输出为空。
        let outputs = Vec::new();

        // 回收调度器判定结束的请求块。
        for finished in self.scheduler.take_finished() {
            self.kv.free(finished.id);
        }
        Ok(outputs)
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn weights(&self) -> &WeightBag {
        &self.weights
    }
}
