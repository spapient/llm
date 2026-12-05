//! 引擎装配体：组合调度器、分页 KV、模型、采样器与分词器，驱动单步前向回路。
//!
//! 端口只依赖各子模块抽象（[`Model`] / [`Sampler`] / [`Tokenizer`]），不接触后端装配；
//! 请求接入 → 调度 → 分配 KV → 模型前向 → 采样 → 解码 → 回收结束请求，一步一回 [step](Engine::step)。
//! 对外服务端口与线帧 DTO 属上层传输件（`cli::transport`），本层只保留纯引擎闭环。

use crate::context::Context;
use crate::engine::model::{AssembledModel, Model};
use crate::engine::paged_kv::{PagedKvConfig, PagedKvManager};
use crate::engine::request::Request;
use crate::engine::sampler::{sampler_for, Sampler, SamplingConfig};
use crate::engine::scheduler::{Scheduler, SchedulerConfig};
use crate::engine::tokenizer::{Tokenizer, TokenizerConfig};
use crate::nn::{
    assemble, builtin_registry, load_shipped_model_arch, reference_bag, stack_spec, NnArchive,
};
use crate::pipeline::assemble_dispatcher;
use crate::profile::{EngineConfig, ProfileConfig};
use crate::std::error::{FrameError, Result};
use crate::weight::{config, WeightBag};

/// 权重来源实证：装配期实际走了哪条装载轨，供 `/health` 与调用方区分「真实 checkpoint」与
/// 「全 1.0 参考占位袋」——占位袋只用于连通性自检，不再静默冒充已装载权重。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightProvenance {
    /// 未登记来源：物化全 1.0 参考占位袋。
    Reference,
    /// 本地整包权重档案。
    File,
    /// 本地多分片索引。
    Shard,
    /// 远程整包（Range 惰性）。
    Remote,
    /// 远程多分片表。
    RemoteShards,
}

impl WeightProvenance {
    /// 线格式标签（健康检查与日志共用同一词表）。
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::File => "file",
            Self::Shard => "shard",
            Self::Remote => "remote",
            Self::RemoteShards => "remote_shards",
        }
    }
}

/// 单步输出：新 token + 文本片段 + 是否结束。
#[derive(Clone, Debug)]
pub struct EngineOutput {
    pub request_id: u64,
    pub token: u32,
    pub text: String,
    pub finished: bool,
}

pub struct Engine {
    config: EngineConfig,
    scheduler: Scheduler,
    kv: PagedKvManager,
    model: Box<dyn Model>,
    sampler: Box<dyn Sampler>,
    tokenizer: Box<dyn Tokenizer>,
    weights: WeightProvenance,
    next_id: u64,
}

impl Engine {
    pub fn new(
        config: EngineConfig,
        kv: PagedKvManager,
        model: Box<dyn Model>,
        tokenizer: Box<dyn Tokenizer>,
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
            model,
            sampler: sampler_for(&SamplingConfig::default()),
            tokenizer,
            weights: WeightProvenance::Reference,
            next_id: 1,
        }
    }

    /// 登记本引擎的权重来源实证（装配门面调用）；手工构造默认参考占位袋。
    #[must_use]
    pub fn with_weight_provenance(mut self, weights: WeightProvenance) -> Self {
        self.weights = weights;
        self
    }

    /// 本引擎权重来源实证；未走装载门面的手工构造一律为 [`WeightProvenance::Reference`]。
    #[must_use]
    pub fn weight_provenance(&self) -> WeightProvenance {
        self.weights
    }

    /// 便捷构造：按引擎预算推导 KV 块数（真实实现先 profiling forward 再定块数）。
    /// 预算由上层画像档案装配后传入，不在骨架内回退硬编码默认值。
    #[allow(clippy::too_many_arguments)]
    pub fn with_default_kv(
        config: EngineConfig,
        model: Box<dyn Model>,
        tokenizer: Box<dyn Tokenizer>,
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
            model,
            tokenizer,
        ))
    }

    /// L2 装配门面：画像 → 调度器 / 上下文 → 档案超参 → 参考袋 → 模型 / 分词器 → KV 块表引擎。
    ///
    /// 后端内核登记与设备档由画像装配注入（[`assemble_dispatcher`] / [`Context::from_profile`]）；
    /// 参考袋为全 1.0 连通性占位（`weight_provenance` 记 `Reference`），真实权重经档案
    /// `[source]` 段或 [`assemble_engine_with_source`](Self::assemble_engine_with_source) 注入。
    /// KV 块表只做配额计费（本 MIMO 栈
    /// 不持有 Transformer 式 KV 张量缓存），头数 / 槽宽由模型架构的 SSM 状态几何回填
    /// （[`MambaArch::kv_geometry`](crate::nn::MambaArch::kv_geometry)），层数取栈超参；手写蓝图
    /// 条目轨的词表对账口径待该轨启用后再补，本门面覆盖档案生成轨。
    pub fn assemble_engine(profile: &ProfileConfig) -> Result<Self> {
        Self::assemble_engine_with_source(profile, config::weight_source())
    }

    /// 同 [`assemble_engine`](Self::assemble_engine)，但权重来源由调用方显式注入而非读档案：
    /// 便于真实 checkpoint 的端到端对拍与外部装载方接管；`None` 即参考占位袋。
    pub fn assemble_engine_with_source(
        profile: &ProfileConfig,
        source: Option<config::WeightSource>,
    ) -> Result<Self> {
        let runner = assemble_dispatcher(profile);
        let ctx = Context::from_profile(profile);

        let arch = load_shipped_model_arch()?.ok_or_else(|| {
            FrameError::InvalidState("engine: shipped model arch section missing".into())
        })?;
        let spec = stack_spec(&arch);
        let archive = NnArchive {
            layers: vec![spec.clone()],
            families: vec![],
        };
        let (bag, weights) = Self::load_bag(&archive, source)?;
        let registry = builtin_registry();
        let root = assemble(&registry, &spec, &bag)?;
        let model = AssembledModel::new(root, runner, ctx);

        let tokenizer_config = TokenizerConfig::load_shipped()?;
        tokenizer_config.reconcile_vocab(arch.vocab)?;
        let tokenizer = tokenizer_config.build()?;

        let (num_kv_heads, head_dim) = arch.kv_geometry();
        Self::with_default_kv(
            profile.engine,
            Box::new(model),
            Box::new(tokenizer),
            crate::dtype::DType::F32,
            num_kv_heads,
            head_dim,
            arch.layers,
        )
        .map(|engine| engine.with_weight_provenance(weights))
    }

    /// 装配期取权重袋：档案登记来源时走对应 format 装载门面；未登记物化全 1.0 参考占位袋。
    ///
    /// 条目名与蓝图参数树的对账由装配器 [`assemble`] 按袋内清单执行；来源装载失败直接上抛，
    /// 不回退占位袋掩盖缺件 / 格式错。
    fn load_bag(
        archive: &NnArchive,
        source: Option<config::WeightSource>,
    ) -> Result<(WeightBag, WeightProvenance)> {
        use config::WeightSource as Source;
        let loaded: Result<(WeightBag, WeightProvenance)> = match source {
            Some(Source::File(path)) => Ok((
                Self::decorate(crate::format::read_file(&path)?)?,
                WeightProvenance::File,
            )),
            Some(Source::Shard(index)) => Ok((
                Self::decorate(crate::format::read_shard_pack(&index)?)?,
                WeightProvenance::Shard,
            )),
            Some(Source::Remote(url)) => Ok((
                Self::decorate(crate::format::read_lazy_remote(&url)?)?,
                WeightProvenance::Remote,
            )),
            Some(Source::RemoteShards(shards)) => Ok((
                Self::decorate(crate::format::read_lazy_remote_shards(&shards)?)?,
                WeightProvenance::RemoteShards,
            )),
            None => Ok((reference_bag(archive)?, WeightProvenance::Reference)),
        };
        let (bag, provenance) = loaded?;
        // 远程惰性袋在装配前物化为主机权重：参考内核要求主机可读，设备轨上传亦以主机字节为源。
        let mut bag = bag;
        if matches!(
            provenance,
            WeightProvenance::Remote | WeightProvenance::RemoteShards
        ) {
            bag.materialize_all()?;
        }
        Ok((bag, provenance))
    }

    /// 真实装载袋先套命名过滤 / 改名，再套适配链（转置 / 列切片），落到仓内蓝图路径与形状口径。
    /// 参考占位袋已是蓝图口径，不经此映射；映射后的缺条目 / 形状不符仍由装配器对账上抛。
    fn decorate(bag: WeightBag) -> Result<WeightBag> {
        let named = config::naming_config().apply(&bag)?;
        config::adapter_config().apply(&named)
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

    /// 执行一步：调度 → 分配 KV → 模型前向 → 采样 → 解码 → 回收结束请求。
    pub fn step(&mut self) -> Result<Vec<EngineOutput>> {
        let batch = self.scheduler.schedule(&self.kv);
        self.alloc_prefill(&batch.prefill)?;

        // 本步活跃请求 = prefill ∪ decode；先快照序列与采样配置，避免在持有调度器
        // 可变借用期间跨模型 / 采样器 / 分词器调用，借用边界清晰、无别名泄漏。
        let active: Vec<u64> = batch
            .prefill
            .iter()
            .copied()
            .chain(batch.decode.iter().copied())
            .collect();
        let vocab = self.tokenizer.vocab_size();
        let mut outputs = Vec::with_capacity(active.len());

        for id in active {
            let Some(req) = self.scheduler.get_mut(id) else {
                continue;
            };
            let ids: Vec<u32> = req
                .prompt
                .iter()
                .chain(req.output.iter())
                .copied()
                .collect();
            let sampling = req.sampling.clone();

            let logits = self.model.forward(&ids, vocab)?;
            let token = self.sampler.sample(&logits, &sampling)?;
            let text = self.tokenizer.decode(std::slice::from_ref(&token))?;
            let eos = self.tokenizer.eos_token() == Some(token);

            let finished = if let Some(req) = self.scheduler.get_mut(id) {
                req.append_token(token);
                req.is_finished() || eos
            } else {
                eos
            };
            outputs.push(EngineOutput {
                request_id: id,
                token,
                text,
                finished,
            });
        }

        self.recycle_finished();
        Ok(outputs)
    }

    /// prefill 阶段按 prompt 长度分配 KV 块。
    fn alloc_prefill(&mut self, prefill: &[u64]) -> Result<()> {
        for &id in prefill {
            if let Some(req) = self.scheduler.get_mut(id) {
                self.kv.alloc(id, req.prompt.len())?;
            }
        }
        Ok(())
    }

    /// 回收调度器判定结束的请求块。
    fn recycle_finished(&mut self) {
        for finished in self.scheduler.take_finished() {
            self.kv.free(finished.id);
        }
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }
}
#[cfg(test)]
mod tests {
    /// 测试 KV 管理器夹具：块 4、8 块、单层单头 dim1 f32——六处样本同构收敛。
    fn fixture_kv() -> PagedKvManager {
        PagedKvManager::new(PagedKvConfig {
            block_size: 4,
            num_blocks: 8,
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 1,
            dtype: DType::F32,
        })
    }
    /// 默认桩分词器：16 词表、无 eos。
    fn stub_tokenizer() -> Box<StubTokenizer> {
        Box::new(StubTokenizer {
            vocab: 16,
            eos: None,
        })
    }

    /// 测试引擎装配：默认配置 + 夹具 KV + 传入模型/分词器。
    fn engine_with(model: Box<dyn Model>, tokenizer: Box<dyn Tokenizer>) -> Engine {
        Engine::new(EngineConfig::default(), fixture_kv(), model, tokenizer)
    }

    use super::*;
    use crate::dtype::DType;
    use crate::engine::model::Model;
    use crate::engine::paged_kv::{PagedKvConfig, PagedKvManager};
    use crate::engine::tokenizer::{Tokenizer, TokenizerConfig};
    use crate::identity::DeviceId;
    use crate::shape::Shape;
    use crate::storage::Storage;
    use crate::tensor::TensorView;

    /// 测试分词器：字符映射到词表下标；解码仅回显 token id。
    struct StubTokenizer {
        vocab: usize,
        eos: Option<u32>,
    }

    impl Tokenizer for StubTokenizer {
        fn encode(&self, text: &str) -> Result<Vec<u32>> {
            Ok(text.chars().map(|c| c as u32 % self.vocab as u32).collect())
        }

        fn decode(&self, tokens: &[u32]) -> Result<String> {
            Ok(tokens
                .iter()
                .map(|t| t.to_string())
                .collect::<Vec<_>>()
                .join(","))
        }

        fn vocab_size(&self) -> usize {
            self.vocab
        }

        fn eos_token(&self) -> Option<u32> {
            self.eos
        }
    }

    /// 确定性占位模型：恒定把指定 token 的 logits 置最高，供贪心抽出固定序列。
    struct FixedModel {
        pick: u32,
    }

    impl Model for FixedModel {
        fn forward(&self, _ids: &[u32], vocab: usize) -> Result<TensorView> {
            let mut logits = vec![-1.0f32; vocab];
            let pick = self.pick as usize % vocab;
            logits[pick] = 1.0;
            let storage = Storage::from_host_f32(logits, DeviceId::cpu());
            TensorView::contiguous(storage, Shape::new(&[vocab]))
        }
    }

    /// 必失败模型：前向回错，验证引擎 step 把模型错误透传上抛，不吞成空输出。
    struct FailModel;

    impl Model for FailModel {
        fn forward(&self, _ids: &[u32], _vocab: usize) -> Result<TensorView> {
            Err(FrameError::InvalidState("boom".into()))
        }
    }

    /// 必失败分词器：编码回错，验证 submit 把分词错误透传上抛。
    struct FailTokenizer;

    impl Tokenizer for FailTokenizer {
        fn encode(&self, _text: &str) -> Result<Vec<u32>> {
            Err(FrameError::InvalidState("encode boom".into()))
        }

        fn decode(&self, _tokens: &[u32]) -> Result<String> {
            Ok(String::new())
        }

        fn vocab_size(&self) -> usize {
            16
        }

        fn eos_token(&self) -> Option<u32> {
            None
        }
    }

    fn test_engine() -> Engine {
        engine_with(Box::new(FixedModel { pick: 1 }), stub_tokenizer())
    }

    crate::rstest!(engine_assemble_kv_geometry_follows_model_arch, [] {
        // KV 块表几何由模型架构回填（头数 = nheads、槽宽 = headdim·d_state），不再占位 1：
        // 空闲块数 = 预算 / 架构几何下的单块字节。
        let profile = ProfileConfig::load_shipped().expect("profile");
        let arch = load_shipped_model_arch()
            .expect("arch")
            .expect("shipped arch");
        let engine = Engine::assemble_engine(&profile).expect("assemble engine");
        let (heads, head_dim) = arch.kv_geometry();
        assert_eq!((heads, head_dim), (arch.nheads(), arch.headdim * arch.d_state));
        let block = PagedKvConfig {
            block_size: profile.engine.block_size,
            num_blocks: 0,
            num_layers: arch.layers,
            num_kv_heads: heads,
            head_dim,
            dtype: DType::F32,
        }
        .block_bytes()
        .expect("block bytes") as u64;
        let total = profile
            .engine
            .memory_bytes
            .unwrap_or(Engine::HOST_PLACEHOLDER_BYTES);
        let usable = (total as f64 * f64::from(profile.engine.gpu_memory_utilization)) as u64;
        assert_eq!(engine.kv.available() as u64, (usable / block).max(1));
    });

    /// R116 真实 checkpoint 夹具：以蓝图参考袋的形状为骨架，逐条目写确定性非常量权重
    ///（值随条目与元素下标变化），区别于全 1.0 占位袋。
    fn checkpoint_bag(archive: &NnArchive) -> WeightBag {
        let reference = reference_bag(archive).expect("reference bag");
        let mut bag = WeightBag::new(crate::weight::FormatKind::L2m);
        for (slot, (name, entry)) in reference.entries().enumerate() {
            let dims = entry.tensor.shape().dims().to_vec();
            let count = entry.tensor.numel_checked().expect("numel");
            let values: Vec<f32> = (0..count)
                .map(|i| ((i * 31 + slot * 17) % 101) as f32 * 0.02 - 1.0)
                .collect();
            bag.insert(
                name.clone(),
                crate::weight::WeightEntry::new(crate::test::fixture_f32(&dims, &values)),
            )
            .expect("insert entry");
        }
        bag
    }

    /// 逐条目物化字节对账：名称集一致且每条内容一致（惰性条目经 `materialized` 物化）。
    fn assert_bag_eq(expected: &WeightBag, actual: &WeightBag) {
        let names: Vec<String> = expected.names().cloned().collect();
        assert_eq!(expected.entry_count(), actual.entry_count(), "entry count");
        let mut expected = expected.clone();
        let mut actual = actual.clone();
        for name in names {
            let want = expected.materialized(&name).expect("expected bytes");
            let got = actual.materialized(&name).expect("actual bytes");
            assert_eq!(want.as_ref(), got.as_ref(), "entry {name}");
        }
    }

    /// CPU native 参考轨前向：同一档案 + 权重袋直接装配，给出端到端对拍的期望 logits。
    fn host_logits(archive: &NnArchive, bag: &WeightBag, ids: &[u32], vocab: usize) -> Vec<f32> {
        let model = AssembledModel::host_reference_archive(archive, bag).expect("assemble");
        let logits = model.forward(ids, vocab).expect("forward");
        crate::test::read_f32(&logits)
    }

    crate::rstest!(engine_placeholder_bag_is_explicitly_labelled, [] {
        // 无来源时仍允许参考占位袋（连通性自检），但来源实证必须显式标记为 reference。
        let profile = ProfileConfig::load_shipped().expect("profile");
        let engine = Engine::assemble_engine(&profile).expect("assemble engine");
        assert_eq!(engine.weight_provenance(), WeightProvenance::Reference);
        assert_eq!(engine.weight_provenance().as_str(), "reference");
    });

    crate::rstest!(engine_real_checkpoint_all_sources_end_to_end, [] {
        use crate::weight::config::WeightSource;
        let profile = ProfileConfig::load_shipped().expect("profile");
        let arch = load_shipped_model_arch()
            .expect("arch")
            .expect("shipped arch");
        let archive = NnArchive {
            layers: vec![stack_spec(&arch)],
            families: vec![],
        };
        let expected = checkpoint_bag(&archive);
        let ids = [1u32, 3, 2];
        let want = host_logits(&archive, &expected, &ids, arch.vocab);
        let placeholder = host_logits(
            &archive,
            &reference_bag(&archive).expect("reference bag"),
            &ids,
            arch.vocab,
        );
        assert_ne!(want, placeholder, "确定性权重须改变 logits，否则对拍无判别力");

        // 单文件 checkpoint：仓内 L2m 写器落盘，再经 file / shard / remote / remote_shards 四源读回。
        let dir = std::env::temp_dir().join(format!("llm-r116-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let single = dir.join("checkpoint.l2mf");
        crate::format::write_file(crate::weight::FormatKind::L2m, &expected, &single)
            .expect("write checkpoint");
        let single_bytes = std::fs::read(&single).expect("read checkpoint");

        // 两源分片：按条目名散列奇偶拆两袋，索引 weight_map 指回各自分片。
        let mut parts = [
            WeightBag::new(crate::weight::FormatKind::L2m),
            WeightBag::new(crate::weight::FormatKind::L2m),
        ];
        let mut weight_map = String::new();
        for (slot, (name, entry)) in expected.entries().enumerate() {
            let file = if slot % 2 == 0 { "part-a.l2mf" } else { "part-b.l2mf" };
            parts[slot % 2].insert(name.clone(), entry.clone()).expect("insert part");
            weight_map.push_str(&format!(r#","{}":"{}""#, name, file));
        }
        let mut part_bytes = Vec::new();
        for (part, file) in parts.iter().zip(["part-a.l2mf", "part-b.l2mf"]) {
            let path = dir.join(file);
            crate::format::write_file(crate::weight::FormatKind::L2m, part, &path)
                .expect("write part");
            part_bytes.push(std::fs::read(&path).expect("read part"));
        }
        let index = dir.join("model.index.json");
        std::fs::write(
            &index,
            format!(r#"{{"weight_map":{{{}}}}}"#, weight_map.trim_start_matches(',')),
        )
        .expect("write index");

        let remote_port = crate::format::tests::spawn_segment_server(single_bytes.clone());
        // remote_shards 语义 = 同一逻辑档案的字典序字节区间拼接（RemoteShardSet），
        // 不是 HF 式独立分片文件；故按单文件字节对半切两段各起一台回环服务器。
        let split = single_bytes.len() / 2;
        let total = single_bytes.len();
        let span_ports = [
            crate::format::tests::spawn_segment_server(single_bytes[..split].to_vec()),
            crate::format::tests::spawn_segment_server(single_bytes[split..].to_vec()),
        ];
        let remote_shards = vec![
            crate::std::remote::RemoteShardSource {
                url: format!("http://127.0.0.1:{}/part-a.l2mf", span_ports[0]),
                start: 0,
                end: split,
            },
            crate::std::remote::RemoteShardSource {
                url: format!("http://127.0.0.1:{}/part-b.l2mf", span_ports[1]),
                start: split,
                end: total,
            },
        ];
        let cases = [
            (WeightSource::File(single), WeightProvenance::File),
            (WeightSource::Shard(index), WeightProvenance::Shard),
            (
                WeightSource::Remote(format!("http://127.0.0.1:{remote_port}/checkpoint.l2mf")),
                WeightProvenance::Remote,
            ),
            (
                WeightSource::RemoteShards(remote_shards),
                WeightProvenance::RemoteShards,
            ),
        ];
        for (source, provenance) in cases {
            let (bag, tag) = Engine::load_bag(&archive, Some(source.clone())).expect("load bag");
            assert_eq!(tag, provenance);
            assert_bag_eq(&expected, &bag);
            // 回环服务器串行持有一条 keep-alive 连接：先释放袋内远程读取器再装配第二份。
            drop(bag);
            let engine = Engine::assemble_engine_with_source(&profile, Some(source))
                .expect("assemble with real checkpoint");
            assert_eq!(engine.weight_provenance(), provenance);
            let got = crate::test::read_f32(
                &engine.model.forward(&ids, arch.vocab).expect("forward"),
            );
            assert_eq!(got, want, "source {provenance:?} logits");
        }
    });

    crate::rstest!(engine_assemble_engine_wires_reference_stack, [] {
        let profile = ProfileConfig::load_shipped().expect("profile");
        let mut engine = Engine::assemble_engine(&profile).expect("assemble engine");
        let sampling = SamplingConfig {
            max_new_tokens: 1,
            ..SamplingConfig::default()
        };
        let id = engine.submit("the dog", sampling).expect("submit");
        let out = engine.step().expect("step");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].request_id, id);
    });

    crate::rstest!(engine_loop_prefill_decode_finish_and_recycle, [] {
        let mut engine = test_engine();
        let sampling = SamplingConfig {
            max_new_tokens: 3,
            ..SamplingConfig::default()
        };
        let id = engine.submit("abc", sampling).expect("submit");

        // 第一步 prefill：产出首个 token，未达上限不结束。
        let first = engine.step().expect("step prefill");
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].request_id, id);
        assert_eq!(first[0].token, 1);
        assert!(!first[0].finished);

        // 中间两步 decode：贪心恒定抽同一 token。
        let second = engine.step().expect("step decode");
        assert_eq!(second[0].token, 1);
        let third = engine.step().expect("step decode");
        assert_eq!(third[0].token, 1);
        assert!(third[0].finished, "达到 max_new_tokens 即结束");

        // 结束请求被调度器回收，下一步批次为空、不再产出。
        let recycled = engine.step().expect("step recycle");
        assert!(recycled.is_empty());
    });

    crate::rstest!(engine_loop_stops_at_eos_token, [] {
        let mut engine = engine_with(
            Box::new(FixedModel { pick: 7 }),
            Box::new(StubTokenizer {
                vocab: 16,
                eos: Some(7),
            }),
        );
        let sampling = SamplingConfig {
            max_new_tokens: 8,
            ..SamplingConfig::default()
        };
        let _ = engine.submit("x", sampling).expect("submit");

        let out = engine.step().expect("step");
        assert_eq!(out[0].token, 7);
        assert!(out[0].finished, "命中 eos 即结束，不等上限");
    });

    crate::rstest!(engine_accepts_lookup_tokenizer_round_trip, [] {
        let tokenizer = TokenizerConfig {
            pieces: vec!["<unk>".into(), "the".into(), "dog".into(), "<eos>".into()],
            eos: Some(3),
            unk: Some(0),
        }
        .build()
        .expect("tokenizer");
        let mut engine = engine_with(Box::new(FixedModel { pick: 1 }), Box::new(tokenizer));
        let sampling = SamplingConfig {
            max_new_tokens: 1,
            ..SamplingConfig::default()
        };
        let _ = engine.submit("the dog", sampling).expect("submit");

        let out = engine.step().expect("step");
        assert_eq!(out[0].token, 1);
        assert_eq!(out[0].text, "the", "输出片段经真实分词器解码");
    });

    crate::rstest!(submit_assigns_increasing_request_ids, [] {
        let mut engine = test_engine();
        let sampling = SamplingConfig::default();
        let first = engine.submit("a", sampling.clone()).expect("submit 1");
        let second = engine.submit("b", sampling).expect("submit 2");
        assert_eq!(first, 1);
        assert_eq!(second, 2);
    });

    crate::rstest!(config_accessor_returns_engine_budget, [] {
        let config = EngineConfig {
            max_batch_size: 7,
            ..EngineConfig::default()
        };
        let engine = Engine::new(
            config,
            fixture_kv(),
            Box::new(FixedModel { pick: 0 }),
            stub_tokenizer(),
        );
        assert_eq!(engine.config().max_batch_size, 7);
    });

    crate::rstest!(with_default_kv_builds_nonempty_pool, [] {
        let engine = Engine::with_default_kv(
            EngineConfig::default(),
            Box::new(FixedModel { pick: 0 }),
            stub_tokenizer(),
            DType::F32,
            1,
            1,
            1,
        )
        .expect("default kv engine");
        // 预算推导至少保留一块；占位总显存 + 利用率换算不在骨架期硬编码具体块数。
        assert!(engine.config().token_budget > 0);
    });

    crate::rstest!(with_default_kv_rejects_zero_block_bytes, [] {
        let result = Engine::with_default_kv(
            EngineConfig::default(),
            Box::new(FixedModel { pick: 0 }),
            stub_tokenizer(),
            DType::F32,
            1,
            0, // head_dim = 0 → 单块字节为 0，拒绝推导
            1,
        );
        assert!(result.is_err());
    });

    crate::rstest!(step_propagates_model_forward_error, [] {
        let mut engine = engine_with(Box::new(FailModel), stub_tokenizer());
        engine
            .submit("x", SamplingConfig::default())
            .expect("submit");
        assert!(engine.step().is_err());
    });

    crate::rstest!(submit_propagates_tokenizer_encode_error, [] {
        let kv = fixture_kv();
        let mut engine = Engine::new(
            EngineConfig::default(),
            kv,
            Box::new(FixedModel { pick: 0 }),
            Box::new(FailTokenizer),
        );
        assert!(engine.submit("x", SamplingConfig::default()).is_err());
    });

    crate::rstest!(output_text_decodes_sampled_token, [] {
        let mut engine = test_engine();
        engine
            .submit("abc", SamplingConfig::default())
            .expect("submit");
        let out = engine.step().expect("step");
        // 桩分词器把 token id 回显为十进制串。
        assert_eq!(out[0].text, "1");
    });
}
