//! 基准边界契约：bench / iai 两个 harness 共用的待测操作面与工作量口径，连同主机 CPU
//! 纯逻辑夹具。
//!
//! harness 经泛型 `B: Boundary` 装配报告，不为每个夹具各写一套实现；夹具一律落在主机
//! CPU 参考路径，不触设备侧句柄。

// 夹具由注册表 `boundary(..)` 经 `new()` / `from_spec(..)` 构造，无任何 `Default` 消费方；
// 为每个夹具补委托 `Default` 只会新增零调用 trait 样板，故豁免该 lint。
#![allow(clippy::new_without_default)]

/// 基准边界契约：待测操作 + 标签 + 归属区域 + 每轮工作量，与具体 harness（wall-clock / 确定性）解耦。
pub trait Boundary {
    /// 用例标签（报告行 / 归档记录定位用）。
    const LABEL: &'static str;

    /// 归属子系统区域（`shape` / `archive` / `dispatch` / `weight` / `kv` / `format`）。
    const AREA: &'static str;

    /// 跑一轮待测操作；可变接收者容纳有状态用例（如 KV 块分配 / 释放循环）。
    fn step(&mut self, iter: u64);

    /// 每轮搬运字节数；0 表示只报延迟，不推算吞吐。
    fn bytes_per_iter(&self) -> usize {
        0
    }

    /// 每轮完成的操作数（MAC/元素/次）；0 表示该边界不登记 ops 口径，不推算 ops/s。
    fn ops_per_iter(&self) -> u64 {
        0
    }
}

/// 对象安全的待测操作面：档案驱动入口按名取执行体后以 `dyn BoundaryOp` 持有。
///
/// [`Boundary`] 带关联常量（标签 / 区域）故非对象安全；本 trait 只暴露逐轮操作与
/// 工作量口径，由 blanket impl 自动覆盖全部 `Boundary` 实现，夹具无需二次实现。
pub trait BoundaryOp {
    /// 跑一轮待测操作。
    fn step(&mut self, iter: u64);
    /// 每轮搬运字节数。
    fn bytes_per_iter(&self) -> usize;
    /// 每轮完成的操作数。
    fn ops_per_iter(&self) -> u64;
}

impl<T: Boundary> BoundaryOp for T {
    fn step(&mut self, iter: u64) {
        Boundary::step(self, iter);
    }

    fn bytes_per_iter(&self) -> usize {
        Boundary::bytes_per_iter(self)
    }

    fn ops_per_iter(&self) -> u64 {
        Boundary::ops_per_iter(self)
    }
}

// ── 主机 CPU 纯逻辑夹具：std 叶子热路径，无后端句柄依赖 ──────────────────────

use std::collections::HashMap;
use std::hint::black_box;

use crate::gate::CaseSpec;
use llm::context::Context;
use llm::device::framework::Framework;
use llm::dtype::DType;
use llm::engine::paged_kv::{PagedKvConfig, PagedKvManager};
use llm::engine::sampler::{Sampler, SamplingConfig, TopPSampler};
use llm::identity::DeviceId;
use llm::prof::operator::OpKind;
use llm::prof::parameter::{Parameter, ParameterSet};
use llm::reference::register_reference;
use llm::registry::Dispatcher;
use llm::shape::MemoryLayout;
use llm::std::rng::Rng;
use llm::tensor::TensorView;
use llm::train::{Optimizer, Sgd, SgdConfig};
use llm::weight::{FormatKind, WeightBag, WeightEntry};

/// 单轮输入字节规模（4 KiB）：保证 release 下单轮耗时可测，又不撑大采样预算。
const BENCH_BYTES: usize = 4096;

/// 确定性模式填充的输入缓冲；不依赖 PRNG，避免夹具自身采样干扰被测耗时。
fn fixture_bytes() -> Vec<u8> {
    (0..BENCH_BYTES).map(|i| (i % 251) as u8).collect()
}

/// CRC-32 流式吸收：每轮对 4 KiB 缓冲续算并取末态。
pub struct CrcAbsorb {
    bytes: Vec<u8>,
}

impl CrcAbsorb {
    pub fn new() -> Self {
        Self {
            bytes: fixture_bytes(),
        }
    }
}

impl Boundary for CrcAbsorb {
    const LABEL: &'static str = "std_crc32_absorb";
    const AREA: &'static str = "std";

    fn step(&mut self, _iter: u64) {
        let mut crc = llm::std::crc::Crc32::new();
        crc.update(&self.bytes);
        black_box(crc.finish());
    }

    fn bytes_per_iter(&self) -> usize {
        BENCH_BYTES
    }

    fn ops_per_iter(&self) -> u64 {
        BENCH_BYTES as u64
    }
}

/// SHA-256 一次性摘要：每轮对 4 KiB 缓冲产出定长摘要。
pub struct Sha256Digest {
    bytes: Vec<u8>,
}

impl Sha256Digest {
    pub fn new() -> Self {
        Self {
            bytes: fixture_bytes(),
        }
    }
}

impl Boundary for Sha256Digest {
    const LABEL: &'static str = "std_sha256_digest";
    const AREA: &'static str = "std";

    fn step(&mut self, _iter: u64) {
        black_box(llm::std::sha2::digest(&self.bytes));
    }

    fn bytes_per_iter(&self) -> usize {
        BENCH_BYTES
    }

    fn ops_per_iter(&self) -> u64 {
        BENCH_BYTES as u64
    }
}

/// 确定性 PRNG 采样：每轮抽取 16 个 64 位值并跨轮累加，防止序列被消除。
pub struct RngSample {
    rng: llm::std::rng::XorShift64,
    accum: u64,
}

impl RngSample {
    pub fn new() -> Self {
        Self {
            rng: llm::std::rng::XorShift64::new(24_301),
            accum: 0,
        }
    }
}

impl Boundary for RngSample {
    const LABEL: &'static str = "std_rng_sample";
    const AREA: &'static str = "std";

    fn step(&mut self, _iter: u64) {
        let mut acc = self.accum;
        for _ in 0..16 {
            acc = acc.wrapping_add(self.rng.next_u64());
        }
        self.accum = acc;
        black_box(acc);
    }

    fn ops_per_iter(&self) -> u64 {
        16
    }
}

/// JSON 编解码往返：固定小对象序列化后再解析，产物一并黑盒防消除。
pub struct JsonRoundtrip {
    value: llm::std::json::Json,
    encoded: String,
}

impl JsonRoundtrip {
    pub fn new() -> Self {
        let mut entries = HashMap::new();
        entries.insert(
            "name".to_owned(),
            llm::std::json::Json::Str("attention".to_owned()),
        );
        entries.insert("heads".to_owned(), llm::std::json::Json::Num(8.0));
        entries.insert("active".to_owned(), llm::std::json::Json::Bool(true));
        entries.insert("scale".to_owned(), llm::std::json::Json::Num(0.125));
        let value = llm::std::json::Json::Obj(entries);
        let encoded = llm::std::json::encode(&value);
        Self { value, encoded }
    }
}

impl Boundary for JsonRoundtrip {
    const LABEL: &'static str = "std_json_roundtrip";
    const AREA: &'static str = "std";

    fn step(&mut self, _iter: u64) {
        let text = llm::std::json::encode(&self.value);
        let parsed = llm::std::json::parse(&text);
        black_box((text, parsed.is_ok()));
    }

    fn bytes_per_iter(&self) -> usize {
        self.encoded.len()
    }

    fn ops_per_iter(&self) -> u64 {
        1
    }
}

/// 形状几何算术：numel 乘积、行主序步长、坐标偏移与轴置换链；纯 CPU 几何值，不持张量句柄。
pub struct ShapeArithmetic {
    shape: llm::shape::Shape,
    coord: Vec<usize>,
    ops: Option<u64>,
}

impl ShapeArithmetic {
    pub fn new() -> Self {
        Self::from_spec(None)
    }

    fn from_spec(spec: Option<&CaseSpec>) -> Self {
        Self {
            shape: llm::shape::Shape::new(&[4, 1024, 256]),
            coord: vec![1, 2, 3],
            ops: spec.and_then(|s| s.ops),
        }
    }
}

impl Boundary for ShapeArithmetic {
    const LABEL: &'static str = "shape_arithmetic";
    const AREA: &'static str = "shape";

    fn step(&mut self, _iter: u64) {
        let numel = self.shape.numel_checked().unwrap_or(0);
        let strides = llm::shape::Strides::row_major_checked(&self.shape);
        let offset = match strides.as_ref() {
            Ok(strides) => strides.offset_checked(&self.coord).unwrap_or(usize::MAX),
            Err(_) => usize::MAX,
        };
        let permuted = self.shape.permute(&[2, 0, 1]);
        black_box((numel, offset, permuted.is_ok()));
    }

    fn ops_per_iter(&self) -> u64 {
        self.ops.unwrap_or(1)
    }
}

/// 格式头识别：多段魔数头逐个探测；纯字节扫描，不触文件映射或存储句柄。
pub struct FormatDetect {
    heads: Vec<Vec<u8>>,
}

impl FormatDetect {
    pub fn new() -> Self {
        let mut heads = Vec::new();

        let mut gguf = vec![0u8; 16];
        gguf[0..4].copy_from_slice(b"GGUF");
        heads.push(gguf);

        let mut l2mf = vec![0u8; 16];
        l2mf[0..4].copy_from_slice(b"L2MF");
        heads.push(l2mf);

        let mut safetensors = vec![0u8; 10];
        safetensors[0..8].copy_from_slice(&2u64.to_le_bytes());
        safetensors[8] = b'{';
        safetensors[9] = b'}';
        heads.push(safetensors);

        heads.push(vec![0u8; 8]);

        Self { heads }
    }
}

impl Boundary for FormatDetect {
    const LABEL: &'static str = "format_detect";
    const AREA: &'static str = "format";

    fn step(&mut self, _iter: u64) {
        let mut matched = 0u64;
        for head in &self.heads {
            if llm::format::detect(head, None).is_ok() {
                matched += 1;
            }
        }
        black_box(matched);
    }

    fn ops_per_iter(&self) -> u64 {
        self.heads.len() as u64
    }
}

/// 算子档案解析：随仓 operators.toml 文本逐轮解析为算子集；纯 CPU 配置装载，不触设备。
pub struct ArchiveParse {
    text: String,
}

impl ArchiveParse {
    pub fn new() -> Self {
        Self {
            text: crate::unit::fixture_operators_text(),
        }
    }
}

impl Boundary for ArchiveParse {
    const LABEL: &'static str = "archive_parse";
    const AREA: &'static str = "archive";

    fn step(&mut self, _iter: u64) {
        let parsed = llm::profile::parse_operators(&self.text);
        let ops = parsed.as_ref().map(|set| set.ops.len()).unwrap_or(0);
        black_box((ops, parsed.is_ok()));
    }

    fn bytes_per_iter(&self) -> usize {
        self.text.len()
    }

    fn ops_per_iter(&self) -> u64 {
        1
    }
}

/// 权重分片：基准袋沿首维切两档；纯内存视图切分，不触设备侧句柄。
pub struct WeightShard {
    bag: WeightBag,
}

impl WeightShard {
    pub fn new() -> Self {
        Self::from_spec(None)
    }

    fn from_spec(spec: Option<&CaseSpec>) -> Self {
        let shape = spec
            .and_then(|s| s.shape.clone())
            .unwrap_or_else(|| vec![64, 64]);
        let bag = match crate::unit::fixture_view(&shape) {
            Ok(view) => {
                let mut bag = WeightBag::new(FormatKind::L2m);
                let _ = bag.insert("w", WeightEntry::new(view));
                bag
            }
            Err(_) => WeightBag::new(FormatKind::L2m),
        };
        Self { bag }
    }
}

impl Boundary for WeightShard {
    const LABEL: &'static str = "weight_shard";
    const AREA: &'static str = "weight";

    fn step(&mut self, _iter: u64) {
        let rank0 = self.bag.slice_shard(0, 0, 2);
        let rank1 = self.bag.slice_shard(0, 1, 2);
        let count0 = rank0.as_ref().map(|b| b.entry_count()).unwrap_or(0);
        let count1 = rank1.as_ref().map(|b| b.entry_count()).unwrap_or(0);
        black_box((count0, count1));
    }

    fn ops_per_iter(&self) -> u64 {
        2
    }
}

/// 格式序列化往返：基准袋写出再回读装配；纯内存编解码，不触文件或设备句柄。
pub struct FormatRoundtrip {
    bag: WeightBag,
    kind: FormatKind,
}

impl FormatRoundtrip {
    pub fn new() -> Self {
        Self::from_spec(None)
    }

    fn from_spec(spec: Option<&CaseSpec>) -> Self {
        let kind = spec.and_then(|s| s.format).unwrap_or(FormatKind::L2m);
        let bag = match crate::unit::fixture_view(&[8, 8]) {
            Ok(view) => {
                let mut bag = WeightBag::new(kind);
                let _ = bag.insert("head", WeightEntry::new(view));
                bag
            }
            Err(_) => WeightBag::new(kind),
        };
        Self { bag, kind }
    }
}

impl Boundary for FormatRoundtrip {
    const LABEL: &'static str = "format_roundtrip";
    const AREA: &'static str = "format";

    fn step(&mut self, _iter: u64) {
        let mut out = Vec::new();
        let written = llm::format::write(self.kind, &self.bag, &mut out);
        let back = match written {
            Ok(()) => llm::format::read_as(self.kind, &out).ok(),
            Err(_) => None,
        };
        let entries = back.as_ref().map(|b| b.entry_count()).unwrap_or(0);
        black_box((entries, out.len()));
    }

    fn bytes_per_iter(&self) -> usize {
        self.bag.stored_bytes()
    }

    fn ops_per_iter(&self) -> u64 {
        1
    }
}

/// 核采样：一维 logits 经温度 / softmax / top-p 抽取下一个 token；纯 CPU 视图读取，不触设备。
pub struct SamplerSample {
    logits: llm::tensor::TensorView,
    config: SamplingConfig,
    sampler: TopPSampler,
}

impl SamplerSample {
    pub fn new() -> Self {
        let elems: Vec<f32> = (0..32).map(|i| i as f32 * 0.25 - 4.0).collect();
        let logits = crate::unit::f32_view(&[32], &elems);
        let config = SamplingConfig {
            top_p: 0.9,
            ..Default::default()
        };
        Self {
            logits,
            config,
            sampler: TopPSampler::new(24_301),
        }
    }
}

impl Boundary for SamplerSample {
    const LABEL: &'static str = "sampler_sample";
    const AREA: &'static str = "engine";

    fn step(&mut self, _iter: u64) {
        let token = self.sampler.sample(&self.logits, &self.config);
        black_box(token.ok());
    }

    fn ops_per_iter(&self) -> u64 {
        1
    }
}

/// 分页 KV 块循环：申请 → fork 共享 → 归还两表；纯内存槽位表，不触设备存储。
pub struct PagedKvCycle {
    manager: PagedKvManager,
    req: u64,
}

impl PagedKvCycle {
    pub fn new() -> Self {
        let config = PagedKvConfig {
            block_size: 16,
            num_blocks: 64,
            num_layers: 2,
            num_kv_heads: 4,
            head_dim: 64,
            dtype: DType::F32,
        };
        Self {
            manager: PagedKvManager::new(config),
            req: 1,
        }
    }
}

impl Boundary for PagedKvCycle {
    const LABEL: &'static str = "paged_kv_cycle";
    const AREA: &'static str = "kv";

    fn step(&mut self, _iter: u64) {
        let _ = self.manager.alloc(self.req, 32);
        let fork = self.req + 1;
        let _ = self.manager.fork(self.req, fork);
        self.manager.free(fork);
        self.manager.free(self.req);
        black_box(self.manager.available());
    }

    fn ops_per_iter(&self) -> u64 {
        3
    }
}

/// 优化器单步：参数集经参考注册表派发 SGD 更新；CPU 参考档，不触设备厂商内核。
pub struct OptimizerStep {
    params: ParameterSet,
    opt: Sgd,
    ctx: Context,
    registry: Dispatcher,
}

impl OptimizerStep {
    pub fn new() -> Self {
        let mut registry = Dispatcher::new();
        register_reference(&mut registry, DeviceId::cpu());
        let ctx = Context::new(DeviceId::cpu(), Framework::native());

        let param = Parameter::trainable("w", crate::unit::f32_view(&[2], &[1.0, 2.0]));
        let mut params = ParameterSet::new(vec![param]);
        if let Some(entry) = params.get_mut("w") {
            entry.set_grad(Some(crate::unit::f32_view(&[2], &[0.5, 1.0])));
        }

        let opt = Sgd::new(SgdConfig {
            lr: 0.1,
            ..Default::default()
        });
        Self {
            params,
            opt,
            ctx,
            registry,
        }
    }
}

impl Boundary for OptimizerStep {
    const LABEL: &'static str = "optimizer_step";
    const AREA: &'static str = "train";

    fn step(&mut self, _iter: u64) {
        let result = self.opt.step(&mut self.params, &self.ctx, &self.registry);
        black_box(result.is_ok());
    }

    fn ops_per_iter(&self) -> u64 {
        1
    }
}

/// 档案算子名 → 算子族；内置族按名映射，未知名落 `Custom` 由注册表回退链裁决。
fn op_kind(op: Option<&str>) -> OpKind {
    match op {
        Some("matmul") => OpKind::Matmul,
        Some("gemv") => OpKind::Gemv,
        Some("add") => OpKind::Add,
        Some(name) => OpKind::Custom(name.to_owned()),
        None => OpKind::Matmul,
    }
}

/// 按族选核：参考注册表上按算子族 / 设备 / 精度 / 布局解析内核候选；CPU 参考路径。
pub struct DispatchSelect {
    registry: Dispatcher,
    inputs: Vec<TensorView>,
    kind: OpKind,
}

impl DispatchSelect {
    pub fn new() -> Self {
        Self::from_spec(None)
    }

    fn from_spec(spec: Option<&CaseSpec>) -> Self {
        let mut registry = Dispatcher::new();
        register_reference(&mut registry, DeviceId::cpu());
        let a = crate::unit::f32_view(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let b = crate::unit::f32_view(&[2, 2], &[5.0, 6.0, 7.0, 8.0]);
        let kind = op_kind(spec.and_then(|s| s.op.as_deref()));
        Self {
            registry,
            inputs: vec![a, b],
            kind,
        }
    }
}

impl Boundary for DispatchSelect {
    const LABEL: &'static str = "dispatch_select";
    const AREA: &'static str = "dispatch";

    fn step(&mut self, _iter: u64) {
        let selected = self.registry.select(
            self.kind.clone(),
            DeviceId::cpu(),
            DType::F32,
            MemoryLayout::RowMajor,
            &self.inputs,
        );
        black_box(selected.is_ok());
    }

    fn ops_per_iter(&self) -> u64 {
        1
    }
}

/// 档案驱动注册表：按执行体名构造边界夹具为对象安全的 [`BoundaryOp`]。
///
/// 档案 `executor` 名在此 match 一次；未落地 / 未知名返回 `None`，由调用方区分
/// 「预期缺口」与「拼写漂移」。参数化口径经 [`CaseSpec`] 传入：`format` 覆盖格式族、
/// `shape` 覆盖视图形状、`op` 映射算子族、`ops` 覆盖每轮操作数；不消费档案口径的
/// 夹具取内置默认构造。
pub fn boundary(name: &str, spec: Option<&CaseSpec>) -> Option<Box<dyn BoundaryOp>> {
    let case: Box<dyn BoundaryOp> = match name {
        "std_crc32_absorb" => Box::new(CrcAbsorb::new()),
        "std_sha256_digest" => Box::new(Sha256Digest::new()),
        "std_rng_sample" => Box::new(RngSample::new()),
        "std_json_roundtrip" => Box::new(JsonRoundtrip::new()),
        "shape_arithmetic" => Box::new(ShapeArithmetic::from_spec(spec)),
        "archive_parse" => Box::new(ArchiveParse::new()),
        "weight_shard" => Box::new(WeightShard::from_spec(spec)),
        "format_detect" => Box::new(FormatDetect::new()),
        "format_roundtrip" => Box::new(FormatRoundtrip::from_spec(spec)),
        "sampler_sample" => Box::new(SamplerSample::new()),
        "paged_kv_cycle" => Box::new(PagedKvCycle::new()),
        "optimizer_step" => Box::new(OptimizerStep::new()),
        "dispatch_select" => Box::new(DispatchSelect::from_spec(spec)),
        _ => return None,
    };
    Some(case)
}

#[cfg(test)]
mod tests {
    use super::boundary;
    use super::Boundary;
    use crate::gate::{CaseArchive, Layer};
    use llm::dtype::DType;
    use llm::identity::DeviceId;
    use llm::prof::operator::OpKind;
    use llm::reference::register_reference;
    use llm::registry::Dispatcher;
    use llm::rstest;
    use llm::shape::MemoryLayout;
    use std::collections::HashSet;

    /// 尚未落地的基准执行体：依赖内核注册表 / 执行上下文装配链，待接线后补夹具。
    /// 白名单外出现未注册名即视为拼写漂移或漏注册，测试失败，不静默空跑。
    const BENCH_GAPS: &[&str] = &[];
    const IAI_GAPS: &[&str] = &[];

    /// 返回档案该层是否声明用例，以及注册表未命中的执行体名。
    fn missing(layer: Layer) -> (bool, Vec<String>) {
        let archive = CaseArchive::load().expect("case archive loads");
        let specs = archive.layer(layer);
        let missing = specs
            .iter()
            .map(|spec| spec.executor.clone())
            .filter(|exec| boundary(exec, None).is_none())
            .collect();
        (!specs.is_empty(), missing)
    }

    rstest!(bench_registry_matches_expected_gaps, [] {
        let (non_empty, missing) = missing(Layer::Bench);
        assert!(non_empty, "bench layer declares cases");
        for exec in &missing {
            assert!(
                BENCH_GAPS.contains(&exec.as_str()),
                "unregistered bench executor {exec:?}: register it or fix the archive typo"
            );
        }
    });

    rstest!(iai_registry_matches_expected_gaps, [] {
        let (non_empty, missing) = missing(Layer::Iai);
        assert!(non_empty, "iai layer declares cases");
        for exec in &missing {
            assert!(
                IAI_GAPS.contains(&exec.as_str()),
                "unregistered iai executor {exec:?}: register it or fix the archive typo"
            );
        }
    });

    rstest!(dispatch_select_resolves_reference_matmul, [] {
        let mut registry = Dispatcher::new();
        register_reference(&mut registry, DeviceId::cpu());
        let a = crate::unit::f32_view(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let b = crate::unit::f32_view(&[2, 2], &[5.0, 6.0, 7.0, 8.0]);
        let selected = registry.select(
            OpKind::Matmul,
            DeviceId::cpu(),
            DType::F32,
            MemoryLayout::RowMajor,
            &[a, b],
        );
        assert!(selected.is_ok(), "reference matmul kernel should resolve");
    });

    rstest!(optimizer_step_reference_runs_one_step, [] {
        let mut case = super::OptimizerStep::new();
        case.step(0);
    });

    rstest!(op_kind_maps_known_family_and_custom_fallback, [] {
        assert!(matches!(super::op_kind(None), OpKind::Matmul));
        assert!(matches!(super::op_kind(Some("matmul")), OpKind::Matmul));
        assert!(matches!(super::op_kind(Some("gemv")), OpKind::Gemv));
        assert!(matches!(super::op_kind(Some("add")), OpKind::Add));
        assert!(matches!(super::op_kind(Some("ssm_scan")), OpKind::Custom(_)));
    });

    // 基准基线主键约定：未按格式 / 形状派生的 bench 基础实例，报告名即执行体 LABEL，
    // 与宏直连路径同一主键，归档 upsert 合并为一行，不出现双轨分裂。
    rstest!(bench_base_case_name_matches_executor, [] {
        let archive = CaseArchive::load().expect("case archive loads");
        for spec in archive.layer(Layer::Bench) {
            let derived = spec.format.is_some() || spec.shape.is_some();
            if !derived {
                assert_eq!(
                    spec.name, spec.executor,
                    "bench 基础实例主键须对齐执行体 LABEL: {}",
                    spec.name
                );
            }
        }
    });

    // 反向闭集：白名单内每个 bench 执行体都被档案声明，防注册项漏挂档案入口形成游离。
    // iaí 为 bench 子集（仅确定性小算子），不做反向覆盖要求。
    rstest!(bench_registry_all_declared_in_archive, [] {
        let archive = CaseArchive::load().expect("case archive loads");
        let declared: HashSet<&str> = archive
            .layer(Layer::Bench)
            .iter()
            .map(|spec| spec.executor.as_str())
            .collect();
        for exec in Layer::Bench.executors() {
            assert!(
                declared.contains(exec),
                "bench 执行体 {exec:?} 未在档案声明，档案入口无法覆盖"
            );
        }
    });

    // iaí 基础实例主键统一为 `iai_<executor>`，与 bench 基线行隔离，确定性样本不覆盖 wall-clock 基线。
    rstest!(iai_base_case_name_prefixed_with_executor, [] {
        let archive = CaseArchive::load().expect("case archive loads");
        for spec in archive.layer(Layer::Iai) {
            assert_eq!(
                spec.name,
                format!("iai_{}", spec.executor),
                "iai 主键须为 iai_<executor>: {}",
                spec.name
            );
        }
    });
}
