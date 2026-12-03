//! 模糊测试层：任意字节 harness 契约 + 种子语料回灌 + 多算子确定性变异 + 崩溃自动缩减。
//!
//! [`FuzzTarget`] 把“任意字节 → 纯逻辑边界”的入口包成单一 [`feed`](FuzzTarget::feed)：
//! 实现方只能把脏字节归成 [`Result`]，不得 `unwrap` / 索引越界 / panic；[`run_target`] 在
//! `cargo test` 内回灌种子语料并按**加权随机算子**变异，等价于离线 corpus 过一遍。
//!
//! 与属性层共享同一套 proptest / cargo-fuzz 工作流：
//! 1. **语料库优先**：每次运行先回放 `.cargo/testkit/corpus/<target>.txt` 中的 `hex` witness，
//!    再做新随机抽样——已发现的崩溃输入不会随下一次抽样消失；
//! 2. **算子加权随机**：位翻 / 字节覆写 / 截断 / 追加 / 有趣值插入 / 字典 token 拼接 / 块复制
//!    按权重抽取，不再 `round % N` 固定轮转（固定轮转会让每个种子在相同轮次做相同变异，
//!    种子数少时等价于只测了一条路径）；
//! 3. **崩溃自动缩减**：`feed` panic 时捕获，用 [`shrink_bytes`] 贪心最小化，最小 witness
//!    以 `hex` 行落盘并带 `minimal witness (after N shrink steps)` 原样 panic，定位成本从
//!    「一屏随机字节」降到「几个关键字节」。
//!
//! 边界：本层固化 harness 契约与 `cargo test` 离线回灌 / 变异 / 缩减；真实 libFuzzer 进程在
//! 独立 `fuzz/` crate（`fuzz_targets/<靶>.rs`）中经 [`feed`](feed) 复用同一注册表，由 xtask
//! `fuzz` 阶段逐靶有界驱动；被边界拒绝（返回 `Err`）属正常行为，不算失败；失败只指实现方
//! 在脏字节上 panic / 越界。

use crate::corpus::Corpus;
use crate::gate::{FuzzGate, OperatorWeight};
use crate::rng::Rng;
use crate::shrink::{minimize, shrink_bytes};
use llm::device::framework::Framework;
use llm::dtype::DType;
use llm::format::{le_u32, le_u64};
use llm::identity::{DeviceKind, IsaPreference, Vendor};
use llm::profile::parse_operators;
use llm::std::error::Result;
use llm::weight::FormatKind;

/// 模糊目标：一段只接受字节、不触碰设备侧的纯逻辑入口。
pub trait FuzzTarget: Send + Sync {
    /// 目标名（报告定位用）。
    fn name(&self) -> &str;

    /// 喂入一段任意字节；实现方必须把非法输入归成 `Err`，不得 panic。
    fn feed(&self, data: &[u8]) -> Result<()>;
}

/// 单次喂入结果：正常接受 / 边界拒绝 / 触发 panic（需缩减落盘）。
enum FeedOutcome {
    Accepted,
    Rejected,
    Panicked,
}

/// 单个目标的回灌结果：喂入条数、被边界拒绝条数（拒绝属正常路径）与语料库回放条数。
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub target: String,
    pub fed: usize,
    pub rejected: usize,
    /// 从 `.cargo/testkit/corpus/` 回放的历史 witness 条数。
    pub replayed: usize,
    /// 各算子被抽中次数，顺序对齐档案算子表；用于验证算子分布不是单点。
    pub op_counts: Vec<usize>,
}

impl Report {
    /// 目标名非空且至少喂入一条；harness 生效性判定，供各用例复用同一口径。
    pub fn ran(&self) -> bool {
        !self.target.is_empty() && self.fed > 0
    }

    /// 实际抽中过的不同算子数；种子少时也要求覆盖多种，防止变异退化成单一算子。
    pub fn distinct_ops(&self) -> usize {
        self.op_counts.iter().filter(|&&c| c > 0).count()
    }
}

/// 算子实现闭集：档案 `[operators]` 名字落在外面即由 [`FuzzGate`] 解析期校验报错；
/// 新增算子在此登记并在 [`apply`] 补实现分支。
pub const KNOWN_OPS: &[&str] = &[
    "bitflip",
    "byte_overwrite",
    "truncate",
    "append",
    "insert_interesting",
    "dictionary",
    "repeat_block",
];

/// 总权重；算子表非空是硬约束（档案装载期校验）。
fn total_weight(ops: &[OperatorWeight]) -> u32 {
    ops.iter().map(|op| op.weight).sum()
}

/// 按权重抽算子下标；`rng` 固定则序列可复现。
fn pick(rng: &mut Rng, ops: &[OperatorWeight]) -> usize {
    let mut roll = rng.below(total_weight(ops) as usize) as u32;
    for (idx, op) in ops.iter().enumerate() {
        if roll < op.weight {
            return idx;
        }
        roll -= op.weight;
    }
    ops.len() - 1
}

/// 对 `data` 施加 `op` 算子（原地修改）。空输入下只能走 append / insert / dictionary。
fn apply(
    rng: &mut Rng,
    data: &mut Vec<u8>,
    op: &OperatorWeight,
    interesting: &[u8],
    dictionary: &[Vec<u8>],
) {
    match op.name.as_str() {
        "bitflip" => {
            if !data.is_empty() {
                let slot = rng.below(data.len());
                data[slot] ^= 1 << rng.below(8);
            }
        }
        "byte_overwrite" => {
            if !data.is_empty() {
                let slot = rng.below(data.len());
                data[slot] = rng.next_u64() as u8;
            }
        }
        "truncate" => {
            let keep = rng.below(data.len() + 1);
            data.truncate(keep);
        }
        "append" => {
            for _ in 0..(1 + rng.below(4)) {
                data.push(rng.next_u64() as u8);
            }
        }
        "insert_interesting" => {
            let at = rng.below(data.len() + 1);
            let byte = interesting[rng.below(interesting.len())];
            data.insert(at, byte);
        }
        "dictionary" => {
            let token = &dictionary[rng.below(dictionary.len())];
            let at = rng.below(data.len() + 1);
            let tail = data.split_off(at);
            data.extend_from_slice(token);
            data.extend_from_slice(&tail);
        }
        "repeat_block" => {
            if !data.is_empty() {
                let start = rng.below(data.len());
                let len = 1 + rng.below((data.len() - start).min(16));
                let block: Vec<u8> = data[start..start + len].to_vec();
                data.extend_from_slice(&block);
            }
        }
        other => unreachable!("operator {other:?} not implemented"),
    }
}

/// 生成一条变异体：按权重随机叠加算子（叠加数上限由档案 `stack_ops` 给定）。
fn mutate(
    rng: &mut Rng,
    data: &mut Vec<u8>,
    ops: &[OperatorWeight],
    interesting: &[u8],
    dictionary: &[Vec<u8>],
) -> usize {
    let op_idx = pick(rng, ops);
    apply(rng, data, &ops[op_idx], interesting, dictionary);
    op_idx
}

/// 回灌种子语料并按加权随机算子逐轮喂入；所有输入都必须让 `feed` 正常返回（接受或拒绝）。
///
/// 流程：**先**回放语料库历史 witness（含之前崩溃后缩减落盘的最小输入），**再**对每条种子
/// 跑 `rounds` 轮变异。`feed` panic 时捕获 → 用 [`shrink_bytes`] 最小化 → 以 `hex` 行记录
/// 到语料库 → 带最小 witness 原样 panic（让 CI 失败且给出可直接复现的输入）。
pub fn run_target(target: &dyn FuzzTarget, seeds: &[&[u8]], rounds: usize) -> Report {
    run_target_with(target, seeds, rounds, &Corpus::for_target(target.name()))
}

/// [`run_target`] 的语料库显式版本：测试用临时目录，外部工具可指向任意路径。
pub fn run_target_with(
    target: &dyn FuzzTarget,
    seeds: &[&[u8]],
    rounds: usize,
    corpus: &Corpus,
) -> Report {
    let gate = FuzzGate::resolved();
    let ops = &gate.operators;
    let interesting = &gate.interesting;
    let dictionary = &gate.dictionary;
    let shrink_budget = gate.shrink_budget as usize;

    let mut report = Report {
        target: target.name().to_string(),
        op_counts: vec![0; ops.len()],
        ..Report::default()
    };

    // 1. 语料库优先回放：历史 witness 直接喂，不变异。
    for witness in corpus.replay_bytes() {
        report.fed += 1;
        report.replayed += 1;
        if let FeedOutcome::Rejected = feed_or_shrink(target, corpus, &witness, shrink_budget) {
            report.rejected += 1;
        }
    }

    // 2. 种子 + 加权随机变异。
    for (seed_idx, seed) in seeds.iter().enumerate() {
        report.fed += 1;
        if let FeedOutcome::Rejected = feed_or_shrink(target, corpus, seed, shrink_budget) {
            report.rejected += 1;
        }
        let mut rng = Rng::seed(gate.seed + seed_idx as u64);
        for _ in 0..rounds {
            let mut data = seed.to_vec();
            // 每条变异体叠加 1..=stack_ops 个算子，覆盖算子组合路径。
            for _ in 0..(1 + rng.below(gate.stack_ops as usize)) {
                let op_idx = mutate(&mut rng, &mut data, ops, interesting, dictionary);
                report.op_counts[op_idx] += 1;
            }
            report.fed += 1;
            if let FeedOutcome::Rejected = feed_or_shrink(target, corpus, &data, shrink_budget) {
                report.rejected += 1;
            }
        }
    }
    report
}

/// 喂入一次并归类结果；panic 时缩减落盘后原样抛出。
///
/// 用 [`std::panic::catch_unwind`] 捕获（`FuzzTarget: Send + Sync` 保证 unwind 安全边界
/// 由实现方自行负责）；缩减预算由档案 `shrink_budget` 给定，覆盖各算子的常见最小化路径。
/// 正常接受 / 拒绝原样回传，拒绝计数只依赖这一次喂入，不对靶重复执行。
fn feed_or_shrink(
    target: &dyn FuzzTarget,
    corpus: &Corpus,
    data: &[u8],
    shrink_budget: usize,
) -> FeedOutcome {
    let outcome = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| target.feed(data)))
    {
        Ok(Ok(())) => FeedOutcome::Accepted,
        Ok(Err(_)) => FeedOutcome::Rejected,
        Err(_) => FeedOutcome::Panicked,
    };
    if !matches!(outcome, FeedOutcome::Panicked) {
        return outcome;
    }
    let fails = |candidate: &Vec<u8>| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = target.feed(candidate);
        }))
        .is_err()
    };
    let (minimal, steps) = minimize(
        data.to_vec(),
        |v: &Vec<u8>| shrink_bytes(v),
        fails,
        shrink_budget,
    );
    corpus.record_bytes(&minimal);
    panic!(
        "{} panicked on {} bytes; minimal witness (after {steps} shrink steps): hex {}",
        target.name(),
        data.len(),
        minimal
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
}

/// 已登记模糊靶名清单（与 `.cargo/testkit/test.toml` fuzz 层 executor 一一对齐）；
/// 常规 `cargo test`  harness 与外部 libfuzzer 进程共用同一注册表，避免两份包装漂移。
pub const EXECUTORS: &[&str] = &[
    "detect_format",
    "operator_loader",
    "enum_names",
    "le_reader",
    "manifest_parse",
    "toml_parse",
    "json_parse",
    "format_read",
    "compress_decompress",
];

/// 按登记名选取静态模糊靶；未知名返回 `None`。
pub fn executor(name: &str) -> Option<&'static dyn FuzzTarget> {
    Some(match name {
        "detect_format" => &DetectFormat,
        "operator_loader" => &OperatorLoader,
        "enum_names" => &EnumNames,
        "le_reader" => &LeReader,
        "manifest_parse" => &ManifestParse,
        "toml_parse" => &TomlParse,
        "json_parse" => &JsonParse,
        "format_read" => &FormatRead,
        "compress_decompress" => &CompressDecompress,
        _ => return None,
    })
}

/// 按名喂入任意字节；未知靶静默返回 `Ok`（不构成 panic 路径）。供 libfuzzer 靶直接调用。
pub fn feed(name: &str, data: &[u8]) -> Result<()> {
    match executor(name) {
        Some(target) => target.feed(data),
        None => Ok(()),
    }
}

/// 格式识别：任意字节头不得在探测路径上 panic。
struct DetectFormat;

impl FuzzTarget for DetectFormat {
    fn name(&self) -> &str {
        "format::detect"
    }

    fn feed(&self, data: &[u8]) -> Result<()> {
        let _ = llm::format::detect(data, None);
        Ok(())
    }
}

/// 算子档案解析：任意文本不得在 TOML 解析路径上 panic。
struct OperatorLoader;

impl FuzzTarget for OperatorLoader {
    fn name(&self) -> &str {
        "loader::parse_operators"
    }

    fn feed(&self, data: &[u8]) -> Result<()> {
        let text = String::from_utf8_lossy(data);
        let _ = parse_operators(&text);
        Ok(())
    }
}

/// 枚举名解析：任意字符串归 `None`，不得对未知名 panic。
struct EnumNames;

impl FuzzTarget for EnumNames {
    fn name(&self) -> &str {
        "enum name parsers"
    }

    fn feed(&self, data: &[u8]) -> Result<()> {
        let text = String::from_utf8_lossy(data);
        let _ = DType::from_name(&text);
        let _ = DeviceKind::from_name(&text);
        let _ = Framework::from_name(&text);
        let _ = Vendor::from_name(&text);
        let _ = IsaPreference::from_name(&text);
        Ok(())
    }
}

/// 小端定长读取：随机偏移越界必须返回格式错误，不允许切片 panic。
struct LeReader;

impl FuzzTarget for LeReader {
    fn name(&self) -> &str {
        "format le_u32/le_u64"
    }

    fn feed(&self, data: &[u8]) -> Result<()> {
        let at = data
            .first()
            .map(|b| *b as usize % (data.len() + 1))
            .unwrap_or(0);
        let _ = le_u32(data, at, "fuzz u32");
        let _ = le_u64(data, at, "fuzz u64");
        Ok(())
    }
}

/// 分片清单 JSON 解析：任意字节归 `Err`，不允许在 UTF-8 / 文法 / 取值路径 panic。
struct ManifestParse;

impl FuzzTarget for ManifestParse {
    fn name(&self) -> &str {
        "weight manifest parse"
    }

    fn feed(&self, data: &[u8]) -> Result<()> {
        let _ = llm::weight::manifest::ShardManifest::parse(data);
        Ok(())
    }
}

/// TOML 档案解析：任意文本归 `Err`，不允许在表 / 键 / 值 / 数组路径 panic。
struct TomlParse;

impl FuzzTarget for TomlParse {
    fn name(&self) -> &str {
        "std toml parse"
    }

    fn feed(&self, data: &[u8]) -> Result<()> {
        let text = String::from_utf8_lossy(data);
        let _ = llm::std::toml::parse(&text);
        Ok(())
    }
}

/// JSON 解析：任意字节归 `Err`，不允许在对象 / 数组 / 字符串转义 / 数值路径 panic。
struct JsonParse;

impl FuzzTarget for JsonParse {
    fn name(&self) -> &str {
        "std json parse"
    }

    fn feed(&self, data: &[u8]) -> Result<()> {
        let text = String::from_utf8_lossy(data);
        let _ = llm::std::json::parse(&text);
        Ok(())
    }
}

/// 各格式族读取：同一脏字节在五种线格式上都必须归 `Err`，不允许反序列化 panic。
struct FormatRead;

impl FuzzTarget for FormatRead {
    fn name(&self) -> &str {
        "format read_as"
    }

    fn feed(&self, data: &[u8]) -> Result<()> {
        for kind in [
            FormatKind::L2m,
            FormatKind::SafeTensors,
            FormatKind::Gguf,
            FormatKind::Torch,
            FormatKind::Numpy,
        ] {
            let _ = llm::format::read_as(kind, data);
        }
        Ok(())
    }
}

/// 解压帧：截断 / 越界长度 / 坏校验必须归 `Err`，不允许在帧体解码路径 panic。
struct CompressDecompress;

impl FuzzTarget for CompressDecompress {
    fn name(&self) -> &str {
        "compress decompress"
    }

    fn feed(&self, data: &[u8]) -> Result<()> {
        let mut dst = vec![0u8; data.len()];
        let _ = llm::compress::decompress(data, &mut dst);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    /// 按登记名选取模糊靶；委托到顶层注册表（与外部 libfuzzer 进程共用同一靶）。
    fn target(name: &str) -> Option<&'static dyn FuzzTarget> {
        super::executor(name)
    }

    use super::*;
    use llm::rstest;

    // 档案驱动入口：`.cargo/testkit/test.toml` 中 `layer = "fuzz"` 的每条 `[[cases]]` 各按
    // 档案变异轮数回灌种子语料；种子 / 算子 / 夹具口径由 `.cargo/testkit/fuzz.toml` 装配。
    // **加一条配置即加一个模糊用例**。
    rstest!(fuzz_archive, [] {
        use crate::gate::{CaseArchive, FuzzGate, Layer};
        let archive = CaseArchive::load().expect("test archive loads");
        let gate = FuzzGate::resolved();
        let seeds: Vec<&[u8]> = gate.seeds.iter().map(Vec::as_slice).collect();
        let specs = archive.layer(Layer::Fuzz);
        assert!(!specs.is_empty(), "fuzz layer declares cases");
        for spec in specs {
            let target = target(&spec.executor)
                .unwrap_or_else(|| panic!("unknown fuzz executor {:?}", spec.executor));
            let rounds = spec.mutations.unwrap_or(gate.mutations).max(1) as usize;
            let report = super::run_target(target, &seeds, rounds);
            assert!(report.ran(), "fuzz case {} fed nothing", spec.name);
            assert!(
                report.distinct_ops() >= 5,
                "fuzz case {} only exercised {} operators: {:?}",
                spec.name,
                report.distinct_ops(),
                report.op_counts
            );
        }
    });

    fn temp_corpus(tag: &str) -> crate::corpus::Corpus {
        let dir = std::env::temp_dir().join(format!("llm-fuzz-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        crate::corpus::Corpus::at(dir.join("target.txt"))
    }

    /// 含 `0xDE 0xAD` 子串即 panic 的靶：模拟真实崩溃，验证缩减能收到这两个字节。
    struct CrashOnDead;
    impl FuzzTarget for CrashOnDead {
        fn name(&self) -> &str {
            "crash_on_dead"
        }
        fn feed(&self, data: &[u8]) -> Result<()> {
            if data.windows(2).any(|w| w == [0xDE, 0xAD]) {
                panic!("dead byte pair");
            }
            Ok(())
        }
    }

    /// 不含任何字节即 panic的靶：最小 witness 必须是空串，验证缩减不会多留字节。
    struct CrashOnEmpty;
    impl FuzzTarget for CrashOnEmpty {
        fn name(&self) -> &str {
            "crash_on_empty"
        }
        fn feed(&self, data: &[u8]) -> Result<()> {
            if data.is_empty() {
                panic!("empty input crashes");
            }
            Ok(())
        }
    }

    rstest!(shrinks_crashing_input_to_minimal_and_records, [] {
        let corpus = temp_corpus("shrink");
        // 种子直接含崩溃对且前后带噪声，缩减必须把噪声全部剥掉。
        let seed: &[u8] = &[0x01, 0x02, 0x03, 0xDE, 0xAD, 0x04, 0x05, 0x06, 0x07];
        let err = std::panic::catch_unwind(|| super::run_target_with(&CrashOnDead, &[seed], 4, &corpus))
            .expect_err("must panic on crashing seed");
        let msg = err.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(msg.contains("minimal witness"), "panic message: {msg}");
        assert!(msg.contains("hex dead"), "minimal witness must be exactly DE AD: {msg}");
        // 落盘：语料库里只有这一条最小 witness（hex 行）。
        let recorded = corpus.replay_bytes();
        assert_eq!(recorded, vec![vec![0xDE, 0xAD]], "recorded {recorded:?}");
    });

    rstest!(shrink_strips_to_empty_when_empty_crashes, [] {
        let corpus = temp_corpus("empty");
        // 种子 [9,9,9,9] 不崩；靠 truncate 算子把长度削到 0 才触发。种子数 × 轮数足够多时必达。
        let seed: &[u8] = &[9, 9, 9, 9];
        let err = std::panic::catch_unwind(|| super::run_target_with(&CrashOnEmpty, &[seed], 64, &corpus))
            .expect_err("truncate must eventually produce an empty input");
        let msg = err.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(msg.contains("minimal witness"), "{msg}");
        assert_eq!(corpus.replay_bytes(), vec![Vec::<u8>::new()], "minimal is the empty byte string");
    });

    rstest!(unreachable_crash_is_silently_clean, [] {
        // 语料库里若有不可达 witness（如来自旧版本），回放会触发缩减；此处验证回放路径确实
        // 先于抽样执行：预置一个崩溃 witness，即使种子集为空也必须被回放到并缩减。
        let corpus = temp_corpus("unreachable");
        corpus.record_bytes(&[7, 7, 7]);
        // CrashOnDead 只认 DE AD，[7,7,7] 不崩 → 正常返回，不新增记录。
        let report = super::run_target_with(&CrashOnDead, &[], 4, &corpus);
        assert_eq!(report.replayed, 1);
        assert_eq!(corpus.replay_bytes(), vec![vec![7, 7, 7]], "untouched");
    });

    rstest!(corpus_witness_replayed_before_sampling, [] {
        let corpus = temp_corpus("replay");
        corpus.record_bytes(&[1, 2, 3]);
        corpus.record_bytes(&[4, 5]);
        // 空种子集：全部喂入都应来自语料库回放。
        let report = super::run_target_with(super::executor("detect_format").unwrap(), &[], 8, &corpus);
        assert_eq!(report.fed, 2);
        assert_eq!(report.replayed, 2);
        assert!(report.ran());
    });

    rstest!(clean_target_never_records, [] {
        let corpus = temp_corpus("clean");
        let target = super::executor("detect_format").expect("detect_format registered");
        let gate = FuzzGate::resolved();
        let seeds: Vec<&[u8]> = gate.seeds.iter().map(Vec::as_slice).collect();
        let report = super::run_target_with(target, &seeds, 32, &corpus);
        assert!(report.fed > seeds.len(), "mutations actually ran");
        assert!(corpus.load().is_empty(), "no witness on a clean target");
        assert!(report.distinct_ops() >= 5, "ops {:?}", report.op_counts);
    });

    rstest!(feed_runs_once_per_payload_and_counts_rejection, [] {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct Counting {
            calls: AtomicUsize,
            rejected: Vec<u8>,
        }

        impl FuzzTarget for Counting {
            fn name(&self) -> &str {
                "counting"
            }

            fn feed(&self, data: &[u8]) -> Result<()> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                (data != self.rejected.as_slice())
                    .then_some(())
                    .ok_or_else(|| llm::std::error::FrameError::InvalidState("rejected".into()))
            }
        }

        let corpus = temp_corpus("count");
        let target = Counting {
            calls: AtomicUsize::new(0),
            rejected: vec![2],
        };
        let report = super::run_target_with(&target, &[&[1], &[2]], 2, &corpus);
        assert_eq!(
            target.calls.load(Ordering::Relaxed),
            report.fed,
            "each payload fed exactly once"
        );
        assert!(
            (1..=report.fed).contains(&report.rejected),
            "rejection counted from single feed"
        );
        let _ = std::fs::remove_dir_all(corpus.path().parent().unwrap());
    });

    rstest!(operators_cover_all_branches, [] {
        // 直接驱动 apply，逐算子验证不 panic 且语义成立（含空输入边界）。
        let gate = FuzzGate::resolved();
        let ops = &gate.operators;
        let interesting = &gate.interesting;
        let dictionary = &gate.dictionary;
        let mut rng = Rng::seed(7);
        for op in ops {
            let mut empty: Vec<u8> = Vec::new();
            super::apply(&mut rng, &mut empty, op, interesting, dictionary);
            let mut data = b"GGUF\x00\x01\x02\x03".to_vec();
            super::apply(&mut rng, &mut data, op, interesting, dictionary);
            assert!(data.len() <= 64, "{} produced oversized input", op.name);
        }
        // 空输入 + truncate / bitflip 等不改变长度；append / insert 必须增长。
        let append = ops.iter().position(|o| o.name == "append").unwrap();
        let truncate = ops.iter().position(|o| o.name == "truncate").unwrap();
        let mut rng = Rng::seed(3);
        let mut v: Vec<u8> = Vec::new();
        let before = v.len();
        super::apply(&mut rng, &mut v, &ops[append], interesting, dictionary);
        assert!(v.len() > before, "append grows empty input");
        super::apply(&mut rng, &mut v, &ops[truncate], interesting, dictionary);
        assert!(v.len() <= 4 + 1, "truncate never grows");
    });

    rstest!(weighted_pick_is_deterministic_and_in_range, [] {
        let ops = &FuzzGate::resolved().operators;
        let mut a = Rng::seed(11);
        let mut b = Rng::seed(11);
        let seq_a: Vec<usize> = (0..64).map(|_| super::pick(&mut a, ops)).collect();
        let seq_b: Vec<usize> = (0..64).map(|_| super::pick(&mut b, ops)).collect();
        assert_eq!(seq_a, seq_b, "same seed same operator sequence");
        assert!(seq_a.iter().all(|&i| i < ops.len()));
        assert!(super::total_weight(ops) > 0);
    });
}
