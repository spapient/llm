//! 测试门禁与用例编排的配置单源：随仓档案在这里装配为 typed 结构。
//!
//! - **门禁口径**：`.cargo/testkit/gate.toml` → [`GateConfig`]（轮次、归档目录、回归容差、
//!   覆盖下限）。缺失字段回退内置默认，装载即校验不变量；经 [`OnceLock`] 只读缓存。
//! - **用例编排**：`.cargo/testkit/test.toml` → [`CaseArchive`]（`[[cases]]` 声明 bench / iai /
//!   prop / fuzz 四层用例；形状、格式、算子名、轮次、暖身、种子与工作量口径全部配置化）。
//!   运行期读档，改配置下一次运行即生效；`LLM_TEST_ARCHIVE` 可指向外部档案。
//! - **fuzz 口径**：`.cargo/testkit/fuzz.toml` → [`FuzzGate`]（外部 libFuzzer 有界轮次 /
//!   墙钟上限 / 项目目录，离线 harness 变异轮次 / 随机种子 / 缩减预算 / 叠加算子数 /
//!   算子权重，以及种子 / 有趣值 / 字典二进制夹具）；独立档案独立装载，
//!   `LLM_FUZZ_ARCHIVE` 可指向外部档案。
//!
//! 两份档案共用同一套解析纪律：键白名单（未知键报错）、缺省回退、启动期不变量校验。
//! 职责边界：本层只承载配置口径，不 spawn 工具、不读覆盖率产物；命令骨架归 xtask 阶段表，
//! 基线裁决归 [`crate::baseline`]，采样与统计原语归 [`crate::measure`]。

use std::path::Path;
use std::sync::OnceLock;

use llm::alloc::AllocStats;
use llm::format::FormatKind;
use toml::{Table, Value};

/// 仓根目录：testkit 清单目录的上一级。
pub(crate) fn workspace_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
}

/// 根清单路径；档案锚点登记在其 `package.metadata.paths` 段。
fn manifest_path() -> std::path::PathBuf {
    workspace_root().join("Cargo.toml")
}

/// 门禁口径档案缺省路径（相对工作区根）；清单锚点 `gate_archive` 可覆盖。
pub const GATE_PATH: &str = ".cargo/testkit/gate.toml";

/// 用例编排档案缺省路径（相对工作区根）；清单锚点 `test_archive` 可覆盖，
/// `LLM_TEST_ARCHIVE` 环境变量优先于两者。
pub const ARCHIVE_PATH: &str = ".cargo/testkit/test.toml";

/// fuzz 阶段口径档案缺省路径（相对工作区根）；清单锚点 `fuzz_archive` 可覆盖，
/// `LLM_FUZZ_ARCHIVE` 环境变量优先于两者。
pub const FUZZ_PATH: &str = ".cargo/testkit/fuzz.toml";

/// 用例层：决定由哪个 harness 入口消费。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layer {
    /// wall-clock 基准（`crate::bench`）。
    Bench,
    /// 确定性基准（`crate::iai`）。
    Iai,
    /// 属性抽查（`crate::prop`）。
    Prop,
    /// 脏字节靶（`crate::fuzz`）。
    Fuzz,
}

impl Layer {
    /// 档案层名解析；闭集外报错。
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "bench" => Ok(Self::Bench),
            "iai" => Ok(Self::Iai),
            "prop" => Ok(Self::Prop),
            "fuzz" => Ok(Self::Fuzz),
            _ => Err(format!("unknown case layer {name:?}")),
        }
    }

    /// 层名（与 [`Self::parse`] 闭集互逆，报告行 / 快照渲染用）。
    pub fn name(self) -> &'static str {
        match self {
            Self::Bench => "bench",
            Self::Iai => "iai",
            Self::Prop => "prop",
            Self::Fuzz => "fuzz",
        }
    }

    /// 本层可消费的执行体闭集；档案 `executor` 落在外面即解析期报错，
    /// 杜绝「层 ↔ 执行体错配 → 运行期找不到 → 空跑假绿」。
    ///
    /// 与各 harness 的注册表一一对应：prop → `prop::tests::property`，fuzz → `fuzz::tests::target`。
    pub fn executors(self) -> &'static [&'static str] {
        match self {
            Self::Bench | Self::Iai => &[
                "std_crc32_absorb",
                "std_sha256_digest",
                "std_rng_sample",
                "std_json_roundtrip",
                "shape_arithmetic",
                "archive_parse",
                "dispatch_select",
                "weight_shard",
                "paged_kv_cycle",
                "format_detect",
                "sampler_sample",
                "format_roundtrip",
                "optimizer_step",
            ],
            Self::Prop => &[
                "numel_shrinks",
                "shape_numel_product",
                "row_major_contiguous",
                "col_major_contiguous",
                "dtype_name_roundtrip",
                "host_dtype_byte_len",
                "view_reshape_numel",
                "shard_partition",
            ],
            Self::Fuzz => crate::fuzz::EXECUTORS,
        }
    }
}

/// wall-clock 基准（`bench` 阶段）口径。
#[derive(Clone, Debug)]
pub struct BenchGate {
    /// 基线归档目录（相对工作区根）。
    pub archive_dir: String,
    /// 回归容差比例：延迟 `>1+limit`、吞吐 `<1-limit` 记回归。
    pub regression_limit: f64,
    /// 暖身轮次（不计入样本）。
    pub warmup: u64,
    /// 采集样本轮次。
    pub iterations: u64,
}

/// 确定性基准（`iai` 阶段）口径。
#[derive(Clone, Debug)]
pub struct IaiGate {
    /// 固定轮次，无暖身。
    pub iterations: u64,
}

/// 覆盖率（`cov` 阶段）口径。
#[derive(Clone, Debug)]
pub struct CovGate {
    /// 行覆盖下限（百分比，`0..=100`）。
    pub line_floor_pct: f64,
}

/// 变异测试（`mutants` 阶段）口径。
#[derive(Clone, Debug)]
pub struct MutantsGate {
    /// kill rate 下限（百分比，`0..=100`）：`caught / (caught + missed + timeout)`。
    pub kill_floor_pct: f64,
}

/// 泄漏 / 生命周期门禁（`leak` 阶段）口径。
#[derive(Clone, Debug)]
pub struct LeakGate {
    /// 受控轮次：每轮跑同一闭包，比对跨轮存活是否单调增长。
    pub rounds: u64,
    /// 跨轮允许残留基线（受控存活对象数）；超出即判泄漏。
    pub survival_slack: u64,
}

/// 变异算子权重档案项：`name` 须落在 [`crate::fuzz::KNOWN_OPS`] 实现闭集内，`weight` 为抽取权重。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperatorWeight {
    /// 算子名（报告与档案键）。
    pub name: String,
    /// 抽取权重（`u32` 避免浮点累加误差）；≥ 1。
    pub weight: u32,
}

/// 内置离线 harness 默认算子权重；档案 `[operators]` 段缺省时回退本表。
const DEFAULT_OPERATORS: &[(&str, u32)] = &[
    ("bitflip", 5),
    ("byte_overwrite", 5),
    ("truncate", 3),
    ("append", 3),
    ("insert_interesting", 4),
    ("dictionary", 3),
    ("repeat_block", 2),
];

/// 内置离线种子夹具；档案 `seeds` 缺省时回退本表（空串是合法种子）。
const DEFAULT_SEEDS: &[&[u8]] = &[
    &[],
    &[0u8; 8],
    b"GGUF",
    b"L2MF",
    b"safetensors",
    &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
];

/// 内置「有趣值」字节；档案 `interesting` 缺省时回退本表。
const DEFAULT_INTERESTING: [u8; 12] = [
    0x00, 0x01, 0x7F, 0x80, 0xFF, 0xFE, b'0', b'9', b'A', b'z', b'-', b'\n',
];

/// 内置格式字典 token；档案 `dictionary` 缺省时回退本表。
const DEFAULT_DICTIONARY: &[&[u8]] = &[
    b"GGUF",
    b"L2MF",
    b"safetensors",
    b"PK\x03\x04",
    b"\x80\x04",
    b"[",
    b"\"",
    b"=",
];

/// libFuzzer 阶段（`fuzz` 阶段）口径：外部进程有界运行 + 离线 harness 变异 / 夹具全量档案化。
#[derive(Clone, Debug)]
pub struct FuzzGate {
    /// 每靶 `-runs=N`：有界执行轮次；≥ 1。
    pub runs: u64,
    /// 每靶 `-max_total_time=T`：墙钟上限秒数；≥ 1。
    pub max_total_time: u64,
    /// fuzz 项目目录（cargo-fuzz `--fuzz-dir`，相对工作区根）；含靶源码与 `Cargo.toml`。
    pub fuzz_dir: String,
    /// 种子 / 反馈语料目录（cargo-fuzz 位置参数，相对工作区根）；每靶子目录 `<corpus_dir>/<target>`。
    pub corpus_dir: String,
    /// 崩溃产物归档前缀（libFuzzer `-artifact_prefix`，相对工作区根）。
    pub artifact_dir: String,
    /// 离线 harness 每种子默认变异轮数；≥ 1。
    pub mutations: u64,
    /// 离线 harness Rng 基础种子；逐种子叠加下标，`0` 为合法值。
    pub seed: u64,
    /// 崩溃输入贪心缩减预算步数；≥ 1。
    pub shrink_budget: u64,
    /// 每条变异体叠加算子数上限：区间 `1..=stack_ops`；≥ 1。
    pub stack_ops: u64,
    /// 加权随机算子表；非空，权重 ≥ 1，名字在实现闭集内。
    pub operators: Vec<OperatorWeight>,
    /// 离线种子字节列表（hex 档案解码）；允许空列表。
    pub seeds: Vec<Vec<u8>>,
    /// 「有趣值」字节列表（hex 档案解码）；非空。
    pub interesting: Vec<u8>,
    /// 格式字典 token 列表（hex 档案解码）；非空。
    pub dictionary: Vec<Vec<u8>>,
}

/// 门禁配置全集；各子段独立装配、独立校验。fuzz 口径属独立档案 [`FuzzGate`]，不在本全集内。
#[derive(Clone, Debug, Default)]
pub struct GateConfig {
    pub bench: BenchGate,
    pub iai: IaiGate,
    pub cov: CovGate,
    pub mutants: MutantsGate,
    pub leak: LeakGate,
}

impl Default for BenchGate {
    fn default() -> Self {
        Self {
            archive_dir: "target/bench".to_owned(),
            regression_limit: 0.20,
            warmup: 100,
            iterations: 1000,
        }
    }
}

impl Default for IaiGate {
    fn default() -> Self {
        Self { iterations: 100 }
    }
}

impl Default for CovGate {
    fn default() -> Self {
        Self {
            line_floor_pct: 55.0,
        }
    }
}

impl Default for MutantsGate {
    fn default() -> Self {
        Self {
            kill_floor_pct: 100.0,
        }
    }
}

impl Default for LeakGate {
    fn default() -> Self {
        Self {
            rounds: 3,
            survival_slack: 0,
        }
    }
}

impl Default for FuzzGate {
    fn default() -> Self {
        Self {
            runs: 2000,
            max_total_time: 30,
            fuzz_dir: "fuzz".to_owned(),
            corpus_dir: "fuzz/corpus".to_owned(),
            artifact_dir: "fuzz/artifacts".to_owned(),
            mutations: 8,
            seed: 0xF00D,
            shrink_budget: 256,
            stack_ops: 3,
            operators: DEFAULT_OPERATORS
                .iter()
                .map(|&(name, weight)| OperatorWeight {
                    name: name.to_owned(),
                    weight,
                })
                .collect(),
            seeds: DEFAULT_SEEDS.iter().map(|seed| seed.to_vec()).collect(),
            interesting: DEFAULT_INTERESTING.to_vec(),
            dictionary: DEFAULT_DICTIONARY
                .iter()
                .map(|token| token.to_vec())
                .collect(),
        }
    }
}

impl FuzzGate {
    /// 从 fuzz 档案装载并校验：路径经清单锚点 `fuzz_archive` 解析，缺键回退内置默认，
    /// 非法 TOML / 非法值报错；`LLM_FUZZ_ARCHIVE` 可指向外部档案（优先于随仓）。
    pub fn load() -> Result<Self, String> {
        let path = std::env::var("LLM_FUZZ_ARCHIVE")
            .ok()
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| archive_anchor("fuzz_archive", FUZZ_PATH));
        let text = std::fs::read_to_string(&path)
            .map_err(|cause| format!("{}: {cause}", path.display()))?;
        let table: Table = toml::from_str(&text).map_err(|cause| format!("toml: {cause}"))?;
        let config = Self::from_table(&table)?;
        config.validate()?;
        Ok(config)
    }

    /// 解析失败时回退内置默认，保证门禁不被档案缺陷卡死；结果经 [`OnceLock`] 只读缓存。
    pub fn resolved() -> Self {
        static CACHE: OnceLock<FuzzGate> = OnceLock::new();
        CACHE
            .get_or_init(|| Self::load().unwrap_or_default())
            .clone()
    }

    /// 从 TOML 表装配；档案顶层即口径键，未知键直接报错，拼写漂移在解析期暴露。
    fn from_table(table: &Table) -> Result<Self, String> {
        reject_unknown(
            table,
            &[
                "runs",
                "max_total_time",
                "fuzz_dir",
                "corpus_dir",
                "artifact_dir",
                "mutations",
                "seed",
                "shrink_budget",
                "stack_ops",
                "operators",
                "seeds",
                "interesting",
                "dictionary",
            ],
            "fuzz",
        )?;
        let base = Self::default();

        let operators = match section(table, "operators") {
            Some(ops) => {
                let mut list = Vec::with_capacity(ops.len());
                for (name, value) in ops.iter() {
                    let weight = value
                        .as_integer()
                        .and_then(|i| i.try_into().ok())
                        .ok_or_else(|| {
                            format!("fuzz.operators.{name} must be an integer weight")
                        })?;
                    list.push(OperatorWeight {
                        name: name.clone(),
                        weight,
                    });
                }
                list
            }
            None => base.operators.clone(),
        };
        let seeds = match hex_list(table, "seeds")? {
            Some(value) => value,
            None => base.seeds.clone(),
        };
        let interesting = match hex_bytes(table, "interesting")? {
            Some(value) => value,
            None => base.interesting.clone(),
        };
        let dictionary = match hex_list(table, "dictionary")? {
            Some(value) => value,
            None => base.dictionary.clone(),
        };

        Ok(Self {
            runs: u64_at(table, "runs").unwrap_or(base.runs).max(1),
            max_total_time: u64_at(table, "max_total_time")
                .unwrap_or(base.max_total_time)
                .max(1),
            fuzz_dir: str_at(table, "fuzz_dir").unwrap_or(base.fuzz_dir),
            corpus_dir: str_at(table, "corpus_dir").unwrap_or(base.corpus_dir),
            artifact_dir: str_at(table, "artifact_dir").unwrap_or(base.artifact_dir),
            mutations: u64_at(table, "mutations").unwrap_or(base.mutations).max(1),
            seed: u64_at(table, "seed").unwrap_or(base.seed),
            shrink_budget: u64_at(table, "shrink_budget")
                .unwrap_or(base.shrink_budget)
                .max(1),
            stack_ops: u64_at(table, "stack_ops").unwrap_or(base.stack_ops).max(1),
            operators,
            seeds,
            interesting,
            dictionary,
        })
    }

    /// 校验不变量：进程轮次 / 墙钟 ≥ 1，三目录非空；离线轮次 / 缩减预算 / 叠加算子 ≥ 1；
    /// 算子表非空、权重 ≥ 1 且名字落在实现闭集；有趣值 / 字典非空。
    fn validate(&self) -> Result<(), String> {
        if self.runs == 0 || self.max_total_time == 0 {
            return Err("fuzz.runs and fuzz.max_total_time must be >= 1".to_owned());
        }
        if self.fuzz_dir.is_empty() || self.corpus_dir.is_empty() || self.artifact_dir.is_empty() {
            return Err(
                "fuzz.fuzz_dir, fuzz.corpus_dir and fuzz.artifact_dir must be non-empty".to_owned(),
            );
        }
        if self.mutations == 0 || self.shrink_budget == 0 || self.stack_ops == 0 {
            return Err(
                "fuzz.mutations, fuzz.shrink_budget and fuzz.stack_ops must be >= 1".to_owned(),
            );
        }
        if self.operators.is_empty() {
            return Err("fuzz.operators must declare at least one operator".to_owned());
        }
        for op in &self.operators {
            if op.weight == 0 {
                return Err(format!("fuzz.operators.{} weight must be >= 1", op.name));
            }
            if !crate::fuzz::KNOWN_OPS.contains(&op.name.as_str()) {
                return Err(format!("fuzz.operators.{} unknown operator", op.name));
            }
        }
        if self.interesting.is_empty() {
            return Err("fuzz.interesting must be non-empty".to_owned());
        }
        if self.dictionary.is_empty() {
            return Err("fuzz.dictionary must be non-empty".to_owned());
        }
        Ok(())
    }
}

/// 单轮未释放计数：`alloc − free`（有符号，容纳倒挂快照）。
fn alive(stats: &AllocStats) -> i64 {
    stats.alloc_count as i64 - stats.free_count as i64
}

/// 单窗口对账：释放不得多于分配；残留存活不超受控余量。
pub fn check_window(stats: &AllocStats, slack: u64) -> Result<(), String> {
    if stats.free_count > stats.alloc_count {
        return Err(format!(
            "free {} exceeds alloc {}",
            stats.free_count, stats.alloc_count
        ));
    }
    let leftover = (stats.alloc_count - stats.free_count) as u64;
    if leftover > slack {
        return Err(format!(
            "window leaks {leftover} live allocation(s), slack {slack}"
        ));
    }
    Ok(())
}

/// 跨轮对账：每轮存活相对首轮基线的增量不得超出余量（防多轮间存活单调积累）。
pub fn check_rounds(rounds: &[AllocStats], slack: u64) -> Result<(), String> {
    let baseline = rounds.first().map(alive).unwrap_or(0);
    for (index, stats) in rounds.iter().enumerate() {
        let extra = alive(stats) - baseline;
        if extra > slack as i64 {
            return Err(format!(
                "round {index} alive grew by {extra}, slack {slack}"
            ));
        }
    }
    Ok(())
}

impl GateConfig {
    /// 从门禁档案装载并校验：路径经清单锚点 `gate_archive` 解析，缺段 / 缺键回退内置默认，
    /// 非法 TOML / 非法值报错；`LLM_GATE_ARCHIVE` 可指向外部档案（优先于随仓）。
    pub fn load() -> Result<Self, String> {
        let path = std::env::var("LLM_GATE_ARCHIVE")
            .ok()
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| archive_anchor("gate_archive", GATE_PATH));
        let text = std::fs::read_to_string(&path)
            .map_err(|cause| format!("{}: {cause}", path.display()))?;
        let table: Table = toml::from_str(&text).map_err(|cause| format!("toml: {cause}"))?;
        let config = Self::from_table(&table)?;
        config.validate()?;
        Ok(config)
    }

    /// 解析失败时回退内置默认，保证门禁不被档案缺陷卡死；结果经 [`OnceLock`] 只读缓存。
    pub fn resolved() -> Self {
        static CACHE: OnceLock<GateConfig> = OnceLock::new();
        CACHE
            .get_or_init(|| Self::load().unwrap_or_default())
            .clone()
    }

    /// 从 TOML 表装配；未知键在段内直接报错，拼写漂移在解析期暴露。
    fn from_table(table: &Table) -> Result<Self, String> {
        let bench = match section(table, "bench") {
            Some(section) => {
                reject_unknown(
                    section,
                    &["archive_dir", "regression_limit", "warmup", "iterations"],
                    "bench",
                )?;
                let base = BenchGate::default();
                BenchGate {
                    archive_dir: str_at(section, "archive_dir").unwrap_or(base.archive_dir),
                    regression_limit: f64_at(section, "regression_limit")
                        .unwrap_or(base.regression_limit),
                    warmup: u64_at(section, "warmup").unwrap_or(base.warmup),
                    iterations: u64_at(section, "iterations").unwrap_or(base.iterations),
                }
            }
            None => BenchGate::default(),
        };

        let iai = match section(table, "iai") {
            Some(section) => {
                reject_unknown(section, &["iterations"], "iai")?;
                IaiGate {
                    iterations: u64_at(section, "iterations").unwrap_or_default().max(1),
                }
            }
            None => IaiGate::default(),
        };

        let cov = match section(table, "cov") {
            Some(section) => {
                reject_unknown(section, &["line_floor_pct"], "cov")?;
                CovGate {
                    line_floor_pct: f64_at(section, "line_floor_pct").unwrap_or_default(),
                }
            }
            None => CovGate::default(),
        };

        let mutants = match section(table, "mutants") {
            Some(section) => {
                reject_unknown(section, &["kill_floor_pct"], "mutants")?;
                MutantsGate {
                    kill_floor_pct: f64_at(section, "kill_floor_pct").unwrap_or_default(),
                }
            }
            None => MutantsGate::default(),
        };

        let leak = match section(table, "leak") {
            Some(section) => {
                reject_unknown(section, &["rounds", "survival_slack"], "leak")?;
                let base = LeakGate::default();
                LeakGate {
                    rounds: u64_at(section, "rounds").unwrap_or(base.rounds).max(1),
                    survival_slack: u64_at(section, "survival_slack")
                        .unwrap_or(base.survival_slack),
                }
            }
            None => LeakGate::default(),
        };

        Ok(Self {
            bench,
            iai,
            cov,
            mutants,
            leak,
        })
    }

    /// 校验不变量：容差开区间 `(0,1)`、覆盖与 kill rate 下限闭区间 `[0,100]`、基准轮次与暖身 ≥ 1。
    fn validate(&self) -> Result<(), String> {
        let limit = self.bench.regression_limit;
        if !(limit > 0.0 && limit < 1.0) {
            return Err(format!("bench.regression_limit {limit} out of (0, 1)"));
        }
        let floor = self.cov.line_floor_pct;
        if !(0.0..=100.0).contains(&floor) {
            return Err(format!("cov.line_floor_pct {floor} out of [0, 100]"));
        }
        let kill = self.mutants.kill_floor_pct;
        if !(0.0..=100.0).contains(&kill) {
            return Err(format!("mutants.kill_floor_pct {kill} out of [0, 100]"));
        }
        if self.bench.warmup == 0 || self.bench.iterations == 0 || self.iai.iterations == 0 {
            return Err("bench/iai iterations and warmup must be >= 1".to_owned());
        }
        if self.leak.rounds == 0 {
            return Err("leak.rounds must be >= 1".to_owned());
        }
        Ok(())
    }
}

/// 一条用例声明：执行体名 + 参数化口径。
#[derive(Clone, Debug)]
pub struct CaseSpec {
    /// 用例名（报告行 / 基线记录定位用，须唯一）。
    pub name: String,
    /// 归属子系统区域（覆盖率场景与归档分组用）。
    pub area: String,
    /// 消费层。
    pub layer: Layer,
    /// 执行体登记名（`prop::property` / `fuzz::target` 等）。
    pub executor: String,
    /// 权重格式（`format_roundtrip` 等格式相关执行体消费）。
    pub format: Option<FormatKind>,
    /// 形状覆盖（`weight_shard` 等形状相关执行体消费）。
    pub shape: Option<Vec<usize>>,
    /// 算子名覆盖（`dispatch_select` 消费）。
    pub op: Option<String>,
    /// 采样轮次；`None` 回退缺省。
    pub rounds: Option<u64>,
    /// 暖身轮次；`None` 回退缺省。
    pub warmup: Option<u64>,
    /// 确定性种子；`None` 回退缺省。
    pub seed: Option<u64>,
    /// 属性抽样数；`None` 回退缺省。
    pub samples: Option<u64>,
    /// 模糊变异轮数；`None` 回退缺省。
    pub mutations: Option<u64>,
    /// 每轮操作数口径覆盖；`None` 用执行体自报。
    pub ops: Option<u64>,
    /// 每轮搬运字节口径覆盖；`None` 用执行体自报。
    pub bytes: Option<u64>,
}

impl CaseSpec {
    /// 三级回退：用例显式 > 档案缺省 > 兜底值；是否下限 1 由调用方按需 `.max(1)`。
    fn resolve(field: Option<u64>, default: Option<u64>, fallback: u64) -> u64 {
        field.or(default).unwrap_or(fallback)
    }

    /// 采样轮次：用例 > 档案缺省 > 门禁 `bench.iterations`；至少 1。
    pub fn rounds(&self, defaults: &Defaults) -> u64 {
        Self::resolve(
            self.rounds,
            defaults.rounds,
            GateConfig::resolved().bench.iterations,
        )
        .max(1)
    }

    /// 暖身轮次：用例 > 档案缺省 > 门禁 `bench.warmup`。
    pub fn warmup(&self, defaults: &Defaults) -> u64 {
        Self::resolve(
            self.warmup,
            defaults.warmup,
            GateConfig::resolved().bench.warmup,
        )
    }

    /// 确定性种子：用例 > 档案缺省 > 内置 0x5EED。
    pub fn seed(&self, defaults: &Defaults) -> u64 {
        Self::resolve(self.seed, defaults.seed, DEFAULT_SEED)
    }

    /// 属性抽样数：用例 > 档案缺省 > 内置 24；至少 1。
    pub fn samples(&self, defaults: &Defaults) -> u64 {
        Self::resolve(self.samples, defaults.samples, DEFAULT_SAMPLES).max(1)
    }
}

/// 档案级缺省口径：用例未显式声明时先回退到这里，再回退门禁 / 内置缺省。
#[derive(Clone, Copy, Debug, Default)]
pub struct Defaults {
    /// 基准暖身轮次；`None` 回退门禁 `bench.warmup`。
    pub warmup: Option<u64>,
    /// 基准采样轮次；`None` 回退门禁 `bench.iterations`。
    pub rounds: Option<u64>,
    /// 属性 / 模糊确定性种子；`None` 回退内置 0x5EED。
    pub seed: Option<u64>,
    /// 属性抽查抽样数；`None` 回退内置 24。
    pub samples: Option<u64>,
}

pub const DEFAULT_SEED: u64 = 0x5EED;
pub const DEFAULT_SAMPLES: u64 = 24;

/// 装配完成的用例档案。
#[derive(Clone, Debug, Default)]
pub struct CaseArchive {
    /// 档案级缺省口径。
    pub defaults: Defaults,
    /// 用例声明（档案顺序即报告顺序）。
    pub cases: Vec<CaseSpec>,
}

impl CaseArchive {
    /// 从随仓档案装载；`LLM_TEST_ARCHIVE` 可指向外部档案（优先于随仓）。
    pub fn load() -> Result<Self, String> {
        let path = archive_path();
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::parse(&text)
    }

    /// 解析并校验档案文本：键白名单 + 必填字段 + 层名闭集 + 用例名唯一。
    pub fn parse(text: &str) -> Result<Self, String> {
        let table: Table = toml::from_str(text).map_err(|e| format!("toml: {e}"))?;
        reject_unknown(&table, &["meta", "defaults", "cases"], "archive")?;
        let defaults = defaults_of(table.get("defaults"))?;
        let mut names = Vec::new();
        let cases = match table.get("cases") {
            None => Vec::new(),
            Some(Value::Array(list)) => list
                .iter()
                .map(|item| {
                    let spec = case_of(item.as_table().ok_or("case must be a table")?)?;
                    if !spec.layer.executors().contains(&spec.executor.as_str()) {
                        return Err(format!(
                            "case {:?}: executor {:?} is not registered for layer {:?}",
                            spec.name, spec.executor, spec.layer
                        ));
                    }
                    if names.contains(&spec.name) {
                        return Err(format!("duplicate case name {:?}", spec.name));
                    }
                    names.push(spec.name.clone());
                    Ok(spec)
                })
                .collect::<Result<Vec<_>, _>>()?,
            Some(_) => return Err("cases must be an array".to_owned()),
        };
        Ok(Self { defaults, cases })
    }

    /// 取某层的全部用例（档案顺序）。
    pub fn layer(&self, layer: Layer) -> Vec<&CaseSpec> {
        self.cases.iter().filter(|c| c.layer == layer).collect()
    }

    /// 按用例名定位（报告行归档回查用）。
    pub fn named(&self, name: &str) -> Option<&CaseSpec> {
        self.cases.iter().find(|c| c.name == name)
    }
}

/// 段内键白名单校验；未知键按段名报错。
fn reject_unknown(table: &Table, known: &[&str], label: &str) -> Result<(), String> {
    for key in table.keys() {
        if !known.contains(&key.as_str()) {
            return Err(format!("{label}: unknown key '{key}'"));
        }
    }
    Ok(())
}

/// 取根表下的某段表；缺段或非表返回 `None`。
fn section<'a>(table: &'a Table, name: &str) -> Option<&'a Table> {
    table.get(name).and_then(|v| v.as_table())
}

/// 字符串取值；非字符串返回 `None`。
fn str_at(table: &Table, key: &str) -> Option<String> {
    table.get(key).and_then(|v| v.as_str()).map(str::to_owned)
}

/// 浮点取值；整数兼容降级为浮点。
pub(crate) fn f64_at(table: &Table, key: &str) -> Option<f64> {
    table
        .get(key)
        .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
}

/// 布尔取值。
#[cfg(test)]
pub(crate) fn bool_at(table: &Table, key: &str) -> Option<bool> {
    table.get(key).and_then(|v| v.as_bool())
}

/// 字符串取值；非字符串返回 `None`。
#[cfg(test)]
pub(crate) fn text_at_opt(table: &Table, key: &str) -> Option<String> {
    table.get(key).and_then(|v| v.as_str()).map(str::to_owned)
}

/// 无符号整数取值；负值或越界返回 `None`。
fn u64_at(table: &Table, key: &str) -> Option<u64> {
    table
        .get(key)
        .and_then(|v| v.as_integer())
        .and_then(|i| i.try_into().ok())
}

/// 解码十六进制字节串；奇数长度 / 非法字符报错。空串解码为空字节列表。
fn decode_hex(hex: &str) -> Result<Vec<u8>, String> {
    let hex = hex.trim();
    if !hex.len().is_multiple_of(2) {
        return Err(format!("hex {hex:?} has odd length"));
    }
    (0..hex.len())
        .step_by(2)
        .map(|i| {
            u8::from_str_radix(&hex[i..i + 2], 16).map_err(|cause| format!("hex {hex:?}: {cause}"))
        })
        .collect()
}

/// 十六进制字节串列表取值；元素须为字符串，缺键返回 `None`。
fn hex_list(table: &Table, key: &str) -> Result<Option<Vec<Vec<u8>>>, String> {
    match table.get(key) {
        None => Ok(None),
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let text = item
                    .as_str()
                    .ok_or_else(|| format!("fuzz.{key} entries must be hex strings"))?;
                out.push(decode_hex(text)?);
            }
            Ok(Some(out))
        }
        Some(_) => Err(format!("fuzz.{key} must be an array of hex strings")),
    }
}

/// 单个十六进制字节串取值；缺键返回 `None`。
fn hex_bytes(table: &Table, key: &str) -> Result<Option<Vec<u8>>, String> {
    match table.get(key) {
        None => Ok(None),
        Some(Value::String(text)) => decode_hex(text).map(Some),
        Some(_) => Err(format!("fuzz.{key} must be a hex string")),
    }
}

/// 从根清单 `package.metadata.paths` 段取档案锚点；缺段 / 缺键 / 非字符串回退约定路径。
///
/// 与主 crate `meta::ArchivePaths` 同一约定：清单只登记相对路径，档案本体落 `.cargo/`。
fn archive_anchor(key: &str, fallback: &str) -> std::path::PathBuf {
    let path = std::fs::read_to_string(manifest_path())
        .ok()
        .and_then(|text| toml::from_str::<Table>(&text).ok())
        .and_then(|root| {
            root.get("package")
                .and_then(|v| v.as_table())
                .and_then(|pkg| pkg.get("metadata"))
                .and_then(|v| v.as_table())
                .and_then(|meta| meta.get("paths"))
                .and_then(|v| v.as_table())
                .and_then(|paths| paths.get(key))
                .and_then(|v| v.as_str())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| fallback.to_owned());
    workspace_root().join(path)
}

/// 用例档案定位：`LLM_TEST_ARCHIVE` 优先，否则经清单锚点 `test_archive` 取随仓档案。
fn archive_path() -> std::path::PathBuf {
    std::env::var("LLM_TEST_ARCHIVE")
        .ok()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| archive_anchor("test_archive", ARCHIVE_PATH))
}

/// 按消费它的源模块名定位场景档案（`.cargo/testkit/<module>.toml`）。
#[cfg(test)]
pub(crate) fn harness_path(name: &str) -> std::path::PathBuf {
    workspace_root()
        .join(".cargo/testkit")
        .join(format!("{name}.toml"))
}

/// 装载某模块的场景档案为 TOML 表；缺失 / 非法 TOML 报错。
#[cfg(test)]
pub(crate) fn harness_table(name: &str) -> Result<Table, String> {
    let path = harness_path(name);
    let text =
        std::fs::read_to_string(&path).map_err(|cause| format!("{}: {cause}", path.display()))?;
    toml::from_str(&text).map_err(|cause| format!("{path:?}: toml: {cause}"))
}

/// 取档案内同名子表（场景分组段）。
#[cfg(test)]
pub(crate) fn table_at<'a>(table: &'a Table, key: &str) -> Option<&'a Table> {
    table.get(key).and_then(|v| v.as_table())
}

/// 浮点数组取值；元素为整数时降级为浮点。
#[cfg(test)]
pub(crate) fn f32_array(table: &Table, key: &str) -> Option<Vec<f32>> {
    let arr = table.get(key)?.as_array()?;
    let out: Vec<f32> = arr
        .iter()
        .map(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
        .collect::<Option<Vec<_>>>()?
        .iter()
        .map(|&f| f as f32)
        .collect();
    Some(out)
}

/// 整数数组取值；负值 / 越界返回 `None`。
#[cfg(test)]
pub(crate) fn i64_array(table: &Table, key: &str) -> Option<Vec<i64>> {
    let arr = table.get(key)?.as_array()?;
    arr.iter()
        .map(|v| v.as_integer())
        .collect::<Option<Vec<_>>>()
}

const CASE_KEYS: &[&str] = &[
    "name",
    "area",
    "layer",
    "executor",
    "format",
    "shape",
    "op",
    "rounds",
    "warmup",
    "seed",
    "samples",
    "mutations",
    "ops",
    "bytes",
];
const DEFAULT_KEYS: &[&str] = &["warmup", "rounds", "seed", "samples"];

fn defaults_of(value: Option<&Value>) -> Result<Defaults, String> {
    let Some(section) = value else {
        return Ok(Defaults::default());
    };
    let section = section.as_table().ok_or("defaults must be a table")?;
    reject_unknown(section, DEFAULT_KEYS, "defaults")?;
    Ok(Defaults {
        warmup: u64_at(section, "warmup"),
        rounds: u64_at(section, "rounds"),
        seed: u64_at(section, "seed"),
        samples: u64_at(section, "samples"),
    })
}

fn case_of(table: &Table) -> Result<CaseSpec, String> {
    reject_unknown(table, CASE_KEYS, "case")?;
    let name = required_text(table, "name")?;
    let layer = Layer::parse(&required_text(table, "layer")?)?;
    let format = match text_at(table, "format")? {
        None => None,
        Some(s) => Some(kind_of(&s).ok_or_else(|| format!("case {name:?}: unknown format {s:?}"))?),
    };
    let shape = match table.get("shape") {
        None => None,
        Some(v) => {
            let dims = v.as_array().ok_or("shape must be an array")?;
            let mut out = Vec::with_capacity(dims.len());
            for d in dims {
                let n = d
                    .as_integer()
                    .filter(|n| *n > 0)
                    .ok_or("shape entries must be positive integers")?;
                out.push(n as usize);
            }
            Some(out)
        }
    };
    Ok(CaseSpec {
        area: required_text(table, "area")?,
        executor: required_text(table, "executor")?,
        op: text_at(table, "op")?,
        rounds: u64_at(table, "rounds"),
        warmup: u64_at(table, "warmup"),
        seed: u64_at(table, "seed"),
        samples: u64_at(table, "samples"),
        mutations: u64_at(table, "mutations"),
        ops: u64_at(table, "ops"),
        bytes: u64_at(table, "bytes"),
        name,
        layer,
        format,
        shape,
    })
}

fn text_at(table: &Table, key: &str) -> Result<Option<String>, String> {
    match table.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_str()
            .map(|s| Some(s.to_owned()))
            .ok_or_else(|| format!("{key} must be a string")),
    }
}

fn required_text(table: &Table, key: &str) -> Result<String, String> {
    text_at(table, key)?.ok_or_else(|| format!("case missing required key {key:?}"))
}

/// 档案格式短名 → 格式族；短名口径以 [`FormatKind::short_name`] 为单一事实源。
fn kind_of(name: &str) -> Option<FormatKind> {
    const KINDS: [FormatKind; 5] = [
        FormatKind::L2m,
        FormatKind::SafeTensors,
        FormatKind::Gguf,
        FormatKind::Torch,
        FormatKind::Numpy,
    ];
    KINDS.into_iter().find(|k| k.short_name() == name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm::rstest;

    fn parse_table(text: &str) -> Table {
        toml::from_str(text).expect("valid toml")
    }

    rstest!(default_config_valid, [] {
        let config = GateConfig::default();
        config.validate().expect("built-in defaults validate");
        assert_eq!(config.bench.archive_dir, "target/bench");
        assert_eq!(config.bench.regression_limit, 0.20);
        assert_eq!(config.bench.warmup, 100);
        assert_eq!(config.bench.iterations, 1000);
        assert_eq!(config.iai.iterations, 100);
        assert_eq!(config.cov.line_floor_pct, 55.0);
    });

    rstest!(table_overrides_sections, [] {
        let table = parse_table(
            r#"
            [bench]
            archive_dir = "target/bench-custom"
            regression_limit = 0.10
            warmup = 50
            iterations = 500
            [iai]
            iterations = 200
            [cov]
            line_floor_pct = 60.5
            [mutants]
            kill_floor_pct = 65.0
            "#,
        );
        let config = GateConfig::from_table(&table).expect("sections assemble");
        assert_eq!(config.bench.archive_dir, "target/bench-custom");
        assert_eq!(config.bench.regression_limit, 0.10);
        assert_eq!(config.bench.warmup, 50);
        assert_eq!(config.bench.iterations, 500);
        assert_eq!(config.iai.iterations, 200);
        assert_eq!(config.cov.line_floor_pct, 60.5);
        assert_eq!(config.mutants.kill_floor_pct, 65.0);
        config.validate().expect("overrides validate");
    });

    rstest!(unknown_key_rejected, [] {
        let table = parse_table(
            r#"
            [bench]
            nosuch = 1
            "#,
        );
        assert!(GateConfig::from_table(&table).is_err());
    });

    rstest!(limit_out_of_range_rejected, [] {
        let table = parse_table(
            r#"
            [bench]
            regression_limit = 1.5
            "#,
        );
        let config = GateConfig::from_table(&table).expect("assembles");
        assert!(config.validate().is_err());
    });

    rstest!(floor_out_of_range_rejected, [] {
        let table = parse_table(
            r#"
            [cov]
            line_floor_pct = 120
            "#,
        );
        let config = GateConfig::from_table(&table).expect("assembles");
        assert!(config.validate().is_err());
    });

    rstest!(shipped_config_loads_and_validates, [] {
        let config = GateConfig::load().expect("shipped gate archive loads");
        config.validate().expect("shipped config valid");
    });

    // ── fuzz 独立档案 ──

    rstest!(fuzz_defaults_validate, [] {
        let fuzz = FuzzGate::default();
        fuzz.validate().expect("built-in fuzz defaults validate");
        assert_eq!(fuzz.runs, 2000);
        assert_eq!(fuzz.max_total_time, 30);
        assert_eq!(fuzz.fuzz_dir, "fuzz");
        assert_eq!(fuzz.corpus_dir, "fuzz/corpus");
        assert_eq!(fuzz.artifact_dir, "fuzz/artifacts");
        assert_eq!(fuzz.mutations, 8);
        assert_eq!(fuzz.seed, 0xF00D);
        assert_eq!(fuzz.shrink_budget, 256);
        assert_eq!(fuzz.stack_ops, 3);
        assert_eq!(fuzz.operators.len(), 7);
        assert_eq!(fuzz.seeds.len(), 6);
        assert_eq!(fuzz.interesting.len(), 12);
        assert_eq!(fuzz.dictionary.len(), 8);
    });

    rstest!(fuzz_table_overrides_top_level_keys, [] {
        let table = parse_table(
            "runs = 400\nmax_total_time = 10\nfuzz_dir = \"fuzz-ci\"\ncorpus_dir = \"out/corpus\"\nartifact_dir = \"out/fuzz\"\n",
        );
        let fuzz = FuzzGate::from_table(&table).expect("assembles");
        assert_eq!(fuzz.runs, 400);
        assert_eq!(fuzz.max_total_time, 10);
        assert_eq!(fuzz.fuzz_dir, "fuzz-ci");
        assert_eq!(fuzz.corpus_dir, "out/corpus");
        assert_eq!(fuzz.artifact_dir, "out/fuzz");
        fuzz.validate().expect("overrides validate");
    });

    rstest!(fuzz_unknown_key_rejected, [] {
        let table = parse_table("runs = 100\nnosuch = 1\n");
        assert!(FuzzGate::from_table(&table).is_err());
    });

    rstest!(fuzz_zero_rounds_and_empty_dir_rejected, [] {
        // 装配期 `runs` 经 `.max(1)` 钳制；0 值防御分支直接在结构上构造测校验。
        let zero_runs = FuzzGate {
            runs: 0,
            ..FuzzGate::default()
        };
        assert!(zero_runs.validate().is_err());
        let empty_dir = FuzzGate {
            fuzz_dir: String::new(),
            corpus_dir: String::new(),
            artifact_dir: String::new(),
            ..FuzzGate::default()
        };
        assert!(empty_dir.validate().is_err());
    });

    rstest!(shipped_fuzz_archive_loads_and_validates, [] {
        let fuzz = FuzzGate::load().expect("shipped fuzz archive loads");
        fuzz.validate().expect("shipped fuzz config valid");
    });

    rstest!(fuzz_table_parses_offline_and_hex_fixtures, [] {
        let table = parse_table(
            "mutations = 16\nseed = 42\nshrink_budget = 64\nstack_ops = 2\n\
             seeds = [\"4142\", \"\"]\ninteresting = \"01ff\"\ndictionary = [\"5b\"]\n\
             [operators]\nbitflip = 9\n",
        );
        let fuzz = FuzzGate::from_table(&table).expect("assembles");
        assert_eq!(fuzz.mutations, 16);
        assert_eq!(fuzz.seed, 42);
        assert_eq!(fuzz.shrink_budget, 64);
        assert_eq!(fuzz.stack_ops, 2);
        assert_eq!(fuzz.operators.len(), 1);
        assert_eq!(fuzz.operators[0].name, "bitflip");
        assert_eq!(fuzz.operators[0].weight, 9);
        assert_eq!(fuzz.seeds, vec![vec![0x41, 0x42], Vec::<u8>::new()]);
        assert_eq!(fuzz.interesting, vec![0x01, 0xFF]);
        assert_eq!(fuzz.dictionary, vec![vec![0x5B]]);
        fuzz.validate().expect("fixtures validate");
    });

    rstest!(fuzz_unknown_operator_rejected, [] {
        let table = parse_table("[operators]\nbogus = 3\n");
        let fuzz = FuzzGate::from_table(&table).expect("assembles");
        assert!(fuzz.validate().is_err());
    });

    rstest!(fuzz_empty_fixture_rejected, [] {
        let no_interesting = FuzzGate {
            interesting: Vec::new(),
            ..FuzzGate::default()
        };
        assert!(no_interesting.validate().is_err());
        let no_dictionary = FuzzGate {
            dictionary: Vec::new(),
            ..FuzzGate::default()
        };
        assert!(no_dictionary.validate().is_err());
    });

    rstest!(fuzz_hex_odd_length_rejected, [] {
        let table = parse_table("interesting = \"abc\"\n");
        assert!(FuzzGate::from_table(&table).is_err());
    });

    // ── 用例编排档案 ──

    rstest!(shipped_case_archive_loads, [] {
        let archive = CaseArchive::load().expect("shipped case archive");
        assert!(!archive.cases.is_empty());
        for layer in [Layer::Bench, Layer::Iai, Layer::Prop, Layer::Fuzz] {
            assert!(!archive.layer(layer).is_empty(), "layer {layer:?} has cases");
        }
    });

    rstest!(case_archive_unknown_key_rejected, [] {
        assert!(CaseArchive::parse("[[cases]]\nname=\"x\"\narea=\"a\"\nlayer=\"bench\"\nexecutor=\"shape_arithmetic\"\nbogus=1\n").is_err());
        assert!(CaseArchive::parse("[bogus]\nx=1\n").is_err());
    });

    rstest!(case_archive_duplicate_name_rejected, [] {
        let text = "[[cases]]\nname=\"x\"\narea=\"a\"\nlayer=\"bench\"\nexecutor=\"shape_arithmetic\"\n[[cases]]\nname=\"x\"\narea=\"a\"\nlayer=\"iai\"\nexecutor=\"shape_arithmetic\"\n";
        assert!(CaseArchive::parse(text).is_err());
    });

    rstest!(case_archive_layer_executor_mismatch_rejected, [] {
        let text = "[[cases]]\nname=\"x\"\narea=\"a\"\nlayer=\"prop\"\nexecutor=\"format_roundtrip\"\n";
        assert!(CaseArchive::parse(text).is_err());
        let text = "[[cases]]\nname=\"x\"\narea=\"a\"\nlayer=\"bench\"\nexecutor=\"no_such\"\n";
        assert!(CaseArchive::parse(text).is_err());
    });

    rstest!(case_archive_defaults_gate_fallback, [] {
        let archive = CaseArchive::parse(
            "[[cases]]\nname=\"x\"\narea=\"a\"\nlayer=\"bench\"\nexecutor=\"shape_arithmetic\"\nrounds=7\n",
        )
        .expect("parse");
        let case = &archive.cases[0];
        assert_eq!(case.rounds(&archive.defaults), 7);
        assert_eq!(
            case.warmup(&archive.defaults),
            GateConfig::resolved().bench.warmup
        );
    });

    // ── 泄漏 / 生命周期门禁 ──

    use llm::alloc::{measure, CountingAlloc};

    /// 门禁裁决结果。
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum LeakVerdict {
        /// 全部窗口平衡且跨轮存活未增长；附实际轮次。
        Balanced { rounds: usize },
        /// 计数分配器未安装：跳过取证，不计通过也不计失败。
        SkippedInactive,
        /// 检出泄漏 / 生命周期越界，附首轮失配原因。
        Violation(String),
    }

    /// 按 leak 门禁配置跑多轮同一闭包并裁决；分配器未安装时回退跳过，不空过。
    fn run_leak_gate<F, R>(round: F) -> LeakVerdict
    where
        F: Fn() -> R,
    {
        let cfg = GateConfig::resolved();
        let mut rounds = Vec::with_capacity(cfg.leak.rounds as usize);
        for _ in 0..cfg.leak.rounds {
            let Some((stats, _)) = measure(&round) else {
                return LeakVerdict::SkippedInactive;
            };
            rounds.push(stats);
        }

        if let Err(cause) = check_rounds(&rounds, cfg.leak.survival_slack) {
            return LeakVerdict::Violation(cause);
        }
        for (index, stats) in rounds.iter().enumerate() {
            if let Err(cause) = check_window(stats, cfg.leak.survival_slack) {
                return LeakVerdict::Violation(format!("round {index}: {cause}"));
            }
        }
        LeakVerdict::Balanced {
            rounds: rounds.len(),
        }
    }

    fn stats(alloc: usize, free: usize) -> AllocStats {
        AllocStats {
            alloc_count: alloc,
            free_count: free,
            requested_bytes: 0,
        }
    }

    rstest!(window_balanced_passes, [] {
        assert!(check_window(&stats(4, 4), 0).is_ok());
    });

    rstest!(window_leftover_within_slack_passes, [] {
        assert!(check_window(&stats(3, 2), 1).is_ok());
    });

    rstest!(window_leak_is_flagged, [] {
        let err = check_window(&stats(5, 3), 0).expect_err("allocated-but-not-freed leaks");
        assert!(err.contains("leaks 2"));
    });

    rstest!(rounds_stable_survival_passes, [] {
        let rounds = vec![stats(2, 2), stats(2, 2), stats(2, 2)];
        assert!(check_rounds(&rounds, 0).is_ok());
    });

    rstest!(rounds_growing_survival_is_flagged, [] {
        let rounds = vec![stats(2, 2), stats(4, 2), stats(6, 2)];
        let err = check_rounds(&rounds, 0).expect_err("survival accumulates across rounds");
        assert!(err.contains("grew by 2"));
    });

    rstest!(inactive_allocator_skips_gate, [] {
        // lib 测试树不替换全局分配器：裁决必须回退跳过，不得伪零分配通过。
        assert!(!CountingAlloc::is_active());
        let verdict = run_leak_gate(|| ());
        assert_eq!(verdict, LeakVerdict::SkippedInactive);
    });

    rstest!(window_free_exceeds_alloc_is_rejected, [] {
        // 倒挂快照：释放多于分配，属计数错乱，先于泄漏判定拒绝。
        let err = check_window(&stats(2, 3), 0).expect_err("free exceeds alloc");
        assert!(err.contains("exceeds alloc"));
    });

    rstest!(rounds_empty_and_within_slack_pass, [] {
        assert!(check_rounds(&[], 0).is_ok());
        // 首轮基线存活 0，次轮残留 1，余量 1 内放行。
        let rounds = vec![stats(2, 2), stats(3, 2)];
        assert!(check_rounds(&rounds, 1).is_ok());
    });

    rstest!(layer_parse_name_round_trip_and_unknown_rejected, [] {
        for name in ["bench", "iai", "prop", "fuzz"] {
            let layer = Layer::parse(name).expect("closed-set layer");
            assert_eq!(layer.name(), name);
        }
        assert!(Layer::parse("cuda").is_err());
        assert!(Layer::Bench.executors().contains(&"shape_arithmetic"));
        assert!(Layer::Prop.executors().contains(&"numel_shrinks"));
    });

    rstest!(validate_rejects_kill_floor_and_zero_rounds, [] {
        let kill = parse_table("[mutants]\nkill_floor_pct = 120\n");
        assert!(GateConfig::from_table(&kill).expect("assembles").validate().is_err());
        let warmup = parse_table("[bench]\nwarmup = 0\n");
        assert!(GateConfig::from_table(&warmup).expect("assembles").validate().is_err());
        let iterations = parse_table("[bench]\niterations = 0\n");
        assert!(GateConfig::from_table(&iterations).expect("assembles").validate().is_err());
    });

    rstest!(archive_layer_filter_and_named_lookup, [] {
        let text = "[[cases]]\nname=\"x\"\narea=\"a\"\nlayer=\"bench\"\nexecutor=\"shape_arithmetic\"\n[[cases]]\nname=\"p\"\narea=\"b\"\nlayer=\"prop\"\nexecutor=\"numel_shrinks\"\n";
        let archive = CaseArchive::parse(text).expect("parse");
        assert_eq!(archive.layer(Layer::Bench).len(), 1);
        assert_eq!(archive.layer(Layer::Prop).len(), 1);
        assert_eq!(archive.named("x").expect("hit").name, "x");
        assert!(archive.named("nope").is_none());
    });

    rstest!(case_spec_falls_back_to_defaults_and_floor, [] {
        let archive = CaseArchive::parse(
            "[[cases]]\nname=\"x\"\narea=\"a\"\nlayer=\"bench\"\nexecutor=\"shape_arithmetic\"\n",
        )
        .expect("parse");
        let spec = &archive.cases[0];
        assert_eq!(spec.seed(&archive.defaults), DEFAULT_SEED);
        assert_eq!(spec.samples(&archive.defaults), DEFAULT_SAMPLES);
        // 抽样下限 ≥ 1：显式 0 抬到 1。
        let mut floored = spec.clone();
        floored.samples = Some(0);
        assert_eq!(floored.samples(&archive.defaults), 1);
    });

    rstest!(archive_rejects_unknown_format_and_nonpositive_shape, [] {
        let unknown_format =
            "[[cases]]\nname=\"x\"\narea=\"a\"\nlayer=\"bench\"\nexecutor=\"format_roundtrip\"\nformat=\"bogus\"\n";
        assert!(CaseArchive::parse(unknown_format).is_err());
        let nonpositive_shape =
            "[[cases]]\nname=\"x\"\narea=\"a\"\nlayer=\"bench\"\nexecutor=\"weight_shard\"\nshape=[0]\n";
        assert!(CaseArchive::parse(nonpositive_shape).is_err());
        let missing_required = "[[cases]]\narea=\"a\"\nlayer=\"bench\"\nexecutor=\"shape_arithmetic\"\n";
        assert!(CaseArchive::parse(missing_required).is_err());
    });

    rstest!(f64_at_coerces_integer, [] {
        let table = parse_table("v = 3");
        assert_eq!(f64_at(&table, "v"), Some(3.0));
        assert_eq!(f64_at(&table, "missing"), None);
    });
}
