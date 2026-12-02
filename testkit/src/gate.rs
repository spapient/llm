//! 测试门禁与用例编排的配置单源：两份随仓档案在这里装配为 typed 结构。
//!
//! - **门禁口径**：`.cargo/testkit/gate.toml` → [`GateConfig`]（轮次、归档目录、回归容差、
//!   覆盖下限）。缺失字段回退内置默认，装载即校验不变量；经 [`OnceLock`] 只读缓存。
//! - **用例编排**：`.cargo/testkit/test.toml` → [`CaseArchive`]（`[[cases]]` 声明 bench / iai /
//!   prop / fuzz 四层用例；形状、格式、算子名、轮次、暖身、种子与工作量口径全部配置化）。
//!   运行期读档，改配置下一次运行即生效；`LLM_TEST_ARCHIVE` 可指向外部档案。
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

/// libFuzzer 阶段（`fuzz` 阶段）口径：逐靶有界运行，避免模糊进程在门禁里无限跑。
#[derive(Clone, Debug)]
pub struct FuzzGate {
    /// 每靶 `-runs=N`：有界执行轮次；≥ 1。
    pub runs: u64,
    /// 每靶 `-max_total_time=T`：墙钟上限秒数；≥ 1。
    pub max_total_time: u64,
}

/// 门禁配置全集；各子段独立装配、独立校验。
#[derive(Clone, Debug, Default)]
pub struct GateConfig {
    pub bench: BenchGate,
    pub iai: IaiGate,
    pub cov: CovGate,
    pub mutants: MutantsGate,
    pub leak: LeakGate,
    pub fuzz: FuzzGate,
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
        }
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

        let fuzz = match section(table, "fuzz") {
            Some(section) => {
                reject_unknown(section, &["runs", "max_total_time"], "fuzz")?;
                let base = FuzzGate::default();
                FuzzGate {
                    runs: u64_at(section, "runs").unwrap_or(base.runs).max(1),
                    max_total_time: u64_at(section, "max_total_time")
                        .unwrap_or(base.max_total_time)
                        .max(1),
                }
            }
            None => FuzzGate::default(),
        };

        Ok(Self {
            bench,
            iai,
            cov,
            mutants,
            leak,
            fuzz,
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
        if self.fuzz.runs == 0 || self.fuzz.max_total_time == 0 {
            return Err("fuzz.runs and fuzz.max_total_time must be >= 1".to_owned());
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

    /// 模糊变异轮数：用例 > 档案缺省 > 内置 8；至少 1。
    pub fn mutations(&self, defaults: &Defaults) -> u64 {
        Self::resolve(self.mutations, defaults.mutations, DEFAULT_MUTATIONS).max(1)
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
    /// 模糊每种子变异轮数；`None` 回退内置 8。
    pub mutations: Option<u64>,
}

pub const DEFAULT_SEED: u64 = 0x5EED;
pub const DEFAULT_SAMPLES: u64 = 24;
pub const DEFAULT_MUTATIONS: u64 = 8;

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
const DEFAULT_KEYS: &[&str] = &["warmup", "rounds", "seed", "samples", "mutations"];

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
        mutations: u64_at(section, "mutations"),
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
        assert_eq!(config.fuzz.runs, 2000);
        assert_eq!(config.fuzz.max_total_time, 30);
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
}
