//! 用例编排档案：`.cargo/testkit/test.toml` 声明式登记跨层用例，**加一条配置即加一个测试**。
//!
//! 分工对齐参考实现：执行体（夹具 / 不变量 / 模糊靶）在 Rust 侧按名登记一次，形状、格式、
//! 轮次、暖身、种子、抽样数与工作量口径全部来自档案；新增用例只写 `[[cases]]`，不改代码。
//! 档案经 [`TestArchive::load`] 在运行期读取（改配置下一次运行即生效），键白名单校验，
//! 未知键、重复用例名与非法层名一律报错而非静默忽略。
//!
//! 层名闭集：`bench`（wall-clock 基准）/ `iai`（确定性基准）/ `prop`（属性抽查）/
//! `fuzz`（脏字节靶）。`bench` / `iai` 由 `#[ignore]` 入口在 release 下触发，报告行经
//! [`crate::baseline`] 建档与回归裁决；`prop` / `fuzz` 随常规 `cargo test` 运行。

use std::path::{Path, PathBuf};

use llm2::format::FormatKind;
use toml::Value;

/// 档案相对仓库根的路径；与门禁口径同根（根清单 `[package.metadata.gate]`）。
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
            other => Err(format!("unknown case layer {other:?}")),
        }
    }
}

/// 缺省口径：用例未显式声明时回退到这里。
#[derive(Clone, Copy, Debug)]
pub struct Defaults {
    /// 基准暖身轮次（不计入样本）。
    pub warmup: u64,
    /// 基准采样轮次。
    pub rounds: u64,
    /// 属性 / 模糊确定性种子。
    pub seed: u64,
    /// 属性抽查抽样数。
    pub samples: u64,
    /// 模糊每种子变异轮数。
    pub mutations: u64,
}

impl Default for Defaults {
    fn default() -> Self {
        Self {
            warmup: 3,
            rounds: 64,
            seed: 0x5EED,
            samples: 24,
            mutations: 8,
        }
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
    /// 执行体登记名（`cases::boundary` / `prop::property` / `fuzz::target`）。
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
    /// 采样轮次（回退缺省）。
    pub fn rounds(&self, defaults: &Defaults) -> u64 {
        self.rounds.unwrap_or(defaults.rounds).max(1)
    }

    /// 暖身轮次（回退缺省）。
    pub fn warmup(&self, defaults: &Defaults) -> u64 {
        self.warmup.unwrap_or(defaults.warmup)
    }

    /// 确定性种子（回退缺省）。
    pub fn seed(&self, defaults: &Defaults) -> u64 {
        self.seed.unwrap_or(defaults.seed)
    }

    /// 属性抽样数（回退缺省，至少 1）。
    pub fn samples(&self, defaults: &Defaults) -> u64 {
        self.samples.unwrap_or(defaults.samples).max(1)
    }

    /// 模糊变异轮数（回退缺省，至少 1）。
    pub fn mutations(&self, defaults: &Defaults) -> u64 {
        self.mutations.unwrap_or(defaults.mutations).max(1)
    }
}

/// 装配完成的用例档案。
#[derive(Clone, Debug, Default)]
pub struct TestArchive {
    /// 缺省口径。
    pub defaults: Defaults,
    /// 用例声明（档案顺序即报告顺序）。
    pub cases: Vec<CaseSpec>,
}

impl TestArchive {
    /// 从随仓档案装载；`LLM2_TEST_ARCHIVE` 可指向外部档案（优先于随仓）。
    pub fn load() -> Result<Self, String> {
        let path = std::env::var("LLM2_TEST_ARCHIVE")
            .ok()
            .map(PathBuf::from)
            .unwrap_or_else(|| root().join(ARCHIVE_PATH));
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::parse(&text)
    }

    /// 解析并校验档案文本：键白名单 + 必填字段 + 层名闭集 + 用例名唯一。
    pub fn parse(text: &str) -> Result<Self, String> {
        let table: toml::Table = toml::from_str(text).map_err(|e| format!("toml: {e}"))?;
        for key in table.keys() {
            if !matches!(key.as_str(), "meta" | "defaults" | "cases") {
                return Err(format!("unknown archive section {key:?}"));
            }
        }
        let defaults = match table.get("defaults") {
            Some(v) => defaults_of(v.as_table().ok_or("defaults must be a table")?)?,
            None => Defaults::default(),
        };
        let mut cases = Vec::new();
        if let Some(list) = table.get("cases") {
            for item in list.as_array().ok_or("cases must be an array")? {
                let spec = case_of(item.as_table().ok_or("case must be a table")?)?;
                if cases.iter().any(|c: &CaseSpec| c.name == spec.name) {
                    return Err(format!("duplicate case name {:?}", spec.name));
                }
                cases.push(spec);
            }
        }
        Ok(Self { defaults, cases })
    }

    /// 取某层的全部用例（档案顺序）。
    pub fn layer(&self, layer: Layer) -> Vec<&CaseSpec> {
        self.cases.iter().filter(|c| c.layer == layer).collect()
    }
}

/// 仓库根（testkit 的上级目录），与门禁口径同一锚点。
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("testkit sits under the workspace root")
        .to_path_buf()
}

const DEFAULT_KEYS: &[&str] = &["warmup", "rounds", "seed", "samples", "mutations"];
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

fn reject_unknown(
    table: &toml::map::Map<String, Value>,
    keys: &[&str],
    what: &str,
) -> Result<(), String> {
    for key in table.keys() {
        if !keys.contains(&key.as_str()) {
            return Err(format!("unknown {what} key {key:?}"));
        }
    }
    Ok(())
}

fn uint(table: &toml::map::Map<String, Value>, key: &str) -> Result<Option<u64>, String> {
    match table.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_integer()
            .filter(|n| *n >= 0)
            .map(|n| Some(n as u64))
            .ok_or_else(|| format!("{key} must be a non-negative integer")),
    }
}

fn text(table: &toml::map::Map<String, Value>, key: &str) -> Result<Option<String>, String> {
    match table.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_str()
            .map(|s| Some(s.to_string()))
            .ok_or_else(|| format!("{key} must be a string")),
    }
}

fn required(table: &toml::map::Map<String, Value>, key: &str) -> Result<String, String> {
    text(table, key)?.ok_or_else(|| format!("case missing required key {key:?}"))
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

fn defaults_of(table: &toml::map::Map<String, Value>) -> Result<Defaults, String> {
    reject_unknown(table, DEFAULT_KEYS, "defaults")?;
    let base = Defaults::default();
    Ok(Defaults {
        warmup: uint(table, "warmup")?.unwrap_or(base.warmup),
        rounds: uint(table, "rounds")?.unwrap_or(base.rounds).max(1),
        seed: uint(table, "seed")?.unwrap_or(base.seed),
        samples: uint(table, "samples")?.unwrap_or(base.samples).max(1),
        mutations: uint(table, "mutations")?.unwrap_or(base.mutations).max(1),
    })
}

fn case_of(table: &toml::map::Map<String, Value>) -> Result<CaseSpec, String> {
    reject_unknown(table, CASE_KEYS, "case")?;
    let name = required(table, "name")?;
    let format = match text(table, "format")? {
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
        area: required(table, "area")?,
        layer: Layer::parse(&required(table, "layer")?)?,
        executor: required(table, "executor")?,
        name,
        format,
        shape,
        op: text(table, "op")?,
        rounds: uint(table, "rounds")?,
        warmup: uint(table, "warmup")?,
        seed: uint(table, "seed")?,
        samples: uint(table, "samples")?,
        mutations: uint(table, "mutations")?,
        ops: uint(table, "ops")?,
        bytes: uint(table, "bytes")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm2::rstest;

    rstest!(shipped_archive_loads, [] {
        let archive = TestArchive::load().expect("shipped test archive");
        assert!(!archive.cases.is_empty());
        for layer in [Layer::Bench, Layer::Iai, Layer::Prop, Layer::Fuzz] {
            assert!(!archive.layer(layer).is_empty(), "layer {layer:?} has cases");
        }
    });

    rstest!(unknown_key_rejected, [] {
        assert!(TestArchive::parse("[[cases]]\nname=\"x\"\narea=\"a\"\nlayer=\"bench\"\nexecutor=\"e\"\nbogus=1\n").is_err());
        assert!(TestArchive::parse("[bogus]\nx=1\n").is_err());
    });

    rstest!(duplicate_name_rejected, [] {
        let text = "[[cases]]\nname=\"x\"\narea=\"a\"\nlayer=\"bench\"\nexecutor=\"e\"\n[[cases]]\nname=\"x\"\narea=\"a\"\nlayer=\"iai\"\nexecutor=\"e\"\n";
        assert!(TestArchive::parse(text).is_err());
    });

    rstest!(defaults_fallback, [] {
        let archive = TestArchive::parse(
            "[defaults]\nrounds=7\n[[cases]]\nname=\"x\"\narea=\"a\"\nlayer=\"bench\"\nexecutor=\"e\"\n",
        )
        .expect("parse");
        let case = &archive.cases[0];
        assert_eq!(case.rounds(&archive.defaults), 7);
        assert_eq!(case.warmup(&archive.defaults), Defaults::default().warmup);
    });
}
