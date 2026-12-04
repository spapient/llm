//! 权重装载策略档案：`.cargo/weight.toml` 是数据，本模块是装配器。
//!
//! 随仓档案编译期嵌入为内置层，运行期档案按键合并覆盖；未知键、非法数值在装载期拒绝，
//! 适配器 / 门面只取装配后的中性策略值，不各自手抄默认常量。

use crate::dtype::DType;
use crate::std::error::{FrameError, Result};
use crate::std::remote::RemoteShardSource;
use crate::std::toml::{
    self, extract, extract_array, reject_unknown, required_str, table_array, Table,
};
use crate::weight::adapter::{AdapterConfig, AdapterOp, AdapterRule};
use crate::weight::naming::{FilterConfig, FilterRule, MoveMode, NamingConfig, RemapRule};
use std::sync::OnceLock;

/// 随仓档案编译期嵌入：运行期档案缺失时的内置层。
const SHIPPED: &str = include_str!("../../.cargo/weight.toml");

const ROOT_KEYS: &[&str] = &[
    "meta", "shard", "adapter", "naming", "runtime", "lazy", "remote", "source",
];
const SHARD_KEYS: &[&str] = &["max_shard_bytes"];
const SOURCE_KEYS: &[&str] = &["kind", "path", "url", "shards"];
const SHARD_SOURCE_KEYS: &[&str] = &["url", "start", "end"];
const ADAPTER_KEYS: &[&str] = &["rules"];
const NAMING_KEYS: &[&str] = &["allow", "deny", "remap"];
const FILTER_KEYS: &[&str] = &["prefix"];
const REMAP_KEYS: &[&str] = &["kind", "from", "to", "anchor", "extra", "mode", "leaves"];
const RULE_KEYS: &[&str] = &[
    "target",
    "rename",
    "replace_anchor",
    "op",
    "axis_a",
    "axis_b",
    "dtype",
    "axis",
    "start",
    "end",
    "steps",
    "match",
];
const RUNTIME_KEYS: &[&str] = &["max_resident_bytes"];
const LAZY_KEYS: &[&str] = &["backend", "mmap_min_bytes", "mmap_max_bytes"];
const REMOTE_KEYS: &[&str] = &[
    "max_retries",
    "timeout_ms",
    "pool_max_idle",
    "chunk_bytes",
    "merge_gap",
    "disk_dir",
    "proxy",
];
const PROXY_KEYS: &[&str] = &["host", "port", "user", "pass"];

/// 分片策略：单片驻留字节上限；`0` 表示不按字节切分。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShardConfig {
    pub max_shard_bytes: usize,
}

/// 装载运行期水位：主机驻留字节软上限；`0` 表示不启用水位回退淘汰。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RuntimeConfig {
    pub max_resident_bytes: usize,
}

/// 惰性后端偏好：显式指定文件 / mmap，或按大小与平台自动解析。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LazyBackendPreference {
    /// 固定 `seek+read` 文件后端（跨平台，默认）。
    #[default]
    File,
    /// 固定整包只读 mmap 后端；非 unix 回退文件后端。
    Mmap,
    /// 自动：unix 且文件大小落在 mmap 区间内选 mmap，否则文件后端。
    Auto,
}

/// 惰性本地后端策略：偏好 + mmap 适用大小区间；阈值 `0` 对应该侧不限。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LazyConfig {
    pub backend: LazyBackendPreference,
    pub mmap_min_bytes: usize,
    pub mmap_max_bytes: usize,
}

impl LazyConfig {
    /// 按档案偏好、文件大小与平台门控解析实际后端。`unix` 由调用方按编译目标传入，便于纯函数测试。
    pub fn select(&self, file_len: usize, unix: bool) -> crate::storage::LazyBackend {
        use crate::storage::LazyBackend;
        match self.backend {
            LazyBackendPreference::File => LazyBackend::File,
            LazyBackendPreference::Mmap => {
                if unix {
                    LazyBackend::Mmap
                } else {
                    LazyBackend::File
                }
            }
            LazyBackendPreference::Auto => {
                if unix && self.in_mmap_range(file_len) {
                    LazyBackend::Mmap
                } else {
                    LazyBackend::File
                }
            }
        }
    }

    /// 文件大小是否落在 mmap 适用区间；`0` 阈值表示该侧不限。
    fn in_mmap_range(&self, len: usize) -> bool {
        (self.mmap_min_bytes == 0 || len >= self.mmap_min_bytes)
            && (self.mmap_max_bytes == 0 || len <= self.mmap_max_bytes)
    }
}

/// 权重档案来源：装配期据此选 [`crate::format`] 装载门面；未配置时走全 1.0 参考占位袋。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WeightSource {
    /// 本地整包权重档案路径（整包 / 惰性由档案 lazy 策略定）。
    File(std::path::PathBuf),
    /// 本地多分片索引路径：读索引 → 逐分片整包读入 → 按清单归并对账。
    Shard(std::path::PathBuf),
    /// 远程权重档案 URL（Range 惰性装载）。
    Remote(String),
    /// 远程多分片表：逐片 URL + 全局 `[start, end)` 区间，跨片路由拼接。
    RemoteShards(Vec<RemoteShardSource>),
}

/// 装配好的权重策略档案。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WeightConfig {
    pub shard: ShardConfig,
    pub runtime: RuntimeConfig,
    /// 惰性本地后端策略：文件 / mmap / 自动选型。
    pub lazy: LazyConfig,
    /// 远程按需后端口径：重试次数与超时。
    pub remote: crate::std::remote::RemoteConfig,
    /// 档案登记的适配器规则表，按顺序首中生效；随仓默认为空。
    pub adapter: Vec<AdapterRule>,
    /// 档案登记的路径过滤 / 改名配置；随仓默认为直通（不过滤、不改名）。
    pub naming: NamingConfig,
    /// 权重档案来源；`None` 时装配门面物化全 1.0 参考占位袋。
    pub source: Option<WeightSource>,
}

/// 解析单条适配器规则表：源名 / 可选输出名 / 命中口径（`match`，缺省 `exact`）/ 算子链
/// （`steps` 子表数组，或缺省单 `op`）；未知键 / 算子 / 精度装载期拒绝。
fn parse_rule(table: &Table) -> Result<AdapterRule> {
    reject_unknown(table, RULE_KEYS, "adapter rule")?;
    let source = required_str(table, "target", "adapter rule")?;
    let match_mode = extract::<String>(table, "match").unwrap_or_else(|| "exact".to_string());
    let steps = table_array(table, "steps");
    let ops = if steps.is_empty() {
        vec![parse_op(table)?]
    } else {
        steps
            .into_iter()
            .map(parse_op)
            .collect::<Result<Vec<AdapterOp>>>()?
    };
    let rename = extract::<String>(table, "rename");
    let replace_anchor = extract::<String>(table, "replace_anchor");
    match match_mode.as_str() {
        "exact" => {
            let output = rename.unwrap_or(source.clone());
            AdapterRule::with_ops(&source, &output, ops)
        }
        "segment" => match (rename.as_deref(), replace_anchor.as_deref()) {
            (Some(output), None) => AdapterRule::segment(&source, output, ops),
            (None, None) => AdapterRule::segment_inplace(&source, ops),
            (None, Some(anchor)) => AdapterRule::segment_replace_anchor(&source, anchor, ops),
            (Some(_), Some(_)) => Err(FrameError::Format(
                "adapter rule: `rename` and `replace_anchor` are mutually exclusive".into(),
            )),
        },
        "prefix" => {
            let output = rename.unwrap_or(source.clone());
            AdapterRule::prefix(&source, &output, ops)
        }
        other => Err(FrameError::Format(format!(
            "adapter rule: unknown match mode '{other}'"
        ))),
    }
}

/// 解析单条命名过滤规则：后代前缀匹配；未知键装载期拒绝。
fn parse_filter(table: &Table) -> Result<FilterRule> {
    reject_unknown(table, FILTER_KEYS, "naming filter")?;
    let prefix = required_str(table, "prefix", "naming filter")?;
    FilterRule::prefix(&prefix)
}

/// 解析单条改名规则：`kind` 闭集 `exact / prefix / segment / segment_move`；
/// 段结构重写另取 `anchor / extra / mode / leaves`；未知键 / 模式装载期拒绝。
fn parse_remap(table: &Table) -> Result<RemapRule> {
    reject_unknown(table, REMAP_KEYS, "naming remap")?;
    let kind = required_str(table, "kind", "naming remap")?;
    match kind.as_str() {
        "exact" => {
            let from = required_str(table, "from", "naming remap")?;
            let to = required_str(table, "to", "naming remap")?;
            RemapRule::exact(&from, &to)
        }
        "prefix" => {
            let from = required_str(table, "from", "naming remap")?;
            let to = required_str(table, "to", "naming remap")?;
            RemapRule::prefix(&from, &to)
        }
        "segment" => {
            let from = required_str(table, "from", "naming remap")?;
            let to = required_str(table, "to", "naming remap")?;
            RemapRule::segment(&from, &to)
        }
        "segment_move" => {
            let anchor = required_str(table, "anchor", "naming remap")?;
            let extra = required_str(table, "extra", "naming remap")?;
            let mode_text = required_str(table, "mode", "naming remap")?;
            let mode = match mode_text.as_str() {
                "insert_before" => MoveMode::InsertBefore,
                "replace" => MoveMode::Replace,
                other => {
                    return Err(FrameError::Format(format!(
                        "naming remap: unknown move mode '{other}'"
                    )))
                }
            };
            let leaves: Vec<String> = extract_array(table, "leaves");
            let leaves_ref: Vec<&str> = leaves.iter().map(String::as_str).collect();
            RemapRule::segment_move(&anchor, &extra, mode, &leaves_ref)
        }
        other => Err(FrameError::Format(format!(
            "naming remap: unknown kind '{other}'"
        ))),
    }
}

/// 解析单步算子表：算子闭集 + 轴 / 精度字段随算子绑定；未知键由规则表层白名单拦截。
fn parse_op(table: &Table) -> Result<AdapterOp> {
    let op = required_str(table, "op", "adapter rule")?;
    match op.as_str() {
        "transpose" => {
            let axis_a = extract(table, "axis_a").ok_or_else(|| {
                FrameError::Format("adapter rule: transpose missing axis_a".into())
            })?;
            let axis_b = extract(table, "axis_b").ok_or_else(|| {
                FrameError::Format("adapter rule: transpose missing axis_b".into())
            })?;
            Ok(AdapterOp::Transpose { axis_a, axis_b })
        }
        "cast" => {
            let dtype_name = required_str(table, "dtype", "adapter rule")?;
            let dtype = DType::from_name(&dtype_name).ok_or_else(|| {
                FrameError::Format(format!("adapter rule: unknown dtype {dtype_name}"))
            })?;
            Ok(AdapterOp::Cast { dtype })
        }
        "slice" => {
            let axis = extract(table, "axis")
                .ok_or_else(|| FrameError::Format("adapter rule: slice missing axis".into()))?;
            let start = extract(table, "start")
                .ok_or_else(|| FrameError::Format("adapter rule: slice missing start".into()))?;
            let end = extract(table, "end")
                .ok_or_else(|| FrameError::Format("adapter rule: slice missing end".into()))?;
            Ok(AdapterOp::Slice { axis, start, end })
        }
        other => Err(FrameError::Format(format!(
            "adapter rule: unknown op '{other}'"
        ))),
    }
}

/// 解析惰性后端偏好字符串：闭集 `file` / `mmap` / `auto`；未知值装载期拒绝。
fn parse_backend(s: &str) -> Result<LazyBackendPreference> {
    match s {
        "file" => Ok(LazyBackendPreference::File),
        "mmap" => Ok(LazyBackendPreference::Mmap),
        "auto" => Ok(LazyBackendPreference::Auto),
        other => Err(FrameError::Format(format!(
            "lazy: unknown backend '{other}'"
        ))),
    }
}

/// 解析远程正向代理子表；表缺省或主机为空视为未配置。鉴权仅在 `user` 非空时装配。
fn parse_proxy(over: &Table, base: &Table) -> Result<Option<crate::std::remote::ProxyConfig>> {
    let Some(table) = extract::<&Table>(over, "proxy").or_else(|| extract::<&Table>(base, "proxy"))
    else {
        return Ok(None);
    };
    reject_unknown(table, PROXY_KEYS, "weight remote proxy")?;
    let host = required_str(table, "host", "remote proxy")?;
    if host.is_empty() {
        return Ok(None);
    }
    let port_raw = extract::<u64>(table, "port").unwrap_or(8080);
    let port = u16::try_from(port_raw)
        .map_err(|_| FrameError::Format(format!("remote proxy: port {port_raw} out of range")))?;
    let auth = match extract::<String>(table, "user") {
        Some(user) if !user.is_empty() => Some(crate::std::remote::ProxyAuth {
            user,
            pass: extract::<String>(table, "pass").unwrap_or_default(),
        }),
        _ => None,
    };
    Ok(Some(crate::std::remote::ProxyConfig { host, port, auth }))
}

/// 装配内置层 + 覆盖层；覆盖层为空即随仓行为。
fn assemble(overrides: &str) -> Result<WeightConfig> {
    let shipped = toml::parse(SHIPPED)?;
    let over = toml::parse(overrides)?;
    reject_unknown(&over, ROOT_KEYS, "weight archive")?;
    crate::meta::validate_meta(extract::<&Table>(&over, "meta"), "weight archive")?;

    let empty = Table::new();
    let shard_base = extract::<&Table>(&shipped, "shard").unwrap_or(&empty);
    let shard_over = extract::<&Table>(&over, "shard").unwrap_or(&empty);
    reject_unknown(shard_over, SHARD_KEYS, "weight shard")?;
    let max_shard_bytes = extract(shard_over, "max_shard_bytes")
        .or_else(|| extract(shard_base, "max_shard_bytes"))
        .unwrap_or(0);

    let runtime_base = extract::<&Table>(&shipped, "runtime").unwrap_or(&empty);
    let runtime_over = extract::<&Table>(&over, "runtime").unwrap_or(&empty);
    reject_unknown(runtime_over, RUNTIME_KEYS, "weight runtime")?;
    let max_resident_bytes = extract(runtime_over, "max_resident_bytes")
        .or_else(|| extract(runtime_base, "max_resident_bytes"))
        .unwrap_or(0);

    let lazy = parse_lazy(
        extract::<&Table>(&shipped, "lazy").unwrap_or(&empty),
        extract::<&Table>(&over, "lazy").unwrap_or(&empty),
    )?;
    let remote = parse_remote(
        extract::<&Table>(&shipped, "remote").unwrap_or(&empty),
        extract::<&Table>(&over, "remote").unwrap_or(&empty),
    )?;
    let adapter = parse_adapter(
        extract::<&Table>(&shipped, "adapter").unwrap_or(&empty),
        extract::<&Table>(&over, "adapter").unwrap_or(&empty),
    )?;
    let naming = parse_naming(
        extract::<&Table>(&shipped, "naming").unwrap_or(&empty),
        extract::<&Table>(&over, "naming").unwrap_or(&empty),
    )?;
    let source = parse_source(
        extract::<&Table>(&shipped, "source").unwrap_or(&empty),
        extract::<&Table>(&over, "source").unwrap_or(&empty),
    )?;

    Ok(WeightConfig {
        shard: ShardConfig { max_shard_bytes },
        runtime: RuntimeConfig { max_resident_bytes },
        lazy,
        remote,
        adapter,
        naming,
        source,
    })
}

fn parse_lazy(base: &Table, over: &Table) -> Result<LazyConfig> {
    reject_unknown(over, LAZY_KEYS, "weight lazy")?;
    let backend_text = extract::<String>(over, "backend")
        .or_else(|| extract::<String>(base, "backend"))
        .unwrap_or_else(|| "file".to_string());
    let backend = parse_backend(&backend_text)?;
    let mmap_min_bytes = extract(over, "mmap_min_bytes")
        .or_else(|| extract(base, "mmap_min_bytes"))
        .unwrap_or(0);
    let mmap_max_bytes = extract(over, "mmap_max_bytes")
        .or_else(|| extract(base, "mmap_max_bytes"))
        .unwrap_or(0);
    Ok(LazyConfig {
        backend,
        mmap_min_bytes,
        mmap_max_bytes,
    })
}

fn parse_remote(base: &Table, over: &Table) -> Result<crate::std::remote::RemoteConfig> {
    reject_unknown(over, REMOTE_KEYS, "weight remote")?;
    let max_retries = extract::<u32>(over, "max_retries")
        .or_else(|| extract::<u32>(base, "max_retries"))
        .unwrap_or(2);
    let timeout_ms = extract::<u64>(over, "timeout_ms")
        .or_else(|| extract::<u64>(base, "timeout_ms"))
        .unwrap_or(10_000);
    let pool_max_idle = extract::<u64>(over, "pool_max_idle")
        .or_else(|| extract::<u64>(base, "pool_max_idle"))
        .unwrap_or(4) as usize;
    let chunk_bytes = extract::<u64>(over, "chunk_bytes")
        .or_else(|| extract::<u64>(base, "chunk_bytes"))
        .unwrap_or(256 * 1024) as usize;
    let merge_gap = extract::<u64>(over, "merge_gap")
        .or_else(|| extract::<u64>(base, "merge_gap"))
        .unwrap_or(64 * 1024) as usize;
    let disk_dir =
        extract::<String>(over, "disk_dir").or_else(|| extract::<String>(base, "disk_dir"));
    let proxy = parse_proxy(over, base)?;
    Ok(crate::std::remote::RemoteConfig {
        max_retries,
        timeout_ms,
        pool_max_idle,
        chunk_bytes,
        merge_gap,
        proxy,
        disk_dir,
    })
}

fn parse_adapter(base: &Table, over: &Table) -> Result<Vec<AdapterRule>> {
    reject_unknown(over, ADAPTER_KEYS, "weight adapter")?;
    // 规则表为整表覆盖口径：运行期提供非空 `rules` 即替换随仓基线，缺省回退内置层。
    let source = if table_array(over, "rules").is_empty() {
        base
    } else {
        over
    };
    table_array(source, "rules")
        .iter()
        .map(|rule| parse_rule(rule))
        .collect()
}

fn parse_naming(base: &Table, over: &Table) -> Result<NamingConfig> {
    reject_unknown(over, NAMING_KEYS, "weight naming")?;
    // 命名规则同整表覆盖口径：运行期任一列非空即替换随仓基线，缺省回退内置层。
    let source = if table_array(over, "allow").is_empty()
        && table_array(over, "deny").is_empty()
        && table_array(over, "remap").is_empty()
    {
        base
    } else {
        over
    };
    let allow = table_array(source, "allow")
        .into_iter()
        .map(parse_filter)
        .collect::<Result<Vec<_>>>()?;
    let deny = table_array(source, "deny")
        .into_iter()
        .map(parse_filter)
        .collect::<Result<Vec<_>>>()?;
    let remap = table_array(source, "remap")
        .into_iter()
        .map(parse_remap)
        .collect::<Result<Vec<_>>>()?;
    Ok(NamingConfig::new(FilterConfig::new(allow, deny), remap))
}

/// 解析权重来源段；段缺省或无 `kind` 即 `None`（装配回退参考占位袋）。
///
/// `file` / `shard` 必填 `path`，`remote` 必填 `url`，`remote_shards` 必填非空 `shards` 表数组；
/// 未知 kind 或缺字段在装载期拒绝。
fn parse_source(base: &Table, over: &Table) -> Result<Option<WeightSource>> {
    reject_unknown(over, SOURCE_KEYS, "weight source")?;
    let table = if over.is_empty() { base } else { over };
    let Some(kind) = extract::<String>(table, "kind") else {
        return Ok(None);
    };
    match kind.as_str() {
        "file" | "shard" => {
            let path = required_str(table, "path", "weight source")?;
            let path = std::path::PathBuf::from(path);
            Ok(Some(match kind.as_str() {
                "shard" => WeightSource::Shard(path),
                _ => WeightSource::File(path),
            }))
        }
        "remote" => {
            let url = required_str(table, "url", "weight source")?;
            Ok(Some(WeightSource::Remote(url)))
        }
        "remote_shards" => {
            let shards = table_array(table, "shards")
                .iter()
                .map(|shard| parse_remote_shard(shard))
                .collect::<Result<Vec<_>>>()?;
            if shards.is_empty() {
                return Err(FrameError::Format(
                    "weight source: `remote_shards` requires non-empty `shards`".into(),
                ));
            }
            Ok(Some(WeightSource::RemoteShards(shards)))
        }
        other => Err(FrameError::Format(format!(
            "weight source: unknown kind '{other}'"
        ))),
    }
}

/// 解析单片远程分片：必填 `url` 与 `[start, end)` 区间；未知键 / 缺字段 / 越界在装载期拒绝。
fn parse_remote_shard(table: &Table) -> Result<RemoteShardSource> {
    reject_unknown(table, SHARD_SOURCE_KEYS, "weight remote shard")?;
    let url = required_str(table, "url", "weight remote shard")?;
    let start = extract::<usize>(table, "start")
        .ok_or_else(|| FrameError::Format("weight remote shard missing `start`".into()))?;
    let end = extract::<usize>(table, "end")
        .ok_or_else(|| FrameError::Format("weight remote shard missing `end`".into()))?;
    if end <= start {
        return Err(FrameError::Format(format!(
            "weight remote shard: span {start}..{end} must be non-empty"
        )));
    }
    Ok(RemoteShardSource { start, end, url })
}

fn archive() -> &'static WeightConfig {
    static CFG: OnceLock<WeightConfig> = OnceLock::new();
    CFG.get_or_init(|| {
        let overrides =
            std::fs::read_to_string(&crate::meta::archive_paths().weight).unwrap_or_default();
        assemble(&overrides).unwrap_or_default()
    })
}

/// 分片字节上限默认值（档案装配结果）；`0` 为不切分。
#[must_use]
pub fn shard_max_shard_bytes() -> usize {
    archive().shard.max_shard_bytes
}

/// 主机驻留水位软上限（档案装配结果）；`0` 为不启用水位回退淘汰。
#[must_use]
pub fn runtime_max_resident_bytes() -> usize {
    archive().runtime.max_resident_bytes
}

/// 惰性本地后端策略（档案装配结果）；门面据此选文件 / mmap 后端。
#[must_use]
pub fn lazy_config() -> &'static LazyConfig {
    &archive().lazy
}

/// 远程按需后端口径（档案装配结果）：重试次数与超时。
#[must_use]
pub fn remote_config() -> &'static crate::std::remote::RemoteConfig {
    &archive().remote
}

/// 档案登记的适配器规则表（按顺序首中生效）；随仓默认为空。
#[must_use]
pub fn adapter_rules() -> &'static [AdapterRule] {
    &archive().adapter
}

/// 档案规则装配的适配配置；套用回路经此门面取规则，不手抄规则表。
#[must_use]
pub fn adapter_config() -> AdapterConfig {
    AdapterConfig::new(archive().adapter.clone())
}

/// 档案规则装配的命名配置；装载后处理先套命名过滤 / 改名，再套适配链。
#[must_use]
pub fn naming_config() -> NamingConfig {
    archive().naming.clone()
}

/// 权重档案来源（档案装配结果）；`None` 时装配门面物化全 1.0 参考占位袋。
#[must_use]
pub fn weight_source() -> Option<WeightSource> {
    archive().source.clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(weight_archive_shipped_defaults_unsplit, [] {
        let cfg = assemble("").expect("随仓档案装配");
        assert_eq!(cfg.shard.max_shard_bytes, 0);
    });

    crate::rstest!(weight_archive_overrides_shard_threshold, [] {
        let cfg = assemble("[shard]\nmax_shard_bytes = 4096\n").expect("覆盖装配");
        assert_eq!(cfg.shard.max_shard_bytes, 4096);
    });

    crate::rstest!(weight_archive_overrides_runtime_watermark, [] {
        let cfg = assemble("[runtime]\nmax_resident_bytes = 4096\n").expect("覆盖装配");
        assert_eq!(cfg.runtime.max_resident_bytes, 4096);
    });

    crate::rstest!(weight_archive_rejects_unknown_runtime_key, [] {
        assert!(assemble("[runtime]\nbogus = 1\n").is_err());
    });

    crate::rstest!(weight_archive_overrides_remote_policy, [] {
        let cfg = assemble(
            "[remote]\nmax_retries = 5\ntimeout_ms = 3000\npool_max_idle = 8\nchunk_bytes = 4096\nmerge_gap = 1024\ndisk_dir = \"/tmp/llm-cache\"\n",
        )
        .expect("覆盖装配");
        assert_eq!(cfg.remote.max_retries, 5);
        assert_eq!(cfg.remote.timeout_ms, 3000);
        assert_eq!(cfg.remote.pool_max_idle, 8);
        assert_eq!(cfg.remote.chunk_bytes, 4096);
        assert_eq!(cfg.remote.merge_gap, 1024);
        assert_eq!(cfg.remote.disk_dir.as_deref(), Some("/tmp/llm-cache"));
    });

    crate::rstest!(weight_archive_source_defaults_placeholder, [] {
        let cfg = assemble("").expect("随仓档案装配");
        assert!(cfg.source.is_none());
    });

    crate::rstest!(weight_archive_source_file_path, [] {
        let cfg = assemble("[source]\nkind = \"file\"\npath = \"checkpoint.l2m\"\n")
            .expect("文件来源装配");
        let source = cfg.source.expect("source");
        assert!(matches!(
            &source,
            WeightSource::File(p) if p.as_os_str() == "checkpoint.l2m"
        ));
    });

    crate::rstest!(weight_archive_source_shard_index, [] {
        let cfg = assemble("[source]\nkind = \"shard\"\npath = \"index.json\"\n")
            .expect("分片索引来源装配");
        let source = cfg.source.expect("source");
        assert!(matches!(
            &source,
            WeightSource::Shard(p) if p.as_os_str() == "index.json"
        ));
    });

    crate::rstest!(weight_archive_source_remote_url, [] {
        let cfg = assemble("[source]\nkind = \"remote\"\nurl = \"https://example/c.bin\"\n")
            .expect("远程来源装配");
        let source = cfg.source.expect("source");
        assert!(matches!(
            source,
            WeightSource::Remote(url) if url == "https://example/c.bin"
        ));
    });

    crate::rstest!(weight_archive_source_remote_shards_table, [] {
        let text = r#"
[source]
kind = "remote_shards"

[[source.shards]]
url = "http://127.0.0.1/a.l2mf"
start = 0
end = 4096

[[source.shards]]
url = "http://127.0.0.1/b.l2mf"
start = 4096
end = 8192
"#;
        let cfg = assemble(text).expect("远程分片表装配");
        let WeightSource::RemoteShards(shards) = cfg.source.expect("source") else {
            panic!("应为 remote_shards 来源");
        };
        assert_eq!(shards.len(), 2);
        assert_eq!(shards[0].url, "http://127.0.0.1/a.l2mf");
        assert_eq!((shards[0].start, shards[0].end), (0, 4096));
        assert_eq!((shards[1].start, shards[1].end), (4096, 8192));
    });

    crate::rstest!(weight_archive_source_remote_shards_rejects_empty, [] {
        let text = "[source]\nkind = \"remote_shards\"\n";
        assert!(assemble(text).is_err());
    });

    crate::rstest!(weight_archive_source_remote_shard_rejects_bad_span, [] {
        let text = r#"
[source]
kind = "remote_shards"
[[source.shards]]
url = "http://127.0.0.1/a.l2mf"
start = 8
end = 3
"#;
        assert!(assemble(text).is_err());
    });

    crate::rstest!(weight_archive_source_rejects_unknown_kind, [] {
        assert!(assemble("[source]\nkind = \"tapes\"\n").is_err());
    });

    crate::rstest!(weight_archive_source_rejects_missing_field, [] {
        assert!(assemble("[source]\nkind = \"file\"\n").is_err());
        assert!(assemble("[source]\nkind = \"shard\"\n").is_err());
        assert!(assemble("[source]\nkind = \"remote\"\n").is_err());
    });

    crate::rstest!(weight_archive_source_rejects_unknown_key, [] {
        assert!(assemble("[source]\nbogus = 1\n").is_err());
    });

    crate::rstest!(weight_archive_remote_defaults, [] {
        let cfg = assemble("").expect("随仓档案装配");
        assert_eq!(cfg.remote.max_retries, 2);
        assert_eq!(cfg.remote.timeout_ms, 10_000);
        assert_eq!(cfg.remote.pool_max_idle, 4);
        assert_eq!(cfg.remote.chunk_bytes, 256 * 1024);
        assert_eq!(cfg.remote.merge_gap, 64 * 1024);
        assert!(cfg.remote.proxy.is_none());
        assert!(cfg.remote.disk_dir.is_none());
    });

    crate::rstest!(weight_archive_remote_proxy_with_basic_auth, [] {
        let cfg = assemble(
            "[remote.proxy]\nhost = \"127.0.0.1\"\nport = 8080\nuser = \"u\"\npass = \"p\"\n",
        )
        .expect("代理装配");
        let proxy = cfg.remote.proxy.expect("proxy");
        assert_eq!(proxy.host, "127.0.0.1");
        assert_eq!(proxy.port, 8080);
        let auth = proxy.auth.expect("auth");
        assert_eq!(auth.user, "u");
        assert_eq!(auth.pass, "p");
    });

    crate::rstest!(weight_archive_rejects_unknown_remote_key, [] {
        assert!(assemble("[remote]\nbogus = 1\n").is_err());
        assert!(assemble("[remote.proxy]\nbogus = 1\n").is_err());
    });

    crate::rstest!(weight_archive_rejects_unknown_keys, [] {
        for text in ["[bogus]\nx = 1\n", "[shard]\nbogus = 1\n"] {
            assert!(assemble(text).is_err(), "应拒绝：{text}");
        }
    });

    crate::rstest!(adapter_rules_parse_transpose_and_cast, [] {
        let text = r#"
[[adapter.rules]]
target = "w.q"
op = "transpose"
axis_a = 0
axis_b = 1

[[adapter.rules]]
target = "w.k"
op = "cast"
dtype = "i32"
"#;
        let cfg = assemble(text).expect("adapter rules");
        assert_eq!(cfg.adapter.len(), 2);
        assert_eq!(cfg.adapter[0].source(), "w.q");
        assert_eq!(
            cfg.adapter[1].ops()[0],
            AdapterOp::Cast {
                dtype: DType::I32
            }
        );
    });

    crate::rstest!(adapter_rules_parse_slice_interval, [] {
        let text = r#"
[[adapter.rules]]
target = "w.fc1"
op = "slice"
axis = 1
start = 0
end = 3840
"#;
        let cfg = assemble(text).expect("adapter slice rule");
        assert_eq!(cfg.adapter.len(), 1);
        assert_eq!(cfg.adapter[0].source(), "w.fc1");
        assert_eq!(
            cfg.adapter[0].ops()[0],
            AdapterOp::Slice {
                axis: 1,
                start: 0,
                end: 3840,
            }
        );
    });

    crate::rstest!(adapter_rules_parse_rename_and_steps, [] {
        let text = r#"
[[adapter.rules]]
target = "w.fc1"
rename = "w.up"

[[adapter.rules.steps]]
op = "transpose"
axis_a = 0
axis_b = 1

[[adapter.rules.steps]]
op = "slice"
axis = 1
start = 0
end = 3840
"#;
        let cfg = assemble(text).expect("adapter rename+steps rule");
        assert_eq!(cfg.adapter.len(), 1);
        let rule = &cfg.adapter[0];
        assert_eq!(rule.source(), "w.fc1");
        assert_eq!(rule.output(), "w.up");
        assert_eq!(rule.ops().len(), 2);
        assert_eq!(
            rule.ops()[0],
            AdapterOp::Transpose {
                axis_a: 0,
                axis_b: 1,
            }
        );
        assert_eq!(
            rule.ops()[1],
            AdapterOp::Slice {
                axis: 1,
                start: 0,
                end: 3840,
            }
        );
    });

    crate::rstest!(adapter_rules_reject_unknown_op_dtype_key, [] {
        assert!(assemble(
            "[[adapter.rules]]\ntarget = \"w\"\nop = \"flip\"\n"
        )
        .is_err());
        assert!(assemble(
            "[[adapter.rules]]\ntarget = \"w\"\nop = \"cast\"\ndtype = \"q999\"\n"
        )
        .is_err());
        assert!(assemble(
            "[[adapter.rules]]\ntarget = \"w\"\nop = \"cast\"\nbogus = 1\n"
        )
        .is_err());
    });

    crate::rstest!(adapter_config_matches_archive_rules, [] {
        assert_eq!(adapter_config().rules().len(), adapter_rules().len());
    });

    crate::rstest!(runtime_archive_default_watermark_zero, [] {
        assert_eq!(
            runtime_max_resident_bytes(),
            archive().runtime.max_resident_bytes
        );
    });

    crate::rstest!(lazy_archive_parses_backend_and_thresholds, [] {
        let cfg = assemble(
            "[lazy]\nbackend = \"auto\"\nmmap_min_bytes = 1024\nmmap_max_bytes = 4096\n",
        )
        .expect("lazy archive");
        assert_eq!(cfg.lazy.backend, LazyBackendPreference::Auto);
        assert_eq!(cfg.lazy.mmap_min_bytes, 1024);
        assert_eq!(cfg.lazy.mmap_max_bytes, 4096);
    });

    crate::rstest!(lazy_archive_rejects_unknown_backend_and_key, [] {
        assert!(assemble("[lazy]\nbackend = \"cuda\"\n").is_err());
        assert!(assemble("[lazy]\nbogus = 1\n").is_err());
    });

    crate::rstest!(lazy_config_selects_backend_by_policy_and_platform, [] {
        use crate::storage::LazyBackend;

        let fixed_file = LazyConfig {
            backend: LazyBackendPreference::File,
            ..Default::default()
        };
        assert_eq!(fixed_file.select(0, true), LazyBackend::File);
        assert_eq!(fixed_file.select(0, false), LazyBackend::File);

        let fixed_mmap = LazyConfig {
            backend: LazyBackendPreference::Mmap,
            ..Default::default()
        };
        assert_eq!(fixed_mmap.select(0, true), LazyBackend::Mmap);
        assert_eq!(fixed_mmap.select(0, false), LazyBackend::File);

        let auto = LazyConfig {
            backend: LazyBackendPreference::Auto,
            mmap_min_bytes: 100,
            mmap_max_bytes: 200,
        };
        assert_eq!(auto.select(150, true), LazyBackend::Mmap);
        assert_eq!(auto.select(50, true), LazyBackend::File);
        assert_eq!(auto.select(250, true), LazyBackend::File);
        assert_eq!(auto.select(150, false), LazyBackend::File);
    });

    crate::rstest!(archive_rules_assemble_into_applied_config, [] {        // 档案文本 → 规则表 → AdapterConfig → 套用回路的端到端串链：非空规则在装载侧真实命中。
        use crate::test::fixture_f32;
        use crate::weight::{WeightBag, WeightEntry};
        let text = r#"
[[adapter.rules]]
target = "w.q"
op = "cast"
dtype = "i32"
"#;
        let cfg = assemble(text).expect("档案装配非空规则");
        let config = AdapterConfig::new(cfg.adapter);
        let mut bag = WeightBag::new(crate::weight::FormatKind::L2m);
        bag.insert(
            "w.q",
            WeightEntry::new(fixture_f32(&[1], &[1.0])),
        )
        .expect("q");
        let applied = config.apply(&bag).expect("套用档案规则");
        assert_eq!(
            applied.get("w.q").expect("q").tensor.dtype(),
            DType::I32
        );
    });

    crate::rstest!(shipped_archive_loads_mamba3_mapping_rules, [] {
        // 随仓档案基线：8 条 naming 改名 + 6 条 adapter 适配；门面与档案规则表一致。
        let cfg = assemble("").expect("随仓档案装配");
        assert_eq!(cfg.naming.remap().len(), 8);
        assert_eq!(cfg.adapter.len(), 6);
        assert_eq!(naming_config().remap().len(), 8);
        assert_eq!(adapter_config().rules().len(), 6);
    });
}
