//! 权重包：命名张量集合 + 量化元信息 + 分片元信息 + 自由形式元数据。
//!
//! 职责：
//! - 作为模型 / 检查点与磁盘格式之间的中间表示；
//! - 支持按并行维度切片加载（张量 / 流水并行分片）；
//! - 惰性加载锚点：条目持有视图，字节段由格式层 mmap 托管。
//!
//! 本结构只承载中性数据；具体格式编解码契约与分派在 [`crate::format`]，避免 weight
//! 与 format 双向直连。

pub mod adapter;
pub mod config;
pub mod ledger;
pub mod manifest;
pub mod merkle;
pub mod naming;
pub mod patch;
pub mod source;

use crate::dtype::DType;
use crate::std::error::{FrameError, Result};
use crate::tensor::TensorView;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// 支持的格式族；标签记录权重包的来源 / 目标格式，编解码实现见 [`crate::format`]。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum FormatKind {
    #[default]
    L2m,
    SafeTensors,
    Gguf,
    Torch,
    Numpy,
}

/// 格式接入档位：自有原生写出 / 已落地导入 / 预留槽位。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    /// 自有权重格式：唯一原生写出与最终部署格式。
    Native,
    /// 已落地读写 / 只读适配。
    ImportReady,
    /// 预留槽位；实现落地前探测命中后分派返回 `NotImplemented`。
    Reserved,
}

/// 线协议拓扑分类：单流直编 或 多成员容器；同构族共用装配路径与未来容器级优化点。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodecCategory {
    /// 单条自描述字节流：表头 / 清单 + 连续数据段，无外层归档成员。
    Flat,
    /// 多成员归档：条目各自成成员，外层容器装配（ZIP）。
    Archive,
}

impl FormatKind {
    /// 闭集查表：每种格式在 [`REGISTRY`] 中有且仅有一行。
    fn descriptor(self) -> &'static FormatDescriptor {
        // 不变量：`FormatKind` 为编译期闭集，`REGISTRY` 每种格式恰登记一行，find 必命中。
        REGISTRY
            .iter()
            .find(|d| d.kind == self)
            .expect("format registry closed set")
    }

    pub fn magic(self) -> Option<&'static [u8]> {
        self.descriptor().magic
    }

    /// 稳定短名（清单 / 日志 / 配置统一锚点）。
    #[must_use]
    pub fn short_name(self) -> &'static str {
        self.descriptor().short
    }

    /// 扩展名兜底清单（不含点，小写）。
    #[must_use]
    pub fn extensions(self) -> &'static [&'static str] {
        self.descriptor().extensions
    }

    /// 接入档位。
    #[must_use]
    pub fn tier(self) -> Tier {
        self.descriptor().tier
    }

    /// 线协议拓扑分类。
    #[must_use]
    pub fn category(self) -> CodecCategory {
        self.descriptor().category
    }
}

/// 格式静态描述符：探测、扩展名兜底与档位共用一张闭集表，是各格式映射的唯一事实源。
#[derive(Clone, Copy, Debug)]
pub struct FormatDescriptor {
    pub kind: FormatKind,
    pub magic: Option<&'static [u8]>,
    pub short: &'static str,
    pub extensions: &'static [&'static str],
    pub tier: Tier,
    pub category: CodecCategory,
}

/// 已登记格式闭集；新增格式只在此表加一行槽位，枚举方法经本表查表，不再手抄分支。
pub const REGISTRY: &[FormatDescriptor] = &[
    FormatDescriptor {
        kind: FormatKind::L2m,
        magic: Some(b"L2MF"),
        short: "l2mf",
        extensions: &["l2mf", "u"],
        tier: Tier::Native,
        category: CodecCategory::Flat,
    },
    FormatDescriptor {
        kind: FormatKind::SafeTensors,
        magic: None,
        short: "safetensors",
        extensions: &["safetensors", "st"],
        tier: Tier::ImportReady,
        category: CodecCategory::Flat,
    },
    FormatDescriptor {
        kind: FormatKind::Gguf,
        magic: Some(b"GGUF"),
        short: "gguf",
        extensions: &["gguf"],
        tier: Tier::ImportReady,
        category: CodecCategory::Flat,
    },
    FormatDescriptor {
        kind: FormatKind::Torch,
        magic: Some(b"PK\x03\x04"),
        short: "torch",
        extensions: &["bin", "pth", "pt"],
        tier: Tier::ImportReady,
        category: CodecCategory::Archive,
    },
    FormatDescriptor {
        kind: FormatKind::Numpy,
        magic: Some(b"\x93NUMPY"),
        short: "numpy",
        extensions: &["npy", "npz"],
        tier: Tier::ImportReady,
        category: CodecCategory::Archive,
    },
];

/// 固定前缀是否命中；前缀长于来源字节时不命中。safetensors 无固定魔数，
/// 按 8B LE 头长 + 头首字节 `{` 判定。
fn magic_matches(kind: FormatKind, bytes: &[u8]) -> bool {
    match kind.magic() {
        Some(prefix) => bytes.starts_with(prefix),
        None => match bytes.get(0..8) {
            Some(head) => {
                let header_len = u64::from_le_bytes(head.try_into().unwrap_or_default()) as usize;
                bytes
                    .get(8)
                    .is_some_and(|&first| header_len > 0 && first == b'{')
            }
            None => false,
        },
    }
}

/// 探测来源格式：魔数优先，扩展名仅在无魔数命中时兜底；双不命中返回 `None`，
/// 不静默回退到任何默认格式。
#[must_use]
pub fn probe(bytes: &[u8], ext: Option<&str>) -> Option<FormatKind> {
    let ext_hit = ext.and_then(|ext| {
        let ext = ext.to_ascii_lowercase();
        REGISTRY
            .iter()
            .find(|descriptor| descriptor.extensions.contains(&ext.as_str()))
            .map(|descriptor| descriptor.kind)
    });
    // ZIP 容器魔数在 torch 归档与 npz 之间共享：扩展名仲裁，无扩展名时归 torch。
    if bytes.starts_with(b"PK\x03\x04") {
        return match ext_hit {
            Some(FormatKind::Numpy) => Some(FormatKind::Numpy),
            _ => Some(FormatKind::Torch),
        };
    }
    let magic_hit = REGISTRY
        .iter()
        .find(|descriptor| magic_matches(descriptor.kind, bytes))
        .map(|descriptor| descriptor.kind);
    match (magic_hit, ext_hit) {
        (Some(magic), _) => Some(magic),
        (None, Some(ext)) => Some(ext),
        (None, None) => None,
    }
}

/// 校验参数名：非空、点分段非空，段内仅 ASCII 字母 / 数字 / 下划线。
///
/// 与旧版 `WeightName::parse` 同一判据；构造期一次拦截空路径、空段与非法字符，
/// 后续查找不再重复切分校验。
pub fn validate_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(FrameError::Format("weight: empty parameter name".into()));
    }
    for segment in name.split('.') {
        if segment.is_empty() {
            return Err(FrameError::Format(format!(
                "weight: empty segment in '{name}'"
            )));
        }
        if !segment
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return Err(FrameError::Format(format!(
                "weight: illegal character in '{name}'"
            )));
        }
    }
    Ok(())
}

/// 量化块元信息。块布局字段从注册 [`QuantCodec`](crate::dtype::codec::QuantCodec)
/// 派生，不在权重层手抄，避免与 codec 登记表漂移。
#[derive(Clone, Debug)]
pub struct QuantMeta {
    pub dtype: DType,
    /// 块内权重数。
    pub block_len: usize,
    /// 块字节数。
    pub block_bytes: usize,
    /// 分组量化的组大小（逐通道 / 组wise）。
    pub group_size: usize,
}

impl QuantMeta {
    /// 按精度从 codec 注册表派生块元信息；非量化精度返回 `None`。
    pub fn for_dtype(dtype: DType, group_size: usize) -> Option<Self> {
        crate::dtype::codec::codec(dtype).map(|codec| Self {
            dtype,
            block_len: codec.block_len(),
            block_bytes: codec.block_bytes(),
            group_size,
        })
    }
}

/// 张量分片定位：沿 `dim` 切到 `rank/world` 份。
#[derive(Clone, Copy, Debug)]
pub struct ShardMeta {
    pub dim: usize,
    pub rank: u32,
    pub world: u32,
}

#[derive(Clone, Debug)]
pub struct WeightEntry {
    pub tensor: TensorView,
    pub quant: Option<QuantMeta>,
    pub shard: Option<ShardMeta>,
    /// 待决算子：Lazy 条目的 cast 不在装配期物化重编码，命中物化后再重放。
    pub pending: Option<adapter::AdapterOp>,
}

impl WeightEntry {
    pub fn new(tensor: TensorView) -> Self {
        Self {
            tensor,
            quant: None,
            shard: None,
            pending: None,
        }
    }
}

/// E8 体积门：参数级体积比不超过 1/24（24× 无损压缩参考线）。
pub const E8_RATIO: f64 = 1.0 / 24.0;

/// 容器度量：条目数、参数总数、工件体积、主机驻留体积、FP16 参考体积与无损标志；由权重包现算，不缓存派生结果。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Metrics {
    entries: usize,
    params: u64,
    artifact_bytes: u64,
    resident_bytes: u64,
    fp16_reference_bytes: u64,
    lossless: bool,
}

impl Metrics {
    /// 条目总数。
    #[must_use]
    pub fn entries(&self) -> usize {
        self.entries
    }

    /// 参数总数：各元素个数之和，溢出饱和。
    #[must_use]
    pub fn params(&self) -> u64 {
        self.params
    }

    /// 工件字节数：条目驻留字节跨度之和，不含固定头 / 表 / 对齐填充。
    #[must_use]
    pub fn artifact_bytes(&self) -> u64 {
        self.artifact_bytes
    }

    /// 主机驻留字节数：已物化 / 主机归属块的实长；未物化 Lazy 与设备侧缓冲不计主机驻留。
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// 全量 FP16 参考体积：Σ `numel × 2`，溢出饱和。
    #[must_use]
    pub fn fp16_reference_bytes(&self) -> u64 {
        self.fp16_reference_bytes
    }

    /// 无损标志：所有条目都是非量化原生元素编码。
    #[must_use]
    pub fn lossless(&self) -> bool {
        self.lossless
    }

    /// 总体积比：工件字节 / FP16 参考体积；参考体积为 0 时记 0。
    #[must_use]
    pub fn ratio(&self) -> f64 {
        if self.fp16_reference_bytes == 0 {
            0.0
        } else {
            self.artifact_bytes as f64 / self.fp16_reference_bytes as f64
        }
    }

    /// 参数级体积比：工件字节 / (`params × 2`)。
    #[must_use]
    pub fn ratio_param(&self) -> f64 {
        let denom = self.params.saturating_mul(2);
        if denom == 0 {
            0.0
        } else {
            self.artifact_bytes as f64 / denom as f64
        }
    }

    /// E8 裁决：有参数、逐位无损且参数级体积比不超门限，同时成立才通过。
    #[must_use]
    pub fn e8_pass(&self) -> bool {
        self.params > 0 && self.lossless && self.ratio_param() <= E8_RATIO
    }
}

/// 单条目驻留字节：主机存储实长优先，设备侧按精度块布局推算。
pub(crate) fn entry_bytes(entry: &WeightEntry) -> usize {
    let view = &entry.tensor;
    view.storage()
        .host_bytes()
        .map(<[u8]>::len)
        .unwrap_or_else(|| view.dtype().byte_len(view.numel_checked().unwrap_or(0)))
}

/// 条目区间表自证：路径不重复、起点不早于 `data_start`、相邻区间不重叠。
///
/// `items` 为 `(名称, 起点, 终点)`，区间相对数据段起点；格式层登记偏移表后复用同一判据。
///
/// # Errors
/// 重名、起点越界或区间重叠时返回 [`FrameError::Format`]。
pub fn validate_intervals(items: &[(&str, u64, u64)], data_start: u64) -> Result<()> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut ordered = items.to_vec();
    ordered.sort_by_key(|&(_, begin, _)| begin);

    let mut previous: Option<(u64, u64)> = None;
    for (name, begin, end) in ordered {
        if !seen.insert(name) {
            return Err(FrameError::Format(format!(
                "weight: duplicate entry '{name}'"
            )));
        }
        if begin < data_start {
            return Err(FrameError::Format(format!(
                "weight: offset {begin} before data start {data_start} ('{name}')"
            )));
        }
        if begin > end {
            return Err(FrameError::Format(format!(
                "weight: inverted interval {begin}..{end} ('{name}')"
            )));
        }
        if let Some((_, prev_end)) = previous {
            if prev_end > begin {
                return Err(FrameError::Format(format!(
                    "weight: interval overlap at '{name}' (prev end {prev_end} > begin {begin})"
                )));
            }
        }
        previous = Some((begin, end));
    }
    Ok(())
}

/// 命名权重集合。
#[derive(Clone, Debug, Default)]
pub struct WeightBag {
    tensors: HashMap<String, WeightEntry>,
    metadata: HashMap<String, String>,
    format: FormatKind,
    /// LRU 访问序：条目最近一次命中的单调时钟序号；未记录视同最久未用。
    access: HashMap<String, u64>,
    clock: u64,
}

impl WeightBag {
    pub fn new(format: FormatKind) -> Self {
        Self {
            tensors: HashMap::new(),
            metadata: HashMap::new(),
            format,
            access: HashMap::new(),
            clock: 0,
        }
    }

    /// 同格式、同元数据的空袋；分片 / 改名 / 归并重建集合时复用，不复制条目视图；访问序重置。
    fn empty_like(source: &WeightBag) -> Self {
        Self {
            tensors: HashMap::new(),
            metadata: source.metadata.clone(),
            format: source.format,
            access: HashMap::new(),
            clock: 0,
        }
    }

    pub fn format(&self) -> FormatKind {
        self.format
    }

    /// 登记一条权重；非法参数名返回校验错误，不写入表。
    pub fn insert(&mut self, name: impl Into<String>, entry: WeightEntry) -> Result<()> {
        let name = name.into();
        validate_name(&name)?;
        self.access.remove(&name);
        self.tensors.insert(name, entry);
        Ok(())
    }

    /// 条目数。
    pub fn entry_count(&self) -> usize {
        self.tensors.len()
    }

    /// 元素总数（连乘溢出受控报错）。
    pub fn param_count(&self) -> Result<usize> {
        self.tensors.values().try_fold(0usize, |acc, entry| {
            acc.checked_add(entry.tensor.numel_checked()?)
                .ok_or_else(|| FrameError::InvalidState("weight: param count overflow".into()))
        })
    }

    /// 驻留字节数：优先取主机存储实长，设备侧视图按精度块布局推算。
    pub fn stored_bytes(&self) -> usize {
        self.tensors.values().map(entry_bytes).sum()
    }

    /// 主机驻留字节数：已物化 / 主机归属块实长；未物化 Lazy 与设备侧缓冲不计主机驻留。
    pub fn resident_bytes(&self) -> usize {
        self.tensors
            .values()
            .map(|entry| entry.tensor.storage().resident_len().unwrap_or(0))
            .sum()
    }

    /// 标记条目最近被访问（物化命中 / 推理取用时调用），刷新其 LRU 序为最新；
    /// 内部用单调逻辑时钟序号，避免墙钟粒度在测试与并发下的并列歧义。
    pub fn touch(&mut self, name: &str) {
        self.clock = self.clock.saturating_add(1);
        self.access.insert(name.to_string(), self.clock);
    }

    /// 水位回退：驻留超 `threshold` 时，按 LRU（最久未用优先）回收已物化惰性条目，直到驻留
    /// 回落到阈值内或无可淘汰。`threshold` 为 0 表示不启用水位回退。返回实际回收的惰性条目数；
    /// 回收后条目保留后端锚点，可再次按需物化；访问序一并清除，再次命中时重新记为最新。
    pub fn evict_lazy_to(&mut self, threshold: usize) -> usize {
        if threshold == 0 {
            return 0;
        }
        let mut order: Vec<(Option<u64>, &String)> = self
            .tensors
            .iter()
            .filter(|(_, entry)| entry.tensor.storage().is_lazy())
            .map(|(name, _)| (self.access.get(name).copied(), name))
            .collect();
        // 最久未用优先：无访问记录视同最旧；同序号再按名字稳定序兜底。
        order.sort_by(|(a, na), (b, nb)| a.cmp(b).then_with(|| na.cmp(nb)));
        let mut evicted = 0;
        for (_, name) in order {
            if self.resident_bytes() <= threshold {
                break;
            }
            if let Some(entry) = self.tensors.get(name) {
                if entry.tensor.storage().evict() {
                    self.access.remove(name);
                    evicted += 1;
                }
            }
        }
        evicted
    }

    /// 按档案水位软上限回退：阈值取 [`config::runtime_max_resident_bytes`]；`0` 不淘汰。
    /// 返回回收的惰性条目数，供装载后 / 推理前的驻留压力收口调用。
    pub fn evict_to_archive_watermark(&mut self) -> usize {
        self.evict_lazy_to(config::runtime_max_resident_bytes())
    }

    /// 包级度量：条目数、参数数、工件体积、主机驻留体积、FP16 参考体积与无损标志，全程饱和求和。
    pub fn metrics(&self) -> Result<Metrics> {
        let mut params = 0u64;
        let mut artifact_bytes = 0u64;
        let mut resident_bytes = 0u64;
        let mut lossless = true;
        for entry in self.tensors.values() {
            let numel = entry.tensor.numel_checked()?;
            params = params.saturating_add(numel as u64);
            artifact_bytes = artifact_bytes.saturating_add(entry_bytes(entry) as u64);
            resident_bytes = resident_bytes
                .saturating_add(entry.tensor.storage().resident_len().unwrap_or(0) as u64);
            lossless = lossless && !entry.tensor.dtype().is_quantized();
        }
        Ok(Metrics {
            entries: self.tensors.len(),
            params,
            artifact_bytes,
            resident_bytes,
            fp16_reference_bytes: params.saturating_mul(2),
            lossless,
        })
    }

    pub fn get(&self, name: &str) -> Option<&WeightEntry> {
        self.tensors.get(name)
    }

    /// 物化指定条目并取所有权句柄；命中后自动刷新该条目的 LRU 访问序，回路经 Bag 取字节
    /// 即完成访问串链，无需手动 [`touch`](Self::touch)。
    pub fn materialized(&mut self, name: &str) -> Result<Arc<[u8]>> {
        let pending =
            self.tensors.get(name).map(|e| e.pending).ok_or_else(|| {
                FrameError::InvalidState(format!("weight: unknown entry '{name}'"))
            })?;
        let bytes = self
            .tensors
            .get(name)
            .ok_or_else(|| FrameError::InvalidState(format!("weight: unknown entry '{name}'")))?
            .tensor
            .storage()
            .materialized()?;
        if let Some(op) = pending {
            let entry = self.tensors.get_mut(name).ok_or_else(|| {
                FrameError::InvalidState(format!("weight: unknown entry '{name}'"))
            })?;
            // cast 重编码需主机可读缓冲：物化句柄字节先落 host，再套待决算子；transpose 直接复用视图。
            if matches!(op, adapter::AdapterOp::Cast { .. }) {
                let host = crate::storage::Storage::from_host(
                    bytes.to_vec(),
                    entry.tensor.dtype(),
                    entry.tensor.device().clone(),
                );
                entry.tensor = TensorView::contiguous(host, entry.tensor.shape().clone())?;
            }
            entry.tensor = op.apply(&entry.tensor)?;
            entry.pending = None;
        }
        self.touch(name);
        Ok(bytes)
    }

    /// 全量物化为主机可读权重：逐条目触发惰性读入并决算待决适配算子，再把仍为惰性存储的
    /// 连续视图回写为主机存储（dtype / shape / device 不变）；主机已驻留条目原样保留。
    /// 返回由惰性转主机的条目数。非连续惰性视图（如转置适配结果）显式报错，不做静默重排。
    pub fn materialize_all(&mut self) -> Result<usize> {
        let names: Vec<String> = self.names().cloned().collect();
        let mut converted = 0usize;
        for name in names {
            let bytes = self.materialized(&name)?;
            let entry = self.tensors.get_mut(&name).ok_or_else(|| {
                FrameError::InvalidState(format!("weight: unknown entry '{name}'"))
            })?;
            if entry.tensor.storage().host_bytes().is_some() {
                continue;
            }
            if !entry.tensor.is_contiguous() {
                return Err(FrameError::InvalidState(format!(
                    "weight: materialize_all non-contiguous lazy view '{name}'"
                )));
            }
            let host = crate::storage::Storage::from_host(
                bytes.to_vec(),
                entry.tensor.dtype(),
                entry.tensor.device().clone(),
            );
            entry.tensor = TensorView::contiguous(host, entry.tensor.shape().clone())?;
            converted += 1;
        }
        Ok(converted)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    pub fn entries(&self) -> impl Iterator<Item = (&String, &WeightEntry)> {
        self.tensors.iter()
    }

    pub fn set_metadata(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.metadata.insert(key.into(), value.into());
    }

    pub fn metadata(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(String::as_str)
    }

    /// 全部自由形式元数据（格式层清单往返用）。
    pub fn metadata_map(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    /// 按维度切出本 rank 的分片视图（零拷贝切片，不复制权重字节）。
    pub fn slice_shard(&self, dim: usize, rank: u32, world: u32) -> Result<WeightBag> {
        if world == 0 {
            return Err(FrameError::InvalidState("shard world must be > 0".into()));
        }
        if rank >= world {
            return Err(FrameError::InvalidState(format!(
                "shard rank {rank} out of range for world {world}"
            )));
        }
        let world_n = world as usize;
        let rank_n = rank as usize;
        let mut out = WeightBag::empty_like(self);
        for (name, entry) in &self.tensors {
            let size = entry.tensor.shape().dim_checked(dim)?;
            let chunk = size.div_ceil(world_n);
            let start = rank_n
                .checked_mul(chunk)
                .ok_or_else(|| FrameError::InvalidState("shard start overflow".into()))?;
            let end = start
                .checked_add(chunk)
                .ok_or_else(|| FrameError::InvalidState("shard end overflow".into()))?;
            let end = end.min(size);
            let tensor = entry.tensor.slice(dim, start, end)?;
            let mut shard_entry = entry.clone();
            shard_entry.tensor = tensor;
            shard_entry.shard = Some(ShardMeta { dim, rank, world });
            out.insert(name.clone(), shard_entry)?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::{assert_dims, fixture_view};

    crate::rstest!(insert_and_lookup, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "weight",
            WeightEntry::new(fixture_view(&[2, 3]).expect("view")),
        )
        .expect("valid name");
        assert!(bag.get("weight").is_some());
        assert!(bag.names().any(|n| n == "weight"));
    });

    crate::rstest!(name_accepts_dotted_segments, [] {
        assert!(validate_name("layers.0.attn_q.weight").is_ok());
        assert!(validate_name("a.b_c1").is_ok());
    });

    crate::rstest!(name_rejects_empty_and_illegal, [] {
        for bad in ["", "a..b", ".a", "a.", "a-b", "a b", "a/b"] {
            assert!(validate_name(bad).is_err(), "{bad}");
        }
    });

    crate::rstest!(metrics_count_entries_params_and_bytes, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "a",
            WeightEntry::new(fixture_view(&[2]).expect("view")),
        )
        .expect("valid name");
        bag.insert(
            "b",
            WeightEntry::new(fixture_view(&[3]).expect("view")),
        )
        .expect("valid name");
        assert_eq!(bag.entry_count(), 2);
        assert_eq!(bag.param_count().expect("params"), 5);
        assert_eq!(bag.stored_bytes(), 20);
    });

    crate::rstest!(metadata_roundtrip, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.set_metadata("arch", "test");
        assert_eq!(bag.metadata("arch"), Some("test"));
    });

    crate::rstest!(slice_shard_split_first_dim, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "w",
            WeightEntry::new(fixture_view(&[4, 2]).expect("view")),
        )
        .expect("valid name");

        let rank0 = bag.slice_shard(0, 0, 2).expect("shard 0");
        let rank1 = bag.slice_shard(0, 1, 2).expect("shard 1");

        let e0 = rank0.get("w").expect("entry 0");
        let e1 = rank1.get("w").expect("entry 1");
        assert_dims(&e0.tensor, &[2, 2]);
        assert_dims(&e1.tensor, &[2, 2]);
        assert_eq!(e0.shard.expect("shard").rank, 0);
        assert_eq!(e1.shard.expect("shard").world, 2);
    });

    crate::rstest!(slice_shard_rejects_zero_world, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "w",
            WeightEntry::new(fixture_view(&[4, 2]).expect("view")),
        )
        .expect("valid name");
        assert!(bag.slice_shard(0, 0, 0).is_err());
    });

    crate::rstest!(quant_meta_derived_from_codec, [] {
        // 全 12 族块元信息与 codec 注册表逐一对账；非量化精度不派生元信息。
        let cases = [
            (DType::Q8_0, 32, 34),
            (DType::Q4_0, 32, 18),
            (DType::Q4_K, 256, 144),
            (DType::Q6_K, 256, 210),
            (DType::Q4_1, 32, 20),
            (DType::Q5_0, 32, 22),
            (DType::Q5_1, 32, 24),
            (DType::Q8_1, 32, 36),
            (DType::Q2_K, 256, 84),
            (DType::Q3_K, 256, 110),
            (DType::Q5_K, 256, 176),
            (DType::Q8_K, 256, 292),
        ];
        for (dtype, block_len, block_bytes) in cases {
            let meta = QuantMeta::for_dtype(dtype, 64).expect("registered codec");
            assert_eq!(meta.block_len, block_len, "{dtype:?} block len");
            assert_eq!(meta.block_bytes, block_bytes, "{dtype:?} block bytes");
            assert_eq!(meta.group_size, 64);
        }
        assert!(QuantMeta::for_dtype(DType::F32, 0).is_none());
    });

    crate::rstest!(slice_shard_rejects_rank_out_of_range, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "w",
            WeightEntry::new(fixture_view(&[4, 2]).expect("view")),
        )
        .expect("valid name");
        assert!(bag.slice_shard(0, 2, 2).is_err());
        assert!(bag.slice_shard(0, 3, 2).is_err());
    });

    crate::rstest!(metrics_reports_volume_and_lossless_flag, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "a",
            WeightEntry::new(fixture_view(&[2]).expect("view")),
        )
        .expect("valid name");
        bag.insert(
            "b",
            WeightEntry::new(fixture_view(&[3]).expect("view")),
        )
        .expect("valid name");
        let metrics = bag.metrics().expect("metrics");
        assert_eq!(metrics.entries(), 2);
        assert_eq!(metrics.params(), 5);
        assert_eq!(metrics.artifact_bytes(), 20);
        assert_eq!(metrics.fp16_reference_bytes(), 10);
        assert!(metrics.lossless());
        assert!((metrics.ratio() - 2.0).abs() < 1e-12);
        assert!(!metrics.e8_pass());
    });

    /// 八字节惰性存储夹具：四处 `from_lazy` 同构样板收敛。
    fn lazy8(bytes: Vec<u8>, dtype: DType) -> Arc<crate::storage::Storage> {
        let source = Arc::new(crate::storage::LazyOwned::new(bytes));
        crate::storage::Storage::from_lazy(
            source,
            0,
            8,
            dtype,
            crate::identity::DeviceId::cpu(),
            None,
        )
        .expect("lazy")
    }

    crate::rstest!(resident_bytes_separates_materialized_and_lazy, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        // 已物化主机条目：2 个 f32 = 8 字节驻留。
        bag.insert(
            "owned",
            WeightEntry::new(fixture_view(&[2]).expect("view")),
        )
        .expect("valid name");
        // 惰性条目：登记 8 字节，未物化前不计主机驻留。
        let lazy_storage = lazy8(vec![0u8; 8], DType::F32);
        let lazy_view = TensorView::contiguous(
            lazy_storage,
            crate::shape::Shape::new(&[2]),
        )
        .expect("view");
        bag.insert("lazy", WeightEntry::new(lazy_view))
            .expect("valid name");

        assert_eq!(bag.stored_bytes(), 16);
        assert_eq!(bag.resident_bytes(), 8);
        let metrics = bag.metrics().expect("metrics");
        assert_eq!(metrics.artifact_bytes(), 16);
        assert_eq!(metrics.resident_bytes(), 8);

        // 物化惰性条目后，缓存字节计入主机驻留。
        bag.get("lazy")
            .expect("lazy entry")
            .tensor
            .storage()
            .materialized()
            .expect("materialize");
        assert_eq!(bag.resident_bytes(), 16);
        assert_eq!(bag.metrics().expect("metrics").resident_bytes(), 16);
    });

    crate::rstest!(evict_lazy_to_recycles_resident_entries, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        for name in ["b", "a", "c"] {
            let storage = lazy8(vec![7u8; 8], DType::U8);
            let view =
                TensorView::contiguous(storage, crate::shape::Shape::new(&[8])).expect("view");
            bag.insert(name, WeightEntry::new(view)).expect("name");
        }
        for name in ["a", "b", "c"] {
            bag.get(name)
                .expect("e")
                .tensor
                .storage()
                .materialized()
                .expect("mat");
        }
        assert_eq!(bag.resident_bytes(), 24);

        // 阈值 12：未记录访问序视同最旧、同序按名字兜底回收；a、b 被淘汰，c 保留驻留。
        let evicted = bag.evict_lazy_to(12);
        assert_eq!(evicted, 2);
        assert!(bag.resident_bytes() <= 12);
        assert!(bag.get("c").expect("c").tensor.storage().is_resident());

        // 被淘汰条目保留后端锚点，可重新物化还原字节。
        let a = bag.get("a").expect("a");
        assert!(!a.tensor.storage().is_resident());
        let bytes = a.tensor.storage().materialized().expect("reload");
        assert_eq!(&*bytes, &[7u8; 8]);

        // 阈值 0：不启用水位回退，不淘汰任何条目。
        assert_eq!(bag.evict_lazy_to(0), 0);
        // 档案默认水位 0，门面入口直通同一回退口径。
        assert_eq!(bag.evict_to_archive_watermark(), 0);
    });

    crate::rstest!(evict_lru_picks_least_recently_used, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        for name in ["a", "b", "c"] {
            let storage = lazy8(vec![3u8; 8], DType::U8);
            let view =
                TensorView::contiguous(storage, crate::shape::Shape::new(&[8])).expect("view");
            bag.insert(name, WeightEntry::new(view)).expect("name");
        }
        for name in ["a", "b", "c"] {
            bag.get(name)
                .expect("e")
                .tensor
                .storage()
                .materialized()
                .expect("mat");
        }
        assert_eq!(bag.resident_bytes(), 24);

        // 访问序：c 最旧 → a → b 最新。若按名字字典序会保留 c，LRU 应保留最新的 b。
        bag.touch("c");
        bag.touch("a");
        bag.touch("b");
        let evicted = bag.evict_lazy_to(8);
        assert_eq!(evicted, 2);
        assert!(bag.get("b").expect("b").tensor.storage().is_resident());
        assert!(!bag.get("c").expect("c").tensor.storage().is_resident());
        assert!(!bag.get("a").expect("a").tensor.storage().is_resident());

        // 被淘汰的 c 重新命中后记为最新；再次回退时不再优先淘汰 c。
        bag.touch("c");
        let _ = bag.get("c").expect("c").tensor.storage().materialized();
        assert!(bag.get("c").expect("c").tensor.storage().is_resident());
    });

    crate::rstest!(materialized_auto_touches_lru_order, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        for name in ["a", "b", "c"] {
            let storage = lazy8(vec![5u8; 8], DType::U8);
            let view =
                TensorView::contiguous(storage, crate::shape::Shape::new(&[8])).expect("view");
            bag.insert(name, WeightEntry::new(view)).expect("name");
        }
        // 直接物化全部（不经 Bag，不记访问序）。
        for name in ["a", "b", "c"] {
            bag.get(name)
                .expect("e")
                .tensor
                .storage()
                .materialized()
                .expect("mat");
        }
        // 经 Bag 取 b 字节：自动刷新 b 为最新，无需手动 touch。
        let _ = bag.materialized("b").expect("materialize");
        let evicted = bag.evict_lazy_to(8);
        assert_eq!(evicted, 2);
        assert!(bag.get("b").expect("b").tensor.storage().is_resident());
        assert!(!bag.get("a").expect("a").tensor.storage().is_resident());
        assert!(!bag.get("c").expect("c").tensor.storage().is_resident());
    });

    crate::rstest!(interval_valid_non_overlapping_ok, [] {
        let items = vec![
            ("a", 0u64, 8u64),
            ("b", 8u64, 16u64),
        ];
        assert!(validate_intervals(&items, 0).is_ok());
    });

    crate::rstest!(interval_rejects_duplicate_overlap_before_start_inverted, [] {
        let duplicate = vec![("a", 0u64, 8u64), ("a", 8u64, 16u64)];
        assert!(validate_intervals(&duplicate, 0).is_err());

        let overlap = vec![("a", 0u64, 8u64), ("b", 4u64, 12u64)];
        assert!(validate_intervals(&overlap, 0).is_err());

        let before_start = vec![("a", 4u64, 8u64)];
        assert!(validate_intervals(&before_start, 8).is_err());

        let inverted = vec![("a", 8u64, 4u64)];
        assert!(validate_intervals(&inverted, 0).is_err());
    });

    crate::rstest!(registry_probe_magic_extension_and_tier, [] {
        assert_eq!(probe(b"GGUF....", None), Some(FormatKind::Gguf));
        assert_eq!(probe(b"L2MF....", None), Some(FormatKind::L2m));
        let mut safe = vec![0u8; 10];
        safe[0..8].copy_from_slice(&2u64.to_le_bytes());
        safe[8] = b'{';
        assert_eq!(probe(&safe, None), Some(FormatKind::SafeTensors));

        assert_eq!(probe(&[], Some("gguf")), Some(FormatKind::Gguf));
        assert_eq!(probe(&[], Some("ST")), Some(FormatKind::SafeTensors));
        assert_eq!(probe(&[], Some("onnx")), None);
        assert_eq!(probe(b"????", None), None);

        assert_eq!(FormatKind::L2m.tier(), Tier::Native);
        assert_eq!(FormatKind::Gguf.tier(), Tier::ImportReady);
        assert_eq!(FormatKind::SafeTensors.tier(), Tier::ImportReady);
        for descriptor in REGISTRY {
            assert_eq!(descriptor.short, descriptor.kind.short_name());
            assert_eq!(descriptor.extensions, descriptor.kind.extensions());
            assert_eq!(descriptor.category, descriptor.kind.category());
        }
        assert_eq!(FormatKind::Torch.category(), CodecCategory::Archive);
        assert_eq!(FormatKind::Numpy.category(), CodecCategory::Archive);
        assert_eq!(FormatKind::L2m.category(), CodecCategory::Flat);
    });
}
