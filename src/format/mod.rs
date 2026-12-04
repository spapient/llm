//! 权重格式适配层（Facade + Registry）。
//!
//! - [`FormatKind`]：支持的格式族（定义在 [`crate::weight`]，本层只做编解码适配）；
//! - `WeightCodec`（crate 内可见）：读 / 写契约，每种线格式一个实现；
//! - [`detect`]：按文件头魔数 / 结构特征自动识别；
//! - [`read`] / [`read_as`] / [`write`](write())：按格式族经注册表分派到具体实现。
//!
//! ## 分层（扁平布局，文件按职责命名，单文件即一个职责域）
//!
//! ```text
//! mod.rs        门面：契约、注册表、分派
//! wire.rs       线原语：字节游标 / 写出器 · 精度 ↔ 码位表 · 记录 ↔ 条目 · 数据段布局与校验
//! stream.rs     单流直编族：Template Method 主干 + 三个索引适配器（JSON 头表 / 类型化 KV / Manifest）
//! container.rs  多成员容器族：ZIP STORED 核心 + 两个成员适配器 + 受限 pickle 栈机
//! format.rs     线格式规格档案：装载 `.cargo/format.toml`，线参数与码位表单源，适配器只留算法
//! ```
//!
//! 各线格式与文件的对应见 `README.md`。

pub(crate) mod container;
pub(crate) mod stream;
pub(crate) mod wire;

// 文件名与 `.cargo/format.toml` 对齐：本模块即该档案的装载器。
#[allow(clippy::module_inception)]
mod format;
pub(crate) use format::{limits, spec, Spec};
pub(crate) use wire::Body;

pub use crate::weight::FormatKind;

// 定界小端 u32 / u64 对外开放供 testkit fuzz 层回灌边界字节。
pub use wire::{le_u32, le_u64};

use crate::dtype::DType;
use crate::std::error::{FrameError, Result};
use crate::storage::{lazy_source, LazyRemote, LazySource};
use crate::weight::manifest::{merge_shards, ShardManifest};
use crate::weight::WeightBag;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// 扫描出的单条目元信息：只登记名字 / 精度 / 形状 / 元素数 / 磁盘字节，不持有存储句柄或文件字节。
#[derive(Clone, Debug)]
pub struct EntryMeta {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub numel: usize,
    pub bytes: usize,
}

/// 按名字首段聚合的分组统计：条目数、元素总数与磁盘字节总和。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupStat {
    pub prefix: String,
    pub entries: usize,
    pub param_count: usize,
    pub total_bytes: usize,
}

/// 元信息扫描结果：格式、自由元数据与条目清单；不含任何已物化权重。
#[derive(Clone, Debug, Default)]
pub struct InspectedFile {
    pub format: FormatKind,
    pub metadata: Vec<(String, String)>,
    pub entries: Vec<EntryMeta>,
}

impl InspectedFile {
    /// 条目参数总数（元素个数求和）。
    pub fn param_count(&self) -> usize {
        self.entries.iter().map(|e| e.numel).sum()
    }

    /// 条目磁盘字节总和（精度 × 形状推算）。
    pub fn total_bytes(&self) -> usize {
        self.entries.iter().map(|e| e.bytes).sum()
    }

    /// 按名精确查找条目元信息；不存在返回 `None`。
    pub fn get(&self, name: &str) -> Option<&EntryMeta> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// 通用谓词过滤：返回仅保留命中条目的清单副本（格式与自由元数据原样保留）。
    pub fn filter(&self, pred: impl Fn(&EntryMeta) -> bool) -> Self {
        Self {
            format: self.format,
            metadata: self.metadata.clone(),
            entries: self.entries.iter().filter(|e| pred(e)).cloned().collect(),
        }
    }

    /// 名字前缀过滤：保留 `name.starts_with(prefix)` 的条目；段边界筛选请走 [`filter`](Self::filter) 自定义谓词。
    pub fn prefix(&self, prefix: &str) -> Self {
        self.filter(|e| e.name.starts_with(prefix))
    }

    /// 按名字首个 `.` 段分组统计（无点名整名单独成组）；分组按首次出现顺序排列。
    pub fn groups(&self) -> Vec<GroupStat> {
        let mut order: Vec<String> = Vec::new();
        let mut agg: HashMap<String, GroupStat> = HashMap::new();
        for entry in &self.entries {
            let key = entry
                .name
                .split('.')
                .next()
                .unwrap_or(&entry.name)
                .to_string();
            let stat = agg.entry(key.clone()).or_insert_with(|| GroupStat {
                prefix: key.clone(),
                entries: 0,
                param_count: 0,
                total_bytes: 0,
            });
            if stat.entries == 0 {
                order.push(key);
            }
            stat.entries += 1;
            stat.param_count += entry.numel;
            stat.total_bytes += entry.bytes;
        }
        order
            .into_iter()
            // 不变量：`order` 键均由上方 `agg.entry` 首次插入时登记，键集合 ⊆ `agg`，remove 必命中。
            .map(|k| agg.remove(&k).expect("group"))
            .collect()
    }
}

/// 格式编解码契约。写出统一为**追加**语义（在 `out` 末尾续写整份档案）。
pub(crate) trait WeightCodec: Send + Sync {
    fn kind(&self) -> FormatKind;
    /// 按载体读入：文件映射块走零拷贝切片，内存字节走拷贝装配。
    fn read_body(&self, body: &Body<'_>) -> Result<WeightBag>;

    /// 惰性读入：头段 `head` 解索引，条目挂共享按需后端 `source`；`file_len` 为整文件总长。
    /// 容器族未实现时回退显式不支持错误。
    fn read_lazy(
        &self,
        _source: Arc<dyn LazySource>,
        _head: &[u8],
        _file_len: usize,
    ) -> Result<WeightBag> {
        Err(FrameError::Format(format!(
            "{}: lazy loading unsupported",
            self.kind().short_name()
        )))
    }

    /// 元信息扫描：解索引 / 目录出条目清单，不挂载存储、不读数据段；未实现回退显式错误。
    fn inspect(
        &self,
        _source: Arc<dyn LazySource>,
        _head: &[u8],
        _file_len: usize,
    ) -> Result<InspectedFile> {
        Err(FrameError::Format(format!(
            "{}: inspect unsupported",
            self.kind().short_name()
        )))
    }

    /// 内存字节读入（载体无 backing 块时的便捷入口）。
    fn read(&self, bytes: &[u8]) -> Result<WeightBag> {
        self.read_body(&Body::Bytes(bytes))
    }
    fn write(&self, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()>;
}

/// 格式族 → 编解码实现注册表；新增格式只在此登记一次，读 / 写分派共用同一查找表。
fn registry() -> &'static HashMap<FormatKind, Arc<dyn WeightCodec>> {
    static REG: OnceLock<HashMap<FormatKind, Arc<dyn WeightCodec>>> = OnceLock::new();
    REG.get_or_init(|| {
        let formats: Vec<Arc<dyn WeightCodec>> = vec![
            Arc::new(stream::ManifestIndex),
            Arc::new(stream::JsonIndex),
            Arc::new(stream::KvIndex),
            Arc::new(container::PickleContainer),
            Arc::new(container::ArrayContainer),
        ];
        formats.into_iter().map(|f| (f.kind(), f)).collect()
    })
}

/// 取格式族对应的编解码实现；未登记返回显式错误。
fn codec_of(kind: FormatKind) -> Result<Arc<dyn WeightCodec>> {
    registry()
        .get(&kind)
        .cloned()
        .ok_or_else(|| FrameError::Format(format!("weight format `{kind:?}` not registered")))
}

/// 按字节头自动识别格式；`ext` 供共享魔数的容器族（torch / npz）扩展名仲裁。
pub fn detect(bytes: &[u8], ext: Option<&str>) -> Result<FormatKind> {
    crate::weight::probe(bytes, ext)
        .ok_or_else(|| FrameError::Format("unknown weight format".into()))
}

/// 按字节自动识别并读取（无扩展名仲裁）。
pub fn read(bytes: &[u8]) -> Result<WeightBag> {
    read_as(detect(bytes, None)?, bytes)
}

/// 从文件只读映射装载整份档案：档案字节不经过 `Vec` 拷贝，识别与解析直接借用映射段。
pub fn read_file(path: &std::path::Path) -> Result<WeightBag> {
    let block = crate::storage::Storage::mmap_block(path)?;
    let ext = path.extension().and_then(|e| e.to_str());
    let codec = codec_of(detect(block.bytes(), ext)?)?;
    after_load(codec.read_body(&Body::Block(block))?)
}

/// 惰性装载整份档案：只读索引头段，数据段不映射不读入；条目挂文件按需后端，首次访问物化。
/// 索引段超过 [`LAZY_HEAD_CHUNK`] 时首段不足，显式报格式错误（超大索引流式扩读留后续）。
pub fn read_lazy_file(path: &std::path::Path) -> Result<WeightBag> {
    let source = lazy_source_for(path)?;
    let file_len = source.len();
    let head = read_head(path, file_len)?;
    let ext = path.extension().and_then(|e| e.to_str());
    let codec = codec_of(detect(&head, ext)?)?;
    after_load(codec.read_lazy(source, &head, file_len)?)
}

/// 元信息扫描整份档案：只读索引 / 目录出条目清单与参数 / 字节统计，不挂载存储、不读数据段、不物化。
pub fn inspect_lazy_file(path: &std::path::Path) -> Result<InspectedFile> {
    let source = lazy_source_for(path)?;
    let file_len = source.len();
    let head = read_head(path, file_len)?;
    let ext = path.extension().and_then(|e| e.to_str());
    let codec = codec_of(detect(&head, ext)?)?;
    codec.inspect(source, &head, file_len)
}

/// 全量装载多分片权重包：读索引 `weight_map` → 逐分片整包读入 → 按清单归并；分片须同族格式。
/// 分片文件名按索引所在目录解析为相对路径；归并后清单名集与条目名集双向对账。
///
/// # Errors
/// 索引读取 / 解析失败、分片缺件、跨片重名、分片格式族不一致或清单与条目名集不符时返回 [`FrameError`]。
pub fn read_shard_pack(index_path: &std::path::Path) -> Result<WeightBag> {
    let (manifest, base) = manifest_from_index(index_path)?;
    load_shards(&manifest, &base, read_file)
}

/// 惰性装载多分片权重包：逐分片走 [`read_lazy_file`]，条目挂各自分片按需后端；归并与对账口径
/// 同 [`read_shard_pack`]，物化时从所属分片来源读入。
///
/// # Errors
/// 同 [`read_shard_pack`]；分片惰性读取不支持的格式族随各自门面返回显式错误。
pub fn read_lazy_shard_pack(index_path: &std::path::Path) -> Result<WeightBag> {
    let (manifest, base) = manifest_from_index(index_path)?;
    load_shards(&manifest, &base, read_lazy_file)
}

/// 惰性装载远程 HTTP 权重包：经 Range 端口探测总长，套一层缓存装饰器（区间合并 / 预取 /
/// 可选磁盘稀疏缓存）后挂 [`LazyRemote`] 来源；头段经端口读入，数据段不整包下载，
/// 条目首次访问时按区间物化。`https://` 需 `remote-tls` feature，否则由传输端口拒绝。
pub fn read_lazy_remote(url: &str) -> Result<WeightBag> {
    let config = crate::weight::config::remote_config().clone();
    let raw = crate::std::remote::HttpRemote::open(url, config.clone())?;
    let transport =
        crate::std::remote::CachedRemote::wrap(raw, config.cache_policy(), &cache_key_for(url))?;
    let source = LazyRemote::open(transport)?;
    assemble_lazy(source, url_ext(url))
}

/// 惰性装载多分片远程权重包：每片 URL 经 Range 端口探测并套缓存装饰器，按全局区间组
/// [`RemoteShardSet`] 路由；跨片读取自动切片转发拼接。片总长须与声明区间一致。
pub fn read_lazy_remote_shards(
    shards: &[crate::std::remote::RemoteShardSource],
) -> Result<WeightBag> {
    let config = crate::weight::config::remote_config().clone();
    let mut entries = Vec::with_capacity(shards.len());
    for shard in shards {
        let raw = crate::std::remote::HttpRemote::open(&shard.url, config.clone())?;
        let transport = crate::std::remote::CachedRemote::wrap(
            raw,
            config.cache_policy(),
            &cache_key_for(&shard.url),
        )?;
        let span = shard.end.checked_sub(shard.start).ok_or_else(|| {
            FrameError::Format(format!(
                "remote shard: invalid range {}..{}",
                shard.start, shard.end
            ))
        })?;
        let length = transport.content_len()?;
        if length != span {
            return Err(FrameError::Format(format!(
                "remote shard: url {} length {length} != declared span {span}",
                shard.url
            )));
        }
        entries.push(crate::std::remote::ShardEntry {
            start: shard.start,
            end: shard.end,
            transport,
        });
    }
    let transport = crate::std::remote::RemoteShardSet::wrap(entries)?;
    let source = LazyRemote::open(transport)?;
    let ext = shards.first().and_then(|shard| url_ext(&shard.url));
    assemble_lazy(source, ext)
}

/// 以 URL 的 SHA-256 前 16 位 hex 作为磁盘缓存对象键，避免路径分隔符与非法字符。
fn cache_key_for(url: &str) -> String {
    let digest = crate::std::sha2::digest(url.as_bytes());
    let hex: String = digest.iter().map(|b| format!("{:02x}", b)).collect();
    hex.chars().take(16).collect()
}

/// 惰性装配收口：经来源读头段 → 识别格式 → codec 挂来源装配；头段读取走 [`LazySource`] 契约，
/// 本地 / 远程来源同构，便于用内存夹具对拍装配回路。
fn assemble_lazy(source: Arc<dyn LazySource>, ext: Option<&str>) -> Result<WeightBag> {
    let file_len = source.len();
    let head = read_head_from_source(&source, file_len)?;
    let codec = codec_of(detect(&head, ext)?)?;
    after_load(codec.read_lazy(source, &head, file_len)?)
}

/// 从 URL 末段取扩展名（供共享魔数的容器族扩展名仲裁）；去查询串 / 片段，无点号返回 `None`。
fn url_ext(url: &str) -> Option<&str> {
    let path = url.split('/').next_back()?;
    let path = path.split(['?', '#']).next()?;
    path.rsplit_once('.')
        .map(|(_, ext)| ext)
        .filter(|ext| !ext.is_empty())
}

/// 读取并解析分片索引；返回清单与其所在目录（分片相对路径基目录）。
fn manifest_from_index(
    index_path: &std::path::Path,
) -> Result<(ShardManifest, std::path::PathBuf)> {
    let bytes = std::fs::read(index_path)
        .map_err(|err| FrameError::Format(format!("shard index: read {index_path:?}: {err}")))?;
    let manifest = ShardManifest::parse(&bytes)?;
    let base = index_path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .map(std::path::Path::to_path_buf)
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    Ok((manifest, base))
}

/// 按清单逐分片调用 `load` 装载，校验同族格式后归并并双向对账；`load` 内部已完成装载后适配。
fn load_shards<F>(
    manifest: &ShardManifest,
    base: &std::path::Path,
    mut load: F,
) -> Result<WeightBag>
where
    F: FnMut(&std::path::Path) -> Result<WeightBag>,
{
    let mut loaded: Vec<(String, WeightBag)> = Vec::new();
    let mut expected_kind: Option<FormatKind> = None;
    for shard in manifest.shards() {
        let bag = load(&base.join(shard.file()))?;
        if let Some(kind) = expected_kind {
            if bag.format() != kind {
                return Err(FrameError::Format(format!(
                    "shard: mixed format kinds across shards ({} vs {})",
                    kind.short_name(),
                    bag.format().short_name()
                )));
            }
        } else {
            expected_kind = Some(bag.format());
        }
        loaded.push((shard.file().to_string(), bag));
    }

    let refs: Vec<(&str, &WeightBag)> = loaded
        .iter()
        .map(|(file, bag)| (file.as_str(), bag))
        .collect();
    let merged = merge_shards(manifest, &refs)?;
    manifest.verify_entries(&merged)?;
    Ok(merged)
}

/// 按档案惰性策略 + 文件大小 + 编译平台解析后端并打开按需来源；后端选型与打开收口于此。
fn lazy_source_for(path: &std::path::Path) -> Result<Arc<dyn LazySource>> {
    let file_len = std::fs::metadata(path)
        .map_err(|err| FrameError::Format(format!("lazy: stat {path:?}: {err}")))?
        .len() as usize;
    let backend = crate::weight::config::lazy_config().select(file_len, cfg!(unix));
    lazy_source(path, backend)
}

/// 头段首读上限：索引 / 头在此内一次性读入，数据段不进入缓冲。
const LAZY_HEAD_CHUNK: usize = 1 << 20;

fn read_head(path: &std::path::Path, file_len: usize) -> Result<Vec<u8>> {
    let mut file = std::fs::File::open(path)
        .map_err(|err| FrameError::Format(format!("lazy file: open {err}")))?;
    let cap = file_len.min(LAZY_HEAD_CHUNK);
    let mut head = vec![0u8; cap];
    let read = std::io::Read::read(&mut file, &mut head)?;
    head.truncate(read);
    Ok(head)
}

/// 经按需来源读首段索引头；远程 / 本地后端走同一 [`LazySource`] 契约，空包返回空头段。
fn read_head_from_source(source: &Arc<dyn LazySource>, file_len: usize) -> Result<Vec<u8>> {
    let cap = file_len.min(LAZY_HEAD_CHUNK);
    let mut head = vec![0u8; cap];
    if cap > 0 {
        source.read_into(0, cap, &mut head)?;
    }
    Ok(head)
}

/// 按指定格式族读取。
pub fn read_as(kind: FormatKind, bytes: &[u8]) -> Result<WeightBag> {
    after_load(codec_of(kind)?.read(bytes)?)
}

/// 装载后处理：先套档案 naming 规则（过滤 / 改名），再套 adapter 规则（transpose / cast / slice）；
/// 两段规则表均为空时原样返回，不克隆条目。
fn after_load(bag: WeightBag) -> Result<WeightBag> {
    let bag = crate::weight::config::naming_config().apply(&bag)?;
    apply_adapters(bag, &crate::weight::config::adapter_config())
}

/// 装载后处理收口：按给定适配配置套用规则；空配置直通。抽出纯函数便于在测试中注入规则表，
/// 不必经静态档案装配。
fn apply_adapters(
    bag: WeightBag,
    config: &crate::weight::adapter::AdapterConfig,
) -> Result<WeightBag> {
    if config.rules().is_empty() {
        return Ok(bag);
    }
    config.apply(&bag)
}

/// 以指定格式族写出（追加到 `out`）。
pub fn write(kind: FormatKind, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
    codec_of(kind)?.write(bag, out)
}

/// 以指定格式族原子落盘：先写同目录临时 sibling → `sync_all` 刷盘 → `rename` 覆盖目标；
/// 断电 / 进程中断不留半截权重文件，目标要么完整旧版要么完整新版。对标 burn scratch+rename。
///
/// # Errors
/// 组包、临时文件创建 / 刷盘或原子替换失败时返回 [`FrameError::Format`]；临时文件在替换失败后清理。
pub fn write_file(kind: FormatKind, bag: &WeightBag, path: &std::path::Path) -> Result<()> {
    let mut archive = Vec::new();
    write(kind, bag, &mut archive)?;
    atomic_replace(path, &archive)
}

/// 内存字节 → 目标文件的原子替换；`bytes` 为最终落盘的完整档案。
fn atomic_replace(path: &std::path::Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let parent = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or(std::path::Path::new("."));
    let file_name = path
        .file_name()
        .ok_or_else(|| FrameError::Format("write_file: missing file name".into()))?;
    let mut tmp = parent.join(file_name);
    tmp.set_extension(format!("llmtmp.{}", std::process::id()));

    {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::format::assemble;
    use super::*;
    use crate::dtype::DType;
    use crate::weight::{CodecCategory, WeightEntry, REGISTRY};

    // ── 线格式档案 ──

    crate::rstest!(format_archive_shipped_declares_every_format, [] {
        let loaded = assemble("").expect("随仓格式档案装配");
        assert_eq!(loaded.limits.max_prealloc, 4096);
        assert_eq!(loaded.limits.max_rank, 8);
        for descriptor in REGISTRY {
            let kind = descriptor.kind;
            let spec = loaded.specs.get(&kind).expect("每种格式有规格");
            assert_eq!(spec.magic, kind.magic().unwrap_or_default().to_vec());
        }
        assert_eq!(spec(FormatKind::L2m).checksum.as_deref(), Some("fnv1a32"));
        assert_eq!(spec(FormatKind::Gguf).version, 3);
        assert_eq!(
            spec(FormatKind::Gguf).alignment_key.as_deref(),
            Some("general.alignment")
        );
        assert_eq!(spec(FormatKind::Torch).index_member, "data.pkl");
        assert_eq!(spec(FormatKind::Numpy).member_suffix, ".npy");
    });

    crate::rstest!(format_archive_covers_every_format_with_dtype_table, [] {
        let loaded = assemble("").expect("内置层装配");
        for descriptor in REGISTRY {
            let kind = descriptor.kind;
            let spec = loaded.specs.get(&kind).expect("每种格式有规格");
            // L2MF 用仓内精度 repr 字节，其余四种格式的码位表必须非空。
            assert_eq!(spec.dtypes.iter().count() > 0, kind != FormatKind::L2m);
        }
        assert_eq!(
            spec(FormatKind::SafeTensors).dtypes.decode("BOOL").expect("BOOL"),
            DType::Bool
        );
        assert_eq!(spec(FormatKind::Gguf).dtypes.encode(DType::Q4_K).expect("q4_k"), "12");
        assert_eq!(
            spec(FormatKind::Torch).dtypes.decode("FloatStorage").expect("storage"),
            DType::F32
        );
        assert_eq!(spec(FormatKind::Numpy).dtypes.encode(DType::F16).expect("f16"), "f2");
    });

    crate::rstest!(format_archive_overrides_wire_parameters, [] {
        let loaded = assemble(
            "[limits]\nmax_rank = 4\n\n[[formats]]\nname = \"safetensors\"\nheader_cap = 1024\nalignment = 8\nentries_aligned = true\n",
        )
        .expect("覆盖项装配");
        assert_eq!(loaded.limits.max_rank, 4);
        let spec = loaded.specs.get(&FormatKind::SafeTensors).expect("规格");
        assert_eq!(spec.header_cap, 1024);
        assert_eq!(spec.layout(), wire::Layout::of(8, true));
    });

    crate::rstest!(format_archive_overrides_dtype_table, [] {
        let loaded = assemble(
            "[[formats]]\nname = \"safetensors\"\n[formats.dtypes]\nf32 = \"F32\"\n",
        )
        .expect("码位表覆盖装配");
        let table = &loaded.specs.get(&FormatKind::SafeTensors).expect("规格").dtypes;
        assert_eq!(table.iter().count(), 1);
        assert!(table.encode(DType::F64).is_err());
    });

    crate::rstest!(format_archive_rejects_unknown_keys_and_names, [] {
        for text in [
            "[bogus]\nx = 1\n",
            "[[formats]]\nname = \"gguf\"\nbogus = 1\n",
            "[[formats]]\nname = \"onnx\"\n",
            "[limits]\nbogus = 1\n",
        ] {
            assert!(assemble(text).is_err(), "应拒绝：{text}");
        }
    });

    crate::rstest!(format_archive_rejects_bad_category_and_values, [] {
        for text in [
            "[[formats]]\nname = \"gguf\"\ncategory = \"archive\"\n",
            "[[formats]]\nname = \"gguf\"\ncategory = \"flat\"\nalignment = 0\n",
            "[[formats]]\nname = \"l2mf\"\nchecksum = \"crc32\"\n",
            "[[formats]]\nname = \"gguf\"\nmagic = \"\u{0100}\"\n",
        ] {
            assert!(assemble(text).is_err(), "应拒绝：{text}");
        }
    });

    // ── 门面分派 ──

    crate::rstest!(detect_by_magic_and_header, [] {
        let mut gguf = vec![0u8; 16];
        gguf[0..4].copy_from_slice(b"GGUF");
        assert_eq!(detect(&gguf, None).expect("detect"), FormatKind::Gguf);
        let mut l2mf = vec![0u8; 16];
        l2mf[0..4].copy_from_slice(b"L2MF");
        assert_eq!(detect(&l2mf, None).expect("detect"), FormatKind::L2m);
        let mut safe = vec![0u8; 10];
        safe[0..8].copy_from_slice(&2u64.to_le_bytes());
        safe[8] = b'{';
        safe[9] = b'}';
        assert_eq!(detect(&safe, None).expect("detect"), FormatKind::SafeTensors);
        assert!(detect(&[0u8; 8], None).is_err());
    });

    crate::rstest!(write_appends_and_roundtrips, [] {
        use crate::test::{fixture_f32, read_f32};
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert("head", WeightEntry::new(fixture_f32(&[2], &[0.5, -0.5])))
            .expect("valid name");
        bag.set_metadata("arch", "detect-roundtrip");

        let mut out = b"prefix".to_vec();
        write(FormatKind::L2m, &bag, &mut out).expect("l2mf write");
        assert!(out.starts_with(b"prefix"), "写出为追加语义");
        let back = read_as(FormatKind::L2m, &out[6..]).expect("read");
        assert_eq!(read_f32(&back.get("head").expect("entry").tensor), vec![0.5, -0.5]);
        assert_eq!(back.metadata("arch"), Some("detect-roundtrip"));

        let mut safe = Vec::new();
        write(FormatKind::SafeTensors, &bag, &mut safe).expect("safe write");
        let back_safe = read(&safe).expect("safe detect+read");
        assert_eq!(back_safe.format(), FormatKind::SafeTensors);
        assert_eq!(
            read_f32(&back_safe.get("head").expect("entry").tensor),
            vec![0.5, -0.5]
        );
    });

    #[cfg(unix)]
    crate::rstest!(read_file_maps_every_format_zero_copy, [] {
        use crate::storage::StorageKind;
        use crate::test::{fixture_f32, read_f32};
        for descriptor in REGISTRY {
            let kind = descriptor.kind;
            let mut bag = WeightBag::new(kind);
            bag.insert("head", WeightEntry::new(fixture_f32(&[2], &[0.25, -0.25])))
                .expect("valid name");
            let mut archive = Vec::new();
            write(kind, &bag, &mut archive).expect("write");
            let path = std::env::temp_dir().join(format!("llm-format-{}-{}.bin", kind.short_name(), std::process::id()));
            std::fs::write(&path, &archive).expect("write fixture");
            let back = read_file(&path).expect("mmap read");
            assert_eq!(back.format(), kind);
            // 单数组 .npy 会把成员名归一为 "array"，按唯一条目取。
            let (_, entry) = back.entries().next().expect("entry");
            let view = &entry.tensor;
            assert_eq!(read_f32(view), vec![0.25, -0.25]);
            assert!(
                matches!(view.storage().kind(), StorageKind::Slice { .. }),
                "{} 应按映射块切片装配",
                kind.short_name()
            );
            let _ = std::fs::remove_file(&path);
        }
    });

    crate::rstest!(read_lazy_file_assembles_deferred_then_materializes, [] {
        use crate::test::fixture_f32;
        for descriptor in REGISTRY {
            // 容器族（torch/numpy）延迟目录属 P1，门面回退显式不支持；本用例只覆盖 stream 三族。
            if descriptor.kind.category() != CodecCategory::Flat {
                continue;
            }
            let kind = descriptor.kind;
            let mut bag = WeightBag::new(kind);
            bag.insert(
                "head",
                WeightEntry::new(fixture_f32(&[2], &[0.25, -0.25])),
            )
            .expect("valid name");
            let mut archive = Vec::new();
            write(kind, &bag, &mut archive).expect("write");
            let path = std::env::temp_dir().join(format!("llm-lazy-{}-{}.bin", kind.short_name(), std::process::id()));
            std::fs::write(&path, &archive).expect("write fixture");

            let mut lazy = read_lazy_file(&path).expect("lazy read");
            assert_eq!(lazy.format(), kind);
            assert_eq!(
                lazy.resident_bytes(),
                0,
                "{} 惰性条目不计驻留",
                kind.short_name()
            );
            for (_, entry) in lazy.entries() {
                assert!(
                    entry.tensor.storage().is_lazy(),
                    "{} 应挂惰性后端",
                    kind.short_name()
                );
            }

            let bytes = lazy.materialized("head").expect("materialize");
            let got: Vec<f32> = (0..2)
                .map(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
                .collect();
            assert_eq!(got, vec![0.25, -0.25]);
            assert!(lazy.resident_bytes() > 0, "物化后计入驻留");
            let _ = std::fs::remove_file(&path);
        }
    });

    crate::rstest!(read_lazy_file_l2mf_checksum_rejects_tamper_on_materialize, [] {
        use crate::test::fixture_f32;
        let kind = FormatKind::L2m;
        let mut bag = WeightBag::new(kind);
        bag.insert("head", WeightEntry::new(fixture_f32(&[2], &[0.25, -0.25])))
            .expect("valid name");
        let mut archive = Vec::new();
        write(kind, &bag, &mut archive).expect("write");
        // 翻转数据段最后一个字节；惰性装配期不读 chunk，篡改推迟到物化取出字节后对账拒绝。
        let last = archive.len() - 1;
        archive[last] ^= 0xFF;
        let path = std::env::temp_dir().join(format!("llm-lazy-l2mf-tamper-{}.bin", std::process::id()));
        std::fs::write(&path, &archive).expect("write fixture");

        let mut lazy = read_lazy_file(&path).expect("lazy read");
        let err = lazy
            .materialized("head")
            .expect_err("tamper rejected on materialize");
        assert!(format!("{err}").contains("checksum mismatch"));
        let _ = std::fs::remove_file(&path);
    });

    crate::rstest!(read_lazy_file_container_family_materializes, [] {
        use crate::test::fixture_f32;
        for descriptor in REGISTRY {
            if descriptor.kind.category() != CodecCategory::Archive {
                continue;
            }
            let kind = descriptor.kind;
            let mut bag = WeightBag::new(kind);
            bag.insert(
                "head",
                WeightEntry::new(fixture_f32(&[3], &[0.5, -0.25, 0.75])),
            )
            .expect("valid name");
            let ext = kind.extensions()[0];
            let path = std::env::temp_dir().join(format!("llm-lazyc-{}-{}.{}", kind.short_name(), std::process::id(), ext));
            write_file(kind, &bag, &path).expect("write file");

            let mut lazy = read_lazy_file(&path).expect("lazy read");
            assert_eq!(lazy.format(), kind);
            assert_eq!(
                lazy.resident_bytes(),
                0,
                "{} 惰性条目不计驻留",
                kind.short_name()
            );
            for (_, entry) in lazy.entries() {
                assert!(
                    entry.tensor.storage().is_lazy(),
                    "{} 应挂惰性后端",
                    kind.short_name()
                );
            }
            let name = lazy.entries().next().expect("entry").0.clone();
            let bytes = lazy.materialized(&name).expect("materialize");
            let got: Vec<f32> = (0..3)
                .map(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
                .collect();
            assert_eq!(got, vec![0.5, -0.25, 0.75]);
            assert!(lazy.resident_bytes() > 0, "物化后计入驻留");
            let _ = std::fs::remove_file(&path);
        }
    });

    crate::rstest!(read_lazy_file_npz_multi_member_materializes, [] {
        use crate::test::fixture_f32;
        let mut bag = WeightBag::new(FormatKind::Numpy);
        bag.insert(
            "w.a",
            WeightEntry::new(fixture_f32(&[2], &[0.5, -0.5])),
        )
        .expect("entry a");
        bag.insert(
            "w.b",
            WeightEntry::new(fixture_f32(&[2], &[0.25, 0.75])),
        )
        .expect("entry b");
        let path = std::env::temp_dir().join(format!("llm-lazym-{}.npz", std::process::id()));
        write_file(FormatKind::Numpy, &bag, &path).expect("write npz");

        // PK 魔数与 torch 共享：扩展名 `npz` 仲裁为 numpy，中央目录逐成员挂惰性区间。
        let mut lazy = read_lazy_file(&path).expect("lazy read npz");
        assert_eq!(lazy.format(), FormatKind::Numpy);
        assert_eq!(lazy.entries().count(), 2);
        assert_eq!(lazy.resident_bytes(), 0);
        for (_, entry) in lazy.entries() {
            assert!(entry.tensor.storage().is_lazy());
        }
        for (name, expected) in [("w.a", vec![0.5_f32, -0.5]), ("w.b", vec![0.25, 0.75])] {
            let bytes = lazy.materialized(name).expect("materialize");
            let got: Vec<f32> = (0..2)
                .map(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
                .collect();
            assert_eq!(got, expected, "{name}");
        }
        let _ = std::fs::remove_file(&path);
    });

    crate::rstest!(read_lazy_file_rejects_truncated_container, [] {
        use crate::test::fixture_f32;
        let mut bag = WeightBag::new(FormatKind::Numpy);
        bag.insert(
            "w.a",
            WeightEntry::new(fixture_f32(&[2], &[0.5, -0.5])),
        )
        .expect("entry");
        let path = std::env::temp_dir().join(format!("llm-lazytrunc-{}.npz", std::process::id()));
        write_file(FormatKind::Numpy, &bag, &path).expect("write npz");
        let bytes = std::fs::read(&path).expect("read");
        // 截掉尾部中央目录 / EOCD：目录解析应显式报格式错误，不静默装配出越界条目。
        let half = bytes.len() / 2;
        std::fs::write(&path, &bytes[..half]).expect("truncate");
        assert!(read_lazy_file(&path).is_err(), "截断 npz 应拒绝");
        let _ = std::fs::remove_file(&path);
    });

    crate::rstest!(read_lazy_file_torch_multi_member_materializes, [] {
        use crate::test::fixture_f32;
        let mut bag = WeightBag::new(FormatKind::Torch);
        bag.insert(
            "layer.a",
            WeightEntry::new(fixture_f32(&[2], &[1.0, 2.0])),
        )
        .expect("entry a");
        bag.insert(
            "layer.b",
            WeightEntry::new(fixture_f32(&[3], &[3.0, 4.0, 5.0])),
        )
        .expect("entry b");
        let path = std::env::temp_dir().join(format!("llm-lazyt-{}.pth", std::process::id()));
        write_file(FormatKind::Torch, &bag, &path).expect("write pth");

        let mut lazy = read_lazy_file(&path).expect("lazy read pth");
        assert_eq!(lazy.format(), FormatKind::Torch);
        assert_eq!(lazy.entries().count(), 2);
        assert_eq!(lazy.resident_bytes(), 0);
        for (_, entry) in lazy.entries() {
            assert!(entry.tensor.storage().is_lazy());
        }
        for (name, expected) in [
            ("layer.a", vec![1.0_f32, 2.0]),
            ("layer.b", vec![3.0, 4.0, 5.0]),
        ] {
            let bytes = lazy.materialized(name).expect("materialize");
            let n = expected.len();
            let got: Vec<f32> = (0..n)
                .map(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
                .collect();
            assert_eq!(got, expected, "{name}");
        }
        let _ = std::fs::remove_file(&path);
    });

    crate::rstest!(inspect_lazy_file_reports_entry_metadata, [] {
        use crate::test::fixture_f32;
        for descriptor in REGISTRY {
            let kind = descriptor.kind;
            let mut bag = WeightBag::new(kind);
            bag.insert(
                "head",
                WeightEntry::new(fixture_f32(&[2], &[0.25, -0.25])),
            )
            .expect("valid name");
            let ext = kind.extensions()[0];
            let path = std::env::temp_dir().join(format!("llm-inspect-{}-{}.{}", kind.short_name(), std::process::id(), ext));
            write_file(kind, &bag, &path).expect("write");

            let inspected = inspect_lazy_file(&path).expect("inspect");
            assert_eq!(inspected.format, kind);
            assert_eq!(inspected.entries.len(), 1);
            let meta = &inspected.entries[0];
            assert_eq!(meta.dtype, DType::F32);
            assert_eq!(meta.shape, vec![2]);
            assert_eq!(meta.numel, 2);
            assert_eq!(meta.bytes, 8);
            assert_eq!(inspected.param_count(), 2);
            assert_eq!(inspected.total_bytes(), 8);
            let _ = std::fs::remove_file(&path);
        }
    });

    crate::rstest!(inspect_lazy_file_npz_counts_multi_entries, [] {
        use crate::test::fixture_f32;
        let mut bag = WeightBag::new(FormatKind::Numpy);
        bag.insert(
            "w.a",
            WeightEntry::new(fixture_f32(&[2], &[0.5, -0.5])),
        )
        .expect("entry a");
        bag.insert(
            "w.b",
            WeightEntry::new(fixture_f32(&[3], &[0.25, 0.75, 1.0])),
        )
        .expect("entry b");
        let path = std::env::temp_dir().join(format!("llm-inspectm-{}.npz", std::process::id()));
        write_file(FormatKind::Numpy, &bag, &path).expect("write npz");

        let inspected = inspect_lazy_file(&path).expect("inspect npz");
        assert_eq!(inspected.format, FormatKind::Numpy);
        assert_eq!(inspected.entries.len(), 2);
        assert_eq!(inspected.param_count(), 5);
        assert_eq!(inspected.total_bytes(), 20);
        let _ = std::fs::remove_file(&path);
    });

    crate::rstest!(inspected_file_filters_prefixes_and_groups, [] {
        let entries = vec![
            EntryMeta {
                name: "w.a".into(),
                dtype: DType::F32,
                shape: vec![2],
                numel: 2,
                bytes: 8,
            },
            EntryMeta {
                name: "w.b".into(),
                dtype: DType::F32,
                shape: vec![3],
                numel: 3,
                bytes: 12,
            },
            EntryMeta {
                name: "head".into(),
                dtype: DType::F32,
                shape: vec![1],
                numel: 1,
                bytes: 4,
            },
        ];
        let file = InspectedFile {
            format: FormatKind::Numpy,
            metadata: vec![],
            entries,
        };

        // 精确查找与未命中。
        assert_eq!(file.get("w.a").expect("a").numel, 2);
        assert!(file.get("nope").is_none());

        // 前缀过滤：保留 `w.` 段两条，汇总元素数与字节。
        let w = file.prefix("w.");
        assert_eq!(w.entries.len(), 2);
        assert_eq!(w.param_count(), 5);
        assert_eq!(w.total_bytes(), 20);

        // 通用谓词：按元素数过滤出单元素条目。
        let single = file.filter(|e| e.numel == 1);
        assert_eq!(single.entries.len(), 1);
        assert_eq!(single.entries[0].name, "head");

        // 分组：首段 `w` 聚合两条，`head` 无点名单独成组，按首次出现顺序排列。
        let groups = file.groups();
        let wg = groups.iter().find(|g| g.prefix == "w").expect("w group");
        assert_eq!((wg.entries, wg.param_count, wg.total_bytes), (2, 5, 20));
        let hg = groups
            .iter()
            .find(|g| g.prefix == "head")
            .expect("head group");
        assert_eq!((hg.entries, hg.param_count, hg.total_bytes), (1, 1, 4));
    });

    crate::rstest!(write_file_atomic_roundtrip_and_no_tmp_left, [] {
        use crate::test::{fixture_f32, read_f32};
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "head",
            WeightEntry::new(fixture_f32(&[2], &[0.5, -0.5])),
        )
        .expect("valid entry");
        let path = std::env::temp_dir().join(format!("llm-atomic-{}.l2mf", std::process::id()));
        write_file(FormatKind::L2m, &bag, &path).expect("atomic write");

        let bytes = std::fs::read(&path).expect("written file");
        let back = read_as(FormatKind::L2m, &bytes).expect("read back");
        assert_eq!(
            read_f32(&back.get("head").expect("entry").tensor),
            vec![0.5, -0.5]
        );

        // 替换成功后本进程的临时 sibling 不留残。
        let tmp = path.with_extension(format!("llmtmp.{}", std::process::id()));
        assert!(!tmp.exists(), "temp sibling left behind");
        let _ = std::fs::remove_file(&path);
    });

    crate::rstest!(write_read_as_roundtrips_every_format_in_memory, [] {        use crate::test::{fixture_f32, read_f32};
        // 跨平台内存回路：写出字节 → 同格式按字节读回，逐元素对账；不依赖 mmap 文件映射。
        for descriptor in REGISTRY {
            let kind = descriptor.kind;
            let mut bag = WeightBag::new(kind);
            bag.insert(
                "head",
                WeightEntry::new(fixture_f32(&[3], &[0.5, -0.25, 0.75])),
            )
            .expect("valid entry");
            bag.set_metadata("arch", "persistence-roundtrip");

            let mut archive = Vec::new();
            write(kind, &bag, &mut archive).expect("write archive");
            let back = read_as(kind, &archive).expect("read back");

            let (_, entry) = back.entries().next().expect("roundtrip entry");
            assert_eq!(
                read_f32(&entry.tensor),
                vec![0.5, -0.25, 0.75],
                "{} tensor drifted",
                kind.short_name()
            );
        }
    });

    crate::rstest!(after_load_applies_injected_adapter_rules, [] {
        use crate::dtype::DType;
        use crate::test::fixture_f32;
        use crate::weight::adapter::{AdapterConfig, AdapterOp, AdapterRule};

        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "w.q",
            WeightEntry::new(fixture_f32(&[2], &[1.0, 2.0])),
        )
        .expect("q");
        bag.insert(
            "w.k",
            WeightEntry::new(fixture_f32(&[2], &[3.0, 4.0])),
        )
        .expect("k");

        // 空配置直通：条目不丢、精度不变。
        let passthrough = apply_adapters(bag.clone(), &AdapterConfig::new(vec![])).expect("passthrough");
        assert_eq!(passthrough.entry_count(), 2);
        assert_eq!(
            passthrough.get("w.q").expect("q").tensor.dtype(),
            DType::F32
        );

        let rules = vec![AdapterRule::exact(
            "w.q",
            AdapterOp::Cast {
                dtype: DType::I32,
            },
        )
        .expect("rule")];
        let applied = apply_adapters(passthrough, &AdapterConfig::new(rules)).expect("apply");
        assert_eq!(applied.get("w.q").expect("q").tensor.dtype(), DType::I32);
        assert_eq!(applied.get("w.k").expect("k").tensor.dtype(), DType::F32);
    });

    // ── 多分片 routing 门面 ──

    fn shard_pack_dir(tag: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("llm-shard-pack-{}-{}", tag, std::process::id()));
        std::fs::create_dir_all(&dir).expect("create pack dir");
        dir
    }

    fn write_shard(dir: &std::path::Path, file: &str, items: &[(&str, &[f32])]) {
        use crate::test::fixture_f32;
        let mut bag = WeightBag::new(FormatKind::L2m);
        for (name, elems) in items {
            bag.insert(*name, WeightEntry::new(fixture_f32(&[elems.len()], elems)))
                .expect("insert entry");
        }
        let mut archive = Vec::new();
        write(FormatKind::L2m, &bag, &mut archive).expect("write shard");
        std::fs::write(dir.join(file), &archive).expect("write shard file");
    }

    fn f32_le(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    #[cfg(unix)]
    crate::rstest!(read_shard_pack_merges_two_shards, [] {
        use crate::test::read_f32;
        let dir = shard_pack_dir("full");
        write_shard(&dir, "a.l2mf", &[("w.a", &[1.0])]);
        write_shard(&dir, "b.l2mf", &[("w.b", &[2.0, 3.0])]);
        let index = dir.join("model.index.json");
        std::fs::write(
            &index,
            br#"{"weight_map":{"w.a":"a.l2mf","w.b":"b.l2mf"}}"#,
        )
        .expect("index");

        let merged = read_shard_pack(&index).expect("merge pack");
        assert_eq!(merged.format(), FormatKind::L2m);
        assert_eq!(merged.entry_count(), 2);
        assert_eq!(
            read_f32(&merged.get("w.a").expect("a").tensor),
            vec![1.0]
        );
        assert_eq!(
            read_f32(&merged.get("w.b").expect("b").tensor),
            vec![2.0, 3.0]
        );
        let _ = std::fs::remove_dir_all(&dir);
    });

    crate::rstest!(read_lazy_shard_pack_materializes_per_shard, [] {
        let dir = shard_pack_dir("lazy");
        write_shard(&dir, "a.l2mf", &[("w.a", &[1.0])]);
        write_shard(&dir, "b.l2mf", &[("w.b", &[2.0, 3.0])]);
        let index = dir.join("model.index.json");
        std::fs::write(
            &index,
            br#"{"weight_map":{"w.a":"a.l2mf","w.b":"b.l2mf"}}"#,
        )
        .expect("index");

        let mut merged = read_lazy_shard_pack(&index).expect("lazy pack");
        assert_eq!(merged.entry_count(), 2);
        for (_, entry) in merged.entries() {
            assert!(
                entry.tensor.storage().is_lazy(),
                "条目应挂各自分片惰性后端"
            );
        }
        let a = merged.materialized("w.a").expect("mat a");
        let b = merged.materialized("w.b").expect("mat b");
        assert_eq!(f32_le(&a), vec![1.0]);
        assert_eq!(f32_le(&b), vec![2.0, 3.0]);
        let _ = std::fs::remove_dir_all(&dir);
    });

    #[cfg(unix)]
    crate::rstest!(read_shard_pack_rejects_entry_unlisted_in_index, [] {
        let dir = shard_pack_dir("extra");
        write_shard(&dir, "a.l2mf", &[("w.a", &[1.0])]);
        // b 片含清单登记的 w.b，另夹带未登记的 w.extra → 双向对账拒绝。
        write_shard(
            &dir,
            "b.l2mf",
            &[("w.b", &[2.0]), ("w.extra", &[3.0])],
        );
        let index = dir.join("model.index.json");
        std::fs::write(
            &index,
            br#"{"weight_map":{"w.a":"a.l2mf","w.b":"b.l2mf"}}"#,
        )
        .expect("index");
        assert!(read_shard_pack(&index).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    });

    #[cfg(unix)]
    crate::rstest!(read_shard_pack_rejects_missing_shard_file, [] {
        let dir = shard_pack_dir("missing");
        write_shard(&dir, "a.l2mf", &[("w.a", &[1.0])]);
        // 清单登记 b.l2mf，但该分片未落盘。
        let index = dir.join("model.index.json");
        std::fs::write(
            &index,
            br#"{"weight_map":{"w.a":"a.l2mf","w.b":"b.l2mf"}}"#,
        )
        .expect("index");
        assert!(read_shard_pack(&index).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    });

    crate::rstest!(url_extract_tail_extension, [] {
        assert_eq!(url_ext("http://host/weights/model.l2mf?x=1"), Some("l2mf"));
        assert_eq!(url_ext("http://host/model"), None);
        assert_eq!(url_ext("http://host/"), None);
    });

    crate::rstest!(assemble_lazy_from_memory_source_materializes, [] {
        use crate::storage::LazyOwned;
        use crate::test::fixture_f32;

        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert(
            "head",
            WeightEntry::new(fixture_f32(&[2], &[0.25, -0.25])),
        )
        .expect("insert");
        let mut archive = Vec::new();
        write(FormatKind::L2m, &bag, &mut archive).expect("write archive");

        let source = Arc::new(LazyOwned::new(archive));
        let mut lazy = assemble_lazy(source, Some("l2mf")).expect("assemble lazy");
        assert!(
            lazy.get("head").expect("head").tensor.storage().is_lazy(),
            "装配回路应挂惰性后端"
        );
        let bytes = lazy.materialized("head").expect("materialize");
        let got: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(got, vec![0.25, -0.25]);
    });

    /// 起一个只持单段载荷的 loopback Range 服务器：坐标为段内局部偏移，回 206 定长响应，
    /// `Content-Range` 总长为段长；供多 URL 分片门面端到端对拍。返回监听端口。
    fn spawn_segment_server(bytes: Vec<u8>) -> u16 {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback segment");
        let port = listener.local_addr().expect("addr").port();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else {
                    continue;
                };
                let bytes = bytes.clone();
                loop {
                    let mut head = Vec::new();
                    let mut byte = [0u8; 1];
                    loop {
                        if stream.read_exact(&mut byte).is_err() {
                            return;
                        }
                        head.push(byte[0]);
                        if head.len() >= 4 && head[head.len() - 4..].eq(b"\r\n\r\n") {
                            break;
                        }
                    }
                    let text = String::from_utf8_lossy(&head);
                    let range = text.lines().find_map(|line| {
                        let value = line.strip_prefix("Range: ")?;
                        let range = value.strip_prefix("bytes=")?;
                        let (start, end) = range.split_once('-')?;
                        Some((start.parse::<usize>().ok()?, end.parse::<usize>().ok()?))
                    });
                    let (start, end) = range.unwrap_or((0, bytes.len().saturating_sub(1)));
                    let end = end.min(bytes.len().saturating_sub(1));
                    let body = &bytes[start..=end];
                    let len = body.len();
                    let total = bytes.len();
                    let resp = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {len}\r\nConnection: keep-alive\r\n\r\n"
                    );
                    if stream.write_all(resp.as_bytes()).is_err() {
                        return;
                    }
                    if stream.write_all(body).is_err() {
                        return;
                    }
                }
            }
        });
        port
    }

    crate::rstest!(read_lazy_remote_shards_assembles_over_loopback, [] {
        use crate::std::remote::RemoteShardSource;
        use crate::test::fixture_f32;

        let kind = FormatKind::L2m;
        let mut bag = WeightBag::new(kind);
        bag.insert(
            "head",
            WeightEntry::new(fixture_f32(&[2], &[0.25, -0.25])),
        )
        .expect("insert");
        let mut archive = Vec::new();
        write(kind, &bag, &mut archive).expect("write archive");
        let total = archive.len();
        let split = total / 2;

        let port0 = spawn_segment_server(archive[..split].to_vec());
        let port1 = spawn_segment_server(archive[split..].to_vec());
        let shards = vec![
            RemoteShardSource {
                start: 0,
                end: split,
                url: format!("http://127.0.0.1:{port0}/a.l2mf"),
            },
            RemoteShardSource {
                start: split,
                end: total,
                url: format!("http://127.0.0.1:{port1}/b.l2mf"),
            },
        ];

        let mut lazy = read_lazy_remote_shards(&shards).expect("lazy remote shards");
        assert_eq!(lazy.format(), kind);
        assert!(
            lazy.get("head").expect("head").tensor.storage().is_lazy(),
            "分片远程条目应挂惰性后端"
        );
        let bytes = lazy.materialized("head").expect("materialize");
        let got: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(got, vec![0.25, -0.25]);
    });

    crate::rstest!(read_lazy_remote_shards_rejects_length_mismatch, [] {
        use crate::std::remote::RemoteShardSource;

        let port = spawn_segment_server(vec![1, 2, 3]);
        // 声明 span=5 大于段实际长度 3；门面片长一致性校验应拒绝。
        let shards = vec![RemoteShardSource {
            start: 0,
            end: 5,
            url: format!("http://127.0.0.1:{port}/a.l2mf"),
        }];
        assert!(read_lazy_remote_shards(&shards).is_err());
    });
}
