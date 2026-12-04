//! 单流直编格式族：Template Method 骨架 + 三个索引适配器。
//!
//! 一条自描述字节流的拓扑固定为 `[头][索引][对齐][数据段]`，本文件顶部固定两条主干：
//! - 读入：`decode_index` → [`check_ranges`] 一次性校验 → 校验和 → [`payload`] 切片 → [`materialize`]；
//! - 写出：[`plan`] 规划 → [`Layout::ranges`] / [`Layout::emit`] 布局 → 组记录 → `encode_index` → [`Layout::pad`] → 载荷。
//!
//! 适配器只实现 [`StreamIndex`]（头与索引怎么编解码），任何 `StreamIndex` 经 blanket `impl` 自动成为
//! [`WeightCodec`]，不能再绕开主干自写一遍读 / 写流程。三种线格式的差异全部落在索引：
//!
//! | 适配器 | 索引编码 | 线格式 | 额外钩子 |
//! |---|---|---|---|
//! | [`JsonIndex`] | JSON 头表：`name → {dtype, shape, data_offsets}` | safetensors | — |
//! | [`KvIndex`] | 类型化 KV 自描述 + 张量表（只登记偏移，长度由精度 / 形状推出） | GGUF v3 | 段起点对齐 |
//! | [`ManifestIndex`] | 文件级 Manifest JSON + 条目表（校验和、量化块字段） | L2MF（自有） | 按清单对齐、校验和 |

use super::wire::bad;
use super::InspectedFile;
use crate::dtype::DType;
use crate::format::wire::{
    align_up, bounded_count, check_explicit_extent, check_ranges, check_rank, dims, fnv1a32,
    json_str_map, json_usizes, materialize, meta_of, payload, plan, prefixed_text, quant_or_zero,
    str_map_from_json, Body, Cursor, DTypeTable, Endian, Layout, Planned, Record, Writer,
};
use crate::format::WeightCodec;
use crate::format::{limits, spec};
use crate::std::error::{FrameError, Result};
use crate::std::json::{encode, parse, Json};
use crate::storage::LazySource;
use crate::weight::{FormatKind, QuantMeta, WeightBag};
use std::sync::Arc;

pub(crate) use json::JsonIndex;
pub(crate) use kv::KvIndex;
pub(crate) use manifest::ManifestIndex;

/// 索引解码结果：数据段绝对起点、记录表与随文件携带的自由元数据。
pub(super) struct Index {
    /// 数据段在整份字节流中的绝对偏移；记录 `range` 相对此处。
    pub(super) data_start: usize,
    pub(super) records: Vec<Record>,
    pub(super) metadata: Vec<(String, String)>,
}

/// 单流直编格式的索引钩子：头与索引的编码 / 解码由各线格式实现，其余主干由本模块承担。
pub(super) trait StreamIndex: Send + Sync {
    /// 格式族标签。
    const KIND: FormatKind;

    /// 解析头与索引：校验魔数 / 版本 / 上限，给出数据段起点、记录表与元数据。
    /// `head` 为文件首段缓冲（不含数据段），`file_len` 为整文件总长，越界校验以总长为准。
    fn decode_index(head: &[u8], file_len: usize) -> Result<Index>;

    /// 编码头与索引（不含数据段）；`records[].range` 已由布局算出，元数据取自 `bag`。
    fn encode_index(records: &[Record], bag: &WeightBag) -> Result<Vec<u8>>;

    /// 本次写出采用的数据段布局：默认取档案规格；需要按文件级参数（如清单声明的对齐） 决定时覆盖本钩子。
    fn layout(_bag: &WeightBag) -> Layout {
        spec(Self::KIND).layout()
    }

    /// 由计划项与已算出的区间生成写出记录；默认只搬名字 / 精度 / 形状 / 区间， 需要随记录携带校验和或量化字段的格式在此追加。
    fn records(planned: &[Planned<'_>], ranges: &[[usize; 2]]) -> Vec<Record> {
        planned
            .iter()
            .zip(ranges)
            .map(|(item, range)| Record::new(item.name, item.dtype, item.shape.clone(), *range))
            .collect()
    }
}

/// 读入主干：索引 → 区间校验 → 校验和 → 切片 → 物化。
fn read<I: StreamIndex>(body: &Body<'_>) -> Result<WeightBag> {
    let what = I::KIND.short_name();
    let bytes = body.bytes()?;
    let index = I::decode_index(bytes, bytes.len())?;
    let data = bytes
        .get(index.data_start..)
        .ok_or_else(|| bad!("{what}: data segment overruns body"))?;
    check_ranges(what, &index.records, data.len())?;

    let mut bag = WeightBag::new(I::KIND);
    for (key, value) in index.metadata {
        bag.set_metadata(key, value);
    }
    for record in index.records {
        let chunk = payload(data, &record)?;
        if let Some(expected) = record.checksum {
            if fnv1a32(chunk) != expected {
                return Err(bad!("{what}: checksum mismatch for '{}'", record.name));
            }
        }
        materialize(&mut bag, record, body, index.data_start)?;
    }
    // 装载完成统一几何兜底：主机可读条目段长须等于精度 × 形状推算字节；
    // 设备侧条目跳过。补齐仅 ST 显式核对跨度的其余格式路径。
    crate::weight::ledger::check_geometry(&bag)?;
    Ok(bag)
}

/// 惰性读入主干：头段解索引 → 区间按文件总长校验 → 条目挂共享按需后端，不读入数据段。
/// 块级校验和在无 chunk 的惰性回路推迟到物化；几何兜底对未物化条目自动跳过。
fn read_lazy<I: StreamIndex>(
    source: Arc<dyn LazySource>,
    head: &[u8],
    file_len: usize,
) -> Result<WeightBag> {
    let what = I::KIND.short_name();
    let index = I::decode_index(head, file_len)?;
    let data_len = file_len
        .checked_sub(index.data_start)
        .ok_or_else(|| bad!("{what}: data segment precedes index"))?;
    check_ranges(what, &index.records, data_len)?;

    let mut bag = WeightBag::new(I::KIND);
    for (key, value) in index.metadata {
        bag.set_metadata(key, value);
    }
    let body = Body::Lazy(source);
    for record in index.records {
        materialize(&mut bag, record, &body, index.data_start)?;
    }
    crate::weight::ledger::check_geometry(&bag)?;
    Ok(bag)
}

/// 元信息扫描主干：解索引 → 区间校验 → 条目元信息；不装配存储、不读数据段。
fn inspect_index<I: StreamIndex>(head: &[u8], file_len: usize) -> Result<InspectedFile> {
    let what = I::KIND.short_name();
    let index = I::decode_index(head, file_len)?;
    let data_len = file_len
        .checked_sub(index.data_start)
        .ok_or_else(|| bad!("{what}: data segment precedes index"))?;
    check_ranges(what, &index.records, data_len)?;
    let entries = index
        .records
        .iter()
        .map(|r| meta_of(r.name.clone(), r.dtype, r.shape.clone()))
        .collect::<Result<Vec<_>>>()?;
    Ok(InspectedFile {
        format: I::KIND,
        metadata: index.metadata,
        entries,
    })
}

/// 写出主干：规划 → 布局 → 记录 → 索引 → 对齐 → 载荷。数据段起点按档案自身起点计算， 因此先在独立缓冲装配整份档案，再追加进 `out`（写出契约为追加语义）。
fn write<I: StreamIndex>(bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
    let planned = plan(bag)?;
    let layout = I::layout(bag);
    let ranges = layout.ranges(&planned);
    let records = I::records(&planned, &ranges);
    let mut index = I::encode_index(&records, bag)?;
    layout.pad(&mut index);
    out.extend_from_slice(&index);
    layout.emit(out, &planned, &ranges);
    Ok(())
}

/// Template Method 落点：任何索引钩子实现自动获得完整编解码契约。
impl<T: StreamIndex> WeightCodec for T {
    fn kind(&self) -> FormatKind {
        T::KIND
    }

    fn read_body(&self, body: &Body<'_>) -> Result<WeightBag> {
        read::<T>(body)
    }

    fn read_lazy(
        &self,
        source: Arc<dyn LazySource>,
        head: &[u8],
        file_len: usize,
    ) -> Result<WeightBag> {
        read_lazy::<T>(source, head, file_len)
    }

    fn inspect(
        &self,
        _source: Arc<dyn LazySource>,
        head: &[u8],
        file_len: usize,
    ) -> Result<InspectedFile> {
        inspect_index::<T>(head, file_len)
    }

    fn write(&self, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
        write::<T>(bag, out)
    }
}

/// 数据段起点按对齐取整并校验不越过正文（三种单流格式收尾共用）。
fn data_start(cur: &Cursor<'_>, bytes_len: usize, alignment: usize, what: &str) -> Result<usize> {
    let start = align_up(cur.pos(), alignment.max(1));
    if start > bytes_len {
        return Err(bad!("{what}: data segment overruns body"));
    }
    Ok(start)
}

// ── JSON 头表索引 ───────────────────────────────────────────────────────────────

mod json {
    //! 磁盘布局：`[8B u64 LE: 头字节长度][N B UTF-8 JSON 头][紧凑数据段]`。 头：`{ name: { "dtype": "F32", "shape":
    //! [...], "data_offsets": [begin, end] }, ... }`， 偏移相对数据段起点；`__metadata__` 的值必须全部为字符串。
    //!
    //! 安全属性：头中不含可执行代码 / callable，反序列化无 RCE 面；头大小上限 100MB 防 DoS； 区间重名 / 越界 / 重叠由 [`super`]
    //! 主干在切片前统一拒绝。

    use super::*;

    const METADATA_KEY: &str = "__metadata__";

    /// 档案声明的精度 ↔ dtype 名表。
    pub(super) fn names() -> &'static DTypeTable {
        &spec(FormatKind::SafeTensors).dtypes
    }

    /// JSON 头表索引：紧凑数据段，无对齐填充。
    pub(crate) struct JsonIndex;

    /// 头条目必填字段；缺失归格式错误并带条目名。
    fn field<'a>(name: &str, value: &'a Json, key: &str) -> Result<&'a Json> {
        value
            .get(key)
            .ok_or_else(|| bad!("safetensors: '{name}' missing {key}"))
    }

    /// 头中一条张量条目 → 记录。
    fn record(name: &str, value: &Json) -> Result<Record> {
        let bad = |what: &str| bad!("safetensors: '{name}' {what}");
        let dtype_name = field(name, value, "dtype")?
            .as_str()
            .ok_or_else(|| bad("bad dtype"))?;
        let dtype = names()
            .dtype(dtype_name)
            .ok_or_else(|| bad("unknown dtype"))?;
        let shape: Vec<usize> = field(name, value, "shape")?
            .as_arr()
            .ok_or_else(|| bad("bad shape"))?
            .iter()
            .map(Json::as_usize)
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| bad("bad shape"))?;
        check_rank(shape.len())?;
        let range = match field(name, value, "data_offsets")?.as_arr() {
            Some([begin, end]) => [
                begin.as_usize().ok_or_else(|| bad("bad offset"))?,
                end.as_usize().ok_or_else(|| bad("bad offset"))?,
            ],
            _ => return Err(bad("offsets must be pair")),
        };
        check_explicit_extent("safetensors", name, dtype, &shape, range)?;
        Ok(Record::new(name, dtype, shape, range))
    }

    /// 记录 → 头中一条张量条目。
    fn entry(record: &Record) -> Result<Json> {
        Ok(Json::Obj(
            [
                (
                    "dtype".to_string(),
                    Json::Str(names().encode(record.dtype)?.to_string()),
                ),
                ("shape".to_string(), json_usizes(&record.shape)),
                ("data_offsets".to_string(), json_usizes(&record.range)),
            ]
            .into_iter()
            .collect(),
        ))
    }

    /// `8B 长度 + JSON 文本` → `(解析结果, 数据段起点)`；头必须是对象。
    fn header(bytes: &[u8]) -> Result<(Json, usize)> {
        let (text, data_start) = prefixed_text(
            bytes,
            0,
            spec(FormatKind::SafeTensors).header_cap,
            "safetensors header",
        )?;
        if !text.starts_with('{') {
            return Err(FrameError::Format(
                "safetensors header: must start with '{'".into(),
            ));
        }
        Ok((parse(text)?, data_start))
    }

    impl StreamIndex for JsonIndex {
        const KIND: FormatKind = FormatKind::SafeTensors;

        fn decode_index(head: &[u8], _file_len: usize) -> Result<Index> {
            let (header, data_start) = header(head)?;
            let header_map = header
                .as_obj()
                .ok_or_else(|| bad!("safetensors: header must be object"))?;

            let mut metadata = Vec::new();
            if let Some(meta) = header_map.get(METADATA_KEY) {
                let map = str_map_from_json(Some(meta));
                let declared = meta.as_obj().map_or(0, |map| map.len());
                if map.len() != declared {
                    return Err(FrameError::Format(
                        "safetensors: metadata must be string".into(),
                    ));
                }
                metadata = map.into_iter().collect();
            }

            let records = header_map
                .iter()
                .filter(|(name, _)| name.as_str() != METADATA_KEY)
                .map(|(name, value)| record(name, value))
                .collect::<Result<Vec<_>>>()?;
            Ok(Index {
                data_start,
                records,
                metadata,
            })
        }

        fn encode_index(records: &[Record], bag: &WeightBag) -> Result<Vec<u8>> {
            let mut header: Vec<(String, Json)> = records
                .iter()
                .map(|record| Ok((record.name.clone(), entry(record)?)))
                .collect::<Result<_>>()?;
            if !bag.metadata_map().is_empty() {
                header.push((METADATA_KEY.into(), json_str_map(bag.metadata_map())));
            }
            let text = encode(&Json::Obj(header.into_iter().collect()));
            let mut out = Vec::with_capacity(8 + text.len());
            Writer::new(&mut out).u64(text.len() as u64).text(&text);
            Ok(out)
        }
    }
}

// ── 类型化 KV 索引 ──────────────────────────────────────────────────────────────

mod kv {
    //! 磁盘布局（小端；版本字段大端命中时整流按大端解码）：
    //! ```text
    //! [magic u32 = 0x46554747]["GGUF"]
    //! [version u32][tensor_count u64][kv_count u64]
    //! [KV: key(string) · type u32 · value]
    //! [tensor: name · n_dims u32 · dims u64[] · ggml_type u32 · offset u64]
    //! [数据段：起点按 `general.alignment`（默认 32B）对齐，条目紧凑排布]
    //! ```
    //!
    //! 本模块只解析线结构并把已注册类型映射到 [`DType`]；未注册的 GGML 码位显式拒绝，
    //! 不猜参数、不静默降级。KV 标量 / 字符串展平进权重包元数据，数组值仅接受字符串数组。

    use super::*;

    const MAX_ARRAY_DEPTH: usize = 8;

    /// 本格式线规格（魔数 / 版本 / 对齐 / 对齐键均取自 `.cargo/format.toml`）。
    fn spec() -> &'static crate::format::Spec {
        super::spec(FormatKind::Gguf)
    }

    /// GGUF 元数据值：整数按有无符号归类，浮点统一 f64，数组保留同类型序列。
    #[derive(Clone, Debug)]
    enum Value {
        Uint(u64),
        Int(i64),
        Float(f64),
        Bool(bool),
        Str(String),
        Arr(Vec<Value>),
    }

    /// 标量类型码 → 值：偶数码无符号 / 奇数码有符号（6 / 12 为 f32 / f64），宽度按码位段取。
    fn read_scalar(cur: &mut Cursor<'_>, kind: u32) -> Result<Value> {
        let width = match kind {
            0 | 1 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            _ => return Err(bad!("gguf: unknown value type {kind}")),
        };
        Ok(match kind {
            6 => Value::Float(f64::from(cur.f32()?)),
            12 => Value::Float(cur.f64()?),
            _ if kind % 2 == 1 => Value::Int(cur.int(width, true)?),
            _ => Value::Uint(cur.int(width, false)? as u64),
        })
    }

    fn read_array(cur: &mut Cursor<'_>, depth: usize) -> Result<Value> {
        if depth >= MAX_ARRAY_DEPTH {
            return Err(bad!("gguf: array nested too deep"));
        }
        let element_kind = cur.u32()?;
        let count = cur.usize()?;
        // 数组元素属载荷轴（词表字符串数组可达数万），不套用条目数上限；
        // 元素个数由游标耗尽与嵌套深度兜底，容量按上限封顶避免一次性巨量分配。
        let mut items = Vec::with_capacity(count.min(limits().max_prealloc));
        for _ in 0..count {
            items.push(read_value(cur, element_kind, depth + 1)?);
        }
        Ok(Value::Arr(items))
    }

    fn read_value(cur: &mut Cursor<'_>, kind: u32, depth: usize) -> Result<Value> {
        match kind {
            7 => Ok(Value::Bool(cur.u8()? != 0)),
            8 => cur.text_len_u64().map(Value::Str),
            9 => read_array(cur, depth),
            _ => read_scalar(cur, kind),
        }
    }

    /// 张量表条目 → 记录：长度由精度与形状推出，索引只登记段内偏移。
    fn read_tensor(cur: &mut Cursor<'_>) -> Result<Record> {
        let name = cur.text_len_u64()?;
        let rank = cur.u32()?;
        let shape = dims(cur, rank as usize)?;
        let code = cur.u32()?;
        let dtype = spec()
            .dtypes
            .decode(&code.to_string())
            .map_err(|_| bad!("gguf: unsupported tensor code {code}"))?;
        Record::at(name, dtype, shape, cur.usize()?)
    }

    /// 元数据值展平为字符串；数组只接受全字符串数组并以 `,` 连接。
    fn value_text(value: &Value) -> Option<String> {
        match value {
            Value::Str(text) => Some(text.clone()),
            Value::Uint(n) => Some(n.to_string()),
            Value::Int(n) => Some(n.to_string()),
            Value::Float(f) => Some(f.to_string()),
            Value::Bool(flag) => Some(if *flag { "true" } else { "false" }.to_string()),
            Value::Arr(items) => items
                .iter()
                .map(|item| match item {
                    Value::Str(text) => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()
                .map(|strings| strings.join(",")),
        }
    }

    /// 嗅探版本字段的字节序：小端 / 大端命中其一，否则按小端值报不支持。
    fn sniff_endian(bytes: &[u8]) -> Result<Endian> {
        let expected = spec().version;
        let version = bytes
            .get(4..8)
            .ok_or_else(|| bad!("gguf: version truncated"))?;
        let le = u32::from_le_bytes(version.try_into().unwrap_or_default());
        let be = u32::from_be_bytes(version.try_into().unwrap_or_default());
        if le == expected {
            Ok(Endian::Le)
        } else if be == expected {
            Ok(Endian::Be)
        } else {
            Err(bad!("gguf: unsupported version {le}"))
        }
    }

    /// 类型化 KV 索引：数据段起点对齐、条目紧凑。
    pub(crate) struct KvIndex;

    impl StreamIndex for KvIndex {
        const KIND: FormatKind = FormatKind::Gguf;

        fn decode_index(head: &[u8], file_len: usize) -> Result<Index> {
            if !head.starts_with(&spec().magic) {
                return Err(bad!("gguf: bad magic"));
            }
            let mut cur = Cursor::le(head, "gguf");
            cur.set_endian(sniff_endian(head)?);
            cur.seek(8)?;

            let tensor_count = bounded_count(cur.usize()?, "gguf tensor")?;
            let kv_count = bounded_count(cur.usize()?, "gguf metadata")?;
            let mut meta = Vec::with_capacity(kv_count);
            for _ in 0..kv_count {
                let key = cur.text_len_u64()?;
                let kind = cur.u32()?;
                meta.push((key, read_value(&mut cur, kind, 0)?));
            }

            let mut records = Vec::with_capacity(tensor_count);
            for _ in 0..tensor_count {
                let record = read_tensor(&mut cur)?;
                records.push(match QuantMeta::for_dtype(record.dtype, 0) {
                    Some(quant) => record.with_quant(quant),
                    None => record,
                });
            }

            let declared = spec();
            let alignment = meta
                .iter()
                .find(|(key, _)| Some(key.as_str()) == declared.alignment_key.as_deref())
                .and_then(|(_, value)| match value {
                    Value::Uint(n) => usize::try_from(*n).ok(),
                    _ => None,
                })
                .filter(|&n| n > 0)
                .unwrap_or(declared.alignment);
            let data_start = super::data_start(&cur, file_len, alignment, "gguf")?;

            let mut metadata = vec![("gguf.version".to_string(), declared.version.to_string())];
            metadata.extend(
                meta.into_iter()
                    .filter_map(|(key, value)| value_text(&value).map(|text| (key, text))),
            );
            Ok(Index {
                data_start,
                records,
                metadata,
            })
        }

        fn encode_index(records: &[Record], bag: &WeightBag) -> Result<Vec<u8>> {
            let meta: Vec<(&String, &String)> = bag.metadata_map().iter().collect();
            let mut out = Vec::new();
            {
                let mut w = Writer::new(&mut out);
                // 不变量：gguf 规格契约魔数固定 4 字节（`GGUF`），规格表装配保证长度，转 `[u8; 4]` 不会失败。
                w.u32(u32::from_le_bytes(
                    spec().magic[..4].try_into().expect("gguf 魔数 4 字节"),
                ))
                .u32(spec().version)
                .u64(records.len() as u64)
                .u64(meta.len() as u64);
                for (key, value) in &meta {
                    w.text_len_u64(key).u32(8).text_len_u64(value);
                }
                for record in records {
                    let code = spec().dtypes.encode(record.dtype)?;
                    let code = code
                        .parse::<u32>()
                        .map_err(|_| bad!("gguf: bad code '{code}'"))?;
                    w.text_len_u64(&record.name)
                        .u32(record.shape.len() as u32)
                        .dims(&record.shape)
                        .u32(code)
                        .u64(record.range[0] as u64);
                }
            }
            Ok(out)
        }
    }
}

// ── Manifest 条目表索引 ─────────────────────────────────────────────────────────

mod manifest {
    //! ## 设计目标：集成主流优点，规避主流缺点
    //!
    //! | 维度 | safetensors（优点/短板） | gguf（优点/短板） | L2MF 取舍 |
    //! |---|---|---|---|
    //! | 安全性 | 无可执行代码 / callable | 数据为主，但解析栈偏 C 中心化 | 纯声明式字节，零代码段，反序列化无 RCE 面 |
    //! | 加载性能 | 偏移表 + mmap 零拷贝、单张量懒加载 | 对齐数据段便于 SIMD | 保留相对偏移表 + 对齐填充，支持按需 mmap |
    //! | 边界安全 | 读取前校验偏移、头大小上限 | 依赖解析器自律 | 强制偏移区间校验 + 头长度上限 + 重复键拒绝 |
    //! | 自描述 | 短板：缺量化块元信息 / 模型结构 | 长项：typed KV、量化类型、词表随文件 | 内置 Manifest：架构、量化方案、组大小、对齐、分片、校验和 |
    //! | 量化表达 | 短板：子字节类型只能靠 dtype 字符串 | 长项：每张量 ggml_type + 块尺寸 | 每条目登记块内权重数 / 块字节数 / 组大小 |
    //! | 可演进性 | 结构简单但扩展靠约定 | 版本号 + 类型枚举 | 魔数 + 版本号 + 类型枚举，旧版本按版本兼容解析 |
    //!
    //! ## 二进制布局（v1，小端）
    //! ```text
    //! [4B  magic "L2MF"]
    //! [4B  version u32]
    //! [8B  manifest_len u64]
    //! [manifest_len B  Manifest JSON]
    //! [8B  tensor_count u64]
    //! [entries ×]
    //!   name_len u64 · name bytes
    //!   dtype u8 · rank u8 · dims u64[rank]
    //!   block_len u32 · block_bytes u32 · group_size u32
    //!   offsets [u64;2] · checksum u32
    //! [按清单对齐的数据段，条目间同样对齐]
    //! ```
    //! 区间重名 / 越界 / 重叠由 [`super`] 主干在切片前统一拒绝；逐条 FNV-1a 校验和由主干核对。

    use super::*;

    /// 本格式线规格（魔数 / 版本 / 清单上限 / 对齐 / 校验和算法均取自档案）。
    fn spec() -> &'static crate::format::Spec {
        super::spec(FormatKind::L2m)
    }

    /// 档案声明的校验和算法。
    pub(super) fn checksum_algo() -> &'static str {
        spec().checksum.as_deref().unwrap_or("fnv1a32")
    }
    /// 清单长度字段位置（魔数 + 版本之后）。
    pub(super) const MANIFEST_LEN_AT: usize = 8;

    /// 文件级自描述清单：字段即 JSON 键值表，写出与读入共用同一份结构，不另立 DTO。
    struct Manifest(Json);

    impl Manifest {
        /// 由权重包元数据派生清单：架构 / 量化方案 / 组大小 / 对齐 / 分片维度取自元数据， 缺段回退档案默认；自由元数据原样随清单往返。
        fn from_bag(bag: &WeightBag) -> Self {
            let meta = bag.metadata_map();
            let text = |key: &str, fallback: &str| {
                Json::Str(meta.get(key).cloned().unwrap_or_else(|| fallback.into()))
            };
            let number = |key: &str, fallback: usize| {
                Json::Num(
                    meta.get(key)
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(fallback) as f64,
                )
            };
            Self(Json::Obj(
                [
                    ("architecture".to_string(), text("arch", "unknown")),
                    ("quant_scheme".to_string(), text("quant_scheme", "none")),
                    ("group_size".to_string(), number("group_size", 0)),
                    (
                        "alignment".to_string(),
                        number("alignment", spec().alignment),
                    ),
                    (
                        "shard_dim".to_string(),
                        meta.get("shard_dim")
                            .and_then(|v| v.parse::<usize>().ok())
                            .map_or(Json::Null, |d| Json::Num(d as f64)),
                    ),
                    (
                        "checksum_algo".to_string(),
                        Json::Str(checksum_algo().into()),
                    ),
                    ("metadata".to_string(), json_str_map(meta)),
                ]
                .into_iter()
                .collect(),
            ))
        }

        /// 读入清单：校验和算法必须在档案能力清单内，其余字段按需取值。
        fn from_json(value: &Json) -> Result<Self> {
            let algo = value
                .get("checksum_algo")
                .and_then(Json::as_str)
                .unwrap_or(checksum_algo());
            if algo != checksum_algo() {
                return Err(bad!("unsupported: l2mf checksum algo '{algo}'"));
            }
            Ok(Self(value.clone()))
        }

        fn alignment(&self) -> usize {
            self.0
                .get("alignment")
                .and_then(Json::as_usize)
                .unwrap_or(spec().alignment)
        }

        /// 写出采用的布局：数据段起点按清单对齐；条目间是否同样对齐由档案决定。
        fn layout(&self) -> Layout {
            Layout::of(self.alignment().max(1), spec().entries_aligned)
        }
    }

    /// Manifest 条目表索引：数据段与条目间均按清单对齐，逐条校验和。
    pub(crate) struct ManifestIndex;

    /// 校验魔数、版本与清单上限，返回 `(清单, 清单之后的游标位置, 版本)`。
    fn header(bytes: &[u8]) -> Result<(Manifest, usize, u32)> {
        let declared = spec();
        if !bytes.starts_with(&declared.magic) {
            return Err(bad!("l2mf: bad magic"));
        }
        let version = crate::format::le_u32(bytes, 4, "l2mf version")?;
        if version != declared.version && !declared.legacy_versions.contains(&version) {
            return Err(bad!(
                "l2mf: unsupported version {version} (current {}, legacy {:?})",
                declared.version,
                declared.legacy_versions
            ));
        }
        let (text, after) =
            prefixed_text(bytes, MANIFEST_LEN_AT, declared.header_cap, "l2mf manifest")?;
        Ok((Manifest::from_json(&parse(text)?)?, after, version))
    }

    impl StreamIndex for ManifestIndex {
        const KIND: FormatKind = FormatKind::L2m;

        fn decode_index(head: &[u8], file_len: usize) -> Result<Index> {
            let (manifest, after_manifest, version) = header(head)?;
            let mut cur = Cursor::le(head, "l2mf");
            cur.seek(after_manifest)?;
            let tensor_count = bounded_count(cur.usize()?, "l2mf tensor")?;
            let mut records = Vec::with_capacity(tensor_count);
            for _ in 0..tensor_count {
                let name = cur.text_len_u64()?;
                let dtype =
                    DType::from_repr(cur.u8()?).ok_or_else(|| bad!("l2mf: unknown dtype tag"))?;
                let rank = cur.u8()? as usize;
                let shape = dims(&mut cur, rank)?;
                let mut block = [0usize; 3];
                for slot in &mut block {
                    *slot = cur.usize32()?;
                }
                let begin = cur.usize()?;
                let end = cur.usize()?;
                let record =
                    Record::new(name, dtype, shape, [begin, end]).with_checksum(cur.u32()?);
                records.push(if block[0] > 0 {
                    record.with_quant(QuantMeta {
                        dtype,
                        block_len: block[0],
                        block_bytes: block[1],
                        group_size: block[2],
                    })
                } else {
                    record
                });
            }

            let data_start = super::data_start(&cur, file_len, manifest.alignment(), "l2mf")?;
            let mut metadata = vec![("l2mf.version".to_string(), version.to_string())];
            metadata.extend(str_map_from_json(manifest.0.get("metadata")));
            Ok(Index {
                data_start,
                records,
                metadata,
            })
        }

        fn layout(bag: &WeightBag) -> Layout {
            Manifest::from_bag(bag).layout()
        }

        fn records(planned: &[Planned<'_>], ranges: &[[usize; 2]]) -> Vec<Record> {
            planned
                .iter()
                .zip(ranges)
                .map(|(item, range)| {
                    Record::new(item.name, item.dtype, item.shape.clone(), *range)
                        .with_checksum(fnv1a32(item.bytes))
                        .with_quant(item.quant_meta())
                })
                .collect()
        }

        fn encode_index(records: &[Record], bag: &WeightBag) -> Result<Vec<u8>> {
            let manifest = Manifest::from_bag(bag);
            let text = encode(&manifest.0);
            let mut out = Vec::new();
            {
                let mut w = Writer::new(&mut out);
                w.bytes(&spec().magic)
                    .u32(spec().version)
                    .u64(text.len() as u64)
                    .text(&text)
                    .u64(records.len() as u64);
                for record in records {
                    let quant = quant_or_zero(record.dtype, record.quant.clone());
                    w.text_len_u64(&record.name)
                        .u8(record.dtype as u8)
                        .u8(record.shape.len() as u8)
                        .dims(&record.shape)
                        .u32(quant.block_len as u32)
                        .u32(quant.block_bytes as u32)
                        .u32(quant.group_size as u32)
                        .u64(record.range[0] as u64)
                        .u64(record.range[1] as u64)
                        .u32(record.checksum.unwrap_or(0));
                }
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::{fixture_f32, read_f32};
    use crate::weight::WeightEntry;
    use std::collections::HashMap;

    fn bag_of(kind: FormatKind, entries: &[(&str, usize, &[f32])]) -> WeightBag {
        let mut bag = WeightBag::new(kind);
        for (name, len, values) in entries {
            bag.insert(*name, WeightEntry::new(fixture_f32(&[*len], values)))
                .expect("valid name");
        }
        bag
    }

    fn quant_weight(dtype: DType, w_f32: &[f32], dims: &[usize]) -> crate::tensor::TensorView {
        let codec = crate::dtype::codec::codec(dtype).expect("quant codec registered");
        let mut block = vec![0u8; codec.block_bytes() * (w_f32.len() / codec.block_len())];
        for (values, chunk) in w_f32
            .chunks(codec.block_len())
            .zip(block.chunks_mut(codec.block_bytes()))
        {
            codec.quantize_block(values, chunk).expect("quantize block");
        }
        let storage =
            crate::storage::Storage::from_host(block, dtype, crate::identity::DeviceId::cpu());
        crate::tensor::TensorView::contiguous(storage, crate::shape::Shape::new(dims))
            .expect("quant weight view")
    }

    fn read_bytes<I: StreamIndex>(bytes: &[u8]) -> Result<WeightBag> {
        read::<I>(&Body::Bytes(bytes))
    }

    fn roundtrip<I: StreamIndex>(bag: &WeightBag) -> WeightBag {
        let mut bytes = Vec::new();
        write::<I>(bag, &mut bytes).expect("write");
        read_bytes::<I>(&bytes).expect("read")
    }

    fn value(bag: &WeightBag, name: &str) -> Vec<f32> {
        read_f32(&bag.get(name).expect("entry").tensor)
    }

    // ── JSON 头表索引 ──

    fn header_only(entries: Vec<(String, Json)>) -> Vec<u8> {
        let text = encode(&Json::Obj(entries.into_iter().collect()));
        let mut out = (text.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(text.as_bytes());
        out
    }

    fn entry(dtype: &str, shape: Vec<usize>, offsets: [usize; 2]) -> Json {
        Json::Obj(
            [
                ("dtype".to_string(), Json::Str(dtype.into())),
                ("shape".to_string(), json_usizes(&shape)),
                ("data_offsets".to_string(), json_usizes(&offsets)),
            ]
            .into_iter()
            .collect(),
        )
    }

    crate::rstest!(safetensors_roundtrip_values_and_metadata, [] {
        let mut bag = bag_of(
            FormatKind::SafeTensors,
            &[("w.a", 2, &[1.0, 2.0]), ("w.b", 3, &[3.0, 4.0, 5.0])],
        );
        bag.set_metadata("arch", "llm-test");
        let back = roundtrip::<JsonIndex>(&bag);
        assert_eq!(value(&back, "w.a"), vec![1.0, 2.0]);
        assert_eq!(value(&back, "w.b"), vec![3.0, 4.0, 5.0]);
        assert_eq!(back.metadata("arch"), Some("llm-test"));
    });

    crate::rstest!(safetensors_rejects_out_of_bounds_offset, [] {
        // 数据段为空：偏移 [0,999) 必然越界。
        let out = header_only(vec![("bad".into(), entry("F32", vec![2], [0, 999]))]);
        assert!(read_bytes::<JsonIndex>(&out).is_err());
    });

    crate::rstest!(safetensors_rejects_offset_span_mismatch_and_reversed, [] {
        // 跨度谎报：F32×2 几何应为 8B，声明 [0,12) 跨度不符，头表阶段即拒绝。
        let out = header_only(vec![("w".into(), entry("F32", vec![2], [0, 12]))]);
        assert!(read_bytes::<JsonIndex>(&out).is_err());
        // 起点大于终点：倒置区间拒绝。
        let out = header_only(vec![("w".into(), entry("F32", vec![2], [8, 0]))]);
        assert!(read_bytes::<JsonIndex>(&out).is_err());
    });

    crate::rstest!(safetensors_rejects_overlapping_and_duplicate, [] {
        // 区间重叠：主干在切片前拒绝。
        let mut bytes = header_only(vec![
            ("a".into(), entry("F32", vec![1], [0, 4])),
            ("b".into(), entry("F32", vec![1], [2, 6])),
        ]);
        bytes.extend_from_slice(&[0u8; 6]);
        assert!(read_bytes::<JsonIndex>(&bytes).is_err());

        // 重复键：JSON 对象层不允许同名键，手构头文本亦被拒绝。
        let text = "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}";
        let mut bytes = (text.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(text.as_bytes());
        bytes.extend_from_slice(&[0u8; 8]);
        assert!(read_bytes::<JsonIndex>(&bytes).is_err());
    });

    crate::rstest!(safetensors_rejects_unknown_dtype_and_non_string_metadata, [] {
        let out = header_only(vec![("q".into(), entry("BOGUS", vec![2], [0, 8]))]);
        assert!(read_bytes::<JsonIndex>(&out).is_err());
        assert!(json::names().code(DType::Q8_0).is_none());
        assert!(json::names().dtype("BOGUS").is_none());

        let mut meta = Json::Obj(HashMap::new());
        if let Json::Obj(map) = &mut meta {
            map.insert("n".into(), Json::Num(1.0));
        }
        let out = header_only(vec![("__metadata__".into(), meta)]);
        assert!(read_bytes::<JsonIndex>(&out).is_err());
    });

    crate::rstest!(safetensors_dtype_names_roundtrip, [] {
        for (dtype, name) in json::names().iter() {
            assert_eq!(json::names().code(*dtype), Some(name.as_str()));
            assert_eq!(json::names().dtype(name), Some(*dtype));
        }
    });

    crate::rstest!(safetensors_rejects_rank_over_archive_limit, [] {
        let rank = crate::format::limits().max_rank + 1;
        let out = header_only(vec![("w".into(), entry("F32", vec![0usize; rank], [0, 4]))]);
        assert!(read_bytes::<JsonIndex>(&out).is_err(), "秩越限应拒绝");
    });

    // ── 类型化 KV 索引 ──

    /// 档案声明的 GGUF 线规格（测试手构档案与生产写出共用同一来源）。
    fn gguf_spec() -> &'static crate::format::Spec {
        spec(FormatKind::Gguf)
    }

    /// 手构单张量档案：F32 × `dim`，载荷按 32B 对齐落位。
    fn kv_build(dim: u64, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        Writer::new(&mut out)
            .bytes(&gguf_spec().magic)
            .u32(gguf_spec().version)
            .u64(1)
            .u64(1)
            .text_len_u64("general.name")
            .u32(8)
            .text_len_u64("demo")
            .text_len_u64("blk.weight")
            .u32(1)
            .u64(dim)
            .u32(0)
            .u64(0);
        out.resize(align_up(out.len(), 32), 0);
        out.extend_from_slice(payload);
        out
    }

    /// 手构仅含 KV 的 GGUF 头：每条 `(key, 类型码, 载荷字节)`；无张量、无数据段。
    fn kv_header(kvs: &[(&str, u32, Vec<u8>)]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&gguf_spec().magic);
        out.extend_from_slice(&gguf_spec().version.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (key, kind, payload) in kvs {
            out.extend_from_slice(&(key.len() as u64).to_le_bytes());
            out.extend_from_slice(key.as_bytes());
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(payload);
        }
        out.resize(align_up(out.len(), 32), 0);
        out
    }

    crate::rstest!(gguf_parses_kv_and_scalar_tensor, [] {
        let payload: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let bag = read_bytes::<KvIndex>(&kv_build(2, &payload)).expect("parse valid gguf");
        assert_eq!(bag.metadata("general.name"), Some("demo"));
        assert_eq!(bag.metadata("gguf.version"), Some("3"));
        assert_eq!(bag.get("blk.weight").expect("tensor").tensor.shape().dims(), &[2]);
        assert_eq!(value(&bag, "blk.weight"), vec![1.0, 2.0]);
    });

    crate::rstest!(gguf_rejects_bad_magic_and_truncation, [] {
        let mut file = kv_build(2, &[0u8; 8]);
        file[..4].copy_from_slice(b"XXXX");
        assert!(read_bytes::<KvIndex>(&file).is_err());
        assert!(read_bytes::<KvIndex>(&kv_build(2, &[0u8; 8])[..16]).is_err());
    });

    crate::rstest!(gguf_rejects_unknown_tensor_code, [] {
        let mut out = Vec::new();
        Writer::new(&mut out)
            .bytes(&gguf_spec().magic)
            .u32(gguf_spec().version)
            .u64(1)
            .u64(0)
            .text_len_u64("blk.weight")
            .u32(1)
            .u64(2)
            .u32(99)
            .u64(0);
        assert!(read_bytes::<KvIndex>(&out).is_err());
    });

    crate::rstest!(gguf_rejects_duplicate_tensor_names, [] {
        let mut out = Vec::new();
        {
            let mut w = Writer::new(&mut out);
            w.bytes(&gguf_spec().magic)
                .u32(gguf_spec().version)
                .u64(2)
                .u64(0);
            for _ in 0..2 {
                w.text_len_u64("w").u32(1).u64(1).u32(0).u64(0);
            }
        }
        out.resize(align_up(out.len(), 32), 0);
        out.extend_from_slice(&[0u8; 4]);
        assert!(read_bytes::<KvIndex>(&out).is_err());
    });

    crate::rstest!(gguf_rejects_tensor_count_over_prealloc, [] {
        let over = crate::format::limits().max_prealloc as u64 + 1;
        let mut out = Vec::new();
        Writer::new(&mut out)
            .bytes(&gguf_spec().magic)
            .u32(gguf_spec().version)
            .u64(over)
            .u64(0);
        assert!(read_bytes::<KvIndex>(&out).is_err(), "张量数越限应拒绝");
    });

    crate::rstest!(gguf_rejects_kv_count_over_prealloc, [] {
        let over = crate::format::limits().max_prealloc as u64 + 1;
        let mut out = Vec::new();
        Writer::new(&mut out)
            .bytes(&gguf_spec().magic)
            .u32(gguf_spec().version)
            .u64(0)
            .u64(over);
        assert!(read_bytes::<KvIndex>(&out).is_err(), "元数据数越限应拒绝");
    });

    crate::rstest!(gguf_code_mapping_roundtrip, [] {
        let codes = &spec(FormatKind::Gguf).dtypes;
        for (dtype, code) in codes.iter() {
            assert_eq!(codes.dtype(code), Some(*dtype));
            assert_eq!(codes.code(*dtype), Some(code.as_str()));
        }
        assert!(codes.dtype("99").is_none());
        assert!(codes.code(DType::Q8_K).is_some());
    });

    crate::rstest!(gguf_write_read_roundtrip, [] {
        let mut bag = bag_of(FormatKind::Gguf, &[("blk.weight", 2, &[1.0, 2.0])]);
        bag.set_metadata("general.name", "demo");
        let back = roundtrip::<KvIndex>(&bag);
        assert_eq!(back.metadata("general.name"), Some("demo"));
        assert_eq!(value(&back, "blk.weight"), vec![1.0, 2.0]);
    });

    crate::rstest!(gguf_quantized_entry_roundtrips_block_bytes, [] {
        // 量化权重打包字节经 gguf 往返原样保留：dtype / 形状 / 块字节一致，解码值对账。
        let dtype = DType::Q8_0;
        let w_f32: Vec<f32> = (0..32).map(|i| (i % 5) as f32 * 0.2 - 0.4).collect();
        let view = quant_weight(dtype, &w_f32, &[32, 1]);
        let packed = view.storage().host_bytes().expect("host bytes").to_vec();
        let mut bag = WeightBag::new(FormatKind::Gguf);
        bag.insert("blk.weight", WeightEntry::new(view)).expect("valid name");
        let back = roundtrip::<KvIndex>(&bag);
        let entry = back.get("blk.weight").expect("entry");
        assert_eq!(entry.tensor.dtype(), dtype);
        assert_eq!(entry.tensor.shape().dims(), &[32, 1]);
        let bytes = entry.tensor.storage().host_bytes().expect("host bytes").to_vec();
        assert_eq!(bytes, packed, "quant block bytes round-trip intact");
        let mut decoded = vec![0.0f32; 32];
        crate::dtype::codec::dequant(dtype, &bytes, &mut decoded).expect("dequant");
        for (orig, back) in w_f32.iter().zip(decoded.iter()) {
            assert!((orig - back).abs() < 0.25, "{orig} -> {back}");
        }
    });

    crate::rstest!(gguf_reads_big_endian_header, [] {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&gguf_spec().version.to_be_bytes());
        out.extend_from_slice(&1u64.to_be_bytes());
        out.extend_from_slice(&0u64.to_be_bytes());
        out.extend_from_slice(&1u64.to_be_bytes());
        out.extend_from_slice(b"w");
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(&2u64.to_be_bytes());
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&0u64.to_be_bytes());
        out.resize(align_up(out.len(), 32), 0);
        out.extend_from_slice(&[1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let bag = read_bytes::<KvIndex>(&out).expect("BE gguf");
        assert_eq!(value(&bag, "w"), vec![1.0, 2.0]);
    });

    crate::rstest!(gguf_scalar_kv_type_codes_roundtrip, [] {
        // 标量类型码矩阵：宽度 / 有无符号 / 浮点分支逐码解码，展平为元数据字符串。
        let kvs = [
            ("u8", 0u32, vec![5u8]),
            ("i8", 1u32, (-2i8).to_le_bytes().to_vec()),
            ("u16", 2u32, 100u16.to_le_bytes().to_vec()),
            ("i16", 3u32, (-200i16).to_le_bytes().to_vec()),
            ("u32", 4u32, 300u32.to_le_bytes().to_vec()),
            ("i32", 5u32, (-400i32).to_le_bytes().to_vec()),
            ("f32", 6u32, 1.5f32.to_le_bytes().to_vec()),
            ("bool", 7u32, vec![1u8]),
            ("u64", 10u32, 500u64.to_le_bytes().to_vec()),
            ("i64", 11u32, (-600i64).to_le_bytes().to_vec()),
            ("f64", 12u32, 2.5f64.to_le_bytes().to_vec()),
        ];
        let bag = read_bytes::<KvIndex>(&kv_header(&kvs)).expect("parse scalar kv");
        assert_eq!(bag.metadata("u8"), Some("5"));
        assert_eq!(bag.metadata("i8"), Some("-2"));
        assert_eq!(bag.metadata("u16"), Some("100"));
        assert_eq!(bag.metadata("i16"), Some("-200"));
        assert_eq!(bag.metadata("u32"), Some("300"));
        assert_eq!(bag.metadata("i32"), Some("-400"));
        assert_eq!(bag.metadata("f32"), Some("1.5"));
        assert_eq!(bag.metadata("bool"), Some("true"));
        assert_eq!(bag.metadata("u64"), Some("500"));
        assert_eq!(bag.metadata("i64"), Some("-600"));
        assert_eq!(bag.metadata("f64"), Some("2.5"));
    });

    crate::rstest!(gguf_string_array_kv_joins_with_comma, [] {
        // 字符串数组（元素 kind 8）逐元素解码，以 `,` 连接为单条元数据。
        let mut payload = Vec::new();
        payload.extend_from_slice(&8u32.to_le_bytes());
        payload.extend_from_slice(&2u64.to_le_bytes());
        for word in ["a", "b"] {
            payload.extend_from_slice(&(word.len() as u64).to_le_bytes());
            payload.extend_from_slice(word.as_bytes());
        }
        let bag = read_bytes::<KvIndex>(&kv_header(&[("words", 9, payload)])).expect("parse str array");
        assert_eq!(bag.metadata("words"), Some("a,b"));
    });

    crate::rstest!(gguf_numeric_array_kv_is_skipped_not_flattened, [] {
        // 数值数组无可展平字符串：跳过收录，不报错、不伪造文本元数据。
        let mut payload = Vec::new();
        payload.extend_from_slice(&4u32.to_le_bytes());
        payload.extend_from_slice(&2u64.to_le_bytes());
        payload.extend_from_slice(&1u32.to_le_bytes());
        payload.extend_from_slice(&2u32.to_le_bytes());
        let bag = read_bytes::<KvIndex>(&kv_header(&[("nums", 9, payload)])).expect("parse numeric array");
        assert!(bag.metadata("nums").is_none());
    });

    /// 递归构造深度 `depth` 的嵌套数组载荷（最内层为 bool 元素），供深度上限负向用例。
    fn nested_array_body(depth: usize) -> Vec<u8> {
        let mut body = Vec::new();
        if depth == 0 {
            body.push(1u8);
        } else {
            body.extend_from_slice(&9u32.to_le_bytes());
            body.extend_from_slice(&1u64.to_le_bytes());
            body.extend(nested_array_body(depth - 1));
        }
        body
    }

    crate::rstest!(gguf_rejects_array_nesting_too_deep, [] {
        // 嵌套层数越过生产上限（8）：游标推进到上限层即报格式错误，不无限递归。
        let payload = nested_array_body(9);
        assert!(read_bytes::<KvIndex>(&kv_header(&[("deep", 9, payload)])).is_err());
    });

    // ── Manifest 条目表索引 ──

    fn manifest_bag() -> WeightBag {
        let mut bag = bag_of(
            FormatKind::L2m,
            &[("w.a", 2, &[1.0, 2.0]), ("w.b", 4, &[3.0, 4.0, 5.0, 6.0])],
        );
        for (key, val) in [
            ("arch", "llm-test"),
            ("quant_scheme", "fp32"),
            ("group_size", "64"),
        ] {
            bag.set_metadata(key, val);
        }
        bag
    }

    crate::rstest!(l2mf_roundtrip_values_shapes_and_metadata, [] {
        let back = roundtrip::<ManifestIndex>(&manifest_bag());
        assert_eq!(value(&back, "w.a"), vec![1.0, 2.0]);
        assert_eq!(value(&back, "w.b"), vec![3.0, 4.0, 5.0, 6.0]);
        assert_eq!(back.get("w.b").expect("entry").tensor.shape().dims(), &[4]);
        assert_eq!(back.metadata("arch"), Some("llm-test"));
        assert_eq!(back.metadata("quant_scheme"), Some("fp32"));
        assert_eq!(back.metadata("group_size"), Some("64"));
        assert_eq!(back.metadata("l2mf.version"), Some("1"));
    });

    crate::rstest!(l2mf_checksum_detects_corruption, [] {
        let mut bytes = Vec::new();
        write::<ManifestIndex>(&manifest_bag(), &mut bytes).expect("write");
        // 翻转数据段最后一个字节；条目校验和应不匹配。
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        assert!(read_bytes::<ManifestIndex>(&bytes).is_err());
    });

    crate::rstest!(l2mf_rejects_bad_magic_and_truncated_manifest, [] {
        let mut bytes = Vec::new();
        write::<ManifestIndex>(&manifest_bag(), &mut bytes).expect("write");
        bytes[0..4].copy_from_slice(b"XXXX");
        assert!(read_bytes::<ManifestIndex>(&bytes).is_err());

        let mut bytes = Vec::new();
        write::<ManifestIndex>(&manifest_bag(), &mut bytes).expect("write");
        bytes.truncate(20);
        assert!(read_bytes::<ManifestIndex>(&bytes).is_err());
    });

    crate::rstest!(l2mf_rejects_unsupported_version, [] {
        let mut bytes = Vec::new();
        write::<ManifestIndex>(&manifest_bag(), &mut bytes).expect("write");
        // 版本字段在魔数之后 4B；改为未登记的未来版本，读侧 fail-closed。
        bytes[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(ManifestIndex::decode_index(&bytes, bytes.len()).is_err());
    });

    crate::rstest!(l2mf_respects_manifest_alignment, [] {
        let mut bag = manifest_bag();
        bag.set_metadata("alignment", "64");
        let mut bytes = Vec::new();
        write::<ManifestIndex>(&bag, &mut bytes).expect("write");
        let index = ManifestIndex::decode_index(&bytes, bytes.len()).expect("index");
        assert_eq!(index.data_start % 64, 0);
        assert_eq!(index.records[1].range[0] % 64, 0, "条目间同样对齐");
        assert_eq!(read_bytes::<ManifestIndex>(&bytes).expect("read").entry_count(), 2);
    });

    crate::rstest!(l2mf_rejects_unknown_checksum_algo, [] {
        let mut bytes = Vec::new();
        write::<ManifestIndex>(&manifest_bag(), &mut bytes).expect("write");
        let len = crate::format::le_u64(&bytes, manifest::MANIFEST_LEN_AT, "len").expect("len") as usize;
        let start = manifest::MANIFEST_LEN_AT + 8;
        let text = std::str::from_utf8(&bytes[start..start + len]).expect("utf-8");
        let swapped = text.replace(manifest::checksum_algo(), "fnv1a64");
        assert_ne!(swapped, text, "清单含校验和算法字段");
        bytes[start..start + len].copy_from_slice(swapped.as_bytes());
        assert!(ManifestIndex::decode_index(&bytes, bytes.len()).is_err());
    });

    crate::rstest!(l2mf_rejects_tensor_count_over_prealloc, [] {
        let mut bytes = Vec::new();
        write::<ManifestIndex>(&manifest_bag(), &mut bytes).expect("write");
        let len = crate::format::le_u64(&bytes, manifest::MANIFEST_LEN_AT, "len").expect("len") as usize;
        let count_at = manifest::MANIFEST_LEN_AT + 8 + len;
        let over = crate::format::limits().max_prealloc as u64 + 1;
        bytes[count_at..count_at + 8].copy_from_slice(&over.to_le_bytes());
        assert!(ManifestIndex::decode_index(&bytes, bytes.len()).is_err(), "张量数越限应拒绝");
    });
}
