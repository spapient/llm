//! 线原语：介于「字节」与 [`WeightBag`] 之间、所有线格式共用的东西。
//!
//! | 段落 | 职责 | 模式 | |---|---|---| | 字节 | [`Cursor`]（LE / BE 顺序游标）、[`Writer`]（小端链式写出）、定位读
//! `le_*`、对齐、校验和 | Serializer primitives | | 码位 | [`DTypeTable`]：精度 ↔ 线码位一张表两方向 | Table-Driven | |
//! 记录 | [`Planned`] / [`Record`]：权重条目 ↔ 线记录，[`plan`] / [`materialize`] 两个方向 | DTO | | 布局 |
//! [`Layout`]（数据段 / 条目对齐）、[`check_ranges`]（切片前校验）、[`payload`] | Strategy |
//!
//! 所有适配器经本模块读写字节，不在各自文件内手写偏移算术与 `to_le_bytes` 拼装； 读取一律带越界判据，归 [`FrameError::Format`]，不在切片上
//! `unwrap`。

use crate::dtype::DType;
/// 格式错误统一构造入口：全层只经它产生 `FrameError::Format`，文案语法收敛到一处。
macro_rules! bad {
    ($($arg:tt)*) => { $crate::std::error::FrameError::Format(format!($($arg)*)) };
}
pub(crate) use bad;

use crate::format::limits;
use crate::std::error::{FrameError, Result};
use crate::std::json::Json;
use crate::std::shape::Shape;
use crate::storage::{MemoryBlock, Storage};
use crate::tensor::TensorView;
use crate::weight::{QuantMeta, WeightBag, WeightEntry};
use std::collections::HashMap;
use std::sync::Arc;

// ── 字节 ────────────────────────────────────────────────────────────────────────

/// 字节序：游标按此解码多字节整数。写出器固定小端——本仓全部线格式写出为小端。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Endian {
    Le,
    Be,
}

fn at_array<const N: usize>(bytes: &[u8], at: usize, what: &str) -> Result<[u8; N]> {
    let end = at
        .checked_add(N)
        .ok_or_else(|| bad!("{what}: offset overflow"))?;
    if end > bytes.len() {
        return Err(bad!("{what}: truncated u{}", N * 8));
    }
    let mut arr = [0u8; N];
    arr.copy_from_slice(&bytes[at..end]);
    Ok(arr)
}

/// 定位读取小端 u16；越界返回格式错误。
pub(crate) fn le_u16(bytes: &[u8], at: usize, what: &str) -> Result<u16> {
    Ok(u16::from_le_bytes(at_array::<2>(bytes, at, what)?))
}

/// 定位读取小端 u32；越界返回格式错误。对外开放供 testkit fuzz 层回灌边界字节。
pub fn le_u32(bytes: &[u8], at: usize, what: &str) -> Result<u32> {
    Ok(u32::from_le_bytes(at_array::<4>(bytes, at, what)?))
}

/// 定位读取小端 u64；越界返回格式错误。对外开放供 testkit fuzz 层回灌边界字节。
pub fn le_u64(bytes: &[u8], at: usize, what: &str) -> Result<u64> {
    Ok(u64::from_le_bytes(at_array::<8>(bytes, at, what)?))
}

/// 按对齐向上取整；`alignment <= 1` 时原样返回；溢出饱和到 `usize::MAX`。
#[must_use]
pub(crate) fn align_up(offset: usize, alignment: usize) -> usize {
    if alignment <= 1 {
        return offset;
    }
    offset
        .checked_add(alignment - 1)
        .map(|rounded| rounded / alignment * alignment)
        .unwrap_or(usize::MAX)
}

/// FNV-1a 32 位校验和；无外部依赖，条目字节损坏可被检出。
pub(crate) fn fnv1a32(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0x811C_9DC5u32, |hash, byte| {
        (hash ^ u32::from(*byte)).wrapping_mul(0x0100_0193)
    })
}

/// `u64` 长度前缀的 UTF-8 文本段（JSON 头 / Manifest 共用线序）：长度超上限、越过正文、 非 UTF-8 均归 `what` 标签的格式错误；返回 `(文本,
/// 文本段结束位置)`。
pub(crate) fn prefixed_text<'a>(
    bytes: &'a [u8],
    at: usize,
    cap: u64,
    what: &str,
) -> Result<(&'a str, usize)> {
    let len = le_u64(bytes, at, what)?;
    if len > cap {
        return Err(bad!("{what}: section exceeds size cap"));
    }
    let start = at + 8;
    let end = start
        .checked_add(len as usize)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| bad!("{what}: section overruns body"))?;
    let text =
        std::str::from_utf8(&bytes[start..end]).map_err(|_| bad!("{what}: section not utf-8"))?;
    Ok((text, end))
}

/// 定宽原语读取：每个方法按当前字节序解码并推进游标。
macro_rules! cursor_prims {
    ($($name:ident -> $t:ty),* $(,)?) => {
        $(pub(crate) fn $name(&mut self) -> Result<$t> {
            self.decode(<$t>::from_le_bytes, <$t>::from_be_bytes)
        })*
    };
}

/// 顺序读取游标：按 [`Endian`] 解码多字节整数，越界归格式错误并带上 `what` 标签。
pub(crate) struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
    endian: Endian,
    what: &'static str,
}

impl<'a> Cursor<'a> {
    /// 小端游标；`what` 作为全部越界错误的格式标签。
    pub(crate) fn le(bytes: &'a [u8], what: &'static str) -> Self {
        Self {
            bytes,
            pos: 0,
            endian: Endian::Le,
            what,
        }
    }

    pub(crate) fn set_endian(&mut self, endian: Endian) {
        self.endian = endian;
    }

    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    pub(crate) fn seek(&mut self, pos: usize) -> Result<()> {
        if pos > self.bytes.len() {
            return Err(self.fail("seek beyond end"));
        }
        self.pos = pos;
        Ok(())
    }

    pub(crate) fn len(&self) -> usize {
        self.bytes.len()
    }

    pub(crate) fn rest(&self) -> &'a [u8] {
        &self.bytes[self.pos..]
    }

    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&end| end <= self.bytes.len())
            .ok_or_else(|| self.fail("truncated"))?;
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub(crate) fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    cursor_prims! {
        u32 -> u32, u64 -> u64, f32 -> f32, f64 -> f64
    }

    fn decode<const N: usize, T>(
        &mut self,
        le: fn([u8; N]) -> T,
        be: fn([u8; N]) -> T,
    ) -> Result<T> {
        let raw = self.take(N)?;
        let mut buf = [0u8; N];
        buf.copy_from_slice(raw);
        Ok(if self.endian == Endian::Be {
            be(buf)
        } else {
            le(buf)
        })
    }

    /// 任意宽度（0..=8 字节）整数：按当前字节序解码，`signed` 时按符号位向高位扩展。
    pub(crate) fn int(&mut self, width: usize, signed: bool) -> Result<i64> {
        if width > 8 {
            return Err(self.fail("integer width"));
        }
        let mut buf = [0u8; 8];
        buf[..width].copy_from_slice(self.take(width)?);
        if self.endian == Endian::Be {
            buf[..width].reverse();
        }
        if signed && width > 0 && buf[width - 1] & 0x80 != 0 {
            buf[width..].fill(0xFF);
        }
        Ok(i64::from_le_bytes(buf))
    }

    /// 取 `len` 字节 UTF-8 文本并推进；非 UTF-8 归格式错误。
    pub(crate) fn text(&mut self, len: usize) -> Result<String> {
        std::str::from_utf8(self.take(len)?)
            .map(str::to_string)
            .map_err(|_| self.fail("string not utf-8"))
    }

    /// `u64` 长度前缀 + UTF-8 文本（与 [`Writer::text_len_u64`] 同一线序）。
    pub(crate) fn text_len_u64(&mut self) -> Result<String> {
        let len = self.usize()?;
        self.text(len)
    }

    /// `u64` → `usize`；超出平台宽度归格式错误。
    pub(crate) fn usize(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?).map_err(|_| self.fail("length overflow"))
    }

    /// `u32` → `usize`；与 [`Self::usize`] 同一判据，用于 32 位长度字段。
    pub(crate) fn usize32(&mut self) -> Result<usize> {
        usize::try_from(self.u32()?).map_err(|_| self.fail("length overflow"))
    }

    /// `rank` 个 `u64` 维度（GGUF / L2MF 形状线序；与 [`Writer::dims`] 对称）。
    pub(crate) fn dims(&mut self, rank: usize) -> Result<Vec<usize>> {
        check_rank(rank)?;
        (0..rank).map(|_| self.usize()).collect()
    }

    /// 读到下一处换行（含换行）为止的文本；无换行归格式错误。
    pub(crate) fn line(&mut self) -> Result<String> {
        let len = self
            .rest()
            .iter()
            .position(|&byte| byte == b'\n')
            .ok_or_else(|| self.fail("line terminator missing"))?;
        let text = self.text(len)?;
        self.take(1)?;
        Ok(text)
    }

    fn fail(&self, reason: &str) -> FrameError {
        bad!("{}: {reason}", self.what)
    }
}

/// 定宽小端写出：与 [`Cursor`] 的定宽读取对称。
macro_rules! writer_prims {
    ($($name:ident -> $t:ty),* $(,)?) => {
        $(pub(crate) fn $name(&mut self, value: $t) -> &mut Self {
            self.out.extend_from_slice(&value.to_le_bytes());
            self
        })*
    };
}

/// 小端写出器：把整数 / 字节段 / 文本按线序追加进目标缓冲，支持链式调用与对齐填充。
pub(crate) struct Writer<'a> {
    out: &'a mut Vec<u8>,
}

impl<'a> Writer<'a> {
    pub(crate) fn new(out: &'a mut Vec<u8>) -> Self {
        Self { out }
    }

    pub(crate) fn u8(&mut self, value: u8) -> &mut Self {
        self.out.push(value);
        self
    }

    writer_prims! { u32 -> u32, u64 -> u64 }

    pub(crate) fn bytes(&mut self, bytes: &[u8]) -> &mut Self {
        self.out.extend_from_slice(bytes);
        self
    }

    /// UTF-8 文本原样写出（不带长度前缀）。
    pub(crate) fn text(&mut self, text: &str) -> &mut Self {
        self.bytes(text.as_bytes())
    }

    /// `u64` 长度前缀 + UTF-8 文本（GGUF / L2MF 字符串线序）。
    pub(crate) fn text_len_u64(&mut self, text: &str) -> &mut Self {
        self.u64(text.len() as u64).text(text)
    }

    /// 形状各维按 `u64` 写出（与 [`Cursor::dims`] 对称）；秩由调用方按各自线序先写。
    pub(crate) fn dims(&mut self, shape: &[usize]) -> &mut Self {
        for dim in shape {
            self.u64(*dim as u64);
        }
        self
    }
}

// ── 码位 ────────────────────────────────────────────────────────────────────────

/// 精度 ↔ 线码位单源表，条目来自 `.cargo/format.toml` 的 `[formats.dtypes]`：
/// 键为仓内精度规范名，值为线码位（字符串名或整数码，整数统一按十进制文本登记）。 一张表同时服务写出（精度 → 码位）与读入（码位 → 精度），增删精度只改档案。
#[derive(Default)]
pub(crate) struct DTypeTable {
    format: &'static str,
    entries: Vec<(DType, String)>,
}

impl DTypeTable {
    /// 从档案子表装配；未知精度名 / 非文本非整数码位在装载期报错。
    pub(crate) fn load(format: &'static str, table: &crate::std::toml::Table) -> Result<Self> {
        let mut entries = Vec::with_capacity(table.len());
        for (name, value) in table {
            let bad = |what: &str| bad!("{format}: dtype '{name}' {what}");
            let dtype = DType::from_name(name).ok_or_else(|| bad("unknown"))?;
            let code = value
                .as_str()
                .map(str::to_string)
                .or_else(|| value.as_integer().map(|code| code.to_string()))
                .ok_or_else(|| bad("code must be text or integer"))?;
            entries.push((dtype, code));
        }
        Ok(Self { format, entries })
    }

    /// 表条目迭代（往返一致性用例遍历用）。
    #[cfg(test)]
    pub(crate) fn iter(&self) -> impl Iterator<Item = &(DType, String)> {
        self.entries.iter()
    }

    /// 精度 → 码位；清单外返回 `None`。
    pub(crate) fn code(&self, dtype: DType) -> Option<&str> {
        self.entries
            .iter()
            .find(|(known, _)| *known == dtype)
            .map(|(_, code)| code.as_str())
    }

    /// 码位 → 精度；清单外返回 `None`。
    pub(crate) fn dtype(&self, code: &str) -> Option<DType> {
        self.entries
            .iter()
            .find(|(_, known)| known == code)
            .map(|(dtype, _)| *dtype)
    }

    /// 写出方向：精度 → 码位；清单外显式拒绝，不静默降级。
    pub(crate) fn encode(&self, dtype: DType) -> Result<&str> {
        self.code(dtype)
            .ok_or_else(|| bad!("{}: unsupported dtype {}", self.format, dtype.as_str()))
    }

    /// 读入方向：码位 → 精度；清单外显式拒绝，不猜精度。
    pub(crate) fn decode(&self, code: &str) -> Result<DType> {
        self.dtype(code)
            .ok_or_else(|| bad!("{}: unknown dtype {code}", self.format))
    }
}

// ── JSON 公共件 ─────────────────────────────────────────────────────────────────

/// `usize` 序列 → JSON 数组（形状 / 偏移对共用）。
pub(crate) fn json_usizes(values: &[usize]) -> Json {
    Json::Arr(values.iter().map(|v| Json::Num(*v as f64)).collect())
}

/// 字符串表 → JSON 对象（`__metadata__` / Manifest `metadata` 共用）。
pub(crate) fn json_str_map(map: &HashMap<String, String>) -> Json {
    Json::Obj(
        map.iter()
            .map(|(k, v)| (k.clone(), Json::Str(v.clone())))
            .collect(),
    )
}

/// JSON 对象 → 字符串表，非字符串值跳过。
pub(crate) fn str_map_from_json(value: Option<&Json>) -> HashMap<String, String> {
    value
        .and_then(Json::as_obj)
        .map(|map| {
            map.iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                .collect()
        })
        .unwrap_or_default()
}

// ── 记录 ────────────────────────────────────────────────────────────────────────

/// 取视图在主机存储上的连续字节段；非连续或设备侧视图显式报错，不静默拷贝。
pub(crate) fn view_host_bytes(view: &TensorView) -> Result<&[u8]> {
    if !view.is_contiguous() {
        return Err(FrameError::InvalidState(
            "format: non-contiguous view cannot serialize".into(),
        ));
    }
    let bytes = view
        .storage()
        .host_bytes()
        .ok_or_else(|| FrameError::InvalidState("format: foreign (device) storage".into()))?;
    let dtype = view.dtype();
    let numel = view.numel_checked()?;
    let width = dtype.scalar_bytes().max(1);
    // 子字节打包类型没有单元素字节宽，驻留长度按块布局推算；原生精度走元素宽度。
    let len = match dtype.quant_block() {
        Some(_) => dtype.byte_len(numel),
        None => numel
            .checked_mul(width)
            .ok_or_else(|| FrameError::InvalidState("format: byte length overflow".into()))?,
    };
    let offset = view
        .elem_offset()
        .checked_mul(width)
        .ok_or_else(|| FrameError::InvalidState("format: offset overflow".into()))?;
    bytes
        .get(offset..offset + len)
        .ok_or_else(|| bad!("format: view bytes truncated"))
}

/// 读入载体：内存字节段或文件映射块。映射块路径按切片装配张量（零拷贝），
/// 内存路径拷贝装配；两条路径共用同一套区间校验与视图构造。
pub(crate) enum Body<'a> {
    Bytes(&'a [u8]),
    Block(Arc<dyn MemoryBlock>),
}

impl Body<'_> {
    /// 解析用字节段：索引 / 头 / 校验和都按它读。
    pub(crate) fn bytes(&self) -> &[u8] {
        match self {
            Self::Bytes(bytes) => bytes,
            Self::Block(block) => block.bytes(),
        }
    }

    /// 按绝对区间装配连续视图；越界与非连续由存储层兜底拒绝。
    fn view(&self, dtype: DType, shape: &[usize], at: usize, len: usize) -> Result<TensorView> {
        let device = crate::device::DeviceId::cpu();
        let storage = match self {
            Self::Block(block) => Storage::from_block(block.clone(), at, len, dtype, device)?,
            Self::Bytes(bytes) => {
                let end = at
                    .checked_add(len)
                    .ok_or_else(|| bad!("format: range overflow"))?;
                let body = bytes
                    .get(at..end)
                    .ok_or_else(|| bad!("format: payload out of bounds"))?;
                Storage::from_host(body.to_vec(), dtype, device)
            }
        };
        TensorView::contiguous(storage, Shape::new(shape))
    }
}

/// 写出前的一条计划载荷：名字、精度、形状、量化元信息与主机连续字节段。
#[derive(Clone, Debug)]
pub(crate) struct Planned<'a> {
    pub(crate) name: &'a str,
    pub(crate) dtype: DType,
    pub(crate) shape: Vec<usize>,
    /// 主机连续字节段（借用，不复制）：写出全程只复制一次进输出缓冲。
    pub(crate) bytes: &'a [u8],
    pub(crate) quant: Option<QuantMeta>,
}

impl Planned<'_> {
    /// 需随条目持久化的量化元信息：条目自带优先，否则按精度从 codec 注册表派生； 非量化精度归全零块字段。
    pub(crate) fn quant_meta(&self) -> QuantMeta {
        quant_or_zero(self.dtype, self.quant.clone())
    }
}

/// 遍历权重包，逐条目抽取主机连续字节段；非连续 / 设备侧视图由 [`view_host_bytes`] 报错。
pub(crate) fn plan(bag: &WeightBag) -> Result<Vec<Planned<'_>>> {
    bag.entries()
        .map(|(name, entry)| {
            Ok(Planned {
                name,
                dtype: entry.tensor.dtype(),
                shape: entry.tensor.shape().dims().to_vec(),
                bytes: view_host_bytes(&entry.tensor)?,
                quant: entry.quant.clone(),
            })
        })
        .collect()
}

/// 索引中的一条线记录：名字、精度、形状、数据段内区间 `[begin, end)`，以及随记录携带的 量化块字段与校验和（无此概念的格式为 `None`）。读写两方向共用同一形状。
#[derive(Clone, Debug)]
pub(crate) struct Record {
    pub(crate) name: String,
    pub(crate) dtype: DType,
    pub(crate) shape: Vec<usize>,
    pub(crate) range: [usize; 2],
    pub(crate) quant: Option<QuantMeta>,
    pub(crate) checksum: Option<u32>,
}

impl Record {
    /// 仅名字 / 精度 / 形状 / 区间的记录；量化与校验和按需经 `with_*` 追加。
    pub(crate) fn new(
        name: impl Into<String>,
        dtype: DType,
        shape: Vec<usize>,
        range: [usize; 2],
    ) -> Self {
        Self {
            name: name.into(),
            dtype,
            shape,
            range,
            quant: None,
            checksum: None,
        }
    }

    /// 区间只给起点、长度由精度与形状推出的记录（索引只登记偏移的线格式用）。
    pub(crate) fn at(
        name: impl Into<String>,
        dtype: DType,
        shape: Vec<usize>,
        begin: usize,
    ) -> Result<Self> {
        let end = begin
            .checked_add(byte_extent(dtype, &shape)?)
            .ok_or_else(|| bad!("format: tensor range overflow"))?;
        Ok(Self::new(name, dtype, shape, [begin, end]))
    }

    pub(crate) fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    pub(crate) fn with_quant(mut self, quant: QuantMeta) -> Self {
        self.quant = Some(quant);
        self
    }

    pub(crate) fn with_checksum(mut self, checksum: u32) -> Self {
        self.checksum = Some(checksum);
        self
    }
}

/// 秩上限单源：线格式声明的秩与档案限额在此一处比对，五种格式共用。
pub(crate) fn check_rank(rank: usize) -> Result<()> {
    let max_rank = limits().max_rank;
    if rank > max_rank {
        return Err(bad!("format: rank {rank} exceeds {max_rank}"));
    }
    Ok(())
}

/// 量化块字段单源：条目自带优先，否则按精度派生，非量化精度归全零块字段。
pub(crate) fn quant_or_zero(dtype: DType, quant: Option<QuantMeta>) -> QuantMeta {
    quant
        .or_else(|| QuantMeta::for_dtype(dtype, 0))
        .unwrap_or(QuantMeta {
            dtype,
            block_len: 0,
            block_bytes: 0,
            group_size: 0,
        })
}

/// 形状各维乘积，溢出归格式错误；各格式数据段长度校验共用同一判据。
pub(crate) fn shape_product(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |acc, dim| {
        acc.checked_mul(*dim)
            .ok_or_else(|| bad!("format: shape product overflow"))
    })
}

/// 形状所述元素数在该精度下的磁盘字节数。
pub(crate) fn byte_extent(dtype: DType, shape: &[usize]) -> Result<usize> {
    Ok(dtype.byte_len(shape_product(shape)?))
}

/// 读侧装配：按记录区间从载体装配视图、回写量化元信息并入包。`base` 为记录区间的绝对起点
/// （单流格式的数据段起点 / 容器成员的数据起点）；长度与形状的匹配由 [`TensorView::contiguous`] 兜底。
pub(crate) fn materialize(
    bag: &mut WeightBag,
    record: Record,
    body: &Body<'_>,
    base: usize,
) -> Result<()> {
    let [begin, end] = record.range;
    let at = base
        .checked_add(begin)
        .ok_or_else(|| bad!("format: range overflow"))?;
    let view = body.view(record.dtype, &record.shape, at, end - begin)?;
    let mut entry = WeightEntry::new(view);
    entry.quant = record.quant;
    bag.insert(record.name, entry)
}

// ── 布局 ────────────────────────────────────────────────────────────────────────

/// 数据段对齐策略。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    /// 数据段起点对齐字节数。
    pub(crate) segment: usize,
    /// 条目间对齐字节数；`1` 为紧凑排布。
    pub(crate) entries: usize,
}

impl Layout {
    /// 由段对齐与「条目间是否同样对齐」构造：档案规格与文件级参数共用同一构造口径。
    pub(crate) const fn of(segment: usize, entries_aligned: bool) -> Self {
        Self {
            segment,
            entries: if entries_aligned { segment } else { 1 },
        }
    }

    /// 把 `out` 以零填充到数据段起点对齐。
    pub(crate) fn pad(&self, out: &mut Vec<u8>) {
        out.resize(align_up(out.len(), self.segment), 0);
    }

    /// 按条目间对齐算出每条载荷在数据段内的 `[begin, end)`；只算区间，不搬字节。
    pub(crate) fn ranges(&self, planned: &[Planned<'_>]) -> Vec<[usize; 2]> {
        let mut at = 0usize;
        planned
            .iter()
            .map(|item| {
                let begin = align_up(at, self.entries);
                at = begin + item.bytes.len();
                [begin, at]
            })
            .collect()
    }

    /// 按已算出的区间把载荷直接追加进 `out`（段起点已由调用方对齐）：全程唯一一次载荷拷贝。
    pub(crate) fn emit(&self, out: &mut Vec<u8>, planned: &[Planned<'_>], ranges: &[[usize; 2]]) {
        let base = out.len();
        for (item, [begin, _]) in planned.iter().zip(ranges) {
            out.resize(base + begin, 0);
            out.extend_from_slice(item.bytes);
        }
    }
}

/// 切片前一次性校验记录表：`what` 为错误标签；重名、倒置、重叠、越出数据段均归格式错误。
pub(crate) fn check_ranges(what: &str, records: &[Record], data_len: usize) -> Result<()> {
    let intervals: Vec<(&str, u64, u64)> = records
        .iter()
        .map(|record| {
            (
                record.name.as_str(),
                record.range[0] as u64,
                record.range[1] as u64,
            )
        })
        .collect();
    crate::weight::validate_intervals(&intervals, 0).map_err(|err| match err {
        FrameError::Format(message) => bad!("{what}: {message}"),
        other => other,
    })?;
    for record in records {
        if record.range[1] > data_len {
            return Err(bad!(
                "{what}: payload range {}..{} of '{}' exceeds data segment",
                record.range[0],
                record.range[1],
                record.name
            ));
        }
    }
    Ok(())
}

/// 按记录区间取载荷；未经 [`check_ranges`] 直接调用时越界归格式错误。
pub(crate) fn payload<'a>(data: &'a [u8], record: &Record) -> Result<&'a [u8]> {
    let [begin, end] = record.range;
    data.get(begin..end).ok_or_else(|| {
        bad!(
            "payload range {begin}..{end} of '{}' exceeds data segment",
            record.name
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── 字节 ──

    crate::rstest!(cursor_reads_le_then_switches_to_be, [] {
        let bytes = [0x01u8, 0x02, 0x03, 0x04, 0x01, 0x02];
        let mut cur = Cursor::le(&bytes, "test");
        assert_eq!(cur.int(2, false).expect("le u16"), 0x0201);
        cur.set_endian(Endian::Be);
        assert_eq!(cur.int(2, false).expect("be u16"), 0x0304);
        assert_eq!(cur.rest(), &[0x01, 0x02]);
    });

    crate::rstest!(cursor_truncation_carries_label, [] {
        let bytes = [0u8; 3];
        let mut cur = Cursor::le(&bytes, "demo");
        let err = cur.u32().expect_err("truncated");
        assert!(matches!(err, FrameError::Format(ref m) if m.starts_with("demo: ")));
        assert_eq!(cur.pos(), 0, "失败不推进游标");
    });

    crate::rstest!(cursor_int_sign_extends_and_dims_roundtrip, [] {
        let mut cur = Cursor::le(&[0xFE, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], "demo");
        assert_eq!(cur.int(1, true).expect("i8"), -2);
        assert_eq!(cur.int(2, false).expect("u16"), 1);
        assert_eq!(cur.dims(1).expect("dims"), vec![0]);
        let mut out = Vec::new();
        Writer::new(&mut out).dims(&[2, 3]);
        assert_eq!(Cursor::le(&out, "demo").dims(2).expect("dims"), vec![2, 3]);
    });

    crate::rstest!(cursor_line_consumes_terminator, [] {
        let mut cur = Cursor::le(b"torch\nrest", "demo");
        assert_eq!(cur.line().expect("line"), "torch");
        assert_eq!(cur.rest(), b"rest");
        assert!(Cursor::le(b"no-newline", "demo").line().is_err());
    });

    crate::rstest!(writer_emits_le_and_pads, [] {
        let mut out = Vec::new();
        {
            let mut w = Writer::new(&mut out);
            w.u8(1).u32(0x0403_0201).u64(8).text_len_u64("ab");
        }
        assert_eq!(&out[..13], &[1, 1, 2, 3, 4, 8, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(&out[13..], b"\x02\0\0\0\0\0\0\0ab");
        assert_eq!(out.len(), 23);
    });

    crate::rstest!(align_up_saturates, [] {
        assert_eq!(align_up(0, 32), 0);
        assert_eq!(align_up(1, 32), 32);
        assert_eq!(align_up(33, 1), 33);
        assert_eq!(align_up(usize::MAX - 1, 32), usize::MAX);
    });

    crate::rstest!(fnv1a32_known_vectors, [] {
        assert_eq!(fnv1a32(b""), 0x811C_9DC5);
        assert_eq!(fnv1a32(b"a"), 0xE40C_292C);
        assert_eq!(fnv1a32(b"foobar"), 0xBF9C_F968);
    });

    crate::rstest!(prefixed_text_enforces_cap_and_body, [] {
        let mut bytes = 3u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"abc");
        assert_eq!(prefixed_text(&bytes, 0, 8, "demo").expect("text"), ("abc", 11));
        assert!(prefixed_text(&bytes, 0, 2, "demo").is_err(), "超上限");
        assert!(prefixed_text(&bytes[..9], 0, 8, "demo").is_err(), "越过正文");
        bytes[8] = 0xFF;
        assert!(prefixed_text(&bytes, 0, 8, "demo").is_err(), "非 UTF-8");
    });

    // ── 码位 ──

    fn demo_table() -> DTypeTable {
        let table = crate::std::toml::parse("f32 = 1\ni8 = 2\n").expect("档案文本");
        DTypeTable::load("demo", &table).expect("码位表装配")
    }

    crate::rstest!(dtype_table_bidirectional, [] {
        let table = demo_table();
        assert_eq!(table.code(DType::F32), Some("1"));
        assert_eq!(table.dtype("2"), Some(DType::I8));
        assert_eq!(table.encode(DType::F32).expect("encode"), "1");
        assert_eq!(table.decode("1").expect("decode"), DType::F32);
        assert_eq!(table.iter().count(), 2);
    });

    crate::rstest!(dtype_table_rejects_outside_catalog_with_label, [] {
        let table = demo_table();
        assert!(table.code(DType::BF16).is_none());
        assert!(table.dtype("9").is_none());
        let err = table.encode(DType::BF16).expect_err("unmapped dtype");
        assert!(matches!(err, FrameError::Format(ref m) if m == "demo: unsupported dtype bf16"));
        let err = table.decode("9").expect_err("unknown code");
        assert!(matches!(err, FrameError::Format(ref m) if m == "demo: unknown dtype 9"));
        for text in ["bogus = 1\n", "f32 = true\n"] {
            let bad = crate::std::toml::parse(text).expect("档案文本");
            assert!(DTypeTable::load("demo", &bad).is_err(), "应拒绝：{text}");
        }
    });

    // ── JSON 公共件 ──

    crate::rstest!(str_map_json_roundtrip_skips_non_strings, [] {
        let map = HashMap::from([("arch".to_string(), "demo".to_string())]);
        let json = json_str_map(&map);
        assert_eq!(str_map_from_json(Some(&json)), map);
        let mixed = crate::std::json::parse(r#"{"a":"x","b":1}"#).expect("json");
        assert_eq!(str_map_from_json(Some(&mixed)).len(), 1);
        assert!(str_map_from_json(None).is_empty());
        assert_eq!(json_usizes(&[1, 2]), Json::Arr(vec![Json::Num(1.0), Json::Num(2.0)]));
    });

    // ── 记录 / 布局 ──

    fn planned<'a>(name: &'a str, bytes: &'a [u8]) -> Planned<'a> {
        Planned {
            name,
            dtype: DType::U8,
            shape: vec![bytes.len()],
            bytes,
            quant: None,
        }
    }

    crate::rstest!(record_at_derives_extent, [] {
        let record = Record::at("w", DType::F32, vec![2, 3], 8).expect("record");
        assert_eq!(record.range, [8, 32]);
        assert!(Record::at("bad", DType::F32, vec![usize::MAX, 2], 0).is_err());
    });

    crate::rstest!(layout_packed_places_contiguously, [] {
        let items = [planned("a", &[0xAB; 3]), planned("b", &[0xAB; 5])];
        let layout = Layout::of(1, false);
        let ranges = layout.ranges(&items);
        assert_eq!(ranges, vec![[0, 3], [3, 8]]);
        let mut out = vec![1u8, 2, 3];
        layout.pad(&mut out);
        layout.emit(&mut out, &items, &ranges);
        assert_eq!(&out[3..], &[0xAB; 8]);
    });

    crate::rstest!(layout_aligned_pads_each_entry_and_segment, [] {
        let layout = Layout::of(8, true);
        let items = [planned("a", &[0xAB; 3]), planned("b", &[0xAB; 5]), planned("c", &[])];
        let ranges = layout.ranges(&items);
        assert_eq!(ranges, vec![[0, 3], [8, 13], [16, 16]]);
        let mut out = vec![1u8; 9];
        layout.pad(&mut out);
        layout.emit(&mut out, &items, &ranges);
        assert_eq!(out.len(), 32);
        assert_eq!(&out[19..24], &[0; 5]);
    });

    crate::rstest!(check_ranges_rejects_duplicate_overlap_and_overflow, [] {
        let ok = vec![
            Record::new("a", DType::U8, vec![2], [0, 2]),
            Record::new("b", DType::U8, vec![2], [2, 4]),
        ];
        assert!(check_ranges("demo", &ok, 4).is_ok());

        let dup = vec![
            Record::new("a", DType::U8, vec![1], [0, 1]),
            Record::new("a", DType::U8, vec![1], [1, 2]),
        ];
        assert!(check_ranges("demo", &dup, 2).is_err());

        let overlap = vec![
            Record::new("a", DType::U8, vec![4], [0, 4]),
            Record::new("b", DType::U8, vec![4], [2, 6]),
        ];
        assert!(check_ranges("demo", &overlap, 6).is_err());

        let beyond = vec![Record::new("a", DType::U8, vec![4], [0, 9])];
        assert!(check_ranges("demo", &beyond, 4).is_err());
    });

    crate::rstest!(payload_slices_or_rejects, [] {
        let record = Record::new("a", DType::U8, vec![2], [1, 3])
            .with_quant(QuantMeta {
                dtype: DType::U8,
                block_len: 0,
                block_bytes: 0,
                group_size: 0,
            })
            .with_checksum(7);
        assert_eq!(payload(&[0, 1, 2, 3], &record).expect("slice"), &[1, 2]);
        assert_eq!(record.checksum, Some(7));
        assert!(record.quant.is_some());
        assert!(payload(&[0, 1], &record).is_err());
    });
}
