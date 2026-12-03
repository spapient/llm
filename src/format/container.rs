//! 多成员容器格式族：ZIP STORED 核心 + 两个成员适配器。
//!
//! | 段落 | 职责 | 线格式 |
//! |---|---|---|
//! | ZIP 核心 | [`Archive`]（中央目录 / ZIP64 / STORED 校验、成员定位）、[`store_members`]（成员表分段落盘） | zip |
//! | [`PickleContainer`] | 索引成员（经内联栈机重建张量描述）引用存储成员：每个张量独占一个 `data/<key>` | torch 检查点 |
//! | [`ArrayContainer`] | 自描述数组成员：每个 `.npy` 成员即一条权重；单条目退化为裸 `.npy`，多条目落 `.npz` | numpy |
//!
//! 核心只懂容器几何（条目名 / 区间 / 装配），成员如何描述张量由两个适配器各自承担。

use super::wire::bad;
use super::InspectedFile;
use crate::dtype::DType;
use crate::format::wire::{
    byte_extent, check_rank, le_u16, le_u32, materialize, meta_of, payload, plan, Body, DTypeTable,
    Record,
};
use crate::format::{limits, spec, WeightCodec};
use crate::std::error::Result;
use crate::std::json::{parse, Json};
use crate::std::zip::{build_stored, Archive, ArchiveIndex, RangeSource};
use crate::storage::LazySource;
use crate::weight::{FormatKind, WeightBag};
use std::sync::Arc;

/// 上层按需后端 → zip 区间读源适配：基础层 `RangeSource` 不反向依赖 storage，签名同构委托。
struct LazyRange(Arc<dyn LazySource>);

impl RangeSource for LazyRange {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn read_into(&self, offset: usize, len: usize, out: &mut [u8]) -> Result<()> {
        self.0.read_into(offset, len, out)
    }
}

/// 按成员表装配 ZIP STORED 归档：名字与多段有序字节一一对应，分段落盘直接追加进 `out`。
fn store_members(out: &mut Vec<u8>, members: Vec<(String, Vec<&[u8]>)>) {
    let entries: Vec<(&str, &[&[u8]])> = members
        .iter()
        .map(|(name, parts)| (name.as_str(), parts.as_slice()))
        .collect();
    build_stored(out, &entries);
}

// ── 索引成员 + 存储成员（torch 检查点）────────────────────────────────────────

/// pickle 索引容器：每个张量独占一个存储成员，索引集中在档案声明的索引成员。
pub(crate) struct PickleContainer;

impl WeightCodec for PickleContainer {
    fn kind(&self) -> FormatKind {
        FormatKind::Torch
    }

    fn read_body(&self, body: &Body<'_>) -> Result<WeightBag> {
        let archive = Archive::parse(body.bytes()?, limits().max_prealloc)?;
        let declared = spec(FormatKind::Torch);
        let index_name = declared.index_member.as_str();
        let tensors =
            stackvm::rebuild(archive.data_where(index_name, |e| e.name().ends_with(index_name))?)?;
        if tensors.is_empty() {
            return Err(bad!("torch: no rebuilt tensor"));
        }
        let mut bag = WeightBag::new(FormatKind::Torch);
        for tensor in tensors {
            // 不同写出方对存储成员是否带归档根前缀不一致，按后缀定位（忽略任意根目录段）。
            let member = format!("{}{}", declared.member_prefix, tensor.storage_key);
            let entry = archive.entry_where(&member, |e| e.name().ends_with(&member))?;
            let record = Record::at(tensor.name, tensor.dtype, tensor.shape, tensor.offset)?;
            // 区间先按成员长度校验（不能越进相邻成员），再按绝对起点装配。
            payload(archive.data(entry)?, &record)?;
            materialize(&mut bag, record, body, entry.start())?;
        }
        Ok(bag)
    }

    fn read_lazy(
        &self,
        source: Arc<dyn LazySource>,
        _head: &[u8],
        _file_len: usize,
    ) -> Result<WeightBag> {
        let arch = ArchiveIndex::read(&LazyRange(source.clone()), limits().max_prealloc)?;
        let declared = spec(FormatKind::Torch);
        let index_name = declared.index_member.as_str();
        let index_entry = arch.entry_where(index_name, |e| e.name().ends_with(index_name))?;
        let mut pkl = vec![0u8; index_entry.len()];
        source.read_into(index_entry.start(), index_entry.len(), &mut pkl)?;
        let tensors = stackvm::rebuild(&pkl)?;
        if tensors.is_empty() {
            return Err(bad!("torch: no rebuilt tensor"));
        }
        let mut bag = WeightBag::new(FormatKind::Torch);
        let body = Body::Lazy(source);
        for tensor in tensors {
            // 不同写出方对存储成员是否带归档根前缀不一致，按后缀定位（忽略任意根目录段）。
            let member = format!("{}{}", declared.member_prefix, tensor.storage_key);
            let entry = arch.entry_where(&member, |e| e.name().ends_with(&member))?;
            let record = Record::at(tensor.name, tensor.dtype, tensor.shape, tensor.offset)?;
            let [_, end] = record.range;
            if end > entry.len() {
                return Err(bad!(
                    "torch: storage range out of member '{}'",
                    entry.name()
                ));
            }
            materialize(&mut bag, record, &body, entry.start())?;
        }
        crate::weight::ledger::check_geometry(&bag)?;
        Ok(bag)
    }

    fn inspect(
        &self,
        source: Arc<dyn LazySource>,
        _head: &[u8],
        _file_len: usize,
    ) -> Result<InspectedFile> {
        let arch = ArchiveIndex::read(&LazyRange(source.clone()), limits().max_prealloc)?;
        let declared = spec(FormatKind::Torch);
        let index_name = declared.index_member.as_str();
        let index_entry = arch.entry_where(index_name, |e| e.name().ends_with(index_name))?;
        let mut pkl = vec![0u8; index_entry.len()];
        source.read_into(index_entry.start(), index_entry.len(), &mut pkl)?;
        let tensors = stackvm::rebuild(&pkl)?;
        if tensors.is_empty() {
            return Err(bad!("torch: no rebuilt tensor"));
        }
        let mut entries = Vec::with_capacity(tensors.len());
        for tensor in tensors {
            // 扫描阶段仍核对存储成员可定位（后缀匹配兼容归档根前缀），但不出借其字节、不挂载存储。
            let member = format!("{}{}", declared.member_prefix, tensor.storage_key);
            arch.entry_where(&member, |e| e.name().ends_with(&member))?;
            entries.push(meta_of(tensor.name, tensor.dtype, tensor.shape)?);
        }
        Ok(InspectedFile {
            format: FormatKind::Torch,
            metadata: Vec::new(),
            entries,
        })
    }

    fn write(&self, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
        let planned = plan(bag)?;
        if planned.is_empty() {
            return Err(bad!("torch: empty checkpoint"));
        }
        let keys: Vec<String> = (0..planned.len()).map(|idx| idx.to_string()).collect();
        let entries: Vec<stackvm::PickleEntry<'_>> = planned
            .iter()
            .zip(&keys)
            .map(|(item, key)| stackvm::PickleEntry {
                name: item.name,
                dtype: item.dtype,
                shape: &item.shape,
                storage_key: key,
            })
            .collect();
        let index = stackvm::write(&entries)?;
        let declared = spec(FormatKind::Torch);
        let prefix = &declared.member_prefix;
        let mut members: Vec<(String, Vec<&[u8]>)> = Vec::with_capacity(planned.len() + 1);
        members.push((declared.index_member.clone(), vec![index.as_slice()]));
        for (item, key) in planned.iter().zip(&keys) {
            members.push((format!("{prefix}{key}"), vec![item.bytes]));
        }
        store_members(out, members);
        Ok(())
    }
}

// ── 自描述数组成员（numpy）────────────────────────────────────────────────────

/// 档案声明的数组成员头魔数。
fn array_magic() -> &'static [u8] {
    &spec(FormatKind::Numpy).magic
}

/// 档案声明的精度 ↔ npy typestring 后缀表；端序前缀由 [`descr_of`] / [`dtype_of`] 处理。
fn typestrings() -> &'static DTypeTable {
    &spec(FormatKind::Numpy).dtypes
}

/// 数组成员容器：`.npy` 单数组或 `.npz` 多成员。
pub(crate) struct ArrayContainer;

impl WeightCodec for ArrayContainer {
    fn kind(&self) -> FormatKind {
        FormatKind::Numpy
    }

    fn read_body(&self, body: &Body<'_>) -> Result<WeightBag> {
        let bytes = body.bytes()?;
        let mut bag = WeightBag::new(FormatKind::Numpy);
        if bytes.starts_with(array_magic()) {
            let record = parse_member(bytes)?;
            materialize(&mut bag, record.with_name("array"), body, 0)?;
            return Ok(bag);
        }
        let archive = Archive::parse(bytes, limits().max_prealloc)?;
        let suffix = &spec(FormatKind::Numpy).member_suffix;
        let mut members = 0usize;
        for entry in archive.entries() {
            let Some(stem) = entry.name().strip_suffix(suffix) else {
                continue;
            };
            members += 1;
            if members > limits().max_prealloc {
                return Err(bad!("numpy: npz member count"));
            }
            let record = parse_member(archive.data(entry)?)?;
            // 成员名去后缀、`/` 转 `.`。
            materialize(
                &mut bag,
                record.with_name(stem.replace('/', ".")),
                body,
                entry.start(),
            )?;
        }
        if members == 0 {
            return Err(bad!("numpy: npz has no .npy member"));
        }
        Ok(bag)
    }

    fn read_lazy(
        &self,
        source: Arc<dyn LazySource>,
        head: &[u8],
        _file_len: usize,
    ) -> Result<WeightBag> {
        let mut bag = WeightBag::new(FormatKind::Numpy);
        let body = Body::Lazy(source.clone());
        // 裸 `.npy`：整文件即一条成员；`.npz` 走中央目录成员表。
        if head.starts_with(array_magic()) {
            let member_len = source.len();
            let (dtype, shape, header_end) = read_member_head(&*source, 0, member_len)?;
            let record = Record::at("array", dtype, shape, header_end)?;
            if record.range[1] > member_len {
                return Err(bad!("npy: data exceeds file"));
            }
            materialize(&mut bag, record, &body, 0)?;
            crate::weight::ledger::check_geometry(&bag)?;
            return Ok(bag);
        }
        let arch = ArchiveIndex::read(&LazyRange(source.clone()), limits().max_prealloc)?;
        let suffix = &spec(FormatKind::Numpy).member_suffix;
        let mut members = 0usize;
        for entry in arch.entries() {
            let Some(stem) = entry.name().strip_suffix(suffix) else {
                continue;
            };
            members += 1;
            if members > limits().max_prealloc {
                return Err(bad!("numpy: npz member count"));
            }
            let (dtype, shape, header_end) =
                read_member_head(&*source, entry.start(), entry.len())?;
            let record = Record::at(stem.replace('/', "."), dtype, shape, header_end)?;
            if record.range[1] > entry.len() {
                return Err(bad!("numpy: member data exceeds entry '{}'", entry.name()));
            }
            materialize(&mut bag, record, &body, entry.start())?;
        }
        if members == 0 {
            return Err(bad!("numpy: npz has no .npy member"));
        }
        crate::weight::ledger::check_geometry(&bag)?;
        Ok(bag)
    }

    fn inspect(
        &self,
        source: Arc<dyn LazySource>,
        head: &[u8],
        _file_len: usize,
    ) -> Result<InspectedFile> {
        if head.starts_with(array_magic()) {
            let member_len = source.len();
            let (dtype, shape, _) = read_member_head(&*source, 0, member_len)?;
            let entries = vec![meta_of("array".into(), dtype, shape)?];
            return Ok(InspectedFile {
                format: FormatKind::Numpy,
                metadata: Vec::new(),
                entries,
            });
        }
        let arch = ArchiveIndex::read(&LazyRange(source.clone()), limits().max_prealloc)?;
        let suffix = &spec(FormatKind::Numpy).member_suffix;
        let mut entries = Vec::new();
        let mut members = 0usize;
        for entry in arch.entries() {
            let Some(stem) = entry.name().strip_suffix(suffix) else {
                continue;
            };
            members += 1;
            if members > limits().max_prealloc {
                return Err(bad!("numpy: npz member count"));
            }
            let (dtype, shape, _) = read_member_head(&*source, entry.start(), entry.len())?;
            entries.push(meta_of(stem.replace('/', "."), dtype, shape)?);
        }
        if members == 0 {
            return Err(bad!("numpy: npz has no .npy member"));
        }
        Ok(InspectedFile {
            format: FormatKind::Numpy,
            metadata: Vec::new(),
            entries,
        })
    }

    fn write(&self, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
        let planned = plan(bag)?;
        if planned.is_empty() {
            return Err(bad!("numpy: empty archive"));
        }
        let headers: Vec<Vec<u8>> = planned
            .iter()
            .map(|item| member_header(item.dtype, &item.shape, item.bytes.len()))
            .collect::<Result<_>>()?;
        if let [single] = headers.as_slice() {
            out.extend_from_slice(single);
            out.extend_from_slice(planned[0].bytes);
            return Ok(());
        }
        let suffix = &spec(FormatKind::Numpy).member_suffix;
        let members: Vec<(String, Vec<&[u8]>)> = planned
            .iter()
            .zip(&headers)
            .map(|(item, header)| {
                (
                    format!("{}{suffix}", item.name),
                    vec![header.as_slice(), item.bytes],
                )
            })
            .collect();
        store_members(out, members);
        Ok(())
    }
}

/// 元素类型 → npy typestring；布尔无端序族直接 `?1`，数值 / 浮点补小端前缀 `<`。
fn descr_of(dtype: DType) -> Result<String> {
    let suffix = typestrings().encode(dtype)?;
    Ok(if suffix.starts_with('?') {
        suffix.to_string()
    } else {
        format!("<{suffix}")
    })
}

/// npy typestring → 元素类型；`<` / `|` 接受，`>` 大端与清单外类型拒绝。
fn dtype_of(typestring: &str) -> Result<DType> {
    let rest = match typestring.bytes().next() {
        Some(b'>') => {
            return Err(bad!("unsupported: npy big-endian '{typestring}'"));
        }
        Some(b'<' | b'|') => &typestring[1..],
        Some(_) => typestring,
        None => return Err(bad!("npy: empty descr")),
    };
    typestrings().decode(rest)
}

/// 装配单个 `.npy` 成员：v1.0 头字典按 64 字节边界空格补齐并以换行收尾。
fn member_header(dtype: DType, shape: &[usize], data_len: usize) -> Result<Vec<u8>> {
    check_rank(shape.len())?;
    let expected = byte_extent(dtype, shape)?;
    if data_len != expected {
        return Err(bad!("npy: data length {data_len} != {expected}"));
    }
    let dims = shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let mut header = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': ({dims}), }}",
        descr_of(dtype)?
    );
    // 头字典补空格到 64B 对齐（含尾换行），一次算出补白量。
    header.push_str(&" ".repeat((64 - (11 + header.len()) % 64) % 64));
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len());
    out.extend_from_slice(array_magic());
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    Ok(out)
}

/// 解析单个 `.npy` 成员：`[magic][major u8][minor u8][头长 u16|u32][头字典][原始数据]`。
/// 版本、字段、元素类型与数据段长度全部校验；返回未命名记录与成员字节借用。
fn parse_member(bytes: &[u8]) -> Result<Record> {
    let (dtype, shape, header_end) = parse_member_head(bytes)?;
    let record = Record::at("", dtype, shape, header_end)?;
    if bytes.get(record.range[0]..record.range[1]).is_none() {
        return Err(bad!(
            "npy: data length {} != {}",
            bytes.len() - header_end,
            record.range[1] - header_end
        ));
    }
    Ok(record)
}

/// 只解析成员头：精度、形状与数据段起点（`header_end`）；不校验数据段长度，长度校验由调用回路按载体口径完成。
fn parse_member_head(bytes: &[u8]) -> Result<(DType, Vec<usize>, usize)> {
    let head = bytes
        .get(0..8)
        .ok_or_else(|| bad!("npy: magic truncated"))?;
    if !head.starts_with(array_magic()) {
        return Err(bad!("npy: magic mismatch"));
    }
    let (header_start, header_len) = match head[6] {
        1 => (10usize, usize::from(le_u16(bytes, 8, "npy u16")?)),
        2 | 3 => (
            12usize,
            usize::try_from(le_u32(bytes, 8, "npy u32")?)
                .map_err(|_| bad!("npy: header length"))?,
        ),
        major => {
            return Err(bad!("unsupported: npy version {major}"));
        }
    };
    let header_end = header_start
        .checked_add(header_len)
        .ok_or_else(|| bad!("npy: header overflow"))?;
    let header = std::str::from_utf8(
        bytes
            .get(header_start..header_end)
            .ok_or_else(|| bad!("npy: header truncated"))?,
    )
    .map_err(|_| bad!("npy: header not utf-8"))?;

    let (dtype, shape) = header_fields(header)?;
    Ok((dtype, shape, header_end))
}

/// 从区间源读入一条 npy 成员头：先探 16 字节定头长，再读整头到缓冲解析；返回精度、形状、成员内数据起点。
fn read_member_head(
    source: &dyn LazySource,
    base: usize,
    member_len: usize,
) -> Result<(DType, Vec<usize>, usize)> {
    let probe_len = 16.min(member_len);
    let mut probe = vec![0u8; probe_len];
    source.read_into(base, probe_len, &mut probe)?;
    let head = probe
        .get(0..8)
        .ok_or_else(|| bad!("npy: magic truncated"))?;
    if !head.starts_with(array_magic()) {
        return Err(bad!("npy: magic mismatch"));
    }
    let (header_start, header_len) = match head[6] {
        1 => (10usize, usize::from(le_u16(&probe, 8, "npy u16")?)),
        2 | 3 => (
            12usize,
            usize::try_from(le_u32(&probe, 8, "npy u32")?)
                .map_err(|_| bad!("npy: header length"))?,
        ),
        major => {
            return Err(bad!("unsupported: npy version {major}"));
        }
    };
    let header_end = header_start
        .checked_add(header_len)
        .ok_or_else(|| bad!("npy: header overflow"))?;
    if header_end > member_len {
        return Err(bad!("npy: header exceeds member"));
    }
    let mut header_buf = vec![0u8; header_end];
    source.read_into(base, header_end, &mut header_buf)?;
    parse_member_head(&header_buf)
}

/// npy 头字典 → JSON：Python 字面量（单引号 / 元组 / 尾逗号 / True / False）规范化后 复用仓内 JSON 解析器，不再自写字段扫描与引号配对。
fn header_json(header: &str) -> Result<Json> {
    let mut text = String::with_capacity(header.len());
    let mut pending_comma = false;
    for ch in header.trim().chars() {
        if pending_comma && !ch.is_whitespace() {
            if !matches!(ch, '}' | ']') {
                text.push(',');
            }
            pending_comma = false;
        }
        match ch {
            '\'' => text.push('"'),
            '(' => text.push('['),
            ')' => text.push(']'),
            ',' => pending_comma = true,
            _ => text.push(ch),
        }
    }
    let text = text.replace("True", "true").replace("False", "false");
    parse(&text).map_err(|_| bad!("npy: header dict malformed"))
}

/// 头字典 → `(精度, 形状)`：字段缺失 / 类型不符 / 秩超限均归格式错误。
fn header_fields(header: &str) -> Result<(DType, Vec<usize>)> {
    let dict = header_json(header)?;
    let missing = |key: &str| bad!("npy: field '{key}' missing");
    match dict.get("fortran_order") {
        Some(Json::Bool(false)) => {}
        Some(Json::Bool(true)) => {
            return Err(bad!("unsupported: npy Fortran order"));
        }
        _ => return Err(missing("fortran_order")),
    }
    let shape: Vec<usize> = dict
        .get("shape")
        .and_then(Json::as_arr)
        .ok_or_else(|| missing("shape"))?
        .iter()
        .map(Json::as_usize)
        .collect::<Option<_>>()
        .ok_or_else(|| missing("shape"))?;
    check_rank(shape.len())?;
    let dtype = dtype_of(
        dict.get("descr")
            .and_then(Json::as_str)
            .ok_or_else(|| missing("descr"))?,
    )?;
    Ok((dtype, shape))
}

// ── 受限 pickle 栈机（索引成员解释 / 装配）────────────────────────────────────

mod stackvm {
    //! 受限 pickle 栈机：解释 torch 检查点的 `data.pkl` 索引成员，只重建 `_rebuild_tensor_v2` 张量与 `OrderedDict`
    //! 容器；opcode 表即能力清单，未知 opcode / 可调用对象 / 存储类显式拒绝， 不执行任意代码、不猜结果。写出按同一受限线序装配索引成员。
    //!
    //! 结构损坏 / 越界 / 栈下溢归 [`FrameError::Format`]；能力清单外的 opcode 与全局归 `unsupported:` 前缀的
    //! [`FrameError::Format`]，存储类经精度对照表归格式标签错误。 本模块只懂 pickle 流，不懂容器几何：成员定位由
    //! [`crate::format::container`] 承担。

    use super::bad;
    use crate::dtype::DType;
    use crate::format::wire::{check_rank, shape_product, Cursor, DTypeTable};
    use crate::std::error::{FrameError, Result};

    /// 栈上中间值：容器、全局句柄、持久化存储与重建占位。
    #[derive(Clone)]
    enum Value {
        Str(String),
        Int(i64),
        Scalar,
        Tuple(Vec<Value>),
        List(Vec<Value>),
        Dict(Vec<(Value, Value)>),
        Global {
            module: String,
            name: String,
        },
        Storage {
            key: String,
            dtype: DType,
        },
        /// 携带对应重建条目下标；memo 复用时据此克隆共享存储视图。
        Tensor(usize),
        Marker,
    }

    /// 一条重建出的张量描述：名字、元素类型、形状、存储键与存储内字节区间。
    #[derive(Clone, Debug)]
    pub(crate) struct Rebuilt {
        pub(crate) name: String,
        pub(crate) dtype: DType,
        pub(crate) shape: Vec<usize>,
        pub(crate) storage_key: String,
        /// 存储成员内的元素偏移；字节长度由精度与形状推出。
        pub(crate) offset: usize,
    }

    /// 写出侧一条张量描述（借用计划项）：名字、元素类型、形状与存储键。
    pub(crate) struct PickleEntry<'a> {
        pub(crate) name: &'a str,
        pub(crate) dtype: DType,
        pub(crate) shape: &'a [usize],
        pub(crate) storage_key: &'a str,
    }

    /// 档案声明的 storage 类名 ↔ 精度表；清单外精度两侧均显式拒绝。
    fn storage_classes() -> &'static DTypeTable {
        &crate::format::spec(crate::weight::FormatKind::Torch).dtypes
    }

    /// 跑完一条 pickle 流，返回重建出的张量描述。
    pub(crate) fn rebuild(pkl: &[u8]) -> Result<Vec<Rebuilt>> {
        Vm::run(pkl)
    }

    struct Vm<'a> {
        stack: Vec<Value>,
        memo: Vec<Value>,
        cursor: Cursor<'a>,
        rebuilt: Vec<Rebuilt>,
    }

    type Handler = fn(&mut Vm<'_>, u8) -> Result<()>;

    /// opcode → 处理器；未列出的码位即能力清单外，分派时归 `unsupported`。 `N`（None）与容器空壳只入栈占位；`POP` / `POP_MARK`
    /// 按语义丢弃栈顶。
    fn handler(op: u8) -> Option<Handler> {
        Some(match op {
            b'\x80' | b'\x95' | b'G' => opaque,
            b'(' | b'}' | b']' => placeholder,
            b')' | b'N' | b'\x88' | b'\x89' => placeholder,
            b'\x81' => newobj,
            b'X' | b'\x8c' => string,
            b'c' | b'\x93' => global,
            b'K' | b'M' | b'J' | b'\x8a' | b'\x8b' => integer,
            b't' | b'\x85' | b'\x86' | b'\x87' => tuple,
            b'q' | b'r' | b'\x94' | b'h' | b'j' => memo_op,
            b'Q' => persistent_load,
            b'R' => reduce,
            b'u' | b's' => set_item,
            b'a' | b'e' => append,
            b'b' => discard,
            _ => return None,
        })
    }

    impl<'a> Vm<'a> {
        fn run(pkl: &'a [u8]) -> Result<Vec<Rebuilt>> {
            let mut vm = Vm {
                stack: Vec::new(),
                memo: Vec::new(),
                cursor: Cursor::le(pkl, "pickle"),
                rebuilt: Vec::new(),
            };
            vm.execute()?;
            Ok(vm.rebuilt)
        }

        fn execute(&mut self) -> Result<()> {
            loop {
                let op = self.cursor.u8()?;
                if op == b'.' {
                    return Ok(());
                }
                self.dispatch(op)?;
            }
        }

        fn dispatch(&mut self, op: u8) -> Result<()> {
            let handler =
                handler(op).ok_or_else(|| bad!("unsupported: pickle opcode 0x{op:02X}"))?;
            handler(self, op)
        }

        fn pops(&mut self, n: usize) -> Result<Vec<Value>> {
            let at = self
                .stack
                .len()
                .checked_sub(n)
                .ok_or_else(|| bad!("pickle: stack underflow"))?;
            Ok(self.stack.split_off(at))
        }

        fn pop(&mut self) -> Result<Value> {
            self.stack
                .pop()
                .ok_or_else(|| bad!("pickle: stack underflow"))
        }

        fn pop_until_marker(&mut self) -> Result<Vec<Value>> {
            let mut items = Vec::new();
            loop {
                match self.pop()? {
                    Value::Marker => {
                        items.reverse();
                        return Ok(items);
                    }
                    other => items.push(other),
                }
            }
        }

        /// 条目名回写：占位名直接命名；memo 复用的共享视图（已占用为另一名字）克隆一条并挂新名。
        fn attach_name(&mut self, name: &str, idx: usize) {
            let Some(source) = self.rebuilt.get(idx) else {
                return;
            };
            if source.name == name {
                return;
            }
            let placeholder = source.name.is_empty() || source.name.parse::<usize>().is_ok();
            if placeholder {
                self.rebuilt[idx].name = name.to_string();
            } else {
                let mut cloned = source.clone();
                cloned.name = name.to_string();
                self.rebuilt.push(cloned);
            }
        }

        fn store_memo(&mut self, idx: usize) -> Result<()> {
            let value = self
                .stack
                .last()
                .ok_or_else(|| bad!("pickle: memo empty"))?
                .clone();
            if idx > self.cursor.len() {
                return Err(bad!("pickle: memo index {idx}"));
            }
            if idx >= self.memo.len() {
                self.memo.resize(idx + 1, Value::Scalar);
            }
            self.memo[idx] = value;
            Ok(())
        }

        fn recall_memo(&mut self, idx: usize) -> Result<()> {
            let value = self
                .memo
                .get(idx)
                .ok_or_else(|| bad!("pickle: memo missing"))?
                .clone();
            self.stack.push(value);
            Ok(())
        }

        fn rebuild_tensor(&mut self, args: Value) -> Result<()> {
            let items = as_tuple(args)?;
            let mut tensor = rebuilt_of(&items)?;
            tensor.name = self.tensor_name();
            let idx = self.rebuilt.len();
            self.rebuilt.push(tensor);
            self.stack.push(Value::Tensor(idx));
            Ok(())
        }

        fn tensor_name(&self) -> String {
            self.stack
                .iter()
                .rev()
                .find_map(|v| match v {
                    Value::Str(name) => Some(name.clone()),
                    _ => None,
                })
                .unwrap_or_else(|| self.rebuilt.len().to_string())
        }
    }

    fn opaque(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let width = match op {
            b'\x80' => 1,
            b'\x95' | b'G' => 8,
            _ => 0,
        };
        vm.cursor.take(width)?;
        if op == b'G' {
            vm.stack.push(Value::Scalar);
        }
        Ok(())
    }

    fn newobj(vm: &mut Vm<'_>, _op: u8) -> Result<()> {
        vm.pop()?;
        vm.pop()?;
        Err(FrameError::Format(
            "unsupported: pickle newobj class".into(),
        ))
    }

    fn placeholder(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let value = match op {
            b'}' => Value::Dict(Vec::new()),
            b']' => Value::List(Vec::new()),
            b'(' => Value::Marker,
            b')' => Value::Tuple(Vec::new()),
            _ => Value::Scalar,
        };
        vm.stack.push(value);
        Ok(())
    }

    fn string(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let len = usize::try_from(vm.cursor.int(if op == b'X' { 4 } else { 1 }, false)?)
            .map_err(|_| bad!("pickle: string length overflow"))?;
        let text = vm.cursor.text(len)?;
        vm.stack.push(Value::Str(text));
        Ok(())
    }

    fn global(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let (module, name) = match op {
            b'c' => {
                let module = vm.cursor.line()?;
                let name = vm.cursor.line()?;
                (module, name)
            }
            _ => {
                let name = into_str(&vm.pop()?)?;
                let module = into_str(&vm.pop()?)?;
                (module, name)
            }
        };
        vm.stack.push(Value::Global { module, name });
        Ok(())
    }

    /// 定宽整数：`K` / `M` / `J` 为 1 / 2 / 4 字节（仅 `J` 有符号），`\x8a` / `\x8b` 带长度前缀。
    fn integer(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let (width, signed) = match op {
            b'K' => (1, false),
            b'M' => (2, false),
            b'J' => (4, true),
            b'\x8a' | b'\x8b' => {
                let size = if op == b'\x8b' { 4 } else { 1 };
                let width = usize::try_from(vm.cursor.int(size, false)?)
                    .map_err(|_| bad!("pickle: integer length"))?;
                (width, true)
            }
            _ => (1, false),
        };
        vm.stack.push(Value::Int(vm.cursor.int(width, signed)?));
        Ok(())
    }

    fn tuple(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let items = match op {
            b't' => vm.pop_until_marker()?,
            _ => vm.pops(usize::from(op - 0x84))?,
        };
        vm.stack.push(Value::Tuple(items));
        Ok(())
    }

    fn discard(vm: &mut Vm<'_>, _op: u8) -> Result<()> {
        vm.pop().map(drop)
    }

    fn memo_op(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let idx =
            match op {
                b'q' | b'h' => usize::try_from(vm.cursor.int(1, false)?)
                    .map_err(|_| bad!("pickle: memo index"))?,
                b'r' | b'j' => usize::try_from(vm.cursor.int(4, false)?)
                    .map_err(|_| bad!("pickle: memo index"))?,
                _ => vm.memo.len(),
            };
        if matches!(op, b'h' | b'j') {
            vm.recall_memo(idx)
        } else {
            vm.store_memo(idx)
        }
    }

    fn persistent_load(vm: &mut Vm<'_>, _op: u8) -> Result<()> {
        let items = as_tuple(vm.pop()?)?;
        let (key, dtype) = storage_handle(&items)?;
        vm.stack.push(Value::Storage { key, dtype });
        Ok(())
    }

    fn reduce(vm: &mut Vm<'_>, _op: u8) -> Result<()> {
        /// 分派全局 callable：重建张量 / 构造空 OrderedDict，其余全局显式拒绝。
        fn call(vm: &mut Vm<'_>, args: Value, global: Value) -> Result<()> {
            let Value::Global { module, name } = global else {
                return Err(bad!("pickle: reduce not a global"));
            };
            match (module.as_str(), name.as_str()) {
                ("torch._utils", "_rebuild_tensor_v2") => vm.rebuild_tensor(args),
                ("collections", "OrderedDict") => {
                    vm.stack.push(Value::Dict(Vec::new()));
                    Ok(())
                }
                (module, name) => Err(bad!("unsupported: pickle global {module}.{name}")),
            }
        }

        let mark = vm.stack.iter().rposition(|v| matches!(v, Value::Marker));
        let global_under = mark
            .and_then(|at| at.checked_sub(1))
            .map(|i| &vm.stack[i])
            .is_some_and(|v| matches!(v, Value::Global { .. }));
        match mark {
            // 参数裸压到最近 MARK，callable 为 MARK 之下紧邻全局；MARK 保留供后续 TUPLE 闭合。
            Some(at) if global_under => {
                let args = Value::Tuple(vm.stack.split_off(at + 1));
                let global = vm.stack.remove(at - 1);
                call(vm, args, global)
            }
            // 二次条目包装：无全局 callable，args 原样回栈，保留 MARK 供批量 SETITEMS。
            Some(_) => {
                let args = vm.pop()?;
                vm.stack.push(args);
                Ok(())
            }
            // 无 MARK：栈顶为已打包参数元组，其下为全局 callable；非全局则为条目包装，原样回栈。
            None => {
                let args = vm.pop()?;
                let callable = vm.pop()?;
                match callable {
                    Value::Global { .. } => call(vm, args, callable),
                    other => {
                        vm.stack.push(other);
                        vm.stack.push(args);
                        Ok(())
                    }
                }
            }
        }
    }

    fn set_item(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let pairs = if op == b's' {
            let value = vm.pop()?;
            vec![(vm.pop()?, value)]
        } else {
            let items = vm.pop_until_marker()?;
            // 批量条目可为逐条 `(key, value)` 二元组，也可为交替压栈的键值对，两种形态都接受。
            if items
                .iter()
                .all(|item| matches!(item, Value::Tuple(pair) if pair.len() == 2))
            {
                items
                    .into_iter()
                    .map(|item| {
                        let Value::Tuple(pair) = item else {
                            unreachable!("guarded above")
                        };
                        (pair[0].clone(), pair[1].clone())
                    })
                    .collect()
            } else {
                if !items.len().is_multiple_of(2) {
                    return Err(bad!("pickle: setitems odd count"));
                }
                items
                    .chunks(2)
                    .map(|pair| (pair[0].clone(), pair[1].clone()))
                    .collect()
            }
        };
        for (key, value) in &pairs {
            let tensor_idx = match value {
                Value::Tensor(idx) => Some(*idx),
                Value::Tuple(fields) => fields.iter().find_map(|v| match v {
                    Value::Tensor(idx) => Some(*idx),
                    _ => None,
                }),
                _ => None,
            };
            if let (Value::Str(name), Some(idx)) = (key, tensor_idx) {
                vm.attach_name(name, idx);
            }
        }
        match vm.stack.last_mut() {
            Some(Value::Dict(entries)) => {
                entries.extend(pairs);
                Ok(())
            }
            _ => Err(bad!("pickle: setitem on non-dict")),
        }
    }

    fn append(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let items = if op == b'a' {
            vec![vm.pop()?]
        } else {
            vm.pop_until_marker()?
        };
        match vm.stack.last_mut() {
            Some(Value::List(list)) => {
                list.extend(items);
                Ok(())
            }
            _ => Err(bad!("pickle: append on non-list")),
        }
    }

    fn as_tuple(value: Value) -> Result<Vec<Value>> {
        match value {
            Value::Tuple(items) => Ok(items),
            _ => Err(bad!("pickle: tuple expected")),
        }
    }

    fn into_str(value: &Value) -> Result<String> {
        match value {
            Value::Str(text) => Ok(text.clone()),
            _ => Err(bad!("pickle: string expected")),
        }
    }

    fn storage_handle(items: &[Value]) -> Result<(String, DType)> {
        let Some(Value::Str(tag)) = items.first() else {
            return Err(bad!("pickle: persistent id empty"));
        };
        if tag != "storage" {
            return Err(bad!("unsupported: pickle persistent tag {tag}"));
        }
        let Some(Value::Global { name: class, .. }) = items.get(1) else {
            return Err(bad!("pickle: storage class missing"));
        };
        let dtype = storage_classes()
            .dtype(class.as_str())
            .ok_or_else(|| bad!("unsupported: pickle storage dtype {class}"))?;
        let key = into_str(field(items, 2, "persistent key")?)?;
        Ok((key, dtype))
    }

    fn rebuilt_of(items: &[Value]) -> Result<Rebuilt> {
        let (key, dtype, wide) = head(items)?;
        let offset = usize::try_from(wide)
            .ok()
            .and_then(|n| n.checked_mul(dtype.scalar_bytes().max(1)))
            .ok_or_else(|| bad!("pickle: offset overflow"))?;
        let shape = layout(items)?;
        check_rank(shape.len())?;
        Ok(Rebuilt {
            name: String::new(),
            dtype,
            shape,
            storage_key: key.clone(),
            offset,
        })
    }

    fn head(items: &[Value]) -> Result<(&String, DType, i64)> {
        let Some(Value::Storage { key, dtype }) = items.first() else {
            return Err(bad!("pickle: rebuild storage missing"));
        };
        let Some(Value::Int(wide)) = items.get(1) else {
            return Err(bad!("pickle: rebuild offset missing"));
        };
        Ok((key, *dtype, *wide))
    }

    fn layout(items: &[Value]) -> Result<Vec<usize>> {
        let dims = |idx: usize, what: &str| {
            tuple_at(items, idx, what)?
                .iter()
                .map(dim)
                .collect::<Result<Vec<_>>>()
        };
        let shape = dims(2, "shape")?;
        if dims(3, "stride")? != strides(&shape)? {
            return Err(FrameError::Format(
                "unsupported: pickle non-contiguous stride".into(),
            ));
        }
        shape_product(&shape)?;
        Ok(shape)
    }

    fn field<'v>(items: &'v [Value], idx: usize, missing: &str) -> Result<&'v Value> {
        items
            .get(idx)
            .ok_or_else(|| bad!("pickle: {missing} missing"))
    }

    fn tuple_at<'v>(items: &'v [Value], idx: usize, what: &str) -> Result<&'v [Value]> {
        match field(items, idx, what)? {
            Value::Tuple(fields) => Ok(fields),
            _ => Err(bad!("pickle: {what} not tuple")),
        }
    }

    fn dim(value: &Value) -> Result<usize> {
        match value {
            Value::Int(wide) => usize::try_from(*wide).map_err(|_| bad!("pickle: dim negative")),
            _ => Err(bad!("pickle: dim not integer")),
        }
    }

    // ── 写出 ──────────────────────────────────────────────────────────────────

    /// 序列化协议 2 pickle：`OrderedDict` 条目经 `_rebuild_tensor_v2` 重建；线序与读取栈机 能力清单对齐，不发出清单外 opcode / 全局。
    pub(crate) fn write(entries: &[PickleEntry<'_>]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        out.push(0x80);
        out.push(2);
        // OrderedDict()：全局 + 空参数元组 + REDUCE。
        emit_global(&mut out, "collections", "OrderedDict");
        out.push(b'(');
        out.push(b't');
        out.push(b'R');

        for entry in entries {
            let class = storage_classes().encode(entry.dtype)?;
            emit_str(&mut out, entry.name);
            emit_global(&mut out, "torch._utils", "_rebuild_tensor_v2");
            out.push(b'('); // 参数元组起点
                            // persistent id 元组：("storage", <StorageClass>, <key>)，由 BINPERSID 消费。
            out.push(b'(');
            emit_str(&mut out, "storage");
            emit_global(&mut out, "torch", class);
            emit_str(&mut out, entry.storage_key);
            out.push(b't');
            out.push(b'Q');
            // 存储内偏移 0。
            out.push(b'K');
            out.push(0);
            emit_tuple_usize(&mut out, entry.shape);
            emit_tuple_usize(&mut out, &strides(entry.shape)?);
            out.push(b'N'); // requires_grad = None
            out.push(b'N'); // backward_hooks = None
            out.push(b't'); // 参数元组闭合
            out.push(b'R');
            out.push(b's'); // SETITEM
        }
        out.push(b'.');
        Ok(out)
    }

    /// C 序连续步长：末维 1，向前累乘形状（读侧连续性判定与写侧步长共用）。
    fn strides(shape: &[usize]) -> Result<Vec<usize>> {
        let mut strides = vec![1usize; shape.len()];
        let mut acc = 1usize;
        for (slot, dim) in shape.iter().enumerate().rev() {
            strides[slot] = acc;
            acc = acc
                .checked_mul(*dim)
                .ok_or_else(|| bad!("pickle: shape product overflow"))?;
        }
        Ok(strides)
    }

    fn emit_global(out: &mut Vec<u8>, module: &str, name: &str) {
        out.push(b'c');
        out.extend_from_slice(module.as_bytes());
        out.push(b'\n');
        out.extend_from_slice(name.as_bytes());
        out.push(b'\n');
    }

    fn emit_str(out: &mut Vec<u8>, text: &str) {
        out.push(b'\x8c');
        out.push(text.len() as u8);
        out.extend_from_slice(text.as_bytes());
    }

    fn emit_tuple_usize(out: &mut Vec<u8>, values: &[usize]) {
        out.push(b'(');
        for &value in values {
            out.push(b'J');
            out.extend_from_slice(&(value as i32).to_le_bytes());
        }
        out.push(b't');
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 独立档案构造（用例夹具）：复用生产侧 [`store_members`] 装配路径。
    fn stored(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let members: Vec<(String, Vec<&[u8]>)> = entries
            .iter()
            .map(|(name, data)| (name.to_string(), vec![*data]))
            .collect();
        let mut out = Vec::new();
        store_members(&mut out, members);
        out
    }
    use crate::test::{fixture_f32, read_f32};
    use crate::weight::WeightEntry;

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn value(bag: &WeightBag, name: &str) -> Vec<f32> {
        read_f32(&bag.get(name).expect("entry").tensor)
    }

    fn host_bytes(bag: &WeightBag, name: &str) -> Vec<u8> {
        bag.get(name)
            .expect("entry")
            .tensor
            .storage()
            .host_bytes()
            .expect("host bytes")
            .to_vec()
    }

    fn roundtrip(codec: &dyn WeightCodec, bag: &WeightBag) -> WeightBag {
        let mut out = Vec::new();
        codec.write(bag, &mut out).expect("write");
        codec.read(&out).expect("read")
    }

    // ── 索引成员 + 存储成员 ──

    fn bag_of(kind: FormatKind, entries: &[(&str, &[f32])]) -> WeightBag {
        let mut bag = WeightBag::new(kind);
        for (name, values) in entries {
            bag.insert(
                *name,
                WeightEntry::new(fixture_f32(&[values.len()], values)),
            )
            .expect("valid name");
        }
        bag
    }

    crate::rstest!(torch_roundtrip_single_and_multi, [] {
        let back = roundtrip(&PickleContainer, &bag_of(FormatKind::Torch, &[("w", &[1.0, 2.0])]));
        assert_eq!(value(&back, "w"), vec![1.0, 2.0]);

        let back = roundtrip(&PickleContainer, &bag_of(
            FormatKind::Torch,
            &[("a", &[3.0, 4.0]), ("b", &[5.0])],
        ));
        assert_eq!(back.entry_count(), 2);
        assert_eq!(value(&back, "a"), vec![3.0, 4.0]);
        assert_eq!(value(&back, "b"), vec![5.0]);
        assert_eq!(PickleContainer.kind(), FormatKind::Torch);
    });

    crate::rstest!(torch_bool_roundtrip_and_empty_rejected, [] {
        let storage = crate::storage::Storage::from_host(
            vec![1u8, 0, 1],
            DType::Bool,
            crate::device::DeviceId::cpu(),
        );
        let view = crate::tensor::TensorView::contiguous(
            storage,
            crate::shape::Shape::new(&[3]),
        )
        .expect("view");
        let mut bag = WeightBag::new(FormatKind::Torch);
        bag.insert("flag", WeightEntry::new(view)).expect("insert");
        assert_eq!(host_bytes(&roundtrip(&PickleContainer, &bag), "flag"), &[1u8, 0, 1]);

        let mut out = Vec::new();
        assert!(PickleContainer
            .write(&WeightBag::new(FormatKind::Torch), &mut out)
            .is_err());
    });

    crate::rstest!(torch_reads_hand_built_index_member_with_root_prefix, [] {
        // data.pkl: 协议 2 OrderedDict（含 memo 操作），键 `w` 指向 storage 0 的 2 元素 F32 段；
        // 成员带归档根前缀。
        let pkl = torch_pkl("w", 0, &[2]);
        let archive = stored(&[("/data.pkl", &pkl), ("/data/0", &f32_bytes(&[1.0, 2.0]))]);
        let bag = PickleContainer.read(&archive).expect("torch read");
        assert_eq!(bag.entry_count(), 1);
        assert_eq!(value(&bag, "w"), vec![1.0, 2.0]);

        let archive = stored(&[("data.pkl", &torch_pkl("w", 0, &[4])), ("data/0", &[0u8; 4])]);
        assert!(PickleContainer.read(&archive).is_err(), "存储成员截断");
    });

    /// 复刻真实上游 checkpoint 的裸参数线序：参数压到 MARK 后由 REDUCE 收集、`NEWFALSE` 占位、
    /// 二次 REDUCE 包装条目、批量 `SETITEMS` 收口；第二条经 memo 复用共享存储视图（tie embedding）。
    fn real_style_pkl() -> Vec<u8> {
        fn global(out: &mut Vec<u8>, module: &[u8], name: &[u8]) {
            out.push(b'c');
            out.extend_from_slice(module);
            out.push(b'\n');
            out.extend_from_slice(name);
            out.push(b'\n');
        }
        fn short_str(out: &mut Vec<u8>, text: &str) {
            out.push(b'\x8c');
            out.push(text.len() as u8);
            out.extend_from_slice(text.as_bytes());
        }
        fn int(out: &mut Vec<u8>, value: usize) {
            out.push(b'J');
            out.extend_from_slice(&(value as i32).to_le_bytes());
        }

        let mut out = vec![0x80, 2];
        // OrderedDict()：全局 + 空元组 + REDUCE，memo 0 存全局、memo 1 存字典实例。
        global(&mut out, b"collections", b"OrderedDict");
        out.extend_from_slice(b"q\x00)Rq\x01(");
        // 条目 `a`：裸参数到 MARK，NEWFALSE 占位，二次 reduce 包装后入 memo 4。
        short_str(&mut out, "a");
        out.extend_from_slice(b"q\x02");
        global(&mut out, b"torch._utils", b"_rebuild_tensor_v2");
        out.extend_from_slice(b"q\x03(");
        out.push(b'(');
        short_str(&mut out, "storage");
        global(&mut out, b"torch", b"FloatStorage");
        short_str(&mut out, "0");
        short_str(&mut out, "cpu");
        int(&mut out, 8);
        out.extend_from_slice(b"tQ");
        out.push(b'K');
        out.push(0); // 偏移 0
        int(&mut out, 2);
        out.push(b'\x85'); // shape [2]
        int(&mut out, 1);
        out.push(b'\x85'); // stride [1]
        out.extend_from_slice(b"\x89h\x00)RtRq\x04");
        // 条目 `b`：memo 4 复用 `a` 的共享视图。
        short_str(&mut out, "b");
        out.extend_from_slice(b"h\x04u.");
        out
    }

    crate::rstest!(torch_reads_real_style_bare_reduce_and_tie_reuse, [] {
        let rebuilt = super::stackvm::rebuild(&real_style_pkl()).expect("rebuild index");
        assert_eq!(rebuilt.len(), 2, "独立条目 + memo 复用视图");
        let a = &rebuilt[0];
        assert_eq!(a.name, "a");
        assert_eq!(a.shape, &[2]);
        assert_eq!(a.storage_key, "0");
        assert_eq!(a.dtype, DType::F32);
        let b = &rebuilt[1];
        assert_eq!(b.name, "b");
        assert_eq!(b.shape, &[2]);
        assert_eq!(b.storage_key, "0", "tie 复用同一存储成员");
    });

    /// 手构协议 2 pickle（与写出线序不同：带 memo 操作），验证读取侧能力清单： OrderedDict { key: rebuild_tensor_v2(storage(id,
    /// FloatStorage), 0, shape, strides) }。
    fn torch_pkl(key: &str, storage: u32, shape: &[usize]) -> Vec<u8> {
        fn global(out: &mut Vec<u8>, module: &[u8], name: &[u8]) {
            out.push(b'c');
            out.extend_from_slice(module);
            out.push(b'\n');
            out.extend_from_slice(name);
            out.push(b'\n');
        }
        fn short_str(out: &mut Vec<u8>, text: &str) {
            out.push(b'\x8c');
            out.push(text.len() as u8);
            out.extend_from_slice(text.as_bytes());
        }
        fn int(out: &mut Vec<u8>, value: usize) {
            out.push(b'J');
            out.extend_from_slice(&(value as i32).to_le_bytes());
        }

        let mut out = vec![0x80, 2];
        global(&mut out, b"collections", b"OrderedDict");
        out.extend_from_slice(b"(tRq\x00"); // OrderedDict() + memo 0
        short_str(&mut out, key);
        out.extend_from_slice(b"q\x01"); // memo 键
        global(&mut out, b"torch._utils", b"_rebuild_tensor_v2");
        out.extend_from_slice(b"q\x02("); // memo 全局；参数元组起点
        out.push(b'('); // persistent id 元组起点
        short_str(&mut out, "storage");
        global(&mut out, b"torch", b"FloatStorage");
        short_str(&mut out, &storage.to_string());
        out.extend_from_slice(b"tQK\x00("); // 闭元组、BINPERSID、偏移 0、形状起点
        for dim in shape {
            int(&mut out, *dim);
        }
        out.extend_from_slice(b"t(");
        // C 序连续步长：末维 1，向前累乘形状。
        let mut strides = vec![1usize; shape.len()];
        for slot in (0..shape.len().saturating_sub(1)).rev() {
            strides[slot] = strides[slot + 1] * shape[slot + 1];
        }
        for step in strides {
            int(&mut out, step);
        }
        out.extend_from_slice(b"tNNtRs.");
        out
    }

    // ── 自描述数组成员 ──

    fn npy_file(descr: &str, shape: &[usize], data: &[u8]) -> Vec<u8> {
        let header = format!(
            "{{'descr': '{descr}', 'fortran_order': False, 'shape': ({}), }}",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        );
        let mut out = array_magic().to_vec();
        out.extend_from_slice(&[1, 0]);
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        out
    }

    crate::rstest!(npy_single_roundtrip_and_rejections, [] {
        let back = ArrayContainer
            .read(&npy_file("<f4", &[2], &f32_bytes(&[1.0, 2.0])))
            .expect("npy read");
        assert_eq!(value(&back, "array"), vec![1.0, 2.0]);

        let back = roundtrip(&ArrayContainer, &bag_of(FormatKind::Numpy, &[("array", &[1.0, 2.0])]));
        assert_eq!(value(&back, "array"), vec![1.0, 2.0]);
        assert!(ArrayContainer
            .read(&npy_file("<f4", &[3], &[0u8; 8]))
            .is_err(), "数据段短于形状");
        assert!(ArrayContainer
            .read(&npy_file(">f4", &[2], &[0, 0, 0, 1, 0, 0, 0, 2]))
            .is_err(), "大端");
        let fortran = b"{'descr': '<f4', 'fortran_order': True, 'shape': (2,), }";
        let mut bytes = array_magic().to_vec();
        bytes.extend_from_slice(&[1, 0]);
        bytes.extend_from_slice(&(fortran.len() as u16).to_le_bytes());
        bytes.extend_from_slice(fortran);
        assert!(ArrayContainer.read(&bytes).is_err(), "Fortran 序");
    });

    crate::rstest!(npy_bool_roundtrip, [] {
        let storage = crate::storage::Storage::from_host(
            vec![1u8, 0, 1],
            DType::Bool,
            crate::device::DeviceId::cpu(),
        );
        let view = crate::tensor::TensorView::contiguous(
            storage,
            crate::shape::Shape::new(&[3]),
        )
        .expect("view");
        let mut bag = WeightBag::new(FormatKind::Numpy);
        bag.insert("array", WeightEntry::new(view)).expect("insert");
        let mut out = Vec::new();
        ArrayContainer.write(&bag, &mut out).expect("npy write");
        assert!(out.starts_with(array_magic()), "单条目落 .npy 而非 ZIP");
        assert_eq!(host_bytes(&ArrayContainer.read(&out).expect("read"), "array"), &[1u8, 0, 1]);
    });

    crate::rstest!(npy_descr_roundtrip, [] {
        for (dtype, suffix) in typestrings().iter() {
            let descr = descr_of(*dtype).expect("mapped dtype");
            assert_eq!(descr, if suffix.starts_with('?') { suffix.to_string() } else { format!("<{suffix}") });
            assert_eq!(dtype_of(&descr).expect("descr roundtrip"), *dtype);
            assert_eq!(dtype_of(&format!("|{suffix}")).expect("descr roundtrip"), *dtype);
        }
        assert!(dtype_of(">f4").is_err());
        assert!(dtype_of("").is_err());
        assert!(descr_of(DType::BF16).is_err());
    });

    crate::rstest!(npz_multi_roundtrip_and_memberless_rejected, [] {
        let back = roundtrip(&ArrayContainer, &bag_of(
            FormatKind::Numpy,
            &[("a", &[3.0, 4.0]), ("b", &[5.0])],
        ));
        assert_eq!(back.entry_count(), 2);
        assert_eq!(value(&back, "a"), vec![3.0, 4.0]);
        assert_eq!(value(&back, "b"), vec![5.0]);

        let mut out = Vec::new();
        assert!(ArrayContainer
            .write(&WeightBag::new(FormatKind::Numpy), &mut out)
            .is_err());
        assert!(ArrayContainer
            .read(&stored(&[("readme.txt", b"nothing")]))
            .is_err());
    });

    crate::rstest!(torch_rejects_rank_over_archive_limit, [] {
        use crate::test::fixture_f32;
        let rank = limits().max_rank + 1;
        let shape = vec![1usize; rank];
        let mut bag = WeightBag::new(FormatKind::Torch);
        bag.insert("deep", WeightEntry::new(fixture_f32(&shape, &[0.5])))
            .expect("valid name");
        let mut out = Vec::new();
        crate::format::write(FormatKind::Torch, &bag, &mut out).expect("write");
        assert!(crate::format::read_as(FormatKind::Torch, &out).is_err());
    });

    crate::rstest!(zip_entries_carry_repo_crc32, [] {
        let data = [1u8, 2, 3, 4];
        let archive = stored(&[("data/a.bin", &data)]);
        let expect = crate::std::crc::crc32(&data).to_le_bytes();
        assert_eq!(&archive[14..18], &expect, "本地头 CRC");
        let cd = archive.len() - 22 - 46 - "data/a.bin".len();
        assert_eq!(&archive[cd + 16..cd + 20], &expect, "目录 CRC");
    });
}
