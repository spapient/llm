//! GGUF v3 只读解析（llama.cpp 生态自描述格式）。
//!
//! 磁盘布局（小端）：
//! ```text
//! [magic u32 = 0x46554747]["GGUF"]
//! [version u32][tensor_count u64][kv_count u64]
//! [KV: key(string) · type u32 · value]
//! [tensor: name · n_dims u32 · dims u64[] · ggml_type u32 · offset u64]
//! [对齐后的张量数据段（默认 32B，可由 `general.alignment` 覆盖）]
//! ```
//!
//! 本模块只解析线结构并把已注册类型映射到 [`DType`]；未注册的 GGML 码位显式拒绝，
//! 不猜参数、不静默降级。KV 标量 / 字符串展平进权重包元数据，数组值跳过。

use crate::dtype::DType;
use crate::format::{view_from_bytes, view_host_bytes, FormatKind, WeightFormat};
use crate::std::error::{FrameError, Result};
use crate::weight::{QuantMeta, WeightBag, WeightEntry};

pub const GGUF_MAGIC: u32 = 0x4655_4747;
pub const VERSION: u32 = 3;
pub const DEFAULT_ALIGNMENT: usize = 32;

const MAX_RANK: u32 = 8;
const MAX_PREALLOC: usize = 4096;
const MAX_ARRAY_DEPTH: usize = 8;

// ── 类型值 ──────────────────────────────────────────────────────────────────────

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

/// 标量类型码 → `(宽度字节, 归类)`；码位外归 `Format` 拒绝。
fn scalar_width(kind: u32) -> Option<usize> {
    Some(match kind {
        0..=1 => 1,
        2..=3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return None,
    })
}

/// GGML 张量类型码 → 仓内已注册 [`DType`]；未注册量化 / 码位返回 `None`。
fn tensor_dtype(code: u32) -> Option<DType> {
    Some(match code {
        0 => DType::F32,
        1 => DType::F16,
        2 => DType::Q4_0,
        3 => DType::Q4_1,
        6 => DType::Q5_0,
        7 => DType::Q5_1,
        8 => DType::Q8_0,
        9 => DType::Q8_1,
        10 => DType::Q2_K,
        11 => DType::Q3_K,
        12 => DType::Q4_K,
        13 => DType::Q5_K,
        14 => DType::Q6_K,
        15 => DType::Q8_K,
        24 => DType::I8,
        25 => DType::I16,
        26 => DType::I32,
        27 => DType::I64,
        28 => DType::F64,
        30 => DType::BF16,
        _ => return None,
    })
}

/// 仓内已注册 [`DType`] → GGML 类型码；写出方向反查；未注册量化返回 `None`。
fn ggml_code(dtype: DType) -> Option<u32> {
    Some(match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::Q4_0 => 2,
        DType::Q4_1 => 3,
        DType::Q5_0 => 6,
        DType::Q5_1 => 7,
        DType::Q8_0 => 8,
        DType::Q8_1 => 9,
        DType::Q2_K => 10,
        DType::Q3_K => 11,
        DType::Q4_K => 12,
        DType::Q5_K => 13,
        DType::Q6_K => 14,
        DType::Q8_K => 15,
        DType::I8 => 24,
        DType::I16 => 25,
        DType::I32 => 26,
        DType::I64 => 27,
        DType::F64 => 28,
        DType::BF16 => 30,
        _ => return None,
    })
}

/// 张量表条目：名字、映射精度、形状与数据区相对偏移。
struct TensorInfo {
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    offset: u64,
}

// ── 读取游标 ────────────────────────────────────────────────────────────────────

struct Cur<'a> {
    bytes: &'a [u8],
    pos: usize,
    be: bool,
}

impl<'a> Cur<'a> {
    fn new(bytes: &'a [u8], be: bool) -> Self {
        Self { bytes, pos: 0, be }
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| FrameError::Format("gguf: offset overflow".into()))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| FrameError::Format("gguf: truncated stream".into()))?;
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let raw = self.take(N)?;
        let mut buf = [0; N];
        buf.copy_from_slice(raw);
        Ok(buf)
    }

    fn decode<const N: usize, T>(
        &mut self,
        le: fn([u8; N]) -> T,
        be: fn([u8; N]) -> T,
    ) -> Result<T> {
        let raw = self.array::<N>()?;
        Ok(if self.be { be(raw) } else { le(raw) })
    }

    fn u16(&mut self) -> Result<u16> {
        self.decode(u16::from_le_bytes, u16::from_be_bytes)
    }

    fn u32(&mut self) -> Result<u32> {
        self.decode(u32::from_le_bytes, u32::from_be_bytes)
    }

    fn u64(&mut self) -> Result<u64> {
        self.decode(u64::from_le_bytes, u64::from_be_bytes)
    }

    fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }

    fn i16(&mut self) -> Result<i16> {
        self.decode(i16::from_le_bytes, i16::from_be_bytes)
    }

    fn i32(&mut self) -> Result<i32> {
        self.decode(i32::from_le_bytes, i32::from_be_bytes)
    }

    fn i64(&mut self) -> Result<i64> {
        self.decode(i64::from_le_bytes, i64::from_be_bytes)
    }

    fn f32(&mut self) -> Result<f32> {
        self.decode(f32::from_le_bytes, f32::from_be_bytes)
    }

    fn f64(&mut self) -> Result<f64> {
        self.decode(f64::from_le_bytes, f64::from_be_bytes)
    }

    fn string(&mut self) -> Result<String> {
        let len = usize::try_from(self.u64()?)
            .map_err(|_| FrameError::Format("gguf: string length overflow".into()))?;
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(str::to_string)
            .map_err(|_| FrameError::Format("gguf: string not utf-8".into()))
    }
}

fn read_scalar(cur: &mut Cur, kind: u32) -> Result<Value> {
    scalar_width(kind)
        .ok_or_else(|| FrameError::Format(format!("gguf: unknown value type {kind}")))?;
    Ok(match kind {
        0 => Value::Uint(cur.u8()? as u64),
        2 => Value::Uint(cur.u16()? as u64),
        4 => Value::Uint(cur.u32()? as u64),
        10 => Value::Uint(cur.u64()?),
        1 => Value::Int(cur.i8()? as i64),
        3 => Value::Int(cur.i16()? as i64),
        5 => Value::Int(cur.i32()? as i64),
        11 => Value::Int(cur.i64()?),
        6 => Value::Float(cur.f32()? as f64),
        12 => Value::Float(cur.f64()?),
        _ => unreachable!("宽度分支已覆盖已知标量码"),
    })
}

fn read_array(cur: &mut Cur, depth: usize) -> Result<Value> {
    if depth >= MAX_ARRAY_DEPTH {
        return Err(FrameError::Format("gguf: array nested too deep".into()));
    }
    let element_kind = cur.u32()?;
    let count = cur.u64()?;
    let count = usize::try_from(count)
        .map_err(|_| FrameError::Format("gguf: array count overflow".into()))?;
    let mut items = Vec::with_capacity(count.min(MAX_PREALLOC));
    for _ in 0..count {
        items.push(read_value(cur, element_kind, depth + 1)?);
    }
    Ok(Value::Arr(items))
}

fn read_value(cur: &mut Cur, kind: u32, depth: usize) -> Result<Value> {
    match kind {
        7 => Ok(Value::Bool(cur.u8()? != 0)),
        8 => cur.string().map(Value::Str),
        9 => read_array(cur, depth),
        _ => read_scalar(cur, kind),
    }
}

fn read_tensor(cur: &mut Cur) -> Result<TensorInfo> {
    let name = cur.string()?;
    let rank = cur.u32()?;
    if rank > MAX_RANK {
        return Err(FrameError::Format(format!(
            "gguf: rank {rank} exceeds {MAX_RANK}"
        )));
    }
    let mut shape = Vec::with_capacity((rank as usize).min(MAX_PREALLOC));
    for _ in 0..rank {
        let dim = cur.u64()?;
        shape.push(
            usize::try_from(dim)
                .map_err(|_| FrameError::Format("gguf: shape dim overflow".into()))?,
        );
    }
    let code = cur.u32()?;
    let dtype = tensor_dtype(code)
        .ok_or_else(|| FrameError::Format(format!("gguf: unsupported tensor code {code}")))?;
    let offset = cur.u64()?;
    Ok(TensorInfo {
        name,
        dtype,
        shape,
        offset,
    })
}

/// 解析结果：元数据表、张量表与数据区起点（绝对偏移）。
struct Parsed {
    meta: Vec<(String, Value)>,
    tensors: Vec<TensorInfo>,
    data_offset: usize,
}

fn write_string(out: &mut Vec<u8>, text: &str) {
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
}

fn align_up(value: usize, alignment: usize) -> usize {
    if alignment <= 1 {
        return value;
    }
    value
        .checked_add(alignment - 1)
        .map(|rounded| rounded / alignment * alignment)
        .unwrap_or(usize::MAX)
}

fn parse(bytes: &[u8]) -> Result<Parsed> {
    let magic = bytes
        .get(0..4)
        .ok_or_else(|| FrameError::Format("gguf: magic truncated".into()))?;
    if magic != b"GGUF" {
        return Err(FrameError::Format("gguf: bad magic".into()));
    }
    let version_raw = bytes
        .get(4..8)
        .ok_or_else(|| FrameError::Format("gguf: version truncated".into()))?;
    let le = u32::from_le_bytes(version_raw.try_into().unwrap_or_default());
    let be = u32::from_be_bytes(version_raw.try_into().unwrap_or_default());
    let big_endian = if le == VERSION {
        false
    } else if be == VERSION {
        true
    } else {
        return Err(FrameError::Format(format!(
            "gguf: unsupported version {le}"
        )));
    };
    let mut cur = Cur::new(bytes, big_endian);
    cur.pos = 8;
    let tensor_count = cur.u64()?;
    let kv_count = cur.u64()?;

    let mut meta = Vec::with_capacity((kv_count as usize).min(MAX_PREALLOC));
    for _ in 0..kv_count {
        let key = cur.string()?;
        let kind = cur.u32()?;
        meta.push((key, read_value(&mut cur, kind, 0)?));
    }

    let mut tensors = Vec::with_capacity((tensor_count as usize).min(MAX_PREALLOC));
    for _ in 0..tensor_count {
        tensors.push(read_tensor(&mut cur)?);
    }

    let alignment = meta
        .iter()
        .find(|(key, _)| key == "general.alignment")
        .and_then(|(_, value)| match value {
            Value::Uint(n) => usize::try_from(*n).ok(),
            _ => None,
        })
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_ALIGNMENT);
    let data_offset = align_up(cur.pos(), alignment);
    if data_offset > bytes.len() {
        return Err(FrameError::Format(
            "gguf: data segment overruns body".into(),
        ));
    }
    Ok(Parsed {
        meta,
        tensors,
        data_offset,
    })
}

/// 元数据值展平为字符串；数组不进自由形式元数据。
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

pub struct GgufFormat;

impl WeightFormat for GgufFormat {
    fn kind(&self) -> FormatKind {
        FormatKind::Gguf
    }

    fn read(&self, bytes: &[u8]) -> Result<WeightBag> {
        let parsed = parse(bytes)?;
        let mut bag = WeightBag::new(FormatKind::Gguf);
        bag.set_metadata("gguf.version", VERSION.to_string());
        for (key, value) in &parsed.meta {
            if let Some(text) = value_text(value) {
                bag.set_metadata(key, text);
            }
        }

        for tensor in &parsed.tensors {
            let numel = tensor.shape.iter().try_fold(1usize, |acc, &dim| {
                acc.checked_mul(dim)
                    .ok_or_else(|| FrameError::Format("gguf: shape overflow".into()))
            })?;
            let len = tensor.dtype.byte_len(numel);
            let start = parsed
                .data_offset
                .checked_add(usize::try_from(tensor.offset).unwrap_or(usize::MAX))
                .ok_or_else(|| FrameError::Format("gguf: offset overflow".into()))?;
            let end = start
                .checked_add(len)
                .ok_or_else(|| FrameError::Format("gguf: tensor range overflow".into()))?;
            let slice = bytes
                .get(start..end)
                .ok_or_else(|| FrameError::Format(format!("gguf: range for '{}'", tensor.name)))?
                .to_vec();
            let view = view_from_bytes(tensor.dtype, &tensor.shape, slice)?;
            let mut entry = WeightEntry::new(view);
            if tensor.dtype.is_quantized() {
                entry.quant = QuantMeta::for_dtype(tensor.dtype, 0);
            }
            bag.insert(tensor.name.clone(), entry)?;
        }
        Ok(bag)
    }

    fn write(&self, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
        let meta: Vec<(&String, &String)> = bag.metadata_map().iter().collect();
        let entries: Vec<(&String, &WeightEntry)> = bag.entries().collect();

        out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        out.extend_from_slice(&(meta.len() as u64).to_le_bytes());

        for (key, value) in &meta {
            write_string(out, key);
            out.extend_from_slice(&8u32.to_le_bytes()); // string KV
            write_string(out, value);
        }

        let mut records: Vec<(String, Vec<usize>, u32)> = Vec::with_capacity(entries.len());
        let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(entries.len());
        for (name, entry) in &entries {
            let code = ggml_code(entry.tensor.dtype()).ok_or_else(|| {
                FrameError::Format(format!(
                    "gguf: write unsupported dtype {}",
                    entry.tensor.dtype().as_str()
                ))
            })?;
            let payload = view_host_bytes(&entry.tensor)?.to_vec();
            records.push(((*name).clone(), entry.tensor.shape().dims().to_vec(), code));
            payloads.push(payload);
        }

        let mut offset = 0u64;
        for ((name, shape, code), payload) in records.iter().zip(payloads.iter()) {
            write_string(out, name);
            out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for dim in shape {
                out.extend_from_slice(&(*dim as u64).to_le_bytes());
            }
            out.extend_from_slice(&code.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            offset = offset
                .checked_add(payload.len() as u64)
                .ok_or_else(|| FrameError::Format("gguf: payload offset overflow".into()))?;
        }

        let data_offset = align_up(out.len(), DEFAULT_ALIGNMENT);
        out.resize(data_offset, 0);
        for payload in payloads {
            out.extend_from_slice(&payload);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::{fixture_f32, read_f32};

    fn u32_le(out: &mut Vec<u8>, value: u32) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn u64_le(out: &mut Vec<u8>, value: u64) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn gguf_string(out: &mut Vec<u8>, text: &str) {
        u64_le(out, text.len() as u64);
        out.extend_from_slice(text.as_bytes());
    }

    /// 手构单张量档案：F32 × `dim`，载荷按 32B 对齐落位。
    fn build(dim: u64, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        u32_le(&mut out, VERSION);
        u64_le(&mut out, 1); // tensor count
        u64_le(&mut out, 1); // kv count
        gguf_string(&mut out, "general.name");
        u32_le(&mut out, 8); // string
        gguf_string(&mut out, "demo");
        gguf_string(&mut out, "blk.weight");
        u32_le(&mut out, 1); // rank
        u64_le(&mut out, dim);
        u32_le(&mut out, 0); // F32
        u64_le(&mut out, 0); // offset
        let data_offset = align_up(out.len(), DEFAULT_ALIGNMENT);
        out.resize(data_offset, 0);
        out.extend_from_slice(payload);
        out
    }

    crate::rstest!(gguf_parses_kv_and_scalar_tensor, [] {
        let payload: Vec<u8> = [1.0f32, 2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let file = build(2, &payload);
        let bag = GgufFormat.read(&file).expect("parse valid gguf");

        assert_eq!(bag.metadata("general.name"), Some("demo"));
        let entry = bag.get("blk.weight").expect("tensor registered");
        assert_eq!(entry.tensor.shape().dims(), &[2]);
        assert_eq!(read_f32(&entry.tensor), vec![1.0, 2.0]);
    });

    crate::rstest!(gguf_rejects_bad_magic, [] {
        let mut file = build(2, &[0u8; 8]);
        file[..4].copy_from_slice(b"XXXX");
        assert!(GgufFormat.read(&file).is_err());
    });

    crate::rstest!(gguf_rejects_unknown_tensor_code, [] {
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        u32_le(&mut out, VERSION);
        u64_le(&mut out, 1); // tensor count
        u64_le(&mut out, 0); // kv count
        gguf_string(&mut out, "blk.weight");
        u32_le(&mut out, 1);
        u64_le(&mut out, 2);
        u32_le(&mut out, 99); // 未注册码位
        u64_le(&mut out, 0);
        assert!(GgufFormat.read(&out).is_err());
    });

    crate::rstest!(gguf_code_mapping_roundtrip, [] {
        let cases = [
            (0, DType::F32),
            (1, DType::F16),
            (2, DType::Q4_0),
            (3, DType::Q4_1),
            (6, DType::Q5_0),
            (7, DType::Q5_1),
            (8, DType::Q8_0),
            (9, DType::Q8_1),
            (10, DType::Q2_K),
            (11, DType::Q3_K),
            (12, DType::Q4_K),
            (13, DType::Q5_K),
            (14, DType::Q6_K),
            (15, DType::Q8_K),
            (24, DType::I8),
            (25, DType::I16),
            (26, DType::I32),
            (27, DType::I64),
            (28, DType::F64),
            (30, DType::BF16),
        ];
        for (code, dtype) in cases {
            assert_eq!(tensor_dtype(code), Some(dtype));
            assert_eq!(ggml_code(dtype), Some(code));
        }
        assert!(tensor_dtype(99).is_none());
    });

    crate::rstest!(gguf_rejects_truncated_stream, [] {
        let file = build(2, &[0u8; 8]);
        assert!(GgufFormat.read(&file[..16]).is_err());
    });

    crate::rstest!(gguf_write_read_roundtrip, [] {
        let mut bag = WeightBag::new(FormatKind::Gguf);
        bag.insert(
            "blk.weight",
            WeightEntry::new(fixture_f32(&[2], &[1.0, 2.0])),
        )
        .expect("valid name");
        bag.set_metadata("general.name", "demo");

        let mut out = Vec::new();
        GgufFormat.write(&bag, &mut out).expect("gguf write");
        let back = GgufFormat.read(&out).expect("gguf read back");
        assert_eq!(back.metadata("general.name"), Some("demo"));
        assert_eq!(
            read_f32(&back.get("blk.weight").expect("entry").tensor),
            vec![1.0, 2.0]
        );
    });

    crate::rstest!(gguf_reads_big_endian_header, [] {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_be_bytes()); // version BE
        out.extend_from_slice(&1u64.to_be_bytes()); // tensor count BE
        out.extend_from_slice(&0u64.to_be_bytes()); // kv count BE
        let name = "w";
        out.extend_from_slice(&(name.len() as u64).to_be_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&1u32.to_be_bytes()); // rank BE
        out.extend_from_slice(&2u64.to_be_bytes()); // dim BE
        out.extend_from_slice(&0u32.to_be_bytes()); // F32 code BE
        out.extend_from_slice(&0u64.to_be_bytes()); // offset BE
        let data_offset = align_up(out.len(), DEFAULT_ALIGNMENT);
        out.resize(data_offset, 0);
        let payload: Vec<u8> = [1.0f32, 2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        out.extend_from_slice(&payload);

        let bag = GgufFormat.read(&out).expect("BE gguf");
        assert_eq!(read_f32(&bag.get("w").expect("entry").tensor), vec![1.0, 2.0]);
    });
}
