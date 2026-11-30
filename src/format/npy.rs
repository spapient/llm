//! NumPy `.npy` / `.npz` 双向适配：头字典取 `descr / fortran_order / shape`，标量整数、
//! 浮点族与布尔映射到 [`DType`]；Fortran 序、大端、复数 / 对象 / void 显式拒绝。
//! `.npz` 为 ZIP 容器，每个 `.npy` 成员归一条 WeightBag 条目，成员名去后缀、`/` 转 `.`；
//! 写出单条目落 `.npy`，多条目落 `.npz`。

use crate::dtype::DType;
use crate::format::view_from_bytes;
use crate::format::{view_host_bytes, zip, WeightFormat};
use crate::std::error::{FrameError, Result};
use crate::weight::{FormatKind, WeightBag, WeightEntry};

const MAGIC: &[u8] = b"\x93NUMPY";
const MAX_RANK: usize = 8;
const MAX_MEMBERS: usize = 4096;

pub(crate) struct NpyFormat;

impl WeightFormat for NpyFormat {
    fn kind(&self) -> FormatKind {
        FormatKind::Numpy
    }

    fn read(&self, bytes: &[u8]) -> Result<WeightBag> {
        if bytes.starts_with(MAGIC) {
            let (dtype, shape, data) = parse_array(bytes)?;
            let view = view_from_bytes(dtype, &shape, data)?;
            let mut bag = WeightBag::new(FormatKind::Numpy);
            bag.insert("array", WeightEntry::new(view))?;
            return Ok(bag);
        }
        read_npz(bytes)
    }

    fn write(&self, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
        let mut members: Vec<(String, Vec<u8>)> = Vec::new();
        for (name, entry) in bag.entries() {
            let view = &entry.tensor;
            let bytes = view_host_bytes(view)?.to_vec();
            let array = encode_array(view.dtype(), view.shape().dims(), &bytes)?;
            members.push((name.clone(), array));
        }
        if members.is_empty() {
            return Err(FrameError::Format("numpy: empty archive".into()));
        }
        if members.len() == 1 {
            *out = members.pop().expect("single member").1;
            return Ok(());
        }
        let archive: Vec<(String, Vec<u8>)> = members
            .iter()
            .map(|(name, array)| (format!("{name}.npy"), array.clone()))
            .collect();
        let refs: Vec<(&str, &[u8])> = archive
            .iter()
            .map(|(name, array)| (name.as_str(), array.as_slice()))
            .collect();
        *out = zip::build_stored(&refs);
        Ok(())
    }
}

fn read_npz(bytes: &[u8]) -> Result<WeightBag> {
    let zip = zip::Zip::parse(bytes)?;
    let mut bag = WeightBag::new(FormatKind::Numpy);
    let mut members = 0usize;
    for entry in zip.entries() {
        let Some(stem) = entry.name().strip_suffix(".npy") else {
            continue;
        };
        members += 1;
        if members > MAX_MEMBERS {
            return Err(FrameError::Format("numpy: npz member count".into()));
        }
        let body = zip.data_suffix(entry.name())?;
        let (dtype, shape, data) = parse_array(body)?;
        let name = stem.replace('/', ".");
        let view = view_from_bytes(dtype, &shape, data)?;
        bag.insert(name, WeightEntry::new(view))?;
    }
    if members == 0 {
        return Err(FrameError::Format("numpy: npz has no .npy member".into()));
    }
    Ok(bag)
}

/// 元素类型 → npy typestring（写出方向反查）；清单外精度显式拒绝。
fn descr_of(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::I8 => Ok("<i1"),
        DType::I16 => Ok("<i2"),
        DType::I32 => Ok("<i4"),
        DType::I64 => Ok("<i8"),
        DType::U8 => Ok("<u1"),
        DType::U16 => Ok("<u2"),
        DType::U32 => Ok("<u4"),
        DType::U64 => Ok("<u8"),
        DType::F16 => Ok("<f2"),
        DType::F32 => Ok("<f4"),
        DType::F64 => Ok("<f8"),
        DType::Bool => Ok("?1"),
        other => Err(FrameError::Format(format!(
            "unsupported: npy dtype {}",
            other.as_str()
        ))),
    }
}

/// 装配单个数组 `.npy` 字节：v1.0 头字典按 64 字节边界空格补齐并以换行收尾；
/// 数据段长度按块布局 / 元素宽度校验。
fn encode_array(dtype: DType, shape: &[usize], data: &[u8]) -> Result<Vec<u8>> {
    if shape.len() > MAX_RANK {
        return Err(FrameError::Format("npy: shape rank".into()));
    }
    let descr = descr_of(dtype)?;
    let numel = shape.iter().try_fold(1usize, |acc, dim| {
        acc.checked_mul(*dim)
            .ok_or_else(|| FrameError::Format("npy: shape product overflow".into()))
    })?;
    let expected = dtype.byte_len(numel);
    if data.len() != expected {
        return Err(FrameError::Format(format!(
            "npy: data length {} != {expected}",
            data.len()
        )));
    }
    let shape_text = if shape.is_empty() {
        "()".to_string()
    } else {
        format!(
            "({})",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let mut header =
        format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_text}, }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(data);
    Ok(out)
}

/// 解析单个数组：头区间、字段、元素类型与数据段长度全部校验。
fn parse_array(bytes: &[u8]) -> Result<(DType, Vec<usize>, Vec<u8>)> {
    let header_len = header_span(bytes)?;
    let header_start = if bytes[6] == 1 { 10usize } else { 12usize };
    let header_end = header_start
        .checked_add(header_len)
        .ok_or_else(|| FrameError::Format("npy: header overflow".into()))?;
    let header = std::str::from_utf8(
        bytes
            .get(header_start..header_end)
            .ok_or_else(|| FrameError::Format("npy: header truncated".into()))?,
    )
    .map_err(|_| FrameError::Format("npy: header not utf-8".into()))?;

    let fortran = bool_field(header, "fortran_order")?;
    if fortran {
        return Err(FrameError::Format("unsupported: npy Fortran order".into()));
    }
    let shape = shape_field(header, "shape")?;
    let descr = quoted_field(header, "descr")?;
    let dtype = dtype_of(descr)?;

    let numel: usize = shape
        .iter()
        .try_fold(1usize, |acc, dim| acc.checked_mul(*dim))
        .ok_or_else(|| FrameError::Format("npy: shape product overflow".into()))?;
    let data = bytes
        .get(header_end..)
        .ok_or_else(|| FrameError::Format("npy: data truncated".into()))?;
    let expected = dtype.byte_len(numel);
    if data.len() != expected {
        return Err(FrameError::Format(format!(
            "npy: data length {} != {expected}",
            data.len()
        )));
    }
    Ok((dtype, shape, data.to_vec()))
}

/// 版本与头长区间：v1.0 走 u16，v2/v3 走 u32；未知版本拒绝。
fn header_span(bytes: &[u8]) -> Result<usize> {
    let head = bytes
        .get(0..8)
        .ok_or_else(|| FrameError::Format("npy: magic truncated".into()))?;
    if !head.starts_with(MAGIC) {
        return Err(FrameError::Format("npy: magic mismatch".into()));
    }
    match head[6] {
        1 => u16_at(bytes, 8).map(usize::from),
        2 | 3 => u32_at(bytes, 8).and_then(|v| {
            usize::try_from(v).map_err(|_| FrameError::Format("npy: header length".into()))
        }),
        major => Err(FrameError::Format(format!(
            "unsupported: npy version {major}"
        ))),
    }
}

fn quoted_field<'a>(body: &'a str, key: &str) -> Result<&'a str> {
    let raw = field_body(body, key)?;
    let quote = raw
        .bytes()
        .find(|&b| b == b'\'' || b == b'"')
        .ok_or_else(|| FrameError::Format(format!("npy: field '{key}' missing")))?;
    let start = raw.find(quote as char).expect("引号已定位");
    let rest = &raw[start + 1..];
    let end = rest
        .find(quote as char)
        .ok_or_else(|| FrameError::Format(format!("npy: field '{key}' missing")))?;
    Ok(&rest[..end])
}

fn bool_field(body: &str, key: &str) -> Result<bool> {
    let raw = field_body(body, key)?;
    let token = raw.trim().split(',').next().unwrap_or_default().trim();
    match token {
        "True" => Ok(true),
        "False" => Ok(false),
        _ => Err(FrameError::Format(format!("npy: field '{key}' invalid"))),
    }
}

fn shape_field(body: &str, key: &str) -> Result<Vec<usize>> {
    let raw = field_body(body, key)?;
    let open = raw
        .find('(')
        .ok_or_else(|| FrameError::Format("npy: shape missing".into()))?;
    let close = raw[open + 1..]
        .find(')')
        .ok_or_else(|| FrameError::Format("npy: shape missing".into()))?;
    let inner = &raw[open + 1..open + 1 + close];
    let mut shape = Vec::new();
    for axis in inner.split(',') {
        let axis = axis.trim();
        if axis.is_empty() {
            continue;
        }
        if shape.len() >= MAX_RANK {
            return Err(FrameError::Format("npy: shape rank".into()));
        }
        let dim: usize = axis
            .parse()
            .map_err(|_| FrameError::Format(format!("npy: axis '{axis}'")))?;
        shape.push(dim);
    }
    Ok(shape)
}

fn field_body<'a>(body: &'a str, key: &str) -> Result<&'a str> {
    for quote in ['\'', '"'] {
        let needle = format!("{quote}{key}{quote}");
        if let Some(at) = body.find(needle.as_str()) {
            let after = &body[at + needle.len()..];
            return after
                .split_once(':')
                .map(|(_, value)| value)
                .ok_or_else(|| FrameError::Format(format!("npy: field '{key}' missing")));
        }
    }
    Err(FrameError::Format(format!("npy: field '{key}' missing")))
}

/// typestring → 标量 DType；`<` / `|` 接受，`>` 大端与整数浮点之外的类型拒绝。
fn dtype_of(typestring: &str) -> Result<DType> {
    let rest = match typestring.bytes().next() {
        Some(b'>') => {
            return Err(FrameError::Format(format!(
                "unsupported: npy big-endian '{typestring}'"
            )));
        }
        Some(b'<' | b'|') => &typestring[1..],
        Some(_) => typestring,
        None => {
            return Err(FrameError::Format("npy: empty descr".into()));
        }
    };
    let mut chars = rest.chars();
    let kind = chars
        .next()
        .ok_or_else(|| FrameError::Format("npy: descr empty".into()))?;
    let width: String = chars.collect();
    match (kind, width.as_str()) {
        ('i', "1") => Ok(DType::I8),
        ('i', "2") => Ok(DType::I16),
        ('i', "4") => Ok(DType::I32),
        ('i', "8") => Ok(DType::I64),
        ('u', "1") => Ok(DType::U8),
        ('u', "2") => Ok(DType::U16),
        ('u', "4") => Ok(DType::U32),
        ('u', "8") => Ok(DType::U64),
        ('f', "2") => Ok(DType::F16),
        ('f', "4") => Ok(DType::F32),
        ('f', "8") => Ok(DType::F64),
        ('?', "1") => Ok(DType::Bool),
        _ => Err(FrameError::Format(format!(
            "unsupported: npy dtype '{typestring}'"
        ))),
    }
}

fn u16_at(bytes: &[u8], at: usize) -> Result<u16> {
    let raw = bytes
        .get(at..at + 2)
        .ok_or_else(|| FrameError::Format("npy: u16 truncated".into()))?;
    Ok(u16::from_le_bytes([raw[0], raw[1]]))
}

fn u32_at(bytes: &[u8], at: usize) -> Result<u32> {
    let raw = bytes
        .get(at..at + 4)
        .ok_or_else(|| FrameError::Format("npy: u32 truncated".into()))?;
    Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::read_f32;

    fn npy_file(descr: &str, shape: &[usize], data: &[u8]) -> Vec<u8> {
        let shape_text = if shape.is_empty() {
            "()".to_string()
        } else {
            format!(
                "({})",
                shape
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let header =
            format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_text}, }}");
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.push(1);
        out.push(0);
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        out
    }

    crate::rstest!(npy_f32_roundtrip, [] {
        let payload: Vec<u8> = [1.0f32, 2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bytes = npy_file("<f4", &[2], &payload);
        let bag = NpyFormat.read(&bytes).expect("npy read");
        assert_eq!(bag.entry_count(), 1);
        assert_eq!(read_f32(&bag.get("array").expect("entry").tensor), vec![1.0, 2.0]);
    });

    crate::rstest!(npy_fortran_rejected, [] {
        let header = "{'descr': '<f4', 'fortran_order': True, 'shape': (2,), }";
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        bytes.push(1);
        bytes.push(0);
        bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        assert!(NpyFormat.read(&bytes).is_err());
    });

    crate::rstest!(npy_big_endian_rejected, [] {
        let bytes = npy_file(">f4", &[2], &[0, 0, 0, 1, 0, 0, 0, 2]);
        assert!(NpyFormat.read(&bytes).is_err());
    });

    crate::rstest!(npy_single_roundtrip, [] {
        let view = crate::test::fixture_f32(&[2], &[1.0, 2.0]);
        let mut bag = WeightBag::new(FormatKind::Numpy);
        bag.insert("array", WeightEntry::new(view)).expect("insert");
        let mut out = Vec::new();
        NpyFormat.write(&bag, &mut out).expect("npy write");
        let back = NpyFormat.read(&out).expect("npy read");
        assert_eq!(
            read_f32(&back.get("array").expect("entry").tensor),
            vec![1.0, 2.0]
        );
    });

    crate::rstest!(npy_bool_roundtrip, [] {
        let storage = crate::storage::Storage::from_host(
            vec![1u8, 0, 1],
            DType::Bool,
            crate::device::DeviceId::cpu(),
        );
        let view = crate::tensor::TensorView::contiguous(
            storage,
            crate::std::shape::Shape::new(&[3]),
        )
        .expect("view");
        let mut bag = WeightBag::new(FormatKind::Numpy);
        bag.insert("array", WeightEntry::new(view)).expect("insert");
        let mut out = Vec::new();
        NpyFormat.write(&bag, &mut out).expect("npy write");
        let back = NpyFormat.read(&out).expect("npy read");
        let bytes = back
            .get("array")
            .expect("entry")
            .tensor
            .storage()
            .host_bytes()
            .expect("host bytes");
        assert_eq!(bytes, &[1u8, 0, 1]);
    });

    crate::rstest!(npz_multi_roundtrip, [] {
        let mut bag = WeightBag::new(FormatKind::Numpy);
        bag.insert(
            "a",
            WeightEntry::new(crate::test::fixture_f32(&[2], &[3.0, 4.0])),
        )
        .expect("insert a");
        bag.insert(
            "b",
            WeightEntry::new(crate::test::fixture_f32(&[1], &[5.0])),
        )
        .expect("insert b");
        let mut out = Vec::new();
        NpyFormat.write(&bag, &mut out).expect("npz write");
        let back = NpyFormat.read(&out).expect("npz read");
        assert_eq!(back.entry_count(), 2);
        assert_eq!(read_f32(&back.get("a").expect("entry").tensor), vec![3.0, 4.0]);
        assert_eq!(read_f32(&back.get("b").expect("entry").tensor), vec![5.0]);
    });
}
