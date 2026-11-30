//! safetensors 读写（HuggingFace 规范）。
//!
//! 磁盘布局：
//! ```text
//! [8B u64 LE: header 字节长度][N B UTF-8 JSON 头][原始张量字节段]
//! ```
//! JSON 头：`{ name: { "dtype": "F32", "shape": [...], "data_offsets": [begin, end] }, ... }`，
//! 偏移相对字节段起始；`__metadata__` 的值必须全部为字符串。
//!
//! 安全属性（本实现继承）：
//! - 头中不含可执行代码 / callable，反序列化无 RCE 面；
//! - 读取前校验偏移边界，拒绝越界；
//! - 重复键由 JSON 解析层拒绝；头大小上限防 DoS；
//! - mmap 零拷贝与单张量按需懒加载为后续适配点，当前走主机字节段往返。

use crate::dtype::DType;
use crate::format::{view_from_bytes, view_host_bytes, FormatKind, WeightFormat};
use crate::std::error::{FrameError, Result};
use crate::std::json::{encode, parse, Json};
use crate::weight::{WeightBag, WeightEntry};

/// 头中单个张量条目。
#[derive(Clone, Debug)]
pub struct SafeEntry {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub offsets: [usize; 2],
}

/// 头大小上限（100MB，对齐 safetensors DOS 保护）。
pub const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;
const METADATA_KEY: &str = "__metadata__";

pub struct SafeTensorsFormat;

impl SafeTensorsFormat {
    /// 解析头长并返回 `(header_len, data_start)`。
    fn header_span(bytes: &[u8]) -> Result<(usize, usize)> {
        if bytes.len() < 8 {
            return Err(FrameError::Format("safetensors: header too short".into()));
        }
        let header_len = crate::format::le_u64(bytes, 0, "safetensors header")? as usize;
        if header_len as u64 > MAX_HEADER_BYTES {
            return Err(FrameError::Format(
                "safetensors: header exceeds size cap".into(),
            ));
        }
        let data_start = 8 + header_len;
        if data_start > bytes.len() {
            return Err(FrameError::Format(
                "safetensors: header overruns body".into(),
            ));
        }
        if bytes[8] != b'{' {
            return Err(FrameError::Format(
                "safetensors: header must start with '{'".into(),
            ));
        }
        Ok((header_len, data_start))
    }

    /// 校验条目偏移落在数据段内。
    pub fn check_bounds(entry: &SafeEntry, body_len: usize) -> Result<()> {
        let [begin, end] = entry.offsets;
        if begin > end || end > body_len {
            return Err(FrameError::Format(
                "safetensors: offset out of bounds".into(),
            ));
        }
        Ok(())
    }
}

/// 仓内精度 → safetensors dtype 名；量化块类型不在规范内，返回 `None`。
fn safe_name(dtype: DType) -> Option<&'static str> {
    Some(match dtype {
        DType::F64 => "F64",
        DType::F32 => "F32",
        DType::F16 => "F16",
        DType::BF16 => "BF16",
        DType::F8E4M3 => "F8E4M3",
        DType::F8E5M2 => "F8E5M2",
        DType::I64 => "I64",
        DType::I32 => "I32",
        DType::I16 => "I16",
        DType::I8 => "I8",
        DType::U64 => "U64",
        DType::U32 => "U32",
        DType::U16 => "U16",
        DType::U8 => "U8",
        DType::Bool => "BOOL",
        // 其余均为量化块类型：不在 safetensors 规范内，统一排除。
        _ => return None,
    })
}

fn from_safe_name(name: &str) -> Option<DType> {
    Some(match name {
        "F64" => DType::F64,
        "F32" => DType::F32,
        "F16" => DType::F16,
        "BF16" => DType::BF16,
        "F8E4M3" => DType::F8E4M3,
        "F8E5M2" => DType::F8E5M2,
        "I64" => DType::I64,
        "I32" => DType::I32,
        "I16" => DType::I16,
        "I8" => DType::I8,
        "U64" => DType::U64,
        "U32" => DType::U32,
        "U16" => DType::U16,
        "U8" => DType::U8,
        "BOOL" => DType::Bool,
        _ => return None,
    })
}

impl WeightFormat for SafeTensorsFormat {
    fn kind(&self) -> FormatKind {
        FormatKind::SafeTensors
    }

    fn read(&self, bytes: &[u8]) -> Result<WeightBag> {
        let (header_len, data_start) = Self::header_span(bytes)?;
        let header_text = std::str::from_utf8(&bytes[8..8 + header_len])
            .map_err(|_| FrameError::Format("safetensors: header not utf-8".into()))?;
        let header = parse(header_text)?;
        let header_map = header
            .as_obj()
            .ok_or_else(|| FrameError::Format("safetensors: header must be object".into()))?;
        let data = &bytes[data_start..];

        let mut bag = WeightBag::new(FormatKind::SafeTensors);
        if let Some(meta) = header_map.get(METADATA_KEY).and_then(Json::as_obj) {
            for (key, value) in meta {
                let text = value.as_str().ok_or_else(|| {
                    FrameError::Format("safetensors: metadata must be string".into())
                })?;
                bag.set_metadata(key, text);
            }
        }

        for (name, value) in header_map {
            if name == METADATA_KEY {
                continue;
            }
            let dtype_name = value.get("dtype").and_then(Json::as_str).ok_or_else(|| {
                FrameError::Format(format!("safetensors: '{name}' missing dtype"))
            })?;
            let dtype = from_safe_name(dtype_name).ok_or_else(|| {
                FrameError::Format(format!("safetensors: unknown dtype {dtype_name}"))
            })?;
            let shape = value
                .get("shape")
                .and_then(Json::as_arr)
                .ok_or_else(|| FrameError::Format(format!("safetensors: '{name}' missing shape")))?
                .iter()
                .map(Json::as_usize)
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| FrameError::Format(format!("safetensors: '{name}' bad shape")))?;
            let offsets = value
                .get("data_offsets")
                .and_then(Json::as_arr)
                .ok_or_else(|| {
                    FrameError::Format(format!("safetensors: '{name}' missing offsets"))
                })?;
            let offsets: [usize; 2] = match offsets {
                [begin, end] => [
                    begin.as_usize().ok_or_else(|| {
                        FrameError::Format(format!("safetensors: '{name}' bad offset"))
                    })?,
                    end.as_usize().ok_or_else(|| {
                        FrameError::Format(format!("safetensors: '{name}' bad offset"))
                    })?,
                ],
                _ => {
                    return Err(FrameError::Format(format!(
                        "safetensors: '{name}' offsets must be pair"
                    )))
                }
            };
            let entry = SafeEntry {
                dtype,
                shape: shape.clone(),
                offsets,
            };
            Self::check_bounds(&entry, data.len())?;
            let slice = data[offsets[0]..offsets[1]].to_vec();
            let view = view_from_bytes(dtype, &shape, slice)?;
            bag.insert(name.clone(), WeightEntry::new(view))?;
        }
        Ok(bag)
    }

    fn write(&self, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
        // 第一遍：收集字节与偏移，数据段顺序拼接（规范不要求张量间对齐）。
        let mut planned: Vec<(String, DType, Vec<usize>, [usize; 2])> = Vec::new();
        let mut data: Vec<u8> = Vec::new();
        for (name, entry) in bag.entries() {
            let bytes = view_host_bytes(&entry.tensor)?.to_vec();
            let dtype = entry.tensor.dtype();
            if safe_name(dtype).is_none() {
                return Err(FrameError::UnsupportedDtype(dtype.as_str()));
            }
            let shape = entry.tensor.shape().dims().to_vec();
            let begin = data.len();
            data.extend_from_slice(&bytes);
            let end = data.len();
            planned.push((name.clone(), dtype, shape, [begin, end]));
        }

        let mut header_map: Vec<(String, Json)> = Vec::new();
        for (name, dtype, shape, offsets) in planned {
            let shape_json = Json::Arr(shape.into_iter().map(|d| Json::Num(d as f64)).collect());
            let offsets_json =
                Json::Arr(offsets.into_iter().map(|o| Json::Num(o as f64)).collect());
            let entry_json = Json::Obj(hash_map([
                (
                    "dtype".into(),
                    Json::Str(safe_name(dtype).expect("dtype mapped").into()),
                ),
                ("shape".into(), shape_json),
                ("data_offsets".into(), offsets_json),
            ]));
            header_map.push((name, entry_json));
        }

        if !bag.metadata_map().is_empty() {
            let meta: Vec<(String, Json)> = bag
                .metadata_map()
                .iter()
                .map(|(k, v)| (k.clone(), Json::Str(v.clone())))
                .collect();
            header_map.push((METADATA_KEY.into(), Json::Obj(hash_map(meta))));
        }

        let header = Json::Obj(hash_map(header_map));
        let header_text = encode(&header);

        out.extend_from_slice(&(header_text.len() as u64).to_le_bytes());
        out.extend_from_slice(header_text.as_bytes());
        out.extend_from_slice(&data);
        Ok(())
    }
}

/// 小辅助：`Vec<(K,V)> → HashMap`，避免每个调用点重复 `collect`。
fn hash_map<K: std::hash::Hash + Eq, V>(
    items: impl IntoIterator<Item = (K, V)>,
) -> std::collections::HashMap<K, V> {
    items.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::{fixture_f32, read_f32};

    fn bag_pair() -> WeightBag {
        let mut bag = WeightBag::new(FormatKind::SafeTensors);
        bag.insert("w.a", WeightEntry::new(fixture_f32(&[2], &[1.0, 2.0])))
            .expect("valid name");
        bag.insert("w.b", WeightEntry::new(fixture_f32(&[3], &[3.0, 4.0, 5.0])))
            .expect("valid name");
        bag.set_metadata("arch", "llm2-test");
        bag
    }

    crate::rstest!(safetensors_roundtrip_values_and_metadata, [] {
        let bag = bag_pair();
        let mut bytes = Vec::new();
        SafeTensorsFormat.write(&bag, &mut bytes).expect("write");
        let back = SafeTensorsFormat.read(&bytes).expect("read");

        let a = read_f32(&back.get("w.a").expect("entry").tensor);
        let b = read_f32(&back.get("w.b").expect("entry").tensor);
        assert_eq!(a, vec![1.0, 2.0]);
        assert_eq!(b, vec![3.0, 4.0, 5.0]);
        assert_eq!(back.metadata("arch"), Some("llm2-test"));
    });

    crate::rstest!(safetensors_bool_roundtrip, [] {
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
        let mut bag = WeightBag::new(FormatKind::SafeTensors);
        bag.insert("flag", WeightEntry::new(view)).expect("insert");
        let mut bytes = Vec::new();
        SafeTensorsFormat.write(&bag, &mut bytes).expect("write");
        let back = SafeTensorsFormat.read(&bytes).expect("read");
        let out = back
            .get("flag")
            .expect("entry")
            .tensor
            .storage()
            .host_bytes()
            .expect("host bytes");
        assert_eq!(out, &[1u8, 0, 1]);
    });

    crate::rstest!(safetensors_rejects_out_of_bounds_offset, [] {
        let header = Json::Obj(hash_map([(
            "bad".into(),
            Json::Obj(hash_map([
                ("dtype".into(), Json::Str("F32".into())),
                ("shape".into(), Json::Arr(vec![Json::Num(2.0)])),
                (
                    "data_offsets".into(),
                    Json::Arr(vec![Json::Num(0.0), Json::Num(999.0)]),
                ),
            ])),
        )]));
        let text = encode(&header);
        let mut out = Vec::new();
        out.extend_from_slice(&(text.len() as u64).to_le_bytes());
        out.extend_from_slice(text.as_bytes());
        // 数据段为空：偏移 [0,999) 必然越界。
        assert!(SafeTensorsFormat.read(&out).is_err());
    });

    crate::rstest!(safetensors_rejects_unknown_dtype, [] {
        let mut bag = WeightBag::new(FormatKind::SafeTensors);
        bag.insert(
            "q",
            WeightEntry::new(crate::test::fixture_view(&[2]).expect("view")),
        )
        .expect("valid name");
        // 视图默认 F32；直接构造未知 dtype 视图走 codec 路径不开放，这里校验映射表本身。
        assert!(safe_name(DType::Q8_0).is_none());
        assert!(from_safe_name("BOGUS").is_none());
    });
}
