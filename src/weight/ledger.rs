//! 无损账本 sidecar：包级度量 + 条目级几何 / 字节登记，JSON 装配与往返对账。
//!
//! 账本是独立于权重档案的只读核对件：落盘侧把 [`WeightBag`] 现算的度量与条目几何序列化为
//! 确定性 JSON（键排序，同份数据产出同份字节）；装载侧逐条对账条目名、精度、形状、元素数与
//! 驻留字节，任一不符即 fail-closed。不引 serde，复用 [`crate::std::json`]。
//!
//! 账本只登记可从权重包现算的几何事实，不记逐位哈希；逐位完整性由格式层校验和 / Merkle 承担。

use crate::std::error::{FrameError, Result};
use crate::std::json::{encode, parse, Json};
use crate::weight::{entry_bytes, WeightBag};

/// 台账条目：名字、精度名、形状、元素数与驻留字节。
fn tensor_item(name: &str, entry: &crate::weight::WeightEntry) -> Result<Json> {
    let view = &entry.tensor;
    let numel = view.numel_checked()?;
    let shape: Vec<Json> = view
        .shape()
        .dims()
        .iter()
        .map(|dim| Json::Num(*dim as f64))
        .collect();
    let mut fields: Vec<(String, Json)> = vec![
        ("name".into(), Json::Str(name.to_string())),
        ("dtype".into(), Json::Str(view.dtype().as_str().into())),
        ("shape".into(), Json::Arr(shape)),
        ("numel".into(), Json::Num(numel as f64)),
        ("bytes".into(), Json::Num(entry_bytes(entry) as f64)),
    ];
    if let Some(quant) = &entry.quant {
        fields.push(("group_size".into(), Json::Num(quant.group_size as f64)));
        fields.push(("block_len".into(), Json::Num(quant.block_len as f64)));
        fields.push(("block_bytes".into(), Json::Num(quant.block_bytes as f64)));
    }
    Ok(Json::Obj(fields.into_iter().collect()))
}

/// 由权重包装配账本 JSON：包级度量 + 逐条张量几何。
pub fn ledger_json(bag: &WeightBag) -> Result<Json> {
    let metrics = bag.metrics()?;
    let mut tensors = Vec::with_capacity(bag.entry_count());
    for (name, entry) in bag.entries() {
        tensors.push(tensor_item(name, entry)?);
    }
    Ok(Json::Obj(
        [
            ("entries".into(), Json::Num(metrics.entries() as f64)),
            ("params".into(), Json::Num(metrics.params() as f64)),
            (
                "artifact_bytes".into(),
                Json::Num(metrics.artifact_bytes() as f64),
            ),
            (
                "fp16_reference_bytes".into(),
                Json::Num(metrics.fp16_reference_bytes() as f64),
            ),
            ("lossless".into(), Json::Bool(metrics.lossless())),
            ("e8_pass".into(), Json::Bool(metrics.e8_pass())),
            ("tensors".into(), Json::Arr(tensors)),
        ]
        .into_iter()
        .collect(),
    ))
}

/// 序列化为确定性 JSON 文本（键排序，同份数据产出同份字节）。
pub fn encode_ledger(bag: &WeightBag) -> Result<String> {
    Ok(encode(&ledger_json(bag)?))
}

fn ledger_num(ledger: &Json, key: &str) -> Result<usize> {
    ledger
        .get(key)
        .and_then(Json::as_usize)
        .ok_or_else(|| FrameError::Format(format!("ledger: '{key}' missing or not integer")))
}

fn ledger_bool(ledger: &Json, key: &str) -> Result<bool> {
    match ledger.get(key) {
        Some(Json::Bool(flag)) => Ok(*flag),
        _ => Err(FrameError::Format(format!(
            "ledger: '{key}' missing or not boolean"
        ))),
    }
}

/// 对账权重包与账本：包级度量逐项相等；台账张量名集合一致，逐条精度 / 形状 / 元素数 / 字节相符。
///
/// # Errors
/// 缺字段、类型不符、包级度量漂移或条目几何 / 集合不一致时返回 [`FrameError::Format`]。
pub fn verify(bag: &WeightBag, ledger: &Json) -> Result<()> {
    let metrics = bag.metrics()?;

    if ledger_num(ledger, "entries")? != metrics.entries() {
        return Err(FrameError::Format("ledger: entries drift".into()));
    }
    if ledger_num(ledger, "params")? != metrics.params() as usize {
        return Err(FrameError::Format("ledger: params drift".into()));
    }
    if ledger_num(ledger, "artifact_bytes")? != metrics.artifact_bytes() as usize {
        return Err(FrameError::Format("ledger: artifact bytes drift".into()));
    }
    if ledger_bool(ledger, "lossless")? != metrics.lossless() {
        return Err(FrameError::Format("ledger: lossless flag drift".into()));
    }

    let tensors = ledger
        .get("tensors")
        .and_then(Json::as_arr)
        .ok_or_else(|| FrameError::Format("ledger: tensors missing or not array".into()))?;
    if tensors.len() != bag.entry_count() {
        return Err(FrameError::Format("ledger: tensor count drift".into()));
    }

    for item in tensors {
        let name = item
            .get("name")
            .and_then(Json::as_str)
            .ok_or_else(|| FrameError::Format("ledger: tensor name missing".into()))?;
        let entry = bag
            .get(name)
            .ok_or_else(|| FrameError::Format(format!("ledger: unknown tensor '{name}'")))?;
        let view = &entry.tensor;

        let dtype = item
            .get("dtype")
            .and_then(Json::as_str)
            .ok_or_else(|| FrameError::Format(format!("ledger: dtype missing for '{name}'")))?;
        if dtype != view.dtype().as_str() {
            return Err(FrameError::Format(format!("ledger: dtype drift '{name}'")));
        }
        let shape: Vec<usize> = item
            .get("shape")
            .and_then(Json::as_arr)
            .ok_or_else(|| FrameError::Format(format!("ledger: shape missing for '{name}'")))?
            .iter()
            .map(Json::as_usize)
            .collect::<Option<_>>()
            .ok_or_else(|| FrameError::Format(format!("ledger: shape not ints '{name}'")))?;
        if shape != view.shape().dims() {
            return Err(FrameError::Format(format!("ledger: shape drift '{name}'")));
        }
        if ledger_num(item, "numel")? != view.numel_checked()? {
            return Err(FrameError::Format(format!("ledger: numel drift '{name}'")));
        }
        if ledger_num(item, "bytes")? != entry_bytes(entry) {
            return Err(FrameError::Format(format!("ledger: bytes drift '{name}'")));
        }
        if let Some(quant) = &entry.quant {
            let block_len = item.get("block_len").and_then(Json::as_usize);
            let block_bytes = item.get("block_bytes").and_then(Json::as_usize);
            if block_len != Some(quant.block_len) || block_bytes != Some(quant.block_bytes) {
                return Err(FrameError::Format(format!(
                    "ledger: quant layout drift '{name}'"
                )));
            }
        }
    }
    Ok(())
}

/// 对账权重包与账本 JSON 文本；解析失败归格式错误。
pub fn verify_ledger(bag: &WeightBag, text: &str) -> Result<()> {
    let ledger = parse(text)?;
    verify(bag, &ledger)
}

/// 包内几何自洽对账：主机可读条目逐条核对驻留段长与精度 × 形状推算字节一致；
/// 设备侧条目无主机字节，跳过段长核对（驻留长度回退几何推算）。
///
/// 这是不依赖线格式校验和字段位的中性完整性自检：ST / GGUF 等外部格式头部不携带
/// 条目校验和字段，谎报段长在此处被几何对账兜底；逐位篡改仍由格式层 FNV / CRC / Merkle 承担。
///
/// # Errors
/// 主机段长与几何字节不符、形状 / 元素数溢出时返回 [`FrameError::Format`]。
pub fn check_geometry(bag: &WeightBag) -> Result<()> {
    for (name, entry) in bag.entries() {
        let view = &entry.tensor;
        let numel = view.numel_checked()?;
        let geometry = view.dtype().byte_len(numel);
        if let Some(host) = view.storage().host_bytes() {
            if host.len() != geometry {
                return Err(FrameError::Format(format!(
                    "weight: entry '{name}' host bytes {} != geometry {geometry}",
                    host.len()
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;
    use crate::test::{fixture_f32, read_f32};
    use crate::weight::{FormatKind, QuantMeta, WeightEntry};

    fn bag() -> WeightBag {
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert("w.a", WeightEntry::new(fixture_f32(&[2], &[1.0, 2.0])))
            .expect("valid name");
        bag.insert("w.b", WeightEntry::new(fixture_f32(&[3], &[3.0, 4.0, 5.0])))
            .expect("valid name");
        bag
    }

    crate::rstest!(ledger_roundtrips_and_verifies, [] {
        let bag = bag();
        let text = encode_ledger(&bag).expect("encode");
        verify_ledger(&bag, &text).expect("verify self");
        // 确定性：同份数据两次序列化字节一致。
        assert_eq!(encode_ledger(&bag).expect("encode"), text);
    });

    crate::rstest!(ledger_rejects_drifted_entry_bytes, [] {
        let bag = bag();
        let text = encode_ledger(&bag).expect("encode");
        let mutated = text.replace("\"w.b\"", "\"w.c\"");
        assert!(verify_ledger(&bag, &mutated).is_err());
    });

    crate::rstest!(ledger_matches_host_values, [] {
        let bag = bag();
        let ledger = ledger_json(&bag).expect("json");
        assert_eq!(ledger.get("entries").and_then(Json::as_usize), Some(2));
        assert_eq!(ledger.get("params").and_then(Json::as_usize), Some(5));
        let tensors = ledger.get("tensors").and_then(Json::as_arr).expect("arr");
        assert_eq!(tensors.len(), 2);
        let first = tensors
            .iter()
            .find(|item| item.get("name").and_then(Json::as_str) == Some("w.a"))
            .expect("w.a entry");
        let view = bag.get("w.a").expect("entry");
        assert_eq!(read_f32(&view.tensor), vec![1.0, 2.0]);
        assert_eq!(
            first.get("numel").and_then(Json::as_usize),
            Some(view.tensor.numel_checked().expect("numel"))
        );
    });

    crate::rstest!(geometry_check_passes_self_consistent_entries, [] {
        assert!(check_geometry(&bag()).is_ok());
    });

    crate::rstest!(geometry_check_rejects_host_length_mismatch, [] {
        use crate::device::DeviceId;
        use crate::dtype::DType;
        use crate::shape::Shape;
        use crate::storage::Storage;
        use crate::tensor::TensorView;

        // 主机段 3 字节，形状声明 2 个 I8（几何 2 字节）：段长谎报被几何对账拒绝。
        let storage = Storage::from_host(vec![1u8, 2, 3], DType::I8, DeviceId::cpu());
        let view = TensorView::contiguous(storage, Shape::new(&[2])).expect("view");
        let mut bag = WeightBag::new(FormatKind::L2m);
        bag.insert("bad", WeightEntry::new(view)).expect("entry");
        assert!(check_geometry(&bag).is_err());
    });

    crate::rstest!(ledger_records_and_verifies_quant_layout_fingerprint, [] {
        let mut bag = WeightBag::new(FormatKind::L2m);
        let mut entry = WeightEntry::new(fixture_f32(&[32], &[1.0; 32]));
        entry.quant = QuantMeta::for_dtype(DType::Q8_0, 64);
        bag.insert("w.q", entry).expect("q");

        let text = encode_ledger(&bag).expect("encode");
        verify_ledger(&bag, &text).expect("verify self");

        // 篡改块字节指纹：34 → 33，布局漂移须被对账拒绝。
        let mutated = text.replace("\"block_bytes\":34", "\"block_bytes\":33");
        assert_ne!(mutated, text);
        assert!(verify_ledger(&bag, &mutated).is_err());
    });
}
