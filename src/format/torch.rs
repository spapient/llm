//! torch `.bin` / `.pth` 检查点：ZIP 容器 + pickle 重建栈机，存储字节按张量 offset/len
//! 切片物化主机视图。读取重建 `_rebuild_tensor_v2` 张量；写出按同一受限 pickle 线序装配
//! `data.pkl` 与 `data/<key>` 存储条目，精度限于 storage 映射清单。

use crate::format::pickle::{run as rebuild, write as write_pickle, PickleEntry};
use crate::format::view_from_bytes;
use crate::format::{view_host_bytes, zip, WeightFormat};
use crate::std::error::{FrameError, Result};
use crate::weight::{FormatKind, WeightBag, WeightEntry};

pub(crate) struct TorchFormat;

impl WeightFormat for TorchFormat {
    fn kind(&self) -> FormatKind {
        FormatKind::Torch
    }

    fn read(&self, bytes: &[u8]) -> Result<WeightBag> {
        let zip = zip::Zip::parse(bytes)?;
        let pkl = zip.data_suffix("data.pkl")?;
        let tensors = rebuild(pkl)?;
        if tensors.is_empty() {
            return Err(FrameError::Format("torch: no rebuilt tensor".into()));
        }
        let mut bag = WeightBag::new(FormatKind::Torch);
        for tensor in tensors {
            let storage = zip.storage_bytes(&tensor.storage_key)?;
            let end = tensor
                .offset
                .checked_add(tensor.len)
                .ok_or_else(|| FrameError::Format("torch: range overflow".into()))?;
            let slice = storage
                .get(tensor.offset..end)
                .ok_or_else(|| {
                    FrameError::Format(format!("torch: storage '{}' truncated", tensor.storage_key))
                })?
                .to_vec();
            let view = view_from_bytes(tensor.dtype, &tensor.shape, slice)?;
            bag.insert(tensor.name.clone(), WeightEntry::new(view))?;
        }
        Ok(bag)
    }

    fn write(&self, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
        let mut pickles = Vec::new();
        let mut storage: Vec<(String, Vec<u8>)> = Vec::new();
        for (name, entry) in bag.entries() {
            let view = &entry.tensor;
            let bytes = view_host_bytes(view)?.to_vec();
            let key = pickles.len().to_string();
            pickles.push(PickleEntry {
                name: name.clone(),
                dtype: view.dtype(),
                shape: view.shape().dims().to_vec(),
                storage_key: key.clone(),
            });
            storage.push((format!("data/{key}"), bytes));
        }
        if pickles.is_empty() {
            return Err(FrameError::Format("torch: empty checkpoint".into()));
        }
        let pkl = write_pickle(&pickles)?;
        let mut archive: Vec<(&str, &[u8])> = vec![("data.pkl", &pkl)];
        for (name, bytes) in &storage {
            archive.push((name.as_str(), bytes.as_slice()));
        }
        *out = zip::build_stored(&archive);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::read_f32;

    crate::rstest!(torch_format_kind, [] {
        assert_eq!(TorchFormat.kind(), FormatKind::Torch);
    });

    crate::rstest!(torch_checkpoint_roundtrip, [] {
        let view = crate::test::fixture_f32(&[2], &[1.0, 2.0]);
        let mut bag = WeightBag::new(FormatKind::Torch);
        bag.insert("w", WeightEntry::new(view)).expect("insert");
        let mut out = Vec::new();
        TorchFormat.write(&bag, &mut out).expect("torch write");
        let back = TorchFormat.read(&out).expect("torch read");
        assert_eq!(
            read_f32(&back.get("w").expect("entry").tensor),
            vec![1.0, 2.0]
        );
    });

    crate::rstest!(torch_multi_entry_roundtrip, [] {
        let mut bag = WeightBag::new(FormatKind::Torch);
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
        TorchFormat.write(&bag, &mut out).expect("torch write");
        let back = TorchFormat.read(&out).expect("torch read");
        assert_eq!(back.entry_count(), 2);
        assert_eq!(read_f32(&back.get("a").expect("entry").tensor), vec![3.0, 4.0]);
        assert_eq!(read_f32(&back.get("b").expect("entry").tensor), vec![5.0]);
    });

    crate::rstest!(torch_bool_roundtrip, [] {
        let storage = crate::storage::Storage::from_host(
            vec![1u8, 0, 1],
            crate::dtype::DType::Bool,
            crate::device::DeviceId::cpu(),
        );
        let view = crate::tensor::TensorView::contiguous(
            storage,
            crate::std::shape::Shape::new(&[3]),
        )
        .expect("view");
        let mut bag = WeightBag::new(FormatKind::Torch);
        bag.insert("flag", WeightEntry::new(view)).expect("insert");
        let mut out = Vec::new();
        TorchFormat.write(&bag, &mut out).expect("torch write");
        let back = TorchFormat.read(&out).expect("torch read");
        let bytes = back
            .get("flag")
            .expect("entry")
            .tensor
            .storage()
            .host_bytes()
            .expect("host bytes");
        assert_eq!(bytes, &[1u8, 0, 1]);
    });

    crate::rstest!(torch_archive_roundtrip, [] {
        // data.pkl: protocol 2 OrderedDict，键 `w` 指向 storage 0 的 2 元素 F32 段。
        let pkl = torch_pkl("w", 0, &[2]);
        let storage: Vec<u8> = [1.0f32, 2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let archive = zip_archive(&[("data.pkl", &pkl), ("data/0", &storage)]);
        let bag = TorchFormat.read(&archive).expect("torch read");
        assert_eq!(bag.entry_count(), 1);
        let view = bag.get("w").expect("entry").tensor.clone();
        assert_eq!(read_f32(&view), vec![1.0, 2.0]);
    });

    /// 构造协议 2 pickle：OrderedDict { key: rebuild_tensor_v2(storage(0, FloatStorage), 0, [2], [2]) }。
    fn torch_pkl(key: &str, storage: u32, shape: &[usize]) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(0x80);
        out.push(2);
        // OrderedDict()：全局 + 空参数元组 + REDUCE。
        out.push(b'c');
        out.extend_from_slice(b"collections\n");
        out.extend_from_slice(b"OrderedDict\n");
        out.push(b'(');
        out.push(b't');
        out.push(b'R');
        out.push(b'q');
        out.push(0);
        out.push(b'\x8c');
        out.push(key.len() as u8);
        out.extend_from_slice(key.as_bytes());
        out.push(b'q');
        out.push(1);
        out.push(b'c');
        out.extend_from_slice(b"torch._utils\n");
        out.extend_from_slice(b"_rebuild_tensor_v2\n");
        out.push(b'q');
        out.push(2);
        out.push(b'(');
        // persistent id 元组先入栈，再由 BINPERSID 消费。
        out.push(b'(');
        out.push(b'\x8c');
        out.push(7);
        out.extend_from_slice(b"storage");
        out.push(b'c');
        out.extend_from_slice(b"torch\n");
        out.extend_from_slice(b"FloatStorage\n");
        let storage_id = storage.to_string();
        out.push(b'\x8c');
        out.push(storage_id.len() as u8);
        out.extend_from_slice(storage_id.as_bytes());
        out.push(b't');
        out.push(b'Q');
        out.push(b'K');
        out.push(0);
        out.push(b'(');
        for dim in shape {
            out.push(b'J');
            out.extend_from_slice(&(*dim as i32).to_le_bytes());
        }
        out.push(b't');
        // 连续布局：内层步长 1，外层按形状递减；单维形状步长恒为 1。
        out.push(b'(');
        if shape.len() == 1 {
            out.push(b'J');
            out.extend_from_slice(&1i32.to_le_bytes());
        } else {
            for dim in shape {
                out.push(b'J');
                out.extend_from_slice(&(*dim as i32).to_le_bytes());
            }
        }
        out.push(b't');
        out.push(b'\x88');
        out.push(b'\x89');
        out.push(b't');
        out.push(b'R');
        out.push(b's');
        out.push(b'.');
        out
    }

    /// 最小 STORED ZIP：手工本地头 + EOCD（测试夹具，不参与生产打包路径）。
    fn zip_archive(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        let mut central = Vec::new();
        let mut offset = 0u32;
        for (name, data) in entries {
            let name_bytes = name.as_bytes();
            let local: [u8; 30] = {
                let mut h = [0u8; 30];
                h[0..4].copy_from_slice(&0x0403_4B50u32.to_le_bytes());
                h[4..6].copy_from_slice(&20u16.to_le_bytes());
                h[8..10].copy_from_slice(&0u16.to_le_bytes());
                h[10..12].copy_from_slice(&0u16.to_le_bytes());
                h[12..14].copy_from_slice(&0u16.to_le_bytes());
                h[26..28].copy_from_slice(&(name_bytes.len() as u16).to_le_bytes());
                h[28..30].copy_from_slice(&0u16.to_le_bytes());
                h
            };
            body.extend_from_slice(&local);
            body.extend_from_slice(name_bytes);
            body.extend_from_slice(data);

            let mut cd = [0u8; 46];
            cd[0..4].copy_from_slice(&0x0201_4B50u32.to_le_bytes());
            cd[4..6].copy_from_slice(&20u16.to_le_bytes());
            cd[10..12].copy_from_slice(&0u16.to_le_bytes());
            cd[20..24].copy_from_slice(&(data.len() as u32).to_le_bytes());
            cd[28..30].copy_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            cd[42..46].copy_from_slice(&offset.to_le_bytes());
            central.extend_from_slice(&cd);
            central.extend_from_slice(name_bytes);
            offset = body.len() as u32;
        }
        let mut eocd = [0u8; 22];
        eocd[0..4].copy_from_slice(&0x0605_4B50u32.to_le_bytes());
        eocd[10..12].copy_from_slice(&(entries.len() as u16).to_le_bytes());
        eocd[12..16].copy_from_slice(&(central.len() as u32).to_le_bytes());
        eocd[16..20].copy_from_slice(&(body.len() as u32).to_le_bytes());
        body.extend_from_slice(&central);
        body.extend_from_slice(&eocd);
        body
    }
}
