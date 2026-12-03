//! 张量线帧：跨节点 RPC / 通道传输的自描述字节帧。
//!
//! 布局（全小端，无帧头魔数，接收方按游标逐项读取）：
//! `dtype_tag(u32) · rank(u32) · dim[rank](u32) · payload_len(u64) · payload`。
//! 帧只承载主机连续缓冲；设备侧句柄须先物化到主机再入帧。

use crate::api::contract::Result;
use crate::device::DeviceId;
use crate::dtype::DType;
use crate::shape::Shape;
use crate::std::error::FrameError;
use crate::storage::Storage;
use crate::tensor::TensorView;

/// 自描述张量帧：精度 + 形状 + 主机载荷字节。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorFrame {
    pub dtype: DType,
    pub dims: Vec<usize>,
    pub bytes: Vec<u8>,
}

/// 通信线支持的精度标签；量化块类型与未列窄类型在帧边界显式拒绝。
fn tag_of(dtype: DType) -> Option<u32> {
    Some(match dtype {
        DType::F32 => 1,
        DType::F64 => 2,
        DType::F16 => 3,
        DType::BF16 => 4,
        DType::I8 => 5,
        DType::I32 => 6,
        DType::I64 => 7,
        DType::U8 => 8,
        _ => return None,
    })
}

fn dtype_of(tag: u32) -> Result<DType> {
    Ok(match tag {
        1 => DType::F32,
        2 => DType::F64,
        3 => DType::F16,
        4 => DType::BF16,
        5 => DType::I8,
        6 => DType::I32,
        7 => DType::I64,
        8 => DType::U8,
        _ => return Err(FrameError::UnsupportedDtype("wire dtype tag")),
    })
}

fn read_u32(bytes: &[u8], at: &mut usize) -> Result<u32> {
    let end = at
        .checked_add(4)
        .ok_or_else(|| FrameError::Format("wire frame overflow".into()))?;
    let chunk = bytes
        .get(*at..end)
        .ok_or_else(|| FrameError::Format("wire frame truncated".into()))?;
    *at = end;
    Ok(u32::from_le_bytes(chunk.try_into().unwrap()))
}

fn read_u64(bytes: &[u8], at: &mut usize) -> Result<u64> {
    let end = at
        .checked_add(8)
        .ok_or_else(|| FrameError::Format("wire frame overflow".into()))?;
    let chunk = bytes
        .get(*at..end)
        .ok_or_else(|| FrameError::Format("wire frame truncated".into()))?;
    *at = end;
    Ok(u64::from_le_bytes(chunk.try_into().unwrap()))
}

impl TensorFrame {
    /// 由连续主机视图装配帧；非连续视图先物化，设备 / 惰性存储无主机字节时拒绝。
    pub fn from_view(view: &TensorView) -> Result<Self> {
        let dtype = view.dtype();
        if tag_of(dtype).is_none() {
            return Err(FrameError::UnsupportedDtype("wire dtype"));
        }
        let cont = view.to_contiguous()?;
        let bytes = cont
            .storage()
            .host_bytes()
            .ok_or_else(|| FrameError::InvalidState("frame: foreign device storage".into()))?
            .to_vec();
        Ok(Self {
            dtype,
            dims: cont.shape().dims().to_vec(),
            bytes,
        })
    }

    /// 序列化为自描述字节帧。
    pub fn encode(&self) -> Result<Vec<u8>> {
        let tag = tag_of(self.dtype).ok_or(FrameError::UnsupportedDtype("wire dtype"))?;
        let mut out = Vec::with_capacity(16 + self.dims.len() * 4 + self.bytes.len());
        out.extend(tag.to_le_bytes());
        out.extend((self.dims.len() as u32).to_le_bytes());
        for &d in &self.dims {
            out.extend((d as u32).to_le_bytes());
        }
        out.extend((self.bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.bytes);
        Ok(out)
    }

    /// 从字节游标解码一帧；返回帧与消费字节数。
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize)> {
        let mut at = 0usize;
        let tag = read_u32(bytes, &mut at)?;
        let rank = read_u32(bytes, &mut at)? as usize;
        let mut dims = Vec::with_capacity(rank);
        for _ in 0..rank {
            dims.push(read_u32(bytes, &mut at)? as usize);
        }
        let payload_len = read_u64(bytes, &mut at)? as usize;
        let end = at
            .checked_add(payload_len)
            .ok_or_else(|| FrameError::Format("wire frame overflow".into()))?;
        let payload = bytes
            .get(at..end)
            .ok_or_else(|| FrameError::Format("wire frame truncated".into()))?
            .to_vec();
        let frame = Self {
            dtype: dtype_of(tag)?,
            dims,
            bytes: payload,
        };
        Ok((frame, end))
    }

    /// 在指定设备上还原连续视图。
    pub fn to_view(&self, device: &DeviceId) -> Result<TensorView> {
        let storage = Storage::from_host(self.bytes.clone(), self.dtype, device.clone());
        TensorView::contiguous(storage, Shape::new(&self.dims))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::fixture_f32;

    crate::rstest!(frame_roundtrip_preserves_shape_and_values, [] {
        let view = fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let frame = TensorFrame::from_view(&view).expect("frame");
        let bytes = frame.encode().expect("encode");
        let (decoded, consumed) = TensorFrame::decode(&bytes).expect("decode");
        assert_eq!(consumed, bytes.len());
        assert_eq!(decoded.dims, vec![2, 3]);
        assert_eq!(decoded.dtype, DType::F32);
        let out = decoded.to_view(&DeviceId::cpu()).expect("view");
        assert_eq!(crate::test::read_f32(&out), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    });

    crate::rstest!(frame_decode_rejects_truncated_payload, [] {
        let view = fixture_f32(&[2], &[1.0, 2.0]);
        let bytes = TensorFrame::from_view(&view).expect("frame").encode().expect("encode");
        assert!(TensorFrame::decode(&bytes[..bytes.len() - 2]).is_err());
    });

    crate::rstest!(frame_rejects_unsupported_dtype_tag, [] {
        let mut bytes = Vec::new();
        bytes.extend(99u32.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        assert!(TensorFrame::decode(&bytes).is_err());
    });
}
