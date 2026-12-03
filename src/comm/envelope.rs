//! RPC 消息信封：自描述路由 + 序号 + 语义类型 + 裸载荷的线帧编解码。
//!
//! 与 [`crate::comm::frame::TensorFrame`] 分层：张量帧只描述载荷精度 / 形状 / 字节；
//! 信封负责消息路由（`src` / `dst`）、序号、语义类型与错误体，载荷字节由上层张量帧
//! 或其他线格式填入。无第三方 RPC 依赖，全小端、游标逐项读取。

use crate::std::error::FrameError;

/// 线帧魔数（小端 `LLMB`）；收到不符的字节显式拒绝。
const WIRE_MAGIC: u32 = 0x4C4C4D42;
/// 协议版本号；不匹配显式拒绝，不在解析期做静默降级。
const WIRE_VERSION: u32 = 1;

/// 消息语义类型封闭轴。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum MessageKind {
    /// 普通请求。
    #[default]
    Request = 1,
    /// 请求应答。
    Response = 2,
    /// 错误应答（载荷为错误码 + 文案）。
    Error = 3,
    /// 建链握手。
    Hello = 4,
    /// 优雅关闭。
    Close = 5,
    /// 屏障同步。
    Barrier = 6,
    /// 全归约。
    AllReduce = 7,
    /// 全收集。
    AllGather = 8,
    /// 归约散列。
    ReduceScatter = 9,
    /// 广播。
    Broadcast = 10,
}

crate::name_enum!(MessageKind {
    Request => "request",
    Response => "response",
    Error => "error",
    Hello => "hello",
    Close => "close",
    Barrier => "barrier",
    AllReduce => "all_reduce",
    AllGather => "all_gather",
    ReduceScatter => "reduce_scatter",
    Broadcast => "broadcast",
});

impl MessageKind {
    /// 线协议数值标签。
    fn tag(self) -> u32 {
        self as u32
    }

    fn from_tag(tag: u32) -> Option<Self> {
        Some(match tag {
            1 => Self::Request,
            2 => Self::Response,
            3 => Self::Error,
            4 => Self::Hello,
            5 => Self::Close,
            6 => Self::Barrier,
            7 => Self::AllReduce,
            8 => Self::AllGather,
            9 => Self::ReduceScatter,
            10 => Self::Broadcast,
            _ => return None,
        })
    }
}

/// 一条自描述 RPC 信封：路由坐标 + 序号 + 类型 + 裸载荷。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Envelope {
    /// 消息序号（请求 / 应答配对键）。
    pub id: u64,
    /// 发送方 rank。
    pub src: u32,
    /// 接收方 rank。
    pub dst: u32,
    pub kind: MessageKind,
    /// 裸载荷（张量帧或错误体等由上层约定）。
    pub payload: Vec<u8>,
}

impl Envelope {
    /// 构造错误应答：`resp_to` 复用请求序号，载荷 = 错误码(u32 LE) + UTF-8 文案。
    pub fn error(resp_to: u64, src: u32, dst: u32, code: u32, message: &str) -> Self {
        let mut payload = Vec::with_capacity(4 + message.len());
        payload.extend(code.to_le_bytes());
        payload.extend_from_slice(message.as_bytes());
        Self {
            id: resp_to,
            src,
            dst,
            kind: MessageKind::Error,
            payload,
        }
    }

    /// 解析错误体；非 [`MessageKind::Error`] 或载荷过短返回 `None`。
    pub fn error_body(&self) -> Option<(u32, String)> {
        if self.kind != MessageKind::Error || self.payload.len() < 4 {
            return None;
        }
        let code = u32::from_le_bytes(self.payload[..4].try_into().ok()?);
        let message = String::from_utf8_lossy(&self.payload[4..]).into_owned();
        Some((code, message))
    }

    /// 序列化为自描述字节帧。
    pub fn encode(&self) -> Result<Vec<u8>, FrameError> {
        let mut out = Vec::with_capacity(36 + self.payload.len());
        out.extend(WIRE_MAGIC.to_le_bytes());
        out.extend(WIRE_VERSION.to_le_bytes());
        out.extend(self.id.to_le_bytes());
        out.extend(self.src.to_le_bytes());
        out.extend(self.dst.to_le_bytes());
        out.extend(self.kind.tag().to_le_bytes());
        out.extend((self.payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.payload);
        Ok(out)
    }

    /// 从字节游标解码一帧；返回信封与消费字节数。
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize), FrameError> {
        let mut at = 0usize;
        let magic = read_u32(bytes, &mut at)?;
        if magic != WIRE_MAGIC {
            return Err(FrameError::Format("envelope magic mismatch".into()));
        }
        let version = read_u32(bytes, &mut at)?;
        if version != WIRE_VERSION {
            return Err(FrameError::Format(format!(
                "envelope version {version} unsupported"
            )));
        }
        let id = read_u64(bytes, &mut at)?;
        let src = read_u32(bytes, &mut at)?;
        let dst = read_u32(bytes, &mut at)?;
        let kind_tag = read_u32(bytes, &mut at)?;
        let kind = MessageKind::from_tag(kind_tag)
            .ok_or_else(|| FrameError::Format("envelope unknown kind".into()))?;
        let payload_len = read_u64(bytes, &mut at)? as usize;
        let end = at
            .checked_add(payload_len)
            .ok_or_else(|| FrameError::Format("envelope overflow".into()))?;
        let payload = bytes
            .get(at..end)
            .ok_or_else(|| FrameError::Format("envelope truncated".into()))?
            .to_vec();
        Ok((
            Self {
                id,
                src,
                dst,
                kind,
                payload,
            },
            end,
        ))
    }
}

fn read_u32(bytes: &[u8], at: &mut usize) -> Result<u32, FrameError> {
    let end = at
        .checked_add(4)
        .ok_or_else(|| FrameError::Format("envelope overflow".into()))?;
    let chunk = bytes
        .get(*at..end)
        .ok_or_else(|| FrameError::Format("envelope truncated".into()))?;
    *at = end;
    Ok(u32::from_le_bytes(chunk.try_into().unwrap()))
}

fn read_u64(bytes: &[u8], at: &mut usize) -> Result<u64, FrameError> {
    let end = at
        .checked_add(8)
        .ok_or_else(|| FrameError::Format("envelope overflow".into()))?;
    let chunk = bytes
        .get(*at..end)
        .ok_or_else(|| FrameError::Format("envelope truncated".into()))?;
    *at = end;
    Ok(u64::from_le_bytes(chunk.try_into().unwrap()))
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(envelope_roundtrip_preserves_routing_and_payload, [] {
        let env = Envelope {
            id: 42,
            src: 1,
            dst: 2,
            kind: MessageKind::AllReduce,
            payload: vec![9, 8, 7],
        };
        let bytes = env.encode().expect("encode");
        let (decoded, consumed) = Envelope::decode(&bytes).expect("decode");
        assert_eq!(consumed, bytes.len());
        assert_eq!(decoded, env);
    });

    crate::rstest!(envelope_decodes_first_frame_from_concatenated_stream, [] {
        let a = Envelope {
            id: 1,
            src: 0,
            dst: 1,
            kind: MessageKind::Request,
            payload: vec![1],
        };
        let b = Envelope {
            id: 2,
            src: 1,
            dst: 0,
            kind: MessageKind::Response,
            payload: vec![2, 2],
        };
        let mut stream = a.encode().expect("a");
        stream.extend(b.encode().expect("b"));
        let (first, consumed) = Envelope::decode(&stream).expect("first");
        assert_eq!(first, a);
        let (second, _) = Envelope::decode(&stream[consumed..]).expect("second");
        assert_eq!(second, b);
    });

    crate::rstest!(envelope_rejects_bad_magic_and_version, [] {
        let mut bytes = Envelope {
            id: 0,
            src: 0,
            dst: 0,
            kind: MessageKind::Request,
            payload: Vec::new(),
        }
        .encode()
        .expect("encode");
        bytes[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        assert!(Envelope::decode(&bytes).is_err());

        let mut other = bytes;
        other[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(Envelope::decode(&other).is_err());
    });

    crate::rstest!(envelope_rejects_unknown_kind_and_truncated_payload, [] {
        let mut bytes = Envelope {
            id: 0,
            src: 0,
            dst: 0,
            kind: MessageKind::Request,
            payload: vec![5, 6],
        }
        .encode()
        .expect("encode");
        // kind 偏移：magic(4)+version(4)+id(8)+src(4)+dst(4)=24。
        bytes[24..28].copy_from_slice(&777u32.to_le_bytes());
        assert!(Envelope::decode(&bytes).is_err());

        let good = Envelope {
            id: 3,
            src: 0,
            dst: 1,
            kind: MessageKind::Request,
            payload: vec![1, 2, 3],
        }
        .encode()
        .expect("encode");
        assert!(Envelope::decode(&good[..good.len() - 1]).is_err());
    });

    crate::rstest!(envelope_error_body_roundtrip, [] {
        let env = Envelope::error(7, 2, 0, 13, "world mismatch");
        let bytes = env.encode().expect("encode");
        let (decoded, _) = Envelope::decode(&bytes).expect("decode");
        assert_eq!(decoded.error_body(), Some((13, "world mismatch".into())));
        let plain = Envelope {
            id: 1,
            src: 0,
            dst: 1,
            kind: MessageKind::Request,
            payload: vec![1],
        };
        assert!(plain.error_body().is_none());
    });

    crate::rstest!(message_kind_name_roundtrip, [] {
        for kind in [
            MessageKind::Request,
            MessageKind::Response,
            MessageKind::Error,
            MessageKind::Hello,
            MessageKind::Close,
            MessageKind::Barrier,
            MessageKind::AllReduce,
            MessageKind::AllGather,
            MessageKind::ReduceScatter,
            MessageKind::Broadcast,
        ] {
            assert_eq!(MessageKind::from_name(kind.as_str()), Some(kind));
        }
    });
}
