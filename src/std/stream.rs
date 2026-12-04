//! 流读写与长度前缀帧叶子原语。
//!
//! 通信 RPC 与推理服务 TCP 传输共用本模块的阻塞定长读写、全量写入与 `u64` 小端长度前缀帧；
//! 上层线格式（信封 / 张量帧 / 协议 DTO）只负责自身字节编解码，不在各自文件内抄流阻塞读写与
//! 前缀分块。读取 / 写入经泛型 [`Read`] / [`Write`] 装箱，不绑定具体流类型。

use crate::std::error::{FrameError, Result};
use std::io::{Read, Write};

/// 从流读满缓冲区；短读 / 中断映射为内部错误。
pub(crate) fn read_exact<R: Read>(stream: &mut R, buf: &mut [u8]) -> Result<()> {
    stream
        .read_exact(buf)
        .map_err(|e| FrameError::Internal(format!("stream: {e}")))
}

/// 把缓冲区全量写入流；短写映射为内部错误。
pub fn write_all<W: Write>(stream: &mut W, buf: &[u8]) -> Result<()> {
    stream
        .write_all(buf)
        .map_err(|e| FrameError::Internal(format!("stream: {e}")))
}

/// 发送一帧：`payload_len(u64 LE) · payload`。
pub fn write_prefixed<W: Write>(stream: &mut W, payload: &[u8]) -> Result<()> {
    write_all(stream, &(payload.len() as u64).to_le_bytes())?;
    write_all(stream, payload)
}

/// 接收一帧：先读 `u64` 小端长度，再读对应载荷；长度截断 / 流中断回内部错误。
pub fn read_prefixed<R: Read>(stream: &mut R) -> Result<Vec<u8>> {
    let mut len_buf = [0u8; 8];
    read_exact(stream, &mut len_buf)?;
    let len = u64::from_le_bytes(len_buf) as usize;
    let mut payload = vec![0u8; len];
    read_exact(stream, &mut payload)?;
    Ok(payload)
}

/// 逐字节读到头结束标记 `\r\n\r\n`；超 `limit` 字节拒绝。`label` 进 IO / 超限错误前缀。
/// HTTP 响应头（remote 客户端）与 HTTP 请求头（serve 服务端）读取共用本基座。
pub fn read_head(read: &mut dyn Read, limit: usize, label: &str) -> Result<Vec<u8>> {
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        Read::read_exact(read, &mut byte)
            .map_err(|err| FrameError::Format(format!("{label}: read head {err}")))?;
        head.push(byte[0]);
        if head.len() >= 4 && head[head.len() - 4..].eq(b"\r\n\r\n") {
            break;
        }
        if head.len() > limit {
            return Err(FrameError::Format(format!("{label}: head too large")));
        }
    }
    Ok(head)
}
