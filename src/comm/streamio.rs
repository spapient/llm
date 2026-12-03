//! TCP 流读写与长度前缀帧的共享原语。
//!
//! 旧 RPC 通信器与连接矩阵各自重复了一份流读写 / 前缀帧实现；本模块下沉唯一一份：
//! 定长读取、全量写入、`u64` 小端长度前缀 + 载荷帧的收发。信封 / 张量帧等上层线格式
//! 只负责自身字节编解码，帧分块与流阻塞读写统一走这里。

use crate::api::contract::Result;
use crate::std::error::FrameError;
use std::io::{Read, Write};
use std::net::TcpStream;

/// 从流读满缓冲区；短读 / 中断映射为内部错误。
pub(crate) fn read_exact(stream: &mut TcpStream, buf: &mut [u8]) -> Result<()> {
    stream
        .read_exact(buf)
        .map_err(|e| FrameError::Internal(format!("stream: {e}")))
}

/// 把缓冲区全量写入流；短写映射为内部错误。
pub(crate) fn write_all(stream: &mut TcpStream, buf: &[u8]) -> Result<()> {
    stream
        .write_all(buf)
        .map_err(|e| FrameError::Internal(format!("stream: {e}")))
}

/// 发送一帧：`payload_len(u64 LE) · payload`。
pub(crate) fn write_prefixed(stream: &mut TcpStream, payload: &[u8]) -> Result<()> {
    write_all(stream, &(payload.len() as u64).to_le_bytes())?;
    write_all(stream, payload)
}

/// 接收一帧：先读 `u64` 小端长度，再读对应载荷；长度截断 / 流中断回内部错误。
pub(crate) fn read_prefixed(stream: &mut TcpStream) -> Result<Vec<u8>> {
    let mut len_buf = [0u8; 8];
    read_exact(stream, &mut len_buf)?;
    let len = u64::from_le_bytes(len_buf) as usize;
    let mut payload = vec![0u8; len];
    read_exact(stream, &mut payload)?;
    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loopback_pair() -> (TcpStream, TcpStream) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("listener");
        let addr = listener.local_addr().expect("addr");
        let client = TcpStream::connect(addr).expect("connect");
        let (server, _) = listener.accept().expect("accept");
        (client, server)
    }

    crate::rstest!(prefixed_frame_roundtrip_over_loopback, [] {
        let (mut a, mut b) = loopback_pair();
        let payload = vec![0xABu8, 0xCD, 0x01, 0x23];
        let expected = payload.clone();
        let sender = std::thread::spawn(move || {
            write_prefixed(&mut a, &payload).expect("write");
        });
        let received = read_prefixed(&mut b).expect("read");
        sender.join().expect("join");
        assert_eq!(received, expected);
    });

    crate::rstest!(prefixed_frame_rejects_truncated_length, [] {
        let (mut a, mut b) = loopback_pair();
        // 只写 3 字节长度前缀，随即关闭写端；接收方读不满 8 字节长度即遇 EOF 报错。
        std::io::Write::write_all(&mut a, &[1, 0, 0]).expect("partial");
        let _ = a.shutdown(std::net::Shutdown::Write);
        assert!(read_prefixed(&mut b).is_err());
    });
}
