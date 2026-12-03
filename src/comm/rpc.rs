//! 自研 RPC 通信器：基于 `std::net` TCP 的连接矩阵，P2P 帧收发走自描述线帧。
//!
//! 边界：首版落地点对点真实传输与流装配；跨进程集合协商协议（reduce/gather/scatter/
//! broadcast 的跨 rank 同步握手）随后端内核与 NCCL/MPI 适配一并落地，本后端集合族返回
//! [`FrameError::NotImplemented`]，不编伪聚合数值。无第三方 RPC / FFI 依赖。

use crate::api::communicator::{CollectiveCommunicator, P2PCommunicator, ReduceOp};
use crate::api::contract::{Result, TensorView};
use crate::comm::frame::TensorFrame;
use crate::device::DeviceId;
use crate::std::error::FrameError;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Mutex, MutexGuard};

fn lock<T>(guard: std::sync::LockResult<MutexGuard<'_, T>>) -> Result<MutexGuard<'_, T>> {
    guard.map_err(|_| FrameError::Internal("rpc mutex poisoned".into()))
}

fn read_exact(stream: &mut TcpStream, buf: &mut [u8]) -> Result<()> {
    stream
        .read_exact(buf)
        .map_err(|e| FrameError::Internal(format!("rpc stream: {e}")))
}

fn write_all(stream: &mut TcpStream, buf: &[u8]) -> Result<()> {
    stream
        .write_all(buf)
        .map_err(|e| FrameError::Internal(format!("rpc stream: {e}")))
}

fn send_frame(stream: &mut TcpStream, view: &TensorView) -> Result<()> {
    let frame = TensorFrame::from_view(view)?;
    let bytes = frame.encode()?;
    write_all(stream, &(bytes.len() as u64).to_le_bytes())?;
    write_all(stream, &bytes)
}

fn recv_frame(stream: &mut TcpStream, device: &DeviceId) -> Result<TensorView> {
    let mut len_buf = [0u8; 8];
    read_exact(stream, &mut len_buf)?;
    let len = u64::from_le_bytes(len_buf) as usize;
    let mut payload = vec![0u8; len];
    read_exact(stream, &mut payload)?;
    let (frame, _) = TensorFrame::decode(&payload)?;
    frame.to_view(device)
}

/// TCP 通信器：每 peer 一条可选流（`None` 为本 rank 回环槽）。
pub struct RpcCommunicator {
    rank: u32,
    world: u32,
    device: DeviceId,
    streams: Vec<Mutex<Option<TcpStream>>>,
}

impl RpcCommunicator {
    /// 由已建连流装配（下标为 peer rank；本 rank 槽为 `None`）。
    pub fn from_streams(
        rank: u32,
        world: u32,
        streams: Vec<Option<TcpStream>>,
        device: DeviceId,
    ) -> Result<Self> {
        if world == 0 {
            return Err(FrameError::InvalidState("world size must be > 0".into()));
        }
        if rank >= world {
            return Err(FrameError::InvalidState(format!(
                "rank {rank} out of range [0, {world})"
            )));
        }
        if streams.len() != world as usize {
            return Err(FrameError::shape_mismatch(
                &[world as usize],
                &[streams.len()],
            ));
        }
        Ok(Self {
            rank,
            world,
            device,
            streams: streams.into_iter().map(Mutex::new).collect(),
        })
    }

    fn peer_stream(&self, peer: u32) -> Result<MutexGuard<'_, Option<TcpStream>>> {
        if peer >= self.world {
            return Err(FrameError::InvalidState(format!(
                "peer rank {peer} out of range [0, {})",
                self.world
            )));
        }
        let guard = lock(self.streams[peer as usize].lock())?;
        if guard.is_none() {
            return Err(FrameError::InvalidState(format!(
                "rpc: no connection to rank {peer}"
            )));
        }
        Ok(guard)
    }
}

impl CollectiveCommunicator for RpcCommunicator {
    fn rank(&self) -> u32 {
        self.rank
    }

    fn world(&self) -> u32 {
        self.world
    }

    fn all_reduce(&self, _x: &TensorView, _op: ReduceOp) -> Result<TensorView> {
        Err(FrameError::NotImplemented(
            "rpc all_reduce cross-process handshake",
        ))
    }

    fn all_gather(&self, _x: &TensorView, _dim: usize) -> Result<TensorView> {
        Err(FrameError::NotImplemented(
            "rpc all_gather cross-process handshake",
        ))
    }

    fn reduce_scatter(&self, _x: &TensorView, _dim: usize) -> Result<TensorView> {
        Err(FrameError::NotImplemented(
            "rpc reduce_scatter cross-process handshake",
        ))
    }

    fn broadcast(&self, _x: &mut TensorView, _root: u32) -> Result<()> {
        Err(FrameError::NotImplemented(
            "rpc broadcast cross-process handshake",
        ))
    }
}

impl P2PCommunicator for RpcCommunicator {
    fn send(&self, x: &TensorView, to: u32) -> Result<()> {
        let mut stream = self.peer_stream(to)?;
        let stream = stream.as_mut().expect("connection present");
        send_frame(stream, x)
    }

    fn recv(&self, from: u32) -> Result<TensorView> {
        let mut stream = self.peer_stream(from)?;
        let stream = stream.as_mut().expect("connection present");
        recv_frame(stream, &self.device)
    }

    fn barrier(&self) -> Result<()> {
        Err(FrameError::NotImplemented(
            "rpc barrier cross-process handshake",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::fixture_f32;

    fn loopback_pair() -> (TcpStream, TcpStream) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("listener");
        let addr = listener.local_addr().expect("addr");
        let client = TcpStream::connect(addr).expect("connect");
        let (server, _) = listener.accept().expect("accept");
        (client, server)
    }

    crate::rstest!(rpc_send_recv_frame_roundtrip_over_loopback, [] {
        let (a, b) = loopback_pair();
        let sender = RpcCommunicator::from_streams(0, 2, vec![None, Some(a)], DeviceId::cpu())
            .expect("sender");
        let receiver = RpcCommunicator::from_streams(1, 2, vec![Some(b), None], DeviceId::cpu())
            .expect("receiver");

        let payload = fixture_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let child = std::thread::spawn(move || {
            sender.send(&payload, 1).expect("send");
        });
        let received = receiver.recv(0).expect("recv");
        child.join().expect("join");

        assert_eq!(received.shape().dims(), &[2, 2]);
        assert_eq!(crate::test::read_f32(&received), vec![1.0, 2.0, 3.0, 4.0]);
    });

    crate::rstest!(rpc_rejects_unknown_peer_and_missing_connection, [] {
        let comm = RpcCommunicator::from_streams(0, 2, vec![None, None], DeviceId::cpu())
            .expect("comm");
        assert!(comm.recv(1).is_err());
        assert!(comm.rank() == 0 && comm.world() == 2);
    });
}
