//! 连接生命周期状态机与按 peer 分锁的连接矩阵。
//!
//! 状态轴：`Disconnected → Handshaking → Connected → HalfClosed → Closed`，合法转移表显式
//! 登记，非法转移回 [`FrameError::InvalidState`]。每条 peer 槽独立 [`Mutex`]：同 peer 收发
//! 串行，不同 peer 槽互不阻塞。首版一 peer 一条流，不做连接池化；多路复用 / 连接池为后续轨。

use crate::api::contract::Result;
use crate::comm::envelope::{Envelope, MessageKind};
use crate::std::error::FrameError;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Mutex, MutexGuard};

/// 单条 peer 连接生命周期状态。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ConnState {
    /// 未建连。
    #[default]
    Disconnected,
    /// 流已装配，握手进行中。
    Handshaking,
    /// 握手完成，可收发信封。
    Connected,
    /// 已发起关闭，等待对端收尾。
    HalfClosed,
    /// 已关闭，流已释放。
    Closed,
}

impl ConnState {
    /// 合法状态转移表；其余组合一律拒绝，不在运行期隐式回退。
    fn can_transition(from: Self, to: Self) -> bool {
        matches!(
            (from, to),
            (Self::Disconnected, Self::Handshaking)
                | (Self::Disconnected, Self::Closed)
                | (Self::Handshaking, Self::Connected)
                | (Self::Handshaking, Self::Closed)
                | (Self::Connected, Self::HalfClosed)
                | (Self::Connected, Self::Closed)
                | (Self::HalfClosed, Self::Closed)
        )
    }
}

/// 单条 peer 连接：流、状态与收发序号。
pub struct PeerConnection {
    peer: u32,
    stream: Option<TcpStream>,
    state: ConnState,
    send_seq: u64,
    recv_seq: u64,
}

impl PeerConnection {
    fn new(peer: u32) -> Self {
        Self {
            peer,
            stream: None,
            state: ConnState::Disconnected,
            send_seq: 0,
            recv_seq: 0,
        }
    }

    fn transition(&mut self, to: ConnState) -> Result<()> {
        if !ConnState::can_transition(self.state, to) {
            return Err(FrameError::InvalidState(format!(
                "connection {}: illegal transition {:?} → {:?}",
                self.peer, self.state, to
            )));
        }
        self.state = to;
        Ok(())
    }

    /// 装配流并进入握手态；仅允许从未建连转入。
    fn attach(&mut self, stream: TcpStream) -> Result<()> {
        self.transition(ConnState::Handshaking)?;
        self.stream = Some(stream);
        Ok(())
    }

    /// 握手完成进入连通态。
    fn mark_connected(&mut self) -> Result<()> {
        self.transition(ConnState::Connected)
    }

    /// 发起半关闭。
    fn half_close(&mut self) -> Result<()> {
        self.transition(ConnState::HalfClosed)
    }

    /// 收尾关闭并释放流；任意状态可转入 Closed（幂等）。
    fn close(&mut self) {
        if let Some(stream) = self.stream.take() {
            let _ = stream.shutdown(std::net::Shutdown::Both);
        }
        self.state = ConnState::Closed;
    }

    /// 当前状态。
    pub fn state(&self) -> ConnState {
        self.state
    }

    /// 是否处于可收发的连通态。
    pub fn is_connected(&self) -> bool {
        self.state == ConnState::Connected
    }

    fn advance_send(&mut self) -> u64 {
        self.send_seq = self.send_seq.wrapping_add(1);
        self.send_seq
    }

    fn advance_recv(&mut self) -> u64 {
        self.recv_seq = self.recv_seq.wrapping_add(1);
        self.recv_seq
    }
}

/// 握手载荷：`rank(u32 LE) · world(u32 LE)`。
fn hello_payload(rank: u32, world: u32) -> Vec<u8> {
    let mut payload = Vec::with_capacity(8);
    payload.extend(rank.to_le_bytes());
    payload.extend(world.to_le_bytes());
    payload
}

fn parse_hello(payload: &[u8]) -> Result<(u32, u32)> {
    if payload.len() != 8 {
        return Err(FrameError::Format("hello payload must be 8 bytes".into()));
    }
    let rank = u32::from_le_bytes(payload[..4].try_into().unwrap());
    let world = u32::from_le_bytes(payload[4..8].try_into().unwrap());
    Ok((rank, world))
}

/// 连接矩阵：每 peer 一槽、独立锁；坐标一致性在装配与握手期校验。
pub struct ConnectionTable {
    rank: u32,
    world: u32,
    slots: Vec<Mutex<PeerConnection>>,
}

impl ConnectionTable {
    /// 按组内坐标建表；槽位数 = world，本 rank 槽为空位。
    pub fn new(rank: u32, world: u32) -> Result<Self> {
        if world == 0 {
            return Err(FrameError::InvalidState("world size must be > 0".into()));
        }
        if rank >= world {
            return Err(FrameError::InvalidState(format!(
                "rank {rank} out of range [0, {world})"
            )));
        }
        let slots = (0..world)
            .map(|peer| Mutex::new(PeerConnection::new(peer)))
            .collect();
        Ok(Self { rank, world, slots })
    }

    /// 本进程坐标。
    pub fn rank(&self) -> u32 {
        self.rank
    }

    /// 组内进程总数。
    pub fn world(&self) -> u32 {
        self.world
    }

    fn slot(&self, peer: u32) -> Result<MutexGuard<'_, PeerConnection>> {
        if peer >= self.world {
            return Err(FrameError::InvalidState(format!(
                "peer rank {peer} out of range [0, {})",
                self.world
            )));
        }
        let guard = self.slots[peer as usize]
            .lock()
            .map_err(|_| FrameError::Internal("connection mutex poisoned".into()))?;
        Ok(guard)
    }

    /// 装配一条到 peer 的流并进入握手态；重复建连被状态机拒绝。
    pub fn establish(&self, peer: u32, stream: TcpStream) -> Result<()> {
        self.slot(peer)?.attach(stream)
    }

    /// 握手校验通过后把该槽置为连通态。
    pub fn complete_handshake(&self, peer: u32) -> Result<()> {
        self.slot(peer)?.mark_connected()
    }

    /// 校验对端 Hello 信封：world 一致、rank 不与本进程冲突、路由指向本 rank。
    pub fn accept_hello(&self, env: &Envelope) -> Result<()> {
        let (remote_rank, remote_world) = parse_hello(&env.payload)?;
        if remote_world != self.world {
            return Err(FrameError::InvalidState(format!(
                "world mismatch: remote {remote_world} != local {}",
                self.world
            )));
        }
        if remote_rank == self.rank {
            return Err(FrameError::InvalidState(
                "duplicate rank in communication group".into(),
            ));
        }
        if env.dst != self.rank {
            return Err(FrameError::InvalidState(format!(
                "hello routed to rank {}, expected {}",
                env.dst, self.rank
            )));
        }
        Ok(())
    }

    /// 构造本侧 Hello 信封（序号 0，占位应答槽由上层配对）。
    pub fn hello_envelope(&self, dst: u32) -> Envelope {
        Envelope {
            id: 0,
            src: self.rank,
            dst,
            kind: MessageKind::Hello,
            payload: hello_payload(self.rank, self.world),
        }
    }

    /// 连通态下发信封；长度前缀 + 自描述帧。
    pub fn send(&self, peer: u32, env: &Envelope) -> Result<()> {
        let mut guard = self.slot(peer)?;
        if !guard.is_connected() {
            return Err(FrameError::InvalidState(format!(
                "connection to peer {peer} is not established"
            )));
        }
        let stream = guard
            .stream
            .as_mut()
            .ok_or_else(|| FrameError::Internal("connection stream missing".into()))?;
        let bytes = env.encode()?;
        write_all(stream, &(bytes.len() as u64).to_le_bytes())?;
        write_all(stream, &bytes)?;
        guard.advance_send();
        Ok(())
    }

    /// 连通态收一帧信封。
    pub fn recv(&self, peer: u32) -> Result<Envelope> {
        let mut guard = self.slot(peer)?;
        if !guard.is_connected() {
            return Err(FrameError::InvalidState(format!(
                "connection to peer {peer} is not established"
            )));
        }
        let stream = guard
            .stream
            .as_mut()
            .ok_or_else(|| FrameError::Internal("connection stream missing".into()))?;
        let mut len_buf = [0u8; 8];
        read_exact(stream, &mut len_buf)?;
        let len = u64::from_le_bytes(len_buf) as usize;
        let mut payload = vec![0u8; len];
        read_exact(stream, &mut payload)?;
        let (env, _) = Envelope::decode(&payload)?;
        guard.advance_recv();
        Ok(env)
    }

    /// 优雅关闭：半关闭后收尾释放流。
    pub fn disconnect(&self, peer: u32) -> Result<()> {
        let mut guard = self.slot(peer)?;
        if guard.state != ConnState::Closed {
            let _ = guard.half_close();
            guard.close();
        }
        Ok(())
    }

    /// 该槽是否连通。
    pub fn is_connected(&self, peer: u32) -> Result<bool> {
        Ok(self.slot(peer)?.is_connected())
    }
}

fn read_exact(stream: &mut TcpStream, buf: &mut [u8]) -> Result<()> {
    stream
        .read_exact(buf)
        .map_err(|e| FrameError::Internal(format!("connection stream: {e}")))
}

fn write_all(stream: &mut TcpStream, buf: &[u8]) -> Result<()> {
    stream
        .write_all(buf)
        .map_err(|e| FrameError::Internal(format!("connection stream: {e}")))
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

    crate::rstest!(state_transition_allows_declared_path_only, [] {
        let mut conn = PeerConnection::new(0);
        assert_eq!(conn.state(), ConnState::Disconnected);
        conn.attach(loopback_pair().0).expect("attach");
        assert_eq!(conn.state(), ConnState::Handshaking);
        conn.mark_connected().expect("connected");
        conn.half_close().expect("half");
        conn.close();
        assert_eq!(conn.state(), ConnState::Closed);

        let mut bad = PeerConnection::new(1);
        // Connected 不能回退到 Handshaking。
        bad.attach(loopback_pair().0).expect("attach");
        bad.mark_connected().expect("connected");
        assert!(bad.mark_connected().is_err());
    });

    crate::rstest!(table_rejects_unknown_peer_and_bad_coords, [] {
        let table = ConnectionTable::new(0, 2).expect("table");
        assert!(table.is_connected(2).is_err());
        assert!(ConnectionTable::new(2, 2).is_err());
        assert!(ConnectionTable::new(0, 0).is_err());
    });

    crate::rstest!(handshake_validates_world_and_rank_then_message_roundtrip, [] {
        let (a, b) = loopback_pair();
        let left = ConnectionTable::new(0, 2).expect("left");
        let right = ConnectionTable::new(1, 2).expect("right");
        left.establish(1, a).expect("left establish");
        right.establish(0, b).expect("right establish");

        // 世界坐标不一致的 Hello 被拒。
        let stale = Envelope {
            id: 0,
            src: 1,
            dst: 0,
            kind: MessageKind::Hello,
            payload: hello_payload(1, 3),
        };
        assert!(left.accept_hello(&stale).is_err());

        let hello = right.hello_envelope(0);
        left.accept_hello(&hello).expect("accept hello");
        left.complete_handshake(1).expect("left connected");
        right.complete_handshake(0).expect("right connected");

        let msg = Envelope {
            id: 1,
            src: 0,
            dst: 1,
            kind: MessageKind::Request,
            payload: vec![1, 2, 3],
        };
        let expected = msg.clone();
        let sc = std::thread::spawn(move || left.send(1, &msg).expect("send"));
        let received = right.recv(0).expect("recv");
        sc.join().expect("join");
        assert_eq!(received, expected);
    });

    crate::rstest!(send_rejected_before_handshake_and_after_disconnect, [] {
        let (a, b) = loopback_pair();
        let left = ConnectionTable::new(0, 2).expect("left");
        let right = ConnectionTable::new(1, 2).expect("right");
        left.establish(1, a).expect("left establish");
        right.establish(0, b).expect("right establish");

        let msg = Envelope {
            id: 1,
            src: 0,
            dst: 1,
            kind: MessageKind::Request,
            payload: vec![],
        };
        // 未完成握手：拒绝收发。
        assert!(left.send(1, &msg).is_err());

        left.complete_handshake(1).expect("connected");
        right.complete_handshake(0).expect("connected");
        left.disconnect(1).expect("disconnect");
        assert!(left.send(1, &msg).is_err());
    });

    crate::rstest!(connection_slots_isolate_concurrent_peers, [] {
        let (a1, b1) = loopback_pair();
        let (a2, c2) = loopback_pair();
        let left = ConnectionTable::new(0, 3).expect("left");
        let peer1 = ConnectionTable::new(1, 3).expect("peer1");
        let peer2 = ConnectionTable::new(2, 3).expect("peer2");
        left.establish(1, a1).expect("est 1");
        peer1.establish(0, b1).expect("est p1");
        left.establish(2, a2).expect("est 2");
        peer2.establish(0, c2).expect("est p2");
        left.complete_handshake(1).expect("hs 1");
        peer1.complete_handshake(0).expect("hs p1");
        left.complete_handshake(2).expect("hs 2");
        peer2.complete_handshake(0).expect("hs p2");

        let m1 = Envelope {
            id: 1,
            src: 0,
            dst: 1,
            kind: MessageKind::Request,
            payload: vec![11],
        };
        let m2 = Envelope {
            id: 2,
            src: 0,
            dst: 2,
            kind: MessageKind::Request,
            payload: vec![22],
        };

        // 同表两 peer 槽并发发送：每槽独立锁，互不阻塞；各自对端独立收帧。
        std::thread::scope(|s| {
            let h1 = s.spawn(|| left.send(1, &m1));
            let h2 = s.spawn(|| left.send(2, &m2));
            let r1 = peer1.recv(0).expect("recv p1");
            let r2 = peer2.recv(0).expect("recv p2");
            h1.join().expect("j1").expect("send1");
            h2.join().expect("j2").expect("send2");
            assert_eq!(r1, m1);
            assert_eq!(r2, m2);
        });
    });
}
