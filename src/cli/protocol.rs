//! 通信器 concrete 后端与配置工厂：进程内多 rank 集合 / P2P、TCP RPC 流通信器，按配置装配。
//!
//! 进程内集合族经共享阶段槽 + 条件变量 rendezvous：各 rank 登记输入，末到者聚合并回写结果，
//! 其余 rank 等待结果就绪；P2P 按 `[dest][src]` 队列收发；屏障按到齐计数放行。TCP 后端每
//! peer 一条可选流，集合族跨进程握手为后续适配点。端口抽象在 lib [`llm::api::protocol`]，
//! 本文件只放装配侧 concrete 后端。
//!
//! 边界：首版聚合 / 收集 / 散列仅接受主机连续 F32 视图；窄浮点、设备侧句柄与非 0 维拼接
//! 显式拒绝。NCCL / MPI 跨节点实现为 feature 门控槽位，仓内不引 FFI / 系统库。

// 各通信后端与配置工厂先行对拍覆盖；CLI 生产入口装配接线后移除本豁免。
#![allow(dead_code)]

use super::wire::TensorFrame;
use llm::api::contract::{Result, TensorView};
use llm::api::protocol::{CollectiveCommunicator, Communicator, P2PCommunicator, ReduceOp};
use llm::dtype::DType;
use llm::identity::DeviceId;
use llm::shape::Shape;
use llm::std::coord::{lock_mutex, validate_peer, validate_rank_world};
use llm::std::error::FrameError;
use llm::std::stream::{read_prefixed, write_prefixed};
use llm::storage::Storage;
use std::collections::VecDeque;
use std::net::TcpStream;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

/// 集合槽下标：归约 / 收集 / 散列 / 广播各占一轮独立 `Round`。
const REDUCE: usize = 0;
const GATHER: usize = 1;
const SCATTER: usize = 2;
const BROADCAST: usize = 3;

/// 单轮集合的可变槽位：输入 / 到达计数 / 结果 / 错误；结果与错误只服务本轮。
struct RoundInner {
    inputs: Vec<Option<Arc<TensorView>>>,
    arrived: u32,
    result: Option<Arc<TensorView>>,
    error: Option<FrameError>,
}

/// 一轮集合的共享句柄：自带锁与条件变量；新一轮换全新 `Round`，旧轮结果随旧 Arc 留存。
struct Round {
    inner: Mutex<RoundInner>,
    cv: Condvar,
}

impl Round {
    fn new(world: usize) -> Self {
        Self {
            inner: Mutex::new(RoundInner {
                inputs: (0..world).map(|_| None).collect(),
                arrived: 0,
                result: None,
                error: None,
            }),
            cv: Condvar::new(),
        }
    }
}

struct BarrierPhase {
    arrived: u32,
}

/// 单条 P2P 槽：接收队列与专属条件变量一一绑定；不同 peer 队列互不共享 cv。
struct PeerSlot {
    queue: Mutex<VecDeque<Arc<TensorView>>>,
    cv: Condvar,
}

impl PeerSlot {
    fn new() -> Self {
        Self {
            queue: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
        }
    }
}

struct GroupState {
    world: u32,
    collectives: [Mutex<Arc<Round>>; 4],
    barrier: Mutex<BarrierPhase>,
    barrier_cv: Condvar,
    peers: Vec<Vec<PeerSlot>>,
}

/// 进程内通信器句柄：共享组状态 + 本 rank 坐标。
#[derive(Clone)]
pub struct LocalCommunicator {
    shared: Arc<GroupState>,
    rank: u32,
}

impl LocalCommunicator {
    /// 按 `world` 构造一组对等通信器（返回值下标即 rank）。`world = 0` 报不变量错误。
    pub fn world(world: u32) -> Result<Vec<Self>> {
        validate_rank_world(0, world)?;
        let n = world as usize;
        let peers = (0..n)
            .map(|_| (0..n).map(|_| PeerSlot::new()).collect())
            .collect();
        let shared = Arc::new(GroupState {
            world,
            collectives: [(); 4].map(|_| Mutex::new(Arc::new(Round::new(n)))),
            barrier: Mutex::new(BarrierPhase { arrived: 0 }),
            barrier_cv: Condvar::new(),
            peers,
        });
        Ok((0..n)
            .map(|rank| Self {
                shared: shared.clone(),
                rank: rank as u32,
            })
            .collect())
    }

    /// 通用集合 rendezvous：登记本 rank 输入，末到者执行聚合闭包，结果回写全部 rank。
    /// 每轮持独立 `Round`；上一轮到齐后下一轮换全新空槽，旧轮结果随旧 Arc 留给未退出的 rank。
    fn rendezvous<F>(&self, slot: &Mutex<Arc<Round>>, view: &TensorView, f: F) -> Result<TensorView>
    where
        F: Fn(&[Option<Arc<TensorView>>], u32) -> Result<TensorView>,
    {
        let world = self.shared.world;
        let round = {
            let mut guard = lock_mutex(slot.lock())?;
            let complete = lock_mutex(guard.inner.lock())?.arrived == world;
            if complete {
                *guard = Arc::new(Round::new(world as usize));
            }
            guard.clone()
        };

        let mut inner = lock_mutex(round.inner.lock())?;
        inner.inputs[self.rank as usize] = Some(Arc::new(view.clone()));
        inner.arrived += 1;

        if inner.arrived == world {
            return match f(&inner.inputs, world) {
                Ok(out) => {
                    let arc = Arc::new(out);
                    let reply = arc.as_ref().clone();
                    inner.result = Some(arc);
                    round.cv.notify_all();
                    Ok(reply)
                }
                Err(e) => {
                    inner.error = Some(e.clone());
                    round.cv.notify_all();
                    Err(e)
                }
            };
        }

        loop {
            let waited = lock_mutex(round.cv.wait(inner))?;
            if let Some(ref result) = waited.result {
                return Ok(result.as_ref().clone());
            }
            if let Some(ref err) = waited.error {
                return Err(err.clone());
            }
            inner = waited;
        }
    }
}

// ── 主机 F32 读取 / 构造 helper ─────────────────────────────────────────────

fn read_f32(view: &TensorView) -> Result<Vec<f32>> {
    if view.dtype() != DType::F32 {
        return Err(FrameError::UnsupportedDtype("f32"));
    }
    let cont = view.to_contiguous()?;
    let bytes = cont
        .storage()
        .host_bytes()
        .ok_or_else(|| FrameError::InvalidState("communicator: foreign device storage".into()))?;
    let numel = cont.numel_checked()?;
    if bytes.len() != numel * 4 {
        return Err(FrameError::shape_mismatch(&[numel * 4], &[bytes.len()]));
    }
    let mut elems = Vec::with_capacity(numel);
    for i in 0..numel {
        // 不变量：上方已校验 `bytes.len() == numel * 4`，区间固定 4 字节且在界内，转 `[u8; 4]` 不会失败。
        let word = bytes[i * 4..i * 4 + 4].try_into().unwrap();
        elems.push(f32::from_le_bytes(word));
    }
    Ok(elems)
}

fn f32_view(elems: Vec<f32>, dims: &[usize], device: &DeviceId) -> Result<TensorView> {
    let storage = Storage::from_host_f32(elems, device.clone());
    TensorView::contiguous(storage, Shape::new(dims))
}

fn input_view(inputs: &[Option<Arc<TensorView>>], rank: usize) -> &TensorView {
    // 不变量：`rendezvous` 在 `arrived == world` 闸门后才调闭包，world 个槽各被到达 rank 填充；rank 取自 0..world 循环或经 `validate_peer` 约束在界内。
    inputs[rank].as_ref().expect("rank input present").as_ref()
}

fn shape_check(inputs: &[Option<Arc<TensorView>>], world: u32) -> Result<Vec<usize>> {
    let base = input_view(inputs, 0).shape().dims().to_vec();
    for r in 1..world as usize {
        let dims = input_view(inputs, r).shape().dims();
        if dims != base.as_slice() {
            return Err(FrameError::shape_mismatch(&base, dims));
        }
    }
    Ok(base)
}

fn reduce_accum(inputs: &[Option<Arc<TensorView>>], world: u32, op: ReduceOp) -> Result<Vec<f32>> {
    shape_check(inputs, world)?;
    let mut acc = read_f32(input_view(inputs, 0))?;
    for r in 1..world as usize {
        let v = read_f32(input_view(inputs, r))?;
        if v.len() != acc.len() {
            return Err(FrameError::shape_mismatch(&[acc.len()], &[v.len()]));
        }
        acc.iter_mut().zip(v).for_each(|(a, b)| match op {
            ReduceOp::Sum | ReduceOp::Mean => *a += b,
            ReduceOp::Max => *a = a.max(b),
            ReduceOp::Min => *a = a.min(b),
        });
    }
    if matches!(op, ReduceOp::Mean) {
        let w = world as f32;
        acc.iter_mut().for_each(|a| *a /= w);
    }
    Ok(acc)
}

impl CollectiveCommunicator for LocalCommunicator {
    fn rank(&self) -> u32 {
        self.rank
    }

    fn world(&self) -> u32 {
        self.shared.world
    }

    fn all_reduce(&self, x: &TensorView, op: ReduceOp) -> Result<TensorView> {
        self.rendezvous(&self.shared.collectives[REDUCE], x, |inputs, world| {
            let dims = shape_check(inputs, world)?;
            let device = input_view(inputs, 0).device();
            let acc = reduce_accum(inputs, world, op)?;
            f32_view(acc, &dims, &device)
        })
    }

    fn all_gather(&self, x: &TensorView, dim: usize) -> Result<TensorView> {
        if dim != 0 {
            return Err(FrameError::NotImplemented("all_gather dim != 0"));
        }
        self.rendezvous(&self.shared.collectives[GATHER], x, |inputs, world| {
            let base_dims = shape_check(inputs, world)?;
            let device = input_view(inputs, 0).device();
            let mut gathered: Vec<f32> = Vec::new();
            for r in 0..world as usize {
                gathered.extend(read_f32(input_view(inputs, r))?);
            }
            let mut out_dims = base_dims;
            out_dims[0] *= world as usize;
            f32_view(gathered, &out_dims, &device)
        })
    }

    fn reduce_scatter(&self, x: &TensorView, dim: usize) -> Result<TensorView> {
        if dim != 0 {
            return Err(FrameError::NotImplemented("reduce_scatter dim != 0"));
        }
        let full = self.rendezvous(&self.shared.collectives[SCATTER], x, |inputs, world| {
            let dims = shape_check(inputs, world)?;
            let device = input_view(inputs, 0).device();
            let acc = reduce_accum(inputs, world, ReduceOp::Sum)?;
            f32_view(acc, &dims, &device)
        })?;
        let rows = full.shape().dims()[0];
        let world = self.shared.world as usize;
        if rows % world != 0 {
            return Err(FrameError::shape_mismatch(&[rows], &[rows / world]));
        }
        let block = rows / world;
        let rank = self.rank as usize;
        let acc = read_f32(&full)?;
        let per = acc.len() / rows * block;
        let start = rank * per;
        let end = start + per;
        let mut out_dims = full.shape().dims().to_vec();
        out_dims[0] = block;
        f32_view(acc[start..end].to_vec(), &out_dims, &full.device())
    }

    fn broadcast(&self, x: &mut TensorView, root: u32) -> Result<()> {
        validate_peer(root, self.shared.world)?;
        let out = self.rendezvous(&self.shared.collectives[BROADCAST], x, |inputs, _world| {
            Ok(input_view(inputs, root as usize).clone())
        })?;
        *x = out;
        Ok(())
    }
}

impl P2PCommunicator for LocalCommunicator {
    fn send(&self, x: &TensorView, to: u32) -> Result<()> {
        validate_peer(to, self.shared.world)?;
        let slot = &self.shared.peers[to as usize][self.rank as usize];
        let mut queue = lock_mutex(slot.queue.lock())?;
        queue.push_back(Arc::new(x.clone()));
        slot.cv.notify_all();
        Ok(())
    }

    fn recv(&self, from: u32) -> Result<TensorView> {
        validate_peer(from, self.shared.world)?;
        let slot = &self.shared.peers[self.rank as usize][from as usize];
        let mut queue = lock_mutex(slot.queue.lock())?;
        loop {
            if let Some(arc) = queue.pop_front() {
                return Ok(arc.as_ref().clone());
            }
            queue = lock_mutex(slot.cv.wait(queue))?;
        }
    }

    fn barrier(&self) -> Result<()> {
        let mut guard = lock_mutex(self.shared.barrier.lock())?;
        guard.arrived += 1;
        if guard.arrived == self.shared.world {
            guard.arrived = 0;
            self.shared.barrier_cv.notify_all();
            return Ok(());
        }
        loop {
            let waited = lock_mutex(self.shared.barrier_cv.wait(guard))?;
            if waited.arrived == 0 {
                return Ok(());
            }
            guard = waited;
        }
    }
}

// ── TCP RPC 通信器 ──────────────────────────────────────────────────────────

fn send_frame(stream: &mut TcpStream, view: &TensorView) -> Result<()> {
    let frame = TensorFrame::from_view(view)?;
    let bytes = frame.encode()?;
    write_prefixed(stream, &bytes)
}

fn recv_frame(stream: &mut TcpStream, device: &DeviceId) -> Result<TensorView> {
    let payload = read_prefixed(stream)?;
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
        validate_rank_world(rank, world)?;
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
        validate_peer(peer, self.world)?;
        let guard = lock_mutex(self.streams[peer as usize].lock())?;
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
        // 不变量：`peer_stream` 在槽位 `None` 时返回 `Err(InvalidState)`，`?` 之后成功分支必为 `Some`。
        let stream = stream.as_mut().expect("connection present");
        send_frame(stream, x)
    }

    fn recv(&self, from: u32) -> Result<TensorView> {
        let mut stream = self.peer_stream(from)?;
        // 不变量：`peer_stream` 在槽位 `None` 时返回 `Err(InvalidState)`，`?` 之后成功分支必为 `Some`。
        let stream = stream.as_mut().expect("connection present");
        recv_frame(stream, &self.device)
    }

    fn barrier(&self) -> Result<()> {
        Err(FrameError::NotImplemented(
            "rpc barrier cross-process handshake",
        ))
    }
}

// ── 后端配置与工厂 ───────────────────────────────────────────────────────────

/// 通信后端选型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommBackend {
    /// 进程内共享通道矩阵。
    InMemory,
    /// 自研 TCP RPC（流装配接口见 [`RpcCommunicator::from_streams`]）。
    Rpc,
    /// NCCL（feature 门控槽位，首版未编译 FFI）。
    Nccl,
}

/// 通信配置：后端 + 组内坐标 + 各 rank 端点（Rpc 用，`host:port`）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommConfig {
    pub backend: CommBackend,
    pub rank: u32,
    pub world: u32,
    pub endpoints: Vec<String>,
}

impl CommConfig {
    /// 单机进程内通信配置。
    pub fn in_memory(rank: u32, world: u32) -> Self {
        Self {
            backend: CommBackend::InMemory,
            rank,
            world,
            endpoints: Vec::new(),
        }
    }

    /// 校验坐标与端点一致性。
    pub fn validate(&self) -> Result<()> {
        validate_rank_world(self.rank, self.world)?;
        if self.backend == CommBackend::Rpc && self.endpoints.len() != self.world as usize {
            return Err(FrameError::shape_mismatch(
                &[self.world as usize],
                &[self.endpoints.len()],
            ));
        }
        Ok(())
    }

    /// 装配 concrete 通信器。
    pub fn build(self) -> Result<Box<dyn Communicator>> {
        self.validate()?;
        match self.backend {
            CommBackend::InMemory => {
                let group = LocalCommunicator::world(self.world)?;
                Ok(Box::new(group[self.rank as usize].clone()))
            }
            CommBackend::Rpc => Err(FrameError::NotImplemented(
                "rpc connect bootstrap: assemble streams via RpcCommunicator::from_streams",
            )),
            CommBackend::Nccl => Err(FrameError::NotImplemented(
                "nccl backend is a feature-gated slot; no FFI dependency in core",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::wire::fixtures::{fixture_f32, read_f32};
    use super::*;

    /// 各 rank 一线程并行执行闭包，回收每 rank 结果；集合 / 屏障经条件变量 rendezvous。
    fn parallel_world<T: Send>(
        world: u32,
        f: impl Fn(u32, &LocalCommunicator) -> T + Send + Sync,
    ) -> Vec<T> {
        let comms = LocalCommunicator::world(world).expect("world");
        let f = &f;
        std::thread::scope(|s| {
            comms
                .iter()
                .map(|c| {
                    let rank = c.rank();
                    s.spawn(move || f(rank, c))
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| h.join().expect("thread join"))
                .collect()
        })
    }

    fn fixture_i32(dims: &[usize], elems: &[i32]) -> TensorView {
        let mut bytes = Vec::with_capacity(elems.len() * 4);
        for e in elems {
            bytes.extend_from_slice(&e.to_le_bytes());
        }
        let storage = Storage::from_host(bytes, DType::I32, DeviceId::cpu());
        TensorView::contiguous(storage, Shape::new(dims)).expect("view")
    }

    llm::rstest!(local_all_reduce_sums_across_two_ranks, [] {
        let outs = parallel_world(2, |rank, c| {
            let x = match rank {
                0 => fixture_f32(&[2], &[1.0, 2.0]),
                _ => fixture_f32(&[2], &[3.0, 4.0]),
            };
            c.all_reduce(&x, ReduceOp::Sum).expect("all_reduce")
        });
        for out in &outs {
            assert_eq!(read_f32(out), vec![4.0, 6.0]);
        }
    });

    llm::rstest!(local_all_reduce_mean_max_min, [] {
        let cases = [
            (ReduceOp::Mean, vec![2.0, 3.0]),
            (ReduceOp::Max, vec![3.0, 4.0]),
            (ReduceOp::Min, vec![1.0, 2.0]),
        ];
        for (op, want) in cases {
            let outs = parallel_world(2, |rank, c| {
                let x = match rank {
                    0 => fixture_f32(&[2], &[1.0, 4.0]),
                    _ => fixture_f32(&[2], &[3.0, 2.0]),
                };
                c.all_reduce(&x, op).expect("reduce")
            });
            for out in &outs {
                assert_eq!(read_f32(out), want);
            }
        }
    });

    llm::rstest!(local_all_gather_concats_rank_order, [] {
        let outs = parallel_world(2, |rank, c| {
            let x = match rank {
                0 => fixture_f32(&[2], &[1.0, 2.0]),
                _ => fixture_f32(&[2], &[3.0, 4.0]),
            };
            c.all_gather(&x, 0).expect("gather")
        });
        for out in &outs {
            assert_eq!(out.shape().dims(), &[4]);
            assert_eq!(read_f32(out), vec![1.0, 2.0, 3.0, 4.0]);
        }
    });

    llm::rstest!(local_reduce_scatter_splits_aggregated_rows, [] {
        let outs = parallel_world(2, |rank, c| {
            let x = match rank {
                0 => fixture_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]),
                _ => fixture_f32(&[2, 2], &[10.0, 20.0, 30.0, 40.0]),
            };
            c.reduce_scatter(&x, 0).expect("scatter")
        });
        assert_eq!(outs[0].shape().dims(), &[1, 2]);
        assert_eq!(outs[1].shape().dims(), &[1, 2]);
        assert_eq!(read_f32(&outs[0]), vec![11.0, 22.0]);
        assert_eq!(read_f32(&outs[1]), vec![33.0, 44.0]);
    });

    llm::rstest!(local_broadcast_copies_root_to_peers, [] {
        let outs: Vec<Vec<f32>> = parallel_world(2, |rank, c| {
            let mut view = match rank {
                0 => fixture_f32(&[2], &[0.0, 0.0]),
                _ => fixture_f32(&[2], &[9.0, 9.0]),
            };
            c.broadcast(&mut view, 0).expect("broadcast");
            read_f32(&view)
        });
        assert_eq!(outs[1], vec![0.0, 0.0]);
    });

    llm::rstest!(local_p2p_send_recv_roundtrip, [] {
        let res: Vec<Option<Vec<f32>>> = parallel_world(2, |rank, c| {
            if rank == 0 {
                c.send(&fixture_f32(&[3], &[5.0, 6.0, 7.0]), 1)
                    .expect("send");
                None
            } else {
                let received = c.recv(0).expect("recv");
                Some(read_f32(&received))
            }
        });
        assert_eq!(res[1], Some(vec![5.0, 6.0, 7.0]));
    });

    llm::rstest!(local_barrier_releases_all_ranks, [] {
        parallel_world(2, |_rank, c| c.barrier().expect("barrier"));
    });

    llm::rstest!(local_rejects_unknown_peer, [] {
        let comms = LocalCommunicator::world(2).expect("world");
        assert!(comms[0].send(&fixture_f32(&[1], &[1.0]), 5).is_err());
        assert!(comms[0].recv(5).is_err());
    });

    llm::rstest!(local_all_reduce_four_ops_across_three_ranks, [] {
        let inputs: [&[f32]; 3] = [&[1.0, 2.0], &[3.0, 4.0], &[5.0, 6.0]];
        let want = [
            (ReduceOp::Sum, vec![9.0, 12.0]),
            (ReduceOp::Mean, vec![3.0, 4.0]),
            (ReduceOp::Max, vec![5.0, 6.0]),
            (ReduceOp::Min, vec![1.0, 2.0]),
        ];
        for (op, expected) in want {
            let outs = parallel_world(3, |rank, c| {
                let x = fixture_f32(&[2], inputs[rank as usize]);
                c.all_reduce(&x, op).expect("reduce")
            });
            for out in &outs {
                assert_eq!(read_f32(out), expected);
            }
        }
    });

    llm::rstest!(local_all_gather_three_ranks_keeps_rank_order, [] {
        let inputs: [&[f32]; 3] = [&[1.0, 2.0], &[3.0, 4.0], &[5.0, 6.0]];
        let outs = parallel_world(3, |rank, c| {
            c.all_gather(&fixture_f32(&[2], inputs[rank as usize]), 0)
                .expect("gather")
        });
        for out in &outs {
            assert_eq!(out.shape().dims(), &[6]);
            assert_eq!(read_f32(out), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        }
    });

    llm::rstest!(local_reduce_scatter_three_ranks_splits_aggregated_rows, [] {
        let outs = parallel_world(3, |rank, c| {
            let rows = match rank {
                0 => [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                1 => [2.0; 6],
                _ => [3.0; 6],
            };
            c.reduce_scatter(&fixture_f32(&[3, 2], &rows), 0)
                .expect("scatter")
        });
        for out in &outs {
            assert_eq!(out.shape().dims(), &[1, 2]);
            assert_eq!(read_f32(out), vec![6.0, 6.0]);
        }
    });

    llm::rstest!(local_broadcast_copies_nonzero_root_to_peers, [] {
        let outs: Vec<Vec<f32>> = parallel_world(3, |rank, c| {
            let mut view = match rank {
                2 => fixture_f32(&[2], &[7.0, 8.0]),
                _ => fixture_f32(&[2], &[0.0, 0.0]),
            };
            c.broadcast(&mut view, 2).expect("broadcast");
            read_f32(&view)
        });
        assert!(outs.iter().all(|v| v == &vec![7.0, 8.0]));
    });

    llm::rstest!(local_collective_repeats_across_two_rounds_without_residue, [] {
        let outs: Vec<(Vec<f32>, Vec<f32>)> = parallel_world(2, |rank, c| {
            let first = match rank {
                0 => fixture_f32(&[2], &[1.0, 2.0]),
                _ => fixture_f32(&[2], &[3.0, 4.0]),
            };
            let round1 = c.all_reduce(&first, ReduceOp::Sum).expect("round1");
            let second = match rank {
                0 => fixture_f32(&[2], &[10.0, 20.0]),
                _ => fixture_f32(&[2], &[30.0, 40.0]),
            };
            let round2 = c.all_reduce(&second, ReduceOp::Sum).expect("round2");
            (read_f32(&round1), read_f32(&round2))
        });
        for (r1, r2) in &outs {
            assert_eq!(r1, &vec![4.0, 6.0]);
            assert_eq!(r2, &vec![40.0, 60.0]);
        }
    });

    llm::rstest!(local_communicator_satisfies_send_sync_port, [] {
        fn assert_port<T: llm::api::protocol::Communicator + llm::api::contract::Port + Send + Sync>(
            _: &T,
        ) {
        }
        let comms = LocalCommunicator::world(2).expect("world");
        assert_port(&comms[0]);
    });

    llm::rstest!(local_rejects_mismatched_shape_all_reduce, [] {
        let outs: Vec<Result<TensorView>> = parallel_world(2, |rank, c| {
            let x = match rank {
                0 => fixture_f32(&[2], &[1.0, 2.0]),
                _ => fixture_f32(&[3], &[3.0, 4.0, 5.0]),
            };
            c.all_reduce(&x, ReduceOp::Sum)
        });
        assert!(outs.iter().all(|r| r.is_err()));
    });

    llm::rstest!(local_rejects_non_f32_dtype_in_collective, [] {
        let outs: Vec<Result<TensorView>> = parallel_world(2, |_rank, c| {
            let x = fixture_i32(&[2], &[1, 2]);
            c.all_reduce(&x, ReduceOp::Sum)
        });
        assert!(outs.iter().all(|r| r.is_err()));
    });

    llm::rstest!(local_p2p_fan_out_one_to_two_peers, [] {
        let res: Vec<Option<Vec<f32>>> = parallel_world(3, |rank, c| match rank {
            0 => {
                c.send(&fixture_f32(&[2], &[1.0, 1.0]), 1).expect("send 1");
                c.send(&fixture_f32(&[2], &[2.0, 2.0]), 2).expect("send 2");
                None
            }
            1 => Some(read_f32(&c.recv(0).expect("recv 1"))),
            _ => Some(read_f32(&c.recv(0).expect("recv 2"))),
        });
        assert_eq!(res[1], Some(vec![1.0, 1.0]));
        assert_eq!(res[2], Some(vec![2.0, 2.0]));
    });

    llm::rstest!(local_single_rank_all_reduce_echoes_input, [] {
        let outs = parallel_world(1, |_rank, c| {
            c.all_reduce(&fixture_f32(&[2], &[4.0, 5.0]), ReduceOp::Sum)
                .expect("reduce")
        });
        assert_eq!(read_f32(&outs[0]), vec![4.0, 5.0]);
    });

    llm::rstest!(factory_builds_in_memory_communicator_for_each_rank, [] {
        for rank in 0..2 {
            let comm = CommConfig::in_memory(rank, 2).build().expect("build");
            assert_eq!(comm.rank(), rank);
            assert_eq!(comm.world(), 2);
        }
    });

    llm::rstest!(factory_rejects_bad_rank_world, [] {
        let bad = CommConfig {
            backend: CommBackend::InMemory,
            rank: 2,
            world: 2,
            endpoints: Vec::new(),
        };
        assert!(bad.build().is_err());
    });

    llm::rstest!(factory_rpc_and_nccl_are_gated_slots, [] {
        let rpc = CommConfig {
            backend: CommBackend::Rpc,
            rank: 0,
            world: 1,
            endpoints: vec!["127.0.0.1:9000".into()],
        };
        assert!(rpc.build().is_err());
        let nccl = CommConfig::in_memory(0, 1);
        let nccl = CommConfig {
            backend: CommBackend::Nccl,
            ..nccl
        };
        assert!(nccl.build().is_err());
    });

    fn loopback_pair() -> (TcpStream, TcpStream) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("listener");
        let addr = listener.local_addr().expect("addr");
        let client = TcpStream::connect(addr).expect("connect");
        let (server, _) = listener.accept().expect("accept");
        (client, server)
    }

    llm::rstest!(rpc_send_recv_frame_roundtrip_over_loopback, [] {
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
        assert_eq!(read_f32(&received), vec![1.0, 2.0, 3.0, 4.0]);
    });

    llm::rstest!(rpc_rejects_unknown_peer_and_missing_connection, [] {
        let comm = RpcCommunicator::from_streams(0, 2, vec![None, None], DeviceId::cpu())
            .expect("comm");
        assert!(comm.recv(1).is_err());
        assert!(comm.rank() == 0 && comm.world() == 2);
    });
}
