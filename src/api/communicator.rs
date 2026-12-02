//! 集合 / 点对点通信端口：组内坐标 + 全局聚合分发与 stage 间激活收发。

use crate::api::contract::{Port, Result, TensorView};

/// 归约算子。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
    Min,
}

/// 集合通信族：全归约 / 全收集 / 归约散列 / 广播。
pub trait CollectiveCommunicator: Port {
    /// 本进程在组内的坐标。
    fn rank(&self) -> u32;

    /// 组内进程总数。
    fn world(&self) -> u32;

    /// 全归约：各组按 `op` 聚合，结果到所有 rank。
    fn all_reduce(&self, x: &TensorView, op: ReduceOp) -> Result<TensorView>;

    /// 全收集：沿 `dim` 拼接各 rank 输入。
    fn all_gather(&self, x: &TensorView, dim: usize) -> Result<TensorView>;

    /// 归约散列：聚合后按块拆分回各 rank。
    fn reduce_scatter(&self, x: &TensorView, dim: usize) -> Result<TensorView>;

    /// 从 root 广播到组内。
    fn broadcast(&self, x: &mut TensorView, root: u32) -> Result<()>;
}

/// 点对点族：stage 间激活收发与阻塞同步屏障。
pub trait P2PCommunicator: Port {
    /// 点对点发送。
    fn send(&self, x: &TensorView, to: u32) -> Result<()>;

    /// 点对点接收。
    fn recv(&self, from: u32) -> Result<TensorView>;

    /// 阻塞同步屏障。
    fn barrier(&self) -> Result<()>;
}

/// 通信组组合端口：集合通信 + P2P 两族；装配侧只面向本别名。
pub trait Communicator: CollectiveCommunicator + P2PCommunicator {}

impl<T: CollectiveCommunicator + P2PCommunicator> Communicator for T {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::std::error::FrameError;
    use crate::test::fixture_f32;

    /// 内存桩：坐标只读；集合族回显输入（无真实聚合算法，语义属 P2）；
    /// P2P 发送走通接缝，接收无对端回占位错误。字段仅 Copy 标量，天然 Send+Sync。
    struct StubComm {
        rank: u32,
        world: u32,
    }

    impl CollectiveCommunicator for StubComm {
        fn rank(&self) -> u32 {
            self.rank
        }

        fn world(&self) -> u32 {
            self.world
        }

        fn all_reduce(&self, x: &TensorView, _op: ReduceOp) -> Result<TensorView> {
            Ok(x.clone())
        }

        fn all_gather(&self, x: &TensorView, _dim: usize) -> Result<TensorView> {
            Ok(x.clone())
        }

        fn reduce_scatter(&self, x: &TensorView, _dim: usize) -> Result<TensorView> {
            Ok(x.clone())
        }

        fn broadcast(&self, _x: &mut TensorView, _root: u32) -> Result<()> {
            Ok(())
        }
    }

    impl P2PCommunicator for StubComm {
        fn send(&self, _x: &TensorView, _to: u32) -> Result<()> {
            Ok(())
        }

        fn recv(&self, _from: u32) -> Result<TensorView> {
            Err(FrameError::InvalidState(
                "stub communicator has no peer".into(),
            ))
        }

        fn barrier(&self) -> Result<()> {
            Ok(())
        }
    }

    crate::rstest!(reduce_op_variants_are_distinct_and_copy, [] {
        assert_eq!(ReduceOp::Sum, ReduceOp::Sum);
        assert_ne!(ReduceOp::Sum, ReduceOp::Mean);
        assert_ne!(ReduceOp::Max, ReduceOp::Min);
        // 四变体均可构造并经 Copy 复制到数组。
        let ops = [
            ReduceOp::Sum,
            ReduceOp::Mean,
            ReduceOp::Max,
            ReduceOp::Min,
        ];
        assert_eq!(ops.len(), 4);
    });

    crate::rstest!(stub_satisfies_combined_communicator_port, [] {
        let comm = StubComm { rank: 1, world: 2 };
        // 组合别名：两族同时实现即自动满足 Communicator；Port 边界要求 Send+Sync。
        fn assert_port<T: Communicator + Port + Send + Sync>(_: &T) {}
        assert_port(&comm);

        // dyn 分发：集合族坐标读取走得通。
        let coll: &dyn CollectiveCommunicator = &comm;
        assert_eq!(coll.rank(), 1);
        assert_eq!(coll.world(), 2);

        // dyn 分发：P2P 屏障与发送走通接缝，接收无对端回占位错误。
        let p2p: &dyn P2PCommunicator = &comm;
        assert!(p2p.barrier().is_ok());
        let view = fixture_f32(&[2], &[1.0, 2.0]);
        assert!(p2p.send(&view, 1).is_ok());
        assert!(p2p.recv(0).is_err());
    });

    crate::rstest!(stub_collective_echoes_view_on_seam, [] {
        let comm = StubComm { rank: 0, world: 1 };
        let view = fixture_f32(&[2, 3], &[1.0; 6]);
        let out = comm
            .all_reduce(&view, ReduceOp::Sum)
            .expect("collective seam echoes view");
        assert_eq!(out.shape().dims(), view.shape().dims());
    });
}
