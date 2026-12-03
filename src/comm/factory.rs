//! 通信后端配置与工厂：按 [`CommConfig`] 选择 concrete 通信器，产出 `Box<dyn Communicator>`。
//!
//! - `InMemory`：进程内 [`LocalCommunicator`]，单测 / 单机多 rank 直接可用。
//! - `Rpc`：TCP [`RpcCommunicator`]；连接引导（listener 接纳 + 端点握手）属部署编排，
//!   工厂首版返回未实现槽位，流装配接口见 [`RpcCommunicator::from_streams`](super::rpc::RpcCommunicator)。
//! - `Nccl`：NVIDIA NCCL 后端为 feature 门控槽位；仓内不引 FFI / 系统库，未启用时显式报未实现。

use crate::api::communicator::Communicator;
use crate::api::contract::Result;
use crate::comm::local::LocalCommunicator;
use crate::std::error::FrameError;

/// 通信后端选型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommBackend {
    /// 进程内共享通道矩阵。
    InMemory,
    /// 自研 TCP RPC。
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
        if self.world == 0 {
            return Err(FrameError::InvalidState("world size must be > 0".into()));
        }
        if self.rank >= self.world {
            return Err(FrameError::InvalidState(format!(
                "rank {} out of range [0, {})",
                self.rank, self.world
            )));
        }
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
    use super::*;

    crate::rstest!(factory_builds_in_memory_communicator_for_each_rank, [] {
        for rank in 0..2 {
            let comm = CommConfig::in_memory(rank, 2).build().expect("build");
            assert_eq!(comm.rank(), rank);
            assert_eq!(comm.world(), 2);
        }
    });

    crate::rstest!(factory_rejects_bad_rank_world, [] {
        let bad = CommConfig {
            backend: CommBackend::InMemory,
            rank: 2,
            world: 2,
            endpoints: Vec::new(),
        };
        assert!(bad.build().is_err());
    });

    crate::rstest!(factory_rpc_and_nccl_are_gated_slots, [] {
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
}
