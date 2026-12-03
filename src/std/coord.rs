//! 组内坐标与互斥锁共享校验（中立基座）。
//!
//! `rank` / `world` / `peer` 边界判断与锁 poison 映射收口到本模块，通信器、连接矩阵与
//! 进程内组状态不再重复内联同一组校验分支。函数对 lib 与 bin 装配侧均可见。

use crate::std::error::{FrameError, Result};
use std::sync::{LockResult, MutexGuard};

/// 校验组内坐标：`world > 0` 且 `rank ∈ [0, world)`。
pub fn validate_rank_world(rank: u32, world: u32) -> Result<()> {
    if world == 0 {
        return Err(FrameError::InvalidState("world size must be > 0".into()));
    }
    if rank >= world {
        return Err(FrameError::InvalidState(format!(
            "rank {rank} out of range [0, {world})"
        )));
    }
    Ok(())
}

/// 校验 peer 坐标 ∈ `[0, world)`；`world` 合法性由 [`validate_rank_world`] 前置保证。
pub fn validate_peer(peer: u32, world: u32) -> Result<()> {
    if peer >= world {
        return Err(FrameError::InvalidState(format!(
            "peer rank {peer} out of range [0, {world})"
        )));
    }
    Ok(())
}

/// 把互斥锁 poison 结果映射为内部错误，避免各调用方重复 `map_err`。
pub fn lock_mutex<T>(result: LockResult<MutexGuard<'_, T>>) -> Result<MutexGuard<'_, T>> {
    result.map_err(|_| FrameError::Internal("mutex poisoned".into()))
}
