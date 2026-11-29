//! 内核调优策略：偏好档位链、分块尺寸、线程数、指令集。

use crate::device::IsaPreference;
use crate::std::error::{FrameError, Result};

/// 内核实现策略档位；dispatch 按 [`KernelPolicy::strategy`] 偏好链择优。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelStrategy {
    /// 主机朴素参考实现（对拍基准）。
    Reference,
    /// 向量化标量内核（SIMD 自动向量化 / 手写 intrinsics）。
    Vectorized,
    /// 接入厂商 BLAS / 算子库。
    Blas,
    /// 厂商专属加速内核（tensor core / NPU 指令等）。
    Vendor,
}

impl KernelStrategy {
    pub fn as_str(&self) -> &'static str {
        match self {
            KernelStrategy::Reference => "reference",
            KernelStrategy::Vectorized => "vectorized",
            KernelStrategy::Blas => "blas",
            KernelStrategy::Vendor => "vendor",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name.trim() {
            "reference" => KernelStrategy::Reference,
            "vectorized" => KernelStrategy::Vectorized,
            "blas" => KernelStrategy::Blas,
            "vendor" => KernelStrategy::Vendor,
            _ => return None,
        })
    }
}

/// 内核调优策略：偏好档位链、分块尺寸、线程数、指令集。`0` 表示取内核 / 后端默认。
#[derive(Clone, Debug)]
pub struct KernelPolicy {
    /// 策略偏好顺序（从优到次）；空表等价于 `[Reference]`。
    pub strategy: Vec<KernelStrategy>,
    pub tile_m: usize,
    pub tile_n: usize,
    pub tile_k: usize,
    /// 线程数；0 = 自动。
    pub threads: usize,
    pub isa: IsaPreference,
}

impl Default for KernelPolicy {
    fn default() -> Self {
        Self {
            strategy: Vec::new(),
            tile_m: 0,
            tile_n: 0,
            tile_k: 0,
            threads: 0,
            isa: IsaPreference::Auto,
        }
    }
}

impl KernelPolicy {
    /// 有效策略链：空表退回参考档。
    pub fn strategy_chain(&self) -> &[KernelStrategy] {
        if self.strategy.is_empty() {
            &[KernelStrategy::Reference]
        } else {
            &self.strategy
        }
    }
}

impl crate::config::Config for KernelPolicy {
    fn validate(&self) -> Result<()> {
        for (name, tile) in [
            ("tile_m", self.tile_m),
            ("tile_n", self.tile_n),
            ("tile_k", self.tile_k),
        ] {
            if tile == 0 {
                continue;
            }
            if tile == usize::MAX {
                return Err(FrameError::InvalidState(format!("{name} overflow")));
            }
        }
        Ok(())
    }
}
