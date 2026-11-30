//! 内核选择策略：策略档位、偏好链、资格谓词与择优规则。
//!
//! 本模块只存纯数据 + 纯判定，不持有注册表结构、上下文句柄或档案装载；选核前用资格谓词
//! 过滤候选，替代散落的单点条件。策略链与资格集合来自 [`crate::profile::OperatorConfig`]，
//! 择优纯函数由 [`crate::registry`] 调用。

use crate::device::framework::{Capability, CapabilityFlag};
use crate::device::IsaPreference;
use crate::dtype::DType;
use crate::std::error::{FrameError, Result};
use crate::std::shape::MemoryLayout;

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

crate::name_enum!(KernelStrategy {
    Reference => "reference",
    Vectorized => "vectorized",
    Blas => "blas",
    Vendor => "vendor",
});

/// 内核资格谓词：声明候选可处理的精度 / 布局 / 形状下界 / 必备能力；空集合表示该维度不限制。
///
/// 纯数据 + 纯判定，不依赖后端 trait；布局集合与形状下界待装配期从算子签名派生，骨架期空集合
/// 放行；能力画像缺失（`None`）时凡声明了必备能力即视为不满足，保守拒绝。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KernelEligibility {
    pub dtypes: Vec<DType>,
    pub layouts: Vec<MemoryLayout>,
    pub min_shape: Vec<usize>,
    pub capability: Vec<CapabilityFlag>,
}

impl KernelEligibility {
    /// 运行时输入是否满足资格：精度 / 布局逐值比对；形状下界逐轴比对；能力标志逐项核对。
    pub fn matches(
        &self,
        dtype: DType,
        layout: MemoryLayout,
        shape: &[usize],
        capability: Option<&Capability>,
    ) -> bool {
        self.explain(dtype, layout, shape, capability).is_none()
    }

    /// 返回首个不满足的约束维度（`"dtype" | "layout" | "shape" | "capability"`）；全部满足返回 `None`。
    pub fn explain(
        &self,
        dtype: DType,
        layout: MemoryLayout,
        shape: &[usize],
        capability: Option<&Capability>,
    ) -> Option<&'static str> {
        if !self.dtypes.is_empty() && !self.dtypes.contains(&dtype) {
            return Some("dtype");
        }
        if !self.layouts.is_empty() && !self.layouts.contains(&layout) {
            return Some("layout");
        }
        if self
            .min_shape
            .iter()
            .zip(shape)
            .any(|(bound, dim)| dim < bound)
        {
            return Some("shape");
        }
        if !self.capability.is_empty() {
            match capability {
                None => return Some("capability"),
                Some(cap) => {
                    if self.capability.iter().any(|flag| !cap.supports(*flag)) {
                        return Some("capability");
                    }
                }
            }
        }
        None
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

    /// 策略不变量校验：分块为 `0` 时取默认；`usize::MAX` 视为溢出。
    pub fn validate(&self) -> Result<()> {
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
