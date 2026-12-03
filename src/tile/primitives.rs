//! tile 级原语：专家路由、分组量化、门控混合。
//!
//! 三者都是 LLM 中带宽敏感的算子：路由只取 top-k 专家的 tile，避免整列
//! 权重过 DRAM；分组量化把权重块打包存盘 / 驻留，反量化在 tile 内完成；
//! 门控混合在 fragment 内逐元素完成，不回写全局内存。

use crate::dtype::DType;
use crate::std::error::{FrameError, Result};
use crate::tensor::TensorView;

/// 路由配置：专家数、top-k、分组（按 token 组选专家）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouterConfig {
    pub num_experts: usize,
    pub top_k: usize,
    pub group_size: usize,
}

impl RouterConfig {
    /// 校验：专家数 >0；`1 ≤ top_k ≤ num_experts`；分组大小 >0。
    pub fn checked(num_experts: usize, top_k: usize, group_size: usize) -> Result<Self> {
        if num_experts == 0 {
            return Err(FrameError::InvalidState("num_experts must be > 0".into()));
        }
        if top_k == 0 || top_k > num_experts {
            return Err(FrameError::InvalidState(
                "top_k must be in 1..=num_experts".into(),
            ));
        }
        if group_size == 0 {
            return Err(FrameError::InvalidState("group_size must be > 0".into()));
        }
        Ok(Self {
            num_experts,
            top_k,
            group_size,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TilePrimitive {
    /// top-k 专家路由（打分 + 选择 + 索引表）。
    RouteTopK,
    /// 分组量化：权重按块打包到目标 dtype，块元信息由 [`QuantBlock`] 承载。
    GroupQuant { block: QuantBlock },
    /// 门控混合：`gate ⊙ up`。
    GateMix,
    /// tile 内逐元素激活。
    Activate,
}

/// tile 原语执行契约：输入输出为视图，具体 tile 内核由 lowering 产物注册到 dispatch。
pub trait TilePrimitiveKernel: Send + Sync {
    fn primitive(&self) -> TilePrimitive;
    fn run(&self, inputs: &[TensorView]) -> Result<Vec<TensorView>>;
}

/// 路由结果：选中专家索引 + 权重 + 每 token 归属。
#[derive(Clone, Debug, PartialEq)]
pub struct RoutingResult {
    pub expert_ids: Vec<u32>,
    pub weights: Vec<f32>,
    pub tokens_per_expert: Vec<usize>,
}

/// 量化块描述：块内权重数、目标打包类型；块字节数由精度派生，不允许独立漂移。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantBlock {
    dtype: DType,
    group_size: usize,
    block_bytes: usize,
}

impl QuantBlock {
    /// 校验分组大小 >0；块字节数按目标精度 `byte_len(group_size)` 一次派生。
    pub fn checked(dtype: DType, group_size: usize) -> Result<Self> {
        if group_size == 0 {
            return Err(FrameError::InvalidState("group_size must be > 0".into()));
        }
        let block_bytes = dtype.byte_len(group_size);
        Ok(Self {
            dtype,
            group_size,
            block_bytes,
        })
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn group_size(&self) -> usize {
        self.group_size
    }

    pub fn block_bytes(&self) -> usize {
        self.block_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(router_config_checked, [] {
        assert!(RouterConfig::checked(8, 2, 64).is_ok());
        assert!(RouterConfig::checked(0, 2, 64).is_err());
        assert!(RouterConfig::checked(8, 0, 64).is_err());
        assert!(RouterConfig::checked(8, 9, 64).is_err());
        assert!(RouterConfig::checked(8, 2, 0).is_err());
    });

    crate::rstest!(quant_block_derives_block_bytes, [] {
        let block = QuantBlock::checked(DType::F32, 4).expect("block");
        assert_eq!(block.group_size(), 4);
        assert_eq!(block.block_bytes(), 16);
        assert_eq!(block.dtype(), DType::F32);
        assert!(QuantBlock::checked(DType::F32, 0).is_err());
    });

    crate::rstest!(group_quant_carries_block, [] {
        let block = QuantBlock::checked(DType::F32, 4).expect("block");
        let primitive = TilePrimitive::GroupQuant { block };
        match primitive {
            TilePrimitive::GroupQuant { block: got } => assert_eq!(got, block),
            other => panic!("unexpected primitive {other:?}"),
        }
    });

    crate::rstest!(router_config_field_roundtrip, [] {
        let router = RouterConfig::checked(8, 2, 64).expect("router");
        assert_eq!(router.num_experts, 8);
        assert_eq!(router.top_k, 2);
        assert_eq!(router.group_size, 64);
        // top_k 下界 1 与上界 num_experts 均合法闭区间。
        assert!(RouterConfig::checked(8, 1, 64).is_ok());
        assert!(RouterConfig::checked(8, 8, 64).is_ok());
    });

    crate::rstest!(quant_block_bytes_match_dtype_derivation, [] {
        for dtype in [DType::F32, DType::I32, DType::I16, DType::I8, DType::F16] {
            let block = QuantBlock::checked(dtype, 4).expect("block");
            assert_eq!(block.block_bytes(), dtype.byte_len(4));
            assert_eq!(block.group_size(), 4);
            assert_eq!(block.dtype(), dtype);
        }
    });

    crate::rstest!(primitive_variants_are_closed_set, [] {
        let route = TilePrimitive::RouteTopK;
        let gate = TilePrimitive::GateMix;
        let activate = TilePrimitive::Activate;
        let quant = TilePrimitive::GroupQuant {
            block: QuantBlock::checked(DType::F32, 4).expect("block"),
        };
        assert!(matches!(route, TilePrimitive::RouteTopK));
        assert!(matches!(gate, TilePrimitive::GateMix));
        assert!(matches!(activate, TilePrimitive::Activate));
        assert!(matches!(quant, TilePrimitive::GroupQuant { .. }));
    });
}
