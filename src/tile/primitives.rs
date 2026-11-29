//! tile 级原语：专家路由、分组量化、门控混合。
//!
//! 三者都是 LLM 中带宽敏感的算子：路由只取 top-k 专家的 tile，避免整列
//! 权重过 DRAM；分组量化把权重块打包存盘 / 驻留，反量化在 tile 内完成；
//! 门控混合在 fragment 内逐元素完成，不回写全局内存。

use crate::dtype::DType;
use crate::std::error::Result;
use crate::tensor::TensorView;

/// 路由配置：专家数、top-k、分组（按 token 组选专家）。
#[derive(Clone, Copy, Debug)]
pub struct RouterConfig {
    pub num_experts: usize,
    pub top_k: usize,
    pub group_size: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TilePrimitive {
    /// top-k 专家路由（打分 + 选择 + 索引表）。
    RouteTopK,
    /// 分组量化：权重按 `group_size` 成块打包到目标 dtype。
    GroupQuant { target: DType, group_size: usize },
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
#[derive(Clone, Debug)]
pub struct RoutingResult {
    pub expert_ids: Vec<u32>,
    pub weights: Vec<f32>,
    pub tokens_per_expert: Vec<usize>,
}

/// 量化块描述：块内权重数、块字节数、目标打包类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantBlock {
    pub dtype: DType,
    pub group_size: usize,
    pub block_bytes: usize,
}
