//! # llm — 单 crate 大模型推理 / 训练框架骨架
//!
//! 分层自底向上（依赖方向严格单向，上层只依赖下层）：
//!
//! ```text
//! ┌──────────────────────────────────────────────────────────┐
//! │ engine   请求 · 连续批处理 · 分页 KV · 采样 · 权重加载      │
//! │ pipeline 图绑定设备 · 推理流水 · 阶段编排                   │
//! ├──────────────────────────────────────────────────────────┤
//! │ nn / module   模型层抽象 · 参数持有 · 结构树                 │
//! │ train         GradFn 反向图 · SGD/AdamW · 快照 · 并行通信   │
//! │ graph         计算图 IR · Pass 流水线 · VM 执行器           │
//! │ tile          分块 DSL · 数据流/调度解耦 · 路由/量化/门控    │
//! ├──────────────────────────────────────────────────────────┤
//! │ api / registry       算子·内核端口 · 注册表按 Device/DType/Shape 选核 │
//! │ strategy / profile    内核策略画像 · 设备/精度/并行/量化档案  │
//! │ reference             主机 oracle 参考内核与跨内核对拍        │
//! ├──────────────────────────────────────────────────────────┤
//! │ weight / format   权重包 · 主流格式适配 · 自有权重格式       │
//! ├──────────────────────────────────────────────────────────┤
//! │ context  执行上下文：设备绑定 · 框架适配 · 能力画像透传        │
//! │ meta     档案 schema 版本 · 档案路径锚点（不反向依赖上层）    │
//! │ device / framework  设备标识 · 厂商框架适配与能力查询        │
//! ├──────────────────────────────────────────────────────────┤
//! │ tensor  Storage + Shape + Stride + DType + Device（视图）  │
//! │ storage / shape / dtype   内存块 · 形状步长布局 · 精度       │
//! │ std   错误类型 · 档案/JSON 编解码 · 标量能力 trait 栈        │
//! └──────────────────────────────────────────────────────────┘
//!
//! 设计立场（对照业界调研结论，详见 README.md）：
//! - **后端装饰器可组合**（Burn）：`Autodiff`/`Fusion`/`Router` 这类能力以装饰器叠在基础后端上；
//!   骨架中表现为 `framework` 适配 + `registry` 选核 + `train::autodiff` 反向记录三层分离。
//! - **张量即视图**（candle/Burn）：`TensorView` 只持有 `Arc<Storage>` + 形状/步长/精度/设备，
//!   不复制内存；存储分配与视图解耦。
//! - **数据流与调度解耦**（TileLang）：`tile::dsl` 只描述块间搬移与计算，线程绑定/流水级数/
//!   布局/张量化等全部是 `ScheduleAnnot` 注解，交由 lowering 落地。
//! - **分页 KV + token-budget 连续批处理**（vLLM）：`engine::paged_kv` 块池 + 块表 + 引用计数 CoW，
//!   `engine::scheduler` 每步按 token 预算在 waiting/running 间混批。
//! - **反向图节点化**（PyTorch autograd）：`GradNode` 持 `GradFn` 与入边，叶子接 `AccumulateGrad`
//!   累积梯度；引擎按拓扑逆序执行。
//! - **权重格式**（safetensors/gguf）：`format` 适配主流格式；自有 L2MF 为 `format::stream` 的 `ManifestIndex`，取二者之长、避二者之短。

#![allow(clippy::new_without_default)]

/// 任意 GPU 后端 feature 开启时生效的 cfg 别名（七栈全组合共用一份列表，新增后端只改此一处）。
/// 双形态：`#[cfg_any_gpu!()]` 属性前缀，或 `cfg_any_gpu! { ... }` 批量包裹 item。
#[macro_export]
macro_rules! cfg_any_gpu {
    () => {
        cfg(any(
            feature = "metal",
            feature = "cuda",
            feature = "opencl",
            feature = "rocm",
            feature = "vulkan",
            feature = "sycl",
            feature = "musa"
        ))
    };
    ($($item:item)*) => {
        $(
            #[cfg(any(
                feature = "metal",
                feature = "cuda",
                feature = "opencl",
                feature = "rocm",
                feature = "vulkan",
                feature = "sycl",
                feature = "musa"
            ))]
            $item
        )*
    };
}

pub mod alloc;
pub mod api;
pub mod capability;
pub mod compress;
pub mod context;
pub mod data;
pub mod device;
pub mod dtype;
pub mod engine;
pub mod format;
pub mod graph;
pub mod identity;
pub mod meta;
pub mod nn;
pub mod pipeline;
pub mod prof;
pub mod profile;
pub mod reference;
pub mod registry;
pub mod shape;
pub mod std;
pub mod storage;
pub mod strategy;
pub mod tensor;
pub mod tile;
pub mod train;
pub mod weight;

pub mod test;

pub use std::error::{FrameError, Result};

// ── 核心类型统一再导出，上层 `use llm::prelude::*;` 即可 ──────────────
pub mod prelude {
    pub use crate::api::{
        CollectiveCommunicator, Communicator, ExecutableKernel, ExecutionContext, Kernel,
        KernelRegistry, KernelRunner, KernelSelector, OpKey, Operator, P2PCommunicator, ReduceOp,
    };
    pub use crate::context::Context;
    pub use crate::data::{
        Batch, BatchConfig, DataLoader, Dataset, DistributedSampler, VecDataset,
    };
    pub use crate::device::framework::FrameworkRegistry;
    pub use crate::device::{DeviceArchive, DeviceEntry, FrameworkArchive, FrameworkEntry};
    pub use crate::dtype::{DType, FloatInfo};
    pub use crate::graph::{Graph, VMExecutor};
    pub use crate::identity::{DeviceId, DeviceKind, Framework, Vendor};
    pub use crate::nn::{
        Embedding, GatedMlp, Gelu, Layer, LayerKind, LayerNorm, LayerRegistry, Linear, Residual,
        RmsNorm, Sequential, Softmax,
    };
    pub use crate::prof::module::{Forward, Module};
    pub use crate::prof::operator::{KernelOp, OpKind};
    pub use crate::prof::parameter::Parameter;
    pub use crate::prof::store::ParamStore;
    pub use crate::profile::parse_operators;
    pub use crate::profile::*;
    pub use crate::shape::{MemoryLayout, Rank, RankClass, Shape, Strides};
    pub use crate::std::scalar::{Arithmetic, Comparable, Float, Numeric, One, Scalar, Zero};
    pub use crate::storage::Storage;
    pub use crate::tensor::{Backend, BackendTensor, TensorView, TypedTensor};
    pub use crate::weight::WeightBag;
    pub use crate::{FrameError, Result};
}
