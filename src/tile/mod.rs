//! 分块编程 DSL：数据流 / 调度解耦，tile 级路由、量化、门控原语。
//!
//! 中性 IR 经 [`dsl::TileKernel::validate`] 良构审计后交 lowering 契约，两个生产后端：
//! 宿主 [`host::ReferenceTileLowering`]（描述 → 字节码 → 宿主解释执行，[`host::TileProgram`]）
//! 与设备 [`device::DeviceTileLowering`]（描述 → 字节码 → 桥缓冲 + 按编号内核，cuda/musa）。
//! 设备归约 / 设备侧流水调度仍属 P2 后端边界。

pub mod config;
pub mod desc;
pub mod dsl;
pub mod host;
pub mod primitives;

#[cfg(any(feature = "cuda", feature = "musa"))]
pub mod device;

pub use config::TileConfig;
pub use desc::{MemLevel, ScheduleAnnot, TileBinding, TileDim};
pub use dsl::{CompiledKernel, ReduceKind, TileKernel, TileLowering, TileStmt};
pub use host::{ReferenceTileLowering, TileProgram};
pub use primitives::{QuantBlock, RouterConfig, RoutingResult, TilePrimitive, TilePrimitiveKernel};

#[cfg(any(feature = "cuda", feature = "musa"))]
pub use device::{DeviceTileLowering, DeviceTileProgram, ElemOp};
