//! 分块编程 DSL：数据流 / 调度解耦，tile 级路由、量化、门控原语。
//!
//! 中性 IR 经 [`dsl::TileKernel::validate`] 良构审计后交 lowering 契约；
//! 宿主 lowering 后端 [`host::ReferenceTileLowering`] 已落地「描述 → 字节码 →
//! 宿主解释执行」闭环（[`host::TileProgram`]），设备侧映像 / 发射调度仍属
//! P2 后端边界。

pub mod config;
pub mod desc;
pub mod dsl;
pub mod host;
pub mod primitives;

pub use config::TileConfig;
pub use desc::{MemLevel, ScheduleAnnot, TileBinding, TileDim};
pub use dsl::{CompiledKernel, ReduceKind, TileKernel, TileLowering, TileStmt};
pub use host::{ReferenceTileLowering, TileProgram};
pub use primitives::{QuantBlock, RouterConfig, RoutingResult, TilePrimitive, TilePrimitiveKernel};
