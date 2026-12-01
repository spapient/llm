//! 分块编程 DSL：数据流 / 调度解耦，tile 级路由、量化、门控原语。
//!
//! 中性 IR 经 [`dsl::TileKernel::validate`] 良构审计后交 lowering 契约；
//! 真实内核映像、发射调度与设备执行属 P2 后端边界，本层不落地。

pub mod config;
pub mod desc;
pub mod dsl;
pub mod primitives;

pub use config::TileConfig;
pub use desc::{MemLevel, ScheduleAnnot, TileBinding, TileDim};
pub use dsl::{CompiledKernel, ReduceKind, TileKernel, TileLowering, TileStmt};
pub use primitives::{QuantBlock, RouterConfig, RoutingResult, TilePrimitive, TilePrimitiveKernel};
