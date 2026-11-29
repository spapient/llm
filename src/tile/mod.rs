//! 分块编程 DSL：数据流 / 调度解耦，tile 级路由、量化、门控原语。

pub mod desc;
pub mod dsl;
pub mod primitives;

pub use desc::{MemLevel, ScheduleAnnot, TileBinding, TileDim};
pub use dsl::{CompiledKernel, ReduceKind, TileKernel, TileLowering, TileStmt};
pub use primitives::{QuantBlock, RouterConfig, RoutingResult, TilePrimitive, TilePrimitiveKernel};
