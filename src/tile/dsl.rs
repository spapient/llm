//! 分块编程 DSL：数据流语句 IR + 内核描述 + lowering 契约。
//!
//! 语句只描述“块之间怎么搬、怎么算”：多级 tile 从 Global  staged 到 Shared，
//! 再进 Fragment 累加；线程绑定 / 流水 / 布局由 [`ScheduleAnnot`] 注解承载。
//! 这样把内存带宽瓶颈在算法层绕过去：DRAM 访问以大块为单位，计算尽量在
//! SRAM / 寄存器内复用 tile，减少 DRAM 往返次数。

use super::desc::{MemLevel, ScheduleAnnot, TileBinding, TileDim};
use crate::device::framework::Framework;
use crate::dtype::DType;
use crate::prof::operator::OpKind;
use crate::std::error::Result;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceKind {
    Sum,
    Max,
    Min,
}

/// 数据流语句（硬件无关）。
#[derive(Clone, Debug)]
pub enum TileStmt {
    /// 分配一块指定层级的 tile buffer。
    Alloc {
        name: String,
        level: MemLevel,
        dims: TileDim,
        dtype: DType,
    },
    /// 块拷贝：`src[src_tile] → dst[dst_tile]`。
    Copy {
        src: String,
        dst: String,
        src_tile: TileDim,
        dst_tile: TileDim,
    },
    /// tile 级 GEMM：`C_fragment = A_shared · B_shared`。
    Gemm { a: String, b: String, c: String },
    /// 沿指定维归约。
    Reduce {
        dst: String,
        dim: usize,
        kind: ReduceKind,
    },
    /// 线程级并行循环。
    Parallel {
        var: String,
        range: (usize, usize),
        body: Vec<TileStmt>,
    },
    /// 流水级循环（注解 stages 与 ScheduleAnnot.num_stages 对齐）。
    Pipelined {
        var: String,
        range: (usize, usize),
        stages: usize,
        body: Vec<TileStmt>,
    },
    /// 逐元素算子调用（激活、门控、量化等）。
    Compute {
        op: OpKind,
        dst: String,
        srcs: Vec<String>,
    },
    /// 清零 fragment 累加器。
    Clear { buf: String },
}

/// 一个 tile 内核：输入输出绑定 + 数据流体 + 调度注解。
#[derive(Clone, Debug)]
pub struct TileKernel {
    pub name: String,
    pub grid: TileDim,
    pub block: TileDim,
    pub schedule: ScheduleAnnot,
    pub inputs: Vec<TileBinding>,
    pub outputs: Vec<TileBinding>,
    pub stmts: Vec<TileStmt>,
}

/// 编译产物：目标框架相关的可加载内核映像与入口符号。
#[derive(Clone, Debug)]
pub struct CompiledKernel {
    pub name: String,
    pub entry: String,
    pub blob: Vec<u8>,
    pub framework: Framework,
}

/// Lowering 契约：把硬件无关的 tile 内核降到目标框架可执行映像。
pub trait TileLowering: Send + Sync {
    fn target(&self) -> Framework;
    fn lower(&self, kernel: &TileKernel) -> Result<CompiledKernel>;
}
