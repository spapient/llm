//! 分块描述：tile 维度、内存层级、调度注解。
//!
//! 对照 TileLang：数据流（块在哪、搬什么、算什么）与调度空间
//! （线程绑定、布局、张量化、流水级数）分离——后者全部收进 [`ScheduleAnnot`]，
//! 作为注解交给 lowering 编译器，内核本体不写死硬件细节。

use crate::dtype::DType;

/// 内存层级：DRAM 全局 → SRAM 共享 → 寄存器 fragment / 本地。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemLevel {
    Global,
    Shared,
    Fragment,
    Local,
}

/// 二维/三维 tile 尺寸（M/N/K）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileDim {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

impl TileDim {
    pub const fn new(m: usize, n: usize, k: usize) -> Self {
        Self { m, n, k }
    }

    pub const fn scalar(m: usize) -> Self {
        Self { m, n: 1, k: 1 }
    }
}

/// 调度注解：不参与数据流语义，只约束编译期 lowering。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ScheduleAnnot {
    /// 软件流水级数（对应 TileLang `Pipelined(num_stages=...)`）。
    pub num_stages: usize,
    /// 线程 / warps 绑定数。
    pub threads: u32,
    /// 是否循环展开。
    pub unroll: bool,
    /// 是否 lowering 到 tensor-core / ISA 张量指令。
    pub tensorize: bool,
}

impl Default for ScheduleAnnot {
    fn default() -> Self {
        Self {
            num_stages: 1,
            threads: 128,
            unroll: false,
            tensorize: false,
        }
    }
}

/// 张量绑定：内核形参的形状、精度与所处内存层级。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileBinding {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub dtype: DType,
    pub level: MemLevel,
}
