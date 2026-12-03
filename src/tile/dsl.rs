//! 分块编程 DSL：数据流语句 IR + 内核描述 + lowering 契约。
//!
//! 语句只描述“块之间怎么搬、怎么算”：多级 tile 从 Global staged 到 Shared，
//! 再进 Fragment 累加；线程绑定 / 流水 / 布局由 [`ScheduleAnnot`] 注解承载。
//! 这样把内存带宽瓶颈在算法层绕过去：DRAM 访问以大块为单位，计算尽量在
//! SRAM / 寄存器内复用 tile，减少 DRAM 往返次数。
//!
//! [`TileKernel::validate`] 是 IR 良构性收口：绑定 / 分配符号唯一、语句引用
//! 的缓冲均已声明、循环区间不倒置、流水级数 ≥1、算子源非空； lowering 与
//! dispatch 只接收通过审计的内核。

use super::desc::{MemLevel, ScheduleAnnot, TileBinding, TileDim};
use crate::device::framework::Framework;
use crate::dtype::DType;
use crate::prof::operator::OpKind;
use crate::std::error::{FrameError, Result};
use std::collections::HashSet;

crate::name_enum!(ReduceKind {
    Sum => "sum",
    Max => "max",
    Min => "min",
});

/// 沿指定维的归约方向。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceKind {
    Sum,
    Max,
    Min,
}

/// 数据流语句（硬件无关）。
#[derive(Clone, Debug, PartialEq, Eq)]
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
#[derive(Clone, Debug, PartialEq, Eq)]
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
#[derive(Clone, Debug, PartialEq, Eq)]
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

/// 校验符号表中存在引用缓冲；缺失则报未声明引用。
fn resolve(buffers: &HashSet<&str>, name: &str, what: &str) -> Result<()> {
    buffers.contains(name).then_some(()).ok_or_else(|| {
        FrameError::InvalidState(format!("{what} references undefined buffer `{name}`"))
    })
}

impl TileStmt {
    /// 单条语句良构性：缓冲符号可解析、循环区间 / 级数 / 算子源满足不变量。
    fn validate(&self, buffers: &HashSet<&str>) -> Result<()> {
        match self {
            Self::Alloc { name, dims, .. } => {
                if name.trim().is_empty() {
                    return Err(FrameError::InvalidState(
                        "alloc name must be non-empty".into(),
                    ));
                }
                TileDim::checked(dims.m, dims.n, dims.k)?;
            }
            Self::Copy { src, dst, .. } => {
                resolve(buffers, src, "copy src")?;
                resolve(buffers, dst, "copy dst")?;
            }
            Self::Gemm { a, b, c } => {
                resolve(buffers, a, "gemm a")?;
                resolve(buffers, b, "gemm b")?;
                resolve(buffers, c, "gemm c")?;
            }
            Self::Reduce { dst, .. } => resolve(buffers, dst, "reduce dst")?,
            Self::Parallel {
                var, range, body, ..
            } => {
                check_loop(var, range, body, buffers, "parallel")?;
            }
            Self::Pipelined {
                var,
                range,
                stages,
                body,
                ..
            } => {
                check_loop(var, range, body, buffers, "pipelined")?;
                if *stages == 0 {
                    return Err(FrameError::InvalidState(
                        "pipelined stages must be >= 1".into(),
                    ));
                }
            }
            Self::Compute { dst, srcs, .. } => {
                if srcs.is_empty() {
                    return Err(FrameError::InvalidState(
                        "compute needs at least one source".into(),
                    ));
                }
                resolve(buffers, dst, "compute dst")?;
                for src in srcs {
                    resolve(buffers, src, "compute src")?;
                }
            }
            Self::Clear { buf } => resolve(buffers, buf, "clear buf")?,
        }
        Ok(())
    }
}

/// 循环公共校验：索引名非空、区间不倒置、主体递归审计。
fn check_loop(
    var: &str,
    range: &(usize, usize),
    body: &[TileStmt],
    buffers: &HashSet<&str>,
    what: &str,
) -> Result<()> {
    if var.trim().is_empty() {
        return Err(FrameError::InvalidState(format!(
            "{what} var must be non-empty"
        )));
    }
    if range.0 > range.1 {
        return Err(FrameError::InvalidState(format!(
            "{what} range {}..{} is inverted",
            range.0, range.1
        )));
    }
    for stmt in body {
        stmt.validate(buffers)?;
    }
    Ok(())
}

impl TileKernel {
    /// IR 良构性收口：维度 / 注解合法，绑定与分配符号唯一，语句引用全部可解析。
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(FrameError::InvalidState(
                "kernel name must be non-empty".into(),
            ));
        }
        TileDim::checked(self.grid.m, self.grid.n, self.grid.k)?;
        TileDim::checked(self.block.m, self.block.n, self.block.k)?;
        self.schedule.validate()?;

        let mut buffers: HashSet<&str> = HashSet::new();
        for binding in self.inputs.iter().chain(&self.outputs) {
            TileBinding::checked(
                binding.name.clone(),
                binding.rows,
                binding.cols,
                binding.dtype,
                binding.level,
            )?;
            if !buffers.insert(binding.name.as_str()) {
                return Err(FrameError::InvalidState(format!(
                    "duplicate binding name `{}`",
                    binding.name
                )));
            }
        }
        for stmt in &self.stmts {
            if let TileStmt::Alloc { name, .. } = stmt {
                if !buffers.insert(name.as_str()) {
                    return Err(FrameError::InvalidState(format!(
                        "duplicate alloc name `{name}`"
                    )));
                }
            }
        }
        for stmt in &self.stmts {
            stmt.validate(&buffers)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;
    use crate::prof::operator::OpKind;
    use crate::tile::desc::{MemLevel, ScheduleAnnot, TileBinding, TileDim};

    fn binding(name: &str, rows: usize, cols: usize, level: MemLevel) -> TileBinding {
        TileBinding::checked(name, rows, cols, DType::F32, level).expect("binding")
    }

    fn valid_kernel() -> TileKernel {
        TileKernel {
            name: "gemm".into(),
            grid: TileDim::scalar(1),
            block: TileDim::checked(16, 16, 16).expect("block"),
            schedule: ScheduleAnnot::default(),
            inputs: vec![
                binding("a", 16, 16, MemLevel::Shared),
                binding("b", 16, 16, MemLevel::Shared),
            ],
            outputs: vec![binding("c", 16, 16, MemLevel::Fragment)],
            stmts: vec![TileStmt::Gemm {
                a: "a".into(),
                b: "b".into(),
                c: "c".into(),
            }],
        }
    }

    crate::rstest!(reduce_kind_name_roundtrip, [] {
        for kind in [ReduceKind::Sum, ReduceKind::Max, ReduceKind::Min] {
            assert_eq!(ReduceKind::from_name(kind.as_str()), Some(kind));
        }
        assert!(ReduceKind::from_name("prod").is_none());
    });

    crate::rstest!(valid_kernel_passes_audit, [] {
        assert!(valid_kernel().validate().is_ok());
    });

    crate::rstest!(alloc_buffer_resolves_to_copy, [] {
        let mut kernel = valid_kernel();
        kernel.stmts = vec![
            TileStmt::Alloc {
                name: "t".into(),
                level: MemLevel::Shared,
                dims: TileDim::scalar(4),
                dtype: DType::F32,
            },
            TileStmt::Copy {
                src: "a".into(),
                dst: "t".into(),
                src_tile: TileDim::scalar(4),
                dst_tile: TileDim::scalar(4),
            },
        ];
        assert!(kernel.validate().is_ok());
    });

    crate::rstest!(undefined_gemm_buffer_rejected, [] {
        let mut kernel = valid_kernel();
        kernel.stmts = vec![TileStmt::Gemm {
            a: "a".into(),
            b: "b".into(),
            c: "missing".into(),
        }];
        assert!(kernel.validate().is_err());
    });

    crate::rstest!(duplicate_binding_name_rejected, [] {
        let mut kernel = valid_kernel();
        kernel.inputs = vec![binding("a", 16, 16, MemLevel::Shared), binding("a", 16, 16, MemLevel::Shared)];
        assert!(kernel.validate().is_err());
    });

    crate::rstest!(unknown_copy_source_rejected, [] {
        let mut kernel = valid_kernel();
        kernel.stmts = vec![TileStmt::Copy {
            src: "ghost".into(),
            dst: "c".into(),
            src_tile: TileDim::scalar(4),
            dst_tile: TileDim::scalar(4),
        }];
        assert!(kernel.validate().is_err());
    });

    crate::rstest!(parallel_inverted_range_rejected, [] {
        let mut kernel = valid_kernel();
        kernel.stmts = vec![TileStmt::Parallel {
            var: "i".into(),
            range: (8, 2),
            body: Vec::new(),
        }];
        assert!(kernel.validate().is_err());
    });

    crate::rstest!(compute_empty_source_rejected, [] {
        let mut kernel = valid_kernel();
        kernel.stmts = vec![TileStmt::Compute {
            op: OpKind::Matmul,
            dst: "c".into(),
            srcs: Vec::new(),
        }];
        assert!(kernel.validate().is_err());
    });

    crate::rstest!(pipelined_zero_stages_rejected, [] {
        let mut kernel = valid_kernel();
        kernel.stmts = vec![TileStmt::Pipelined {
            var: "i".into(),
            range: (0, 4),
            stages: 0,
            body: Vec::new(),
        }];
        assert!(kernel.validate().is_err());
    });

    crate::rstest!(duplicate_alloc_name_rejected, [] {
        let mut kernel = valid_kernel();
        kernel.stmts = vec![
            TileStmt::Alloc {
                name: "t".into(),
                level: MemLevel::Shared,
                dims: TileDim::scalar(4),
                dtype: DType::F32,
            },
            TileStmt::Alloc {
                name: "t".into(),
                level: MemLevel::Shared,
                dims: TileDim::scalar(4),
                dtype: DType::F32,
            },
        ];
        assert!(kernel.validate().is_err());
    });

    crate::rstest!(valid_kernel_covers_reduce_clear_compute_and_loops, [] {
        // 综合合法 IR：分配 → 块搬移 → 归约 → 逐元素 → 清零 → 并行 / 流水循环主体递归审计。
        let mut kernel = valid_kernel();
        kernel.stmts = vec![
            TileStmt::Alloc {
                name: "t".into(),
                level: MemLevel::Shared,
                dims: TileDim::scalar(4),
                dtype: DType::F32,
            },
            TileStmt::Copy {
                src: "a".into(),
                dst: "t".into(),
                src_tile: TileDim::scalar(4),
                dst_tile: TileDim::scalar(4),
            },
            TileStmt::Reduce {
                dst: "c".into(),
                dim: 1,
                kind: ReduceKind::Sum,
            },
            TileStmt::Compute {
                op: OpKind::Silu,
                dst: "c".into(),
                srcs: vec!["c".into()],
            },
            TileStmt::Clear { buf: "t".into() },
            TileStmt::Parallel {
                var: "i".into(),
                range: (0, 2),
                body: vec![TileStmt::Copy {
                    src: "t".into(),
                    dst: "c".into(),
                    src_tile: TileDim::scalar(4),
                    dst_tile: TileDim::scalar(4),
                }],
            },
            TileStmt::Pipelined {
                var: "j".into(),
                range: (0, 2),
                stages: 2,
                body: vec![TileStmt::Clear { buf: "t".into() }],
            },
        ];
        assert!(kernel.validate().is_ok());
    });

    crate::rstest!(alloc_empty_name_and_nonpositive_dims_rejected, [] {
        let mut kernel = valid_kernel();
        kernel.stmts = vec![TileStmt::Alloc {
            name: " ".into(),
            level: MemLevel::Shared,
            dims: TileDim::scalar(4),
            dtype: DType::F32,
        }];
        assert!(kernel.validate().is_err());

        kernel.stmts = vec![TileStmt::Alloc {
            name: "t".into(),
            level: MemLevel::Shared,
            dims: TileDim::new(0, 4, 4),
            dtype: DType::F32,
        }];
        assert!(kernel.validate().is_err());
    });

    crate::rstest!(copy_gemm_reduce_undefined_buffer_rejected, [] {
        let mut kernel = valid_kernel();

        kernel.stmts = vec![TileStmt::Copy {
            src: "a".into(),
            dst: "ghost".into(),
            src_tile: TileDim::scalar(4),
            dst_tile: TileDim::scalar(4),
        }];
        assert!(kernel.validate().is_err());

        kernel.stmts = vec![TileStmt::Gemm {
            a: "ghost".into(),
            b: "b".into(),
            c: "c".into(),
        }];
        assert!(kernel.validate().is_err());
        kernel.stmts = vec![TileStmt::Gemm {
            a: "a".into(),
            b: "ghost".into(),
            c: "c".into(),
        }];
        assert!(kernel.validate().is_err());

        kernel.stmts = vec![TileStmt::Reduce {
            dst: "ghost".into(),
            dim: 1,
            kind: ReduceKind::Max,
        }];
        assert!(kernel.validate().is_err());
    });

    crate::rstest!(loop_var_empty_inverted_range_and_body_undefined_rejected, [] {
        let mut kernel = valid_kernel();

        kernel.stmts = vec![TileStmt::Parallel {
            var: " ".into(),
            range: (0, 2),
            body: Vec::new(),
        }];
        assert!(kernel.validate().is_err());

        kernel.stmts = vec![TileStmt::Parallel {
            var: "i".into(),
            range: (0, 2),
            body: vec![TileStmt::Clear { buf: "ghost".into() }],
        }];
        assert!(kernel.validate().is_err());

        kernel.stmts = vec![TileStmt::Pipelined {
            var: " ".into(),
            range: (0, 2),
            stages: 2,
            body: Vec::new(),
        }];
        assert!(kernel.validate().is_err());

        kernel.stmts = vec![TileStmt::Pipelined {
            var: "j".into(),
            range: (4, 1),
            stages: 2,
            body: Vec::new(),
        }];
        assert!(kernel.validate().is_err());

        kernel.stmts = vec![TileStmt::Pipelined {
            var: "j".into(),
            range: (0, 2),
            stages: 2,
            body: vec![TileStmt::Clear { buf: "ghost".into() }],
        }];
        assert!(kernel.validate().is_err());
    });

    crate::rstest!(compute_and_clear_undefined_rejected, [] {
        let mut kernel = valid_kernel();

        kernel.stmts = vec![TileStmt::Compute {
            op: OpKind::Silu,
            dst: "ghost".into(),
            srcs: vec!["c".into()],
        }];
        assert!(kernel.validate().is_err());

        kernel.stmts = vec![TileStmt::Compute {
            op: OpKind::Silu,
            dst: "c".into(),
            srcs: vec!["ghost".into()],
        }];
        assert!(kernel.validate().is_err());

        kernel.stmts = vec![TileStmt::Clear { buf: "ghost".into() }];
        assert!(kernel.validate().is_err());
    });

    crate::rstest!(kernel_empty_name_rejected, [] {
        let mut kernel = valid_kernel();
        kernel.name = " ".into();
        assert!(kernel.validate().is_err());
    });

    crate::rstest!(lowering_contract_object_safe_and_send_sync, [] {
        struct Stub;
        impl TileLowering for Stub {
            fn target(&self) -> Framework {
                Framework::native()
            }
            fn lower(&self, kernel: &TileKernel) -> Result<CompiledKernel> {
                Ok(CompiledKernel {
                    name: kernel.name.clone(),
                    entry: "stub".into(),
                    blob: Vec::new(),
                    framework: Framework::native(),
                })
            }
        }
        // 契约对象安全：可经 `dyn TileLowering` 调分发方法；且桩满足 Send+Sync 线程边界。
        let stub: &dyn TileLowering = &Stub;
        assert_eq!(stub.target(), Framework::native());
        let kernel = valid_kernel();
        let compiled = stub.lower(&kernel).expect("stub lowering");
        assert_eq!(compiled.name, kernel.name);
        assert_eq!(compiled.entry, "stub");
        assert!(compiled.blob.is_empty());
        assert_eq!(compiled.framework, Framework::native());
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Stub>();
    });
}
