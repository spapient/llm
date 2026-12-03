//! 分块描述：tile 维度、内存层级、调度注解。
//!
//! 对照 TileLang：数据流（块在哪、搬什么、算什么）与调度空间
//! （线程绑定、布局、张量化、流水级数）分离——后者全部收进 [`ScheduleAnnot`]，
//! 作为注解交给 lowering 编译器，内核本体不写死硬件细节。
//!
//! 所有聚合描述都经 `checked` 构造入口校验不变量：维度为正、名称非空、
//! 流水级数 / 线程数 ≥1；连乘溢出走 checked 算术，不回绕。

use crate::dtype::DType;
use crate::std::error::{FrameError, Result};

crate::name_enum!(MemLevel {
    Global => "global",
    Shared => "shared",
    Fragment => "fragment",
    Local => "local",
});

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

    /// 校验各维为正；成功返回自身，便于链式装配。
    pub fn checked(m: usize, n: usize, k: usize) -> Result<Self> {
        if m == 0 || n == 0 || k == 0 {
            return Err(FrameError::InvalidState("tile dim must be positive".into()));
        }
        Ok(Self { m, n, k })
    }

    /// 块内元素总数；连乘溢出返回错误，不回绕。
    pub fn numel_checked(&self) -> Result<usize> {
        self.m
            .checked_mul(self.n)
            .and_then(|value| value.checked_mul(self.k))
            .ok_or_else(|| FrameError::InvalidState("tile numel overflow".into()))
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

impl ScheduleAnnot {
    /// 校验流水级数 ≥1、线程数 ≥1；其余为布尔开关。
    pub fn checked(num_stages: usize, threads: u32, unroll: bool, tensorize: bool) -> Result<Self> {
        if num_stages == 0 {
            return Err(FrameError::InvalidState("num_stages must be >= 1".into()));
        }
        if threads == 0 {
            return Err(FrameError::InvalidState("threads must be >= 1".into()));
        }
        Ok(Self {
            num_stages,
            threads,
            unroll,
            tensorize,
        })
    }

    /// 校验既有注解实例的不变量（供内核装配审计复用）。
    pub fn validate(&self) -> Result<()> {
        if self.num_stages == 0 {
            return Err(FrameError::InvalidState("num_stages must be >= 1".into()));
        }
        if self.threads == 0 {
            return Err(FrameError::InvalidState("threads must be >= 1".into()));
        }
        Ok(())
    }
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

impl TileBinding {
    /// 校验名称非空、行列均为正；名称按需归一成自有字符串。
    pub fn checked(
        name: impl Into<String>,
        rows: usize,
        cols: usize,
        dtype: DType,
        level: MemLevel,
    ) -> Result<Self> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(FrameError::InvalidState(
                "binding name must be non-empty".into(),
            ));
        }
        if rows == 0 || cols == 0 {
            return Err(FrameError::InvalidState(
                "binding dim must be positive".into(),
            ));
        }
        Ok(Self {
            name,
            rows,
            cols,
            dtype,
            level,
        })
    }

    /// 形参元素总数；连乘溢出返回错误。
    pub fn numel_checked(&self) -> Result<usize> {
        self.rows
            .checked_mul(self.cols)
            .ok_or_else(|| FrameError::InvalidState("binding numel overflow".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(tile_dim_checked_accepts_positive, [] {
        let dim = TileDim::checked(16, 32, 64).expect("dim");
        assert_eq!(dim.numel_checked().expect("numel"), 16 * 32 * 64);
    });

    crate::rstest!(tile_dim_zero_axis_rejected, [] {
        assert!(TileDim::checked(0, 32, 64).is_err());
        assert!(TileDim::checked(16, 0, 64).is_err());
        assert!(TileDim::checked(16, 32, 0).is_err());
    });

    crate::rstest!(tile_dim_numel_overflow_rejected, [] {
        let half = usize::MAX / 2 + 1;
        assert!(TileDim::checked(2, half, 2)
            .expect("dim")
            .numel_checked()
            .is_err());
    });

    crate::rstest!(schedule_checked_rejects_zero_stages_or_threads, [] {
        assert!(ScheduleAnnot::checked(0, 128, false, false).is_err());
        assert!(ScheduleAnnot::checked(1, 0, false, false).is_err());
        assert!(ScheduleAnnot::checked(2, 32, true, true).is_ok());
        assert!(ScheduleAnnot::default().validate().is_ok());
    });

    crate::rstest!(binding_checked_rejects_empty_name_and_zero_dim, [] {
        assert!(TileBinding::checked("  ", 4, 4, DType::F32, MemLevel::Global).is_err());
        assert!(TileBinding::checked("w", 0, 4, DType::F32, MemLevel::Global).is_err());
        assert!(TileBinding::checked("w", 4, 0, DType::F32, MemLevel::Shared).is_err());
        let binding =
            TileBinding::checked("w", 4, 8, DType::F32, MemLevel::Fragment).expect("binding");
        assert_eq!(binding.numel_checked().expect("numel"), 32);
    });

    crate::rstest!(mem_level_name_roundtrip, [] {
        for level in [
            MemLevel::Global,
            MemLevel::Shared,
            MemLevel::Fragment,
            MemLevel::Local,
        ] {
            assert_eq!(MemLevel::from_name(level.as_str()), Some(level));
        }
        assert!(MemLevel::from_name("nope").is_none());
    });

    crate::rstest!(schedule_validate_rejects_zero_stages_or_threads, [] {
        assert!(ScheduleAnnot {
            num_stages: 0,
            threads: 128,
            unroll: false,
            tensorize: false,
        }
        .validate()
        .is_err());
        assert!(ScheduleAnnot {
            num_stages: 1,
            threads: 0,
            unroll: false,
            tensorize: false,
        }
        .validate()
        .is_err());
    });

    crate::rstest!(binding_numel_overflow_rejected, [] {
        let half = usize::MAX / 2 + 1;
        let binding =
            TileBinding::checked("w", half, 2, DType::F32, MemLevel::Global).expect("binding");
        assert!(binding.numel_checked().is_err());
    });
}
