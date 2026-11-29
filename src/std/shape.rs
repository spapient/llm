//! 形状、步长与内存布局。
//!
//! - `Shape`：维度序列；
//! - `Strides`：每维跨步（元素单位），行主 / 列主 / 分块布局各自推导；
//! - `MemoryLayout`：行主序、列主序或显式分块（块内布局由 `BlockTile` 描述）。

use crate::std::error::{FrameError, Result};
use std::fmt;

/// 张量维度序列。空 `Shape` 标量。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: Vec<usize>,
}

impl Shape {
    pub fn new(dims: &[usize]) -> Self {
        Self {
            dims: dims.to_vec(),
        }
    }

    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// 原始轴访问；调用方必须保证 `axis < rank`（内部迭代路径用）。对外入口走
    /// [`dim_checked`](Self::dim_checked)。
    pub fn dim(&self, axis: usize) -> usize {
        self.dims[axis]
    }

    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// 轴访问越界时返回 [`FrameError::ShapeMismatch`]。
    pub fn dim_checked(&self, axis: usize) -> Result<usize> {
        self.dims
            .get(axis)
            .copied()
            .ok_or_else(|| FrameError::ShapeMismatch {
                expected: Shape::new(&[axis + 1]),
                actual: self.clone(),
            })
    }

    /// 元素总数（各维乘积）；标量为 1。乘积溢出时返回错误，不回绕。
    pub fn numel_checked(&self) -> Result<usize> {
        let mut total = 1usize;
        for &d in &self.dims {
            total = total
                .checked_mul(d)
                .ok_or_else(|| FrameError::InvalidState("tensor numel overflow".into()))?;
        }
        Ok(total)
    }

    pub fn is_scalar(&self) -> bool {
        self.dims.is_empty() || (self.dims.len() == 1 && self.dims[0] == 1)
    }

    /// 沿指定轴替换尺寸；轴越界返回错误。
    pub fn with_axis_checked(&self, axis: usize, size: usize) -> Result<Shape> {
        self.dim_checked(axis)?;
        let mut d = self.dims.clone();
        d[axis] = size;
        Ok(Shape::new(&d))
    }

    pub fn matches(&self, other: &Shape) -> bool {
        self.dims == other.dims
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(numel_row_major, [[2, 3, 4], 24] {
        let shape = Shape::new(&[2, 3, 4]);
        assert_eq!(shape.numel_checked().expect("numel"), 24);
        let s = Strides::row_major_checked(&shape).expect("row major strides");
        assert!(s.is_contiguous(&shape, MemoryLayout::RowMajor));
        assert_eq!(s.get(0), 12);
        assert_eq!(s.get(2), 1);
    });

    crate::rstest!(col_major_first_dim_continuous, [[3, 4]] {
        let shape = Shape::new(&[3, 4]);
        let s = Strides::col_major_checked(&shape).expect("col major strides");
        assert!(s.is_contiguous(&shape, MemoryLayout::ColMajor));
        assert_eq!(s.get(0), 1);
        assert_eq!(s.get(1), 3);
    });

    crate::rstest!(stride_overflow_rejected, [] {
        // 尾部维度连乘超过 usize：行主序 stride[0] 与列主序 stride[1] 均拒绝回绕。
        let half = usize::MAX / 2 + 1;
        let shape = Shape::new(&[2, half, 2]);
        assert!(Strides::row_major_checked(&shape).is_err());
        assert!(Strides::col_major_checked(&shape).is_err());
    });

    crate::rstest!(offset_checked_sums_coordinate, [] {
        let shape = Shape::new(&[2, 3, 4]);
        let strides = Strides::row_major_checked(&shape).expect("row major strides");
        let offset = strides
            .offset_checked(&[1, 2, 3])
            .expect("coordinate offset");
        assert_eq!(offset, 12 + 2 * 4 + 3);
    });
}

impl From<Vec<usize>> for Shape {
    fn from(dims: Vec<usize>) -> Self {
        Shape::new(&dims)
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}]",
            self.dims
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",")
        )
    }
}

/// 分块描述：把二维 tile 沿 M/N/K 切到固定块，供共享内存 / 寄存器 fragment 布局使用。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockTile {
    pub block_m: usize,
    pub block_n: usize,
    pub block_k: usize,
}

impl BlockTile {
    pub const fn new(block_m: usize, block_n: usize, block_k: usize) -> Self {
        Self {
            block_m,
            block_n,
            block_k,
        }
    }
}

/// 内存布局。`Blocked` 用于量化块布局 / tensor-core fragment 排布。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum MemoryLayout {
    #[default]
    RowMajor,
    ColMajor,
    Blocked(BlockTile),
}

impl MemoryLayout {
    /// 规范名（档案 / 日志统一锚点）；`Blocked` 不参与档案解析。
    pub fn as_str(&self) -> &'static str {
        match self {
            MemoryLayout::RowMajor => "row_major",
            MemoryLayout::ColMajor => "col_major",
            MemoryLayout::Blocked(_) => "blocked",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name.trim() {
            "row_major" => MemoryLayout::RowMajor,
            "col_major" => MemoryLayout::ColMajor,
            _ => return None,
        })
    }
}

/// 每维步长（元素单位）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Strides {
    strides: Vec<usize>,
}

impl Strides {
    pub fn from_vec(strides: Vec<usize>) -> Self {
        Self { strides }
    }

    /// 行主序：最后一维连续；连乘溢出时返回错误，不回绕。
    pub fn row_major_checked(shape: &Shape) -> Result<Self> {
        let mut s = vec![1usize; shape.rank()];
        for i in (0..shape.rank().saturating_sub(1)).rev() {
            s[i] = s[i + 1]
                .checked_mul(shape.dim(i + 1))
                .ok_or_else(|| FrameError::InvalidState("row-major stride overflow".into()))?;
        }
        Ok(Self { strides: s })
    }

    /// 列主序：第一维连续；连乘溢出时返回错误，不回绕。
    pub fn col_major_checked(shape: &Shape) -> Result<Self> {
        let mut s = vec![1usize; shape.rank()];
        for i in 1..shape.rank() {
            s[i] = s[i - 1]
                .checked_mul(shape.dim(i - 1))
                .ok_or_else(|| FrameError::InvalidState("col-major stride overflow".into()))?;
        }
        Ok(Self { strides: s })
    }

    /// 原始步长访问；调用方必须保证 `axis < rank`。对外入口走
    /// [`get_checked`](Self::get_checked)。
    pub fn get(&self, axis: usize) -> usize {
        self.strides[axis]
    }

    /// 步长轴访问越界时返回 [`FrameError::ShapeMismatch`]。
    pub fn get_checked(&self, axis: usize) -> Result<usize> {
        self.strides
            .get(axis)
            .copied()
            .ok_or_else(|| FrameError::ShapeMismatch {
                expected: Shape::new(&[axis + 1]),
                actual: Shape::new(&[]),
            })
    }

    pub fn as_slice(&self) -> &[usize] {
        &self.strides
    }

    /// 是否与给定布局的连续步长一致；期望步长推导溢出时按非连续处理。
    pub fn is_contiguous(&self, shape: &Shape, layout: MemoryLayout) -> bool {
        let expected = match layout {
            MemoryLayout::RowMajor => Self::row_major_checked(shape),
            MemoryLayout::ColMajor => Self::col_major_checked(shape),
            MemoryLayout::Blocked(_) => return false,
        };
        expected.is_ok_and(|expected| *self == expected)
    }

    /// 坐标 → 元素偏移；连乘 / 累加溢出时返回错误，不回绕。坐标合法性由调用方保证。
    pub fn offset_checked(&self, coord: &[usize]) -> Result<usize> {
        let mut total = 0usize;
        for (c, s) in coord.iter().zip(&self.strides) {
            let term = c
                .checked_mul(*s)
                .ok_or_else(|| FrameError::InvalidState("stride offset overflow".into()))?;
            total = total
                .checked_add(term)
                .ok_or_else(|| FrameError::InvalidState("stride offset overflow".into()))?;
        }
        Ok(total)
    }

    /// 校验步长维数与形状一致。
    pub fn validate(&self, shape: &Shape) -> Result<()> {
        if self.strides.len() != shape.rank() {
            return Err(FrameError::ShapeMismatch {
                expected: Shape::new(&[self.strides.len()]),
                actual: shape.clone(),
            });
        }
        Ok(())
    }
}
