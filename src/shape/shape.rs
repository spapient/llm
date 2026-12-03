//! 形状、步长与内存布局几何。
//!
//! - [`Shape`]：维度序列；
//! - [`Strides`]：每维跨步（元素单位），行主 / 列主 / 分块布局各自推导；
//! - [`MemoryLayout`]：行主序、列主序或显式分块（块内布局由 [`BlockTile`] 描述）。
//!
//! 本模块是叶子域模块：只持中性几何值类型，向下复用 [`crate::std::error`]，
//! 不回引 tensor / device / dtype 等上层。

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
            .ok_or_else(|| FrameError::shape_mismatch(&[axis + 1], self.dims()))
    }

    /// 元素总数（各维乘积）；标量为 1。乘积溢出时返回错误，不回绕。
    pub fn numel_checked(&self) -> Result<usize> {
        let mut total = 1usize;
        for &dim in &self.dims {
            total = total
                .checked_mul(dim)
                .ok_or_else(|| FrameError::InvalidState("tensor numel overflow".into()))?;
        }
        Ok(total)
    }

    /// 是否含零维（元素总数为 0）。
    pub fn has_zero_dim(&self) -> bool {
        self.dims.contains(&0)
    }

    /// 尾部轴对齐的广播输出形状：维度为 1 的一侧对齐到另一侧；秩不同时缺失轴按 1 处理。
    /// 两维既不相等也不为 1 时返回 [`FrameError::ShapeMismatch`]。
    pub fn broadcast(&self, other: &Shape) -> Result<Shape> {
        let self_rank = self.rank_value();
        let other_rank = other.rank_value();
        let rank = self_rank.max(other_rank).get();
        let mut dims = Vec::with_capacity(rank);
        for slot in 0..rank {
            let a = self
                .dims
                .get(slot + rank - self_rank.get())
                .copied()
                .unwrap_or(1);
            let b = other
                .dims
                .get(slot + rank - other_rank.get())
                .copied()
                .unwrap_or(1);
            let merged = match (a, b) {
                (1, value) | (value, 1) => value,
                (same, value) if same == value => same,
                _ => return Err(FrameError::shape_mismatch(self.dims(), other.dims())),
            };
            dims.push(merged);
        }
        Ok(Shape::new(&dims))
    }

    /// 交换两轴；轴越界返回 [`FrameError::ShapeMismatch`]。
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Shape> {
        self.dim_checked(dim0)?;
        self.dim_checked(dim1)?;
        let mut dims = self.dims.clone();
        dims.swap(dim0, dim1);
        Ok(Shape::new(&dims))
    }

    /// 按轴置换重排维度；`axes` 须是 `0..rank` 的合法排列，越界 / 重复 / 秩不符拒绝。
    pub fn permute(&self, axes: &[usize]) -> Result<Shape> {
        check_permutation(self.rank(), axes)?;
        let dims: Vec<usize> = axes.iter().map(|&axis| self.dims[axis]).collect();
        Ok(Shape::new(&dims))
    }

    /// 删除大小为 `1` 的轴；该维非 `1` 或轴越界拒绝。
    pub fn squeeze(&self, axis: usize) -> Result<Shape> {
        let dim = self.dim_checked(axis)?;
        if dim != 1 {
            return Err(FrameError::shape_mismatch(&[1], &[dim]));
        }
        let dims: Vec<usize> = self
            .dims
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != axis)
            .map(|(_, value)| *value)
            .collect();
        Ok(Shape::new(&dims))
    }

    /// 在 `axis` 处插入大小为 `1` 的轴；`axis ∈ [0, rank]`，越界拒绝。
    pub fn unsqueeze(&self, axis: usize) -> Result<Shape> {
        if axis > self.rank() {
            return Err(FrameError::shape_mismatch(&[self.rank() + 1], &[axis]));
        }
        let mut dims = self.dims.clone();
        dims.insert(axis, 1);
        Ok(Shape::new(&dims))
    }

    /// 展平为一维；元素总数经溢出校验后作为唯一维度。
    pub fn flatten(&self) -> Result<Shape> {
        let numel = self.numel_checked()?;
        Ok(Shape::new(&[numel]))
    }

    /// 重排为给定维度；元素总数须守恒，乘积溢出或数量不符拒绝。
    pub fn reshape(&self, dims: &[usize]) -> Result<Shape> {
        let target = Shape::new(dims);
        let old = self.numel_checked()?;
        let new = target.numel_checked()?;
        if old != new {
            return Err(FrameError::shape_mismatch(&[old], &[new]));
        }
        Ok(target)
    }
}

/// 校验 `axes` 是 `0..rank` 的合法排列：秩相符、无越界、无重复。
fn check_permutation(rank: usize, axes: &[usize]) -> Result<()> {
    if axes.len() != rank {
        return Err(FrameError::shape_mismatch(&[rank], &[axes.len()]));
    }
    let mut seen = vec![false; rank];
    for &axis in axes {
        if axis >= rank {
            return Err(FrameError::shape_mismatch(&[rank], &[axis + 1]));
        }
        if seen[axis] {
            return Err(FrameError::Format(format!(
                "permute: duplicate axis {axis}"
            )));
        }
        seen[axis] = true;
    }
    Ok(())
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}]",
            self.dims
                .iter()
                .map(|dim| dim.to_string())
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
        match name.trim() {
            "row_major" => Some(MemoryLayout::RowMajor),
            "col_major" => Some(MemoryLayout::ColMajor),
            _ => None,
        }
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
        Self::contiguous(shape, true)
    }

    /// 列主序：第一维连续；连乘溢出时返回错误，不回绕。
    pub fn col_major_checked(shape: &Shape) -> Result<Self> {
        Self::contiguous(shape, false)
    }

    /// 连续布局步长；`row_major` 为行主序（末维连续），否则列主序（首维连续）。
    fn contiguous(shape: &Shape, row_major: bool) -> Result<Self> {
        let rank = shape.rank();
        let mut strides = vec![1usize; rank];
        if row_major {
            for i in (0..rank.saturating_sub(1)).rev() {
                strides[i] = strides[i + 1]
                    .checked_mul(shape.dim(i + 1))
                    .ok_or_else(|| FrameError::InvalidState("row-major stride overflow".into()))?;
            }
        } else {
            for i in 1..rank {
                strides[i] = strides[i - 1]
                    .checked_mul(shape.dim(i - 1))
                    .ok_or_else(|| FrameError::InvalidState("col-major stride overflow".into()))?;
            }
        }
        Ok(Self { strides })
    }

    /// 步长轴访问越界时返回 [`FrameError::ShapeMismatch`]。
    pub fn stride_checked(&self, axis: usize) -> Result<usize> {
        self.strides
            .get(axis)
            .copied()
            .ok_or_else(|| FrameError::shape_mismatch(&[axis + 1], &[]))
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
        expected.is_ok_and(|candidate| *self == candidate)
    }

    /// 坐标 → 元素偏移；坐标维数须与步长秩一致，连乘 / 累加溢出时返回错误，不回绕。
    pub fn offset_checked(&self, coord: &[usize]) -> Result<usize> {
        if coord.len() != self.strides.len() {
            return Err(FrameError::shape_mismatch(self.as_slice(), coord));
        }
        let mut total = 0usize;
        for (component, stride) in coord.iter().zip(&self.strides) {
            let term = component
                .checked_mul(*stride)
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
            return Err(FrameError::shape_mismatch(
                &[self.strides.len()],
                shape.dims(),
            ));
        }
        Ok(())
    }

    /// 按轴置换重排步长；`axes` 合法性与 [`Shape::permute`] 同口径。
    pub fn permute(&self, axes: &[usize]) -> Result<Strides> {
        check_permutation(self.strides.len(), axes)?;
        let strides: Vec<usize> = axes
            .iter()
            .map(|&axis| self.stride_checked(axis))
            .collect::<Result<Vec<_>>>()?;
        Ok(Strides::from_vec(strides))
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
        assert_eq!(s.stride_checked(0).expect("stride"), 12);
        assert_eq!(s.stride_checked(2).expect("stride"), 1);
    });

    crate::rstest!(col_major_first_dim_continuous, [[3, 4]] {
        let shape = Shape::new(&[3, 4]);
        let s = Strides::col_major_checked(&shape).expect("col major strides");
        assert!(s.is_contiguous(&shape, MemoryLayout::ColMajor));
        assert_eq!(s.stride_checked(0).expect("stride"), 1);
        assert_eq!(s.stride_checked(1).expect("stride"), 3);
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

    crate::rstest!(offset_rejects_coord_rank_mismatch, [] {
        let shape = Shape::new(&[2, 3, 4]);
        let strides = Strides::row_major_checked(&shape).expect("row major strides");
        assert!(strides.offset_checked(&[1, 2]).is_err());
        assert!(strides.offset_checked(&[1, 2, 3, 4]).is_err());
    });

    crate::rstest!(memory_layout_name_roundtrip, [] {
        for layout in [MemoryLayout::RowMajor, MemoryLayout::ColMajor] {
            let name = layout.as_str();
            assert_eq!(MemoryLayout::from_name(name), Some(layout));
        }
        // Blocked 不参与档案解析；未知串回 None。
        assert!(MemoryLayout::from_name("blocked").is_none());
        assert!(MemoryLayout::from_name("column_major").is_none());
    });

    crate::rstest!(shape_dim_checked_rejects_out_of_range, [] {
        let shape = Shape::new(&[2, 3, 4]);
        assert_eq!(shape.dim_checked(0).expect("axis in range"), 2);
        assert!(shape.dim_checked(shape.rank()).is_err());
    });

    crate::rstest!(strides_validate_rank_match, [] {
        let shape = Shape::new(&[2, 3, 4]);
        let strides = Strides::row_major_checked(&shape).expect("row major strides");
        assert!(strides.validate(&shape).is_ok());
        let wrong = Strides::from_vec(vec![1, 3]);
        assert!(wrong.validate(&shape).is_err());
    });

    crate::rstest!(broadcast_same_shape_kept, [] {
        let a = Shape::new(&[2, 3, 4]);
        let b = Shape::new(&[2, 3, 4]);
        assert_eq!(a.broadcast(&b).expect("broadcast").dims(), &[2, 3, 4]);
    });

    crate::rstest!(broadcast_unit_dim_expands, [] {
        let a = Shape::new(&[1, 3, 4]);
        let b = Shape::new(&[2, 3, 4]);
        assert_eq!(a.broadcast(&b).expect("broadcast").dims(), &[2, 3, 4]);
    });

    crate::rstest!(broadcast_trailing_axis, [] {
        let a = Shape::new(&[2, 2]);
        let b = Shape::new(&[2]);
        assert_eq!(a.broadcast(&b).expect("broadcast").dims(), &[2, 2]);
    });

    crate::rstest!(broadcast_rejects_incompatible, [] {
        let a = Shape::new(&[2, 3]);
        let b = Shape::new(&[2, 4]);
        assert!(a.broadcast(&b).is_err());
    });

    crate::rstest!(zero_dim_detected, [] {
        assert!(Shape::new(&[2, 0, 4]).has_zero_dim());
        assert!(!Shape::new(&[2, 3, 4]).has_zero_dim());
    });

    crate::rstest!(transpose_swaps_two_axes, [] {
        let shape = Shape::new(&[2, 3, 4]);
        let swapped = shape.transpose(0, 2).expect("transpose");
        assert_eq!(swapped.dims(), &[4, 3, 2]);
        assert!(shape.transpose(3, 0).is_err());
    });

    crate::rstest!(permute_reorders_and_rejects_bad_axes, [] {
        let shape = Shape::new(&[2, 3, 4]);
        let perm = shape.permute(&[2, 0, 1]).expect("permute");
        assert_eq!(perm.dims(), &[4, 2, 3]);
        assert!(shape.permute(&[0, 0, 1]).is_err());
        assert!(shape.permute(&[0, 3, 1]).is_err());
        assert!(shape.permute(&[0, 1]).is_err());
    });

    crate::rstest!(squeeze_removes_unit_axis, [] {
        let shape = Shape::new(&[1, 3, 1]);
        let squeezed = shape.squeeze(0).expect("squeeze");
        assert_eq!(squeezed.dims(), &[3, 1]);
        assert!(shape.squeeze(1).is_err());
        assert!(shape.squeeze(3).is_err());
    });

    crate::rstest!(unsqueeze_inserts_unit_axis, [] {
        let shape = Shape::new(&[3, 4]);
        let expanded = shape.unsqueeze(0).expect("unsqueeze");
        assert_eq!(expanded.dims(), &[1, 3, 4]);
        let mid = shape.unsqueeze(1).expect("unsqueeze");
        assert_eq!(mid.dims(), &[3, 1, 4]);
        assert!(shape.unsqueeze(3).is_err());
    });

    crate::rstest!(flatten_collapses_to_one_dim, [] {
        let shape = Shape::new(&[2, 3, 4]);
        assert_eq!(shape.flatten().expect("flatten").dims(), &[24]);
    });

    crate::rstest!(reshape_preserves_numel, [] {
        let shape = Shape::new(&[2, 6]);
        let reshaped = shape.reshape(&[3, 4]).expect("reshape");
        assert_eq!(reshaped.dims(), &[3, 4]);
        assert!(shape.reshape(&[3, 5]).is_err());
    });

    crate::rstest!(strides_permute_reorders_steps, [] {
        let shape = Shape::new(&[2, 3, 4]);
        let strides = Strides::row_major_checked(&shape).expect("row major");
        // 行主序步长 [12, 4, 1]；置换 [2,0,1] 后步长 [1,12,4]。
        let permuted = strides.permute(&[2, 0, 1]).expect("stride permute");
        assert_eq!(permuted.as_slice(), &[1, 12, 4]);
        assert!(strides.permute(&[0, 0, 1]).is_err());
    });
}
