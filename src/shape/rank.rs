//! 秩（轴数）几何：一等 [`Rank`] 值 + [`Shape`] 秩视图。
//!
//! 秩分类与相等校验收口在 [`Rank`]；维度内容与元素总数见 [`super::shape::Shape`]。
//! 本文件经 [`Shape`] 的公开访问器操作，不回引 tensor / device / dtype 等上层。

use super::shape::Shape;
use crate::std::error::{FrameError, Result};

/// 秩分类档位：按轴数划分的几何类别。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RankClass {
    /// 标量：秩 0。
    Scalar,
    /// 向量：秩 1。
    Vector,
    /// 矩阵：秩 2。
    Matrix,
    /// 高维：秩 ≥ 3。
    Higher,
}

/// 秩（轴数）一等几何值：封装维度个数，承载分类与相等校验。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rank(usize);

impl Rank {
    /// 由轴数构造。
    pub const fn new(rank: usize) -> Self {
        Self(rank)
    }

    /// 轴数原值。
    pub const fn get(self) -> usize {
        self.0
    }

    /// 是否标量（秩 0）。
    pub const fn is_scalar(self) -> bool {
        self.0 == 0
    }

    /// 是否等于期望轴数。
    pub const fn is(self, expected: usize) -> bool {
        self.0 == expected
    }

    /// 广播 / 对齐时取较大秩。
    pub const fn max(self, other: Rank) -> Self {
        if self.0 >= other.0 {
            self
        } else {
            other
        }
    }

    /// 秩分类档位。
    pub fn classify(self) -> RankClass {
        match self.0 {
            0 => RankClass::Scalar,
            1 => RankClass::Vector,
            2 => RankClass::Matrix,
            _ => RankClass::Higher,
        }
    }

    /// 校验秩等于 `expected`；不等返回 [`FrameError::ShapeMismatch`]，`dims` 为实际维度序列。
    pub fn checked(self, expected: usize, dims: &[usize]) -> Result<()> {
        if !self.is(expected) {
            return Err(FrameError::shape_mismatch(&[expected], dims));
        }
        Ok(())
    }
}

impl Shape {
    /// 一等秩值。
    pub fn rank_value(&self) -> Rank {
        Rank::new(self.dims().len())
    }

    /// 轴数（维度个数）；标量为 0。
    pub fn rank(&self) -> usize {
        self.rank_value().get()
    }

    /// 是否标量（秩 0）；标量元素总数为 1。
    pub fn is_scalar(&self) -> bool {
        self.rank_value().is_scalar()
    }

    /// 校验秩等于 `expected`；不等返回 [`FrameError::ShapeMismatch`]。
    pub fn rank_checked(&self, expected: usize) -> Result<()> {
        self.rank_value().checked(expected, self.dims())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(rank_classify_and_check, [] {
        assert_eq!(Rank::new(0).classify(), RankClass::Scalar);
        assert_eq!(Rank::new(1).classify(), RankClass::Vector);
        assert_eq!(Rank::new(2).classify(), RankClass::Matrix);
        assert_eq!(Rank::new(3).classify(), RankClass::Higher);

        let matrix = Rank::new(2);
        assert!(matrix.is(2));
        assert!(!matrix.is_scalar());
        assert_eq!(matrix.max(Rank::new(3)).get(), 3);
        assert_eq!(Rank::new(3).max(matrix).get(), 3);
        assert!(matrix.checked(2, &[2, 3]).is_ok());
        assert!(matrix.checked(1, &[2, 3]).is_err());
    });

    crate::rstest!(shape_rank_delegates_to_rank, [] {
        let scalar = Shape::new(&[]);
        assert_eq!(scalar.rank(), 0);
        assert!(scalar.is_scalar());
        assert_eq!(scalar.rank_value().classify(), RankClass::Scalar);
        assert!(scalar.rank_checked(0).is_ok());

        let matrix = Shape::new(&[2, 3]);
        assert_eq!(matrix.rank(), 2);
        assert!(!matrix.is_scalar());
        assert_eq!(matrix.rank_value().classify(), RankClass::Matrix);
        assert!(matrix.rank_checked(2).is_ok());
        assert!(matrix.rank_checked(1).is_err());
    });
}
