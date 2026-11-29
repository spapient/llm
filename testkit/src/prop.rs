//! 属性测试层：确定性种子引擎 + 有界生成器，零外部依赖。
//!
//! - [`Rng`]：xorshift64* 确定性伪随机；同一种子可复现失败用例；
//! - [`Property`]：不变量契约；[`run`] 按种子序列跑 N 轮，失败回带种子与轮次定位；
//! - 生成器（[`gen_dims`] / [`gen_shape`] / [`gen_dtype`]）维度与值域有界，保证单测快速。
//!
//! 取舍：骨架阶段不引 quickcheck / proptest，也不实现自动缩减压栈；属性只做覆盖性抽查，
//! 失败用例由种子复现，示例最小化与失败快照留 P2。

use llm2::dtype::DType;
use llm2::std::shape::Shape;

/// 属性校验结果：违背不变量时携带描述字符串，不走框架错误类型。
type PropResult = std::result::Result<(), String>;

/// 确定性 PRNG（xorshift64*）。
#[derive(Clone, Copy, Debug)]
pub struct Rng(u64);

impl Rng {
    /// 种子规范化：0 映射到 1，避免退化成恒定输出。
    pub fn seed(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_4300_0000_0000)
    }

    /// 取 `0..bound` 内的有界整数；`bound <= 1` 时返回 0。
    ///
    /// 拒绝采样剔除超出完整模数区间的尾段，消除取模在 `bound` 非 2 的幂时的分布偏置。
    pub fn below(&mut self, bound: usize) -> usize {
        match bound {
            0 | 1 => 0,
            bound => {
                let bound = bound as u64;
                let limit = u64::MAX - (u64::MAX % bound);
                loop {
                    let value = self.next_u64();
                    if value < limit {
                        return (value % bound) as usize;
                    }
                }
            }
        }
    }

    /// 从固定候选集里等概挑一个。
    pub fn pick<T: Copy>(&mut self, choices: &[T]) -> T {
        choices[self.below(choices.len())]
    }
}

/// 属性不变量契约：每轮由随机输入触发一次校验。
pub trait Property {
    /// 不变量名（失败报告定位用）。
    fn name(&self) -> &str;

    /// 跑一轮；违背不变量时返回带描述的 `Err`。
    fn check(&self, rng: &mut Rng) -> PropResult;
}

/// 按 `seed` 派生 `cases` 轮输入跑属性；任一轮失败即 panic，回带种子 / 轮次 / 用例数。
pub fn run<P: Property>(prop: &P, seed: u64, cases: usize) {
    for round in 0..cases {
        let mut rng = Rng::seed(seed.wrapping_add(round as u64));
        if let Err(reason) = prop.check(&mut rng) {
            panic!(
                "property `{}` failed: seed={seed} round={round}/{cases}: {reason}",
                prop.name()
            );
        }
    }
}

// ── 有界生成器 ──────────────────────────────────────────────────────

const MAX_RANK: usize = 4;
const MAX_DIM: usize = 8;

/// 生成 1..=4 维、每维 1..=8 的形状维度。
pub fn gen_dims(rng: &mut Rng) -> Vec<usize> {
    let rank = 1 + rng.below(MAX_RANK);
    (0..rank).map(|_| 1 + rng.below(MAX_DIM)).collect()
}

pub fn gen_shape(rng: &mut Rng) -> Shape {
    Shape::new(&gen_dims(rng))
}

/// 主机可逐元素持有的精度子集（量化 / 子字节类型走独立打包路径，不进本生成集）。
const HOST_DTYPES: [DType; 5] = [DType::F32, DType::F64, DType::F16, DType::I32, DType::I8];

pub fn gen_dtype(rng: &mut Rng) -> DType {
    rng.pick(&HOST_DTYPES)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unit::fixture_view;
    use llm2::rstest;
    use llm2::std::shape::{MemoryLayout, Strides};
    use llm2::weight::{WeightBag, WeightEntry};

    struct ShapeNumelProduct;

    impl Property for ShapeNumelProduct {
        fn name(&self) -> &str {
            "shape numel equals dim product"
        }

        fn check(&self, rng: &mut Rng) -> PropResult {
            let shape = gen_shape(rng);
            let product: usize = shape.dims().iter().product();
            let numel = shape.numel_checked().map_err(|e| e.to_string())?;
            (numel == product)
                .then_some(())
                .ok_or_else(|| format!("numel {numel} != product {product}"))
        }
    }

    struct RowMajorLayout;

    impl Property for RowMajorLayout {
        fn name(&self) -> &str {
            "row-major strides contiguous and last dim continuous"
        }

        fn check(&self, rng: &mut Rng) -> PropResult {
            let shape = gen_shape(rng);
            let strides = Strides::row_major_checked(&shape).map_err(|e| e.to_string())?;
            if !strides.is_contiguous(&shape, MemoryLayout::RowMajor) {
                return Err("row-major not contiguous".into());
            }
            let last = shape.rank() - 1;
            (strides.get(last) == 1)
                .then_some(())
                .ok_or_else(|| "last dim stride must be 1".to_string())
        }
    }

    struct ColMajorLayout;

    impl Property for ColMajorLayout {
        fn name(&self) -> &str {
            "col-major strides contiguous and first dim continuous"
        }

        fn check(&self, rng: &mut Rng) -> PropResult {
            let shape = gen_shape(rng);
            let strides = Strides::col_major_checked(&shape).map_err(|e| e.to_string())?;
            if !strides.is_contiguous(&shape, MemoryLayout::ColMajor) {
                return Err("col-major not contiguous".into());
            }
            (strides.get(0) == 1)
                .then_some(())
                .ok_or_else(|| "first dim stride must be 1".to_string())
        }
    }

    struct DTypeNameRoundtrip;

    impl Property for DTypeNameRoundtrip {
        fn name(&self) -> &str {
            "dtype as_str round-trips through from_name"
        }

        fn check(&self, _rng: &mut Rng) -> PropResult {
            for dtype in ALL_DTYPES {
                let parsed = DType::from_name(dtype.as_str())
                    .ok_or_else(|| format!("{:?} name not parsed back", dtype))?;
                (parsed == dtype)
                    .then_some(())
                    .ok_or_else(|| format!("{:?} round-trip mismatch", dtype))?;
            }
            Ok(())
        }
    }

    struct HostDTypeByteLen;

    impl Property for HostDTypeByteLen {
        fn name(&self) -> &str {
            "host dtype byte_len equals numel × scalar bytes"
        }

        fn check(&self, rng: &mut Rng) -> PropResult {
            let dtype = gen_dtype(rng);
            let elem = dtype.scalar_bytes();
            (elem > 0)
                .then_some(())
                .ok_or_else(|| format!("{:?} has zero scalar bytes", dtype))?;
            let numel = 1 + rng.below(16);
            (dtype.byte_len(numel) == numel * elem)
                .then_some(())
                .ok_or_else(|| format!("{:?} byte_len mismatch", dtype))
        }
    }

    struct ViewReshapePreservesNumel;

    impl Property for ViewReshapePreservesNumel {
        fn name(&self) -> &str {
            "reshape keeps numel; mismatched numel rejected"
        }

        fn check(&self, rng: &mut Rng) -> PropResult {
            let view = fixture_view(&gen_dims(rng)).map_err(|e| e.to_string())?;
            let numel = view.numel_checked().map_err(|e| e.to_string())?;
            view.view(Shape::new(&[numel]))
                .map_err(|e| format!("flatten reshape: {e}"))?;
            if view.view(Shape::new(&[numel + 1])).is_ok() {
                Err("larger reshape must be rejected".to_string())
            } else {
                Ok(())
            }
        }
    }

    struct ShardPartitionCoversDim;

    impl Property for ShardPartitionCoversDim {
        fn name(&self) -> &str {
            "two-way shard partitions first dim without overlap loss"
        }

        fn check(&self, rng: &mut Rng) -> PropResult {
            let rows = 2 + rng.below(7);
            let cols = 1 + rng.below(8);
            let view = fixture_view(&[rows, cols]).map_err(|e| e.to_string())?;
            let mut bag = WeightBag::new(llm2::weight::FormatKind::L2m);
            bag.insert("w", WeightEntry::new(view));

            let rank0 = bag.slice_shard(0, 0, 2).map_err(|e| e.to_string())?;
            let rank1 = bag.slice_shard(0, 1, 2).map_err(|e| e.to_string())?;
            let e0 = rank0.get("w").ok_or("rank0 entry missing")?;
            let e1 = rank1.get("w").ok_or("rank1 entry missing")?;
            let split = e0.tensor.shape().dim(0) + e1.tensor.shape().dim(0);
            (split == rows)
                .then_some(())
                .ok_or_else(|| format!("split {split} != rows {rows}"))
        }
    }

    const ALL_DTYPES: [DType; 19] = [
        DType::F32,
        DType::F64,
        DType::F16,
        DType::BF16,
        DType::F8E4M3,
        DType::F8E5M2,
        DType::I8,
        DType::I16,
        DType::I32,
        DType::I64,
        DType::U8,
        DType::U16,
        DType::U32,
        DType::U64,
        DType::Bool,
        DType::QInt8,
        DType::Q4_0,
        DType::Q4_K,
        DType::Q6_K,
    ];

    const CASES: usize = 24;

    rstest!(shape_numel_product, [] {
        run(&ShapeNumelProduct, 0x5EED, CASES);
    });

    rstest!(row_major_contiguous, [] {
        run(&RowMajorLayout, 0x5EED + 1, CASES);
    });

    rstest!(col_major_contiguous, [] {
        run(&ColMajorLayout, 0x5EED + 2, CASES);
    });

    rstest!(dtype_name_roundtrip, [] {
        run(&DTypeNameRoundtrip, 0x5EED + 3, 1);
    });

    rstest!(host_dtype_byte_len, [] {
        run(&HostDTypeByteLen, 0x5EED + 6, CASES);
    });

    rstest!(view_reshape_numel, [] {
        run(&ViewReshapePreservesNumel, 0x5EED + 4, CASES);
    });

    rstest!(shard_partition, [] {
        run(&ShardPartitionCoversDim, 0x5EED + 5, CASES);
    });
}
