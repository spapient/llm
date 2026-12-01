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

pub use crate::rng::Rng;

/// 属性校验结果：违背不变量时携带描述字符串，不走框架错误类型。
type PropResult = std::result::Result<(), String>;

/// 属性不变量契约：每轮由随机输入触发一次校验。
pub trait Property {
    /// 不变量名（失败报告定位用）。
    fn name(&self) -> &str;

    /// 跑一轮；违背不变量时返回带描述的 `Err`。
    fn check(&self, rng: &mut Rng) -> PropResult;
}

/// 按 `seed` 派生 `cases` 轮输入跑属性；任一轮失败即 panic，回带种子 / 轮次 / 用例数。
pub fn run<P: Property>(prop: &P, seed: u64, cases: usize) {
    run_dyn(prop, seed, cases);
}

/// 对象安全版属性驱动：执行体由档案按名选取（`&dyn Property`）。
pub fn run_dyn(prop: &dyn Property, seed: u64, cases: usize) {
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
    /// 按登记名选取属性不变量；新增属性用例只需在 `.cargo/testkit/test.toml` 追加 `[[cases]]`。
    fn property(name: &str) -> Option<&'static dyn Property> {
        Some(match name {
            "shape_numel_product" => &ShapeNumelProduct,
            "row_major_contiguous" => &RowMajorLayout,
            "col_major_contiguous" => &ColMajorLayout,
            "dtype_name_roundtrip" => &DTypeNameRoundtrip,
            "host_dtype_byte_len" => &HostDTypeByteLen,
            "view_reshape_numel" => &ViewReshapePreservesNumel,
            "shard_partition" => &ShardPartitionCoversDim,
            _ => return None,
        })
    }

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
            (strides.as_slice()[last] == 1)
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
            (strides.as_slice()[0] == 1)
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
            for dtype in DType::ALL {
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
            bag.insert("w", WeightEntry::new(view))
                .map_err(|e| e.to_string())?;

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

    // 档案驱动入口：`.cargo/testkit/test.toml` 中 `layer = "prop"` 的每条 `[[cases]]` 各按
    // 档案种子与抽样数跑一轮不变量。**加一条配置即加一个属性用例**。
    rstest!(prop_archive, [] {
        use crate::archive::{Layer, TestArchive};
        let archive = TestArchive::load().expect("test archive loads");
        let specs = archive.layer(Layer::Prop);
        assert!(!specs.is_empty(), "prop layer declares cases");
        for spec in specs {
            let prop = property(&spec.executor)
                .unwrap_or_else(|| panic!("unknown prop executor {:?}", spec.executor));
            super::run_dyn(
                prop,
                spec.seed(&archive.defaults),
                spec.samples(&archive.defaults) as usize,
            );
        }
    });
}
