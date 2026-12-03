//! 属性测试层：确定性种子引擎 + 有界生成器，零外部依赖。
//!
//! - [`Rng`]：xorshift64* 确定性伪随机；同一种子可复现失败用例；
//! - [`Property`]：不变量契约；[`run`] 按种子序列跑 N 轮，失败回带种子与轮次定位；
//! - 生成器（[`gen_dims`] / [`gen_shape`] / [`gen_dtype`]）维度与值域有界，保证单测快速。
//!
//! 取舍：骨架阶段不引 quickcheck / proptest，也不实现自动缩减压栈；属性只做覆盖性抽查，
//! 失败用例由种子复现，示例最小化与失败快照留 P2。

use llm::dtype::DType;
use llm::shape::Shape;

pub use crate::rng::Rng;
use crate::shrink::Shrinkable;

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
///
/// 先回灌语料库（上次失败落盘的 `seed/round`，优先于任何新随机抽样，保证已发现缺陷
/// 永久成为回归用例），再按 `seed` 派生 `cases` 轮新输入；失败即 panic 并落盘。
pub fn run_dyn(prop: &dyn Property, seed: u64, cases: usize) {
    let corpus = crate::corpus::Corpus::for_target(prop.name());
    for seed in corpus.replay_seeds() {
        let mut rng = Rng::seed(seed);
        if let Err(reason) = prop.check(&mut rng) {
            panic!(
                "property `{}` REGRESSED on corpus seed={seed}: {reason}",
                prop.name()
            );
        }
    }
    for round in 0..cases {
        let seed = seed.wrapping_add(round as u64);
        let mut rng = Rng::seed(seed);
        if let Err(reason) = prop.check(&mut rng) {
            corpus.record_seed(seed);
            panic!(
                "property `{}` failed: seed={seed} round={round}/{cases}: {reason}\n\
                 witness saved to {}",
                prop.name(),
                corpus.path().display()
            );
        }
    }
}

/// 可缩减属性驱动：生成 → 校验 → 失败时**缩减到最小 witness** 再 panic，并把 witness 落盘。
///
/// 对齐 proptest 的核心工作流：随机输入往往复杂难读，缩减把 `[7,3,9,9,9,9]` 这类失败削成
/// `[1]` 级别的最小形态；witness 以 `Debug` 文本入语料库，下次运行优先回放。
pub fn shrink_run<P: Shrinkable>(prop: &P, seed: u64, cases: usize) {
    let corpus = crate::corpus::Corpus::for_target(prop.name());
    replay_seeds(prop, &corpus);
    let budget = 512usize;
    for round in 0..cases {
        let mut rng = Rng::seed(seed.wrapping_add(round as u64));
        let value = prop.generate(&mut rng);
        if let Err(reason) = prop.check(&value) {
            let (witness, steps) = crate::shrink::minimize(
                value,
                |v| prop.shrink(v),
                |v| prop.check(v).is_err(),
                budget,
            );
            corpus.record_value(&format!("{witness:?}"));
            panic!(
                "property `{}` failed: seed={} round={round}/{cases}: {reason}\n\
                 minimal witness (after {steps} shrink steps): {witness:?}\n\
                 witness saved to {}",
                prop.name(),
                seed.wrapping_add(round as u64),
                corpus.path().display()
            );
        }
    }
}

/// 回放语料库持久化的失败种子：已发现缺陷永久成为回归用例，不随新抽样消失。
fn replay_seeds<P: Shrinkable>(prop: &P, corpus: &crate::corpus::Corpus) {
    for saved in corpus.replay_seeds() {
        let mut rng = Rng::seed(saved);
        let value = prop.generate(&mut rng);
        if let Err(reason) = prop.check(&value) {
            panic!(
                "property `{}` REGRESSED on corpus seed={saved}: {reason}",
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

// ── 笛卡尔积组合策略 ──────────────────────────────────────────────────────

/// 一条组合 witness：各轴选中下标 + 编码后的扁平序号（语料库回放按序号复现同一组合）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Combo {
    /// 扁平序号（字典序，首轴为最高位）。
    pub index: usize,
    /// 各轴选中值的下标，与轴顺序一一对应。
    pub picks: Vec<usize>,
}

/// 组合总数 = 各轴基数之积；任一轴为空或轴表为空时返回 0（无可枚举组合）。
pub fn combo_count(lengths: &[usize]) -> usize {
    if lengths.is_empty() || lengths.contains(&0) {
        return 0;
    }
    lengths.iter().product()
}

/// 各轴步长：`stride[i]` = 第 `i+1..` 轴基数之积；首轴步长最大。
fn strides(lengths: &[usize]) -> Vec<usize> {
    let mut stride = vec![1usize; lengths.len()];
    for i in (0..lengths.len()).rev() {
        stride[i] =
            lengths.get(i + 1).copied().unwrap_or(1) * stride.get(i + 1).copied().unwrap_or(1);
    }
    stride
}

/// 把各轴选中下标编码为扁平序号；任一下标越界返回 `None`。
pub fn combo_encode(lengths: &[usize], picks: &[usize]) -> Option<usize> {
    if picks.len() != lengths.len() {
        return None;
    }
    let stride = strides(lengths);
    let mut index = 0usize;
    for (i, &pick) in picks.iter().enumerate() {
        if pick >= lengths[i] {
            return None;
        }
        index += pick * stride[i];
    }
    Some(index)
}

/// 按扁平序号解码各轴选中下标；序号越界返回 `None`。
pub fn combo_decode(lengths: &[usize], index: usize) -> Option<Vec<usize>> {
    let total = combo_count(lengths);
    if total == 0 || index >= total {
        return None;
    }
    let stride = strides(lengths);
    Some(
        lengths
            .iter()
            .enumerate()
            .map(|(i, &len)| (index / stride[i]) % len)
            .collect(),
    )
}

/// 枚举全部组合（超过 `cap` 只取前 `cap` 个），逐组合跑 `check`；返回所有违背不变量的组合。
///
/// 传入 `corpus` 时，失败组合的扁平序号写入语料库（按 seed 回灌），下次运行优先回放，保证已
/// 暴露的组合缺陷永久成为回归用例。
pub fn combo_run<F>(
    lengths: &[usize],
    cap: usize,
    corpus: Option<&crate::corpus::Corpus>,
    check: &F,
) -> Vec<Combo>
where
    F: Fn(&Combo) -> PropResult,
{
    let total = combo_count(lengths).min(cap);
    let mut failures = Vec::new();
    for index in 0..total {
        let Some(picks) = combo_decode(lengths, index) else {
            continue;
        };
        let combo = Combo { index, picks };
        if check(&combo).is_err() {
            if let Some(corpus) = corpus {
                corpus.record_seed(index as u64);
            }
            failures.push(combo);
        }
    }
    failures
}

/// 回放语料库中持久化的失败组合序号：解码后重跑 `check`，任一回放组合回归即 panic。
pub fn combo_replay<F>(corpus: &crate::corpus::Corpus, lengths: &[usize], check: &F)
where
    F: Fn(&Combo) -> PropResult,
{
    for saved in corpus.replay_seeds() {
        let Some(picks) = combo_decode(lengths, saved as usize) else {
            continue;
        };
        let combo = Combo {
            index: saved as usize,
            picks,
        };
        if let Err(reason) = check(&combo) {
            panic!("property combo REGRESSED on corpus index={saved}: {reason}");
        }
    }
}

#[cfg(test)]
mod tests {

    /// 可缩减属性示例：`numel == dims 之积`。随机维度失败时自动最小化到最小形状 witness。
    struct NumelShrinks;

    impl Shrinkable for NumelShrinks {
        type Value = Vec<usize>;

        fn name(&self) -> &str {
            "numel equals dims product (shrinkable)"
        }

        fn generate(&self, rng: &mut Rng) -> Self::Value {
            gen_dims(rng)
        }

        fn check(&self, dims: &Self::Value) -> Result<(), String> {
            let shape = Shape::new(dims);
            let product: usize = dims.iter().product();
            let numel = shape.numel_checked().map_err(|e| e.to_string())?;
            (numel == product)
                .then_some(())
                .ok_or_else(|| format!("numel {numel} != product {product}"))
        }

        fn shrink(&self, dims: &Self::Value) -> Vec<Self::Value> {
            crate::shrink::shrink_dims(dims)
        }
    }

    /// 按登记名选取**可缩减**属性；档案 `executor` 命中此处即走 `shrink_run`（失败自动最小化）。
    fn shrinkable(name: &str) -> Option<&'static dyn ShrinkableDyn> {
        Some(match name {
            "numel_shrinks" => &NumelShrinks,
            _ => return None,
        })
    }

    /// 对象安全适配：`Shrinkable` 带关联类型，按名分派需擦除为 `dyn`。
    trait ShrinkableDyn {
        fn run(&self, seed: u64, cases: usize);
    }

    impl<P: Shrinkable> ShrinkableDyn for P {
        fn run(&self, seed: u64, cases: usize) {
            super::shrink_run(self, seed, cases)
        }
    }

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
    use llm::rstest;
    use llm::shape::{MemoryLayout, Strides};
    use llm::weight::{WeightBag, WeightEntry};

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
            let mut bag = WeightBag::new(llm::weight::FormatKind::L2m);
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

    rstest!(shrinkable_property_passes_clean, [] {
        // 正确实现：24 轮随机维度均通过，缩减路径不被触发
        super::shrink_run(&NumelShrinks, 0x5EED, 24);
    });

    rstest!(shrink_run_replays_persisted_seed_as_regression, [] {
        use crate::corpus::Corpus;

        struct AlwaysFail;

        impl Shrinkable for AlwaysFail {
            type Value = Vec<usize>;

            fn name(&self) -> &str {
                "always fails"
            }

            fn generate(&self, _rng: &mut Rng) -> Self::Value {
                vec![1]
            }

            fn check(&self, _: &Self::Value) -> std::result::Result<(), String> {
                Err("broken".into())
            }

            fn shrink(&self, _: &Self::Value) -> Vec<Self::Value> {
                Vec::new()
            }
        }

        let dir = std::env::temp_dir().join(format!("llm-prop-replay-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let corpus = Corpus::at(dir.join("always_fail.txt"));
        corpus.record_seed(0x5EED);
        let err = std::panic::catch_unwind(|| super::replay_seeds(&AlwaysFail, &corpus))
            .expect_err("persisted failing seed must regress");
        let msg = err.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(msg.contains("REGRESSED"), "{msg}");
        let _ = std::fs::remove_dir_all(&dir);
    });

    rstest!(shrink_minimizes_failing_witness, [] {
        // 故意写错的不变量：仅当「某维 ≥ 6 且秩 ≥ 2」才失败；最小 witness 应为秩 2、单维 6
        struct Buggy;
        impl Shrinkable for Buggy {
            type Value = Vec<usize>;
            fn name(&self) -> &str {
                "buggy: dims with a dim >= 6 and rank >= 2"
            }
            fn generate(&self, rng: &mut Rng) -> Self::Value {
                gen_dims(rng)
            }
            // 契约：违背不变量返回 Err。这里「坏输入」= 秩 ≥ 2 且含维 ≥ 6。
            fn check(&self, dims: &Self::Value) -> Result<(), String> {
                let bad = dims.len() >= 2 && dims.iter().any(|d| *d >= 6);
                if bad {
                    Err(format!("invariant violated by {dims:?}"))
                } else {
                    Ok(())
                }
            }
            fn shrink(&self, dims: &Self::Value) -> Vec<Self::Value> {
                crate::shrink::shrink_dims(dims)
            }
        }
        let mut rng = Rng::seed(0x5EED);
        let failing = (0..512)
            .map(|_| Buggy.generate(&mut rng))
            .find(|d| Buggy.check(d).is_err())
            .expect("seeded search finds a failing input");
        let (witness, _) = crate::shrink::minimize(
            failing.clone(),
            |v| Buggy.shrink(v),
            |v| Buggy.check(v).is_err(),
            512,
        );
        // 缩减的保证是「结果已最小」而非「每个输入都需缩减」：witness 必须恰为秩 2、
        // 单维 6、其余维 1——再削任何一步都不再失败。
        assert!(witness.len() <= failing.len(), "never grows");
        assert!(Buggy.check(&witness).is_err(), "minimize must keep a failing witness, got {witness:?} from {failing:?}");
        assert_eq!(witness.len(), 2, "rank minimized to 2");
        assert_eq!(witness.iter().filter(|d| **d == 6).count(), 1, "exactly one dim 6");
        assert!(witness.iter().all(|d| *d == 1 || *d == 6), "other dims minimized to 1");
        assert!(Buggy.shrink(&witness).iter().all(|c| Buggy.check(c).is_ok()), "witness is minimal");
    });

    // 档案驱动入口：`.cargo/testkit/test.toml` 中 `layer = "prop"` 的每条 `[[cases]]` 各按
    // 档案种子与抽样数跑一轮不变量。**加一条配置即加一个属性用例**。
    rstest!(prop_archive, [] {
        use crate::gate::{CaseArchive, Layer};
        let archive = CaseArchive::load().expect("test archive loads");
        let specs = archive.layer(Layer::Prop);
        assert!(!specs.is_empty(), "prop layer declares cases");
        for spec in specs {
            let seed = spec.seed(&archive.defaults);
            let samples = spec.samples(&archive.defaults) as usize;
            // 可缩减属性优先：失败时自动最小化 witness 并落盘语料库。
            if let Some(p) = shrinkable(&spec.executor) {
                p.run(seed, samples);
                continue;
            }
            let prop = property(&spec.executor)
                .unwrap_or_else(|| panic!("unknown prop executor {:?}", spec.executor));
            super::run_dyn(prop, seed, samples);
        }
    });

    rstest!(combo_count_matches_product, [] {
        assert_eq!(super::combo_count(&[2, 3, 4]), 24);
        assert_eq!(super::combo_count(&[2, 0, 4]), 0);
        assert_eq!(super::combo_count(&[]), 0);
    });

    rstest!(combo_encode_decode_roundtrips_every_index, [] {
        let lengths = [2usize, 3, 2];
        for index in 0..super::combo_count(&lengths) {
            let picks = super::combo_decode(&lengths, index).expect("in-range index decodes");
            let back = super::combo_encode(&lengths, &picks).expect("picks encode");
            assert_eq!(back, index, "index {index} roundtrip drifted");
        }
        assert!(super::combo_decode(&lengths, super::combo_count(&lengths)).is_none());
        assert!(super::combo_encode(&lengths, &[2, 0, 0]).is_none());
        assert!(super::combo_encode(&lengths, &[1, 1]).is_none());
    });

    rstest!(combo_run_collects_and_replays_failing_combo, [] {
        use crate::corpus::Corpus;
        let lengths = [2usize, 2];
        // 不变量：第二轴不能取 1（人为构造缺陷），失败组合应为 index 1 与 3。
        let check = |combo: &super::Combo| -> Result<(), String> {
            (combo.picks[1] != 1)
                .then_some(())
                .ok_or_else(|| format!("bad pick at {}", combo.index))
        };
        let dir = std::env::temp_dir().join(format!("llm-combo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let corpus = Corpus::at(dir.join("combos.txt"));

        let failures = super::combo_run(&lengths, 64, Some(&corpus), &check);
        let indices: Vec<usize> = failures.iter().map(|c| c.index).collect();
        assert_eq!(indices, vec![1, 3]);
        assert_eq!(corpus.replay_seeds(), vec![1, 3]);

        // 回放已持久化的失败组合：缺陷仍在，必须以 REGRESSED 形式复现。
        let err = std::panic::catch_unwind(|| super::combo_replay(&corpus, &lengths, &check))
            .expect_err("persisted failing combo must regress");
        let msg = err.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(msg.contains("REGRESSED"), "{msg}");
        let _ = std::fs::remove_dir_all(&dir);
    });

    rstest!(combo_decode_zero_total_rejects_index, [] {
        assert!(super::combo_decode(&[0, 2], 0).is_none());
        assert!(super::combo_decode(&[], 0).is_none());
    });

    rstest!(combo_run_respects_cap_on_enumeration, [] {
        let visited = std::cell::RefCell::new(0usize);
        let check = |_combo: &super::Combo| -> PropResult {
            *visited.borrow_mut() += 1;
            Ok(())
        };
        let failures = super::combo_run(&[2, 2], 2, None, &check);
        assert!(failures.is_empty());
        // count=4，cap=2：只枚举前两个组合，不越界遍历全表。
        assert_eq!(*visited.borrow(), 2);
    });

    rstest!(combo_replay_skips_out_of_range_saved_index, [] {
        use crate::corpus::Corpus;
        let dir = std::env::temp_dir().join(format!("llm-combo-replay-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let corpus = Corpus::at(dir.join("combos.txt"));
        // 99 越界 [2,2]（总数 4）：解码 None，回放跳过而非 panic。
        corpus.record_seed(99);
        super::combo_replay(&corpus, &[2, 2], &|_combo: &super::Combo| Ok(()));
        let _ = std::fs::remove_dir_all(&dir);
    });

    rstest!(combo_fields_roundtrip, [] {
        let combo = super::Combo {
            index: 3,
            picks: vec![1, 1],
        };
        assert_eq!(combo.index, 3);
        assert_eq!(combo.picks, vec![1, 1]);
        let same = super::Combo {
            index: 3,
            picks: vec![1, 1],
        };
        assert_eq!(combo, same);
    });
}
