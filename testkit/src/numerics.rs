//! 数值退化值矩阵：零 / 次正规 / 正常 / 无穷 / NaN 与退化形状档位的笛卡尔组合。
//!
//! 数值链路（softmax、归约、激活、比较）在边界输入上的契约对齐用本层枚举驱动：调用方按
//! [`matrix`] 逐用例构造视图并喂入待测入口，断言其要么返回确定结果、要么按契约返回 `Result`
//! 错误，绝不静默产生未定义行为。本层只固化分类与组合枚举，不触设备句柄、不分配存储。

/// 退化数值类别。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DegenerateClass {
    /// 精确零（含正负零）。
    Zero,
    /// 次正规数（subnormal / denormal，绝对值小于 `MIN_POSITIVE`）。
    Denormal,
    /// 有限正规浮点。
    Normal,
    /// 正 / 负无穷。
    Infinity,
    /// 非数值（NaN）。
    NaN,
}

impl DegenerateClass {
    pub const ALL: [DegenerateClass; 5] = [
        DegenerateClass::Zero,
        DegenerateClass::Denormal,
        DegenerateClass::Normal,
        DegenerateClass::Infinity,
        DegenerateClass::NaN,
    ];

    /// 类别稳定标签（报告 / 语料库定位用）。
    pub fn label(self) -> &'static str {
        match self {
            DegenerateClass::Zero => "zero",
            DegenerateClass::Denormal => "denormal",
            DegenerateClass::Normal => "normal",
            DegenerateClass::Infinity => "infinity",
            DegenerateClass::NaN => "nan",
        }
    }
}

/// 按 IEEE 754 性质分类单值；判定顺序：NaN → 无穷 → 零 → 次正规 → 正规。
pub fn classify(value: f32) -> DegenerateClass {
    if value.is_nan() {
        DegenerateClass::NaN
    } else if value.is_infinite() {
        DegenerateClass::Infinity
    } else if value == 0.0 {
        DegenerateClass::Zero
    } else if value.is_subnormal() {
        DegenerateClass::Denormal
    } else {
        DegenerateClass::Normal
    }
}

/// 每类的代表值：无穷取正负两枚，NaN 取 quiet NaN，次正规取最小正规值的一半。
pub fn representatives() -> Vec<(DegenerateClass, f32)> {
    vec![
        (DegenerateClass::Zero, 0.0),
        (DegenerateClass::Denormal, f32::MIN_POSITIVE / 2.0),
        (DegenerateClass::Normal, 1.0),
        (DegenerateClass::Infinity, f32::INFINITY),
        (DegenerateClass::Infinity, f32::NEG_INFINITY),
        (DegenerateClass::NaN, f32::NAN),
    ]
}

/// 退化形状档位。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapeCase {
    /// 含零维（numel 0，空张量）。
    EmptyDim,
    /// 单元素标量视图。
    Scalar,
    /// 普通二维视图。
    Normal,
    /// 一维宽视图（轴边界 / 连续内存对齐检查）。
    WideFlat,
}

impl ShapeCase {
    /// 各档位对应维度；`EmptyDim` 用于覆盖零元素回路，超大 numel 溢出拒绝由
    /// `Shape::numel_checked` 在属性层单独断言，不在本矩阵内构造无法分配的形状。
    pub fn shape(self) -> Vec<usize> {
        match self {
            ShapeCase::EmptyDim => vec![0],
            ShapeCase::Scalar => vec![1],
            ShapeCase::Normal => vec![2, 3],
            ShapeCase::WideFlat => vec![16],
        }
    }
}

/// 一条矩阵用例：数值类别 + 代表值 + 形状档位。
#[derive(Clone, Debug, PartialEq)]
pub struct NumericCase {
    pub class: DegenerateClass,
    pub value: f32,
    pub shape_case: ShapeCase,
    pub shape: Vec<usize>,
}

/// 数值代表值 × 形状档位的全笛卡尔组合。
pub fn matrix() -> Vec<NumericCase> {
    let mut cases = Vec::new();
    for (class, value) in representatives() {
        for shape_case in [
            ShapeCase::EmptyDim,
            ShapeCase::Scalar,
            ShapeCase::Normal,
            ShapeCase::WideFlat,
        ] {
            cases.push(NumericCase {
                class,
                value,
                shape_case,
                shape: shape_case.shape(),
            });
        }
    }
    cases
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm::rstest;

    rstest!(classify_by_ieee_properties, [] {
        assert_eq!(classify(0.0), DegenerateClass::Zero);
        assert_eq!(classify(-0.0), DegenerateClass::Zero);
        assert_eq!(
            classify(f32::MIN_POSITIVE / 2.0),
            DegenerateClass::Denormal
        );
        assert_eq!(classify(1.0), DegenerateClass::Normal);
        assert_eq!(classify(f32::INFINITY), DegenerateClass::Infinity);
        assert_eq!(classify(f32::NEG_INFINITY), DegenerateClass::Infinity);
        assert_eq!(classify(f32::NAN), DegenerateClass::NaN);
    });

    rstest!(representatives_cover_every_class, [] {
        let seen: Vec<DegenerateClass> = representatives()
            .iter()
            .map(|(class, _)| *class)
            .collect();
        for class in DegenerateClass::ALL {
            assert!(seen.contains(&class), "missing representative for {class:?}");
        }
    });

    rstest!(matrix_is_full_cross_product, [] {
        let cases = matrix();
        let reps = representatives().len();
        let shapes = 4;
        assert_eq!(cases.len(), reps * shapes);
        // 每个形状档位下都覆盖到全部数值类别。
        for shape_case in [
            ShapeCase::EmptyDim,
            ShapeCase::Scalar,
            ShapeCase::Normal,
            ShapeCase::WideFlat,
        ] {
            for class in DegenerateClass::ALL {
                assert!(
                    cases.iter().any(|c| c.shape_case == shape_case && c.class == class),
                    "missing {class:?} × {shape_case:?}"
                );
            }
        }
    });
}
