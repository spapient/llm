//! 数值对拍比对：reference oracle 与候选内核同输入双跑后的逐张量一致性核对。
//!
//! 分层口径：
//! - 比对器只消费擦除态 [`TensorView`]，不感知后端 / 设备内核；任一端产出主机可读视图
//!   即可参与对拍，设备侧结果经适配回拷到主机后进入本边界。
//! - 结构对账先行（dtype / 形状 / 连续性 / 主机可读），再逐元素按
//!   `|a − e| ≤ atol + rtol · |e|` 判定；容差由 [`ToleranceSpec::resolve`] 按精度取档。
//! - 报告保留首个失配位置与全局最大绝对 / 相对偏差，供日志与质量门禁定位，不吞错误。

use crate::config::operator::ToleranceSpec;
use crate::dtype::DType;
use crate::std::error::{FrameError, Result};
use crate::tensor::TensorView;

/// 首个失配元素的定位与偏差量。
#[derive(Clone, Debug, PartialEq)]
pub struct Mismatch {
    /// 行主序线性下标。
    pub index: usize,
    /// oracle 参考值。
    pub expected: f64,
    /// 候选内核产出值。
    pub actual: f64,
    pub abs: f64,
    pub rel: f64,
}

/// 逐张量比对报告。
#[derive(Clone, Debug)]
pub struct CompareReport {
    pub matched: bool,
    pub numel: usize,
    pub max_abs: f64,
    pub max_rel: f64,
    pub first: Option<Mismatch>,
}

impl CompareReport {
    /// 未过时把报告转成可读诊断（容差 / 最大偏差 / 首个失配）。
    pub fn diagnostic(&self, label: &str) -> String {
        match &self.first {
            Some(m) => format!(
                "{label}: mismatch #{index} expected {expected:.6} actual {actual:.6} \
                 abs {abs:.6} rel {rel:.6} (max_abs {max_abs:.6} max_rel {max_rel:.6})",
                label = label,
                index = m.index,
                expected = m.expected,
                actual = m.actual,
                abs = m.abs,
                rel = m.rel,
                max_abs = self.max_abs,
                max_rel = self.max_rel,
            ),
            None => format!(
                "{label}: matched {numel} elements (max_abs {max_abs:.6} max_rel {max_rel:.6})",
                label = label,
                numel = self.numel,
                max_abs = self.max_abs,
                max_rel = self.max_rel,
            ),
        }
    }
}

/// 按精度解析容差（档案显式优先，否则取分级默认）后逐元素核对。
pub fn compare(
    expected: &TensorView,
    actual: &TensorView,
    configured: Option<ToleranceSpec>,
) -> Result<CompareReport> {
    let tol = ToleranceSpec::resolve(expected.dtype(), configured);
    allclose(expected, actual, &tol)
}

/// 逐元素容差核对：`|a − e| ≤ atol + rtol · |e|`；NaN 按失配处理。
pub fn allclose(
    expected: &TensorView,
    actual: &TensorView,
    tol: &ToleranceSpec,
) -> Result<CompareReport> {
    if expected.dtype() != actual.dtype() {
        return Err(FrameError::InvalidState(format!(
            "compare dtype mismatch: {} vs {}",
            expected.dtype().as_str(),
            actual.dtype().as_str()
        )));
    }
    if !expected.shape().matches(actual.shape()) {
        return Err(FrameError::ShapeMismatch {
            expected: expected.shape().clone(),
            actual: actual.shape().clone(),
        });
    }
    if !expected.is_contiguous() || !actual.is_contiguous() {
        return Err(FrameError::InvalidState(
            "compare requires contiguous views".into(),
        ));
    }
    let numel = expected.numel_checked()?;
    let expected_bytes = host_bytes(expected)?;
    let actual_bytes = host_bytes(actual)?;

    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    let mut first: Option<Mismatch> = None;
    let mut matched = true;

    for index in 0..numel {
        let e = read_f64(expected, expected_bytes, index)?;
        let a = read_f64(actual, actual_bytes, index)?;
        if e.is_nan() || a.is_nan() {
            matched = false;
            if first.is_none() {
                first = Some(Mismatch {
                    index,
                    expected: e,
                    actual: a,
                    abs: f64::NAN,
                    rel: f64::NAN,
                });
            }
            continue;
        }
        let abs = (a - e).abs();
        let rel = if e != 0.0 { abs / e.abs() } else { 0.0 };
        max_abs = max_abs.max(abs);
        max_rel = max_rel.max(rel);
        let bound = tol.atol as f64 + tol.rtol as f64 * e.abs();
        if abs > bound {
            matched = false;
            if first.is_none() {
                first = Some(Mismatch {
                    index,
                    expected: e,
                    actual: a,
                    abs,
                    rel,
                });
            }
        }
    }

    Ok(CompareReport {
        matched,
        numel,
        max_abs,
        max_rel,
        first,
    })
}

fn host_bytes(view: &TensorView) -> Result<&[u8]> {
    view.storage().host_bytes().ok_or_else(|| {
        FrameError::InvalidState("foreign device storage not comparable on host".into())
    })
}

/// 把主机字节块的第 `index` 个元素解码为 `f64` 参与比对；不支持的打包精度显式报错。
fn read_f64(view: &TensorView, bytes: &[u8], index: usize) -> Result<f64> {
    let dtype = view.dtype();
    let width = dtype.scalar_bytes();
    if width == 0 {
        return Err(FrameError::UnsupportedDtype(dtype.as_str()));
    }
    let start = index
        .checked_mul(width)
        .ok_or_else(|| FrameError::InvalidState("element offset overflow".into()))?;
    let end = start
        .checked_add(width)
        .ok_or_else(|| FrameError::InvalidState("element offset overflow".into()))?;
    let chunk = bytes
        .get(start..end)
        .ok_or_else(|| FrameError::Format("compare bytes truncated".into()))?;
    Ok(match dtype {
        DType::F32 => f32::from_le_bytes(le(chunk)) as f64,
        DType::F64 => f64::from_le_bytes(le(chunk)),
        DType::F16 => crate::dtype::float::f16_to_f32(u16::from_le_bytes(le(chunk))) as f64,
        DType::BF16 => crate::dtype::float::bf16_to_f32(u16::from_le_bytes(le(chunk))) as f64,
        DType::F8E4M3 => crate::dtype::float::e4m3_to_f32(chunk[0]) as f64,
        DType::F8E5M2 => crate::dtype::float::e5m2_to_f32(chunk[0]) as f64,
        DType::I8 => chunk[0] as i8 as f64,
        DType::U8 => chunk[0] as f64,
        DType::I16 => i16::from_le_bytes(le(chunk)) as f64,
        DType::U16 => u16::from_le_bytes(le(chunk)) as f64,
        DType::I32 => i32::from_le_bytes(le(chunk)) as f64,
        DType::U32 => u32::from_le_bytes(le(chunk)) as f64,
        DType::I64 => i64::from_le_bytes(le(chunk)) as f64,
        DType::U64 => u64::from_le_bytes(le(chunk)) as f64,
        DType::Bool => u8::from(chunk[0] != 0) as f64,
        other => return Err(FrameError::UnsupportedDtype(other.as_str())),
    })
}

fn le<const N: usize>(chunk: &[u8]) -> [u8; N] {
    chunk.try_into().unwrap_or([0u8; N])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::DeviceId;
    use crate::std::shape::Shape;
    use crate::storage::Storage;

    fn view_f32(elems: &[f32]) -> TensorView {
        let mut bytes = Vec::with_capacity(elems.len() * 4);
        for e in elems {
            bytes.extend_from_slice(&e.to_le_bytes());
        }
        let storage = Storage::from_host(bytes, DType::F32, DeviceId::cpu());
        TensorView::contiguous(storage, Shape::new(&[elems.len()])).expect("view")
    }

    fn view_i32(elems: &[i32]) -> TensorView {
        let mut bytes = Vec::with_capacity(elems.len() * 4);
        for e in elems {
            bytes.extend_from_slice(&e.to_le_bytes());
        }
        let storage = Storage::from_host(bytes, DType::I32, DeviceId::cpu());
        TensorView::contiguous(storage, Shape::new(&[elems.len()])).expect("view")
    }

    fn view_fp8(dtype: DType, bits: &[u8]) -> TensorView {
        let storage = Storage::from_host(bits.to_vec(), dtype, DeviceId::cpu());
        TensorView::contiguous(storage, Shape::new(&[bits.len()])).expect("view")
    }

    fn view_bool(elems: &[bool]) -> TensorView {
        let bytes: Vec<u8> = elems.iter().map(|&b| b as u8).collect();
        let storage = Storage::from_host(bytes, DType::Bool, DeviceId::cpu());
        TensorView::contiguous(storage, Shape::new(&[elems.len()])).expect("view")
    }

    crate::rstest!(compare_fp8_decodes, [] {
        // E4M3 0x38 与 E5M2 0x3C 均解码为 1.0，自比对应通过。
        let e4 = view_fp8(DType::F8E4M3, &[0x38]);
        assert!(compare(&e4, &e4, None).expect("compare").matched);
        let e5 = view_fp8(DType::F8E5M2, &[0x3C]);
        assert!(compare(&e5, &e5, None).expect("compare").matched);
    });

    crate::rstest!(compare_identical_f32_matches, [] {
        let a = view_f32(&[1.0, 2.0, 3.0]);
        let report = compare(&a, &a, None).expect("compare");
        assert!(report.matched);
        assert_eq!(report.numel, 3);
        assert!(report.first.is_none());
    });

    crate::rstest!(compare_within_rtol_passes, [] {
        // 大值相对容差内的小偏差通过：10000.0 与 10000.001，f32 rtol 1.3e-6。
        let e = view_f32(&[10_000.0]);
        let a = view_f32(&[10_000.001]);
        let report = compare(&e, &a, None).expect("compare");
        assert!(report.matched);
    });

    crate::rstest!(compare_outside_tolerance_reports_mismatch, [] {
        let e = view_f32(&[0.0, 1.0]);
        let a = view_f32(&[0.0, 1.5]);
        let report = compare(&e, &a, None).expect("compare");
        assert!(!report.matched);
        let mismatch = report.first.expect("first mismatch");
        assert_eq!(mismatch.index, 1);
        assert!((mismatch.abs - 0.5).abs() < 1e-6);
    });

    crate::rstest!(compare_bool_exact, [] {
        let e = view_bool(&[false, true, false]);
        let a = view_bool(&[false, true, true]);
        let report = compare(&e, &a, None).expect("compare");
        assert!(!report.matched);
        assert_eq!(report.first.expect("mismatch").index, 2);
    });

    crate::rstest!(compare_integer_exact, [] {
        let e = view_i32(&[1, 2, 3]);
        let close = view_i32(&[1, 2, 4]);
        let report = compare(&e, &close, None).expect("compare");
        assert!(!report.matched);
        assert_eq!(report.first.expect("mismatch").index, 2);
    });

    crate::rstest!(compare_shape_mismatch_rejected, [] {
        let e = view_f32(&[1.0, 2.0]);
        let a = view_f32(&[1.0]);
        assert!(compare(&e, &a, None).is_err());
    });

    crate::rstest!(compare_dtype_mismatch_rejected, [] {
        let e = view_f32(&[1.0]);
        let a = view_i32(&[1]);
        assert!(compare(&e, &a, None).is_err());
    });

    crate::rstest!(compare_configured_tolerance_overrides_default, [] {
        let e = view_f32(&[1.0]);
        let a = view_f32(&[1.1]);
        // 档案宽限 atol 0.2 放行 0.1 偏差；默认 1e-5 会拒绝。
        let loose = Some(ToleranceSpec {
            atol: 0.2,
            rtol: 0.0,
        });
        let report = compare(&e, &a, loose).expect("compare");
        assert!(report.matched);
    });
}
