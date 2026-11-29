//! 跨内核对拍 harness：同一输入分别跑 oracle 参考内核与候选内核，逐张量按容差核对。
//!
//! 分层口径：
//! - oracle 侧是 [`llm2::pipeline::reference`] 登记的主机参考内核；候选侧是任意实现
//!   [`Kernel`](llm2::pipeline::dispatch::Kernel) 的后端 / 厂商 / 优化内核。
//! - 双跑只共享输入视图与上下文，不共享中间状态；产出经
//!   [`compare`](llm2::pipeline::compare::compare) 逐张量对账，容差按精度取档。
//! - 本 harness 不绑定具体后端：新增硬件内核后，把候选 `Arc<dyn Kernel>` 传入即可对拍，
//!   上层装配与测试组织方式不变。

use llm2::config::operator::ToleranceSpec;
use llm2::device::DeviceId;
use llm2::pipeline::compare::{compare, CompareReport};
use llm2::pipeline::context::Context;
use llm2::pipeline::dispatch::{Dispatcher, Kernel};
use llm2::pipeline::reference::register_reference;
use llm2::std::error::{FrameError, Result};
use llm2::tensor::TensorView;

/// 构造只挂参考档回退内核的调度器（oracle 侧）。
pub fn reference_dispatcher() -> Dispatcher {
    let mut dispatcher = Dispatcher::new();
    register_reference(&mut dispatcher, DeviceId::cpu());
    dispatcher
}

/// 双跑同一算子：oracle 与候选各 forward 一次，输出按位置逐张量比对。
pub fn dual_run(
    ctx: &Context,
    oracle: &dyn Kernel,
    candidate: &dyn Kernel,
    inputs: &[TensorView],
    tolerance: Option<ToleranceSpec>,
) -> Result<Vec<CompareReport>> {
    let expected = oracle.forward(ctx, inputs)?;
    let actual = candidate.forward(ctx, inputs)?;
    compare_outputs(&expected, &actual, tolerance)
}

/// 输出列表逐张量对账：数量先校验，再逐元素走容差核对。
pub fn compare_outputs(
    expected: &[TensorView],
    actual: &[TensorView],
    tolerance: Option<ToleranceSpec>,
) -> Result<Vec<CompareReport>> {
    if expected.len() != actual.len() {
        return Err(FrameError::InvalidState(format!(
            "output count mismatch: oracle {} vs candidate {}",
            expected.len(),
            actual.len()
        )));
    }
    expected
        .iter()
        .zip(actual)
        .map(|(expected, actual)| compare(expected, actual, tolerance))
        .collect()
}

/// 全部输出张量均在容差内。
pub fn all_matched(reports: &[CompareReport]) -> bool {
    reports.iter().all(|report| report.matched)
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm2::dtype::DType;
    use llm2::prof::operator::OpKind;
    use llm2::rstest;
    use llm2::std::shape::{MemoryLayout, Shape};
    use llm2::storage::Storage;

    fn ctx() -> Context {
        Context::from_profile(&crate::unit::fixture_profile())
    }

    fn f32_view(elems: &[f32]) -> TensorView {
        let mut bytes = Vec::with_capacity(elems.len() * 4);
        for e in elems {
            bytes.extend_from_slice(&e.to_le_bytes());
        }
        let storage = Storage::from_host(bytes, DType::F32, DeviceId::cpu());
        TensorView::contiguous(storage, Shape::new(&[elems.len()])).expect("view")
    }

    rstest!(reference_dual_run_self_matches, [] {
        let ctx = ctx();
        let registry = reference_dispatcher();
        let a = f32_view(&[1.0, 2.0, 3.0]);
        let b = f32_view(&[4.0, 5.0, 6.0]);
        let oracle = registry
            .select(
                OpKind::Add,
                ctx.device(),
                DType::F32,
                MemoryLayout::RowMajor,
                &[a.clone(), b.clone()],
            )
            .expect("reference add kernel");
        let reports = dual_run(&ctx, oracle.as_ref(), oracle.as_ref(), &[a, b], None)
            .expect("dual run");
        assert!(all_matched(&reports));
    });

    rstest!(drifted_candidate_reported, [] {
        let expected = f32_view(&[0.0, 0.0, 0.0]);
        let drifted = f32_view(&[0.5, 0.5, 0.5]);
        // 候选产出整体抬高 0.5，超出 f32 默认容差，应判失配并定位到首个元素。
        let reports = compare_outputs(&[expected], &[drifted], None).expect("compare");
        assert!(!all_matched(&reports));
        assert_eq!(reports[0].first.as_ref().expect("mismatch").index, 0);
    });
}
