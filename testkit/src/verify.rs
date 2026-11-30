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
    use llm2::exec::ExecutionContext;
    use llm2::pipeline::dispatch::{OpKey, Operator};
    use llm2::prof::operator::{OpDef, OpKind};
    use llm2::rstest;
    use llm2::std::shape::{MemoryLayout, Shape};
    use llm2::storage::Storage;

    fn ctx() -> Context {
        Context::from_profile(&crate::unit::fixture_profile())
    }

    fn f32_view(dims: &[usize], elems: &[f32]) -> TensorView {
        let mut bytes = Vec::with_capacity(elems.len() * 4);
        for e in elems {
            bytes.extend_from_slice(&e.to_le_bytes());
        }
        let storage = Storage::from_host(bytes, DType::F32, DeviceId::cpu());
        TensorView::contiguous(storage, Shape::new(dims)).expect("view")
    }

    rstest!(reference_dual_run_self_matches, [] {
        let ctx = ctx();
        let registry = reference_dispatcher();
        let a = f32_view(&[3], &[1.0, 2.0, 3.0]);
        let b = f32_view(&[3], &[4.0, 5.0, 6.0]);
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

    // 逐族自洽双跑：oracle 对同一输入跑两遍，覆盖各数值族的选核 → 前向 → 逐张量对账通路。
    // 锁住各族输出形状与编解码闭环，作为未来接入硬件 / 库候选内核时的族覆盖基线；
    // Embedding 首输入为 I32 索引，混精度下钻属既定边界，其查表通路由主 crate 参考档单测覆盖。
    rstest!(reference_self_matches_across_families, [] {
        let ctx = ctx();
        let registry = reference_dispatcher();

        let families: Vec<(OpKind, Vec<TensorView>)> = vec![
            (
                OpKind::Matmul,
                vec![
                    f32_view(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                    f32_view(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                ],
            ),
            (
                OpKind::Add,
                vec![
                    f32_view(&[3], &[1.0, 2.0, 3.0]),
                    f32_view(&[3], &[4.0, 5.0, 6.0]),
                ],
            ),
            (
                OpKind::Mul,
                vec![
                    f32_view(&[3], &[1.0, 2.0, 3.0]),
                    f32_view(&[3], &[4.0, 5.0, 6.0]),
                ],
            ),
            (OpKind::Silu, vec![f32_view(&[3], &[1.0, 2.0, 3.0])]),
            (
                OpKind::RmsNorm,
                vec![
                    f32_view(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                    f32_view(&[3], &[1.0, 1.0, 1.0]),
                ],
            ),
            (
                OpKind::LayerNorm,
                vec![
                    f32_view(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                    f32_view(&[3], &[1.0, 1.0, 1.0]),
                ],
            ),
            (
                OpKind::Softmax,
                vec![f32_view(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])],
            ),
            (OpKind::Gelu, vec![f32_view(&[3], &[1.0, 2.0, 3.0])]),
        ];

        for (kind, inputs) in families {
            let oracle = registry
                .select(
                    kind.clone(),
                    ctx.device(),
                    DType::F32,
                    MemoryLayout::RowMajor,
                    &inputs,
                )
                .expect("reference kernel");
            let reports = dual_run(&ctx, oracle.as_ref(), oracle.as_ref(), &inputs, None)
                .expect("dual run");
            assert!(!reports.is_empty(), "family {kind:?} produced no output");
            assert!(all_matched(&reports), "family {kind:?} self dual run mismatched");
        }
    });

    rstest!(drifted_candidate_reported, [] {
        let expected = f32_view(&[3], &[0.0, 0.0, 0.0]);
        let drifted = f32_view(&[3], &[0.5, 0.5, 0.5]);
        // 候选产出整体抬高 0.5，超出 f32 默认容差，应判失配并定位到首个元素。
        let reports = compare_outputs(&[expected], &[drifted], None).expect("compare");
        assert!(!all_matched(&reports));
        assert_eq!(reports[0].first.as_ref().expect("mismatch").index, 0);
    });

    rstest!(configured_tolerance_widens_mismatch, [] {
        let expected = f32_view(&[3], &[0.0, 0.0, 0.0]);
        let drifted = f32_view(&[3], &[0.5, 0.5, 0.5]);
        // 默认窄容差：0.5 偏离失配。
        let narrow = compare_outputs(
            std::slice::from_ref(&expected),
            std::slice::from_ref(&drifted),
            None,
        )
        .expect("compare");
        assert!(!all_matched(&narrow));
        // 显式放宽 `atol`：同一漂移落入容差判匹配，证明配置容差真实进入比对链路。
        let wide = compare_outputs(
            std::slice::from_ref(&expected),
            std::slice::from_ref(&drifted),
            Some(ToleranceSpec {
                atol: 1.0,
                rtol: 0.0,
            }),
        )
        .expect("compare");
        assert!(all_matched(&wide));
    });

    /// 确定性偏置候选：首输入逐元素加固定偏置；用于走完整 `dual_run` 链路，
    /// 验证 harness 能把独立候选内核相对 oracle 的数值偏离判成失配（而非只自对自）。
    struct BiasKernel {
        def: OpDef,
        key: OpKey,
        bias: f32,
    }

    impl BiasKernel {
        fn new(device: DeviceId, layout: MemoryLayout, bias: f32) -> Self {
            let kind = OpKind::Add;
            let def = OpDef::new(kind.clone(), "verify_bias");
            let key = OpKey {
                kind,
                device,
                dtype: DType::F32,
                layout,
            };
            Self { def, key, bias }
        }
    }

    impl Operator for BiasKernel {
        fn def(&self) -> &OpDef {
            &self.def
        }

        fn forward(
            &self,
            _ctx: &dyn ExecutionContext,
            inputs: &[TensorView],
        ) -> Result<Vec<TensorView>> {
            let input = inputs
                .first()
                .ok_or_else(|| FrameError::InvalidState("bias kernel needs an input".into()))?;
            let bytes = input
                .storage()
                .host_bytes()
                .ok_or_else(|| FrameError::InvalidState("foreign device storage".into()))?;
            let numel = input.numel_checked()?;
            let mut out = Vec::with_capacity(numel);
            for index in 0..numel {
                let chunk: [u8; 4] = bytes[index * 4..index * 4 + 4]
                    .try_into()
                    .map_err(|_| FrameError::Format("truncated f32 element".into()))?;
                out.push(f32::from_le_bytes(chunk) + self.bias);
            }
            let mut encoded = Vec::with_capacity(numel * 4);
            for elem in &out {
                encoded.extend_from_slice(&elem.to_le_bytes());
            }
            let storage = Storage::from_host(encoded, DType::F32, input.device());
            let view = TensorView::contiguous(storage, input.shape().clone())?;
            Ok(vec![view])
        }
    }

    impl Kernel for BiasKernel {
        fn key(&self) -> OpKey {
            self.key.clone()
        }
    }

    rstest!(biased_candidate_reported_by_dual_run, [] {
        let ctx = ctx();
        let registry = reference_dispatcher();
        let a = f32_view(&[3], &[1.0, 2.0, 3.0]);
        let b = f32_view(&[3], &[4.0, 5.0, 6.0]);
        let oracle = registry
            .select(
                OpKind::Add,
                ctx.device(),
                DType::F32,
                MemoryLayout::RowMajor,
                &[a.clone(), b.clone()],
            )
            .expect("reference add kernel");
        let candidate = BiasKernel::new(ctx.device(), MemoryLayout::RowMajor, 0.5);
        // oracle 产出 a+b，候选只对 a 加偏置；双跑后输出应超出默认容差并定位失配。
        let reports = dual_run(&ctx, oracle.as_ref(), &candidate, &[a, b], None)
            .expect("dual run");
        assert!(!all_matched(&reports));
        assert!(reports[0].first.is_some());
    });
}
