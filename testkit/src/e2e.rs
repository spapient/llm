//! 端到端装配回路：档案 → 画像 → 上下文 → 调度器 → 图 → VM 执行。
//!
//! 与 unit / prop 层的区别：本层不孤立校验单个纯函数，而是把骨架里真实存在的装配链路
//! 串起来跑一遍，校验跨层契约（档案解析、适配绑定、选核配置、参考档回退、指令派发）在
//! 整条链路上成立。图寄存器帧路径仍走桩前向；真实设备内核执行、权重二进制加载属 P2。

use llm2::exec::ExecutionContext;
use llm2::format::{read_as, write, FormatKind};
use llm2::graph::{Executable, VMExecutor, VMInstruction};
use llm2::pipeline::assemble_dispatcher;
use llm2::pipeline::context::Context;
use llm2::pipeline::dispatch::{Dispatcher, Kernel, OpKey, Operator};
use llm2::prof::operator::{OpDef, OpKind};
use llm2::std::error::{FrameError, Result};
use llm2::std::shape::MemoryLayout;
use llm2::tensor::TensorView;
use llm2::weight::{WeightBag, WeightEntry};
use std::sync::Arc;

/// 回路阶段报告：阶段名、是否通过与失败原因（通过时为 `None`）。
#[derive(Clone, Debug, Default)]
pub struct Report {
    stages: Vec<(String, bool, Option<String>)>,
}

impl Report {
    fn stage(&mut self, name: &str, ok: bool, reason: Option<String>) {
        self.stages.push((name.to_string(), ok, reason));
    }

    /// 全部阶段通过。
    pub fn passed(&self) -> bool {
        self.stages.iter().all(|(_, ok, _)| *ok)
    }

    /// 阶段明细（失败报告展示用）。
    pub fn stages(&self) -> &[(String, bool, Option<String>)] {
        &self.stages
    }
}

/// 随仓档案装配：跑完整回路并产出阶段报告；各阶段失败回带原因，不提前中断整条回路。
pub fn run() -> Result<Report> {
    let profile = crate::unit::fixture_profile();
    let mut report = Report::default();

    report.stage(
        "device + operator archives resolve",
        !profile.operators.ops.is_empty(),
        None,
    );

    // ② 上下文绑定活动设备适配。
    let ctx = Context::from_profile(&profile);
    report.stage(
        "context binds active adapter",
        ctx.adapter().is_some(),
        None,
    );

    // ③ 调度器按画像灌入算子配置，并登记主机参考档回退内核。
    let dispatcher = assemble_dispatcher(&profile);
    report.stage(
        "dispatcher loads operator configs",
        dispatcher.config("matmul").is_some(),
        None,
    );

    // ④ 参考档回退内核在装配回路中可直接被选核执行。
    match run_reference_fallback(&ctx, &dispatcher) {
        Ok(()) => report.stage("reference fallback kernel runs", true, None),
        Err(e) => report.stage("reference fallback kernel runs", false, Some(e.to_string())),
    }

    // ⑤ 权重包自有权重格式往返。
    match weight_roundtrip() {
        Ok(()) => report.stage("weight bag l2mf roundtrip", true, None),
        Err(e) => report.stage("weight bag l2mf roundtrip", false, Some(e.to_string())),
    }

    // ⑥ 图指令流经 VM 执行器派发桩内核（寄存器帧 / 指令派发链路）。
    match run_passthrough_graph(&ctx) {
        Ok(outputs) => {
            let ok = outputs.len() == 1;
            let reason = (!ok).then(|| format!("output count {}", outputs.len()));
            report.stage("vm executes compiled graph", ok, reason);
        }
        Err(e) => report.stage("vm executes compiled graph", false, Some(e.to_string())),
    }

    Ok(report)
}

/// 参考档回退实跑：Silu 单元素族；校验输出数量与形状对账。
fn run_reference_fallback(ctx: &Context, dispatcher: &Dispatcher) -> Result<()> {
    let input = crate::unit::fixture_view(&[2, 3])?;
    let outs = dispatcher.run(
        OpKind::Silu,
        ctx,
        std::slice::from_ref(&input),
        MemoryLayout::RowMajor,
    )?;
    if outs.len() != 1 || !outs[0].shape().matches(input.shape()) {
        return Err(FrameError::InvalidState(
            "reference fallback output shape mismatch".into(),
        ));
    }
    Ok(())
}

fn weight_roundtrip() -> Result<()> {
    let mut bag = WeightBag::new(FormatKind::L2m);
    bag.insert("w", WeightEntry::new(crate::unit::fixture_view(&[2, 3])?));
    let mut out = Vec::new();
    write(FormatKind::L2m, &bag, &mut out)?;
    let back = read_as(FormatKind::L2m, &out)?;
    assert_eq!(back.format(), FormatKind::L2m);
    let entry = back
        .get("w")
        .ok_or_else(|| FrameError::InvalidState("roundtrip lost weight".into()))?;
    assert_eq!(entry.tensor.shape().dims(), &[2, 3]);
    Ok(())
}

/// 桩内核：把输入原样回传，只验证指令派发与寄存器帧，不做数学计算。
struct Passthrough {
    def: OpDef,
    key: OpKey,
}

impl Operator for Passthrough {
    fn def(&self) -> &OpDef {
        &self.def
    }

    fn forward(
        &self,
        _ctx: &dyn ExecutionContext,
        inputs: &[TensorView],
    ) -> Result<Vec<TensorView>> {
        Ok(inputs.to_vec())
    }
}

impl Kernel for Passthrough {
    fn key(&self) -> OpKey {
        self.key.clone()
    }
}

fn run_passthrough_graph(ctx: &Context) -> Result<Vec<TensorView>> {
    let input = crate::unit::fixture_view(&[2, 3])?;
    let def = OpDef::new(OpKind::Add, "e2e_passthrough");
    let key = OpKey {
        kind: OpKind::Add,
        device: ctx.device(),
        dtype: input.dtype(),
        layout: MemoryLayout::RowMajor,
    };
    let kernel = Arc::new(Passthrough { def, key });
    let exec = Executable::new(
        vec![kernel],
        vec![
            VMInstruction::Call {
                kernel: 0,
                inputs: vec![0],
                outputs: vec![1],
            },
            VMInstruction::Ret(vec![1]),
        ],
    );
    let mut executor = VMExecutor::new(ctx.clone());
    executor.run(&exec, &[input])
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm2::rstest;

    rstest!(shipped_archive_assembly_loop, [] {
        let report = run().expect("e2e assembly loop runs");
        assert!(report.passed(), "e2e stages: {:?}", report.stages());
    });
}
