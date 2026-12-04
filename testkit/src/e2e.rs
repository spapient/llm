//! 端到端装配回路：档案 → 画像 → 上下文 → 调度器 → 图 → VM 执行。
//!
//! 与 unit / prop 层的区别：本层不孤立校验单个纯函数，而是把骨架里真实存在的装配链路
//! 串起来跑一遍，校验跨层契约（档案解析、适配绑定、选核配置、参考档回退、指令派发）在
//! 整条链路上成立。图寄存器帧路径仍走桩前向；真实设备内核执行、权重二进制加载属 P2。

use llm::api::ExecutionContext;
use llm::api::{Kernel, OpKey, Operator};
use llm::context::Context;
use llm::dtype::DType;
use llm::format::{read_as, write, FormatKind};
use llm::graph::{Executable, VMExecutor, VMInstruction};
use llm::identity::DeviceId;
use llm::pipeline::{assemble_dispatcher, backend_factories};
use llm::prof::operator::{OpDef, OpKind};
use llm::registry::Dispatcher;
use llm::shape::MemoryLayout;
use llm::std::error::{FrameError, Result};
use llm::tensor::TensorView;
use llm::weight::{WeightBag, WeightEntry};
use std::sync::Arc;

use crate::unit::f32_view_on;
use crate::verify;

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
///
/// 装配型入口（接 llm 档案 / 上下文 / 调度器 / 图），仅本 crate 测试树调用，不进工具公开面。
fn run() -> Result<Report> {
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

    // ④b 在位后端栈的厂商 MatMul 经生产装配链选核，与 oracle 容差对账；无厂商精确键时记 skip。
    match run_gpu_matmul(&ctx, &dispatcher) {
        Ok(None) => report.stage("gpu vendor matmul matches reference", true, None),
        Ok(Some(reason)) => report.stage("gpu vendor matmul matches reference", true, Some(reason)),
        Err(e) => report.stage(
            "gpu vendor matmul matches reference",
            false,
            Some(e.to_string()),
        ),
    }

    // ⑤ 权重包自有权重格式往返。
    match weight_roundtrip() {
        Ok(()) => report.stage("weight bag l2mf roundtrip", true, None),
        Err(e) => report.stage("weight bag l2mf roundtrip", false, Some(e.to_string())),
    }

    // ⑥ 图指令流经 VM 执行器派发桩内核（寄存器帧 / 指令派发链路）。
    let outputs = match run_passthrough_graph(&ctx) {
        Ok(outputs) => outputs,
        Err(e) => {
            report.stage("vm executes compiled graph", false, Some(e.to_string()));
            Vec::new()
        }
    };
    let ok = outputs.len() == 1;
    let reason = (!ok).then(|| format!("output count {}", outputs.len()));
    report.stage("vm executes compiled graph", ok, reason);

    // ⑦ 串联 tiny 网络前向逐层对拍独立标量 oracle（embedding→matmul→add→silu→rmsnorm→softmax）。
    match crate::verify::run_tiny_net(&ctx, &dispatcher) {
        Ok(()) => report.stage("tiny net forward matches golden oracle", true, None),
        Err(e) => report.stage(
            "tiny net forward matches golden oracle",
            false,
            Some(e.to_string()),
        ),
    }

    Ok(report)
}

/// 参考档回退实跑：Silu 单元素族；装配链输出与独立参考档 oracle 逐张量容差对账。
fn run_reference_fallback(ctx: &Context, dispatcher: &Dispatcher) -> Result<()> {
    let elems = vec![1.0, 2.0, 3.0, -1.0, 0.5, 2.0];
    let input = f32_view_on(ctx.device(), &[2, 3], &elems)?;

    let actual = dispatcher.run(
        OpKind::Silu,
        ctx,
        std::slice::from_ref(&input),
        MemoryLayout::RowMajor,
    )?;
    if actual.len() != 1 || actual[0].shape() != input.shape() {
        return Err(FrameError::InvalidState(
            "reference fallback output shape mismatch".into(),
        ));
    }

    // oracle：独立参考档调度器取同一 Silu 参考内核，与装配链候选逐张量容差对账。
    let oracle = verify::reference_dispatcher().select(
        OpKind::Silu,
        ctx.device(),
        DType::F32,
        MemoryLayout::RowMajor,
        std::slice::from_ref(&input),
    )?;
    let expected = oracle.forward(ctx, std::slice::from_ref(&input))?;
    let reports = verify::compare_outputs(&expected, &actual, None)?;
    if !verify::all_matched(&reports) {
        return Err(FrameError::InvalidState(
            "e2e reference fallback mismatches reference oracle".into(),
        ));
    }
    Ok(())
}

/// 生产链在位后端栈的厂商 MatMul 对拍：遍历 `backend_factories` 设备选核，只有选中内核
/// 的键设备非 cpu（命中厂商精确键）才跑候选；落到族参考回退（cpu）不计 gpu 命中。
/// 无任何厂商精确键（default feature / 无在位设备）时返回 `Ok(Some(skip 原因))`，不报错。
fn run_gpu_matmul(ctx: &Context, dispatcher: &Dispatcher) -> Result<Option<String>> {
    let a: Vec<f32> = (0..12).map(|i| (i as f32 * 0.3).sin()).collect();
    let b: Vec<f32> = (0..8).map(|i| (i as f32 * 0.5).cos()).collect();
    let av = f32_view_on(ctx.device(), &[3, 4], &a)?;
    let bv = f32_view_on(ctx.device(), &[4, 2], &b)?;
    let inputs = [av, bv];

    let mut vendor: Option<Arc<dyn Kernel>> = None;
    let mut factories = 0usize;
    let mut fell_back = 0usize;
    for (device, _factory) in backend_factories() {
        factories += 1;
        let selected = dispatcher.select(
            OpKind::Matmul,
            device.clone(),
            DType::F32,
            MemoryLayout::RowMajor,
            &inputs,
        )?;
        // 精确键命中的内核键设备为对应 gpu；族回退参考内核键设备为 cpu，二者区分防误记命中。
        if selected.key().device.is_cpu() {
            fell_back += 1;
            continue;
        }
        vendor = Some(selected);
        break;
    }
    let Some(candidate) = vendor else {
        return Ok(Some(format!(
            "no gpu vendor matmul kernel: {factories} backend factor(ies), {fell_back} fell back to cpu reference; skipped"
        )));
    };

    let actual = candidate.forward(ctx, &inputs)?;
    let oracle = verify::reference_dispatcher().select(
        OpKind::Matmul,
        DeviceId::cpu(),
        DType::F32,
        MemoryLayout::RowMajor,
        &inputs,
    )?;
    let expected = oracle.forward(ctx, &inputs)?;
    let reports = verify::compare_outputs(&expected, &actual, None)?;
    if !verify::all_matched(&reports) {
        return Err(FrameError::InvalidState(
            "gpu vendor matmul mismatches reference oracle".into(),
        ));
    }
    // 取证标注：命中设备与内核唯一名随报告带回；skip 与 hit 前缀区分，reason 不改变通过判定。
    Ok(Some(format!(
        "vendor matmul hit: device={} kernel={}",
        candidate.key().device,
        candidate.op_name()
    )))
}

fn weight_roundtrip() -> Result<()> {
    let mut bag = WeightBag::new(FormatKind::L2m);
    bag.insert("w", WeightEntry::new(crate::unit::fixture_view(&[2, 3])?))?;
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
    use llm::rstest;

    rstest!(shipped_archive_assembly_loop, [] {
        let report = run().expect("e2e assembly loop runs");
        assert!(report.passed(), "e2e stages: {:?}", report.stages());
    });
}
