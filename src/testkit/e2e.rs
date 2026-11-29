//! 端到端装配回路：档案 → 画像 → 上下文 → 调度器 → 图 → VM 执行。
//!
//! 与 unit / prop 层的区别：本层不孤立校验单个纯函数，而是把骨架里真实存在的装配链路
//! 串起来跑一遍，校验跨层契约（档案解析、适配绑定、选核配置、指令派发）在整条链路上成立。
//! 设备侧内核仍是桩前向；真实后端执行、权重二进制加载与采样数值内核属 P2。

use crate::config::ProfileConfig;
use crate::format::{read_as, write, FormatKind};
use crate::graph::{Executable, VMExecutor, VMInstruction};
use crate::pipeline::context::Context;
use crate::pipeline::dispatch::{Dispatcher, Kernel, OpKey, Operator};
use crate::prof::operator::{OpDef, OpKind};
use crate::std::error::Result;
use crate::std::shape::MemoryLayout;
use crate::tensor::TensorView;
use crate::weight::WeightBag;
use std::sync::Arc;

/// 回路阶段报告：阶段名 + 是否通过。
#[derive(Clone, Debug, Default)]
pub struct Report {
    stages: Vec<(String, bool)>,
}

impl Report {
    fn stage(&mut self, name: &str, ok: bool) {
        self.stages.push((name.to_string(), ok));
    }

    /// 全部阶段通过。
    pub fn passed(&self) -> bool {
        self.stages.iter().all(|(_, ok)| *ok)
    }

    /// 阶段明细（失败报告展示用）。
    pub fn stages(&self) -> &[(String, bool)] {
        &self.stages
    }
}

/// 随仓档案装配：跑完整回路并产出阶段报告。
pub fn run() -> Result<Report> {
    let path = format!("{}/.cargo/device/device.toml", env!("CARGO_MANIFEST_DIR"));
    let profile = ProfileConfig::load_device_file(&path)?;
    let mut report = Report::default();

    report.stage(
        "device + operator archives resolve",
        !profile.operators.ops.is_empty(),
    );

    // ② 上下文绑定活动设备适配。
    let ctx = Context::from_profile(&profile);
    report.stage("context binds active adapter", ctx.adapter().is_some());

    // ③ 调度器按画像灌入算子配置（内核仍按名另行绑定）。
    let dispatcher = Dispatcher::from_profile(&profile);
    report.stage(
        "dispatcher loads operator configs",
        dispatcher.config("matmul").is_some(),
    );

    // ④ 权重包自有权重格式往返。
    report.stage("weight bag l2mf roundtrip", weight_roundtrip().is_ok());

    // ⑤ 图指令流经 VM 执行器派发桩内核。
    let outputs = run_passthrough_graph(&ctx)?;
    report.stage("vm executes compiled graph", outputs.len() == 1);

    Ok(report)
}

fn weight_roundtrip() -> Result<()> {
    let bag = WeightBag::new(FormatKind::L2m);
    let mut out = Vec::new();
    write(FormatKind::L2m, &bag, &mut out)?;
    let back = read_as(FormatKind::L2m, &out)?;
    assert_eq!(back.format(), FormatKind::L2m);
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

    fn forward(&self, _ctx: &Context, inputs: &[TensorView]) -> Result<Vec<TensorView>> {
        Ok(inputs.to_vec())
    }
}

impl Kernel for Passthrough {
    fn key(&self) -> OpKey {
        self.key.clone()
    }
}

fn run_passthrough_graph(ctx: &Context) -> Result<Vec<TensorView>> {
    let input = crate::testkit::unit::fixture_view(&[2, 3])?;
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

    crate::rstest!(shipped_archive_assembly_loop, [] {
        let report = run().expect("e2e assembly loop runs");
        assert!(report.passed(), "e2e stages: {:?}", report.stages());
    });
}
