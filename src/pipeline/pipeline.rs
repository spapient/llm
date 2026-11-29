//! 设备阶段编排：图绑定到设备上下文，按阶段流水执行。
//!
//! - 单设备：一个阶段持有编译后的图与执行上下文；
//! - 流水并行：多阶段分布在不同 rank，阶段间激活经 `Communicator` 传递；
//! - 张量 / 数据并行的通信点在算子层（`OpKind::AllReduce` 等），不在本层重复。

use crate::comm::Communicator;
use crate::config::{ParallelConfig, ProfileConfig};
use crate::graph::{Executable, Graph, VMExecutor};
use crate::pipeline::context::Context;
use crate::pipeline::dispatch::{Dispatcher, KernelRegistry};
use crate::pipeline::reference::register_reference;
use crate::prof::operator::OpKind;
use crate::std::error::Result;
use crate::std::shape::MemoryLayout;
use crate::tensor::TensorView;

/// 单个流水阶段：一段图 + 绑定的设备上下文。
pub struct PipelineStage {
    pub index: u32,
    pub graph: Graph,
    pub context: Context,
    pub executable: Option<Executable>,
}

impl PipelineStage {
    pub fn new(index: u32, graph: Graph, context: Context) -> Self {
        Self {
            index,
            graph,
            context,
            executable: None,
        }
    }
}

/// 装配生产调度器：画像算子配置 + 主机参考档回退内核。
///
/// 参考档是策略链末位 oracle：后端 / 厂商内核实现同一
/// [`Kernel`](crate::pipeline::dispatch::Kernel) 后经 `register` 精确键登记，优先于
/// 参考回退；未命中精确键时由参考内核兜底，保证同输入可复算。
pub fn assemble_dispatcher(profile: &ProfileConfig) -> Dispatcher {
    let mut dispatcher = Dispatcher::from_profile(profile);
    register_reference(&mut dispatcher, profile.device.device.clone());
    dispatcher
}

/// 经注册表跑单输出算子（行主序）并取首输出；标签进错误信息便于定位。
///
/// nn 层与优化器共用这一“选核 → 前向 → 取首视图”序列，避免两侧各写一遍
/// `registry.run` + [`tensor::first_view`](crate::tensor::first_view)。
pub fn run_one<R: KernelRegistry + ?Sized>(
    ctx: &Context,
    registry: &R,
    op: OpKind,
    inputs: &[TensorView],
    label: &str,
) -> Result<TensorView> {
    let outs = registry.run(op, ctx, inputs, MemoryLayout::RowMajor)?;
    crate::tensor::first_view(outs, label)
}

/// 设备流水：阶段序列 + 共享选核注册表抽象 + 并行配置。
///
/// 字段持 `dyn KernelRegistry` trait 对象；具体注册表只在装配桥 [`assemble_dispatcher`]
/// 构造，流水层不依赖 `Dispatcher` 结构或厂商内核。
pub struct DevicePipeline {
    stages: Vec<PipelineStage>,
    registry: Box<dyn KernelRegistry>,
    parallel: ParallelConfig,
}

impl DevicePipeline {
    pub fn new<R: KernelRegistry + 'static>(registry: R, parallel: ParallelConfig) -> Self {
        Self {
            stages: Vec::new(),
            registry: Box::new(registry),
            parallel,
        }
    }

    /// 把图绑定到阶段上下文（编译在首次执行或显式 `compile` 时完成）。
    pub fn bind(&mut self, graph: Graph, context: Context) -> Result<()> {
        let index = self.stages.len() as u32;
        self.stages.push(PipelineStage::new(index, graph, context));
        Ok(())
    }

    pub fn stage_count(&self) -> usize {
        self.stages.len()
    }

    pub fn parallel(&self) -> &ParallelConfig {
        &self.parallel
    }

    /// 选核注册表抽象：图编译（Graph → Executable）时按算子 / 设备 / 精度绑定内核；
    /// 上层经 [`KernelRegistry`] 契约取核，不接触具体注册表结构。
    pub fn registry(&self) -> &dyn KernelRegistry {
        &*self.registry
    }

    /// 顺序执行各阶段；阶段间按流水并行配置决定是否经通信组传递激活。
    pub fn forward(
        &mut self,
        inputs: &[TensorView],
        comm: Option<&dyn Communicator>,
    ) -> Result<Vec<TensorView>> {
        let mut current = inputs.to_vec();
        let stage_count = self.stages.len();
        for stage in &mut self.stages {
            // 编译产物缓存：骨架阶段每次构造执行器；真实实现复用 Executable。
            let mut executor = VMExecutor::new(stage.context.clone());
            let exec = stage.executable.clone().unwrap_or_default();
            current = executor.run(&exec, &current)?;

            // 流水并行：非最后阶段把输出发给下一 stage rank。
            if self.parallel.is_pipeline_parallel() && (stage.index as usize) + 1 < stage_count {
                if let Some(c) = comm {
                    for t in &current {
                        c.send(t, stage.index + 1)?;
                    }
                }
            }
        }
        Ok(current)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;
    use crate::pipeline::context::Context;
    use crate::prof::operator::OpKind;
    use crate::std::shape::{MemoryLayout, Shape};
    use crate::storage::Storage;
    use crate::tensor::TensorView;

    crate::rstest!(assemble_wires_reference_fallback, [] {
        let profile = ProfileConfig::load_shipped().expect("archives load");
        let dispatcher = assemble_dispatcher(&profile);
        let ctx = Context::from_profile(&profile);

        let storage = Storage::from_host(vec![0u8; 2 * 3 * 4], DType::F32, ctx.device());
        let input = TensorView::contiguous(storage, Shape::new(&[2, 3])).expect("view");
        let outs = dispatcher
            .run(
                OpKind::Silu,
                &ctx,
                std::slice::from_ref(&input),
                MemoryLayout::RowMajor,
            )
            .expect("reference fallback selected");
        assert_eq!(outs.len(), 1);
        assert!(outs[0].shape().matches(input.shape()));
    });
}
