//! 设备阶段编排：图绑定到设备上下文，按阶段流水执行。
//!
//! - 单设备：一个阶段持有编译后的图与执行上下文；
//! - 流水并行：多阶段分布在不同 rank，阶段间激活经 `Communicator` 传递；
//! - 张量 / 数据并行的通信点在算子层（`OpKind::AllReduce` 等），不在本层重复。

use crate::config::ParallelConfig;
use crate::graph::{Executable, Graph, VMExecutor};
use crate::pipeline::context::Context;
use crate::pipeline::dispatch::Dispatcher;
use crate::std::error::Result;
use crate::tensor::TensorView;
use crate::train::comm::Communicator;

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

/// 设备流水：阶段序列 + 共享调度器 + 并行配置。
pub struct DevicePipeline {
    stages: Vec<PipelineStage>,
    dispatcher: Dispatcher,
    parallel: ParallelConfig,
}

impl DevicePipeline {
    pub fn new(dispatcher: Dispatcher, parallel: ParallelConfig) -> Self {
        Self {
            stages: Vec::new(),
            dispatcher,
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

    /// 选核注册表：图编译（Graph → Executable）时按算子 / 设备 / 精度绑定内核，
    /// 骨架阶段执行器直接复用 `Executable` 内已绑定的内核。
    pub fn dispatcher(&self) -> &Dispatcher {
        &self.dispatcher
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
