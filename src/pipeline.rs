//! 设备阶段编排：图绑定到设备上下文，按阶段流水执行。
//!
//! - 单设备：一个阶段持有编译后的图与执行上下文；
//! - 流水并行：多阶段分布在不同 rank，阶段间激活经 `Communicator` 传递；
//! - 张量 / 数据并行的通信点在算子层（`OpKind::AllReduce` 等），不在本层重复。

use crate::api::{ExecutionContext, KernelRegistry, KernelRunner, P2PCommunicator};
use crate::context::Context;
use crate::device::DeviceId;
use crate::graph::{Executable, Graph, VMExecutor};
use crate::prof::operator::OpKind;
use crate::profile::{ParallelConfig, ProfileConfig};
use crate::reference::{reference_factory, register_kernels, KernelFactoryFn};
use crate::registry::Dispatcher;
use crate::shape::MemoryLayout;
use crate::std::error::{FrameError, Result};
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

/// 装配生产调度器：画像算子配置 + `registry.toml` 配置驱动的内核登记。
///
/// 参考档是策略链末位 oracle：后端 / 厂商内核实现同一
/// [`Kernel`](crate::api::Kernel) 后经 `register` 精确键登记，优先于
/// 参考回退；未命中精确键时由参考内核兜底，保证同输入可复算。内核清单 / 后端门控 /
/// 兜底轨均由内核注册表档案决定，按本机已编译 feature 门控登记。
/// 已编译后端栈：设备档 + 厂商工厂一次遍历登记；栈名 / 标签前缀 / 内核符号由档案与
/// factory 自身声明，装配侧不写按栈分支。未启用 feature 的表项不参与编译。
pub fn backend_factories() -> Vec<(DeviceId, KernelFactoryFn)> {
    vec![
        #[cfg(all(feature = "metal-mps", target_vendor = "apple"))]
        (
            DeviceId::gpu(crate::device::Vendor::new("apple"), 0),
            crate::device::driver::metal_factory,
        ),
        #[cfg(feature = "cuda")]
        (
            DeviceId::gpu(crate::device::Vendor::new("nvidia"), 0),
            crate::device::driver::cuda_factory,
        ),
        #[cfg(feature = "musa")]
        (
            DeviceId::gpu(crate::device::Vendor::new("mthreads"), 0),
            crate::device::driver::musa_factory,
        ),
        #[cfg(feature = "sycl")]
        (
            DeviceId::gpu(crate::device::Vendor::new("intel"), 0),
            crate::device::driver::sycl_factory,
        ),
        #[cfg(feature = "opencl")]
        (
            DeviceId::gpu(crate::device::Vendor::new("intel"), 0),
            crate::device::driver::opencl_factory,
        ),
        #[cfg(feature = "vulkan")]
        (
            DeviceId::gpu(crate::device::Vendor::new("intel"), 0),
            crate::device::driver::vulkan_factory,
        ),
    ]
}

pub fn assemble_dispatcher(profile: &ProfileConfig) -> Dispatcher {
    let mut dispatcher = Dispatcher::from_profile(profile);
    // native 参考兜底：reference_factory 只认 ref-* 键，厂商条目返回 None 跳过。
    register_kernels(
        &mut dispatcher,
        &profile.kernels,
        profile.device.device.clone(),
        &profile.frameworks,
        reference_factory,
    );
    // 已编译后端栈：设备档 + 厂商工厂一次遍历登记；栈名 / 标签前缀 / 内核符号由档案与
    // factory 自身声明，装配侧不写按栈分支。未启用 feature 的表项不参与编译。
    for (device, factory) in backend_factories() {
        register_kernels(
            &mut dispatcher,
            &profile.kernels,
            device.clone(),
            &profile.frameworks,
            factory,
        );
    }
    dispatcher
}

/// 经注册表跑单输出算子（行主序）并取首输出；标签进错误信息便于定位。
///
/// nn 层与优化器共用这一“选核 → 前向 → 取首视图”序列，避免两侧各写一遍
/// `registry.run` + [`tensor::first_view`](crate::tensor::first_view)。
pub fn run_one<R: KernelRunner + ?Sized>(
    ctx: &dyn ExecutionContext,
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
        comm: Option<&dyn P2PCommunicator>,
    ) -> Result<Vec<TensorView>> {
        let mut current = inputs.to_vec();
        let stage_count = self.stages.len();
        for stage in &mut self.stages {
            // 阶段必须已编译：缺编译产物时显式报错，不克隆空 Executable 静默返回空输出。
            let Some(exec) = stage.executable.clone() else {
                return Err(FrameError::InvalidState(format!(
                    "pipeline stage {} has no compiled executable",
                    stage.index
                )));
            };
            let mut executor = VMExecutor::new(stage.context.clone());
            current = executor.run(&exec, &current)?;

            // 流水并行：非最后阶段把输出发给下一 stage rank；声明并行却未给通信组即报错。
            if self.parallel.is_pipeline_parallel() && (stage.index as usize) + 1 < stage_count {
                let Some(communicator) = comm else {
                    return Err(FrameError::InvalidState(
                        "pipeline parallel stage requires a communicator".into(),
                    ));
                };
                for t in &current {
                    communicator.send(t, stage.index + 1)?;
                }
            }
        }
        Ok(current)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::Context;
    use crate::dtype::DType;
    use crate::prof::operator::OpKind;
    use crate::profile::ParallelConfig;
    use crate::shape::{MemoryLayout, Shape};
    use crate::storage::Storage;
    use crate::tensor::TensorView;
    use crate::test::{fixture_cpu_ctx, fixture_f32, fixture_reference_registry};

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
        assert_eq!(outs[0].shape(), input.shape());
    });

    crate::rstest!(pipeline_bind_appends_stage_and_exposes_accessors, [] {
        let registry = fixture_reference_registry();
        let mut pipe = DevicePipeline::new(registry, ParallelConfig::default());
        let ctx = fixture_cpu_ctx();
        pipe.bind(Graph::default(), ctx.clone())
            .expect("bind stage 1");
        pipe.bind(Graph::default(), ctx).expect("bind stage 2");

        assert_eq!(pipe.stage_count(), 2);
        assert!(!pipe.parallel().is_pipeline_parallel());
        // 注册表抽象可取，流水层不依赖具体 Dispatcher 结构。
        let _ = pipe.registry();
    });

    crate::rstest!(pipeline_forward_rejects_uncompiled_stage, [] {
        let registry = fixture_reference_registry();
        let mut pipe = DevicePipeline::new(registry, ParallelConfig::default());
        let ctx = fixture_cpu_ctx();
        pipe.bind(Graph::default(), ctx).expect("bind stage");

        // 阶段未编译出 Executable：显式报错，不克隆空产物静默返回空输出。
        assert!(pipe.forward(&[], None).is_err());
    });

    crate::rstest!(run_one_dispatches_first_output, [] {
        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let input = fixture_f32(&[2], &[0.0, 1.0]);
        let out = run_one(&ctx, &registry, OpKind::Silu, &[input], "silu")
            .expect("run_one dispatches");
        assert_eq!(out.shape().dims(), &[2]);
    });
}
