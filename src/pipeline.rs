//! 设备阶段编排：图绑定到设备上下文，按阶段流水执行。
//!
//! - 单设备：一个阶段持有编译后的图与执行上下文；
//! - 流水并行：多阶段分布在不同 rank，阶段间激活经 `Communicator` 传递；
//! - 张量 / 数据并行的通信点在算子层（`OpKind::AllReduce` 等），不在本层重复。

use crate::api::{KernelRegistry, P2PCommunicator};
use crate::context::Context;
use crate::device::{FrameworkArchive, KernelArchive};
use crate::dtype::DType;
use crate::graph::{Executable, Graph, VMExecutor};
use crate::identity::DeviceId;
use crate::profile::{ParallelConfig, ProfileConfig};
use crate::reference::{reference_factory, KernelFactoryFn};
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
            DeviceId::gpu(crate::identity::Vendor::new("apple"), 0),
            crate::device::driver::metal_factory,
        ),
        #[cfg(feature = "cuda")]
        (
            DeviceId::gpu(crate::identity::Vendor::new("nvidia"), 0),
            crate::device::driver::cuda_factory,
        ),
        #[cfg(feature = "musa")]
        (
            DeviceId::gpu(crate::identity::Vendor::new("mthreads"), 0),
            crate::device::driver::musa_factory,
        ),
        #[cfg(feature = "sycl")]
        (
            DeviceId::gpu(crate::identity::Vendor::new("intel"), 0),
            crate::device::driver::sycl_factory,
        ),
        #[cfg(feature = "opencl")]
        (
            DeviceId::gpu(crate::identity::Vendor::new("intel"), 0),
            crate::device::driver::opencl_factory,
        ),
        #[cfg(feature = "vulkan")]
        (
            DeviceId::gpu(crate::identity::Vendor::new("intel"), 0),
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

/// 配置驱动的内核装配：按 `registry.toml` 逐条登记，后端门控、注入工厂按名实例化、
/// 兜底 / 精确双轨与精度集合均由配置决定。`native` 参考路径常驻；其余后端须本机已编译
/// feature（`compiled`）。工厂未提供的内核名骨架期跳过，不伪接通。装配遍历 / 门控 / 双轨
/// 逻辑与具体后端解耦：新增内核只改档案 + 工厂键，新增后端只注入其工厂，本函数不动。
pub fn register_kernels(
    dispatcher: &mut Dispatcher,
    archive: &KernelArchive,
    device: DeviceId,
    frameworks: &FrameworkArchive,
    factory: KernelFactoryFn,
) {
    let layout = MemoryLayout::RowMajor;
    for entry in &archive.kernels {
        if entry.backend != "native"
            && !crate::device::framework::compiled(&entry.backend, frameworks)
        {
            continue;
        }
        if entry.fallback {
            // 族兜底按 kind 登记（精度无关）；取首档精度构造实例。
            let dtype = entry.dtypes.first().copied().unwrap_or(DType::F32);
            if let Some(kernel) = factory(&entry.name, device.clone(), dtype, layout) {
                dispatcher.register_fallback(entry.kind.clone(), kernel);
            }
        } else {
            // 精确键按配置精度集合逐档登记；空表回退 F32。
            let dtypes = if entry.dtypes.is_empty() {
                &[DType::F32][..]
            } else {
                &entry.dtypes[..]
            };
            for &dtype in dtypes {
                if let Some(kernel) = factory(&entry.name, device.clone(), dtype, layout) {
                    dispatcher.register(kernel);
                }
            }
        }
    }
}

/// 把随仓参考内核登记为各算子族回退实现（配置驱动）。
///
/// 参考档在策略链中作为对拍基准：硬件 / 库内核同键命中时优先，未命中精确键回退到本实现。
/// 登记清单由 `registry.toml` 决定（native 后端常驻），不再硬编码类型清单；
/// 上层 `Dispatcher` 只见 [`Kernel`](crate::api::Kernel) 抽象。
pub fn register_reference(dispatcher: &mut Dispatcher, device: DeviceId) {
    let archive = crate::device::registry::shipped_kernel_archive();
    register_kernels(
        dispatcher,
        &archive,
        device,
        &FrameworkArchive::default(),
        reference_factory,
    );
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
    use crate::test::{fixture_cpu_ctx, fixture_reference_registry};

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
}
