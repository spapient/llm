//! 设备阶段编排：图绑定到设备上下文，按阶段流水执行。
//!
//! - 单设备：一个阶段持有编译后的图与执行上下文；
//! - 流水并行：多阶段分布在不同 rank，阶段间激活经 `Communicator` 传递；
//! - 张量 / 数据并行的通信点在算子层（`OpKind::AllReduce` 等），不在本层重复。

use crate::context::Context;
use crate::contract::{ExecutionContext, KernelRegistry, KernelRunner, P2PCommunicator};
use crate::graph::{Executable, Graph, VMExecutor};
use crate::prof::operator::OpKind;
use crate::profile::{ParallelConfig, ProfileConfig};
use crate::reference::{reference_factory, register_kernels};
use crate::registry::Dispatcher;
use crate::std::error::{FrameError, Result};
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

/// 装配生产调度器：画像算子配置 + `registry.toml` 配置驱动的内核登记。
///
/// 参考档是策略链末位 oracle：后端 / 厂商内核实现同一
/// [`Kernel`](crate::contract::Kernel) 后经 `register` 精确键登记，优先于
/// 参考回退；未命中精确键时由参考内核兜底，保证同输入可复算。内核清单 / 后端门控 /
/// 兜底轨均由内核注册表档案决定，按本机已编译 feature 门控登记。
pub fn assemble_dispatcher(profile: &ProfileConfig) -> Dispatcher {
    let mut dispatcher = Dispatcher::from_profile(profile);
    // native 参考兜底：reference_factory 只认 ref-* 键，metal-* 条目返回 None 跳过。
    register_kernels(
        &mut dispatcher,
        &profile.kernels,
        profile.device.device.clone(),
        &profile.frameworks,
        reference_factory,
    );
    // Metal MPS GPU 精确键挂 gpu:apple:0：metal_factory 只认 metal-* 键，内核类名由 registry.toml
    // 的 mps 字段声明、框架库由 driver.toml 的 library 字段 dlopen（配置驱动，零手写着色器）。
    // cpu 查询无精确命中 → 参考兜底；gpu:apple:0 命中厂商预置内核。仅 apple + metal-mps 编译。
    #[cfg(all(feature = "metal-mps", target_vendor = "apple"))]
    register_kernels(
        &mut dispatcher,
        &profile.kernels,
        crate::device::DeviceId::gpu(crate::device::Vendor::new("apple"), 0),
        &profile.frameworks,
        crate::device::driver::metal_factory,
    );
    // CUDA cuBLAS GPU 精确键挂 gpu:nvidia:0：cuda_factory 只认 cuda-* 键，内核函数名由
    // registry.toml 的 cublas 字段声明（配置驱动，零手写 CUDA C++/PTX）。cpu 查询走参考兜底。
    #[cfg(feature = "cuda")]
    register_kernels(
        &mut dispatcher,
        &profile.kernels,
        crate::device::DeviceId::gpu(crate::device::Vendor::new("nvidia"), 0),
        &profile.frameworks,
        crate::device::driver::cuda_factory,
    );
    // MUSA muBLAS GPU 精确键挂 gpu:mthreads:0：musa_factory 只认 musa-* 键，内核函数名由
    // registry.toml 的 musa 字段声明（muBLAS 兼容 cuBLAS 命名，零手写 MUSA C++）。cpu 走参考兜底。
    #[cfg(feature = "musa")]
    register_kernels(
        &mut dispatcher,
        &profile.kernels,
        crate::device::DeviceId::gpu(crate::device::Vendor::new("mthreads"), 0),
        &profile.frameworks,
        crate::device::driver::musa_factory,
    );
    // SYCL oneMKL GPU 精确键挂 gpu:intel:0：sycl_factory 只认 sycl-* 键，内核函数名由
    // registry.toml 的 sycl 字段声明（oneMKL SYCL GEMM，Intel 厂商内核，零手写 kernel）。
    #[cfg(feature = "sycl")]
    register_kernels(
        &mut dispatcher,
        &profile.kernels,
        crate::device::DeviceId::gpu(crate::device::Vendor::new("intel"), 0),
        &profile.frameworks,
        crate::device::driver::sycl_factory,
    );
    // OpenCL GPU 精确键挂 gpu:intel:0：opencl_factory 只认 opencl-* 键，内核名由
    // registry.toml 的 opencl 字段声明（opencl.toml 内嵌桥的 sgemm_xe，Intel 核显
    // 实测最优形状）。与 sycl 同为 vendor 档，未命中时由 native 参考兜底。
    #[cfg(feature = "opencl")]
    register_kernels(
        &mut dispatcher,
        &profile.kernels,
        crate::device::DeviceId::gpu(crate::device::Vendor::new("intel"), 0),
        &profile.frameworks,
        crate::device::driver::opencl_factory,
    );
    // Vulkan compute shader GPU 精确键挂 gpu:intel:0：vulkan_factory 只认 vulkan-* 键，
    // 内核符号由 registry.toml 的 vulkan 字段声明（vulkan.toml 内嵌桥离线 SPIR-V
    // compute GEMM）。桥取枚举首块带 compute 队列的设备，当前真机为 Intel 核显；
    // 未命中时由 native 参考兜底。
    #[cfg(feature = "vulkan")]
    register_kernels(
        &mut dispatcher,
        &profile.kernels,
        crate::device::DeviceId::gpu(crate::device::Vendor::new("intel"), 0),
        &profile.frameworks,
        crate::device::driver::vulkan_factory,
    );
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
        assert_eq!(outs[0].shape(), input.shape());
    });
}
