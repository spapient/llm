//! 张量：`Storage + Shape + Stride + DType + Device` 的不可变视图。
//!
//! - [`TensorView`]：类型擦除后的通用句柄，贯穿 dispatch / engine / format；
//!   共享 `Arc<Storage>`，reshape / 切片只改视图元数据，不复制字节。
//! - [`Tensor<B>`]：绑定具体后端类型的泛型包装，供 `nn` 层与训练图使用。

use crate::device::DeviceId;
use crate::dtype::DType;
use crate::pipeline::context::Context;
use crate::std::error::{FrameError, Result};
use crate::std::scalar::Scalar;
use crate::std::shape::{MemoryLayout, Shape, Strides};
use crate::storage::Storage;
use std::marker::PhantomData;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct TensorView {
    storage: Arc<Storage>,
    shape: Shape,
    strides: Strides,
    layout: MemoryLayout,
    dtype: DType,
    device: DeviceId,
    /// 元素单位的起始偏移（视图裁剪用）。
    elem_offset: usize,
}

impl TensorView {
    pub fn new(
        storage: Arc<Storage>,
        shape: Shape,
        strides: Strides,
        layout: MemoryLayout,
    ) -> Result<Self> {
        strides.validate(&shape)?;
        let dtype = storage.dtype();
        let device = storage.device();
        // 视图元素数不得超过存储可容纳的元素数（量化块类型按 1B 下限估算）。
        let view_numel = shape.numel_checked()?;
        let storage_numel = storage.byte_len() / dtype.scalar_bytes().max(1);
        if view_numel > storage_numel {
            return Err(FrameError::ShapeMismatch {
                expected: Shape::new(&[storage_numel]),
                actual: shape.clone(),
            });
        }
        Ok(Self {
            storage,
            shape,
            strides,
            layout,
            dtype,
            device,
            elem_offset: 0,
        })
    }

    /// 构造连续行主序视图（最常用路径）。
    pub fn contiguous(storage: Arc<Storage>, shape: Shape) -> Result<Self> {
        let strides = Strides::row_major(&shape);
        Self::new(storage, shape, strides, MemoryLayout::RowMajor)
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// 张量秩（维度数）；标量为 0。
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    pub fn strides(&self) -> &Strides {
        &self.strides
    }

    pub fn layout(&self) -> MemoryLayout {
        self.layout
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn device(&self) -> DeviceId {
        self.device.clone()
    }

    pub fn numel_checked(&self) -> Result<usize> {
        self.shape.numel_checked()
    }

    pub fn storage(&self) -> &Arc<Storage> {
        &self.storage
    }

    pub fn elem_offset(&self) -> usize {
        self.elem_offset
    }

    pub fn is_contiguous(&self) -> bool {
        self.strides.is_contiguous(&self.shape, self.layout)
    }

    /// 不改元素总数的 reshape；返回新视图。
    pub fn view(&self, shape: Shape) -> Result<Self> {
        if shape.numel_checked()? != self.numel_checked()? {
            return Err(FrameError::ShapeMismatch {
                expected: self.shape.clone(),
                actual: shape,
            });
        }
        let strides = match self.layout {
            MemoryLayout::RowMajor => Strides::row_major(&shape),
            MemoryLayout::ColMajor => Strides::col_major(&shape),
            MemoryLayout::Blocked(_) => self.strides.clone(),
        };
        Ok(Self {
            storage: self.storage.clone(),
            shape,
            strides,
            layout: self.layout,
            dtype: self.dtype,
            device: self.device.clone(),
            elem_offset: self.elem_offset,
        })
    }

    /// 沿轴取一个切片视图（`start..end`），元素单位。
    pub fn slice(&self, axis: usize, start: usize, end: usize) -> Result<Self> {
        let dim = self.shape.dim_checked(axis)?;
        let stride = self.strides.get_checked(axis)?;
        if end > dim || start > end {
            return Err(FrameError::InvalidState("slice out of range".into()));
        }
        let mut dims = self.shape.dims().to_vec();
        dims[axis] = end - start;
        let strides = self.strides.as_slice().to_vec();
        let elem_offset = self
            .elem_offset
            .checked_add(start * stride)
            .ok_or_else(|| FrameError::InvalidState("slice offset overflow".into()))?;
        Ok(Self {
            storage: self.storage.clone(),
            shape: Shape::new(&dims),
            strides: Strides::from_vec(strides),
            layout: self.layout,
            dtype: self.dtype,
            device: self.device.clone(),
            elem_offset,
        })
    }
}

/// 后端张量在类型层必须暴露的擦除视图出口。后端内部可持有强类型句柄 / 设备指针，
/// 跨后端边界统一经 [`TensorView`] 进出。
pub trait BackendTensorLike<E: Scalar>: Send + Sync + Clone {
    /// 引用擦除视图（形状 / 步长 / 精度 / 设备）。
    fn view(&self) -> &TensorView;

    /// 消费自身得到擦除视图（装配桥交还注册表 / 图 / 格式层）。
    fn into_view(self) -> TensorView;
}

/// 后端抽象：具体后端持有设备、执行上下文与缓冲资源。装饰器（Autodiff / Fusion /
/// Router）在 `dispatch` / `train` 层包裹实现，不侵入张量视图。
///
/// 关联类型：
/// - [`Backend::Buffer`]：后端缓冲句柄（主机 `Vec<u8>`、显存 USM、设备队列外成都可实现）；
/// - [`Backend::Tensor`]：后端关联张量，参数化于元素精度 `E`，是泛型算子 / 模块 / 优化器
///   的签名锚点；擦除注册表仍只用 [`TensorView`]。
pub trait Backend: 'static + Send + Sync {
    /// 后端缓冲句柄类型。
    type Buffer: Send + Sync;

    /// 后端关联张量，按元素精度 `E` 单态化。
    type Tensor<E: Scalar>: BackendTensorLike<E>;

    fn device_id(&self) -> DeviceId;
    fn context(&self) -> &Context;
}

/// 编译期秩 `R` + 元素类型 `E` 绑定的张量包装。
///
/// - 构造时校验运行时秩等于 `R`、运行时 dtype 与 `E::DTYPE` 对齐，不匹配提前报错；
/// - 元素类型只在类型层参与内核选择，底层字节仍经 [`TensorView`] 擦除贯穿 dispatch /
///   engine / format；单态化在装配桥边界完成。
#[derive(Debug, Clone)]
pub struct TypedTensor<const R: usize, E: Scalar> {
    view: TensorView,
    _elem: PhantomData<E>,
}

impl<const R: usize, E: Scalar> TypedTensor<R, E> {
    /// 从擦除视图构造；秩与 dtype 不一致返回形状 / 精度错误。
    pub fn new(view: TensorView) -> Result<Self> {
        if view.rank() != R {
            return Err(FrameError::ShapeMismatch {
                expected: Shape::new(&[R]),
                actual: view.shape().clone(),
            });
        }
        if view.dtype() != E::DTYPE {
            return Err(FrameError::UnsupportedDtype(view.dtype()));
        }
        Ok(Self {
            view,
            _elem: PhantomData,
        })
    }

    pub fn view(&self) -> &TensorView {
        &self.view
    }

    pub fn into_view(self) -> TensorView {
        self.view
    }

    /// 编译期秩（恒等于 `R`）。
    pub const fn rank(&self) -> usize {
        R
    }
}

/// 绑定后端类型的张量包装，编译期阻止跨后端误用；元素与秩在装配单态边界恢复到
/// [`TypedTensor`]，此处只携带后端标记。
#[derive(Debug, Clone)]
pub struct BackendTensor<B: Backend> {
    view: TensorView,
    _backend: PhantomData<B>,
}

impl<B: Backend> BackendTensor<B> {
    pub fn new(view: TensorView) -> Self {
        Self {
            view,
            _backend: PhantomData,
        }
    }

    pub fn view(&self) -> &TensorView {
        &self.view
    }

    pub fn into_view(self) -> TensorView {
        self.view
    }
}

#[cfg(test)]
mod generic_stub {
    //! 测试桩后端：验证泛型核心 trait（`KernelOp` / `Forward` / `CommunicatorOf` /
    //! `ParameterOptimizer`）能在具体后端 + 精度上单态满足编译期约束。

    use super::*;
    use crate::device::framework::Framework;
    use crate::device::DeviceId;
    use crate::pipeline::context::Context;
    use crate::prof::module::Forward;
    use crate::prof::operator::{KernelOp, OpDef};
    use crate::prof::parameter::ParameterSet;
    use crate::std::scalar::Float;
    use crate::train::comm::{CommunicatorOf, ReduceOp};
    use crate::train::optimizer::ParameterOptimizer;

    pub(crate) struct CpuBackend {
        ctx: Context,
    }

    impl CpuBackend {
        pub(crate) fn new() -> Self {
            Self {
                ctx: Context::new(DeviceId::cpu(), Framework::native()),
            }
        }
    }

    impl Backend for CpuBackend {
        type Buffer = Vec<u8>;
        type Tensor<E: Scalar> = CpuTensor<E>;

        fn device_id(&self) -> DeviceId {
            DeviceId::cpu()
        }

        fn context(&self) -> &Context {
            &self.ctx
        }
    }

    #[derive(Clone)]
    pub(crate) struct CpuTensor<E: Scalar> {
        view: TensorView,
        _elem: PhantomData<E>,
    }

    impl<E: Scalar> BackendTensorLike<E> for CpuTensor<E> {
        fn view(&self) -> &TensorView {
            &self.view
        }

        fn into_view(self) -> TensorView {
            self.view
        }
    }

    struct StubOp {
        def: OpDef,
    }

    impl KernelOp<CpuBackend, f32> for StubOp {
        fn def(&self) -> &OpDef {
            &self.def
        }

        fn forward(
            &self,
            _backend: &CpuBackend,
            _inputs: &[CpuTensor<f32>],
        ) -> Result<Vec<CpuTensor<f32>>> {
            Ok(Vec::new())
        }
    }

    struct StubModule;

    impl Forward<CpuBackend, f32> for StubModule {
        fn forward(&self, _backend: &CpuBackend, _x: &CpuTensor<f32>) -> Result<CpuTensor<f32>> {
            Err(FrameError::Internal("stub module".into()))
        }
    }

    struct StubComm;

    impl CommunicatorOf<f32> for StubComm {
        fn rank(&self) -> u32 {
            0
        }

        fn world(&self) -> u32 {
            1
        }

        fn all_reduce(&self, x: &TensorView, _op: ReduceOp) -> Result<TensorView> {
            Ok(x.clone())
        }

        fn all_gather(&self, x: &TensorView, _dim: usize) -> Result<TensorView> {
            Ok(x.clone())
        }

        fn reduce_scatter(&self, x: &TensorView, _dim: usize) -> Result<TensorView> {
            Ok(x.clone())
        }

        fn broadcast(&self, _x: &mut TensorView, _root: u32) -> Result<()> {
            Ok(())
        }

        fn send(&self, _x: &TensorView, _to: u32) -> Result<()> {
            Ok(())
        }

        fn recv(&self, _from: u32) -> Result<TensorView> {
            Err(FrameError::Internal("stub comm".into()))
        }

        fn barrier(&self) -> Result<()> {
            Ok(())
        }
    }

    struct StubOpt;

    impl ParameterOptimizer<f32> for StubOpt {
        fn step(&mut self, _params: &mut ParameterSet, _ctx: &Context) -> Result<()> {
            Ok(())
        }

        fn name(&self) -> &str {
            "stub"
        }
    }

    /// 编译期断言：桩类型满足各泛型核心 trait 的后端 / 精度约束。
    fn assert_generic_bounds<
        B: Backend,
        E: Float,
        O: KernelOp<B, E>,
        M: Forward<B, E>,
        C: CommunicatorOf<E>,
        P: ParameterOptimizer<E>,
    >() {
    }

    crate::rstest!(generic_core_bounds, [] {
        assert_generic_bounds::<CpuBackend, f32, StubOp, StubModule, StubComm, StubOpt>();
        let _ = CpuBackend::new();
    });
}
