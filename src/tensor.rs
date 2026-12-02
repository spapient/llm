//! 张量：`Storage + Shape + Stride + DType + Device` 的不可变视图。
//!
//! - [`TensorView`]：类型擦除后的通用句柄，贯穿 dispatch / engine / format；
//!   共享 `Arc<Storage>`，reshape / 切片只改视图元数据，不复制字节。
//! - [`Tensor<B>`]：绑定具体后端类型的泛型包装，供 `nn` 层与训练图使用。

use crate::device::DeviceId;
use crate::dtype::DType;
use crate::shape::{MemoryLayout, Shape, Strides};
use crate::std::error::{FrameError, Result};
use crate::std::scalar::Scalar;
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
            return Err(FrameError::shape_mismatch(&[storage_numel], shape.dims()));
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
        let strides = Strides::row_major_checked(&shape)?;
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
            return Err(FrameError::shape_mismatch(self.shape.dims(), shape.dims()));
        }
        let strides = match self.layout {
            MemoryLayout::RowMajor => Strides::row_major_checked(&shape)?,
            MemoryLayout::ColMajor => Strides::col_major_checked(&shape)?,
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
        let stride = self.strides.stride_checked(axis)?;
        if end > dim || start > end {
            return Err(FrameError::InvalidState("slice out of range".into()));
        }
        let mut dims = self.shape.dims().to_vec();
        dims[axis] = end - start;
        let strides = self.strides.as_slice().to_vec();
        let offset = start
            .checked_mul(stride)
            .ok_or_else(|| FrameError::InvalidState("slice offset overflow".into()))?;
        let elem_offset = self
            .elem_offset
            .checked_add(offset)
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
}

/// 擦除视图持有壳：统一 `view` / `into_view` 出口；类型秩 / 精度 / 后端标记由外层包装携带，
/// 不进本壳。
#[derive(Debug, Clone)]
struct ViewHolder {
    view: TensorView,
}

impl ViewHolder {
    fn new(view: TensorView) -> Self {
        Self { view }
    }

    fn view(&self) -> &TensorView {
        &self.view
    }

    fn into_view(self) -> TensorView {
        self.view
    }
}

/// 编译期秩 `R` + 元素类型 `E` 绑定的张量包装。
///
/// - 构造时校验运行时秩等于 `R`、运行时 dtype 与 `E::DTYPE` 对齐，不匹配提前报错；
/// - 元素类型只在类型层参与内核选择，底层字节仍经 [`TensorView`] 擦除贯穿 dispatch /
///   engine / format；单态化在装配桥边界完成。
#[derive(Debug, Clone)]
pub struct TypedTensor<const R: usize, E: Scalar> {
    holder: ViewHolder,
    _elem: PhantomData<E>,
}

impl<const R: usize, E: Scalar> TypedTensor<R, E> {
    /// 从擦除视图构造；秩与 dtype 不一致返回形状 / 精度错误。
    pub fn new(view: TensorView) -> Result<Self> {
        view.shape().rank_checked(R)?;
        if view.dtype().as_str() != E::DTYPE {
            return Err(FrameError::UnsupportedDtype(view.dtype().as_str()));
        }
        Ok(Self {
            holder: ViewHolder::new(view),
            _elem: PhantomData,
        })
    }

    pub fn view(&self) -> &TensorView {
        self.holder.view()
    }

    pub fn into_view(self) -> TensorView {
        self.holder.into_view()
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
    holder: ViewHolder,
    _backend: PhantomData<B>,
}

impl<B: Backend> BackendTensor<B> {
    pub fn new(view: TensorView) -> Self {
        Self {
            holder: ViewHolder::new(view),
            _backend: PhantomData,
        }
    }

    pub fn view(&self) -> &TensorView {
        self.holder.view()
    }

    pub fn into_view(self) -> TensorView {
        self.holder.into_view()
    }
}

/// 取内核输出列表的首个视图；空列表按内部不变量违约上报，算子标签进错误信息便于定位。
pub(crate) fn first_view(outs: Vec<TensorView>, label: &str) -> Result<TensorView> {
    outs.into_iter()
        .next()
        .ok_or_else(|| FrameError::Internal(format!("{label} produced no output")))
}

#[cfg(test)]
mod generic_stub {
    //! 测试桩后端：验证泛型核心 trait（`KernelOp` / `Forward`）能在具体后端
    //! + 精度上单态满足编译期约束。

    use super::*;
    use crate::device::DeviceId;
    use crate::prof::module::Forward;
    use crate::prof::operator::{KernelOp, OpDef};
    use crate::std::scalar::Float;

    pub(crate) struct CpuBackend;

    impl CpuBackend {
        pub(crate) fn new() -> Self {
            Self
        }
    }

    impl Backend for CpuBackend {
        type Buffer = Vec<u8>;
        type Tensor<E: Scalar> = CpuTensor<E>;

        fn device_id(&self) -> DeviceId {
            DeviceId::cpu()
        }
    }

    #[derive(Clone)]
    pub(crate) struct CpuTensor<E: Scalar> {
        holder: ViewHolder,
        _elem: PhantomData<E>,
    }

    impl<E: Scalar> BackendTensorLike<E> for CpuTensor<E> {
        fn view(&self) -> &TensorView {
            self.holder.view()
        }

        fn into_view(self) -> TensorView {
            self.holder.into_view()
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

    /// 编译期断言：桩类型满足各泛型核心 trait 的后端 / 精度约束。
    fn assert_generic_bounds<B: Backend, E: Float, O: KernelOp<B, E>, M: Forward<B, E>>() {}

    crate::rstest!(generic_core_bounds, [] {
        assert_generic_bounds::<CpuBackend, f32, StubOp, StubModule>();
        let _ = CpuBackend::new();
    });
}

#[cfg(test)]
mod view_tests {
    //! 视图元数据运行时断言：连续构造、reshape 守恒、切片轴裁剪与偏移、越界与存储不足拒绝。

    use super::*;
    use crate::test::{fixture_f32, read_f32};

    /// 编译期守卫：`T: Send + Sync`；视图作为存储的只读别名跨线程共享。
    fn assert_send_sync<T: Send + Sync>() {}

    crate::rstest!(tensor_view_is_send_sync, [] {
        assert_send_sync::<TensorView>();
    });

    crate::rstest!(contiguous_view_reads_back_shape, [] {
        let v = fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(v.rank(), 2);
        assert_eq!(v.shape().dims(), &[2, 3]);
        assert_eq!(v.numel_checked().expect("numel"), 6);
        assert_eq!(v.dtype(), DType::F32);
        assert!(v.device().is_cpu());
        assert_eq!(v.layout(), MemoryLayout::RowMajor);
        assert!(v.is_contiguous());
        assert_eq!(v.elem_offset(), 0);
        assert_eq!(read_f32(&v), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    });

    crate::rstest!(view_reshape_preserves_numel, [] {
        let v = fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        let flat = v.view(Shape::new(&[6])).expect("reshape to flat");
        assert_eq!(flat.shape().dims(), &[6]);
        assert_eq!(flat.numel_checked().expect("numel"), 6);
        assert!(flat.is_contiguous());
        assert_eq!(flat.strides().as_slice(), &[1]);
        assert_eq!(flat.elem_offset(), v.elem_offset());

        let mat = v.view(Shape::new(&[3, 2])).expect("reshape to 3x2");
        assert_eq!(mat.strides().as_slice(), &[2, 1]);
        assert!(mat.is_contiguous());
    });

    crate::rstest!(view_rejects_numel_mismatch, [] {
        let v = fixture_f32(&[2, 3], &[0.0; 6]);
        // 元素总数不守恒：6 → 4，拒绝并回带形状不符。
        assert!(v.view(Shape::new(&[4])).is_err());
    });

    crate::rstest!(slice_shrinks_axis_and_advances_offset, [] {
        let v = fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        // 行主序 [2,3] 步长 [3,1]；沿末维取 [1,2)，偏移推进 start×stride=1。
        let s = v.slice(1, 1, 2).expect("slice");
        assert_eq!(s.shape().dims(), &[2, 1]);
        assert_eq!(s.strides().as_slice(), &[3, 1]);
        assert_eq!(s.elem_offset(), 1);
    });

    crate::rstest!(slice_rejects_out_of_range, [] {
        let v = fixture_f32(&[2, 3], &[0.0; 6]);
        assert!(v.slice(0, 0, 5).is_err()); // end 超过该轴维度
        assert!(v.slice(1, 2, 1).is_err()); // start > end
    });

    crate::rstest!(slice_rejects_unknown_axis, [] {
        let v = fixture_f32(&[2, 3], &[0.0; 6]);
        assert!(v.slice(5, 0, 1).is_err()); // 轴越界
    });

    crate::rstest!(new_rejects_view_larger_than_storage, [] {
        // 存储仅容 1 个 f32，视图形状声明 3 个元素：先于 strides 校验回带形状不符。
        let storage = Storage::alloc(4, DType::F32, DeviceId::cpu(), 1).expect("storage");
        let shape = Shape::new(&[3]);
        let strides = Strides::row_major_checked(&shape).expect("strides");
        assert!(TensorView::new(storage, shape, strides, MemoryLayout::RowMajor).is_err());
    });

    crate::rstest!(new_rejects_stride_rank_mismatch, [] {
        let storage = Storage::alloc(12, DType::F32, DeviceId::cpu(), 1).expect("storage");
        let shape = Shape::new(&[2, 3]);
        let strides = Strides::from_vec(vec![1]); // 步长秩 1 ≠ 形状秩 2
        assert!(TensorView::new(storage, shape, strides, MemoryLayout::RowMajor).is_err());
    });
}
