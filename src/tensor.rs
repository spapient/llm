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

pub mod factory;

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
    /// 校验视图元素区间 `[elem_offset, elem_offset + numel)` 不越出存储容量。
    /// 量化块族按 `byte_len` 块字节严格对账（块长向上取整），标量类型按宽度 × 元素数。
    fn check_capacity(
        storage: &Storage,
        dtype: DType,
        elem_offset: usize,
        numel: usize,
    ) -> Result<()> {
        let end = elem_offset
            .checked_add(numel)
            .ok_or_else(|| FrameError::InvalidState("tensor view offset overflow".into()))?;
        let needed = match dtype.quant_block() {
            Some(_) => dtype.byte_len(end),
            None => end.saturating_mul(dtype.scalar_bytes()),
        };
        let available = storage.byte_len();
        if needed > available {
            return Err(FrameError::shape_mismatch(&[available], &[needed]));
        }
        Ok(())
    }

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
        Self::check_capacity(&storage, dtype, 0, view_numel)?;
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

    /// 物化一份行主序连续的同精度副本：非连续视图（列切片 / 转置）按步长逐元素寻址拷出，
    /// 连续视图直接返回自身。仅主机可读缓冲；量化块类型不参与逐元素字节拷贝，显式拒绝。
    ///
    /// 参考档 `f32` 路径下，列切片先经此物化再 reshape，避免在非连续视图上重算连续步长；
    /// 设备后端后续可替换为原生 split / 拷贝内核，无需改调用方。
    pub fn to_contiguous(&self) -> Result<Self> {
        if self.is_contiguous() {
            return Ok(self.clone());
        }
        if self.dtype.quant_block().is_some() {
            return Err(FrameError::InvalidState(
                "to_contiguous: quantized dtype needs block-aware copy".into(),
            ));
        }
        let bytes = self.storage.host_bytes().ok_or_else(|| {
            FrameError::InvalidState("to_contiguous: foreign device storage".into())
        })?;
        let numel = self.numel_checked()?;
        let dims = self.shape.dims();
        let width = self.dtype.scalar_bytes();
        let mut out = Vec::with_capacity(numel * width);
        let mut coord = vec![0usize; dims.len()];
        for flat in 0..numel {
            unroll_row_major(dims, flat, &mut coord);
            let offset = self
                .elem_offset
                .checked_add(self.strides.offset_checked(&coord)?)
                .ok_or_else(|| FrameError::InvalidState("to_contiguous: offset overflow".into()))?;
            let start = offset.checked_mul(width).ok_or_else(|| {
                FrameError::InvalidState("to_contiguous: byte offset overflow".into())
            })?;
            out.extend_from_slice(&bytes[start..start + width]);
        }
        let storage = Storage::from_host(out, self.dtype, self.device.clone());
        TensorView::contiguous(storage, self.shape.clone())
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
        let shape = Shape::new(&dims);
        let numel = shape.numel_checked()?;
        Self::check_capacity(&self.storage, self.dtype, elem_offset, numel)?;
        Ok(Self {
            storage: self.storage.clone(),
            shape,
            strides: Strides::from_vec(strides),
            layout: self.layout,
            dtype: self.dtype,
            device: self.device.clone(),
            elem_offset,
        })
    }

    /// 交换两轴的视图元数据（形状 / 步长），不复制字节；返回转置视图。
    ///
    /// 转置后原连续布局一般变为非连续，元素按新步长寻址；字节仍共享同一份存储。
    ///
    /// # Errors
    /// 任一轴越界返回 [`FrameError::ShapeMismatch`]。
    pub fn transpose(&self, axis_a: usize, axis_b: usize) -> Result<Self> {
        let rank = self.shape.rank();
        if axis_a >= rank || axis_b >= rank {
            return Err(FrameError::shape_mismatch(
                &[axis_a.max(axis_b) + 1],
                self.shape.dims(),
            ));
        }
        let mut dims = self.shape.dims().to_vec();
        dims.swap(axis_a, axis_b);
        let mut strides = self.strides.as_slice().to_vec();
        strides.swap(axis_a, axis_b);
        Ok(Self {
            storage: self.storage.clone(),
            shape: Shape::new(&dims),
            strides: Strides::from_vec(strides),
            layout: self.layout,
            dtype: self.dtype,
            device: self.device.clone(),
            elem_offset: self.elem_offset,
        })
    }

    /// 主机侧 dtype 重排：逐元素解码源视图、按目标精度重新编码，产出连续新视图；字节拷贝一份。
    ///
    /// 形状与元素数守恒，仅精度改变；设备侧视图、量化源 / 量化目标不参与重排，显式拒绝。
    ///
    /// # Errors
    /// 存储无可读主机字节、源精度无法解码或目标精度无法编码时返回对应 [`FrameError`]。
    pub fn cast(&self, target: DType) -> Result<Self> {
        let host = self.storage().host_bytes().ok_or_else(|| {
            FrameError::UnsupportedDevice("tensor cast requires host-readable storage".into())
        })?;
        let numel = self.numel_checked()?;
        let mut out = Vec::with_capacity(target.byte_len(numel));
        for index in 0..numel {
            let value = self.dtype.decode_host_f64(host, index)?;
            out.extend_from_slice(&DType::encode_host_scalar(target, value)?);
        }
        let storage = Storage::from_host(out, target, self.device());
        TensorView::contiguous(storage, self.shape.clone())
    }
}

/// 行主序把扁平序号展开为坐标（末维最快）；与参考档 `unroll_into` 同语义。
fn unroll_row_major(dims: &[usize], flat: usize, coord: &mut [usize]) {
    let mut rest = flat;
    for (i, d) in dims.iter().enumerate().rev() {
        coord[i] = rest % d;
        rest /= d;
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

    crate::rstest!(to_contiguous_materializes_non_contiguous_slice, [] {
        let v = fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        // 列 1 切片：步长 [3,1] 非连续，物化后应按行主序连续拷贝出 [2, 5]。
        let s = v.slice(1, 1, 2).expect("slice");
        assert!(!s.is_contiguous());
        let m = s.to_contiguous().expect("materialize");
        assert!(m.is_contiguous());
        assert_eq!(m.shape().dims(), &[2, 1]);
        assert_eq!(read_f32(&m), &[2.0, 5.0]);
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

    crate::rstest!(quantized_view_capacity_checked_by_block_bytes, [] {
        // Q8_0 一块 34B 恰容纳 32 元素；33B 不足一块时按块字节对账拒绝，不按 1B 下限放行。
        let dtype = DType::Q8_0;
        let shape = Shape::new(&[32]);
        let strides = Strides::row_major_checked(&shape).expect("strides");
        let ok = Storage::alloc(34, dtype, DeviceId::cpu(), 1).expect("storage");
        assert!(TensorView::new(ok, shape.clone(), strides.clone(), MemoryLayout::RowMajor).is_ok());
        let short = Storage::alloc(33, dtype, DeviceId::cpu(), 1).expect("storage");
        assert!(TensorView::new(short, shape, strides, MemoryLayout::RowMajor).is_err());
    });

    crate::rstest!(new_rejects_stride_rank_mismatch, [] {
        let storage = Storage::alloc(12, DType::F32, DeviceId::cpu(), 1).expect("storage");
        let shape = Shape::new(&[2, 3]);
        let strides = Strides::from_vec(vec![1]); // 步长秩 1 ≠ 形状秩 2
        assert!(TensorView::new(storage, shape, strides, MemoryLayout::RowMajor).is_err());
    });

    crate::rstest!(transpose_swaps_shape_and_strides, [] {
        let v = fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let t = v.transpose(0, 1).expect("transpose");
        assert_eq!(t.shape().dims(), &[3, 2]);
        assert_eq!(t.strides().as_slice(), &[1, 3]);
        assert!(!t.is_contiguous());
        assert_eq!(t.elem_offset(), v.elem_offset());
        assert_eq!(t.dtype(), DType::F32);
    });

    crate::rstest!(transpose_rejects_out_of_range_axis, [] {
        let v = fixture_f32(&[2, 3], &[0.0; 6]);
        assert!(v.transpose(2, 0).is_err());
        assert!(v.transpose(0, 3).is_err());
    });

    crate::rstest!(transpose_same_axis_is_identity_view, [] {
        let v = fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let t = v.transpose(0, 0).expect("same axis");
        assert_eq!(t.shape().dims(), v.shape().dims());
        assert_eq!(t.strides().as_slice(), v.strides().as_slice());
    });

    crate::rstest!(cast_recasts_host_dtype_and_keeps_shape, [] {
        let v = fixture_f32(&[2], &[1.0, 2.0]);
        let i32_view = v.cast(DType::I32).expect("cast i32");
        assert_eq!(i32_view.shape().dims(), &[2]);
        assert_eq!(i32_view.dtype(), DType::I32);
        let host = i32_view.storage().host_bytes().expect("host");
        assert_eq!(i32_view.dtype().decode_host_f64(host, 0).expect("dec"), 1.0);
        assert_eq!(i32_view.dtype().decode_host_f64(host, 1).expect("dec"), 2.0);
    });

    crate::rstest!(cast_f32_to_f16_roundtrips_small_values, [] {
        let v = fixture_f32(&[2], &[1.0, -2.0]);
        let f16_view = v.cast(DType::F16).expect("cast f16");
        assert_eq!(f16_view.dtype(), DType::F16);
        let host = f16_view.storage().host_bytes().expect("host");
        assert_eq!(f16_view.dtype().decode_host_f64(host, 0).expect("dec"), 1.0);
        assert_eq!(f16_view.dtype().decode_host_f64(host, 1).expect("dec"), -2.0);
    });

    crate::rstest!(cast_rejects_quantized_target, [] {
        let v = fixture_f32(&[2], &[1.0, 2.0]);
        assert!(v.cast(DType::Q8_0).is_err());
    });

    crate::rstest!(cast_f32_to_fp8_roundtrips_representable, [] {
        // 张量层量化 oracle：f32 → FP8 窄化 → 回读 f32；可精确表示的值在两族双向无损。
        for target in [DType::F8E4M3, DType::F8E5M2] {
            for value in [1.0f32, 0.5, -1.0, -0.25] {
                let v = fixture_f32(&[1], &[value]);
                let q = v.cast(target).expect("cast fp8");
                assert_eq!(q.dtype(), target);
                let back = q.cast(DType::F32).expect("cast back f32");
                let host = back.storage().host_bytes().expect("host");
                let decoded = back.dtype().decode_host_f64(host, 0).expect("dec") as f32;
                assert_eq!(decoded, value);
            }
        }
    });
}
