//! 参考内核私有契约与各族主机 oracle 实现（matmul / add / mul / silu / rms_norm / embedding）。
//!
//! 上层调度只经擦除态 [`crate::pipeline::dispatch::Kernel`] 持有本类型；本 trait 的单态方法
//! 在装配边界由 [`super::bridge::HostKernel`] 按精度下钻调用，不暴露给 nn / engine / graph。

use super::host::{
    arity, binary, embedding, embedding_grad, gelu, gelu_grad, layer_norm, layer_norm_grad, matmul,
    matmul_grad_a, matmul_grad_b, read_ids, read_view, reduce_to, rms_norm, rms_norm_grad, silu,
    silu_grad, softmax, softmax_grad, unary, write_view, HostScalar, Slice,
};
use crate::dtype::DType;
use crate::exec::ExecutionContext;
use crate::prof::operator::{Adjoint, OpKind};
use crate::std::error::{FrameError, Result};
use crate::storage::Storage;
use crate::tensor::TensorView;

/// 参考内核私有契约：同一算子族在不同后端 / 精度下各实现一份。
pub(crate) trait ReferenceKernel: Send + Sync {
    /// 算子族（与内置算子对齐，供选核与回退匹配）。
    fn kind(&self) -> OpKind;

    /// 内核唯一名：默认 `reference_<族名>`；需要独立标签时覆写。
    fn name(&self) -> String {
        format!("reference_{}", self.kind().as_str())
    }

    /// 单态执行：精度已在装配适配器下钻到具体标量类型。
    fn run_typed<E: HostScalar>(
        &self,
        inputs: &[TensorView],
        ctx: &dyn ExecutionContext,
    ) -> Result<Vec<TensorView>>;

    /// 本算子族的局部 adjoint；纯推理 / 无反传需求的算子默认 `None`。
    fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
        None
    }
}

pub(crate) struct RefMatmul;

impl ReferenceKernel for RefMatmul {
    fn kind(&self) -> OpKind {
        OpKind::Matmul
    }

    fn run_typed<E: HostScalar>(
        &self,
        inputs: &[TensorView],
        ctx: &dyn ExecutionContext,
    ) -> Result<Vec<TensorView>> {
        let [a, b] = inputs else {
            return Err(arity("matmul", 2, inputs.len()));
        };
        let a = read_view::<E>(a)?;
        let b = read_view::<E>(b)?;
        let out = matmul(&a, &b)?;
        let dims = vec![a.dims[0], b.dims[1]];
        Ok(vec![write_view(&dims, &out, ctx.device())?])
    }

    fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
        Some(Box::new(MatmulAdjoint))
    }
}

/// 矩阵乘反向：`C=A·B`，`grad_A = gout·Bᵀ`，`grad_B = Aᵀ·gout`。
pub(crate) struct MatmulAdjoint;

impl Adjoint for MatmulAdjoint {
    fn name(&self) -> &str {
        "matmul"
    }

    fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
        let gout = grad_out
            .first()
            .ok_or_else(|| arity("matmul adjoint", 1, 0))?;
        let [a, b] = saved else {
            return Err(arity("matmul adjoint saved", 2, saved.len()));
        };
        let (grad_a, grad_b) = match gout.dtype() {
            DType::F32 => matmul_grad_typed::<f32>(gout, a, b)?,
            DType::F64 => matmul_grad_typed::<f64>(gout, a, b)?,
            other => return Err(FrameError::UnsupportedDtype(other.as_str())),
        };
        Ok(vec![grad_a, grad_b])
    }
}

fn matmul_grad_typed<E: HostScalar>(
    gout: &TensorView,
    a: &TensorView,
    b: &TensorView,
) -> Result<(TensorView, TensorView)> {
    let g = read_view::<E>(gout)?;
    let av = read_view::<E>(a)?;
    let bv = read_view::<E>(b)?;
    let (da, ga) = matmul_grad_a(&g, &bv)?;
    let (db, gb) = matmul_grad_b(&av, &g)?;
    Ok((
        write_view(&da, &ga, gout.device())?,
        write_view(&db, &gb, gout.device())?,
    ))
}

pub(crate) struct RefAdd;

impl ReferenceKernel for RefAdd {
    fn kind(&self) -> OpKind {
        OpKind::Add
    }

    fn run_typed<E: HostScalar>(
        &self,
        inputs: &[TensorView],
        ctx: &dyn ExecutionContext,
    ) -> Result<Vec<TensorView>> {
        let [x, y] = inputs else {
            return Err(arity("add", 2, inputs.len()));
        };
        let a = read_view::<E>(x)?;
        let b = read_view::<E>(y)?;
        let out = binary(&a, &b, |l, r| l + r)?;
        Ok(vec![write_view(&out.dims, &out.elems, ctx.device())?])
    }

    fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
        Some(Box::new(AddAdjoint))
    }
}

pub(crate) struct RefMul;

impl ReferenceKernel for RefMul {
    fn kind(&self) -> OpKind {
        OpKind::Mul
    }

    fn run_typed<E: HostScalar>(
        &self,
        inputs: &[TensorView],
        ctx: &dyn ExecutionContext,
    ) -> Result<Vec<TensorView>> {
        let [x, y] = inputs else {
            return Err(arity("mul", 2, inputs.len()));
        };
        let a = read_view::<E>(x)?;
        let b = read_view::<E>(y)?;
        let out = binary(&a, &b, |l, r| l * r)?;
        Ok(vec![write_view(&out.dims, &out.elems, ctx.device())?])
    }

    fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
        Some(Box::new(MulAdjoint))
    }
}

pub(crate) struct RefSub;

impl ReferenceKernel for RefSub {
    fn kind(&self) -> OpKind {
        OpKind::Sub
    }

    fn run_typed<E: HostScalar>(
        &self,
        inputs: &[TensorView],
        ctx: &dyn ExecutionContext,
    ) -> Result<Vec<TensorView>> {
        let [x, y] = inputs else {
            return Err(arity("sub", 2, inputs.len()));
        };
        let a = read_view::<E>(x)?;
        let b = read_view::<E>(y)?;
        let out = binary(&a, &b, |l, r| l - r)?;
        Ok(vec![write_view(&out.dims, &out.elems, ctx.device())?])
    }
}

pub(crate) struct RefScale;

impl ReferenceKernel for RefScale {
    fn kind(&self) -> OpKind {
        OpKind::Scale
    }

    fn run_typed<E: HostScalar>(
        &self,
        inputs: &[TensorView],
        ctx: &dyn ExecutionContext,
    ) -> Result<Vec<TensorView>> {
        let [x, scalar] = inputs else {
            return Err(arity("scale", 2, inputs.len()));
        };
        let a = read_view::<E>(x)?;
        let s = read_view::<E>(scalar)?;
        let out = binary(&a, &s, |l, r| l * r)?;
        Ok(vec![write_view(&out.dims, &out.elems, ctx.device())?])
    }
}

pub(crate) struct RefSqrt;

impl ReferenceKernel for RefSqrt {
    fn kind(&self) -> OpKind {
        OpKind::Sqrt
    }

    fn run_typed<E: HostScalar>(
        &self,
        inputs: &[TensorView],
        ctx: &dyn ExecutionContext,
    ) -> Result<Vec<TensorView>> {
        let [x] = inputs else {
            return Err(arity("sqrt", 1, inputs.len()));
        };
        let a = read_view::<E>(x)?;
        let out = unary(&a, |v| v.sqrt());
        Ok(vec![write_view(&a.dims, &out.elems, ctx.device())?])
    }
}

pub(crate) struct RefMaximum;

impl ReferenceKernel for RefMaximum {
    fn kind(&self) -> OpKind {
        OpKind::Maximum
    }

    fn run_typed<E: HostScalar>(
        &self,
        inputs: &[TensorView],
        ctx: &dyn ExecutionContext,
    ) -> Result<Vec<TensorView>> {
        let [x, y] = inputs else {
            return Err(arity("maximum", 2, inputs.len()));
        };
        let a = read_view::<E>(x)?;
        let b = read_view::<E>(y)?;
        let out = binary(&a, &b, |l, r| if l > r { l } else { r })?;
        Ok(vec![write_view(&out.dims, &out.elems, ctx.device())?])
    }
}

pub(crate) struct RefRecip;

impl ReferenceKernel for RefRecip {
    fn kind(&self) -> OpKind {
        OpKind::Recip
    }

    fn run_typed<E: HostScalar>(
        &self,
        inputs: &[TensorView],
        ctx: &dyn ExecutionContext,
    ) -> Result<Vec<TensorView>> {
        let [x] = inputs else {
            return Err(arity("recip", 1, inputs.len()));
        };
        let a = read_view::<E>(x)?;
        let out = unary(&a, |v| E::one() / v);
        Ok(vec![write_view(&a.dims, &out.elems, ctx.device())?])
    }
}

/// Add 反向：两输入梯度均为上游梯度；广播维按分量求和归约到输入形状。
pub(crate) struct AddAdjoint;

impl Adjoint for AddAdjoint {
    fn name(&self) -> &str {
        "add"
    }

    fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
        let gout = grad_out.first().ok_or_else(|| arity("add adjoint", 1, 0))?;
        let [a, b] = saved else {
            return Err(arity("add adjoint saved", 2, saved.len()));
        };
        let grad_a = reduce_grad(gout, a)?;
        let grad_b = reduce_grad(gout, b)?;
        Ok(vec![grad_a, grad_b])
    }
}

/// 把上游梯度归约到目标输入形状；精度边界与前向参考内核一致。
fn reduce_grad(gout: &TensorView, target: &TensorView) -> Result<TensorView> {
    match gout.dtype() {
        DType::F32 => reduce_grad_typed::<f32>(gout, target),
        DType::F64 => reduce_grad_typed::<f64>(gout, target),
        _ => Err(FrameError::UnsupportedDtype(gout.dtype().as_str())),
    }
}

fn reduce_grad_typed<E: HostScalar>(gout: &TensorView, target: &TensorView) -> Result<TensorView> {
    let g = read_view::<E>(gout)?;
    let t = read_view::<E>(target)?;
    let reduced = reduce_to(&g, &t.dims)?;
    write_view(&reduced.dims, &reduced.elems, gout.device())
}

/// Mul 反向：`z = x·y`，`∂L/∂x = ∂L/∂z·y`，`∂L/∂y = ∂L/∂z·x`；广播维归约到输入形状。
pub(crate) struct MulAdjoint;

impl Adjoint for MulAdjoint {
    fn name(&self) -> &str {
        "mul"
    }

    fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
        let gout = grad_out.first().ok_or_else(|| arity("mul adjoint", 1, 0))?;
        let [x, y] = saved else {
            return Err(arity("mul adjoint saved", 2, saved.len()));
        };
        let grad_x = mul_grad_broadcast(gout, y, x)?;
        let grad_y = mul_grad_broadcast(gout, x, y)?;
        Ok(vec![grad_x, grad_y])
    }
}

/// `gout · other` 后归约到 `target` 形状；精度边界与前向参考内核一致。
fn mul_grad_broadcast(
    gout: &TensorView,
    other: &TensorView,
    target: &TensorView,
) -> Result<TensorView> {
    match gout.dtype() {
        DType::F32 => mul_grad_broadcast_typed::<f32>(gout, other, target),
        DType::F64 => mul_grad_broadcast_typed::<f64>(gout, other, target),
        _ => Err(FrameError::UnsupportedDtype(gout.dtype().as_str())),
    }
}

fn mul_grad_broadcast_typed<E: HostScalar>(
    gout: &TensorView,
    other: &TensorView,
    target: &TensorView,
) -> Result<TensorView> {
    let g = read_view::<E>(gout)?;
    let o = read_view::<E>(other)?;
    let t = read_view::<E>(target)?;
    let prod = binary(&g, &o, |l, r| l * r)?;
    let reduced = reduce_to(&prod, &t.dims)?;
    write_view(&reduced.dims, &reduced.elems, gout.device())
}

pub(crate) struct RefSilu;

impl ReferenceKernel for RefSilu {
    fn kind(&self) -> OpKind {
        OpKind::Silu
    }

    fn run_typed<E: HostScalar>(
        &self,
        inputs: &[TensorView],
        ctx: &dyn ExecutionContext,
    ) -> Result<Vec<TensorView>> {
        let [x] = inputs else {
            return Err(arity("silu", 1, inputs.len()));
        };
        let a = read_view::<E>(x)?;
        let out = silu(&a);
        Ok(vec![write_view(&a.dims, &out, ctx.device())?])
    }

    fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
        Some(Box::new(SiluAdjoint))
    }
}

/// SiLU 反向：`grad_x = grad_out · σ(x)·(1 + x·(1 − σ(x)))`，saved 为前向输入 `x`。
pub(crate) struct SiluAdjoint;

impl Adjoint for SiluAdjoint {
    fn name(&self) -> &str {
        "silu"
    }

    fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
        let gout = grad_out
            .first()
            .ok_or_else(|| arity("silu adjoint", 1, 0))?;
        let [x] = saved else {
            return Err(arity("silu adjoint saved", 1, saved.len()));
        };
        let grad_x = silu_backward_grad(gout, x)?;
        Ok(vec![grad_x])
    }
}

/// `gout · silu'(x)` 元素级梯度；精度边界与前向参考内核一致。
fn silu_backward_grad(gout: &TensorView, x: &TensorView) -> Result<TensorView> {
    match gout.dtype() {
        DType::F32 => silu_backward_grad_typed::<f32>(gout, x),
        DType::F64 => silu_backward_grad_typed::<f64>(gout, x),
        _ => Err(FrameError::UnsupportedDtype(gout.dtype().as_str())),
    }
}

fn silu_backward_grad_typed<E: HostScalar>(
    gout: &TensorView,
    x: &TensorView,
) -> Result<TensorView> {
    let g = read_view::<E>(gout)?;
    let a = read_view::<E>(x)?;
    let out = silu_grad(&a, &g);
    write_view(&a.dims, &out, gout.device())
}

pub(crate) struct RefRmsNorm;

impl ReferenceKernel for RefRmsNorm {
    fn kind(&self) -> OpKind {
        OpKind::RmsNorm
    }

    fn run_typed<E: HostScalar>(
        &self,
        inputs: &[TensorView],
        ctx: &dyn ExecutionContext,
    ) -> Result<Vec<TensorView>> {
        let [x, weight] = inputs else {
            return Err(arity("rms_norm", 2, inputs.len()));
        };
        let a = read_view::<E>(x)?;
        let w = read_view::<E>(weight)?;
        let eps = E::from_f64(1e-5);
        let out = rms_norm(&a, &w, eps)?;
        Ok(vec![write_view(&a.dims, &out, ctx.device())?])
    }

    fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
        Some(Box::new(RmsNormAdjoint))
    }
}

/// RMSNorm 反向：`grad_x` 回映到输入，`grad_w` 按列累加。
pub(crate) struct RmsNormAdjoint;

impl Adjoint for RmsNormAdjoint {
    fn name(&self) -> &str {
        "rms_norm"
    }

    fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
        let gout = grad_out
            .first()
            .ok_or_else(|| arity("rms_norm adjoint", 1, 0))?;
        let [x, w] = saved else {
            return Err(arity("rms_norm adjoint saved", 2, saved.len()));
        };
        let (grad_x, grad_w) = match gout.dtype() {
            DType::F32 => norm_grad_typed::<f32, _>(gout, x, w, rms_norm_grad)?,
            DType::F64 => norm_grad_typed::<f64, _>(gout, x, w, rms_norm_grad)?,
            other => return Err(FrameError::UnsupportedDtype(other.as_str())),
        };
        Ok(vec![grad_x, grad_w])
    }
}

/// 归一化族两输入反传通用下钻：`f(x, w, gout, eps) → (grad_x, grad_w)`。
fn norm_grad_typed<E: HostScalar, F>(
    gout: &TensorView,
    x: &TensorView,
    w: &TensorView,
    f: F,
) -> Result<(TensorView, TensorView)>
where
    F: FnOnce(&Slice<E>, &Slice<E>, &Slice<E>, E) -> Result<(Vec<E>, Vec<E>)>,
{
    let g = read_view::<E>(gout)?;
    let xv = read_view::<E>(x)?;
    let wv = read_view::<E>(w)?;
    let eps = E::from_f64(1e-5);
    let (gx, gw) = f(&xv, &wv, &g, eps)?;
    Ok((
        write_view(&xv.dims, &gx, gout.device())?,
        write_view(&wv.dims, &gw, gout.device())?,
    ))
}

pub(crate) struct RefEmbedding;

impl ReferenceKernel for RefEmbedding {
    fn kind(&self) -> OpKind {
        OpKind::Embedding
    }

    fn run_typed<E: HostScalar>(
        &self,
        inputs: &[TensorView],
        ctx: &dyn ExecutionContext,
    ) -> Result<Vec<TensorView>> {
        let [ids, weight] = inputs else {
            return Err(arity("embedding", 2, inputs.len()));
        };
        let index = read_ids(ids)?;
        let w = read_view::<E>(weight)?;
        let (dims, out) = embedding(&index, &w)?;
        Ok(vec![write_view(&dims, &out, ctx.device())?])
    }

    fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
        Some(Box::new(EmbeddingAdjoint))
    }
}

/// Embedding 反向：权重行按引用累加梯度；索引不可微，占位零梯度保持槽位对齐。
pub(crate) struct EmbeddingAdjoint;

impl Adjoint for EmbeddingAdjoint {
    fn name(&self) -> &str {
        "embedding"
    }

    fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
        let gout = grad_out
            .first()
            .ok_or_else(|| arity("embedding adjoint", 1, 0))?;
        let [ids, weight] = saved else {
            return Err(arity("embedding adjoint saved", 2, saved.len()));
        };
        let grad_w = match gout.dtype() {
            DType::F32 => embed_grad_typed::<f32>(gout, ids, weight)?,
            DType::F64 => embed_grad_typed::<f64>(gout, ids, weight)?,
            other => return Err(FrameError::UnsupportedDtype(other.as_str())),
        };
        let ids_grad = zero_like(ids)?;
        Ok(vec![ids_grad, grad_w])
    }
}

fn embed_grad_typed<E: HostScalar>(
    gout: &TensorView,
    ids: &TensorView,
    weight: &TensorView,
) -> Result<TensorView> {
    let index = read_ids(ids)?;
    let g = read_view::<E>(gout)?;
    let wv = read_view::<E>(weight)?;
    let vocab = wv.dims[0];
    let d = wv.dims[1];
    let gw = embedding_grad(&index, &g, vocab, d);
    write_view(&wv.dims, &gw, gout.device())
}

/// 构造与视图同形的零梯度占位（不可微输入槽位对齐用）。
fn zero_like(view: &TensorView) -> Result<TensorView> {
    let numel = view.numel_checked()?;
    let bytes = vec![0u8; numel * 4];
    let storage = Storage::from_host(bytes, DType::F32, view.device());
    TensorView::contiguous(storage, view.shape().clone())
}

pub(crate) struct RefLayerNorm;

impl ReferenceKernel for RefLayerNorm {
    fn kind(&self) -> OpKind {
        OpKind::LayerNorm
    }

    fn run_typed<E: HostScalar>(
        &self,
        inputs: &[TensorView],
        ctx: &dyn ExecutionContext,
    ) -> Result<Vec<TensorView>> {
        let [x, weight] = inputs else {
            return Err(arity("layer_norm", 2, inputs.len()));
        };
        let a = read_view::<E>(x)?;
        let w = read_view::<E>(weight)?;
        let eps = E::from_f64(1e-5);
        let out = layer_norm(&a, &w, eps)?;
        Ok(vec![write_view(&a.dims, &out, ctx.device())?])
    }

    fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
        Some(Box::new(LayerNormAdjoint))
    }
}

/// LayerNorm 反向：`grad_x` 回映到输入，`grad_w` 按列累加。
pub(crate) struct LayerNormAdjoint;

impl Adjoint for LayerNormAdjoint {
    fn name(&self) -> &str {
        "layer_norm"
    }

    fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
        let gout = grad_out
            .first()
            .ok_or_else(|| arity("layer_norm adjoint", 1, 0))?;
        let [x, w] = saved else {
            return Err(arity("layer_norm adjoint saved", 2, saved.len()));
        };
        let (grad_x, grad_w) = match gout.dtype() {
            DType::F32 => norm_grad_typed::<f32, _>(gout, x, w, layer_norm_grad)?,
            DType::F64 => norm_grad_typed::<f64, _>(gout, x, w, layer_norm_grad)?,
            other => return Err(FrameError::UnsupportedDtype(other.as_str())),
        };
        Ok(vec![grad_x, grad_w])
    }
}

pub(crate) struct RefSoftmax;

impl ReferenceKernel for RefSoftmax {
    fn kind(&self) -> OpKind {
        OpKind::Softmax
    }

    fn run_typed<E: HostScalar>(
        &self,
        inputs: &[TensorView],
        ctx: &dyn ExecutionContext,
    ) -> Result<Vec<TensorView>> {
        let [x] = inputs else {
            return Err(arity("softmax", 1, inputs.len()));
        };
        let a = read_view::<E>(x)?;
        let out = softmax(&a)?;
        Ok(vec![write_view(&a.dims, &out, ctx.device())?])
    }

    fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
        Some(Box::new(SoftmaxAdjoint))
    }
}

/// Softmax 反向：`grad_x = y ⊙ (gout − Σ(y⊙gout))`，saved 为前向输出 `y`。
pub(crate) struct SoftmaxAdjoint;

impl Adjoint for SoftmaxAdjoint {
    fn name(&self) -> &str {
        "softmax"
    }

    fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
        let gout = grad_out
            .first()
            .ok_or_else(|| arity("softmax adjoint", 1, 0))?;
        let [y] = saved else {
            return Err(arity("softmax adjoint saved", 1, saved.len()));
        };
        let grad_x = match gout.dtype() {
            DType::F32 => softmax_grad_typed::<f32>(gout, y)?,
            DType::F64 => softmax_grad_typed::<f64>(gout, y)?,
            other => return Err(FrameError::UnsupportedDtype(other.as_str())),
        };
        Ok(vec![grad_x])
    }
}

fn softmax_grad_typed<E: HostScalar>(gout: &TensorView, y: &TensorView) -> Result<TensorView> {
    let g = read_view::<E>(gout)?;
    let yv = read_view::<E>(y)?;
    let out = softmax_grad(&yv, &g)?;
    write_view(&yv.dims, &out, gout.device())
}

pub(crate) struct RefGelu;

impl ReferenceKernel for RefGelu {
    fn kind(&self) -> OpKind {
        OpKind::Gelu
    }

    fn run_typed<E: HostScalar>(
        &self,
        inputs: &[TensorView],
        ctx: &dyn ExecutionContext,
    ) -> Result<Vec<TensorView>> {
        let [x] = inputs else {
            return Err(arity("gelu", 1, inputs.len()));
        };
        let a = read_view::<E>(x)?;
        let out = gelu(&a);
        Ok(vec![write_view(&a.dims, &out, ctx.device())?])
    }

    fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
        Some(Box::new(GeluAdjoint))
    }
}

/// GELU 反向：`grad_x = grad_out · (0.5(1+erf(x/√2)) + x·e^{−x²/2}/√(2π))`，saved 为前向输入 `x`。
pub(crate) struct GeluAdjoint;

impl Adjoint for GeluAdjoint {
    fn name(&self) -> &str {
        "gelu"
    }

    fn apply(&self, grad_out: &[TensorView], saved: &[TensorView]) -> Result<Vec<TensorView>> {
        let gout = grad_out
            .first()
            .ok_or_else(|| arity("gelu adjoint", 1, 0))?;
        let [x] = saved else {
            return Err(arity("gelu adjoint saved", 1, saved.len()));
        };
        let grad_x = gelu_backward_grad(gout, x)?;
        Ok(vec![grad_x])
    }
}

/// `gout · gelu'(x)` 元素级梯度；精度边界与前向参考内核一致。
fn gelu_backward_grad(gout: &TensorView, x: &TensorView) -> Result<TensorView> {
    match gout.dtype() {
        DType::F32 => gelu_backward_grad_typed::<f32>(gout, x),
        DType::F64 => gelu_backward_grad_typed::<f64>(gout, x),
        _ => Err(FrameError::UnsupportedDtype(gout.dtype().as_str())),
    }
}

fn gelu_backward_grad_typed<E: HostScalar>(
    gout: &TensorView,
    x: &TensorView,
) -> Result<TensorView> {
    let g = read_view::<E>(gout)?;
    let a = read_view::<E>(x)?;
    let out = gelu_grad(&a, &g);
    write_view(&a.dims, &out, gout.device())
}
