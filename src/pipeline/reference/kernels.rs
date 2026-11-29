//! 参考内核私有契约与各族主机 oracle 实现（matmul / add / mul / silu / rms_norm / embedding）。
//!
//! 上层调度只经擦除态 [`crate::pipeline::dispatch::Kernel`] 持有本类型；本 trait 的单态方法
//! 在装配边界由 [`super::bridge::HostKernel`] 按精度下钻调用，不暴露给 nn / engine / graph。

use super::host::{
    arity, binary, embedding, gelu, gelu_grad, layer_norm, matmul, read_ids, read_view, rms_norm,
    silu, silu_grad, softmax, write_view, HostScalar,
};
use crate::dtype::DType;
use crate::exec::ExecutionContext;
use crate::prof::operator::{Adjoint, OpKind};
use crate::std::error::{FrameError, Result};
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

/// Add 反向：同形逐元素相加，梯度对两输入直通；广播维归约留 P2。
pub(crate) struct AddAdjoint;

impl Adjoint for AddAdjoint {
    fn name(&self) -> &str {
        "add"
    }

    fn apply(&self, grad_out: &[TensorView], _saved: &[TensorView]) -> Result<Vec<TensorView>> {
        let g = grad_out
            .first()
            .ok_or_else(|| arity("add adjoint", 1, 0))?
            .clone();
        Ok(vec![g.clone(), g])
    }
}

/// Mul 反向：`z = x·y`，`∂L/∂x = ∂L/∂z·y`，`∂L/∂y = ∂L/∂z·x`。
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
        let grad_x = mul_grad(gout, y)?;
        let grad_y = mul_grad(gout, x)?;
        Ok(vec![grad_x, grad_y])
    }
}

/// `gout · other` 元素级梯度；精度边界与前向参考内核一致。
fn mul_grad(gout: &TensorView, other: &TensorView) -> Result<TensorView> {
    match gout.dtype() {
        DType::F32 => mul_grad_typed::<f32>(gout, other),
        DType::F64 => mul_grad_typed::<f64>(gout, other),
        _ => Err(FrameError::UnsupportedDtype(gout.dtype().as_str())),
    }
}

fn mul_grad_typed<E: HostScalar>(gout: &TensorView, other: &TensorView) -> Result<TensorView> {
    let g = read_view::<E>(gout)?;
    let o = read_view::<E>(other)?;
    let out = binary(&g, &o, |l, r| l * r)?;
    write_view(&out.dims, &out.elems, gout.device())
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
