//! 主机参考后端：朴素 CPU 参考内核，作为跨后端对拍的数值基准（oracle）。
//!
//! 分层口径：
//! - [`ReferenceKernel`]：参考内核私有契约，按算子族实现；数学在主机标量边界上单态化。
//! - [`HostKernel`]：装配桥，把单态参考内核接到擦除态 [`Kernel`] 注册表；上层调度只见
//!   [`Kernel`](crate::pipeline::dispatch::Kernel) 抽象，不接触主机字节 / 标量细节。
//! - 不同后端、不同精度的同一算子实现同一套 [`Operator`](crate::pipeline::dispatch::Operator)
//!   契约；参考档在策略链中作为回退基准，硬件 / 库内核同键优先。
//!
//! 范围：当前覆盖线性层 / 逐元素 / 激活 / 归一化 / 查表族的 F32、F64 主机路径；窄化精度、
//! 量化打包类型与设备侧存储在此边界显式拒绝，不静默降级。

use crate::config::KernelStrategy;
use crate::device::DeviceId;
use crate::dtype::DType;
use crate::exec::ExecutionContext;
use crate::pipeline::dispatch::{Dispatcher, Kernel, OpKey, Operator};
use crate::prof::operator::{Adjoint, OpDef, OpKind};
use crate::std::error::{FrameError, Result};
use crate::std::scalar::Float;
use crate::std::shape::{MemoryLayout, Shape};
use crate::storage::Storage;
use crate::tensor::TensorView;
use std::sync::Arc;

// ── 主机标量编解码边界 ──────────────────────────────────────────────

/// 主机可逐元素持有的标量能力：在 [`Float`] 数值边界上叠加小端编解码。
///
/// 参考内核按精度在此 trait 上单态化；新增原生精度只需补一行编解码实现，数学 helper
/// 与内核接线不重复写第二份。
trait HostScalar: Float {
    /// 对应运行时精度（与 `Scalar::DTYPE` 对齐）。
    const HOST_DTYPE: DType;

    /// 单元素字节数。
    fn scalar_bytes() -> usize;

    /// 从小端字节块按元素偏移解码；越界 / 宽度不符返回格式错误。
    fn decode(bytes: &[u8], elem_at: usize) -> Result<Self>;

    /// 以小端序追加到输出字节块。
    fn encode(self, out: &mut Vec<u8>);
}

/// 取元素 `elem_at` 对应的 `N` 字节小端块；越界返回格式错误，不在切片上 `unwrap`。
fn le_bytes<const N: usize>(bytes: &[u8], elem_at: usize) -> Result<[u8; N]> {
    let start = elem_at
        .checked_mul(N)
        .ok_or_else(|| FrameError::InvalidState("element offset overflow".into()))?;
    let end = start
        .checked_add(N)
        .ok_or_else(|| FrameError::InvalidState("element offset overflow".into()))?;
    bytes
        .get(start..end)
        .ok_or_else(|| FrameError::Format("host bytes truncated".into()))?
        .try_into()
        .map_err(|_| FrameError::Format("host bytes width mismatch".into()))
}

impl HostScalar for f32 {
    const HOST_DTYPE: DType = DType::F32;

    fn scalar_bytes() -> usize {
        4
    }

    fn decode(bytes: &[u8], elem_at: usize) -> Result<Self> {
        Ok(f32::from_le_bytes(le_bytes::<4>(bytes, elem_at)?))
    }

    fn encode(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

impl HostScalar for f64 {
    const HOST_DTYPE: DType = DType::F64;

    fn scalar_bytes() -> usize {
        8
    }

    fn decode(bytes: &[u8], elem_at: usize) -> Result<Self> {
        Ok(f64::from_le_bytes(le_bytes::<8>(bytes, elem_at)?))
    }

    fn encode(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

// ── 物化视图与索引 helper ────────────────────────────────────────────

/// 行主序物化向量：参考内核把视图展开成连续元素序列，计算后再编码回视图。
struct Slice<E> {
    dims: Vec<usize>,
    elems: Vec<E>,
}

impl<E> Slice<E> {
    fn numel(&self) -> usize {
        self.elems.len()
    }

    fn at(&self, coord: &[usize]) -> &E {
        &self.elems[row_major_index(&self.dims, coord)]
    }
}

/// 坐标 → 行主序扁平下标。
fn row_major_index(dims: &[usize], coord: &[usize]) -> usize {
    let mut flat = 0;
    let mut stride = 1;
    for (d, c) in dims.iter().zip(coord).rev() {
        flat += c * stride;
        stride *= d;
    }
    flat
}

/// 扁平下标 → 行主序坐标。
fn unroll(dims: &[usize], flat: usize) -> Vec<usize> {
    let mut coord = vec![0usize; dims.len()];
    let mut rest = flat;
    for (i, d) in dims.iter().enumerate().rev() {
        coord[i] = rest % d;
        rest /= d;
    }
    coord
}

/// 从视图解码为物化向量；尊重步长与元素偏移。设备侧不透明存储在此显式拒绝。
fn read_view<E: HostScalar>(view: &TensorView) -> Result<Slice<E>> {
    let bytes = view.storage().host_bytes().ok_or_else(|| {
        FrameError::InvalidState("reference kernel cannot read foreign (device) storage".into())
    })?;
    let numel = view.numel_checked()?;
    let dims = view.shape().dims().to_vec();
    let strides = view.strides();
    let offset = view.elem_offset();
    let mut elems = Vec::with_capacity(numel);
    for flat in 0..numel {
        let coord = unroll(&dims, flat);
        let elem_at = offset
            .checked_add(strides.offset_checked(&coord)?)
            .ok_or_else(|| FrameError::InvalidState("element offset overflow".into()))?;
        elems.push(E::decode(bytes, elem_at)?);
    }
    Ok(Slice { dims, elems })
}

/// 物化向量编码为连续行主序视图，归属给定设备。
fn write_view<E: HostScalar>(dims: &[usize], elems: &[E], device: DeviceId) -> Result<TensorView> {
    let mut bytes = Vec::with_capacity(elems.len() * E::scalar_bytes());
    for e in elems {
        e.encode(&mut bytes);
    }
    let storage = Storage::from_host(bytes, E::HOST_DTYPE, device);
    TensorView::contiguous(storage, Shape::new(dims))
}

fn mismatch(expected: &[usize], actual: &[usize]) -> FrameError {
    FrameError::ShapeMismatch {
        expected: Shape::new(expected),
        actual: Shape::new(actual),
    }
}

fn arity(op: &str, expected: usize, actual: usize) -> FrameError {
    FrameError::InvalidState(format!("{op}: expected {expected} inputs, got {actual}"))
}

// ── 通用数学 helper（泛型标量，与后端 / 精度无关）────────────────────

/// 二维矩阵乘 `[M, K] × [K, N] → [M, N]`（行主序）。
fn matmul<E: HostScalar>(a: &Slice<E>, b: &Slice<E>) -> Result<Vec<E>> {
    if a.dims.len() != 2 || b.dims.len() != 2 {
        return Err(mismatch(&[2, 2], &[a.dims.len(), b.dims.len()]));
    }
    let (m, k) = (a.dims[0], a.dims[1]);
    let (k2, n) = (b.dims[0], b.dims[1]);
    if k != k2 {
        return Err(mismatch(&[k, n], &[k2, n]));
    }
    let zero = E::zero();
    let mut out = vec![zero; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = zero;
            for p in 0..k {
                acc = acc + *a.at(&[i, p]) * *b.at(&[p, j]);
            }
            out[i * n + j] = acc;
        }
    }
    Ok(out)
}

/// 广播二元逐元素：尾部维度对齐，维度为 1 的一侧广播到另一侧。
fn binary<E: HostScalar>(a: &Slice<E>, b: &Slice<E>, op: fn(E, E) -> E) -> Result<Slice<E>> {
    let out_dims = broadcast_dims(&a.dims, &b.dims)?;
    let out_numel = out_dims.iter().product();
    let mut out = Vec::with_capacity(out_numel);
    for flat in 0..out_numel {
        let coord = unroll(&out_dims, flat);
        let x = index_broadcast(a, &coord)?;
        let y = index_broadcast(b, &coord)?;
        out.push(op(x, y));
    }
    Ok(Slice {
        dims: out_dims,
        elems: out,
    })
}

fn broadcast_dims(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut dims = vec![0usize; rank];
    for (slot, dim) in dims.iter_mut().enumerate() {
        let da = a.get(slot + rank - a.len()).copied().unwrap_or(1);
        let db = b.get(slot + rank - b.len()).copied().unwrap_or(1);
        *dim = match (da, db) {
            (1, other) | (other, 1) => other,
            (same, other) if same == other => same,
            _ => return Err(mismatch(a, b)),
        };
    }
    Ok(dims)
}

fn index_broadcast<E: Copy>(s: &Slice<E>, out_coord: &[usize]) -> Result<E> {
    let offset = out_coord.len() - s.dims.len();
    let coord: Vec<usize> = (0..s.dims.len())
        .map(|i| {
            if s.dims[i] == 1 {
                0
            } else {
                out_coord[offset + i]
            }
        })
        .collect();
    s.elems
        .get(row_major_index(&s.dims, &coord))
        .copied()
        .ok_or_else(|| FrameError::InvalidState("broadcast index out of range".into()))
}

/// SiLU：`x · sigmoid(x)`。
fn silu<E: HostScalar>(x: &Slice<E>) -> Vec<E> {
    let one = E::one();
    x.elems.iter().map(|&v| v / (one + (-v).exp())).collect()
}

/// RMS 归一化：`y = x / sqrt(mean(x²) + ε) · w`，按最后一维归约。
fn rms_norm<E: HostScalar>(x: &Slice<E>, weight: &Slice<E>, eps: E) -> Result<Vec<E>> {
    if x.dims.is_empty() {
        return Err(mismatch(&[1], &[]));
    }
    let last = x.dims.len() - 1;
    let d = x.dims[last];
    if weight.dims.len() != 1 || weight.dims[0] != d {
        return Err(mismatch(&[d], &weight.dims));
    }
    let rows = x.numel() / d;
    let mut out = Vec::with_capacity(x.numel());
    let d_inv = E::one() / E::from_f64(d as f64);
    for row in 0..rows {
        let mut mean_sq = E::zero();
        let chunk = &x.elems[row * d..(row + 1) * d];
        for v in chunk {
            mean_sq = mean_sq + *v * *v;
        }
        let rms = (mean_sq * d_inv + eps).sqrt();
        for (j, v) in chunk.iter().enumerate() {
            out.push(*v / rms * weight.elems[j]);
        }
    }
    Ok(out)
}

/// 查表：`ids`（I32 行号）索引权重 `[V, D]`，输出 `[L, D]`。
fn embedding<E: HostScalar>(ids: &[usize], weight: &Slice<E>) -> Result<(Vec<usize>, Vec<E>)> {
    if weight.dims.len() != 2 {
        return Err(mismatch(&[2, 2], &[weight.dims.len(), 0]));
    }
    let (vocab, d) = (weight.dims[0], weight.dims[1]);
    let mut out = Vec::with_capacity(ids.len() * d);
    for &id in ids {
        if id >= vocab {
            return Err(FrameError::InvalidState(format!(
                "embedding id {id} out of range (vocab {vocab})"
            )));
        }
        out.extend_from_slice(&weight.elems[id * d..(id + 1) * d]);
    }
    Ok((vec![ids.len(), d], out))
}

/// 读取 I32 索引视图；精度不符返回不支持精度错误。
fn read_ids(view: &TensorView) -> Result<Vec<usize>> {
    if view.dtype() != DType::I32 {
        return Err(FrameError::UnsupportedDtype(view.dtype().as_str()));
    }
    let bytes = view.storage().host_bytes().ok_or_else(|| {
        FrameError::InvalidState("reference kernel cannot read foreign (device) storage".into())
    })?;
    let numel = view.numel_checked()?;
    let strides = view.strides();
    let offset = view.elem_offset();
    let mut ids = Vec::with_capacity(numel);
    for flat in 0..numel {
        let coord = unroll(view.shape().dims(), flat);
        let elem_at = offset
            .checked_add(strides.offset_checked(&coord)?)
            .ok_or_else(|| FrameError::InvalidState("element offset overflow".into()))?;
        let raw = i32::from_le_bytes(le_bytes::<4>(bytes, elem_at)?);
        ids.push(
            usize::try_from(raw)
                .map_err(|_| FrameError::InvalidState(format!("embedding id {raw} is negative")))?,
        );
    }
    Ok(ids)
}

// ── 参考内核契约与装配桥 ────────────────────────────────────────────

/// 参考内核私有契约：同一算子族在不同后端 / 精度下各实现一份。
///
/// 上层调度只经擦除态 [`Kernel`] 持有本类型；本 trait 的单态方法在装配边界由 [`HostKernel`]
/// 按精度下钻调用，不暴露给 nn / engine / graph 等上层。
trait ReferenceKernel: Send + Sync {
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

/// 装配桥：把单态 [`ReferenceKernel`] 接到擦除态 [`Kernel`] 注册表。
///
/// 泛型参数 `H` 在内核构造期单态化；`dyn Kernel` vtable 只见 `Operator::forward` 擦除签名，
/// 主机字节与标量类型不泄漏到上层。
struct HostKernel<H: ReferenceKernel> {
    op: H,
    def: OpDef,
    key: OpKey,
}

impl<H: ReferenceKernel> HostKernel<H> {
    fn new(op: H, device: DeviceId, dtype: DType, layout: MemoryLayout) -> Self {
        let key = OpKey {
            kind: op.kind(),
            device,
            dtype,
            layout,
        };
        let def = OpDef::new(op.kind(), op.name());
        Self { op, def, key }
    }
}

impl<H: ReferenceKernel> Operator for HostKernel<H> {
    fn def(&self) -> &OpDef {
        &self.def
    }

    fn forward(
        &self,
        ctx: &dyn ExecutionContext,
        inputs: &[TensorView],
    ) -> Result<Vec<TensorView>> {
        match inputs.first().map(TensorView::dtype).unwrap_or(DType::F32) {
            DType::F32 => self.op.run_typed::<f32>(inputs, ctx),
            DType::F64 => self.op.run_typed::<f64>(inputs, ctx),
            other => Err(FrameError::UnsupportedDtype(other.as_str())),
        }
    }

    fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
        self.op.adjoint()
    }
}

impl<H: ReferenceKernel> Kernel for HostKernel<H> {
    fn key(&self) -> OpKey {
        self.key.clone()
    }

    fn strategy(&self) -> KernelStrategy {
        KernelStrategy::Reference
    }
}

// ── 各算子族参考实现 ────────────────────────────────────────────────

struct RefMatmul;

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

struct RefAdd;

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

struct RefMul;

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

// ── 参考算子 adjoint（与前向同族，反向图按拓扑逆序调用）──────────────

/// Add 反向：同形逐元素相加，梯度对两输入直通；广播维归约留 P2。
struct AddAdjoint;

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
struct MulAdjoint;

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

struct RefSilu;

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
}

struct RefRmsNorm;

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

struct RefEmbedding;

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

// ── 装配入口 ───────────────────────────────────────────────────────

/// 把主机参考内核登记为各算子族回退实现。
///
/// 参考档在策略链中作为对拍基准：硬件 / 库内核同键命中时优先，未命中精确键回退到本实现。
/// 上层 `Dispatcher` 只见 [`Kernel`] 抽象，新增参考算子只需在本清单追加一项装配。
pub fn register_reference(dispatcher: &mut Dispatcher, device: DeviceId) {
    let layout = MemoryLayout::RowMajor;
    let dtype = DType::F32;
    let kernels: Vec<Arc<dyn Kernel>> = vec![
        Arc::new(HostKernel::new(RefMatmul, device.clone(), dtype, layout)),
        Arc::new(HostKernel::new(RefAdd, device.clone(), dtype, layout)),
        Arc::new(HostKernel::new(RefMul, device.clone(), dtype, layout)),
        Arc::new(HostKernel::new(RefSilu, device.clone(), dtype, layout)),
        Arc::new(HostKernel::new(RefRmsNorm, device.clone(), dtype, layout)),
        Arc::new(HostKernel::new(RefEmbedding, device.clone(), dtype, layout)),
    ];
    for kernel in kernels {
        dispatcher.register_fallback(kernel.kind(), kernel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::framework::Framework;
    use crate::pipeline::context::Context;
    use crate::prof::parameter::{Parameter, ParameterSet};
    use crate::train::autodiff::{GradEdge, GradGraph};

    fn view_f32(dims: &[usize], elems: &[f32]) -> TensorView {
        let mut bytes = Vec::with_capacity(elems.len() * 4);
        for e in elems {
            bytes.extend_from_slice(&e.to_le_bytes());
        }
        let storage = Storage::from_host(bytes, DType::F32, DeviceId::cpu());
        TensorView::contiguous(storage, Shape::new(dims)).expect("contiguous view")
    }

    fn view_i32(dims: &[usize], elems: &[i32]) -> TensorView {
        let mut bytes = Vec::with_capacity(elems.len() * 4);
        for e in elems {
            bytes.extend_from_slice(&e.to_le_bytes());
        }
        let storage = Storage::from_host(bytes, DType::I32, DeviceId::cpu());
        TensorView::contiguous(storage, Shape::new(dims)).expect("contiguous view")
    }

    fn read_f32(view: &TensorView) -> Vec<f32> {
        read_view::<f32>(view).expect("host read").elems
    }

    crate::rstest!(reference_matmul_numeric, [] {
        let a = view_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = view_f32(&[3, 2], &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let out = RefMatmul
            .run_typed::<f32>(&[a, b], &ctx)
            .expect("matmul runs");
        assert_eq!(read_f32(&out[0]), &[58.0, 64.0, 139.0, 154.0]);
    });

    crate::rstest!(reference_add_broadcasts_trailing_dim, [] {
        let x = view_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let bias = view_f32(&[2], &[10.0, 20.0]);
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let out = RefAdd
            .run_typed::<f32>(&[x, bias], &ctx)
            .expect("add runs");
        assert_eq!(read_f32(&out[0]), &[11.0, 22.0, 13.0, 24.0]);
    });

    crate::rstest!(reference_mul_same_shape, [] {
        let x = view_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let y = view_f32(&[2, 2], &[2.0, 3.0, 4.0, 5.0]);
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let out = RefMul
            .run_typed::<f32>(&[x, y], &ctx)
            .expect("mul runs");
        assert_eq!(read_f32(&out[0]), &[2.0, 6.0, 12.0, 20.0]);
    });

    crate::rstest!(reference_silu_matches_sigmoid_gate, [] {
        let x = view_f32(&[2], &[0.0, 1.0]);
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let out = RefSilu
            .run_typed::<f32>(&[x], &ctx)
            .expect("silu runs");
        let values = read_f32(&out[0]);
        assert!(values[0].abs() < 1e-6);
        assert!((values[1] - 0.731_058_6).abs() < 1e-5);
    });

    crate::rstest!(reference_rms_norm_scales_by_rms, [] {
        let x = view_f32(&[2], &[3.0, 4.0]);
        let w = view_f32(&[2], &[1.0, 1.0]);
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let out = RefRmsNorm
            .run_typed::<f32>(&[x, w], &ctx)
            .expect("rms_norm runs");
        let values = read_f32(&out[0]);
        // mean(x²) = 12.5；rms ≈ 3.5355；3/3.5355 ≈ 0.8485，4/3.5355 ≈ 1.1314。
        assert!((values[0] - 0.848_528_1).abs() < 1e-5);
        assert!((values[1] - 1.131_370_8).abs() < 1e-5);
    });

    crate::rstest!(reference_embedding_looks_up_rows, [] {
        let weight = view_f32(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let ids = view_i32(&[2], &[0, 2]);
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let out = RefEmbedding
            .run_typed::<f32>(&[ids, weight], &ctx)
            .expect("embedding runs");
        assert_eq!(read_f32(&out[0]), &[1.0, 2.0, 5.0, 6.0]);
    });

    crate::rstest!(reference_rejects_unsupported_dtype, [] {
        let x = view_f32(&[2], &[1.0, 2.0]);
        // 伪装 F16 视图：存储宽度仍是 f32，但 dtype 标签进入不支持分支。
        let bytes = x
            .storage()
            .host_bytes()
            .expect("host bytes")
            .to_vec();
        let storage = Storage::from_host(bytes, DType::F16, DeviceId::cpu());
        let narrow = TensorView::contiguous(storage, Shape::new(&[2])).expect("view");
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let kernel = HostKernel::new(RefAdd, DeviceId::cpu(), DType::F32, MemoryLayout::RowMajor);
        let result = kernel.forward(&ctx, &[narrow.clone(), narrow]);
        assert!(matches!(
            result,
            Err(FrameError::UnsupportedDtype("f16"))
        ));
    });

    crate::rstest!(dispatcher_fallback_runs_reference, [] {
        let mut dispatcher = crate::pipeline::dispatch::Dispatcher::new();
        register_reference(&mut dispatcher, DeviceId::cpu());
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let a = view_f32(&[1, 2], &[2.0, 3.0]);
        let b = view_f32(&[2, 1], &[4.0, 5.0]);
        let outs = dispatcher
            .run(OpKind::Matmul, &ctx, &[a, b], MemoryLayout::RowMajor)
            .expect("reference fallback selected");
        assert_eq!(read_f32(&outs[0]), &[23.0]);
    });

    crate::rstest!(reference_kernel_exposes_adjoint, [] {
        let kernel = HostKernel::new(RefMul, DeviceId::cpu(), DType::F32, MemoryLayout::RowMajor);
        let adjoint = kernel.adjoint().expect("adjoint attached to reference kernel");
        assert_eq!(adjoint.name(), "mul");
    });

    crate::rstest!(mul_adjoint_chain_rule, [] {
        let x = view_f32(&[2], &[1.0, 2.0]);
        let y = view_f32(&[2], &[3.0, 4.0]);
        let gout = view_f32(&[2], &[1.0, 1.0]);
        let grads = MulAdjoint
            .apply(&[gout], &[x, y])
            .expect("adjoint applies");
        assert_eq!(read_f32(&grads[0]), &[3.0, 4.0]);
        assert_eq!(read_f32(&grads[1]), &[1.0, 2.0]);
    });

    crate::rstest!(graph_backward_mul_accumulates_leaves, [] {
        let x = view_f32(&[2], &[1.0, 2.0]);
        let y = view_f32(&[2], &[3.0, 4.0]);
        let mut params = ParameterSet::new(vec![
            Parameter::trainable("x", x.clone()),
            Parameter::trainable("y", y.clone()),
        ]);
        let mut graph = GradGraph::default();
        let nx = graph.record_leaf("x".into());
        let ny = graph.record_leaf("y".into());
        let node = graph.record(
            Box::new(MulAdjoint),
            vec![
                GradEdge { node: nx, slot: 0 },
                GradEdge { node: ny, slot: 0 },
            ],
            vec![x, y],
        );
        graph.set_root(GradEdge { node, slot: 0 });

        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let grad = view_f32(&[2], &[1.0, 1.0]);
        graph
            .backward(&[grad], &mut params, &ctx)
            .expect("backward propagates");

        let gx = read_f32(params.get("x").expect("x").grad().expect("grad"));
        let gy = read_f32(params.get("y").expect("y").grad().expect("grad"));
        assert_eq!(gx, &[3.0, 4.0]);
        assert_eq!(gy, &[1.0, 2.0]);
    });
}
