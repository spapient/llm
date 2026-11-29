//! 主机边界：标量编解码、物化视图 / 索引与后端无关的纯数学 helper。
//!
//! 参考内核在 [`HostScalar`] 边界上单态化；视图解码为连续 [`Slice`]，数学 helper 只吃
//! 物化向量，计算后再编码回 [`TensorView`]。设备侧不透明存储在此边界显式拒绝。

use crate::device::DeviceId;
use crate::dtype::DType;
use crate::std::error::{FrameError, Result};
use crate::std::scalar::Float;
use crate::std::shape::Shape;
use crate::storage::Storage;
use crate::tensor::TensorView;

/// 主机可逐元素持有的标量能力：在 [`Float`] 数值边界上叠加小端编解码。
///
/// 参考内核按精度在此 trait 上单态化；新增原生精度只需补一行编解码实现，数学 helper
/// 与内核接线不重复写第二份。
pub(crate) trait HostScalar: Float {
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

/// 行主序物化向量：参考内核把视图展开成连续元素序列，计算后再编码回视图。
pub(crate) struct Slice<E> {
    pub(crate) dims: Vec<usize>,
    pub(crate) elems: Vec<E>,
}

impl<E> Slice<E> {
    pub(crate) fn numel(&self) -> usize {
        self.elems.len()
    }

    pub(crate) fn at(&self, coord: &[usize]) -> &E {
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
pub(crate) fn read_view<E: HostScalar>(view: &TensorView) -> Result<Slice<E>> {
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
pub(crate) fn write_view<E: HostScalar>(
    dims: &[usize],
    elems: &[E],
    device: DeviceId,
) -> Result<TensorView> {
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

pub(crate) fn arity(op: &str, expected: usize, actual: usize) -> FrameError {
    FrameError::InvalidState(format!("{op}: expected {expected} inputs, got {actual}"))
}

/// 二维矩阵乘 `[M, K] × [K, N] → [M, N]`（行主序）。
pub(crate) fn matmul<E: HostScalar>(a: &Slice<E>, b: &Slice<E>) -> Result<Vec<E>> {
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
pub(crate) fn binary<E: HostScalar>(
    a: &Slice<E>,
    b: &Slice<E>,
    op: fn(E, E) -> E,
) -> Result<Slice<E>> {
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

/// 一元逐元素：`x → op(x)`，形状不变。
pub(crate) fn unary<E: HostScalar>(x: &Slice<E>, op: fn(E) -> E) -> Slice<E> {
    Slice {
        dims: x.dims.clone(),
        elems: x.elems.iter().map(|&v| op(v)).collect(),
    }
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
pub(crate) fn silu<E: HostScalar>(x: &Slice<E>) -> Vec<E> {
    let one = E::one();
    x.elems.iter().map(|&v| v / (one + (-v).exp())).collect()
}

/// SiLU 反传：`∂out/∂x = σ(x)·(1 + x·(1 − σ(x)))`；`grad_x = grad_out · 该导数`。
pub(crate) fn silu_grad<E: HostScalar>(x: &Slice<E>, grad_out: &Slice<E>) -> Vec<E> {
    let one = E::one();
    x.elems
        .iter()
        .zip(grad_out.elems.iter())
        .map(|(&v, &g)| {
            let sig = one / (one + (-v).exp());
            let deriv = sig * (one + v * (one - sig));
            g * deriv
        })
        .collect()
}

/// RMS 归一化：`y = x / sqrt(mean(x²) + ε) · w`，按最后一维归约。
pub(crate) fn rms_norm<E: HostScalar>(x: &Slice<E>, weight: &Slice<E>, eps: E) -> Result<Vec<E>> {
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

/// 层归一化：`y = (x − mean) / sqrt(var + ε) · w`，按最后一维归约；无 bias（bias 留 P2）。
pub(crate) fn layer_norm<E: HostScalar>(x: &Slice<E>, weight: &Slice<E>, eps: E) -> Result<Vec<E>> {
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
        let chunk = &x.elems[row * d..(row + 1) * d];
        let mut mean = E::zero();
        for &v in chunk {
            mean = mean + v;
        }
        mean = mean * d_inv;
        let mut var = E::zero();
        for &v in chunk {
            let diff = v - mean;
            var = var + diff * diff;
        }
        var = var * d_inv;
        let inv_std = E::one() / (var + eps).sqrt();
        for (j, &v) in chunk.iter().enumerate() {
            out.push((v - mean) * inv_std * weight.elems[j]);
        }
    }
    Ok(out)
}

/// Softmax：沿最后一维数值稳定归约（减行内最大值后 `exp / Σexp`）。
pub(crate) fn softmax<E: HostScalar>(x: &Slice<E>) -> Result<Vec<E>> {
    if x.dims.is_empty() {
        return Err(mismatch(&[1], &[]));
    }
    let last = x.dims.len() - 1;
    let d = x.dims[last];
    let rows = x.numel() / d;
    let mut out = Vec::with_capacity(x.numel());
    let zero = E::zero();
    for row in 0..rows {
        let chunk = &x.elems[row * d..(row + 1) * d];
        let mut max = chunk[0];
        for &v in chunk {
            if v > max {
                max = v;
            }
        }
        let mut sum = zero;
        let mut exps = Vec::with_capacity(d);
        for &v in chunk {
            let e = (v - max).exp();
            exps.push(e);
            sum = sum + e;
        }
        for e in exps {
            out.push(e / sum);
        }
    }
    Ok(out)
}

/// GELU（erf 精确口径）：`0.5 · x · (1 + erf(x / √2))`。
pub(crate) fn gelu<E: HostScalar>(x: &Slice<E>) -> Vec<E> {
    let half = E::from_f64(0.5);
    let inv_sqrt2 = E::from_f64(1.0 / 2.0_f64.sqrt());
    x.elems
        .iter()
        .map(|&v| half * v * (E::one() + (v * inv_sqrt2).erf()))
        .collect()
}

/// GELU 反传：`∂out/∂x = 0.5(1+erf(x/√2)) + x·e^{−x²/2}/√(2π)`；`grad_x = grad_out · 该导数`。
pub(crate) fn gelu_grad<E: HostScalar>(x: &Slice<E>, grad_out: &Slice<E>) -> Vec<E> {
    let half = E::from_f64(0.5);
    let inv_sqrt2 = E::from_f64(1.0 / 2.0_f64.sqrt());
    let inv_sqrt_2pi = E::from_f64(1.0 / (2.0 * std::f64::consts::PI).sqrt());
    x.elems
        .iter()
        .zip(grad_out.elems.iter())
        .map(|(&v, &g)| {
            let cdf = half * (E::one() + (v * inv_sqrt2).erf());
            let pdf = v * (-half * v * v).exp() * inv_sqrt_2pi;
            g * (cdf + pdf)
        })
        .collect()
}

/// 查表：`ids`（I32 行号）索引权重 `[V, D]`，输出 `[L, D]`。
pub(crate) fn embedding<E: HostScalar>(
    ids: &[usize],
    weight: &Slice<E>,
) -> Result<(Vec<usize>, Vec<E>)> {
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

/// 把广播梯度归约到目标形状：被广播维度（目标为 1）按分量求和，同形维度直通。
pub(crate) fn reduce_to<E: HostScalar>(grad: &Slice<E>, target: &[usize]) -> Result<Slice<E>> {
    if grad.dims.len() < target.len() {
        return Err(mismatch(target, &grad.dims));
    }
    let offset = grad.dims.len() - target.len();
    for (i, &t) in target.iter().enumerate() {
        if t != 1 && t != grad.dims[offset + i] {
            return Err(mismatch(&[t], &[grad.dims[offset + i]]));
        }
    }
    let out_numel: usize = target.iter().product();
    let mut out = vec![E::zero(); out_numel];
    for flat in 0..grad.elems.len() {
        let coord = unroll(&grad.dims, flat);
        let tcoord: Vec<usize> = target
            .iter()
            .enumerate()
            .map(|(i, &t)| if t == 1 { 0 } else { coord[offset + i] })
            .collect();
        let idx = row_major_index(target, &tcoord);
        out[idx] = out[idx] + grad.elems[flat];
    }
    Ok(Slice {
        dims: target.to_vec(),
        elems: out,
    })
}

/// 矩阵乘反传 A 路：`∂C/∂A = gout·Bᵀ`；gout `[M,N]`，B `[K,N]`，输出 `[M,K]`。
pub(crate) fn matmul_grad_a<E: HostScalar>(
    gout: &Slice<E>,
    b: &Slice<E>,
) -> Result<(Vec<usize>, Vec<E>)> {
    let (m, n) = (gout.dims[0], gout.dims[1]);
    let (k, n2) = (b.dims[0], b.dims[1]);
    if n != n2 {
        return Err(mismatch(&[k, n], &[k, n2]));
    }
    let mut out = vec![E::zero(); m * k];
    for i in 0..m {
        for p in 0..k {
            let mut acc = E::zero();
            for j in 0..n {
                acc = acc + gout.elems[i * n + j] * b.elems[p * n + j];
            }
            out[i * k + p] = acc;
        }
    }
    Ok((vec![m, k], out))
}

/// 矩阵乘反传 B 路：`∂C/∂B = Aᵀ·gout`；A `[M,K]`，gout `[M,N]`，输出 `[K,N]`。
pub(crate) fn matmul_grad_b<E: HostScalar>(
    a: &Slice<E>,
    gout: &Slice<E>,
) -> Result<(Vec<usize>, Vec<E>)> {
    let (m, k) = (a.dims[0], a.dims[1]);
    let (m2, n) = (gout.dims[0], gout.dims[1]);
    if m != m2 {
        return Err(mismatch(&[m, k], &[m2, n]));
    }
    let mut out = vec![E::zero(); k * n];
    for p in 0..k {
        for j in 0..n {
            let mut acc = E::zero();
            for i in 0..m {
                acc = acc + a.elems[i * k + p] * gout.elems[i * n + j];
            }
            out[p * n + j] = acc;
        }
    }
    Ok((vec![k, n], out))
}

/// Softmax 反传：`grad_x = y ⊙ (gout − Σ(y⊙gout))`，按最后一维归约。
pub(crate) fn softmax_grad<E: HostScalar>(y: &Slice<E>, gout: &Slice<E>) -> Result<Vec<E>> {
    if y.dims != gout.dims {
        return Err(mismatch(&y.dims, &gout.dims));
    }
    let d = *y.dims.last().ok_or_else(|| mismatch(&[1], &[]))?;
    let rows = y.numel() / d;
    let mut out = Vec::with_capacity(y.numel());
    for row in 0..rows {
        let mut dot = E::zero();
        for j in 0..d {
            let idx = row * d + j;
            dot = dot + y.elems[idx] * gout.elems[idx];
        }
        for j in 0..d {
            let idx = row * d + j;
            let residual = gout.elems[idx] - dot;
            out.push(y.elems[idx] * residual);
        }
    }
    Ok(out)
}

/// RMSNorm 反传：返回 `(grad_x, grad_w)`。先归约到归一化空间，再按 `inv_rms` 回映。
pub(crate) fn rms_norm_grad<E: HostScalar>(
    x: &Slice<E>,
    w: &Slice<E>,
    gout: &Slice<E>,
    eps: E,
) -> Result<(Vec<E>, Vec<E>)> {
    let d = *x.dims.last().ok_or_else(|| mismatch(&[1], &[]))?;
    if w.dims.len() != 1 || w.dims[0] != d {
        return Err(mismatch(&[d], &w.dims));
    }
    let rows = x.numel() / d;
    let d_inv = E::one() / E::from_f64(d as f64);
    let mut grad_x = vec![E::zero(); x.numel()];
    let mut grad_w = vec![E::zero(); d];
    for row in 0..rows {
        let mut mean_sq = E::zero();
        for j in 0..d {
            let v = x.elems[row * d + j];
            mean_sq = mean_sq + v * v;
        }
        let inv = E::one() / (mean_sq * d_inv + eps).sqrt();
        let mut dot = E::zero();
        let mut xhat = vec![E::zero(); d];
        let mut gxhat = vec![E::zero(); d];
        for j in 0..d {
            let idx = row * d + j;
            xhat[j] = x.elems[idx] * inv;
            gxhat[j] = w.elems[j] * gout.elems[idx];
            dot = dot + gxhat[j] * xhat[j];
        }
        for j in 0..d {
            let idx = row * d + j;
            grad_x[idx] = inv * (gxhat[j] - xhat[j] * dot * d_inv);
            grad_w[j] = grad_w[j] + gout.elems[idx] * xhat[j];
        }
    }
    Ok((grad_x, grad_w))
}

/// LayerNorm 反传：返回 `(grad_x, grad_w)`。
pub(crate) fn layer_norm_grad<E: HostScalar>(
    x: &Slice<E>,
    w: &Slice<E>,
    gout: &Slice<E>,
    eps: E,
) -> Result<(Vec<E>, Vec<E>)> {
    let d = *x.dims.last().ok_or_else(|| mismatch(&[1], &[]))?;
    if w.dims.len() != 1 || w.dims[0] != d {
        return Err(mismatch(&[d], &w.dims));
    }
    let rows = x.numel() / d;
    let d_inv = E::one() / E::from_f64(d as f64);
    let mut grad_x = vec![E::zero(); x.numel()];
    let mut grad_w = vec![E::zero(); d];
    for row in 0..rows {
        let mut mean = E::zero();
        for j in 0..d {
            mean = mean + x.elems[row * d + j];
        }
        mean = mean * d_inv;
        let mut var = E::zero();
        for j in 0..d {
            let diff = x.elems[row * d + j] - mean;
            var = var + diff * diff;
        }
        let inv_std = E::one() / (var * d_inv + eps).sqrt();
        let mut xhat = vec![E::zero(); d];
        let mut gxhat = vec![E::zero(); d];
        let mut dot = E::zero();
        let mut sum_gxhat = E::zero();
        for j in 0..d {
            let idx = row * d + j;
            xhat[j] = (x.elems[idx] - mean) * inv_std;
            gxhat[j] = w.elems[j] * gout.elems[idx];
            dot = dot + gxhat[j] * xhat[j];
            sum_gxhat = sum_gxhat + gxhat[j];
        }
        for j in 0..d {
            let idx = row * d + j;
            grad_x[idx] =
                inv_std * d_inv * (gxhat[j] * E::from_f64(d as f64) - sum_gxhat - xhat[j] * dot);
            grad_w[j] = grad_w[j] + gout.elems[idx] * xhat[j];
        }
    }
    Ok((grad_x, grad_w))
}

/// Embedding 反传：按 `ids` 把输出梯度累回权重行；ids 无梯度。
pub(crate) fn embedding_grad<E: HostScalar>(
    ids: &[usize],
    gout: &Slice<E>,
    vocab: usize,
    d: usize,
) -> Vec<E> {
    let mut grad_w = vec![E::zero(); vocab * d];
    for (row, &id) in ids.iter().enumerate() {
        for j in 0..d {
            grad_w[id * d + j] = grad_w[id * d + j] + gout.elems[row * d + j];
        }
    }
    grad_w
}

/// 读取 I32 索引视图；精度不符返回不支持精度错误。
pub(crate) fn read_ids(view: &TensorView) -> Result<Vec<usize>> {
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
