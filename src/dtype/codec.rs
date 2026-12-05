//! 量化编解码轴：块布局（块内权重数 / 块字节数）与去量化能力按 [`DType`] 注册查表。
//!
//! 策略分两层，统一由 [`Codec`] 壳按 [`Scheme`] 派发：
//! - `Scheme::Legacy` 由 [`Layout`] 配置描述符驱动：标量偏移、槽位编码
//!   （整字节 i8 / 4-bit nibble / 5-bit 高位平面）、量化模式（对称偏置 / 仿射零点）三轴组合，
//!   解包 / 打包各一条泛型壳按枚举分支，新增旧代码位只补一行布局条目。
//! - `Scheme::Custom` 承载 K-quant 等算法本质不同的内核，挂函数指针派发。
//!
//! 尺寸预检收口到两个策略壳；上层尺寸推算、去量化入口随注册表派生。未实现打包解包的格式
//! 登记元信息，打包路径显式返回不支持错误，不静默出数。

use crate::dtype::float::{f16_to_f32, f32_to_f16};
use crate::dtype::DType;
use crate::std::error::{FrameError, Result};

/// 量化块编解码契约：固定块布局 + 块 → f32 权重解码。
pub trait QuantCodec: Send + Sync + 'static {
    /// 对应运行时精度身份键。
    fn dtype(&self) -> DType;

    /// 单块权重数。
    fn block_len(&self) -> usize;

    /// 单块打包字节数。
    fn block_bytes(&self) -> usize;

    /// 名义量化位宽（块内尺度摊销未计入；平均位宽由 `block_bytes · 8 / block_len` 另算）。
    fn weight_bits(&self) -> usize;

    /// 存储侧单槽标量字节数；子字节打包类型返回 0，尺寸只由块布局推算。
    fn scalar_bytes(&self) -> usize;

    /// 解码一个块到 `out`（长度须等于 [`block_len`](Self::block_len)）。
    fn dequant_block(&self, block: &[u8], out: &mut [f32]) -> Result<()>;

    /// 把一整块 f32 权重量化打包到 `out`（长度须等于 [`block_bytes`](Self::block_bytes)）；
    /// 打包格式尚未实现量化路径时返回 [`FrameError::UnsupportedDtype`]。
    fn quantize_block(&self, values: &[f32], out: &mut [u8]) -> Result<()>;
}

/// 定制内核解包策略：假定尺寸已由壳预检。
type DequantFn = fn(block: &[u8], out: &mut [f32]) -> Result<()>;

/// 定制内核打包策略：`None` 表示该精度尚未实现量化路径。
type QuantFn = Option<fn(values: &[f32], out: &mut [u8]) -> Result<()>>;

/// 块元信息（纯数据，注册表单一事实源）。
#[derive(Clone, Copy)]
struct Meta {
    dtype: DType,
    block_len: usize,
    block_bytes: usize,
    weight_bits: usize,
    scalar_bytes: usize,
}

const fn meta(
    dtype: DType,
    block_len: usize,
    block_bytes: usize,
    weight_bits: usize,
    scalar_bytes: usize,
) -> Meta {
    Meta {
        dtype,
        block_len,
        block_bytes,
        weight_bits,
        scalar_bytes,
    }
}

/// 块尺寸预检；两轴长度不符返回不变量错误，不在切片上 `unwrap`。
/// `what` 标注用途与两轴顺序（如 `quant block: values / bytes`）。
fn check_sizes(what: &str, want: (usize, usize), got: (usize, usize)) -> Result<()> {
    if got.0 != want.0 || got.1 != want.1 {
        return Err(FrameError::InvalidState(format!(
            "{what}: expected {}/{}, got {}/{}",
            want.0, want.1, got.0, got.1
        )));
    }
    Ok(())
}

/// 打包前有限性预检：NaN / Inf 不允许经饱和 `as i32/u8` 静默归 0，直接返回不变量错误。
fn ensure_finite(values: &[f32], dtype: DType) -> Result<()> {
    values
        .iter()
        .all(|v| v.is_finite())
        .then_some(())
        .ok_or_else(|| {
            FrameError::InvalidState(format!(
                "non-finite value in {} quant block",
                dtype.as_str()
            ))
        })
}

/// 块内绝对值最大者（对称尺度基数）。
fn max_abs(values: &[f32]) -> f32 {
    values.iter().copied().fold(0.0, |m, v| m.max(v.abs()))
}

/// 按绝对值挑选最大的有符号值（保留正负号，对称尺度基数）。
fn max_abs_signed(values: &[f32]) -> f32 {
    values
        .iter()
        .copied()
        .fold(0.0, |m, v| if v.abs() > m.abs() { v } else { m })
}

/// 写出小端 f16 尺度到块内指定偏移。
fn write_f16(out: &mut [u8], at: usize, value: f32) {
    let bits = f32_to_f16(value);
    out[at..at + 2].copy_from_slice(&bits.to_le_bytes());
}

/// 按精度取注册 codec；非量化精度或未登记变体返回 `None`。
pub fn codec(dtype: DType) -> Option<&'static dyn QuantCodec> {
    CODECS.iter().copied().find(|codec| codec.dtype() == dtype)
}

/// 量化族号：注册表 [`CODECS`] 表序，与厂商桥 `llm_mmq(family, …)` 的族号一致；非量化精度返回 `None`。
pub fn family_id(dtype: DType) -> Option<i32> {
    CODECS
        .iter()
        .position(|codec| codec.dtype() == dtype)
        .map(|id| id as i32)
}

/// 解码便捷入口：按块拆分打包字节，逐块去量化到 `out`。
pub fn dequant(dtype: DType, packed: &[u8], out: &mut [f32]) -> Result<()> {
    let codec = codec(dtype).ok_or_else(|| FrameError::UnsupportedDtype(dtype.as_str()))?;
    let (block_len, block_bytes) = (codec.block_len(), codec.block_bytes());
    if !packed.len().is_multiple_of(block_bytes) {
        return Err(FrameError::Format(format!(
            "{} packed size {} is not a multiple of block {block_bytes}",
            dtype.as_str(),
            packed.len()
        )));
    }
    let expected = block_len * (packed.len() / block_bytes);
    if out.len() != expected {
        return Err(FrameError::shape_mismatch(&[expected], &[out.len()]));
    }
    for (block, chunk) in packed.chunks(block_bytes).zip(out.chunks_mut(block_len)) {
        codec.dequant_block(block, chunk)?;
    }
    Ok(())
}

/// 编码便捷入口：按块拆分 f32 权重，逐块量化打包为字节；元素数须为块长整数倍，
/// 不足一块的尾部不在此静默丢弃（尾部补齐归装载链）。与 [`dequant`] 对称闭环。
pub fn quantize(dtype: DType, values: &[f32]) -> Result<Vec<u8>> {
    let codec = codec(dtype).ok_or_else(|| FrameError::UnsupportedDtype(dtype.as_str()))?;
    let (block_len, block_bytes) = (codec.block_len(), codec.block_bytes());
    if !values.len().is_multiple_of(block_len) {
        return Err(FrameError::Format(format!(
            "{} values {} is not a multiple of block {block_len}",
            dtype.as_str(),
            values.len()
        )));
    }
    let blocks = values.len() / block_len;
    let mut out = vec![0u8; blocks * block_bytes];
    for (vals, chunk) in values.chunks(block_len).zip(out.chunks_mut(block_bytes)) {
        codec.quantize_block(vals, chunk)?;
    }
    Ok(out)
}

// ── 位 / 标量基础助手 ──────────────────────────────────────────────────

/// 块切片越界预检，返回指定区间。
fn slice_at<'a>(block: &'a [u8], at: usize, len: usize, what: &str) -> Result<&'a [u8]> {
    block
        .get(at..at + len)
        .ok_or_else(|| FrameError::Format(format!("{what} truncated")))
}

/// 读取块内 `N` 字节小端序列；越界返回截断错误。
fn read_bytes<const N: usize>(block: &[u8], at: usize) -> Result<[u8; N]> {
    let raw = block
        .get(at..at + N)
        .ok_or_else(|| FrameError::Format("quant block scale truncated".into()))?;
    let arr: [u8; N] = raw
        .try_into()
        .map_err(|_| FrameError::Format("quant block bytes length mismatch".into()))?;
    Ok(arr)
}

/// 读块内 2 字节小端 f16 标量。
fn read_f16(block: &[u8], at: usize) -> Result<f32> {
    Ok(f16_to_f32(u16::from_le_bytes(read_bytes(block, at)?)))
}

/// 读 4 字节小端 f32（Q8_K 超块尺度）。
fn read_f32(block: &[u8], at: usize) -> Result<f32> {
    Ok(f32::from_le_bytes(read_bytes(block, at)?))
}

/// 读 4 字节小端 u32（5-bit 高位平面）；越界按 0 处理（调用方切片已预检）。
fn read_u32(block: &[u8], at: usize) -> u32 {
    let mut arr = [0u8; 4];
    if let Some(slice) = block.get(at..at + 4) {
        arr.copy_from_slice(slice);
    }
    u32::from_le_bytes(arr)
}

/// 块内最小值 / 最大值；空块调用方已由 `check_sizes` 排除。
fn min_max(values: &[f32]) -> (f32, f32) {
    values
        .iter()
        .copied()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        })
}

/// 无符号码四舍五入并夹到 `[0, max]`（4-bit 取 15，5-bit 取 31）。
fn clamp_code(value: f32, max: u8) -> u8 {
    value.round().clamp(0.0, max as f32) as u8
}

/// 就近取整到 `i32`（对齐 ggml `nearest_int`；打包路径不做超宽断言）。
fn nearest_int(value: f32) -> i32 {
    value.round() as i32
}

/// 正尺度倒数；非正尺度返回 0，避免除零产生 NaN。
fn safe_inv(scale: f32) -> f32 {
    if scale > 0.0 {
        1.0 / scale
    } else {
        0.0
    }
}

// ── 旧代配置化策略：布局描述符 + 泛型解包 / 打包壳 ──────────────────────

/// 权重槽存储编码。
#[derive(Clone, Copy)]
enum Slot {
    /// 整字节 i8：`w = scale · q`；`qs` 偏移与槽位数。
    I8 { qs: usize, len: usize },
    /// 每字节两个 4-bit nibble：低 nibble 落前半，高 nibble 落后半。
    Nibble4 { qs: usize },
    /// 5-bit：`qh` 处 u32 高位平面 + `qs` 处 16 字节低 4 位。
    FiveBit { qh: usize, qs: usize },
}

/// 量化映射模式。
#[derive(Clone, Copy)]
enum Mode {
    /// 对称映射：码位偏置 `bias`，尺度基数 `range`；`w = d · (q − bias)`。
    Symmetric { bias: f32, range: f32 },
    /// 仿射映射：块内零点 + 尺度，码位无偏置；`w = d · q + min`。
    Affine { range: f32 },
}

/// 旧代块布局配置：尺度偏移 / 零点 / 副产物 / 槽位 / 模式五轴描述。
/// 旧代标量一律小端 f16；f32 尺度只出现在 Q8_K 定制内核。
#[derive(Clone, Copy)]
struct Layout {
    scale: usize,
    /// 仿射零点标量偏移（Q4_1 / Q5_1）。
    zero: Option<usize>,
    /// 量化和副产物偏移（Q8_1 配对点积用）。
    sum_sidecar: Option<usize>,
    slot: Slot,
    mode: Mode,
}

impl Layout {
    /// 基座：尺度偏移固定 0，副产物默认无；槽位、模式与零点由调用方给定。
    const fn base(slot: Slot, mode: Mode, zero: Option<usize>) -> Self {
        Self {
            scale: 0,
            zero,
            sum_sidecar: None,
            slot,
            mode,
        }
    }

    /// 对称整字节 i8：`w = scale · q`；`sidecar` 为可选量化和副产物偏移。
    const fn sym_i8(qs: usize, len: usize, sidecar: Option<usize>, range: f32) -> Self {
        let mut layout = Self::base(
            Slot::I8 { qs, len },
            Mode::Symmetric { bias: 0.0, range },
            None,
        );
        layout.sum_sidecar = sidecar;
        layout
    }

    /// 对称 4-bit nibble：偏置 `bias`，尺度基数 `range`。
    const fn sym_nibble(qs: usize, bias: f32, range: f32) -> Self {
        Self::base(Slot::Nibble4 { qs }, Mode::Symmetric { bias, range }, None)
    }

    /// 对称 5-bit 高位平面：偏置 `bias`，尺度基数 `range`。
    const fn sym_five(qh: usize, qs: usize, bias: f32, range: f32) -> Self {
        Self::base(
            Slot::FiveBit { qh, qs },
            Mode::Symmetric { bias, range },
            None,
        )
    }

    /// 仿射 4-bit nibble：零点标量在 `zero`，尺度基数 `range`。
    const fn aff_nibble(qs: usize, zero: usize, range: f32) -> Self {
        Self::base(Slot::Nibble4 { qs }, Mode::Affine { range }, Some(zero))
    }

    /// 仿射 5-bit 高位平面：零点标量在 `zero`，尺度基数 `range`。
    const fn aff_five(qh: usize, qs: usize, zero: usize, range: f32) -> Self {
        Self::base(Slot::FiveBit { qh, qs }, Mode::Affine { range }, Some(zero))
    }
}

/// 整字节 i8 直解包：`w = d · q`。
fn unpack_i8(d: f32, qs: &[u8], out: &mut [f32]) {
    for (slot, &byte) in out.iter_mut().zip(qs) {
        *slot = d * (byte as i8) as f32;
    }
}

/// 配置化解包：按槽位编码把块还原为 f32 权重。
fn de_legacy(layout: Layout, block: &[u8], out: &mut [f32]) -> Result<()> {
    let d = read_f16(block, layout.scale)?;
    let m = match layout.zero {
        Some(z) => read_f16(block, z)?,
        None => 0.0,
    };
    let bias = match layout.mode {
        Mode::Symmetric { bias, .. } => bias,
        Mode::Affine { .. } => 0.0,
    };
    match layout.slot {
        Slot::I8 { qs, len } => {
            let q = slice_at(block, qs, len, "i8 quants")?;
            unpack_i8(d, q, out);
        }
        Slot::Nibble4 { qs } => {
            let q = slice_at(block, qs, 16, "nibbles")?;
            for j in 0..16 {
                out[j] = d * ((q[j] & 0xF) as f32 - bias) + m;
                out[j + 16] = d * ((q[j] >> 4) as f32 - bias) + m;
            }
        }
        Slot::FiveBit { qh, qs } => {
            let plane = read_u32(block, qh);
            let q = slice_at(block, qs, 16, "low nibbles")?;
            for j in 0..16 {
                let high0 = ((plane >> j) << 4) & 0x10;
                let high1 = (plane >> (j + 12)) & 0x10;
                let x0 = ((q[j] & 0xF) as u32 | high0) as f32 - bias;
                let x1 = ((q[j] >> 4) as u32 | high1) as f32 - bias;
                out[j] = d * x0 + m;
                out[j + 16] = d * x1 + m;
            }
        }
    }
    Ok(())
}

/// 打包一对 5-bit 码：低 nibble 入字节，第 5 位入高位平面。
fn pack_five(out: &mut [u8], qs: usize, j: usize, lo: u32, hi: u32, plane: &mut u32) {
    out[qs + j] = (lo & 0xF) as u8 | ((hi & 0xF) as u8) << 4;
    *plane |= ((lo & 0x10) >> 4) << j;
    *plane |= ((hi & 0x10) >> 4) << (j + 16);
}

/// 高位平面 u32 小端落盘到 `qh`。
fn write_plane(out: &mut [u8], qh: usize, plane: u32) {
    out[qh..qh + 4].copy_from_slice(&plane.to_le_bytes());
}

/// 按两个码位取值闭包打包一整行 5-bit 对，并落盘高位平面。
fn pack_five_row(
    out: &mut [u8],
    qh: usize,
    qs: usize,
    code0: impl Fn(usize) -> u32,
    code1: impl Fn(usize) -> u32,
) {
    let mut plane = 0u32;
    for j in 0..16 {
        pack_five(out, qs, j, code0(j), code1(j), &mut plane);
    }
    write_plane(out, qh, plane);
}

/// 配置化打包：按模式与槽位编码把 f32 权重量化到块。
fn qu_legacy(layout: Layout, values: &[f32], out: &mut [u8]) -> Result<()> {
    match layout.mode {
        Mode::Symmetric { bias, range } => {
            let scale = max_abs(values) / range;
            write_f16(out, layout.scale, scale);
            let inv = safe_inv(scale);
            match layout.slot {
                Slot::I8 { qs, .. } => {
                    let mut sum = 0i32;
                    for (slot, &value) in values.iter().enumerate() {
                        let q = nearest_int(value * inv).clamp(-127, 127);
                        sum += q;
                        out[qs + slot] = q as u8;
                    }
                    if let Some(side) = layout.sum_sidecar {
                        write_f16(out, side, scale * sum as f32);
                    }
                }
                Slot::Nibble4 { qs } => {
                    let b = bias as i32;
                    for j in 0..16 {
                        let lo = nearest_int(values[j] * inv).clamp(-b, b - 1) + b;
                        let hi = nearest_int(values[j + 16] * inv).clamp(-b, b - 1) + b;
                        out[qs + j] = lo as u8 | (hi as u8) << 4;
                    }
                }
                Slot::FiveBit { qh, qs } => pack_five_row(
                    out,
                    qh,
                    qs,
                    |j| clamp_code(values[j] * inv + bias, 31) as u32,
                    |j| clamp_code(values[j + 16] * inv + bias, 31) as u32,
                ),
            }
        }
        Mode::Affine { range } => {
            let (min, max) = min_max(values);
            let d = (max - min) / range;
            write_f16(out, layout.scale, d);
            if let Some(z) = layout.zero {
                write_f16(out, z, min);
            }
            let inv = safe_inv(d);
            match layout.slot {
                Slot::Nibble4 { qs } => {
                    for j in 0..16 {
                        let lo = clamp_code((values[j] - min) * inv, 15);
                        let hi = clamp_code((values[j + 16] - min) * inv, 15);
                        out[qs + j] = lo | (hi << 4);
                    }
                }
                Slot::FiveBit { qh, qs } => pack_five_row(
                    out,
                    qh,
                    qs,
                    |j| clamp_code((values[j] - min) * inv, 31) as u32,
                    |j| clamp_code((values[j + 16] - min) * inv, 31) as u32,
                ),
                Slot::I8 { .. } => unreachable!("affine i8 旧代码位未定义"),
            }
        }
    }
    Ok(())
}

/// 策略分发型谱：配置化旧代壳 或 算法独立的定制内核。
enum Scheme {
    /// 旧代块：布局描述符驱动泛型解包 / 打包壳。
    Legacy(Layout),
    /// K-quant 等定制内核：解包 / 打包函数指针；`None` 打包路径显式不支持。
    Custom { de: DequantFn, qu: QuantFn },
}

/// 统一策略壳：元信息 + 策略谱。访问器与尺寸预检只在此实现一次，解包 / 打包按谱派发。
struct Codec {
    meta: Meta,
    scheme: Scheme,
}

impl QuantCodec for Codec {
    fn dtype(&self) -> DType {
        self.meta.dtype
    }
    fn block_len(&self) -> usize {
        self.meta.block_len
    }
    fn block_bytes(&self) -> usize {
        self.meta.block_bytes
    }
    fn weight_bits(&self) -> usize {
        self.meta.weight_bits
    }
    fn scalar_bytes(&self) -> usize {
        self.meta.scalar_bytes
    }

    fn dequant_block(&self, block: &[u8], out: &mut [f32]) -> Result<()> {
        check_sizes(
            "dequant block: bytes / values",
            (self.meta.block_bytes, self.meta.block_len),
            (block.len(), out.len()),
        )?;
        match self.scheme {
            Scheme::Legacy(layout) => de_legacy(layout, block, out),
            Scheme::Custom { de, .. } => de(block, out),
        }
    }

    fn quantize_block(&self, values: &[f32], out: &mut [u8]) -> Result<()> {
        check_sizes(
            "quant block: values / bytes",
            (self.meta.block_len, self.meta.block_bytes),
            (values.len(), out.len()),
        )?;
        ensure_finite(values, self.meta.dtype)?;
        match self.scheme {
            Scheme::Legacy(layout) => qu_legacy(layout, values, out),
            Scheme::Custom { qu, .. } => match qu {
                Some(quant) => quant(values, out),
                None => Err(FrameError::UnsupportedDtype(self.meta.dtype.as_str())),
            },
        }
    }
}

const fn legacy(
    dtype: DType,
    block_len: usize,
    block_bytes: usize,
    weight_bits: usize,
    scalar_bytes: usize,
    layout: Layout,
) -> Codec {
    Codec {
        meta: meta(dtype, block_len, block_bytes, weight_bits, scalar_bytes),
        scheme: Scheme::Legacy(layout),
    }
}

const fn custom(
    dtype: DType,
    block_len: usize,
    block_bytes: usize,
    weight_bits: usize,
    scalar_bytes: usize,
    de: DequantFn,
    qu: QuantFn,
) -> Codec {
    Codec {
        meta: meta(dtype, block_len, block_bytes, weight_bits, scalar_bytes),
        scheme: Scheme::Custom { de, qu },
    }
}

// ── K-quant 分组尺度 / 搜索内核 ─────────────────────────────────────────

/// Q4_K 12 字节内 6-bit 尺度 / 零点解包（对齐 ggml `get_scale_min_k4`）。
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 0x3F, q[j + 4] & 0x3F)
    } else {
        let scale = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let min = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (scale, min)
    }
}

/// 按代价口径（MAD / RMSE）加权单样本误差。
fn weighted_error(w: f32, diff: f32, use_mad: bool) -> f32 {
    w * if use_mad { diff.abs() } else { diff * diff }
}

/// 分组尺度 / 零点联合搜索（对齐 ggml `make_qkx2_quants`）。
/// 返回 `(尺度, 零点绝对值)`；`l` 写输出码位，`laux` 为搜索暂存。
#[allow(clippy::too_many_arguments)]
fn make_qkx2_quants(
    x: &[f32],
    weights: &[f32],
    l: &mut [u8],
    laux: &mut [u8],
    nmax: i32,
    rmin: f32,
    rdelta: f32,
    nstep: i32,
    use_mad: bool,
) -> (f32, f32) {
    let n = x.len();
    let mut min = x[0];
    let mut max = x[0];
    let mut sum_w = weights[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..n {
        min = min.min(x[i]);
        max = max.max(x[i]);
        sum_w += weights[i];
        sum_x += weights[i] * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        l.fill(0);
        return (0.0, -min);
    }
    let iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best_error = 0.0f32;
    for i in 0..n {
        let q = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
        l[i] = q as u8;
        let diff = scale * q as f32 + min - x[i];
        best_error += weighted_error(weights[i], diff, use_mad);
    }
    if nstep < 1 {
        return (scale, -min);
    }
    for step in 0..=nstep {
        let iscale = (rmin + rdelta * step as f32 + nmax as f32) / (max - min);
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..n {
            let q = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
            laux[i] = q as u8;
            let w = weights[i];
            sum_l += w * q as f32;
            sum_l2 += w * q as f32 * q as f32;
            sum_xl += w * q as f32 * x[i];
        }
        let denom = sum_w * sum_l2 - sum_l * sum_l;
        if denom > 0.0 {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / denom;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / denom;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sum_xl / sum_l2;
            }
            let mut cur_error = 0.0;
            for i in 0..n {
                let diff = this_scale * laux[i] as f32 + this_min - x[i];
                cur_error += weighted_error(weights[i], diff, use_mad);
            }
            if cur_error < best_error {
                l.copy_from_slice(&laux[..n]);
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale, -min)
}

/// 对称 3-bit 分组尺度搜索（对齐 ggml `make_q3_quants`，RMSE 迭代择优）。
fn make_q3_quants(x: &[f32], l: &mut [i8]) -> f32 {
    let nmax = 4;
    let max = max_abs_signed(x);
    if max.abs() < 1e-15 {
        l.fill(0);
        return 0.0;
    }
    let iscale = -nmax as f32 / max;
    let mut w2 = [0.0f32; 16];
    for (i, &v) in x.iter().enumerate() {
        w2[i] = v * v;
    }
    let mut sumlx = 0.0f32;
    let mut suml2 = 0.0f32;
    for (i, &v) in x.iter().enumerate() {
        let q = nearest_int(iscale * v).clamp(-nmax, nmax - 1);
        l[i] = q as i8;
        let w = w2[i];
        sumlx += w * v * q as f32;
        suml2 += w * q as f32 * q as f32;
    }
    for _ in 0..5 {
        let mut changed = 0;
        for (i, &v) in x.iter().enumerate() {
            let w = w2[i];
            let slx = sumlx - w * v * l[i] as f32;
            if slx > 0.0 {
                let sl2 = suml2 - w * l[i] as f32 * l[i] as f32;
                let mut new_l = nearest_int(v * sl2 / slx);
                new_l = new_l.clamp(-nmax, nmax - 1);
                if new_l != l[i] as i32 {
                    let nslx = slx + w * v * new_l as f32;
                    let nsl2 = sl2 + w * new_l as f32 * new_l as f32;
                    if nsl2 > 0.0 && nslx * nslx * suml2 > sumlx * sumlx * nsl2 {
                        l[i] = new_l as i8;
                        sumlx = nslx;
                        suml2 = nsl2;
                        changed += 1;
                    }
                }
            }
        }
        if changed == 0 {
            break;
        }
    }
    for slot in l.iter_mut() {
        *slot = slot.wrapping_add(nmax as i8);
    }
    if suml2 > 0.0 {
        sumlx / suml2
    } else {
        0.0
    }
}

/// Q3_K 12 字节 6-bit 尺度解包为 16 个有符号 8-bit 尺度（对齐 ggml `aux` 重排）。
fn unpack_q3_scales(raw: &[u8]) -> Result<[i8; 16]> {
    let mut aux = [0u32; 4];
    for k in 0..3 {
        let seg = raw[k * 4..k * 4 + 4]
            .try_into()
            .map_err(|_| FrameError::Format("q3 scales length mismatch".into()))?;
        aux[k] = u32::from_le_bytes(seg);
    }
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & 0x0f0f_0f0f) | (((tmp >> 4) & 0x0303_0303) << 4);
    aux[3] = ((aux[1] >> 4) & 0x0f0f_0f0f) | (((tmp >> 6) & 0x0303_0303) << 4);
    aux[0] = (aux[0] & 0x0f0f_0f0f) | ((tmp & 0x0303_0303) << 4);
    aux[1] = (aux[1] & 0x0f0f_0f0f) | (((tmp >> 2) & 0x0303_0303) << 4);
    let mut scales = [0i8; 16];
    for (i, slot) in scales.iter_mut().enumerate() {
        *slot = (aux[i / 4] >> (8 * (i % 4))) as i8;
    }
    Ok(scales)
}

/// 四路 2-bit 码打包进 32 字节：每字节合入 `l` 相隔 64 的四个槽位，低位在前。
fn pack_2bit_quad(out: &mut [u8], off: usize, l: &[u8]) {
    for window in (0..256).step_by(128) {
        for slot in 0..32 {
            let s = window + slot;
            out[off + window / 4 + slot] =
                l[s] | (l[s + 32] << 2) | (l[s + 64] << 4) | (l[s + 96] << 6);
        }
    }
}

// ── K-quant 定制内核（256 权重 / 超块）──────────────────────────────────

/// 解包相邻一对 6-bit 尺度 / 零点，并乘上超块尺度 `d` 与零点 `dmin`，返回两组 `(尺度, 偏移)`。
fn pair_scale(d: f32, dmin: f32, scales: &[u8], is: usize) -> ((f32, f32), (f32, f32)) {
    let (sc1, m1) = scale_min_k4(is, scales);
    let (sc2, m2) = scale_min_k4(is + 1, scales);
    (
        (d * sc1 as f32, dmin * m1 as f32),
        (d * sc2 as f32, dmin * m2 as f32),
    )
}

/// `Q4_K`：`d`/`dmin`(各 f16) + 12B 6-bit 尺度/零点 + 128B 4-bit 权重；144B/块。
fn de_q4_k(block: &[u8], out: &mut [f32]) -> Result<()> {
    let d = read_f16(block, 0)?;
    let dmin = read_f16(block, 2)?;
    let scales = slice_at(block, 4, 12, "q4_K scales")?;
    let qs = slice_at(block, 16, 128, "q4_K quants")?;
    let mut is = 0;
    for chunk in 0..4 {
        let ((d1, m1), (d2, m2)) = pair_scale(d, dmin, scales, is);
        let base = chunk * 32;
        let out_base = chunk * 64;
        for l in 0..32 {
            out[out_base + l] = d1 * (qs[base + l] & 0xF) as f32 - m1;
            out[out_base + 32 + l] = d2 * (qs[base + l] >> 4) as f32 - m2;
        }
        is += 2;
    }
    Ok(())
}

/// `Q6_K`：`ql`(128B 低 4 位) + `qh`(64B 高 2 位) + 16B i8 分组尺度 + `d`(f16)；210B/块。
/// 6-bit 无符号码减 32 映射到有符号 `[-32, 31]`；迭代最优量化打包留 P2。
fn de_q6_k(block: &[u8], out: &mut [f32]) -> Result<()> {
    let ql = slice_at(block, 0, 128, "q6_K ql")?;
    let qh = slice_at(block, 128, 64, "q6_K qh")?;
    let scales = slice_at(block, 192, 16, "q6_K scales")?;
    let d = read_f16(block, 208)?;
    let code = |low: u8, high: u8| ((low as u32 | high as u32) as i32) - 32;
    for half in 0..2 {
        let ql_base = half * 64;
        let qh_base = half * 32;
        let sc_base = half * 8;
        let out_base = half * 128;
        for l in 0..32 {
            let is = l / 16;
            let q1 = code(ql[ql_base + l] & 0xF, (qh[qh_base + l] & 3) << 4);
            let q2 = code(
                ql[ql_base + l + 32] & 0xF,
                ((qh[qh_base + l] >> 2) & 3) << 4,
            );
            let q3 = code(ql[ql_base + l] >> 4, ((qh[qh_base + l] >> 4) & 3) << 4);
            let q4 = code(ql[ql_base + l + 32] >> 4, ((qh[qh_base + l] >> 6) & 3) << 4);
            out[out_base + l] = d * scales[sc_base + is] as i8 as f32 * q1 as f32;
            out[out_base + l + 32] = d * scales[sc_base + is + 2] as i8 as f32 * q2 as f32;
            out[out_base + l + 64] = d * scales[sc_base + is + 4] as i8 as f32 * q3 as f32;
            out[out_base + l + 96] = d * scales[sc_base + is + 6] as i8 as f32 * q4 as f32;
        }
    }
    Ok(())
}

/// `Q2_K`：`scales`(16B 4-bit 尺度/零点) + `qs`(64B 2-bit) + `d`/`dmin`(各 f16)；84B/块。
/// 打包对齐 ggml `quantize_row_q2_K_ref`，解包对齐 `dequantize_row_q2_K`。
fn de_q2_k(block: &[u8], out: &mut [f32]) -> Result<()> {
    let d = read_f16(block, 80)?;
    let min = read_f16(block, 82)?;
    let scales = slice_at(block, 0, 16, "q2_K scales")?;
    let q = slice_at(block, 16, 64, "q2_K quants")?;
    let mut is = 0;
    for window in 0..2 {
        let mut shift = 0u32;
        let q_base = window * 32;
        for j in 0..4 {
            let out_base = window * 128 + j * 32;
            let sc0 = scales[is];
            let sc1 = scales[is + 1];
            is += 2;
            let dl0 = d * (sc0 & 0xF) as f32;
            let ml0 = min * (sc0 >> 4) as f32;
            let dl1 = d * (sc1 & 0xF) as f32;
            let ml1 = min * (sc1 >> 4) as f32;
            for l in 0..16 {
                out[out_base + l] = dl0 * ((q[q_base + l] >> shift) & 3) as f32 - ml0;
                out[out_base + 16 + l] = dl1 * ((q[q_base + l + 16] >> shift) & 3) as f32 - ml1;
            }
            shift += 2;
        }
    }
    Ok(())
}

fn qu_q2_k(values: &[f32], out: &mut [u8]) -> Result<()> {
    let mut l = [0u8; 256];
    let mut laux = [0u8; 16];
    let mut mins = [0.0f32; 16];
    let mut scales = [0.0f32; 16];
    let mut weights = [0.0f32; 16];
    for j in 0..16 {
        let x = &values[16 * j..16 * j + 16];
        for (w, &v) in weights.iter_mut().zip(x) {
            *w = v.abs();
        }
        let (scale, min) = make_qkx2_quants(
            x,
            &weights,
            &mut l[16 * j..16 * j + 16],
            &mut laux,
            3,
            -0.5,
            0.1,
            15,
            true,
        );
        scales[j] = scale;
        mins[j] = min;
    }
    let max_scale = scales.iter().copied().fold(0.0, f32::max);
    let max_min = mins.iter().copied().fold(0.0, f32::max);
    if max_scale > 0.0 {
        let iscale = 15.0 / max_scale;
        for j in 0..16 {
            out[j] = clamp_code(iscale * scales[j], 15);
        }
        write_f16(out, 80, max_scale / 15.0);
    } else {
        out[0..16].fill(0);
        write_f16(out, 80, 0.0);
    }
    if max_min > 0.0 {
        let iscale = 15.0 / max_min;
        for j in 0..16 {
            let slot = clamp_code(iscale * mins[j], 15);
            out[j] |= slot << 4;
        }
        write_f16(out, 82, max_min / 15.0);
    } else {
        write_f16(out, 82, 0.0);
    }
    let d = read_f16(out, 80)?;
    let min = read_f16(out, 82)?;
    for j in 0..16 {
        let dl = d * (out[j] & 0xF) as f32;
        if dl != 0.0 {
            let ml = min * (out[j] >> 4) as f32;
            for ii in 0..16 {
                l[16 * j + ii] = clamp_code((values[16 * j + ii] + ml) / dl, 3);
            }
        }
    }
    pack_2bit_quad(out, 16, &l);
    Ok(())
}

/// `Q3_K`：`hmask`(32B 高位平面) + `qs`(64B 低 2 位) + `scales`(12B 6-bit 尺度) + `d`(f16)；
/// 110B/块。3-bit 码 `-4..3`，高位位置 0 时补偏置。
fn de_q3_k(block: &[u8], out: &mut [f32]) -> Result<()> {
    let d_all = read_f16(block, 108)?;
    let hm = slice_at(block, 0, 32, "q3_K hmask")?;
    let q = slice_at(block, 32, 64, "q3_K quants")?;
    let raw = slice_at(block, 96, 12, "q3_K scales")?;
    let aux = unpack_q3_scales(raw)?;
    let mut is = 0;
    let mut mask = 1u8;
    for window in 0..2 {
        let mut shift = 0u32;
        let q_base = window * 32;
        for j in 0..4 {
            let out_base = window * 128 + j * 32;
            let dl0 = d_all * (aux[is] - 32) as f32;
            let dl1 = d_all * (aux[is + 1] - 32) as f32;
            is += 2;
            for l in 0..16 {
                let low0 = ((q[q_base + l] >> shift) & 3) as i32;
                let c0 = if hm[l] & mask != 0 { low0 } else { low0 - 4 };
                let low1 = ((q[q_base + l + 16] >> shift) & 3) as i32;
                let c1 = if hm[l + 16] & mask != 0 {
                    low1
                } else {
                    low1 - 4
                };
                out[out_base + l] = dl0 * c0 as f32;
                out[out_base + 16 + l] = dl1 * c1 as f32;
            }
            shift += 2;
            mask <<= 1;
        }
    }
    Ok(())
}

fn qu_q3_k(values: &[f32], out: &mut [u8]) -> Result<()> {
    let mut l = [0i8; 256];
    let mut scales = [0.0f32; 16];
    for j in 0..16 {
        scales[j] = make_q3_quants(&values[16 * j..16 * j + 16], &mut l[16 * j..16 * j + 16]);
    }
    let max_scale = max_abs_signed(&scales);
    out[96..108].fill(0);
    if max_scale != 0.0 {
        let iscale = -32.0 / max_scale;
        for j in 0..16 {
            let mut q = nearest_int(iscale * scales[j]).clamp(-32, 31) + 32;
            if j < 8 {
                out[96 + j] = (q & 0xF) as u8;
            } else {
                out[96 + j - 8] |= ((q & 0xF) << 4) as u8;
            }
            q >>= 4;
            out[96 + (j % 4) + 8] |= (q << (2 * (j / 4))) as u8;
        }
        write_f16(out, 108, 1.0 / iscale);
    } else {
        write_f16(out, 108, 0.0);
    }
    let d_all = read_f16(out, 108)?;
    for j in 0..16 {
        let lo = if j < 8 {
            out[96 + j] & 0xF
        } else {
            out[96 + j - 8] >> 4
        };
        let hi = ((out[96 + 8 + j % 4] >> (2 * (j / 4))) & 3) << 4;
        let sc = (lo | hi) as i32 - 32;
        let d = d_all * sc as f32;
        if d != 0.0 {
            for ii in 0..16 {
                let q = nearest_int(values[16 * j + ii] / d).clamp(-4, 3);
                l[16 * j + ii] = (q + 4) as i8;
            }
        }
    }
    out[0..32].fill(0);
    let mut mask = 0usize;
    let mut hm = 1u8;
    for slot in l.iter_mut() {
        if *slot > 3 {
            out[mask] |= hm;
            *slot -= 4;
        }
        mask += 1;
        if mask == 32 {
            mask = 0;
            hm <<= 1;
        }
    }
    let lu = l.map(|v| v as u8);
    pack_2bit_quad(out, 32, &lu);
    Ok(())
}

/// `Q5_K`：`d`/`dmin`(各 f16) + `scales`(12B 6-bit) + `qh`(32B 第 5 位平面) + `qs`(128B 低 4 位)；
/// 176B/块。尺度/零点解包复用 Q4_K 的 `scale_min_k4`。
fn de_q5_k(block: &[u8], out: &mut [f32]) -> Result<()> {
    let d = read_f16(block, 0)?;
    let min = read_f16(block, 2)?;
    let scales = slice_at(block, 4, 12, "q5_K scales")?;
    let qh = slice_at(block, 16, 32, "q5_K qh")?;
    let ql = slice_at(block, 48, 128, "q5_K quants")?;
    let mut is = 0;
    let (mut u1, mut u2) = (1u8, 2u8);
    for chunk in 0..4 {
        let ((d1, m1), (d2, m2)) = pair_scale(d, min, scales, is);
        let base = chunk * 32;
        let out_base = chunk * 64;
        for l in 0..32 {
            let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
            let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
            out[out_base + l] = d1 * ((ql[base + l] & 0xF) + h1) as f32 - m1;
            out[out_base + 32 + l] = d2 * ((ql[base + l] >> 4) + h2) as f32 - m2;
        }
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
    Ok(())
}

/// K4 仿射超块骨架（Q4_K / Q5_K 共用）：8 组×32 联合尺度/零点搜索 → 12B 6-bit 尺度/零点 →
/// f16 `d`/`dmin` → 以反量化步长重算码位；末段码位落盘由 `pack` 决定，`NMAX` 为组内码域上界。
fn pack_k4_affine<const NMAX: u8>(
    values: &[f32],
    out: &mut [u8],
    pack: impl FnOnce(&mut [u8], &[u8; 256]),
) -> Result<()> {
    let mut l = [0u8; 256];
    let mut laux = [0u8; 32];
    let (mut scales, mut mins, mut weights) = ([0.0f32; 8], [0.0f32; 8], [0.0f32; 32]);
    for j in 0..8 {
        let x = &values[32 * j..32 * j + 32];
        let av_x = (x.iter().map(|v| v * v).sum::<f32>() / 32.0).sqrt();
        for (w, &v) in weights.iter_mut().zip(x) {
            *w = av_x + v.abs();
        }
        (scales[j], mins[j]) = make_qkx2_quants(
            x,
            &weights,
            &mut l[32 * j..32 * j + 32],
            &mut laux,
            NMAX as i32,
            -0.5,
            0.1,
            15,
            false,
        );
    }
    let max_scale = scales.iter().copied().fold(0.0, f32::max);
    let max_min = mins.iter().copied().fold(0.0, f32::max);
    let inv_scale = if max_scale > 0.0 {
        63.0 / max_scale
    } else {
        0.0
    };
    let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
    for j in 0..8 {
        let ls = clamp_code(inv_scale * scales[j], 63);
        let lm = clamp_code(inv_min * mins[j], 63);
        if j < 4 {
            out[4 + j] = ls;
            out[4 + j + 4] = lm;
        } else {
            out[4 + j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
            out[4 + j - 4] |= (ls >> 4) << 6;
            out[4 + j] |= (lm >> 4) << 6;
        }
    }
    write_f16(out, 0, max_scale / 63.0);
    write_f16(out, 2, max_min / 63.0);
    let d = read_f16(out, 0)?;
    let min = read_f16(out, 2)?;
    for j in 0..8 {
        let (sc, m) = scale_min_k4(j, &out[4..16]);
        let dl = d * sc as f32;
        if dl != 0.0 {
            let ml = min * m as f32;
            for ii in 0..32 {
                l[32 * j + ii] = clamp_code((values[32 * j + ii] + ml) / dl, NMAX);
            }
        }
    }
    pack(out, &l);
    Ok(())
}

/// `Q4_K` 打包：K4 仿射超块 + 单 nibble 权重落盘 `[16,144)`。
fn qu_q4_k(values: &[f32], out: &mut [u8]) -> Result<()> {
    pack_k4_affine::<15>(values, out, |out, l| {
        for chunk in (0..256).step_by(64) {
            for slot in 0..32 {
                let l1 = l[chunk + slot] & 0xF;
                let l2 = l[chunk + 32 + slot] & 0xF;
                out[16 + chunk / 2 + slot] = l1 | (l2 << 4);
            }
        }
    })
}

/// 单次加权最小二乘拟合：按 `iscale` 取整并夹到 `[-32,31]`，权重 `x²`（突出大幅值元素）；
/// 返回 `(Σw·x·l)²/Σw·l²` 能量与 LS 尺度 `Σw·x·l/Σw·l²`。能量最大等价于加权 MSE 最小。
fn q6_ls_fit(x: &[f32], iscale: f32) -> (f64, f32) {
    let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
    for &v in x {
        let q = nearest_int(iscale * v).clamp(-32, 31) as f32;
        let w = v * v;
        sumlx += w * v * q;
        suml2 += w * q * q;
    }
    if suml2 <= 0.0 {
        return (0.0, 0.0);
    }
    let energy = (sumlx as f64) * (sumlx as f64) / suml2 as f64;
    (energy, sumlx / suml2)
}

/// 对称 6-bit 分组量化（对齐 ggml `make_qx_quants` rmse_type=1）：以 `-32/max` 为基准，在 `±0.9`
/// 步内（步长 0.1）搜索加权 LS 最优组尺度，码域 `[-32,31]`；返回组尺度（`x ≈ scale·l`）。
/// 基准取绝对值最大的有符元素，全负组不会像参考实现那样被整体置零。
fn make_q6_quants(x: &[f32], l: &mut [i8]) -> f32 {
    let max = max_abs_signed(x);
    if max.abs() < 1e-8 {
        l.fill(0);
        return 0.0;
    }
    let (mut best_iscale, mut best, mut scale) = (-32.0 / max, 0.0f64, 0.0f32);
    for step in -9..=9 {
        let iscale = -(32.0 + 0.1 * step as f32) / max;
        let (energy, ls) = q6_ls_fit(x, iscale);
        if energy > best {
            best = energy;
            scale = ls;
            best_iscale = iscale;
        }
    }
    for (slot, &v) in l.iter_mut().zip(x) {
        *slot = nearest_int(best_iscale * v).clamp(-32, 31) as i8;
    }
    scale
}

/// `Q6_K` 打包：16 组×16 有符 6-bit，`ql`(128B 低 4 位) + `qh`(64B 高 2 位) + 16B i8 尺度 + f16 超块尺度；布局对齐 `de_q6_k`。
fn qu_q6_k(values: &[f32], out: &mut [u8]) -> Result<()> {
    let mut l = [0i8; 256];
    let mut scales = [0.0f32; 16];
    for ib in 0..16 {
        scales[ib] = make_q6_quants(
            &values[16 * ib..16 * ib + 16],
            &mut l[16 * ib..16 * ib + 16],
        );
    }
    let max_abs = scales.iter().copied().fold(0.0f32, |m, s| m.max(s.abs()));
    if max_abs < 1e-8 {
        out.fill(0);
        write_f16(out, 208, 0.0);
        return Ok(());
    }
    let max_scale = scales
        .iter()
        .copied()
        .fold(0.0f32, |m, s| if s.abs() == max_abs { s } else { m });
    let iscale = -128.0 / max_scale;
    write_f16(out, 208, 1.0 / iscale);
    let d = read_f16(out, 208)?;
    for ib in 0..16 {
        let sc = nearest_int(iscale * scales[ib]).clamp(-128, 127) as i8;
        out[192 + ib] = sc as u8;
        let dj = d * sc as f32;
        if dj != 0.0 {
            for ii in 0..16 {
                let q = nearest_int(values[16 * ib + ii] / dj).clamp(-32, 31);
                l[16 * ib + ii] = (q + 32) as i8;
            }
        }
    }
    for j in (0..256).step_by(128) {
        for slot in 0..32 {
            let q1 = (l[j + slot] & 0xF) as u8;
            let q2 = (l[j + slot + 32] & 0xF) as u8;
            let q3 = (l[j + slot + 64] & 0xF) as u8;
            let q4 = (l[j + slot + 96] & 0xF) as u8;
            out[j / 2 + slot] = q1 | (q3 << 4);
            out[j / 2 + 32 + slot] = q2 | (q4 << 4);
            let qh = ((l[j + slot] >> 4) & 3)
                | (((l[j + slot + 32] >> 4) & 3) << 2)
                | (((l[j + slot + 64] >> 4) & 3) << 4)
                | (((l[j + slot + 96] >> 4) & 3) << 6);
            out[128 + j / 4 + slot] = qh as u8;
        }
    }
    Ok(())
}

/// `Q5_K` 打包：K4 仿射超块 + 第 5 位平面 `[16,48)` + nibble 权重 `[48,176)`。
fn qu_q5_k(values: &[f32], out: &mut [u8]) -> Result<()> {
    pack_k4_affine::<31>(values, out, |out, l| {
        out[16..48].fill(0);
        let (mut u1, mut u2) = (1u8, 2u8);
        for chunk in (0..256).step_by(64) {
            for slot in 0..32 {
                let (l1, l2) = (l[chunk + slot], l[chunk + slot + 32]);
                out[16 + slot] |= (u1 * (l1 >> 4)) | (u2 * (l2 >> 4));
                out[48 + chunk / 2 + slot] = (l1 & 0xF) | ((l2 & 0xF) << 4);
            }
            u1 <<= 2;
            u2 <<= 2;
        }
    })
}

/// `Q8_K`：`d`(f32) + `qs`(256 i8) + `bsums`(16 i16，配对求和)；292B/块。
/// 解包只用尺度与量化权重，`bsums` 留做点积配对内核。
fn de_q8_k(block: &[u8], out: &mut [f32]) -> Result<()> {
    let d = read_f32(block, 0)?;
    let qs = slice_at(block, 4, 256, "q8_K quants")?;
    unpack_i8(d, qs, out);
    Ok(())
}

fn qu_q8_k(values: &[f32], out: &mut [u8]) -> Result<()> {
    let max = max_abs_signed(values);
    if max == 0.0 {
        out[0..292].fill(0);
        return Ok(());
    }
    let iscale = -127.0 / max;
    let mut sums = [0i32; 16];
    for (j, &v) in values.iter().enumerate() {
        let q = nearest_int(iscale * v).clamp(-127, 127) as i8;
        out[4 + j] = q as u8;
        sums[j / 16] += q as i32;
    }
    let d = 1.0 / iscale;
    out[0..4].copy_from_slice(&d.to_le_bytes());
    for (group, &sum) in sums.iter().enumerate() {
        out[260 + group * 2..262 + group * 2].copy_from_slice(&(sum as i16).to_le_bytes());
    }
    Ok(())
}

// ── 注册表 ──────────────────────────────────────────────────────────────

// 表序即厂商桥 `llm_mmq` 的量化族号（0 q8_0、1 q4_0、2 q4_1、3 q5_0、4 q5_1、5 q8_1、
// 6 q2_k、7 q3_k、8 q4_k、9 q5_k、10 q6_k、11 q8_k），与 registry.toml 量化内核的 dtypes
// 登记序一致；增删族须同步两侧并由 `family_id_follows_table_order` 对账。
static CODECS: [&'static dyn QuantCodec; 12] = [
    &legacy(
        DType::Q8_0,
        32,
        34,
        8,
        1,
        Layout::sym_i8(2, 32, None, 127.0),
    ),
    &legacy(DType::Q4_0, 32, 18, 4, 0, Layout::sym_nibble(2, 8.0, 8.0)),
    &legacy(DType::Q4_1, 32, 20, 4, 0, Layout::aff_nibble(4, 2, 15.0)),
    &legacy(
        DType::Q5_0,
        32,
        22,
        5,
        0,
        Layout::sym_five(2, 6, 16.0, 16.0),
    ),
    &legacy(DType::Q5_1, 32, 24, 5, 0, Layout::aff_five(4, 8, 2, 31.0)),
    &legacy(
        DType::Q8_1,
        32,
        36,
        8,
        1,
        Layout::sym_i8(4, 32, Some(2), 127.0),
    ),
    &custom(DType::Q2_K, 256, 84, 2, 0, de_q2_k, Some(qu_q2_k)),
    &custom(DType::Q3_K, 256, 110, 3, 0, de_q3_k, Some(qu_q3_k)),
    &custom(DType::Q4_K, 256, 144, 4, 0, de_q4_k, Some(qu_q4_k)),
    &custom(DType::Q5_K, 256, 176, 5, 0, de_q5_k, Some(qu_q5_k)),
    &custom(DType::Q6_K, 256, 210, 6, 0, de_q6_k, Some(qu_q6_k)),
    &custom(DType::Q8_K, 256, 292, 8, 1, de_q8_k, Some(qu_q8_k)),
];

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(dtype: DType, block: &[u8], out: &mut [f32]) {
        codec(dtype)
            .expect("registered codec")
            .dequant_block(block, out)
            .expect("dequant");
    }

    fn encode(dtype: DType, values: &[f32], block: &mut [u8]) {
        codec(dtype)
            .expect("registered codec")
            .quantize_block(values, block)
            .expect("quantize");
    }

    fn block_bytes_of(dtype: DType) -> usize {
        codec(dtype).expect("registered codec").block_bytes()
    }

    crate::rstest!(codec_block_metadata_registered, [] {
        let cases = [
            (DType::Q8_0, 32, 34),
            (DType::Q4_0, 32, 18),
            (DType::Q4_K, 256, 144),
            (DType::Q6_K, 256, 210),
            (DType::Q4_1, 32, 20),
            (DType::Q5_0, 32, 22),
            (DType::Q5_1, 32, 24),
            (DType::Q8_1, 32, 36),
            (DType::Q2_K, 256, 84),
            (DType::Q3_K, 256, 110),
            (DType::Q5_K, 256, 176),
            (DType::Q8_K, 256, 292),
        ];
        for (dtype, len, bytes) in cases {
            let codec = codec(dtype).expect("quant codec registered");
            assert_eq!(codec.block_len(), len);
            assert_eq!(codec.block_bytes(), bytes);
        }
        assert_eq!(DType::Q4_0.bits(), 4);
        assert_eq!(DType::Q6_K.bits(), 6);
        assert!(codec(DType::F32).is_none());
    });

    crate::rstest!(family_id_follows_table_order, [] {
        // 族号 = 表序 = 桥 llm_mmq 解码分支号；稠密精度无族号。
        let order = [
            DType::Q8_0,
            DType::Q4_0,
            DType::Q4_1,
            DType::Q5_0,
            DType::Q5_1,
            DType::Q8_1,
            DType::Q2_K,
            DType::Q3_K,
            DType::Q4_K,
            DType::Q5_K,
            DType::Q6_K,
            DType::Q8_K,
        ];
        for (id, dtype) in order.into_iter().enumerate() {
            assert_eq!(family_id(dtype), Some(id as i32), "{dtype}");
        }
        assert_eq!(family_id(DType::F32), None);
        assert_eq!(family_id(DType::F8E4M3), None);
    });

    crate::rstest!(quantize_rejects_non_finite, [] {
        // NaN / Inf 不允许经饱和转换静默归 0：打包前有限性预检硬失败。
        let codec = codec(DType::Q4_0).expect("codec");
        let mut values = vec![0.5f32; 32];
        values[3] = f32::NAN;
        let mut block = [0u8; 18];
        assert!(codec.quantize_block(&values, &mut block).is_err());
        values[3] = f32::INFINITY;
        assert!(codec.quantize_block(&values, &mut block).is_err());
    });

    crate::rstest!(q4_0_dequant_low_high_halves, [] {
        // d = 1.0（f16 0x3C00）；低 nibble 落前半，高 nibble 落后半。
        let mut block = [0u8; 18];
        write_f16(&mut block, 0, 1.0);
        block[2] = 0x8c; // 低 12 → elem0 = 4；高 8 → elem16 = 0
        block[3] = 0x25; // 低 5  → elem1 = −3；高 2 → elem17 = −6
        let mut out = [0.0f32; 32];
        decode(DType::Q4_0, &block, &mut out);
        assert!((out[0] - 4.0).abs() < 1e-6);
        assert!((out[1] + 3.0).abs() < 1e-6);
        assert!(out[16].abs() < 1e-6);
        assert!((out[17] + 6.0).abs() < 1e-6);
    });

    crate::rstest!(q8_0_dequant_signed_scale, [] {
        // d = 1.0；qs[0] = 2，qs[31] = −3（i8 0xFD）。
        let mut block = [0u8; 34];
        write_f16(&mut block, 0, 1.0);
        block[2] = 2;
        block[33] = 0xfd;
        let mut out = [0.0f32; 32];
        decode(DType::Q8_0, &block, &mut out);
        assert!((out[0] - 2.0).abs() < 1e-6);
        assert!((out[31] + 3.0).abs() < 1e-6);
    });

    crate::rstest!(q8_0_roundtrip_within_one_step, [] {
        let mut values = [0.0f32; 32];
        values[0] = 96.0;
        values[1] = -96.0;
        values[2] = 48.0;
        values[3] = -24.0;
        let mut packed = vec![0u8; 34];
        encode(DType::Q8_0, &values, &mut packed);
        let mut out = [0.0f32; 32];
        decode(DType::Q8_0, &packed, &mut out);
        let scale = 96.0 / 127.0;
        for i in 0..4 {
            assert!(
                (out[i] - values[i]).abs() <= scale + 1e-3,
                "out[{i}]={}",
                out[i]
            );
        }
    });

    crate::rstest!(q4_0_roundtrip_within_one_step, [] {
        let mut values = [0.0f32; 32];
        values[0] = 4.0;
        values[16] = -4.0;
        values[1] = 2.0;
        values[17] = -2.0;
        let mut packed = vec![0u8; 18];
        encode(DType::Q4_0, &values, &mut packed);
        let mut out = [0.0f32; 32];
        decode(DType::Q4_0, &packed, &mut out);
        let scale = 4.0 / 8.0;
        for &i in &[0, 16, 1, 17] {
            assert!(
                (out[i] - values[i]).abs() <= scale + 1e-3,
                "out[{i}]={}",
                out[i]
            );
        }
    });

    crate::rstest!(quantize_all_zero_stays_zero, [] {
        let mut packed = vec![0u8; 34];
        encode(DType::Q8_0, &[0.0; 32], &mut packed);
        let mut out = [0.0f32; 32];
        decode(DType::Q8_0, &packed, &mut out);
        assert!(out.iter().all(|value| value.abs() < 1e-7));
    });

    crate::rstest!(quantize_rejects_block_size_mismatch, [] {
        let codec = codec(DType::Q4_0).expect("q4_0");
        let mut packed = vec![0u8; 18];
        let result = codec.quantize_block(&[1.0, 2.0], &mut packed);
        assert!(matches!(result, Err(FrameError::InvalidState(_))));
    });

    crate::rstest!(dequant_entry_multi_block, [] {
        // 两个 Q8_0 块：d = 1.0，块内首元素 2、末元素 −3（i8 0xFD）。
        let mut packed = vec![0u8; 68];
        for block in 0..2 {
            let at = block * 34;
            write_f16(&mut packed, at, 1.0);
            packed[at + 2] = 2;
            packed[at + 33] = 0xfd;
        }
        let mut out = vec![0.0f32; 64];
        crate::dtype::codec::dequant(DType::Q8_0, &packed, &mut out).expect("dequant");
        assert!((out[0] - 2.0).abs() < 1e-6);
        assert!((out[31] + 3.0).abs() < 1e-6);
        assert!((out[32] - 2.0).abs() < 1e-6);
        assert!((out[63] + 3.0).abs() < 1e-6);
    });

    crate::rstest!(dequant_rejects_block_size_mismatch, [] {
        let codec = codec(DType::Q8_0).expect("q8_0");
        let mut out = [0.0f32; 32];
        let result = codec.dequant_block(&[0u8; 33], &mut out);
        assert!(matches!(result, Err(FrameError::InvalidState(_))));
    });

    crate::rstest!(dequant_rejects_truncated_packed, [] {
        let mut out = [0.0f32; 32];
        let result = crate::dtype::codec::dequant(DType::Q8_0, &[0u8; 33], &mut out);
        assert!(matches!(result, Err(FrameError::Format(_))));
    });

    crate::rstest!(q4_k_dequant_group_scale, [] {
        // d = 1.0，dmin = 0；0 号分组尺度 1、零点 0；qs[0] 低 nibble 4 → 权重 4。
        let mut block = vec![0u8; 144];
        write_f16(&mut block, 0, 1.0);
        block[4] = 1;
        block[16] = 0x04;
        let mut out = [0.0f32; 256];
        decode(DType::Q4_K, &block, &mut out);
        assert!((out[0] - 4.0).abs() < 1e-6);
        // 高 nibble 属 1 号分组，尺度为 0 → 权重 0。
        assert!(out[32].abs() < 1e-6);
    });

    crate::rstest!(q6_k_dequant_signed_mapping, [] {
        // d = 1.0，0 号分组尺度 1；ql/qh 全 0 → 6-bit 码 0 映射到 −32。
        let mut block = vec![0u8; 210];
        write_f16(&mut block, 208, 1.0);
        block[192] = 1;
        block[194] = 1;
        let mut out = [0.0f32; 256];
        decode(DType::Q6_K, &block, &mut out);
        assert!((out[0] + 32.0).abs() < 1e-6);
        assert!((out[32] + 32.0).abs() < 1e-6);
    });

    crate::rstest!(q4_1_dequant_low_high_nibbles, [] {
        // d = 1.0，m = 0；qs[0] 低 nibble 4 → elem0，高 nibble 2 → elem16。
        let mut block = vec![0u8; 20];
        write_f16(&mut block, 0, 1.0);
        block[4] = 0x24;
        let mut out = [0.0f32; 32];
        decode(DType::Q4_1, &block, &mut out);
        assert!((out[0] - 4.0).abs() < 1e-6);
        assert!((out[16] - 2.0).abs() < 1e-6);
    });

    crate::rstest!(q8_1_dequant_signed, [] {
        let mut block = vec![0u8; 36];
        write_f16(&mut block, 0, 1.0);
        block[4] = 2;
        block[35] = 0xfd;
        let mut out = [0.0f32; 32];
        decode(DType::Q8_1, &block, &mut out);
        assert!((out[0] - 2.0).abs() < 1e-6);
        assert!((out[31] + 3.0).abs() < 1e-6);
    });

    crate::rstest!(q5_0_dequant_fifth_bit, [] {
        // d = 1.0；qs[0] 低 4 位 3，qh 第 0 位置 1 → x0 = 19 − 16 = 3。
        let mut block = vec![0u8; 22];
        write_f16(&mut block, 0, 1.0);
        block[2] = 1; // qh bit0
        block[6] = 0x03;
        let mut out = [0.0f32; 32];
        decode(DType::Q5_0, &block, &mut out);
        assert!((out[0] - 3.0).abs() < 1e-6);
    });

    crate::rstest!(legacy_quant_roundtrip_one_step, [] {
        let values = [4.0f32, -4.0, 2.0, -2.0, 1.0, -1.0, 3.0, -3.0];
        for dtype in [DType::Q4_1, DType::Q5_0, DType::Q5_1, DType::Q8_1] {
            let codec = codec(dtype).expect("registered codec");
            let mut block = vec![0u8; codec.block_bytes()];
            let mut full = [0.0f32; 32];
            full[..8].copy_from_slice(&values);
            encode(dtype, &full, &mut block);
            let mut out = [0.0f32; 32];
            decode(dtype, &block, &mut out);
            let step = match dtype {
                DType::Q4_1 => 4.0 / 15.0,
                DType::Q5_0 | DType::Q5_1 => 4.0 / 16.0,
                _ => 4.0 / 127.0,
            };
            for (i, &value) in values.iter().enumerate() {
                assert!(
                    (out[i] - value).abs() <= step + 1e-3,
                    "{dtype:?} out[{i}]={}",
                    out[i]
                );
            }
        }
    });

    crate::rstest!(kquant_roundtrip_zero_block, [] {
        for dtype in [DType::Q2_K, DType::Q3_K, DType::Q4_K, DType::Q5_K, DType::Q6_K, DType::Q8_K] {
            let codec = codec(dtype).expect("registered codec");
            let mut block = vec![0u8; codec.block_bytes()];
            encode(dtype, &[0.0; 256], &mut block);
            let mut out = [0.0f32; 256];
            decode(dtype, &block, &mut out);
            assert!(out.iter().all(|value| value.abs() < 1e-6), "{dtype:?}");
        }
    });

    crate::rstest!(kquant_roundtrip_reconstructs_pattern, [] {
        let mut values = [0.0f32; 256];
        for (i, slot) in values.iter_mut().enumerate() {
            *slot = ((i % 17) as f32 - 8.0) * 0.25;
        }
        let amp = values.iter().map(|v| v.abs()).fold(0.0, f32::max);
        for dtype in [DType::Q2_K, DType::Q3_K, DType::Q4_K, DType::Q5_K, DType::Q6_K, DType::Q8_K] {
            let codec = codec(dtype).expect("registered codec");
            let mut block = vec![0u8; codec.block_bytes()];
            encode(dtype, &values, &mut block);
            let mut out = [0.0f32; 256];
            decode(dtype, &block, &mut out);
            let max_err = values
                .iter()
                .zip(out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(
                max_err <= 0.6 * amp + 1e-3,
                "{dtype:?} max_err={max_err} amp={amp}"
            );
        }
    });

    crate::rstest!(extended_codec_metadata_byte_len, [] {
        assert_eq!(DType::Q8_K.byte_len(256), 292);
        assert_eq!(DType::Q2_K.byte_len(512), 168);
        assert_eq!(DType::Q5_1.byte_len(32), 24);
        assert_eq!(DType::Q8_1.scalar_bytes(), 1);
        assert_eq!(DType::Q5_0.scalar_bytes(), 0);
    });

    crate::rstest!(dequant_entry_rejects_output_length_mismatch, [] {
        // 一块 Q8_0 期望还原 32 个 f32；输出缓冲长度不符即形状错误，不解包。
        let packed = vec![0u8; 34];
        let mut out = [0.0f32; 31];
        let result = crate::dtype::codec::dequant(DType::Q8_0, &packed, &mut out);
        assert!(matches!(result, Err(FrameError::ShapeMismatch { .. })));
    });

    crate::rstest!(codec_metadata_bits_and_scalar_bytes_full_table, [] {
        let cases = [
            (DType::Q8_0, 8, 1),
            (DType::Q4_0, 4, 0),
            (DType::Q4_K, 4, 0),
            (DType::Q6_K, 6, 0),
            (DType::Q4_1, 4, 0),
            (DType::Q5_0, 5, 0),
            (DType::Q5_1, 5, 0),
            (DType::Q8_1, 8, 1),
            (DType::Q2_K, 2, 0),
            (DType::Q3_K, 3, 0),
            (DType::Q5_K, 5, 0),
            (DType::Q8_K, 8, 1),
        ];
        for (dtype, bits, scalar) in cases {
            let codec = codec(dtype).expect("quant codec registered");
            assert_eq!(codec.weight_bits(), bits, "{dtype:?} weight bits");
            assert_eq!(codec.scalar_bytes(), scalar, "{dtype:?} scalar bytes");
        }
    });

    crate::rstest!(codec_none_for_non_quantized_dtypes, [] {
        for dtype in [
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::I8,
            DType::U8,
            DType::Bool,
        ] {
            assert!(codec(dtype).is_none(), "{dtype:?} must not carry a quant codec");
        }
    });

    crate::rstest!(q5_1_affine_dequant_mapping, [] {
        // d = 1.0，零点 m = 0；qh 高位平面全 0，qs[0] 低 nibble 4、高 nibble 2。
        let mut block = vec![0u8; 24];
        write_f16(&mut block, 0, 1.0);
        write_f16(&mut block, 2, 0.0);
        block[8] = 0x24;
        let mut out = [0.0f32; 32];
        decode(DType::Q5_1, &block, &mut out);
        assert!((out[0] - 4.0).abs() < 1e-6);
        assert!((out[16] - 2.0).abs() < 1e-6);
    });

    crate::rstest!(quantize_dequant_batch_roundtrip_packable_families, [] {
        // 已实现块内量化的 12 族：批量打包 → 解码闭环，回环值落在量化误差宽限内。
        let packable = [
            DType::Q8_0,
            DType::Q4_0,
            DType::Q4_1,
            DType::Q5_0,
            DType::Q5_1,
            DType::Q8_1,
            DType::Q2_K,
            DType::Q3_K,
            DType::Q4_K,
            DType::Q5_K,
            DType::Q6_K,
            DType::Q8_K,
        ];
        for dtype in packable {
            let codec = codec(dtype).expect("registered");
            let block_len = codec.block_len();
            let values: Vec<f32> = (0..block_len * 2)
                .map(|i| ((i * 7) % 13) as f32 / 13.0 - 0.5)
                .collect();
            let packed = crate::dtype::codec::quantize(dtype, &values)
                .expect("packable family must encode");
            let blocks = packed.len() / block_bytes_of(dtype);
            assert_eq!(blocks, 2, "{dtype:?} block count");
            let mut out = vec![0.0f32; block_len * 2];
            crate::dtype::codec::dequant(dtype, &packed, &mut out)
                .expect("packed round-trips decode");
            for (orig, back) in values.iter().zip(out.iter()) {
                assert!((orig - back).abs() < 0.25, "{dtype:?} {orig}->{back}");
            }
        }
    });

    /// 确定性权重信号：伪高弦混合 × 慢变包络，使超块内各组幅值不均，压测超块尺度与组尺度量化。
    fn precision_signal(blocks: usize) -> Vec<f32> {
        (0..256 * blocks)
            .map(|i| {
                let t = i as f32;
                let envelope = 1.0 + 0.9 * (t * 0.021).sin();
                let wave = 0.7 * (t * 0.371).sin() + 0.3 * (t * 1.137).sin() * (t * 0.043).cos();
                wave * envelope * (1.0 + 3.0 * (i / 256) as f32 / blocks as f32)
            })
            .collect()
    }

    /// 量化 SQNR（dB）：`10·log10(Σx² / Σ(x−x̂)²)`。
    fn sqnr_db(x: &[f32], y: &[f32]) -> f64 {
        let signal = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>();
        let noise = x
            .iter()
            .zip(y)
            .map(|(a, b)| ((*a - *b) as f64) * ((*a - *b) as f64))
            .sum::<f64>();
        10.0 * (signal / noise).log10()
    }

    crate::rstest!(kquant_precision_floor_per_family, [] {
        // 12 族打包精度底线（实测 −1 dB 余量）：逐族 SQNR 不低于登记值，锁定尺度搜索与码位映射不退化。
        let floors: [(DType, f64); 12] = [
            (DType::Q8_0, 47.5),
            (DType::Q4_0, 22.5),
            (DType::Q4_1, 23.5),
            (DType::Q5_0, 28.5),
            (DType::Q5_1, 29.5),
            (DType::Q8_1, 47.5),
            (DType::Q2_K, 11.5),
            (DType::Q3_K, 17.0),
            (DType::Q4_K, 24.0),
            (DType::Q5_K, 30.0),
            (DType::Q6_K, 36.5),
            (DType::Q8_K, 43.5),
        ];
        let x = precision_signal(8);
        for (dtype, floor) in floors {
            let packed = quantize(dtype, &x).expect("packable family must encode");
            let mut y = vec![0.0f32; x.len()];
            dequant(dtype, &packed, &mut y).expect("packed round-trips decode");
            let db = sqnr_db(&x, &y);
            assert!(db >= floor, "{dtype:?} sqnr {db:.2} dB < floor {floor} dB");
        }
    });

    crate::rstest!(quantize_entry_rejects_non_integer_blocks, [] {
        // 元素数不足一块时显式形状错误，不静默截断尾部。
        let values = vec![0.1f32; 31];
        let result = crate::dtype::codec::quantize(DType::Q8_0, &values);
        assert!(matches!(result, Err(FrameError::Format { .. })));
    });
}
