//! 宿主 lowering 后端：通过良构审计的 tile 内核降为自描述字节码，宿主解释器逐语句执行。
//!
//! [`ReferenceTileLowering`] 把 [`TileKernel`] 序列化为 blob（`CompiledKernel`），
//! [`TileProgram`] 从 blob 解码并解释执行：Gemm 复用参考矩阵乘、Compute 映射参考
//! 标量算子、循环顺序解释（流水注解只校验不加速）。设备侧映像 / 发射调度仍属
//! P2 后端边界；本后端让 DSL 闭环到「描述 → 执行 → 对拍」，不再只验证不执行。

use super::desc::{MemLevel, ScheduleAnnot, TileBinding, TileDim};
use super::dsl::{CompiledKernel, ReduceKind, TileKernel, TileLowering, TileStmt};
use crate::dtype::DType;
use crate::identity::Framework;
use crate::prof::operator::OpKind;
use crate::reference::host::{self, Slice};
use crate::shape::Shape;
use crate::std::error::{FrameError, Result};
use crate::storage::Storage;
use crate::tensor::TensorView;
use std::collections::{HashMap, HashSet};

/// 宿主（reference）lowering：DSL 描述 → 自描述字节码；目标框架固定 native。
#[derive(Clone, Copy, Debug, Default)]
pub struct ReferenceTileLowering;

impl TileLowering for ReferenceTileLowering {
    fn target(&self) -> Framework {
        Framework::native()
    }

    fn lower(&self, kernel: &TileKernel) -> Result<CompiledKernel> {
        kernel.validate()?;
        Ok(CompiledKernel {
            name: kernel.name.clone(),
            entry: kernel.name.clone(),
            blob: encode_kernel(kernel)?,
            framework: Framework::native(),
        })
    }
}

/// 宿主执行程序：从 lowered 字节码解码内核，按名绑定输入视图后逐语句解释执行（f32）。
pub struct TileProgram {
    kernel: TileKernel,
}

impl TileProgram {
    /// 从编译产物装载；框架不符 / 名称不一致 / 字节码损坏 / 内核不良构均拒绝。
    pub fn load(compiled: &CompiledKernel) -> Result<Self> {
        if compiled.framework != Framework::native() {
            return Err(FrameError::InvalidState(format!(
                "host tile program requires native framework, got {:?}",
                compiled.framework
            )));
        }
        let kernel = decode_kernel(&compiled.blob)?;
        if kernel.name != compiled.name {
            return Err(FrameError::InvalidState(
                "host tile blob name mismatch".into(),
            ));
        }
        kernel.validate()?;
        Ok(Self { kernel })
    }

    /// 底层内核描述（取证口径）。
    pub fn kernel(&self) -> &TileKernel {
        &self.kernel
    }

    /// 执行内核：输入视图按 [`TileKernel::inputs`] 名字顺序绑定（f32），输出按
    /// [`TileKernel::outputs`] 名字顺序回装为 CPU 主机视图。
    pub fn run(&self, inputs: &[TensorView]) -> Result<Vec<TensorView>> {
        if inputs.len() != self.kernel.inputs.len() {
            return Err(FrameError::InvalidState(format!(
                "host tile run expects {} inputs, got {}",
                self.kernel.inputs.len(),
                inputs.len()
            )));
        }
        let mut bufs: HashMap<String, TileBuf> = HashMap::new();
        for (binding, view) in self.kernel.inputs.iter().zip(inputs) {
            let elems = host::read_view::<f32>(view)
                .map_err(|e| {
                    FrameError::InvalidState(format!("input {} unreadable: {e}", binding.name))
                })?
                .elems;
            if elems.len() != binding.numel_checked()? {
                return Err(FrameError::InvalidState(format!(
                    "input {} numel {} != binding {}",
                    binding.name,
                    elems.len(),
                    binding.numel_checked()?
                )));
            }
            bufs.insert(
                binding.name.clone(),
                TileBuf {
                    dims: vec![binding.rows, binding.cols],
                    data: elems,
                },
            );
        }
        for binding in &self.kernel.outputs {
            let numel = binding.numel_checked()?;
            bufs.insert(
                binding.name.clone(),
                TileBuf {
                    dims: vec![binding.rows, binding.cols],
                    data: vec![0.0f32; numel],
                },
            );
        }
        exec_stmts(&self.kernel.stmts, &mut bufs)?;
        let mut outs = Vec::with_capacity(self.kernel.outputs.len());
        for binding in &self.kernel.outputs {
            let buf = bufs
                .get(&binding.name)
                .expect("输出绑定已预分配，语句执行不删缓冲");
            let storage =
                Storage::from_host_f32(buf.data.clone(), crate::identity::DeviceId::cpu());
            outs.push(TensorView::contiguous(
                storage,
                Shape::new(&[binding.rows, binding.cols]),
            )?);
        }
        Ok(outs)
    }
}

/// 宿主符号表缓冲：行主序 f32 + 形状（含 1 维，与 TileDim 直译一致）。
#[derive(Clone)]
struct TileBuf {
    dims: Vec<usize>,
    data: Vec<f32>,
}

impl TileBuf {
    fn numel(&self) -> usize {
        self.data.len()
    }
}

/// Parallel 并行执行模式：累加归约（body 对循环外缓冲的写全部为累加器）或顺序降级。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParMode {
    /// 每线程私有缓冲跑一段迭代，退出后按 Sum 合并累加器（浮点加法重排，容差见对拍）。
    Accumulate,
    /// body 含非累加写（Clear / Copy / Reduce / 非 Add 覆盖写），顺序解释保持串行语义。
    Sequential,
}

/// 判定 Parallel body 的并行模式：写集（Gemm c、Compute dst、Copy dst、Clear buf、
/// Reduce dst）中落在循环外缓冲（不在 body 内 Alloc 集）的写，必须全部是累加器语义
/// （Gemm 累加 c += a·b；Add 且 dst ∈ srcs 即 dst += src1），否则顺序降级。
fn par_mode(body: &[TileStmt]) -> ParMode {
    fn visit(stmts: &[TileStmt], body_allocs: &HashSet<String>) -> bool {
        stmts.iter().all(|s| match s {
            // Gemm c 为累加器语义（c += a·b），写循环外缓冲合法。
            TileStmt::Gemm { .. } => true,
            TileStmt::Compute { op, dst, srcs, .. } => {
                body_allocs.contains(dst) || (*op == OpKind::Add && srcs.iter().any(|s| s == dst))
            }
            TileStmt::Copy { dst, .. } | TileStmt::Clear { buf: dst } => body_allocs.contains(dst),
            TileStmt::Reduce { dst, .. } => body_allocs.contains(dst),
            TileStmt::Parallel { body, .. } | TileStmt::Pipelined { body, .. } => {
                visit(body, body_allocs)
            }
            TileStmt::Alloc { .. } => true,
        })
    }
    if visit(body, &allocs_of(body)) {
        ParMode::Accumulate
    } else {
        ParMode::Sequential
    }
}

/// 语句序列（递归）内的 Alloc 名集。
fn allocs_of(stmts: &[TileStmt]) -> HashSet<String> {
    let mut set = HashSet::new();
    fn visit(stmts: &[TileStmt], set: &mut HashSet<String>) {
        for s in stmts {
            match s {
                TileStmt::Alloc { name, .. } => {
                    set.insert(name.clone());
                }
                TileStmt::Parallel { body, .. } | TileStmt::Pipelined { body, .. } => {
                    visit(body, set)
                }
                _ => {}
            }
        }
    }
    visit(stmts, &mut set);
    set
}

/// body 写循环外缓冲的累加器名集（并行合并时按这些名字 Sum 汇总）。
fn par_writes(body: &[TileStmt], allocs_before: &HashSet<String>) -> HashSet<String> {
    let body_allocs = allocs_of(body);
    let mut writes = HashSet::new();
    fn visit(
        stmts: &[TileStmt],
        body_allocs: &HashSet<String>,
        allocs_before: &HashSet<String>,
        writes: &mut HashSet<String>,
    ) {
        for s in stmts {
            match s {
                TileStmt::Gemm { c, .. } => {
                    if !body_allocs.contains(c) && allocs_before.contains(c) {
                        writes.insert(c.clone());
                    }
                }
                TileStmt::Compute { op, dst, srcs, .. } => {
                    if !body_allocs.contains(dst)
                        && *op == OpKind::Add
                        && srcs.iter().any(|s| s == dst)
                        && allocs_before.contains(dst)
                    {
                        writes.insert(dst.clone());
                    }
                }
                TileStmt::Parallel { body, .. } | TileStmt::Pipelined { body, .. } => {
                    visit(body, body_allocs, allocs_before, writes)
                }
                _ => {}
            }
        }
    }
    visit(body, &body_allocs, allocs_before, &mut writes);
    writes
}

/// 语句序列执行：`Parallel` 先做并行性判定——累加归约模式走真实多线程（每线程私有
/// 缓冲表跑一段迭代、退出后 Sum 合并累加器），否则顺序解释（与旧语义逐位一致）。
/// 其它语句（含 `Pipelined`，软件流水注解仍只校验不加速）原样顺序执行。
fn exec_stmts(stmts: &[TileStmt], bufs: &mut HashMap<String, TileBuf>) -> Result<()> {
    let mut allocs_before: HashSet<String> = HashSet::new();
    for stmt in stmts {
        if let TileStmt::Parallel { range, body, .. } = stmt {
            if par_mode(body) == ParMode::Accumulate {
                exec_parallel(*range, body, bufs, &allocs_before)?;
                continue;
            }
        }
        if let TileStmt::Alloc { name, .. } = stmt {
            allocs_before.insert(name.clone());
        }
        exec_stmt(stmt, bufs)?;
    }
    Ok(())
}

/// 累加归约并行执行：写集缓冲清零后（增量语义）按 range 分片给 N 个线程，每线程深拷贝
/// 入环前缓冲表（循环外缓冲只读，body 不写——判定保证）跑自己的迭代段，退出后主线程
/// 把各线程的累加器 Sum 合并。线程数取 min(range.len(), 逻辑核数, 8)。
fn exec_parallel(
    range: (usize, usize),
    body: &[TileStmt],
    bufs: &mut HashMap<String, TileBuf>,
    allocs_before: &HashSet<String>,
) -> Result<()> {
    let writes = par_writes(body, allocs_before);
    for name in &writes {
        bufs.get_mut(name)
            .ok_or_else(|| FrameError::InvalidState(format!("par write buf `{name}` absent")))?
            .data
            .fill(0.0);
    }
    let n = range.1.saturating_sub(range.0);
    if n == 0 {
        return Ok(());
    }
    let threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(2)
        .min(n)
        .min(8);
    let parts = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let lo = range.0 + n * t / threads;
            let hi = range.0 + n * (t + 1) / threads;
            let outer = &*bufs;
            handles.push(s.spawn(move || -> Result<HashMap<String, TileBuf>> {
                let mut local = outer.clone();
                for _ in lo..hi {
                    for inner in body {
                        exec_stmt(inner, &mut local)?;
                    }
                }
                Ok(local)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("par worker panicked"))
            .collect::<Result<Vec<_>>>()
    })?;
    for local in parts {
        for name in &writes {
            let acc = bufs.get_mut(name).expect("par write buf pre-checked");
            let part = local
                .get(name)
                .ok_or_else(|| FrameError::InvalidState(format!("par part buf `{name}` absent")))?;
            for (a, p) in acc.data.iter_mut().zip(part.data.iter()) {
                *a += p;
            }
        }
    }
    Ok(())
}

/// 单条语句解释执行；缓冲表原地更新。
fn exec_stmt(stmt: &TileStmt, bufs: &mut HashMap<String, TileBuf>) -> Result<()> {
    match stmt {
        TileStmt::Alloc { name, dims, .. } => {
            let numel = dims.numel_checked()?;
            let mut shape = vec![dims.m, dims.n];
            if dims.k != 1 {
                shape.push(dims.k);
            }
            bufs.insert(
                name.clone(),
                TileBuf {
                    dims: shape,
                    data: vec![0.0f32; numel],
                },
            );
        }
        TileStmt::Copy {
            src,
            dst,
            src_tile,
            dst_tile,
        } => {
            let n = src_tile.numel_checked()?;
            if dst_tile.numel_checked()? != n {
                return Err(FrameError::InvalidState(format!(
                    "copy tile numel mismatch {src}->{dst}"
                )));
            }
            if src == dst {
                let buf = bufs
                    .get(src)
                    .ok_or_else(|| FrameError::InvalidState(format!("copy buf `{src}` absent")))?;
                if buf.numel() < n {
                    return Err(FrameError::InvalidState(format!(
                        "copy buf `{src}` numel {} < tile {n}",
                        buf.numel()
                    )));
                }
                return Ok(()); // 自拷贝无操作
            }
            let [from, to] = bufs.get_disjoint_mut([src.as_str(), dst.as_str()]);
            let (from, to) = match (from, to) {
                (Some(from), Some(to)) => (from, to),
                _ => {
                    return Err(FrameError::InvalidState(format!(
                        "copy src/dst `{src}`/`{dst}` absent"
                    )))
                }
            };
            if from.numel() < n {
                return Err(FrameError::InvalidState(format!(
                    "copy src `{src}` numel {} < tile {n}",
                    from.numel()
                )));
            }
            if to.numel() < n {
                return Err(FrameError::InvalidState(format!(
                    "copy dst `{dst}` numel {} < tile {n}",
                    to.numel()
                )));
            }
            // 宿主轨块拷贝：行主序前缀搬运（无偏移/步长字段，块定位由真实后端推导）。
            to.data[..n].copy_from_slice(&from.data[..n]);
        }
        TileStmt::Gemm { a, b, c } => {
            let (a_buf, b_buf) = {
                let get = |name: &str| -> Result<&TileBuf> {
                    bufs.get(name).ok_or_else(|| {
                        FrameError::InvalidState(format!("gemm operand `{name}` absent"))
                    })
                };
                (get(a)?, get(b)?)
            };
            let (m, _k, n) = gemm_shape(a_buf, b_buf)?;
            let prod = host::matmul::<f32>(&slice_of(a_buf), &slice_of(b_buf))?;
            let c_buf = bufs
                .get_mut(c)
                .ok_or_else(|| FrameError::InvalidState(format!("gemm dst `{c}` absent")))?;
            if c_buf.dims != vec![m, n] {
                return Err(FrameError::InvalidState(format!(
                    "gemm dst `{c}` dims {:?} != [{m}, {n}]",
                    c_buf.dims
                )));
            }
            // 累加语义（fragment 累加器）：与 Clear + 流水循环的标准用法一致。
            for (acc, v) in c_buf.data.iter_mut().zip(prod.iter()) {
                *acc += v;
            }
        }
        TileStmt::Reduce { dst, dim, kind } => {
            let buf = bufs
                .get_mut(dst)
                .ok_or_else(|| FrameError::InvalidState(format!("reduce dst `{dst}` absent")))?;
            reduce_in_place(buf, *dim, *kind)?;
        }
        TileStmt::Clear { buf } => {
            let slot = bufs
                .get_mut(buf)
                .ok_or_else(|| FrameError::InvalidState(format!("clear buf `{buf}` absent")))?;
            slot.data.fill(0.0);
        }
        TileStmt::Compute { op, dst, srcs } => {
            let src_bufs: Vec<&TileBuf> = srcs
                .iter()
                .map(|name| {
                    bufs.get(name).ok_or_else(|| {
                        FrameError::InvalidState(format!("compute src `{name}` absent"))
                    })
                })
                .collect::<Result<_>>()?;
            let out = compute_op(op, &src_bufs)?;
            let slot = bufs
                .get_mut(dst)
                .ok_or_else(|| FrameError::InvalidState(format!("compute dst `{dst}` absent")))?;
            slot.data = out.elems;
            slot.dims = out.dims;
        }
        TileStmt::Parallel { range, body, .. } | TileStmt::Pipelined { range, body, .. } => {
            for _ in range.0..range.1 {
                for inner in body {
                    exec_stmt(inner, bufs)?;
                }
            }
        }
    }
    Ok(())
}

/// GEMM 形状推导：`a[m,k] · b[k,n] → c[m,n]`；rank 与内维不齐拒绝。
fn gemm_shape(a: &TileBuf, b: &TileBuf) -> Result<(usize, usize, usize)> {
    gemm_shape_dims(&a.dims, &b.dims)
}

/// GEMM 形状推导（dim 切片版）：宿主 / 设备映像后端共用。
pub(crate) fn gemm_shape_dims(a: &[usize], b: &[usize]) -> Result<(usize, usize, usize)> {
    if a.len() != 2 || b.len() != 2 {
        return Err(FrameError::InvalidState(
            "host tile gemm requires rank-2 operands".into(),
        ));
    }
    let (m, k) = (a[0], a[1]);
    let (k2, n) = (b[0], b[1]);
    if k != k2 {
        return Err(FrameError::InvalidState(format!(
            "host tile gemm inner dim mismatch {k} != {k2}"
        )));
    }
    Ok((m, k, n))
}

fn slice_of(buf: &TileBuf) -> Slice<f32> {
    Slice {
        dims: buf.dims.clone(),
        elems: buf.data.clone(),
    }
}

/// 沿指定轴原地归约：行主序跨步实现，轴去除后形状压缩一维。
fn reduce_in_place(buf: &mut TileBuf, dim: usize, kind: ReduceKind) -> Result<()> {
    if buf.dims.len() <= 1 {
        return Err(FrameError::InvalidState(
            "host tile reduce requires rank >= 2".into(),
        ));
    }
    if dim >= buf.dims.len() {
        return Err(FrameError::InvalidState(format!(
            "reduce dim {dim} out of rank {}",
            buf.dims.len()
        )));
    }
    let d = buf.dims.remove(dim);
    if d == 0 {
        return Err(FrameError::InvalidState("reduce axis empty".into()));
    }
    let orig_rank = buf.dims.len() + 1;
    let out_numel = buf.data.len() / d;
    let mut out = Vec::with_capacity(out_numel);
    for flat in 0..out_numel {
        // 已去轴形状上的行主序坐标展开。
        let mut coord = vec![0usize; buf.dims.len()];
        let mut rem = flat;
        for (i, &size) in buf.dims.iter().enumerate().rev() {
            coord[i] = rem % size;
            rem /= size;
        }
        // 映射回原轴序（dim 处插 0）计算基址；dim 轴步长在 Horner 累积中顺带取出。
        let mut base = 0usize;
        let mut step = 0usize;
        let mut after = 1usize;
        for j in (0..orig_rank).rev() {
            let size = if j == dim {
                d
            } else if j < dim {
                buf.dims[j]
            } else {
                buf.dims[j - 1]
            };
            let c = if j == dim {
                0
            } else if j < dim {
                coord[j]
            } else {
                coord[j - 1]
            };
            base += c * after;
            if j == dim {
                step = after;
            }
            after *= size;
        }
        let mut acc: Option<f32> = None;
        for j in 0..d {
            let v = buf.data[base + j * step];
            acc = Some(match (acc, kind) {
                (None, _) => v,
                (Some(prev), ReduceKind::Sum) => prev + v,
                (Some(prev), ReduceKind::Max) => prev.max(v),
                (Some(prev), ReduceKind::Min) => prev.min(v),
            });
        }
        out.push(acc.unwrap_or(0.0));
    }
    buf.data = out;
    Ok(())
}

/// Compute 算子映射：单源激活（Silu/Gelu/Softplus/Sigmoid/HeavyTail/Sqrt/Recip）与双源
/// 代数（Add/Sub/Mul/Maximum/ClampMax）落参考实现同数学；其余诚实拒绝。
fn compute_op(op: &OpKind, srcs: &[&TileBuf]) -> Result<Slice<f32>> {
    let single = |f: fn(&Slice<f32>) -> Vec<f32>| -> Result<Slice<f32>> {
        let x = srcs
            .first()
            .ok_or_else(|| FrameError::InvalidState("compute needs a source".into()))?;
        Ok(Slice {
            dims: x.dims.clone(),
            elems: f(&slice_of(x)),
        })
    };
    match (op, srcs.len()) {
        (OpKind::Silu, 1) => single(host::silu),
        (OpKind::Gelu, 1) => single(host::gelu),
        (OpKind::Softplus, 1) => single(host::softplus),
        (OpKind::Sigmoid, 1) => single(host::sigmoid),
        (OpKind::HeavyTail, 1) => single(host::heavy_tail),
        // 与 reference RefSqrt/RefRecip 同数学：`sqrt`、`1/x`（f32 特化）。
        (OpKind::Sqrt, 1) => single(|x| x.elems.iter().map(|&v| v.sqrt()).collect()),
        (OpKind::Recip, 1) => single(|x| x.elems.iter().map(|&v| 1.0 / v).collect()),
        (OpKind::Add, 2) => host::binary(&slice_of(srcs[0]), &slice_of(srcs[1]), |a, b| a + b),
        (OpKind::Sub, 2) => host::binary(&slice_of(srcs[0]), &slice_of(srcs[1]), |a, b| a - b),
        (OpKind::Mul, 2) => host::binary(&slice_of(srcs[0]), &slice_of(srcs[1]), |a, b| a * b),
        (OpKind::Maximum, 2) => {
            host::binary(&slice_of(srcs[0]), &slice_of(srcs[1]), |a, b| a.max(b))
        }
        // 与 reference RefClampMax 同数学：`min(x, cap)`。
        (OpKind::ClampMax, 2) => {
            host::binary(&slice_of(srcs[0]), &slice_of(srcs[1]), |a, b| a.min(b))
        }
        (other, arity) => Err(FrameError::chained(
            format!("host tile compute {other:?} with {arity} sources"),
            FrameError::unsupported(crate::identity::DeviceId::cpu()),
        )),
    }
}

// ── 自描述字节码 codec（无外部序列化依赖；所有整数小端定宽 u32）──────────

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn get_u32(bytes: &[u8], pos: &mut usize) -> Result<u32> {
    let end = pos
        .checked_add(4)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| FrameError::InvalidState("host tile blob truncated".into()))?;
    let v = u32::from_le_bytes(bytes[*pos..end].try_into().expect("4-byte window"));
    *pos = end;
    Ok(v)
}

fn usize_u32(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| FrameError::InvalidState("host tile value exceeds u32".into()))
}

fn put_str(out: &mut Vec<u8>, s: &str) -> Result<()> {
    put_u32(out, usize_u32(s.len())?);
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

fn get_str(bytes: &[u8], pos: &mut usize) -> Result<String> {
    let len = get_u32(bytes, pos)? as usize;
    let end = pos
        .checked_add(len)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| FrameError::InvalidState("host tile blob truncated".into()))?;
    let s = String::from_utf8(bytes[*pos..end].to_vec())
        .map_err(|_| FrameError::InvalidState("host tile blob invalid utf-8".into()))?;
    *pos = end;
    Ok(s)
}

fn put_dim(out: &mut Vec<u8>, dim: TileDim) -> Result<()> {
    put_u32(out, usize_u32(dim.m)?);
    put_u32(out, usize_u32(dim.n)?);
    put_u32(out, usize_u32(dim.k)?);
    Ok(())
}

fn get_dim(bytes: &[u8], pos: &mut usize) -> Result<TileDim> {
    TileDim::checked(
        get_u32(bytes, pos)? as usize,
        get_u32(bytes, pos)? as usize,
        get_u32(bytes, pos)? as usize,
    )
}

fn level_tag(level: MemLevel) -> u8 {
    match level {
        MemLevel::Global => 0,
        MemLevel::Shared => 1,
        MemLevel::Fragment => 2,
        MemLevel::Local => 3,
    }
}

fn level_from_tag(tag: u8) -> Result<MemLevel> {
    match tag {
        0 => Ok(MemLevel::Global),
        1 => Ok(MemLevel::Shared),
        2 => Ok(MemLevel::Fragment),
        3 => Ok(MemLevel::Local),
        _ => Err(FrameError::InvalidState(
            "host tile blob bad mem level".into(),
        )),
    }
}

fn dtype_tag(dtype: &DType) -> Result<u8> {
    match *dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        other => Err(FrameError::chained(
            format!("host tile blob dtype {other:?}"),
            FrameError::unsupported(crate::identity::DeviceId::cpu()),
        )),
    }
}

fn dtype_from_tag(tag: u8) -> Result<DType> {
    match tag {
        0 => Ok(DType::F32),
        1 => Ok(DType::F16),
        _ => Err(FrameError::InvalidState("host tile blob bad dtype".into())),
    }
}

fn put_stmt(out: &mut Vec<u8>, stmt: &TileStmt) -> Result<()> {
    match stmt {
        TileStmt::Alloc {
            name,
            level,
            dims,
            dtype,
        } => {
            put_u32(out, 0);
            put_str(out, name)?;
            put_u32(out, u32::from(level_tag(*level)));
            put_dim(out, *dims)?;
            put_u32(out, u32::from(dtype_tag(dtype)?));
        }
        TileStmt::Copy {
            src,
            dst,
            src_tile,
            dst_tile,
        } => {
            put_u32(out, 1);
            put_str(out, src)?;
            put_str(out, dst)?;
            put_dim(out, *src_tile)?;
            put_dim(out, *dst_tile)?;
        }
        TileStmt::Gemm { a, b, c } => {
            put_u32(out, 2);
            put_str(out, a)?;
            put_str(out, b)?;
            put_str(out, c)?;
        }
        TileStmt::Reduce { dst, dim, kind } => {
            put_u32(out, 3);
            put_str(out, dst)?;
            put_u32(out, usize_u32(*dim)?);
            put_u32(
                out,
                match kind {
                    ReduceKind::Sum => 0,
                    ReduceKind::Max => 1,
                    ReduceKind::Min => 2,
                },
            );
        }
        TileStmt::Parallel { var, range, body } => {
            put_u32(out, 4);
            put_str(out, var)?;
            put_u32(out, usize_u32(range.0)?);
            put_u32(out, usize_u32(range.1)?);
            put_stmts(out, body)?;
        }
        TileStmt::Pipelined {
            var,
            range,
            stages,
            body,
        } => {
            put_u32(out, 5);
            put_str(out, var)?;
            put_u32(out, usize_u32(range.0)?);
            put_u32(out, usize_u32(range.1)?);
            put_u32(out, usize_u32(*stages)?);
            put_stmts(out, body)?;
        }
        TileStmt::Compute { op, dst, srcs } => {
            put_u32(out, 6);
            put_str(out, &op.as_str())?;
            put_str(out, dst)?;
            put_u32(out, usize_u32(srcs.len())?);
            for src in srcs {
                put_str(out, src)?;
            }
        }
        TileStmt::Clear { buf } => {
            put_u32(out, 7);
            put_str(out, buf)?;
        }
    }
    Ok(())
}

fn put_stmts(out: &mut Vec<u8>, stmts: &[TileStmt]) -> Result<()> {
    put_u32(out, usize_u32(stmts.len())?);
    for stmt in stmts {
        put_stmt(out, stmt)?;
    }
    Ok(())
}

fn get_stmt(bytes: &[u8], pos: &mut usize) -> Result<TileStmt> {
    let tag = get_u32(bytes, pos)? as u8;
    match tag {
        0 => Ok(TileStmt::Alloc {
            name: get_str(bytes, pos)?,
            level: level_from_tag(get_u32(bytes, pos)? as u8)?,
            dims: get_dim(bytes, pos)?,
            dtype: dtype_from_tag(get_u32(bytes, pos)? as u8)?,
        }),
        1 => Ok(TileStmt::Copy {
            src: get_str(bytes, pos)?,
            dst: get_str(bytes, pos)?,
            src_tile: get_dim(bytes, pos)?,
            dst_tile: get_dim(bytes, pos)?,
        }),
        2 => Ok(TileStmt::Gemm {
            a: get_str(bytes, pos)?,
            b: get_str(bytes, pos)?,
            c: get_str(bytes, pos)?,
        }),
        3 => Ok(TileStmt::Reduce {
            dst: get_str(bytes, pos)?,
            dim: get_u32(bytes, pos)? as usize,
            kind: match get_u32(bytes, pos)? {
                0 => ReduceKind::Sum,
                1 => ReduceKind::Max,
                2 => ReduceKind::Min,
                _ => {
                    return Err(FrameError::InvalidState(
                        "host tile blob bad reduce kind".into(),
                    ))
                }
            },
        }),
        4 => Ok(TileStmt::Parallel {
            var: get_str(bytes, pos)?,
            range: (get_u32(bytes, pos)? as usize, get_u32(bytes, pos)? as usize),
            body: get_stmts(bytes, pos)?,
        }),
        5 => Ok(TileStmt::Pipelined {
            var: get_str(bytes, pos)?,
            range: (get_u32(bytes, pos)? as usize, get_u32(bytes, pos)? as usize),
            stages: get_u32(bytes, pos)? as usize,
            body: get_stmts(bytes, pos)?,
        }),
        6 => {
            let op = OpKind::from_name(&get_str(bytes, pos)?);
            let dst = get_str(bytes, pos)?;
            let len = get_u32(bytes, pos)? as usize;
            let mut srcs = Vec::with_capacity(len);
            for _ in 0..len {
                srcs.push(get_str(bytes, pos)?);
            }
            Ok(TileStmt::Compute { op, dst, srcs })
        }
        7 => Ok(TileStmt::Clear {
            buf: get_str(bytes, pos)?,
        }),
        _ => Err(FrameError::InvalidState(
            "host tile blob bad stmt tag".into(),
        )),
    }
}

fn get_stmts(bytes: &[u8], pos: &mut usize) -> Result<Vec<TileStmt>> {
    let len = get_u32(bytes, pos)? as usize;
    let mut stmts = Vec::with_capacity(len);
    for _ in 0..len {
        stmts.push(get_stmt(bytes, pos)?);
    }
    Ok(stmts)
}

fn put_binding(out: &mut Vec<u8>, binding: &TileBinding) -> Result<()> {
    put_str(out, &binding.name)?;
    put_u32(out, usize_u32(binding.rows)?);
    put_u32(out, usize_u32(binding.cols)?);
    put_u32(out, u32::from(dtype_tag(&binding.dtype)?));
    put_u32(out, u32::from(level_tag(binding.level)));
    Ok(())
}

fn get_binding(bytes: &[u8], pos: &mut usize) -> Result<TileBinding> {
    TileBinding::checked(
        get_str(bytes, pos)?,
        get_u32(bytes, pos)? as usize,
        get_u32(bytes, pos)? as usize,
        dtype_from_tag(get_u32(bytes, pos)? as u8)?,
        level_from_tag(get_u32(bytes, pos)? as u8)?,
    )
}

pub(crate) fn encode_kernel(kernel: &TileKernel) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    put_str(&mut out, &kernel.name)?;
    put_dim(&mut out, kernel.grid)?;
    put_dim(&mut out, kernel.block)?;
    put_u32(&mut out, usize_u32(kernel.schedule.num_stages)?);
    put_u32(&mut out, kernel.schedule.threads);
    put_u32(&mut out, u32::from(kernel.schedule.unroll));
    put_u32(&mut out, u32::from(kernel.schedule.tensorize));
    put_u32(&mut out, usize_u32(kernel.inputs.len())?);
    for binding in &kernel.inputs {
        put_binding(&mut out, binding)?;
    }
    put_u32(&mut out, usize_u32(kernel.outputs.len())?);
    for binding in &kernel.outputs {
        put_binding(&mut out, binding)?;
    }
    put_stmts(&mut out, &kernel.stmts)?;
    Ok(out)
}

pub(crate) fn decode_kernel(blob: &[u8]) -> Result<TileKernel> {
    let mut pos = 0usize;
    let name = get_str(blob, &mut pos)?;
    let grid = get_dim(blob, &mut pos)?;
    let block = get_dim(blob, &mut pos)?;
    let schedule = ScheduleAnnot::checked(
        get_u32(blob, &mut pos)? as usize,
        get_u32(blob, &mut pos)?,
        get_u32(blob, &mut pos)? != 0,
        get_u32(blob, &mut pos)? != 0,
    )?;
    let bindings = |blob: &[u8], pos: &mut usize| -> Result<Vec<TileBinding>> {
        let len = get_u32(blob, pos)? as usize;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(get_binding(blob, pos)?);
        }
        Ok(out)
    };
    let inputs = bindings(blob, &mut pos)?;
    let outputs = bindings(blob, &mut pos)?;
    let stmts = get_stmts(blob, &mut pos)?;
    if pos != blob.len() {
        return Err(FrameError::InvalidState(
            "host tile blob trailing bytes".into(),
        ));
    }
    Ok(TileKernel {
        name,
        grid,
        block,
        schedule,
        inputs,
        outputs,
        stmts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tile::desc::MemLevel;

    fn binding(name: &str, rows: usize, cols: usize, level: MemLevel) -> TileBinding {
        TileBinding::checked(name, rows, cols, DType::F32, level).expect("binding")
    }

    fn view(rows: usize, cols: usize, data: Vec<f32>) -> TensorView {
        TensorView::contiguous(
            Storage::from_host_f32(data, crate::identity::DeviceId::cpu()),
            Shape::new(&[rows, cols]),
        )
        .expect("view")
    }

    fn elems(view: &TensorView) -> Vec<f32> {
        host::read_view::<f32>(view).expect("read").elems
    }

    /// 2×3 @ 3×4 参考积（行主序）。
    fn naive_matmul(a: &[f32], b: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; 2 * 4];
        for i in 0..2 {
            for j in 0..4 {
                for p in 0..3 {
                    out[i * 4 + j] += a[i * 3 + p] * b[p * 4 + j];
                }
            }
        }
        out
    }

    fn gemm_kernel() -> TileKernel {
        TileKernel {
            name: "gemm".into(),
            grid: TileDim::scalar(1),
            block: TileDim::checked(16, 16, 16).expect("block"),
            schedule: ScheduleAnnot::checked(2, 128, false, false).expect("schedule"),
            inputs: vec![
                binding("a", 2, 3, MemLevel::Shared),
                binding("b", 3, 4, MemLevel::Shared),
            ],
            outputs: vec![binding("c", 2, 4, MemLevel::Fragment)],
            stmts: vec![TileStmt::Gemm {
                a: "a".into(),
                b: "b".into(),
                c: "c".into(),
            }],
        }
    }

    crate::rstest!(blob_roundtrip_all_stmt_variants, [] {
        let mut kernel = gemm_kernel();
        kernel.schedule = ScheduleAnnot::checked(3, 256, true, true).expect("schedule");
        kernel.stmts = vec![
            TileStmt::Alloc {
                name: "t".into(),
                level: MemLevel::Shared,
                dims: TileDim::checked(2, 4, 1).expect("dim"),
                dtype: DType::F32,
            },
            TileStmt::Copy {
                src: "a".into(),
                dst: "t".into(),
                src_tile: TileDim::scalar(4),
                dst_tile: TileDim::scalar(4),
            },
            TileStmt::Gemm {
                a: "a".into(),
                b: "b".into(),
                c: "t".into(),
            },
            TileStmt::Reduce {
                dst: "t".into(),
                dim: 1,
                kind: ReduceKind::Sum,
            },
            TileStmt::Clear { buf: "t".into() },
            TileStmt::Compute {
                op: OpKind::Silu,
                dst: "t".into(),
                srcs: vec!["a".into()],
            },
            TileStmt::Parallel {
                var: "i".into(),
                range: (0, 2),
                body: vec![TileStmt::Clear { buf: "t".into() }],
            },
            TileStmt::Pipelined {
                var: "i".into(),
                range: (0, 2),
                stages: 2,
                body: vec![TileStmt::Clear { buf: "t".into() }],
            },
        ];
        let blob = encode_kernel(&kernel).expect("encode");
        assert_eq!(decode_kernel(&blob).expect("decode"), kernel);
    });

    crate::rstest!(malformed_blob_rejected, [] {
        // 未知语句 tag。
        let mut bad_tag = Vec::new();
        put_u32(&mut bad_tag, 99);
        let mut pos = 0;
        assert!(get_stmt(&bad_tag, &mut pos).is_err());
        // 未知归约种类。
        let mut bad_reduce = Vec::new();
        put_u32(&mut bad_reduce, 3);
        put_str(&mut bad_reduce, "t").expect("str");
        put_u32(&mut bad_reduce, 0);
        put_u32(&mut bad_reduce, 9);
        let mut pos = 0;
        assert!(get_stmt(&bad_reduce, &mut pos).is_err());
        // 非法 utf-8 字符串。
        let mut bad_utf8 = Vec::new();
        put_u32(&mut bad_utf8, 2);
        bad_utf8.extend_from_slice(&[0xFF, 0xFE]);
        let mut pos = 0;
        assert!(get_str(&bad_utf8, &mut pos).is_err());
        // 合法 blob 截断 / 尾部余字节。
        let blob = encode_kernel(&gemm_kernel()).expect("encode");
        assert!(decode_kernel(&blob[..blob.len() - 1]).is_err());
        let mut trailing = blob.clone();
        trailing.extend_from_slice(&[0u8; 4]);
        assert!(decode_kernel(&trailing).is_err());
    });

    crate::rstest!(gemm_e2e_matches_naive, [] {
        let a = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = vec![1.0f32, 0.0, 2.0, 1.0, 0.0, 3.0, 1.0, 2.0, 0.0, 1.0, 3.0, 2.0];
        let expect = naive_matmul(&a, &b);
        let compiled = ReferenceTileLowering.lower(&gemm_kernel()).expect("lower");
        let program = TileProgram::load(&compiled).expect("load");
        let outs = program.run(&[view(2, 3, a), view(3, 4, b)]).expect("run");
        assert_eq!(outs.len(), 1);
        let got = elems(&outs[0]);
        assert_eq!(got.len(), 8);
        for (g, e) in got.iter().zip(expect.iter()) {
            assert!((g - e).abs() < 1e-5, "gemm {g} != {e}");
        }
    });

    crate::rstest!(clear_gemm_loop_accumulates, [] {
        // Clear + 两轮 Gemm：累加器语义 c = 2·(a·b)。
        let mut kernel = gemm_kernel();
        kernel.stmts = vec![
            TileStmt::Alloc {
                name: "acc".into(),
                level: MemLevel::Fragment,
                dims: TileDim::checked(2, 4, 1).expect("dim"),
                dtype: DType::F32,
            },
            TileStmt::Clear { buf: "acc".into() },
            TileStmt::Parallel {
                var: "i".into(),
                range: (0, 2),
                body: vec![TileStmt::Gemm {
                    a: "a".into(),
                    b: "b".into(),
                    c: "acc".into(),
                }],
            },
            TileStmt::Copy {
                src: "acc".into(),
                dst: "c".into(),
                src_tile: TileDim::checked(2, 4, 1).expect("dim"),
                dst_tile: TileDim::checked(2, 4, 1).expect("dim"),
            },
        ];
        let a = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = vec![1.0f32, 0.0, 2.0, 1.0, 0.0, 3.0, 1.0, 2.0, 0.0, 1.0, 3.0, 2.0];
        let mut expect = naive_matmul(&a, &b);
        for v in expect.iter_mut() {
            *v *= 2.0;
        }
        let compiled = ReferenceTileLowering.lower(&kernel).expect("lower");
        let program = TileProgram::load(&compiled).expect("load");
        let outs = program.run(&[view(2, 3, a), view(3, 4, b)]).expect("run");
        let got = elems(&outs[0]);
        for (g, e) in got.iter().zip(expect.iter()) {
            assert!((g - e).abs() < 1e-5, "accum {g} != {e}");
        }
    });

    crate::rstest!(parallel_reduction_matches_serial, [] {
        // 6 轮 Gemm 累加走并行归约（每线程私有表跑一段、退出后 Sum 合并），
        // 结果与串行 6·(a·b) 一致（浮点加法重排，容差 1e-5）。
        let mut kernel = gemm_kernel();
        kernel.stmts = vec![
            TileStmt::Alloc {
                name: "acc".into(),
                level: MemLevel::Fragment,
                dims: TileDim::checked(2, 4, 1).expect("dim"),
                dtype: DType::F32,
            },
            TileStmt::Clear { buf: "acc".into() },
            TileStmt::Parallel {
                var: "i".into(),
                range: (0, 6),
                body: vec![TileStmt::Gemm {
                    a: "a".into(),
                    b: "b".into(),
                    c: "acc".into(),
                }],
            },
            TileStmt::Copy {
                src: "acc".into(),
                dst: "c".into(),
                src_tile: TileDim::checked(2, 4, 1).expect("dim"),
                dst_tile: TileDim::checked(2, 4, 1).expect("dim"),
            },
        ];
        let a = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = vec![1.0f32, 0.0, 2.0, 1.0, 0.0, 3.0, 1.0, 2.0, 0.0, 1.0, 3.0, 2.0];
        let mut expect = naive_matmul(&a, &b);
        for v in expect.iter_mut() {
            *v *= 6.0;
        }
        let compiled = ReferenceTileLowering.lower(&kernel).expect("lower");
        let program = TileProgram::load(&compiled).expect("load");
        let outs = program.run(&[view(2, 3, a), view(3, 4, b)]).expect("run");
        let got = elems(&outs[0]);
        for (g, e) in got.iter().zip(expect.iter()) {
            assert!((g - e).abs() < 1e-5, "par accum {g} != {e}");
        }
    });

    crate::rstest!(parallel_sequential_fallback_body_clear, [] {
        // body 内 Clear 写循环外缓冲（非累加器）→ 判定 Sequential，串行解释逐位一致。
        let mut kernel = gemm_kernel();
        kernel.stmts = vec![
            TileStmt::Alloc {
                name: "acc".into(),
                level: MemLevel::Fragment,
                dims: TileDim::checked(2, 4, 1).expect("dim"),
                dtype: DType::F32,
            },
            TileStmt::Clear { buf: "acc".into() },
            TileStmt::Parallel {
                var: "i".into(),
                range: (0, 3),
                body: vec![
                    TileStmt::Clear { buf: "acc".into() },
                    TileStmt::Gemm {
                        a: "a".into(),
                        b: "b".into(),
                        c: "acc".into(),
                    },
                ],
            },
            TileStmt::Copy {
                src: "acc".into(),
                dst: "c".into(),
                src_tile: TileDim::checked(2, 4, 1).expect("dim"),
                dst_tile: TileDim::checked(2, 4, 1).expect("dim"),
            },
        ];
        let a = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = vec![1.0f32, 0.0, 2.0, 1.0, 0.0, 3.0, 1.0, 2.0, 0.0, 1.0, 3.0, 2.0];
        let compiled = ReferenceTileLowering.lower(&kernel).expect("lower");
        let program = TileProgram::load(&compiled).expect("load");
        let outs = program.run(&[view(2, 3, a.clone()), view(3, 4, b.clone())]).expect("run");
        let got = elems(&outs[0]);
        for (g, e) in got.iter().zip(naive_matmul(&a, &b).iter()) {
            assert!((g - e).abs() < 1e-5, "serial fallback {g} != {e}");
        }
    });

    crate::rstest!(parallel_add_accumulate_matches_serial, [] {
        // Gemm 累加 + Add 累加（dst ∈ srcs）混合 body：四轮 (acc += a·b; acc += x)，
        // 并行归约后与串行一致。
        let mut kernel = gemm_kernel();
        kernel.stmts = vec![
            TileStmt::Alloc {
                name: "acc".into(),
                level: MemLevel::Fragment,
                dims: TileDim::checked(2, 4, 1).expect("dim"),
                dtype: DType::F32,
            },
            TileStmt::Alloc {
                name: "x".into(),
                level: MemLevel::Fragment,
                dims: TileDim::checked(2, 4, 1).expect("dim"),
                dtype: DType::F32,
            },
            TileStmt::Clear { buf: "acc".into() },
            TileStmt::Clear { buf: "x".into() },
            TileStmt::Copy {
                src: "a".into(),
                dst: "x".into(),
                src_tile: TileDim::scalar(2),
                dst_tile: TileDim::scalar(2),
            },
            TileStmt::Parallel {
                var: "i".into(),
                range: (0, 4),
                body: vec![
                    TileStmt::Gemm {
                        a: "a".into(),
                        b: "b".into(),
                        c: "acc".into(),
                    },
                    TileStmt::Compute {
                        op: OpKind::Add,
                        dst: "acc".into(),
                        srcs: vec!["acc".into(), "x".into()],
                    },
                ],
            },
            TileStmt::Copy {
                src: "acc".into(),
                dst: "c".into(),
                src_tile: TileDim::checked(2, 4, 1).expect("dim"),
                dst_tile: TileDim::checked(2, 4, 1).expect("dim"),
            },
        ];
        let a = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = vec![1.0f32, 0.0, 2.0, 1.0, 0.0, 3.0, 1.0, 2.0, 0.0, 1.0, 3.0, 2.0];
        // Add 的 x 行主序前缀取 a 前 2 元素（scalar(2) tile，x 为 [2,4] 零初值）。
        let expect: Vec<f32> = naive_matmul(&a, &b)
            .iter()
            .enumerate()
            .map(|(i, v)| 4.0 * (v + if i == 0 { 1.0 } else if i == 1 { 2.0 } else { 0.0 }))
            .collect();
        let compiled = ReferenceTileLowering.lower(&kernel).expect("lower");
        let program = TileProgram::load(&compiled).expect("load");
        let outs = program.run(&[view(2, 3, a), view(3, 4, b)]).expect("run");
        let got = elems(&outs[0]);
        for (g, e) in got.iter().zip(expect.iter()) {
            assert!((g - e).abs() < 1e-4, "add accum {g} != {e}");
        }
    });

    crate::rstest!(par_mode_classifies, [] {
        use crate::tile::desc::MemLevel;
        use crate::tile::dsl::ReduceKind;
        use crate::tile::host::{par_mode, ParMode};
        let gemm_body = vec![TileStmt::Gemm {
            a: "a".into(),
            b: "b".into(),
            c: "acc".into(),
        }];
        assert_eq!(par_mode(&gemm_body), ParMode::Accumulate);
        let add_body = vec![TileStmt::Compute {
            op: OpKind::Add,
            dst: "acc".into(),
            srcs: vec!["acc".into(), "x".into()],
        }];
        assert_eq!(par_mode(&add_body), ParMode::Accumulate);
        let clear_body = vec![TileStmt::Clear { buf: "acc".into() }];
        assert_eq!(par_mode(&clear_body), ParMode::Sequential);
        let copy_body = vec![TileStmt::Copy {
            src: "a".into(),
            dst: "acc".into(),
            src_tile: TileDim::scalar(1),
            dst_tile: TileDim::scalar(1),
        }];
        assert_eq!(par_mode(&copy_body), ParMode::Sequential);
        // body 内 Alloc 的缓冲写不受限。
        let priv_body = vec![
            TileStmt::Alloc {
                name: "t".into(),
                level: MemLevel::Fragment,
                dims: TileDim::scalar(1),
                dtype: DType::F32,
            },
            TileStmt::Compute {
                op: OpKind::Silu,
                dst: "t".into(),
                srcs: vec!["a".into()],
            },
        ];
        assert_eq!(par_mode(&priv_body), ParMode::Accumulate);
        // Reduce 写循环外 → 顺序。
        let reduce_body = vec![TileStmt::Reduce {
            dst: "acc".into(),
            dim: 1,
            kind: ReduceKind::Sum,
        }];
        assert_eq!(par_mode(&reduce_body), ParMode::Sequential);
    });

    crate::rstest!(reduce_along_axis_matches_naive, [] {
        let x = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2×3 行主序
        let mut sum_dim1 = gemm_kernel();
        sum_dim1.inputs = vec![binding("x", 2, 3, MemLevel::Shared)];
        sum_dim1.outputs = vec![binding("y", 2, 1, MemLevel::Fragment)];
        sum_dim1.stmts = vec![
            TileStmt::Reduce {
                dst: "x".into(),
                dim: 1,
                kind: ReduceKind::Sum,
            },
            TileStmt::Copy {
                src: "x".into(),
                dst: "y".into(),
                src_tile: TileDim::checked(2, 1, 1).expect("dim"),
                dst_tile: TileDim::checked(2, 1, 1).expect("dim"),
            },
        ];
        let compiled = ReferenceTileLowering.lower(&sum_dim1).expect("lower");
        let outs = TileProgram::load(&compiled)
            .expect("load")
            .run(&[view(2, 3, x.clone())])
            .expect("run");
        let got = elems(&outs[0]);
        assert_eq!(got, vec![6.0, 15.0]);

        let mut max_dim0 = gemm_kernel();
        max_dim0.inputs = vec![binding("x", 2, 3, MemLevel::Shared)];
        max_dim0.outputs = vec![binding("y", 3, 1, MemLevel::Fragment)];
        max_dim0.stmts = vec![
            TileStmt::Reduce {
                dst: "x".into(),
                dim: 0,
                kind: ReduceKind::Max,
            },
            TileStmt::Copy {
                src: "x".into(),
                dst: "y".into(),
                src_tile: TileDim::checked(3, 1, 1).expect("dim"),
                dst_tile: TileDim::checked(3, 1, 1).expect("dim"),
            },
        ];
        let compiled = ReferenceTileLowering.lower(&max_dim0).expect("lower");
        let outs = TileProgram::load(&compiled)
            .expect("load")
            .run(&[view(2, 3, x)])
            .expect("run");
        let got = elems(&outs[0]);
        assert_eq!(got, vec![4.0, 5.0, 6.0]);
    });

    crate::rstest!(gemm_then_silu_chain_matches_reference, [] {
        let mut kernel = gemm_kernel();
        kernel.stmts = vec![
            TileStmt::Gemm {
                a: "a".into(),
                b: "b".into(),
                c: "c".into(),
            },
            TileStmt::Compute {
                op: OpKind::Silu,
                dst: "c".into(),
                srcs: vec!["c".into()],
            },
        ];
        let a = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = vec![1.0f32, 0.0, 2.0, 1.0, 0.0, 3.0, 1.0, 2.0, 0.0, 1.0, 3.0, 2.0];
        let expect = host::silu(&Slice {
            dims: vec![2, 4],
            elems: naive_matmul(&a, &b),
        });
        let compiled = ReferenceTileLowering.lower(&kernel).expect("lower");
        let outs = TileProgram::load(&compiled)
            .expect("load")
            .run(&[view(2, 3, a), view(3, 4, b)])
            .expect("run");
        let got = elems(&outs[0]);
        for (g, e) in got.iter().zip(expect.iter()) {
            assert!((g - e).abs() < 1e-5, "silu {g} != {e}");
        }
    });

    crate::rstest!(unsupported_compute_rejected, [] {
        let mut kernel = gemm_kernel();
        kernel.stmts = vec![TileStmt::Compute {
            op: OpKind::Matmul,
            dst: "c".into(),
            srcs: vec!["a".into(), "b".into()],
        }];
        let a = view(2, 3, vec![1.0f32; 6]);
        let b = view(3, 4, vec![1.0f32; 12]);
        let compiled = ReferenceTileLowering.lower(&kernel).expect("lower");
        let program = TileProgram::load(&compiled).expect("load");
        assert!(program.run(&[a, b]).is_err());
    });

    crate::rstest!(load_rejects_framework_mismatch, [] {
        let mut compiled = ReferenceTileLowering.lower(&gemm_kernel()).expect("lower");
        compiled.framework = Framework::from_name("cuda").expect("framework");
        assert!(TileProgram::load(&compiled).is_err());
    });

    crate::rstest!(run_rejects_input_arity_mismatch, [] {
        let compiled = ReferenceTileLowering.lower(&gemm_kernel()).expect("lower");
        let program = TileProgram::load(&compiled).expect("load");
        assert!(program.run(&[view(2, 3, vec![1.0f32; 6])]).is_err());
        assert!(program.run(&[]).is_err());
    });

    // 基准（--ignored，手动取证）：Parallel 累加归约真实多线程 vs Pipelined 顺序解释
    // 吞吐对照。`cargo test --release --lib tile::host::tests::bench_parallel_accumulate
    // -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_parallel_accumulate() {
        use std::time::Instant;
        let (m, k, n, iters) = (64usize, 128, 64, 64usize);
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.01).sin()).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.02).cos()).collect();
        let mk = |par: bool| {
            let mut kernel = gemm_kernel();
            kernel.inputs = vec![
                binding("a", m, k, MemLevel::Shared),
                binding("b", k, n, MemLevel::Shared),
            ];
            kernel.outputs = vec![binding("c", m, n, MemLevel::Shared)];
            kernel.stmts = vec![
                TileStmt::Alloc {
                    name: "acc".into(),
                    level: MemLevel::Fragment,
                    dims: TileDim::checked(m, n, 1).expect("dim"),
                    dtype: DType::F32,
                },
                TileStmt::Clear { buf: "acc".into() },
                if par {
                    TileStmt::Parallel {
                        var: "i".into(),
                        range: (0, iters),
                        body: vec![TileStmt::Gemm {
                            a: "a".into(),
                            b: "b".into(),
                            c: "acc".into(),
                        }],
                    }
                } else {
                    // 顺序对照：Pipelined 保持顺序解释（流水注解只校验不加速）。
                    TileStmt::Pipelined {
                        var: "i".into(),
                        range: (0, iters),
                        stages: 1,
                        body: vec![TileStmt::Gemm {
                            a: "a".into(),
                            b: "b".into(),
                            c: "acc".into(),
                        }],
                    }
                },
                TileStmt::Copy {
                    src: "acc".into(),
                    dst: "c".into(),
                    src_tile: TileDim::checked(m, n, 1).expect("dim"),
                    dst_tile: TileDim::checked(m, n, 1).expect("dim"),
                },
            ];
            let compiled = ReferenceTileLowering.lower(&kernel).expect("lower");
            let program = TileProgram::load(&compiled).expect("load");
            let av = view(m, k, a.clone());
            let bv = view(k, n, b.clone());
            let t0 = Instant::now();
            let outs = program.run(&[av, bv]).expect("run");
            let elapsed = t0.elapsed();
            let got = elems(&outs[0]);
            (elapsed, got)
        };
        let rounds = 5;
        let mut par_total = std::time::Duration::ZERO;
        let mut ser_total = std::time::Duration::ZERO;
        let mut par_out = Vec::new();
        for _ in 0..rounds {
            let (t, o) = mk(true);
            par_total += t;
            par_out = o;
        }
        let mut ser_out = Vec::new();
        for _ in 0..rounds {
            let (t, o) = mk(false);
            ser_total += t;
            ser_out = o;
        }
        for (p, s) in par_out.iter().zip(ser_out.iter()) {
            assert!((p - s).abs() < 1e-3, "par/ser mismatch {p} vs {s}");
        }
        eprintln!(
            "[par-accumulate] shape {m}x{k}x{n} iters={iters} rounds={rounds} parallel {:.2} ms/run serial {:.2} ms/run ratio {:.2}x",
            par_total.as_secs_f64() * 1e3 / rounds as f64,
            ser_total.as_secs_f64() * 1e3 / rounds as f64,
            ser_total.as_secs_f64() / par_total.as_secs_f64()
        );
    }
}
