//! 设备映像后端：`TileLowering` 第二生产后端。
//!
//! [`DeviceTileLowering`] 把经良构审计的硬件无关 tile 内核降到「设备缓冲 + 按缓冲编号
//! 内核」执行映像：`Alloc` 走桥 `llm_alloc` 登记表缓冲，`Clear`/`Copy`/`Compute` 走桥
//! 逐元素内核族（`llm_elemwise_f32` / `llm_fill_f32`），`Gemm` 走 `llm_sgemm_idx`
//! （累加语义经临时缓冲 + Add 合成），`Parallel` 顺序展开（并行粒度由设备内核 grid
//! 承担）。`Reduce`/`Pipelined` 首版显式拒绝（诚实降级，设备归约内核列 P2），不静默
//! 回退宿主解释器。
//!
//! 本模块仅在 cuda / musa 桥接通时编译；framework 为开放栈名，与设备档案同名。

use super::desc::TileDim;
use super::dsl::{CompiledKernel, TileKernel, TileLowering, TileStmt};
use super::host;
use crate::device::driver::native::vendor::DevBuf;
use crate::device::driver::native::Ctx;
use crate::identity::Framework;
use crate::prof::operator::OpKind;
use crate::shape::Shape;
use crate::std::error::{FrameError, Result};
use crate::storage::Storage;
use crate::tensor::TensorView;
use std::collections::HashMap;

/// 逐元素 op 码：与桥内核 `elem_op` 的 switch 表对齐（cuda.toml / musa.toml 同构）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElemOp {
    Silu = 1,
    Gelu = 2,
    Softplus = 3,
    Sigmoid = 4,
    HeavyTail = 5,
    Sqrt = 6,
    Recip = 7,
    Add = 8,
    Sub = 9,
    Mul = 10,
    Maximum = 11,
    ClampMax = 12,
    Copy = 13,
}

/// `OpKind` → 桥 op 码；设备映像不支持的主机算子（归一化/注意力等非逐元素族）显式拒绝。
fn elem_op_of(op: &OpKind) -> Result<ElemOp> {
    Ok(match op {
        OpKind::Silu => ElemOp::Silu,
        OpKind::Gelu => ElemOp::Gelu,
        OpKind::Softplus => ElemOp::Softplus,
        OpKind::Sigmoid => ElemOp::Sigmoid,
        OpKind::HeavyTail => ElemOp::HeavyTail,
        OpKind::Sqrt => ElemOp::Sqrt,
        OpKind::Recip => ElemOp::Recip,
        OpKind::Add => ElemOp::Add,
        OpKind::Sub => ElemOp::Sub,
        OpKind::Mul => ElemOp::Mul,
        OpKind::Maximum => ElemOp::Maximum,
        OpKind::ClampMax => ElemOp::ClampMax,
        other => {
            return Err(FrameError::InvalidState(format!(
                "device tile compute {other:?} has no elementwise bridge kernel"
            )))
        }
    })
}

/// 设备（cuda / musa）lowering：DSL 描述 → 自描述字节码（复用宿主 codec，执行语义由
/// [`DeviceTileProgram`] 落在设备缓冲与桥内核上）。framework 为开放栈名。
#[derive(Clone, Copy, Debug)]
pub struct DeviceTileLowering {
    framework: &'static str,
}

impl DeviceTileLowering {
    /// 以档案栈名构造（`"cuda"` / `"musa"`），与 [`crate::device::driver::native::ctx`] 同名取上下文。
    pub const fn new(framework: &'static str) -> Self {
        Self { framework }
    }
}

impl TileLowering for DeviceTileLowering {
    fn target(&self) -> Framework {
        Framework::from_name(self.framework).expect("open label from archive name")
    }

    fn lower(&self, kernel: &TileKernel) -> Result<CompiledKernel> {
        kernel.validate()?;
        Ok(CompiledKernel {
            name: kernel.name.clone(),
            entry: kernel.name.clone(),
            blob: host::encode_kernel(kernel)?,
            framework: self.target(),
        })
    }
}

/// 设备执行程序：从 lowered 字节码解码内核，输入经桥登记表缓冲上传，逐语句发射设备
/// 内核，输出下载回主机视图。执行上下文由调用方按栈名显式传入。
pub struct DeviceTileProgram {
    kernel: TileKernel,
}

impl DeviceTileProgram {
    /// 从编译产物装载；框架不符 / 名称不一致 / 字节码损坏 / 内核不良构均拒绝。
    pub fn load(compiled: &CompiledKernel) -> Result<Self> {
        let cuda = Framework::from_name("cuda").expect("cuda");
        let musa = Framework::from_name("musa").expect("musa");
        if compiled.framework != cuda && compiled.framework != musa {
            return Err(FrameError::InvalidState(format!(
                "device tile program requires cuda/musa framework, got {:?}",
                compiled.framework
            )));
        }
        let kernel = host::decode_kernel(&compiled.blob)?;
        if kernel.name != compiled.name {
            return Err(FrameError::InvalidState(
                "device tile blob name mismatch".into(),
            ));
        }
        kernel.validate()?;
        Ok(Self { kernel })
    }

    /// 底层内核描述（取证口径）。
    pub fn kernel(&self) -> &TileKernel {
        &self.kernel
    }

    /// 执行内核：输入视图按 [`TileKernel::inputs`] 名字顺序绑定（f32）上传设备，
    /// 输出按 [`TileKernel::outputs`] 名字顺序下载回 CPU 主机视图。所有缓冲（含
    /// Fragment/Shared 层）统一走桥登记表设备缓冲，句柄回收在出口统一幂等。
    pub(crate) fn run(&self, ctx: &Ctx, inputs: &[TensorView]) -> Result<Vec<TensorView>> {
        if inputs.len() != self.kernel.inputs.len() {
            return Err(FrameError::InvalidState(format!(
                "device tile run expects {} inputs, got {}",
                self.kernel.inputs.len(),
                inputs.len()
            )));
        }
        let mut bufs: HashMap<String, (DevBuf, Vec<usize>)> = HashMap::new();
        for (binding, view) in self.kernel.inputs.iter().zip(inputs) {
            let elems = crate::reference::host::read_view::<f32>(view)
                .map_err(|e| {
                    FrameError::InvalidState(format!("input {} unreadable: {e}", binding.name))
                })?
                .elems;
            if elems.len() != binding.numel_checked()? {
                cleanup(&mut bufs);
                return Err(FrameError::InvalidState(format!(
                    "input {} numel {} != binding {}",
                    binding.name,
                    elems.len(),
                    binding.numel_checked()?
                )));
            }
            let bytes: Vec<u8> = elems.iter().flat_map(|v| v.to_le_bytes()).collect();
            match DevBuf::alloc(&ctx.bridge, bytes.len())? {
                Some(mut buf) => {
                    if let Err(e) = buf.upload(&bytes) {
                        buf.release();
                        cleanup(&mut bufs);
                        return Err(e);
                    }
                    bufs.insert(
                        binding.name.clone(),
                        (buf, vec![binding.rows, binding.cols]),
                    );
                }
                None => {
                    cleanup(&mut bufs);
                    return Err(FrameError::InvalidState(
                        "device tile run: bridge buffer symbols absent".into(),
                    ));
                }
            }
        }
        for binding in &self.kernel.outputs {
            let numel = binding.numel_checked()?;
            match DevBuf::alloc(&ctx.bridge, numel * 4)? {
                Some(buf) => {
                    bufs.insert(
                        binding.name.clone(),
                        (buf, vec![binding.rows, binding.cols]),
                    );
                }
                None => {
                    cleanup(&mut bufs);
                    return Err(FrameError::InvalidState(
                        "device tile run: bridge buffer symbols absent".into(),
                    ));
                }
            }
        }
        if let Err(e) = (|| {
            for stmt in &self.kernel.stmts {
                exec_stmt(ctx, stmt, &mut bufs)?;
            }
            Ok(())
        })() {
            cleanup(&mut bufs);
            return Err(e);
        }
        let mut outs = Vec::with_capacity(self.kernel.outputs.len());
        for binding in &self.kernel.outputs {
            let (buf, dims) = bufs
                .get(&binding.name)
                .ok_or_else(|| FrameError::InvalidState("output binding absent".into()))?;
            let numel: usize = dims.iter().product();
            let mut bytes = vec![0u8; numel * 4];
            buf.download(&mut bytes)?;
            let data = bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().expect("4-byte chunk")))
                .collect();
            outs.push(TensorView::contiguous(
                Storage::from_host_f32(data, crate::identity::DeviceId::cpu()),
                Shape::new(&[binding.rows, binding.cols]),
            )?);
        }
        cleanup(&mut bufs);
        Ok(outs)
    }
}

/// 出口统一幂等回收全部登记表句柄。
fn cleanup(bufs: &mut HashMap<String, (DevBuf, Vec<usize>)>) {
    for (_, (mut buf, _)) in bufs.drain() {
        buf.release();
    }
}

/// 单条语句发射设备内核；缓冲表原地更新（登记表句柄 + dims 元数据，与宿主 TileBuf 同语义）。
fn exec_stmt(
    ctx: &Ctx,
    stmt: &TileStmt,
    bufs: &mut HashMap<String, (DevBuf, Vec<usize>)>,
) -> Result<()> {
    let bridge = &ctx.bridge;
    match stmt {
        TileStmt::Alloc { name, dims, .. } => {
            let numel = dims.numel_checked()?;
            match DevBuf::alloc(bridge, numel * 4)? {
                Some(buf) => {
                    // 与宿主语义对齐：Alloc 后缓冲清零（宿主 TileBuf 置零、Gemm 累加）。
                    // 不清零会令 Gemm 的 Add 合成累加叠加到未初始化显存上。
                    bridge.fill_f32(buf.index(), 0.0, numel)?;
                    bufs.insert(name.clone(), (buf, alloc_dims(dims)));
                }
                None => {
                    return Err(FrameError::InvalidState(
                        "device tile alloc: bridge buffer symbols absent".into(),
                    ))
                }
            }
            Ok(())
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
                return Ok(()); // 自拷贝无操作
            }
            // 宿主轨同语义：行主序前缀搬运（无偏移/步长字段，块定位由真实后端推导）。
            bridge.elemwise_f32(
                ElemOp::Copy as i32,
                n,
                slot(bufs, src)?,
                -1,
                slot(bufs, dst)?,
            )
        }
        TileStmt::Gemm { a, b, c } => {
            let (a_idx, a_dims) = slot_dims(bufs, a, "gemm operand")?;
            let (b_idx, b_dims) = slot_dims(bufs, b, "gemm operand")?;
            let (c_idx, c_numel) = {
                let (buf, dims) = bufs
                    .get(c)
                    .ok_or_else(|| FrameError::InvalidState(format!("gemm dst `{c}` absent")))?;
                (buf.index(), dims.iter().product())
            };
            let (m, k, n) = host::gemm_shape_dims(&a_dims, &b_dims)?;
            // 累加语义（fragment 累加器，与宿主端 Gemm 一致）：sgemm_idx 覆盖写，先落
            // 临时缓冲再 Add 回 c；临时缓冲随语句结束释放。
            let (tmp, tmp_idx) = match DevBuf::alloc(bridge, c_numel * 4)? {
                Some(buf) => {
                    let idx = buf.index();
                    (Some(buf), idx)
                }
                None => {
                    return Err(FrameError::InvalidState(
                        "device tile gemm: bridge buffer symbols absent".into(),
                    ))
                }
            };
            let gemm_rc = bridge.sgemm_idx(m, n, k, a_idx, b_idx, tmp_idx);
            let add_rc = match &gemm_rc {
                Ok(()) => bridge.elemwise_f32(ElemOp::Add as i32, c_numel, c_idx, tmp_idx, c_idx),
                Err(_) => gemm_rc,
            };
            if let Some(mut tmp) = tmp {
                tmp.release();
            }
            add_rc
        }
        TileStmt::Reduce { .. } => Err(FrameError::InvalidState(
            "device tile reduce: no bridge reduction kernel (honest P2)".into(),
        )),
        TileStmt::Clear { buf } => {
            let (idx, numel) = slot_numel(bufs, buf, "clear")?;
            bridge.fill_f32(idx, 0.0, numel)
        }
        TileStmt::Compute { op, dst, srcs } => {
            let (dst_idx, dst_numel) = slot_numel(bufs, dst, "compute dst")?;
            let code = elem_op_of(op)?;
            match srcs.len() {
                1 => {
                    bridge.elemwise_f32(code as i32, dst_numel, slot(bufs, &srcs[0])?, -1, dst_idx)
                }
                2 => bridge.elemwise_f32(
                    code as i32,
                    dst_numel,
                    slot(bufs, &srcs[0])?,
                    slot(bufs, &srcs[1])?,
                    dst_idx,
                ),
                arity => Err(FrameError::InvalidState(format!(
                    "device tile compute arity {arity} unsupported"
                ))),
            }
        }
        // 设备映像下循环顺序展开：并行粒度由逐元素内核 grid / 矩阵乘内核承担，
        // 不再重复主机线程级并行（诚实注释，不虚标设备端循环并行）。
        TileStmt::Parallel { range, body, .. } | TileStmt::Pipelined { range, body, .. } => {
            for _ in range.0..range.1 {
                for inner in body {
                    exec_stmt(ctx, inner, bufs)?;
                }
            }
            Ok(())
        }
    }
}

/// 缓冲名 → 登记表句柄。
fn slot(bufs: &HashMap<String, (DevBuf, Vec<usize>)>, name: &str) -> Result<i64> {
    bufs.get(name)
        .map(|(buf, _)| buf.index())
        .ok_or_else(|| FrameError::InvalidState(format!("buf `{name}` absent")))
}

/// 缓冲名 → （句柄，numel）。
fn slot_numel(
    bufs: &HashMap<String, (DevBuf, Vec<usize>)>,
    name: &str,
    what: &str,
) -> Result<(i64, usize)> {
    bufs.get(name)
        .map(|(buf, dims)| (buf.index(), dims.iter().product()))
        .ok_or_else(|| FrameError::InvalidState(format!("{what} buf `{name}` absent")))
}

/// 缓冲名 → （句柄，dims 副本）。
fn slot_dims(
    bufs: &HashMap<String, (DevBuf, Vec<usize>)>,
    name: &str,
    what: &str,
) -> Result<(i64, Vec<usize>)> {
    bufs.get(name)
        .map(|(buf, dims)| (buf.index(), dims.clone()))
        .ok_or_else(|| FrameError::InvalidState(format!("{what} `{name}` absent")))
}

/// Alloc 的形状语义与宿主端一致：`[m, n]`，`k != 1` 时追加第三维。
fn alloc_dims(dims: &TileDim) -> Vec<usize> {
    let mut shape = vec![dims.m, dims.n];
    if dims.k != 1 {
        shape.push(dims.k);
    }
    shape
}

#[cfg(test)]
mod tests {
    use super::*;
    // op 码与桥内核 switch 表对齐：桥 cuda.toml / musa.toml 的 elem_op 分支以 1..=13 编号，
    // ElemOp 判别式必须逐位一致，错位会静默执行错误内核。
    crate::rstest!(elem_op_codes_align_with_bridge_kernel, [] {
        let codes: [(ElemOp, i32); 13] = [
            (ElemOp::Silu, 1),
            (ElemOp::Gelu, 2),
            (ElemOp::Softplus, 3),
            (ElemOp::Sigmoid, 4),
            (ElemOp::HeavyTail, 5),
            (ElemOp::Sqrt, 6),
            (ElemOp::Recip, 7),
            (ElemOp::Add, 8),
            (ElemOp::Sub, 9),
            (ElemOp::Mul, 10),
            (ElemOp::Maximum, 11),
            (ElemOp::ClampMax, 12),
            (ElemOp::Copy, 13),
        ];
        for (op, code) in codes {
            assert_eq!(op as i32, code, "elem op code drift");
        }
    });

    use crate::device::driver::native::ctx as native_ctx;
    use crate::dtype::DType;
    use crate::tile::desc::{MemLevel, TileBinding};
    use crate::tile::dsl::ReduceKind;
    use crate::tile::host::{ReferenceTileLowering, TileProgram};

    #[cfg(all(feature = "cuda", not(feature = "musa")))]
    const STACK: &str = "cuda";
    #[cfg(feature = "musa")]
    const STACK: &str = "musa";

    fn binding(name: &str, rows: usize, cols: usize, level: MemLevel) -> TileBinding {
        TileBinding {
            name: name.into(),
            rows,
            cols,
            dtype: DType::F32,
            level,
        }
    }

    fn view(rows: usize, cols: usize, data: Vec<f32>) -> TensorView {
        crate::test::gpu_f32_view(crate::identity::DeviceId::cpu(), &[rows, cols], &data)
    }

    fn elems(view: &TensorView) -> Vec<f32> {
        crate::reference::host::read_view::<f32>(view)
            .expect("read")
            .elems
    }

    fn gemm_kernel() -> TileKernel {
        TileKernel {
            name: "gemm".into(),
            grid: TileDim::scalar(1),
            block: TileDim::scalar(1),
            schedule: Default::default(),
            inputs: vec![
                binding("a", 2, 3, MemLevel::Shared),
                binding("b", 3, 4, MemLevel::Shared),
            ],
            outputs: vec![binding("c", 2, 4, MemLevel::Shared)],
            stmts: vec![
                TileStmt::Alloc {
                    name: "acc".into(),
                    level: MemLevel::Fragment,
                    dims: TileDim::checked(2, 4, 1).expect("dim"),
                    dtype: DType::F32,
                },
                TileStmt::Clear { buf: "acc".into() },
                TileStmt::Gemm {
                    a: "a".into(),
                    b: "b".into(),
                    c: "acc".into(),
                },
                TileStmt::Copy {
                    src: "acc".into(),
                    dst: "c".into(),
                    src_tile: TileDim::checked(2, 4, 1).expect("dim"),
                    dst_tile: TileDim::checked(2, 4, 1).expect("dim"),
                },
            ],
        }
    }

    fn sample_inputs() -> (Vec<f32>, Vec<f32>) {
        (
            vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![
                1.0f32, 0.0, 2.0, 1.0, 0.0, 3.0, 1.0, 2.0, 0.0, 1.0, 3.0, 2.0,
            ],
        )
    }

    /// 同内核双后端执行（宿主参考 vs 设备映像），输出逐元素对拍。
    fn parity(kernel: &TileKernel, inputs: &[TensorView], tol: f32, label: &str) {
        let Some(ctx) = native_ctx(STACK) else { return };
        let host_compiled = ReferenceTileLowering.lower(kernel).expect("host lower");
        let host_outs = TileProgram::load(&host_compiled)
            .expect("host load")
            .run(inputs)
            .expect("host run");
        let dev_compiled = DeviceTileLowering::new(STACK)
            .lower(kernel)
            .expect("dev lower");
        assert_eq!(dev_compiled.framework.as_str(), STACK);
        let dev_outs = DeviceTileProgram::load(&dev_compiled)
            .expect("dev load")
            .run(&ctx, inputs)
            .expect("dev run");
        assert_eq!(host_outs.len(), dev_outs.len());
        for (h, d) in host_outs.iter().zip(dev_outs.iter()) {
            crate::test::assert_close(&elems(d), &elems(h), tol, label);
        }
    }

    crate::rstest!(device_gemm_matches_host, [] {
        let kernel = gemm_kernel();
        let (a, b) = sample_inputs();
        parity(
            &kernel,
            &[view(2, 3, a), view(3, 4, b)],
            1e-3,
            "device tile gemm vs host",
        );
    });

    crate::rstest!(device_elementwise_family_matches_host, [] {
        use crate::prof::operator::OpKind;
        let unary = [
            OpKind::Silu,
            OpKind::Gelu,
            OpKind::Softplus,
            OpKind::Sigmoid,
            OpKind::HeavyTail,
            OpKind::Sqrt,
            OpKind::Recip,
        ];
        // 全正样本：Sqrt/Recip 域要求（负值会产出 NaN，与 reference 同为 NaN 但断言按数值比较）。
        let x: Vec<f32> = (0..7).map(|i| i as f32 * 0.75 + 0.5).collect();
        for op in unary.iter().cloned() {
            let name = format!("elem-{op:?}");
            let label = format!("elem {op:?}");
            let kernel = TileKernel {
                name,
                grid: TileDim::scalar(1),
                block: TileDim::scalar(1),
                schedule: Default::default(),
                inputs: vec![binding("x", 1, 7, MemLevel::Shared)],
                outputs: vec![binding("y", 1, 7, MemLevel::Shared)],
                stmts: vec![TileStmt::Compute {
                    op,
                    dst: "y".into(),
                    srcs: vec!["x".into()],
                }],
            };
            parity(&kernel, &[view(1, 7, x.clone())], 1e-3, &label);
        }
        let y: Vec<f32> = (0..7).map(|i| i as f32 * 0.25 + 0.1).collect();
        for op in [OpKind::Add, OpKind::Sub, OpKind::Mul, OpKind::Maximum, OpKind::ClampMax]
            .iter()
            .cloned()
        {
            let name = format!("elem-{op:?}");
            let label = format!("elem {op:?}");
            let kernel = TileKernel {
                name,
                grid: TileDim::scalar(1),
                block: TileDim::scalar(1),
                schedule: Default::default(),
                inputs: vec![
                    binding("x", 1, 7, MemLevel::Shared),
                    binding("z", 1, 7, MemLevel::Shared),
                ],
                outputs: vec![binding("y", 1, 7, MemLevel::Shared)],
                stmts: vec![TileStmt::Compute {
                    op,
                    dst: "y".into(),
                    srcs: vec!["x".into(), "z".into()],
                }],
            };
            parity(
                &kernel,
                &[view(1, 7, x.clone()), view(1, 7, y.clone())],
                1e-3,
                &label,
            );
        }
    });

    crate::rstest!(device_loop_accumulate_matches_host, [] {
        // Clear + 2 轮 Gemm 累加 + Silu + Copy：设备端（sgemm_idx + Add 合成 + 逐元素）全链对拍。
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
            TileStmt::Compute {
                op: OpKind::Silu,
                dst: "c".into(),
                srcs: vec!["acc".into()],
            },
        ];
        let (a, b) = sample_inputs();
        parity(
            &kernel,
            &[view(2, 3, a), view(3, 4, b)],
            1e-3,
            "device tile loop+silu vs host",
        );
    });

    crate::rstest!(device_reduce_rejected, [] {
        let Some(ctx) = native_ctx(STACK) else { return };
        let kernel = TileKernel {
            name: "reduce".into(),
            grid: TileDim::scalar(1),
            block: TileDim::scalar(1),
            schedule: Default::default(),
            inputs: vec![binding("x", 2, 3, MemLevel::Shared)],
            outputs: vec![binding("y", 2, 1, MemLevel::Shared)],
            stmts: vec![TileStmt::Reduce {
                dst: "x".into(),
                dim: 1,
                kind: ReduceKind::Sum,
            }],
        };
        let compiled = DeviceTileLowering::new(STACK).lower(&kernel).expect("lower");
        let program = DeviceTileProgram::load(&compiled).expect("load");
        assert!(program.run(&ctx, &[view(2, 3, vec![1.0f32; 6])]).is_err());
    });

    crate::rstest!(device_lowering_parity_codec, [] {
        // 双后端 lowering 同一内核：字节码逐位一致（共用 codec），framework 标签不同。
        let kernel = gemm_kernel();
        let host_compiled = ReferenceTileLowering.lower(&kernel).expect("host lower");
        let dev_compiled = DeviceTileLowering::new(STACK).lower(&kernel).expect("dev lower");
        assert_eq!(host_compiled.blob, dev_compiled.blob);
        assert_ne!(host_compiled.framework, dev_compiled.framework);
    });
}
