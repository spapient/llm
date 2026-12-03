//! SSM/MIMO 状态空间族内置层：SISO Mamba mixer/block/layer、Mamba-3 MIMO mixer/block/state。
//!
//! 叶子参数登记进 [`ParamStore`]，容器子层经 [`Module`] 递归收集；几何超参与段表进属性表，
//! 构造期一次性形状对账。基础族（线性/嵌入/归一化/激活/容器）见 [`super::basic`]。

use crate::api::{ExecutionContext, KernelRunner};
use crate::device::DeviceId;
use crate::dtype::DType;
use crate::leaf_store;
use crate::nn::kind::LayerKind;
use crate::nn::layer::Layer;
use crate::nn::store::LeafStore;
use crate::pipeline::run_one;
use crate::prof::module::Module;
use crate::prof::operator::{AttrMap, AttrValue, OpKind};
use crate::prof::parameter::Parameter;
use crate::prof::store::ParamStore;
use crate::reference::host::{
    mimo_block_seq, read_view, reshape, split_projections, write_view, HostScalar, MimoStateHost,
    MimoWeights,
};
use crate::shape::Shape;
use crate::std::error::{FrameError, Result};
use crate::storage::Storage;
use crate::tensor::TensorView;
use std::collections::HashMap;

// ── Mamba 选择状态空间 mixer ──────────────────────────────────────────────

/// Mamba mixer 内部计算段：因果卷积 → 步长加偏 → 选择性状态扫描。
///
/// 边界对齐参考档 P0 单秩子集：输入为已投影展开的多头激活（`x/dt/b/c` 各 `[L, C]`，
/// `C = head · dim`）；权重槽为卷积核 `conv_w [C, C, kernel]`、可选 `conv_b [C]`、
/// 状态系数 `a [head, dim]`、跳连 `d [head, dim]`、步长偏置 `dt_bias [head, dim]`。
/// 外层 `in_proj/out_proj` 线性投影、多头重排与 MIMO rank 展开留装配轨后续接入。
pub struct MambaMixer {
    store: ParamStore,
    conv_w: usize,
    conv_b: Option<usize>,
    a: usize,
    d: usize,
    dt_bias: usize,
    head: usize,
    dim: usize,
    state: usize,
    attrs: AttrMap,
}

impl MambaMixer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: impl Into<String>,
        conv_w: Parameter,
        conv_b: Option<Parameter>,
        a: Parameter,
        d: Parameter,
        dt_bias: Parameter,
        head: usize,
        dim: usize,
        state: usize,
        kernel: usize,
        rank: usize,
    ) -> Result<Self> {
        let channels = head
            .checked_mul(dim)
            .ok_or_else(|| FrameError::InvalidState("mamba_mixer: head*dim overflow".into()))?;
        let cw = conv_w.tensor().shape();
        cw.rank_checked(3)?;
        if cw.dim(0) != channels || cw.dim(1) != channels || cw.dim(2) != kernel {
            return Err(FrameError::shape_mismatch(
                &[channels, channels, kernel],
                cw.dims(),
            ));
        }
        let a_shape = a.tensor().shape();
        a_shape.rank_checked(2)?;
        if a_shape.dim(0) != head || a_shape.dim(1) != state {
            return Err(FrameError::shape_mismatch(&[head, state], a_shape.dims()));
        }
        for p in [(&d, "d"), (&dt_bias, "dt_bias")] {
            let s = p.0.tensor().shape();
            s.rank_checked(2)?;
            if s.dim(0) != head || s.dim(1) != dim {
                return Err(FrameError::shape_mismatch(&[head, dim], s.dims()));
            }
        }
        if let Some(cb) = &conv_b {
            let s = cb.tensor().shape();
            s.rank_checked(1)?;
            if s.dim(0) != channels {
                return Err(FrameError::shape_mismatch(&[channels], s.dims()));
            }
        }
        let mut store = ParamStore::new(name);
        let conv_w = store.add_param(conv_w);
        let conv_b = conv_b.map(|b| store.add_param(b));
        let a = store.add_param(a);
        let d = store.add_param(d);
        let dt_bias = store.add_param(dt_bias);
        let mut attrs = AttrMap::default();
        attrs.set("head", AttrValue::I64(head as i64));
        attrs.set("dim", AttrValue::I64(dim as i64));
        attrs.set("state", AttrValue::I64(state as i64));
        attrs.set("kernel", AttrValue::I64(kernel as i64));
        attrs.set("rank", AttrValue::I64(rank as i64));
        Ok(Self {
            store,
            conv_w,
            conv_b,
            a,
            d,
            dt_bias,
            head,
            dim,
            state,
            attrs,
        })
    }

    fn conv_w(&self) -> &Parameter {
        self.store.param(self.conv_w)
    }

    fn conv_b(&self) -> Option<&Parameter> {
        self.conv_b.map(|i| self.store.param(i))
    }

    fn a(&self) -> &Parameter {
        self.store.param(self.a)
    }

    fn d(&self) -> &Parameter {
        self.store.param(self.d)
    }

    fn dt_bias(&self) -> &Parameter {
        self.store.param(self.dt_bias)
    }

    pub fn channels(&self) -> usize {
        self.head * self.dim
    }
}

impl Layer for MambaMixer {
    fn kind(&self) -> LayerKind {
        LayerKind::MambaMixer
    }

    fn attrs(&self) -> Option<&AttrMap> {
        Some(&self.attrs)
    }

    fn forward(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        inputs: &[TensorView],
    ) -> Result<Vec<TensorView>> {
        let [x, dt, b, c] = inputs else {
            return Err(FrameError::InvalidState(
                "mamba_mixer: expected [x, dt, b, c] inputs".into(),
            ));
        };
        let x_shape = x.shape();
        if x_shape.rank() != 3 {
            return Err(FrameError::shape_mismatch(&[3], x_shape.dims()));
        }
        let (seq, head, dim) = (x_shape.dim(0), x_shape.dim(1), x_shape.dim(2));
        if head != self.head || dim != self.dim {
            return Err(FrameError::shape_mismatch(
                &[seq, self.head, self.dim],
                x_shape.dims(),
            ));
        }
        let channels = self.head * self.dim;

        // 卷积沿通道维：`[L, H, D]` 压平为 `[L, C]` 卷积，再还原回 `[L, H, D]` 喂状态扫描。
        let x_flat = x.view(Shape::new(&[seq, channels]))?;
        let mut conv_inputs = vec![x_flat, self.conv_w().tensor().clone()];
        if let Some(bias) = self.conv_b() {
            conv_inputs.push(bias.tensor().clone());
        }
        let z_flat = run_one(
            ctx,
            registry,
            OpKind::Conv1dCausal,
            &conv_inputs,
            "mamba conv",
        )?;
        let z = z_flat.view(Shape::new(&[seq, self.head, self.dim]))?;
        let a = self.a().tensor();
        if a.shape().dim(0) != self.head || a.shape().dim(1) != self.state {
            return Err(FrameError::shape_mismatch(
                &[self.head, self.state],
                a.shape().dims(),
            ));
        }
        let dt_b = run_one(
            ctx,
            registry,
            OpKind::Add,
            &[dt.clone(), self.dt_bias().tensor().clone()],
            "mamba dt bias",
        )?;
        let y = run_one(
            ctx,
            registry,
            OpKind::SsmScan,
            &[
                z,
                dt_b,
                a.clone(),
                b.clone(),
                c.clone(),
                self.d().tensor().clone(),
            ],
            "mamba ssm scan",
        )?;
        Ok(vec![y])
    }

    fn forward_one(
        &self,
        _ctx: &dyn ExecutionContext,
        _registry: &dyn KernelRunner,
        _x: &TensorView,
    ) -> Result<TensorView> {
        Err(FrameError::InvalidState(
            "mamba_mixer: multi-input layer, use forward with [x, dt, b, c]".into(),
        ))
    }
}

leaf_store!(MambaMixer);

// ── Mamba-3 MIMO mixer 装配实例 ──────────────────────────────────────────

/// Mamba-3 MIMO mixer：持九项子层参数槽与几何超参，构造期按上游 `Mamba3` 形状对账，
/// 参数经 [`ParamStore`] 进 `state_dict` 递归。
///
/// 槽位对齐蓝图 `mamba3_mixer_params`：`dt_bias/D [head]`、`B_bias/C_bias
/// [head,rank,state]`、`mimo_x/mimo_z/mimo_o [head,rank,headdim]`、`B_norm.weight/
/// C_norm.weight [state]`。序列步进所需的跨 token 递归状态（ssm/k/v/angle 状态缓存）
/// 尚未接入 [`Layer`] 契约，前向统一返回未接状态；本层只闭环装配落槽与形状对账，不编
/// 伪前向用例（见台账 §28.6）。
pub struct MimoMixer {
    store: ParamStore,
    attrs: AttrMap,
}

impl MimoMixer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: impl Into<String>,
        dt_bias: Parameter,
        d: Parameter,
        b_bias: Parameter,
        c_bias: Parameter,
        mimo_x: Parameter,
        mimo_z: Parameter,
        mimo_o: Parameter,
        b_norm: Parameter,
        c_norm: Parameter,
        head: usize,
        rank: usize,
        state: usize,
        headdim: usize,
        rope_angles: usize,
    ) -> Result<Self> {
        let check = |p: &Parameter, dims: &[usize]| -> Result<()> {
            let got = p.tensor().shape().dims();
            if got != dims {
                return Err(FrameError::shape_mismatch(dims, got));
            }
            Ok(())
        };
        check(&dt_bias, &[head])?;
        check(&d, &[head])?;
        check(&b_bias, &[head, rank, state])?;
        check(&c_bias, &[head, rank, state])?;
        check(&mimo_x, &[head, rank, headdim])?;
        check(&mimo_z, &[head, rank, headdim])?;
        check(&mimo_o, &[head, rank, headdim])?;
        check(&b_norm, &[state])?;
        check(&c_norm, &[state])?;

        let mut store = ParamStore::new(name);
        for param in [
            dt_bias, d, b_bias, c_bias, mimo_x, mimo_z, mimo_o, b_norm, c_norm,
        ] {
            store.add_param(param);
        }

        let mut attrs = AttrMap::default();
        attrs.set("head", AttrValue::I64(head as i64));
        attrs.set("rank", AttrValue::I64(rank as i64));
        attrs.set("state", AttrValue::I64(state as i64));
        attrs.set("headdim", AttrValue::I64(headdim as i64));
        attrs.set("rope_angles", AttrValue::I64(rope_angles as i64));
        attrs.set("recurrent", AttrValue::Bool(true));
        Ok(Self { store, attrs })
    }

    /// 几何头数（`nheads` 兼容镜像，取自属性表）。
    pub fn heads(&self) -> usize {
        self.attrs.i64("head").unwrap_or(1) as usize
    }

    /// 是否携带逐 token 递归状态缓存（MIMO SSM 族为 `true`；无状态层默认 `false`）。
    ///
    /// 这是状态族识别元数据，挂在既有属性通道上；跨调用状态读入 / 回写的 trait 入出参
    /// 通道仍属 P2（随后端单态轨 `LayerCore` 落地，台账 §28.25）。
    pub fn is_recurrent(&self) -> bool {
        self.attrs.bool("recurrent").unwrap_or(false)
    }

    /// 九槽参数 → host 参考层七权重 Slice（D2 权重槽桥，台账 §28.21 D2）。
    ///
    /// 按名取 `dt_bias / D / B_norm.weight / C_norm.weight / mimo_x / mimo_z / mimo_o`
    /// 解码为 [`MimoWeights`]；`B_bias / C_bias` 是上游 bias 前置加法槽，当前 host 编排
    /// 未入权重包（P2 残余），不在此装配。序列前向接线时由编排调用，当前仅夹具引用。
    #[allow(dead_code)] // D2 权重槽桥；P1-D4 层内序列前向编排装配时调用。
    pub(crate) fn weights_host<E: HostScalar>(&self) -> Result<MimoWeights<E>> {
        mimo_weights_host(&self.parameters(), "mimo_mixer: weight")
    }
}

impl Layer for MimoMixer {
    fn kind(&self) -> LayerKind {
        LayerKind::MimoMixer
    }

    fn attrs(&self) -> Option<&AttrMap> {
        Some(&self.attrs)
    }

    fn forward(
        &self,
        _ctx: &dyn ExecutionContext,
        _registry: &dyn KernelRunner,
        _inputs: &[TensorView],
    ) -> Result<Vec<TensorView>> {
        Err(FrameError::InvalidState(
            "mimo_mixer: recurrent state pipeline not wired (see §28.6)".into(),
        ))
    }

    fn forward_one(
        &self,
        _ctx: &dyn ExecutionContext,
        _registry: &dyn KernelRunner,
        _x: &TensorView,
    ) -> Result<TensorView> {
        Err(FrameError::InvalidState(
            "mimo_mixer: recurrent state pipeline not wired (see §28.6)".into(),
        ))
    }
}

leaf_store!(MimoMixer);

// ── Mamba-3 MIMO 递归状态缓存 ────────────────────────────────────────────

/// Mamba-3 MIMO 逐 token 递归状态缓存（对齐上游 `Mamba3.allocate_inference_cache` 四件）。
///
/// 形状记法：`N`=head，`H`=headdim，`S`=d_state，`R`=mimo_rank，`Rd`=rope_angles。
/// - `angle [N, Rd]`：RoPE 角度累积状态（`angle_dt_state`）；
/// - `ssm [N, H, S]`：SSM 梯形三项递归状态（`ssm_state`）；
/// - `k [R, N, S]`：上一 token 旋转后的 B（`k_state`）；
/// - `v [N, H]`：上一 token 的 x（`v_state`）。
///
/// 序列前向从零状态起、在层内栈上逐 token 流转；增量推理由外部缓存读入 / 回写。本结构
/// 只持有四件主机 f32 视图并锚定形状，不内嵌递归算子（序列循环接线见台账 §28.16）。
pub struct MimoState {
    angle: TensorView,
    ssm: TensorView,
    k: TensorView,
    v: TensorView,
}

impl MimoState {
    /// 按几何零初始化四件状态。
    pub fn zero(
        head: usize,
        rank: usize,
        state: usize,
        headdim: usize,
        rope_angles: usize,
    ) -> Result<Self> {
        Ok(Self {
            angle: zero_f32(&[head, rope_angles])?,
            ssm: zero_f32(&[head, headdim, state])?,
            k: zero_f32(&[rank, head, state])?,
            v: zero_f32(&[head, headdim])?,
        })
    }

    /// RoPE 角度累积状态 `[N, Rd]`。
    pub fn angle(&self) -> &TensorView {
        &self.angle
    }

    /// SSM 递归状态 `[N, H, S]`。
    pub fn ssm(&self) -> &TensorView {
        &self.ssm
    }

    /// 上一 token 旋转后 B `[R, N, S]`。
    pub fn k(&self) -> &TensorView {
        &self.k
    }

    /// 上一 token x `[N, H]`。
    pub fn v(&self) -> &TensorView {
        &self.v
    }

    /// 层侧四件视图 → host 参考层物化 Slice（D1 状态桥，台账 §28.21 D1）。
    ///
    /// 形状由 [`MimoState::zero`] 契约锚定；读出的 Slice 供 `mimo_step` /
    /// `mimo_step_seq` 编排读取。序列前向接线时由编排调用，当前仅夹具引用。
    #[allow(dead_code)] // D1 状态桥；P1-D4 层内序列前向接线时由编排装配。
    pub(crate) fn to_host<E: HostScalar>(&self) -> Result<MimoStateHost<E>> {
        Ok(MimoStateHost {
            angle: read_view::<E>(self.angle())?,
            ssm: read_view::<E>(self.ssm())?,
            k: read_view::<E>(self.k())?,
            v: read_view::<E>(self.v())?,
        })
    }

    /// host 参考层四件物化 Slice → 层侧视图（D1 状态桥反向）。
    ///
    /// 回写状态时按各 Slice 维度编码到 `device` 上的连续视图；形状一致性由调用方
    /// 几何对账。序列前向回写递归状态时调用，当前仅夹具引用。
    #[allow(dead_code)] // D1 状态桥；P1-D4 层内序列前向回写状态时调用。
    pub(crate) fn from_host<E: HostScalar>(
        host: MimoStateHost<E>,
        device: DeviceId,
    ) -> Result<Self> {
        let angle = write_view(&host.angle.dims, &host.angle.elems, device.clone())?;
        let ssm = write_view(&host.ssm.dims, &host.ssm.elems, device.clone())?;
        let k = write_view(&host.k.dims, &host.k.elems, device.clone())?;
        let v = write_view(&host.v.dims, &host.v.elems, device)?;
        Ok(Self { angle, ssm, k, v })
    }
}

/// 装配一块全零主机 f32 连续视图（状态缓存零初始化用）。
fn zero_f32(dims: &[usize]) -> Result<TensorView> {
    let shape = Shape::new(dims);
    let numel = shape.numel_checked()?;
    let storage = Storage::from_host_f32(vec![0.0; numel], DeviceId::cpu());
    TensorView::contiguous(storage, shape)
}

// ── Mamba block 容器 ────────────────────────────────────────────────────

/// Mamba 块：输入投影 → 多路列段切分 → mixer → SwiGLU 门控 → 输出投影，可选残差连接。
///
/// 对外单入单出；内部把 `in_proj` 输出 `[L, P]` 按列段切出 `x / dt / b / c / z` 五路，
/// 前四段 view 成 `[L, head, dim]` 喂 mixer，`z` 段作门控经 `Gate(z, mixer_out) = silu(z)·mixer`，
/// 结果还原通道维走 `out_proj`。段边界由构造期给定（对齐真实 checkpoint 的投影拼接布局）；
/// 前置归一化子层留后续接入。
/// MambaBlock 几何与门控配置：多头维度、五段列段边界、残差开关；构造期一次性绑定。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MambaBlockConfig {
    pub head: usize,
    pub dim: usize,
    pub segs: [(usize, usize); 5],
    pub residual: bool,
}

pub struct MambaBlock {
    store: ParamStore,
    in_proj: Box<dyn Layer>,
    mixer: Box<dyn Layer>,
    out_proj: Box<dyn Layer>,
    head: usize,
    dim: usize,
    segs: [(usize, usize); 5],
    residual: bool,
    attrs: AttrMap,
}

impl MambaBlock {
    pub fn new(
        name: impl Into<String>,
        in_proj: Box<dyn Layer>,
        mixer: Box<dyn Layer>,
        out_proj: Box<dyn Layer>,
        config: MambaBlockConfig,
    ) -> Result<Self> {
        let MambaBlockConfig {
            head,
            dim,
            segs,
            residual,
        } = config;
        let channels = head
            .checked_mul(dim)
            .ok_or_else(|| FrameError::InvalidState("mamba_block: head*dim overflow".into()))?;
        for (lo, hi) in segs {
            if hi <= lo || hi - lo != channels {
                return Err(FrameError::shape_mismatch(&[channels], &[hi - lo]));
            }
        }
        let mut attrs = AttrMap::default();
        attrs.set("head", AttrValue::I64(head as i64));
        attrs.set("dim", AttrValue::I64(dim as i64));
        attrs.set("residual", AttrValue::Bool(residual));
        Ok(Self {
            store: ParamStore::new(name),
            in_proj,
            mixer,
            out_proj,
            head,
            dim,
            segs,
            residual,
            attrs,
        })
    }

    /// 投影输出列段切分：经 [`OpKind::Split`] 沿轴 1 取 `[lo, hi)` 段，输出连续二维
    /// `[L, channels]` 副本；段边界以 i32 边界张量传入算子，不在层内做非连续物化兜底。
    fn segment(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        proj: &TensorView,
        seg: (usize, usize),
        seq: usize,
    ) -> Result<TensorView> {
        let (lo, hi) = seg;
        let bounds = bounds_view(1, lo, hi, ctx.device())?;
        let out = run_one(
            ctx,
            registry,
            OpKind::Split,
            &[proj.clone(), bounds],
            "mamba split",
        )?;
        debug_assert_eq!(out.shape().dim(0), seq);
        Ok(out)
    }
}

/// 构造 `[axis, lo, hi]` i32 边界视图（split 算子的段规格输入）。
fn bounds_view(axis: usize, lo: usize, hi: usize, device: DeviceId) -> Result<TensorView> {
    let values = [axis as i32, lo as i32, hi as i32];
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let storage = Storage::from_host(bytes, DType::I32, device);
    TensorView::contiguous(storage, Shape::new(&[3]))
}

impl Layer for MambaBlock {
    fn kind(&self) -> LayerKind {
        LayerKind::MambaBlock
    }

    fn attrs(&self) -> Option<&AttrMap> {
        Some(&self.attrs)
    }

    fn forward_one(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        x: &TensorView,
    ) -> Result<TensorView> {
        let seq = x.shape().dim(0);
        let channels = self.head * self.dim;
        let proj = self.in_proj.forward_one(ctx, registry, x)?;
        // 列段为二维 `[L, C]` 切片；喂 mixer 前还原多头三维 `[L, H, D]`，mixer 输出再压回二维进 out_proj。
        let to_head = |view: TensorView| -> Result<TensorView> {
            view.view(Shape::new(&[seq, self.head, self.dim]))
        };
        let xs = to_head(self.segment(ctx, registry, &proj, self.segs[0], seq)?)?;
        let dt = to_head(self.segment(ctx, registry, &proj, self.segs[1], seq)?)?;
        let b = to_head(self.segment(ctx, registry, &proj, self.segs[2], seq)?)?;
        let c = to_head(self.segment(ctx, registry, &proj, self.segs[3], seq)?)?;
        let z = to_head(self.segment(ctx, registry, &proj, self.segs[4], seq)?)?;
        let mixed = self.mixer.forward(ctx, registry, &[xs, dt, b, c])?;
        let gated = run_one(
            ctx,
            registry,
            OpKind::Gate,
            &[z, mixed[0].clone()],
            "mamba swiglu gate",
        )?;
        let gated_flat = gated.view(Shape::new(&[seq, channels]))?;
        let out = self.out_proj.forward_one(ctx, registry, &gated_flat)?;
        if self.residual {
            run_one(
                ctx,
                registry,
                OpKind::Add,
                &[x.clone(), out],
                "mamba block residual",
            )
        } else {
            Ok(out)
        }
    }
}

impl Module for MambaBlock {
    fn name(&self) -> &str {
        self.store.name()
    }

    fn children(&self) -> Vec<&dyn Module> {
        vec![&*self.in_proj, &*self.mixer, &*self.out_proj]
    }

    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        vec![&mut *self.in_proj, &mut *self.mixer, &mut *self.out_proj]
    }
}

// ── Mamba-3 MIMO block 容器（八段列切） ──────────────────────────────────

/// MIMO `in_proj` 八段段名序，对齐上游 `proj_splits`：
/// `[z, x, B, C, dd_dt, dd_A, trap, angles]`。
pub(crate) const MIMO_BLOCK_SEGS: [&str; 8] =
    ["z", "x", "B", "C", "dd_dt", "dd_A", "trap", "angles"];

/// MIMO block 容器：输入投影 → 八段列切 → MIMO mixer → 输出投影，可选残差。
///
/// 与旧 SISO 五段 [`MambaBlock`] 分族：段表为八段左闭右开区间 `(lo, hi)`，构造期对账
/// 段数、非负与左右连续；序列递归状态通道未接，前向返回未接状态（见台账 §28.6）。
pub struct MimoBlock {
    store: ParamStore,
    in_proj: Box<dyn Layer>,
    mixer: Box<dyn Layer>,
    out_proj: Box<dyn Layer>,
    segs: Vec<(usize, usize)>,
    residual: bool,
    attrs: AttrMap,
}

impl MimoBlock {
    /// 装配 MIMO block；`segs` 段序对齐 [`MIMO_BLOCK_SEGS`]，`attrs` 承载几何与残差配置。
    pub fn new(
        name: impl Into<String>,
        in_proj: Box<dyn Layer>,
        mixer: Box<dyn Layer>,
        out_proj: Box<dyn Layer>,
        segs: Vec<(usize, usize)>,
        residual: bool,
        attrs: AttrMap,
    ) -> Result<Self> {
        if segs.len() != MIMO_BLOCK_SEGS.len() {
            return Err(FrameError::shape_mismatch(
                &[MIMO_BLOCK_SEGS.len()],
                &[segs.len()],
            ));
        }
        let mut prev_hi: Option<usize> = None;
        for &(lo, hi) in &segs {
            if hi <= lo {
                return Err(FrameError::shape_mismatch(&[lo], &[hi]));
            }
            if let Some(ph) = prev_hi {
                if ph != lo {
                    return Err(FrameError::InvalidState(
                        "mimo_block: projection segments must be contiguous".into(),
                    ));
                }
            }
            prev_hi = Some(hi);
        }
        let mut attrs = attrs;
        attrs.set("recurrent", AttrValue::Bool(true));
        Ok(Self {
            store: ParamStore::new(name),
            in_proj,
            mixer,
            out_proj,
            segs,
            residual,
            attrs,
        })
    }

    /// 八段列切区间（段名序见 [`MIMO_BLOCK_SEGS`]）。
    pub fn segments(&self) -> &[(usize, usize)] {
        &self.segs
    }

    /// 残差连接开关（前向残差分支接线时读取）。
    pub fn residual(&self) -> bool {
        self.residual
    }

    /// 是否携带逐 token 递归状态缓存（MIMO Block 为 `true`）；状态族识别元数据走属性通道，
    /// 跨调用状态入出参 trait 通道仍属 P2（台账 §28.25）。
    pub fn is_recurrent(&self) -> bool {
        self.attrs.bool("recurrent").unwrap_or(false)
    }

    /// 几何属性读取；缺失即对账错误（蓝图构造期已回填，前向只做取出）。
    fn geom(&self, key: &str) -> Result<usize> {
        self.attrs
            .i64(key)
            .map(|v| v as usize)
            .ok_or_else(|| FrameError::InvalidState(format!("mimo_block: attr `{key}` missing")))
    }

    /// mixer 子树七槽参数 → host 参考权重（复用 D2 权重桥，台账 §28.21 D2）。
    ///
    /// `B_bias / C_bias` 是上游 bias 前置加法槽，host 编排未入权重包（P2 残余）；权重经
    /// 子树参数树按名取出，不向下 downcast，避免擦除 trait 引入 `Any` 对象边界。
    fn weights_host<E: HostScalar>(&self) -> Result<MimoWeights<E>> {
        mimo_weights_host(&self.mixer.flatten_parameters(), "mimo_block: mixer")
    }
}

impl Layer for MimoBlock {
    fn kind(&self) -> LayerKind {
        LayerKind::MimoBlock
    }

    fn attrs(&self) -> Option<&AttrMap> {
        Some(&self.attrs)
    }

    fn forward(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        inputs: &[TensorView],
    ) -> Result<Vec<TensorView>> {
        let x = inputs
            .first()
            .ok_or_else(|| FrameError::InvalidState("mimo_block: empty inputs".into()))?;
        let head = self.geom("head")?;
        let rank = self.geom("rank")?;
        let state = self.geom("state")?;
        let headdim = self.geom("headdim")?;
        let rope_angles = self.geom("rope_angles")?;
        let a_floor = self.attrs.f32("a_floor").unwrap_or(1e-4);

        // 输入投影 → 八段列切（段表来自构造期蓝图，台账 §28.24 D3a）。
        let proj = self.in_proj.forward_one(ctx, registry, x)?;
        let proj_s = read_view::<f32>(&proj)?;
        let parts = split_projections(&proj_s, &self.segs)?;

        // 递归状态序列前向从零状态起，在 host 编排内栈上逐 token 流转；末态不跨调用回写
        // （增量推理缓存入出参属 P2，`Layer` trait 无状态通道）。
        let weights = self.weights_host::<f32>()?;
        let init = MimoState::zero(head, rank, state, headdim, rope_angles)?.to_host::<f32>()?;
        let (y, _end) = mimo_block_seq(
            &parts,
            head,
            rank,
            state,
            headdim,
            rope_angles,
            &weights,
            init,
            a_floor,
        )?;

        // scan 输出 `[L, N, H]` 展平回 `[L, N·H]`，经输出投影回模型维。
        let l = y.dims[0];
        let y_flat = reshape(&y, &[l, head * headdim])?;
        let y_view = write_view(&y_flat.dims, &y_flat.elems, x.device())?;
        let out = self.out_proj.forward_one(ctx, registry, &y_view)?;
        Ok(vec![out])
    }

    fn forward_one(
        &self,
        _ctx: &dyn ExecutionContext,
        _registry: &dyn KernelRunner,
        _x: &TensorView,
    ) -> Result<TensorView> {
        // 增量单 token 跨调用缓存入出参仍属 P2（`Layer` trait 无状态通道）；整段序列前向
        // 经 [`Layer::forward`] 栈上流转，本入口保留未接状态。
        Err(FrameError::InvalidState(
            "mimo_block: incremental recurrent cache not wired (see §28.6)".into(),
        ))
    }
}

impl Module for MimoBlock {
    fn name(&self) -> &str {
        self.store.name()
    }

    fn children(&self) -> Vec<&dyn Module> {
        vec![&*self.in_proj, &*self.mixer, &*self.out_proj]
    }

    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        vec![&mut *self.in_proj, &mut *self.mixer, &mut *self.out_proj]
    }
}

/// Mamba 顶层块：`x ← x + block(norm1(x))`，再 `x ← x + mlp(norm2(x))`。
///
/// 对应 Mamba/Transformer 残差块的两段预归一结构：SSM 子层与 MLP 子层各带独立归一化与
/// 残差流；四个子层（`norm1 / block / norm2 / mlp`）由构造期注入，容器内不写按类型分支。
pub struct MambaLayer {
    store: ParamStore,
    norm1: Box<dyn Layer>,
    block: Box<dyn Layer>,
    norm2: Box<dyn Layer>,
    mlp: Box<dyn Layer>,
}

impl MambaLayer {
    pub fn new(
        name: impl Into<String>,
        norm1: Box<dyn Layer>,
        block: Box<dyn Layer>,
        norm2: Box<dyn Layer>,
        mlp: Box<dyn Layer>,
    ) -> Self {
        Self {
            store: ParamStore::new(name),
            norm1,
            block,
            norm2,
            mlp,
        }
    }
}

impl Layer for MambaLayer {
    fn kind(&self) -> LayerKind {
        LayerKind::MambaLayer
    }

    fn forward(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        inputs: &[TensorView],
    ) -> Result<Vec<TensorView>> {
        let x = inputs
            .first()
            .cloned()
            .ok_or_else(|| FrameError::InvalidState("mamba layer: empty inputs".into()))?;
        let h1 = crate::tensor::first_view(
            self.norm1
                .forward(ctx, registry, std::slice::from_ref(&x))?,
            "norm1",
        )?;
        let y1 = crate::tensor::first_view(
            self.block
                .forward(ctx, registry, std::slice::from_ref(&h1))?,
            "block",
        )?;
        let x = run_one(
            ctx,
            registry,
            OpKind::Add,
            &[x, y1],
            "mamba layer residual 1",
        )?;
        let h2 = crate::tensor::first_view(
            self.norm2
                .forward(ctx, registry, std::slice::from_ref(&x))?,
            "norm2",
        )?;
        let y2 = crate::tensor::first_view(
            self.mlp.forward(ctx, registry, std::slice::from_ref(&h2))?,
            "mlp",
        )?;
        let out = run_one(
            ctx,
            registry,
            OpKind::Add,
            &[x, y2],
            "mamba layer residual 2",
        )?;
        Ok(vec![out])
    }

    fn forward_one(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        x: &TensorView,
    ) -> Result<TensorView> {
        let h1 = self.norm1.forward_one(ctx, registry, x)?;
        let y1 = self.block.forward_one(ctx, registry, &h1)?;
        let x = run_one(
            ctx,
            registry,
            OpKind::Add,
            &[x.clone(), y1],
            "mamba layer residual 1",
        )?;
        let h2 = self.norm2.forward_one(ctx, registry, &x)?;
        let y2 = self.mlp.forward_one(ctx, registry, &h2)?;
        run_one(
            ctx,
            registry,
            OpKind::Add,
            &[x, y2],
            "mamba layer residual 2",
        )
    }
}

impl Module for MambaLayer {
    fn name(&self) -> &str {
        self.store.name()
    }

    fn children(&self) -> Vec<&dyn Module> {
        vec![&*self.norm1, &*self.block, &*self.norm2, &*self.mlp]
    }

    fn children_mut(&mut self) -> Vec<&mut (dyn Module + '_)> {
        vec![
            &mut *self.norm1,
            &mut *self.block,
            &mut *self.norm2,
            &mut *self.mlp,
        ]
    }
}

// ── 内部工具 ────────────────────────────────────────────────────────────

/// MIMO 七槽权重桥：按名从参数树取 host 视图装配 [`MimoWeights`]；`label` 为错误前缀（族: 槽位类）。
fn mimo_weights_host<E: HostScalar>(params: &[&Parameter], label: &str) -> Result<MimoWeights<E>> {
    let take = |name: &str| -> Result<_> {
        let slot = params
            .iter()
            .find(|p| p.name() == name)
            .ok_or_else(|| FrameError::InvalidState(format!("{label} slot `{name}` missing")))?;
        read_view::<E>(slot.tensor())
    };
    Ok(MimoWeights {
        dt_bias: take("dt_bias")?,
        d: take("D")?,
        b_norm_w: take("B_norm.weight")?,
        c_norm_w: take("C_norm.weight")?,
        mimo_x: take("mimo_x")?,
        mimo_z: take("mimo_z")?,
        mimo_o: take("mimo_o")?,
    })
}

/// 按 state dict 名前缀批量取权重（供权重加载 / 检查点复用）。
pub fn subset_state(
    state: &HashMap<String, TensorView>,
    prefix: &str,
) -> HashMap<String, TensorView> {
    state
        .iter()
        .filter_map(|(k, v)| {
            k.strip_prefix(prefix)
                .map(|rest| (rest.trim_start_matches('.').to_string(), v.clone()))
        })
        .collect()
}
