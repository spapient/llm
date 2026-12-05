//! SSM/MIMO 状态空间族内置层：SISO Mamba mixer/block/layer、Mamba-3 MIMO mixer/block/state。
//!
//! 叶子参数登记进 [`ParamStore`]，容器子层经 [`Module`] 递归收集；几何超参与段表进属性表，
//! 构造期一次性形状对账。基础族（线性/嵌入/归一化/激活/容器）见 [`super::basic`]。

use crate::api::run_one;
use crate::api::{ExecutionContext, KernelRegistry, KernelRunner};
use crate::container_store;
use crate::dtype::DType;
use crate::identity::DeviceId;
use crate::leaf_store;
use crate::nn::kind::LayerKind;
use crate::nn::layer::{bind_children, resident_ops_children, Layer};
use crate::nn::store::LeafStore;
use crate::prof::module::Module;
use crate::prof::operator::{AttrMap, AttrValue, OpKind};
use crate::prof::parameter::Parameter;
use crate::prof::store::ParamStore;
use crate::reference::host::{
    conv1d_step, expand_axis, mimo_block_seq, mimo_step, read_view, reshape, silu_value,
    split_projections, ssm_step, write_view, HostScalar, MimoStateHost, MimoWeights, Slice,
};
use crate::shape::Shape;
use crate::std::error::{FrameError, Result};
use crate::storage::Storage;
use crate::tensor::TensorView;
use std::collections::HashMap;

/// 未接线前向桩：多输入 / 递归状态流水线未接时统一报 `InvalidState`（见 §28.6）。
macro_rules! stub_forward_one {
    ($msg:literal) => {
        fn forward_one(
            &self,
            _ctx: &dyn ExecutionContext,
            _registry: &dyn KernelRunner,
            _x: &TensorView,
        ) -> Result<TensorView> {
            Err(FrameError::InvalidState($msg.into()))
        }
    };
}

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

    /// 因果卷积：`[L,H,D]` 压平 `[L,C]` 过 `Conv1dCausal`，再还原回 `[L,H,D]` 喂状态扫描。
    fn causal_conv(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        x: &TensorView,
        seq: usize,
        channels: usize,
    ) -> Result<TensorView> {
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
        z_flat.view(Shape::new(&[seq, self.head, self.dim]))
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
        let channels = head * dim;
        let z = self.causal_conv(ctx, registry, x, seq, channels)?;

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

    stub_forward_one!("mamba_mixer: multi-input layer, use forward with [x, dt, b, c]");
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

    stub_forward_one!("mimo_mixer: recurrent state pipeline not wired (see §28.6)");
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
    /// 形状由 [`MimoState::zero`] 契约锚定；读出的 Slice 供 [`mimo_step`] 编排读取，
    /// [`MimoBlock::forward_step`] 跨调用 carry 在此读取状态。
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
    /// 几何对账。[`MimoBlock::forward_step`] 每步回写递归状态经此入口。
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
/// SISO Mamba 递归状态缓存（主机侧）：`ssm [H, N]` 逐头隐状态 + `conv` 因果卷积滑动
/// 窗口（行主序 `[filled, C]`，最旧在前，容量 `k-1` 个 token）。跨调用 carry 由
/// [`MambaBlock::forward_step`] 读改；零初始化经 [`MambaBlock::zero_state`]。
#[derive(Debug)]
pub struct SisoState {
    ssm: Vec<f32>,
    conv: Vec<f32>,
}

impl SisoState {
    /// 零初始化：ssm `[H·N]` 全零、窗口空。
    pub fn zero(head: usize, state: usize) -> Self {
        Self {
            ssm: vec![0.0; head * state],
            conv: Vec::new(),
        }
    }

    /// 逐头隐状态（读取证，`[H·N]` 行主序）。
    pub fn ssm(&self) -> &[f32] {
        &self.ssm
    }

    /// 卷积窗口（读取证，`[filled·C]` 行主序，最旧在前）。
    pub fn conv(&self) -> &[f32] {
        &self.conv
    }
}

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
            span_nonempty(lo, hi, "mamba_block")?;
            if hi - lo != channels {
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

    /// 零初始化 SISO 递归状态缓存：ssm `[H·N]` 全零 + 卷积窗口空（几何取自 mixer 权重）。
    pub fn zero_state(&self) -> Result<SisoState> {
        let (_, _, a, _, _) =
            siso_weights_host::<f32>(&self.mixer.flatten_parameters(), "mamba_block: mixer")?;
        Ok(SisoState::zero(self.head, a.dims[1]))
    }

    /// 单 token 增量步进：读入 `state` 缓存 → host 因果卷积单步 → host SISO SSM 单步 →
    /// SwiGLU 门控 → out_proj（+ 可选残差），输出 `[1, C]`。与整段 `forward_one` 共享
    /// 同一数学（`conv1d_step`/`ssm_step` 分别与 `conv1d_causal`/`ssm_scan` 同源），
    /// 序列循环外置给调用方跨调用 carry。
    pub fn forward_step(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        state: &mut SisoState,
        x: &TensorView,
    ) -> Result<TensorView> {
        let channels = self.head * self.dim;
        let shape = x.shape();
        if shape.rank() != 2 || shape.dim(0) != 1 || shape.dim(1) != channels {
            return Err(FrameError::shape_mismatch(&[1, channels], shape.dims()));
        }
        // 输入投影 → 五段列切；单 token 段形状 `[1, C]`。
        let proj = self.in_proj.forward_one(ctx, registry, x)?;
        let proj_s = read_view::<f32>(&proj)?;
        let parts = split_projections(&proj_s, &self.segs)?;

        let (conv_w, conv_b, a, d, dt_bias) =
            siso_weights_host::<f32>(&self.mixer.flatten_parameters(), "mamba_block: mixer")?;
        let k = conv_w.dims[2];

        // 段重排 `[H, D]`；B/C 2D 口径 rank=D、N=1（同 [`ssm_scan`] 的 [L,H,D]）。
        let xs = reshape(&parts[0], &[self.head, self.dim])?;
        let dt = reshape(&parts[1], &[self.head, self.dim])?;
        let b = reshape(&parts[2], &[self.head, self.dim])?;
        let c = reshape(&parts[3], &[self.head, self.dim])?;
        let z = reshape(&parts[4], &[self.head, self.dim])?;

        // 因果卷积单步（窗口在 `state.conv` 内推进）→ [H, D]。
        let xs_flat = reshape(&xs, &[channels])?;
        let conv_y = conv1d_step(&xs_flat, &conv_w, conv_b.as_ref(), &mut state.conv, k)?;
        let conv_y = reshape(&conv_y, &[self.head, self.dim])?;

        // dt_b = dt + dt_bias → SISO SSM 单步（`state.ssm` 入出参）。
        let dt_b = Slice {
            dims: dt.dims.clone(),
            elems: dt
                .elems
                .iter()
                .zip(dt_bias.elems.iter())
                .map(|(u, v)| u + v)
                .collect(),
        };
        let y = ssm_step(&conv_y, &dt_b, &a, &b, &c, &d, &mut state.ssm)?;

        // SwiGLU 门控：`out = silu(z) · y`（对齐 RefGate 数学）。
        let gate = Slice {
            dims: y.dims.clone(),
            elems: z
                .elems
                .iter()
                .zip(y.elems.iter())
                .map(|(&zv, &yv)| silu_value(zv) * yv)
                .collect(),
        };
        let flat = reshape(&gate, &[1, channels])?;
        let y_view = write_view(&flat.dims, &flat.elems, x.device())?;
        let out = self.out_proj.forward_one(ctx, registry, &y_view)?;
        if self.residual {
            let xv = read_view::<f32>(x)?;
            let ov = read_view::<f32>(&out)?;
            let sum: Vec<f32> = xv
                .elems
                .iter()
                .zip(ov.elems.iter())
                .map(|(u, v)| u + v)
                .collect();
            write_view(&ov.dims, &sum, x.device())
        } else {
            Ok(out)
        }
    }
}

/// 段表区间非空不变量：`hi > lo`；空区间按布局非法状态拒绝（与宽度/连续规则解耦）。
fn span_nonempty(lo: usize, hi: usize, owner: &str) -> Result<()> {
    if hi <= lo {
        return Err(FrameError::InvalidState(format!(
            "{owner}: segment interval [{lo}, {hi}) is empty"
        )));
    }
    Ok(())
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

    /// 出入投影两路权重一次上传常驻显存（推理轨）；mixer 无矩阵乘权重，保持默认无操作。
    fn bind_resident(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<()> {
        bind_children(
            [&*self.in_proj, &*self.mixer, &*self.out_proj],
            ctx,
            registry,
            x,
        )
    }

    fn resident_ops(&self, device: &DeviceId) -> usize {
        resident_ops_children([&*self.in_proj, &*self.mixer, &*self.out_proj], device)
    }
}

container_store!(MambaBlock, [in_proj, mixer, out_proj]);

/// SISO `in_proj` 五段段名序，对齐 [`MambaBlock`] 前向切片：`[x, dt, b, c, z]`。
pub(crate) const SISO_BLOCK_SEGS: [&str; 5] = ["x", "dt", "b", "c", "z"];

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
            span_nonempty(lo, hi, "mimo_block")?;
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

    /// 按几何零初始化跨调用递归状态缓存（增量推理入口的显式状态句柄）。
    pub fn zero_state(&self) -> Result<MimoState> {
        MimoState::zero(
            self.geom("head")?,
            self.geom("rank")?,
            self.geom("state")?,
            self.geom("headdim")?,
            self.geom("rope_angles")?,
        )
    }

    /// 单 token 增量步进：读入 `state` 缓存 → host 单步扫描（[`mimo_step`]）→ 回写 `state`，
    /// 输出经 out_proj 回模型维。
    ///
    /// 输入 `[1, d_model]`；与 [`Layer::forward`] 的整段序列路径共享同一数学（八段列切 →
    /// 递归扫描 → 输出投影），只把序列循环外置给调用方跨调用 carry——流式逐 token 推理的
    /// 状态通道由此闭合。
    pub fn forward_step(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        state: &mut MimoState,
        x: &TensorView,
    ) -> Result<TensorView> {
        let shape = x.shape();
        if shape.rank() != 2 || shape.dim(0) != 1 {
            return Err(FrameError::shape_mismatch(&[1, shape.dim(0)], shape.dims()));
        }
        let head = self.geom("head")?;
        let rank = self.geom("rank")?;
        let state_dim = self.geom("state")?;
        let headdim = self.geom("headdim")?;
        let rope_angles = self.geom("rope_angles")?;
        let a_floor = self.attrs.f32("a_floor").unwrap_or(1e-4);

        // 输入投影 → 八段列切；单 token 段形状 `[1, width_i]`。
        let proj = self.in_proj.forward_one(ctx, registry, x)?;
        let proj_s = read_view::<f32>(&proj)?;
        let parts = split_projections(&proj_s, &self.segs)?;

        // 重排到 [`mimo_step`] 契约形状（与 [`mimo_block_seq`] 同口径，seq=1）。
        let z = reshape(&parts[0], &[head, headdim])?;
        let xs = reshape(&parts[1], &[head, headdim])?;
        let b = expand_axis(&reshape(&parts[2], &[rank, 1, state_dim])?, 1, head)?;
        let c = expand_axis(&reshape(&parts[3], &[rank, 1, state_dim])?, 1, head)?;
        let dd_dt = reshape(&parts[4], &[head])?;
        let dd_a = reshape(&parts[5], &[head])?;
        let trap = reshape(&parts[6], &[head])?;
        let angles = expand_axis(&reshape(&parts[7], &[1, rope_angles])?, 0, head)?;

        let weights = self.weights_host::<f32>()?;
        let host = state.to_host::<f32>()?;
        let (y, next) = mimo_step(
            &xs, &z, &b, &c, &dd_dt, &dd_a, &trap, &angles, &weights, &host, a_floor,
        )?;
        *state = MimoState::from_host::<f32>(next, x.device())?;

        let y_flat = reshape(&y, &[1, head * headdim])?;
        let y_view = write_view(&y_flat.dims, &y_flat.elems, x.device())?;
        self.out_proj.forward_one(ctx, registry, &y_view)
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

    /// 出入投影两路权重一次上传常驻显存（推理轨）；mixer 无矩阵乘权重，保持默认无操作。
    fn bind_resident(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<()> {
        bind_children(
            [&*self.in_proj, &*self.mixer, &*self.out_proj],
            ctx,
            registry,
            x,
        )
    }

    fn resident_ops(&self, device: &DeviceId) -> usize {
        resident_ops_children([&*self.in_proj, &*self.mixer, &*self.out_proj], device)
    }

    // 无状态单入单出入口对递归层语义不完整：单 token 步进须带 [`MimoState`] 缓存，
    // 走 [`MimoBlock::forward_step`]；整段序列前向经 [`Layer::forward`] 栈上流转。
    stub_forward_one!(
        "mimo_block: stateless single-token entry undefined, use forward_step with MimoState"
    );
}

container_store!(MimoBlock, [in_proj, mixer, out_proj]);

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

    /// 递归把块内 / MLP 内全部矩阵乘权重一次上传常驻显存（推理轨）；归一化层无矩阵乘
    /// 权重，保持默认无操作。
    fn bind_resident(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        x: &TensorView,
    ) -> Result<()> {
        bind_children(
            [&*self.norm1, &*self.block, &*self.norm2, &*self.mlp],
            ctx,
            registry,
            x,
        )
    }

    fn resident_ops(&self, device: &DeviceId) -> usize {
        resident_ops_children(
            [&*self.norm1, &*self.block, &*self.norm2, &*self.mlp],
            device,
        )
    }
}

container_store!(MambaLayer, [norm1, block, norm2, mlp]);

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

/// mixer 子树五槽参数 → host 参考权重（SISO 步进编排用）：`conv_w [C,C,K]`（
/// 可选 `conv_b [C]`）、`a [H,N]`、`d [H,D]`、`dt_bias [H,D]`。与 [`ssm_step`] /
/// [`conv1d_step`] 契约对齐；参数树按名取出，不向下 downcast。
/// mixer 子树五槽参数 → host 参考权重的返回类型：`(conv_w, conv_b?, a, d, dt_bias)`。
type SisoHostWeights<E> = (Slice<E>, Option<Slice<E>>, Slice<E>, Slice<E>, Slice<E>);

fn siso_weights_host<E: HostScalar>(
    params: &[&Parameter],
    label: &str,
) -> Result<SisoHostWeights<E>> {
    let take = |name: &str| -> Result<_> {
        let slot = params
            .iter()
            .find(|p| p.name() == name)
            .ok_or_else(|| FrameError::InvalidState(format!("{label} slot `{name}` missing")))?;
        read_view::<E>(slot.tensor())
    };
    let conv_b = params
        .iter()
        .find(|p| p.name() == "conv_b")
        .map(|p| read_view::<E>(p.tensor()))
        .transpose()?;
    Ok((
        take("conv_w")?,
        conv_b,
        take("a")?,
        take("d")?,
        take("dt_bias")?,
    ))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::DeviceId;
    use crate::nn::basic::{Linear, RmsNorm, Sequential};
    use crate::nn::kind::LayerKind;
    use crate::nn::layer::Layer;
    use crate::nn::registry::builtin_registry;
    use crate::nn::stub::StubLayer;
    use crate::prof::module::Module;
    use crate::prof::operator::{AttrMap, AttrValue};
    use crate::prof::parameter::{Parameter, ParameterSet};
    use crate::reference::host::{MimoStateHost, Slice};
    use crate::std::error::FrameError;
    use crate::test::fixture_leaf_spec as spec;
    use crate::test::{fixture_cpu_ctx, fixture_f32, fixture_reference_registry, read_f32};
    use std::collections::HashMap;

    crate::rstest!(mamba_mixer_wires_conv_then_ssm_scan, [] {
        // H=1, D=1, L=2, K=2, rank=1。序列张量 `[L,H,D]=[2,1,1]`；卷积在通道维压平为 `[L,C]`，扫描在还原后的序列上递归。
        let conv_w = Parameter::frozen("conv_w", fixture_f32(&[1, 1, 2], &[1.0, 2.0]));
        let a = Parameter::frozen("a", fixture_f32(&[1, 1], &[-1.0]));
        let d = Parameter::frozen("d", fixture_f32(&[1, 1], &[0.0]));
        let dt_bias = Parameter::frozen("dt_bias", fixture_f32(&[1, 1], &[0.0]));
        let mixer = MambaMixer::new("mixer", conv_w, None, a, d, dt_bias, 1, 1, 1, 2, 1)
            .expect("mixer constructs");
        assert_eq!(mixer.channels(), 1);
        assert_eq!(
            mixer.attrs().and_then(|v| v.i64("head")),
            Some(1)
        );

        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let x = fixture_f32(&[2, 1, 1], &[1.0, 2.0]);
        let dt = fixture_f32(&[2, 1, 1], &[0.5, 0.5]);
        let b = fixture_f32(&[2, 1, 1], &[1.0, 1.0]);
        let c = fixture_f32(&[2, 1, 1], &[1.0, 1.0]);
        let out = mixer
            .forward(&ctx, &registry, &[x, dt, b, c])
            .expect("mixer forward");
        let values = read_f32(&out[0]);
        assert_eq!(out[0].shape().dims(), &[2, 1, 1]);
        assert!((values[0] - 1.0).abs() < 1e-6);
        assert!((values[1] - 3.106_530_7).abs() < 1e-5);
    });

    crate::rstest!(mamba_mixer_rearranges_multi_head_channels, [] {
        // H=2, D=1, L=2, K=1（单位核卷积恒等）；两头状态独立递归，验证 `[L,C]↔[L,H,D]` 压平/还原对账。
        let conv_w = Parameter::frozen("conv_w", fixture_f32(&[2, 2, 1], &[1.0, 0.0, 0.0, 1.0]));
        let a = Parameter::frozen("a", fixture_f32(&[2, 1], &[-1.0, -1.0]));
        let d = Parameter::frozen("d", fixture_f32(&[2, 1], &[0.0, 0.0]));
        let dt_bias = Parameter::frozen("dt_bias", fixture_f32(&[2, 1], &[0.0, 0.0]));
        let mixer = MambaMixer::new("mixer", conv_w, None, a, d, dt_bias, 2, 1, 1, 1, 1)
            .expect("mixer constructs");
        assert_eq!(mixer.channels(), 2);

        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let x = fixture_f32(&[2, 2, 1], &[1.0, 2.0, 1.0, 2.0]);
        let dt = fixture_f32(&[2, 2, 1], &[0.5, 0.5, 0.5, 0.5]);
        let b = fixture_f32(&[2, 2, 1], &[1.0; 4]);
        let c = fixture_f32(&[2, 2, 1], &[1.0; 4]);
        let out = mixer
            .forward(&ctx, &registry, &[x, dt, b, c])
            .expect("mixer multi-head forward");
        let values = read_f32(&out[0]);
        assert_eq!(out[0].shape().dims(), &[2, 2, 1]);
        // 头 0 输入 1：y=[0.5, 0.80327]；头 1 输入 2：y=[1.0, 1.60653]。
        assert!((values[0] - 0.5).abs() < 1e-6);
        assert!((values[1] - 1.0).abs() < 1e-6);
        assert!((values[2] - 0.803_265_4).abs() < 1e-5);
        assert!((values[3] - 1.606_530_7).abs() < 1e-5);
    });

    // 单头 d_model=1 SISO Mamba block 夹具：in_proj `[1,5]`、conv 核宽 `k`、out_proj `[1,1]`、
    // 开残差。参数全实数，供前向与流式对拍复用。
    fn mamba_block_small(k: usize) -> MambaBlock {
        let in_w = Parameter::frozen("in_w", fixture_f32(&[1, 5], &[1.0, 0.5, 1.0, 1.0, 1.0]));
        let in_proj = Linear::new("in_proj", in_w, None).expect("in_proj constructs");
        let out_w = Parameter::frozen("out_w", fixture_f32(&[1, 1], &[1.0]));
        let out_proj = Linear::new("out_proj", out_w, None).expect("out_proj constructs");

        let conv_elems: Vec<f32> = (0..k).map(|i| 1.0 / (i + 1) as f32).collect();
        let conv_w = Parameter::frozen("conv_w", fixture_f32(&[1, 1, k], &conv_elems));
        let a = Parameter::frozen("a", fixture_f32(&[1, 1], &[-1.0]));
        let d = Parameter::frozen("d", fixture_f32(&[1, 1], &[0.0]));
        let dt_bias = Parameter::frozen("dt_bias", fixture_f32(&[1, 1], &[0.0]));
        let mixer = MambaMixer::new("mixer", conv_w, None, a, d, dt_bias, 1, 1, 1, k, 1)
            .expect("mixer constructs");

        let segs = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)];
        let config = MambaBlockConfig {
            head: 1,
            dim: 1,
            segs,
            residual: true,
        };
        MambaBlock::new(
            "block",
            Box::new(in_proj),
            Box::new(mixer),
            Box::new(out_proj),
            config,
        )
        .expect("block constructs")
    }

    crate::rstest!(mamba_block_wires_proj_mixer_proj_with_residual, [] {
        // d_model=1, L=2, H=1, D=1；in_proj `[1,5]` 切 x/dt/b/c/z 五段各 1 列，单头 mixer，
        // z 经 SiLU 与 mixer 输出 SwiGLU 门控，out_proj `[1,1]` 还原通道，最后加输入残差。
        let block = mamba_block_small(1);
        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let x = fixture_f32(&[2, 1], &[1.0, 1.0]);

        let out = block
            .forward_one(&ctx, &registry, &x)
            .expect("block forward");
        let values = read_f32(&out);
        assert_eq!(out.shape().dims(), &[2, 1]);
        // z=1 → silu(1)≈0.73106；mixer y=[0.5, 0.803265]，门控后 ×silu(z)，残差 +x=[1,1]。
        assert!((values[0] - 1.365_53).abs() < 1e-5);
        assert!((values[1] - 1.587_23).abs() < 1e-5);
    });

    crate::rstest!(mamba_block_stream_steps_match_batched_forward_one, [] {
        // 流式契约（k=1 无卷积历史）：zero 状态逐 token `forward_step` 循环（ssm 状态跨
        // 调用 carry），输出拼接与整段 `forward_one` 一致，且步进后 ssm 状态非零。
        let block = mamba_block_small(1);
        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let l = 4;
        let elems: Vec<f32> = (0..l).map(|v| v as f32 + 1.0).collect();

        let batched = block
            .forward_one(&ctx, &registry, &fixture_f32(&[l, 1], &elems))
            .expect("batched forward");
        let batched_flat = read_f32(&batched);

        let mut state: SisoState = block.zero_state().expect("zero state");
        let mut streamed = Vec::with_capacity(l);
        for e in elems {
            let out = block
                .forward_step(&ctx, &registry, &mut state, &fixture_f32(&[1, 1], &[e]))
                .expect("single-token step");
            streamed.extend_from_slice(&read_f32(&out));
        }
        for (i, (a, b)) in batched_flat.iter().zip(streamed.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "token-stream vs batch mismatch at {i}: {a} != {b}"
            );
        }
        let ssm_after = state.ssm();
        assert!(
            ssm_after.iter().any(|v| v.abs() > 1e-6),
            "ssm state should advance over streamed steps"
        );
    });

    crate::rstest!(mamba_block_conv_window_carries_across_steps, [] {
        // 卷积窗口跨调用 carry（k=3）：流式逐 token 与整段 forward_one 一致——窗口历史
        // 在 `state.conv` 内推进，前 k-1 步零 pad 语义与因果卷积整段口径对齐。
        let block = mamba_block_small(3);
        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let l = 5;
        let elems: Vec<f32> = (0..l).map(|v| 0.5 * (v as f32) + 0.5).collect();

        let batched = block
            .forward_one(&ctx, &registry, &fixture_f32(&[l, 1], &elems))
            .expect("batched forward");
        let batched_flat = read_f32(&batched);

        let mut state: SisoState = block.zero_state().expect("zero state");
        let mut streamed = Vec::with_capacity(l);
        for e in elems {
            let out = block
                .forward_step(&ctx, &registry, &mut state, &fixture_f32(&[1, 1], &[e]))
                .expect("single-token step");
            streamed.extend_from_slice(&read_f32(&out));
        }
        assert_eq!(state.conv().len(), 2, "window holds k-1 tokens");
        for (i, (a, b)) in batched_flat.iter().zip(streamed.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "conv-window stream vs batch mismatch at {i}: {a} != {b}"
            );
        }
    });

    crate::rstest!(mamba_block_forward_step_rejects_batched_input, [] {
        // 步进入口严格单 token：`[1, C]` 之外拒绝（批量路径归 forward_one）。
        let block = mamba_block_small(1);
        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let batch = fixture_f32(&[2, 1], &[1.0, 1.0]);
        let err = block
            .forward_step(&ctx, &registry, &mut block.zero_state().expect("zero"), &batch)
            .expect_err("batch input must be rejected");
        assert!(matches!(err, FrameError::ShapeMismatch { .. }));
    });

    crate::rstest!(mamba_layer_wires_two_pre_norm_residuals, [] {
        // 四个子层均为恒等桩：`x ← x + id(x) = 2x`，第二段 `out ← 2x + id(2x) = 4x`，
        // 用以独立验证 MambaLayer 两段预归一残差的相加接线与子层递归收集。
        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();
        let layer = MambaLayer::new(
            "layer",
            Box::new(StubLayer::new("norm1")),
            Box::new(StubLayer::new("block")),
            Box::new(StubLayer::new("norm2")),
            Box::new(StubLayer::new("mlp")),
        );
        assert_eq!(layer.children().len(), 4);

        let x = fixture_f32(&[2, 1], &[1.0, 1.0]);
        let out = layer.forward_one(&ctx, &registry, &x).expect("mamba layer forward");
        assert_eq!(out.shape().dims(), &[2, 1]);
        let values = read_f32(&out);
        assert!((values[0] - 4.0).abs() < 1e-5);
        assert!((values[1] - 4.0).abs() < 1e-5);
    });

    crate::rstest!(top_level_stack_chains_norm_layer_norm_linear, [] {
        // 顶层编排：`RmsNorm → MambaLayer → RmsNorm → Linear(unembedding)`，验证层间形状贯通与
        // 子层递归收集。MambaLayer 内子层用恒等桩，聚焦串联接线而非各子层数值。
        let registry = fixture_reference_registry();
        let ctx = fixture_cpu_ctx();

        let norm1 = RmsNorm::new("norm1", Parameter::trainable("w", fixture_f32(&[2], &[1.0, 1.0])), 1e-2);
        let block = MambaLayer::new(
            "block",
            Box::new(StubLayer::new("n1")),
            Box::new(StubLayer::new("b")),
            Box::new(StubLayer::new("n2")),
            Box::new(StubLayer::new("m")),
        );
        let norm2 = RmsNorm::new("norm2", Parameter::trainable("w", fixture_f32(&[2], &[1.0, 1.0])), 1e-2);
        let unembed = Linear::new(
            "unembed",
            Parameter::trainable("weight", fixture_f32(&[2, 3], &[1.0; 6])),
            None,
        )
        .expect("linear constructs");

        let mut seq = Sequential::new("stack");
        seq.push(Box::new(norm1));
        seq.push(Box::new(block));
        seq.push(Box::new(norm2));
        seq.push(Box::new(unembed));
        assert_eq!(seq.len(), 4);

        let out = seq
            .forward_one(&ctx, &registry, &fixture_f32(&[1, 2], &[3.0, 4.0]))
            .expect("stack forward");
        assert_eq!(out.shape().dims(), &[1, 3]);
        assert!(read_f32(&out).iter().all(|v| v.is_finite()));
    });

    crate::rstest!(subset_state_prefix_strips_dot_and_misses, [] {
        let state = HashMap::from([
            (
                String::from("blk.weight"),
                fixture_f32(&[2], &[1.0, 2.0]),
            ),
            (
                String::from("blk.bias"),
                fixture_f32(&[2], &[3.0, 4.0]),
            ),
            (
                String::from("other.weight"),
                fixture_f32(&[2], &[5.0, 6.0]),
            ),
        ]);

        let blk = subset_state(&state, "blk.");
        assert!(blk.contains_key("weight"));
        assert!(blk.contains_key("bias"));
        assert!(!blk.contains_key("blk.weight"));

        assert!(subset_state(&state, "zzz.").is_empty());
    });

    crate::rstest!(mimo_mixer_constructor_reconciles_nine_slots, [] {
        // 小几何 H=2, R=2, S=4, headdim=4；九槽形状对账通过，参数树导出九项，前向未接递归通道。
        let (h, r, s, hd) = (2, 2, 4, 4);
        let p = |name: &str, dims: &[usize], n: usize| {
            Parameter::frozen(name, fixture_f32(dims, &vec![1.0; n]))
        };
        let mixer = MimoMixer::new(
            "mixer",
            p("dt_bias", &[h], h),
            p("D", &[h], h),
            p("B_bias", &[h, r, s], h * r * s),
            p("C_bias", &[h, r, s], h * r * s),
            p("mimo_x", &[h, r, hd], h * r * hd),
            p("mimo_z", &[h, r, hd], h * r * hd),
            p("mimo_o", &[h, r, hd], h * r * hd),
            p("B_norm.weight", &[s], s),
            p("C_norm.weight", &[s], s),
            h,
            r,
            s,
            hd,
            1,
        )
        .expect("mimo mixer constructs");
        assert_eq!(mixer.heads(), h);
        assert_eq!(mixer.parameters().len(), 9);
        let attrs = mixer.attrs().expect("attrs");
        assert_eq!(attrs.i64("rank"), Some(r as i64));
        assert_eq!(attrs.i64("state"), Some(s as i64));
        assert_eq!(attrs.i64("headdim"), Some(hd as i64));
        assert!(mixer.is_recurrent());

        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();
        let err = match mixer.forward_one(
            &ctx,
            &registry,
            &fixture_f32(&[1, 8], &[0.0; 8]),
        ) {
            Err(e) => e,
            Ok(_) => panic!("forward must report unwired recurrent state"),
        };
        assert!(matches!(err, FrameError::InvalidState(_)));
    });

    crate::rstest!(mimo_mixer_weights_host_maps_seven_weight_slots, [] {
        // 小几何 h=2, r=2, s=4, hd=4；七槽映射到 host MimoWeights，B/C_bias 不入权重包。
        let (h, r, s, hd) = (2, 2, 4, 4);
        let slot = |name: &str, dims: &[usize], elems: Vec<f32>| {
            Parameter::frozen(name, fixture_f32(dims, &elems))
        };
        let mixer = MimoMixer::new(
            "mixer",
            slot("dt_bias", &[h], vec![0.1, 0.2]),
            slot("D", &[h], vec![0.3, 0.4]),
            slot("B_bias", &[h, r, s], vec![1.0; h * r * s]),
            slot("C_bias", &[h, r, s], vec![1.0; h * r * s]),
            slot("mimo_x", &[h, r, hd], vec![0.7; h * r * hd]),
            slot("mimo_z", &[h, r, hd], vec![0.8; h * r * hd]),
            slot("mimo_o", &[h, r, hd], vec![0.9; h * r * hd]),
            slot("B_norm.weight", &[s], vec![0.5; s]),
            slot("C_norm.weight", &[s], vec![0.6; s]),
            h,
            r,
            s,
            hd,
            1,
        )
        .expect("mimo mixer constructs");

        let w = mixer.weights_host::<f32>().expect("weights host");
        assert_eq!(w.dt_bias.dims, &[h]);
        assert_eq!(w.dt_bias.elems, vec![0.1, 0.2]);
        assert_eq!(w.d.elems, vec![0.3, 0.4]);
        assert_eq!(w.b_norm_w.dims, &[s]);
        assert_eq!(w.b_norm_w.elems, vec![0.5; s]);
        assert_eq!(w.c_norm_w.elems, vec![0.6; s]);
        assert_eq!(w.mimo_x.dims, &[h, r, hd]);
        assert!(w.mimo_x.elems.iter().all(|v| *v == 0.7));
        assert!(w.mimo_z.elems.iter().all(|v| *v == 0.8));
        assert!(w.mimo_o.elems.iter().all(|v| *v == 0.9));
        // 九槽参数在位；B/C_bias 未进 host 权重包。
        assert_eq!(mixer.parameters().len(), 9);
    });

    crate::rstest!(mimo_mixer_constructor_rejects_slot_shape_mismatch, [] {
        let (h, r, s, hd) = (2, 2, 4, 4);
        let p = |name: &str, dims: &[usize], n: usize| {
            Parameter::frozen(name, fixture_f32(dims, &vec![1.0; n]))
        };
        // mimo_o 末维 headdim 4 误填 3，构造期形状对账必须拒绝。
        let bad_o = Parameter::frozen(
            "mimo_o",
            fixture_f32(&[h, r, 3], &vec![1.0; h * r * 3]),
        );
        let err = match MimoMixer::new(
            "mixer",
            p("dt_bias", &[h], h),
            p("D", &[h], h),
            p("B_bias", &[h, r, s], h * r * s),
            p("C_bias", &[h, r, s], h * r * s),
            p("mimo_x", &[h, r, hd], h * r * hd),
            p("mimo_z", &[h, r, hd], h * r * hd),
            bad_o,
            p("B_norm.weight", &[s], s),
            p("C_norm.weight", &[s], s),
            h,
            r,
            s,
            hd,
            1,
        ) {
            Err(e) => e,
            Ok(_) => panic!("shape mismatch should reject"),
        };
        assert!(matches!(err, FrameError::ShapeMismatch { .. }));
    });

    crate::rstest!(mimo_block_constructor_holds_eight_segments_and_reports_unwired, [] {
        let segs: Vec<(usize, usize)> = vec![
            (0, 2),
            (2, 4),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (8, 9),
            (9, 10),
        ];
        let block = MimoBlock::new(
            "block",
            Box::new(StubLayer::new("in_proj")),
            Box::new(StubLayer::new("mixer")),
            Box::new(StubLayer::new("out_proj")),
            segs.clone(),
            true,
            AttrMap::default(),
        )
        .expect("mimo block constructs");
        assert_eq!(block.kind(), LayerKind::MimoBlock);
        assert_eq!(block.segments(), &segs[..]);
        assert!(block.residual());
        assert!(block.is_recurrent());
        let names: Vec<&str> = block.children().iter().map(|c| c.name()).collect();
        assert_eq!(names, vec!["in_proj", "mixer", "out_proj"]);

        // 递归状态通道未接：前向必须返回明确未接状态，不伪装跑通。
        let ctx = fixture_cpu_ctx();
        let kernels = fixture_reference_registry();
        let err = match block.forward_one(
            &ctx,
            &kernels,
            &fixture_f32(&[1, 8], &[0.0; 8]),
        ) {
            Err(e) => e,
            Ok(_) => panic!("mimo block forward must report unwired recurrent state"),
        };
        assert!(matches!(err, FrameError::InvalidState(_)));
    });

    // 小几何 N=1, R=1, S=2, H=1, Rd=1 的 MIMO block 夹具：输入投影/八段/mixer/输出投影全实数。
    fn mimo_block_small() -> (MimoBlock, usize) {
        let (head, rank, state, hd, rd) = (1, 1, 2, 1, 1);
        let d_model = 2;
        let widths = [
            head * hd,
            head * hd,
            rank * state,
            rank * state,
            head,
            head,
            head,
            rd,
        ];
        let mut segs = Vec::with_capacity(8);
        let mut cursor = 0usize;
        for w in widths {
            segs.push((cursor, cursor + w));
            cursor += w;
        }
        let proj_w = cursor;

        let p = |name: &str, dims: &[usize], elems: Vec<f32>| {
            Parameter::frozen(name, fixture_f32(dims, &elems))
        };
        let mixer = MimoMixer::new(
            "mixer",
            p("dt_bias", &[head], vec![0.0; head]),
            p("D", &[head], vec![1.0; head]),
            p(
                "B_bias",
                &[head, rank, state],
                vec![1.0; head * rank * state],
            ),
            p(
                "C_bias",
                &[head, rank, state],
                vec![1.0; head * rank * state],
            ),
            p("mimo_x", &[head, rank, hd], vec![1.0; head * rank * hd]),
            p("mimo_z", &[head, rank, hd], vec![1.0; head * rank * hd]),
            p("mimo_o", &[head, rank, hd], vec![1.0; head * rank * hd]),
            p("B_norm.weight", &[state], vec![1.0; state]),
            p("C_norm.weight", &[state], vec![1.0; state]),
            head,
            rank,
            state,
            hd,
            rd,
        )
        .expect("mimo mixer");

        let in_proj = Linear::new(
            "in_proj",
            p("weight", &[d_model, proj_w], vec![1.0; d_model * proj_w]),
            None,
        )
        .expect("in proj");
        let out_proj = Linear::new(
            "out_proj",
            p(
                "weight",
                &[head * hd, d_model],
                vec![1.0; head * hd * d_model],
            ),
            None,
        )
        .expect("out proj");

        let mut attrs = AttrMap::default();
        attrs.set("head", AttrValue::I64(head as i64));
        attrs.set("rank", AttrValue::I64(rank as i64));
        attrs.set("state", AttrValue::I64(state as i64));
        attrs.set("headdim", AttrValue::I64(hd as i64));
        attrs.set("rope_angles", AttrValue::I64(rd as i64));

        let block = MimoBlock::new(
            "block",
            Box::new(in_proj),
            Box::new(mixer),
            Box::new(out_proj),
            segs,
            false,
            attrs,
        )
        .expect("mimo block");
        (block, d_model)
    }

    crate::rstest!(mimo_block_forward_runs_sequence_scan_with_host_oracle, [] {
        // 整段序列 `[L, d_model]` 经 in_proj → 八段列切 → host `mimo_block_seq` 栈上递归
        // 扫描 → out_proj 回模型维，形状贯通、零状态起流转。
        let (block, d_model) = mimo_block_small();
        let l = 2;
        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();
        let input = fixture_f32(&[l, d_model], &vec![1.0; l * d_model]);
        let outs = block
            .forward(&ctx, &registry, &[input])
            .expect("sequence forward runs");
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].shape().dims(), &[l, d_model]);
    });

    crate::rstest!(mimo_block_stream_steps_match_batched_forward, [] {
        // 流式契约：zero 状态起逐 token `forward_step` 循环（状态跨调用 carry），输出拼接
        // 与整段 `forward` 数值一致，且步进后递归状态非零（确实推进）。
        let (block, d_model) = mimo_block_small();
        let l = 4;
        let elems: Vec<f32> = (0..l * d_model).map(|v| v as f32 + 1.0).collect();
        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();

        let input = fixture_f32(&[l, d_model], &elems);
        let batched = block
            .forward(&ctx, &registry, &[input])
            .expect("sequence forward runs");
        let batched_flat = read_f32(&batched[0]);

        let mut state = block.zero_state().expect("zero state");
        let mut streamed = Vec::with_capacity(l * d_model);
        for t in 0..l {
            let row = &elems[t * d_model..(t + 1) * d_model];
            let token = fixture_f32(&[1, d_model], row);
            let out = block
                .forward_step(&ctx, &registry, &mut state, &token)
                .expect("single-token step runs");
            streamed.extend_from_slice(&read_f32(&out));
        }
        assert_eq!(streamed.len(), batched_flat.len());
        for (i, (a, b)) in batched_flat.iter().zip(streamed.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "token-stream vs batch mismatch at {i}: {a} != {b}"
            );
        }

        // 末态 ssm 缓存非零：状态跨调用 carry 生效而非每步重置。
        let ssm_after = read_f32(state.ssm());
        assert!(
            ssm_after.iter().any(|v| v.abs() > 1e-6),
            "ssm state should advance over streamed steps"
        );
    });

    crate::rstest!(mimo_block_forward_step_rejects_batched_input, [] {
        // 步进入口严格单 token：`[1, d_model]` 之外拒绝（批量路径归 `forward`）。
        let (block, d_model) = mimo_block_small();
        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();
        let batch = fixture_f32(&[2, d_model], &vec![1.0; 2 * d_model]);
        let err = block
            .forward_step(&ctx, &registry, &mut block.zero_state().expect("zero"), &batch)
            .expect_err("batch input must be rejected");
        assert!(matches!(err, FrameError::ShapeMismatch { .. }));
    });

    crate::rstest!(mimo_block_constructor_rejects_bad_segment_table, [] {
        let mk = |segs: Vec<(usize, usize)>| {
            MimoBlock::new(
                "block",
                Box::new(StubLayer::new("in_proj")),
                Box::new(StubLayer::new("mixer")),
                Box::new(StubLayer::new("out_proj")),
                segs,
                true,
                AttrMap::default(),
            )
        };
        // 段数不符（7 段，应为 8）。
        let seven = vec![(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)];
        assert!(mk(seven).is_err());
        // 左右不连续：第二段起点 3 ≠ 前段终点 2。
        let gap = vec![
            (0, 2),
            (3, 4),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (8, 9),
            (9, 10),
        ];
        assert!(mk(gap).is_err());
        // 空区间：首段 hi==lo，非空不变量按 InvalidState 拒绝。
        let empty = vec![
            (2, 2),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (8, 9),
        ];
        let err = match mk(empty) {
            Err(e) => e,
            Ok(_) => panic!("empty interval should reject"),
        };
        assert!(matches!(err, FrameError::InvalidState(_)));
    });

    crate::rstest!(factory_mimo_block_builds_from_eight_attr_segments, [] {
        let registry = builtin_registry();
        let mut spec = spec(LayerKind::MimoBlock, "block");
        let names = ["z", "x", "B", "C", "dd_dt", "dd_A", "trap", "angles"];
        let widths = [2, 2, 1, 1, 1, 1, 1, 1];
        let mut cursor = 0usize;
        for (name, w) in names.iter().zip(widths.iter()) {
            let lo = cursor;
            cursor += w;
            let hi = cursor;
            spec.attrs.set(
                format!("seg_{name}"),
                AttrValue::Shape(vec![lo, hi]),
            );
        }
        let children = vec![
            Box::new(StubLayer::new("in_proj")) as Box<dyn Layer>,
            Box::new(StubLayer::new("mixer")) as Box<dyn Layer>,
            Box::new(StubLayer::new("out_proj")) as Box<dyn Layer>,
        ];
        let layer = registry
            .resolve(&LayerKind::MimoBlock)
            .expect("mimo block factory")
            .build(&spec, &ParameterSet::new(Vec::new()), children)
            .expect("build mimo block");
        assert_eq!(layer.kind(), LayerKind::MimoBlock);
    });

    crate::rstest!(mimo_state_zero_initializes_four_recurrent_slots, [] {
        // N=2, R=2, S=4, H=4, Rd=1；四件状态形状对齐上游 `allocate_inference_cache`，初值全零。
        let state = MimoState::zero(2, 2, 4, 4, 1).expect("mimo state zero");
        assert_eq!(state.angle().shape().dims(), &[2, 1]);
        assert_eq!(state.ssm().shape().dims(), &[2, 4, 4]);
        assert_eq!(state.k().shape().dims(), &[2, 2, 4]);
        assert_eq!(state.v().shape().dims(), &[2, 4]);
        for slot in [state.angle(), state.ssm(), state.k(), state.v()] {
            assert!(read_f32(slot).iter().all(|v| *v == 0.0));
        }
    });

    crate::rstest!(mimo_state_bridge_to_host_carries_slot_shapes_and_zeros, [] {
        // D1 状态桥：zero 四件视图读出 host Slice，维度与零值一致。
        let state = MimoState::zero(2, 2, 4, 4, 1).expect("mimo state zero");
        let host = state.to_host::<f32>().expect("into host state");
        assert_eq!(host.angle.dims, &[2, 1]);
        assert_eq!(host.ssm.dims, &[2, 4, 4]);
        assert_eq!(host.k.dims, &[2, 2, 4]);
        assert_eq!(host.v.dims, &[2, 4]);
        assert!(host.angle.elems.iter().all(|v| *v == 0.0));
        assert!(host.ssm.elems.iter().all(|v| *v == 0.0));
        assert!(host.k.elems.iter().all(|v| *v == 0.0));
        assert!(host.v.elems.iter().all(|v| *v == 0.0));
    });

    crate::rstest!(mimo_state_bridge_round_trips_host_slots, [] {
        // D1 状态桥：host 非零四件 → 层侧视图 → 回 host Slice，维度与元素逐件往返一致。
        let host = MimoStateHost {
            angle: Slice {
                dims: vec![2, 1],
                elems: vec![0.5, -0.25],
            },
            ssm: Slice {
                dims: vec![2, 4, 4],
                elems: vec![0.25; 32],
            },
            k: Slice {
                dims: vec![2, 2, 4],
                elems: vec![0.75; 16],
            },
            v: Slice {
                dims: vec![2, 4],
                elems: vec![1.5; 8],
            },
        };
        let state =
            MimoState::from_host::<f32>(host, DeviceId::cpu()).expect("from host state");
        let back = state.to_host::<f32>().expect("into host round trip");
        assert_eq!(back.angle.dims, vec![2, 1]);
        assert_eq!(back.ssm.dims, vec![2, 4, 4]);
        assert_eq!(back.k.dims, vec![2, 2, 4]);
        assert_eq!(back.v.dims, vec![2, 4]);
        assert_eq!(back.angle.elems, vec![0.5, -0.25]);
        assert_eq!(back.ssm.elems, vec![0.25; 32]);
        assert_eq!(back.k.elems, vec![0.75; 16]);
        assert_eq!(back.v.elems, vec![1.5; 8]);
    });

    /// 计数 `bind_resident` 调用的探针层：绑定计数上抛，前向与常驻计数委托内部层。
    struct BindProbe {
        inner: Box<dyn Layer>,
        calls: std::sync::Arc<std::sync::Mutex<usize>>,
    }

    impl Module for BindProbe {
        fn name(&self) -> &str {
            "probe"
        }
    }

    impl Layer for BindProbe {
        fn kind(&self) -> LayerKind {
            LayerKind::Sequential
        }

        fn forward_one(
            &self,
            ctx: &dyn crate::api::ExecutionContext,
            registry: &dyn crate::api::KernelRunner,
            x: &crate::tensor::TensorView,
        ) -> crate::std::error::Result<crate::tensor::TensorView> {
            self.inner.forward_one(ctx, registry, x)
        }

        fn bind_resident(
            &self,
            ctx: &dyn crate::api::ExecutionContext,
            registry: &dyn crate::api::KernelRegistry,
            x: &crate::tensor::TensorView,
        ) -> crate::std::error::Result<()> {
            *self.calls.lock().expect("probe lock") += 1;
            self.inner.bind_resident(ctx, registry, x)
        }

        fn resident_ops(&self, device: &crate::identity::DeviceId) -> usize {
            self.inner.resident_ops(device)
        }
    }

    fn probe_linear(name: &str, calls: &std::sync::Arc<std::sync::Mutex<usize>>) -> Box<dyn Layer> {
        let linear = Linear::new(
            name,
            Parameter::frozen("w", fixture_f32(&[2, 2], &[1.0; 4])),
            None,
        )
        .expect("linear builds");
        Box::new(BindProbe {
            inner: Box::new(linear),
            calls: calls.clone(),
        })
    }

    crate::rstest!(mamba_containers_bind_resident_recurses_to_projection_linears, [] {
        // MambaLayer → MimoBlock[in_proj / out_proj Linear]：绑定递归须穿透两层 SSM 容器
        // 到达出入投影线性叶子（此前 MambaLayer / MimoBlock 未覆写 bind_resident，递归断链，
        // 块内 fp 权重每轮重传）。
        let calls = std::sync::Arc::new(std::sync::Mutex::new(0usize));
        let segs: Vec<(usize, usize)> = (0..8).map(|i| (i, i + 1)).collect();
        let block = MimoBlock::new(
            "block",
            probe_linear("in_proj", &calls),
            Box::new(Sequential::new("mixer")),
            probe_linear("out_proj", &calls),
            segs,
            true,
            AttrMap::default(),
        )
        .expect("mimo block builds");
        let layer = MambaLayer::new(
            "layer",
            Box::new(Sequential::new("norm1")),
            Box::new(block),
            Box::new(Sequential::new("norm2")),
            Box::new(Sequential::new("mlp")),
        );
        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();
        let x = fixture_f32(&[1, 2], &[0.5; 2]);
        layer.bind_resident(&ctx, &registry, &x).expect("bind tree");
        assert_eq!(
            *calls.lock().expect("lock"),
            2,
            "绑定递归穿透 MambaLayer 与 MimoBlock 到达出入投影线性叶子"
        );
    });
}
