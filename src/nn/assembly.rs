//! 蓝图 → 实例装配链：按 [`LayerSpec`] 树递归解析权重袋 [`WeightBag`]，经
//! [`LayerRegistry`] 工厂构造擦除层 [`Layer`]。
//!
//! 分工：
//! - 蓝图（[`LayerSpec`]）只声明族 / 超参 / 参数规格 / 子层引用，不碰内核与设备；
//! - 装配层按点分路径把权重袋条目解析成 [`ParameterSet`]，并递归装配子层；
//! - 工厂只做一致性对账，不重复查找权重（见 [`LayerFactory::build`]）。
//!
//! 路径约定：权重袋键为点分层级路径 `{parent}.{layer}.{param}`；顶层父路径为空，
//! 规范化时去掉前导点。参数规格 [`ParamSpec::dims`] 非空即在装配期对账张量形状，
//! 空表表示该轴任意（由工厂 / 后端档案按族对账）。

use crate::prof::operator::{AttrMap, AttrValue};
use crate::prof::parameter::{Parameter, ParameterSet};
use crate::std::error::{FrameError, Result};
use crate::std::json::Json;
use crate::std::toml::{extract, extract_or, load_table, reject_unknown, Table};
use crate::weight::{FormatKind, WeightBag, WeightEntry};

use super::layer::{Layer, LayerRegistry};
use super::spec::{LayerSpec, NnArchive, ParamSpec};

/// 按蓝图树 + 权重袋递归装配顶层层。路径从根（空前缀）开始。
pub fn assemble(
    registry: &LayerRegistry,
    spec: &LayerSpec,
    bag: &WeightBag,
) -> Result<Box<dyn Layer>> {
    assemble_into(registry, spec, bag, "")
}

/// 档案门面装配：族登记回灌注册表 → 族默认属性并入蓝图树 → 逐条顶层蓝图递归装箱。
///
/// 分工：`enabled = false` 的族从注册表剔除，装配到该族时回缺失工厂错误；族默认 attrs
/// 只回填条目未登记的键（条目同键优先）；`prefix` 参数树前缀本轮仅登记于族条目，按名权重
/// 前缀路径回填归 P2 VarBuilder 轨。
pub fn assemble_archive(
    registry: &mut LayerRegistry,
    archive: &NnArchive,
    bag: &WeightBag,
) -> Result<Vec<Box<dyn Layer>>> {
    apply_families(registry, archive);
    archive.validate()?;
    archive
        .layers
        .iter()
        .map(|spec| {
            let mut spec = spec.clone();
            merge_family_defaults(&mut spec, archive);
            spec.validate()?;
            assemble(registry, &spec, bag)
        })
        .collect()
}

/// 参考参数袋：按蓝图规格树物化全 1.0 确定性参考张量，键路径口径与 [`resolve_params`] 一致。
///
/// 主机参考轨 / 本机对拍专用；真实权重装载链接入前，装配链经此袋补齐参数视图。规格空轴
/// 以 1 填充避免空视图，形状对账仍以 [`ParamSpec::dims`] 为准。
pub fn reference_bag(archive: &NnArchive) -> Result<WeightBag> {
    let mut bag = WeightBag::new(FormatKind::Torch);
    for spec in &archive.layers {
        fill_reference(&mut bag, spec, "")?;
    }
    Ok(bag)
}

fn fill_reference(bag: &mut WeightBag, spec: &LayerSpec, parent: &str) -> Result<()> {
    let path = join_path(parent, &spec.name);
    for ps in &spec.params {
        let dims: Vec<usize> = ps.dims.iter().map(|&d| d.max(1)).collect();
        let view = crate::tensor::factory::ones(&dims)?;
        let key = join_path(&path, &ps.name);
        bag.insert(key, WeightEntry::new(view))?;
    }
    for child in &spec.children {
        fill_reference(bag, child, &path)?;
    }
    Ok(())
}

/// 按族登记条目门控注册表：停用族剔除工厂；启用族不改动常驻工厂（默认属性并入蓝图树）。
fn apply_families(registry: &mut LayerRegistry, archive: &NnArchive) {
    for family in &archive.families {
        if !family.enabled {
            registry.disable(&family.kind);
        }
    }
}

/// 递归把族默认属性并入蓝图树：条目同键优先，默认表仅补缺失键；子层递归合并。
fn merge_family_defaults(spec: &mut LayerSpec, archive: &NnArchive) {
    if let Some(family) = archive.family(&spec.kind) {
        if family.enabled {
            spec.attrs.merge_defaults(&family.attrs);
        }
    }
    for child in &mut spec.children {
        merge_family_defaults(child, archive);
    }
}

fn assemble_into(
    registry: &LayerRegistry,
    spec: &LayerSpec,
    bag: &WeightBag,
    parent: &str,
) -> Result<Box<dyn Layer>> {
    let factory = registry.resolve(&spec.kind).ok_or_else(|| {
        FrameError::InvalidState(format!(
            "assembly: no factory registered for kind `{}`",
            spec.kind.as_str()
        ))
    })?;

    let child_path = join_path(parent, &spec.name);
    let children = spec
        .children
        .iter()
        .map(|child| assemble_into(registry, child, bag, &child_path))
        .collect::<Result<Vec<_>>>()?;

    let params = resolve_params(spec, bag, &child_path)?;
    factory.build(spec, &params, children)
}

/// 按参数规格从权重袋解析参数；形状规格非空时对账条目张量形状。
fn resolve_params(spec: &LayerSpec, bag: &WeightBag, path: &str) -> Result<ParameterSet> {
    let mut params = Vec::with_capacity(spec.params.len());
    for ps in &spec.params {
        let key = join_path(path, &ps.name);
        let entry = bag.get(&key).ok_or_else(|| {
            FrameError::InvalidState(format!("assembly: weight `{key}` missing from bag"))
        })?;
        check_param_shape(ps, entry.tensor.shape().dims())?;
        let parameter = if ps.trainable {
            Parameter::trainable(&ps.name, entry.tensor.clone())
        } else {
            Parameter::frozen(&ps.name, entry.tensor.clone())
        };
        params.push(parameter);
    }
    Ok(ParameterSet::new(params))
}

fn check_param_shape(ps: &ParamSpec, actual: &[usize]) -> Result<()> {
    if ps.dims.is_empty() {
        return Ok(());
    }
    if ps.dims.len() != actual.len() {
        return Err(FrameError::shape_mismatch(&ps.dims, actual));
    }
    for (expected, got) in ps.dims.iter().zip(actual) {
        // `expected == 0` 为任意轴：该维以权重实测形状为准（配置隐层宽与权重漂移时
        // 不硬对账）；其余轴严格相等。
        if *expected != 0 && expected != got {
            return Err(FrameError::shape_mismatch(&ps.dims, actual));
        }
    }
    Ok(())
}

/// 拼接点分路径；父路径为空时不产生前导点。
fn join_path(parent: &str, name: &str) -> String {
    if parent.is_empty() {
        name.to_string()
    } else {
        format!("{parent}.{name}")
    }
}

/// 读取必需非负整数字段；缺失 / 非整数归到配置错误。
fn req_usize(obj: &Json, key: &str) -> Result<usize> {
    obj.get(key).and_then(Json::as_usize).ok_or_else(|| {
        FrameError::InvalidState(format!(
            "config: `{key}` missing or not a non-negative integer"
        ))
    })
}

/// 读取可选整数字段，缺省回填 `default`；存在但类型错误仍拒绝。
fn opt_usize(obj: &Json, key: &str, default: usize) -> Result<usize> {
    match obj.get(key) {
        Some(v) => v.as_usize().ok_or_else(|| {
            FrameError::InvalidState(format!("config: `{key}` not a non-negative integer"))
        }),
        None => Ok(default),
    }
}

/// 读取可选浮点字段，缺省回填 `default`；类型错误回退缺省（比例字段容错）。
fn opt_f64(obj: &Json, key: &str, default: f64) -> f64 {
    obj.get(key).and_then(Json::as_f64).unwrap_or(default)
}

/// Mamba 顶层栈架构超参：纯事实数值，不绑权重 dtype / 设备。
///
/// 几何口径对齐 Mamba-3 MIMO 配置（`d_model / expand / headdim / ngroups /
/// mimo_rank / d_state / rope_fraction`）；`heads` 保留为 `nheads` 的兼容镜像，
/// 实际头数由 [`MambaArch::nheads`] 推导。`kernel` 为旧因果卷积占位，Mamba-3 已
/// 移除短卷积，蓝图期不参与段布局计算。
#[derive(Clone, Debug, PartialEq)]
pub struct MambaArch {
    pub d_model: usize,
    pub d_state: usize,
    pub heads: usize,
    pub rank: usize,
    pub kernel: usize,
    pub vocab: usize,
    pub layers: usize,
    pub intermediate: usize,
    pub expand: usize,
    pub headdim: usize,
    pub ngroups: usize,
    pub rope_fraction: f32,
}

impl MambaArch {
    /// 投影内宽 `d_inner = expand · d_model`，即 `x / z` 两段各自的通道宽。
    pub fn d_inner(&self) -> usize {
        self.expand * self.d_model
    }

    /// SSM 头数 `nheads = d_inner / headdim`。
    pub fn nheads(&self) -> usize {
        self.d_inner() / self.headdim
    }

    /// RoPE 角度数：`split = floor(d_state · rope_fraction)` 向下取偶，角度数 `split / 2`。
    pub fn rope_angles(&self) -> usize {
        let mut split = (self.d_state as f32 * self.rope_fraction) as usize;
        if split % 2 == 1 {
            split -= 1;
        }
        split / 2
    }

    /// 从模型配置 JSON（`config.json`）装载架构超参。
    ///
    /// 顶层取 `d_model / vocab_size / n_layer / d_intermediate`；`ssm_cfg` 子对象取
    /// `d_state / expand / headdim / ngroups / mimo_rank / rope_fraction`，缺省值对齐
    /// Mamba-3 出厂口径。`heads` 由 `d_inner / headdim` 推导，不从配置直读。
    /// 必需字段缺失 / 非整数 / 内宽不可按头维整除时返回对账错误，不静默兜底。
    pub fn from_json(value: &Json) -> Result<Self> {
        let d_model = req_usize(value, "d_model")?;
        let vocab = req_usize(value, "vocab_size")?;
        let layers = req_usize(value, "n_layer")?;
        let intermediate = opt_usize(value, "d_intermediate", d_model)?;

        let ssm = value
            .get("ssm_cfg")
            .ok_or_else(|| FrameError::InvalidState("config: missing `ssm_cfg`".into()))?;
        let d_state = opt_usize(ssm, "d_state", 128)?;
        let expand = opt_usize(ssm, "expand", 2)?;
        let headdim = opt_usize(ssm, "headdim", 64)?;
        let ngroups = opt_usize(ssm, "ngroups", 1)?;
        let rank = opt_usize(ssm, "mimo_rank", 1)?;
        let rope_fraction = opt_f64(ssm, "rope_fraction", 0.5) as f32;

        let heads = checked_heads(expand, d_model, headdim)?;

        Ok(Self {
            d_model,
            d_state,
            heads,
            rank,
            kernel: 0,
            vocab,
            layers,
            intermediate,
            expand,
            headdim,
            ngroups,
            rope_fraction,
        })
    }

    /// 从档案 `[model]` 表装载栈级超参（档案轨，与 [`from_json`] 上游 config.json 轨并列）。
    ///
    /// 必需 `d_model / vocab / layers`；其余 SSM 口径缺省对齐 Mamba-3 出厂值。`heads` 等
    /// 推导字段不由档案直读，经 [`checked_heads`] 对账；拼写漂移 / 类型不符 / 不可整除拒绝。
    pub fn from_table(table: &Table) -> Result<Self> {
        reject_unknown(table, MODEL_ARCH_KEYS, "model")?;
        let d_model = req_toml_usize(table, "d_model")?;
        let vocab = req_toml_usize(table, "vocab")?;
        let layers = req_toml_usize(table, "layers")?;
        let intermediate = extract_or(table, "intermediate", d_model);
        let d_state = extract_or(table, "d_state", 128);
        let expand = extract_or(table, "expand", 2);
        let headdim = extract_or(table, "headdim", 64);
        let ngroups = extract_or(table, "ngroups", 1);
        let rank = extract_or(table, "rank", 1);
        let rope_fraction = extract_or::<f32>(table, "rope_fraction", 0.5);
        let kernel = extract_or(table, "kernel", 0);
        let heads = checked_heads(expand, d_model, headdim)?;
        Ok(Self {
            d_model,
            d_state,
            heads,
            rank,
            kernel,
            vocab,
            layers,
            intermediate,
            expand,
            headdim,
            ngroups,
            rope_fraction,
        })
    }
}

/// 档案 `[model]` 段键白名单：只声明事实数值；`heads / d_inner / nheads / rope_angles`
/// 为推导字段，不在档案直读。
const MODEL_ARCH_KEYS: &[&str] = &[
    "d_model",
    "vocab",
    "layers",
    "intermediate",
    "d_state",
    "expand",
    "headdim",
    "ngroups",
    "rank",
    "rope_fraction",
    "kernel",
];

/// 头数对账：内宽 `expand · d_model` 须可按 `headdim` 整除；溢出 / 除零 / 不可整除拒绝。
fn checked_heads(expand: usize, d_model: usize, headdim: usize) -> Result<usize> {
    let d_inner = expand
        .checked_mul(d_model)
        .ok_or_else(|| FrameError::InvalidState("model: d_inner overflow".into()))?;
    if headdim == 0 || d_inner % headdim != 0 {
        return Err(FrameError::shape_mismatch(&[d_inner], &[headdim]));
    }
    Ok(d_inner / headdim)
}

/// 从档案顶层表取可选 `[model]` 栈超参段；无该段返回 `None`（基础族蓝图不带栈配置）。
pub fn arch_from_table(table: &Table) -> Result<Option<MambaArch>> {
    match extract::<&Table>(table, "model") {
        Some(model) => Ok(Some(MambaArch::from_table(model)?)),
        None => Ok(None),
    }
}

/// 装载随仓层蓝图档案顶层可选 `[model]` 栈超参段；档案缺失 / 无段返回 `None`。
///
/// 有段时整树由 [`stack_spec`] 按超参生成（档案轨）；无段时回退手写 `[[layer]]` 蓝图条目轨。
pub fn load_shipped_model_arch() -> Result<Option<MambaArch>> {
    let path = crate::meta::archive_paths()
        .nn
        .to_string_lossy()
        .into_owned();
    let table = load_table(&path)?;
    arch_from_table(&table)
}

/// 档案必需非负整数字段；缺失 / 非整数 / 负值归到配置错误。
fn req_toml_usize(table: &Table, key: &str) -> Result<usize> {
    extract::<usize>(table, key).ok_or_else(|| {
        FrameError::InvalidState(format!(
            "model: `{key}` missing or not a non-negative integer"
        ))
    })
}

/// `in_proj` 单段列切片：段名、左闭右开列区间与段宽。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjSplit {
    pub name: &'static str,
    pub lo: usize,
    pub hi: usize,
    pub width: usize,
}

/// Mamba-3 `in_proj` 输出列段切分（段序对齐上游实现）：
/// `[z, x, B, C, dd_dt, dd_A, trap, angles]`。
///
/// 段宽公式：`z/x = d_inner`；`B/C = d_state · ngroups · mimo_rank`；
/// `dd_dt/dd_A/trap = nheads`；`angles = rope_angles`。各段区间连续拼接，末段
/// 右端即 `in_proj` 输出维。纯事实布局，不消费权重、不接前向扫描。
pub fn proj_splits(arch: &MambaArch) -> Vec<ProjSplit> {
    let d_inner = arch.d_inner();
    let nheads = arch.nheads();
    let angles = arch.rope_angles();
    let bc = arch.d_state * arch.ngroups * arch.rank;
    let widths: [(&'static str, usize); 8] = [
        ("z", d_inner),
        ("x", d_inner),
        ("B", bc),
        ("C", bc),
        ("dd_dt", nheads),
        ("dd_A", nheads),
        ("trap", nheads),
        ("angles", angles),
    ];
    let mut splits = Vec::with_capacity(widths.len());
    let mut cursor = 0usize;
    for (name, width) in widths {
        let lo = cursor;
        cursor += width;
        splits.push(ProjSplit {
            name,
            lo,
            hi: cursor,
            width,
        });
    }
    splits
}

/// `in_proj` 输出总宽（八段宽度之和）。
pub fn in_proj_width(arch: &MambaArch) -> usize {
    proj_splits(arch).last().map(|s| s.hi).unwrap_or(0)
}

/// SSM 两族（mixer / block）共享的几何 attrs：头数 / 头维 / 状态 / 秩 / 卷积核 / 分组 / 旋转角度。
/// block 在此之上补残差、内宽与八段段表；mixer 直接复用。
fn ssm_geom_attrs(arch: &MambaArch) -> AttrMap {
    let mut attrs = AttrMap::default();
    attrs.set("head", AttrValue::I64(arch.nheads() as i64));
    attrs.set("dim", AttrValue::I64(arch.headdim as i64));
    attrs.set("state", AttrValue::I64(arch.d_state as i64));
    attrs.set("rank", AttrValue::I64(arch.rank as i64));
    attrs.set("kernel", AttrValue::I64(arch.kernel as i64));
    attrs.set("headdim", AttrValue::I64(arch.headdim as i64));
    attrs.set("ngroups", AttrValue::I64(arch.ngroups as i64));
    attrs.set("rope_angles", AttrValue::I64(arch.rope_angles() as i64));
    attrs
}

/// 由架构超参生成顶层串联蓝图：`Embedding → N×MambaLayer → RmsNorm → Linear(unembed)`。
///
/// 叶子参数规格只填可由超参直接确定的维度（嵌入 / 归一化 / 投影）；SSM 子层的段边界与
/// 偏差参数规格留待权重装载口径回填（见蓝图 `params` / `attrs`），此处不臆造未拍板的
/// MIMO 头维排列。生成的蓝图经 [`LayerSpec::validate`] 对账后再装配。
pub fn stack_spec(arch: &MambaArch) -> LayerSpec {
    let mut children = Vec::with_capacity(arch.layers + 3);
    children.push(embedding_spec("embedding", arch.vocab, arch.d_model));
    for index in 0..arch.layers {
        let name = format!("layer.{index}");
        children.push(mamba_layer_spec(&name, arch));
    }
    children.push(rmsnorm_spec("final_norm", arch.d_model));
    children.push(linear_spec(
        "unembed",
        arch.d_model,
        arch.vocab,
        /* bias */ false,
    ));

    LayerSpec {
        kind: super::kind::LayerKind::Sequential,
        name: "model".to_string(),
        inputs: 1,
        outputs: 1,
        attrs: AttrMap::default(),
        params: vec![],
        children,
        op_chain: vec![],
    }
}

fn rmsnorm_spec(name: &str, dim: usize) -> LayerSpec {
    LayerSpec {
        kind: super::kind::LayerKind::RmsNorm,
        name: name.to_string(),
        inputs: 1,
        outputs: 1,
        attrs: rmsnorm_attrs(),
        params: vec![weight_param("weight", 1, vec![dim], true)],
        children: vec![],
        op_chain: vec![],
    }
}

fn linear_spec(name: &str, r#in: usize, out: usize, bias: bool) -> LayerSpec {
    let mut params = vec![weight_param("weight", 2, vec![r#in, out], true)];
    if bias {
        params.push(weight_param("bias", 1, vec![out], true));
    }
    LayerSpec {
        kind: super::kind::LayerKind::Linear,
        name: name.to_string(),
        inputs: 1,
        outputs: 1,
        attrs: AttrMap::default(),
        params,
        children: vec![],
        op_chain: vec![],
    }
}

fn embedding_spec(name: &str, vocab: usize, dim: usize) -> LayerSpec {
    LayerSpec {
        kind: super::kind::LayerKind::Embedding,
        name: name.to_string(),
        inputs: 1,
        outputs: 1,
        attrs: AttrMap::default(),
        params: vec![weight_param("weight", 2, vec![vocab, dim], false)],
        children: vec![],
        op_chain: vec![],
    }
}

fn mamba_layer_spec(name: &str, arch: &MambaArch) -> LayerSpec {
    let norm1 = rmsnorm_spec("norm1", arch.d_model);
    let block = mamba_block_spec("block", arch);
    let norm2 = rmsnorm_spec("norm2", arch.d_model);
    let mlp = gated_mlp_spec("mlp", arch.d_model, arch.intermediate);

    LayerSpec {
        kind: super::kind::LayerKind::MambaLayer,
        name: name.to_string(),
        inputs: 1,
        outputs: 1,
        attrs: AttrMap::default(),
        params: vec![],
        children: vec![norm1, block, norm2, mlp],
        op_chain: vec![],
    }
}

fn mamba_block_spec(name: &str, arch: &MambaArch) -> LayerSpec {
    let inner = arch.d_inner();
    let proj_width = in_proj_width(arch);
    let in_proj = linear_spec("in_proj", arch.d_model, proj_width, false);
    let mixer = mamba_mixer_spec("mixer", arch);
    let out_proj = linear_spec("out_proj", inner, arch.d_model, false);

    let mut attrs = ssm_geom_attrs(arch);
    attrs.set("residual", AttrValue::Bool(true));
    attrs.set("inner", AttrValue::I64(inner as i64));
    for split in proj_splits(arch) {
        attrs.set(
            format!("seg_{}", split.name),
            AttrValue::Shape(vec![split.lo, split.hi]),
        );
    }

    LayerSpec {
        kind: super::kind::LayerKind::MimoBlock,
        name: name.to_string(),
        inputs: 1,
        outputs: 1,
        attrs,
        params: vec![],
        children: vec![in_proj, mixer, out_proj],
        op_chain: vec![],
    }
}

fn mamba_mixer_spec(name: &str, arch: &MambaArch) -> LayerSpec {
    let attrs = ssm_geom_attrs(arch);
    LayerSpec {
        kind: super::kind::LayerKind::MimoMixer,
        name: name.to_string(),
        inputs: 1,
        outputs: 1,
        attrs,
        params: mamba3_mixer_params(arch),
        children: vec![],
        op_chain: vec![],
    }
}

/// Mamba-3 mixer 子层参数规格：维度全部由架构超参推导，装配期按 [`ParamSpec::dims`]
/// 对账权重袋条目形状。参数名对齐上游 `Mamba3`：`dt_bias/D [nheads]`、`B/C_bias
/// [nheads, rank, d_state]`、`mimo_x/z/o [nheads, rank, headdim]`、`B/C_norm.weight
/// [d_state]`。旧 SISO 卷积核 / 静态 `A` 槽为 Mamba-1/2 口径，不在本规格内。
fn mamba3_mixer_params(arch: &MambaArch) -> Vec<ParamSpec> {
    let heads = arch.nheads();
    let rank = arch.rank;
    let state = arch.d_state;
    let headdim = arch.headdim;
    vec![
        weight_param("dt_bias", 1, vec![heads], true),
        weight_param("D", 1, vec![heads], true),
        weight_param("B_bias", 3, vec![heads, rank, state], true),
        weight_param("C_bias", 3, vec![heads, rank, state], true),
        weight_param("mimo_x", 3, vec![heads, rank, headdim], true),
        weight_param("mimo_z", 3, vec![heads, rank, headdim], true),
        weight_param("mimo_o", 3, vec![heads, rank, headdim], true),
        weight_param("B_norm.weight", 1, vec![state], true),
        weight_param("C_norm.weight", 1, vec![state], true),
    ]
}

fn gated_mlp_spec(name: &str, d_model: usize, intermediate: usize) -> LayerSpec {
    // 隐层宽轴置 0（任意）：以权重实测形状为准；config `d_intermediate` 与权重漂移
    // 时不硬对账，输入 / 输出模型维仍严格相等。`intermediate` 写入 attrs 供画像 / 探测读取。
    let mut attrs = AttrMap::default();
    attrs.set("intermediate", AttrValue::I64(intermediate as i64));
    let gate = linear_spec("gate", d_model, 0, false);
    let up = linear_spec("up", d_model, 0, false);
    let down = linear_spec("down", 0, d_model, false);
    LayerSpec {
        kind: super::kind::LayerKind::GatedMlp,
        name: name.to_string(),
        inputs: 1,
        outputs: 1,
        attrs,
        params: vec![],
        children: vec![gate, up, down],
        op_chain: vec![],
    }
}

fn weight_param(name: &str, rank: usize, dims: Vec<usize>, trainable: bool) -> ParamSpec {
    ParamSpec {
        name: name.to_string(),
        rank,
        dims,
        dtype: None,
        trainable,
    }
}

fn rmsnorm_attrs() -> AttrMap {
    let mut attrs = AttrMap::default();
    attrs.set("eps", AttrValue::F32(1e-5));
    attrs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::builtin_registry;
    use crate::std::json::parse;
    use crate::test::{fixture_cpu_ctx, fixture_f32, fixture_reference_registry, read_f32};
    use crate::weight::adapter::{AdapterConfig, AdapterOp, AdapterRule};
    use crate::weight::naming::{FilterConfig, MoveMode, NamingConfig, RemapRule};
    use crate::weight::{FormatKind, WeightEntry};

    fn bag_with(entries: Vec<(&str, Vec<usize>, Vec<f32>)>) -> WeightBag {
        let mut bag = WeightBag::new(FormatKind::Torch);
        for (name, dims, elems) in entries {
            let view = fixture_f32(&dims, &elems);
            bag.insert(name, WeightEntry::new(view))
                .expect("bag insert");
        }
        bag
    }

    crate::rstest!(assemble_resolves_nested_weights_and_forward, [] {
        // 小蓝图：两层 Sequential 串联 RmsNorm → Linear；权重按点分路径装入袋中。
        let spec = LayerSpec {
            kind: super::super::kind::LayerKind::Sequential,
            name: "model".to_string(),
            inputs: 1,
            outputs: 1,
            attrs: AttrMap::default(),
            params: vec![],
            children: vec![
                rmsnorm_spec("norm", 2),
                linear_spec("head", 2, 3, false),
            ],
            op_chain: vec![],
        };
        spec.validate().expect("spec valid");

        let bag = bag_with(vec![
            ("model.norm.weight", vec![2], vec![1.0, 1.0]),
            ("model.head.weight", vec![2, 3], vec![1.0; 6]),
        ]);

        let registry = builtin_registry();
        let layer = assemble(&registry, &spec, &bag).expect("assemble");
        assert_eq!(layer.name(), "model");

        let ctx = fixture_cpu_ctx();
        let kernels = fixture_reference_registry();
        let out = layer
            .forward_one(&ctx, &kernels, &fixture_f32(&[1, 2], &[3.0, 4.0]))
            .expect("forward");
        assert_eq!(out.shape().dims(), &[1, 3]);
        assert!(read_f32(&out).iter().all(|v| v.is_finite()));
    });

    crate::rstest!(reference_bag_materializes_blueprint_tree, [] {
        let spec = LayerSpec {
            kind: super::super::kind::LayerKind::Sequential,
            name: "model".to_string(),
            inputs: 1,
            outputs: 1,
            attrs: AttrMap::default(),
            params: vec![],
            children: vec![rmsnorm_spec("norm", 2), linear_spec("head", 2, 3, false)],
            op_chain: vec![],
        };
        let archive = NnArchive {
            layers: vec![spec],
            families: vec![],
        };
        let bag = reference_bag(&archive).expect("reference bag");
        assert_eq!(bag.entry_count(), 2);

        let norm = bag.get("model.norm.weight").expect("norm weight");
        assert_eq!(norm.tensor.shape().dims(), &[2]);
        assert!(read_f32(&norm.tensor).iter().all(|&v| v == 1.0));

        let head = bag.get("model.head.weight").expect("head weight");
        assert_eq!(head.tensor.shape().dims(), &[2, 3]);

        let mut registry = builtin_registry();
        assemble_archive(&mut registry, &archive, &bag).expect("assemble reference bag");
    });

    crate::rstest!(assemble_rejects_missing_weight, [] {
        let spec = linear_spec("head", 2, 3, false);
        let bag = WeightBag::new(FormatKind::Torch);
        let registry = builtin_registry();
        let err = match assemble(&registry, &spec, &bag) {
            Err(e) => e,
            Ok(_) => panic!("missing weight should reject"),
        };
        assert!(matches!(err, FrameError::InvalidState(_)));
    });

    crate::rstest!(assemble_rejects_shape_mismatch, [] {
        let spec = linear_spec("head", 2, 3, false);
        let bag = bag_with(vec![("head.weight", vec![2, 2], vec![1.0; 4])]);
        let registry = builtin_registry();
        let err = match assemble(&registry, &spec, &bag) {
            Err(e) => e,
            Ok(_) => panic!("shape mismatch should reject"),
        };
        assert!(matches!(err, FrameError::ShapeMismatch { .. }));
    });

    crate::rstest!(stack_spec_generates_n_layer_tree_and_validates, [] {
        let arch = MambaArch {
            d_model: 8,
            d_state: 4,
            heads: 2,
            rank: 2,
            kernel: 0,
            vocab: 32,
            layers: 3,
            intermediate: 12,
            expand: 1,
            headdim: 4,
            ngroups: 1,
            rope_fraction: 0.5,
        };
        let spec = stack_spec(&arch);
        spec.validate().expect("stack spec valid");
        // embedding + 3×mamba_layer + final_norm + unembed
        assert_eq!(spec.children.len(), 1 + arch.layers + 2);

        let embedding = &spec.children[0];
        assert_eq!(embedding.params[0].dims, vec![arch.vocab, arch.d_model]);
        let unembed = spec.children.last().expect("unembed");
        assert_eq!(unembed.params[0].dims, vec![arch.d_model, arch.vocab]);

        let layer = &spec.children[1];
        assert_eq!(layer.children.len(), 4);
    });

    /// 测试参考袋：复用生产 [`reference_bag`]，按单规格树物化全 1.0 权重条目；路径口径与
    /// [`resolve_params`] 一致，键对不上即装配期 `missing weight` 拒绝。
    fn bag_from_spec(spec: &LayerSpec) -> WeightBag {
        let archive = NnArchive {
            layers: vec![spec.clone()],
            families: vec![],
        };
        reference_bag(&archive).expect("reference bag")
    }

    use crate::nn::kind::LayerKind;
    use crate::nn::spec::FamilySpec;

    /// 无参叶子蓝图夹具：激活 / 归一化之外的纯函数族，空袋即可装箱。
    fn leaf_spec(kind: LayerKind, name: &str) -> LayerSpec {
        LayerSpec {
            kind,
            name: name.to_string(),
            inputs: 1,
            outputs: 1,
            attrs: AttrMap::default(),
            params: vec![],
            children: vec![],
            op_chain: vec![],
        }
    }

    crate::rstest!(archive_assembles_top_level_leaves, [] {
        let archive = NnArchive {
            layers: vec![
                leaf_spec(LayerKind::Gelu, "act"),
                leaf_spec(LayerKind::Softmax, "prob"),
            ],
            families: vec![],
        };
        let mut registry = builtin_registry();
        let bag = WeightBag::new(FormatKind::Torch);

        let model = assemble_archive(&mut registry, &archive, &bag)
            .expect("archive top-level leaves assemble");
        assert_eq!(model.len(), 2);
        assert_eq!(model[0].name(), "act");
        assert_eq!(model[1].name(), "prob");
    });

    crate::rstest!(archive_disabled_family_drops_factory, [] {
        let archive = NnArchive {
            layers: vec![leaf_spec(LayerKind::Gelu, "act")],
            families: vec![FamilySpec {
                kind: LayerKind::Gelu,
                enabled: false,
                prefix: None,
                attrs: AttrMap::default(),
            }],
        };
        let mut registry = builtin_registry();
        let bag = WeightBag::new(FormatKind::Torch);

        let result = assemble_archive(&mut registry, &archive, &bag);
        assert!(result.is_err(), "disabled family has no factory");
        assert!(!registry.contains(&LayerKind::Gelu));
    });

    crate::rstest!(archive_family_default_attrs_fill_missing, [] {
        let mut norm = rmsnorm_spec("norm", 2);
        norm.attrs = AttrMap::default();
        let archive = NnArchive {
            layers: vec![norm],
            families: vec![FamilySpec {
                kind: LayerKind::RmsNorm,
                enabled: true,
                prefix: None,
                attrs: rmsnorm_attrs(),
            }],
        };

        // 族默认 eps 回填条目缺失键；合并后蓝图仍通过不变量对账。
        let mut merged = archive.layers[0].clone();
        merge_family_defaults(&mut merged, &archive);
        assert_eq!(merged.attrs.f32("eps"), Some(1e-5));
        merged.validate().expect("merged spec valid");

        // 条目同键优先：条目自带 eps 不被族默认覆盖。
        let mut entry = rmsnorm_attrs();
        entry.set("eps", AttrValue::F32(2e-5));
        entry.merge_defaults(&rmsnorm_attrs());
        assert_eq!(entry.f32("eps"), Some(2e-5));
    });

    crate::rstest!(stack_spec_assembles_full_tree_from_weight_bag, [] {
        // 小几何单层栈：embedding → mamba_layer(norm1/block/norm2/mlp) → final_norm → unembed。
        // 整树经 `assemble` 递归装配：点分路径解析、形状对账、各子层工厂 build 全链路打通。
        let arch = MambaArch {
            d_model: 8,
            d_state: 4,
            heads: 2,
            rank: 2,
            kernel: 0,
            vocab: 16,
            layers: 1,
            intermediate: 12,
            expand: 1,
            headdim: 4,
            ngroups: 1,
            rope_fraction: 0.5,
        };
        let spec = stack_spec(&arch);
        spec.validate().expect("stack spec valid");
        let bag = bag_from_spec(&spec);
        let registry = builtin_registry();

        let model = assemble(&registry, &spec, &bag).expect("full tree assembles");
        assert_eq!(model.name(), "model");
        assert_eq!(model.children().len(), 1 + arch.layers + 2);

        // 顶层子层名序：embedding / layer.0 / final_norm / unembed。
        let names: Vec<&str> = model.children().iter().map(|c| c.name()).collect();
        assert_eq!(names, vec!["embedding", "layer.0", "final_norm", "unembed"]);

        // block 子层名序：in_proj / mixer / out_proj。
        let layer_zero = &model.children()[1];
        let block = &layer_zero.children()[1];
        let block_names: Vec<&str> = block.children().iter().map(|c| c.name()).collect();
        assert_eq!(block_names, vec!["in_proj", "mixer", "out_proj"]);
    });

    crate::rstest!(archive_assembles_full_tree_from_stack_spec, [] {
        // 整树蓝图包入档案门面：与直连 `assemble` 轨对账，验证族门控 / 默认属性合并 / 递归
        // 装配在完整 Mamba 树上等价于直连入口，档案门面不单限叶子级条目。
        let arch = MambaArch {
            d_model: 8,
            d_state: 4,
            heads: 2,
            rank: 2,
            kernel: 0,
            vocab: 16,
            layers: 1,
            intermediate: 12,
            expand: 1,
            headdim: 4,
            ngroups: 1,
            rope_fraction: 0.5,
        };
        let spec = stack_spec(&arch);
        let bag = bag_from_spec(&spec);
        let archive = NnArchive { layers: vec![spec], families: vec![] };
        let mut registry = builtin_registry();

        let mut roots =
            assemble_archive(&mut registry, &archive, &bag).expect("archive assembles full tree");
        assert_eq!(roots.len(), 1);
        let model = roots.pop().expect("root");
        assert_eq!(model.name(), "model");
        assert_eq!(model.children().len(), 1 + arch.layers + 2);

        let names: Vec<&str> = model.children().iter().map(|c| c.name()).collect();
        assert_eq!(names, vec!["embedding", "layer.0", "final_norm", "unembed"]);

        let layer_zero = &model.children()[1];
        let block = &layer_zero.children()[1];
        let block_names: Vec<&str> = block.children().iter().map(|c| c.name()).collect();
        assert_eq!(block_names, vec!["in_proj", "mixer", "out_proj"]);
    });

    crate::rstest!(upstream_checkpoint_bag_maps_and_assembles_full_tree, [] {
        // 上游 torch 口径袋（名字 / 形状对齐 mamba3-mimo 模板，小几何缩放），经
        // naming（前缀剥离 / 段改名 / 段重排）→ adapter（转置 / fc1 一对多切片）回路后，
        // 按仓内蓝图路径整树装配，形状零错配。CI 不引用本机模型路径，几何由超参推导。
        let arch = MambaArch {
            d_model: 8,
            d_state: 4,
            heads: 2,
            rank: 2,
            kernel: 0,
            vocab: 16,
            layers: 1,
            intermediate: 12,
            expand: 1,
            headdim: 4,
            ngroups: 1,
            rope_fraction: 0.5,
        };

        let slots = [
            "dt_bias", "D", "B_bias", "C_bias", "mimo_x", "mimo_z", "mimo_o", "B_norm",
            "C_norm",
        ];
        let remap = vec![
            RemapRule::exact("backbone.norm_f.weight", "model.final_norm.weight").expect("rule"),
            RemapRule::exact("lm_head.weight", "model.unembed.weight").expect("rule"),
            RemapRule::prefix("backbone.embedding", "model.embedding").expect("rule"),
            RemapRule::prefix("backbone.layers", "model.layer").expect("rule"),
            RemapRule::segment("norm", "norm1").expect("rule"),
            RemapRule::segment_move("mixer", "block", MoveMode::InsertBefore, &slots).expect("rule"),
            RemapRule::segment_move("mixer", "block", MoveMode::Replace, &["in_proj", "out_proj"])
                .expect("rule"),
            RemapRule::segment("fc2", "down").expect("rule"),
        ];
        let naming = NamingConfig::new(FilterConfig::default(), remap);

        let transpose = AdapterOp::Transpose { axis_a: 0, axis_b: 1 };
        let rules = vec![
            AdapterRule::segment_inplace("unembed", vec![transpose]).expect("rule"),
            AdapterRule::segment_inplace("in_proj", vec![transpose]).expect("rule"),
            AdapterRule::segment_inplace("out_proj", vec![transpose]).expect("rule"),
            AdapterRule::segment_inplace("down", vec![transpose]).expect("rule"),
            AdapterRule::segment_replace_anchor(
                "fc1",
                "up",
                vec![transpose, AdapterOp::Slice { axis: 1, start: 0, end: 12 }],
            )
            .expect("rule"),
            AdapterRule::segment_replace_anchor(
                "fc1",
                "gate",
                vec![transpose, AdapterOp::Slice { axis: 1, start: 12, end: 24 }],
            )
            .expect("rule"),
        ];
        let adapter = AdapterConfig::new(rules);

        let upstream: [(&str, Vec<usize>); 18] = [
            ("backbone.embedding.weight", vec![16, 8]),
            ("backbone.layers.0.norm.weight", vec![8]),
            ("backbone.layers.0.norm2.weight", vec![8]),
            ("backbone.layers.0.mixer.in_proj.weight", vec![39, 8]),
            ("backbone.layers.0.mixer.out_proj.weight", vec![8, 8]),
            ("backbone.layers.0.mixer.dt_bias", vec![2]),
            ("backbone.layers.0.mixer.D", vec![2]),
            ("backbone.layers.0.mixer.B_bias", vec![2, 2, 4]),
            ("backbone.layers.0.mixer.C_bias", vec![2, 2, 4]),
            ("backbone.layers.0.mixer.mimo_x", vec![2, 2, 4]),
            ("backbone.layers.0.mixer.mimo_z", vec![2, 2, 4]),
            ("backbone.layers.0.mixer.mimo_o", vec![2, 2, 4]),
            ("backbone.layers.0.mixer.B_norm.weight", vec![4]),
            ("backbone.layers.0.mixer.C_norm.weight", vec![4]),
            ("backbone.layers.0.mlp.fc1.weight", vec![24, 8]),
            ("backbone.layers.0.mlp.fc2.weight", vec![8, 12]),
            ("backbone.norm_f.weight", vec![8]),
            ("lm_head.weight", vec![16, 8]),
        ];
        let mut bag = WeightBag::new(FormatKind::Torch);
        for (name, dims) in upstream {
            let numel: usize = dims.iter().product();
            bag.insert(
                name,
                WeightEntry::new(fixture_f32(&dims, &vec![1.0; numel])),
            )
            .expect("insert");
        }

        let mid = naming.apply(&bag).expect("naming pass");
        let loaded = adapter.apply(&mid).expect("adapter pass");

        let spec = stack_spec(&arch);
        spec.validate().expect("spec valid");
        let registry = builtin_registry();
        let model = assemble(&registry, &spec, &loaded).expect("upstream bag maps and assembles");
        assert_eq!(model.name(), "model");

        // 关键映射后条目形状对账：转置 / 一对多切片落到仓内 Linear 口径。
        let in_proj = loaded.get("model.layer.0.block.in_proj.weight").expect("in_proj");
        assert_eq!(in_proj.tensor.shape().dims(), &[8, 39]);
        let up = loaded.get("model.layer.0.mlp.up.weight").expect("up");
        assert_eq!(up.tensor.shape().dims(), &[8, 12]);
        let gate = loaded.get("model.layer.0.mlp.gate.weight").expect("gate");
        assert_eq!(gate.tensor.shape().dims(), &[8, 12]);
        let down = loaded.get("model.layer.0.mlp.down.weight").expect("down");
        assert_eq!(down.tensor.shape().dims(), &[12, 8]);
        let unembed = loaded.get("model.unembed.weight").expect("unembed");
        assert_eq!(unembed.tensor.shape().dims(), &[8, 16]);
    });

    crate::rstest!(proj_splits_match_mamba3_mimo_1_5b_layout, [] {
        // 金标准超参（mamba3-mimo-1.5b）：d_model 2048 / expand 2 / headdim 64 /
        // ngroups 1 / mimo_rank 4 / d_state 128 / rope_fraction 0.5。
        let arch = MambaArch {
            d_model: 2048,
            d_state: 128,
            heads: 64,
            rank: 4,
            kernel: 0,
            vocab: 128256,
            layers: 24,
            intermediate: 3840,
            expand: 2,
            headdim: 64,
            ngroups: 1,
            rope_fraction: 0.5,
        };
        assert_eq!(arch.d_inner(), 4096);
        assert_eq!(arch.nheads(), 64);
        assert_eq!(arch.rope_angles(), 32);

        let splits = proj_splits(&arch);
        let expected: [(&str, usize, usize, usize); 8] = [
            ("z", 0, 4096, 4096),
            ("x", 4096, 8192, 4096),
            ("B", 8192, 8704, 512),
            ("C", 8704, 9216, 512),
            ("dd_dt", 9216, 9280, 64),
            ("dd_A", 9280, 9344, 64),
            ("trap", 9344, 9408, 64),
            ("angles", 9408, 9440, 32),
        ];
        assert_eq!(splits.len(), expected.len());
        for (got, (name, lo, hi, width)) in splits.iter().zip(expected.iter()) {
            assert_eq!(got.name, *name);
            assert_eq!((got.lo, got.hi, got.width), (*lo, *hi, *width));
        }
        assert_eq!(in_proj_width(&arch), 9440);

        let spec = stack_spec(&arch);
        spec.validate().expect("1.5b stack spec valid");
        let layer = &spec.children[1];
        let block = &layer.children[1];
        let in_proj = &block.children[0];
        let out_proj = &block.children[2];
        // 仓内 Linear 权重口径为 [in, out]：in_proj [d_model, proj_width]，
        // out_proj [d_inner, d_model]。
        assert_eq!(in_proj.params[0].dims, vec![2048, 9440]);
        assert_eq!(out_proj.params[0].dims, vec![4096, 2048]);
    });

    crate::rstest!(from_json_parses_mamba3_mimo_config, [] {
        let text = r#"{
            "d_model": 2048,
            "d_intermediate": 3824,
            "n_layer": 24,
            "vocab_size": 128256,
            "ssm_cfg": {
                "d_state": 128,
                "expand": 2,
                "headdim": 64,
                "ngroups": 1,
                "mimo_rank": 4,
                "rope_fraction": 0.5
            }
        }"#;
        let value = parse(text).expect("config json parses");
        let arch = MambaArch::from_json(&value).expect("arch from config");

        assert_eq!(arch.d_model, 2048);
        assert_eq!(arch.vocab, 128256);
        assert_eq!(arch.layers, 24);
        assert_eq!(arch.intermediate, 3824);
        assert_eq!(arch.d_state, 128);
        assert_eq!(arch.expand, 2);
        assert_eq!(arch.headdim, 64);
        assert_eq!(arch.ngroups, 1);
        assert_eq!(arch.rank, 4);
        assert_eq!(arch.rope_fraction, 0.5);
        assert_eq!(arch.d_inner(), 4096);
        assert_eq!(arch.heads, 64);
        assert_eq!(arch.nheads(), 64);
        assert_eq!(arch.rope_angles(), 32);
        assert_eq!(in_proj_width(&arch), 9440);
    });

    crate::rstest!(from_json_fills_ssm_defaults, [] {
        let text = r#"{
            "d_model": 8, "vocab_size": 32, "n_layer": 2,
            "ssm_cfg": { "headdim": 4 }
        }"#;
        let value = parse(text).expect("minimal config parses");
        let arch = MambaArch::from_json(&value).expect("arch defaults");
        assert_eq!(arch.expand, 2);
        assert_eq!(arch.headdim, 4);
        assert_eq!(arch.ngroups, 1);
        assert_eq!(arch.rank, 1);
        assert_eq!(arch.rope_fraction, 0.5);
        assert_eq!(arch.d_inner(), 16);
        assert_eq!(arch.heads, 4);
    });

    crate::rstest!(from_json_rejects_missing_required_field, [] {
        let text = r#"{ "vocab_size": 32, "n_layer": 2, "ssm_cfg": {} }"#;
        let value = parse(text).expect("json parses");
        assert!(MambaArch::from_json(&value).is_err());
    });

    crate::rstest!(model_arch_parses_from_toml, [] {
        // 档案轨 `[model]` 全字段装载；推导口径（d_inner / nheads / rope_angles / 段表总宽）
        // 与上游 config.json 轨对齐，不重复写推导分支。
        let text = r#"
        [model]
        d_model = 2048
        vocab = 128256
        layers = 24
        intermediate = 3824
        d_state = 128
        expand = 2
        headdim = 64
        ngroups = 1
        rank = 4
        rope_fraction = 0.5
        "#;
        let table = crate::std::toml::parse(text).expect("toml parses");
        let arch = arch_from_table(&table)
            .expect("model loads")
            .expect("model section present");

        assert_eq!(arch.d_model, 2048);
        assert_eq!(arch.vocab, 128256);
        assert_eq!(arch.layers, 24);
        assert_eq!(arch.intermediate, 3824);
        assert_eq!(arch.d_state, 128);
        assert_eq!(arch.expand, 2);
        assert_eq!(arch.headdim, 64);
        assert_eq!(arch.ngroups, 1);
        assert_eq!(arch.rank, 4);
        assert_eq!(arch.rope_fraction, 0.5);
        assert_eq!(arch.d_inner(), 4096);
        assert_eq!(arch.heads, 64);
        assert_eq!(arch.nheads(), 64);
        assert_eq!(arch.rope_angles(), 32);
        assert_eq!(in_proj_width(&arch), 9440);
    });

    crate::rstest!(model_arch_fills_defaults_from_toml, [] {
        // 最小 `[model]` 段：仅必需字段 + 显式 headdim；其余 SSM 口径缺省回填出厂值。
        let text = r#"
        [model]
        d_model = 8
        vocab = 32
        layers = 2
        headdim = 4
        "#;
        let table = crate::std::toml::parse(text).expect("toml parses");
        let arch = arch_from_table(&table)
            .expect("model loads")
            .expect("model section present");

        assert_eq!(arch.expand, 2);
        assert_eq!(arch.headdim, 4);
        assert_eq!(arch.ngroups, 1);
        assert_eq!(arch.rank, 1);
        assert_eq!(arch.rope_fraction, 0.5);
        assert_eq!(arch.d_inner(), 16);
        assert_eq!(arch.heads, 4);
    });

    crate::rstest!(model_arch_rejects_missing_required_field, [] {
        let text = "[model]\nvocab = 32\nlayers = 2\n";
        let table = crate::std::toml::parse(text).expect("toml parses");
        assert!(arch_from_table(&table).is_err());
    });

    crate::rstest!(arch_from_table_absent_model_returns_none, [] {
        // 基础族蓝图档案不带 `[model]` 段：栈超参轨返回 None，不臆造默认栈。
        let table = crate::std::toml::parse("[meta]\nschema_version = 1\n")
            .expect("toml parses");
        assert!(arch_from_table(&table).expect("no model section").is_none());
    });

    crate::rstest!(stack_spec_from_model_table_assembles_full_tree, [] {
        // 档案 `[model]` → 栈超参 → 整树蓝图 → 递归填袋装配闭环；与程序式 stack_spec 轨同口径。
        let text = r#"
        [model]
        d_model = 8
        vocab = 16
        layers = 1
        intermediate = 12
        d_state = 4
        expand = 1
        headdim = 4
        ngroups = 1
        rank = 2
        rope_fraction = 0.5
        "#;
        let table = crate::std::toml::parse(text).expect("toml parses");
        let arch = arch_from_table(&table)
            .expect("model loads")
            .expect("model section present");

        let spec = stack_spec(&arch);
        spec.validate().expect("stack spec valid");
        let bag = bag_from_spec(&spec);
        let registry = builtin_registry();
        let model = assemble(&registry, &spec, &bag)
            .expect("full tree assembles from model archive");

        assert_eq!(model.children().len(), 1 + arch.layers + 2);
        let names: Vec<&str> = model.children().iter().map(|c| c.name()).collect();
        assert_eq!(names, vec!["embedding", "layer.0", "final_norm", "unembed"]);
    });

    fn mimo_1_5b_arch() -> MambaArch {
        MambaArch {
            d_model: 2048,
            d_state: 128,
            heads: 64,
            rank: 4,
            kernel: 0,
            vocab: 128256,
            layers: 24,
            intermediate: 3840,
            expand: 2,
            headdim: 64,
            ngroups: 1,
            rope_fraction: 0.5,
        }
    }

    crate::rstest!(mamba3_mixer_spec_params_match_arch_geometry, [] {
        // 蓝图 mixer 参数规格维度由架构超参推导，对齐上游 Mamba-3 子层形状（1.5B 对账）。
        let arch = mimo_1_5b_arch();
        let spec = stack_spec(&arch);
        let mixer = &spec.children[1].children[1].children[1];
        assert_eq!(mixer.kind, super::super::kind::LayerKind::MimoMixer);

        let dims: std::collections::HashMap<&str, &[usize]> = mixer
            .params
            .iter()
            .map(|p| (p.name.as_str(), p.dims.as_slice()))
            .collect();
        assert_eq!(dims["dt_bias"], &[64]);
        assert_eq!(dims["D"], &[64]);
        assert_eq!(dims["B_bias"], &[64, 4, 128]);
        assert_eq!(dims["C_bias"], &[64, 4, 128]);
        assert_eq!(dims["mimo_x"], &[64, 4, 64]);
        assert_eq!(dims["mimo_z"], &[64, 4, 64]);
        assert_eq!(dims["mimo_o"], &[64, 4, 64]);
        assert_eq!(dims["B_norm.weight"], &[128]);
        assert_eq!(dims["C_norm.weight"], &[128]);
        spec.validate().expect("stack spec with mixer params valid");
    });

    crate::rstest!(mamba3_mixer_params_reconcile_bag_shapes, [] {
        // 装配期按参数规格对账权重袋形状：维度匹配通过；任一维不符返回形状错误，不静默兜底。
        let arch = mimo_1_5b_arch();
        let mixer = mamba_mixer_spec("mixer", &arch);

        let good = bag_with(vec![
            ("dt_bias", vec![64], vec![0.0; 64]),
            ("D", vec![64], vec![1.0; 64]),
            ("B_bias", vec![64, 4, 128], vec![1.0; 32768]),
            ("C_bias", vec![64, 4, 128], vec![1.0; 32768]),
            ("mimo_x", vec![64, 4, 64], vec![1.0; 16384]),
            ("mimo_z", vec![64, 4, 64], vec![1.0; 16384]),
            ("mimo_o", vec![64, 4, 64], vec![1.0; 16384]),
            ("B_norm.weight", vec![128], vec![1.0; 128]),
            ("C_norm.weight", vec![128], vec![1.0; 128]),
        ]);
        resolve_params(&mixer, &good, "").expect("mixer params reconcile");

        let mut bad = good;
        // mimo_o 末维错配（headdim 64 → 误填 32）。
        bad.insert(
            "mimo_o",
            WeightEntry::new(fixture_f32(&[64, 4, 32], &[1.0; 8192])),
        )
        .expect("bag insert");
        let err = match resolve_params(&mixer, &bad, "") {
            Err(e) => e,
            Ok(_) => panic!("shape mismatch should reject"),
        };
        assert!(matches!(err, FrameError::ShapeMismatch { .. }));
    });

    crate::rstest!(mimo_mixer_assembles_nine_slots_and_exports_tree, [] {
        // 小几何：d_model 8 / expand 1 / headdim 4 → nheads 2；rank 2 / d_state 4 / rope 1。
        let arch = MambaArch {
            d_model: 8,
            d_state: 4,
            heads: 2,
            rank: 2,
            kernel: 0,
            vocab: 16,
            layers: 1,
            intermediate: 12,
            expand: 1,
            headdim: 4,
            ngroups: 1,
            rope_fraction: 0.5,
        };
        let spec = mamba_mixer_spec("mixer", &arch);
        spec.validate().expect("mimo spec valid");

        let (h, r, s, hd) = (arch.nheads(), arch.rank, arch.d_state, arch.headdim);
        let bag = bag_with(vec![
            ("mixer.dt_bias", vec![h], vec![1.0; h]),
            ("mixer.D", vec![h], vec![1.0; h]),
            ("mixer.B_bias", vec![h, r, s], vec![1.0; h * r * s]),
            ("mixer.C_bias", vec![h, r, s], vec![1.0; h * r * s]),
            ("mixer.mimo_x", vec![h, r, hd], vec![1.0; h * r * hd]),
            ("mixer.mimo_z", vec![h, r, hd], vec![1.0; h * r * hd]),
            ("mixer.mimo_o", vec![h, r, hd], vec![1.0; h * r * hd]),
            ("mixer.B_norm.weight", vec![s], vec![1.0; s]),
            ("mixer.C_norm.weight", vec![s], vec![1.0; s]),
        ]);

        let registry = builtin_registry();
        let layer = assemble(&registry, &spec, &bag).expect("assemble mimo mixer");
        assert_eq!(
            layer.kind(),
            super::super::kind::LayerKind::MimoMixer
        );

        let names: Vec<&str> = layer.parameters().iter().map(|p| p.name()).collect();
        assert_eq!(
            names,
            [
                "dt_bias",
                "D",
                "B_bias",
                "C_bias",
                "mimo_x",
                "mimo_z",
                "mimo_o",
                "B_norm.weight",
                "C_norm.weight",
            ]
        );

        let attrs = layer.attrs().expect("mimo attrs");
        assert_eq!(attrs.i64("head"), Some(h as i64));
        assert_eq!(attrs.i64("rank"), Some(r as i64));
        assert_eq!(attrs.i64("state"), Some(s as i64));
        assert_eq!(attrs.i64("headdim"), Some(hd as i64));
        assert_eq!(attrs.i64("rope_angles"), Some(arch.rope_angles() as i64));

        // 递归状态通道未接：前向必须返回明确未接状态，不伪装跑通。
        let ctx = fixture_cpu_ctx();
        let kernels = fixture_reference_registry();
        let err = match layer.forward_one(
            &ctx,
            &kernels,
            &fixture_f32(&[1, arch.d_model], &vec![0.0; arch.d_model]),
        ) {
            Err(e) => e,
            Ok(_) => panic!("mimo mixer forward must report unwired recurrent state"),
        };
        assert!(matches!(err, FrameError::InvalidState(_)));
    });

    crate::rstest!(mimo_mixer_assemble_rejects_missing_weight, [] {
        let arch = mimo_1_5b_arch();
        let spec = mamba_mixer_spec("mixer", &arch);
        let bag = WeightBag::new(FormatKind::Torch);
        let registry = builtin_registry();
        let err = match assemble(&registry, &spec, &bag) {
            Err(e) => e,
            Ok(_) => panic!("missing weight should reject"),
        };
        assert!(matches!(err, FrameError::InvalidState(_)));
    });

    crate::rstest!(mimo_block_spec_carries_eight_proj_splits, [] {
        // 小几何：d_model 8 / expand 1 / headdim 4 → nheads 2；rank 2 / d_state 4 / rope 1。
        let arch = MambaArch {
            d_model: 8,
            d_state: 4,
            heads: 2,
            rank: 2,
            kernel: 0,
            vocab: 16,
            layers: 1,
            intermediate: 12,
            expand: 1,
            headdim: 4,
            ngroups: 1,
            rope_fraction: 0.5,
        };
        let spec = mamba_block_spec("block", &arch);
        spec.validate().expect("mimo block spec valid");

        assert_eq!(spec.kind, super::super::kind::LayerKind::MimoBlock);
        assert_eq!(spec.children.len(), 3);
        assert_eq!(spec.children[0].name, "in_proj");
        assert_eq!(
            spec.children[1].kind,
            super::super::kind::LayerKind::MimoMixer
        );
        assert_eq!(spec.children[2].name, "out_proj");

        let splits = proj_splits(&arch);
        for split in &splits {
            let span = spec
                .attrs
                .shape(&format!("seg_{}", split.name))
                .expect("seg shape attr");
            assert_eq!(span[0], split.lo);
            assert_eq!(span[1], split.hi);
        }
    });

    crate::rstest!(archive_mimo_mixer_geometry_from_toml, [] {
        // MIMO mixer 几何头/秩/状态/头维/角度与九槽参数规格全部由蓝图档案声明；
        // 代码侧只按 attrs 读几何、按 params 对账槽位，不在工厂里拼几何。
        let text = r#"
        [[layer]]
        kind = "mimo_mixer"
        name = "mixer"

        [layer.attrs]
        head = 2
        rank = 1
        state = 4
        headdim = 3
        rope_angles = 0

        [[layer.params]]
        name = "dt_bias"
        dims = [2]

        [[layer.params]]
        name = "D"
        dims = [2]

        [[layer.params]]
        name = "B_bias"
        dims = [2, 1, 4]

        [[layer.params]]
        name = "C_bias"
        dims = [2, 1, 4]

        [[layer.params]]
        name = "mimo_x"
        dims = [2, 1, 3]

        [[layer.params]]
        name = "mimo_z"
        dims = [2, 1, 3]

        [[layer.params]]
        name = "mimo_o"
        dims = [2, 1, 3]

        [[layer.params]]
        name = "B_norm.weight"
        dims = [4]

        [[layer.params]]
        name = "C_norm.weight"
        dims = [4]
        "#;
        let table = crate::std::toml::parse(text).expect("toml parses");
        let entries = crate::std::toml::table_array(&table, "layer");
        let entry = entries.first().expect("one layer");
        let spec = LayerSpec::from_table(entry).expect("spec parses");
        spec.validate().expect("spec valid");
        assert_eq!(spec.attrs.i64("head"), Some(2));
        assert_eq!(spec.attrs.i64("headdim"), Some(3));

        let bag = bag_from_spec(&spec);
        let mut registry = builtin_registry();
        let archive = NnArchive {
            layers: vec![spec],
            families: vec![],
        };
        let mut roots = assemble_archive(&mut registry, &archive, &bag)
            .expect("mimo mixer assembles from archive");
        let mixer = roots.pop().expect("root");
        assert_eq!(mixer.kind(), LayerKind::MimoMixer);
    });

    crate::rstest!(archive_mimo_block_segments_from_toml, [] {
        // MIMO block 八段投影段表（左闭右开区间）直接由蓝图档案 `attrs` 声明；
        // 装配期按段序对账段数 / 非负 / 左右连续，段宽不再由 Rust 几何反推。
        let text = r#"
        [[layer]]
        kind = "mimo_block"
        name = "block"

        [layer.attrs]
        residual = true
        seg_z = [0, 2]
        seg_x = [2, 4]
        seg_B = [4, 8]
        seg_C = [8, 12]
        seg_dd_dt = [12, 14]
        seg_dd_A = [14, 16]
        seg_trap = [16, 18]
        seg_angles = [18, 19]

        [[layer.children]]
        kind = "linear"
        name = "in_proj"

        [[layer.children.params]]
        name = "weight"
        dims = [3, 19]

        [[layer.children]]
        kind = "mimo_mixer"
        name = "mixer"

        [layer.children.attrs]
        head = 2
        rank = 1
        state = 4
        headdim = 3
        rope_angles = 0

        [[layer.children.params]]
        name = "dt_bias"
        dims = [2]

        [[layer.children.params]]
        name = "D"
        dims = [2]

        [[layer.children.params]]
        name = "B_bias"
        dims = [2, 1, 4]

        [[layer.children.params]]
        name = "C_bias"
        dims = [2, 1, 4]

        [[layer.children.params]]
        name = "mimo_x"
        dims = [2, 1, 3]

        [[layer.children.params]]
        name = "mimo_z"
        dims = [2, 1, 3]

        [[layer.children.params]]
        name = "mimo_o"
        dims = [2, 1, 3]

        [[layer.children.params]]
        name = "B_norm.weight"
        dims = [4]

        [[layer.children.params]]
        name = "C_norm.weight"
        dims = [4]

        [[layer.children]]
        kind = "linear"
        name = "out_proj"

        [[layer.children.params]]
        name = "weight"
        dims = [19, 3]
        "#;
        let table = crate::std::toml::parse(text).expect("toml parses");
        let entries = crate::std::toml::table_array(&table, "layer");
        let entry = entries.first().expect("one layer");
        let spec = LayerSpec::from_table(entry).expect("spec parses");
        spec.validate().expect("spec valid");

        let expected: [(&str, usize, usize); 8] = [
            ("z", 0, 2),
            ("x", 2, 4),
            ("B", 4, 8),
            ("C", 8, 12),
            ("dd_dt", 12, 14),
            ("dd_A", 14, 16),
            ("trap", 16, 18),
            ("angles", 18, 19),
        ];
        for (name, lo, hi) in expected {
            let span = spec
                .attrs
                .shape(&format!("seg_{name}"))
                .expect("seg shape attr");
            assert_eq!(span[0], lo);
            assert_eq!(span[1], hi);
        }

        let bag = bag_from_spec(&spec);
        let mut registry = builtin_registry();
        let archive = NnArchive {
            layers: vec![spec],
            families: vec![],
        };
        let mut roots = assemble_archive(&mut registry, &archive, &bag)
            .expect("mimo block assembles from declared segment table");
        let block = roots.pop().expect("root");
        assert_eq!(block.kind(), LayerKind::MimoBlock);
    });

    crate::rstest!(archive_mamba_mixer_geometry_from_toml, [] {
        // SISO Mamba mixer 几何（head/dim/state/kernel/rank）与卷积核 / 静态 A / D / dt_bias
        // 参数规格全部由蓝图档案声明；装配期按几何对账各槽形状。
        let text = r#"
        [[layer]]
        kind = "mamba_mixer"
        name = "mixer"

        [layer.attrs]
        head = 2
        dim = 2
        state = 3
        kernel = 2
        rank = 1

        [[layer.params]]
        name = "conv_w"
        dims = [4, 4, 2]

        [[layer.params]]
        name = "conv_b"
        dims = [4]

        [[layer.params]]
        name = "a"
        dims = [2, 3]

        [[layer.params]]
        name = "d"
        dims = [2, 2]

        [[layer.params]]
        name = "dt_bias"
        dims = [2, 2]
        "#;
        let table = crate::std::toml::parse(text).expect("toml parses");
        let entries = crate::std::toml::table_array(&table, "layer");
        let entry = entries.first().expect("one layer");
        let spec = LayerSpec::from_table(entry).expect("spec parses");
        spec.validate().expect("spec valid");
        assert_eq!(spec.attrs.i64("head"), Some(2));
        assert_eq!(spec.attrs.i64("kernel"), Some(2));

        let bag = bag_from_spec(&spec);
        let mut registry = builtin_registry();
        let archive = NnArchive {
            layers: vec![spec],
            families: vec![],
        };
        let mut roots = assemble_archive(&mut registry, &archive, &bag)
            .expect("siso mixer assembles from archive");
        let mixer = roots.pop().expect("root");
        assert_eq!(mixer.kind(), LayerKind::MambaMixer);
    });

    crate::rstest!(archive_mamba_block_segments_from_toml, [] {
        // SISO Mamba block 五段投影段表以 shape 数组 `[lo, hi)` 直接由蓝图档案声明；
        // 装配期对账段宽 = head·dim、hi > lo。子层 in_proj → mixer → out_proj 嵌套装配。
        let text = r#"
        [[layer]]
        kind = "mamba_block"
        name = "block"

        [layer.attrs]
        head = 2
        dim = 2
        residual = true
        seg_z = [0, 4]
        seg_x = [4, 8]
        seg_dt = [8, 12]
        seg_b = [12, 16]
        seg_c = [16, 20]

        [[layer.children]]
        kind = "linear"
        name = "in_proj"

        [[layer.children.params]]
        name = "weight"
        dims = [2, 20]

        [[layer.children]]
        kind = "mamba_mixer"
        name = "mixer"

        [layer.children.attrs]
        head = 2
        dim = 2
        state = 3
        kernel = 2
        rank = 1

        [[layer.children.params]]
        name = "conv_w"
        dims = [4, 4, 2]

        [[layer.children.params]]
        name = "a"
        dims = [2, 3]

        [[layer.children.params]]
        name = "d"
        dims = [2, 2]

        [[layer.children.params]]
        name = "dt_bias"
        dims = [2, 2]

        [[layer.children]]
        kind = "linear"
        name = "out_proj"

        [[layer.children.params]]
        name = "weight"
        dims = [4, 2]
        "#;
        let table = crate::std::toml::parse(text).expect("toml parses");
        let entries = crate::std::toml::table_array(&table, "layer");
        let entry = entries.first().expect("one layer");
        let spec = LayerSpec::from_table(entry).expect("spec parses");
        spec.validate().expect("spec valid");

        let expected: [(&str, usize, usize); 5] = [
            ("z", 0, 4),
            ("x", 4, 8),
            ("dt", 8, 12),
            ("b", 12, 16),
            ("c", 16, 20),
        ];
        for (name, lo, hi) in expected {
            let seg = spec.attrs.shape(&format!("seg_{name}")).expect("seg shape");
            assert_eq!(seg, &[lo, hi]);
        }

        let bag = bag_from_spec(&spec);
        let mut registry = builtin_registry();
        let archive = NnArchive {
            layers: vec![spec],
            families: vec![],
        };
        let mut roots = assemble_archive(&mut registry, &archive, &bag)
            .expect("siso block assembles from declared segment table");
        let block = roots.pop().expect("root");
        assert_eq!(block.kind(), LayerKind::MambaBlock);
    });

    crate::rstest!(archive_mamba_layer_children_from_toml, [] {
        // MambaLayer 容器四子层 `norm1 → block → norm2 → mlp` 全部由蓝图档案声明；
        // block 内含五段 SISO mixer 树，mlp 内含 gate/up/down 门控子层，递归填袋装配闭环。
        let text = r#"
        [[layer]]
        kind = "mamba_layer"
        name = "layer"

        [[layer.children]]
        kind = "rms_norm"
        name = "norm1"

        [[layer.children.params]]
        name = "weight"
        dims = [2]

        [[layer.children]]
        kind = "mamba_block"
        name = "block"

        [layer.children.attrs]
        head = 2
        dim = 2
        residual = true
        seg_z = [0, 4]
        seg_x = [4, 8]
        seg_dt = [8, 12]
        seg_b = [12, 16]
        seg_c = [16, 20]

        [[layer.children.children]]
        kind = "linear"
        name = "in_proj"

        [[layer.children.children.params]]
        name = "weight"
        dims = [2, 20]

        [[layer.children.children]]
        kind = "mamba_mixer"
        name = "mixer"

        [layer.children.children.attrs]
        head = 2
        dim = 2
        state = 3
        kernel = 2
        rank = 1

        [[layer.children.children.params]]
        name = "conv_w"
        dims = [4, 4, 2]

        [[layer.children.children.params]]
        name = "a"
        dims = [2, 3]

        [[layer.children.children.params]]
        name = "d"
        dims = [2, 2]

        [[layer.children.children.params]]
        name = "dt_bias"
        dims = [2, 2]

        [[layer.children.children]]
        kind = "linear"
        name = "out_proj"

        [[layer.children.children.params]]
        name = "weight"
        dims = [4, 2]

        [[layer.children]]
        kind = "rms_norm"
        name = "norm2"

        [[layer.children.params]]
        name = "weight"
        dims = [2]

        [[layer.children]]
        kind = "gated_mlp"
        name = "mlp"

        [[layer.children.children]]
        kind = "linear"
        name = "gate"

        [[layer.children.children.params]]
        name = "weight"
        dims = [2, 4]

        [[layer.children.children]]
        kind = "linear"
        name = "up"

        [[layer.children.children.params]]
        name = "weight"
        dims = [2, 4]

        [[layer.children.children]]
        kind = "linear"
        name = "down"

        [[layer.children.children.params]]
        name = "weight"
        dims = [4, 2]
        "#;
        let table = crate::std::toml::parse(text).expect("toml parses");
        let entries = crate::std::toml::table_array(&table, "layer");
        let entry = entries.first().expect("one layer");
        let spec = LayerSpec::from_table(entry).expect("spec parses");
        spec.validate().expect("spec valid");

        let names: Vec<&str> = spec.children.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["norm1", "block", "norm2", "mlp"]);
        let block = &spec.children[1];
        let block_children: Vec<&str> = block.children.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(block_children, ["in_proj", "mixer", "out_proj"]);
        let mlp = &spec.children[3];
        let mlp_children: Vec<&str> = mlp.children.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(mlp_children, ["gate", "up", "down"]);

        let bag = bag_from_spec(&spec);
        let mut registry = builtin_registry();
        let archive = NnArchive {
            layers: vec![spec],
            families: vec![],
        };
        let mut roots = assemble_archive(&mut registry, &archive, &bag)
            .expect("mamba layer assembles from archive");
        let layer = roots.pop().expect("root");
        assert_eq!(layer.kind(), LayerKind::MambaLayer);
    });

    crate::rstest!(archive_residual_inner_gelu_from_toml, [] {
        // 手写蓝图轨参考范例：Residual 容器内嵌无参 Gelu 子层；与档案生成轨并列保留。
        let text = r#"
        [[layer]]
        kind = "residual"
        name = "skip"

        [[layer.children]]
        kind = "gelu"
        name = "act"
        "#;
        let table = crate::std::toml::parse(text).expect("toml parses");
        let entries = crate::std::toml::table_array(&table, "layer");
        let entry = entries.first().expect("one layer");
        let spec = LayerSpec::from_table(entry).expect("spec parses");
        spec.validate().expect("spec valid");

        let bag = bag_from_spec(&spec);
        let mut registry = builtin_registry();
        let archive = NnArchive {
            layers: vec![spec],
            families: vec![],
        };
        let mut roots = assemble_archive(&mut registry, &archive, &bag)
            .expect("residual assembles from archive");
        let residual = roots.pop().expect("root");
        assert_eq!(residual.kind(), LayerKind::Residual);
        assert_eq!(residual.children()[0].name(), "act");
    });
}
