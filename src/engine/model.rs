//! 模型前向端口：引擎只依赖该抽象，不接触具体网络结构与后端装配。
//!
//! 真实模型实现内部组合 nn 层栈、注册表选核与权重包；引擎经本端口取一维 logits，
//! 再交采样器抽 token。参数、设备句柄与编译产物归模型持有，引擎不重复保存第二份
//! 参数源，避免权重与前向状态双向漂移。

use crate::context::Context;
use crate::dtype::DType;
use crate::identity::DeviceId;
use crate::identity::Framework;
use crate::nn::{
    assemble, assemble_archive, builtin_registry, load_shipped_model_arch, stack_spec, Layer,
    NnArchive,
};
use crate::pipeline::register_reference;
use crate::registry::Dispatcher;
use crate::shape::Shape;
use crate::std::error::{FrameError, Result};
use crate::storage::Storage;
use crate::tensor::{first_view, TensorView};
use crate::weight::WeightBag;
use std::sync::Mutex;

/// 前向端口：已编码 token 序列 → 词表长度的一维 logits 视图。
pub trait Model: Send + Sync {
    /// `ids` 为本步整段序列（prompt + 已生成）；`vocab_size` 为词表长度，决定输出
    /// 视图元素数。返回视图须为一维、长度等于 `vocab_size`，供采样器读取。
    fn forward(&self, ids: &[u32], vocab_size: usize) -> Result<TensorView>;
}

/// 装配树模型：包住在装配出口的层栈，自持调度器与设备上下文，实现 [`Model`] 前向端口。
///
/// 序列前向走层树的 `forward`（整段序列状态在主机 oracle 栈上流转）；引擎每步传入
/// 整段 `ids`，末位序列行物化成一维连续 vocab logits 交采样器。后端内核登记与设备档
/// 由上层画像装配后经 [`AssembledModel::new`] 注入；主机参考轨便利构造见
/// [`AssembledModel::host_reference`]。
pub struct AssembledModel {
    root: Box<dyn Layer>,
    runner: Dispatcher,
    ctx: Context,
    resident_bound: Mutex<bool>,
}

impl AssembledModel {
    /// 显式注入调度器与上下文（后端内核登记 / 设备档由上层画像装配）。
    pub fn new(root: Box<dyn Layer>, runner: Dispatcher, ctx: Context) -> Self {
        Self {
            root,
            runner,
            ctx,
            resident_bound: Mutex::new(false),
        }
    }

    /// CPU native 参考轨：登记随仓参考内核到 CPU，上下文绑 native 设备。
    fn cpu_reference() -> (Dispatcher, Context) {
        let mut runner = Dispatcher::new();
        register_reference(&mut runner, DeviceId::cpu());
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        (runner, ctx)
    }

    /// 主机 native 参考轨便利构造：登记随仓参考内核到 CPU，上下文为 native 设备。
    pub fn host_reference(root: Box<dyn Layer>) -> Self {
        let (runner, ctx) = Self::cpu_reference();
        Self::new(root, runner, ctx)
    }

    /// 装载方入口（W-3 消费点）：以首个批次视图为选核输入，把整树权重一次性绑定常驻
    /// 显存；权重替换后由装载方再次调用本方法即 rebind（ADR-W-002，旧句柄随槽位替换
    /// 释放）。选中内核不支持常驻的层自动无状态回退，本方法不因此报错。
    pub fn bind_resident(&self, x: &TensorView) -> Result<()> {
        self.root.bind_resident(&self.ctx, &self.runner, x)
    }

    /// 档案装配接缝：经内置注册表把蓝图档案 + 权重袋装配为单根层，包进给定调度器与上下文。
    ///
    /// 调度器 / 设备上下文由上层画像装配后注入；本函数不选后端、不回退硬编码设备档。
    /// 蓝图须声明单个顶层层——多顶层应在蓝图内用 [`crate::nn::Sequential`] 嵌套，不在此臆造串联顺序。
    pub fn from_archive(
        archive: &NnArchive,
        bag: &WeightBag,
        runner: Dispatcher,
        ctx: Context,
    ) -> Result<Self> {
        let mut registry = builtin_registry();
        let mut roots = assemble_archive(&mut registry, archive, bag)?;
        let root = match roots.len() {
            0 => {
                return Err(FrameError::InvalidState(
                    "assembled model: archive declares no top-level layer".into(),
                ))
            }
            1 => roots
                .pop()
                .ok_or_else(|| FrameError::InvalidState("assembled model: missing root".into()))?,
            n => {
                return Err(FrameError::InvalidState(format!(
                    "assembled model: {n} top-level layers; model expects one root \
                     (nest a Sequential in the blueprint)"
                )))
            }
        };
        Ok(Self {
            root,
            runner,
            ctx,
            resident_bound: Mutex::new(false),
        })
    }

    /// 参考轨便利装配：档案 + 权重袋 → 登记参考内核的 CPU native 上下文；供测试与本机参考对拍。
    pub fn host_reference_archive(archive: &NnArchive, bag: &WeightBag) -> Result<Self> {
        let (runner, ctx) = Self::cpu_reference();
        Self::from_archive(archive, bag, runner, ctx)
    }

    /// 随仓档案装配：装载 `.cargo/nn/nn.toml` 蓝图与 `module.toml` 族登记，参考轨装箱单根模型。
    ///
    /// 档案声明 `[model]` 栈超参时，整树由 [`stack_spec`] 按超参生成（档案生成轨）；无该段时
    /// 回退手写 `[[layer]]` 蓝图条目轨。调度器 / 设备上下文取本机 CPU native 参考轨；真实后端
    /// 由上层画像装配后经 [`from_archive`] 注入。
    pub fn from_shipped_archive(bag: &WeightBag) -> Result<Self> {
        match load_shipped_model_arch()? {
            Some(arch) => {
                let spec = stack_spec(&arch);
                let registry = builtin_registry();
                let root = assemble(&registry, &spec, bag)?;
                Ok(Self::host_reference(root))
            }
            None => {
                let archive = NnArchive::load()?;
                Self::host_reference_archive(&archive, bag)
            }
        }
    }

    /// 把整段 token id 编码为 I32 索引视图（嵌入查表读取口径，小端）。
    fn ids_view(ids: &[u32], device: &DeviceId) -> Result<TensorView> {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            bytes.extend_from_slice(&(id as i32).to_le_bytes());
        }
        let storage = Storage::from_host(bytes, DType::I32, device.clone());
        TensorView::contiguous(storage, Shape::new(&[ids.len()]))
    }

    /// 从整树前向输出取末位序列行，物化为一维连续 vocab logits。
    fn last_row_logits(outs: Vec<TensorView>, vocab: usize) -> Result<TensorView> {
        let logits = first_view(outs, "assembled model forward")?;
        let rows = match logits.rank() {
            1 => {
                let flat = logits.to_contiguous()?;
                check_vocab(flat.numel_checked()?, vocab)?;
                return Ok(flat);
            }
            2 => logits.shape().dims()[0],
            rank => {
                return Err(FrameError::InvalidState(format!(
                    "assembled model: logits rank {} unsupported",
                    rank
                )))
            }
        };
        if rows == 0 {
            return Err(FrameError::InvalidState(
                "assembled model: empty logits sequence".into(),
            ));
        }
        let last = logits.slice(0, rows - 1, rows)?;
        let flat = last.to_contiguous()?;
        check_vocab(flat.numel_checked()?, vocab)?;
        flat.view(Shape::new(&[vocab]))
    }
}

fn check_vocab(elements: usize, vocab: usize) -> Result<()> {
    if elements != vocab {
        return Err(FrameError::shape_mismatch(&[elements], &[vocab]));
    }
    Ok(())
}

impl Model for AssembledModel {
    fn forward(&self, ids: &[u32], vocab_size: usize) -> Result<TensorView> {
        if ids.is_empty() {
            return Err(FrameError::InvalidState(
                "assembled model: empty ids".into(),
            ));
        }
        let ids_view = Self::ids_view(ids, &self.ctx.device())?;
        // 首前向装载期懒绑定：以首个批次视图选核、整树权重一次性驻卡（W-3 消费点）。
        // 绑定错误直接上抛——与无状态轨同源同桥，失败即该前向本就会失败；
        // 锁中毒按未绑定处理，回退无状态不阻塞解码；置位失败下轮重试绑定（幂等）。
        let needs_bind = self
            .resident_bound
            .lock()
            .map(|bound| !*bound)
            .unwrap_or(false);
        if needs_bind {
            self.root
                .bind_resident(&self.ctx, &self.runner, &ids_view)?;
            if let Ok(mut bound) = self.resident_bound.lock() {
                *bound = true;
            }
        }
        let outs = self.root.forward(&self.ctx, &self.runner, &[ids_view])?;
        Self::last_row_logits(outs, vocab_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;
    use crate::nn::{reference_bag, Embedding, LayerKind, LayerSpec, Linear, Sequential};
    use crate::prof::operator::AttrMap;
    use crate::prof::parameter::Parameter;
    use crate::weight::FormatKind;

    fn f32_view(dims: &[usize], elems: &[f32]) -> TensorView {
        let storage = Storage::from_host_f32(elems.to_vec(), DeviceId::cpu());
        TensorView::contiguous(storage, Shape::new(dims)).expect("view")
    }

    /// 无参叶子蓝图夹具：空权重袋即可装箱。
    fn leaf(kind: LayerKind, name: &str) -> LayerSpec {
        LayerSpec {
            kind,
            name: name.into(),
            inputs: 1,
            outputs: 1,
            attrs: AttrMap::default(),
            params: vec![],
            children: vec![],
            op_chain: vec![],
        }
    }

    crate::rstest!(assembled_model_forward_returns_last_row_vocab_logits, [] {
        // 最小序列树：embedding [V,D] → unembed linear [D,V]；两段 ids 整段前向，
        // 出口取末位序列行，物化为一维连续 vocab logits。数值不参与对账，只校验接缝形状。
        const V: usize = 4;
        const D: usize = 3;
        let embed = Embedding::new(
            "embed",
            Parameter::frozen("emb_w", f32_view(&[V, D], &[1.0; V * D])),
        )
        .expect("embed constructs");
        let unembed = Linear::new(
            "unembed",
            Parameter::frozen("lin_w", f32_view(&[D, V], &[0.0; D * V])),
            None,
        )
        .expect("unembed constructs");
        let mut root = Sequential::new("root");
        root.push(Box::new(embed));
        root.push(Box::new(unembed));

        let model = AssembledModel::host_reference(Box::new(root));
        let logits = model.forward(&[0, 2], V).expect("assembled forward");
        assert_eq!(logits.rank(), 1);
        assert_eq!(logits.numel_checked().expect("numel"), V);
        assert_eq!(logits.dtype(), DType::F32);
        assert!(logits.is_contiguous());
    });

    crate::rstest!(archive_assembles_single_top_level_leaf, [] {
        // 单顶层无参叶子蓝图 + 空权重袋：档案装配接缝经内置注册表装箱为参考轨模型。
        let archive = NnArchive {
            layers: vec![leaf(LayerKind::Softmax, "prob")],
            families: vec![],
        };
        let bag = WeightBag::new(FormatKind::Torch);
        AssembledModel::host_reference_archive(&archive, &bag)
            .expect("archive assembles single root");
    });

    crate::rstest!(archive_rejects_multiple_top_level_layers, [] {
        // 多顶层不在此臆造串联顺序；蓝图应内嵌 Sequential，装配层回明确错误。
        let archive = NnArchive {
            layers: vec![
                leaf(LayerKind::Gelu, "act"),
                leaf(LayerKind::Softmax, "prob"),
            ],
            families: vec![],
        };
        let bag = WeightBag::new(FormatKind::Torch);
        assert!(AssembledModel::host_reference_archive(&archive, &bag).is_err());
    });

    /// 计数 `bind_resident` 调用的探针层：包住真实子树，前向与属性委托，绑定计数上抛。
    struct BindProbe {
        inner: Box<dyn Layer>,
        calls: std::sync::Arc<std::sync::Mutex<usize>>,
    }

    impl crate::prof::module::Module for BindProbe {
        fn name(&self) -> &str {
            "probe"
        }
    }

    impl crate::nn::layer::Layer for BindProbe {
        fn kind(&self) -> LayerKind {
            LayerKind::Sequential
        }

        fn forward_one(
            &self,
            ctx: &dyn crate::api::ExecutionContext,
            registry: &dyn crate::api::KernelRunner,
            x: &TensorView,
        ) -> crate::std::error::Result<TensorView> {
            self.inner.forward_one(ctx, registry, x)
        }

        fn bind_resident(
            &self,
            ctx: &dyn crate::api::ExecutionContext,
            registry: &dyn crate::api::KernelRegistry,
            x: &TensorView,
        ) -> crate::std::error::Result<()> {
            *self.calls.lock().expect("probe lock") += 1;
            self.inner.bind_resident(ctx, registry, x)
        }
    }

    crate::rstest!(first_forward_binds_resident_once_and_rebind_entry_works, [] {
        // 首前向装载期懒绑定整树一次；重复前向不重绑；装载方显式 bind_resident 即 rebind。
        const V: usize = 4;
        const D: usize = 3;
        let embed = Embedding::new(
            "embed",
            Parameter::frozen("emb_w", f32_view(&[V, D], &[1.0; V * D])),
        )
        .expect("embed constructs");
        let unembed = Linear::new(
            "unembed",
            Parameter::frozen("lin_w", f32_view(&[D, V], &[0.0; D * V])),
            None,
        )
        .expect("unembed constructs");
        let mut root = Sequential::new("root");
        root.push(Box::new(embed));
        root.push(Box::new(unembed));
        let calls = std::sync::Arc::new(std::sync::Mutex::new(0usize));
        let probe = BindProbe {
            inner: Box::new(root),
            calls: calls.clone(),
        };

        let model = AssembledModel::host_reference(Box::new(probe));
        model.forward(&[0, 2], V).expect("first forward");
        assert_eq!(*calls.lock().expect("lock"), 1, "首前向懒绑定恰好一次");
        model.forward(&[0], V).expect("second forward");
        assert_eq!(*calls.lock().expect("lock"), 1, "重复前向不重绑");

        // 权重替换后装载方再次调用即 rebind（此处无权重替换，直接验证入口可重入）。
        let x = f32_view(&[D], &[1.0; D]);
        model.bind_resident(&x).expect("explicit rebind");
        assert_eq!(*calls.lock().expect("lock"), 2, "显式调用即 rebind");
    });

    crate::rstest!(shipped_archive_assembles_single_root, [] {
        // 随仓 `[model]` 栈超参 → `stack_spec` 生成整树 → 校验 → 填参考袋 → 参考轨装箱单根模型。
        let arch = load_shipped_model_arch()
            .expect("model loads")
            .expect("model section present");
        let spec = stack_spec(&arch);
        spec.validate().expect("stack spec valid");

        // 顶层族序：embedding / mamba_layer / final_norm / unembed。
        let root_kinds: Vec<_> = spec.children.iter().map(|c| c.kind.clone()).collect();
        assert_eq!(
            root_kinds,
            vec![
                LayerKind::Embedding,
                LayerKind::MambaLayer,
                LayerKind::RmsNorm,
                LayerKind::Linear
            ]
        );

        // 族登记仍回填默认 eps：rms_norm 族条目携带默认属性，条目同键优先、默认仅补缺。
        let archive = NnArchive::load().expect("shipped archive loads");
        let norm_family = archive.family(&LayerKind::RmsNorm).expect("rms_norm family");
        assert_eq!(norm_family.attrs.f32("eps"), Some(1e-5));

        let bag_archive = NnArchive {
            layers: vec![spec],
            families: vec![],
        };
        let bag = reference_bag(&bag_archive).expect("reference bag");
        AssembledModel::from_shipped_archive(&bag).expect("shipped archive assembles");
    });
}
