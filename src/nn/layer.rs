//! 层契约与装配注册表：擦除 [`Layer`] 承担组合 / 状态树，泛型 [`LayerCore`] 预留后端
//! 单态轨；[`LayerFactory`] + [`LayerRegistry`] 按蓝图族名派发，核心不写按具体层的
//! `match` 分支。
//!
//! 对标 [`Operator`](crate::api::Operator) 擦除契约与
//! [`FrameworkAdapter`](crate::device::framework::FrameworkAdapter) 工厂注册表范式。

use crate::api::{Edge, ExecutionContext, KernelRegistry, KernelRunner, Recorder};
use crate::nn::kind::LayerKind;
use crate::nn::spec::LayerSpec;
use crate::prof::module::Module;
use crate::prof::operator::AttrMap;
use crate::prof::parameter::ParameterSet;
use crate::std::error::{FrameError, Result};
use crate::std::scalar::Scalar;
use crate::tensor::{Backend, TensorView};
use std::collections::HashMap;
use std::sync::Arc;

/// 擦除态层契约：输入输出为视图句柄，经注册表选核；与 [`Module`] 参数树正交。
///
/// 注册表形参擦除为 `&dyn KernelRunner`（仅执行面），trait 对象可分派；装配边界不为每种
/// 后端 / 精度单态化。后端单态前向见 [`LayerCore`]，待设备侧落地后对接。
pub trait Layer: Module + Send + Sync + 'static {
    /// 层族标识（注册表 / 档案对账锚点）。
    fn kind(&self) -> LayerKind;

    /// 层属性表；无属性层返回 `None`。引用借用自层实例自身字段，不返回临时表。
    fn attrs(&self) -> Option<&AttrMap> {
        None
    }

    /// 多入多出前向；默认包装单入单出 [`Layer::forward_one`]，多 IO 层可覆写本方法。
    fn forward(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        inputs: &[TensorView],
    ) -> Result<Vec<TensorView>> {
        let Some(x) = inputs.first() else {
            return Err(FrameError::InvalidState(
                "layer forward: empty inputs".into(),
            ));
        };
        let y = self.forward_one(ctx, registry, x)?;
        Ok(vec![y])
    }

    /// 装载期把层内权重一次性上传常驻显存（推理轨专用，W-3 消费点）。
    ///
    /// 默认无操作；含权层（如 [`crate::nn::Linear`]）与容器层覆写。选核只看设备 / 精度 /
    /// 布局，`x` 为装载方提供的首个批次视图，不参与形状匹配。权重替换后须由装载方再次
    /// 调用本方法（rebind，ADR-W-002）：旧句柄随槽位替换释放，不回退按权重身份缓存。
    fn bind_resident(
        &self,
        _ctx: &dyn ExecutionContext,
        _registry: &dyn KernelRegistry,
        _x: &TensorView,
    ) -> Result<()> {
        Ok(())
    }

    /// 常驻前向句柄计数（装载取证口径）：`bind_resident` 后绑定于 `device` 的常驻
    /// 矩阵乘句柄数。含权层返回自身槽位占用（0 或 1），容器层递归求和；无 matmul
    /// 常驻的叶子默认 0。装载方以此对账「常驻是否覆盖整条 forward」。
    fn resident_ops(&self, _device: &crate::identity::DeviceId) -> usize {
        0
    }

    /// 单入单出前向；叶子层实现此方法即可。
    fn forward_one(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        x: &TensorView,
    ) -> Result<TensorView>;

    /// 常驻直连前向（推理轨）：单入单出。含权层在常驻槽上走驻留轨（输出留设备
    /// 缓冲），容器层逐子层直连并末层物化；不支持驻留的实现默认回退
    /// [`forward_one`](Self::forward_one) 主机轨。
    fn forward_resident(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        x: &TensorView,
    ) -> Result<TensorView> {
        self.forward_one(ctx, registry, x)
    }

    /// 把驻留轨输出物化为主机视图；默认原样返回（主机轨视图无需物化）。
    fn materialize(
        &self,
        _ctx: &dyn ExecutionContext,
        _registry: &dyn KernelRunner,
        v: &TensorView,
    ) -> Result<TensorView> {
        Ok(v.clone())
    }

    /// 训练轨可微前向：把参数叶子与算子节点经 [`Recorder`] 登记进反传磁带。
    ///
    /// 默认回退推理前向，输出边登记为常量占位（不反传）；可微叶子 / 容器覆写本方法，
    /// 把参数经 [`Recorder::record_leaf`] 挂叶子、算子经 [`Recorder::apply`] 挂反向节点。
    /// `input_edges` 与 `inputs` 一一对应；回退轨不读取入边，仅保留签名供覆写透传。
    fn forward_tracked(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        recorder: &mut dyn Recorder,
        inputs: &[TensorView],
        _input_edges: &[Edge],
    ) -> Result<(Vec<TensorView>, Vec<Edge>)> {
        let outs = self.forward(ctx, registry, inputs)?;
        let edges = outs.iter().map(|_| recorder.constant()).collect();
        Ok((outs, edges))
    }

    /// 单入单出训练轨前向；默认包装 [`forward_tracked`] 取首输出与其首槽边。
    fn forward_one_tracked(
        &self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        recorder: &mut dyn Recorder,
        x: &TensorView,
        x_edge: Edge,
    ) -> Result<(TensorView, Edge)> {
        let (outs, edges) = self.forward_tracked(
            ctx,
            registry,
            recorder,
            std::slice::from_ref(x),
            std::slice::from_ref(&x_edge),
        )?;
        let out = crate::tensor::first_view(outs, "layer tracked")?;
        let edge = edges
            .first()
            .copied()
            .unwrap_or_else(|| recorder.constant());
        Ok((out, edge))
    }
}

/// 容器层 [`Layer::bind_resident`] 递归公用体：把每个子层的权重一次性上传常驻显存
/// （W-3 消费点）。未覆写该方法的子层（无 matmul 权重的归一化 / 混频层）保持默认
/// 无操作；`x` 直通各子层（选核只看设备 / 精度 / 布局，形状不参与匹配）。
pub(crate) fn bind_children<'a>(
    children: impl IntoIterator<Item = &'a dyn Layer>,
    ctx: &dyn ExecutionContext,
    registry: &dyn KernelRegistry,
    x: &TensorView,
) -> Result<()> {
    for child in children {
        child.bind_resident(ctx, registry, x)?;
    }
    Ok(())
}

/// 容器层 [`Layer::resident_ops`] 递归公用体：子层常驻句柄数求和（装载取证口径）。
pub(crate) fn resident_ops_children<'a>(
    children: impl IntoIterator<Item = &'a dyn Layer>,
    device: &crate::identity::DeviceId,
) -> usize {
    children
        .into_iter()
        .map(|child| child.resident_ops(device))
        .sum()
}

/// 编译期单态层：绑定后端 `B` 与元素精度 `E`。
///
/// 泛型核心不进 `dyn Layer` vtable；注册到擦除契约前由装配桥把 `B::Tensor<E>` 转成
/// [`TensorView`]（沿用 [`KernelOp`](crate::prof::operator::KernelOp) ↔
/// [`crate::api::Operator`] 分工）。
///
/// **P2 预留轨**：当前后端内核未落地，本 trait 无内置实现、无生产调用方；v1 生产代码
/// 不得引用 `LayerCore`，待后端单态计算轨落地后再由装配桥对接。保留本定义作为契约锚点。
pub trait LayerCore<B: Backend, E: Scalar>: Send + Sync + 'static {
    /// 单态前向：输入输出都是后端关联张量。
    fn forward_core(&self, backend: &B, inputs: &[B::Tensor<E>]) -> Result<Vec<B::Tensor<E>>>;
}

/// 层工厂契约：按蓝图 + 已解析参数 + 已装配子层构造实例。
pub trait LayerFactory: Send + Sync + 'static {
    /// 工厂负责的层族（注册表键）。
    fn kind(&self) -> LayerKind;

    /// 按蓝图构造；参数由装配层按 [`ParamSpec`](crate::nn::spec::ParamSpec) 从权重包
    /// 解析后传入，工厂只做一致性对账，不重复做权重查找。
    fn build(
        &self,
        spec: &LayerSpec,
        params: &ParameterSet,
        children: Vec<Box<dyn Layer>>,
    ) -> Result<Box<dyn Layer>>;
}

/// 族 → 工厂注册表；新增层经 [`LayerRegistry::register`] 进入，解析路径无按层 `match`。
#[derive(Default)]
pub struct LayerRegistry {
    factories: HashMap<LayerKind, Arc<dyn LayerFactory>>,
}

impl LayerRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// 登记一个工厂；同族重复登记后写覆盖（档案装配口径）。
    pub fn register(&mut self, factory: Arc<dyn LayerFactory>) {
        self.factories.insert(factory.kind(), factory);
    }

    /// 按族取工厂；未注册返回 `None`（装配层回带层名 / 蓝图路径，不静默构造空层）。
    pub fn resolve(&self, kind: &LayerKind) -> Option<&Arc<dyn LayerFactory>> {
        self.factories.get(kind)
    }

    pub fn contains(&self, kind: &LayerKind) -> bool {
        self.factories.contains_key(kind)
    }

    /// 按族剔除工厂：档案 `enabled = false` 的族不参与装配解析；缺失工厂由装配层回错，
    /// 不静默构造空层。
    pub fn disable(&mut self, kind: &LayerKind) {
        self.factories.remove(kind);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prof::parameter::ParameterSet;
    use crate::test::{fixture_cpu_ctx, fixture_f32, fixture_reference_registry};

    /// 恒等桩层：验证擦除契约的默认 forward 包装与对象边界。
    struct StubLayer {
        name: String,
    }

    impl StubLayer {
        fn new(name: &str) -> Self {
            Self {
                name: name.to_owned(),
            }
        }
    }

    impl Module for StubLayer {
        fn name(&self) -> &str {
            &self.name
        }
    }

    impl Layer for StubLayer {
        fn kind(&self) -> LayerKind {
            LayerKind::Custom(self.name.clone().into_boxed_str())
        }

        fn forward_one(
            &self,
            _ctx: &dyn ExecutionContext,
            _registry: &dyn KernelRunner,
            x: &TensorView,
        ) -> Result<TensorView> {
            Ok(x.clone())
        }
    }

    /// 桩工厂：登记族标识，构造恒等桩层。
    struct StubFactory {
        kind: LayerKind,
    }

    impl LayerFactory for StubFactory {
        fn kind(&self) -> LayerKind {
            self.kind.clone()
        }

        fn build(
            &self,
            spec: &LayerSpec,
            _params: &ParameterSet,
            _children: Vec<Box<dyn Layer>>,
        ) -> Result<Box<dyn Layer>> {
            Ok(Box::new(StubLayer::new(spec.name.as_str())))
        }
    }

    crate::rstest!(registry_resolve_missing_and_registered, [] {
        let mut registry = LayerRegistry::new();
        let kind = LayerKind::Linear;
        assert!(!registry.contains(&kind));
        assert!(registry.resolve(&kind).is_none());

        registry.register(Arc::new(StubFactory { kind: kind.clone() }));
        assert!(registry.contains(&kind));
        assert!(registry.resolve(&kind).is_some());
    });

    crate::rstest!(registry_register_same_kind_overwrites, [] {
        let mut registry = LayerRegistry::new();
        let kind = LayerKind::Gelu;
        registry.register(Arc::new(StubFactory { kind: kind.clone() }));
        // 同族二次登记后写覆盖：注册表仍只持有一条，解析不报错。
        registry.register(Arc::new(StubFactory { kind: kind.clone() }));
        assert_eq!(registry.resolve(&kind).expect("factory").kind(), kind);
    });

    crate::rstest!(layer_forward_rejects_empty_inputs, [] {
        let layer = StubLayer::new("stub");
        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();
        assert!(layer.forward(&ctx, &registry, &[]).is_err());
    });

    crate::rstest!(layer_forward_wraps_single_input_output, [] {
        let layer = StubLayer::new("stub");
        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();
        let input = fixture_f32(&[2], &[1.0, 2.0]);
        let outputs = layer
            .forward(&ctx, &registry, std::slice::from_ref(&input))
            .expect("wrapped forward");
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].shape(), input.shape());
    });
}
