//! 调度层：按 `Device / DType / Layout / OpKind` 选择具体内核。
//!
//! 参照 Burn 的 Tensor → Bridge → Dispatch → Backend 路径与 Burn-Compute 的
//! autotuning 思路：同一算子可登记多个候选内核，按代价模型择优；
//! 未命中精确键时退回算子族回退实现。

use crate::config::{KernelStrategy, OperatorConfig, OperatorSetConfig};
use crate::device::framework::Capability;
use crate::device::DeviceId;
use crate::dtype::DType;
use crate::exec::{ExecutableKernel, ExecutionContext};
use crate::pipeline::context::Context;
use crate::prof::operator::{Adjoint, OpDef, OpKind};
use crate::std::error::{FrameError, Result};
use crate::std::shape::MemoryLayout;
use crate::tensor::TensorView;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// 可执行算子契约（擦除态）：输入输出均为视图句柄，在给定执行上下文中运行。
///
/// 单态编译期核心见 [`crate::prof::operator::KernelOp`]；本 trait 面向 dyn 注册表，
/// 由装配桥在后端 / 精度边界把 `B::Tensor<E>` 转成 [`TensorView`]。
pub trait Operator: Send + Sync {
    fn def(&self) -> &OpDef;

    fn kind(&self) -> OpKind {
        self.def().kind.clone()
    }

    /// 算子唯一名（默认取定义名；自定义算子与配置名对齐）。
    fn op_name(&self) -> String {
        self.def().name.clone()
    }

    /// 在给定上下文中执行；输入输出均为视图句柄，上下文走中立 [`ExecutionContext`] 接口。
    fn forward(&self, ctx: &dyn ExecutionContext, inputs: &[TensorView])
        -> Result<Vec<TensorView>>;

    /// 可选反向钩子：返回本算子的局部 adjoint；纯推理 / 无反传需求的算子默认 `None`。
    ///
    /// 挂载后反向图可按算子族取回同一算子的梯度规则，前向与反向通过本契约关联，
    /// 不再各自维护一套独立算子表。
    fn adjoint(&self) -> Option<Box<dyn Adjoint>> {
        None
    }
}

/// 选核键：算子族 + 设备 + 精度 + 布局。形状维度进入代价估算，不进键。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OpKey {
    pub kind: OpKind,
    pub device: DeviceId,
    pub dtype: DType,
    pub layout: MemoryLayout,
}

/// 族路径候选：`(有序精确键候选, 族回退)`。
type KindCandidates = (Vec<Arc<dyn Kernel>>, Option<Arc<dyn Kernel>>);

/// 按名选核查询态：设备 / 精度 / 布局 / 能力画像 / 回退链访问集。
struct NameQuery<'a> {
    device: DeviceId,
    dtype: DType,
    layout: MemoryLayout,
    capability: Option<&'a Capability>,
    visited: &'a mut HashSet<String>,
}

/// 内核：算子 + 策略档位 + 可选代价评估。
pub trait Kernel: Operator + Send + Sync {
    fn key(&self) -> OpKey;

    /// 内核实现策略档位；选核按配置偏好链排序，缺省为参考实现。
    fn strategy(&self) -> KernelStrategy {
        KernelStrategy::Reference
    }

    /// 相对代价（越低越优）；默认返回 0，由注册顺序决定。
    fn autotune_cost(&self, _inputs: &[TensorView]) -> f64 {
        0.0
    }
}

/// 泛型桥：擦除算子契约天然满足中立内核句柄契约；图编译产物可直接持有 `dyn ExecutableKernel`，
/// 无需为每种内核再写一遍前向转发。
impl<K: Operator + ?Sized> ExecutableKernel for K {
    fn forward(
        &self,
        ctx: &dyn ExecutionContext,
        inputs: &[TensorView],
    ) -> Result<Vec<TensorView>> {
        Operator::forward(self, ctx, inputs)
    }
}

/// 选核 / 执行抽象契约：上层（`nn` / `pipeline` / `graph`）只面向本 trait，
/// 不依赖具体注册表结构、设备内核或厂商框架。
///
/// 注册装配（`register` / `bind_named` / `register_config`）留在具体 [`Dispatcher`]；
/// 本 trait 只下沉查询与执行面。新增后端或量化变体时，上层模块签名与代码不变，
/// 新内核实现 [`Kernel`](Self::Kernel) 后注册进任意注册表即可被本契约选中。
pub trait KernelRegistry: Send + Sync {
    /// 按算子族选核：精确键候选按策略链 / 代价排序，未命中退回族回退实现。
    fn select(
        &self,
        kind: OpKind,
        device: DeviceId,
        dtype: DType,
        layout: MemoryLayout,
        inputs: &[TensorView],
    ) -> Result<Arc<dyn Kernel>>;

    /// 按算子名选核：应用配置偏好与资格谓词，沿回退链逐级降级。
    fn select_name(
        &self,
        name: &str,
        device: DeviceId,
        dtype: DType,
        layout: MemoryLayout,
        inputs: &[TensorView],
    ) -> Result<Arc<dyn Kernel>>;

    /// 便捷执行：按算子族选核后立即 forward，候选依次顺延，首个成功即返回。
    fn run(
        &self,
        kind: OpKind,
        ctx: &Context,
        inputs: &[TensorView],
        layout: MemoryLayout,
    ) -> Result<Vec<TensorView>>;

    /// 便捷执行：按算子名选核后立即 forward；同算子无合格候选时走兜底选核。
    fn run_named(
        &self,
        name: &str,
        ctx: &Context,
        inputs: &[TensorView],
        layout: MemoryLayout,
    ) -> Result<Vec<TensorView>>;

    /// 读取算子配置（签名 / 偏好 / 容差 / 回退链）；未登记返回 `None`。
    fn config(&self, name: &str) -> Option<&OperatorConfig>;
}

/// 内核注册表 + 选择器。
///
/// 双轨注册：
/// - 内置算子走 `OpKey` 精确键 + 族回退；
/// - 配置声明的算子走按名注册表（`named`），并可挂配置偏好与回退链。
#[derive(Clone, Default)]
pub struct Dispatcher {
    exact: HashMap<OpKey, Vec<Arc<dyn Kernel>>>,
    fallback: HashMap<OpKind, Arc<dyn Kernel>>,
    named: HashMap<String, Vec<Arc<dyn Kernel>>>,
    named_fallback: HashMap<String, Arc<dyn Kernel>>,
    op_configs: HashMap<String, OperatorConfig>,
}

impl Dispatcher {
    pub fn new() -> Self {
        Self::default()
    }

    /// 从运行画像批量装入算子配置（签名 / 偏好 / 回退）；内核仍按名另行绑定。
    pub fn from_profile(profile: &crate::config::ProfileConfig) -> Self {
        let mut dispatcher = Self::new();
        dispatcher.register_configs(&profile.operators);
        dispatcher
    }

    pub fn register(&mut self, kernel: Arc<dyn Kernel>) {
        let name = kernel.op_name();
        let key = kernel.key();
        self.exact.entry(key).or_default().push(kernel.clone());
        self.bind_named(name, kernel);
    }

    pub fn register_fallback(&mut self, kind: OpKind, kernel: Arc<dyn Kernel>) {
        self.fallback.insert(kind, kernel);
    }

    /// 登记算子配置（签名/偏好/回退），不绑定内核。
    pub fn register_config(&mut self, config: OperatorConfig) {
        self.op_configs.insert(config.name.clone(), config);
    }

    /// 批量灌入画像算子清单；内核仍按名另行绑定，配置只承载签名/偏好/回退。
    pub fn register_configs(&mut self, configs: &OperatorSetConfig) {
        for config in &configs.ops {
            self.register_config(config.clone());
        }
    }

    /// 把内核绑到算子名上（自定义算子的注册入口）。
    pub fn bind_named(&mut self, name: String, kernel: Arc<dyn Kernel>) {
        self.named.entry(name).or_default().push(kernel);
    }

    /// 按名登记回退内核。
    pub fn bind_named_fallback(&mut self, name: String, kernel: Arc<dyn Kernel>) {
        self.named_fallback.insert(name, kernel);
    }

    pub fn config(&self, name: &str) -> Option<&OperatorConfig> {
        self.op_configs.get(name)
    }

    /// 为本次输入选择内核：精确键候选里按代价排序；无候选时退回族回退。
    pub fn select(
        &self,
        kind: OpKind,
        device: DeviceId,
        dtype: DType,
        layout: MemoryLayout,
        inputs: &[TensorView],
    ) -> Result<Arc<dyn Kernel>> {
        let device_label = device.to_string();
        let (exact, fallback) = self.kind_candidates(kind.clone(), device, dtype, layout, inputs);
        if let Some(best) = exact.into_iter().next() {
            return Ok(best);
        }
        fallback.ok_or_else(|| FrameError::Dispatch {
            op: format!("{kind:?}"),
            device: device_label,
            reason: "no kernel registered".into(),
        })
    }

    /// 解析族路径候选：`(有序精确键候选, 族回退)`；选核与执行共用同一候选解析。
    fn kind_candidates(
        &self,
        kind: OpKind,
        device: DeviceId,
        dtype: DType,
        layout: MemoryLayout,
        inputs: &[TensorView],
    ) -> KindCandidates {
        let key = OpKey {
            kind: kind.clone(),
            device,
            dtype,
            layout,
        };
        let chain = [KernelStrategy::Reference];
        let exact = self
            .exact
            .get(&key)
            .map(|candidates| ordered(candidates, inputs, &chain))
            .unwrap_or_default();
        let fallback = self.fallback.get(&kind).cloned();
        (exact, fallback)
    }

    /// 按算子名选核：先应用配置偏好（设备 / 精度 / 布局 / 策略链），再在候选里按
    /// 策略档位、代价排序；未命中则走按名回退内核，最后沿配置 `fallback` 链逐级降级。
    pub fn select_name(
        &self,
        name: &str,
        device: DeviceId,
        dtype: DType,
        layout: MemoryLayout,
        inputs: &[TensorView],
    ) -> Result<Arc<dyn Kernel>> {
        let mut visited = HashSet::new();
        let mut query = NameQuery {
            device,
            dtype,
            layout,
            capability: None,
            visited: &mut visited,
        };
        self.resolve_name(name, inputs, &mut query)
    }

    /// 配置偏好覆盖：声明了设备 / 精度 / 布局则采用配置值，否则回退运行时入参。
    fn resolve_prefs(
        cfg: Option<&OperatorConfig>,
        device: DeviceId,
        dtype: DType,
        layout: MemoryLayout,
    ) -> (DeviceId, DType, MemoryLayout) {
        let device = cfg.and_then(|c| c.device.clone()).unwrap_or(device);
        let dtype = cfg.and_then(|c| c.dtype).unwrap_or(dtype);
        let layout = cfg.and_then(|c| c.layout).unwrap_or(layout);
        (device, dtype, layout)
    }

    /// 解析按名路径前置态：启用校验 + 配置偏好覆盖；返回解析后的设备 / 精度 / 布局与配置。
    fn prepare_name(
        &self,
        name: &str,
        device: DeviceId,
        dtype: DType,
        layout: MemoryLayout,
    ) -> Result<(DeviceId, DType, MemoryLayout, Option<&OperatorConfig>)> {
        let cfg = self.op_configs.get(name);
        if cfg.is_some_and(|c| !c.enabled) {
            return Err(FrameError::Dispatch {
                op: name.to_string(),
                device: device.to_string(),
                reason: "operator disabled by config".into(),
            });
        }
        let (device, dtype, layout) = Self::resolve_prefs(cfg, device, dtype, layout);
        Ok((device, dtype, layout, cfg))
    }

    fn resolve_name(
        &self,
        name: &str,
        inputs: &[TensorView],
        q: &mut NameQuery,
    ) -> Result<Arc<dyn Kernel>> {
        let (device, dtype, layout, cfg) =
            self.prepare_name(name, q.device.clone(), q.dtype, q.layout)?;
        q.device = device;
        q.dtype = dtype;
        q.layout = layout;
        let shape = inputs.first().map(|t| t.shape().dims()).unwrap_or(&[]);
        let (eligible, chain) = self.eligible_named(name, dtype, layout, shape, q.capability);

        if let Some(best) = ordered(&eligible, inputs, &chain).into_iter().next() {
            return Ok(best);
        }
        if let Some(fallback) = self.named_fallback.get(name) {
            return Ok(fallback.clone());
        }
        if let Some(next) = cfg.and_then(|c| c.fallback.first().cloned()) {
            if q.visited.insert(name.to_string()) {
                return self.resolve_name(&next, inputs, q);
            }
        }
        let reason = cfg
            .map(|c| c.eligibility())
            .and_then(|e| e.explain(dtype, layout, shape, q.capability))
            .map(|dim| format!("no eligible kernel: unsupported {dim}"))
            .unwrap_or_else(|| "no kernel registered".into());
        Err(FrameError::Dispatch {
            op: name.to_string(),
            device: q.device.to_string(),
            reason,
        })
    }

    /// 便捷执行：按名选核后立即 forward；同算子合格候选依次顺延，首个成功即返回。
    pub fn run_named(
        &self,
        name: &str,
        ctx: &Context,
        inputs: &[TensorView],
        layout: MemoryLayout,
    ) -> Result<Vec<TensorView>> {
        let capability = ctx.capability();
        let (device, dtype, layout, _) =
            self.prepare_name(name, ctx.device(), input_dtype(inputs), layout)?;
        let shape = inputs.first().map(|t| t.shape().dims()).unwrap_or(&[]);
        let (eligible, chain) =
            self.eligible_named(name, dtype, layout, shape, capability.as_ref());
        if !eligible.is_empty() {
            return Self::run_any(&ordered(&eligible, inputs, &chain), ctx, inputs);
        }
        // 同算子无合格候选：走兜底选核（按名回退 + 算子名回退链）后执行。
        let mut visited = HashSet::new();
        let mut query = NameQuery {
            device,
            dtype,
            layout,
            capability: capability.as_ref(),
            visited: &mut visited,
        };
        let kernel = self.resolve_name(name, inputs, &mut query)?;
        kernel.forward(ctx, inputs)
    }

    /// 便捷执行：选核后立即 forward；精确键候选依次顺延，首个成功即返回。
    pub fn run(
        &self,
        kind: OpKind,
        ctx: &Context,
        inputs: &[TensorView],
        layout: MemoryLayout,
    ) -> Result<Vec<TensorView>> {
        let dtype = input_dtype(inputs);
        let (exact, fallback) =
            self.kind_candidates(kind.clone(), ctx.device(), dtype, layout, inputs);
        if !exact.is_empty() {
            return Self::run_any(&exact, ctx, inputs);
        }
        let kernel = fallback.ok_or_else(|| FrameError::Dispatch {
            op: format!("{kind:?}"),
            device: ctx.device().to_string(),
            reason: "no kernel registered".into(),
        })?;
        kernel.forward(ctx, inputs)
    }

    /// 取某算子名的合格候选与策略链；未过资格谓词的候选被过滤。
    fn eligible_named(
        &self,
        name: &str,
        dtype: DType,
        layout: MemoryLayout,
        shape: &[usize],
        capability: Option<&Capability>,
    ) -> (Vec<Arc<dyn Kernel>>, Vec<KernelStrategy>) {
        let cfg = self.op_configs.get(name);
        let chain = cfg
            .map(|c| c.policy.strategy_chain().to_vec())
            .unwrap_or_else(|| vec![KernelStrategy::Reference]);
        let eligibility = cfg.map(|c| c.eligibility());
        let eligible = self
            .named
            .get(name)
            .map(|candidates| {
                candidates
                    .iter()
                    .filter(|_| {
                        eligibility
                            .as_ref()
                            .is_none_or(|e| e.matches(dtype, layout, shape, capability))
                    })
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        (eligible, chain)
    }

    /// 依次尝试候选内核：首个成功即返回；全部执行失败时返回末一个错误。
    fn run_any(
        kernels: &[Arc<dyn Kernel>],
        ctx: &Context,
        inputs: &[TensorView],
    ) -> Result<Vec<TensorView>> {
        let mut last: Option<FrameError> = None;
        for kernel in kernels {
            match kernel.forward(ctx, inputs) {
                Ok(outs) => return Ok(outs),
                Err(err) => last = Some(err),
            }
        }
        Err(last.unwrap_or_else(|| FrameError::Dispatch {
            op: "kernel".into(),
            device: ctx.device().to_string(),
            reason: "all candidates failed".into(),
        }))
    }
}

impl KernelRegistry for Dispatcher {
    fn select(
        &self,
        kind: OpKind,
        device: DeviceId,
        dtype: DType,
        layout: MemoryLayout,
        inputs: &[TensorView],
    ) -> Result<Arc<dyn Kernel>> {
        Self::select(self, kind, device, dtype, layout, inputs)
    }

    fn select_name(
        &self,
        name: &str,
        device: DeviceId,
        dtype: DType,
        layout: MemoryLayout,
        inputs: &[TensorView],
    ) -> Result<Arc<dyn Kernel>> {
        Self::select_name(self, name, device, dtype, layout, inputs)
    }

    fn run(
        &self,
        kind: OpKind,
        ctx: &Context,
        inputs: &[TensorView],
        layout: MemoryLayout,
    ) -> Result<Vec<TensorView>> {
        Self::run(self, kind, ctx, inputs, layout)
    }

    fn run_named(
        &self,
        name: &str,
        ctx: &Context,
        inputs: &[TensorView],
        layout: MemoryLayout,
    ) -> Result<Vec<TensorView>> {
        Self::run_named(self, name, ctx, inputs, layout)
    }

    fn config(&self, name: &str) -> Option<&OperatorConfig> {
        Self::config(self, name)
    }
}

/// 候选按策略链位次、再按相对代价升序排列；位次未列入链的排到最后。
fn ordered(
    candidates: &[Arc<dyn Kernel>],
    inputs: &[TensorView],
    chain: &[KernelStrategy],
) -> Vec<Arc<dyn Kernel>> {
    let mut ordered = candidates.to_vec();
    ordered.sort_by(|a, b| {
        let rank_a = strategy_rank(a.strategy(), chain);
        let rank_b = strategy_rank(b.strategy(), chain);
        rank_a.cmp(&rank_b).then_with(|| {
            a.autotune_cost(inputs)
                .partial_cmp(&b.autotune_cost(inputs))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    });
    ordered
}

/// 输入精度取值；空输入按 F32 兜底。
fn input_dtype(inputs: &[TensorView]) -> DType {
    inputs.first().map(TensorView::dtype).unwrap_or(DType::F32)
}

/// 策略在偏好链中的位次；未列入链的档位排到最后。
fn strategy_rank(strategy: KernelStrategy, chain: &[KernelStrategy]) -> usize {
    chain
        .iter()
        .position(|&candidate| candidate == strategy)
        .unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::framework::{CapabilityFlag, Framework};
    use crate::prof::operator::OpDef;

    struct StubKernel {
        def: OpDef,
        key: OpKey,
    }

    impl Operator for StubKernel {
        fn def(&self) -> &OpDef {
            &self.def
        }
        fn forward(
            &self,
            _ctx: &dyn ExecutionContext,
            _inputs: &[TensorView],
        ) -> Result<Vec<TensorView>> {
            Ok(Vec::new())
        }
    }

    impl Kernel for StubKernel {
        fn key(&self) -> OpKey {
            self.key.clone()
        }
    }

    struct FlakyKernel {
        def: OpDef,
        key: OpKey,
        fail: bool,
    }

    impl Operator for FlakyKernel {
        fn def(&self) -> &OpDef {
            &self.def
        }
        fn forward(
            &self,
            _ctx: &dyn ExecutionContext,
            _inputs: &[TensorView],
        ) -> Result<Vec<TensorView>> {
            if self.fail {
                Err(FrameError::Dispatch {
                    op: self.def.name.clone(),
                    device: DeviceId::cpu().to_string(),
                    reason: "stub failure".into(),
                })
            } else {
                Ok(Vec::new())
            }
        }
    }

    impl Kernel for FlakyKernel {
        fn key(&self) -> OpKey {
            self.key.clone()
        }
    }

    fn stub_config(name: &str, fallback: Vec<String>, enabled: bool) -> OperatorConfig {
        OperatorConfig {
            name: name.into(),
            fallback,
            enabled,
            ..Default::default()
        }
    }

    crate::rstest!(config_driven_custom_op, [] {
        let mut dispatcher = Dispatcher::new();

        // ① 配置层声明自定义算子（签名 / 偏好 / 回退链），不写内核链代码。
        dispatcher.register_config(stub_config(
            "moe_route_v2",
            vec!["route_topk".into()],
            true,
        ));

        // ② 内核按名绑定到注册表。
        let def = OpDef::new(OpKind::Custom("moe_route_v2".into()), "moe_route_v2");
        let key = OpKey {
            kind: OpKind::Custom("moe_route_v2".into()),
            device: DeviceId::cpu(),
            dtype: DType::F32,
            layout: MemoryLayout::RowMajor,
        };
        let kernel = Arc::new(StubKernel { def, key });
        dispatcher.bind_named("moe_route_v2".into(), kernel);

        // ③ 按名选核命中已绑内核。
        let selected = dispatcher
            .select_name(
                "moe_route_v2",
                DeviceId::cpu(),
                DType::F32,
                MemoryLayout::RowMajor,
                &[],
            )
            .unwrap();
        assert_eq!(selected.op_name(), "moe_route_v2");
        assert!(dispatcher.config("moe_route_v2").unwrap().enabled);
    });

    crate::rstest!(operator_set_bulk_registered, [] {
        let mut dispatcher = Dispatcher::new();
        let set = crate::config::OperatorSetConfig {
            ops: vec![
                stub_config("moe_route_v2", vec!["route_topk".into()], true),
                stub_config("ghost", Vec::new(), false),
            ],
        };
        dispatcher.register_configs(&set);
        assert!(dispatcher.config("moe_route_v2").unwrap().enabled);
        assert!(!dispatcher.config("ghost").unwrap().enabled);
    });

    crate::rstest!(dispatcher_loaded_from_profile, [] {
        let profile =
            crate::config::ProfileConfig::load_shipped().expect("archives load and validate");
        let dispatcher = Dispatcher::from_profile(&profile);
        assert!(dispatcher.config("matmul").expect("matmul registered").enabled);
        assert!(dispatcher.config("route_topk").is_some());
        assert!(dispatcher.config("broadcast").is_some());
    });

    crate::rstest!(disabled_op_rejected, [] {
        let mut dispatcher = Dispatcher::new();
        dispatcher.register_config(stub_config("ghost", Vec::new(), false));
        let result = dispatcher.select_name(
            "ghost",
            DeviceId::cpu(),
            DType::F32,
            MemoryLayout::RowMajor,
            &[],
        );
        assert!(result.is_err());
    });

    crate::rstest!(ineligible_dtype_reports_constraint, [] {
        let mut dispatcher = Dispatcher::new();
        let mut cfg = stub_config("row_add", Vec::new(), true);
        cfg.dtypes = vec![DType::F32];
        dispatcher.register_config(cfg);

        let def = OpDef::new(OpKind::Custom("row_add".into()), "row_add");
        let key = OpKey {
            kind: OpKind::Custom("row_add".into()),
            device: DeviceId::cpu(),
            dtype: DType::F32,
            layout: MemoryLayout::RowMajor,
        };
        dispatcher.bind_named("row_add".into(), Arc::new(StubKernel { def, key }));

        let result = dispatcher.select_name(
            "row_add",
            DeviceId::cpu(),
            DType::F16,
            MemoryLayout::RowMajor,
            &[],
        );
        let err = match result {
            Err(e) => e,
            Ok(_) => panic!("expected dispatch error for f16 outside eligibility"),
        };
        match err {
            FrameError::Dispatch { reason, .. } => {
                assert!(reason.contains("dtype"), "reason: {reason}");
            }
            other => panic!("expected dispatch error, got {other:?}"),
        }
    });

    crate::rstest!(run_named_redispatches_on_first_failure, [] {
        let mut dispatcher = Dispatcher::new();
        dispatcher.register_config(stub_config("flaky_add", Vec::new(), true));

        let def = OpDef::new(OpKind::Custom("flaky_add".into()), "flaky_add");
        let key = OpKey {
            kind: OpKind::Custom("flaky_add".into()),
            device: DeviceId::cpu(),
            dtype: DType::F32,
            layout: MemoryLayout::RowMajor,
        };
        let first = Arc::new(FlakyKernel {
            def: def.clone(),
            key: key.clone(),
            fail: true,
        });
        let second = Arc::new(FlakyKernel { def, key, fail: false });
        dispatcher.bind_named("flaky_add".into(), first);
        dispatcher.bind_named("flaky_add".into(), second);

        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let outs = dispatcher
            .run_named("flaky_add", &ctx, &[], MemoryLayout::RowMajor)
            .expect("second candidate succeeds after first fails");
        assert!(outs.is_empty());
    });

    crate::rstest!(run_named_all_failing_returns_error, [] {
        let mut dispatcher = Dispatcher::new();
        dispatcher.register_config(stub_config("always_fail", Vec::new(), true));

        let def = OpDef::new(OpKind::Custom("always_fail".into()), "always_fail");
        let key = OpKey {
            kind: OpKind::Custom("always_fail".into()),
            device: DeviceId::cpu(),
            dtype: DType::F32,
            layout: MemoryLayout::RowMajor,
        };
        let a = Arc::new(FlakyKernel {
            def: def.clone(),
            key: key.clone(),
            fail: true,
        });
        let b = Arc::new(FlakyKernel { def, key, fail: true });
        dispatcher.bind_named("always_fail".into(), a);
        dispatcher.bind_named("always_fail".into(), b);

        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let result = dispatcher.run_named("always_fail", &ctx, &[], MemoryLayout::RowMajor);
        match result {
            Err(FrameError::Dispatch { reason, .. }) => {
                assert!(reason.contains("stub failure"), "reason: {reason}");
            }
            Ok(_) => panic!("expected dispatch error when all candidates fail"),
            other => panic!("expected dispatch error, got {other:?}"),
        }
    });

    crate::rstest!(run_named_filters_missing_capability, [] {
        let mut cfg = stub_config("tc_matmul", Vec::new(), true);
        cfg.requires = vec![CapabilityFlag::TensorCore];
        let mut dispatcher = Dispatcher::new();
        dispatcher.register_config(cfg);

        let def = OpDef::new(OpKind::Custom("tc_matmul".into()), "tc_matmul");
        let key = OpKey {
            kind: OpKind::Custom("tc_matmul".into()),
            device: DeviceId::cpu(),
            dtype: DType::F32,
            layout: MemoryLayout::RowMajor,
        };
        dispatcher.bind_named("tc_matmul".into(), Arc::new(StubKernel { def, key }));

        // 主机参考上下文无能力画像；声明需要 tensor_core 的候选被资格谓词拒掉。
        let ctx = Context::new(DeviceId::cpu(), Framework::native());
        let result = dispatcher.run_named("tc_matmul", &ctx, &[], MemoryLayout::RowMajor);
        match result {
            Err(FrameError::Dispatch { reason, .. }) => {
                assert!(reason.contains("capability"), "reason: {reason}");
            }
            Ok(_) => panic!("expected dispatch error without tensor_core capability"),
            other => panic!("expected dispatch error, got {other:?}"),
        }
    });
}
