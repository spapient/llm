//! 注册表装配：`Dispatcher` 双轨登记（精确键 + 族回退 / 按名 + 按名回退），
//! 候选资格过滤、策略链位次与 autotune 代价排序，执行路径失败依次顺延（redispatch）。

use crate::api::{ExecutionContext, Kernel, KernelRunner, KernelSelector, OpKey};
use crate::capability::Capability;
use crate::dtype::DType;
use crate::identity::DeviceId;
use crate::prof::operator::{OpKind, OpLabel};
use crate::profile::{OperatorConfig, OperatorSetConfig};
use crate::shape::MemoryLayout;
use crate::std::error::{FrameError, Result};
use crate::strategy::KernelStrategy;
use crate::tensor::TensorView;
use std::borrow::Borrow;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::sync::Arc;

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

/// 候选表：列表键 `K` 下累积有序候选队列，回退键 `F` 下挂单内核回退。
///
/// 两条注册轨（族路径 / 按名路径）键类型不同，但“候选队列 + 回退”结构同构，
/// 泛型化后字段与存取助手只写一份，避免双轨 HashMap 重复样板。
#[derive(Clone)]
struct CandidateTable<K: Eq + Hash + Clone, F: Eq + Hash + Clone> {
    lists: HashMap<K, Vec<Arc<dyn Kernel>>>,
    fallback: HashMap<F, Arc<dyn Kernel>>,
}

impl<K: Eq + Hash + Clone, F: Eq + Hash + Clone> Default for CandidateTable<K, F> {
    fn default() -> Self {
        Self {
            lists: HashMap::new(),
            fallback: HashMap::new(),
        }
    }
}

impl<K: Eq + Hash + Clone, F: Eq + Hash + Clone> CandidateTable<K, F> {
    /// 向列表键追加一个候选内核。
    fn push(&mut self, key: K, kernel: Arc<dyn Kernel>) {
        self.lists.entry(key).or_default().push(kernel);
    }

    /// 登记回退键对应的兜底内核。
    fn insert_fallback(&mut self, fkey: F, kernel: Arc<dyn Kernel>) {
        self.fallback.insert(fkey, kernel);
    }

    /// 取列表键下的候选队列；查询键可借用（`&str` 查 `String` 键）。
    fn list<Q>(&self, key: &Q) -> Option<&Vec<Arc<dyn Kernel>>>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.lists.get(key)
    }

    /// 取回退键对应的兜底内核；查询键可借用。
    fn fallback<Q>(&self, fkey: &Q) -> Option<&Arc<dyn Kernel>>
    where
        F: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.fallback.get(fkey)
    }
}

/// 内核注册表 + 选择器。
///
/// 双轨注册：
/// - 内置算子走 `OpKey` 精确键 + 族回退；
/// - 配置声明的算子走按名注册表（`named`），并可挂配置偏好与回退链。
#[derive(Clone, Default)]
pub struct Dispatcher {
    exact: CandidateTable<OpKey, OpKind>,
    named: CandidateTable<String, String>,
    op_configs: HashMap<String, OperatorConfig>,
    /// 族 → 配置名索引：族路径反查配置走哈希，不再全表线性扫描。
    kind_index: HashMap<OpKind, String>,
}

impl Dispatcher {
    pub fn new() -> Self {
        Self::default()
    }

    /// 从运行画像批量装入算子配置（签名 / 偏好 / 回退）；内核仍按名另行绑定。
    pub fn from_profile(profile: &crate::profile::ProfileConfig) -> Self {
        let mut dispatcher = Self::new();
        dispatcher.register_configs(&profile.operators);
        dispatcher
    }

    pub fn register(&mut self, kernel: Arc<dyn Kernel>) {
        let name = kernel.op_name();
        let key = kernel.key();
        self.exact.push(key, kernel.clone());
        self.bind_named(name, kernel);
    }

    pub fn register_fallback(&mut self, kind: OpKind, kernel: Arc<dyn Kernel>) {
        self.exact.insert_fallback(kind, kernel);
    }

    /// 登记算子配置（签名/偏好/回退），不绑定内核。
    pub fn register_config(&mut self, config: OperatorConfig) {
        self.kind_index.insert(config.kind(), config.name.clone());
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
        self.named.push(name, kernel);
    }

    /// 按名登记回退内核。
    ///
    /// 当前档案装配只登记族回退（[`Self::register_fallback`]），未经本入口写入按名回退，
    /// 故 `named.fallback` 暂为空；本入口为 P2 按名回退接线预留，当前无生产调用方，不作为
    /// 已生效回退维度。
    pub fn bind_named_fallback(&mut self, name: String, kernel: Arc<dyn Kernel>) {
        self.named.insert_fallback(name, kernel);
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
        let label = OpLabel::kind_only(kind.clone());
        let (exact, fallback) = self.kind_candidates(kind.clone(), device, dtype, layout, inputs);
        if let Some(best) = exact.into_iter().next() {
            return Ok(best);
        }
        fallback.ok_or_else(|| FrameError::Dispatch {
            op: label.to_string(),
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
        let chain = self
            .config_by_kind(&kind)
            .map(|c| c.policy.strategy_chain().to_vec())
            .unwrap_or_else(|| vec![KernelStrategy::Reference]);
        let exact = self
            .exact
            .list(&key)
            .map(|candidates| ordered(candidates, inputs, &chain))
            .unwrap_or_default();
        let fallback = self.exact.fallback(&kind).cloned();
        (exact, fallback)
    }

    /// 按算子族反查配置；族路径的策略链由此派生，未登记时退回参考档基线。
    fn config_by_kind(&self, kind: &OpKind) -> Option<&OperatorConfig> {
        self.kind_index
            .get(kind)
            .and_then(|name| self.op_configs.get(name))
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
                op: OpLabel::name_only(name).to_string(),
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
        if let Some(fallback) = self.named.fallback(name) {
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
            op: OpLabel::name_only(name).to_string(),
            device: q.device.to_string(),
            reason,
        })
    }

    /// 便捷执行：按名选核后立即 forward；同算子合格候选依次顺延，首个成功即返回。
    pub fn run_named(
        &self,
        name: &str,
        ctx: &dyn ExecutionContext,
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
        ctx: &dyn ExecutionContext,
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
            op: OpLabel::kind_only(kind).to_string(),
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
            .list(name)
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

    /// 依次尝试候选内核：首个成功即返回；全部失败时把前序候选原因串成错误链，
    /// 根因不被末一个错误覆盖。
    fn run_any(
        kernels: &[Arc<dyn Kernel>],
        ctx: &dyn ExecutionContext,
        inputs: &[TensorView],
    ) -> Result<Vec<TensorView>> {
        let mut failures: Vec<FrameError> = Vec::new();
        for kernel in kernels {
            match kernel.forward(ctx, inputs) {
                Ok(outs) => return Ok(outs),
                Err(err) => failures.push(err),
            }
        }
        let dispatch = FrameError::Dispatch {
            op: OpLabel::name_only("kernel").to_string(),
            device: ctx.device().to_string(),
            reason: "all candidates failed".into(),
        };
        Err(Self::chain_failures(dispatch, failures))
    }

    /// 把候选失败列表收敛为一条链：末失败为顶层，最早失败挂为 `source`；
    /// 中间候选的上下文折叠进顶层文案，避免 N−1 个原因被末错误覆盖。
    fn chain_failures(context: FrameError, mut failures: Vec<FrameError>) -> FrameError {
        let Some(last) = failures.pop() else {
            return context;
        };
        match failures.pop() {
            Some(first) => {
                let skipped = failures.len();
                let context_msg = context.to_string();
                let inner = FrameError::chained(context_msg, last);
                let outer_msg = if skipped == 0 {
                    "first candidate failed".to_string()
                } else {
                    format!("{skipped} earlier candidates failed; root cause")
                };
                FrameError::Chained {
                    context: outer_msg,
                    source: Box::new(FrameError::chained(inner.to_string(), first)),
                }
            }
            None => last,
        }
    }
}

impl KernelSelector for Dispatcher {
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

    fn config(&self, name: &str) -> Option<&OperatorConfig> {
        Self::config(self, name)
    }
}

impl KernelRunner for Dispatcher {
    fn run(
        &self,
        kind: OpKind,
        ctx: &dyn ExecutionContext,
        inputs: &[TensorView],
        layout: MemoryLayout,
    ) -> Result<Vec<TensorView>> {
        Self::run(self, kind, ctx, inputs, layout)
    }

    fn run_named(
        &self,
        name: &str,
        ctx: &dyn ExecutionContext,
        inputs: &[TensorView],
        layout: MemoryLayout,
    ) -> Result<Vec<TensorView>> {
        Self::run_named(self, name, ctx, inputs, layout)
    }
}

/// 候选按策略链位次、再按相对代价升序排列；位次未列入链的排到最后。
fn ordered(
    candidates: &[Arc<dyn Kernel>],
    inputs: &[TensorView],
    chain: &[KernelStrategy],
) -> Vec<Arc<dyn Kernel>> {
    // 位次与代价在比较器外各算一次：排序比较为 O(n log n) 次配对，避免重复调用
    // `strategy` / `autotune_cost`（代价未来若含实测回填亦不会被重复采样）。
    let mut ranked: Vec<(usize, f64, Arc<dyn Kernel>)> = candidates
        .iter()
        .map(|kernel| {
            let rank = strategy_rank(kernel.strategy(), chain);
            let cost = kernel.autotune_cost(inputs);
            (rank, cost, kernel.clone())
        })
        .collect();
    ranked.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    });
    ranked.into_iter().map(|(_, _, kernel)| kernel).collect()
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
    use crate::api::ExecutionContext;
    use crate::api::Operator;
    use crate::capability::{Capability, CapabilityFlag};
    use crate::device::framework::{FrameworkAdapter, NativeHandle};
    use crate::identity::Framework;
    use crate::prof::operator::OpDef;

    /// 编译期守卫：`T: Send + Sync`；调用即把跨线程共享上界绑定进编译产物。
    fn assert_send_sync<T: Send + Sync>() {}

    crate::rstest!(dispatcher_is_send_sync, [] {
        assert_send_sync::<Dispatcher>();
    });

    /// 测试桩内核：`fail` 为真时 forward 返回派发错误，模拟候选顺延场景。
    struct StubKernel {
        def: OpDef,
        key: OpKey,
        fail: bool,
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
            if self.fail {
                Err(FrameError::Dispatch {
                    op: OpLabel::name_only(self.def.name.as_str()).to_string(),
                    device: DeviceId::cpu().to_string(),
                    reason: "stub failure".into(),
                })
            } else {
                Ok(Vec::new())
            }
        }
    }

    impl Kernel for StubKernel {
        fn key(&self) -> OpKey {
            self.key.clone()
        }
    }

    /// 测试桩适配：回挂固定能力画像，验证上下文经中立接缝把能力透传到资格谓词。
    struct CapAdapter {
        framework: Framework,
        capability: Capability,
    }

    impl FrameworkAdapter for CapAdapter {
        fn framework(&self) -> &Framework {
            &self.framework
        }
        fn supports(&self, _device: &DeviceId) -> bool {
            true
        }
        fn native_handle(&self, _device: &DeviceId) -> Result<NativeHandle> {
            Ok(NativeHandle::NULL)
        }
        fn capability(&self, _device: &DeviceId) -> Capability {
            self.capability
        }
    }

    /// 构造同名自定义算子的定义与选核键（测试样板单一入口）。
    fn stub_def_key(name: &str) -> (OpDef, OpKey) {
        let kind = OpKind::Custom(name.into());
        let def = OpDef::new(kind.clone(), name);
        let key = OpKey {
            kind,
            device: DeviceId::cpu(),
            dtype: DType::F32,
            layout: MemoryLayout::RowMajor,
        };
        (def, key)
    }

    fn stub_kernel(name: &str, fail: bool) -> Arc<StubKernel> {
        let (def, key) = stub_def_key(name);
        Arc::new(StubKernel { def, key, fail })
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
        let kernel = stub_kernel("moe_route_v2", false);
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
        let set = crate::profile::OperatorSetConfig {
            ops: vec![
                stub_config("moe_route_v2", vec!["route_topk".into()], true),
                stub_config("ghost", Vec::new(), false),
            ],
        };
        dispatcher.register_configs(&set);
        assert!(dispatcher.config("moe_route_v2").unwrap().enabled);
        assert!(!dispatcher.config("ghost").unwrap().enabled);
    });

    // 角色隔离编译期约束：`Dispatcher` 同时满足选核 / 执行子 trait 与组合别名，
    // 且三个角色 trait 对象均对象安全（可被上层按窄面持有）。
    crate::rstest!(dispatcher_satisfies_role_traits, [] {
        fn assert_role<T: KernelSelector + KernelRunner + crate::api::KernelRegistry>() {}
        assert_role::<Dispatcher>();

        let dispatcher = Dispatcher::new();
        let _selector: &dyn KernelSelector = &dispatcher;
        let _runner: &dyn KernelRunner = &dispatcher;
        let _registry: &dyn crate::api::KernelRegistry = &dispatcher;
    });

    crate::rstest!(dispatcher_loaded_from_profile, [] {
        let profile =
            crate::profile::ProfileConfig::load_shipped().expect("archives load and validate");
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

        dispatcher.bind_named("row_add".into(), stub_kernel("row_add", false));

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

        let first = stub_kernel("flaky_add", true);
        let second = stub_kernel("flaky_add", false);
        dispatcher.bind_named("flaky_add".into(), first);
        dispatcher.bind_named("flaky_add".into(), second);

        let ctx = crate::test::fixture_cpu_ctx();
        let outs = dispatcher
            .run_named("flaky_add", &ctx, &[], MemoryLayout::RowMajor)
            .expect("second candidate succeeds after first fails");
        assert!(outs.is_empty());
    });

    crate::rstest!(run_named_all_failing_returns_error, [] {
        let mut dispatcher = Dispatcher::new();
        dispatcher.register_config(stub_config("always_fail", Vec::new(), true));

        let a = stub_kernel("always_fail", true);
        let b = stub_kernel("always_fail", true);
        dispatcher.bind_named("always_fail".into(), a);
        dispatcher.bind_named("always_fail".into(), b);

        let ctx = crate::test::fixture_cpu_ctx();
        let result = dispatcher.run_named("always_fail", &ctx, &[], MemoryLayout::RowMajor);
        let Err(err) = result else {
            panic!("expected dispatch error when all candidates fail");
        };
        // 错误链保留根因：沿 `source()` 回溯，任一候选的 “stub failure” 不得被覆盖。
        let mut chain: Vec<String> = Vec::new();
        let mut current: Option<&dyn std::error::Error> = Some(&err);
        while let Some(item) = current {
            chain.push(item.to_string());
            current = item.source();
        }
        assert!(
            chain.iter().any(|m| m.contains("stub failure")),
            "error chain: {chain:?}"
        );
    });

    crate::rstest!(run_named_filters_missing_capability, [] {
        let mut cfg = stub_config("tc_matmul", Vec::new(), true);
        cfg.requires = vec![CapabilityFlag::TensorCore];
        let mut dispatcher = Dispatcher::new();
        dispatcher.register_config(cfg);

        dispatcher.bind_named("tc_matmul".into(), stub_kernel("tc_matmul", false));

        // 主机参考上下文无能力画像；声明需要 tensor_core 的候选被资格谓词拒掉。
        let ctx = crate::test::fixture_cpu_ctx();
        let result = dispatcher.run_named("tc_matmul", &ctx, &[], MemoryLayout::RowMajor);
        match result {
            Err(FrameError::Dispatch { reason, .. }) => {
                assert!(reason.contains("capability"), "reason: {reason}");
            }
            Ok(_) => panic!("expected dispatch error without tensor_core capability"),
            other => panic!("expected dispatch error, got {other:?}"),
        }
    });

    crate::rstest!(run_named_hits_capability_matched_candidate, [] {
        let mut cfg = stub_config("tc_matmul", Vec::new(), true);
        cfg.requires = vec![CapabilityFlag::TensorCore];
        let mut dispatcher = Dispatcher::new();
        dispatcher.register_config(cfg);
        dispatcher.bind_named("tc_matmul".into(), stub_kernel("tc_matmul", false));

        // 适配画像带 TensorCore：能力经 Context → ExecutionContext 透传到资格谓词，候选命中。
        let cap = Capability::default().with(CapabilityFlag::TensorCore);
        let ctx = crate::context::Context::with_adapter(
            DeviceId::cpu(),
            Framework::native(),
            Some(Arc::new(CapAdapter {
                framework: Framework::native(),
                capability: cap,
            })),
        );
        let outs = dispatcher
            .run_named("tc_matmul", &ctx, &[], MemoryLayout::RowMajor)
            .expect("capability-matched candidate selected");
        assert!(outs.is_empty());
    });

    crate::rstest!(select_kind_prefers_exact_key_over_fallback, [] {
        let mut dispatcher = Dispatcher::new();
        let kind = OpKind::Custom("chain_add".into());
        let exact_key = OpKey {
            kind: kind.clone(),
            device: DeviceId::cpu(),
            dtype: DType::F32,
            layout: MemoryLayout::RowMajor,
        };
        let exact = Arc::new(StubKernel {
            def: OpDef::new(kind.clone(), "exact_add"),
            key: exact_key.clone(),
            fail: false,
        });
        let fallback = Arc::new(StubKernel {
            def: OpDef::new(kind.clone(), "fallback_add"),
            key: exact_key,
            fail: false,
        });
        dispatcher.register(exact.clone());
        dispatcher.register_fallback(kind.clone(), fallback);

        // 精确键候选存在时优先于族回退，不退化到兜底内核。
        let selected = dispatcher
            .select(
                kind,
                DeviceId::cpu(),
                DType::F32,
                MemoryLayout::RowMajor,
                &[],
            )
            .expect("exact key selected");
        assert_eq!(selected.op_name(), "exact_add");
    });

    crate::rstest!(select_kind_without_registered_kernel_rejected, [] {
        let dispatcher = Dispatcher::new();
        let result = dispatcher.select(
            OpKind::Silu,
            DeviceId::cpu(),
            DType::F32,
            MemoryLayout::RowMajor,
            &[],
        );
        assert!(result.is_err(), "no exact candidate and no fallback must reject");
    });

    crate::rstest!(select_name_follows_config_fallback_chain, [] {
        let mut dispatcher = Dispatcher::new();
        // a 无直接候选，经配置回退链降到 b；b 绑定桩内核并命中。
        dispatcher.register_config(stub_config("a", vec!["b".into()], true));
        dispatcher.register_config(stub_config("b", Vec::new(), true));
        dispatcher.bind_named("b".into(), stub_kernel("b", false));

        let selected = dispatcher
            .select_name(
                "a",
                DeviceId::cpu(),
                DType::F32,
                MemoryLayout::RowMajor,
                &[],
            )
            .expect("fallback chain resolves to b");
        assert_eq!(selected.op_name(), "b");
    });

    crate::rstest!(fallback_chain_cycle_does_not_loop, [] {
        let mut dispatcher = Dispatcher::new();
        // a → b → a 成环；visited 集合阻止无限递归，回落派发错误而非栈溢出。
        dispatcher.register_config(stub_config("a", vec!["b".into()], true));
        dispatcher.register_config(stub_config("b", vec!["a".into()], true));

        let result = dispatcher.select_name(
            "a",
            DeviceId::cpu(),
            DType::F32,
            MemoryLayout::RowMajor,
            &[],
        );
        assert!(result.is_err(), "cyclic fallback chain must terminate with error");
    });
}
