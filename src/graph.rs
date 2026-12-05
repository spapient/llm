//! 计算图 IR 与执行器。
//!
//! 参照 TVM Relax（图级 IR 描述算子与数据流）+ Relax VM（寄存器式解释器，
//! Call/LoadConst/Ret/Goto/If 五类 opcode，自身不做数学计算，只把工作派给编译好的内核）：
//! - [`Graph`]：节点 = 算子，边 = 张量值；常量与输入输出显式登记，输入形状表随图绑定。
//! - 形状推导：[`infer_shapes`] 拓扑序按族推导输出几何并与静态声明对账；[`ShapeInferencePass`] 接入流水线。
//! - [`PassPipeline`]：公共子表达式消除（[`CommonSubexprElimination`]）、死分支回收（[`DeadBranchElimination`]）、
//!   常量折叠（[`ConstantFolding`]）、逐元素融合（[`FusionPass`]）按序落地；内存规划（[`plan_memory`]）以活跃区间
//!   贪心着色给出寄存器槽分配与峰值，[`Graph::lower`] 复用同一规划器发射指令。
//! - [`Graph::lower`]：拓扑序分配寄存器、内核句柄去重入表，计算节点发射 `Call`、常量叶节点发射 `LoadConst`、末尾 `Ret` 装配 [`Executable`]。
//! - [`VMExecutor`]：寄存器帧上执行指令流；[`VMInstruction::If`] 按条件寄存器标量非零真值跳转。

use crate::api::{ExecutableKernel, ExecutionContext, Kernel, KernelSelector};
use crate::dtype::DType;
use crate::identity::DeviceId;
use crate::prof::operator::{OpDef, OpKind};
use crate::shape::{MemoryLayout, Shape};
use crate::std::error::{FrameError, Result};
use crate::tensor::TensorView;
use crate::tile::desc::{MemLevel, ScheduleAnnot, TileBinding, TileDim};
use crate::tile::dsl::{TileKernel, TileLowering, TileStmt};
use crate::tile::host::{ReferenceTileLowering, TileProgram};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeId(usize);

impl NodeId {
    /// 节点下标原值（图内索引）。
    pub fn index(self) -> usize {
        self.0
    }
}

/// 图边：某节点的第 `slot` 个输出。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Edge {
    pub node: NodeId,
    pub slot: usize,
}

/// 图节点：算子定义 + 入边 + 出边槽位。
#[derive(Clone)]
pub struct Node {
    pub id: NodeId,
    pub name: String,
    pub def: OpDef,
    pub inputs: Vec<Edge>,
    pub outputs: Vec<usize>,
    /// 前向执行句柄：装配侧选核后挂载；lowering 据此去重入可执行体内核表。
    kernel: Option<Arc<dyn ExecutableKernel>>,
    /// 常量条目绑定：叶节点取值来自图常量表；lowering 据此发射 `LoadConst`，不要求内核。
    constant: Option<String>,
}

impl std::fmt::Debug for Node {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Node")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("def", &self.def)
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .field("kernel", &self.kernel.is_some())
            .field("constant", &self.constant)
            .finish()
    }
}

/// 图级 IRModule。
#[derive(Clone, Debug, Default)]
pub struct Graph {
    nodes: Vec<Node>,
    inputs: Vec<Edge>,
    outputs: Vec<Edge>,
    constants: HashMap<String, TensorView>,
    /// 图输入边的形状表，按 [`Self::inputs`] 槽位对齐；形状推导入口对账用。
    input_shapes: Vec<Shape>,
}

impl Graph {
    pub fn add_node(&mut self, def: OpDef, inputs: Vec<Edge>, name: impl Into<String>) -> NodeId {
        let id = NodeId(self.nodes.len());
        let outputs = (0..def.outputs.len()).collect();
        self.nodes.push(Node {
            id,
            name: name.into(),
            def,
            inputs,
            outputs,
            kernel: None,
            constant: None,
        });
        id
    }

    /// 挂载节点前向内核句柄；装配侧选核后调用，lowering 据此发射 `Call` 指令。
    pub fn attach_kernel(&mut self, id: NodeId, kernel: Arc<dyn ExecutableKernel>) {
        if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id) {
            node.kernel = Some(kernel);
        }
    }

    /// 按选核端口为图内计算节点批量挂载前向句柄。
    ///
    /// 装配期图内尚无实际输入视图，选核键只取族 / 设备 / 精度 / 布局；候选资格与代价在
    /// 运行期输入到达后由执行路径复核。选中的 `Arc<dyn Kernel>` 经算子→可执行泛型桥
    /// 上转为 [`Arc<dyn ExecutableKernel>`]；外部输入占位节点不选核。选核失败按节点名与族
    /// 收敛为不变量错误。
    pub fn attach_from_selector(
        &mut self,
        selector: &dyn KernelSelector,
        device: DeviceId,
        dtype: DType,
        layout: MemoryLayout,
    ) -> Result<()> {
        let order = self.topo_order_checked()?;
        let input_nodes: HashSet<NodeId> = self.inputs().iter().map(|edge| edge.node).collect();
        for id in order {
            let node = node_at(self, id)?;
            // 外部输入占位与常量叶节点均不选核：前者由初始帧喂入，后者由 LoadConst 载入。
            if input_nodes.contains(&id) || node.constant.is_some() {
                continue;
            }
            let kind = node.def.kind.clone();
            let name = node.name.clone();
            let kernel = selector
                .select(kind.clone(), device.clone(), dtype, layout, &[])
                .map_err(|err| {
                    FrameError::InvalidState(format!("attach kernel `{name}` ({kind:?}): {err}"))
                })?;
            self.attach_kernel(id, Arc::new(KernelHandle(kernel)));
        }
        Ok(())
    }

    pub fn set_inputs(&mut self, inputs: Vec<Edge>) {
        self.inputs = inputs;
    }

    pub fn set_outputs(&mut self, outputs: Vec<Edge>) {
        self.outputs = outputs;
    }

    /// 绑定图输入形状表，按输入边槽位对齐。
    pub fn set_input_shapes(&mut self, shapes: Vec<Shape>) {
        self.input_shapes = shapes;
    }

    pub fn input_shapes(&self) -> &[Shape] {
        &self.input_shapes
    }

    pub fn add_constant(&mut self, name: impl Into<String>, value: TensorView) {
        self.constants.insert(name.into(), value);
    }

    /// 登记常量并建绑定该条目的叶节点：输出槽 0 取常量表条目，lowering 发射 `LoadConst`，
    /// 不挂载内核、不参与选核。
    pub fn add_constant_node(&mut self, name: impl Into<String>, value: TensorView) -> NodeId {
        let name = name.into();
        let shape = value.shape().clone();
        self.constants.insert(name.clone(), value);
        let mut def = OpDef::new(OpKind::Custom("constant".into()), name.clone());
        def.outputs = vec![shape];
        let id = NodeId(self.nodes.len());
        self.nodes.push(Node {
            id,
            name: name.clone(),
            def,
            inputs: Vec::new(),
            outputs: vec![0],
            kernel: None,
            constant: Some(name),
        });
        id
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn inputs(&self) -> &[Edge] {
        &self.inputs
    }

    pub fn outputs(&self) -> &[Edge] {
        &self.outputs
    }

    /// 把图 lowering 为可执行体：拓扑序分配寄存器、节点句柄去重入内核表、发射 `Call`/`Ret`。
    ///
    /// 图输入边占初始帧寄存器 `0..inputs.len()`；节点输出槽依次分配后续寄存器；
    /// 同一内核句柄（[`Arc::ptr_eq`]）在表内只存一份。节点未挂句柄报不变量错误。
    /// 槽位分配与回收统一走 [`plan_memory`] 的活跃区间贪心着色，lower 只发射指令。
    pub fn lower(&self) -> Result<Executable> {
        let order = self.topo_order_checked()?;
        let plan = plan_memory(self)?;

        let mut kernels: Vec<Arc<dyn ExecutableKernel>> = Vec::new();
        let mut code: Vec<VMInstruction> = Vec::new();
        let input_nodes: HashSet<NodeId> = self.inputs().iter().map(|edge| edge.node).collect();

        for &id in &order {
            let node = node_at(self, id)?;
            // 外部输入占位节点：寄存器已由初始帧输入边映射，不发射 Call、不要求内核句柄。
            if input_nodes.contains(&id) {
                continue;
            }

            let out_slots = node
                .outputs
                .iter()
                .enumerate()
                .map(|(slot, _)| plan.slots[&Edge { node: id, slot }])
                .collect::<Vec<_>>();

            // 常量叶节点：从常量表载入寄存器，不挂内核、不入内核表。
            if let Some(constant) = node.constant.clone() {
                if !self.constants.contains_key(&constant) {
                    return Err(FrameError::InvalidState(format!(
                        "lower: constant `{constant}` not in table"
                    )));
                }
                code.push(VMInstruction::LoadConst {
                    constant,
                    output: out_slots[0],
                });
                continue;
            }

            let input_regs = node
                .inputs
                .iter()
                .map(|edge| {
                    plan.slots.get(edge).copied().ok_or_else(|| {
                        FrameError::InvalidState(format!(
                            "lower: no register for edge node {} slot {}",
                            edge.node.index(),
                            edge.slot
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;

            let kernel = node.kernel.as_ref().ok_or_else(|| {
                FrameError::InvalidState(format!("lower: node `{}` has no kernel", node.name))
            })?;
            let kernel_idx = match kernels.iter().position(|k| Arc::ptr_eq(k, kernel)) {
                Some(index) => index,
                None => {
                    kernels.push(Arc::clone(kernel));
                    kernels.len() - 1
                }
            };

            code.push(VMInstruction::Call {
                kernel: kernel_idx,
                inputs: input_regs,
                outputs: out_slots,
            });
        }

        let ret = self
            .outputs()
            .iter()
            .map(|edge| {
                plan.slots.get(edge).copied().ok_or_else(|| {
                    FrameError::InvalidState(format!(
                        "lower: no register for output edge node {} slot {}",
                        edge.node.index(),
                        edge.slot
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        code.push(VMInstruction::Ret(ret));

        Ok(Executable {
            kernels,
            code,
            constants: self.constants.clone(),
        })
    }

    /// 拓扑排序（骨架：按节点编号已满足构造序；含环校验留给 Pass）。
    pub fn topo_order(&self) -> Vec<NodeId> {
        self.nodes.iter().map(|n| n.id).collect()
    }

    /// 整图校验：悬空节点、输出槽位越界与数据流环；任一不符返回 [`FrameError`]。
    ///
    /// 装配 / Pass 改写后调用此入口收口图不变量；纯函数校验，不改节点与边。
    pub fn validate(&self) -> Result<()> {
        for node in &self.nodes {
            for edge in &node.inputs {
                self.check_edge(edge)?;
            }
        }
        for edge in self.inputs.iter().chain(self.outputs.iter()) {
            self.check_edge(edge)?;
        }
        self.topo_order_checked()?;
        Ok(())
    }

    /// 校验单条边：源节点存在，槽位落在源节点输出槽位范围内。
    fn check_edge(&self, edge: &Edge) -> Result<()> {
        let source = node_at(self, edge.node)?;
        if edge.slot >= source.outputs.len() {
            return Err(FrameError::InvalidState(format!(
                "graph edge slot {} out of bounds (node {} has {} outputs)",
                edge.slot,
                edge.node.index(),
                source.outputs.len()
            )));
        }
        Ok(())
    }

    /// Kahn 拓扑排序：入度归零后逐层出队；存在环时剩余节点非空，返回环错误。
    ///
    /// 队列按节点编号升序入队，DAG 下结果与构造序一致；环校验取代注释里
    /// “含环校验留给 Pass” 的 TODO 口径。
    pub fn topo_order_checked(&self) -> Result<Vec<NodeId>> {
        let mut indegree: HashMap<NodeId, usize> = HashMap::new();
        let mut dependents: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
        for node in &self.nodes {
            indegree.entry(node.id).or_insert(0);
            for edge in &node.inputs {
                indegree.entry(node.id).and_modify(|degree| *degree += 1);
                dependents.entry(edge.node).or_default().push(node.id);
            }
        }
        let mut queue: VecDeque<NodeId> = indegree
            .iter()
            .filter(|(_, degree)| **degree == 0)
            .map(|(&id, _)| id)
            .collect();
        let mut order = Vec::with_capacity(self.nodes.len());
        while let Some(id) = queue.pop_front() {
            order.push(id);
            if let Some(children) = dependents.get(&id) {
                for &dst in children {
                    let degree = indegree.entry(dst).or_insert(0);
                    *degree -= 1;
                    if *degree == 0 {
                        queue.push_back(dst);
                    }
                }
            }
        }
        if order.len() != self.nodes.len() {
            return Err(FrameError::InvalidState(
                "graph contains a cycle in dataflow edges".into(),
            ));
        }
        Ok(order)
    }

    /// 按谓词保留节点；访问者消除类优化的整图改写出口。
    pub fn retain_nodes(&mut self, mut pred: impl FnMut(&NodeId) -> bool) {
        self.nodes.retain(|node| pred(&node.id));
    }

    /// 只读遍历：把每个节点交给访问者（统计 / 校验 / 上报类优化）。
    pub fn accept(&self, visitor: &dyn NodeVisitor) -> Result<()> {
        for node in &self.nodes {
            visitor.visit_node(self, node)?;
        }
        Ok(())
    }

    /// 可改写遍历：把每个节点交给访问者（逐节点重写类优化）。
    pub fn accept_mut(&mut self, visitor: &dyn NodeVisitor) -> Result<()> {
        for node in &mut self.nodes {
            visitor.visit_node_mut(node)?;
        }
        Ok(())
    }
}

/// 选核产物 → 可执行句柄适配桥：已擦除为 `dyn Kernel` 的句柄拿不到第二 trait 对象视图，
/// 包一层薄壳转发 `forward`；不复制内核，仅共享同一 [`Arc`]。
struct KernelHandle(Arc<dyn Kernel>);

impl ExecutableKernel for KernelHandle {
    fn forward(
        &self,
        ctx: &dyn ExecutionContext,
        inputs: &[TensorView],
    ) -> Result<Vec<TensorView>> {
        self.0.forward(ctx, inputs)
    }
}

/// 图优化 Pass 契约。
pub trait Pass: Send + Sync {
    fn name(&self) -> &str;
    fn run(&self, graph: &mut Graph) -> Result<()>;
}

/// Pass 流水线：固定顺序执行（融合 → 布局 → 常量折叠 → 内存规划）。
pub struct PassPipeline {
    passes: Vec<Box<dyn Pass>>,
}

impl Default for PassPipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl PassPipeline {
    pub fn new() -> Self {
        Self { passes: Vec::new() }
    }

    pub fn push(&mut self, pass: Box<dyn Pass>) {
        self.passes.push(pass);
    }

    pub fn run(&self, graph: &mut Graph) -> Result<()> {
        for pass in &self.passes {
            pass.run(graph)?;
        }
        Ok(())
    }
}

/// 生产图优化流水线（语义保持、幂等）：死分支回收 → 公共子表达式消除 → 逐元素 /
/// GEMM epilogue 融合，按序执行。常量折叠需拥有执行上下文（`ConstantFolding::new`），
/// 由装配侧在融合前显式插入：常量叶折叠出的新叶不参与融合（无内核句柄），先折叠后
/// 融合使链尾更完整。形状表不完整（生产图未登记静态形状）时融合诚实跳过、图保持
/// 原样；其余 pass 不依赖形状表，照常执行。
pub fn optimize_graph(graph: &mut Graph) -> Result<()> {
    let mut pipeline = PassPipeline::new();
    pipeline.push(Box::new(VisitorPass::new(Box::new(DeadBranchElimination))));
    pipeline.push(Box::new(CommonSubexprElimination));
    pipeline.push(Box::new(VisitorPass::new(Box::new(FusionPass))));
    pipeline.run(graph)
}

/// 图节点访问者：把“遍历什么”与“对节点做什么”解耦。
///
/// 新增一种图优化 = 新增一个本 trait 实现，[`Node`] 结构与既有节点构造保持不动；
/// 三类钩子按优化粒度分层：
/// - [`visit_node`](Self::visit_node)：只读逐节点（统计 / 校验 / 上报）；
/// - [`visit_node_mut`](Self::visit_node_mut)：逐节点改写；
/// - [`visit_graph`](Self::visit_graph)：整图范围分析与消除（可达性 / 融合 / 内存规划）。
///
/// 访问者状态由实现方自持（`Mutex` 等内部可变性），保持 `Send + Sync` 以接入 Pass 流水线。
pub trait NodeVisitor: Send + Sync {
    /// 访问者名（Pass 报告 / 日志定位用）。
    fn name(&self) -> &str;

    /// 只读逐节点钩子；默认空操作。
    fn visit_node(&self, _graph: &Graph, _node: &Node) -> Result<()> {
        Ok(())
    }

    /// 逐节点改写钩子；默认空操作。需整图上下文的改写走 [`visit_graph`](Self::visit_graph)。
    fn visit_node_mut(&self, _node: &mut Node) -> Result<()> {
        Ok(())
    }

    /// 整图钩子：跨节点分析 / 消除 / 融合在整图范围内落地；默认空操作。
    fn visit_graph(&self, _graph: &mut Graph) -> Result<()> {
        Ok(())
    }
}

/// 把 [`NodeVisitor`] 适配进既有 [`Pass`] 流水线；访问者实现无需感知 Pass 编排细节。
pub struct VisitorPass {
    visitor: Box<dyn NodeVisitor>,
}

impl VisitorPass {
    pub fn new(visitor: Box<dyn NodeVisitor>) -> Self {
        Self { visitor }
    }
}

impl Pass for VisitorPass {
    fn name(&self) -> &str {
        self.visitor.name()
    }

    fn run(&self, graph: &mut Graph) -> Result<()> {
        self.visitor.visit_graph(graph)
    }
}

/// 算子族计数访问者：只读遍历，按 [`OpKind`](crate::prof::operator::OpKind) 汇总节点数。
#[derive(Default)]
pub struct KindCount {
    counts: Mutex<HashMap<crate::prof::operator::OpKind, usize>>,
}

impl KindCount {
    /// 某算子族的节点数；未出现返回 0。读侧检查器：写侧 [`visit_node`](Self::visit_node)
    /// 已对锁中毒上抛 `InvalidState`；此处中毒仅回退 0，不重复报错。
    pub fn count(&self, kind: &crate::prof::operator::OpKind) -> usize {
        self.counts
            .lock()
            .map(|map| map.get(kind).copied().unwrap_or(0))
            .unwrap_or(0)
    }

    /// 当前计数快照。读侧快照；中毒回退空表，写路径的中毒错误见 [`visit_node`](Self::visit_node)。
    pub fn snapshot(&self) -> HashMap<crate::prof::operator::OpKind, usize> {
        self.counts
            .lock()
            .map(|map| map.clone())
            .unwrap_or_default()
    }
}

impl NodeVisitor for KindCount {
    fn name(&self) -> &str {
        "kind_count"
    }

    fn visit_node(&self, _graph: &Graph, node: &Node) -> Result<()> {
        let mut map = self
            .counts
            .lock()
            .map_err(|_| FrameError::InvalidState("kind count mutex poisoned".into()))?;
        *map.entry(node.def.kind.clone()).or_insert(0) += 1;
        Ok(())
    }
}

/// 死分支消除：从输出边反向可达性分析，删除不到达任何输出的节点。
///
/// 整图钩子实现，不改动 [`Node`] 字段；新增消除规则只需另写访问者，本结构保持单一职责。
pub struct DeadBranchElimination;

impl NodeVisitor for DeadBranchElimination {
    fn name(&self) -> &str {
        "dead_branch_elimination"
    }

    fn visit_graph(&self, graph: &mut Graph) -> Result<()> {
        let mut reachable: HashSet<NodeId> = HashSet::new();
        let mut queue: Vec<NodeId> = graph.outputs().iter().map(|edge| edge.node).collect();
        while let Some(id) = queue.pop() {
            if !reachable.insert(id) {
                continue;
            }
            let node = graph
                .nodes()
                .iter()
                .find(|node| node.id == id)
                .ok_or_else(|| {
                    FrameError::InvalidState("graph edge references missing node".into())
                })?;
            for edge in &node.inputs {
                queue.push(edge.node);
            }
        }
        graph.retain_nodes(|id| reachable.contains(id));
        Ok(())
    }
}

// ── 形状推导 ──────────────────────────────────────────────────────────────

/// 节点输出形状表：节点 id → 各输出槽形状；分析期回填，供 Pass / lowering 对账。
#[derive(Default, Debug)]
pub struct ShapeTable {
    slots: HashMap<NodeId, Vec<Shape>>,
}

impl ShapeTable {
    /// 取某条边的输出形状；未推导返回 `None`。
    pub fn output(&self, edge: &Edge) -> Option<&Shape> {
        self.slots.get(&edge.node).and_then(|v| v.get(edge.slot))
    }

    fn set(&mut self, node: NodeId, outputs: Vec<Shape>) {
        self.slots.insert(node, outputs);
    }

    /// 表内已推导形状的节点数（自检锚点）。
    pub fn node_count(&self) -> usize {
        self.slots.len()
    }
}

/// 入参个数不符时的形状错误。
fn arity_shape(kind: &OpKind, expected: usize, actual: usize) -> FrameError {
    FrameError::InvalidState(format!(
        "shape infer {kind:?}: expected {expected} inputs, got {actual}"
    ))
}

/// 从自由槽池取最小编号寄存器，保持编号紧凑；池空返回 `None` 由分配器递增新号。
fn take_free(free: &mut Vec<usize>) -> Option<usize> {
    let idx = free.iter().enumerate().min_by_key(|(_, slot)| *slot)?.0;
    Some(free.swap_remove(idx))
}

/// 内存规划：每条数据边的最后消费位置 `last_use` 与槽位表；图输出边锁定到序尾（常驻返回槽）。
///
/// 区间图贪心着色：只在最后一次消费后释放其寄存器，存活区间互不共槽，峰值槽位取
/// 最大并发活跃数（区间图色数下界，贪心达最优）。[`Graph::lower`] 复用本规划器的
/// 槽位表发射指令，规划与发射解耦后峰值 / 槽位可独立取证。
pub struct MemoryPlan {
    /// 边 → 寄存器槽（图输入边固定占初始帧 `0..inputs.len()`）。
    pub slots: HashMap<Edge, usize>,
    /// 峰值槽位总数（输入帧 + 节点输出峰值并发活跃数）。
    pub peak: usize,
}

/// 对图执行活跃区间分析并给出寄存器槽分配；分析失败不修改图。
pub fn plan_memory(graph: &Graph) -> Result<MemoryPlan> {
    let order = graph.topo_order_checked()?;
    let pos: HashMap<NodeId, usize> = order.iter().enumerate().map(|(i, &id)| (id, i)).collect();

    let mut slots: HashMap<Edge, usize> = HashMap::new();
    for (slot, edge) in graph.inputs().iter().enumerate() {
        slots.insert(*edge, slot);
    }
    let input_nodes: HashSet<NodeId> = graph.inputs().iter().map(|edge| edge.node).collect();

    let mut last_use: HashMap<Edge, usize> = HashMap::new();
    for node in &graph.nodes {
        let u = pos[&node.id];
        for edge in &node.inputs {
            last_use
                .entry(*edge)
                .and_modify(|m| *m = (*m).max(u))
                .or_insert(u);
        }
    }
    for edge in graph.outputs() {
        last_use.insert(*edge, order.len());
    }

    let mut free: Vec<usize> = Vec::new();
    let mut next_reg = graph.inputs().len();

    for &id in &order {
        let node = node_at(graph, id)?;
        if input_nodes.contains(&id) {
            continue;
        }
        let mut out_slots = Vec::with_capacity(node.outputs.len());
        for _ in &node.outputs {
            let slot = take_free(&mut free).unwrap_or_else(|| {
                let slot = next_reg;
                next_reg += 1;
                slot
            });
            out_slots.push(slot);
        }
        for (slot, &register) in out_slots.iter().enumerate() {
            slots.insert(Edge { node: id, slot }, register);
        }
        let u = pos[&id];
        for edge in &node.inputs {
            if last_use.get(edge).copied() == Some(u) && !input_nodes.contains(&edge.node) {
                if let Some(slot) = slots.get(edge).copied() {
                    free.push(slot);
                }
            }
        }
    }

    Ok(MemoryPlan {
        slots,
        peak: next_reg,
    })
}

/// 按算子族从输入形状推导各输出槽形状；不支持静态推导的族返回 `Ok(None)`，不臆造形状。
///
/// 单输出族回 `vec![shape]`；多输出族按 host 槽序逐槽给出：[`OpKind::RoPE`]
/// `[q, k, angle_state] → [q形, k形, angle_state形]`；[`OpKind::MimoScan`]
/// `[state, …, xproj] → [state形, [R,N,H]]`。规则与参考档前向形状约定对齐：
/// 一元逐元素 / 归一化 / 激活 / 量化 / 归约 / 广播同形；二元逐元素尾部广播（含门控 Gate）；
/// [`OpKind::Matmul`] `[M,K]×[K,N]→[M,N]`；[`OpKind::Gemv`] `[M,K]×[K]→[M]`；
/// [`OpKind::Conv1dCausal`] `[seq,cin]×[cout,cin,k]→[seq,cout]`；
/// [`OpKind::Embedding`] `[I]×[V,D]→[I,D]`；[`OpKind::RouteTopK`] 同形 `[N,E]`；
/// [`OpKind::Attention`] q/k/v 同形出 q 形；[`OpKind::MimoGate`] `[R,N,H]·[N,H]→[N,H]`；
/// [`OpKind::MimoRankProj`] `[L,H,P]×[H,R,P]→[L,R,H,P]` / `[L,R,H,P]×[H,R,P]→[L,H,P]`；
/// [`OpKind::SsmScan`] 同形。
fn infer_output_shape(kind: &OpKind, inputs: &[&Shape]) -> Result<Option<Vec<Shape>>> {
    let shapes = match kind {
        OpKind::Sqrt
        | OpKind::Recip
        | OpKind::Silu
        | OpKind::Gelu
        | OpKind::Softplus
        | OpKind::HeavyTail
        | OpKind::Sigmoid
        | OpKind::Softmax
        | OpKind::RmsNorm
        | OpKind::LayerNorm
        | OpKind::Quantize
        | OpKind::Dequantize
        | OpKind::AllReduce
        | OpKind::Broadcast => {
            let [s] = inputs else {
                return Err(arity_shape(kind, 1, inputs.len()));
            };
            vec![(*s).clone()]
        }
        OpKind::Add
        | OpKind::Sub
        | OpKind::Mul
        | OpKind::Maximum
        | OpKind::ClampMax
        | OpKind::Scale
        | OpKind::TrapMix
        | OpKind::Gate => {
            let [a, b] = inputs else {
                return Err(arity_shape(kind, 2, inputs.len()));
            };
            vec![a.broadcast(b)?]
        }
        OpKind::Matmul => {
            let [a, b] = inputs else {
                return Err(arity_shape(kind, 2, inputs.len()));
            };
            let m = a.dim_checked(0)?;
            let k = a.dim_checked(1)?;
            let k2 = b.dim_checked(0)?;
            let n = b.dim_checked(1)?;
            if k != k2 {
                return Err(FrameError::shape_mismatch(&[k], &[k2]));
            }
            vec![Shape::new(&[m, n])]
        }
        OpKind::Gemv => {
            let [a, x] = inputs else {
                return Err(arity_shape(kind, 2, inputs.len()));
            };
            let m = a.dim_checked(0)?;
            let k = a.dim_checked(1)?;
            let k2 = x.dim_checked(0)?;
            if k != k2 {
                return Err(FrameError::shape_mismatch(&[k], &[k2]));
            }
            vec![Shape::new(&[m])]
        }
        OpKind::Conv1dCausal => {
            let [x, w, ..] = inputs else {
                return Err(arity_shape(kind, 2, inputs.len()));
            };
            if x.dims().len() != 2 || w.dims().len() != 3 {
                return Err(FrameError::shape_mismatch(
                    &[2, 3],
                    &[x.dims().len(), w.dims().len()],
                ));
            }
            let seq = x.dim_checked(0)?;
            let cin = x.dim_checked(1)?;
            let cout = w.dim_checked(0)?;
            let cin_w = w.dim_checked(1)?;
            if cin != cin_w {
                return Err(FrameError::shape_mismatch(&[cin], &[cin_w]));
            }
            vec![Shape::new(&[seq, cout])]
        }
        OpKind::Embedding => {
            let [ids, weight] = inputs else {
                return Err(arity_shape(kind, 2, inputs.len()));
            };
            if ids.dims().len() != 1 || weight.dims().len() != 2 {
                return Err(FrameError::shape_mismatch(
                    &[1, 2],
                    &[ids.dims().len(), weight.dims().len()],
                ));
            }
            let count = ids.dim_checked(0)?;
            let dim = weight.dim_checked(1)?;
            vec![Shape::new(&[count, dim])]
        }
        OpKind::RouteTopK => {
            let [logits, ..] = inputs else {
                return Err(arity_shape(kind, 1, inputs.len()));
            };
            if logits.dims().len() != 2 {
                return Err(FrameError::shape_mismatch(&[2], &[logits.dims().len()]));
            }
            vec![(*logits).clone()]
        }
        OpKind::Attention => {
            let [q, k, v] = inputs else {
                return Err(arity_shape(kind, 3, inputs.len()));
            };
            if q.dims() != k.dims() || q.dims() != v.dims() {
                return Err(FrameError::shape_mismatch(q.dims(), k.dims()));
            }
            if q.dims().len() != 2 && q.dims().len() != 3 {
                return Err(FrameError::shape_mismatch(&[2, 3], &[q.dims().len()]));
            }
            vec![(*q).clone()]
        }
        OpKind::MimoGate => {
            let [out_r, z, ..] = inputs else {
                return Err(arity_shape(kind, 2, inputs.len()));
            };
            if out_r.dims().len() != 3 {
                return Err(FrameError::shape_mismatch(&[3], &[out_r.dims().len()]));
            }
            let n = out_r.dim_checked(1)?;
            let h = out_r.dim_checked(2)?;
            if z.dims().len() != 2 || z.dim_checked(0)? != n || z.dim_checked(1)? != h {
                return Err(FrameError::shape_mismatch(&[n, h], z.dims()));
            }
            vec![Shape::new(&[n, h])]
        }
        OpKind::MimoRankProj => {
            let [x, w] = inputs else {
                return Err(arity_shape(kind, 2, inputs.len()));
            };
            if w.dims().len() != 3 {
                return Err(FrameError::shape_mismatch(&[3], &[w.dims().len()]));
            }
            let h = w.dim_checked(0)?;
            let r = w.dim_checked(1)?;
            let p = w.dim_checked(2)?;
            match x.dims().len() {
                3 => {
                    let l = x.dim_checked(0)?;
                    let xh = x.dim_checked(1)?;
                    let xp = x.dim_checked(2)?;
                    if (xh, xp) != (h, p) {
                        return Err(FrameError::shape_mismatch(&[xh, xp], &[h, p]));
                    }
                    vec![Shape::new(&[l, r, h, p])]
                }
                4 => {
                    let l = x.dim_checked(0)?;
                    let xr = x.dim_checked(1)?;
                    let xh = x.dim_checked(2)?;
                    let xp = x.dim_checked(3)?;
                    if (xr, xh, xp) != (r, h, p) {
                        return Err(FrameError::shape_mismatch(&[xr, xh, xp], &[r, h, p]));
                    }
                    vec![Shape::new(&[l, h, p])]
                }
                rank => return Err(FrameError::shape_mismatch(&[3, 4], &[rank])),
            }
        }
        OpKind::SsmScan => {
            let [x, ..] = inputs else {
                return Err(arity_shape(kind, 1, inputs.len()));
            };
            if x.dims().len() != 2 && x.dims().len() != 3 {
                return Err(FrameError::shape_mismatch(&[2, 3], &[x.dims().len()]));
            }
            vec![(*x).clone()]
        }
        OpKind::RoPE => {
            let [q, k, angle_state, ..] = inputs else {
                return Err(arity_shape(kind, 3, inputs.len()));
            };
            if q.dims().len() != 3 || q.dims() != k.dims() {
                return Err(FrameError::shape_mismatch(&[3], &[q.dims().len()]));
            }
            if angle_state.dims().len() != 2 {
                return Err(FrameError::shape_mismatch(
                    &[2],
                    &[angle_state.dims().len()],
                ));
            }
            // 槽序对齐 host：q_out 取 q 形，k_out 取 k 形，angle_new 取 angle_state 形。
            vec![(*q).clone(), (*k).clone(), (*angle_state).clone()]
        }
        OpKind::MimoScan => {
            let [state, _, xproj, ..] = inputs else {
                return Err(arity_shape(kind, 3, inputs.len()));
            };
            if state.dims().len() != 3 || xproj.dims().len() != 3 {
                return Err(FrameError::shape_mismatch(
                    &[3, 3],
                    &[state.dims().len(), xproj.dims().len()],
                ));
            }
            let n = state.dim_checked(0)?;
            let h = state.dim_checked(1)?;
            let s = state.dim_checked(2)?;
            let r = xproj.dim_checked(0)?;
            if xproj.dim_checked(1)? != n || xproj.dim_checked(2)? != h {
                return Err(FrameError::shape_mismatch(&[r, n, h], xproj.dims()));
            }
            // 槽序对齐 host：new_state 取 state 形，out_r 取 [R,N,H]。
            vec![Shape::new(&[n, h, s]), Shape::new(&[r, n, h])]
        }
        _ => return Ok(None),
    };
    Ok(Some(shapes))
}

/// 拓扑序形状推导：入边形状取自上游输出或图输入形状表；推导结果与算子静态输出形状对账。
pub fn infer_shapes(graph: &Graph) -> Result<ShapeTable> {
    let order = graph.topo_order_checked()?;
    let entry: HashMap<Edge, usize> = graph
        .inputs()
        .iter()
        .enumerate()
        .map(|(slot, edge)| (*edge, slot))
        .collect();
    let input_shapes = graph.input_shapes().to_vec();
    let mut table = ShapeTable::default();

    for id in order {
        let node =
            graph.nodes().iter().find(|n| n.id == id).ok_or_else(|| {
                FrameError::InvalidState("graph node missing in topo order".into())
            })?;
        // 叶节点：形状来自算子静态声明，不走族规则对账。
        if node.inputs.is_empty() {
            table.set(id, node.def.outputs.clone());
            continue;
        }
        let mut incoming: Vec<&Shape> = Vec::with_capacity(node.inputs.len());
        for edge in &node.inputs {
            let shape = table
                .output(edge)
                .or_else(|| entry.get(edge).and_then(|slot| input_shapes.get(*slot)))
                .ok_or_else(|| {
                    FrameError::InvalidState(format!(
                        "shape infer: no shape for edge node {} slot {}",
                        edge.node.index(),
                        edge.slot
                    ))
                })?;
            incoming.push(shape);
        }
        let inferred = infer_output_shape(&node.def.kind, &incoming)?;
        let outputs = match inferred {
            Some(shapes) => {
                for (slot, shape) in shapes.iter().enumerate() {
                    if let Some(declared) = node.def.outputs.get(slot) {
                        if declared != shape {
                            return Err(FrameError::shape_mismatch(declared.dims(), shape.dims()));
                        }
                    }
                }
                shapes
            }
            None => node.def.outputs.clone(),
        };
        table.set(id, outputs);
    }
    Ok(table)
}

/// 形状推导 Pass：跑 [`infer_shapes`]，对账失败即中断流水线；只读分析，不回写节点几何。
pub struct ShapeInferencePass;

impl NodeVisitor for ShapeInferencePass {
    fn name(&self) -> &str {
        "shape_inference"
    }

    fn visit_graph(&self, graph: &mut Graph) -> Result<()> {
        infer_shapes(graph)?;
        Ok(())
    }
}

// ── 公共子表达式消除 ──────────────────────────────────────────────────────

fn node_at(graph: &Graph, id: NodeId) -> Result<&Node> {
    graph
        .nodes
        .iter()
        .find(|node| node.id == id)
        .ok_or_else(|| FrameError::InvalidState("graph node missing".into()))
}

/// 两节点是否可合并为同一子表达式：同算子族、同入边序列、同属性；叶节点不参与合并。
fn cse_equivalent(a: &Node, b: &Node) -> bool {
    !a.inputs.is_empty()
        && a.def.kind == b.def.kind
        && a.inputs == b.inputs
        && a.def.attrs == b.def.attrs
}

/// 公共子表达式消除（CSE）：重复节点的后继入边重定向到首个等价节点，重复节点随后由
/// 死分支清理回收。等价键覆盖算子族 / 入边序列 / 属性；常量与参数叶节点保留不合并。
pub struct CommonSubexprElimination;

impl Pass for CommonSubexprElimination {
    fn name(&self) -> &str {
        "cse"
    }

    fn run(&self, graph: &mut Graph) -> Result<()> {
        let order = graph.topo_order_checked()?;
        let mut canonical: HashMap<NodeId, NodeId> = HashMap::new();
        let mut kept: Vec<NodeId> = Vec::new();

        for &id in &order {
            let node = node_at(graph, id)?;
            let duplicate = kept.iter().copied().find(|&c| {
                // 不变量：`kept` 元素均由上方经 `node_at` 校验后 push，节点必在图内，二次查询必命中。
                let canon = node_at(graph, c).expect("canonical node retained in kept list");
                cse_equivalent(canon, node)
            });
            match duplicate {
                Some(c) => {
                    canonical.insert(id, c);
                }
                None => kept.push(id),
            }
        }

        if canonical.is_empty() {
            return Ok(());
        }

        for node in &mut graph.nodes {
            for edge in node.inputs.iter_mut() {
                if let Some(&c) = canonical.get(&edge.node) {
                    edge.node = c;
                }
            }
        }
        for edge in graph.outputs.iter_mut() {
            if let Some(&c) = canonical.get(&edge.node) {
                edge.node = c;
            }
        }
        graph.retain_nodes(|id| !canonical.contains_key(id));
        Ok(())
    }
}

/// 常量折叠：入边全部取自常量叶的计算节点，编译期经自身内核静态求值，产物折叠为新常量叶，
/// 后继入边 / 图输出重定向到该叶；原节点随后由死分支清理回收。
///
/// 求值复用节点已挂载内核的前向路径，不另写折叠算术，避免双口径漂移；无内核、入边
/// 非常量、多输出或求值异常的节点保持不动，不臆造常量。链式折叠按拓扑序逐级展开。
pub struct ConstantFolding {
    ctx: Box<dyn ExecutionContext>,
}

impl ConstantFolding {
    pub fn new(ctx: impl ExecutionContext + 'static) -> Self {
        Self { ctx: Box::new(ctx) }
    }
}

impl Pass for ConstantFolding {
    fn name(&self) -> &str {
        "constant_folding"
    }

    fn run(&self, graph: &mut Graph) -> Result<()> {
        let order = graph.topo_order_checked()?;
        // 常量叶产物表：叶节点 id → 常量视图；折叠叶与原始常量叶同表解析。
        let mut values: HashMap<NodeId, TensorView> = HashMap::new();
        for node in &graph.nodes {
            if let Some(name) = &node.constant {
                if let Some(value) = graph.constants.get(name) {
                    values.insert(node.id, value.clone());
                }
            }
        }
        let mut folded: HashMap<NodeId, NodeId> = HashMap::new();

        for &id in &order {
            let node = node_at(graph, id)?;
            if node.constant.is_some() || node.inputs.is_empty() {
                continue;
            }
            let mut args = Vec::with_capacity(node.inputs.len());
            let mut all_constant = true;
            for edge in &node.inputs {
                // 入边先回溯到本轮已折叠产物，再在常量表解析；缺一则保持节点不动。
                let source = folded.get(&edge.node).copied().unwrap_or(edge.node);
                match values.get(&source) {
                    Some(value) => args.push(value.clone()),
                    None => {
                        all_constant = false;
                        break;
                    }
                }
            }
            if !all_constant {
                continue;
            }
            let Some(kernel) = node.kernel.clone() else {
                continue;
            };
            let results = kernel.forward(self.ctx.as_ref(), &args)?;
            if results.len() != 1 {
                continue;
            }
            let Some(result) = results.into_iter().next() else {
                continue;
            };
            let leaf = graph.add_constant_node(format!("fold_{}", id.index()), result.clone());
            values.insert(leaf, result);
            folded.insert(id, leaf);
        }

        if folded.is_empty() {
            return Ok(());
        }
        for node in &mut graph.nodes {
            for edge in node.inputs.iter_mut() {
                if let Some(&leaf) = folded.get(&edge.node) {
                    edge.node = leaf;
                }
            }
        }
        for edge in graph.outputs.iter_mut() {
            if let Some(&leaf) = folded.get(&edge.node) {
                edge.node = leaf;
            }
        }
        graph.retain_nodes(|id| !folded.contains_key(id));
        Ok(())
    }
}

// ── 逐元素融合 ────────────────────────────────────────────────────────────

/// 融合内核：DSL 描述的逐元素链经宿主 lowering 编译为 [`TileProgram`]，图内作为
/// 单一可执行句柄发射——融合消费 R131 DSL 产物（描述 → 字节码 → 宿主执行）。
/// cuda/musa 栈下同时编译设备映像（[`crate::tile::device::DeviceTileProgram`]），
/// forward 按执行上下文设备分派：GPU 且桥接通走桥缓冲 + 按编号内核，否则宿主回退。
struct TileFusedKernel {
    program: TileProgram,
    #[cfg(any(feature = "cuda", feature = "musa"))]
    device: Option<crate::tile::device::DeviceTileProgram>,
}

impl TileFusedKernel {
    fn compile(kernel: &TileKernel) -> Result<Self> {
        let compiled = ReferenceTileLowering.lower(kernel)?;
        let program = TileProgram::load(&compiled)?;
        #[cfg(any(feature = "cuda", feature = "musa"))]
        {
            let device = crate::tile::device::DeviceTileLowering::new(fused_stack())
                .lower(kernel)
                .ok()
                .and_then(|c| crate::tile::device::DeviceTileProgram::load(&c).ok());
            Ok(Self { program, device })
        }
        #[cfg(not(any(feature = "cuda", feature = "musa")))]
        Ok(Self { program })
    }
}

/// 融合内核的设备栈名：编译期 feature 决定（单栈真机各编译各的）。
#[cfg(all(feature = "cuda", not(feature = "musa")))]
fn fused_stack() -> &'static str {
    "cuda"
}

#[cfg(feature = "musa")]
fn fused_stack() -> &'static str {
    "musa"
}

impl ExecutableKernel for TileFusedKernel {
    fn forward(
        &self,
        #[allow(unused_variables)] ctx: &dyn ExecutionContext,
        inputs: &[TensorView],
    ) -> Result<Vec<TensorView>> {
        #[cfg(any(feature = "cuda", feature = "musa"))]
        if let Some(device) = &self.device {
            use crate::identity::DeviceKind;
            if ctx.device().kind == DeviceKind::Gpu {
                if let Some(native_ctx) = crate::device::driver::native::ctx(fused_stack()) {
                    // 设备映像可执行则设备执行；设备映像未覆盖的语义（如广播 bias Add，
                    // 桥逐元素内核同长校验拒绝）如实回退宿主解释器——分层降级，不虚标。
                    if let Ok(outs) = device.run(&native_ctx, inputs) {
                        return Ok(outs);
                    }
                }
            }
        }
        self.program.run(inputs)
    }
}

/// DSL Compute 可映射族：七单源（五激活 + Sqrt/Recip）与五双源代数（含 ClampMax）；
/// 归一化 / 归约 / 矩阵乘等其余族不在此集（GEMM 深融走独立链构造）。
fn fusable_elementwise(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Silu
            | OpKind::Gelu
            | OpKind::Softplus
            | OpKind::HeavyTail
            | OpKind::Sigmoid
            | OpKind::Sqrt
            | OpKind::Recip
            | OpKind::Add
            | OpKind::Sub
            | OpKind::Mul
            | OpKind::Maximum
            | OpKind::ClampMax
    )
}

/// 节点可融合资格：单输出计算节点、可映射族、无属性；常量叶与外部输入占位不参与。
fn fusion_eligible(node: &Node) -> bool {
    node.constant.is_none()
        && !node.inputs.is_empty()
        && node.outputs.len() == 1
        && fusable_elementwise(&node.def.kind)
        && node.def.attrs.is_empty()
}

/// 链上某节点输出（槽 0）的唯一消费者；消费边不唯一或消费者不可融合返回 `None`。
fn unique_elementwise_consumer(graph: &Graph, id: NodeId) -> Option<NodeId> {
    let mut consumers = graph
        .nodes
        .iter()
        .filter(|node| {
            node.inputs
                .iter()
                .any(|edge| edge.node == id && edge.slot == 0)
        })
        .filter(|node| fusion_eligible(node))
        .map(|node| node.id);
    let only = consumers.next()?;
    consumers.next().is_none().then_some(only)
}

/// 单源逐元素族判定（GEMM epilogue 的尾部激活段）。
fn is_unary_elementwise(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Silu
            | OpKind::Gelu
            | OpKind::Softplus
            | OpKind::HeavyTail
            | OpKind::Sigmoid
            | OpKind::Sqrt
            | OpKind::Recip
    )
}

/// GEMM epilogue 深融链：链首 Matmul `[m,k]×[k,n]→[m,n]`，后继可选 bias `Add`（侧输入
/// `[1,n]` 尾部广播或 `[m,n]` 同形），再可选一个单源逐元素尾段；链长 ≥2 才融合。链上
/// 形状与链首输出恒等（bias 广播由 DSL binary 承担），多消费者 / 非直连数据边诚实跳过。
fn collect_matmul_epilogue_chain(
    graph: &Graph,
    table: &ShapeTable,
    head: NodeId,
) -> Result<Vec<NodeId>> {
    let head_node = node_at(graph, head)?;
    // 链首资格不查 elementwise 族（Matmul 不在该族）：单输出计算节点、无属性、
    // 非常量叶即可；族由 `matches!(.., OpKind::Matmul)` 收紧。
    let head_eligible = head_node.constant.is_none()
        && !head_node.inputs.is_empty()
        && head_node.outputs.len() == 1
        && head_node.def.attrs.is_empty();
    if !matches!(head_node.def.kind, OpKind::Matmul) || !head_eligible {
        return Ok(Vec::new());
    }
    let Some(head_shape) = table.output(&Edge {
        node: head,
        slot: 0,
    }) else {
        return Ok(Vec::new());
    };
    let dims = head_shape.dims();
    if dims.len() != 2 {
        return Ok(Vec::new());
    }
    let (m, n) = (dims[0], dims[1]);
    let data_edge = Edge {
        node: head,
        slot: 0,
    };

    let mut chain = vec![head];
    let mut cur = head;

    // 段 1：bias Add（可选）——数据边直连链尾，侧输入形状 `[1,n]` 或 `[m,n]`。
    if let Some(next) = unique_elementwise_consumer(graph, cur) {
        let node = node_at(graph, next)?;
        if matches!(node.def.kind, OpKind::Add) {
            let side = node
                .inputs
                .iter()
                .copied()
                .find(|edge| *edge != data_edge)
                .ok_or_else(|| FrameError::InvalidState("matmul epilogue add lacks side".into()))?;
            // bias 允许 1D `[n]`（尾轴广播）与 2D `[1,n]`/`[m,n]`。
            let side_ok = table.output(&side).is_some_and(|shape| {
                matches!(shape.dims(), [a] if *a == n)
                    || matches!(
                        shape.dims(),
                        [a, b] if (*a, *b) == (m, n) || (*a, *b) == (1, n)
                    )
            });
            let out_ok = table
                .output(&Edge {
                    node: next,
                    slot: 0,
                })
                .is_some_and(|shape| shape == head_shape);
            if side_ok && out_ok && node.inputs.contains(&data_edge) {
                chain.push(next);
                cur = next;
            }
        }
    }

    // 段 2：单源逐元素尾段（可选）——数据边直连，输出形状与链首恒等。
    if let Some(next) = unique_elementwise_consumer(graph, cur) {
        let node = node_at(graph, next)?;
        if is_unary_elementwise(&node.def.kind)
            && node.inputs.contains(&Edge { node: cur, slot: 0 })
            && table
                .output(&Edge {
                    node: next,
                    slot: 0,
                })
                .is_some_and(|shape| shape == head_shape)
        {
            chain.push(next);
        }
    }
    Ok(chain)
}

/// 把 GEMM epilogue 深融链编译为单一 DSL 复合内核：`Alloc c → Gemm(a,b,c) →`[`bias
/// Add`]`→[激活]`，中间产物走内部 Alloc 缓冲，bias 侧输入允许 1D 尾部广播。
fn build_matmul_fused(
    graph: &Graph,
    table: &ShapeTable,
    chain: &[NodeId],
) -> Result<(OpDef, Vec<Edge>, TileKernel, String)> {
    let head = node_at(graph, chain[0])?;
    let head_shape = table
        .output(&Edge {
            node: chain[0],
            slot: 0,
        })
        .expect("chain head shape resolved in collect")
        .clone();
    let dims = head_shape.dims();
    let (m, n) = (dims[0], dims[1]);

    // 输入铺平：matmul 两操作数 +（可选）bias 侧输入。
    let mut inputs: Vec<Edge> = head.inputs.clone();
    let has_bias = chain.len() >= 2 && {
        let second = node_at(graph, chain[1])?;
        matches!(second.def.kind, OpKind::Add)
    };
    if has_bias {
        let add = node_at(graph, chain[1])?;
        let data_edge = Edge {
            node: chain[0],
            slot: 0,
        };
        inputs.extend(add.inputs.iter().copied().filter(|edge| *edge != data_edge));
    }

    let mut bindings = Vec::with_capacity(inputs.len());
    for (slot, edge) in inputs.iter().enumerate() {
        let shape = table.output(edge).ok_or_else(|| {
            FrameError::InvalidState(format!(
                "matmul fusion: no shape for input edge node {} slot {}",
                edge.node.index(),
                edge.slot
            ))
        })?;
        let (rows, cols) = match shape.dims() {
            [a] => (1, *a),
            [a, b] => (*a, *b),
            other => {
                return Err(FrameError::InvalidState(format!(
                    "matmul fusion: input rank {} unsupported",
                    other.len()
                )))
            }
        };
        bindings.push(TileBinding::checked(
            format!("in_{slot}"),
            rows,
            cols,
            crate::dtype::DType::F32,
            MemLevel::Shared,
        )?);
    }
    let out_binding =
        TileBinding::checked("out", m, n, crate::dtype::DType::F32, MemLevel::Fragment)?;

    let mut stmts = vec![
        TileStmt::Alloc {
            name: "c".to_string(),
            level: MemLevel::Fragment,
            dims: TileDim::checked(m, n, 1)?,
            dtype: crate::dtype::DType::F32,
        },
        TileStmt::Gemm {
            a: "in_0".to_string(),
            b: "in_1".to_string(),
            c: "c".to_string(),
        },
    ];
    let mut prev = "c".to_string();
    // bias Add：写中间缓冲 t0，尾部激活再写输出；无激活时直接写输出。
    let tail = chain.last().copied().unwrap_or(chain[0]);
    if has_bias {
        let dst = if tail == chain[1] {
            "out".to_string()
        } else {
            stmts.push(TileStmt::Alloc {
                name: "t0".to_string(),
                level: MemLevel::Fragment,
                dims: TileDim::checked(m, n, 1)?,
                dtype: crate::dtype::DType::F32,
            });
            "t0".to_string()
        };
        stmts.push(TileStmt::Compute {
            op: OpKind::Add,
            dst: dst.clone(),
            srcs: vec![prev, "in_2".to_string()],
        });
        prev = dst;
    }
    if tail != chain[0] && !(has_bias && tail == chain[1]) {
        let node = node_at(graph, tail)?;
        stmts.push(TileStmt::Compute {
            op: node.def.kind.clone(),
            dst: "out".to_string(),
            srcs: vec![prev],
        });
    }

    let name = format!("fused_gemm_{}", head.name);
    let mut def = OpDef::new(OpKind::Custom("fused_gemm".into()), name.clone());
    def.inputs = inputs
        .iter()
        .map(|edge| {
            table.output(edge).cloned().ok_or_else(|| {
                FrameError::InvalidState("matmul fusion: input shape missing".into())
            })
        })
        .collect::<Result<Vec<_>>>()?;
    def.outputs = vec![head_shape];

    let kernel = TileKernel {
        name: name.clone(),
        grid: TileDim::scalar(1),
        block: TileDim::checked(16, 16, 16)?,
        schedule: ScheduleAnnot::default(),
        inputs: bindings,
        outputs: vec![out_binding],
        stmts,
    };
    Ok((def, inputs, kernel, name))
}

/// 以 `head` 为链首构造可融合链：链上每步经「唯一可融合消费者」延伸，形状须保持
/// 链首输出形状（2D）。数据边张量 2D 是 DSL 宿主绑定（rows×cols）的形状边界。
fn collect_fusion_chain(graph: &Graph, table: &ShapeTable, head: NodeId) -> Result<Vec<NodeId>> {
    let head_node = node_at(graph, head)?;
    if !fusion_eligible(head_node) {
        return Ok(Vec::new());
    }
    let Some(head_shape) = table.output(&Edge {
        node: head,
        slot: 0,
    }) else {
        return Ok(Vec::new());
    };
    if head_shape.dims().len() != 2 {
        return Ok(Vec::new());
    }

    let mut chain = vec![head];
    let mut cur = head;
    while let Some(next) = unique_elementwise_consumer(graph, cur) {
        // 数据边必须直接来自链尾输出槽 0，且合成形状与链首一致（广播语义由 DSL binary 承担）。
        let node = node_at(graph, next)?;
        let data_edge = node
            .inputs
            .first()
            .copied()
            .ok_or_else(|| FrameError::InvalidState("fusion node without data edge".into()))?;
        if data_edge != (Edge { node: cur, slot: 0 }) {
            break;
        }
        let out_ok = table
            .output(&Edge {
                node: next,
                slot: 0,
            })
            .is_some_and(|shape| shape == head_shape);
        if !out_ok {
            break;
        }
        chain.push(next);
        cur = next;
    }
    Ok(chain)
}

/// 把融合链编译为单一节点：DSL TileKernel 语句流 = 链上逐节点一条 Compute，中间产物
/// 走内部 Alloc 缓冲（2D 形状）；侧输入允许 1D 尾部广播（宿主 binary 已支持）。
fn build_fused(
    graph: &Graph,
    table: &ShapeTable,
    chain: &[NodeId],
) -> Result<(OpDef, Vec<Edge>, TileKernel, String)> {
    let head = node_at(graph, chain[0])?;
    let head_shape = table
        .output(&Edge {
            node: chain[0],
            slot: 0,
        })
        .expect("chain head shape resolved in collect")
        .clone();
    let dims = head_shape.dims();
    let (m, n) = (dims[0], dims[1]);

    // 输入边铺平：链首全部入边 + 后续节点的非数据入边；`side_start` 记录各成员输入
    // 在铺平表中的起始下标（成员 i 输入覆盖 side_start[i]..side_start[i+1]）。
    let mut inputs: Vec<Edge> = Vec::new();
    let mut side_start: Vec<usize> = Vec::with_capacity(chain.len() + 1);
    side_start.push(0);
    for (i, &member) in chain.iter().enumerate() {
        let node = node_at(graph, member)?;
        let data_edge = Edge {
            node: if i == 0 { member } else { chain[i - 1] },
            slot: 0,
        };
        if i == 0 {
            inputs.extend(node.inputs.iter().copied());
        } else {
            inputs.extend(
                node.inputs
                    .iter()
                    .copied()
                    .filter(|edge| *edge != data_edge),
            );
        }
        side_start.push(inputs.len());
    }

    let mut bindings = Vec::with_capacity(inputs.len());
    for (slot, edge) in inputs.iter().enumerate() {
        let shape = table.output(edge).ok_or_else(|| {
            FrameError::InvalidState(format!(
                "fusion: no shape for input edge node {} slot {}",
                edge.node.index(),
                edge.slot
            ))
        })?;
        // 1D 侧输入按尾部广播落 1×n 行缓冲；2D 直译。
        let (rows, cols) = match shape.dims() {
            [a] => (1, *a),
            [a, b] => (*a, *b),
            other => {
                return Err(FrameError::InvalidState(format!(
                    "fusion: side input rank {} unsupported",
                    other.len()
                )))
            }
        };
        bindings.push(TileBinding::checked(
            format!("in_{slot}"),
            rows,
            cols,
            crate::dtype::DType::F32,
            MemLevel::Shared,
        )?);
    }
    let out_binding =
        TileBinding::checked("out", m, n, crate::dtype::DType::F32, MemLevel::Fragment)?;

    // 语句流：首段写 t0，后续每段 Alloc 新缓冲承接；末段直接写输出绑定。
    let mut stmts = Vec::new();
    let mut prev = String::new();
    for (i, &member) in chain.iter().enumerate() {
        let node = node_at(graph, member)?;
        let last = i + 1 == chain.len();
        let dst = if last {
            "out".to_string()
        } else {
            let name = format!("t{i}");
            stmts.push(TileStmt::Alloc {
                name: name.clone(),
                level: MemLevel::Fragment,
                dims: TileDim::checked(m, n, 1)?,
                dtype: crate::dtype::DType::F32,
            });
            name
        };
        let mut srcs = Vec::new();
        if i == 0 {
            srcs.extend((0..side_start[1]).map(|slot| format!("in_{slot}")));
        } else {
            srcs.push(prev.clone());
            srcs.extend((side_start[i]..side_start[i + 1]).map(|slot| format!("in_{slot}")));
        }
        stmts.push(TileStmt::Compute {
            op: node.def.kind.clone(),
            dst: dst.clone(),
            srcs,
        });
        prev = dst;
    }

    let name = format!("fused_{}", head.name);
    let mut def = OpDef::new(OpKind::Custom("fused_ew".into()), name.clone());
    def.inputs = inputs
        .iter()
        .map(|edge| {
            table
                .output(edge)
                .cloned()
                .ok_or_else(|| FrameError::InvalidState("fusion: side input shape missing".into()))
        })
        .collect::<Result<Vec<_>>>()?;
    def.outputs = vec![head_shape];

    let kernel = TileKernel {
        name: name.clone(),
        grid: TileDim::scalar(1),
        block: TileDim::checked(16, 16, 16)?,
        schedule: ScheduleAnnot::default(),
        inputs: bindings,
        outputs: vec![out_binding],
        stmts,
    };
    Ok((def, inputs, kernel, name))
}

/// 逐元素融合 Pass：把同形 2D 逐元素链（单源激活 / 双源代数，含 1D 尾部广播侧输入）
/// 折叠为单一 DSL 复合内核节点——消除链上中间物化与逐节点发射开销；不可融合链保持不动。
pub struct FusionPass;

impl NodeVisitor for FusionPass {
    fn name(&self) -> &str {
        "fusion"
    }

    fn visit_graph(&self, graph: &mut Graph) -> Result<()> {
        // 形状表不完整（生产图未登记静态形状）：融合判据无法验证，诚实跳过、图保持原样。
        let Ok(table) = infer_shapes(graph) else {
            return Ok(());
        };
        let order = graph.topo_order_checked()?;
        let mut consumed: HashSet<NodeId> = HashSet::new();
        let mut replaced: HashMap<NodeId, NodeId> = HashMap::new();

        for &head in &order {
            if consumed.contains(&head) {
                continue;
            }
            // GEMM epilogue 深融优先（链首 Matmul）；再回落逐元素链。
            let gemm_chain = collect_matmul_epilogue_chain(graph, &table, head)?;
            let chain = if gemm_chain.len() >= 2 {
                gemm_chain
            } else {
                collect_fusion_chain(graph, &table, head)?
            };
            if chain.len() < 2 {
                continue;
            }
            let (def, inputs, tile_kernel, name) =
                if matches!(node_at(graph, chain[0])?.def.kind, OpKind::Matmul) {
                    build_matmul_fused(graph, &table, &chain)?
                } else {
                    build_fused(graph, &table, &chain)?
                };
            let id = graph.add_node(def, inputs, name);
            let kernel = TileFusedKernel::compile(&tile_kernel)?;
            graph.attach_kernel(id, Arc::new(kernel));
            for &member in &chain {
                consumed.insert(member);
                replaced.insert(member, id);
            }
        }

        if replaced.is_empty() {
            return Ok(());
        }
        for node in &mut graph.nodes {
            for edge in node.inputs.iter_mut() {
                if let Some(&fused) = replaced.get(&edge.node) {
                    edge.node = fused;
                }
            }
        }
        for edge in graph.outputs.iter_mut() {
            if let Some(&fused) = replaced.get(&edge.node) {
                edge.node = fused;
            }
        }
        graph.retain_nodes(|id| !replaced.contains_key(id));
        graph.validate()?;
        Ok(())
    }
}

/// VM 指令 opcode（对齐 Relax VM：只做编排，不算数学）。
#[derive(Clone, Debug)]
pub enum VMInstruction {
    /// 调用已编译内核：输入寄存器列表 → 输出寄存器列表。
    Call {
        kernel: usize,
        inputs: Vec<usize>,
        outputs: Vec<usize>,
    },
    /// 从常量池条目载入寄存器：常量名 → 目标输出寄存器。
    LoadConst { constant: String, output: usize },
    /// 返回指定寄存器。
    Ret(Vec<usize>),
    /// 无条件跳转。
    Goto(usize),
    /// 条件跳转（标量寄存器非零）。
    If { cond: usize, label: usize },
}

/// 编译产物：内核表 + 指令流 + 常量张量。
#[derive(Clone, Default)]
pub struct Executable {
    kernels: Vec<Arc<dyn ExecutableKernel>>,
    code: Vec<VMInstruction>,
    constants: HashMap<String, TensorView>,
}

impl Executable {
    /// 装配编译产物：内核表 + 指令流。图 lowering（`Graph → Executable` 的指令发射）
    /// 仍为 P2，本构造器供装配层与测试回路直接绑定已选内核。
    pub fn new(kernels: Vec<Arc<dyn ExecutableKernel>>, code: Vec<VMInstruction>) -> Self {
        Self {
            kernels,
            code,
            constants: HashMap::new(),
        }
    }

    pub fn code(&self) -> &[VMInstruction] {
        &self.code
    }

    pub fn constants(&self) -> &HashMap<String, TensorView> {
        &self.constants
    }
}

/// 寄存器式执行器：帧 = 寄存器文件；Call 派发给编译产物内绑定的内核，Ret 汇总输出。
pub struct VMExecutor {
    context: Box<dyn ExecutionContext>,
    frame: Vec<Option<TensorView>>,
}

impl VMExecutor {
    pub fn new(context: impl ExecutionContext + 'static) -> Self {
        Self {
            context: Box::new(context),
            frame: Vec::new(),
        }
    }

    pub fn context(&self) -> &dyn ExecutionContext {
        self.context.as_ref()
    }

    /// 在给定输入寄存器上执行可执行体。
    pub fn run(&mut self, exec: &Executable, inputs: &[TensorView]) -> Result<Vec<TensorView>> {
        self.frame = inputs.iter().cloned().map(Some).collect();
        let mut pc = 0usize;
        let mut outputs: Vec<TensorView> = Vec::new();

        while let Some(inst) = exec.code().get(pc) {
            match inst {
                VMInstruction::Call {
                    kernel,
                    inputs,
                    outputs: out_slots,
                } => {
                    let args: Vec<TensorView> = inputs
                        .iter()
                        .map(|r| self.frame.get(*r).and_then(|v| v.clone()))
                        .collect::<Option<Vec<_>>>()
                        .ok_or_else(|| {
                            crate::std::error::FrameError::InvalidState(
                                "missing call input register".into(),
                            )
                        })?;
                    let kernel = exec.kernels.get(*kernel).ok_or_else(|| {
                        crate::std::error::FrameError::InvalidState(
                            "call kernel index out of bounds".into(),
                        )
                    })?;
                    let results = kernel.forward(self.context.as_ref(), &args)?;
                    if results.len() != out_slots.len() {
                        return Err(crate::std::error::FrameError::InvalidState(format!(
                            "call output slot mismatch: {} slots, {} results",
                            out_slots.len(),
                            results.len()
                        )));
                    }
                    for (slot, value) in out_slots.iter().zip(results) {
                        ensure_slot(&mut self.frame, *slot);
                        self.frame[*slot] = Some(value);
                    }
                }
                VMInstruction::LoadConst { constant, output } => {
                    let value = exec.constants.get(constant).cloned().ok_or_else(|| {
                        FrameError::InvalidState(format!("missing constant `{constant}`"))
                    })?;
                    ensure_slot(&mut self.frame, *output);
                    self.frame[*output] = Some(value);
                }
                VMInstruction::Ret(slots) => {
                    outputs = slots
                        .iter()
                        .map(|r| {
                            self.frame.get(*r).cloned().flatten().ok_or_else(|| {
                                crate::std::error::FrameError::InvalidState(
                                    "missing return register".into(),
                                )
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    break;
                }
                VMInstruction::Goto(label) => {
                    check_label(exec.code(), *label)?;
                    pc = *label;
                    continue;
                }
                VMInstruction::If { cond, label } => {
                    if scalar_truth(&self.frame, *cond)? {
                        check_label(exec.code(), *label)?;
                        pc = *label;
                        continue;
                    }
                }
            }
            pc += 1;
        }
        Ok(outputs)
    }
}

/// 读取条件寄存器的标量真值：寄存器必须存在、元素数为 1 且主机可读；解码为 f64，非零为真。
fn scalar_truth(frame: &[Option<TensorView>], slot: usize) -> Result<bool> {
    let view = frame
        .get(slot)
        .and_then(Option::as_ref)
        .ok_or_else(|| FrameError::InvalidState("missing branch condition register".into()))?;
    if view.numel_checked()? != 1 {
        return Err(FrameError::InvalidState(
            "branch condition must be a scalar tensor".into(),
        ));
    }
    let host = view.storage().host_bytes().ok_or_else(|| {
        FrameError::UnsupportedDevice("branch condition requires host-readable scalar".into())
    })?;
    let value = view.dtype().decode_host_f64(host, 0)?;
    Ok(value != 0.0)
}

fn ensure_slot(frame: &mut Vec<Option<TensorView>>, slot: usize) {
    if frame.len() <= slot {
        frame.resize_with(slot + 1, || None);
    }
}

/// 跳转标签越界预检：越界返回不变量错误，不靠下一轮取指令静默结束。
fn check_label(code: &[VMInstruction], label: usize) -> Result<()> {
    code.get(label).ok_or_else(|| {
        crate::std::error::FrameError::InvalidState(format!("goto label {label} out of bounds"))
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::Operator;
    use crate::dtype::DType;
    use crate::identity::DeviceId;
    use crate::prof::operator::{OpDef, OpKind};
    use crate::shape::{MemoryLayout, Shape};
    /// CPU 选核挂载夹具：七处同构 `attach_from_selector` 样板收敛。
    fn attach_cpu(graph: &mut Graph, selector: &dyn KernelSelector) -> Result<()> {
        graph.attach_from_selector(
            selector,
            DeviceId::cpu(),
            DType::F32,
            MemoryLayout::RowMajor,
        )
    }

    use crate::test::{
        assert_close, fixture_cpu_ctx, fixture_f32, fixture_reference_registry, read_f32,
    };

    /// 带单个输出槽的算子定义桩：供图边槽位校验用例声明合法输出。
    fn def_with_outputs(kind: OpKind) -> OpDef {
        let mut def = OpDef::new(kind, "ir");
        def.outputs = vec![Shape::new(&[])];
        def
    }

    /// 桩可执行内核：forward 回挂固定输出视图，供 VM 指令路径错误用例装配编译产物。
    struct StubExec {
        def: OpDef,
        outputs: Vec<TensorView>,
    }

    impl Operator for StubExec {
        fn def(&self) -> &OpDef {
            &self.def
        }

        fn forward(
            &self,
            _ctx: &dyn crate::api::ExecutionContext,
            _inputs: &[TensorView],
        ) -> Result<Vec<TensorView>> {
            Ok(self.outputs.clone())
        }
    }

    fn stub_kernel(outputs: Vec<TensorView>) -> Arc<dyn crate::api::ExecutableKernel> {
        Arc::new(StubExec {
            def: OpDef::new(OpKind::Add, "stub"),
            outputs,
        })
    }

    crate::rstest!(graph_nodes_keep_construction_order, [] {
        let mut graph = Graph::default();
        let a = graph.add_node(OpDef::new(OpKind::Add, "add"), Vec::new(), "add");
        let b = graph.add_node(OpDef::new(OpKind::Mul, "mul"), vec![Edge { node: a, slot: 0 }], "mul");
        graph.set_outputs(vec![Edge { node: b, slot: 0 }]);

        assert_eq!(graph.nodes().len(), 2);
        assert_eq!(graph.topo_order(), vec![a, b]);
        assert_eq!(graph.outputs().len(), 1);
    });

    crate::rstest!(validate_accepts_well_formed_dag, [] {
        let mut graph = Graph::default();
        let a = graph.add_node(def_with_outputs(OpKind::Add), Vec::new(), "a");
        let b = graph.add_node(
            def_with_outputs(OpKind::Mul),
            vec![Edge { node: a, slot: 0 }],
            "b",
        );
        graph.set_outputs(vec![Edge { node: b, slot: 0 }]);

        graph.validate().expect("dag validates");
        assert_eq!(graph.topo_order_checked().expect("topo"), vec![a, b]);
    });

    crate::rstest!(validate_survives_retained_hole_reindex, [] {
        let mut graph = Graph::default();
        let a = graph.add_node(def_with_outputs(OpKind::Add), Vec::new(), "a");
        let b = graph.add_node(
            def_with_outputs(OpKind::Mul),
            vec![Edge { node: a, slot: 0 }],
            "b",
        );
        let c = graph.add_node(
            def_with_outputs(OpKind::Mul),
            vec![Edge { node: b, slot: 0 }],
            "c",
        );
        // 回收中间 b：先把 c 入边回指 a，再 retain 留下下标空洞（存活 a=0、c=2）。
        for node in &mut graph.nodes {
            for edge in node.inputs.iter_mut() {
                if edge.node == b {
                    edge.node = a;
                }
            }
        }
        graph.set_outputs(vec![Edge { node: c, slot: 0 }]);
        graph.retain_nodes(|id| *id != b);
        // 按 NodeId 查找命中存活节点；按下标会把空洞位错认成 c。
        graph.validate().expect("validate after retained hole");
        assert_eq!(graph.nodes().len(), 2);
    });

    crate::rstest!(validate_rejects_edge_to_missing_node, [] {
        let mut graph = Graph::default();
        graph.add_node(def_with_outputs(OpKind::Add), Vec::new(), "a");
        let dangling = Edge { node: NodeId(99), slot: 0 };
        graph.set_outputs(vec![dangling]);
        assert!(graph.validate().is_err());
    });

    crate::rstest!(validate_rejects_slot_out_of_bounds, [] {
        let mut graph = Graph::default();
        let a = graph.add_node(def_with_outputs(OpKind::Add), Vec::new(), "a");
        // 源节点仅 1 个输出槽，引用槽位 5 越界。
        graph.add_node(
            def_with_outputs(OpKind::Mul),
            vec![Edge { node: a, slot: 5 }],
            "b",
        );
        assert!(graph.validate().is_err());
    });

    crate::rstest!(topo_checked_rejects_dataflow_cycle, [] {
        let mut graph = Graph::default();
        // 两节点互相引用构成环；NodeId 与 add_node 分配顺序一致（0、1）。
        let a = NodeId(0);
        let b = NodeId(1);
        graph.add_node(def_with_outputs(OpKind::Add), vec![Edge { node: b, slot: 0 }], "a");
        graph.add_node(def_with_outputs(OpKind::Mul), vec![Edge { node: a, slot: 0 }], "b");
        assert!(graph.topo_order_checked().is_err());
        assert!(graph.validate().is_err());
    });

    crate::rstest!(visitor_counts_node_kinds, [] {
        let mut graph = Graph::default();
        let a = graph.add_node(OpDef::new(OpKind::Add, "a"), Vec::new(), "a");
        let b = graph.add_node(OpDef::new(OpKind::Mul, "b"), vec![Edge { node: a, slot: 0 }], "b");
        let c = graph.add_node(OpDef::new(OpKind::Add, "c"), vec![Edge { node: b, slot: 0 }], "c");
        graph.set_outputs(vec![Edge { node: c, slot: 0 }]);

        let count = KindCount::default();
        graph.accept(&count).expect("visitor walks graph");
        assert_eq!(count.count(&OpKind::Add), 2);
        assert_eq!(count.count(&OpKind::Mul), 1);
    });

    crate::rstest!(dead_elimination_drops_unreachable_nodes, [] {
        let mut graph = Graph::default();
        let a = graph.add_node(OpDef::new(OpKind::Add, "a"), Vec::new(), "a");
        let b = graph.add_node(OpDef::new(OpKind::Mul, "b"), vec![Edge { node: a, slot: 0 }], "b");
        let _dead = graph.add_node(OpDef::new(OpKind::Add, "dead"), Vec::new(), "dead");
        graph.set_outputs(vec![Edge { node: b, slot: 0 }]);

        DeadBranchElimination
            .visit_graph(&mut graph)
            .expect("elimination runs");
        assert_eq!(graph.nodes().len(), 2);
        assert!(graph.nodes().iter().all(|n| n.name != "dead"));
    });

    crate::rstest!(visitor_pass_runs_in_pipeline, [] {
        let mut graph = Graph::default();
        let a = graph.add_node(OpDef::new(OpKind::Add, "a"), Vec::new(), "a");
        let b = graph.add_node(OpDef::new(OpKind::Mul, "b"), vec![Edge { node: a, slot: 0 }], "b");
        let _dead = graph.add_node(OpDef::new(OpKind::Add, "dead"), Vec::new(), "dead");
        graph.set_outputs(vec![Edge { node: b, slot: 0 }]);

        let mut pipeline = PassPipeline::new();
        pipeline.push(Box::new(VisitorPass::new(Box::new(DeadBranchElimination))));
        pipeline.run(&mut graph).expect("pipeline runs visitor pass");
        assert_eq!(graph.nodes().len(), 2);
    });

    crate::rstest!(vm_empty_executable_returns_empty, [] {
        let ctx = crate::test::fixture_cpu_ctx();
        let mut executor = VMExecutor::new(ctx);
        let outputs = executor
            .run(&Executable::default(), &[])
            .expect("empty executable runs");
        assert!(outputs.is_empty());
    });

    crate::rstest!(vm_call_missing_input_register_rejected, [] {
        let ctx = fixture_cpu_ctx();
        let mut executor = VMExecutor::new(ctx);
        let code = vec![VMInstruction::Call {
            kernel: 0,
            inputs: vec![9],
            outputs: vec![],
        }];
        let exec = Executable::new(vec![stub_kernel(Vec::new())], code);
        // 输入寄存器 9 未在上帧写入：显式报缺寄存器，不取到 None 静默继续。
        assert!(executor.run(&exec, &[]).is_err());
    });

    crate::rstest!(vm_call_kernel_index_out_of_bounds_rejected, [] {
        let ctx = fixture_cpu_ctx();
        let mut executor = VMExecutor::new(ctx);
        let code = vec![VMInstruction::Call {
            kernel: 3,
            inputs: vec![],
            outputs: vec![],
        }];
        let exec = Executable::new(Vec::new(), code);
        assert!(executor.run(&exec, &[]).is_err());
    });

    crate::rstest!(vm_call_output_slot_mismatch_rejected, [] {
        let ctx = fixture_cpu_ctx();
        let mut executor = VMExecutor::new(ctx);
        let outputs = vec![
            fixture_f32(&[1], &[1.0]),
            fixture_f32(&[1], &[2.0]),
        ];
        let code = vec![VMInstruction::Call {
            kernel: 0,
            inputs: vec![],
            outputs: vec![0],
        }];
        let exec = Executable::new(vec![stub_kernel(outputs)], code);
        // 内核回 2 个结果但只声明 1 个输出槽：槽数不符提前报错。
        assert!(executor.run(&exec, &[]).is_err());
    });

    crate::rstest!(vm_return_missing_register_rejected, [] {
        let ctx = fixture_cpu_ctx();
        let mut executor = VMExecutor::new(ctx);
        let code = vec![VMInstruction::Ret(vec![0])];
        let exec = Executable::new(Vec::new(), code);
        assert!(executor.run(&exec, &[]).is_err());
    });

    crate::rstest!(vm_goto_label_out_of_bounds_rejected, [] {
        let ctx = fixture_cpu_ctx();
        let mut executor = VMExecutor::new(ctx);
        let code = vec![VMInstruction::Goto(5)];
        let exec = Executable::new(Vec::new(), code);
        assert!(executor.run(&exec, &[]).is_err());
    });

    crate::rstest!(vm_if_taken_branch_label_out_of_bounds_rejected, [] {
        let ctx = fixture_cpu_ctx();
        let mut executor = VMExecutor::new(ctx);
        let code = vec![VMInstruction::If { cond: 0, label: 5 }];
        let exec = Executable::new(Vec::new(), code);
        // 条件寄存器有值 → 走跳转臂，标签越界须预检报错。
        assert!(executor
            .run(&exec, &[fixture_f32(&[1], &[1.0])])
            .is_err());
    });

    struct RenameVisitor;

    impl NodeVisitor for RenameVisitor {
        fn name(&self) -> &str {
            "rename"
        }

        fn visit_node_mut(&self, node: &mut Node) -> Result<()> {
            node.name = "rewritten".into();
            Ok(())
        }
    }

    crate::rstest!(accept_mut_rewrites_each_node, [] {
        let mut graph = Graph::default();
        graph.add_node(OpDef::new(OpKind::Add, "a"), Vec::new(), "a");
        graph.add_node(OpDef::new(OpKind::Mul, "b"), Vec::new(), "b");

        graph.accept_mut(&RenameVisitor).expect("mut visitor walks");
        assert!(graph.nodes().iter().all(|n| n.name == "rewritten"));
    });

    struct OrderPass {
        order: std::sync::Arc<std::sync::Mutex<Vec<&'static str>>>,
        tag: &'static str,
    }

    impl Pass for OrderPass {
        fn name(&self) -> &str {
            self.tag
        }

        fn run(&self, _graph: &mut Graph) -> Result<()> {
            self.order
                .lock()
                .map_err(|_| FrameError::InvalidState("mutex poisoned".into()))?
                .push(self.tag);
            Ok(())
        }
    }

    crate::rstest!(pass_pipeline_runs_passes_in_push_order, [] {
        let mut graph = Graph::default();
        let order = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut pipeline = PassPipeline::new();
        pipeline.push(Box::new(OrderPass {
            order: order.clone(),
            tag: "first",
        }));
        pipeline.push(Box::new(OrderPass {
            order: order.clone(),
            tag: "second",
        }));

        pipeline.run(&mut graph).expect("pipeline runs");
        assert_eq!(*order.lock().expect("lock"), vec!["first", "second"]);
    });

    /// 指定输出形状的算子定义桩。
    fn def_shape(kind: OpKind, dims: &[usize]) -> OpDef {
        let mut def = OpDef::new(kind, "ir");
        def.outputs = vec![Shape::new(dims)];
        def
    }

    crate::rstest!(shape_inference_matmul_derives_output, [] {
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[3, 4]), Vec::new(), "x");
        let y = graph.add_node(def_shape(OpKind::Sqrt, &[4, 6]), Vec::new(), "y");
        let mm = graph.add_node(
            def_shape(OpKind::Matmul, &[3, 6]),
            vec![Edge { node: x, slot: 0 }, Edge { node: y, slot: 0 }],
            "mm",
        );
        graph.set_outputs(vec![Edge { node: mm, slot: 0 }]);

        let table = infer_shapes(&graph).expect("shapes inferred");
        assert_eq!(
            table.output(&Edge { node: mm, slot: 0 }).unwrap().dims(),
            &[3, 6]
        );
    });

    crate::rstest!(shape_inference_binary_broadcasts_tail_axes, [] {
        let mut graph = Graph::default();
        let a = graph.add_node(def_shape(OpKind::Sqrt, &[2, 1]), Vec::new(), "a");
        let b = graph.add_node(def_shape(OpKind::Sqrt, &[1, 5]), Vec::new(), "b");
        let add = graph.add_node(
            def_shape(OpKind::Add, &[2, 5]),
            vec![Edge { node: a, slot: 0 }, Edge { node: b, slot: 0 }],
            "add",
        );
        graph.set_outputs(vec![Edge { node: add, slot: 0 }]);

        let table = infer_shapes(&graph).expect("shapes inferred");
        assert_eq!(
            table.output(&Edge { node: add, slot: 0 }).unwrap().dims(),
            &[2, 5]
        );
    });

    crate::rstest!(shape_inference_matmul_k_mismatch_rejected, [] {
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[3, 4]), Vec::new(), "x");
        let y = graph.add_node(def_shape(OpKind::Sqrt, &[5, 6]), Vec::new(), "y");
        let mm = graph.add_node(
            def_shape(OpKind::Matmul, &[3, 6]),
            vec![Edge { node: x, slot: 0 }, Edge { node: y, slot: 0 }],
            "mm",
        );
        graph.set_outputs(vec![Edge { node: mm, slot: 0 }]);

        assert!(infer_shapes(&graph).is_err());
    });

    crate::rstest!(shape_inference_rejects_declared_output_mismatch, [] {
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[3, 4]), Vec::new(), "x");
        let y = graph.add_node(def_shape(OpKind::Sqrt, &[4, 6]), Vec::new(), "y");
        // 静态声明末维错成 5，与推导 [3,6] 不符。
        let mm = graph.add_node(
            def_shape(OpKind::Matmul, &[3, 5]),
            vec![Edge { node: x, slot: 0 }, Edge { node: y, slot: 0 }],
            "mm",
        );
        graph.set_outputs(vec![Edge { node: mm, slot: 0 }]);

        assert!(infer_shapes(&graph).is_err());
    });

    crate::rstest!(shape_inference_conv1d_derives_output, [] {
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[5, 3]), Vec::new(), "x");
        let w = graph.add_node(def_shape(OpKind::Sqrt, &[4, 3, 2]), Vec::new(), "w");
        let conv = graph.add_node(
            def_shape(OpKind::Conv1dCausal, &[5, 4]),
            vec![Edge { node: x, slot: 0 }, Edge { node: w, slot: 0 }],
            "conv",
        );
        graph.set_outputs(vec![Edge { node: conv, slot: 0 }]);

        let table = infer_shapes(&graph).expect("shapes inferred");
        assert_eq!(
            table.output(&Edge { node: conv, slot: 0 }).unwrap().dims(),
            &[5, 4]
        );
    });

    crate::rstest!(shape_inference_conv1d_rejects_channel_mismatch, [] {
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[5, 3]), Vec::new(), "x");
        let w = graph.add_node(def_shape(OpKind::Sqrt, &[4, 2, 2]), Vec::new(), "w");
        let conv = graph.add_node(
            def_shape(OpKind::Conv1dCausal, &[5, 4]),
            vec![Edge { node: x, slot: 0 }, Edge { node: w, slot: 0 }],
            "conv",
        );
        graph.set_outputs(vec![Edge { node: conv, slot: 0 }]);

        assert!(infer_shapes(&graph).is_err());
    });

    crate::rstest!(shape_inference_embedding_derives_output, [] {
        let mut graph = Graph::default();
        let ids = graph.add_node(def_shape(OpKind::Sqrt, &[7]), Vec::new(), "ids");
        let weight = graph.add_node(def_shape(OpKind::Sqrt, &[100, 8]), Vec::new(), "w");
        let embed = graph.add_node(
            def_shape(OpKind::Embedding, &[7, 8]),
            vec![Edge { node: ids, slot: 0 }, Edge { node: weight, slot: 0 }],
            "embed",
        );
        graph.set_outputs(vec![Edge { node: embed, slot: 0 }]);

        let table = infer_shapes(&graph).expect("shapes inferred");
        assert_eq!(
            table.output(&Edge { node: embed, slot: 0 }).unwrap().dims(),
            &[7, 8]
        );
    });

    crate::rstest!(shape_inference_gate_broadcasts_inputs, [] {
        let mut graph = Graph::default();
        let gate = graph.add_node(def_shape(OpKind::Sqrt, &[2, 1]), Vec::new(), "gate");
        let up = graph.add_node(def_shape(OpKind::Sqrt, &[1, 5]), Vec::new(), "up");
        let out = graph.add_node(
            def_shape(OpKind::Gate, &[2, 5]),
            vec![Edge { node: gate, slot: 0 }, Edge { node: up, slot: 0 }],
            "gate_out",
        );
        graph.set_outputs(vec![Edge { node: out, slot: 0 }]);

        let table = infer_shapes(&graph).expect("shapes inferred");
        assert_eq!(
            table.output(&Edge { node: out, slot: 0 }).unwrap().dims(),
            &[2, 5]
        );
    });

    crate::rstest!(shape_inference_advanced_families_derive_output, [] {
        let mut graph = Graph::default();
        // RouteTopK 与 logits 同形 [N,E]；k 为标量视图，不参与几何。
        let lg = graph.add_node(def_shape(OpKind::Sqrt, &[4, 8]), Vec::new(), "lg");
        let k = graph.add_node(def_shape(OpKind::Sqrt, &[]), Vec::new(), "k");
        let route = graph.add_node(
            def_shape(OpKind::RouteTopK, &[4, 8]),
            vec![Edge { node: lg, slot: 0 }, Edge { node: k, slot: 0 }],
            "route",
        );
        // Attention：q/k/v 同形，输出取 q 形。
        let q = graph.add_node(def_shape(OpKind::Sqrt, &[3, 2, 8]), Vec::new(), "q");
        let kk = graph.add_node(def_shape(OpKind::Sqrt, &[3, 2, 8]), Vec::new(), "kk");
        let v = graph.add_node(def_shape(OpKind::Sqrt, &[3, 2, 8]), Vec::new(), "v");
        let attn = graph.add_node(
            def_shape(OpKind::Attention, &[3, 2, 8]),
            vec![
                Edge { node: q, slot: 0 },
                Edge { node: kk, slot: 0 },
                Edge { node: v, slot: 0 },
            ],
            "attn",
        );
        // MimoGate：out_r [R,N,H]、z [N,H]，输出 [N,H]。
        let out_r = graph.add_node(def_shape(OpKind::Sqrt, &[2, 4, 6]), Vec::new(), "out_r");
        let z = graph.add_node(def_shape(OpKind::Sqrt, &[4, 6]), Vec::new(), "z");
        let zproj = graph.add_node(def_shape(OpKind::Sqrt, &[2, 4, 6]), Vec::new(), "zproj");
        let oproj = graph.add_node(def_shape(OpKind::Sqrt, &[2, 4, 6]), Vec::new(), "oproj");
        let gate = graph.add_node(
            def_shape(OpKind::MimoGate, &[4, 6]),
            vec![
                Edge { node: out_r, slot: 0 },
                Edge { node: z, slot: 0 },
                Edge { node: zproj, slot: 0 },
                Edge { node: oproj, slot: 0 },
            ],
            "gate",
        );
        // MimoRankProj 展开：x [L,H,P] × w [H,R,P] → [L,R,H,P]。
        let x3 = graph.add_node(def_shape(OpKind::Sqrt, &[5, 3, 4]), Vec::new(), "x3");
        let w = graph.add_node(def_shape(OpKind::Sqrt, &[3, 2, 4]), Vec::new(), "w");
        let proj_up = graph.add_node(
            def_shape(OpKind::MimoRankProj, &[5, 2, 3, 4]),
            vec![Edge { node: x3, slot: 0 }, Edge { node: w, slot: 0 }],
            "proj_up",
        );
        // MimoRankProj 压缩：x [L,R,H,P] × w [H,R,P] → [L,H,P]。
        let x4 = graph.add_node(def_shape(OpKind::Sqrt, &[5, 2, 3, 4]), Vec::new(), "x4");
        let proj_down = graph.add_node(
            def_shape(OpKind::MimoRankProj, &[5, 3, 4]),
            vec![Edge { node: x4, slot: 0 }, Edge { node: w, slot: 0 }],
            "proj_down",
        );
        // SsmScan：与 x 同形（3D）。
        let sx = graph.add_node(def_shape(OpKind::Sqrt, &[5, 2, 3]), Vec::new(), "sx");
        let ssm = graph.add_node(
            def_shape(OpKind::SsmScan, &[5, 2, 3]),
            vec![Edge { node: sx, slot: 0 }],
            "ssm",
        );
        graph.set_outputs(vec![
            Edge { node: route, slot: 0 },
            Edge { node: attn, slot: 0 },
            Edge { node: gate, slot: 0 },
            Edge { node: proj_up, slot: 0 },
            Edge { node: proj_down, slot: 0 },
            Edge { node: ssm, slot: 0 },
        ]);

        let table = infer_shapes(&graph).expect("shapes inferred");
        let dims = |n: NodeId| table.output(&Edge { node: n, slot: 0 }).unwrap().dims().to_vec();
        assert_eq!(dims(route), &[4, 8]);
        assert_eq!(dims(attn), &[3, 2, 8]);
        assert_eq!(dims(gate), &[4, 6]);
        assert_eq!(dims(proj_up), &[5, 2, 3, 4]);
        assert_eq!(dims(proj_down), &[5, 3, 4]);
        assert_eq!(dims(ssm), &[5, 2, 3]);
    });

    crate::rstest!(shape_inference_advanced_families_reject_mismatch, [] {
        // Attention：k 末维与 q/v 不一致。
        let mut graph = Graph::default();
        let q = graph.add_node(def_shape(OpKind::Sqrt, &[3, 2, 8]), Vec::new(), "q");
        let k = graph.add_node(def_shape(OpKind::Sqrt, &[3, 2, 4]), Vec::new(), "k");
        let v = graph.add_node(def_shape(OpKind::Sqrt, &[3, 2, 8]), Vec::new(), "v");
        let attn = graph.add_node(
            def_shape(OpKind::Attention, &[3, 2, 8]),
            vec![
                Edge { node: q, slot: 0 },
                Edge { node: k, slot: 0 },
                Edge { node: v, slot: 0 },
            ],
            "attn",
        );
        graph.set_outputs(vec![Edge { node: attn, slot: 0 }]);
        assert!(infer_shapes(&graph).is_err());

        // MimoRankProj：x 秩为 1，非 3/4。
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[5, 4]), Vec::new(), "x");
        let w = graph.add_node(def_shape(OpKind::Sqrt, &[3, 2, 4]), Vec::new(), "w");
        let proj = graph.add_node(
            def_shape(OpKind::MimoRankProj, &[5, 3, 4]),
            vec![Edge { node: x, slot: 0 }, Edge { node: w, slot: 0 }],
            "proj",
        );
        graph.set_outputs(vec![Edge { node: proj, slot: 0 }]);
        assert!(infer_shapes(&graph).is_err());

        // MimoGate：z 末维与 out_r 的 H 不一致。
        let mut graph = Graph::default();
        let out_r = graph.add_node(def_shape(OpKind::Sqrt, &[2, 4, 6]), Vec::new(), "out_r");
        let z = graph.add_node(def_shape(OpKind::Sqrt, &[4, 7]), Vec::new(), "z");
        let zproj = graph.add_node(def_shape(OpKind::Sqrt, &[2, 4, 6]), Vec::new(), "zproj");
        let oproj = graph.add_node(def_shape(OpKind::Sqrt, &[2, 4, 6]), Vec::new(), "oproj");
        let gate = graph.add_node(
            def_shape(OpKind::MimoGate, &[4, 6]),
            vec![
                Edge { node: out_r, slot: 0 },
                Edge { node: z, slot: 0 },
                Edge { node: zproj, slot: 0 },
                Edge { node: oproj, slot: 0 },
            ],
            "gate",
        );
        graph.set_outputs(vec![Edge { node: gate, slot: 0 }]);
        assert!(infer_shapes(&graph).is_err());
    });

    crate::rstest!(shape_inference_multi_slot_rope_and_mimoscan, [] {
        let mut graph = Graph::default();
        // RoPE：q/k 3D 同形、angle_state 2D；输出三槽 [q形, k形, angle_state形]。
        let q = graph.add_node(def_shape(OpKind::Sqrt, &[2, 3, 8]), Vec::new(), "q");
        let k = graph.add_node(def_shape(OpKind::Sqrt, &[2, 3, 8]), Vec::new(), "k");
        let ang = graph.add_node(def_shape(OpKind::Sqrt, &[3, 4]), Vec::new(), "ang");
        let ang_proj = graph.add_node(def_shape(OpKind::Sqrt, &[3, 4]), Vec::new(), "ang_proj");
        let dt = graph.add_node(def_shape(OpKind::Sqrt, &[3]), Vec::new(), "dt");
        let mut rope_def = OpDef::new(OpKind::RoPE, "rope");
        rope_def.outputs = vec![
            Shape::new(&[2, 3, 8]),
            Shape::new(&[2, 3, 8]),
            Shape::new(&[3, 4]),
        ];
        let rope = graph.add_node(
            rope_def,
            vec![
                Edge { node: q, slot: 0 },
                Edge { node: k, slot: 0 },
                Edge { node: ang, slot: 0 },
                Edge { node: ang_proj, slot: 0 },
                Edge { node: dt, slot: 0 },
            ],
            "rope",
        );
        // MimoScan：state [N,H,S]、xproj [R,N,H]；输出 [state形, [R,N,H]]。
        let state = graph.add_node(def_shape(OpKind::Sqrt, &[4, 5, 6]), Vec::new(), "state");
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[4, 5]), Vec::new(), "x");
        let xproj = graph.add_node(def_shape(OpKind::Sqrt, &[2, 4, 5]), Vec::new(), "xproj");
        let b = graph.add_node(def_shape(OpKind::Sqrt, &[2, 4, 6]), Vec::new(), "b");
        let b_prev = graph.add_node(def_shape(OpKind::Sqrt, &[2, 4, 6]), Vec::new(), "b_prev");
        let x_prev = graph.add_node(def_shape(OpKind::Sqrt, &[4, 5]), Vec::new(), "x_prev");
        let c = graph.add_node(def_shape(OpKind::Sqrt, &[2, 4, 6]), Vec::new(), "c");
        let a = graph.add_node(def_shape(OpKind::Sqrt, &[4]), Vec::new(), "a");
        let dt2 = graph.add_node(def_shape(OpKind::Sqrt, &[4]), Vec::new(), "dt2");
        let trap = graph.add_node(def_shape(OpKind::Sqrt, &[4]), Vec::new(), "trap");
        let d = graph.add_node(def_shape(OpKind::Sqrt, &[4]), Vec::new(), "d");
        let mut scan_def = OpDef::new(OpKind::MimoScan, "scan");
        scan_def.outputs = vec![Shape::new(&[4, 5, 6]), Shape::new(&[2, 4, 5])];
        let scan = graph.add_node(
            scan_def,
            vec![
                Edge { node: state, slot: 0 },
                Edge { node: x, slot: 0 },
                Edge { node: xproj, slot: 0 },
                Edge { node: b, slot: 0 },
                Edge { node: b_prev, slot: 0 },
                Edge { node: x_prev, slot: 0 },
                Edge { node: c, slot: 0 },
                Edge { node: a, slot: 0 },
                Edge { node: dt2, slot: 0 },
                Edge { node: trap, slot: 0 },
                Edge { node: d, slot: 0 },
            ],
            "scan",
        );
        graph.set_outputs(vec![
            Edge { node: rope, slot: 0 },
            Edge { node: rope, slot: 1 },
            Edge { node: rope, slot: 2 },
            Edge { node: scan, slot: 0 },
            Edge { node: scan, slot: 1 },
        ]);

        let table = infer_shapes(&graph).expect("multi-slot shapes inferred");
        assert_eq!(
            table.output(&Edge { node: rope, slot: 0 }).unwrap().dims(),
            &[2, 3, 8]
        );
        assert_eq!(
            table.output(&Edge { node: rope, slot: 1 }).unwrap().dims(),
            &[2, 3, 8]
        );
        assert_eq!(
            table.output(&Edge { node: rope, slot: 2 }).unwrap().dims(),
            &[3, 4]
        );
        assert_eq!(
            table.output(&Edge { node: scan, slot: 0 }).unwrap().dims(),
            &[4, 5, 6]
        );
        assert_eq!(
            table.output(&Edge { node: scan, slot: 1 }).unwrap().dims(),
            &[2, 4, 5]
        );
    });

    crate::rstest!(shape_inference_quantize_keeps_input_shape, [] {
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[3, 4]), Vec::new(), "x");
        let q = graph.add_node(
            def_shape(OpKind::Quantize, &[3, 4]),
            vec![Edge { node: x, slot: 0 }],
            "q",
        );
        graph.set_outputs(vec![Edge { node: q, slot: 0 }]);

        let table = infer_shapes(&graph).expect("shapes inferred");
        assert_eq!(
            table.output(&Edge { node: q, slot: 0 }).unwrap().dims(),
            &[3, 4]
        );
    });

    crate::rstest!(shape_inference_broadcast_keeps_input_shape, [] {
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[2, 5, 3]), Vec::new(), "x");
        let b = graph.add_node(
            def_shape(OpKind::Broadcast, &[2, 5, 3]),
            vec![Edge { node: x, slot: 0 }],
            "b",
        );
        graph.set_outputs(vec![Edge { node: b, slot: 0 }]);

        let table = infer_shapes(&graph).expect("shapes inferred");
        assert_eq!(
            table.output(&Edge { node: b, slot: 0 }).unwrap().dims(),
            &[2, 5, 3]
        );
    });

    crate::rstest!(cse_merges_equivalent_repeated_nodes, [] {
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[3, 4]), Vec::new(), "x");
        let a = graph.add_node(
            def_shape(OpKind::Sqrt, &[3, 4]),
            vec![Edge { node: x, slot: 0 }],
            "a",
        );
        let b = graph.add_node(
            def_shape(OpKind::Sqrt, &[3, 4]),
            vec![Edge { node: x, slot: 0 }],
            "b",
        );
        let c = graph.add_node(
            def_shape(OpKind::Mul, &[3, 4]),
            vec![Edge { node: a, slot: 0 }, Edge { node: b, slot: 0 }],
            "c",
        );
        graph.set_outputs(vec![Edge { node: c, slot: 0 }]);

        CommonSubexprElimination
            .run(&mut graph)
            .expect("cse runs");

        // 重复节点 b 被合并：图内剩 x / a / c 三节点，c 的两条入边都回指首等价节点 a。
        assert_eq!(graph.nodes().len(), 3);
        let c_node = graph
            .nodes()
            .iter()
            .find(|node| node.name == "c")
            .expect("c retained");
        assert!(c_node.inputs.iter().all(|edge| edge.node == a));
    });

    crate::rstest!(cse_keeps_nodes_with_distinct_inputs, [] {
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[3, 4]), Vec::new(), "x");
        let y = graph.add_node(def_shape(OpKind::Sqrt, &[3, 4]), Vec::new(), "y");
        let a = graph.add_node(
            def_shape(OpKind::Sqrt, &[3, 4]),
            vec![Edge { node: x, slot: 0 }],
            "a",
        );
        let b = graph.add_node(
            def_shape(OpKind::Sqrt, &[3, 4]),
            vec![Edge { node: y, slot: 0 }],
            "b",
        );
        graph.set_outputs(vec![Edge { node: b, slot: 0 }]);

        CommonSubexprElimination
            .run(&mut graph)
            .expect("cse runs");
        assert_eq!(graph.nodes().len(), 4);
        let retained: Vec<NodeId> = graph.nodes().iter().map(|node| node.id).collect();
        assert!(retained.contains(&a) && retained.contains(&b));
    });

    crate::rstest!(vm_if_takes_branch_on_nonzero_scalar, [] {
        let kernels = vec![
            stub_kernel(vec![fixture_f32(&[1], &[10.0])]),
            stub_kernel(vec![fixture_f32(&[1], &[20.0])]),
        ];
        let code = vec![
            VMInstruction::If { cond: 0, label: 3 },
            VMInstruction::Call { kernel: 1, inputs: vec![], outputs: vec![1] },
            VMInstruction::Goto(4),
            VMInstruction::Call { kernel: 0, inputs: vec![], outputs: vec![1] },
            VMInstruction::Ret(vec![1]),
        ];
        let exec = Executable::new(kernels, code);

        let mut taken = VMExecutor::new(fixture_cpu_ctx());
        let true_out = taken
            .run(&exec, &[fixture_f32(&[1], &[1.0])])
            .expect("nonzero takes branch");
        assert_eq!(read_f32(&true_out[0]), &[10.0]);

        let mut fallen = VMExecutor::new(fixture_cpu_ctx());
        let false_out = fallen
            .run(&exec, &[fixture_f32(&[1], &[0.0])])
            .expect("zero falls through");
        assert_eq!(read_f32(&false_out[0]), &[20.0]);
    });

    crate::rstest!(vm_if_rejects_non_scalar_condition, [] {
        let mut executor = VMExecutor::new(fixture_cpu_ctx());
        let code = vec![
            VMInstruction::If { cond: 0, label: 1 },
            VMInstruction::Ret(vec![]),
        ];
        let exec = Executable::new(Vec::new(), code);
        assert!(executor
            .run(&exec, &[fixture_f32(&[2], &[1.0, 2.0])])
            .is_err());
    });

    crate::rstest!(vm_if_missing_condition_register_rejected, [] {
        let mut executor = VMExecutor::new(fixture_cpu_ctx());
        let code = vec![VMInstruction::If { cond: 9, label: 1 }];
        let exec = Executable::new(Vec::new(), code);
        assert!(executor.run(&exec, &[]).is_err());
    });

    crate::rstest!(lower_emits_call_ret_and_runs_vm, [] {
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[1, 2]), Vec::new(), "x");
        let w = graph.add_node(def_shape(OpKind::Sqrt, &[2, 1]), Vec::new(), "w");
        graph.set_inputs(vec![Edge { node: x, slot: 0 }, Edge { node: w, slot: 0 }]);
        let mm = graph.add_node(
            def_shape(OpKind::Matmul, &[1, 1]),
            vec![Edge { node: x, slot: 0 }, Edge { node: w, slot: 0 }],
            "mm",
        );
        graph.attach_kernel(mm, stub_kernel(vec![fixture_f32(&[1, 1], &[3.0])]));
        graph.set_outputs(vec![Edge { node: mm, slot: 0 }]);

        let exec = graph.lower().expect("lower");
        assert_eq!(exec.kernels.len(), 1);
        match &exec.code()[0] {
            VMInstruction::Call { kernel, inputs, outputs } => {
                assert_eq!(*kernel, 0);
                assert_eq!(inputs, &[0, 1]);
                assert_eq!(outputs, &[2]);
            }
            _ => panic!("expected first instruction Call"),
        }
        assert!(matches!(&exec.code()[1], VMInstruction::Ret(ret) if ret.as_slice() == [2]));

        let mut executor = VMExecutor::new(fixture_cpu_ctx());
        let out = executor
            .run(
                &exec,
                &[
                    fixture_f32(&[1, 2], &[1.0, 2.0]),
                    fixture_f32(&[2, 1], &[3.0, 4.0]),
                ],
            )
            .expect("executable runs");
        assert_eq!(read_f32(&out[0]), &[3.0]);
    });

    crate::rstest!(lower_deduplicates_shared_kernel_handle, [] {
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[3, 4]), Vec::new(), "x");
        graph.set_inputs(vec![Edge { node: x, slot: 0 }]);
        let a = graph.add_node(
            def_shape(OpKind::Sqrt, &[3, 4]),
            vec![Edge { node: x, slot: 0 }],
            "a",
        );
        let b = graph.add_node(
            def_shape(OpKind::Sqrt, &[3, 4]),
            vec![Edge { node: x, slot: 0 }],
            "b",
        );
        graph.set_outputs(vec![Edge { node: b, slot: 0 }]);

        let kernel = stub_kernel(vec![fixture_f32(&[3, 4], &[1.0; 12])]);
        graph.attach_kernel(a, kernel.clone());
        graph.attach_kernel(b, kernel);

        let exec = graph.lower().expect("lower");
        assert_eq!(exec.kernels.len(), 1);
        let calls = exec
            .code()
            .iter()
            .filter(|inst| matches!(inst, VMInstruction::Call { .. }))
            .count();
        assert_eq!(calls, 2);
    });

    crate::rstest!(lower_rejects_compute_node_without_kernel, [] {
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[3, 4]), Vec::new(), "x");
        graph.set_inputs(vec![Edge { node: x, slot: 0 }]);
        let a = graph.add_node(
            def_shape(OpKind::Sqrt, &[3, 4]),
            vec![Edge { node: x, slot: 0 }],
            "a",
        );
        graph.set_outputs(vec![Edge { node: a, slot: 0 }]);

        assert!(graph.lower().is_err());
    });

    crate::rstest!(attach_selector_mounts_reference_kernel_e2e, [] {
        let registry = fixture_reference_registry();

        let mut graph = Graph::default();
        let a = graph.add_node(def_shape(OpKind::Add, &[2]), Vec::new(), "a");
        let b = graph.add_node(def_shape(OpKind::Add, &[2]), Vec::new(), "b");
        graph.set_inputs(vec![Edge { node: a, slot: 0 }, Edge { node: b, slot: 0 }]);
        let add = graph.add_node(
            def_shape(OpKind::Add, &[2]),
            vec![Edge { node: a, slot: 0 }, Edge { node: b, slot: 0 }],
            "add",
        );
        graph.set_outputs(vec![Edge { node: add, slot: 0 }]);

        attach_cpu(&mut graph, &registry).expect("selector mounts reference kernels");

        let exec = graph.lower().expect("lower");
        assert_eq!(exec.kernels.len(), 1);

        let ta = fixture_f32(&[2], &[1.0, 2.0]);
        let tb = fixture_f32(&[2], &[3.0, 4.0]);
        let mut executor = VMExecutor::new(fixture_cpu_ctx());
        let out = executor
            .run(&exec, &[ta.clone(), tb.clone()])
            .expect("e2e executable runs");

        let reference = registry
            .run(OpKind::Add, &fixture_cpu_ctx(), &[ta, tb], MemoryLayout::RowMajor)
            .expect("reference path runs");
        assert_close(
            &read_f32(&out[0]),
            &read_f32(&reference[0]),
            1e-5,
            "graph vm vs reference add",
        );
    });

    /// 扫描指令流引用到的最大寄存器号；无寄存器引用时返回 `None`。
    fn max_register(code: &[VMInstruction]) -> Option<usize> {
        let mut slots: Vec<usize> = Vec::new();
        for inst in code {
            match inst {
                VMInstruction::Call {
                    inputs, outputs, ..
                } => {
                    slots.extend(inputs);
                    slots.extend(outputs);
                }
                VMInstruction::LoadConst { output, .. } => slots.push(*output),
                VMInstruction::Ret(slots_ref) => slots.extend(slots_ref),
                VMInstruction::If { cond, .. } => slots.push(*cond),
                VMInstruction::Goto(_) => {}
            }
        }
        slots.iter().copied().max()
    }

    crate::rstest!(lower_reuses_dead_slots_along_linear_chain, [] {
        let registry = fixture_reference_registry();
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Add, &[3]), Vec::new(), "x");
        let c1 = graph.add_constant_node("c1", fixture_f32(&[3], &[1.0, 1.0, 1.0]));
        let c2 = graph.add_constant_node("c2", fixture_f32(&[3], &[2.0, 2.0, 2.0]));
        let c3 = graph.add_constant_node("c3", fixture_f32(&[3], &[3.0, 3.0, 3.0]));
        let a1 = graph.add_node(
            def_shape(OpKind::Add, &[3]),
            vec![Edge { node: x, slot: 0 }, Edge { node: c1, slot: 0 }],
            "a1",
        );
        let a2 = graph.add_node(
            def_shape(OpKind::Add, &[3]),
            vec![Edge { node: a1, slot: 0 }, Edge { node: c2, slot: 0 }],
            "a2",
        );
        let a3 = graph.add_node(
            def_shape(OpKind::Add, &[3]),
            vec![Edge { node: a2, slot: 0 }, Edge { node: c3, slot: 0 }],
            "a3",
        );
        graph.set_inputs(vec![Edge { node: x, slot: 0 }]);
        graph.set_outputs(vec![Edge { node: a3, slot: 0 }]);

        attach_cpu(&mut graph, &registry).expect("selector mounts reference kernels");

        let exec = graph.lower().expect("lower");
        // 不复用时 7 个节点占 0..6 共 7 槽；死槽复用后峰值应明显低于累计节点数。
        let peak = max_register(exec.code()).expect("code references registers");
        assert!(peak < 6, "dead slots reused, peak register {peak}");

        let input = fixture_f32(&[3], &[1.0, 2.0, 3.0]);
        let mut executor = VMExecutor::new(fixture_cpu_ctx());
        let out = executor
            .run(&exec, &[input])
            .expect("reused-slots executable runs");
        // a1=x+1, a2=a1+2, a3=a2+3 → [7,8,9]。
        assert_close(&read_f32(&out[0]), &[7.0, 8.0, 9.0], 1e-5, "reused chain result");
    });

    /// 取第 `index` 条 `Call` 指令的首输出槽（`LoadConst` 不计入）。
    fn call_output_at(code: &[VMInstruction], index: usize) -> Option<usize> {
        code.iter()
            .filter_map(|inst| match inst {
                VMInstruction::Call { outputs, .. } => outputs.first().copied(),
                _ => None,
            })
            .nth(index)
    }

    crate::rstest!(lower_coloring_keeps_live_branches_on_distinct_slots, [] {
        let registry = fixture_reference_registry();
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Add, &[2]), Vec::new(), "x");
        let c1 = graph.add_constant_node("c1", fixture_f32(&[2], &[2.0, 2.0]));
        let c2 = graph.add_constant_node("c2", fixture_f32(&[2], &[3.0, 3.0]));
        // 并行两分支 a、b 在汇合前同时活跃，干涉区间不得共槽。
        let a = graph.add_node(
            def_shape(OpKind::Add, &[2]),
            vec![Edge { node: x, slot: 0 }, Edge { node: c1, slot: 0 }],
            "a",
        );
        let b = graph.add_node(
            def_shape(OpKind::Add, &[2]),
            vec![Edge { node: x, slot: 0 }, Edge { node: c2, slot: 0 }],
            "b",
        );
        let c = graph.add_node(
            def_shape(OpKind::Add, &[2]),
            vec![Edge { node: a, slot: 0 }, Edge { node: b, slot: 0 }],
            "c",
        );
        graph.set_inputs(vec![Edge { node: x, slot: 0 }]);
        graph.set_outputs(vec![Edge { node: c, slot: 0 }]);

        attach_cpu(&mut graph, &registry).expect("selector mounts reference kernels");

        let exec = graph.lower().expect("lower");
        let a_slot = call_output_at(exec.code(), 0).expect("a call output");
        let b_slot = call_output_at(exec.code(), 1).expect("b call output");
        let c_slot = call_output_at(exec.code(), 2).expect("c call output");
        assert_ne!(a_slot, b_slot, "live parallel branches must not share a slot");
        // 汇合输出定义时两分支仍存活，其槽位不得与任一存活分支共槽。
        assert_ne!(c_slot, a_slot, "join output stays clear of live branch a");
        assert_ne!(c_slot, b_slot, "join output stays clear of live branch b");

        let input = fixture_f32(&[2], &[1.0, 1.0]);
        let mut executor = VMExecutor::new(fixture_cpu_ctx());
        let out = executor
            .run(&exec, &[input])
            .expect("colored executable runs");
        // a=x+2=[3,3], b=x+3=[4,4], c=a+b=[7,7]。
        assert_close(&read_f32(&out[0]), &[7.0, 7.0], 1e-5, "colored branch result");
    });

    crate::rstest!(attach_selector_rejects_unregistered_kind, [] {
        let registry = fixture_reference_registry();
        let mut graph = Graph::default();
        let a = graph.add_node(def_shape(OpKind::Sqrt, &[2]), Vec::new(), "a");
        graph.set_inputs(vec![Edge { node: a, slot: 0 }]);
        let missing = graph.add_node(
            def_shape(OpKind::Custom("absent_kernel".into()), &[2]),
            vec![Edge { node: a, slot: 0 }],
            "missing",
        );
        graph.set_outputs(vec![Edge { node: missing, slot: 0 }]);

        let result = attach_cpu(&mut graph, &registry);
        assert!(result.is_err(), "unregistered kind must reject at attach");
    });

    crate::rstest!(lower_loads_constant_into_frame_and_runs, [] {
        let registry = fixture_reference_registry();
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Add, &[2]), Vec::new(), "x");
        graph.set_inputs(vec![Edge { node: x, slot: 0 }]);
        let w = graph.add_constant_node("w", fixture_f32(&[2], &[3.0, 4.0]));
        let add = graph.add_node(
            def_shape(OpKind::Add, &[2]),
            vec![Edge { node: x, slot: 0 }, Edge { node: w, slot: 0 }],
            "add",
        );
        graph.set_outputs(vec![Edge { node: add, slot: 0 }]);

        attach_cpu(&mut graph, &registry).expect("selector mounts reference kernels");

        let exec = graph.lower().expect("lower");
        // 常量叶节点不入内核表：表内只有 Add 参考内核。
        assert_eq!(exec.kernels.len(), 1);
        assert!(
            exec.code()
                .iter()
                .any(|inst| matches!(inst, VMInstruction::LoadConst { .. })),
            "a LoadConst instruction is emitted"
        );

        let tx = fixture_f32(&[2], &[1.0, 2.0]);
        let tw = fixture_f32(&[2], &[3.0, 4.0]);
        let mut executor = VMExecutor::new(fixture_cpu_ctx());
        let inputs = [tx.clone()];
        let out = executor
            .run(&exec, &inputs)
            .expect("constant-backed graph runs");

        let reference = registry
            .run(OpKind::Add, &fixture_cpu_ctx(), &[tx, tw], MemoryLayout::RowMajor)
            .expect("reference path runs");
        assert_close(
            &read_f32(&out[0]),
            &read_f32(&reference[0]),
            1e-5,
            "graph const add vs reference",
        );
    });

    crate::rstest!(vm_load_constant_missing_entry_rejected, [] {
        let mut executor = VMExecutor::new(fixture_cpu_ctx());
        let code = vec![VMInstruction::LoadConst {
            constant: "ghost".into(),
            output: 0,
        }];
        let exec = Executable::new(Vec::new(), code);
        assert!(executor.run(&exec, &[]).is_err());
    });

    crate::rstest!(constant_folding_collapses_all_constant_binary_node, [] {
        let registry = fixture_reference_registry();
        let mut graph = Graph::default();
        let a = graph.add_constant_node("a", fixture_f32(&[2], &[1.0, 2.0]));
        let b = graph.add_constant_node("b", fixture_f32(&[2], &[3.0, 4.0]));
        let add = graph.add_node(
            def_shape(OpKind::Add, &[2]),
            vec![Edge { node: a, slot: 0 }, Edge { node: b, slot: 0 }],
            "add",
        );
        graph.set_outputs(vec![Edge { node: add, slot: 0 }]);
        attach_cpu(&mut graph, &registry).expect("selector mounts kernels");

        ConstantFolding::new(fixture_cpu_ctx())
            .run(&mut graph)
            .expect("fold constants");

        let exec = graph.lower().expect("lower folded graph");
        // 全常量节点被折叠为常量叶：无 Call 内核，仅载入折叠产物。
        assert!(exec.kernels.is_empty(), "folded graph keeps no call kernel");
        assert!(
            exec.code()
                .iter()
                .any(|inst| matches!(inst, VMInstruction::LoadConst { .. }))
        );
        let mut executor = VMExecutor::new(fixture_cpu_ctx());
        let out = executor.run(&exec, &[]).expect("folded graph runs");
        assert_close(&read_f32(&out[0]), &[4.0, 6.0], 1e-5, "folded add");
    });

    crate::rstest!(constant_folding_keeps_node_with_runtime_input, [] {
        let registry = fixture_reference_registry();
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Add, &[2]), Vec::new(), "x");
        let w = graph.add_constant_node("w", fixture_f32(&[2], &[3.0, 4.0]));
        let add = graph.add_node(
            def_shape(OpKind::Add, &[2]),
            vec![Edge { node: x, slot: 0 }, Edge { node: w, slot: 0 }],
            "add",
        );
        graph.set_inputs(vec![Edge { node: x, slot: 0 }]);
        graph.set_outputs(vec![Edge { node: add, slot: 0 }]);
        attach_cpu(&mut graph, &registry).expect("selector mounts kernels");

        ConstantFolding::new(fixture_cpu_ctx())
            .run(&mut graph)
            .expect("fold pass no-op on runtime input");

        let exec = graph.lower().expect("lower");
        // 运行期入边非常量：Add 节点保留为 Call，不被折叠。
        assert_eq!(exec.kernels.len(), 1);
    });

    crate::rstest!(constant_folding_chains_unary_then_binary_constants, [] {
        let registry = fixture_reference_registry();
        let mut graph = Graph::default();
        let c = graph.add_constant_node("c", fixture_f32(&[1], &[4.0]));
        let s = graph.add_node(
            def_shape(OpKind::Sqrt, &[1]),
            vec![Edge { node: c, slot: 0 }],
            "sqrt",
        );
        let d = graph.add_constant_node("d", fixture_f32(&[1], &[1.0]));
        let add = graph.add_node(
            def_shape(OpKind::Add, &[1]),
            vec![Edge { node: s, slot: 0 }, Edge { node: d, slot: 0 }],
            "add",
        );
        graph.set_outputs(vec![Edge { node: add, slot: 0 }]);
        attach_cpu(&mut graph, &registry).expect("selector mounts kernels");

        ConstantFolding::new(fixture_cpu_ctx())
            .run(&mut graph)
            .expect("fold chain");

        let exec = graph.lower().expect("lower folded chain");
        assert!(exec.kernels.is_empty(), "chain folded to constants");
        let mut executor = VMExecutor::new(fixture_cpu_ctx());
        let out = executor.run(&exec, &[]).expect("folded chain runs");
        // sqrt(4)=2，2+1=3。
        assert_close(&read_f32(&out[0]), &[3.0], 1e-5, "folded chain");
    });

    // ── 逐元素融合与内存规划 ────────────────────────────────────────────────

    // 2×3 + [3] 广播 → Silu 的标准 bias+act 形态；融合后图内只剩两个占位与一个复合节点。
    crate::rstest!(fusion_collapses_add_silu_chain, [] {
        let registry = fixture_reference_registry();
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Add, &[2, 3]), Vec::new(), "x");
        let b = graph.add_node(def_shape(OpKind::Add, &[3]), Vec::new(), "b");
        let add = graph.add_node(
            def_shape(OpKind::Add, &[2, 3]),
            vec![Edge { node: x, slot: 0 }, Edge { node: b, slot: 0 }],
            "add",
        );
        let act = graph.add_node(
            def_shape(OpKind::Silu, &[2, 3]),
            vec![Edge { node: add, slot: 0 }],
            "act",
        );
        graph.set_inputs(vec![Edge { node: x, slot: 0 }, Edge { node: b, slot: 0 }]);
        graph.set_input_shapes(vec![Shape::new(&[2, 3]), Shape::new(&[3])]);
        graph.set_outputs(vec![Edge { node: act, slot: 0 }]);
        attach_cpu(&mut graph, &registry).expect("selector mounts reference kernels");

        let exec_before = graph.lower().expect("lower unfused");
        let mut fused = graph.clone();
        VisitorPass::new(Box::new(FusionPass))
            .run(&mut fused)
            .expect("fusion runs");
        fused.validate().expect("fused graph validates");
        assert_eq!(fused.nodes().len(), 3, "two placeholders + one fused node");
        let exec_after = fused.lower().expect("lower fused");

        let xv = fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let bv = fixture_f32(&[3], &[0.5, 0.5, 0.5]);
        let mut vm = VMExecutor::new(fixture_cpu_ctx());
        let out_before = vm
            .run(&exec_before, &[xv.clone(), bv.clone()])
            .expect("run unfused");
        let out_after = vm.run(&exec_after, &[xv, bv]).expect("run fused");
        assert_eq!(out_after[0].shape().dims(), &[2, 3]);
        assert_close(
            &read_f32(&out_before[0]),
            &read_f32(&out_after[0]),
            1e-5,
            "fusion parity",
        );
    });

    // 三阶段链 Add→Mul→Gelu 折叠为单一节点；侧输入同形 2D。
    crate::rstest!(fusion_collapses_three_stage_chain, [] {
        let registry = fixture_reference_registry();
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Add, &[2, 3]), Vec::new(), "x");
        let b = graph.add_node(def_shape(OpKind::Add, &[2, 3]), Vec::new(), "b");
        let c = graph.add_node(def_shape(OpKind::Mul, &[2, 3]), Vec::new(), "c");
        let add = graph.add_node(
            def_shape(OpKind::Add, &[2, 3]),
            vec![Edge { node: x, slot: 0 }, Edge { node: b, slot: 0 }],
            "add",
        );
        let mul = graph.add_node(
            def_shape(OpKind::Mul, &[2, 3]),
            vec![Edge { node: add, slot: 0 }, Edge { node: c, slot: 0 }],
            "mul",
        );
        let act = graph.add_node(
            def_shape(OpKind::Gelu, &[2, 3]),
            vec![Edge { node: mul, slot: 0 }],
            "act",
        );
        graph.set_inputs(vec![
            Edge { node: x, slot: 0 },
            Edge { node: b, slot: 0 },
            Edge { node: c, slot: 0 },
        ]);
        graph.set_input_shapes(vec![
            Shape::new(&[2, 3]),
            Shape::new(&[2, 3]),
            Shape::new(&[2, 3]),
        ]);
        graph.set_outputs(vec![Edge { node: act, slot: 0 }]);
        attach_cpu(&mut graph, &registry).expect("selector mounts reference kernels");

        let exec_before = graph.lower().expect("lower unfused");
        let mut fused = graph.clone();
        VisitorPass::new(Box::new(FusionPass))
            .run(&mut fused)
            .expect("fusion runs");
        fused.validate().expect("fused graph validates");
        assert_eq!(fused.nodes().len(), 4, "three placeholders + one fused node");

        let xv = fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let bv = fixture_f32(&[2, 3], &[0.5; 6]);
        let cv = fixture_f32(&[2, 3], &[2.0; 6]);
        let mut vm = VMExecutor::new(fixture_cpu_ctx());
        let out_before = vm
            .run(&exec_before, &[xv.clone(), bv.clone(), cv.clone()])
            .expect("run unfused");
        let out_after = vm
            .run(&fused.lower().expect("lower fused"), &[xv, bv, cv])
            .expect("run fused");
        assert_close(
            &read_f32(&out_before[0]),
            &read_f32(&out_after[0]),
            1e-5,
            "three-stage fusion parity",
        );
    });

    // 中间输出被两处消费（silu 与 gelu 分流）：链不可折叠，图保持原样。
    crate::rstest!(fusion_skips_shared_intermediate, [] {
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Add, &[2, 3]), Vec::new(), "x");
        let add = graph.add_node(
            def_shape(OpKind::Add, &[2, 3]),
            vec![Edge { node: x, slot: 0 }, Edge { node: x, slot: 0 }],
            "add",
        );
        let s1 = graph.add_node(
            def_shape(OpKind::Silu, &[2, 3]),
            vec![Edge { node: add, slot: 0 }],
            "s1",
        );
        let s2 = graph.add_node(
            def_shape(OpKind::Gelu, &[2, 3]),
            vec![Edge { node: add, slot: 0 }],
            "s2",
        );
        graph.set_inputs(vec![Edge { node: x, slot: 0 }]);
        graph.set_input_shapes(vec![Shape::new(&[2, 3])]);
        graph.set_outputs(vec![Edge { node: s1, slot: 0 }, Edge { node: s2, slot: 0 }]);

        let mut fused = graph.clone();
        VisitorPass::new(Box::new(FusionPass))
            .run(&mut fused)
            .expect("fusion runs");
        assert_eq!(fused.nodes().len(), 4, "shared intermediate blocks fusion");
    });

    // 1D 数据边超出 DSL 宿主绑定形状边界：不融合，图保持原样。
    // GEMM epilogue 深融：matmul → bias Add（1×n 广播）→ Silu 折叠为单 DSL 复合内核，
    // 融合前后 VM 执行逐元素一致。
    crate::rstest!(fusion_gemm_bias_act_matches_unfused_vm, [] {
        let registry = fixture_reference_registry();
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[2, 3]), Vec::new(), "x");
        let w = graph.add_node(def_shape(OpKind::Sqrt, &[3, 2]), Vec::new(), "w");
        let b = graph.add_node(def_shape(OpKind::Add, &[2]), Vec::new(), "b");
        let mm = graph.add_node(
            def_shape(OpKind::Matmul, &[2, 2]),
            vec![Edge { node: x, slot: 0 }, Edge { node: w, slot: 0 }],
            "mm",
        );
        let add = graph.add_node(
            def_shape(OpKind::Add, &[2, 2]),
            vec![Edge { node: mm, slot: 0 }, Edge { node: b, slot: 0 }],
            "add",
        );
        let act = graph.add_node(
            def_shape(OpKind::Silu, &[2, 2]),
            vec![Edge { node: add, slot: 0 }],
            "act",
        );
        graph.set_inputs(vec![
            Edge { node: x, slot: 0 },
            Edge { node: w, slot: 0 },
            Edge { node: b, slot: 0 },
        ]);
        graph.set_input_shapes(vec![
            Shape::new(&[2, 3]),
            Shape::new(&[3, 2]),
            Shape::new(&[2]),
        ]);
        graph.set_outputs(vec![Edge { node: act, slot: 0 }]);
        attach_cpu(&mut graph, &registry).expect("selector mounts reference kernels");

        let exec_before = graph.lower().expect("lower unfused");
        let mut fused = graph.clone();
        VisitorPass::new(Box::new(FusionPass))
            .run(&mut fused)
            .expect("fusion runs");
        fused.validate().expect("fused graph validates");
        assert_eq!(fused.nodes().len(), 4, "three placeholders + one fused gemm node");
        let exec_after = fused.lower().expect("lower fused");

        let xv = fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let wv = fixture_f32(&[3, 2], &[0.5, -1.0, 0.25, 2.0, -0.5, 0.75]);
        let bv = fixture_f32(&[2], &[0.1, -0.2]);
        let mut vm = VMExecutor::new(fixture_cpu_ctx());
        let out_before = vm
            .run(&exec_before, &[xv.clone(), wv.clone(), bv.clone()])
            .expect("run unfused");
        let out_after = vm.run(&exec_after, &[xv, wv, bv]).expect("run fused");
        assert_eq!(out_after[0].shape().dims(), &[2, 2]);
        assert_close(
            &read_f32(&out_before[0]),
            &read_f32(&out_after[0]),
            1e-5,
            "gemm epilogue fusion parity",
        );
    });

    // GEMM epilogue 深融无 bias 变体：matmul → Gelu 两节点链。
    crate::rstest!(fusion_gemm_act_without_bias_matches_unfused, [] {
        let registry = fixture_reference_registry();
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[2, 3]), Vec::new(), "x");
        let w = graph.add_node(def_shape(OpKind::Sqrt, &[3, 2]), Vec::new(), "w");
        let mm = graph.add_node(
            def_shape(OpKind::Matmul, &[2, 2]),
            vec![Edge { node: x, slot: 0 }, Edge { node: w, slot: 0 }],
            "mm",
        );
        let act = graph.add_node(
            def_shape(OpKind::Gelu, &[2, 2]),
            vec![Edge { node: mm, slot: 0 }],
            "act",
        );
        graph.set_inputs(vec![
            Edge { node: x, slot: 0 },
            Edge { node: w, slot: 0 },
        ]);
        graph.set_input_shapes(vec![Shape::new(&[2, 3]), Shape::new(&[3, 2])]);
        graph.set_outputs(vec![Edge { node: act, slot: 0 }]);
        attach_cpu(&mut graph, &registry).expect("selector mounts reference kernels");

        let exec_before = graph.lower().expect("lower unfused");
        let mut fused = graph.clone();
        VisitorPass::new(Box::new(FusionPass))
            .run(&mut fused)
            .expect("fusion runs");
        assert_eq!(fused.nodes().len(), 3, "two placeholders + one fused gemm node");
        let exec_after = fused.lower().expect("lower fused");

        let xv = fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let wv = fixture_f32(&[3, 2], &[0.5, -1.0, 0.25, 2.0, -0.5, 0.75]);
        let mut vm = VMExecutor::new(fixture_cpu_ctx());
        let out_before = vm
            .run(&exec_before, &[xv.clone(), wv.clone()])
            .expect("run unfused");
        let out_after = vm.run(&exec_after, &[xv, wv]).expect("run fused");
        assert_close(
            &read_f32(&out_before[0]),
            &read_f32(&out_after[0]),
            1e-5,
            "gemm+act fusion parity",
        );
    });

    // 负例：matmul 输出被两个消费者共享，epilogue 链不可证唯一，保持原样。
    crate::rstest!(fusion_skips_matmul_with_shared_consumers, [] {
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[2, 3]), Vec::new(), "x");
        let w = graph.add_node(def_shape(OpKind::Sqrt, &[3, 2]), Vec::new(), "w");
        let mm = graph.add_node(
            def_shape(OpKind::Matmul, &[2, 2]),
            vec![Edge { node: x, slot: 0 }, Edge { node: w, slot: 0 }],
            "mm",
        );
        let s1 = graph.add_node(
            def_shape(OpKind::Silu, &[2, 2]),
            vec![Edge { node: mm, slot: 0 }],
            "s1",
        );
        let s2 = graph.add_node(
            def_shape(OpKind::Gelu, &[2, 2]),
            vec![Edge { node: mm, slot: 0 }],
            "s2",
        );
        graph.set_inputs(vec![
            Edge { node: x, slot: 0 },
            Edge { node: w, slot: 0 },
        ]);
        graph.set_input_shapes(vec![Shape::new(&[2, 3]), Shape::new(&[3, 2])]);
        graph.set_outputs(vec![
            Edge { node: s1, slot: 0 },
            Edge { node: s2, slot: 0 },
        ]);

        let mut fused = graph.clone();
        VisitorPass::new(Box::new(FusionPass))
            .run(&mut fused)
            .expect("fusion runs");
        assert_eq!(fused.nodes().len(), 5, "shared matmul output blocks fusion");
    });

    // 生产优化流水线（死分支 → CSE → 逐元素/GEMM 融合）语义保持：执行一致且节点数下降。
    crate::rstest!(optimize_graph_pipeline_keeps_semantics, [] {
        let registry = fixture_reference_registry();
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[2, 3]), Vec::new(), "x");
        let w = graph.add_node(def_shape(OpKind::Sqrt, &[3, 2]), Vec::new(), "w");
        let b = graph.add_node(def_shape(OpKind::Add, &[2]), Vec::new(), "b");
        let mm = graph.add_node(
            def_shape(OpKind::Matmul, &[2, 2]),
            vec![Edge { node: x, slot: 0 }, Edge { node: w, slot: 0 }],
            "mm",
        );
        let add = graph.add_node(
            def_shape(OpKind::Add, &[2, 2]),
            vec![Edge { node: mm, slot: 0 }, Edge { node: b, slot: 0 }],
            "add",
        );
        let act = graph.add_node(
            def_shape(OpKind::Silu, &[2, 2]),
            vec![Edge { node: add, slot: 0 }],
            "act",
        );
        // 死分支：消费 x 但输出无任何消费者，DCE 应回收。
        let _dead = graph.add_node(
            def_shape(OpKind::Gelu, &[2, 3]),
            vec![Edge { node: x, slot: 0 }],
            "dead",
        );
        graph.set_inputs(vec![
            Edge { node: x, slot: 0 },
            Edge { node: w, slot: 0 },
            Edge { node: b, slot: 0 },
        ]);
        graph.set_input_shapes(vec![
            Shape::new(&[2, 3]),
            Shape::new(&[3, 2]),
            Shape::new(&[2]),
        ]);
        graph.set_outputs(vec![Edge { node: act, slot: 0 }]);
        attach_cpu(&mut graph, &registry).expect("selector mounts reference kernels");

        let exec_before = graph.lower().expect("lower unoptimized");
        let before_nodes = graph.nodes().len();
        let mut optimized = graph.clone();
        optimize_graph(&mut optimized).expect("optimize pipeline runs");
        optimized.validate().expect("optimized graph validates");
        assert!(
            optimized.nodes().len() < before_nodes,
            "dead branch + fusion shrink the graph"
        );
        let exec_after = optimized.lower().expect("lower optimized");

        let xv = fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let wv = fixture_f32(&[3, 2], &[0.5, -1.0, 0.25, 2.0, -0.5, 0.75]);
        let bv = fixture_f32(&[2], &[0.1, -0.2]);
        let mut vm = VMExecutor::new(fixture_cpu_ctx());
        let out_before = vm
            .run(&exec_before, &[xv.clone(), wv.clone(), bv.clone()])
            .expect("run unoptimized");
        let out_after = vm.run(&exec_after, &[xv, wv, bv]).expect("run optimized");
        assert_close(
            &read_f32(&out_before[0]),
            &read_f32(&out_after[0]),
            1e-5,
            "optimize pipeline parity",
        );
    });

    // 基准（--ignored，手动取证）：GEMM epilogue 深融前后 VM 执行吞吐对照。
    // `cargo test --release --lib graph::tests::bench_gemm_epilogue_fusion -- --ignored`
    #[test]
    #[ignore]
    fn bench_gemm_epilogue_fusion() {
        use std::time::Instant;
        let registry = fixture_reference_registry();
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[64, 128]), Vec::new(), "x");
        let w = graph.add_node(def_shape(OpKind::Sqrt, &[128, 64]), Vec::new(), "w");
        let b = graph.add_node(def_shape(OpKind::Add, &[64]), Vec::new(), "b");
        let mm = graph.add_node(
            def_shape(OpKind::Matmul, &[64, 64]),
            vec![Edge { node: x, slot: 0 }, Edge { node: w, slot: 0 }],
            "mm",
        );
        let add = graph.add_node(
            def_shape(OpKind::Add, &[64, 64]),
            vec![Edge { node: mm, slot: 0 }, Edge { node: b, slot: 0 }],
            "add",
        );
        let act = graph.add_node(
            def_shape(OpKind::Silu, &[64, 64]),
            vec![Edge { node: add, slot: 0 }],
            "act",
        );
        graph.set_inputs(vec![
            Edge { node: x, slot: 0 },
            Edge { node: w, slot: 0 },
            Edge { node: b, slot: 0 },
        ]);
        graph.set_input_shapes(vec![
            Shape::new(&[64, 128]),
            Shape::new(&[128, 64]),
            Shape::new(&[64]),
        ]);
        graph.set_outputs(vec![Edge { node: act, slot: 0 }]);
        attach_cpu(&mut graph, &registry).expect("mount kernels");

        let mut fused = graph.clone();
        VisitorPass::new(Box::new(FusionPass))
            .run(&mut fused)
            .expect("fusion runs");
        let exec_u = graph.lower().expect("lower unfused");
        let exec_f = fused.lower().expect("lower fused");
        let xv = fixture_f32(&[64, 128], &vec![1.0; 64 * 128]);
        let wv = fixture_f32(&[128, 64], &vec![0.5; 128 * 64]);
        let bv = fixture_f32(&[64], &vec![0.1; 64]);
        let rounds = 500u32;
        let mut vm = VMExecutor::new(fixture_cpu_ctx());
        let t0 = Instant::now();
        for _ in 0..rounds {
            vm.run(&exec_u, &[xv.clone(), wv.clone(), bv.clone()])
                .expect("run unfused");
        }
        let unfused_us = t0.elapsed().as_micros() / u128::from(rounds);
        let t1 = Instant::now();
        for _ in 0..rounds {
            vm.run(&exec_f, &[xv.clone(), wv.clone(), bv.clone()])
                .expect("run fused");
        }
        let fused_us = t1.elapsed().as_micros() / u128::from(rounds);
        eprintln!(
            "[gemm-epilogue] unfused={unfused_us}us fused={fused_us}us speedup={:.2}x",
            unfused_us as f64 / fused_us.max(1) as f64
        );
    }

    crate::rstest!(fusion_skips_rank1_chain, [] {
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Silu, &[4]), Vec::new(), "x");
        let s1 = graph.add_node(
            def_shape(OpKind::Silu, &[4]),
            vec![Edge { node: x, slot: 0 }],
            "s1",
        );
        let s2 = graph.add_node(
            def_shape(OpKind::Silu, &[4]),
            vec![Edge { node: s1, slot: 0 }],
            "s2",
        );
        graph.set_inputs(vec![Edge { node: x, slot: 0 }]);
        graph.set_input_shapes(vec![Shape::new(&[4])]);
        graph.set_outputs(vec![Edge { node: s2, slot: 0 }]);

        let mut fused = graph.clone();
        VisitorPass::new(Box::new(FusionPass))
            .run(&mut fused)
            .expect("fusion runs");
        assert_eq!(fused.nodes().len(), 3, "rank-1 chain stays unfused");
    });

    // 内存规划器：链式消费的活跃区间贪心复用——峰值槽位只比输入帧多一档。
    crate::rstest!(memory_plan_reuses_slots_along_linear_chain, [] {
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Add, &[3]), Vec::new(), "x");
        let a1 = graph.add_node(
            def_shape(OpKind::Add, &[3]),
            vec![Edge { node: x, slot: 0 }, Edge { node: x, slot: 0 }],
            "a1",
        );
        let a2 = graph.add_node(
            def_shape(OpKind::Add, &[3]),
            vec![Edge { node: a1, slot: 0 }, Edge { node: x, slot: 0 }],
            "a2",
        );
        let a3 = graph.add_node(
            def_shape(OpKind::Add, &[3]),
            vec![Edge { node: a2, slot: 0 }, Edge { node: x, slot: 0 }],
            "a3",
        );
        graph.set_inputs(vec![Edge { node: x, slot: 0 }]);
        graph.set_outputs(vec![Edge { node: a3, slot: 0 }]);

        let plan = plan_memory(&graph).expect("plan");
        // 输入帧 1 槽 + 两档输出槽交替复用：a2 分配时 a1 边尚未到回收点（a2 正在读它），
        // a3 分配时 a1 槽已回收，故峰值 = 1 + 2；a1 与 a3 共槽。
        assert_eq!(plan.peak, 3, "linear chain peak");
        assert_eq!(
            plan.slots[&Edge { node: a1, slot: 0 }],
            plan.slots[&Edge { node: a3, slot: 0 }],
            "interval-disjoint outputs share one slot"
        );
    });

    // 融合内核设备执行（真机取证）：同一融合图在 GPU 上下文走 DSL 设备映像
    // （桥缓冲 + 按编号内核），CPU 上下文走宿主解释器，输出逐元素对拍。
    // 桥缺省 / 无设备时 GPU 上下文自动回退宿主（诚实降级），本用例同样全绿。
    #[cfg(any(feature = "cuda", feature = "musa"))]
    crate::rstest!(fused_kernel_device_execution_matches_host, [] {
        use crate::context::Context;
        use crate::identity::{Framework, Vendor};
        let stack = super::fused_stack();
        let Some(_native) = crate::device::driver::native::ctx(stack) else { return };
        // 无 bias 链（matmul → Silu，全同长）：设备映像可完整执行（sgemm_idx + 逐元素），
        // 不经广播降级，直接验证设备路径。
        let registry = fixture_reference_registry();
        let mut graph = Graph::default();
        let x = graph.add_node(def_shape(OpKind::Sqrt, &[2, 3]), Vec::new(), "x");
        let w = graph.add_node(def_shape(OpKind::Sqrt, &[3, 2]), Vec::new(), "w");
        let mm = graph.add_node(
            def_shape(OpKind::Matmul, &[2, 2]),
            vec![Edge { node: x, slot: 0 }, Edge { node: w, slot: 0 }],
            "mm",
        );
        let act = graph.add_node(
            def_shape(OpKind::Silu, &[2, 2]),
            vec![Edge { node: mm, slot: 0 }],
            "act",
        );
        graph.set_inputs(vec![
            Edge { node: x, slot: 0 },
            Edge { node: w, slot: 0 },
        ]);
        graph.set_input_shapes(vec![Shape::new(&[2, 3]), Shape::new(&[3, 2])]);
        graph.set_outputs(vec![Edge { node: act, slot: 0 }]);
        attach_cpu(&mut graph, &registry).expect("selector mounts reference kernels");
        let mut fused = graph.clone();
        VisitorPass::new(Box::new(FusionPass))
            .run(&mut fused)
            .expect("fusion runs");
        fused.validate().expect("fused graph validates");
        let exec_after = fused.lower().expect("lower fused");
        let xv = fixture_f32(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let wv = fixture_f32(&[3, 2], &[0.5, -1.0, 0.25, 2.0, -0.5, 0.75]);
        let vendor = if stack == "cuda" { "nvidia" } else { "mthreads" };
        let gpu_ctx = Context::new(
            DeviceId::gpu(Vendor::new(vendor), 0),
            Framework::from_name(stack).expect("stack"),
        );
        let mut vm_gpu = VMExecutor::new(gpu_ctx);
        let out_dev = vm_gpu
            .run(&exec_after, &[xv.clone(), wv.clone()])
            .expect("run fused on device");
        let mut vm_cpu = VMExecutor::new(fixture_cpu_ctx());
        let out_host = vm_cpu.run(&exec_after, &[xv, wv]).expect("run fused on host");
        assert_close(
            &read_f32(&out_dev[0]),
            &read_f32(&out_host[0]),
            1e-3,
            "fused kernel device vs host",
        );
    });
}
