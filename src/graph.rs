//! 计算图 IR 与执行器。
//!
//! 参照 TVM Relax（图级 IR 描述算子与数据流）+ Relax VM（寄存器式解释器，
//! Call/Ret/Goto/If 四类 opcode，自身不做数学计算，只把工作派给编译好的内核）：
//! - [`Graph`]：节点 = 算子，边 = 张量值；常量与输入输出显式登记。
//! - [`PassPipeline`]：融合、布局提升、常量折叠、内存规划等优化按序落地。
//! - [`Executable`]：编译产物（内核索引 + 指令流 + 常量）。
//! - [`VMExecutor`]：寄存器帧上执行指令流。

use crate::pipeline::context::Context;
use crate::pipeline::dispatch::{Dispatcher, Kernel};
use crate::prof::operator::OpDef;
use crate::std::error::Result;
use crate::tensor::TensorView;
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeId(usize);

/// 图边：某节点的第 `slot` 个输出。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Edge {
    pub node: NodeId,
    pub slot: usize,
}

/// 图节点：算子定义 + 入边 + 出边槽位。
#[derive(Clone, Debug)]
pub struct Node {
    pub id: NodeId,
    pub name: String,
    pub def: OpDef,
    pub inputs: Vec<Edge>,
    pub outputs: Vec<usize>,
}

/// 图级 IRModule。
#[derive(Clone, Debug, Default)]
pub struct Graph {
    nodes: Vec<Node>,
    inputs: Vec<Edge>,
    outputs: Vec<Edge>,
    constants: HashMap<String, TensorView>,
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
        });
        id
    }

    pub fn set_inputs(&mut self, inputs: Vec<Edge>) {
        self.inputs = inputs;
    }

    pub fn set_outputs(&mut self, outputs: Vec<Edge>) {
        self.outputs = outputs;
    }

    pub fn add_constant(&mut self, name: impl Into<String>, value: TensorView) {
        self.constants.insert(name.into(), value);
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

    /// 拓扑排序（骨架：按节点编号已满足构造序；含环校验留给 Pass）。
    pub fn topo_order(&self) -> Vec<NodeId> {
        self.nodes.iter().map(|n| n.id).collect()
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

/// VM 指令 opcode（对齐 Relax VM：只做编排，不算数学）。
#[derive(Clone, Debug)]
pub enum VMInstruction {
    /// 调用已编译内核：输入寄存器列表 → 输出寄存器列表。
    Call {
        kernel: usize,
        inputs: Vec<usize>,
        outputs: Vec<usize>,
    },
    /// 返回指定寄存器。
    Ret(Vec<usize>),
    /// 无条件跳转。
    Goto(usize),
    /// 条件跳转（寄存器非零）。
    If { cond: usize, label: usize },
}

/// 编译产物：内核表 + 指令流 + 常量张量。
#[derive(Clone, Default)]
pub struct Executable {
    kernels: Vec<Arc<dyn Kernel>>,
    code: Vec<VMInstruction>,
    constants: HashMap<String, TensorView>,
}

impl Executable {
    pub fn code(&self) -> &[VMInstruction] {
        &self.code
    }

    pub fn constants(&self) -> &HashMap<String, TensorView> {
        &self.constants
    }
}

/// 寄存器式执行器：帧 = 寄存器文件；Call 派发给内核，Ret 汇总输出。
pub struct VMExecutor {
    #[allow(dead_code)]
    dispatcher: Dispatcher,
    context: Context,
    frame: Vec<Option<TensorView>>,
}

impl VMExecutor {
    pub fn new(dispatcher: Dispatcher, context: Context) -> Self {
        Self {
            dispatcher,
            context,
            frame: Vec::new(),
        }
    }

    pub fn context(&self) -> &Context {
        &self.context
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
                    let results = exec.kernels[*kernel].forward(&self.context, &args)?;
                    for (slot, value) in out_slots.iter().zip(results) {
                        ensure_slot(&mut self.frame, *slot);
                        self.frame[*slot] = Some(value);
                    }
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
                    pc = *label;
                    continue;
                }
                VMInstruction::If { cond, label } => {
                    let take = self.frame.get(*cond).is_some_and(|v| v.is_some());
                    if take {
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

fn ensure_slot(frame: &mut Vec<Option<TensorView>>, slot: usize) {
    if frame.len() <= slot {
        frame.resize_with(slot + 1, || None);
    }
}
