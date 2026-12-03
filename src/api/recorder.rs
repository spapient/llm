//! 可微录制端口：训练轨前向时把参数叶子与算子节点同步登记进反传磁带。
//!
//! 分层定位：与 [`KernelRunner`](crate::api::dispatch::KernelRunner) 同属中立接缝层，位于
//! `tensor / device` 之上、`nn / train` 之下。层（`nn`）只面向本端口录制，不回引训练侧
//! [`Trace`](crate::train::Trace) 或 [`GradGraph`](crate::train::GradGraph)；磁带实现由训练
//! 子系统提供，推理轨可短路为不登记。
//!
//! 边身份用不透明槽位 [`Edge`]（图节点下标）承载；端口不暴露 `GradEdge` 结构，上层只透传
//! 边槽、不解析节点拓扑。所有算子单输出槽位恒为 0，槽位身份收敛为节点下标即可。

use crate::api::contract::{Inputs, Port, Result, TensorView};
use crate::api::dispatch::KernelRegistry;
use crate::api::operator::ExecutionContext;
use crate::prof::operator::OpKind;
use crate::prof::parameter::Parameter;

/// 不透明反传边槽：指向录制图某节点的输出槽；值即图节点下标。
pub type Edge = usize;

/// 可微录制端口：一次前向调用既跑计算，又把反向规则节点压入磁带。
///
/// 实现方负责把 [`Edge`] 映射到内部图边；无反向钩子的算子 / 冻结参数在实现内部降级为
/// 不反传占位，前向结果照常返回，推理轨不受影响。
pub trait Recorder: Port {
    /// 登记可训练参数叶子，返回其边槽；冻结参数实现内部降级为常量占位。
    fn record_leaf(&mut self, param: &Parameter) -> Edge;

    /// 常量 / 特征边占位：不回流梯度，仅占图拓扑槽位供下游入边对齐。
    fn constant(&mut self) -> Edge;

    /// 跑一次前向并登记反向节点；`inputs` 与 `edges` 一一对应，返回输出视图与其边槽。
    fn apply(
        &mut self,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRegistry,
        kind: OpKind,
        inputs: Inputs,
        edges: &[Edge],
    ) -> Result<(TensorView, Edge)>;

    /// 把边槽登记为图根（损失输出）；根梯度在反传时按登记顺序喂入。
    fn set_root(&mut self, edge: Edge);
}
