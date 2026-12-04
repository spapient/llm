//! 中立接缝 API：执行上下文、可执行内核、擦除算子 / 内核 / 选核注册表、集合通信。
//!
//! 分层定位：位于 `tensor / device` 之上、`graph / pipeline / nn / train` 之下。上层只依赖
//! 本模块的端口抽象，不接触具体上下文装配、注册表选择器或参考档内核；具体实现留在
//! [`crate::context`]、[`crate::registry`]、[`crate::reference`]。
//!
//! [`contract`] 集中存放跨端口复用的公共基座；[`operator`] 为算子 / 内核族，
//! [`dispatch`] 为选核 / 执行族，[`protocol`] 为集合通信族。所有端口方法吃擦除
//! [`TensorView`]，类型化（`E`-typed）通道待真实后端与类型化缓冲落地后再进泛型核心层。

pub mod contract;
pub mod dispatch;
pub mod operator;
pub mod protocol;
pub mod recorder;

pub use contract::{Inputs, Outputs, Port};
pub use dispatch::{run_one, KernelRegistry, KernelRunner, KernelSelector};
pub use operator::{BoundOperator, ExecutableKernel, ExecutionContext, Kernel, OpKey, Operator};
pub use protocol::{CollectiveCommunicator, Communicator, P2PCommunicator, ReduceOp};
pub use recorder::{Edge, Recorder};
