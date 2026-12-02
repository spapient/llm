//! 模型前向端口：引擎只依赖该抽象，不接触具体网络结构与后端装配。
//!
//! 真实模型实现内部组合 nn 层栈、注册表选核与权重包；引擎经本端口取一维 logits，
//! 再交采样器抽 token。参数、设备句柄与编译产物归模型持有，引擎不重复保存第二份
//! 参数源，避免权重与前向状态双向漂移。

use crate::std::error::Result;
use crate::tensor::TensorView;

/// 前向端口：已编码 token 序列 → 词表长度的一维 logits 视图。
pub trait Model: Send + Sync {
    /// `ids` 为本步整段序列（prompt + 已生成）；`vocab_size` 为词表长度，决定输出
    /// 视图元素数。返回视图须为一维、长度等于 `vocab_size`，供采样器读取。
    fn forward(&self, ids: &[u32], vocab_size: usize) -> Result<TensorView>;
}
