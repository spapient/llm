//! 训练检查点：参数张量 + 优化器状态 + 元数据的保存 / 恢复。
//!
//! 落盘走 `format::WeightFormat`（自有权重格式或 safetensors 兼容导出），
//! 本结构只描述快照内容；`CheckpointIo` 是编解码适配点。

use super::optimizer::OptimizerSnapshot;
use crate::std::error::Result;
use crate::tensor::TensorView;
use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
pub struct Checkpoint {
    pub step: u64,
    pub params: HashMap<String, TensorView>,
    pub optimizer: Option<OptimizerSnapshot>,
    pub metadata: HashMap<String, String>,
}

impl Checkpoint {
    pub fn new(step: u64) -> Self {
        Self {
            step,
            ..Default::default()
        }
    }

    pub fn insert_param(&mut self, name: impl Into<String>, tensor: TensorView) {
        self.params.insert(name.into(), tensor);
    }

    pub fn set_metadata(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.metadata.insert(key.into(), value.into());
    }
}

/// 检查点读写契约：具体文件格式由实现选择（原生 L2MF / safetensors / gguf）。
///
/// 读写均以 provider 实例为接收者，保持对象安全与分派口径一致。
pub trait CheckpointIo: Send + Sync {
    fn save(&self, checkpoint: &Checkpoint, path: &str) -> Result<()>;

    fn load(&self, path: &str) -> Result<Checkpoint>;
}
