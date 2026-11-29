//! 分词器契约：文本 ↔ token id。具体 BPE/词表实现为适配点。

use crate::std::error::Result;

pub trait Tokenizer: Send + Sync {
    fn encode(&self, text: &str) -> Result<Vec<u32>>;
    fn decode(&self, tokens: &[u32]) -> Result<String>;
    fn vocab_size(&self) -> usize;
    /// 结束 / 停止 token id（若词表定义）。
    fn eos_token(&self) -> Option<u32>;
}
