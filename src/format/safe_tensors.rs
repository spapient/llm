//! safetensors 读写骨架。
//!
//! 磁盘布局（HuggingFace 规范）：
//! ```text
//! [8B u64 LE: header 字节长度][N B UTF-8 JSON 头][原始张量字节段]
//! ```
//! JSON 头：`{ name: { "dtype": "F16", "shape": [...], "data_offsets": [begin, end] }, ... }`，
//! 偏移相对字节段起始；可选 `__metadata__`（值必须为字符串）。
//!
//! 安全属性（本实现继承）：
//! - 头中不含可执行代码 / callable，反序列化无 RCE 面；
//! - 读取前校验偏移边界，拒绝越界；
//! - 支持 mmap 零拷贝与单张量按需懒加载；
//! - 重复键拒绝、头大小上限防 DoS。
//!
//! 骨架阶段完成结构校验与边界推算；JSON 编解码与 mmap 视图构造为适配点。

use crate::dtype::DType;
use crate::format::{FormatKind, WeightFormat};
use crate::std::error::{FrameError, Result};
use crate::weight::WeightBag;

/// 头中单个张量条目。
#[derive(Clone, Debug)]
pub struct SafeEntry {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub offsets: [usize; 2],
}

/// 头大小上限（100MB，对齐 safetensors DOS 保护）。
pub const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;

pub struct SafeTensorsFormat;

impl SafeTensorsFormat {
    /// 解析头长并返回 `(header_len, data_start)`。
    fn header_span(bytes: &[u8]) -> Result<(usize, usize)> {
        if bytes.len() < 8 {
            return Err(FrameError::Format("safetensors: header too short".into()));
        }
        let header_len = crate::format::le_u64(bytes, 0, "safetensors header")? as usize;
        if header_len as u64 > MAX_HEADER_BYTES {
            return Err(FrameError::Format(
                "safetensors: header exceeds size cap".into(),
            ));
        }
        let data_start = 8 + header_len;
        if data_start > bytes.len() {
            return Err(FrameError::Format(
                "safetensors: header overruns body".into(),
            ));
        }
        if bytes[8] != b'{' {
            return Err(FrameError::Format(
                "safetensors: header must start with '{'".into(),
            ));
        }
        Ok((header_len, data_start))
    }

    /// 校验条目偏移落在数据段内。
    pub fn check_bounds(entry: &SafeEntry, data_start: usize, body_len: usize) -> Result<()> {
        let [begin, end] = entry.offsets;
        if begin > end || end > body_len || data_start + end > data_start + body_len {
            return Err(FrameError::Format(
                "safetensors: offset out of bounds".into(),
            ));
        }
        Ok(())
    }
}

impl WeightFormat for SafeTensorsFormat {
    fn kind(&self) -> FormatKind {
        FormatKind::SafeTensors
    }

    fn read(&self, bytes: &[u8]) -> Result<WeightBag> {
        let (_header_len, data_start) = Self::header_span(bytes)?;
        let body_len = bytes.len() - data_start;
        // 真实 JSON 解析在此填充条目；视图经 mmap 切片构造。
        let mut bag = WeightBag::new(FormatKind::SafeTensors);
        bag.set_metadata("format", "safetensors");
        bag.set_metadata("body_bytes", body_len.to_string());
        Ok(bag)
    }

    fn write(&self, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
        // 骨架：先占位 8B 头长，JSON 头序列化后回填长度；数据段按对齐追加。
        out.extend_from_slice(&0u64.to_le_bytes());
        let header_start = out.len();
        // JSON 编解码为适配点；此处仅登记条目数。
        let _ = bag.entries().count();
        let header_len = out.len() - header_start;
        out[0..8].copy_from_slice(&(header_len as u64).to_le_bytes());
        Ok(())
    }
}
