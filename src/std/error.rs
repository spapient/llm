//! 框架统一错误类型。所有跨层返回 `Result<T>`，禁止 `unwrap` 穿透边界。

use crate::dtype::DType;
use crate::std::shape::Shape;
use std::fmt;

#[derive(Debug)]
pub enum FrameError {
    /// 形状不匹配：期望 vs 实际。
    ShapeMismatch {
        expected: Shape,
        actual: Shape,
    },
    /// 当前设备/精度/布局下无可用内核。
    Dispatch {
        op: String,
        device: String,
        reason: String,
    },
    /// 精度不被该后端支持。
    UnsupportedDtype(DType),
    /// 设备未知或未注册适配。
    UnsupportedDevice(String),
    /// 权重 / 检查点格式解析失败。
    Format(String),
    /// 资源不足（KV 块、显存、队列槽位）。
    OutOfMemory {
        requested: usize,
        available: usize,
    },
    /// 键名查找失败。
    NotFound(String),
    /// 不变量被破坏（布局、偏移、引用计数等）。
    InvalidState(String),
    /// 内核未实现（骨架占位，P2 落地）。
    NotImplemented(&'static str),
    Internal(String),
}

pub type Result<T> = std::result::Result<T, FrameError>;

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FrameError::ShapeMismatch { expected, actual } => write!(
                f,
                "shape mismatch: expected {expected:?}, actual {actual:?}"
            ),
            FrameError::Dispatch { op, device, reason } => {
                write!(f, "dispatch failed for {op} on {device}: {reason}")
            }
            FrameError::UnsupportedDtype(d) => write!(f, "unsupported dtype {d:?}"),
            FrameError::UnsupportedDevice(d) => write!(f, "unsupported device {d}"),
            FrameError::Format(m) => write!(f, "format error: {m}"),
            FrameError::OutOfMemory {
                requested,
                available,
            } => {
                write!(
                    f,
                    "out of memory: requested {requested}B, available {available}B"
                )
            }
            FrameError::NotFound(k) => write!(f, "not found: {k}"),
            FrameError::InvalidState(m) => write!(f, "invalid state: {m}"),
            FrameError::NotImplemented(m) => write!(f, "not implemented: {m}"),
            FrameError::Internal(m) => write!(f, "internal: {m}"),
        }
    }
}

impl FrameError {
    /// 稳定消息键：i18n 目录索引；键本身不翻译，译文由目录渲染。
    pub fn message_key(&self) -> &'static str {
        match self {
            FrameError::ShapeMismatch { .. } => "error.shape_mismatch",
            FrameError::Dispatch { .. } => "error.dispatch",
            FrameError::UnsupportedDtype(_) => "error.unsupported_dtype",
            FrameError::UnsupportedDevice(_) => "error.unsupported_device",
            FrameError::Format(_) => "error.format",
            FrameError::OutOfMemory { .. } => "error.out_of_memory",
            FrameError::NotFound(_) => "error.not_found",
            FrameError::InvalidState(_) => "error.invalid_state",
            FrameError::NotImplemented(_) => "error.not_implemented",
            FrameError::Internal(_) => "error.internal",
        }
    }

    /// 插值参数表：`(参数名, 展示值)`；数值与形状按展示口径转字符串。
    pub fn message_args(&self) -> Vec<(&'static str, String)> {
        match self {
            FrameError::ShapeMismatch { expected, actual } => vec![
                ("expected", format!("{expected:?}")),
                ("actual", format!("{actual:?}")),
            ],
            FrameError::Dispatch { op, device, reason } => vec![
                ("op", op.clone()),
                ("device", device.clone()),
                ("reason", reason.clone()),
            ],
            FrameError::UnsupportedDtype(d) => vec![("dtype", format!("{d:?}"))],
            FrameError::UnsupportedDevice(d) => vec![("device", d.clone())],
            FrameError::Format(m) => vec![("message", m.clone())],
            FrameError::OutOfMemory {
                requested,
                available,
            } => vec![
                ("requested", requested.to_string()),
                ("available", available.to_string()),
            ],
            FrameError::NotFound(k) => vec![("key", k.clone())],
            FrameError::InvalidState(m) => vec![("message", m.clone())],
            FrameError::NotImplemented(m) => vec![("feature", m.to_string())],
            FrameError::Internal(m) => vec![("message", m.clone())],
        }
    }
}

impl std::error::Error for FrameError {}

impl From<std::io::Error> for FrameError {
    fn from(e: std::io::Error) -> Self {
        FrameError::Format(e.to_string())
    }
}
