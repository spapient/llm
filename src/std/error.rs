//! 框架统一错误类型。所有跨层返回 `Result<T>`，禁止 `unwrap` 穿透边界。
//!
//! 错误基座只持中性值类型（字符串 / 整数 / 维度向量），不回引 `shape` / `dtype` 等域模块，
//! 保持 std 叶子单向分层。

use crate::std::i18n::{locale, render};
use std::fmt;

#[derive(Debug, Clone)]
pub enum FrameError {
    /// 形状不匹配：期望 vs 实际维度。
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    /// 当前设备/精度/布局下无可用内核。
    Dispatch {
        op: String,
        device: String,
        reason: String,
    },
    /// 精度不被该后端支持（只持精度名，避免 std 回引 dtype 层）。
    UnsupportedDtype(&'static str),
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
    /// 链上包装错误：上层上下文 + 根因；`source()` 沿链回溯到首个原始错误。
    Chained {
        context: String,
        source: Box<FrameError>,
    },
}

pub type Result<T> = std::result::Result<T, FrameError>;

/// 格式错误统一构造入口：全仓只经它产生 [`FrameError::Format`]，文案语法收敛到一处。
macro_rules! bad {
    ($($arg:tt)*) => { $crate::std::error::FrameError::Format(format!($($arg)*)) };
}
pub(crate) use bad;

impl FrameError {
    /// 形状不匹配构造入口：维度切片归一为自有向量；变体字段不对外开放。
    pub fn shape_mismatch(expected: &[usize], actual: &[usize]) -> Self {
        FrameError::ShapeMismatch {
            expected: expected.to_vec(),
            actual: actual.to_vec(),
        }
    }

    /// 链上包装：附加上下文并保留根因，错误链可经 [`std::error::Error::source`] 回溯。
    pub fn chained(context: impl Into<String>, source: FrameError) -> Self {
        FrameError::Chained {
            context: context.into(),
            source: Box::new(source),
        }
    }
}

fn join_dims(dims: &[usize]) -> String {
    dims.iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let lang = locale();
        match self {
            FrameError::ShapeMismatch { expected, actual } => {
                let expected = join_dims(expected);
                let actual = join_dims(actual);
                write!(
                    f,
                    "{}",
                    render(
                        lang,
                        "error.shape_mismatch",
                        &[("expected", &expected), ("actual", &actual)]
                    )
                )
            }
            FrameError::Dispatch { op, device, reason } => write!(
                f,
                "{}",
                render(
                    lang,
                    "error.dispatch",
                    &[
                        ("op", op.as_str()),
                        ("device", device.as_str()),
                        ("reason", reason.as_str())
                    ]
                )
            ),
            FrameError::UnsupportedDtype(d) => write!(
                f,
                "{}",
                render(lang, "error.unsupported_dtype", &[("dtype", d)])
            ),
            FrameError::UnsupportedDevice(d) => write!(
                f,
                "{}",
                render(lang, "error.unsupported_device", &[("device", d.as_str())])
            ),
            FrameError::Format(m) => write!(
                f,
                "{}",
                render(lang, "error.format", &[("message", m.as_str())])
            ),
            FrameError::OutOfMemory {
                requested,
                available,
            } => {
                let requested = requested.to_string();
                let available = available.to_string();
                write!(
                    f,
                    "{}",
                    render(
                        lang,
                        "error.out_of_memory",
                        &[("requested", &requested), ("available", &available)]
                    )
                )
            }
            FrameError::NotFound(k) => write!(
                f,
                "{}",
                render(lang, "error.not_found", &[("key", k.as_str())])
            ),
            FrameError::InvalidState(m) => write!(
                f,
                "{}",
                render(lang, "error.invalid_state", &[("message", m.as_str())])
            ),
            FrameError::NotImplemented(m) => write!(
                f,
                "{}",
                render(lang, "error.not_implemented", &[("feature", m)])
            ),
            FrameError::Internal(m) => write!(
                f,
                "{}",
                render(lang, "error.internal", &[("message", m.as_str())])
            ),
            FrameError::Chained { context, source } => {
                write!(f, "{context}: {source}")
            }
        }
    }
}

impl std::error::Error for FrameError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            FrameError::Chained { source, .. } => Some(source.as_ref()),
            _ => None,
        }
    }
}

impl From<std::io::Error> for FrameError {
    fn from(e: std::io::Error) -> Self {
        FrameError::Format(e.to_string())
    }
}
