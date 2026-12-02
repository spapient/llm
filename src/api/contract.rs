//! 公共契约基座：跨端口复用的线程安全标记、擦除视图载荷与共享类型再导出。
//! 后续公共契约要求（诊断 / 序列化 / 归档）只在此处扩展。

/// 中立端口基标记：所有 api 端口共享的线程安全边界（`Send + Sync`）。
/// 任意 `Send + Sync` 类型自动满足；新增端口继承本标记，无需重复声明边界。
pub trait Port: Send + Sync {}

impl<T: Send + Sync + ?Sized> Port for T {}

/// 擦除算子输入视图切片。
pub type Inputs<'a> = &'a [crate::tensor::TensorView];

/// 擦除算子输出视图集合。
pub type Outputs = Vec<crate::tensor::TensorView>;

/// 端口共享类型再导出：各专责文件从本基座一次性引入。
pub use crate::std::error::Result;
pub use crate::tensor::TensorView;
