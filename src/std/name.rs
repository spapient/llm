//! 枚举规范名双向映射的代码生成原语。
//!
//! [`name_enum!`] 只登记一份 `Variant => "name"` 名表，同时展开
//! `as_str`（枚举 → 规范名）与 `from_name`（规范名 → 枚举）。两张映射从结构上同源，
//! 新增变体时不会出现 `as_str` / `from_name` 漏同步导致解析落空。
//!
//! 仅适用于无载荷的单元变体；带载荷变体（如 `OpKind::Custom`、`MemoryLayout::Blocked`）
//! 保留手写映射。

/// 为封闭单元枚举生成 `as_str` / `from_name`；名表只写一份。
///
/// 调用：
/// ```text
/// name_enum!(DeviceKind { Cpu => "cpu", Gpu => "gpu" });
/// ```
#[macro_export]
macro_rules! name_enum {
    ($Name:ident { $($Variant:ident => $name:expr),+ $(,)? }) => {
        impl $Name {
            /// 规范蛇形名（档案 / 配置 / 日志统一锚点）。
            pub fn as_str(&self) -> &'static str {
                match self {
                    $( $Name::$Variant => $name, )+
                }
            }

            /// 从规范名解析；未命中返回 `None`（档案校验在此拦截拼写漂移）。
            pub fn from_name(name: &str) -> Option<Self> {
                Some(match name.trim() {
                    $( $name => $Name::$Variant, )+
                    _ => return None,
                })
            }
        }
    };
}
