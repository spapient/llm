//! 枚举规范名双向映射的代码生成原语。
//!
//! 封闭轴用 [`name_enum!`]：只登记一份 `Variant => "name"` 名表，同时展开
//! `as_str`（枚举 → 规范名）、`from_name`（规范名 → 枚举）与 `Display`（委托 `as_str`）。
//! 开放轴用 [`open_label!`]：生成包裹 `Box<str>` 的标签新类型与 `as_str` / `Display`，
//! 解析归一复用 [`parse_open_label`]，禁名规则由各类型自身的 `from_name` 追加。
//! 名表与标签实现同源生成，新增变体 / 标签时不会漏同步映射。
//!
//! [`name_enum!`] 仅适用于无载荷的单元变体；带载荷变体（如 `OpKind::Custom`、
//! `MemoryLayout::Blocked`）保留手写映射。

/// 为封闭单元枚举生成 `as_str` / `from_name` / `Display`；名表只写一份。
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

        impl std::fmt::Display for $Name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.as_str())
            }
        }
    };
}

/// 开放标签归一：去空白、转小写、拒绝空串；成功返回盒化规范标签。
///
/// 各开放标签的禁名规则（如厂商拒绝大类名 `"cpu"`）由其自身 `from_name` 在本函数结果上追加。
pub(crate) fn parse_open_label(name: &str) -> Option<Box<str>> {
    let name = name.trim().to_ascii_lowercase();
    (!name.is_empty()).then(|| Box::from(name))
}

/// 为开放字符串标签生成包裹 `Box<str>` 的新类型、`as_str` 与 `Display`。
///
/// 调用：
/// ```text
/// open_label! {
///     /// 厂商归属标签。
///     Vendor
/// }
/// ```
/// 解析由实现侧 `from_name` 调 [`parse_open_label`]；标签禁名规则各不相同，不进宏。
#[macro_export]
macro_rules! open_label {
    ($(#[$meta:meta])* $Name:ident) => {
        $(#[$meta])*
        #[derive(Clone, Debug, PartialEq, Eq, Hash)]
        pub struct $Name(Box<str>);

        impl $Name {
            /// 规范标签名。
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl std::fmt::Display for $Name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.as_str())
            }
        }
    };
}
