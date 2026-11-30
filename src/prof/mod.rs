//! 算子 / 模块 / 参数核心契约：族枚举与签名、可执行与单态内核 trait、参数持有。

pub mod module;
pub mod operator;
pub mod param_bag;
pub mod parameter;

/// 拼接点分路径前缀；空前缀不加点。state dict 路径与参数名前缀重组共用同一规则。
pub(crate) fn join_path(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}
