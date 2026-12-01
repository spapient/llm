//! 算子 / 模块 / 参数核心契约：族枚举与签名、可执行与单态内核 trait、参数持有。

pub mod module;
pub mod operator;
pub mod param_store;
pub mod parameter;

/// 拼接点分路径前缀；空前缀不加点。state dict 递归路径拼接共用同一规则。
pub(crate) fn join_path(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

#[cfg(test)]
mod tests {
    crate::rstest!(join_path_prefix_rules, [] {
        assert_eq!(super::join_path("", "w"), "w");
        assert_eq!(super::join_path("net", "w"), "net.w");
    });
}
