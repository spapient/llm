//! 逐 feature 编译矩阵：把后端栈与子能力 feature 展开为一组 `cargo check` 条目。
//!
//! 与 `--all-features` 一次性全开互补：单 feature 条目验证每条栈 / 子能力门控能独立编译，
//! 防止后端 cfg 门控、optional 依赖聚合在「全开时才显形」的耦合腐化。条目顺序固定
//! （默认栈 → 各后端栈 → 各子能力 → 全特性），标签供报告 / 日志定位。
//!
//! feature 名单与主 crate `[features]` 对齐；从属关系（子能力依赖主栈）由 Cargo.toml 表达，
//! 本层只做枚举，不解析清单。

/// 一条编译矩阵条目：默认栈 / 单 feature / 全特性三选一。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FeatureCheck {
    /// 条目标签：`default`、feature 名或 `all-features`。
    pub label: String,
    /// 单 feature 条目要开启的 feature（逗号可聚合）；默认栈与全特性条目为空。
    pub features: Vec<String>,
    /// 是否走 `--all-features`。
    pub all_features: bool,
}

/// 后端存在轴：一条栈一个 feature，对齐主 crate `[features]`。
pub const BACKEND_FEATURES: [&str; 7] =
    ["cuda", "metal", "opencl", "sycl", "vulkan", "rocm", "musa"];

/// 子能力轴：先有主栈再开对应绑定库子能力。
pub const SUB_FEATURES: [&str; 4] = ["cuda-cudnn", "cuda-nccl", "metal-mps", "metal-mpsgraph"];

fn single(feature: &str) -> FeatureCheck {
    FeatureCheck {
        label: feature.to_owned(),
        features: vec![feature.to_owned()],
        all_features: false,
    }
}

/// 展开编译矩阵：默认零后端栈 → 各后端栈单开 → 各子能力单开 → 全特性。
pub fn feature_check_matrix() -> Vec<FeatureCheck> {
    let mut matrix = vec![FeatureCheck {
        label: "default".to_owned(),
        features: Vec::new(),
        all_features: false,
    }];
    matrix.extend(BACKEND_FEATURES.iter().map(|&f| single(f)));
    matrix.extend(SUB_FEATURES.iter().map(|&f| single(f)));
    matrix.push(FeatureCheck {
        label: "all-features".to_owned(),
        features: Vec::new(),
        all_features: true,
    });
    matrix
}

impl FeatureCheck {
    /// 拼装 `cargo check` 工作区参数（不含入口程序名）。
    pub fn check_args(&self) -> Vec<String> {
        let mut args = vec!["check".to_owned(), "--workspace".to_owned()];
        if self.all_features {
            args.push("--all-features".to_owned());
        } else if !self.features.is_empty() {
            args.push("--features".to_owned());
            args.push(self.features.join(","));
        }
        args
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm::rstest;

    rstest!(matrix_covers_default_each_feature_and_all, [] {
        let matrix = feature_check_matrix();
        assert_eq!(
            matrix.len(),
            1 + BACKEND_FEATURES.len() + SUB_FEATURES.len() + 1
        );
        assert_eq!(matrix[0].label, "default");
        assert!(matrix.last().expect("last entry").all_features);

        let labels: Vec<&str> = matrix.iter().map(|c| c.label.as_str()).collect();
        for f in BACKEND_FEATURES {
            assert!(labels.contains(&f));
        }
        for f in SUB_FEATURES {
            assert!(labels.contains(&f));
        }
        // 标签不重复。
        let mut sorted = labels.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), labels.len());
    });

    rstest!(check_args_shape_per_kind, [] {
        let default = &feature_check_matrix()[0];
        assert_eq!(default.check_args(), vec!["check", "--workspace"]);

        let cuda = feature_check_matrix()
            .into_iter()
            .find(|c| c.label == "cuda")
            .expect("cuda entry");
        assert_eq!(
            cuda.check_args(),
            vec!["check", "--workspace", "--features", "cuda"]
        );

        let all = feature_check_matrix()
            .into_iter()
            .last()
            .expect("all entry");
        assert_eq!(
            all.check_args(),
            vec!["check", "--workspace", "--all-features"]
        );
    });
}
