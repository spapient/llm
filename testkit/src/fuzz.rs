//! 模糊测试层：任意字节 harness 契约 + 种子语料回灌与确定性变异。
//!
//! [`FuzzTarget`] 把“任意字节 → 纯逻辑边界”的入口包成单一 [`feed`](FuzzTarget::feed)：
//! 实现方只能把脏字节归成 [`Result`]，不得 `unwrap` / 索引越界 / panic；[`run_target`] 在
//! `cargo test` 内回灌种子语料并做位翻 / 截断 / 追加变异，等价于离线 corpus 过一遍。
//!
//! 边界：真实 libfuzzer 进程、覆盖率反馈与 corpus 持久化由 xtask `fuzz` 阶段接外部工具
//! 完成，属 P2；本层只固化 harness 契约，保证无第三方依赖下可被常规测试执行。被边界拒绝
//! （返回 `Err`）属正常行为，不算失败；失败只指实现方在脏字节上 panic / 越界。

use crate::rng::Rng;
use llm2::std::error::Result;

/// 框架标准结果（错误类型已钉死在 [`FrameError`](llm2::std::error::FrameError)）。
type StdResult<T> = Result<T>;

/// 模糊目标：一段只接受字节、不触碰设备侧的纯逻辑入口。
pub trait FuzzTarget: Send + Sync {
    /// 目标名（报告定位用）。
    fn name(&self) -> &str;

    /// 喂入一段任意字节；实现方必须把非法输入归成 `Err`，不得 panic。
    fn feed(&self, data: &[u8]) -> StdResult<()>;
}

/// 单个目标的回灌结果：喂入条数与被边界拒绝条数（拒绝属正常路径，不计失败）。
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub target: String,
    pub fed: usize,
    pub rejected: usize,
}

impl Report {
    /// 目标名非空且至少喂入一条；harness 生效性判定，供各用例复用同一口径。
    pub fn ran(&self) -> bool {
        !self.target.is_empty() && self.fed > 0
    }
}

/// 回灌种子语料并按确定性变异逐轮喂入；所有输入都必须让 `feed` 正常返回（接受或拒绝）。
pub fn run_target(target: &dyn FuzzTarget, seeds: &[&[u8]], rounds: usize) -> Report {
    let mut report = Report {
        target: target.name().to_string(),
        fed: 0,
        rejected: 0,
    };
    for (seed_idx, seed) in seeds.iter().enumerate() {
        report.fed += 1;
        report.rejected += target.feed(seed).is_err() as usize;
        let mut rng = Rng::seed(0xF00D + seed_idx as u64);
        for round in 0..rounds {
            let mut data = seed.to_vec();
            mutate(&mut rng, &mut data, round);
            report.fed += 1;
            report.rejected += target.feed(&data).is_err() as usize;
        }
    }
    report
}

fn mutate(rng: &mut Rng, data: &mut Vec<u8>, round: usize) {
    match round % 4 {
        0 => {
            if let Some(head) = data.first_mut() {
                *head = rng.next_u64() as u8;
            }
        }
        1 => data.push(rng.next_u64() as u8),
        2 => {
            let keep = rng.below(data.len() + 1);
            data.truncate(keep);
        }
        _ => {
            if !data.is_empty() {
                let slot = rng.below(data.len());
                data[slot] = rng.next_u64() as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm2::config::loader::parse_operators;
    use llm2::device::framework::Framework;
    use llm2::device::{DeviceKind, IsaPreference, Vendor};
    use llm2::dtype::DType;
    use llm2::format::{le_u32, le_u64};
    use llm2::rstest;

    /// 格式识别：任意字节头不得在探测路径上 panic。
    struct DetectFormat;

    impl FuzzTarget for DetectFormat {
        fn name(&self) -> &str {
            "format::detect"
        }

        fn feed(&self, data: &[u8]) -> StdResult<()> {
            let _ = llm2::format::detect(data);
            Ok(())
        }
    }

    /// 算子档案解析：任意文本不得在 TOML 解析路径上 panic。
    struct OperatorLoader;

    impl FuzzTarget for OperatorLoader {
        fn name(&self) -> &str {
            "loader::parse_operators"
        }

        fn feed(&self, data: &[u8]) -> StdResult<()> {
            let text = String::from_utf8_lossy(data);
            let _ = parse_operators(&text);
            Ok(())
        }
    }

    /// 枚举名解析：任意字符串归 `None`，不得对未知名 panic。
    struct EnumNames;

    impl FuzzTarget for EnumNames {
        fn name(&self) -> &str {
            "enum name parsers"
        }

        fn feed(&self, data: &[u8]) -> StdResult<()> {
            let text = String::from_utf8_lossy(data);
            let _ = DType::from_name(&text);
            let _ = DeviceKind::from_name(&text);
            let _ = Framework::from_name(&text);
            let _ = Vendor::from_name(&text);
            let _ = IsaPreference::from_name(&text);
            Ok(())
        }
    }

    /// 小端定长读取：随机偏移越界必须返回格式错误，不允许切片 panic。
    struct LeReader;

    impl FuzzTarget for LeReader {
        fn name(&self) -> &str {
            "format le_u32/le_u64"
        }

        fn feed(&self, data: &[u8]) -> StdResult<()> {
            let at = data
                .first()
                .map(|b| *b as usize % (data.len() + 1))
                .unwrap_or(0);
            let _ = le_u32(data, at, "fuzz u32");
            let _ = le_u64(data, at, "fuzz u64");
            Ok(())
        }
    }

    const SEEDS: [&[u8]; 6] = [
        &[],
        &[0u8; 8],
        b"GGUF",
        b"L2MF",
        b"safetensors",
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    ];

    rstest!(fuzz_detect_format, [] {
        let report = run_target(&DetectFormat, &SEEDS, 8);
        assert!(report.ran());
    });

    rstest!(fuzz_operator_loader, [] {
        let report = run_target(&OperatorLoader, &SEEDS, 8);
        assert!(report.ran());
    });

    rstest!(fuzz_enum_names, [] {
        let report = run_target(&EnumNames, &SEEDS, 8);
        assert!(report.ran());
    });

    rstest!(fuzz_le_reader, [] {
        let report = run_target(&LeReader, &SEEDS, 8);
        assert!(report.ran());
    });
}
