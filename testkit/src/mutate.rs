//! 变异测试汇总：cargo-mutants 的 `mutants.out` 四清单 → kill rate 与门槛裁决。
//!
//! 覆盖率只说明「代码被执行过」，kill rate 才说明「测试真的在检查行为」：cargo-mutants 对
//! 源码做机器变异（如 `a < b` → `a == b`、删 match 臂），每个变异体跑一遍测试套件，
//! 结果按处置落入 `mutants.out/{caught,missed,timeout,unviable}.txt` 四清单。
//! 本层只做纯解析与裁决（对齐 `baseline` 解析 bench 行的分工）：xtask `mutants` 阶段
//! 跑完外部工具后由 [`Summary::from_dir`] 读清单、[`Summary::pass`] 对门禁档案
//! `[mutants].kill_floor_pct` 裁决；不依赖 serde_json，四清单即结构化事实。

use std::path::Path;

/// 变异体处置汇总：caught 被测试杀死 / missed 漏网 / timed_out 变异致超时 / unviable 变异体本身编不过。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Summary {
    pub caught: usize,
    pub missed: usize,
    pub timed_out: usize,
    pub unviable: usize,
}

impl Summary {
    /// 读 `mutants.out` 目录的四清单；缺文件按 0 计（空白行与 `#` 注释行不计）。
    pub fn from_dir(dir: impl AsRef<Path>) -> Self {
        let count = |name: &str| {
            std::fs::read_to_string(dir.as_ref().join(name)).map_or(0, |text| {
                text.lines()
                    .filter(|l| {
                        let t = l.trim();
                        !t.is_empty() && !t.starts_with('#')
                    })
                    .count()
            })
        };
        Self {
            caught: count("caught.txt"),
            missed: count("missed.txt"),
            timed_out: count("timeout.txt"),
            unviable: count("unviable.txt"),
        }
    }

    /// 可判变异体数（caught + missed + timed_out）；unviable 编不过，与测试有效性无关，不计入。
    pub fn viable(&self) -> usize {
        self.caught + self.missed + self.timed_out
    }

    /// kill rate = caught / viable；无 viable 变异体（清单缺失 / 工具没跑完）返回 `None`。
    pub fn kill_rate(&self) -> Option<f64> {
        let viable = self.viable();
        (viable > 0).then(|| self.caught as f64 / viable as f64)
    }

    /// 门槛裁决：kill rate ≥ floor 且无超时变异体（超时说明变异致死循环，测试等同漏网）。
    pub fn pass(&self, floor_pct: f64) -> bool {
        self.timed_out == 0 && self.kill_rate().is_some_and(|r| r * 100.0 >= floor_pct)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm2::rstest;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// 并发用例各自的独立目录，避免同 pid 下并行测试互相覆盖清单。
    fn fixture(entries: &[(&str, &str)]) -> Summary {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let tag = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("llm2-mutate-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        for (name, text) in entries {
            std::fs::write(dir.join(name), text).expect("fixture file");
        }
        Summary::from_dir(&dir)
    }

    rstest!(empty_dir_is_zero_summary, [] {
        let s = fixture(&[]);
        assert_eq!(s, Summary::default());
        assert_eq!(s.kill_rate(), None);
        assert!(!s.pass(0.0), "无 viable 变异体不得误判通过");
    });

    rstest!(kill_rate_and_floor_adjudication, [] {
        let s = fixture(&[
            ("caught.txt", "a\nb\n"),
            ("missed.txt", "c\n"),
            ("unviable.txt", "d\ne\nf\n"),
        ]);
        assert_eq!(s.viable(), 3, "unviable 不计入");
        assert!((s.kill_rate().unwrap() - 2.0 / 3.0).abs() < 1e-9);
        assert!(s.pass(66.0));
        assert!(!s.pass(67.0));
    });

    rstest!(timeout_blocks_pass_regardless_of_rate, [] {
        let s = fixture(&[("caught.txt", "a\nb\nc\nd\n"), ("timeout.txt", "hang\n")]);
        // timeout 计入 viable：kill = 4/5 = 0.8，但超时变异体等同漏网，门槛永不过。
        assert!((s.kill_rate().unwrap() - 0.8).abs() < 1e-9);
        assert!(!s.pass(0.0), "超时变异体等同漏网，不得通过");
        assert!(!s.pass(80.0));
    });

    rstest!(blank_and_comment_lines_ignored, [] {
        let s = fixture(&[("caught.txt", "  \n# note\na\n\nb\n")]);
        assert_eq!(s.caught, 2);
    });
}
