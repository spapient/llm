//! 失败语料库：已发现的缺陷输入落盘，下次运行**优先回放**，成为永久回归用例。
//!
//! 对齐 proptest 的 `proptest-regressions/` 与 cargo-fuzz 的 `corpus/` 实践：随机测试最大的
//! 浪费是「找到一个 bug、修了、几周后又悄悄回来」——因为那个触发输入随下一次随机抽样
//! 消失了。语料库把每个 witness 固化下来：属性层的失败 `seed`、缩减后的最小值、模糊层的
//! 崩溃字节串，都按**靶名**分文件存于 `.cargo/testkit/corpus/<target>.txt`，
//! 入库进版本控制，各 harness 在任何新随机抽样之前先回放它们。
//!
//! 行格式（一目标一文件，一行一 witness，`#` 起头为注释）：
//!
//! - `seed <u64>`：按种子复现的 witness（属性层 `Property`）；
//! - `value <debug 文本>`：缩减后的最小值（`Shrinkable` 层）；
//! - `hex <十六进制>`：字节串 witness（模糊层）。
//!
//! 解析只认这三类前缀，其余行忽略，便于人手编辑与追加。

use std::path::{Path, PathBuf};

/// 语料库目录（相对工作区根）；路径锚点见 [`crate::gate`]。
pub const CORPUS_DIR: &str = ".cargo/testkit/corpus";

/// 一条 witness 记录。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Witness {
    /// 按种子复现。
    Seed(u64),
    /// 缩减后的值（`Debug` 文本原样回放）。
    Value(String),
    /// 字节串。
    Bytes(Vec<u8>),
}

impl Witness {
    /// 序列化为语料库行。
    pub fn to_line(&self) -> String {
        match self {
            Self::Seed(s) => format!("seed {s}"),
            Self::Value(v) => format!("value {v}"),
            Self::Bytes(b) => {
                let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
                format!("hex {hex}")
            }
        }
    }

    /// 从语料库行解析；注释与未知前缀返回 `None`。
    ///
    /// `hex` 的主体可省略（`hex ` / `hex`）：空字节串是合法 witness——「空输入即崩」是
    /// 模糊靶最常见也最该固化的回归用例，不能因无 body 而丢失。
    pub fn parse_line(line: &str) -> Option<Self> {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            return None;
        }
        let (kind, rest) = line.split_once(' ').unwrap_or((line, ""));
        match kind {
            "seed" => rest.trim().parse().ok().map(Self::Seed),
            "value" => Some(Self::Value(rest.trim().to_owned())),
            "hex" => {
                let rest = rest.trim();
                if rest.len() % 2 != 0 {
                    return None;
                }
                let bytes = (0..rest.len())
                    .step_by(2)
                    .map(|i| u8::from_str_radix(&rest[i..i + 2], 16))
                    .collect::<Result<Vec<_>, _>>()
                    .ok()?;
                Some(Self::Bytes(bytes))
            }
            _ => None,
        }
    }
}

/// 单个靶的语料库句柄；按需惰性读写，文件缺失视为空库。
#[derive(Clone, Debug)]
pub struct Corpus {
    path: PathBuf,
}

impl Corpus {
    /// 为靶 `target` 打开语料库；目录不存在时 `record_*` 会创建。
    pub fn for_target(target: &str) -> Self {
        let file = format!("{}.txt", target.replace(['/', ' '], "_"));
        Self {
            path: crate::gate::workspace_root().join(CORPUS_DIR).join(file),
        }
    }

    /// 显式路径打开（测试 / 外部工具用）：同一套读写语义，不依赖工作区根。
    pub fn at(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// 语料库文件路径（panic 信息回显用）。
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// 读出全部 witness（去重、保持文件顺序）。
    pub fn load(&self) -> Vec<Witness> {
        let mut out: Vec<Witness> = Vec::new();
        for line in std::fs::read_to_string(&self.path)
            .unwrap_or_default()
            .lines()
        {
            if let Some(w) = Witness::parse_line(line) {
                if !out.contains(&w) {
                    out.push(w);
                }
            }
        }
        out
    }

    /// 回放用的种子列表（属性层 `Property`）。
    pub fn replay_seeds(&self) -> Vec<u64> {
        self.load()
            .into_iter()
            .filter_map(|w| match w {
                Witness::Seed(s) => Some(s),
                _ => None,
            })
            .collect()
    }

    /// 回放用的字节串列表（模糊层）。
    pub fn replay_bytes(&self) -> Vec<Vec<u8>> {
        self.load()
            .into_iter()
            .filter_map(|w| match w {
                Witness::Bytes(b) => Some(b),
                _ => None,
            })
            .collect()
    }

    /// 追加一条 witness；已存在则不重复写。
    pub fn record(&self, witness: &Witness) {
        if self.load().contains(witness) {
            return;
        }
        if let Some(dir) = self.path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let mut text = std::fs::read_to_string(&self.path).unwrap_or_default();
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str(&witness.to_line());
        text.push('\n');
        let _ = std::fs::write(&self.path, text);
    }

    /// 记录失败种子。
    pub fn record_seed(&self, seed: u64) {
        self.record(&Witness::Seed(seed));
    }

    /// 记录缩减后的值。
    pub fn record_value(&self, debug: &str) {
        self.record(&Witness::Value(debug.to_owned()));
    }

    /// 记录崩溃字节串。
    pub fn record_bytes(&self, bytes: &[u8]) {
        self.record(&Witness::Bytes(bytes.to_vec()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm::rstest;

    rstest!(witness_roundtrip_all_kinds, [] {
        let cases = [
            Witness::Seed(0x5EED),
            Witness::Value("[1, 2, 3]".to_owned()),
            Witness::Bytes(vec![0x00, 0x93, 0xff, b'G']),
        ];
        for w in &cases {
            let line = w.to_line();
            assert_eq!(Witness::parse_line(&line).as_ref(), Some(w), "line: {line}");
        }
    });

    rstest!(comments_and_unknown_prefixes_ignored, [] {
        assert!(Witness::parse_line("# seed 1").is_none());
        assert!(Witness::parse_line("").is_none());
        assert!(Witness::parse_line("bogus 1").is_none());
        assert!(Witness::parse_line("seed notanumber").is_none());
        assert!(Witness::parse_line("hex zz").is_none());
    });

    rstest!(hex_handles_empty_and_odd_input, [] {
        assert_eq!(Witness::Bytes(vec![]).to_line(), "hex ");
        // 空字节串是合法 witness，必须能解析回来（曾因 split_once(' ') 对 "hex" 失败而丢失）。
        assert_eq!(
            Witness::parse_line("hex ").as_ref(),
            Some(&Witness::Bytes(vec![])),
            "empty hex body round-trips"
        );
        assert_eq!(
            Witness::parse_line("hex").as_ref(),
            Some(&Witness::Bytes(vec![])),
            "bare hex keyword round-trips"
        );
        assert!(Witness::parse_line("hex abc").is_none(), "odd length rejected");
    });

    rstest!(corpus_dedups_and_filters_by_kind, [] {
        let dir = std::env::temp_dir().join(format!("llm-corpus-{}", std::process::id()));
        let corpus = Corpus {
            path: dir.join("target.txt"),
        };
        let _ = std::fs::remove_file(&corpus.path);
        assert!(corpus.load().is_empty(), "missing file is empty corpus");
        corpus.record_seed(7);
        corpus.record_seed(7);
        corpus.record_bytes(&[1, 2]);
        corpus.record_value("[0]");
        assert_eq!(corpus.replay_seeds(), vec![7], "no duplicate seed");
        assert_eq!(corpus.replay_bytes(), vec![vec![1, 2]]);
        let text = std::fs::read_to_string(&corpus.path).expect("written");
        assert_eq!(text.lines().count(), 3, "exactly three lines");
        let _ = std::fs::remove_dir_all(&dir);
    });

    rstest!(target_name_sanitized, [] {
        let corpus = Corpus::for_target("a/b c");
        assert!(corpus.path().file_name().unwrap() == "a_b_c.txt");
    });

    rstest!(corpus_at_explicit_path_echoes_path, [] {
        let dir = std::env::temp_dir().join(format!("llm-corpus-at-{}", std::process::id()));
        let path = dir.join("explicit.txt");
        let corpus = Corpus::at(path.clone());
        assert_eq!(corpus.path(), path.as_path());
        let _ = std::fs::remove_dir_all(&dir);
    });

    rstest!(record_appends_newline_before_new_witness, [] {
        let dir = std::env::temp_dir().join(format!("llm-corpus-nl-{}", std::process::id()));
        let corpus = Corpus::at(dir.join("t.txt"));
        let _ = std::fs::remove_file(&corpus.path);
        std::fs::create_dir_all(&dir).expect("corpus dir");
        // 既有内容末行无换行：追加前必须补换行，否则两条 witness 粘在一行。
        std::fs::write(corpus.path(), "seed 1").expect("seed line without trailing nl");
        corpus.record_seed(2);
        assert_eq!(
            corpus.load(),
            vec![Witness::Seed(1), Witness::Seed(2)]
        );
        let _ = std::fs::remove_dir_all(&dir);
    });

    rstest!(load_preserves_order_and_dedups_across_kinds, [] {
        let dir = std::env::temp_dir().join(format!("llm-corpus-order-{}", std::process::id()));
        let corpus = Corpus::at(dir.join("t.txt"));
        let _ = std::fs::remove_file(&corpus.path);
        std::fs::create_dir_all(&dir).expect("corpus dir");
        std::fs::write(
            corpus.path(),
            "value [9]\nseed 5\nhex 0a\nseed 5\n",
        )
        .expect("mixed corpus body");
        assert_eq!(
            corpus.load(),
            vec![
                Witness::Value("[9]".to_owned()),
                Witness::Seed(5),
                Witness::Bytes(vec![0x0a]),
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);
    });

    rstest!(empty_value_witness_roundtrips, [] {
        let empty = Witness::Value(String::new());
        assert_eq!(empty.to_line(), "value ");
        assert_eq!(
            Witness::parse_line("value ").as_ref(),
            Some(&Witness::Value(String::new()))
        );
    });
}
