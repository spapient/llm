//! 分词器契约与词表查表实现：文本 ↔ token id。
//!
//! [`Tokenizer`] 为引擎回路依赖的端口；[`LookupTokenizer`] 是双向映射的词表查表实现。
//! BPE / 字节级回退等具体算法为同端口适配点，不改变引擎装配面。

use std::collections::HashMap;
use std::sync::Arc;

use crate::meta::{archive_paths, overlay_table};
use crate::std::error::{FrameError, Result};
use crate::std::toml::{extract, extract_array, reject_unknown, Table};

/// 分词器端口：文本 ↔ token id。具体 BPE / 词表实现为适配点。
pub trait Tokenizer: Send + Sync {
    fn encode(&self, text: &str) -> Result<Vec<u32>>;
    fn decode(&self, tokens: &[u32]) -> Result<String>;
    fn vocab_size(&self) -> usize;
    /// 结束 / 停止 token id（若词表定义）。
    fn eos_token(&self) -> Option<u32>;
}

/// 查表分词器配置：词表条目按数组下标即 token id；特殊 token 用 id 引用条目。
#[derive(Clone, Debug, Default)]
pub struct TokenizerConfig {
    /// 词表条目，下标即 id。
    pub pieces: Vec<String>,
    /// 结束 token id（若词表定义）。
    pub eos: Option<u32>,
    /// 未命中回退 id（若定义）；未配置且片段未命中时报错。
    pub unk: Option<u32>,
}

impl TokenizerConfig {
    /// 从档案段装配配置；键白名单校验，拼写漂移在解析期暴露。
    pub fn from_table(table: &Table) -> Result<Self> {
        reject_unknown(table, &["pieces", "eos", "unk"], "tokenizer")?;
        Ok(Self {
            pieces: extract_array(table, "pieces"),
            eos: extract(table, "eos"),
            unk: extract(table, "unk"),
        })
    }

    /// 随仓档案装配：`tokenizer.toml` 基线 → `llm.toml` `[tokenizer]` 段覆写，叠加后过白名单校验。
    pub fn load_shipped() -> Result<Self> {
        let paths = archive_paths();
        Self::from_table(&overlay_table(&paths.tokenizer, &paths.llm, "tokenizer")?)
    }

    /// 与模型词表对账：piece 数必须等于模型 vocab；装配期不一致拒绝，避免 id 越界前向。
    pub fn reconcile_vocab(&self, model_vocab: usize) -> Result<()> {
        if self.pieces.len() != model_vocab {
            return Err(FrameError::InvalidState(format!(
                "tokenizer: vocab {} does not match model vocab {model_vocab}",
                self.pieces.len()
            )));
        }
        Ok(())
    }

    /// 装配校验词表：非空、条目唯一、特殊 id 落在词表内，产出分词器。
    pub fn build(self) -> Result<LookupTokenizer> {
        if self.pieces.is_empty() {
            return Err(FrameError::Format("tokenizer: vocab is empty".into()));
        }
        let mut index = HashMap::new();
        for (id, piece) in self.pieces.iter().enumerate() {
            if index.insert(piece.clone(), id as u32).is_some() {
                return Err(FrameError::Format(format!(
                    "tokenizer: duplicate piece '{piece}'"
                )));
            }
        }
        let bound = self.pieces.len() as u32;
        for (label, special) in [("eos", self.eos), ("unk", self.unk)] {
            if let Some(id) = special {
                if id >= bound {
                    return Err(FrameError::InvalidState(format!(
                        "tokenizer: {label} id {id} out of range"
                    )));
                }
            }
        }
        Ok(LookupTokenizer {
            pieces: self.pieces.into(),
            index,
            eos: self.eos,
            unk: self.unk,
        })
    }
}

/// 词表查表分词器：piece ↔ id 双向映射，贪心最长前缀匹配。
#[derive(Debug)]
pub struct LookupTokenizer {
    pieces: Arc<[String]>,
    index: HashMap<String, u32>,
    eos: Option<u32>,
    unk: Option<u32>,
}

impl Tokenizer for LookupTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut start = 0;
        while let Some(rest) = text.get(start..) {
            if rest.is_empty() {
                break;
            }
            if let Some(&id) = self.index.get(rest) {
                ids.push(id);
                start += rest.len();
                continue;
            }
            let mut hit: Option<(usize, u32)> = None;
            for (id, piece) in self.pieces.iter().enumerate() {
                if rest.starts_with(piece.as_str()) {
                    hit = match hit {
                        Some((len, _)) if piece.len() <= len => hit,
                        _ => Some((piece.len(), id as u32)),
                    };
                }
            }
            match hit {
                Some((len, id)) => {
                    ids.push(id);
                    start += len;
                }
                None => match self.unk {
                    Some(id) => {
                        ids.push(id);
                        start += rest.chars().next().map_or(1, |c| c.len_utf8());
                    }
                    None => {
                        let fragment = rest.chars().next().unwrap_or('�');
                        return Err(FrameError::InvalidState(format!(
                            "tokenizer: unknown fragment '{fragment}'"
                        )));
                    }
                },
            }
        }
        Ok(ids)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String> {
        let mut out = String::new();
        for &id in tokens {
            let piece = self.pieces.get(id as usize).ok_or_else(|| {
                FrameError::InvalidState(format!("tokenizer: token id {id} out of range"))
            })?;
            out.push_str(piece);
        }
        Ok(out)
    }

    fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    fn eos_token(&self) -> Option<u32> {
        self.eos
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::std::error::FrameError;

    fn sample() -> TokenizerConfig {
        TokenizerConfig {
            pieces: vec![
                "<unk>".into(),
                "the".into(),
                " th".into(),
                "e".into(),
                " dog".into(),
                "<eos>".into(),
            ],
            eos: Some(5),
            unk: Some(0),
        }
    }

    crate::rstest!(lookup_round_trip_restores_text, [] {
        let tok = sample().build().expect("build");
        let ids = tok.encode("the dog").expect("encode");
        assert_eq!(ids, [1, 4]);
        assert_eq!(tok.decode(&ids).expect("decode"), "the dog");
    });

    crate::rstest!(lookup_prefers_longest_piece, [] {
        let tok = sample().build().expect("build");
        // "the" 长于前缀 " th"，起始位置命中整词。
        let ids = tok.encode("the").expect("encode");
        assert_eq!(ids, [1]);
    });

    crate::rstest!(lookup_unknown_falls_back_to_unk, [] {
        let tok = sample().build().expect("build");
        let ids = tok.encode("z").expect("encode");
        assert_eq!(ids, [0]);
    });

    crate::rstest!(lookup_without_unk_errors_on_unknown, [] {
        let mut config = sample();
        config.unk = None;
        let tok = config.build().expect("build");
        let err = tok.encode("z").expect_err("unknown must error");
        assert!(matches!(err, FrameError::InvalidState(_)));
    });

    crate::rstest!(lookup_decode_rejects_out_of_range_id, [] {
        let tok = sample().build().expect("build");
        let err = tok.decode(&[99]).expect_err("out of range");
        assert!(matches!(err, FrameError::InvalidState(_)));
    });

    crate::rstest!(lookup_vocab_and_eos, [] {
        let tok = sample().build().expect("build");
        assert_eq!(tok.vocab_size(), 6);
        assert_eq!(tok.eos_token(), Some(5));
    });

    crate::rstest!(lookup_rejects_empty_vocab, [] {
        let err = TokenizerConfig::default().build().expect_err("empty vocab");
        assert!(matches!(err, FrameError::Format(_)));
    });

    crate::rstest!(lookup_rejects_duplicate_piece, [] {
        let config = TokenizerConfig {
            pieces: vec!["a".into(), "a".into()],
            ..Default::default()
        };
        let err = config.build().expect_err("duplicate");
        assert!(matches!(err, FrameError::Format(_)));
    });

    crate::rstest!(lookup_rejects_special_id_out_of_range, [] {
        let config = TokenizerConfig {
            pieces: vec!["a".into()],
            eos: Some(7),
            ..Default::default()
        };
        let err = config.build().expect_err("eos out of range");
        assert!(matches!(err, FrameError::InvalidState(_)));
    });

    crate::rstest!(lookup_is_send_sync, [] {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<LookupTokenizer>();
    });

    crate::rstest!(shipped_tokenizer_archive_loads_reference_vocab, [] {
        let config = TokenizerConfig::load_shipped().expect("load shipped tokenizer");
        assert_eq!(config.pieces.len(), 16);
        assert_eq!(config.eos, Some(1));
        assert_eq!(config.unk, Some(0));
        config.reconcile_vocab(16).expect("vocab matches model");
        let err = config.reconcile_vocab(12).expect_err("mismatch rejected");
        assert!(matches!(err, FrameError::InvalidState(_)));
    });

    crate::rstest!(shipped_tokenizer_honors_llm_overlay, [] {
        let paths = archive_paths();
        let dir = std::env::temp_dir().join(format!("llm-tokenizer-overlay-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let user = dir.join("llm.toml");
        std::fs::write(&user, "[tokenizer]\neos = 7\n").expect("user archive");
        let table = overlay_table(&paths.tokenizer, &user, "tokenizer").expect("overlay loads");
        let config = TokenizerConfig::from_table(&table).expect("tokenizer config");
        assert_eq!(config.pieces.len(), 16);
        assert_eq!(config.eos, Some(7));
        let _ = std::fs::remove_dir_all(&dir);
    });
}
