//! 最小 JSON 编解码：仅覆盖权重头 / Manifest 所需子集。
//!
//! 支持对象、数组、字符串、整数 / 浮点、布尔与 null；不引入 serde_json。安全口径对齐
//! 主流权重格式：重复键显式拒绝（防同名张量覆盖），字符串转义闭合，解析越界统一归到
//! [`FrameError::Format`]。对象键在序列化时排序，保证同份数据产出确定性字节。

use crate::std::error::{FrameError, Result};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Str(String),
    Num(f64),
    Arr(Vec<Json>),
    Obj(HashMap<String, Json>),
}

impl Json {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_obj(&self) -> Option<&HashMap<String, Json>> {
        match self {
            Json::Obj(v) => Some(v),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        self.as_obj()?.get(key)
    }

    /// 整数取值；非数值或越界返回 `None`。
    pub fn as_usize(&self) -> Option<usize> {
        let Json::Num(n) = self else { return None };
        let n = *n;
        if n < 0.0 || n > usize::MAX as f64 || n.fract() != 0.0 {
            return None;
        }
        Some(n as usize)
    }

    /// 浮点取值；非数值返回 `None`。
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }
}

/// 序列化 JSON 文本。
pub fn encode(value: &Json) -> String {
    let mut out = String::new();
    write_value(value, &mut out);
    out
}

fn write_value(value: &Json, out: &mut String) {
    match value {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::Str(s) => write_str(s, out),
        Json::Num(n) => write_num(*n, out),
        Json::Arr(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(item, out);
            }
            out.push(']');
        }
        Json::Obj(map) => {
            let mut entries: Vec<(&String, &Json)> = map.iter().collect();
            entries.sort_by_key(|(key, _)| *key);
            out.push('{');
            for (i, (key, value)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_str(key, out);
                out.push(':');
                write_value(value, out);
            }
            out.push('}');
        }
    }
}

fn write_num(n: f64, out: &mut String) {
    if n.fract() == 0.0 && n.is_finite() {
        out.push_str(&(n as i64).to_string());
    } else {
        out.push_str(&n.to_string());
    }
}

/// 由 UTF-8 首字节判定序列宽度；非法/续接字节按 1 计，交由 `from_utf8` 拒绝。
fn utf8_len(b: u8) -> usize {
    match b {
        0x00..=0x7F => 1,
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF7 => 4,
        _ => 1,
    }
}

fn write_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// 解析 JSON 文本；语法错误 / 重复键 / 越界归到 [`FrameError::Format`]。
pub fn parse(text: &str) -> Result<Json> {
    let mut parser = Parser {
        bytes: text.as_bytes(),
        pos: 0,
    };
    parser.skip_ws();
    let value = parser.value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(FrameError::Format("json: trailing bytes".into()));
    }
    Ok(value)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while let Some(b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn value(&mut self) -> Result<Json> {
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => self.literal("true", Json::Bool(true)),
            Some(b'f') => self.literal("false", Json::Bool(false)),
            Some(b'n') => self.literal("null", Json::Null),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(other) => Err(FrameError::Format(format!(
                "json: unexpected byte 0x{other:02x}"
            ))),
            None => Err(FrameError::Format("json: unexpected end".into())),
        }
    }

    fn literal(&mut self, word: &str, value: Json) -> Result<Json> {
        if self.bytes[self.pos..].starts_with(word.as_bytes()) {
            self.pos += word.len();
            Ok(value)
        } else {
            Err(FrameError::Format(format!("json: invalid literal {word}")))
        }
    }

    fn object(&mut self) -> Result<Json> {
        self.pos += 1; // '{'
        let mut map: HashMap<String, Json> = HashMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Json::Obj(map));
        }
        loop {
            self.skip_ws();
            let key = self.string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(FrameError::Format("json: expected ':'".into()));
            }
            self.pos += 1;
            self.skip_ws();
            let value = self.value()?;
            match map.entry(key) {
                std::collections::hash_map::Entry::Occupied(occ) => {
                    return Err(FrameError::Format(format!(
                        "json: duplicate key '{}'",
                        occ.key()
                    )));
                }
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(value);
                }
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(FrameError::Format("json: expected ',' or '}'".into())),
            }
        }
        Ok(Json::Obj(map))
    }

    fn array(&mut self) -> Result<Json> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Json::Arr(items));
        }
        loop {
            self.skip_ws();
            items.push(self.value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(FrameError::Format("json: expected ',' or ']'".into())),
            }
        }
        Ok(Json::Arr(items))
    }

    fn string(&mut self) -> Result<String> {
        if self.peek() != Some(b'"') {
            return Err(FrameError::Format("json: expected string".into()));
        }
        self.pos += 1;
        let mut out = String::new();
        loop {
            let Some(b) = self.peek() else {
                return Err(FrameError::Format("json: unterminated string".into()));
            };
            match b {
                b'"' => {
                    self.pos += 1;
                    break;
                }
                b'\\' => {
                    self.pos += 1;
                    let Some(esc) = self.bytes.get(self.pos).copied() else {
                        return Err(FrameError::Format("json: bad escape".into()));
                    };
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.read_codepoint()?;
                            out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                        }
                        _ => return Err(FrameError::Format("json: bad escape".into())),
                    }
                }
                _ => {
                    // UTF-8 序列整体回填；控制字符未转义视为非法，续接/非法字节交由 from_utf8 拒绝。
                    if b.is_ascii_control() {
                        return Err(FrameError::Format("json: unescaped control".into()));
                    }
                    let width = utf8_len(b);
                    let chunk = self
                        .bytes
                        .get(self.pos..self.pos + width)
                        .ok_or_else(|| FrameError::Format("json: truncated utf-8".into()))?;
                    let text = std::str::from_utf8(chunk)
                        .map_err(|_| FrameError::Format("json: invalid utf-8".into()))?;
                    out.push_str(text);
                    self.pos += width;
                }
            }
        }
        Ok(out)
    }

    /// 读取 `\uXXXX`；若高代理后紧跟低代理，按 UTF-16 组合成对应码点。
    fn read_codepoint(&mut self) -> Result<u32> {
        let high = self.unicode_escape()?;
        if !(0xD800..=0xDBFF).contains(&high) {
            return Ok(high);
        }
        if self.bytes.get(self.pos) == Some(&b'\\') && self.bytes.get(self.pos + 1) == Some(&b'u') {
            self.pos += 2;
            let low = self.unicode_escape()?;
            if (0xDC00..=0xDFFF).contains(&low) {
                return Ok(0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00));
            }
        }
        Ok(high)
    }

    fn unicode_escape(&mut self) -> Result<u32> {
        if self.pos + 4 > self.bytes.len() {
            return Err(FrameError::Format("json: truncated \\u escape".into()));
        }
        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| FrameError::Format("json: \\u not utf-8".into()))?;
        let code = u32::from_str_radix(hex, 16)
            .map_err(|_| FrameError::Format("json: \\u bad codepoint".into()))?;
        self.pos += 4;
        Ok(code)
    }

    fn number(&mut self) -> Result<Json> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| FrameError::Format("json: number not utf-8".into()))?;
        let n: f64 = text
            .parse()
            .map_err(|_| FrameError::Format(format!("json: bad number {text}")))?;
        Ok(Json::Num(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(object_roundtrip_preserves_keys_and_values, [] {
        let value = Json::Obj(HashMap::from([
            ("arch".into(), Json::Str("llm".into())),
            ("group_size".into(), Json::Num(64.0)),
            ("heads".into(), Json::Arr(vec![Json::Num(8.0), Json::Num(8.0)])),
        ]));
        let text = encode(&value);
        let back = parse(&text).expect("parse roundtrip");
        assert_eq!(back, value);
        assert_eq!(back.get("arch").and_then(Json::as_str), Some("llm"));
        assert_eq!(back.get("group_size").and_then(Json::as_usize), Some(64));
    });

    crate::rstest!(parse_nested_array_and_metadata, [] {
        let value = parse(r#"{"shape":[2,3],"meta":{"k":"v"},"flag":true,"nil":null}"#)
            .expect("parse");
        let shape: Vec<usize> = value
            .get("shape")
            .and_then(Json::as_arr)
            .expect("shape")
            .iter()
            .map(Json::as_usize)
            .map(Option::unwrap)
            .collect();
        assert_eq!(shape, vec![2, 3]);
        assert!(matches!(value.get("nil"), Some(Json::Null)));
    });

    crate::rstest!(rejects_duplicate_keys, [] {
        assert!(parse(r#"{"a":1,"a":2}"#).is_err());
    });

    crate::rstest!(escaped_string_roundtrip, [] {
        let value = Json::Str("quote \" \\ tab \t".into());
        let back = parse(&encode(&value)).expect("parse");
        assert_eq!(back, value);
    });

    crate::rstest!(non_ascii_string_roundtrip, [] {
        let value = Json::Str("café ☃ 中文".into());
        let back = parse(&encode(&value)).expect("parse");
        assert_eq!(back, value);
    });

    crate::rstest!(surrogate_pair_roundtrip, [] {
        // U+1F600 GRINNING FACE，UTF-16 代理对 D83D DE00。
        let value = Json::Str("😀".into());
        let back = parse(&encode(&value)).expect("parse");
        assert_eq!(back, value);
        // 字面 `\uD83D\uDE00` 转义序列同样应组合成同一码点。
        let escaped = parse(r#""\uD83D\uDE00""#).expect("parse escaped pair");
        assert_eq!(escaped, value);
    });

    crate::rstest!(rejects_trailing_bytes, [] {
        assert!(parse("{} x").is_err());
    });

    crate::rstest!(as_usize_rejects_negative_fractional_and_non_number, [] {
        assert_eq!(Json::Num(64.0).as_usize(), Some(64));
        assert!(Json::Num(-1.0).as_usize().is_none());
        assert!(Json::Num(1.5).as_usize().is_none());
        assert!(Json::Str("7".into()).as_usize().is_none());
        assert!(Json::Null.as_usize().is_none());
    });
}
