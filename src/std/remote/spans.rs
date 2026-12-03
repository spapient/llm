//! 有效字节区间并集（半开 `[start, end)`）：供远程缓存记录已物化字节，
//! 自动合并重叠与相邻区间，求算请求区间的命中段与缺段。
//!
//! 纯 std 叶子：不回引网络 / 存储层；区间算术走溢出校验，非法区间归 [`FrameError::Format`]。

use crate::std::error::{FrameError, Result};

/// 互不重叠、升序排列的半开区间集；相邻区间在插入时合并。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpanSet {
    spans: Vec<(usize, usize)>,
}

impl SpanSet {
    /// 空区间集。
    pub fn new() -> Self {
        Self { spans: Vec::new() }
    }

    /// 全部区间（升序）。
    pub fn spans(&self) -> &[(usize, usize)] {
        &self.spans
    }

    /// 校验半开区间合法：`start <= end` 且 `end` 不溢出。
    fn checked(start: usize, end: usize) -> Result<()> {
        if start > end {
            return Err(FrameError::Format(format!(
                "remote span: start {start} > end {end}"
            )));
        }
        end.checked_sub(start)
            .ok_or_else(|| FrameError::Format("remote span: overflow".into()))?;
        Ok(())
    }

    /// 并入一段有效字节；重叠 / 相邻自动合并。空区间（`start == end`）忽略。
    pub fn insert(&mut self, start: usize, end: usize) -> Result<()> {
        Self::checked(start, end)?;
        if start == end {
            return Ok(());
        }
        let mut merged = self.spans.clone();
        merged.push((start, end));
        merged.sort_unstable_by_key(|(s, _)| *s);

        let mut out: Vec<(usize, usize)> = Vec::with_capacity(merged.len());
        for (s, e) in merged {
            match out.last_mut() {
                Some(last) if s <= last.1 => {
                    // 重叠或相邻（`s == last.1`）并入同一区间。
                    last.1 = last.1.max(e);
                }
                _ => out.push((s, e)),
            }
        }
        self.spans = out;
        Ok(())
    }

    /// `[start, end)` 是否已被有效字节完全覆盖。
    pub fn is_covered(&self, start: usize, end: usize) -> Result<bool> {
        Self::checked(start, end)?;
        Ok(self.missing(start, end).is_empty())
    }

    /// 返回 `[start, end)` 内尚未覆盖的缺段列表（升序、互不重叠）。
    pub fn missing(&self, start: usize, end: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut cursor = start;
        for &(s, e) in &self.spans {
            if e <= start {
                continue;
            }
            if s >= end {
                break;
            }
            if s > cursor {
                out.push((cursor, s));
            }
            cursor = cursor.max(e);
            if cursor >= end {
                break;
            }
        }
        if cursor < end {
            out.push((cursor, end));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::rstest!(span_inserts_and_merges_adjacent_and_overlap, [] {
        let mut spans = SpanSet::new();
        spans.insert(0, 3).expect("span");
        spans.insert(3, 6).expect("adjacent merge");
        spans.insert(4, 8).expect("overlap merge");
        assert_eq!(spans.spans(), &[(0, 8)]);
    });

    crate::rstest!(span_missing_and_covered_partition_request, [] {
        let mut spans = SpanSet::new();
        spans.insert(2, 4).expect("span");
        spans.insert(7, 9).expect("span");
        assert_eq!(spans.missing(0, 10), &[(0, 2), (4, 7), (9, 10)]);
        assert!(!spans.is_covered(0, 10).expect("covered"));
        assert!(spans.is_covered(2, 4).expect("covered"));
    });

    crate::rstest!(span_rejects_invalid_range, [] {
        let mut spans = SpanSet::new();
        assert!(spans.insert(5, 2).is_err());
        assert!(!spans.missing(2, 5).is_empty() || spans.spans().is_empty());
    });

    crate::rstest!(span_empty_range_is_noop, [] {
        let mut spans = SpanSet::new();
        spans.insert(3, 3).expect("empty noop");
        assert!(spans.spans().is_empty());
    });
}
