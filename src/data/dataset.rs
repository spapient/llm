//! 数据集端口：按下标取样的内存 [`Dataset`] 与按序取批的流式 [`StreamDataset`]。
//!
//! 数据层只持有样本与索引，不绑定张量 / 设备；批张量化与设备搬运在训练步闭包内完成，
//! 保持低层纯数据可独立单测。样本类型由 [`Dataset::Sample`] 关联，实现须可跨线程共享。

use crate::std::error::{FrameError, Result};
use std::io::BufRead;
use std::marker::PhantomData;

/// 数据集端口：按下标取一条样本，长度可探测。
pub trait Dataset: Send + Sync {
    /// 样本类型（token 序列 / 特征向量 / 样本-标签对等，由实现定义）。
    type Sample: Clone + Send + Sync;

    /// 样本总数。
    fn len(&self) -> usize;

    /// 是否空集。
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 按下标取样本；越界返回不变量错误。
    fn sample(&self, index: usize) -> Result<Self::Sample>;
}

/// 内存向量数据集：样本挂在 [`Vec`] 内，适合夹具 / 小批量 / 已读入主机的语料。
pub struct VecDataset<S> {
    items: Vec<S>,
}

impl<S: Clone + Send + Sync> VecDataset<S> {
    /// 由样本向量构造。
    pub fn new(items: Vec<S>) -> Self {
        Self { items }
    }

    /// 样本总数（与 [`Dataset::len`] 同口径，便于不擦除泛型处直取）。
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// 是否空集。
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// 取底层样本切片。
    pub fn items(&self) -> &[S] {
        &self.items
    }
}

impl<S: Clone + Send + Sync> Dataset for VecDataset<S> {
    type Sample = S;

    fn len(&self) -> usize {
        self.items.len()
    }

    fn sample(&self, index: usize) -> Result<Self::Sample> {
        self.items
            .get(index)
            .cloned()
            .ok_or_else(|| FrameError::InvalidState(format!("dataset index {index} out of range")))
    }
}

/// 流式数据集端口：不要求全量驻内存，按序按需取批；总长可探测时给出，未知源给 `None`。
pub trait StreamDataset: Send {
    /// 样本类型（与 [`Dataset::Sample`] 同口径，便于内存 / 流式实现互换）。
    type Sample: Clone + Send + Sync;

    /// 总样本数；流式源（管道 / 网络 / 无界流）可能不可知。
    fn len_hint(&self) -> Option<usize>;

    /// 取下一批（最多 `n` 条，按源序）；耗尽返回 `Ok(None)`。`n == 0` 返回空批不推进。
    fn next_batch(&mut self, n: usize) -> Result<Option<Vec<Self::Sample>>>;
}

/// 迭代器包装：任意 `Iterator<Item = Result<S>>` 升级为流式数据集（文件行流 / 解码器
/// 产出流等）。`taken` 为全局已取样本计数（取样序下标由加载器派生）。
pub struct IterDataset<S, I> {
    inner: I,
    hint: Option<usize>,
    taken: usize,
    _sample: PhantomData<S>,
}

impl<S: Clone + Send + Sync, I: Iterator<Item = Result<S>> + Send> IterDataset<S, I> {
    /// 由迭代器与可选长度提示构造。
    pub fn new(inner: I, hint: Option<usize>) -> Self {
        Self {
            inner,
            hint,
            taken: 0,
            _sample: PhantomData,
        }
    }

    /// 已取样本总数（取证口径：加载器据此派生批下标）。
    pub fn taken(&self) -> usize {
        self.taken
    }

    /// 回收底层迭代器。
    pub fn into_inner(self) -> I {
        self.inner
    }
}

impl<S: Clone + Send + Sync, I: Iterator<Item = Result<S>> + Send> StreamDataset
    for IterDataset<S, I>
{
    type Sample = S;

    fn len_hint(&self) -> Option<usize> {
        self.hint
    }

    fn next_batch(&mut self, n: usize) -> Result<Option<Vec<Self::Sample>>> {
        if n == 0 {
            return Ok(Some(Vec::new()));
        }
        let mut batch = Vec::with_capacity(n);
        while batch.len() < n {
            match self.inner.next() {
                Some(Ok(sample)) => batch.push(sample),
                Some(Err(e)) => return Err(e),
                None => break,
            }
        }
        if batch.is_empty() {
            return Ok(None);
        }
        self.taken += batch.len();
        Ok(Some(batch))
    }
}

/// 内存数据集流式桥：把按下标取样的 [`Dataset`] 包装为惰性游标，适配既有
/// [`VecDataset`] 走流式加载器（不复制样本，仅记游标）。
pub struct CursorDataset<D: Dataset> {
    inner: D,
    pos: usize,
}

impl<D: Dataset> CursorDataset<D> {
    /// 由内存数据集构造，游标自 0 起。
    pub fn new(inner: D) -> Self {
        Self { inner, pos: 0 }
    }

    /// 当前游标位置（已取样本数）。
    pub fn pos(&self) -> usize {
        self.pos
    }
}

impl<D: Dataset> StreamDataset for CursorDataset<D> {
    type Sample = D::Sample;

    fn len_hint(&self) -> Option<usize> {
        Some(self.inner.len())
    }

    fn next_batch(&mut self, n: usize) -> Result<Option<Vec<Self::Sample>>> {
        if n == 0 {
            return Ok(Some(Vec::new()));
        }
        let mut batch = Vec::with_capacity(n);
        while batch.len() < n && self.pos < self.inner.len() {
            batch.push(self.inner.sample(self.pos)?);
            self.pos += 1;
        }
        if batch.is_empty() {
            return Ok(None);
        }
        Ok(Some(batch))
    }
}

/// 行读取数据集：逐行产出 `String` 样本（剥行尾 `\n` / `\r\n`，行内容原样保留）；
/// 分词 / 编码由上层组合（数据层不回引 engine）。适合逐行语料流式喂入。
pub struct LineDataset<R: BufRead> {
    reader: R,
    hint: Option<usize>,
}

impl<R: BufRead> LineDataset<R> {
    /// 由缓冲读取器与可选行数提示构造。
    pub fn new(reader: R, hint: Option<usize>) -> Self {
        Self { reader, hint }
    }

    /// 回收底层读取器。
    pub fn into_inner(self) -> R {
        self.reader
    }
}

impl<R: BufRead + Send> StreamDataset for LineDataset<R> {
    type Sample = String;

    fn len_hint(&self) -> Option<usize> {
        self.hint
    }

    fn next_batch(&mut self, n: usize) -> Result<Option<Vec<String>>> {
        if n == 0 {
            return Ok(Some(Vec::new()));
        }
        let mut batch = Vec::with_capacity(n);
        while batch.len() < n {
            let mut line = String::new();
            let read = self
                .reader
                .read_line(&mut line)
                .map_err(|e| FrameError::InvalidState(format!("line read failed: {e}")))?;
            if read == 0 {
                break;
            }
            if line.ends_with('\n') {
                line.pop();
                if line.ends_with('\r') {
                    line.pop();
                }
            }
            batch.push(line);
        }
        if batch.is_empty() {
            return Ok(None);
        }
        Ok(Some(batch))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    crate::rstest!(vec_dataset_returns_cloned_samples_and_rejects_oob, [] {
        let ds = VecDataset::new(vec![10i32, 20, 30]);
        assert_eq!(ds.len(), 3);
        assert_eq!(ds.sample(1).expect("sample"), 20);
        assert!(ds.sample(3).is_err());
    });

    crate::rstest!(iter_dataset_takes_batches_tracks_taken_and_exhausts, [] {
        let items: Vec<Result<i32>> = vec![Ok(1), Ok(2), Ok(3), Ok(4), Ok(5)];
        let mut ds = IterDataset::new(items.into_iter(), Some(5));
        assert_eq!(ds.len_hint(), Some(5));
        assert_eq!(
            ds.next_batch(2).expect("batch").expect("some"),
            vec![1, 2]
        );
        assert_eq!(ds.taken(), 2);
        assert_eq!(
            ds.next_batch(2).expect("batch").expect("some"),
            vec![3, 4]
        );
        // 末批残量 < n 按实际条数返回。
        assert_eq!(
            ds.next_batch(2).expect("batch").expect("some"),
            vec![5]
        );
        assert_eq!(ds.taken(), 5);
        // 耗尽返回 None；n==0 空批不推进。
        assert!(ds.next_batch(2).expect("batch").is_none());
        assert_eq!(
            ds.next_batch(0).expect("batch").expect("some"),
            Vec::<i32>::new()
        );
        assert_eq!(ds.taken(), 5);
    });

    crate::rstest!(iter_dataset_propagates_iter_error, [] {
        let items: Vec<Result<i32>> = vec![
            Ok(1),
            Err(FrameError::InvalidState("boom".into())),
            Ok(2),
        ];
        let mut ds = IterDataset::new(items.into_iter(), Some(3));
        let err = ds.next_batch(2).expect_err("error propagates");
        assert!(err.to_string().contains("boom"), "{err}");
    });

    crate::rstest!(cursor_dataset_streams_memory_dataset_in_order, [] {
        let inner = VecDataset::new(vec![10i32, 20, 30, 40]);
        let mut cur = CursorDataset::new(inner);
        assert_eq!(cur.len_hint(), Some(4));
        assert_eq!(
            cur.next_batch(3).expect("batch").expect("some"),
            vec![10, 20, 30]
        );
        assert_eq!(cur.pos(), 3);
        assert_eq!(
            cur.next_batch(3).expect("batch").expect("some"),
            vec![40]
        );
        assert!(cur.next_batch(1).expect("batch").is_none());
        assert_eq!(cur.pos(), 4);
    });

    crate::rstest!(line_dataset_reads_strips_line_endings_and_exhausts, [] {
        // 三行：普通行 / CRLF 行 / 空行；末尾无换行的行也产出。
        let text = b"alpha\nbeta\r\n\nomega";
        let mut ds = LineDataset::new(Cursor::new(text.as_slice()), Some(4));
        assert_eq!(
            ds.next_batch(2).expect("batch").expect("some"),
            vec!["alpha".to_string(), "beta".to_string()]
        );
        assert_eq!(
            ds.next_batch(2).expect("batch").expect("some"),
            vec!["".to_string(), "omega".to_string()]
        );
        assert!(ds.next_batch(1).expect("batch").is_none());
    });

    crate::rstest!(line_dataset_reads_utf8_lines, [] {
        let text = "第一行\n第二行\r\n".as_bytes();
        let mut ds = LineDataset::new(Cursor::new(text), Some(2));
        assert_eq!(
            ds.next_batch(2).expect("batch").expect("some"),
            vec!["第一行".to_string(), "第二行".to_string()]
        );
        assert!(ds.next_batch(1).expect("batch").is_none());
    });
}
