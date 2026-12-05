//! 加载器：数据集 → 一轮批序列；含多 rank 分片采样器与流式加载器。
//!
//! 一轮流程：全量下标 → 分布式 rank 切片 → 确定性洗牌（种子 + epoch 派生随机流）→
//! 定长切批 → 按批下标回取样本。洗牌可复现：同种子同 epoch 产出同序；epoch 推进换流。
//! 流式源（无随机访问）走 [`StreamLoader`]，按序取批不落全量下标。

use crate::data::batcher::{Batch, BatchConfig};
use crate::data::dataset::{Dataset, StreamDataset};
use crate::std::error::{FrameError, Result};
use crate::std::rng::{Rng, XorShift64};

/// 分布式采样切片：洗牌后按 `rank` 取 `world` 路模子集，各 rank 样本不重叠。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DistributedSampler {
    pub rank: usize,
    pub world: usize,
    pub shuffle: bool,
    pub seed: u64,
    pub epoch: u64,
}

impl DistributedSampler {
    /// 单机默认切片：world=1、rank=0，整集遍历。
    pub fn single() -> Self {
        Self {
            rank: 0,
            world: 1,
            shuffle: false,
            seed: 0,
            epoch: 0,
        }
    }

    /// 校验 rank/world 坐标合法。
    pub fn validate(&self) -> Result<()> {
        if self.world == 0 {
            return Err(FrameError::InvalidState("world size must be > 0".into()));
        }
        if self.rank >= self.world {
            return Err(FrameError::InvalidState(format!(
                "rank {} out of range [0, {})",
                self.rank, self.world
            )));
        }
        Ok(())
    }

    /// 产出本 rank 一轮下标：可选洗牌后按路模切片。
    pub fn indices(&self, len: usize) -> Result<Vec<usize>> {
        self.validate()?;
        let mut indices: Vec<usize> = (0..len).collect();
        if self.shuffle {
            let rng = XorShift64::new(self.seed.wrapping_add(self.epoch));
            fisher_yates(&mut indices, &rng)?;
        }
        let owned: Vec<usize> = indices
            .into_iter()
            .enumerate()
            .filter(|(i, _)| i % self.world == self.rank)
            .map(|(_, idx)| idx)
            .collect();
        Ok(owned)
    }
}

/// 数据加载器：绑定数据集与批配置，逐轮产出批。
pub struct DataLoader<D: Dataset> {
    dataset: D,
    config: BatchConfig,
    sampler: DistributedSampler,
}

impl<D: Dataset> DataLoader<D> {
    /// 单机构造（world=1）。
    pub fn new(dataset: D, config: BatchConfig) -> Result<Self> {
        Self::with_sampler(dataset, config, DistributedSampler::single())
    }

    /// 多 rank 构造：显式指定分片坐标。
    pub fn with_sampler(
        dataset: D,
        config: BatchConfig,
        sampler: DistributedSampler,
    ) -> Result<Self> {
        config.validate()?;
        sampler.validate()?;
        Ok(Self {
            dataset,
            config,
            sampler,
        })
    }

    /// 当前 epoch 坐标。
    pub fn epoch(&self) -> u64 {
        self.sampler.epoch
    }

    /// 推进到下一轮（洗牌随机流换流）。
    pub fn advance_epoch(&mut self) {
        self.sampler.epoch += 1;
    }

    /// 产出本 rank 一轮全部批；空数据集返回空批序列。
    pub fn batches(&self) -> Result<Vec<Batch<D::Sample>>> {
        let indices = self.sampler.indices(self.dataset.len())?;
        self.config
            .split(&indices)
            .iter()
            .map(|batch_indices| {
                let samples = batch_indices
                    .iter()
                    .map(|&idx| self.dataset.sample(idx))
                    .collect::<Result<Vec<_>>>()?;
                Ok(Batch {
                    indices: batch_indices.clone(),
                    samples,
                })
            })
            .collect()
    }
}

/// 流式加载器：绑定流式数据集与批配置，按序取批。批下标为全局取样序（连续区间，
/// 自 0 递增）；流式源无随机访问，不洗牌、不分片（多机分片由上游流切分完成）。
pub struct StreamLoader<S: StreamDataset> {
    dataset: S,
    config: BatchConfig,
    seen: usize,
}

impl<S: StreamDataset> StreamLoader<S> {
    /// 绑定流式数据集与批配置。
    pub fn new(dataset: S, config: BatchConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            dataset,
            config,
            seen: 0,
        })
    }

    /// 已产出样本总数。
    pub fn seen(&self) -> usize {
        self.seen
    }

    /// 取下一批（含取样序下标区间）；耗尽返回 `Ok(None)`。`drop_last` 语义与
    /// [`BatchConfig::split`] 一致：不足一批的残批丢弃——流式样本已消费不可回退，
    /// 丢弃即不再进入任何批。
    pub fn batch(&mut self) -> Result<Option<Batch<S::Sample>>> {
        let n = self.config.batch_size;
        loop {
            let samples = match self.dataset.next_batch(n)? {
                Some(samples) => samples,
                None => return Ok(None),
            };
            if samples.len() < n && self.config.drop_last {
                continue;
            }
            let start = self.seen;
            self.seen += samples.len();
            return Ok(Some(Batch {
                indices: (start..start + samples.len()).collect(),
                samples,
            }));
        }
    }
}

/// Fisher–Yates 原地洗牌；拒绝采样取下标，避免模偏差。
fn fisher_yates<R: Rng>(indices: &mut [usize], rng: &R) -> Result<()> {
    for i in (1..indices.len()).rev() {
        let j = rng.uniform_usize(i + 1)?;
        indices.swap(i, j);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::dataset::VecDataset;

    crate::rstest!(loader_yields_batches_with_sampled_samples, [] {
        let ds = VecDataset::new(vec![10i32, 20, 30, 40, 50]);
        let cfg = BatchConfig {
            batch_size: 2,
            drop_last: false,
        };
        let loader = DataLoader::new(ds, cfg).expect("loader");
        let batches = loader.batches().expect("batches");
        assert_eq!(batches.len(), 3);
        assert_eq!(batches[0].samples, vec![10, 20]);
        assert_eq!(batches[1].samples, vec![30, 40]);
        assert_eq!(batches[2].samples, vec![50]);
    });

    crate::rstest!(loader_drop_last_drops_partial_tail, [] {
        let ds = VecDataset::new(vec![10i32, 20, 30, 40, 50]);
        let cfg = BatchConfig {
            batch_size: 2,
            drop_last: true,
        };
        let loader = DataLoader::new(ds, cfg).expect("loader");
        let batches = loader.batches().expect("batches");
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[1].samples, vec![30, 40]);
    });

    crate::rstest!(distributed_sampler_splits_non_overlapping_indices, [] {
        let sampler = DistributedSampler {
            rank: 0,
            world: 2,
            shuffle: false,
            seed: 0,
            epoch: 0,
        };
        let rank0 = sampler.indices(6).expect("indices");
        let mut sampler1 = sampler.clone();
        sampler1.rank = 1;
        let rank1 = sampler1.indices(6).expect("indices");
        assert_eq!(rank0, vec![0, 2, 4]);
        assert_eq!(rank1, vec![1, 3, 5]);
        // 两 rank 并集覆盖全集、无交集。
        let mut union: Vec<usize> = rank0.into_iter().chain(rank1).collect();
        union.sort();
        assert_eq!(union, vec![0, 1, 2, 3, 4, 5]);
    });

    crate::rstest!(shuffle_is_deterministic_per_seed_epoch, [] {
        let mk = |epoch: u64| {
            let sampler = DistributedSampler {
                rank: 0,
                world: 1,
                shuffle: true,
                seed: 7,
                epoch,
            };
            sampler.indices(8).expect("indices")
        };
        assert_eq!(mk(0), mk(0));
        assert_ne!(mk(0), mk(1));
    });

    crate::rstest!(sampler_rejects_bad_rank_world, [] {
        let bad = DistributedSampler {
            rank: 2,
            world: 2,
            shuffle: false,
            seed: 0,
            epoch: 0,
        };
        assert!(bad.indices(4).is_err());
    });

    crate::rstest!(loader_empty_dataset_yields_no_batches, [] {
        let ds = VecDataset::new(Vec::<i32>::new());
        let loader = DataLoader::new(ds, BatchConfig::default()).expect("loader");
        assert!(loader.batches().expect("batches").is_empty());
    });

    crate::rstest!(loader_batch_indices_align_with_samples, [] {
        let ds = VecDataset::new(vec![10i32, 20, 30, 40, 50]);
        let cfg = BatchConfig {
            batch_size: 2,
            drop_last: false,
        };
        let loader = DataLoader::new(ds, cfg).expect("loader");
        let batches = loader.batches().expect("batches");
        for batch in &batches {
            for (&idx, &sample) in batch.indices.iter().zip(batch.samples.iter()) {
                assert_eq!(sample, ((idx + 1) * 10) as i32);
            }
        }
    });

    crate::rstest!(loader_advance_epoch_reshuffles_sequence, [] {
        let sampler = DistributedSampler {
            rank: 0,
            world: 1,
            shuffle: true,
            seed: 7,
            epoch: 0,
        };
        let ds = VecDataset::new((0..16).collect::<Vec<i32>>());
        let mut loader = DataLoader::with_sampler(
            ds,
            BatchConfig {
                batch_size: 4,
                drop_last: false,
            },
            sampler,
        )
        .expect("loader");
        let first: Vec<Vec<i32>> = loader
            .batches()
            .expect("first")
            .into_iter()
            .map(|b| b.samples)
            .collect();
        loader.advance_epoch();
        let second: Vec<Vec<i32>> = loader
            .batches()
            .expect("second")
            .into_iter()
            .map(|b| b.samples)
            .collect();
        assert_ne!(first, second, "epoch 推进后洗牌序列应换流");
    });

    crate::rstest!(loader_is_send_sync, [] {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<DataLoader<VecDataset<i32>>>();
    });

    crate::rstest!(distributed_loader_partitions_batches_across_ranks, [] {
        let cfg = BatchConfig {
            batch_size: 2,
            drop_last: false,
        };
        let mk = |rank: usize| {
            let ds = VecDataset::new(vec![10i32, 20, 30, 40, 50, 60]);
            let sampler = DistributedSampler {
                rank,
                world: 2,
                shuffle: false,
                seed: 0,
                epoch: 0,
            };
            DataLoader::with_sampler(ds, cfg.clone(), sampler)
                .expect("loader")
                .batches()
                .expect("batches")
                .into_iter()
                .flat_map(|b| b.indices)
                .collect::<Vec<usize>>()
        };
        let mut union: Vec<usize> = mk(0).into_iter().chain(mk(1)).collect();
        union.sort();
        assert_eq!(union, vec![0, 1, 2, 3, 4, 5]);
    });

    crate::rstest!(stream_loader_yields_indexed_batches_in_source_order, [] {
        use crate::data::dataset::CursorDataset;
        let ds = CursorDataset::new(VecDataset::new(vec![10i32, 20, 30, 40, 50]));
        let cfg = BatchConfig {
            batch_size: 2,
            drop_last: false,
        };
        let mut loader = StreamLoader::new(ds, cfg).expect("stream loader");
        let b0 = loader.batch().expect("b0").expect("some");
        assert_eq!(b0.indices, vec![0, 1]);
        assert_eq!(b0.samples, vec![10, 20]);
        let b1 = loader.batch().expect("b1").expect("some");
        assert_eq!(b1.indices, vec![2, 3]);
        assert_eq!(b1.samples, vec![30, 40]);
        let b2 = loader.batch().expect("b2").expect("some");
        assert_eq!(b2.indices, vec![4]);
        assert_eq!(b2.samples, vec![50]);
        assert!(loader.batch().expect("done").is_none());
        assert_eq!(loader.seen(), 5);
    });

    crate::rstest!(stream_loader_matches_memory_loader_on_same_config, [] {
        use crate::data::dataset::{CursorDataset, VecDataset};
        let samples = vec![1i32, 2, 3, 4, 5, 6, 7];
        let cfg = BatchConfig {
            batch_size: 3,
            drop_last: false,
        };
        let memory = DataLoader::new(VecDataset::new(samples.clone()), cfg.clone())
            .expect("memory loader")
            .batches()
            .expect("batches");
        let mut stream = StreamLoader::new(CursorDataset::new(VecDataset::new(samples)), cfg)
            .expect("stream loader");
        let mut streamed = Vec::new();
        while let Some(b) = stream.batch().expect("batch") {
            streamed.push(b);
        }
        assert_eq!(memory.len(), streamed.len(), "批数一致");
        for (m, s) in memory.iter().zip(streamed.iter()) {
            assert_eq!(m.indices, s.indices, "取样序下标一致");
            assert_eq!(m.samples, s.samples, "批样本一致");
        }
    });

    crate::rstest!(stream_loader_drop_last_discards_partial_tail, [] {
        use crate::data::dataset::CursorDataset;
        let ds = CursorDataset::new(VecDataset::new(vec![10i32, 20, 30, 40, 50]));
        let cfg = BatchConfig {
            batch_size: 2,
            drop_last: true,
        };
        let mut loader = StreamLoader::new(ds, cfg).expect("stream loader");
        let mut count = 0;
        while let Some(b) = loader.batch().expect("batch") {
            assert_eq!(b.samples.len(), 2, "残批已丢弃");
            count += 1;
        }
        assert_eq!(count, 2);
        assert_eq!(loader.seen(), 4);
    });
}
