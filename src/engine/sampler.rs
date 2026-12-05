//! 采样管线：logits → 温度缩放 → softmax → top-k → top-p 核 → 重归一化 → 抽取。
//!
//! 截断顺序对齐 vLLM / Hugging Face：温度先于截断（冷却会改变哪些词存活），top-k 先于
//! top-p；核内至少保留 argmax，避免概率质量下溢时空集。惩罚项（重复 / 频率 / 存在）与
//! min-p 属后续 logits-processor 适配点，不在本闭环内。

use crate::dtype::DType;
use crate::std::error::{FrameError, Result};
use crate::std::reduce::{self, softmax_into};
use crate::std::rng::{Rng, XorShift64};
use crate::tensor::TensorView;
use std::cell::RefCell;

/// 温度低于该阈值视同贪心（对齐 vLLM `_SAMPLING_EPS`），不再除法缩放。
const TEMP_EPS: f32 = 1e-5;

/// 采样暂存：每线程一份、跨调用复用，逐 token 热路径零分配；容量只增不减，
/// 大词表下也只在首次使用时按词表规模一次性扩容。
#[derive(Default)]
struct SampleScratch {
    /// 解码后的 logits。
    vals: Vec<f32>,
    /// 温度缩放中间量。
    scaled: Vec<f32>,
    /// softmax 概率。
    probs: Vec<f32>,
    /// top-k / top-p 联合掩码。
    keep: Vec<bool>,
    /// 核内存活 (词 id, 重归一化概率)。
    alive: Vec<(usize, f32)>,
    /// top-k / top-p 的降序序号工作区（同一工作区两条路径复用）。
    order: Vec<usize>,
}

thread_local! {
    static SCRATCH: RefCell<SampleScratch> = RefCell::new(SampleScratch::default());
}

/// 借出本线程采样暂存执行采样主体；同一线程重入采样（采样器当前无此调用链）以
/// panic 暴露而非静默复制暂存。
fn with_scratch<R>(f: impl FnOnce(&mut SampleScratch) -> R) -> R {
    SCRATCH.with(|s| f(&mut s.borrow_mut()))
}

#[derive(Clone, Debug, PartialEq)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub max_new_tokens: usize,
    pub stop: Vec<u32>,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            max_new_tokens: 128,
            stop: Vec::new(),
        }
    }
}

/// 采样器：logits → 下一个 token id。
pub trait Sampler: Send + Sync {
    fn sample(&self, logits: &TensorView, cfg: &SamplingConfig) -> Result<u32>;
}

/// 贪心：argmax 原始 logits（不做温度 / 截断，对齐 vLLM greedy 分支）。
pub struct GreedySampler;

impl Sampler for GreedySampler {
    fn sample(&self, logits: &TensorView, _cfg: &SamplingConfig) -> Result<u32> {
        with_scratch(|s| {
            read_logits_into(logits, &mut s.vals)?;
            Ok(argmax(&s.vals)? as u32)
        })
    }
}

/// top-p（nucleus）采样；内部持确定性 xorshift64 状态，种子可复现。
pub struct TopPSampler {
    rng: XorShift64,
}

impl TopPSampler {
    /// `seed = 0` 时取固定非零初值，避免 xorshift 落入全零死状态。
    pub fn new(seed: u64) -> Self {
        Self {
            rng: XorShift64::new(seed),
        }
    }
}

impl Default for TopPSampler {
    fn default() -> Self {
        Self::new(0)
    }
}

impl Sampler for TopPSampler {
    fn sample(&self, logits: &TensorView, cfg: &SamplingConfig) -> Result<u32> {
        with_scratch(|s| {
            read_logits_into(logits, &mut s.vals)?;

            // 温度退化到 eps 以下视同贪心，避免除零与过尖数值。
            if cfg.temperature <= TEMP_EPS {
                return Ok(argmax(&s.vals)? as u32);
            }

            s.scaled.clear();
            s.scaled.extend(s.vals.iter().map(|v| v / cfg.temperature));
            softmax_into(&s.scaled, &mut s.probs);
            nucleus_mask_into(&s.probs, cfg.top_k, cfg.top_p, &mut s.keep, &mut s.order);

            s.alive.clear();
            s.alive.extend(
                s.probs
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| s.keep[*i])
                    .map(|(i, p)| (i, *p)),
            );
            if s.alive.is_empty() {
                return Ok(argmax(&s.vals)? as u32);
            }

            // 核内重归一化：截断后存活概率重新合计为 1。
            let mass: f32 = s.alive.iter().map(|(_, p)| *p).sum();
            if mass <= 0.0 || !mass.is_finite() {
                return Ok(argmax(&s.vals)? as u32);
            }
            for (_, p) in s.alive.iter_mut() {
                *p /= mass;
            }

            let last =
                s.alive.last().map(|(id, _)| *id).ok_or_else(|| {
                    FrameError::InvalidState("nucleus alive empty after mask".into())
                })?;
            let u = self.rng.next_f32();
            let mut cum = 0.0;
            for (id, p) in &s.alive {
                cum += p;
                if u <= cum {
                    return Ok(*id as u32);
                }
            }
            // 浮点累计尾差兜底：取核内最后一个存活词。
            Ok(last as u32)
        })
    }
}

/// 按采样配置选择采样器：存在 top-k / top-p 截断时走 nucleus 采样，否则贪心 argmax。
/// 新增采样策略在此分支登记，`Engine` 不直接引用具体采样器类型。
pub fn sampler_for(cfg: &SamplingConfig) -> Box<dyn Sampler> {
    if cfg.top_k > 0 || cfg.top_p < 1.0 {
        Box::new(TopPSampler::default())
    } else {
        Box::new(GreedySampler)
    }
}

/// 解码一维 logits 进调用方暂存 `out`（覆盖旧内容）；设备侧不透明存储与不支持精度
/// 显式拒绝。容量足够时不分配，供采样热路径每线程复用。
fn read_logits_into(view: &TensorView, out: &mut Vec<f32>) -> Result<()> {
    view.shape().rank_checked(1)?;
    let bytes = view.storage().host_bytes().ok_or_else(|| {
        FrameError::InvalidState("sampler cannot read foreign (device) logits".into())
    })?;
    let n = view.numel_checked()?;
    out.clear();
    if out.capacity() < n {
        out.reserve(n);
    }
    match view.dtype() {
        DType::F32 => {
            for i in 0..n {
                let word: [u8; 4] = bytes[i * 4..i * 4 + 4]
                    .try_into()
                    .map_err(|_| FrameError::Format("logits bytes truncated".into()))?;
                out.push(f32::from_le_bytes(word));
            }
        }
        DType::F64 => {
            for i in 0..n {
                let word: [u8; 8] = bytes[i * 8..i * 8 + 8]
                    .try_into()
                    .map_err(|_| FrameError::Format("logits bytes truncated".into()))?;
                out.push(f64::from_le_bytes(word) as f32);
            }
        }
        other => return Err(FrameError::UnsupportedDtype(other.as_str())),
    }
    Ok(())
}

/// 取最大 logit 下标；平局取下标最小者（确定性）。空输入报内部错误。
fn argmax(vals: &[f32]) -> Result<usize> {
    reduce::argmax(vals)
        .ok_or_else(|| FrameError::InvalidState("sampler received empty logits".into()))
}

/// top-k 与 top-p 联合掩码，写回调用方暂存 `keep`（长度重置为 `probs.len()`）；
/// `order` 为两条截断路径共用的序号工作区。`top_k = 0` 关闭；`top_p >= 1.0` 关闭。
fn nucleus_mask_into(
    probs: &[f32],
    top_k: usize,
    top_p: f32,
    keep: &mut Vec<bool>,
    order: &mut Vec<usize>,
) {
    let n = probs.len();
    keep.clear();
    keep.resize(n, true);

    if top_k > 0 && top_k < n {
        // 部分选择：只需前 k 个最大概率，不做全量排序；平局由后续核内抽样顺序兜底。
        order.clear();
        order.extend(0..n);
        let (top, _, _) = order.select_nth_unstable_by(top_k, |a, b| {
            probs[*b]
                .partial_cmp(&probs[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        keep.fill(false);
        for i in top {
            keep[*i] = true;
        }
    }

    if (0.0..1.0).contains(&top_p) {
        order.clear();
        order.extend((0..n).filter(|&i| keep[i]));
        order.sort_by(|a, b| {
            probs[*b]
                .partial_cmp(&probs[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut cum = 0.0;
        for (rank, &i) in order.iter().enumerate() {
            // 首词必留；此前累计已达阈值则后续截断，跨越阈值的词由上一步保留。
            if rank > 0 && cum >= top_p {
                keep[i] = false;
            }
            cum += probs[i];
        }
    }

    // 兜底：掩码不得把核掏空，至少保留概率最大者。
    if !keep.iter().any(|&k| k) {
        if let Ok(top) = argmax(probs) {
            keep[top] = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::fixture_f32;

    crate::rstest!(greedy_picks_argmax, [] {
        let logits = fixture_f32(&[3], &[0.1, 0.9, -0.2]);
        let sampler = GreedySampler;
        let cfg = SamplingConfig::default();
        assert_eq!(sampler.sample(&logits, &cfg).expect("sample"), 1);
    });

    crate::rstest!(greedy_tie_keeps_lowest_index, [] {
        let logits = fixture_f32(&[2], &[0.9, 0.9]);
        let sampler = GreedySampler;
        assert_eq!(
            sampler
                .sample(&logits, &SamplingConfig::default())
                .expect("sample"),
            0
        );
    });

    crate::rstest!(argmax_maps_empty_logits_to_invalid_state, [] {
        assert_eq!(argmax(&[0.1, 0.9, -0.2]).expect("argmax"), 1);
        assert!(matches!(argmax(&[]), Err(FrameError::InvalidState(_))));
    });

    crate::rstest!(topp_narrow_nucleus_keeps_only_top, [] {
        // softmax([2.0, 1.0, -2.0]) ≈ [0.721, 0.265, 0.013]；top-p 0.5 只留首词。
        let logits = fixture_f32(&[3], &[2.0, 1.0, -2.0]);
        let sampler = TopPSampler::new(7);
        let cfg = SamplingConfig {
            top_p: 0.5,
            ..Default::default()
        };
        assert_eq!(sampler.sample(&logits, &cfg).expect("sample"), 0);
    });

    crate::rstest!(topp_crossing_token_stays_in_nucleus, [] {
        // top-p 0.9：首词累计 0.721 < 0.9，第二词跨越阈值须保留；第三词被截断。
        let logits = fixture_f32(&[3], &[2.0, 1.0, -2.0]);
        let sampler = TopPSampler::new(11);
        let cfg = SamplingConfig {
            top_p: 0.9,
            ..Default::default()
        };
        let picked = sampler.sample(&logits, &cfg).expect("sample");
        assert!(picked == 0 || picked == 1);
    });

    crate::rstest!(topk_restricts_to_best_k, [] {
        let logits = fixture_f32(&[3], &[2.0, 1.0, -2.0]);
        let sampler = TopPSampler::new(3);
        let cfg = SamplingConfig {
            top_k: 1,
            ..Default::default()
        };
        assert_eq!(sampler.sample(&logits, &cfg).expect("sample"), 0);
    });

    crate::rstest!(temperature_at_floor_falls_back_to_argmax, [] {
        let logits = fixture_f32(&[3], &[0.1, 0.9, -0.2]);
        let sampler = TopPSampler::new(1);
        let cfg = SamplingConfig {
            temperature: 0.0,
            ..Default::default()
        };
        assert_eq!(sampler.sample(&logits, &cfg).expect("sample"), 1);
    });

    crate::rstest!(sampler_rejects_rank_two_logits, [] {
        let logits = fixture_f32(&[2, 2], &[0.1, 0.2, 0.3, 0.4]);
        let sampler = TopPSampler::default();
        assert!(sampler
            .sample(&logits, &SamplingConfig::default())
            .is_err());
    });

    crate::rstest!(sampler_seed_is_reproducible, [] {
        let logits = fixture_f32(&[4], &[1.0, 0.8, 0.6, 0.4]);
        let cfg = SamplingConfig::default();
        let first = TopPSampler::new(42)
            .sample(&logits, &cfg)
            .expect("sample");
        let second = TopPSampler::new(42)
            .sample(&logits, &cfg)
            .expect("sample");
        assert_eq!(first, second);
    });

    crate::rstest!(sampler_for_picks_greedy_without_cutoff, [] {
        let sampler = sampler_for(&SamplingConfig::default());
        let logits = fixture_f32(&[3], &[0.1, 0.9, -0.2]);
        assert_eq!(
            sampler.sample(&logits, &SamplingConfig::default()).expect("sample"),
            1
        );
    });

    crate::rstest!(sampler_for_picks_nucleus_with_top_p, [] {
        let cfg = SamplingConfig {
            top_p: 0.5,
            ..Default::default()
        };
        let sampler = sampler_for(&cfg);
        let logits = fixture_f32(&[3], &[2.0, 1.0, -2.0]);
        let picked = sampler.sample(&logits, &cfg).expect("nucleus samples");
        assert!(picked <= 2);
    });

    // ── 分布统计闸门：固定种子跑 trials 轮，经验频率须落在二项 3σ 区间内 ──

    /// 单枚 token 频率 / 概率失配明细。
    #[derive(Clone, Debug, PartialEq)]
    struct FrequencyMismatch {
        index: usize,
        frequency: f32,
        probability: f32,
    }

    /// 采样场景：logits / 温度 / top-p / 种子；统计口径（trials、z、slack）就近内联。
    struct SamplerScenario {
        name: &'static str,
        logits: [f32; 4],
        temperature: f32,
        top_p: f32,
        seed: u64,
    }

    const TRIALS: usize = 20_000;
    const GATE_Z: f32 = 3.0;
    const FREQ_SLACK: f32 = 1e-3;

    const SCENARIOS: [SamplerScenario; 3] = [
        SamplerScenario {
            name: "full_softmax",
            logits: [1.0, 0.5, -0.5, -1.0],
            temperature: 1.0,
            top_p: 1.0,
            seed: 20240101,
        },
        SamplerScenario {
            name: "temperature_sharpen",
            logits: [1.0, 0.5, -0.5, -1.0],
            temperature: 0.5,
            top_p: 1.0,
            seed: 20240102,
        },
        SamplerScenario {
            name: "nucleus_top_p",
            logits: [2.0, 1.0, -1.5, -2.0],
            temperature: 1.0,
            top_p: 0.6,
            seed: 20240103,
        },
    ];

    /// 独立标量 softmax：与生产实现（`std::reduce::softmax`）互不依赖，作分布 oracle。
    fn softmax(vals: &[f32]) -> Vec<f32> {
        let max = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let ex: Vec<f32> = vals.iter().map(|v| (v - max).exp()).collect();
        let sum: f32 = ex.iter().sum();
        if sum <= 0.0 || !sum.is_finite() {
            return vec![1.0 / ex.len() as f32; ex.len()];
        }
        ex.iter().map(|e| e / sum).collect()
    }

    /// 核内期望分布：按概率降序累计到 `top_p`，跨越阈值的词保留，其余置零；存活词重归一化。
    fn nucleus_expected(probs: &[f32], top_p: f32) -> Vec<f32> {
        let n = probs.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|a, b| {
            probs[*b]
                .partial_cmp(&probs[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut keep = vec![false; n];
        let mut cum = 0.0;
        for (rank, &i) in order.iter().enumerate() {
            keep[i] = !(rank > 0 && cum >= top_p);
            cum += probs[i];
        }

        let mass: f32 = (0..n).filter(|&i| keep[i]).map(|i| probs[i]).sum();
        probs
            .iter()
            .enumerate()
            .map(|(i, p)| if keep[i] { p / mass } else { 0.0 })
            .collect()
    }

    /// 频率对账：每枚 token 的经验频率落在二项 `3σ` 区间内；返回全部失配明细。
    fn check_distribution(
        freqs: &[usize],
        probs: &[f32],
        trials: usize,
        z: f32,
        slack: f32,
    ) -> Vec<FrequencyMismatch> {
        let n = trials as f32;
        freqs
            .iter()
            .zip(probs)
            .enumerate()
            .filter_map(|(index, (&count, &prob))| {
                let frequency = count as f32 / n;
                let margin = z * (prob * (1.0 - prob) / n).sqrt() + slack;
                ((frequency - prob).abs() > margin).then_some(FrequencyMismatch {
                    index,
                    frequency,
                    probability: prob,
                })
            })
            .collect()
    }

    /// 固定种子跑 `trials` 轮采样，返回各 token 命中次数。
    fn sample_frequencies(scenario: &SamplerScenario, trials: usize) -> Vec<usize> {
        let view = fixture_f32(&[scenario.logits.len()], &scenario.logits);
        let cfg = SamplingConfig {
            temperature: scenario.temperature,
            top_p: scenario.top_p,
            ..Default::default()
        };
        let sampler = TopPSampler::new(scenario.seed);
        let mut freqs = vec![0usize; scenario.logits.len()];
        for _ in 0..trials {
            let id = sampler.sample(&view, &cfg).expect("nucleus sampler draws");
            freqs[id as usize] += 1;
        }
        freqs
    }

    crate::rstest!(sampler_cases_match_distribution, [] {
        for case in &SCENARIOS {
            let freqs = sample_frequencies(case, TRIALS);
            let scaled: Vec<f32> = case
                .logits
                .iter()
                .map(|&v| v / case.temperature)
                .collect();
            let probs = if case.top_p < 1.0 {
                nucleus_expected(&softmax(&scaled), case.top_p)
            } else {
                softmax(&scaled)
            };
            for (i, &p) in probs.iter().enumerate() {
                if p == 0.0 {
                    assert_eq!(freqs[i], 0, "tail token {i} leaked into nucleus");
                }
            }
            let mismatches =
                check_distribution(&freqs, &probs, TRIALS, GATE_Z, FREQ_SLACK);
            assert!(
                mismatches.is_empty(),
                "distribution drift in {}: {mismatches:?}",
                case.name
            );
        }
    });

    crate::rstest!(distribution_gate_rejects_drift, [] {
        // 闸门自检：与期望分布显著偏离的合成频率必须被判失配，证明门禁本身能变红。
        let expected = vec![0.25, 0.25, 0.25, 0.25];
        let drifted = vec![900, 100, 0, 0];
        let mismatches = check_distribution(&drifted, &expected, 1000, 3.0, 1e-3);
        assert!(!mismatches.is_empty(), "drifted distribution must be flagged");
    });

    crate::rstest!(top_k_at_or_above_vocab_keeps_every_token, [] {
        // top-k ≥ 词表长度不触发部分选择，全部词进入核内抽样。
        let logits = fixture_f32(&[3], &[2.0, 1.0, -2.0]);
        let sampler = TopPSampler::new(3);
        let cfg = SamplingConfig {
            top_k: 5,
            ..Default::default()
        };
        let picked = sampler.sample(&logits, &cfg).expect("sample");
        assert!(picked < 3);
    });

    crate::rstest!(zero_seed_escapes_xorshift_dead_state, [] {
        // seed=0 经 |1 初值偏移，不落入 xorshift 全零死状态，可正常抽样。
        let logits = fixture_f32(&[3], &[0.1, 0.9, -0.2]);
        let sampler = TopPSampler::new(0);
        let picked = sampler
            .sample(&logits, &SamplingConfig::default())
            .expect("sample");
        assert!(picked < 3);
    });

    crate::rstest!(empty_logits_rejected, [] {
        let logits = fixture_f32(&[0], &[]);
        let sampler = GreedySampler;
        assert!(sampler
            .sample(&logits, &SamplingConfig::default())
            .is_err());
    });
}
