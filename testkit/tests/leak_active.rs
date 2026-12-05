//! 计数分配器真实安装的泄漏门禁：本集成目标独立于 lib 测试树注册全局分配器，
//! 门禁必须真实取证（`Balanced` / `Violation`），不得回退 `SkippedInactive`。

use llm::alloc::{measure, CountingAlloc};
use llm::dtype::DType;
use llm::engine::paged_kv::{PagedKvConfig, PagedKvManager};
use llm::engine::sampler::{GreedySampler, Sampler, SamplingConfig, TopPSampler};
use llm::identity::DeviceId;
use llm::shape::Shape;
use llm::storage::Storage;
use llm::tensor::TensorView;
use testkit::gate::{run_leak_gate, LeakVerdict};

/// 本目标全部分配（含测试 harness 自身）走计数分配器；`mark_active` 后门禁即生效。
#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc::new();

/// 平衡闭包（零分配零释放）必须给出真实 `Balanced` 裁决，而不是跳过。
#[test]
fn balanced_round_verdict_is_real() {
    CountingAlloc::mark_active();
    assert!(CountingAlloc::is_active());
    let verdict = run_leak_gate(|| ());
    assert!(
        matches!(verdict, LeakVerdict::Balanced { .. }),
        "空闭包应真实通过，got {verdict:?}"
    );
}

/// 每轮故意泄漏一个 256B 块：真实安装下必须检出 `Violation`，证明门禁不再空转。
#[test]
fn leak_is_detected_under_real_allocator() {
    CountingAlloc::mark_active();
    let verdict = run_leak_gate(|| {
        let _ = Box::leak(Box::new([0u8; 256]));
    });
    assert!(
        matches!(verdict, LeakVerdict::Violation(_)),
        "泄漏必须被检出，got {verdict:?}"
    );
}

/// 主机连续 F32 一维视图（与 lib 侧 `fixture_f32` 同构造口径，测试夹具）。
fn host_f32_view(elems: &[f32]) -> TensorView {
    let mut bytes = Vec::with_capacity(elems.len() * 4);
    for e in elems {
        bytes.extend_from_slice(&e.to_le_bytes());
    }
    let storage = Storage::from_host(bytes, DType::F32, DeviceId::cpu());
    TensorView::contiguous(storage, Shape::new(&[elems.len()])).expect("view")
}

/// 预热一次后，逐 token 调用不得有任何分配（logits 解码走每线程暂存）。
fn assert_zero_alloc_after_warmup<R, F>(warm: impl FnOnce() -> R, hot: F) -> R
where
    F: FnOnce() -> R,
{
    let _ = warm();
    let Some((stats, out)) = measure(hot) else {
        panic!("counting allocator inactive");
    };
    assert_eq!(
        (stats.alloc_count, stats.free_count, stats.requested_bytes),
        (0, 0, 0),
        "热路径不得分配/释放，got {stats:?}"
    );
    out
}

/// 贪心采样热路径：预热后零分配，且结果不变。
#[test]
fn greedy_sampler_hot_path_is_zero_alloc() {
    CountingAlloc::mark_active();
    let view = host_f32_view(&[0.1, 0.9, -0.2]);
    let sampler = GreedySampler;
    let cfg = SamplingConfig::default();
    assert_eq!(
        assert_zero_alloc_after_warmup(
            || sampler.sample(&view, &cfg).expect("warm"),
            || sampler.sample(&view, &cfg).expect("hot"),
        ),
        1
    );
}

/// top-p 与 top-k 两条截断路径：预热后零分配，且抽取结果与 lib 侧已知口径一致。
#[test]
fn topp_sampler_hot_path_is_zero_alloc() {
    CountingAlloc::mark_active();
    let view = host_f32_view(&[2.0, 1.0, -2.0]);
    let sampler = TopPSampler::new(7);
    // top-p 0.5：softmax ≈ [0.721, 0.265, 0.013]，只留首词。
    let top_p = SamplingConfig {
        top_p: 0.5,
        ..Default::default()
    };
    assert_eq!(
        assert_zero_alloc_after_warmup(
            || sampler.sample(&view, &top_p).expect("warm"),
            || sampler.sample(&view, &top_p).expect("hot"),
        ),
        0
    );
    // top-k 1：只留 argmax，累积概率必达 1，抽取恒为首词；走 top-k 序号工作区路径。
    let top_k = SamplingConfig {
        top_k: 1,
        ..Default::default()
    };
    assert_eq!(
        assert_zero_alloc_after_warmup(
            || sampler.sample(&view, &top_k).expect("warm"),
            || sampler.sample(&view, &top_k).expect("hot"),
        ),
        0
    );
}

/// 分页 KV 查询热路径（可用块数 / 块表视图）零分配：块表返回共享切片，不拷贝。
#[test]
fn paged_kv_hot_queries_are_zero_alloc() {
    CountingAlloc::mark_active();
    let cfg = PagedKvConfig {
        block_size: 16,
        num_blocks: 8,
        num_layers: 1,
        num_kv_heads: 1,
        head_dim: 8,
        dtype: DType::F32,
    };
    let mut kv = PagedKvManager::new(cfg);
    assert!(!kv.alloc(1, 3).expect("alloc").is_empty());

    assert!(assert_zero_alloc_after_warmup(|| kv.available(), || kv.available()) > 0);
    assert_eq!(
        assert_zero_alloc_after_warmup(
            || kv.table(1).map(|t| t.len()),
            || kv.table(1).map(|t| t.len())
        ),
        Some(1)
    );
}
