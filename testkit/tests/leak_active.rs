//! 计数分配器真实安装的泄漏门禁：本集成目标独立于 lib 测试树注册全局分配器，
//! 门禁必须真实取证（`Balanced` / `Violation`），不得回退 `SkippedInactive`。

use llm::alloc::CountingAlloc;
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
