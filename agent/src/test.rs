//! 档案与账本的纯函数单测：排序、校验、任务书、测量解析。
//!
//! 随仓档案本身也进测试：`shipped_archive_is_consistent` 直接装 `.cargo/agent/agent.toml`，
//! 档案改坏时先在这里红，而不是等到动手重构才发现。

use llm::rstest;

use crate::ledger::Ledger;
use crate::spec::{Kind, Spec, Task};

/// 造一条最小任务：验收 / 触及 / 门禁各一项，字段固定便于比较。
fn task(id: &str, phase: u32, blocking: bool, impact: u32, risk: u32) -> Task {
    Task {
        id: id.to_owned(),
        phase,
        kind: Kind::Wire,
        blocking,
        impact,
        risk,
        net_lines: 0,
        entries: 0,
        title: format!("task {id}"),
        accept: vec!["acceptance".to_owned()],
        touches: vec!["src/lib.rs".to_owned()],
        gate: vec!["fmt".to_owned()],
    }
}

/// 造一条减量任务：申报净删行数与被消解的条目数。
fn sink(id: &str, net_lines: i64, entries: u32) -> Task {
    Task {
        kind: Kind::Sink,
        net_lines,
        entries,
        ..task(id, 2, false, 5, 2)
    }
}

/// 造一份档案：预算固定，任务由调用方给。
fn spec(tasks: Vec<Task>) -> Spec {
    Spec {
        version: 1,
        max_diff_lines: 300,
        max_files: 3,
        target_net_lines: -1300,
        tasks,
    }
}

rstest!(rank_orders_by_phase_then_blocking, [] {
    let spec = spec(vec![
        task("p3", 3, true, 5, 1),
        task("p1b", 1, false, 5, 1),
        task("p1a", 1, true, 1, 5),
    ]);
    let ids: Vec<&str> = spec.rank().iter().map(|task| task.id.as_str()).collect();
    assert_eq!(ids, ["p1a", "p1b", "p3"]);
});

rstest!(rank_breaks_ties_by_id, [] {
    let spec = spec(vec![task("b", 1, false, 3, 3), task("a", 1, false, 3, 3)]);
    let ids: Vec<&str> = spec.rank().iter().map(|task| task.id.as_str()).collect();
    assert_eq!(ids, ["a", "b"]);
});

rstest!(health_rejects_duplicate_id, [] {
    let spec = spec(vec![task("a", 1, false, 3, 3), task("a", 2, false, 3, 3)]);
    assert!(spec.health().is_err());
});

rstest!(health_rejects_out_of_range_impact, [] {
    let spec = spec(vec![task("a", 1, false, 6, 3)]);
    assert!(spec.health().is_err());
});

rstest!(health_rejects_empty_acceptance, [] {
    let mut invalid = task("a", 1, false, 3, 3);
    invalid.accept.clear();
    assert!(spec(vec![invalid]).health().is_err());
});

rstest!(health_rejects_sink_without_removal, [] {
    assert!(spec(vec![sink("s", -40, 2)]).health().is_ok());
    assert!(spec(vec![sink("s", 40, 2)]).health().is_err());
    assert!(spec(vec![sink("s", -40, 0)]).health().is_err());
});

rstest!(kind_round_trips_through_names, [] {
    for kind in [Kind::Sink, Kind::Wire, Kind::Perf, Kind::Clean] {
        assert_eq!(Kind::from_name(kind.as_str()), Some(kind));
    }
    assert_eq!(Kind::from_name("refactor"), None);
    assert!(Kind::Sink.removes_code());
    assert!(!Kind::Wire.removes_code());
});

rstest!(brief_carries_acceptance_and_gate, [] {
    let spec = spec(vec![task("A1", 2, true, 5, 2)]);
    let text = spec.brief(&spec.tasks[0]);
    assert!(text.contains("1. acceptance"));
    assert!(text.contains("cargo run -p xtask -- fmt"));
    assert!(text.contains("agent done A1 --evidence"));
});

rstest!(brief_states_reduction_contract, [] {
    let spec = spec(vec![sink("C1", -800, 12)]);
    let text = spec.brief(&spec.tasks[0]);
    assert!(text.contains("净删 ≥ 800 行"));
    assert!(text.contains("配置条目 12 条"));
});

rstest!(ledger_parses_last_record_wins, [] {
    let ledger = Ledger::from_text("a\t1\tfirst\nb\t2\tsecond\na\t3\tthird\n");
    assert_eq!(ledger.count(), 2);
    assert_eq!(ledger.evidence("a"), Some("third"));
    assert!(ledger.has("b"));
});

rstest!(ledger_skips_broken_lines, [] {
    let ledger = Ledger::from_text("# comment\n\nbroken\na\tNaN\tevidence\n");
    assert_eq!(ledger.count(), 0);
});

rstest!(ledger_parses_measurements, [] {
    let ledger = Ledger::from_text(
        "#measure\t1\tncloc=30000 files=81\nx\t2\tdone\n#measure\t3\tncloc=28000 files=80\n",
    );
    assert_eq!(ledger.count(), 1);
    let measures = ledger.measures();
    assert_eq!(measures.len(), 2);
    assert_eq!(measures[0].ncloc, 30_000);
    assert_eq!(measures[1].files, 80);
});

rstest!(ledger_drops_measure_without_both_fields, [] {
    let ledger = Ledger::from_text("#measure\t1\tncloc=30000\n");
    assert!(ledger.measures().is_empty());
});

rstest!(record_measure_dedupes_consecutive_same_value, [] {
    let path = std::env::temp_dir().join("agent-ledger-measure-dedup.tsv");
    let _ = std::fs::remove_file(&path);
    let mut ledger = Ledger::load(&path);
    ledger.record_measure(&path, 30_000, 81).expect("first measure");
    ledger
        .record_measure(&path, 30_000, 81)
        .expect("duplicate measure stays silent");
    ledger
        .record_measure(&path, 29_900, 81)
        .expect("changed measure recorded");
    assert_eq!(ledger.measures().len(), 2);
    let _ = std::fs::remove_file(&path);
});

rstest!(reduction_needs_pledged_delta, [] {
    let sink_task = sink("C1", -800, 2);
    let empty = Ledger::from_text("");
    assert!(crate::reduction_checked(&empty, &sink_task).is_err());

    let flat = Ledger::from_text("#measure\t1\tncloc=1000 files=10\n#measure\t2\tncloc=1000 files=10\n");
    assert!(crate::reduction_checked(&flat, &sink_task).is_err());

    let shrunk = Ledger::from_text("#measure\t1\tncloc=1000 files=10\n#measure\t2\tncloc=200 files=9\n");
    assert!(crate::reduction_checked(&shrunk, &sink_task).is_ok());

    let wired = task("B1", 1, true, 5, 3);
    assert!(crate::reduction_checked(&empty, &wired).is_ok());
});

rstest!(attribute_splits_owned_and_orphans, [] {
    let spec = spec(vec![task("B1", 1, true, 5, 3)]);
    let files = vec!["src/lib.rs".to_owned(), "src/graph.rs".to_owned()];
    let (owned, orphans) = crate::attribute(&spec, &files);
    assert_eq!(owned.len(), 1);
    assert_eq!(owned[0].1, ["B1"]);
    assert_eq!(orphans, ["src/graph.rs"]);
});

rstest!(status_path_resolves_rename_to_target, [] {
    assert_eq!(
        crate::status_path(" M src/nn/mod.rs").as_deref(),
        Some("src/nn/mod.rs")
    );
    assert_eq!(
        crate::status_path("RM src/nn/contract.rs -> src/nn/layer.rs").as_deref(),
        Some("src/nn/layer.rs")
    );
    assert_eq!(
        crate::status_path("?? src/new.rs").as_deref(),
        Some("src/new.rs")
    );
    assert_eq!(
        crate::status_path("D  src/old.rs").as_deref(),
        Some("src/old.rs")
    );
    assert_eq!(crate::status_path(""), None);
});

rstest!(shipped_archive_is_consistent, [] {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../.cargo/agent/agent.toml");
    let spec = Spec::load(path).expect("shipped archive loads");
    spec.health().expect("shipped archive is consistent");
    assert!(!spec.rank().is_empty());
});
