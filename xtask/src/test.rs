//! 阶段选择层单测：默认集、`all`、按 id、分类展开与未知键都可在测试树复核。

use llm::rstest;
use testkit::gate::GateConfig;

use crate::runner::{bench_archive_dir, command_line};
use crate::stage::{self, Stage, Unknown};

rstest!(default_selection_tracks_default_flag, [] {
    let selection = stage::parse(vec![]).expect("default selection");
    assert!(!selection.stages.is_empty());
    assert!(selection.stages.iter().all(|stage| stage.is_default));
});

rstest!(all_expands_full_table, [] {
    let selection = stage::parse(vec!["all".to_owned()]).expect("all");
    assert_eq!(selection.stages.len(), stage::STAGES.len());
});

rstest!(by_id_hits_single_stage, [] {
    let selection = stage::parse(vec!["check".to_owned()]).expect("by id");
    assert_eq!(selection.stages.len(), 1);
    assert_eq!(selection.stages[0].id, "check");
});

rstest!(category_expands_group, [] {
    let selection = stage::parse(vec!["lint".to_owned()]).expect("category");
    assert!(!selection.stages.is_empty());
    assert!(selection.stages.iter().all(|stage| stage.category == "lint"));
});

rstest!(unknown_id_errors, [] {
    assert!(matches!(
        stage::parse(vec!["nope".to_owned()]),
        Err(Unknown(_))
    ));
});

rstest!(iai_shares_bench_category, [] {
    let bench = stage::STAGES
        .iter()
        .find(|stage| stage.id == "bench")
        .expect("bench stage");
    let iai = stage::STAGES
        .iter()
        .find(|stage| stage.id == "iai")
        .expect("iai stage");
    assert_eq!(bench.category, iai.category);
});

rstest!(iai_stage_filters_deterministic_cases, [] {
    let selection = stage::parse(vec!["iai".to_owned()]).expect("iai stage");
    let stage = selection.stages[0];
    assert_eq!(stage.id, "iai");
    assert!(stage.args.contains(&"iai"));
});

rstest!(help_flag_sets_view, [] {
    let selection = stage::parse(vec!["--help".to_owned()]).expect("help");
    assert!(selection.help);
});

rstest!(exclude_removes_stage_from_default_set, [] {
    let selection =
        stage::parse(vec!["--exclude".to_owned(), "check".to_owned()]).expect("exclude");
    assert!(selection.stages.iter().all(|stage| stage.id != "check"));
    assert!(!selection.stages.is_empty());
});

rstest!(exclude_removes_from_all, [] {
    let selection = stage::parse(vec![
        "all".to_owned(),
        "--exclude".to_owned(),
        "clippy".to_owned(),
    ])
    .expect("all exclude");
    assert!(selection.stages.iter().all(|stage| stage.id != "clippy"));
    assert_eq!(selection.stages.len(), stage::STAGES.len() - 1);
});

rstest!(exclude_without_value_is_unknown, [] {
    assert!(matches!(
        stage::parse(vec!["--exclude".to_owned()]),
        Err(Unknown(_))
    ));
});

rstest!(dry_run_flag_sets_view, [] {
    let selection = stage::parse(vec!["--dry-run".to_owned()]).expect("dry-run");
    assert!(selection.dry_run);
});

rstest!(list_flag_sets_view, [] {
    let selection = stage::parse(vec!["--list".to_owned()]).expect("list");
    assert!(selection.list);
});

rstest!(duplicate_pick_is_deduped, [] {
    let selection = stage::parse(vec!["check".to_owned(), "check".to_owned()]).expect("dup");
    assert_eq!(selection.stages.len(), 1);
});

rstest!(category_and_id_pick_deduped, [] {
    let selection = stage::parse(vec!["lint".to_owned(), "clippy".to_owned()]).expect("mix");
    let clippy = selection
        .stages
        .iter()
        .filter(|stage| stage.id == "clippy")
        .count();
    assert_eq!(clippy, 1);
    assert!(selection.stages.iter().all(|stage| stage.category == "lint"));
});

rstest!(cargo_constructor_fixes_program_and_scope, [] {
    let stage = stage::Stage::cargo("x", "lint", "tool", &["a"], false);
    assert_eq!(stage.program, "cargo");
    assert!(!stage.per_package);
});

rstest!(external_constructor_keeps_program, [] {
    let stage = stage::Stage::external("typos", "t", "lint", "typos", &[], true);
    assert_eq!(stage.program, "typos");
    assert!(stage.is_default);
});

rstest!(package_constructor_marks_per_package, [] {
    let stage = stage::Stage::cargo_package("o", "arch", "modules", &["x"]);
    assert!(stage.per_package);
    assert!(stage.is_default);
});

rstest!(every_stage_category_is_registered, [] {
    for stage in stage::STAGES {
        assert!(stage::CATEGORIES.contains(&stage.category));
    }
});

rstest!(health_passes_on_table, [] {
    stage::health().expect("stage table healthy");
});

rstest!(package_extra_stays_before_double_dash, [] {
    let stage = Stage::cargo(
        "bench",
        "bench",
        "criterion",
        &["test", "--release", "--", "--ignored", "--nocapture", "bench"],
        false,
    );
    let (_program, args) = command_line(&stage, &["-p".into(), "testkit".into(), "--lib".into()]);
    let dash = args.iter().position(|arg| arg == "--").expect("separator present");
    assert!(args[..dash].contains(&"-p".to_string()));
    assert!(args[..dash].contains(&"--lib".to_string()));
    assert!(args[dash + 1..].contains(&"bench".to_string()));
});

rstest!(package_extra_appends_without_separator, [] {
    let stage = Stage::cargo("lint", "lint", "clippy", &["clippy", "--workspace"], false);
    let (_program, args) = command_line(&stage, &["-p".into(), "llm".into()]);
    assert_eq!(args, &["clippy", "--workspace", "-p", "llm"]);
});

rstest!(gpu_bench_stage_registered_in_bench_category, [] {
    let stage = stage::STAGES
        .iter()
        .find(|stage| stage.id == "gpu-bench")
        .expect("gpu-bench stage");
    assert_eq!(stage.category, "bench");
    assert!(stage.args.contains(&"gpu_"));
});

rstest!(gpu_bench_archive_dir_isolated_from_cpu, [] {
    let gate = GateConfig::default();
    let gpu = stage::STAGES
        .iter()
        .find(|stage| stage.id == "gpu-bench")
        .expect("gpu-bench stage");
    let cpu = stage::STAGES
        .iter()
        .find(|stage| stage.id == "bench")
        .expect("bench stage");
    assert_eq!(bench_archive_dir(gpu, &gate), "target/bench/gpu");
    assert_eq!(bench_archive_dir(cpu, &gate), "target/bench");
});

rstest!(by_category_unknown_returns_empty, [] {
    assert!(stage::by_category("no-such-category").is_empty());
    assert!(!stage::by_category("bench").is_empty());
});
