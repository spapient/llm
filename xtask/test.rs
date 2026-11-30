//! 阶段选择层单测：默认集、`all`、按 id、分类展开与未知键都可在测试树复核。

use llm2::rstest;

use crate::stage::{self, Unknown};

rstest!(default_selection_tracks_default_flag, [] {
    let selection = stage::parse(vec![]).expect("default selection");
    assert!(!selection.stages.is_empty());
    assert!(selection.stages.iter().all(|stage| stage.default));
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
