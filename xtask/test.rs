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
