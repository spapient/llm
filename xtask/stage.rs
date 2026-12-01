//! 门禁阶段定义与选择展开。
//!
//! 阶段命令口径（`program`/`args`）与归属键（`category`/`tool`）只在此表声明，
//! 新增门禁追加一行即可，执行逻辑保持不变；自有 TOML 注册表接入留 P2。
//! 选择层为纯函数：默认集、`all`、分类展开与单阶段命中都可在测试树直接复核。

/// 一个门禁阶段：原生命令 + 注册表归属键。
#[derive(Clone, Copy, Debug)]
pub struct Stage {
    /// 阶段短名，作为命令行选择键与日志标识。
    pub id: &'static str,
    /// 命中注册表 `[categories]` 的分类键。
    pub category: &'static str,
    /// 命中注册表 `[tools]` 的工具键。
    pub tool: &'static str,
    /// 可执行入口（`cargo` 或系统工具名）。
    pub program: &'static str,
    /// 依次追加的命令参数。
    pub args: &'static [&'static str],
    /// 是否进入无参默认集；仅 active 分类阶段可置位。
    pub default: bool,
    /// 是否为 crate 级工具：命令不支持 workspace 单命令，执行层对每个库成员逐包展开。
    pub per_package: bool,
}

/// 门禁阶段表；顺序即默认集与 `all` 展开顺序。
pub const STAGES: &[Stage] = &[
    Stage {
        id: "fmt",
        category: "lint",
        tool: "rustfmt",
        program: "cargo",
        args: &["fmt", "--check"],
        default: true,
        per_package: false,
    },
    Stage {
        id: "check",
        category: "compile",
        tool: "check",
        program: "cargo",
        args: &["check", "--workspace"],
        default: true,
        per_package: false,
    },
    Stage {
        id: "clippy",
        category: "lint",
        tool: "clippy",
        program: "cargo",
        args: &["clippy", "--workspace", "--all-targets"],
        default: true,
        per_package: false,
    },
    Stage {
        id: "test",
        category: "unit",
        tool: "nextest",
        program: "cargo",
        args: &["nextest", "run", "--workspace"],
        default: true,
        per_package: false,
    },
    Stage {
        id: "prop",
        category: "prop",
        tool: "proptest",
        program: "cargo",
        args: &["nextest", "run", "--workspace"],
        default: false,
        per_package: false,
    },
    Stage {
        id: "deny",
        category: "sec",
        tool: "deny",
        program: "cargo",
        args: &["deny", "check"],
        default: true,
        per_package: false,
    },
    Stage {
        id: "audit",
        category: "sec",
        tool: "audit",
        program: "cargo",
        args: &["audit"],
        default: true,
        per_package: false,
    },
    Stage {
        id: "machete",
        category: "arch",
        tool: "machete",
        // 外部二进制直连：经 `cargo machete` 转发时，子命令名会被 0.9.2 当作待扫描目录
        // 位置参数而报 IO error；直连 `cargo-machete`、不带位置参数时默认扫描当前工作区。
        program: "cargo-machete",
        args: &[],
        default: true,
        per_package: false,
    },
    Stage {
        id: "orphans",
        category: "arch",
        tool: "modules",
        program: "cargo",
        // crate 级工具：执行层逐库成员展开；`--cfg-test` 让 `#[cfg(test)]` 模块被识别，避免误判为孤儿。
        args: &["modules", "orphans", "--cfg-test"],
        default: true,
        per_package: true,
    },
    Stage {
        id: "dupes",
        category: "arch",
        tool: "dupes",
        program: "cargo",
        args: &["dupes", "stats"],
        default: true,
        per_package: false,
    },
    Stage {
        id: "typos",
        category: "lint",
        tool: "typos",
        program: "typos",
        args: &["src", "xtask", "testkit"],
        default: true,
        per_package: false,
    },
    Stage {
        id: "cov",
        category: "cov",
        tool: "llvm-cov",
        program: "cargo",
        // 行覆盖下限阈值不在此表写死：由 runner 按 `gate.cov.line_floor_pct` 注入
        // `--fail-under-lines`，单一事实源为门禁档案 `.cargo/testkit/gate.toml` 的 `[cov]` 段。
        args: &["llvm-cov", "nextest", "--workspace", "--summary-only"],
        default: false,
        per_package: false,
    },
    Stage {
        id: "doc",
        category: "doc",
        tool: "rustdoc",
        program: "cargo",
        args: &["test", "--doc", "--workspace"],
        default: false,
        per_package: false,
    },
    Stage {
        id: "bench",
        category: "bench",
        tool: "criterion",
        program: "cargo",
        // 基准由外置 `testkit` crate 的 `bench!` 宏登记到 test binary 并标 `#[ignore]`；
        // `cargo bench` 只收集 `benches/` target，跑不到这些用例，故入口对齐 release 下的
        // ignored 测试。末位过滤器 `bench` 只命中 `bench::cases::` 路径段，与
        // `iai::cases::` 确定性用例分开触发；`--nocapture` 必须保留：自研 lat/thr
        // harness 的报告行经 `eprintln!` 透出，默认测试捕获会在通过时丢弃该行，归档侧拿不到可解析记录。
        args: &[
            "test",
            "--release",
            "--",
            "--ignored",
            "--nocapture",
            "bench",
        ],
        default: false,
        per_package: false,
    },
    Stage {
        id: "iai",
        category: "bench",
        tool: "iai",
        program: "cargo",
        // iai 口径用例由外置 `testkit` crate 的 `iai!` 宏登记为 `iai_` 前缀 ignored 测试；末位过滤器
        // 只匹配本层用例，与 bench 层 wall-clock 用例分开触发。
        args: &["test", "--release", "--", "--ignored", "--nocapture", "iai"],
        default: false,
        per_package: false,
    },
    Stage {
        id: "miri",
        category: "miri",
        tool: "miri",
        program: "cargo",
        args: &["+nightly", "miri", "test"],
        default: false,
        per_package: false,
    },
    Stage {
        id: "fuzz",
        category: "fuzz",
        tool: "fuzz",
        program: "cargo",
        args: &["fuzz"],
        default: false,
        per_package: false,
    },
    Stage {
        id: "mutants",
        category: "mutants",
        tool: "mutants",
        program: "cargo",
        // 变异测试是重量级门禁（每个变异体一次编译 + 测试套件），不进默认集。
        // 工具退出码 2 = 存在漏网变异体；kill rate 门槛裁决由 runner 读 `mutants.out`
        // 四清单后按 `[mutants].kill_floor_pct` 复核（见 `runner::launch_mutants`）。
        args: &["mutants", "--no-shuffle"],
        default: false,
        per_package: false,
    },
];

/// 已解析的选择结果：待执行阶段列表与全局开关。
#[derive(Clone, Debug, Default)]
pub struct Selection {
    /// 按请求顺序去重后的阶段。
    pub stages: Vec<&'static Stage>,
    /// 只打印将执行的命令，不 spawn。
    pub dry_run: bool,
    /// 只列出阶段表后退出。
    pub list: bool,
    /// 打印用法与阶段表后退出。
    pub help: bool,
}

/// 选择失败：携带无法命中的请求键，由入口层渲染受控提示。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unknown(pub String);

/// 解析命令行参数：分离开关与位置请求，再展开为阶段列表；`--exclude` 消费下一参数。
pub fn parse(requested: Vec<String>) -> Result<Selection, Unknown> {
    let mut dry_run = false;
    let mut list = false;
    let mut help = false;
    let mut excludes: Vec<String> = Vec::new();
    let mut picks: Vec<String> = Vec::new();

    let mut index = 0;
    while index < requested.len() {
        match requested[index].as_str() {
            "--dry-run" | "-n" => dry_run = true,
            "--list" | "-l" => list = true,
            "--help" | "-h" => help = true,
            "--exclude" | "-x" => {
                let Some(next) = requested.get(index + 1) else {
                    return Err(Unknown("exclude".to_owned()));
                };
                excludes.push(next.clone());
                index += 1;
            }
            other => picks.push(other.to_owned()),
        }
        index += 1;
    }

    let stages = expand(&picks, &excludes)?;
    Ok(Selection {
        stages,
        dry_run,
        list,
        help,
    })
}

/// 按请求展开阶段：空参取默认集；`all` 取全表；分类名整组展开；其余按 id 命中；
/// 最后剔除 `excludes` 列出的阶段 id。
fn expand(picks: &[String], excludes: &[String]) -> Result<Vec<&'static Stage>, Unknown> {
    let mut stages: Vec<&'static Stage> = Vec::new();
    if picks.is_empty() {
        stages.extend(STAGES.iter().filter(|stage| stage.default));
    } else {
        for pick in picks {
            match pick.as_str() {
                "all" => stages.extend(STAGES.iter()),
                id => {
                    let Some(hit) = by_id(id) else {
                        let group = by_category(id);
                        if group.is_empty() {
                            return Err(Unknown(id.to_owned()));
                        }
                        push_unique(&mut stages, &group);
                        continue;
                    };
                    push_unique(&mut stages, &[hit]);
                }
            }
        }
    }
    stages.retain(|stage| !excludes.iter().any(|excluded| excluded == stage.id));
    Ok(stages)
}

/// 保序去重追加：重复 id 不重复入列；去重判断存在先后依赖，保留逐阶段循环。
fn push_unique(stages: &mut Vec<&'static Stage>, group: &[&'static Stage]) {
    for stage in group {
        if !stages.iter().any(|existing| existing.id == stage.id) {
            stages.push(stage);
        }
    }
}

/// 按阶段 id 精确命中。
fn by_id(id: &str) -> Option<&'static Stage> {
    STAGES.iter().find(|stage| stage.id == id)
}

/// 分类整组展开：供选择层与列表视图复用。
pub fn by_category(category: &str) -> Vec<&'static Stage> {
    STAGES
        .iter()
        .filter(|stage| stage.category == category)
        .collect()
}
