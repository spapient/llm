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
    pub is_default: bool,
    /// 是否为 crate 级工具：命令不支持 workspace 单命令，执行层对每个库成员逐包展开。
    pub per_package: bool,
}

impl Stage {
    /// 构造器公共核：全字段直填；`program` 与逐包标志由壳注入。
    const fn stage(
        program: &'static str,
        id: &'static str,
        category: &'static str,
        tool: &'static str,
        args: &'static [&'static str],
        is_default: bool,
        per_package: bool,
    ) -> Self {
        Self {
            id,
            category,
            tool,
            program,
            args,
            is_default,
            per_package,
        }
    }

    /// cargo 工作区阶段：入口固定 `cargo`，非逐包展开。
    pub(crate) const fn cargo(
        id: &'static str,
        category: &'static str,
        tool: &'static str,
        args: &'static [&'static str],
        is_default: bool,
    ) -> Self {
        Self::stage("cargo", id, category, tool, args, is_default, false)
    }

    /// cargo 逐包阶段：命令不支持 workspace 单命令，执行层按库成员展开；默认进默认集。
    pub(crate) const fn cargo_package(
        id: &'static str,
        category: &'static str,
        tool: &'static str,
        args: &'static [&'static str],
    ) -> Self {
        Self::stage("cargo", id, category, tool, args, true, true)
    }

    /// 外部二进制直连阶段（非 cargo 入口）。
    pub(crate) const fn external(
        program: &'static str,
        id: &'static str,
        category: &'static str,
        tool: &'static str,
        args: &'static [&'static str],
        is_default: bool,
    ) -> Self {
        Self::stage(program, id, category, tool, args, is_default, false)
    }
}

/// 已登记分类键白名单；阶段表 `category` 必须命中其一。
pub const CATEGORIES: &[&str] = &[
    "lint", "compile", "unit", "prop", "sec", "arch", "cov", "doc", "bench", "miri", "fuzz",
    "mutants", "machine",
];

/// 门禁阶段表；顺序即默认集与 `all` 展开顺序。
pub const STAGES: &[Stage] = &[
    Stage::cargo("fmt", "lint", "rustfmt", &["fmt", "--check"], true),
    Stage::cargo("check", "compile", "check", &["check", "--workspace"], true),
    // 全特性编译矩阵：防后端 cfg 门控未来腐化；非默认集，先观测后转阻塞（见 CI check-all 作业）。
    Stage::cargo(
        "check-all",
        "compile",
        "check-all",
        &["check", "--workspace", "--all-features"],
        false,
    ),
    // 逐 feature 编译矩阵：默认栈 + 每条后端 / 子能力单开 + 全特性，条目由 `matrix` 枚举；
    // 非默认集，用于捕获单 feature 门控独立编译腐化。
    Stage::cargo("check-features", "compile", "check-features", &[], false),
    Stage::cargo(
        "clippy",
        "lint",
        "clippy",
        &["clippy", "--workspace", "--all-targets"],
        true,
    ),
    Stage::cargo(
        "test",
        "unit",
        "nextest",
        &["nextest", "run", "--workspace"],
        true,
    ),
    Stage::cargo(
        "prop",
        "prop",
        "proptest",
        &["nextest", "run", "--workspace"],
        false,
    ),
    Stage::cargo("deny", "sec", "deny", &["deny", "check"], true),
    Stage::cargo("audit", "sec", "audit", &["audit"], true),
    // 外部二进制直连：经 `cargo machete` 转发时，子命令名会被 0.9.2 当作待扫描目录
    // 位置参数而报 IO error；直连 `cargo-machete`、不带位置参数时默认扫描当前工作区。
    Stage::external("cargo-machete", "machete", "arch", "machete", &[], true),
    // crate 级工具：执行层逐库成员展开；`--cfg-test` 让 `#[cfg(test)]` 模块被识别，避免误判为孤儿。
    Stage::cargo_package(
        "orphans",
        "arch",
        "modules",
        &["modules", "orphans", "--cfg-test"],
    ),
    Stage::cargo("dupes", "arch", "dupes", &["dupes", "stats"], true),
    Stage::external(
        "typos",
        "typos",
        "lint",
        "typos",
        &["src", "xtask", "testkit"],
        true,
    ),
    // 行覆盖下限阈值不在此表写死：由 runner 按 `gate.cov.line_floor_pct` 注入
    // `--fail-under-lines`，单一事实源为门禁档案 `.cargo/testkit/gate.toml` 的 `[cov]` 段。
    Stage::cargo(
        "cov",
        "cov",
        "llvm-cov",
        &["llvm-cov", "nextest", "--workspace", "--summary-only"],
        false,
    ),
    Stage::cargo(
        "doc",
        "doc",
        "rustdoc",
        &["test", "--doc", "--workspace"],
        false,
    ),
    // 基准由外置 `testkit` crate 的 `bench!` 宏登记到 test binary 并标 `#[ignore]`；
    // `cargo bench` 只收集 `benches/` target，跑不到这些用例，故入口对齐 release 下的
    // ignored 测试。末位过滤器 `bench` 只命中 `bench::cases::` 路径段，与
    // `iai::cases::` 确定性用例分开触发；`--nocapture` 必须保留：自研 lat/thr
    // harness 的报告行经 `eprintln!` 透出，默认测试捕获会在通过时丢弃该行，归档侧拿不到可解析记录。
    Stage::cargo(
        "bench",
        "bench",
        "criterion",
        &[
            "test",
            "--release",
            "--workspace",
            "--",
            "--ignored",
            "--nocapture",
            "bench",
        ],
        false,
    ),
    // iai 口径用例由外置 `testkit` crate 的 `iai!` 宏登记为 `iai_` 前缀 ignored 测试；末位过滤器
    // 只匹配本层用例，与 bench 层 wall-clock 用例分开触发。
    Stage::cargo(
        "iai",
        "bench",
        "iai",
        &[
            "test",
            "--release",
            "--workspace",
            "--",
            "--ignored",
            "--nocapture",
            "iai",
        ],
        false,
    ),
    // GPU 真机基准：设备 matmul 用例在 llm lib 测试树（`gpu_` 前缀 ignored），须挂本机后端
    // feature；feature 由 `LLM_BENCH_FEATURES` 环境变量注入（metal-mps / cuda / musa /
    // sycl / opencl / vulkan），不落死表。归档复用同一 `target/bench/measure.tsv`，靠 id
    // 前缀 `gpu_` 与 CPU boundary 基线隔离；跨机器数字不可直接比较，基线绑定同一机器画像。
    Stage::cargo(
        "gpu-bench",
        "bench",
        "gpu",
        &[
            "test",
            "--release",
            "--lib",
            "--",
            "--ignored",
            "--nocapture",
            "gpu_",
        ],
        false,
    ),
    // 真机矩阵：按 `.cargo/machines.toml` 把 `HEAD` 快照分发到各真机统一回归，裁决与报告在本机；
    // 依赖 ssh 别名，只按需点选，不进默认集与 CI。
    Stage::external("ssh", "machines", "machine", "machines", &[], false),
    Stage::cargo("miri", "miri", "miri", &["+nightly", "miri", "test"], false),
    Stage::cargo("fuzz", "fuzz", "fuzz", &["fuzz"], false),
    // 变异测试是重量级门禁（每个变异体一次编译 + 测试套件），不进默认集。
    // 工具退出码 2 = 存在漏网变异体；kill rate 门槛裁决由 runner 读 `mutants.out`
    // 四清单后按 `[mutants].kill_floor_pct` 复核（见 `runner::launch_mutants`）。
    Stage::cargo(
        "mutants",
        "mutants",
        "mutants",
        &["mutants", "--no-shuffle"],
        false,
    ),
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

/// 阶段表自洽校验：id 唯一，分类命中白名单，工具 / 入口非空。
pub fn health() -> Result<(), &'static str> {
    let mut seen = std::collections::HashSet::new();
    for stage in STAGES {
        if stage.program.is_empty() || stage.tool.is_empty() || stage.id.is_empty() {
            return Err("empty-stage-field");
        }
        if !CATEGORIES.contains(&stage.category) {
            return Err("unknown-stage-category");
        }
        if !seen.insert(stage.id) {
            return Err("duplicate-stage-id");
        }
    }
    Ok(())
}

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
        stages.extend(STAGES.iter().filter(|stage| stage.is_default));
    } else {
        for pick in picks {
            let group = resolve_pick(pick)?;
            push_unique(&mut stages, &group);
        }
    }
    stages.retain(|stage| !excludes.iter().any(|excluded| excluded == stage.id));
    Ok(stages)
}

/// 单个请求键解析为阶段组：`all` 全表，id 精确命中，否则按分类整组；都未命中返回未知键。
fn resolve_pick(pick: &str) -> Result<Vec<&'static Stage>, Unknown> {
    match pick {
        "all" => Ok(STAGES.iter().collect()),
        id => match by_id(id) {
            Some(hit) => Ok(vec![hit]),
            None => {
                let group = by_category(id);
                if group.is_empty() {
                    Err(Unknown(id.to_owned()))
                } else {
                    Ok(group)
                }
            }
        },
    }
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
