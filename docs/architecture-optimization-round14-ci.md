# CI 工作流层（xtask 阶段定义 / 选择模型 + GitHub Actions 流水线）— 三轮自主反思优化与复评报告

> 对象：仓内 CI 工作流事实源。取证起点：仓内**无** `.github/workflows` YAML、无 shell 脚本 /
> Makefile / justfile、`git remote` 为空；`xtask/src/main.rs:1` 明示「本地与 CI 统一门禁编排入口」。
> **复核纠偏**：首轮曾把「无 YAML」误读为「CI 即 xtask」；实际上无 YAML 说明远端流水线尚未配置，
> 正确做法是在优化阶段定义层之外，**补建真实 workflow 文件**并把 xtask 作为唯一门禁入口接入。
> 本轮因此分两段：① 阶段定义 / 选择模型深优化（区别于 round13 已完成的 runner 执行器优化）；
> ② 新建 `.github/workflows/ci.yml`（GitHub Actions），主流水线阻塞 job + 重型按需 job。
> 三轮：取证 → 落地 → 闸门复核；评分只对层内可验证项给分，冻结的 P2 执行面（自有 TOML 注册表、
> 成员通配展开、并行执行、多平台 matrix）在子系统总分封顶，不为凑满分抬分。

## 1. 基线快照（round13 末实测，本轮优化前）

| 项 | 基线 |
| --- | --- |
| 规模 | `main.rs` 42 · `stage.rs` 314 · `runner.rs` 590 · `test.rs` 84；xtask 源码 1030 行 |
| 闸门 | xtask **27** passed / 0 failed；check / clippy / fmt 净 |
| 阶段面 | 18 个阶段、12 个分类（lint 3、compile 1、unit 1、prop 1、sec 2、arch 3、cov 1、doc 1、bench 2、miri 1、fuzz 1、mutants 1） |
| 远端 CI | 0 份 workflow：无 `.github/workflows`、无 remote、无徽章；外部工具依赖 nextest / deny / audit / machete / modules / dupes / typos / llvm-cov / mutants / fuzz / miri |
| 锁定公共面 | `Runner::new/run/registry_health`、`stage::parse/by_category/STAGES/Selection/Unknown`；xtask 仅被 workspace 门禁阶段表调用，无其他外部生产消费方 |

### 基线缺口（取证结论）

1. **阶段字面量重复位**：18 行阶段重复写 `program: "cargo"` 与 `per_package: false`；cargo 入口与逐包标记的默认值未收敛到构造器，新增阶段要重复抄两个位，易漏配。
2. **分类无白名单校验**：`registry_health` 只查字段非空与 id 唯一，`category` 拼错不会在启动期暴露；分类键集合散落在阶段行里，无单一清单。
3. **选择分派内联在 `expand`**：`"all"` / id / category 三路径混合在展开循环的 match 里，单键解析不可独立测试、不可复用。
4. **校验双事实源**：runner 内联一套 id 唯一 + 非空校验，stage 表自身没有健康入口；同一不变量两处维护。
5. **构造器默认值与白名单覆盖无用例**：cargo 入口 / 逐包标记默认值、表内分类是否全部登记、表健康返回 Ok，均无断言。

## 2. 三轮迭代记录

### round1 — 构造器收敛阶段表重复字面量

- **const 构造器三件套**（`stage.rs:28-82`）：
  - `Stage::cargo(id, category, tool, args, is_default)`：入口固定 `cargo`、`per_package: false`；
  - `Stage::cargo_package(id, category, tool, args)`：`cargo` 入口、`per_package: true`、默认进默认集；
  - `Stage::external(program, id, category, tool, args, is_default)`：外部二进制直连。
- 18 个阶段行经构造器重排；重复的 `program` / `per_package` 位从表行删除，表行只留语义差异参数（tool、args、是否默认）。
- **单键解析抽出** `resolve_pick(pick) -> Result<Vec<&'static Stage>, Unknown>`：`all` 全表 / id 精确命中 / 分类整组 / 未命中返回 `Unknown`；`expand` 只负责默认集取值、去重与剔除。

### round2 — 分类白名单与校验单一事实源

- **白名单常量** `CATEGORIES: &[&str]`（`stage.rs:86`）登记 12 个分类键；阶段表 `category` 必须命中其一。
- **表健康入口** `stage::health()`（`stage.rs:213`）：id 唯一、`program` / `tool` / `id` 非空、分类命中白名单；`runner::registry_health` 改为委托 `stage::health()`，删除 runner 内联重复校验块，不变量只在 stage 层维护一处。
- **测试补强**（全量 `rstest!`，0 裸业务 `#[test]`）：
  - `cargo_constructor_fixes_program_and_scope`：cargo 构造器固定入口、非逐包；
  - `external_constructor_keeps_program`：外部构造器保留原入口并保留默认标记；
  - `package_constructor_marks_per_package`：逐包构造器 `per_package` 与默认集置位；
  - `every_stage_category_is_registered`：表内每个分类命中 `CATEGORIES`；
  - `health_passes_on_table`：当前表健康校验返回 Ok。

### round3 — 反思复核与文档收口

- **空值守卫补全**：`health()` 在字段非空判断中补入 `id.is_empty()`，空 id 不再能靠唯一性检查漏过。
- **死代码 / 残留扫描**：`by_category`、`health`、`CATEGORIES`、`resolve_pick` 全部有生产或测试引用；无旧符号残留；公共面签名未变，workspace 阶段表调用不受影响。
- **文档锚点校正**：`docs/glm.md` 门禁行符号表与行号按重写后现状更新；`xtask/README.md` 模块表补 `CATEGORIES` / `health`，不变量行改为「id 唯一非空、分类命中白名单、`program` / `tool` 非空，`registry_health` 委托同一事实源」。
- 全量闸门复核（见 §4）：check / clippy / fmt 净，0 failed。

### round4 — 真实 CI 流水线补配（复核纠偏落地）

- **平台确认**：仓无 remote，按主流 Rust 仓方案落 **GitHub Actions**；阶段范围按全阶段含重型。
- **单一入口原则**：`.github/workflows/ci.yml` 只准备工具链 / 外部工具 / 缓存，阶段选择一律经
  `cargo run -p xtask -- <stage-id ...>` 下发，命令事实源留在 `stage.rs`，YAML 不重写 cargo 命令序列。
- **主流水线（push / PR，阻塞合入）**：`format` `check` `clippy` `test`(+`prop`) `doc`
  `security`(`deny` `audit`) `arch-lint`(`machete` `orphans` `dupes` `typos`)。
- **重型按需（`workflow_dispatch` / 每周一 06:00 UTC 定时，不阻塞）**：`coverage`(`cov`)
  `miri`(`miri`) `bench`(`bench` `iai`) `mutants`(`mutants`)。
- **工具安装口径**：nextest 走 `taiki-e/install-action@v2` 预编译二进制；deny / audit / machete /
  modules / dupes / typos-cli / llvm-cov / mutants 走 `cargo install --locked` 从源码可复现安装；
  miri 用 nightly toolchain + `miri` component；coverage 补 `llvm-tools-preview`。
- **触发与并发**：`push`(main/master)、`pull_request`、`workflow_dispatch`、`schedule`；
  `concurrency` 按 workflow + ref 分组，同 ref 新跑取消旧跑。
- **未接线**：`fuzz` 阶段当前无 libfuzzer target（P2，见 xtask README），流水线暂不建 job，待 target 落地补接。
- **本地校验**：YAML 经解析合法；11 个 job 引用的阶段 id 与表内 18 id 交叉核对，0 未知 id；
  每个 job 的选择串经 `xtask --dry-run` 本地解析通过（exit 0，无 `Unknown`）。

## 3. 标杆对照

| 能力 | 一般 cargo xtask 约定 | 本层现状 |
| --- | --- | --- |
| 阶段声明 | 脚本 / match 内联命令序列 | `STAGES` 常量表单一事实源；const 构造器收敛入口与逐包默认位，表行只写语义差异 |
| 分类约束 | 分类字符串任意散落 | `CATEGORIES` 白名单 + `health()` 启动期校验，拼错分类在入口期即失败 |
| 参数展开 | 手写 shell 分支 | 纯函数 `parse` / `resolve_pick`：默认集 / `all` / 分类 / id / 排除，保序去重，可在测试树复核 |
| 不变量维护 | 执行器内联一套校验 | 校验收口到 `stage::health`，runner 委托同一事实源，无双份规则 |
| 失败聚合 | 首败短路退出 | 所选阶段全部跑完再汇总，全过 0、有败 1、参数 / 表缺陷 2 |
| 专属裁决 | 混在主流程分支 | `Launch` 策略枚举单点分派（round13 产物）；基准归档、变异 kill-rate 各自独立路径 |
| 远端流水线 | 仓内无 workflow，CI 命令散落在外部脚本 | `.github/workflows/ci.yml` 11 个 job，主流水线阻塞 + 重型按需；全部经 xtask 入口选阶段，流水线不另造命令序列 |

## 4. 闸门证据（round4 末实测）

| 项 | 结果 |
| --- | --- |
| `cargo check --workspace` | 0 error、0 warning |
| `cargo clippy --workspace --all-targets` | 0 warning、0 error |
| `cargo fmt --check` | 通过 |
| `cargo test --workspace` | lib **462** passed / 6 ignored；bin **12**；testkit **95** passed / 2 ignored；xtask **32** passed；**0 failed** |
| xtask `rstest!` | **32** 条（runner 12、选择层与构造器 / 白名单 20），0 裸业务 `#[test]` |
| workflow 合法性 | `ci.yml` YAML 解析通过；11 job 引用阶段 id 与表内 18 id 交叉核对 0 未知；11 条选择串 `--dry-run` 本地解析 exit 0 |
| 代码量 | xtask 源码 **1088** 行（main 42 · stage 318 · runner 590 · test 138）；workflow **173** 行（`.github/workflows/ci.yml`） |

> 注：基线 xtask 27 passed；本轮补入构造器默认值、白名单覆盖、表健康共 5 条后 32 passed，0 failed。
> workflow 结构与选择串已本地校验；外部工具（deny / audit / machete / modules / dupes / typos /
> llvm-cov / mutants）在 ubuntu runner 的首次安装与执行结果，待远端首次触发后回填实测。

## 5. 证据化复评（10 分制）

| 维度 | 层内 | 子系统 | 依据与扣分点 |
| --- | --- | --- | --- |
| 架构 | 9.7 | 8.9 | 阶段表 / 选择纯函数 / 执行器三层分离；构造器按入口形态分三类；白名单与健康校验收口到 stage 层；workflow 与入口分层——YAML 只备工具链 / 工具 / 缓存，阶段选择经 xtask 下发，命令不平行复制。扣 0.3：`Launch` 仍是按 id 映射的薄枚举，未与阶段表数据字段绑定；manifest 扫描为手写行解析，未走结构化 TOML。 |
| 质量 | 9.5 | 8.7 | 分类白名单 + id / program / tool 非空 + id 唯一三重启动期校验；退出码三态分明；空 id 守卫补全。扣 0.5：manifest 行解析不覆盖注释 / 内联表 / 引号转义；成员探测依赖当前工作目录，无 manifest 缺失的显式错误类型。 |
| 命名规范 | 9.8 | 9.5 | `cargo` / `cargo_package` / `external` 构造器名实对应入口形态；`CATEGORIES` / `health` / `resolve_pick` 职责单一；job 名与阶段分类对齐。扣 0.2：个别内部缩写 `thr` / `lat` 报告标签沿用历史口径。 |
| 可维护性 | 9.7 | 9.1 | 新增阶段只填表；新增分类先入白名单即被健康校验覆盖；不变量单一事实源；job→阶段映射在 README 成文；clippy / fmt 净。扣 0.3：阶段命令注释与表内字段分散；setup 步骤在各 job 重复，尚未抽 composite action。 |
| 可扩展性 | 9.5 | 8.5 | 新阶段填表即挂；新分类经白名单登记后选择层自动复用；主流水线与重型按需 job 分层，新重型阶段只加一个按需 job。扣 0.5：无注册表宏 / 反射装配；`members` 通配符跳过；阶段依赖图、并行分组与环境覆写未建模；无多平台 matrix。 |
| 可测试性 | 9.5 | 8.9 | 32 条用例覆盖构造器默认入口 / 逐包标记 / 外部入口保留、白名单覆盖、表健康、命令拼装、逐包参数、阈值注入、策略映射、键名匹配、manifest 读取与选择去重；workflow 选择串经 dry-run 解析矩阵校验。扣 0.5：`library_packages` 依赖 cwd 未做隔离目录端到端；spawn / 输出捕获路径未打桩；workflow 无 actionlint 静态校验门禁。 |
| 性能 | 9.0 | 6.4 | 选择纯函数无 IO；构造器与白名单为常量上下文；manifest 单读；命令拼装复用阶段常量表；rust-cache 复用 target / registry。子系统扣 2.6：编排层本身不跑负载；真实阶段并行执行、跨阶段缓存与增量探测均属 P2，层内不可验证吞吐。 |
| **综合** | **9.56** | **8.50** | 定义层重复字面量消除、分类约束收口、校验单一事实源并补覆盖；真实 GitHub Actions 流水线就位，主流水线阻塞 + 重型按需分层，入口签名零破坏。距满分差距集中在结构化 manifest、注册表反射、并行编排、多平台 matrix 与远端首跑实测基线，非本层可在不越 P2 边界前提下闭合。 |

## 6. 距满分闭合清单（P2，非本轮边界内）

- **架构 → 10**：策略变体作为 `Stage` 数据字段而非 id 映射；manifest 改走结构化 TOML 解析；阶段依赖图与并行分组建模。
- **质量 → 10**：manifest 解析覆盖注释 / 内联表 / 引号转义；成员探测缺失显式错误类型；环境变量阶段覆写纳入 typed 配置。
- **可扩展性 → 10**：过程宏或静态表把阶段登记 / 分类 / 策略收敛为一处；`members` 通配符展开；自定义阶段命令模板注入。
- **可测试性 → 10**：临时 workspace 工程隔离测试成员双 target 探测；spawn 与输出捕获打桩；命令行参数端到端解析矩阵。
- **性能 → 10**：阶段并行执行与失败聚合；manifest / 成员清单缓存；增量探测只重读变更包。
- **流水线 → 10**：抽出 composite action 复用各 job 重复的 checkout / toolchain / cache 步骤；补 ubuntu / macOS / windows matrix；接 actionlint 静态校验 workflow；远端首次触发后回填外部工具实测基线；fuzz target 落地后补接 `fuzz` job；基准 / 变异产物以 artifact 上传归档。

## 7. 参考来源

- cargo xtask 约定：自定义工作流入口与阶段编排：<https://doc.rust-lang.org/cargo/reference/external-tools.html>
- cargo workspace 成员与 target 探测口径：<https://doc.rust-lang.org/cargo/reference/workspaces.html>
- `const fn` 常量上下文与常量构造口径：<https://doc.rust-lang.org/reference/const_eval.html>
- GitHub Actions workflow 语法与 job / 触发条件口径：<https://docs.github.com/actions/reference/workflows-and-actions/workflow-syntax-for-github-actions>
- cargo-nextest 在 GitHub Actions 的预编译安装口径：<https://nexte.st/docs/installation/pre-built-binaries/>
