# xtask — workspace 门禁编排入口

本地与 CI 统一经此入口选择并执行门禁阶段；阶段命令口径只在 [`stage.rs`](stage.rs)
表声明，执行逻辑集中在 [`runner.rs`](runner.rs)，选择层为可单测纯函数。本 crate 不重写
各项检查本身，只做阶段展开、命令拼装、成员探测、结果汇总与退出码映射。

## 模块

| 文件 | 职责 | 抽象入口 |
| --- | --- | --- |
| `main.rs` | 进程入口：注册表健康校验 → 解析参数 → 执行；未知阶段渲染受控提示 | `run` |
| `stage.rs` | 阶段表（const 构造器收敛入口 / 逐包标记）、分类白名单、表自洽校验、选择结果与参数展开 | `Stage`、`CATEGORIES`、`health`、`Selection`、`parse`、`by_category` |
| `runner.rs` | 库成员探测、命令拼装、启动策略分派、门禁阈值注入、基准归档比对、变异 kill-rate 裁决、结果汇总 | `Runner`、`Member`、`Outcome` |
| `test.rs` | 选择层单测：默认集 / `all` / 按 id / 分类 / 排除 / 开关 / 去重 | — |

## 启动策略

阶段专属执行路径由 `launch_strategy` 单点映射，新增专属阶段只改这一处：

- `Standard`：终端流式 spawn，区分非零退出码与入口缺失。
- `Benchmark`：捕获 stdout/stderr 透传，成功后归档自研报告行并比对基线，回归只告警不阻断。
- `Mutants`：工具退出码 + `mutants.out` 四清单 kill-rate 门槛双裁决。

## 不变量

- 阶段 `id` 唯一且非空，`category` 命中 `CATEGORIES` 白名单，`program` / `tool` 非空；`stage::health` 启动期校验，`registry_health` 委托同一事实源。
- 空参取默认集（`is_default` 置位阶段）；`all` 取全表；分类名整组展开；`--exclude` 按 id 剔除。
- 重复选择保序去重；所选阶段全部跑完再汇总，不因首条失败短路。
- 覆盖率行覆盖下限由门禁档案 `[cov].line_floor_pct` 注入 `--fail-under-lines`，单一事实源在 testkit 层。
- 逐包阶段（`per_package`）对每个 lib 成员追加 `-p <pkg>`；双 target 包补 `--lib`。

## 退出码

| 码 | 含义 |
| --- | --- |
| `0` | 全部阶段通过 |
| `1` | 有阶段失败（列出失败 id） |
| `2` | 参数 / 阶段表自洽缺陷或未知阶段 |

## 冻结边界（P2）

自有 TOML 注册表接入、`[workspace] members` 通配符展开、阶段并行执行与跨阶段缓存，均留待
后端 / 配置层就位后落地；本层只固化阶段表、选择纯函数与可离线复跑的编排回路。

## CI 工作流

远端流水线落在 [`.github/workflows/ci.yml`](../.github/workflows/ci.yml)，与本地共用同一 xtask
入口：YAML 只准备工具链 / 外部工具与缓存，阶段选择一律 `cargo run -p xtask -- <stage-id ...>`，
命令事实源仍在 [`stage.rs`](stage.rs)，不在流水线里另造平行命令序列。

| Job | 触发 | xtask 阶段 | 预装外部工具 |
| --- | --- | --- | --- |
| `format` | push / PR | `fmt` | rustfmt component |
| `check` | push / PR | `check` | — |
| `clippy` | push / PR | `clippy` | clippy component |
| `test` | push / PR | `test` `prop` | nextest |
| `doc` | push / PR | `doc` | — |
| `security` | push / PR | `deny` `audit` | cargo-deny、cargo-audit |
| `arch-lint` | push / PR | `machete` `orphans` `dupes` `typos` | cargo-machete、cargo-modules、cargo-dupes、typos-cli |
| `coverage` | 手动 / 每周一定时 | `cov` | nextest、cargo-llvm-cov、llvm-tools-preview |
| `miri` | 手动 / 每周一定时 | `miri` | nightly + miri component |
| `bench` | 手动 / 每周一定时 | `bench` `iai` | —（release ignored 用例） |
| `mutants` | 手动 / 每周一定时 | `mutants` | cargo-mutants |

- 主流水线（push / PR）只跑轻量阻塞 job；coverage / miri / bench / mutants 为重型，仅
  `workflow_dispatch` 或每周定时触发，不阻塞合入。
- `fuzz` 阶段当前无 libfuzzer target（见上文 P2 边界），暂未接入流水线，待 fuzz target 落地后补 job。
- Rust 版本由流水线 `RUST_VERSION` 固定 `1.100.0`，与 `rust-version` 对齐。

