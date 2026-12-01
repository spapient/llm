# xtask 门禁编排层 — 三轮自主反思优化与复评报告

> 对象：`xtask/`（stage 阶段表与选择展开、runner 命令拼装与策略执行、main 入口、选择层单测）。
> 取证 → 落地 → 闸门复核，三轮自主反思；评分只对层内可验证项给分，冻结的 P2 执行面
> （自有 TOML 注册表、成员通配展开、并行执行）在子系统总分封顶，不为凑满分抬分。

## 1. 基线快照（优化前取证）

| 项 | 基线 |
| --- | --- |
| 规模 | `main.rs` 42 · `stage.rs` 314 · `runner.rs` 536 · `test.rs` 84，共 **976** 行；README 0 字节 |
| 闸门 | xtask **19** passed，0 failed；clippy / fmt 净 |
| 锁定公共面 | `Runner::new/run/registry_health`、`stage::parse/by_category/STAGES/Selection/Unknown`；xtask 被 workspace 门禁阶段表直接调用，无其他外部生产消费方 |
| 已具备 | 阶段表单一声明；默认集 / `all` / 分类 / id 展开与 `--exclude`；dry-run 回显；逐包 `-p` 展开；基准归档比对；变异 kill-rate 双裁决；失败不短路汇总 |

### 基线缺口（取证结论）

1. **阶段专属行为按 id 字符串三处分支**：`launch_one` 内 `stage.id == "mutants"` / `== "bench"` 各起一条路径，阈值注入另判一次 `== "cov"`；新增专属阶段要改多处 match，分派不收敛。
2. **manifest 双读 + 键名前缀误匹配**：`manifest_package_name` 与 `has_bin_target` 各自读一遍 manifest；键名用 `strip_prefix("name")` / `strip_prefix("members")`，会误命中 `named` / `members_extra` 等前缀行。
3. **变异阶段重复报告**：`launch_mutants` 自己再写一遍成功 / 失败 / 耗时打印，与 `launch_one` 汇总路径重复。
4. **命名字段歧义**：`Stage.default` 与 Rust 默认值语境易混，读表时不能一眼区分「进默认集」与 `Default` trait。
5. **测试覆盖薄**：策略分派、键名精确匹配、注册表健康、manifest 读取、dry-run/list 开关、重复选择去重均无用例。
6. **文档缺位**：README 空白；启动策略、退出码、成员探测口径无成文约定。

## 2. 三轮迭代记录

### round1 — 命名收口与解析修正

- **字段更名**：`Stage.default` → `is_default`，阶段表字面量、`print_table`、选择过滤与断言同步更名，消除默认值语境歧义。
- **键名精确匹配**：抽出 `key_value(line, key)`，按 `=` 分割后比对键名、剥引号；`name` / `members` 解析不再前缀误命中。
- **manifest 单读合并**：`read_manifest` 一次扫描同时产出包名与 `[[bin]]` 标记（`ManifestMeta`），删除 `manifest_package_name` 与 `has_bin_target` 两个重复文件读取函数。

### round2 — 策略分派单点化与测试补强

- **启动策略枚举**：`Launch{Standard, Benchmark, Mutants}` + `launch_strategy(stage)` 单点映射；`launch_one` 改 match 策略分派，删除两处 `stage.id` 字符串分支。
- **执行路径拆分**：`spawn_standard`（流式 spawn，区分退出码 / 入口缺失）、`run_bench`（捕获透传 + 归档比对，返回 `bool`）、`launch_mutants`（工具码 + kill-rate 双裁决，返回 `bool`）；耗时与成功 / 失败汇总交还 `launch_one` 统一收口，删除变异阶段重复报告块。
- **测试补强**（全量 `rstest!`，0 裸 `#[test]`）：
  - runner：策略映射 bench→Benchmark / mutants→Mutants / check→Standard；`key_value` 精确键名与前缀非命中；注册表健康一致；manifest 包名从 `[package]` 段读出（临时目录）。
  - stage：`--dry-run` / `--list` 开关置位；重复 pick 保序去重；分类 + 同 id 混合只入列一次。
- **README 落地**：模块表、启动策略、不变量、退出码与 P2 边界成文。

### round3 — 反思复核与文档收口

- 全仓检索旧符号残留：`manifest_package_name` / `has_bin_target` / `stage.default` 在生产与测试 0 命中；`is_default` 全表一致。
- 公共面回归核对：`Runner` / `parse` / `STAGES` 等入口签名未变，workspace 阶段表调用不受影响。
- `docs/glm.md` 门禁行锚点随行号校正；全量闸门复核（见 §4），clippy / fmt / check 净，0 failed。

## 3. 标杆对照

| 能力 | 一般 cargo xtask 约定 | 本层现状 |
| --- | --- | --- |
| 阶段声明 | 脚本 / match 内联命令序列 | `STAGES` 常量表单一事实源，程序 / 参数 / 分类 / 工具 / 默认标记 / 逐包标记逐行声明 |
| 参数展开 | 手写 shell 分支 | 纯函数 `parse`：默认集 / `all` / 分类 / id / 排除，保序去重，可在测试树复核 |
| 失败聚合 | 首败短路退出 | 所选阶段全部跑完再汇总，全过 0、有败 1、参数 / 表缺陷 2 |
| 逐包展开 | 脚本循环 `-p` | `library_packages` 探测 lib 成员，双 target 包补 `--lib`，`package_extra` 纯拼装可测 |
| 专属裁决 | 混在主流程分支 | `Launch` 策略枚举单点分派；基准归档、变异 kill-rate 各自独立路径 |

## 4. 闸门证据（round3 末实测）

| 项 | 结果 |
| --- | --- |
| `cargo check --workspace` | 0 error、0 warning |
| `cargo clippy --workspace --all-targets` | 0 warning、0 error |
| `cargo fmt --check` | 通过 |
| `cargo test --workspace` | lib **462** passed / 6 ignored；bin **12**；testkit **95** passed / 2 ignored；xtask **27** passed；**0 failed** |
| xtask `rstest!` | **27** 条（runner 16、stage 选择层 11），0 裸业务 `#[test]` |
| 代码量 | 源码 1065 行 + README 43 行；基线源码 976 行；生产侧删除两个 manifest 读取函数与变异重复报告块，增量主要来自策略拆分、`key_value` 助手与 8 条新测试 |

> 注：基线 xtask 19 passed；本轮新增策略映射、键名匹配、注册表健康、manifest 读取、开关与去重共 8 条后 27 passed，0 failed。

## 5. 证据化复评（10 分制）

| 维度 | 层内 | 子系统 | 依据与扣分点 |
| --- | --- | --- | --- |
| 架构 | 9.5 | 8.7 | 阶段表 / 选择纯函数 / 执行器三层分离；策略枚举替代 id 字符串分派；成员探测、命令拼装、汇总各自独立函数。扣 0.5：`Launch` 仍是按 id 映射的薄枚举，未与阶段表数据字段绑定；manifest 扫描为手写行解析，未走结构化 TOML。 |
| 质量 | 9.4 | 8.6 | 键名精确等值匹配；注册表启动期校验 id 唯一与字段非空；退出码三态分明；spawn 缺失与非零退出分别归类。扣 0.6：manifest 行解析不覆盖注释 / 内联表 / 引号转义；成员探测依赖当前工作目录，无 manifest 缺失的显式错误类型。 |
| 命名规范 | 9.7 | 9.4 | `is_default` 语义无歧义；`Launch` 三变体与执行路径一一对应；`ManifestMeta` / `Outcome` / `Member` 名实相符。扣 0.3：个别内部缩写 `thr`/`lat` 报告标签沿用历史口径。 |
| 可维护性 | 9.5 | 8.9 | 新增阶段只填表；新增专属执行路径只改 `launch_strategy` 一处；README 不变量与退出码成文；clippy / fmt 净。扣 0.5：四份阶段命令注释与表内字段分散；manifest 扫描规则无单独校验测试覆盖注释 / 转义边界。 |
| 可扩展性 | 9.2 | 8.2 | 新阶段实现填表即挂；专属策略在枚举加变体；选择层分类展开自动复用表数据。扣 0.8：无注册表宏 / 反射装配；`[workspace] members` 通配符跳过；阶段间依赖、并行分组与环境覆写未建模。 |
| 可测试性 | 9.3 | 8.7 | 27 条用例覆盖命令拼装、逐包参数、阈值注入、汇总退出码、流文本降级、策略映射、键名匹配、注册表健康、manifest 读取与选择去重。扣 0.7：`library_packages` 依赖 cwd 未做隔离目录端到端；spawn / 输出捕获路径未打桩；成员双 target 探测无临时工程用例。 |
| 性能 | 9.0 | 6.4 | 选择纯函数无分配外的 IO；manifest 由双读降为单读；命令拼装复用阶段常量表。子系统扣 2.6：编排层本身不跑负载；真实阶段并行执行、跨阶段缓存与增量探测均属 P2，层内不可验证吞吐。 |
| **综合** | **9.43** | **8.31** | 分派收敛、解析修正、重复报告消除并补覆盖后闭环更紧；入口签名零破坏；距满分差距集中在结构化 manifest、注册表反射、并行编排与真实成员探测端到端，非本层可在不越界前提下闭合。 |

## 6. 距满分闭合清单（P2，非本轮边界内）

- **架构 → 10**：策略变体作为 `Stage` 数据字段而非 id 映射；manifest 改走结构化 TOML 解析；阶段依赖图与并行分组建模。
- **质量 → 10**：manifest 解析覆盖注释 / 内联表 / 引号转义；成员探测缺失显式错误类型；环境变量阶段覆写纳入 typed 配置。
- **可扩展性 → 10**：过程宏或静态表把阶段登记 / 分类 / 策略收敛为一处；`members` 通配符展开；自定义阶段命令模板注入。
- **可测试性 → 10**：临时 workspace 工程隔离测试成员双 target 探测；spawn 与输出捕获打桩；命令行参数端到端解析矩阵。
- **性能 → 10**：阶段并行执行与失败聚合；manifest / 成员清单缓存；增量探测只重读变更包。

## 7. 参考来源

- cargo xtask 约定：自定义工作流入口与阶段编排：<https://doc.rust-lang.org/cargo/reference/external-tools.html>
- cargo workspace 成员与 target 探测口径：<https://doc.rust-lang.org/cargo/reference/workspaces.html>
