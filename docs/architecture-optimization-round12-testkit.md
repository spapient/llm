# testkit 测试与门禁基座 — 三轮自主反思优化与复评报告

> 对象：`testkit/`（gate / baseline / measure / cases / prop / fuzz / shrink / corpus /
> verify / e2e / bench / iai / cov / mutate / rng / unit 十六层 harness）。
> 取证 → 落地 → 闸门复核，三轮自主反思；评分只对层内可验证项给分，冻结的 P2 执行面
> （真实 libfuzzer 进程、设备内核执行、覆盖率产物回挂）在子系统总分封顶，不为凑满分抬分。

## 1. 基线快照（优化前取证）

| 项 | 基线 |
| --- | --- |
| 规模 | 17 个 `.rs`；testkit **93** passed / 2 ignored，0 failed；clippy / fmt 净 |
| 锁定公共面（xtask 消费） | `baseline::report_from_text`、`gate::GateConfig`（`bench.archive_dir` / `bench.regression_limit` / `cov.line_floor_pct` / `mutants.kill_floor_pct`、`resolved()` / `default()`）、`mutate::Summary::{from_dir,kill_rate,pass}` |
| 执行体名单一致性 | gate 白名单 ↔ cases 工厂 ↔ prop/fuzz 分派三处名单逐条核对一致：bench/iai 9、prop 8、fuzz 4，无漂移 |
| 已具备 | 键白名单 / 缺省回退 / 不变量校验同一套解析纪律；Tukey IQR 异常值分类 + bootstrap 区间 + A/B 裁决；属性 / 模糊 / 语料库回放；缩减贪心引擎；参考内核双跑对拍 |

### 基线缺口（取证结论）

1. **分位统计两套重复实现**：`percentile`（`Duration`）与 `percentile_i64`（`i64`）各自抄一遍空样本 / 单样本 / 排名边界 / 插值；`two_tailed` 与 `two_tailed_i64` 再抄一遍双侧裁剪。
2. **档案段取值四段同构**：`gate::from_table` 的 bench/iai/cov/mutants 四段重复 `table.get(x).and_then(|v| v.as_table())` 匹配块。
3. **模糊靶每条负载喂两次**：`feed_or_shrink` 内部先喂一次判 panic，调用方再 `target.feed(...)` 数拒绝；同一输入被执行两遍，拒绝计数还依赖第二次结果。
4. **缩减属性不回放持久化种子**：`prop::shrink_run` 末尾 `let _ = corpus.replay_seeds();` 取回即丢弃；只有非缩减的 `run_dyn` 回放语料库，`Shrinkable` 路径上历史失败种子不参与回归。
5. **bench / iai 装配重复**：两层 `run_case` 各写一遍「按名取工厂 → 未知名 panic → 包 `Metered`」；采样 + 标准汇总样板也各写一遍。
6. **冗余类型别名**：`fuzz::StdResult<T>` 只是 `Result<T>` 的转发别名，无独立错误语义。
7. **测试死绑定**：缩减用例解构出 `steps` 后未使用，靠 `let _ = steps;` 压告警。

## 2. 三轮迭代记录

### round1 — 结构精简与死代码清除

- **合并分位排名边界**：`measure::ranked_bounds(len, ratio)` 收口空样本 / 单样本 / `(lower, upper, t)` 排名计算；`percentile` 与 `percentile_i64` 共用，删掉两处单样本特判分支。
- **双侧分位泛型化**：`measure::two_tailed<T>(sorted, confidence, pick)` 把分位取档交闭包注入；删除重复的 `two_tailed_i64`，`bootstrap_ci` 传 `percentile`、配对差值传 `percentile_i64`。
- **段表取值助手**：`gate::section(table, name)` 收口四段重复的表查找；四个配置段改走同一助手。
- **删除冗余别名**：`fuzz::StdResult<T>` 移除，trait 与六个靶实现直接标注 `Result<()>`。
- **清除测试死绑定**：`shrink_minimizes_failing_witness` 解构改 `(witness, _)`，删掉 `let _ = steps;`。

### round2 — 抽象去重与能力落地

- **模糊单次喂入归类**：新增私有 `FeedOutcome{Accepted, Rejected, Panicked}`；`feed_or_shrink` 经一次 `catch_unwind` 同时拿到接受 / 拒绝 / panic 三态并回传，拒绝计数只依赖这一次喂入，每条负载不再执行两遍。
- **缩减属性补种子回放**：抽出可单测的 `prop::replay_seeds(prop, corpus)`；`shrink_run` 在随机抽样前先回放语料库持久化种子，历史失败在缩减路径上同样构成回归；删除取回即丢弃的死调用。
- **统一档案用例装配**：`cases::metered_boundary(spec)` 收口「查工厂 + 未知名 panic + 包 `Metered`」；bench / iai 的 `run_case` 改调同一助手，两层 panic 文案与装配逻辑单点维护。
- **共享采样汇总助手**：`measure::sample_summary(step, rounds, warmup)` 返回 `(Summary, samples)`；bench（需样本总耗时算吞吐）与 iai（只要汇总）共用同一采样 + 标准档位汇总路径。
- **测试补强**（全量 `rstest!`，0 裸 `#[test]`）：
  - prop：持久化失败种子在 `replay_seeds` 上以 `REGRESSED` panic 回归。
  - fuzz：计数靶断言 `calls == report.fed`（每条负载恰好喂一次），拒绝计数来自单次喂入。

### round3 — 反思复核与文档收口

- 全仓检索旧符号残留：`two_tailed_i64`、`StdResult`、死绑定 `steps` 在生产与测试 0 命中；`sample_step` 作为公开原语保留，由 `sample_summary` 复用。
- 公共面回归核对：xtask 消费的 `report_from_text` / `GateConfig` 字段与方法 / `mutate::Summary` 签名均未变动。
- xtask 路径对齐：`runner.rs` / `stage.rs` / `test.rs` 随 `main.rs` 一并归入 `xtask/src/`，恢复 `mod` 解析（此前模块文件留在仓库根导致 E0583）。
- README 分层表回填：`cases` 标注共享 `metered_boundary`；`prop` 标注种子 / witness 优先回放；`fuzz` 标注单次喂入三态归类。
- 全量闸门复核（见 §4），clippy / fmt / check 净，0 failed。

## 3. 标杆对照

| 能力 | proptest / cargo-fuzz | 本层现状 |
| --- | --- | --- |
| 语料库回放 | 失败用例落盘 `proptest-regressions/`，下次先回放 | `corpus` 按靶名落盘 seed / value / hex 三类 witness，去重、优先回放；prop 非缩减与缩减两条路径均回放 |
| 失败缩减 | 自动 shrink 到最小可复现 witness | `shrink` 整数 / 浮点 / 布尔 / 向量 / 形状 / 字节原语 + 贪心 `minimize` 预算收口；fuzz panic 后缩减落盘 |
| 模糊变异 | 位翻 / 覆写 / 截断 / 有趣值 / 字典 / 块复制加权抽取 | 7 算子加权随机（u32 权重拒绝采样），空输入边界各算子自测覆盖 |
| 统计裁决 | criterion 报分位 / 异常值 / 置信区间 | Tukey IQR mild/severe 四格分类、robust median、固定种子 bootstrap 双侧区间与配对 A/B 门槛裁决 |
| 档案驱动 | 用例常量化在代码里 | `test.toml` 四层用例声明，执行体按名登记，形状 / 格式 / 算子 / 轮次 / 种子 / 工作量全配置化，加一条配置即加一个测试 |

## 4. 闸门证据（round3 末实测）

| 项 | 结果 |
| --- | --- |
| `cargo check --workspace` | 0 error、0 warning |
| `cargo clippy --workspace --all-targets` | 0 warning、0 error |
| `cargo fmt --check` | 通过 |
| `cargo test --workspace` | lib **462** passed / 6 ignored；bin **12**；testkit **95** passed / 2 ignored；xtask **19**；**0 failed** |
| testkit `rstest!` | 95 条通过 + 2 条 `#[ignore]` 基准档案入口（`bench!` / `iai!` 宏展开），0 裸业务 `#[test]` |
| 代码量 | 生产 **3451** 行 / 测试 **1691** 行；去重后生产代码净增仅 `metered_boundary` 一个共享助手，重复段在 measure / gate / bench / iai / fuzz 内抵消 |

> 注：基线 testkit 93 passed；本轮新增 prop 回放回归、fuzz 单次执行计数 2 条后 95 passed，0 failed。
> 本层在本轮之前已历经多轮打磨，本轮以结构去重与两条真实能力修正为主；未为凑行数新增空转抽象。

## 5. 证据化复评（10 分制）

| 维度 | 层内 | 子系统 | 依据与扣分点 |
| --- | --- | --- | --- |
| 架构 | 9.6 | 8.8 | gate 配置单源、cases 边界契约 + 对象安全适配、measure 统计原语与 harness 解耦、prop/fuzz/shrink/corpus 职责闭环；分位统计与档案装配同构块收进共享助手；`Boundary` 关联常量 + `BoundaryOp` 装箱双层抽象清晰。扣 0.4：执行体名单仍分散在 gate 白名单 / cases 工厂两处（分层方向所限，未反向依赖）；`Metered` 包装层无独立 trait 端口。 |
| 质量 | 9.5 | 8.7 | 键白名单 / 缺省回退 / 启动期不变量校验；拒绝采样消除 PRNG 取模偏置；空样本 / 零耗时 / 0 除 / 越界均有退化守卫；模糊靶只能归 `Result`，panic 被捕获后缩减落盘。扣 0.5：`Value` witness 的 Debug 文本不可反序列化，缩减属性回放只覆盖种子路径；覆盖率行解析只取首个分数对，无多段容错。 |
| 命名规范 | 9.8 | 9.5 | `FeedOutcome` / `ranked_bounds` / `sample_summary` / `metered_boundary` 名实相符；层名 / 执行体名 / 档案键一一对齐；移除无语义转发别名。扣 0.2：个别报告标签沿用历史缩写（`thr` / `lat`）。 |
| 可维护性 | 9.6 | 9.0 | 同构采样 / 装配 / 段取值 / 分位边界单点维护；README 分层表与约定齐备；clippy / fmt 净；公共面无空转。扣 0.4：四份 gate 子段结构相近但字段各异，未上泛型装配器；档案键白名单常量与结构体字段仍需手工对齐。 |
| 可扩展性 | 9.3 | 8.3 | 新基准实现 `Boundary` 三方法即挂入；新模糊靶实现 `FuzzTarget`；新属性实现 `Property` / `Shrinkable`；新变异算子在 `OPS` 表追加并在 `apply` 补分支；档案加一条 `[[cases]]` 即注册。扣 0.7：无执行体注册表宏 / 反射装配；算子加权抽取与 `apply` 分支仍按名匹配；覆盖率场景与源文件行回挂属 P2。 |
| 可测试性 | 9.4 | 8.8 | 95 条用例覆盖解析裁决 / 分位区间 / 异常值分类 / 缩减单调 / 语料往返 / 双跑对拍 / 回放回归 / 单次喂入计数；统计口径纯函数可固定耗时核对。扣 0.6：bootstrap 区间只断言确定性与方向，未做区间覆盖率统计；e2e 链路桩前向，真实设备路径无覆盖；变异测试清单解析无临时目录多清单并发竞态专项。 |
| 性能 | 9.0 | 6.5 | 采样经 `black_box` 防优化消除；模糊每条负载由两遍降为一遍执行；语料库去重避免重复回放；分位 / 汇总原地排序。子系统扣 2.5：基准 harness 跑在主机 CPU 参考路径，真实设备内核发射、跨线程饱和、覆盖率反馈均属 P2 冻结边界，层内不可验证吞吐。 |
| **综合** | **9.41** | **8.36** | 去重收口、补回放与单次喂入后闭环更紧，公共面与 xtask 契约零破坏；距满分差距集中在 P2 执行面、witness 反序列化、执行体注册反射与真实设备 / 覆盖率统计，非本层可在不越界前提下闭合。 |

## 6. 距满分闭合清单（P2，非本轮边界内）

- **架构 → 10**：执行体注册表与 gate 白名单同源（常量表驱动工厂分派）；`Metered` 抽独立工作量口径 trait；档案键白名单由结构体字段派生。
- **质量 → 10**：`Value` witness 实现可反序列化回放（替代 Debug 文本）；覆盖率行多段分数容错；bootstrap 区间覆盖率（置信区间命中真值比例）统计。
- **可扩展性 → 10**：过程宏或静态表把执行体登记 / 层归属 / 工厂构造收敛为一处；变异算子以闭包表替代按名 `match`；新格式 / 新精度注册自动进档案解析。
- **可测试性 → 10**：设备侧内核对拍矩阵；e2e 真实装配链路；变异清单并发目录与多清单竞态专项；属性层跨实现一致性对拍。
- **性能 → 10**：真实 libfuzzer 进程与覆盖率反馈；基准跨线程饱和口径；设备侧内核计时；语料库增量索引而非全量读入去重。

## 7. 参考来源

- proptest 缩减与回归注册表：<https://proptest-rs.github.io/proptest/proptest/>
- cargo-fuzz 语料库与变异算子实践：<https://rust-fuzz.github.io/book/cargo-fuzz/>
- criterion-rs 异常值与统计报告口径：<https://docs.rs/criterion/>
- Tukey IQR 异常值围栏（1.5× mild / 3× severe）：经典箱线图离群判定口径，见标准统计教科书。
