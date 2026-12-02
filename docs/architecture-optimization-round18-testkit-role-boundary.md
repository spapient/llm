# round18：四角色职责边界分析 + testkit 装配代码 `#[cfg(test)]` 收口（P0）

## 1. 四角色职责矩阵（现状取证）

| 角色 | 形态 | 依赖 | 应有职责 | 现状判定 |
| --- | --- | --- | --- | --- |
| **llm `src`** | 生产 crate + 就近 `#[cfg(test)]` | 无 member 依赖 | 框架实现；本模块行为就近验证；导出 `rstest!`/`bench_case!` 登记宏与最小共享夹具 | 职责干净，测试树自包含，不反向依赖 member |
| **testkit** | workspace member（lib + bin） | → `llm`、`toml` | 测试工具原语 / 执行器框架 / 配置解析 / 适配薄壳；**不承载具体被测用例装配** | 原语与装配混装：装配型用例入口一度错误暴露在 lib 公开面 |
| **xtask** | workspace member bin | → `llm`、`testkit` | 门禁阶段编排：阶段表、spawn、阈值注入、成败聚合；不造用例、不做数值断言 | 职责干净；仅复用 testkit 的 `gate::GateConfig`、`baseline::report_from_text`、`mutate::Summary` 纯原语 |
| **agent** | workspace member bin | → `llm` | 任务台账 / 任务书渲染 / 记账；不调模型、不实现门禁 | 职责干净，不复用 testkit |
| **config 档案** | `.cargo/testkit/{gate,test}.toml` | 被 `testkit::gate` 解析 | 声明式单一事实源：跑哪些层、用哪个执行体、轮次/种子/形状/算子参数；不含算法与夹具代码 | 已外置；`executor` 名绑定 testkit 工厂 |

### 1.1 依赖方向（合规，无循环）

```
xtask ──→ testkit ──→ llm
agent ─────────────→ llm
llm（cfg test 树）自包含，不反向依赖任何 member
gate/test 档案 ← testkit::gate 解析；xtask 经 testkit 读门槛口径
```

### 1.2 已验证的复用关系

- xtask 跨成员复用的只有 testkit 纯原语（`gate`/`baseline`/`mutate`）；从未引用装配型用例。
- testkit 内部：`bench/iai` 顶层 `run_case` → `cases` 工厂；`prop/fuzz` 执行器 → 各自 `#[cfg(test)]` 内工厂。
- `agent` 不复用 testkit。

## 2. testkit 内部三层定性

| 层 | 内容 | 可见性/归属 |
| --- | --- | --- |
| **原语层** | `rng`/`measure`/`shrink`/`prop` 执行器/`corpus`/`baseline`/`gate`/`fuzz` 执行器/`snapshot`/`cov`/`mutate`/`dist` 统计口径/`grad` 相对误差/`verify` 布尔裁决 | lib 公开纯工具，面向泛型，可被任意成员复用 |
| **适配层** | `unit` 夹具端口（`f32_view`/`f32_view_on`/`read_f32`）；llm 类型 → 工具端口薄壳 | lib 单点隔离，不扩散到算法层 |
| **装配层** | 选算子、造输入权重、搭链路、测试桩、具体用例；按名分派工厂 | 只在测试编译期存在；被 bin/顶层执行器依赖的夹具工厂例外（见 §3.2） |

## 3. P0 收口：装配入口下沉 `#[cfg(test)]`

### 3.1 判定依据

逐个符号核引用方：`e2e::run`、`model::check_tiny_mlp`、`roundtrip::*`、`dist::check`、`grad::check` **无任何 lib 顶层模块、bin、xtask、agent 引用**，消费者仅同文件 `#[cfg(test)] mod tests`。先前它们以 `pub fn` 暴露在 lib 公开面，是装配越界进工具库的直接证据。

### 3.2 本轮改动

| 文件 | 处置 |
| --- | --- |
| `lib.rs` | `e2e`/`model`/`roundtrip`/`thread`/`leak` 五个整文件装配模块降级为 `#[cfg(test)] mod`（不 pub） |
| `dist.rs` | 纯原语 `softmax`/`prob_within`/容差常量留 lib；`Bucket`/`DistReport` 转 `#[cfg(test)]` 私有；装配入口 `check` 及其采样器导入、`f32_view`、`Result` 标 `#[cfg(test)]` |
| `grad.rs` | 纯原语 `relative_error`/容差常量留 lib；`GradReport` 转 `#[cfg(test)]` 私有；`GradCell` 零引用删除；`harness`/`ones_like`/`forward_sum`/`sample_indices`/`check` 及其 llm 导入标 `#[cfg(test)]` |
| `leak.rs` | 四个裁决函数随整模块下沉测试树；收为私有；`AllocStats` 导入不进 lib 编译 |
| `e2e.rs`/`model.rs`/`roundtrip.rs`/`thread.rs` | 随模块整体退出 lib 非 test 编译；私有装配辅助与桩随之不编入 |
| `assembly.rs`（新） | 承接 9 基准夹具、`REGISTRY`/`EXECUTORS`、`boundary`/`metered_boundary` 工厂与全部 llm 业务导入；与契约层物理分开 |
| `cases.rs` | 薄化为契约原语层：仅 `Boundary`/`BoundaryOp`/blanket/`BoundaryMeta`/`Metered`，夹具与工厂迁出 |
| `verify.rs` | `all_matched` 纯裁决留 lib；`reference_dispatcher`/`dual_run`/`compare_outputs` 转 `#[cfg(test)] pub(crate)`，装配 llm 导入随之下沉 |
| `bench.rs`/`iai.rs`/`main.rs`/`cov.rs` | 工厂与注册表引用切到 `assembly`；harness 仅依赖 `cases` 契约 trait |

### 3.1.1 round16 新增 7 模块处置清单

lib 只保留不绑 llm 类型的纯数学/通用方法；报告结构、绑 llm 类型的裁决一律随装配下沉 `#[cfg(test)]`。

| 模块 | 留 lib（纯方法/通用工具） | 下沉 `#[cfg(test)]`（装配/报告结构） |
| --- | --- | --- |
| `grad` | `relative_error`、`EPSILON/REL_TOL/MAX_SAMPLED` | `GradReport`（私有）、`check`、`harness`、`ones_like`、`forward_sum`、`sample_indices` 及 llm 导入；`GradCell` 零引用已删 |
| `dist` | `softmax`、`prob_within`、`Z_SCORE/FREQ_FLOOR/DEFAULT_SAMPLES` | `Bucket`、`DistReport`（私有）、`check` 及采样器/夹具导入 |
| `model` | — | `LayerCheck`、`ModelReport`、`check_tiny_mlp`（整模块） |
| `leak` | — | `live`/`balanced`/`no_growth`/`rounds_converge` 及 `AllocStats` 导入（整模块；绑 llm 分配统计类型，无外部消费者） |
| `thread` | — | `assert_send_sync` + Send/Sync 类型清单（整模块） |
| `roundtrip` | — | 三个往返函数（整模块） |
| `snapshot` | `Snapshot` + 建档/比对方法、路径常量（零 llm 依赖的通用文本快照工具，留 lib）。本轮优化：失配报告 golden 同口径归一化、目录创建错误显式传播、文件名清洗补反斜杠、测试清理收敛为辅助函数 | — |

> 下沉后的报告结构改为模块私有（非 `pub`），仅同模块测试树经 `super::*` 访问；lib 非 test 编译不编入，无 dead_code 告警。

### 3.3 必须保留在 lib 顶层的装配例外（P1 处理）

- `cases.rs`：`Boundary`/`BoundaryOp` trait、9 个夹具结构、`boundary()` 工厂、`EXECUTORS`、`Metered`。
  原因：`testkit` bin（`main.rs` 计数取证进程）与 `bench/iai` 顶层 `run_case` 经工厂取夹具，`#[cfg(test)]` 内容不进 bin，故不能下沉测试树。
- `verify.rs::reference_dispatcher`：对拍装配入口，P1 端口化时再定边界。
- `unit.rs`：适配薄壳，按 §2 适配层保留。

## 4. 闸门证据（本轮末实测）

| 闸门 | 结果 | 取证命令 |
| --- | --- | --- |
| 全 workspace 单测 | 18 + 495 + 23 + **120** + 34 = 690 passed / 0 failed / 8 ignored（与基线持平） | `cargo test --workspace` |
| testkit 单测 | 120 passed / 0 failed / 2 ignored | `cargo test -p testkit` |
| clippy | 0 warning / 0 error（`--workspace --all-targets`） | `cargo clippy --workspace --all-targets` |
| fmt | 干净无 diff | `cargo fmt --all --check` |
| dead_code | 装配项标 `#[cfg(test)]` 后 lib 非 test 编译无 never-used 告警 | `cargo check -p testkit --all-targets` |
| 依赖面 | 未变：`llm + toml`；生产 `src/` 零改动 | `testkit/Cargo.toml` |

## 5. 剩余路线

### 5.1 P1：装配子层隔离 + 入口下沉（本轮已落地）

1. ~~`cases.rs` 夹具结构与工厂抽到独立子模块~~ **已落地**：新建 `assembly.rs` 承接 9 夹具、`REGISTRY`/`EXECUTORS`、`boundary`/`metered_boundary` 与全部 llm 业务导入；`cases.rs` 薄化为契约层（`Boundary`/`BoundaryOp`/`BoundaryMeta`/`Metered`），`bench/iai/main/cov` 只依赖契约面。
2. ~~`verify` 对拍装配去 TensorView 硬绑走端口~~ **方案修正并落地**：取证确认 `Kernel::forward`/`reference::compare` 的 llm 公共签名本身即 `&[TensorView]`，抽 `TensorProbe` 端口为无收益中间层；且装配入口消费方全在已下沉的 `model`/`e2e` 测试树。故 `reference_dispatcher`/`dual_run`/`compare_outputs` 转 `#[cfg(test)] pub(crate)` 下沉，仅 `all_matched` 纯裁决留 lib。
3. ~~`leak` 的 `AllocStats` 入口端口化~~ 已消解：整模块随装配下沉测试树，不进 lib 签名面。

### 5.2 P2：复用边界收口

1. 评估装配层是否独立成 workspace member（选项：`harness`/`tests`，依赖 `llm + testkit`），使 testkit 纯原语可脱离本仓复用。
2. xtask 阶段表由 `stage.rs` 常量表接 TOML 注册表（现状注释已留 P2）。
3. 整理纯原语导出面，供 agent / 后端 harness 直接复用。

## 6. 复评（10 分制，本轮增量）

| 维度 | 分 | 依据 |
| --- | --- | --- |
| 职责单一 | 8.6 → 9.0 | cases 契约层与 assembly 装配层物理分开；verify 纯裁决与装配入口分离 |
| 低耦合 | 8.8 → 9.1 | verify 装配入口退出 lib 签名面；lib 剩余 llm 耦合仅 unit 夹具薄壳；cases 只暴露泛型 trait 面 |
| 可复用性 | 8.3 → 8.6 | `Boundary`/`BoundaryOp` 契约与 `all_matched` 裁决独立于夹具，harness / 其它成员可只依赖 trait |
| 可回归性 | 8.0 | 690 基线持平，clippy/fmt 干净，行为零变化 |

## 7. round19 校准：装配夹具层移除后的连带收口

> 本节为当前代码事实快照，覆盖上文 P0/P1 历史过程中已不存在的模块。

### 7.1 已移除的装配内容

用户侧删除基准夹具装配层后，本轮连带下线失去数据源的粘合入口：

| 类别 | 移除项 | 原因 |
| --- | --- | --- |
| 夹具/工厂 | 9 个基准夹具、`REGISTRY`/`EXECUTORS`、`boundary`/`metered_boundary` 工厂（原 `assembly.rs`，整文件移除） | 装配用例，不属工具库 |
| 档案驱动入口 | `bench::run_case`、`iai::run_case` 及 `bench_archive`/`iai_archive` 测试 | 经工厂构造夹具，工厂已删 |
| 取证 bin | `src/main.rs`（CountingAlloc 取证进程）+ `Cargo.toml` `[[bin]]` | 仅按夹具名跑取证，无执行体对象 |
| 场景清单 | `cov::Scenario`/`SCENARIOS`/`scenarios_in` 及一致性测试 | 数据源为已删注册表 |
| cases 附属 | `Metered`、`BoundaryMeta`、`CaseSpec` 导入 | 仅工厂/场景清单消费 |
| 早期下沉模块 | `dist`/`grad`/`leak`/`model`/`roundtrip`/`thread` 文件均不在存活树内 | 随装配层一并移除 |

### 7.2 存活 lib 面（非 test 编译编入）

- **契约**：`cases::Boundary`、`BoundaryOp` + blanket impl
- **测量/统计**：`measure`、`rng`、`shrink`、`prop`、`corpus`、`baseline`、`mutate`、`cov` 计数裁决、`fuzz` 执行器契约、`snapshot`
- **配置**：`gate`（`GateConfig`/`CaseSpec`/`CaseArchive`/`Layer`/各 Gate 口径）
- **薄壳**：`unit` CPU 视图夹具端口；`verify::all_matched` 纯裁决
- **harness 框架**：`bench`/`iai` 泛型 `run`/`run_named`/登记宏/报告模型（无在用夹具，框架面保留待接回）
- **测试树**：`e2e`（`#[cfg(test)]`）

### 7.3 闸门实测

| 闸门 | 结果 |
| --- | --- |
| 全 workspace 单测 | agent 18 + llm 525 + cli 23 + testkit 98 + xtask 34 = **698 passed / 0 failed / 6 ignored** |
| llm lib 单测 | 525 passed / 0 failed / 6 ignored |
| clippy | 0 warning / 0 error（`--workspace --all-targets`） |
| fmt | 干净 |
| 依赖面 | 未变：`llm + toml`；生产逻辑零改动（仅补 `#[cfg(test)]` 测试树） |

### 7.4 待决策悬空项（本轮未动，避免越界删减）

1. `test.toml` 中指向已删夹具的 `bench`/`iai` 条目；`gate` 的 `Layer::Bench/Iai` 执行体白名单仍保留为档案契约。
2. xtask `bench`/`iai` 阶段现无在用例可跑；是否整体下线基准链，或保留框架待新夹具接回。
3. `unit::fixture_operators_text`、`unit::read_f32` 当前零外部引用（pub 端口，未触发 dead_code 告警）；保留作未来夹具复用入口，或随下一轮精简移除。

## 8. P0 测试能力加强：基础原语不变量补测

> 只在 `#[cfg(test)]` 测试树增补断言，不改生产逻辑签名与行为；沿用 `rstest!` 登记，表驱动在 body 内循环，未引新依赖。

| 模块 | 新增用例 | 覆盖点 |
| --- | --- | --- |
| `src/tensor.rs`（`view_tests`） | 8 | 连续构造读回、reshape numel 守恒与步侧重算、numel 不符拒绝、切片轴裁剪与偏移推进、切片越界/ start>end / 未知轴拒绝、存储不足拒绝、步长秩不符拒绝 |
| `src/strategy.rs`（`tests`） | 10 | 空资格放行、dtype/layout/shape/capability 四维拒绝与标签、capability 为 None 保守拒、画像不支持拒绝、画像支持放行、策略链空表回退 Reference、validate 零块通过 / MAX 溢出拒绝 |
| `src/nn/spec.rs`（`tests`） | 12 | 合法蓝图通过、空层名、IO=0、eps≤0、param/child 重名、param rank≠dims、零维、空参数名、op step 空输出/空输入、子蓝图递归校验透传 |

llm lib 用例 495 → 525（+30）；全 workspace 668 → 698 passed / 0 failed / 6 ignored；clippy 0、fmt 干净。

### 8.1 后续待补（P1/P2，未本轮落地）

- P1：`nn/layers.rs` 层构造秩错拒绝与维度读取、`train/autodiff.rs` 回传累加、`pipeline.rs` 便捷执行与管线绑定、`graph.rs` 悬空边/visitor mut/常量节点。
- P2：参考内核退化形状矩阵、`format/format.rs` 档案装配校验、后端 f16/f32×布局×形状矩阵、engine 错误路径。
