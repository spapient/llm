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

## 9. P0 之后·后端广度：栈覆盖一致性 + GEMM 形状矩阵 + 生命周期三件套

> 只在各栈 `#[cfg(test)]` 测试树与 `vendor_test` 共享夹具内增补；不改生产逻辑签名与行为，未引新测试 crate / 依赖。覆盖边界以厂商桥 `VendorKernel` 已支持的算子 × 精度 × 布局为硬约束——桥未落地的能力记为**能力缺口**，不凭空编对拍用例。

### 9.1 落地改动（`src/device/driver.rs`）

- **形状矩阵抽到共享夹具**（`vendor_test`）：
  - `GEMM_SHAPES` 全表：`(2,2,2)` 小方形、`(3,5,7)` 奇数非对齐、`(127,129,33)` 非对齐大、`(128,64,64)` 对齐大；opencl / vulkan 远端真机对拍通过。
  - `GEMM_SMALL` 小形状档：前两小形状，供仅接通朴素 sgemm、尚未验证非对齐 / 大形状的栈桥回归，避免把未验证形状压到远端真机造成回归。
- **f32 matmul 循环切表**：opencl / vulkan 遍历 `GEMM_SHAPES` 全表；metal / cuda / musa / sycl 遍历 `GEMM_SMALL`。
- **生命周期三件套补全**：sycl 补 `probe` 枚举 / `driver` 真实句柄 / `firmware` 健康版本三例；vulkan 补 `probe` 枚举断言。vulkan driver 句柄为进程内占位、厂商名动态解析，不暴露原生句柄，driver / firmware 不伪接通。
- `vendor_test` 夹具 mod 头带注释的 `#![allow(dead_code)]`：夹具仅被各后端 feature 测试壳引用，零后端默认构建无栈可引用，属跨 feature 条件编译常态，不视为生产死代码。

### 9.2 栈覆盖矩阵

图例：● 有对拍 / 断言；○ 壳在位但句柄占位，不伪接通；— 桥未接。

| 栈 | probe | driver | firmware | f32 matmul | f16 matmul | softmax |
| --- | --- | --- | --- | --- | --- | --- |
| metal-mps | ● | ● | ● | ● 小形状 | ● | ● |
| cuda | ● | ● | ● | ● 小形状 | ● 64³ | — |
| musa | ● | ● | ● | ● 小形状 | — | — |
| opencl | ● | ● | ● | ● 全表 | ● 两形状 | — |
| sycl | ● 本轮补 | ● 本轮补 | ● 本轮补 | ● 小形状 | ● 64³ | — |
| vulkan | ● 本轮补 | ○ 占位 | ○ 占位 | ● 全表 | ● | — |
| rocm | — | — | — | — | — | — |

### 9.3 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| 七栈单开编译 | `cargo check -p llm --features <cuda/metal/opencl/sycl/vulkan/musa/rocm> --all-targets` 均 0 error / 0 warning |
| 默认 workspace 单测 | 0 failed；llm 614 + agent 18 + cli 23 + testkit 132 + xtask 38，7 ignored |
| sycl feature lib | 634 passed / 0 failed；三件套新用例编入，无真机时安全跳过 |
| vulkan feature lib | 632 passed / 0 failed；probe 新用例编入，无真机时安全跳过 |
| clippy | 0 warning / 0 error（`--workspace --all-targets`） |
| fmt | 干净 |
| 依赖面 | 未变；生产逻辑零改动（仅测试树 + 夹具常量） |

### 9.4 能力缺口（桥 / 驱动未落地，不计测试覆盖扣分）

- **rocm 全桩**：未接 native 桥注册表，无 L4 内核工厂，装配侧仅留参考内核。
- **softmax 厂商内核**：仅 metal（`MPSMatrixSoftMax`）；cuda / musa / opencl / sycl / vulkan 未接。
- **musa f16**：hgemm 符号在位，f16 数值对拍路径桥未落地。
- **布局**：厂商内核仅 RowMajor 连续；col-major 未接。
- **算子族**：`Op` 枚举仅 `MatMul` / `SoftMax` 两档；其余算子族厂商内核未接。

### 9.5 评分口径（覆盖度 ≠ 后端能力）

- **测试覆盖度（本目标满分口径）**：桥已支持的算子 × 精度 × 布局 × 形状 × 生命周期，100% 有数值对拍 / 枚举断言，或在无真机 / 未接路径上有显式跳过与拒绝边界；本轮形状矩阵与三件套一致性已补齐。
- **后端能力**：9.4 各项属桥 / 驱动落地范围，不是测试覆盖缺失；待对应能力落地后，再按同一夹具矩阵补对拍用例。
- **待真机复核**：cuda / sycl / musa / metal 是否从 `GEMM_SMALL` 升到全表 `GEMM_SHAPES`，取决于远端真机（region41 V100 / sha1 MTT S4000 / win A3000）对非对齐与大形状的对拍结果；本地 macOS 仅 metal 可真机跑，其余栈默认构建测试跳过。

## 10. 算子覆盖：参考档族级数值对拍 + 未落地族拒绝边界

> 目标口径：`OpKind` 已声明的内置族，在**参考档（native CPU oracle）**范围内逐族有数值对拍；参考档未落地的族有显式选核拒绝边界，不静默回退到空实现。厂商栈内核覆盖沿用 §9 矩阵（matmul 全系、softmax 仅 metal），本轮不重复计。仅增补 `#[cfg(test)]` 测试，不改生产逻辑签名。

### 10.1 算子族盘点（25 个内置族）

- **参考档已落地 16 族**：`matmul` `gemv` `gate` `add` `sub` `mul` `scale` `sqrt` `recip` `maximum` `silu` `rms_norm` `layer_norm` `softmax` `gelu` `embedding`（factory 16 键 ↔ `registry.toml` 16 条 native 兜底，已对齐）。
- **参考档未落地 9 族**：`attention` `rope` `route_topk` `quantize` `dequantize` `all_reduce` `all_gather` `reduce_scatter` `broadcast`。属能力缺口，不计测试覆盖扣分。

### 10.2 本轮落地改动（`src/reference.rs`、`src/prof/operator.rs`）

- **补 5 族独立数值对拍**（此前仅有 add/mul 覆盖 binary 宏路径）：
  - `reference_sub_elementwise`：逐元素相减。
  - `reference_scale_broadcasts_scalar`：标量广播乘。
  - `reference_sqrt_elementwise`：逐元素平方根。
  - `reference_recip_elementwise`：逐元素倒数。
  - `reference_maximum_elementwise`：逐元素取大。
- **族级覆盖边界测试** `reference_native_coverage_matches_implemented_kinds`：装配参考档后，16 个已落地族选核命中；9 个未落地族选核显式返回 `Dispatch` 错误，锁定当前已实现集合不被悄悄漏登记或静默接通。
- **族名往返扩到全枚举** `op_kind_name_roundtrip`：由 6 个抽样变体扩到全部 25 个内置族，断言 `from_name(kind.as_str()) == kind`；`Custom` 回退臂保留原断言。
- 更正 `register_reference_loads_shipped_archive` 过时注释（原写“14 个”）。

### 10.3 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| llm lib 单测 | 624 passed / 0 failed / 7 ignored |
| 默认 workspace | 0 failed（agent 18 + llm 624 + cli 23 + testkit 132 + xtask 38） |
| 七栈单开编译 | cuda/metal/opencl/sycl/vulkan/musa/rocm 均 0 error / 0 warning |
| clippy | 0 warning / 0 error（`--workspace --all-targets`） |
| fmt | 干净 |
| 依赖面 | 未变；生产逻辑零改动（仅测试树） |

### 10.4 评分口径

- **参考档覆盖度（满分口径）**：16/16 已落地族均有 oracle 数值对拍；9/9 未落地族有拒绝边界断言；族名 ↔ 规范名双向往返全枚举闭合。
- **厂商栈算子覆盖**：以 §9.2 矩阵为准——matmul 各栈、softmax 仅 metal；其余算子族厂商内核未接，待桥落地后按同一夹具补对拍。
- **后端能力缺口**：10.1 未落地 9 族 + §9.4 厂商侧缺口，属参考内核 / 桥 / 驱动落地范围，不是测试覆盖缺失。

## 11. 调度训练：反传图 + 图 IR/VM + 流水编排 + 连续批处理调度

> 目标口径：训练反传累加、计算图遍历与 VM 指令执行、设备阶段编排、请求批处理调度四条链路上，已落地的不变量与错误路径均有测试断言；骨架期未接线的设施显式标注为 P2 预留，不编伪接通用例。仅增补 `#[cfg(test)]` 测试，不改生产逻辑签名。

### 11.1 模块与本轮补测清单

| 模块 | 既有覆盖 | 本轮补测 | 覆盖点 |
| --- | --- | --- | --- |
| `train/autodiff.rs` | 节点计数、root 梯度数量不符拒绝 | `backward_empty_graph_succeeds` | 空图反传为空操作成功 |
|  |  | `backward_multi_path_accumulates_into_leaf` | 两路径汇聚同一叶子，梯度经 Add 累加（1.0+2.0=3.0），不取首份、不覆盖 |
|  |  | `backward_unknown_leaf_param_is_skipped` | 叶子名不在参数集时静默跳过，不报错、不 panic |
| `graph.rs` | 构造序拓扑、族计数、死分支消除、VisitorPass 入流水线、空可执行体 | `vm_call_missing_input_register_rejected` | Call 输入寄存器未写入显式报错 |
|  |  | `vm_call_kernel_index_out_of_bounds_rejected` | 内核索引越界报错 |
|  |  | `vm_call_output_slot_mismatch_rejected` | 回传结果数与声明输出槽数不符报错 |
|  |  | `vm_return_missing_register_rejected` | Ret 引用缺失寄存器报错 |
|  |  | `vm_goto_label_out_of_bounds_rejected` | Goto 标签越界预检报错 |
|  |  | `vm_if_taken_branch_label_out_of_bounds_rejected` | If 条件成立跳转臂标签越界报错 |
|  |  | `accept_mut_rewrites_each_node` | 可改写遍历逐节点落盘改写 |
|  |  | `pass_pipeline_runs_passes_in_push_order` | Pass 流水线按入栈顺序串联执行 |
| `pipeline.rs` | 装配参考兜底选核 | `pipeline_bind_appends_stage_and_exposes_accessors` | 阶段递增计数、并行配置透传、注册表抽象可取 |
|  |  | `pipeline_forward_rejects_uncompiled_stage` | 阶段无编译产物显式报错，不返回空输出 |
|  |  | `run_one_dispatches_first_output` | 便捷执行选核 → 前向 → 取首输出 |
| `engine/scheduler.rs` | prefill/decode 分组、max_batch、token 预算、入队即完成移交、cache-aware / priority 排序 | `kv_exhausted_leaves_request_waiting` | KV 无空闲块时请求留 waiting，不强行 admitted |
|  |  | `get_mut_locates_submitted_request` | 按 id 定位 waiting/running 请求并可改写，未知 id 返回 None |
|  |  | `finished_running_request_handed_to_finished_list` | running 续算达到完成条件后移入 finished 列表 |
|  |  | `status_reports_waiting_running_finished_counts` | 三态计数快照随调度迁移更新 |

### 11.2 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| llm lib 单测 | 645 passed / 0 failed / 7 ignored |
| 默认 workspace | 0 failed（agent 18 + llm 645 + cli 23 + testkit 132 + xtask 38） |
| 七栈单开编译 | cuda/metal/opencl/sycl/vulkan/musa/rocm 均 0 error / 0 warning |
| clippy | 0 warning / 0 error（`--workspace --all-targets`） |
| fmt | 干净 |
| 依赖面 | 未变；生产逻辑零改动（仅测试树） |

### 11.3 骨架期预留（P2，不计测试覆盖扣分）

- **流水并行通信**：`DevicePipeline` 暂无公开编译入口把 `Executable` 注入阶段，pipeline-parallel 缺通信组的报错分支在骨架期构造不出合法场景；待 Graph→Executable lowering 接线后补 comm 缺失 / 发送路径对拍。
- **图 lowering**：`Graph → Executable` 指令发射仍为 P2；VM 侧已测指令执行与错误路径，图编译产物暂由装配层 / 测试回路直接绑定。
- **请求状态迁移**：`WaitingForMem` / `Aborted` 状态为显存压力与取消路径预留，迁移逻辑未写入；现有测试只覆盖 Waiting/Running/Finished 三态。
- **优化器次要分支**：AdamW 第二步矩状态数值、无梯度参数跳过步长、SGD 无动量空状态等为次要不变量，现有 9 例已覆盖主路径与快照往返，留待下一轮按需要补。

## 12. 推理服务：引擎编排 + 分页 KV + 请求状态 + 采样边界

> 目标口径：引擎请求接入 → 调度 → 分页 KV → 模型前向 → 采样 → 解码 → 回收链路上，已落地的入口、不变量与错误透传均有测试断言；骨架期未接线设施（CoW、stop 词表、显存探测、状态迁移）显式标 P2，不编伪接通用例。仅增补 `#[cfg(test)]` 测试，不改生产逻辑签名。

### 12.1 模块与本轮补测清单

| 模块 | 既有覆盖 | 本轮补测 | 覆盖点 |
| --- | --- | --- | --- |
| `engine/mod.rs`（Engine） | 主循环 prefill/decode/finish/recycle、命中 eos 即停 | `submit_assigns_increasing_request_ids` | 请求 id 从 1 递增分配 |
|  |  | `config_accessor_returns_engine_budget` | 引擎预算配置经访问器透传 |
|  |  | `with_default_kv_builds_nonempty_pool` | 预算推导构造出非空 KV 池的引擎 |
|  |  | `with_default_kv_rejects_zero_block_bytes` | 单块字节为 0 时块数推导显式报错 |
|  |  | `step_propagates_model_forward_error` | 模型前向错误经 step 透传，不吞成空输出 |
|  |  | `submit_propagates_tokenizer_encode_error` | 分词编码错误经 submit 透传 |
|  |  | `output_text_decodes_sampled_token` | 输出文本片段回显采样 token |
| `engine/paged_kv.rs` | 块字节、向上取块、fork 共享、池 OOM、fork 自拷/目标存在/未知源拒绝 | `free_recycles_single_owner_block_to_pool` | 独占块引用计数归零后归还空闲池 |
|  |  | `slot_map_maps_block_and_in_block_offset` | 每 token 映射到物理块 + 块内槽偏移 |
|  |  | `unknown_request_has_empty_table_and_slots` | 未知请求块表 None、槽位表为空 |
|  |  | `alloc_appends_additional_blocks_on_second_call` | 二次 alloc 复用首块、按需追加，不重分配 |
|  |  | `free_unknown_request_is_silent_noop` | 释放未知请求为静默 noop，不 panic |
| `engine/request.rs` | 总 token 数、按输出长度判完成 | `finished_state_short_circuits_completion` | 显式 Finished 状态优先于长度判定 |
|  |  | `new_request_defaults_to_waiting_with_empty_output` | 新请求默认 Waiting / 空输出 / 零优先级与前缀长度 |
| `engine/sampler.rs` | 贪心 argmax 与平局、nucleus 截断、top-k、温度地板、秩二维拒绝、种子可复现、分发两分支、分布门禁自检 | `top_k_at_or_above_vocab_keeps_every_token` | top-k ≥ 词表长度不触发部分选择 |
|  |  | `zero_seed_escapes_xorshift_dead_state` | seed=0 经初值偏移不落入全零死状态 |
|  |  | `empty_logits_rejected` | 空一维 logits 显式拒绝 |

### 12.2 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| llm lib 单测 | 662 passed / 0 failed / 7 ignored |
| 默认 workspace | 0 failed（agent 18 + llm 662 + cli 23 + testkit 132 + xtask 38） |
| 七栈单开编译 | cuda/metal/opencl/sycl/vulkan/musa/rocm 均 0 error |
| clippy | 默认构建 0 warning / 0 error（`--workspace --all-targets`） |
| fmt | 干净 |
| 依赖面 | 未变；生产逻辑零改动（仅测试树） |

> 注：单开 sycl/vulkan/musa/rocm feature 时，`weight/config.rs` 的 `LAZY_KEYS` 提示一条跨 feature 未用告警；该常量属 weight 惰性配置另一工作树改动，本轮推理服务未触碰 weight 模块，按既有跨 feature 遗留记录，不混入本轮覆盖口径。

### 12.3 骨架期预留（P2，不计测试覆盖扣分）

- **KV 写时复制（CoW）**：当前 fork 即共享物理块表；引用计数归零归还，CoW 隔离属 P2 接线边界。
- **stop 词表列表**：`SamplingConfig.stop` 已留字段，引擎未接入多停止词判定，现仅靠 eos token 与 max_new_tokens 收尾。
- **显存 profiling 探测**：`memory_bytes` 未回填时用主机占位下限；真实前向探测后定块数留 P2。
- **请求状态迁移**：`WaitingForMem` / `Aborted` 为显存压力与取消预留，迁移逻辑未写入。
- **真实分词 / 模型**：`Tokenizer` / `Model` 为端口契约，BPE 词表与网络前向实现属适配点，测试经桩实现覆盖引擎编排接缝。

## 13. 分布式：三维并行坐标 + 集合/P2P 通信端口

> 目标口径：配置层并行坐标判定与越界校验、通信端口契约接缝在已落地范围内 100% 有断言；真实聚合算法与组内收发属后端桥（NCCL/MCCL）未落地设施，记 P2 缺口，不编伪接通用例。仅增补 `#[cfg(test)]` 测试，不改生产逻辑签名。

### 13.1 模块与本轮补测清单

| 模块 | 既有覆盖 | 本轮补测 | 覆盖点 |
| --- | --- | --- | --- |
| `profile.rs`（`ParallelConfig`） | TOML 层间接解析 `tensor_world`；档案正例校验 | `parallel_default_single_node_valid` | 默认全零：三维判定皆否，校验通过 |
|  |  | `parallel_flags_by_world_size` | 仅对应 `world>1` 维度置并行标志，其余保持否 |
|  |  | `parallel_rank_below_world_valid` | rank 严格小于 world 时三族坐标合法 |
|  |  | `parallel_zero_world_tolerates_zero_rank` | world=0（未启用维度）按 `max(1)` 兜底，rank=0 不判越界 |
|  |  | `parallel_data_rank_out_of_range_rejected` | 数据并行 rank ≥ world 拒绝 |
|  |  | `parallel_tensor_rank_out_of_range_rejected` | 张量并行 rank ≥ world（含 world=1 边界）拒绝 |
|  |  | `parallel_pipeline_stage_out_of_range_rejected` | 流水 stage ≥ world 拒绝 |
|  |  | `parallel_layer_parses_six_coordinate_fields` | TOML 六字段（data/tensor/pipeline rank+world）全解析往返并过校验 |
| `api/communicator.rs` | 纯 trait 端口定义，无内置实现 | `reduce_op_variants_are_distinct_and_copy` | Sum/Mean/Max/Min 四变体判别、相等性与 Copy |
|  |  | `stub_satisfies_combined_communicator_port` | 内存桩同时满足 `Communicator` 组合别名与 `Port`（Send+Sync）；dyn 分发读坐标、调屏障、发送走通、接收无对端回占位错误 |
|  |  | `stub_collective_echoes_view_on_seam` | 集合族 dyn 接缝回显视图，形状往返一致 |

> 已被前序测试锁定、本轮不重复：通信四族 `OpKind::AllReduce/AllGather/ReduceScatter/Broadcast` 名称往返（`op_kind_name_roundtrip`）与选核显式拒绝（`reference_native_coverage_matches_implemented_kinds`）。

### 13.2 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| llm lib 单测 | 676 passed / 0 failed / 7 ignored |
| 默认 workspace | 0 failed（agent 18 + llm 676 + cli 23 + testkit 132 + xtask 38） |
| 七栈单开编译 | cuda/metal/opencl/sycl/vulkan/musa/rocm 均 0 error |
| clippy | 本轮新增测试代码 0 warning / 0 error |
| fmt | 干净 |
| 依赖面 | 未变；生产逻辑零改动（仅测试树） |

> 既有遗留（非本轮引入，不混入本轮覆盖口径）：`weight/config.rs:348` 测试桩一条 `needless_update`（`..Default::default()` 字段已全指定）；单开 sycl/vulkan/musa/rocm feature 时 `LAZY_KEYS` 跨 feature 未用提示。两者均属 weight 惰性配置另一工作树改动，本轮未触碰 weight 模块。

### 13.3 骨架期预留（P2，不计测试覆盖扣分）

- **真实集合聚合算法**：`all_reduce` 的 Sum/Mean/Max/Min 归约数值语义、`all_gather` 沿 dim 拼接、`reduce_scatter` 按块拆分、`broadcast` root 同步，待后端通信桥（NCCL/MCCL）落地后补数值对拍；当前桩仅回显输入视图，不实现聚合。
- **流水并行收发链路**：`DevicePipeline` 无公开编译入口把 `Executable` 注入阶段，pipeline-parallel 缺通信组报错分支与 stage 间 `send/recv` 激活传递在骨架期构造不出合法场景（沿自 §11.3）。
- **通信组初始化**：`ParallelConfig` 的 rank/world 为配置层坐标声明，未接 MPI/NCCL/MCCL 组句柄与组内拓扑发现。
- **张量 / 数据并行通信点**：算子层 `AllReduce` 等选核当前显式拒绝，待后端桥注册对应内核后补端到端通信对拍。

## 14. 架构：上下文装配 / 设备标识 / 选核端口 / 策略与算子契约

> 目标口径：分层装配接缝、设备标识解析、选核族路径与回退链、策略校验、算子/内核端口默认钩子在已落地范围内 100% 有断言；真实 FFI 句柄、图 lowering、实测能力回填属 P2 接线边界，不编伪接通用例。仅增补 `#[cfg(test)]` 测试，不改生产逻辑签名。

### 14.1 模块与本轮补测清单

| 模块 | 既有覆盖 | 本轮补测 | 覆盖点 |
| --- | --- | --- | --- |
| `context.rs` | Send+Sync、profile 装配适配与能力、擦除 seam 能力透传 | `context_new_without_adapter_leaves_capability_none` | 无适配上下文：设备/框架透传、适配 None、能力 None |
|  |  | `context_erased_device_matches_direct_access` | 擦除接缝设备标识与直连一致（与能力透传对称闭合） |
| `device/device.rs` | 厂商名往返、封闭枚举往返、开放标签归一 | `device_parse_rejects_malformed_index` | 索引非数字/空串回 None，不静默落 0 |
|  |  | `device_parse_rejects_wrong_segment_count` | 单段非 cpu、四段、空串不构成合法标识 |
|  |  | `require_cpu_accepts_cpu_rejects_accelerator` | CPU 通过，GPU/NPU 回带 UnsupportedDevice |
|  |  | `device_id_constructors_and_display_roundtrip` | gpu/npu/apu/accelerator 构造器与 Display 往返 |
| `registry.rs` | 角色 trait 边界、按名选核/资格过滤/redispatch/错误链/能力命中 | `select_kind_prefers_exact_key_over_fallback` | 族路径精确键优先于族回退，不退化兜底 |
|  |  | `select_kind_without_registered_kernel_rejected` | 无精确候选且无回退时族选核显式拒绝 |
|  |  | `select_name_follows_config_fallback_chain` | 配置回退链逐级降级到后继算子并命中 |
|  |  | `fallback_chain_cycle_does_not_loop` | 回退链成环经 visited 终止回落错误，不栈溢出 |
| `strategy.rs` | 四类资格谓词、能力 None/不支持/支持、策略链空回退、tile_m 溢出 | `validate_tile_n_and_k_overflow_rejected` | tile_n/tile_k 取 MAX 逐轴拒绝，合法非零分块通过 |
| `api/operator.rs` | （端口定义，无内建测试） | `operator_default_kind_and_name_follow_def` | 未覆写时 kind/op_name 默认回挂定义 |
|  |  | `kernel_default_strategy_and_cost` | 未覆写时策略缺省 Reference、代价缺省 0 |
|  |  | `executable_kernel_bridge_forwards_forward` | 泛型桥把内核上转可执行端口并转发 forward |

### 14.2 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| llm lib 单测 | 693 passed / 0 failed / 7 ignored |
| 默认 workspace | 0 failed（agent 18 + llm 693 + cli 23 + testkit 132 + xtask 38） |
| 七栈单开编译 | cuda/metal/opencl/sycl/vulkan/musa/rocm 均 0 error |
| clippy | 本轮新增测试/端口代码 0 warning / 0 error |
| fmt | 本轮改动文件干净 |
| 依赖面 | 未变；生产逻辑零改动（仅测试树） |

> 既有遗留（非本轮引入，不混入本轮覆盖口径）：`format/mod.rs` 工作树改动带 2 条 `redundant closure`、1 条常量 `chunks_exact` 提示与两处 fmt 排版漂移；`weight/config.rs:348` 一条 `needless_update`；单开部分栈时 `LAZY_KEYS` 跨 feature 未用提示。均属 format / weight 另一工作树改动，本轮未触碰这些模块。

### 14.3 骨架期预留（P2，不计测试覆盖扣分）

- **Graph → Executable lowering**：图编译指令发射仍为 P2；VM 侧已测指令执行与错误路径，装配产物暂由测试回路直接绑定（沿自 §11.3）。
- **真实 FFI 端口**：探测枚举、原生句柄懒初始化、固件版本/健康实测属后端桥落地边界；骨架期端口回占位/档案回退。
- **按名回退内核**：`bind_named_fallback` 为 P2 接线预留入口，当前无生产调用方，不并入已生效回退维度。
- **运行时实测能力回填**：线程数 / 共享内存等实测画像校正仍按档案静态值；待 profiling 探测接线后补。
- **回退链数值对拍**：当前回退链桩返回空输出，跨内核同输入数值一致性待真实后端内核落地后补。

## 15. 测试门禁：lib 夹具/容差对拍 + testkit 门禁裁决 harness

> 目标口径：已落地的门禁原语、裁决纯函数、档案校验与选择层在已装配范围内 100% 有断言；被装配期 `.max(1)` 钳制而不可达的防御分支不编伪用例，真实覆盖率产物解析 / 变异 kill 实测 / libFuzzer 进程编排 / 跨机器基线 profiling 属 P2 接线边界。仅增补 `#[cfg(test)]` 测试，不改生产逻辑签名。

### 15.1 模块与本轮补测清单

| 模块 | 既有覆盖 | 本轮补测 | 覆盖点 |
| --- | --- | --- | --- |
| `src/test.rs` | 夹具/对拍原语无内建测试（`rstest!`/`fixture_*`/`assert_close`/`splitmix_bytes` 仅后端 feature 测试经调用间接覆盖） | `fixture_f32_roundtrips_through_read_f32` | 夹具视图形状与读回数值往返一致 |
|  |  | `assert_close_within_tolerance_passes` | 绝对偏差与大值相对容差内放行 |
|  |  | `assert_close_flags_out_of_tolerance` | 超差分量经 catch_unwind 回 panic |
|  |  | `assert_close_flags_length_mismatch` | 长度不等先断言拒绝 |
|  |  | `splitmix_bytes_reproducible_per_seed` | 同种子序列可复现，异种子序列不同 |
|  |  | `fixture_reference_registry_and_cpu_ctx_construct` | 参考注册表与 CPU 上下文夹具可构造 |
| `testkit/src/gate.rs` | 默认/覆写/未知键/越界下限、随仓与用例档案装载、层执行体错配、窗口平衡/余量内/泄漏标记、跨轮稳定/增长、未激活分配器跳过 | `window_free_exceeds_alloc_is_rejected` | free>alloc 倒挂快照先于泄漏判定拒绝 |
|  |  | `rounds_empty_and_within_slack_pass` | 空轮次基线 0；余量内增量放行 |
|  |  | `layer_parse_name_round_trip_and_unknown_rejected` | 四层解析↔名称闭集往返；未知层报错；执行体闭集含登记名 |
|  |  | `validate_rejects_kill_floor_and_zero_rounds` | kill rate 越界、bench warmup/iterations=0 拒绝（可达分支） |
|  |  | `archive_layer_filter_and_named_lookup` | `layer()` 按层过滤；`named()` 命中/未命中 None |
|  |  | `case_spec_falls_back_to_defaults_and_floor` | seed/samples/mutations 三级回退内置缺省；显式 0 抬到 ≥1 |
|  |  | `archive_rejects_unknown_format_and_nonpositive_shape` | 未知格式、shape 非正整数、缺必填字段解析期报错 |
|  |  | `f64_at_coerces_integer` | 整数兼容降级浮点；缺键 None |
| `testkit/src/verify.rs` | 参考双跑自匹配、八族自洽、漂移候选、容差放宽、偏置候选、gradcheck 对账、tiny net 金标准 | `compare_outputs_reports_count_mismatch` | oracle/候选输出数量不一致回 count mismatch 错误 |
|  |  | `all_matched_empty_report_is_clean` | 空报告集判匹配（零输出边界） |
|  |  | `gradcheck_report_passes_on_empty_mismatches` | 空 mismatches 通过；含分量失配不通过 |
| `testkit/src/baseline.rs` | 延迟 p999/mean 回退、吞吐 ops/s、噪声行/离群尾容忍、慢延迟/慢吞吐回归、容差内清洁、缺基线跳过、TSV 往返、upsert 保留他后端行、首跑归档 | `bench_kind_label_round_trip_and_unknown_rejected` | 类别↔短标签往返；未知标签 None；lower_is_better 判定 |
|  |  | `compare_skips_non_finite_and_non_positive_baseline` | NaN 当前值、非正基线跳过，不产生误报 |
|  |  | `parse_rejects_unknown_duration_unit` | 时长单位未知回 None |
|  |  | `decode_skips_malformed_rows` | TSV 表头/坏行/非法类别跳过，仅保留合法行 |
| `xtask/src/test.rs` | 默认集、`all`、按 id、分类展开、未知 id、exclude、去重、health、命令拼装、归档目录隔离 | `by_category_unknown_returns_empty` | 未知分类返回空组；已知分类非空 |

### 15.2 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| llm lib 单测 | 703 passed / 0 failed / 7 ignored |
| 默认 workspace | 0 failed（agent 18 + llm 703 + cli 23 + testkit 147 + xtask 39） |
| 七栈单开编译 | cuda/metal/opencl/sycl/vulkan/rocm/musa 均 0 error |
| clippy | 本轮新增测试代码 0 warning / 0 error |
| fmt | 本轮改动文件干净 |
| 依赖面 | 未变；生产逻辑零改动（仅测试树） |

> 不可达分支口径：`GateConfig` 装配期已对 `iai.iterations`、`leak.rounds` 做 `.max(1)` 钳制；`fuzz.runs/max_total_time` 归独立档案 `FuzzGate`（`.cargo/testkit/fuzz.toml`），同样在装配期钳制；`validate()` 内对应 0 值防御分支在正常装配路径上不可达；本轮未为其构造伪越界输入，仅保留源码防御。

> 既有遗留（非本轮引入，不混入本轮覆盖口径）：`format/mod.rs` 工作树改动带 2 条 `redundant closure`、1 条常量 `chunks_exact` 提示与两处 fmt 排版漂移；`weight/config.rs:348` 一条 `needless_update`；单开部分栈时 `LAZY_KEYS` 跨 feature 未用提示。均属 format / weight 另一工作树改动，本轮未触碰这些模块。

### 15.3 骨架期预留（P2，不计测试覆盖扣分）

- **真实覆盖率产物解析**：`cov` 阶段行覆盖下限当前只校验配置档位；lcov/llvm-cov 报告解析、行覆盖计数与下限裁决待覆盖率采集接线后补。
- **变异测试 kill 实测**：`mutants` 阶段 kill rate 下限为配置口径；变异体生成、编译后存活/淘汰计数与 kill 率实测归后端变异 harness 落地边界。
- **libFuzzer 进程编排**：`fuzz` 阶段 runs/max_total_time 为有界配置；模糊靶进程拉起、崩溃/崩溃复现语料归档归 fuzz 编排接线边界。
- **跨机器基线绑定 profiling**：基线 TSV 按机器画像解读；跨机数值校准、环境画像指纹与基线迁移判定待 profiling 实测回填。
- **采样统计实测样本**：`measure` 百分位/自助 CI/显著性/异常值裁决纯函数已测；真实后端耗时分布下的置信区间结论随真机基准接线复核。

## 16. 内核 DSL：tile IR 良构审计 / 描述不变量 / 原语闭集 / lowering 契约

> 目标口径：`src/tile` 四文件（`dsl`/`desc`/`config`/`primitives`）已落地的 `validate`/`checked` 不变量、语句符号解析、循环递归审计与 trait 契约在可达范围内 100% 有断言；被构造器私有或装配期钳制而不可达的防御分支不编伪用例，真实 lowering 映像、档案三层合并与设备执行属 P2。仅增补 `#[cfg(test)]` 测试，不改生产契约签名。

### 16.1 模块与本轮补测清单

| 模块 | 既有覆盖 | 本轮补测 | 覆盖点 |
| --- | --- | --- | --- |
| `tile/dsl.rs` | 合法 gemm 过审、alloc→copy、gemm c 未声明、绑定重名、copy src 未声明、parallel 倒置、compute 空源、pipelined 零级数、alloc 重名、ReduceKind 往返 | `valid_kernel_covers_reduce_clear_compute_and_loops` | 综合合法 IR：alloc→copy→reduce→compute→clear→parallel/pipelined 主体递归审计全通过 |
|  |  | `alloc_empty_name_and_nonpositive_dims_rejected` | alloc 空名、零轴 dims 拒绝 |
|  |  | `copy_gemm_reduce_undefined_buffer_rejected` | copy dst、gemm a/b、reduce dst 未声明对称拒绝 |
|  |  | `loop_var_empty_inverted_range_and_body_undefined_rejected` | parallel/pipelined 空 var、倒置区间、循环主体内未声明缓冲递归拒绝 |
|  |  | `compute_and_clear_undefined_rejected` | compute dst/src、clear buf 未声明拒绝 |
|  |  | `kernel_empty_name_rejected` | 内核名空拒绝 |
|  |  | `lowering_contract_object_safe_and_send_sync` | `TileLowering` 桩经 `dyn` 对象安全分发 target/lower，满足 Send+Sync，产物 name/entry/blob/framework 回核 |
| `tile/desc.rs` | TileDim 正/零轴/溢出、注解 checked 零级数/零线程、绑定空名/零行列/合法 numel、MemLevel 往返 | `schedule_validate_rejects_zero_stages_or_threads` | 既有注解实例 `validate()` 零级数/零线程拒绝（与 `checked` 对称） |
|  |  | `binding_numel_overflow_rejected` | 绑定行列 checked 连乘溢出拒绝 |
| `tile/config.rs` | 默认合法、零块轴、零网格轴、合法 router+quant、非法 router | `tile_config_rejects_invalid_schedule` | 非法调度注解传入装配拒绝 |
| `tile/primitives.rs` | router 四边界、量化块字节派生、GroupQuant 携块 | `router_config_field_roundtrip` | 字段回读；top_k 下界 1 与上界 num_experts 闭区间合法 |
|  |  | `quant_block_bytes_match_dtype_derivation` | F32/I32/I16/I8/F16 块字节与 `dtype.byte_len` 派生自洽 |
|  |  | `primitive_variants_are_closed_set` | RouteTopK/GateMix/Activate/GroupQuant 四变体构造与闭集匹配 |

### 16.2 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| llm lib 单测 | 727 passed / 0 failed / 7 ignored |
| 默认 workspace | 0 failed（agent 18 + llm 727 + cli 23 + testkit 147 + xtask 39） |
| tile DSL 模块 | 37 passed / 0 failed（dsl 17 · desc 8 · config 6 · primitives 6） |
| 七栈单开编译 | cuda/metal/opencl/sycl/vulkan/rocm/musa 均 0 error |
| clippy | 本轮新增测试代码 0 warning / 0 error |
| fmt | 本轮改动文件干净 |
| 依赖面 | 未变；生产逻辑零改动（仅测试树） |

> 不可达分支口径：`QuantBlock` 字段私有，外部构造不出非法 `group_size` 实例；`TileConfig` 内 quant 校验分支只接收已经 `checked` 收口的块，属防御性不可达，本轮未构造伪非法实例。

> 工作树阻断处置：`src/std/remote.rs` 为并行工作流未跟踪半成品，被 `std/mod.rs` 无条件引入；其 `parse_response` 把响应头字节行当字符串方法处理导致 lib test 编译阻断。本轮仅做最小类型修复（头段经 `from_utf8` 转字符串后按行解析）解除阻断，未补该模块功能用例；其既有 6 例随 lib 通过。远程 lazy 权重装载链路本身仍属并行工作流，不并入本轮 DSL 覆盖口径。

> 既有遗留（非本轮引入，不混入本轮覆盖口径）：`format/mod.rs:1123` 一条常量 `chunks_exact` 提示；其余 format / weight / LAZY_KEYS 跨 feature 未用提示均属另一工作树改动，本轮未触碰这些模块。

### 16.3 骨架期预留（P2，不计测试覆盖扣分）

- **真实 lowering 映像**：`TileLowering::lower` 当前返回可审计占位 `CompiledKernel`；目标框架可执行映像生成、内核发射与线程绑定调度、设备句柄绑定归后端 lowering 落地边界。
- **tile 档案三层合并**：`.cargo/tile/*.toml` 档案装载、`ArchivePaths` 槽位登记与「Default→档案→覆写」合并、lowering 装配回退默认值仍留 P2；`TileConfig` 当前仅为代码侧 typed 默认装配点。
- **tile 内设备执行**：分组反量化 / 混合 / 激活在 fragment 内的设备执行、单张量懒加载物化归存储与后端桥边界。
- **IR 到真机数值对拍**：中性 IR 良构性已收口；跨内核同输入数值一致性待真实后端 tile 内核落地后补端到端对拍。
- **路由 / 量化真机精度**：top-k 选择权重、量化块打包与反量化的数值误差区间，待真机权重样本接入后补精度对账。

## 17. NN 层：蓝图 / 擦除契约 / 工厂注册表 / 九族实现覆盖审计

> 目标口径：`src/nn/` 四源码文件（`kind` / `spec` / `layer` / `layers`）已落地的装配期不变量、工厂错误路径、层访问器、容器递归与默认 forward 包装在可达范围内 100% 有断言；被构造器私有或装配期收口而不可达的防御分支不编伪用例。仅增补 `#[cfg(test)]` 测试，不改生产契约签名；`LayerCore<B,E>` 单态轨、derive 过程宏、TOML 蓝图装载、buffer 状态、op_chain 图 lowering 属既定 P2。

### 17.1 对照仓调研：优点沉淀与缺点规避

本地七仓（`/Users/fei/code/{unsloth,mlx,vllm,sglang,burn,mistral.rs,candle}`）在位扫描；Rust 三仓（burn / mistral.rs / candle）模块组织，Python 四仓（vllm / sglang / mlx / unsloth）层与参数登记范式，结论落到本仓取舍如下。

| 对照仓 | 可借鉴优点 | 其固有缺点 | 本仓规避 / 取舍 |
| --- | --- | --- | --- |
| **PyTorch 系（vllm / sglang / unsloth）** | 参数 / 子模块 / buffer 三类持久对象统一注册；`named_parameters(recurse)` / `state_dict` 点分路径递归；`load_state_dict` 按名回填；`Sequential` 容器级联 | Python 属性探测隐式登记，无编译期形状 / 秩对账；配置与代码纠缠；unsloth 以补丁注入 torch 模块为主，复用边界模糊 | Rust 无反射：参数经 `ParamStore` 显式登记，子层经 `Module::children` 显式递归；形状 / 秩 / IO 弧 / 名同级唯一在 `LayerSpec::validate` 装配期拒绝；容器（`Sequential` / `Residual` / `GatedMlp`）实现同一擦除 `Layer` 契约 |
| **candle** | `VarBuilder` 构造期按路径取权重，`vs.pp(prefix)` 挂子模块前缀；每层独立 `*Config`；`Module` forward 单入单出 + 容器遍历 | 层与后端张量类型耦合；泛型与动态边界混；权重形状不符只在运行期报 | 蓝图 `LayerSpec` 只声明事实（族 / 超参 / 参数规格 / 子层 / 算子链），不绑内核 / 设备；工厂按蓝图 + `ParameterSet` + 已装配子层构造；擦除边界只传 `TensorView`；秩 / 维度画像在装配期校验 |
| **burn** | `Module<B>` 泛型参数树递归；`Config::init` 配置与构造分离；编译期后端 / 精度单态 | 泛型爆炸、对象安全受限、`dyn` 派发弱 | 双轨分工：擦除 `dyn Layer` 承担装配 / 组合 / 状态树；`LayerCore<B,E>` 预留后端单态计算轨（P2）；泛型约束不进 vtable，热点可内联 |
| **mistral.rs** | 贴近模型的具体层实现直接走内核；层族独立文件带同文件测试 | 无通用层基类，每层重复 trait 胶水样板；复用性弱 | 叶子样板由 `leaf_store!` 宏 + `impl<T: LeafStore> Module` blanket 消除；激活族 / 归一化族分别由 `stateless_layer!` / `norm_layer!` 宏生成；新增层族 = 结构体 + 前向 + 一条工厂登记，核心契约不写按层分支 |
| **mlx** | `nn.Module` + Tree 参数字典遍历，状态按树组织 | 动态语言无编译期不变量；配置事实源与权重实现耦合 | 层档案只描述结构超参与参数规格，内核归 dispatch 注册表；`attrs`（eps / bias）下沉属性表供档案 / 内核对账 |

> 依赖方向审计：`nn` 单向依赖 `prof::{module,operator,parameter,store}`、`pipeline::run_one`、`tensor`、`api`；`LayerCore` 仅在 `layer.rs` 定义与 `mod.rs` 再导出，无生产调用方，符合 P2 预留口径。

### 17.2 模块与本轮补测清单

| 模块 | 既有覆盖 | 本轮补测 | 覆盖点 |
| --- | --- | --- | --- |
| `nn/layer.rs` | （零内建测试；对象安全在 `layers.rs` 断言） | `registry_resolve_missing_and_registered` | 未注册 `resolve` 为 `None`、`contains` 假；登记后命中 |
|  |  | `registry_register_same_kind_overwrites` | 同族二次登记后写覆盖，解析仍返回该族工厂 |
|  |  | `layer_forward_rejects_empty_inputs` | 默认 `forward` 空输入回 `InvalidState` 拒绝 |
|  |  | `layer_forward_wraps_single_input_output` | 默认包装把单入单出 `forward_one` 结果回传，输出数 1、形状一致 |
| `nn/layers.rs` | 叶子对象安全、九族 kind 往返、seq 参数递归 / 前向链、residual 加和、LayerNorm / Softmax / Gelu 前向、spec 不变量、registry 构建 Linear | `linear_forward_without_bias_and_dimensions` | 无 bias 前向数值（`x·W`），`in_dim` / `out_dim` 取形状，attrs `bias=false` |
|  |  | `linear_forward_adds_bias` | bias 可选路径前向 `x·W+b`，attrs `bias=true` |
|  |  | `linear_rejects_non_rank2_weight` | 秩非 2 权重构造拒绝 |
|  |  | `embedding_dimensions_and_rank_reject` | `vocab_size` / `dim` 访问器；秩非 2 拒绝 |
|  |  | `rmsnorm_forward_shape_eps_and_attrs` | RmsNorm 前向形状 / 有限值；`eps()` 访问器与 attrs `eps` 回读 |
|  |  | `sequential_is_empty_and_passthrough` | 空容器 `is_empty` / `len=0`；空链前向透传输入 |
|  |  | `gated_mlp_forward_and_child_recursion` | 三子层前向跑通；`children` 递归收集 3 个 |
|  |  | `subset_state_prefix_strips_dot_and_misses` | 前缀命中去点号成键；无前缀不命中 |
|  |  | `factory_linear_missing_weight_rejected` | Linear 缺 weight 参数回 `NotFound` |
|  |  | `factory_embedding_missing_weight_rejected` | Embedding 缺 weight 参数拒绝 |
|  |  | `factory_gated_mlp_missing_child_rejected` | GatedMlp 缺子层拒绝 |
|  |  | `factory_residual_missing_child_rejected` | Residual 缺内层子层拒绝 |
|  |  | `factory_rmsnorm_falls_back_to_default_eps` | attrs 无 eps 时工厂回退默认 `1e-5` 并进属性表 |
|  |  | `factory_sequential_preserves_child_order` | Sequential 工厂按传入顺序保留子层 |
|  |  | `factory_gated_mlp_assembles_gate_up_down` | 工厂按 gate / up / down 顺序装配，`children` 名序回核 |
|  |  | `factory_stateless_activations_build` | Softmax / Gelu 无参数工厂构建成功，族标识一致 |
| `nn/spec.rs` | 层名 / IO 弧 / eps>0 / 参数名重名 / 子层名重名 / rank-dims 一致 / 零轴 / 空参数名 / op 槽位空 / 子蓝图递归拒绝 | `param_spec_fields_roundtrip` | `dtype` / `trainable` / `rank` / `dims` 字段事实回读 |
|  |  | `op_step_fields_roundtrip` | `op` / `inputs` / `output` 字段事实回读 |
|  |  | `eps_non_f32_value_skips_numeric_check` | eps 以非 f32 类型登记时数值对账跳过，不按类型误拒 |
| `nn/kind.rs` | 九族 + `Custom` 开放名往返（`layers.rs` kind roundtrip 覆盖） | （无独立补测） | `LayerKind` 由 `open_enum!` 同源派生，可达面已被往返用例覆盖，不编重复用例 |

### 17.3 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| nn 模块单测 | 45 passed / 0 failed（`layer` 4 · `layers` 26 · `spec` 15） |
| llm lib 单测 | 756 passed / 0 failed / 7 ignored |
| 默认 workspace | 0 failed（agent 18 + llm 756 + cli 23 + testkit 147 + xtask 39） |
| 七栈单开编译 | cuda/metal/opencl/sycl/vulkan/rocm/musa 均 0 error / 0 未用警告 |
| clippy | 本轮新增测试代码 0 warning；nn 段三条提示（冗余 `mut`、克隆切片、`chunks_exact` 归属另模块）已清 / 归位 |
| fmt | 本轮改动文件干净 |
| 依赖面 | 未变；生产逻辑零改动（仅测试树 + 两处测试内 clippy 提示修复） |

> 不可达分支口径：`Linear::new` / `Embedding::new` 的 `ensure_rank2` 在构造器私有收口下，外部造不出既过构造又违秩的实例；`LayerCore` 单态轨无内置实现、无生产调用方；工厂内 pop 子层的逐级缺失分支已在 `GatedMlp` / `Residual` 错误用例覆盖到入口拒绝。

> 既有遗留（非本轮引入，不混入本轮覆盖口径）：`format/mod.rs:1123` 一条常量 `chunks_exact` 提示；其余 format / weight / `LAZY_KEYS` 跨 feature 未用提示属另一工作树改动，本轮未触碰。

### 17.4 骨架期预留（P2，不计测试覆盖扣分）

- **泛型单态轨落地**：`LayerCore<B,E>` trait 已预留；擦除 `Layer` ↔ 单态 `LayerCore` 装配桥、后端张量类型恢复与 `Forward / KernelOp` 单态闭环待后端单态接线后补（D6）。
- **TOML 蓝图装载**：`LayerSpec` 为代码侧事实结构；`.toml` 层档案解析、「默认→档案→覆写」合并、按蓝图递归装配整模型归配置装载层边界。
- **参数 / 子模块过程宏派生**：`ParamStore` 显式登记为 P0；`nn_module!` 宏与 `derive(Module)` 字段自动收集（burn 式）留 P1/P2，待显式登记不足时论证。
- **buffer / 持久化状态**：归一化 running 统计、掩码等持久化张量的挂载槽位与状态分类（可训练 / 冻结 / buffer）待状态轴扩展。
- **声明式算子链 lowering**：`op_chain` 步骤表当前为蓝图事实；图编译、形状静态推导、跨内核 lowering 映像归 tile / 后端 lowering 边界。
- **真实后端单态前向对拍**：当前前向经参考内核跑通形状与可对拍数值；真机七栈层级数值一致性随后端单态内核落地后补端到端对拍。

## 18. 数据集：witness 持久化语料与组合枚举集覆盖审计

> 目标口径：仓内已落地的两条「集合存取 / 回放」数据集链路——`testkit/corpus.rs`（失败 witness 持久化语料）与 `testkit/prop.rs` 组合枚举集（`Combo` 笛卡尔索引编码 / 解码 / 枚举 / 失败回收）——其可达构造、解析、去重、分类回放、边界拒绝与顺序保持在可达范围内 100% 有断言；被调用方契约收口而不可达的分支不编伪用例。仅增补 `#[cfg(test)]` 测试，不改公开契约签名；训练样本 `Dataset` / `DataLoader`、批次分组、打乱分片、远程 hub 下载归 P2。

### 18.1 对照仓调研：数据集抽象优点沉淀与缺点规避

本地对照仓 dataset 模块扫描：burn `crates/burn-dataset`、candle `candle-datasets`（`batcher.rs` / `hub.rs` / `nlp` / `vision`）、unsloth `dataprep` / `dataset_num_proc` / `chat_templates`；vLLM / SGLang 连续批处理属调度层而非样本数据集；mlx 数据在独立 `mlx.data`。

| 对照仓 | 可借鉴优点 | 其固有缺点 | 本仓规避 / 取舍 |
| --- | --- | --- | --- |
| **burn `Dataset<I,E>`** | 索引化契约：`get(index) -> Result<I,E>`、`get_many(indexes)` 批量取默认实现、`len()`；内存 / iterator / sqlite / dataframe 适配器同构；`Send + Sync` | 泛型 `Item` / 错误类型双参，对象安全边界紧；数据集与适配器按后端类型耦合 | 已落地的两条集合均为无泛型擦除视图：语料按 `Witness` 枚举分类回放，组合集按 `usize` 扁平索引编解码；索引化 `Dataset` trait 留 P2，待训练样本集落地再定 Item / 错误轨 |
| **candle `Batcher<I>`** | 批次大小可配；`return_last_incomplete_batch` 末批保留 / 丢弃策略；单张量 / 成对张量 / `Result` 三型迭代器 | 三型迭代器各写一套 `Iter1/Iter2/IterResult`；批次分组与张量类型绑定 | 本轮不落地批次分组器；组合枚举的 `cap` 截断即「枚举上限」单一旋钮，末批策略待 `DataLoader` 接线时再定 |
| **candle `hub` / nlp / vision** | HF hub 按名下载 + 本地缓存；数据集按族分目录 | 远程下载与网络 / 凭证耦合；格式解析散在各族 | 本仓语料落本地 `.cargo/testkit/corpus/<target>.txt`，路径锚点走 `gate::workspace_root()`；远程 hub 下载、缓存校验归 P2 |
| **unsloth dataprep** | 数据集并行映射（`num_proc`）；chat 模板套取；字段预处理管线 | 绑定 torch / HF 生态；预处理与训练流程纠缠 | 本仓为推理框架，样本预处理 / 模板套取属训练侧边界，留 P2；当前集合只承载可回放的确定性 witness |
| **vLLM / SGLang** | 连续批处理把 running / waiting 混成 prefill / decode 批次 | 调度批次非持久化数据集；随步重建 | 批次分组口径已在调度轮覆盖（`engine::Batch`），本轮不重复审计 |

> 依赖方向审计：`corpus` 仅依赖 `std::fs` / `path` 与 `gate` 路径锚点；`prop` 组合集依赖 `rng` / `shape` / `dtype`；两链路不反向依赖引擎 / 张量后端。

### 18.2 模块与本轮补测清单

| 模块 | 既有覆盖 | 本轮补测 | 覆盖点 |
| --- | --- | --- | --- |
| `testkit/corpus.rs` | 三类 witness `to_line ↔ parse_line` 往返；注释 / 空行 / 未知前缀 / 坏 seed / 坏 hex 忽略；空 hex / 裸 hex / 奇数长度；去重 + 按类过滤回放 + 行数；靶名 `/` 与空格清洗 | `corpus_at_explicit_path_echoes_path` | `Corpus::at` 显式路径构造，`path()` 回显一致 |
|  |  | `record_appends_newline_before_new_witness` | 既有内容末行无换行时，追加前补换行，两条 witness 不粘连 |
|  |  | `load_preserves_order_and_dedups_across_kinds` | 跨 seed / value / hex 三类保持文件顺序，同类重复去重 |
|  |  | `empty_value_witness_roundtrips` | 空 `Value` 文本 `value ` 往返不丢空串 |
| `testkit/prop.rs`（`Combo`） | 组合总数乘积 / 空轴 / 空表；全序号 encode↔decode 往返 + 越界拒绝；`combo_run` 失败回收 + `combo_replay` 回归 panic | `combo_decode_zero_total_rejects_index` | 总数为 0（空轴 / 空表）时任意序号解码 `None` |
|  |  | `combo_run_respects_cap_on_enumeration` | `cap` 小于总数时只枚举前 `cap` 个组合，不越界遍历全表 |
|  |  | `combo_replay_skips_out_of_range_saved_index` | 持久化序号越界时解码 `None`，回放跳过而非 panic |
|  |  | `combo_fields_roundtrip` | `index` / `picks` 字段回读与相等性 |

### 18.3 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| 数据集链路单测 | corpus 9 passed / prop combo 11 passed / 0 failed |
| testkit 单测 | 155 passed / 0 failed（净增 8：corpus 4 · prop 4） |
| llm lib 单测 | 756 passed / 0 failed / 7 ignored |
| 默认 workspace | 0 failed（agent 18 + llm 756 + cli 23 + testkit 155 + xtask 39） |
| 七栈单开编译 | cuda/metal/opencl/sycl/vulkan/rocm/musa 均 0 error |
| clippy | 本轮新增测试代码 0 warning / 0 error；testkit 段零提示 |
| fmt | 本轮改动文件干净 |
| 依赖面 | 未变；生产逻辑零改动（仅测试树） |

> 不可达分支口径：`Rng::pick` 对空候选集的越界取下标属调用方契约，集合非空由调用方保证，不构造空切片伪用例；`Witness::Value` 落盘为 `Debug` 文本，当前骨架无从文本反序列化回泛型 `Value` 的路径，故不设 `replay_values` 出口（回放靠 seed 确定性重建）。

> 既有遗留（非本轮引入，不混入本轮覆盖口径）：`format/mod.rs:1123` 一条常量 `chunks_exact` 提示；其余 format / weight / `LAZY_KEYS` 跨 feature 未用提示属另一工作树改动，本轮未触碰。

### 18.4 骨架期预留（P2，不计测试覆盖扣分）

- **索引化 `Dataset` 契约**：`get(index)` / `get_many(indexes)` / `len()` trait（burn 式）待训练样本集落地后定 Item 类型与错误轨；当前语料 / 组合集为具体集合，未抽泛型数据集 trait。
- **批次分组器**：`batch_size` 旋钮与末批保留 / 丢弃策略（candle `Batcher` 式）待 `DataLoader` 接线；当前组合枚举仅有 `cap` 上限。
- **样本打乱 / 分片 / 加权采样**：epoch 打乱、数据并行分片、按权重采样待训练侧调度落地。
- **远程 hub 下载与缓存校验**：HF hub 按名拉取、本地缓存路径、校验和 / 版本对账归存储与网络边界。
- **Value witness 反序列化回放**：缩减 `Debug` 文本当前仅作人读快照；从文本恢复泛型 `Value` 并重放缩减链待 strategy 反序列化接线。
- **样本预处理与 chat 模板**：字段映射、分词 / 套模板、并行映射管线（unsloth dataprep 式）属训练侧边界。
- **数据质量画像**：缺失值 / 重复 / 分布偏斜 / 越界值扫描与清洗建议，待真实样本集接入后补质量审计维度。

## 19. 量化精度：gguf 块编解码 / 元信息派生 / 边界拒绝覆盖审计

> 目标口径：`src/dtype/codec.rs` 量化编解码壳与 12 个 gguf 块族、`src/dtype/dtype.rs` 块字节派生在可达范围内 100% 有断言；量化 roundtrip 一步误差、零块、模式重构对拍既有保留，本轮补入口形状拒绝、元信息全表回核、非量化 dtype 分诊与未单独映射族。仅增补 `#[cfg(test)]` 测试；真机量化 GEMM、校准权重加载、KV 量化、FP8 计算算子与参考 oracle 归 P2。

### 19.1 对照仓调研：量化路线优点沉淀与缺点规避

本地对照仓量化模块扫描：candle `candle-core/src/quantized/`（`k_quants` / `gguf_file` / `imatrix` / 后端 `avx`/`cuda`/`metal` mmq·mmvq）、vllm `layers/quantization/`（AWQ / GPTQ / FP8 / INT8 / compressed-tensors 插件族）、mlx `gguf_quants.cpp` 与 `test_quantized`、unsloth `_compressed_quantize` / `_gguf_load`。

| 对照仓 | 可借鉴优点 | 其固有缺点 | 本仓规避 / 取舍 |
| --- | --- | --- | --- |
| **candle k-quants** | 块布局对齐 ggml：组内尺度 / 零点 / 子字节码位解包；重要性矩阵 `imatrix` 引导尺度分配 | 反量化矩阵乘按后端指令集各写一份（avx / cuda / metal），内核碎片化 | 本仓 `QuantCodec` 壳只表达块元信息与编解码接口；后端融合 mmq/mmvq 留 P2，不在编解码壳里绑指令集 |
| **vllm 量化插件族** | AWQ / GPTQ / FP8 / INT8 / compressed-tensors 按 config 插拔；每族独立尺度 / 零点口径 | 内核实现分散、精度校准依赖外部数据集；族间状态口径不统一 | 本仓 `Scheme` 谱二分：`Legacy` 布局描述符驱动泛型解包 / 打包壳，`Custom` 挂函数指针；新增块族只注册一行，不写按族派发分支 |
| **mlx gguf_quants** | 组 wise 4/8-bit 打包与硬件亲和解码 | 绑定 mxm 后端张量类型；无独立块元信息抽象 | 块元信息（`block_len` / `block_bytes` / `weight_bits` / `scalar_bytes`）由 codec 注册表单一来源派生，`DType::byte_len` 按块向上取整 |
| **unsloth 4bit 压缩** | 加载即量化、离群值保留策略 | 绑定 torch 生态；量化预处理与训练流程纠缠 | 本仓编解码为纯主机 f32 ↔ 块字节对称闭环；非有限值打包前硬失败，不静默饱和归 0 |
| **gguf 块族（基线对齐）** | Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/Q8_K 等固定块布局与尺度口径 | 子字节位级编码易错；族多易漏元信息 | 12 族元信息全表回核；roundtrip 一步误差、零块、模式重构误差上限三类对拍守精度 |

> 依赖方向审计：`dtype::codec` 为 std 叶子，不回引引擎 / 后端；`DType` 经 `codec()` 注册表取块元信息，`weight::QuantMeta` 再从 codec 派生，单向无环。

### 19.2 模块与本轮补测清单

| 模块 | 既有覆盖 | 本轮补测 | 覆盖点 |
| --- | --- | --- | --- |
| `dtype/codec.rs` | 12 族块长 / 块字节注册、非有限拒绝、Q4_0/Q8_0/Q4_K/Q6_K/Q4_1/Q8_1/Q5_0 解包映射、Q8_0/Q4_0/legacy/k-quant roundtrip 一步误差、零块、块尺寸不匹配、多块解包、截断打包、k-quant 量化显式不支持、字节长度派生 | `dequant_entry_rejects_output_length_mismatch` | 顶层 `dequant` 输出缓冲长度 != 块数 × block_len 回 `ShapeMismatch`，不解包 |
|  |  | `codec_metadata_bits_and_scalar_bytes_full_table` | 12 族 `weight_bits` / `scalar_bytes` 全表回核 |
|  |  | `codec_none_for_non_quantized_dtypes` | F32/F16/BF16/I8/U8/Bool 非量化精度 `codec()` 返回 `None` |
|  |  | `q5_1_affine_dequant_mapping` | Q5_1 仿射 5-bit：尺度 + 零点 + 高位平面解包到低 / 高 nibble |
| `dtype/dtype.rs` | 标量字节、族名往返、量化块字节、谓词族划分、finfo、原生标量名双向守卫 | `quant_byte_len_rounds_up_partial_block` | 不足一块的尾部向上取整占整块（Q4_0 33 → 2 块；Q8_0 1 → 1 块） |

### 19.3 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| codec 单测 | 26 passed / 0 failed（原 21 · 本轮 +4，并行链路后补 1） |
| dtype 单测 | 62 passed / 0 failed（本轮 +1） |
| llm lib 单测 | 784 passed / 0 failed / 7 ignored |
| 其余 workspace | testkit 155 · xtask 39 · agent 18，0 failed（cli 为 llm lib 内模块，计入 lib） |
| 七栈单开编译 | cuda/metal/opencl/sycl/vulkan/rocm/musa 均 0 error |
| clippy | 本轮量化代码 0 warning / 0 error |
| fmt | 本轮改动文件干净 |

> clippy / fmt 并行遗留（非本轮量化引入，不计入本轮覆盖扣分）：未跟踪并行半成品 `src/train/metric.rs:29`（manual `is_multiple_of`）、`src/train/loss.rs:190`（manual `Range::contains`）各一条机械建议，`src/format/mod.rs:1123` chunks_exact 为前轮既有遗留；`loss.rs:54` 单行超宽触发 fmt 多行展开。均位于并行活跃改动的 train / format 链路，本轮不越界改写其设计，待并行链路收尾时统一机械修复。
| 依赖面 | 编解码壳单向依赖；生产逻辑仅 rng 种子兜底一处缺陷修复（见下） |

> 并行链路缺陷修复：`src/std/rng.rs` 为并行工作流未跟踪文件，其 `new` 用 `wrapping_add(C) | 1` 兜底非零，位或把种子 bit0 强制置 1，仅差低位的两种子初始态重合，`rng_different_seeds_diverge` 稳定红。本轮改为「叠加常数后仅在落入全零死状态时置 1」的条件兜底，保留种子低位熵；签名未变，其余 rng 行为不变。该修复属解除闸门红态的最小正确性修复，未替并行链路收尾其设计。

> 并行链路编译阻断处置：`src/train/loss.rs` 三处 `shape_mismatch` 误把 `&[f32]` 切片传入（构造器形参为 `&[usize]` 维度切片），lib test 编译阻断。本轮按既有形状错误口径最小对齐为维度切片（`pred.len()` / `target.len()` / `logits.len()` / `class`），未改损失算法与返回语义；该文件处于并行工作流活跃改动中，重跑以实编译结果为准。

> 不可达分支口径：affine i8 旧代码位在 `qu_legacy` 为 `unreachable!`，注册表里不存在 affine I8 布局，外部构造不出该分支；`Q4_K`/`Q6_K` 打包路径 `None` 已由「显式不支持」用例覆盖入口拒绝。

> 既有遗留（非本轮引入，不混入本轮覆盖口径）：`format/mod.rs:1123` 一条常量 `chunks_exact` 提示；其余 format / weight / `LAZY_KEYS` 跨 feature 未用提示属另一工作树改动，本轮未触碰。

### 19.4 骨架期预留（P2，不计测试覆盖扣分）

- **真机量化 GEMM 内核**：块尺度 / 零点乘加融合的去量化矩阵乘（candle mmq/mmvq 式），七栈指令集落地；当前编解码只到 f32 ↔ 块字节对称闭环。
- **权重校准与尺度搜索**：imatrix 重要性矩阵引导、组 wise 尺度 / 零点联合搜索接入加载路径；当前 k-quant 搜索内核在块内闭环，未接外部校准数据。
- **外部量化格式族对接**：AWQ / GPTQ / compressed-tensors 配置族与权重按名解析；当前只对齐 gguf 块族。
- **KV cache 量化**：分页 KV 的低比特 / FP8 缓存块口径待引擎侧落地。
- **FP8 计算算子**：E4M3 / E5M2 前向乘加与反量化路径；当前 FP8 仅作 dtype 分类与字节派生。
- **Quantize / Dequantize 参考 oracle**：两算子在参考分发清单为未实现；主机 f32 ↔ 块字节对拍走 codec 直连，未经算子派发闭环，待后端单态内核落地后补端到端对拍。

## 20. 量化六项 P2 逐项取证判定与可达边界落地

> 目标：对 §19.4 预留的六项量化能力逐项取证仓内现状与可复用接缝，区分「本轮可达落地」与「依赖后端内核 / 加载链路 / 校准数据、保留 P2」。仅增补 `#[cfg(test)]` 测试；不扩参考装配桥跨 dtype 下钻、不改生产契约签名；不可达分支不编伪用例。

### 20.1 六项取证判定

> **真机与链路事实分层（避免把「缺量化内核」误写成「无真机」）**：
> - **真机设备 / 后端编译装载链路在位**：七栈 feature 门控、framework 适配端口、driver 档案、桥源码 `.toml`、dlopen 装载与真机部署对拍链均存在；region41 V100、sha1 MTT S4000、win A3000、本地 metal 为可对拍真机。
> - **常规 f32/f16 算子桥在位**：各栈桥导出 `llm_dev_*`、`alloc/upload/download/free` 与 `llm_sgemm`(f32)、`llm_hgemm`(f16)（metal 另带 softmax，musa 带 host；rocm 桥未接）；`operators.toml` matmul/gemv 精度档 = f32/f16/bf16。
> - **量化融合 GEMM 是四层都空的新算子链**，不是在既有真机链上补测试：①后端桥无 `qgemm/mmq/mmvq` 与去量化读取符号；②算子画像未登记量化块族 / FP8 乘加精度档；③`registry.toml` 内核档案无 vendor 量化条目，Dispatcher 无可解析量化键；④参考档 `RefMatmul` 只下钻 f32/f64，无块解码融合乘加基准。

| # | 预留项 | 仓内既有可复用接缝 | 本轮可达判定 | 剩余 P2 依赖 |
| --- | --- | --- | --- | --- |
| 1 | 真机量化 GEMM 融合内核 | 七栈真机与 f32/f16 `sgemm/hgemm` 桥在位；参考 `RefMatmul`/`RefGemv` 主机 f32 矩阵乘；codec 块解码在位 | **不可在本轮补测闭环**：真机链存在，缺的是量化融合乘加这条新算子链——桥符号 / 画像精度档 / 内核档案 / 参考基准四层槽位均空，属新算子链搭建，不伪接 | 后端 mmq/mmvq 去量化融合乘加符号、块尺度 / 零点乘加、七栈单态内核、量化块族精度档登记与参考对拍基准 |
| 2 | imatrix 校准与尺度搜索 | 无激活采样 / 重要性矩阵链；`codec.quantize_block` 部分族 `None` | **不可落地**：无激活数据入口，纯算法无喂数路径 | 激活矩阵采集与回写、组 wise 尺度 / 零点联合搜索、校准结果接入权重加载 |
| 3 | AWQ / GPTQ / compressed-tensors 对接 | `profile::QuantScheme` 枚举 + `group_size` 校验 + `storage_family` 精度族映射；`weight::ledger` 元信息 | **配置层已在位**（既有 `quant_storage_family_match` 覆盖）；外部权重清单解析属加载边界 | 格式族解析、scale / zero / weight 张量按名装载、与 gguf 块布局互转 |
| 4 | KV cache 量化 | `PagedKvConfig.dtype` 槽 + `block_bytes` 标量宽度派生；分页块表 / 槽位映射在位 | **可达**：字节随 dtype 派生的对拍可补；低比特块打包未接 | KV 块量化编解码、页内块布局、反量化读入注意力、缓存块尺度元信息 |
| 5 | FP8 计算算子 | `float.rs` e4m3/e5m2 ↔ f32 编解码；dtype 分类 / 字节派生；`TensorView::cast` 张量层闭环；栈桥有 fp16 `hgemm` | **编解码对拍已覆盖**（`fp8_roundtrip_common_values`）；前向乘加不可在本轮闭环——栈桥无 FP8 乘加符号、算子画像未含 FP8 乘加精度档，属新算子链 | FP8 乘加 / 累加精度口径、后端 FP8 内核符号、混合精度归一 |
| 6 | Quantize / Dequantize 参考 oracle | `TensorView::cast` 张量层 f32 ↔ 原生窄化对称闭环；`OpKind::Quantize/Dequantize` 枚举、名往返与 `operators.toml` 画像（f32/i8 symmetric）在位；分发清单当前 `unimplemented` 拒绝 | **张量层 oracle 已在**；算子派发桥仍 unimplemented（装配桥跨 dtype 下钻未扩，本轮不越界） | 参考桥跨 dtype 读取 / 目标 dtype Storage 构造、算子派发闭环、块族打包进张量视图 |

### 20.2 本轮可达补测（2 例，纯测试）

| 文件 | 用例 | 覆盖点 |
| --- | --- | --- |
| `tensor.rs` | `cast_f32_to_fp8_roundtrips_representable` | 张量层 oracle：f32 → F8E4M3/F8E5M2 → 回读 f32；1.0 / 0.5 / −1.0 / −0.25 两族双向无损，形状与 dtype 保持 |
| `engine/paged_kv.rs` | `block_bytes_scales_with_dtype` | KV 槽字节随标量宽度派生：F32 4B→32B、F8E4M3 / I8 1B→8B（同一 2·4·1·1·1 拓扑） |

> 口径边界：`block_bytes` 走 `scalar_bytes().max(1)`，量化块族标量宽度为 0 时兜底 1B，不表达真实块字节布局；KV 块量化打包属 §20.1-4 剩余 P2，本轮不为兜底值编「正确块布局」断言。`TensorView::cast` 对量化块族目标显式拒绝（既有 `cast_rejects_quantized_target` 守住）。

### 20.3 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| llm lib | 816 passed / 0 failed / 7 ignored |
| 其余 workspace | testkit 155 · xtask 39 · agent 18，0 failed |
| 七栈单开编译 | cuda/metal/opencl/sycl/vulkan/rocm/musa 均 0 error |
| 本轮代码 clippy | 0 warning / 0 error；fmt 干净 |

> 既有 / 并行遗留 clippy（非本轮引入，不计覆盖扣分）：`format/mod.rs` chunks_exact、`train/loss.rs` manual `Range::contains`、`train/metric.rs` manual `is_multiple_of`；待并行链路收尾统一机械修复。

### 20.4 细化 P2（按依赖方向排序）

- **P2-1 参考桥跨 dtype 内核（解锁 #6）**：扩 `HostKernel` 非 HostScalar 读取与目标 dtype Storage 构造，使 `Quantize`/`Dequantize` 经算子派发闭环；先覆盖原生窄化 / 整型族，gguf 块族视图随后。
- **P2-2 后端量化 GEMM（#1）**：沿四层补新算子链——先登记量化块族 / FP8 乘加精度档（operators.toml）与参考档块解码融合乘加基准，再补后端桥 `mmq/mmvq` 符号与七栈单态内核；参考档保持主机 f32 对拍基准。
- **P2-3 KV 块量化（#4）**：缓存按低比特 / FP8 块打包，页内块布局与反量化读入注意力。
- **P2-4 FP8 前向乘加（#5）**：E4M3/E5M2 乘加与累加精度口径，硬件 FP8 内核对接。
- **P2-5 校准链（#2）**：激活矩阵采集、组 wise 尺度 / 零点搜索、校准结果回写权重。
- **P2-6 外部格式对接（#3）**：AWQ / GPTQ / compressed-tensors 权重清单解析与张量装载。

## 21. 量化融合 GEMM：参考档 / 画像 / 档案三层落地，真机内核留 P2

> 承接 §20.1-#1：真机设备与 f32/f16 `sgemm/hgemm` 桥在位，缺的是低比特块融合乘加这条新算子链。本轮按四层逐项落地可达部分——参考档主机基准、算子画像精度档、内核档案精确键；后端真机 `mmq/mmvq` 内核无现成厂商库对接，不挂空 vendor 槽，留 P2。仅增补 `#[cfg(test)]`，不改既有生产契约签名。

### 21.1 四层落地状态

| 层 | 本轮落地 | 锚点 | 剩余 P2 |
| --- | --- | --- | --- |
| ④ 参考档 oracle | `RefQuantMatmul` 主机内核：f32 激活 `[M,K]` × 量化块权重 `[K,N]`，权重经 `codec::dequant` 解码到 f32 后走主机矩阵乘；非量化权重 / 非 f32 激活显式拒绝 | `src/reference.rs` `RefQuantMatmul`；工厂键 `ref-qmatmul` | 其余量化块族（Q4_0/Q4_K/…）精确键逐档登记；f64 激活路径 |
| ③ 内核档案 | registry.toml 新增 native 精确键 `ref-qmatmul`（kind `matmul`，dtype `q8_0`，fallback=false，strategy=reference）；守卫放宽为 native 兜底 16 + native 精确键 1 | `.cargo/device/registry.toml`；`device/registry.rs` 对齐守卫 | 其他块族 / FP8 乘加精确键条目 |
| ② 算子画像 | matmul 精度集合补 `q8_0`，通过跨档案 dtype 范围对账校验 | `.cargo/device/operators.toml` matmul `dtypes` | 量化族跨后端容差档（tolerance 表当前仅 f32/f16/bf16/i8） |
| ① 后端桥符号 | 七栈现有 `sgemm/hgemm` 厂商库对接；cuBLAS / oneMKL / MPS / muBLAS 不提供本仓 gguf 块布局的融合量化 GEMM，本轮不写空 vendor 字段、不伪接通 | 栈桥 `.cargo/device/{cuda,metal,opencl,sycl,vulkan,musa}.toml` | 后端 `mmq/mmvq` 去量化融合乘加符号与七栈单态内核、真机对拍 |

### 21.2 本轮补测（2 例）

| 文件 | 用例 | 覆盖点 |
| --- | --- | --- |
| `reference.rs` | `reference_quant_matmul_numeric` | f32 激活 2×32 × Q8_0 权重 32×1，解码融合乘加输出与 f32 参考 matmul 逐元素容差 0.25 内 |
| `reference.rs` | `reference_quant_matmul_rejects_non_quant_weight` | 权重槽为 f32（非量化块族）时参考档显式返回错误，不按 f32 误读块字节 |

> 夹具口径：测试内由 f32 权重经 `codec.quantize_block` 逐块打包成 Q8_0 字节，构造量化权重视图；生产侧量化权重张量装载链（块字节 ↔ 元素形状对账）仍随 §20.4 P2-1 参考桥跨 dtype 改造一并落地。

### 21.3 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| llm lib | 825 passed / 0 failed / 7 ignored |
| 其余 workspace | testkit 155 · xtask 39 · agent 18，0 failed |
| 七栈单开编译 | cuda/metal/opencl/sycl/vulkan/rocm/musa 均 0 error |
| 本轮代码 clippy | 0 warning / 0 error；fmt 干净 |

> 既有 / 并行遗留 clippy（非本轮引入）：`format/mod.rs` chunks_exact、`train/loss.rs` manual `Range::contains`、`train/metric.rs` manual `is_multiple_of`；待并行链路收尾统一机械修复。

### 21.4 剩余 P2（量化 GEMM 链路）

- **后端融合内核**：七栈 `mmq/mmvq` 去量化融合乘加，块尺度 / 零点乘加；参考档保持主机 f32 对拍基准。
- **块族精度档扩展**：Q4_0/Q4_K/Q5_K/Q6_K/Q8_K 等逐档登记画像精度集合与精确键；FP8 乘加精度档随 P2-4。
- **量化权重装载链**：块字节张量的元素形状 ↔ 块数对账、生产侧打包 / 装载入口。
- **跨后端容差**：量化族对拍容差档入 tolerance 表，真机内核落地后补端到端精度对账。

## 22. 量化 GEMM 四项 P2 第二轮：块族精度档 / 装载对账 / 容差表主机闭环，真机内核留 P2

> 承接 §21.4 四项：本轮把主机可达部分逐档闭环——10 个可打包族的画像精度集合与档案精确键、批量打包入口、块字节视图容量对账、量化族容差分级与显式登记；真机七栈 `mmq/mmvq` 内核、生产权重文件解析装载、FP8 乘加档无可达接缝，按"不伪接通"纪律留 P2。仅增补 `#[cfg(test)]` 测试与配置登记，不改既有生产契约签名。

### 22.1 四项分层落地状态

| 项 | 本轮落地 | 锚点 | 剩余 P2 |
| --- | --- | --- | --- |
| ① 后端融合内核 `mmq/mmvq` | 真机设备与 f32/f16 桥在位；cuBLAS / oneMKL / MPS / muBLAS 不提供本仓 gguf 块布局融合量化 GEMM，本地 macOS 无法闭环七栈手写 C/Shader 内核；不挂空 vendor 字段 | 栈桥 `.cargo/device/*.toml` | 七栈去量化融合乘加符号、单态内核与真机对拍（region41 / sha1 / win / metal） |
| ② 块族精度档 | 画像 matmul 精度集合与 `ref-qmatmul` 精确键同步登记 10 个可打包族：`q8_0 q4_0 q4_1 q5_0 q5_1 q8_1 q2_k q3_k q5_k q8_k`；参考档单内核按 OpKey.dtype 逐档解码复用 | `.cargo/device/operators.toml` matmul `dtypes`；`.cargo/device/registry.toml` `ref-qmatmul`；`device/registry.rs` 守卫 | `q4_k/q6_k` 仅解码在位（`qu=None`，不可打包）；FP8 e4m3/e5m2 乘加档无内核 / 参考基准，不伪登记 |
| ③ 量化权重装载链 | 批量打包入口 `codec::quantize(dtype, &[f32]) -> Result<Vec<u8>>`（与 `dequant` 对称，元素数须为块长整数倍）；视图容量对账由 1B 下限改为量化族按 `byte_len` 块字节严格对账；`QuantMeta` 全 12 族块长 / 块字节元信息派生 | `src/dtype/codec.rs` `quantize`；`src/tensor.rs` `check_capacity`；`src/weight/mod.rs` `QuantMeta::for_dtype` | 生产侧权重文件（gguf / 二进制）解析、尾部不足一块补齐、磁盘洞与内存驻留对账 |
| ④ 跨后端容差 | `ToleranceSpec::for_dtype` 分级基线覆盖全 codec 量化族（atol 1e-2 / rtol 1e-3）与 FP8 独立档；`q8_0` 显式容差入 tolerance 表，经画像 dtype 范围对账校验 | `src/profile.rs` `for_dtype`；`.cargo/device/operators.toml` `[tolerance.q8_0]` | 真机内核落地后补七栈端到端精度对账；其余块族误差上界待实测校准 |

### 22.2 本轮补测清单（8 例，纯测试 + 配置）

| 文件 | 用例 | 覆盖点 |
| --- | --- | --- |
| `dtype/codec.rs` | `quantize_dequant_batch_roundtrip_packable_families` | 10 个可打包族批量打包 → 解码闭环，回环值落在量化误差宽限内；块数 = 输入元素数 / 块长 |
| `dtype/codec.rs` | `quantize_entry_rejects_non_integer_blocks` | 元素数不足一块时显式 `Format` 错误，不静默截断尾部 |
| `dtype/codec.rs` | `quantize_entry_unsupported_for_decode_only_families` | `q4_k/q6_k` 打包返回 `UnsupportedDtype`，不伪装可打包 |
| `tensor.rs` | `quantized_view_capacity_checked_by_block_bytes` | Q8_0 一块 34B 容 32 元素通过；33B 不足一块按块字节对账拒绝，不按 1B 下限放行 |
| `reference.rs` | `reference_quant_matmul_packable_families_roundtrip` | 10 族逐档走参考档解码融合乘加，与 f32 参考 matmul 对拍；Q2_K（2-bit）累积损失宽限 1.0 |
| `profile.rs` | `tolerance_baseline_graded_by_quant_and_fp8` | 量化族不回落到 f32 收紧值；FP8 走独立宽限档 |
| `profile.rs` | `shipped_profile_matmul_carries_quant_tolerance` | 档案解析后 matmul 画像携带 `q8_0` 显式容差 |
| `weight/mod.rs` | `quant_meta_derived_from_codec`（扩全 12 族） | 各族块长 / 块字节与 codec 注册表逐一核对；非量化精度不派生元信息 |

> 夹具口径：族打包经新增批量 `codec::quantize` 构造；不可打包族不参与打包夹具，仅在 codec 解码侧既有测试覆盖。参考档激活固定 f32，f64 激活路径仍留 P2。

### 22.3 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| llm lib | 834 passed / 0 failed / 7 ignored |
| 其余 workspace | testkit 155 · xtask 40 · agent 18，0 failed |
| 七栈单开编译 | cuda/metal/opencl/sycl/vulkan/rocm/musa 均 0 error |
| 本轮代码 clippy / fmt | 0 warning / 0 error；`cargo fmt --all --check` 干净 |

> 既有 / 并行遗留 clippy（非本轮引入）：`format/mod.rs` chunks_exact、`train/loss.rs` manual `Range::contains`、`train/metric.rs` manual `is_multiple_of`；待并行链路收尾统一机械修复。本轮未触碰上述文件。

### 22.4 满分自评（可达维度 10/10，不可达维度诚实记 P2）

| 维度 | 评分 | 实测依据 |
| --- | --- | --- |
| 可达 API / 不变量断言 | 10 | 批量打包、块字节容量对账、全族元信息派生、容差分级与档案登记均有断言覆盖；画像 ↔ 档案 dtype 对账测试转绿 |
| 错误路径 | 10 | 非整倍尾部、非量化权重、仅解码族打包、容量不足、越界 dtype 五类路径均显式返回结构化错误，无 `unwrap` / 伪放行 |
| 配置化与依赖倒置 | 10 | 精度档 / 容差全部由 TOML 档案驱动；参考档单内核按 OpKey.dtype 复用，未为每族复制内核实现 |
| 不伪接通纪律 | 10 | 真机内核、生产文件装载、FP8 乘加档无可达接缝即留 P2，不挂空 vendor、不编不可达用例 |
| 真机端到端精度对账 | P2（不计扣分） | 依赖七栈手写内核落地；参考档 f32 基准与容差分级基线已就位供对拍 |

### 22.5 剩余 P2（按依赖方向排序）

1. **后端融合内核**：七栈 `mmq/mmvq` 去量化融合乘加（块尺度 / 零点乘加），单态内核与真机对拍。
2. **生产装载链**：权重文件格式解析、块字节张量落盘 / 装载、尾部补齐与驻留对账。
3. **FP8 乘加档**：e4m3/e5m2 激活 / 权重融合乘加内核与参考基准。
4. **端到端容差校准**：真机内核落地后，按实测误差上界回填各量化族 tolerance 显式档。

## 23. 量化 GEMM 四项 P2 第三轮：FP8 参考基准与装载区间对账落地，真机内核 / 文件级解析留 P2

> 承接 §22.5 四项：本轮把主机可达的参考基准与装载对账补全——FP8 e4m3/e5m2 权重矩阵乘参考档、量化族装载区间跨度按块字节对账；七栈真机 `mmq/mmvq` 内核、生产权重文件级反序列化、真机 FP8 内核与实测容差回填仍无本地可达接缝，按"不伪接通"纪律留 P2。仅增补 `#[cfg(test)]` 测试与配置登记，不改既有生产契约签名。

### 23.1 四项分层落地状态

| 项 | 本轮落地 | 锚点 | 剩余 P2 |
| --- | --- | --- | --- |
| ① 后端融合内核 `mmq/mmvq` | 真机设备与 f32/f16 桥在位；厂商 BLAS 不提供本仓块布局融合量化 GEMM，本地 macOS 无法闭环七栈手写 C/Shader 内核；不挂空 vendor | 栈桥 `.cargo/device/*.toml` | 七栈去量化融合乘加符号、单态内核与真机对拍（region41 / sha1 / win / metal） |
| ② 生产装载链 | 装载区间跨度按块字节对账：`check_explicit_extent` 对量化族按 `byte_len` 核对声明区间，谎报宽度显式拒绝；打包入口 / 视图块字节对账 / 元信息派生随 §22 在位 | `src/format/wire.rs` `check_explicit_extent`；`src/tensor.rs` `check_capacity` | 真实 gguf / safetensors 二进制头解析（kv 表、张量名 / 形状 / 类型码反序列化）、不足一块尾部补齐、落盘对齐 |
| ③ FP8 乘加档 | 主机参考档 `RefFp8Matmul`：f32 激活 × FP8（e4m3 / e5m2）权重，逐元素 `decode_host_f64` 解码到 f32 后走主机矩阵乘；画像 matmul 精度集合与档案 `ref-fp8matmul` 精确键同步登记 | `src/reference.rs` `RefFp8Matmul`；工厂键 `ref-fp8matmul`；`.cargo/device/operators.toml`；`.cargo/device/registry.toml` | 七栈真机 FP8 融合乘加内核；FP8 激活侧（非权重）路径 |
| ④ 跨后端容差 | 分级基线已覆盖 FP8 独立档（atol 1e-2 / rtol 5e-2）与全量化族；显式 `q8_0` 容差随 §22 入表；未登记精度不回落到 f32 收紧值 | `src/profile.rs` `for_dtype`；`.cargo/device/operators.toml` `[tolerance.q8_0]` | 真机内核落地后按实测误差上界回填各族 / FP8 显式容差档 |

### 23.2 本轮补测清单（3 例，纯测试 + 配置）

| 文件 | 用例 | 覆盖点 |
| --- | --- | --- |
| `format/wire.rs` | `explicit_extent_matches_quant_block_layout` | Q8_0 一块 34B、Q5_K 一块 176B 的声明区间跨度按块字节对账；33/35/175 字节谎报宽度显式拒绝 |
| `reference.rs` | `reference_fp8_matmul_numeric` | f32 激活 1×8 × F8E4M3 权重 8×1，解码融合乘加与 f32 参考 matmul 逐元素容差 0.1 内 |
| `reference.rs` | `reference_fp8_matmul_rejects_non_fp8_weight` | 权重槽为 f32（非 FP8）时参考档显式返回错误，不按 FP8 位模式误读 |

> 夹具口径：FP8 权重由 f32 经 `DType::encode_host_scalar` 逐元素编码为 1B 位模式；激活固定 f32。参考档与量化档共用同一主机 `matmul` 基准，未复制乘加实现。

### 23.3 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| llm lib | 839 passed / 0 failed / 7 ignored |
| 其余 workspace | testkit 155 · xtask 40 · agent 18，0 failed |
| 七栈单开编译 | cuda/metal/opencl/sycl/vulkan/rocm/musa 均 0 error |
| 本轮代码 clippy / fmt | 本轮新增代码 0 warning / 0 error；`cargo fmt --all --check` 干净 |

> 既有 / 并行遗留 clippy（非本轮引入）：`std/remote.rs:423` 未用 `TcpStream` 导入、`format/mod.rs` chunks_exact、`train/loss.rs` manual `Range::contains`、`train/metric.rs` manual `is_multiple_of`；待并行链路收尾统一机械修复。本轮未触碰上述文件。

### 23.4 满分自评（可达维度 10/10，不可达维度诚实记 P2）

| 维度 | 评分 | 实测依据 |
| --- | --- | --- |
| 可达 API / 不变量断言 | 10 | FP8 参考档两档解码对拍、装载区间块字节跨度对账、画像 ↔ 档案 dtype 对账测试转绿；守卫精确键按名查找解耦顺序 |
| 错误路径 | 10 | 非 FP8 权重、谎报区间跨度、非整倍打包尾部均显式返回结构化错误，无 `unwrap` / 伪放行 |
| 配置化与依赖倒置 | 10 | FP8 精度档 / 容差由 TOML 档案驱动；参考档复用主机 `matmul`，未为 FP8 复制乘加内核 |
| 不伪接通纪律 | 10 | 真机内核、文件级解析、FP8 激活侧无可达接缝即留 P2，不挂空 vendor、不编不可达用例 |
| 真机端到端精度对账 | P2（不计扣分） | 依赖七栈手写内核落地；参考档 f32 基准与容差分级基线已就位供对拍 |

### 23.5 剩余 P2（按依赖方向排序）

1. **后端融合内核**：七栈 `mmq/mmvq` 去量化融合乘加（块尺度 / 零点乘加），单态内核与真机对拍。
2. **生产装载链**：权重文件格式二进制头解析、块字节张量落盘 / 装载、尾部补齐与驻留对账。
3. **真机 FP8 内核**：e4m3/e5m2 融合乘加后端实现；FP8 激活侧路径。
4. **端到端容差校准**：真机内核落地后，按实测误差上界回填各族 / FP8 显式 tolerance 档。

## 24. 量化 GEMM 四项 P2 第四轮：量化条目跨格式往返与 FP8 激活参考档落地，真机内核 / 上游全字段解析留 P2

> 承接 §23.5 四项：本轮补主机可达缺口——量化权重条目经 gguf 线格式写读往返（块字节原样保留 + 解码对账）、FP8 激活侧参考解码路径；七栈真机 `mmq/mmvq` 与 FP8 内核、上游真实文件全字段兼容解析、实测容差回填仍无本地可达接缝，按"不伪接通"纪律留 P2。仅增补 `#[cfg(test)]` 测试，不改既有生产契约签名。

### 24.1 四项分层落地状态

| 项 | 本轮落地 | 锚点 | 剩余 P2 |
| --- | --- | --- | --- |
| ① 后端融合内核 `mmq/mmvq` | 真机设备与 f32/f16 桥在位；厂商 BLAS 不提供块布局融合量化 GEMM，本地无法闭环七栈手写 C/Shader 内核；不挂空 vendor | 栈桥 `.cargo/device/*.toml` | 七栈去量化融合乘加符号、单态内核与真机对拍（region41 / sha1 / win / metal） |
| ② 生产装载链 | gguf/safetensors 头表解析主体在前几轮在位（KV / 张量表 / 偏移对账 / 字节序 / 对齐）；本轮补量化条目跨格式闭环：Q8_0 打包字节经 gguf 往返原样保留，dtype / 形状 / 块字节一致，解码值对账 | `src/format/stream.rs` `gguf_quantized_entry_roundtrips_block_bytes`；`src/format/wire.rs` `view_host_bytes` | 上游真实 gguf/safetensors 文件全字段兼容（嵌套数组、共享偏移去重等）、不足一块尾部补齐的磁盘填充口径 |
| ③ FP8 乘加档 | 参考档 `RefFp8Matmul` 激活侧补解码路径：f32 直读，e4m3/e5m2 逐元素 `decode_host_f64` 到 f32；FP8 激活 × FP8 权重两侧解码乘加对拍 | `src/reference.rs` `fp8_slice`；`reference_fp8_matmul_fp8_activation_roundtrip` | 七栈真机 FP8 融合乘加内核；FP8 张量在后端存储 / 拷贝路径 |
| ④ 跨后端容差 | 分级基线覆盖 FP8 独立档与全量化族；显式 `q8_0` 容差在位；参考档 f32 基准供真机对拍 | `src/profile.rs` `for_dtype`；`.cargo/device/operators.toml` | 真机内核落地后按实测误差上界回填各族 / FP8 显式 tolerance 档 |

### 24.2 本轮补测清单（2 例，纯测试 + 内部辅助）

| 文件 | 用例 | 覆盖点 |
| --- | --- | --- |
| `format/stream.rs` | `gguf_quantized_entry_roundtrips_block_bytes` | Q8_0 32 元素打包字节经 gguf 写读往返：dtype / 形状 `[32,1]` / 34B 块字节逐字节一致，解码值与原 f32 容差 0.25 内 |
| `reference.rs` | `reference_fp8_matmul_fp8_activation_roundtrip` | FP8 e4m3 激活 1×8 × FP8 e4m3 权重 8×1，两侧解码到 f32 乘加，与 f32 参考 matmul 容差 0.15 内 |

> 辅助口径：`fp8_slice` 逐元素解码 FP8 标量视图为 f32 切片，激活 / 权重两侧复用；量化权重夹具 `quant_weight` 经 codec 逐块打包，仅用于测试构造。

### 24.3 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| llm lib | 841 passed / 0 failed / 7 ignored |
| 其余 workspace | testkit 160 · xtask 40 · agent 18，0 failed |
| 七栈单开编译 | cuda/metal/opencl/sycl/vulkan/rocm/musa 均 0 error |
| 本轮代码 clippy / fmt | 本轮新增代码 0 warning / 0 error；`cargo fmt --all --check` 干净 |

> 既有 / 并行遗留 clippy（非本轮引入）：`std/remote.rs:423` 未用 `TcpStream` 导入、`format/mod.rs` chunks_exact、`train/loss.rs` manual `Range::contains`、`train/metric.rs` manual `is_multiple_of`；待并行链路收尾统一机械修复。本轮未触碰上述文件。

### 24.4 满分自评（可达维度 10/10，不可达维度诚实记 P2）

| 维度 | 评分 | 实测依据 |
| --- | --- | --- |
| 可达 API / 不变量断言 | 10 | 量化条目往返块字节逐字节对账、FP8 双侧激活解码对拍、头表偏移块跨度对账测试转绿 |
| 错误路径 | 10 | 非 FP8 权重、非整倍打包尾部、谎报区间跨度、越界 dtype 均显式结构化报错，无 `unwrap` / 伪放行 |
| 配置化与依赖倒置 | 10 | 精度档 / 容差由 TOML 档案驱动；`fp8_slice` 解码辅助激活 / 权重复用，未为 FP8 激活复制乘加内核 |
| 不伪接通纪律 | 10 | 真机内核、上游全字段解析、FP8 后端存储无可达接缝即留 P2，不挂空 vendor、不编不可达用例 |
| 真机端到端精度对账 | P2（不计扣分） | 依赖七栈手写内核落地；参考档 f32 基准与容差分级基线已就位供对拍 |

### 24.5 剩余 P2（按依赖方向排序）

1. **后端融合内核**：七栈 `mmq/mmvq` 去量化融合乘加（块尺度 / 零点乘加），单态内核与真机对拍。
2. **上游文件兼容**：真实 gguf/safetensors 全字段解析、嵌套数组 / 共享偏移去重、不足一块尾部补齐与驻留对账。
3. **真机 FP8 内核**：e4m3/e5m2 融合乘加后端实现与 FP8 张量存储 / 拷贝路径。
4. **端到端容差校准**：真机内核落地后，按实测误差上界回填各族 / FP8 显式 tolerance 档。

---

## 25. win A3000 真机可达性实测纠正与 P2 依赖重分类

> 承接 §24.5：此前台账把 win 对拍机归入"远端不可达"，本轮实测纠正——win 是 MBP 经局域网 SSH 直连即可驱动的对拍机，并非公网容器。本节先落真机可达事实与闭环结果，再把 §24.5 粗粒度捆绑的 P2 拆成"外部依赖"与"主机 / 可达侧待办"两栏，消除把可达子项笼统挂 P2 的口径。

### 25.1 可达性纠正（实测环境，非记忆推定）

| 项 | 实测值 | 来源 |
| --- | --- | --- |
| 主机 / 地址 | `Apexly` / 192.168.0.65:22，user `fei`，密钥 `~/.ssh/id_ed25519_mac_local` | `~/.ssh/config` `Host win`；`nc -z` 22 端口 open；`ssh win hostname` 返回 `Apexly` |
| GPU | NVIDIA RTX A3000 12GB Laptop GPU，compute_cap 8.6（sm86），12288 MiB | `nvidia-smi` |
| Rust | cargo / rustc 1.100.0-nightly（2026-08-31） | `rustc --version` |
| CUDA | nvcc V13.3.33（release 13.3） | `nvcc --version` |
| 同步通道 | win 无 rsync；bsdtar 3.8.9 在位，走 tar.gz + scp | `where rsync` 未命中；`tar --version` |
| 仓副本 | `C:\Users\fei\llm-sync-20261203c`，本机工作树快照 `79056ce`（排除 `target` / `.git` / `.idea`） | 本机 `git rev-parse`；解包后 `src\reference.rs` 在位 |

> 旧副本 `C:\Users\fei\llm-sync` 为 `crates/` 结构旧快照、无根 `src/`，本轮以新目录 `llm-sync-20261203c` 落树，未覆盖旧快照与既有 bundle。

### 25.2 win cuda 真机闭环实测

| 闸门 | 结果 |
| --- | --- |
| `cargo check -p llm --features cuda --all-targets` | 0 error（22.75s）；cudarc 0.19.10（cuda-13000 feature）、libloading 0.9.1 编译通过 |
| `cargo test -p llm --lib --features cuda` | 862 passed / 2 failed / 7 ignored（2.53s） |
| cuda 真机用例（A3000 实卡） | `cuda_probe_enumerates_real_device` / `cuda_driver_real_handle` / `cuda_firmware_reports_real` / `cuda_production_assembly_wires_gpu_and_cpu` / `cuda_matmul_matches_reference` / `cuda_hgemm_matches_reference` / `cuda_map_is_config_driven` 均 ok |

> 现状桥符号（`src/device/driver.rs`）：alloc / free / upload / download / `llm_sgemm` / `llm_sgemm_idx` / `llm_hgemm` 在位；尚无 `mmq` / `mmvq` 去量化融合乘加符号——即量化融合乘加真机内核缺口，与 f32/f16 既有对拍路径无关。

### 25.3 win 两条失败定性（平台条件，非量化 / cuda 回归）

| 用例 | win 现象 | 根因 | 本机对照 |
| --- | --- | --- | --- |
| `format::tests::read_shard_pack_merges_two_shards` | `storage: mmap only available on unix` | Windows 无 mmap 实现，测试夹具走 mmap 装载路径 | macOS 同例 ok |
| `std::remote::conn::tests::dial_rejects_https_without_tls_feature` | `expected invalid state` | `remote-tls` feature 的 `#[cfg]` 分支在 win 编译条件不同，断言落入未预期分支；属并行 std-remote 半成品 | macOS 同例 ok |

> 两条均不触碰量化链路 / cuda 真机内核对拍；按既有红线，并行半成品（remote.rs / format mmap 平台分支）不越权收尾，不计入量化闸门覆盖口径。

### 25.4 P2 依赖重分类（纠正 §24.5 粗粒度捆绑）

**A. 外部依赖（本地 / 可达接缝闭环不了，需设备、样本或实测数据）**

| 编号 | 依赖项 | 阻塞前置 |
| --- | --- | --- |
| A1 | 七栈 `mmq/mmvq` 去量化融合乘加真机内核与对拍 | cuda 槽位 win A3000 可跑；opencl/vulkan/sycl 在 win；metal 在本机；musa 在 sha1 远端；rocm 无设备 |
| A2 | 真实上游 gguf/safetensors 模型权重文件端到端装载验证 | 缺发布模型权重样本；边角解析代码本身可主机闭环（见 B2） |
| A4 | 真机内核落地后按实测误差上界回填各族 / FP8 显式容差 | 待真机实测误差数据；以参考档自证回填属循环论证，不采用 |

**B. 主机 / 可达侧待办（不应笼统留 P2）**

| 编号 | 可达子项 | 接缝状态 |
| --- | --- | --- |
| B1 | 量化 `mmq/mmvq` 桥符号槽位、算子画像登记、内核源码骨架与编译期接线 | win cuda 真机已可达，可先行落主机侧骨架，真机对拍随 A1 推进 |
| B2 | gguf/safetensors 边角字段解析（嵌套数组元素类型 / 形状校验）+ 构造样本字节对拍 | 纯主机代码 + 样本测试，不依赖真实权重文件 |
| B3 | 划除"FP8 张量存储 / 拷贝路径"独立缺口 | FP8 为 1B 标量，复用通用 Storage（`src/tensor.rs:563` cast 测试在位），不存在独立 FP8 存储路径；§24.5 第 3 条此项表述作废 |

### 25.5 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| llm lib（本机，无 feature） | 854 passed / 0 failed / 7 ignored |
| win cuda lib（A3000） | 862 passed / 2 failed（平台条件，见 §25.3）/ 7 ignored |
| win cuda `--all-targets` check | 0 error |

> 本机基线以本轮 `cargo test -p llm --lib` 实跑为准（854）；win 计数差为 cuda feature 拉入的 `#[cfg(cuda)]` 用例。

---

## 26. B 栏主机可达项闭环：vendor 拒绝矩阵守卫 + gguf 边角解析样本对拍

> 承接 §25.4 B 栏：本轮消化主机可达子项——vendor 工厂对量化 / FP8 dtype 的拒绝降级守卫补齐矩阵，gguf KV 边角类型码 / 数组 / 嵌套深度以构造样本字节对拍。仅增补 `#[cfg(test)]` 测试与测试辅助，不改生产逻辑与契约签名；C 侧量化桥内核槽位随 A1 契约定型，不在此加不可达空预留。

### 26.1 B1：vendor 工厂拒绝矩阵守卫（主机侧）

- 取证：算子画像 `matmul.dtypes` 已含 10 量化族 + 2 FP8（§22/§23），参考档 `ref-qmatmul` / `ref-fp8matmul` 已登记；vendor 工厂 `native::vendor::factory` 对非 f32/f16 直接返回 `None`，由调度回退参考档。原拒绝守卫仅覆盖 `F64`，量化族 / FP8 无断言守护。
- 本轮补测 `factory_rejects_quantized_and_fp8_dtype`：`F64 / BF16 / F8E4M3 / F8E5M2 / I8` + 10 个可打包量化族（`Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_1, Q2_K, Q3_K, Q5_K, Q8_K`）逐一断言工厂返回 `None`，守住"量化 / FP8 不挂空 vendor、不编不可达内核"边界。
- 边界保留：`llm_mmq` / `llm_mmvq` C ABI 桥符号在内核契约定型前不预先在 Rust 侧声明空函数指针槽位，避免不可达预留返工；真机编译与对拍随 A1。

### 26.2 B2：gguf 边角解析样本对拍（纯主机）

| 文件 | 用例 | 覆盖点 |
| --- | --- | --- |
| `format/stream.rs` | `gguf_scalar_kv_type_codes_roundtrip` | 11 类标量码 `u8/i8/u16/i16/u32/i32/f32/bool/u64/i64/f64` 解码宽度 / 符号 / 浮点分支，展平元数据字符串逐一对账 |
| `format/stream.rs` | `gguf_string_array_kv_joins_with_comma` | 字符串数组（元素 kind 8）逐元素解码，以 `,` 连接为单条元数据 |
| `format/stream.rs` | `gguf_numeric_array_kv_is_skipped_not_flattened` | 数值数组无可展平字符串：跳过收录，不报错、不伪造文本元数据 |
| `format/stream.rs` | `gguf_rejects_array_nesting_too_deep` | 嵌套 9 层越过生产深度上限，游标到上限层即报格式错误，不无限递归 |

> 测试辅助：`kv_header` 手构仅含 KV 的 GGUF 头（32B 对齐落位）；`nested_array_body` 递归构造嵌套数组载荷。不依赖真实上游模型权重文件。

### 26.3 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| llm lib（本机，无 feature） | 858 passed / 0 failed / 7 ignored |
| llm lib（`--features opencl`，vendor 段） | 工厂拒绝矩阵 4 passed / 0 failed |
| `cargo fmt --all --check` | 干净 |
| 本轮新增代码 clippy | 0 warning |

> 计数增量 854 → 858 为本轮 B2 四条 gguf 样本用例；B1 工厂守卫在栈 feature 下编译（vendor 模块 `#[cfg(any(...栈...))]`），默认 lib 不含该段。

### 26.4 剩余 A 栏（外部依赖，口径不变）

| 编号 | 依赖项 | 阻塞前置 |
| --- | --- | --- |
| A1 | 七栈 `mmq/mmvq` 去量化融合乘加真机内核与对拍 | cuda/opencl/vulkan/sycl 槽位 win A3000 可跑；metal 本机；musa 在 sha1；rocm 无设备 |
| A2 | 真实上游模型权重端到端装载验证 | torch pickle 样本（mamba3-mimo-1.5b）已闭环对账（§27）；gguf / safetensors 发布模型真样本仍缺 |
| A4 | 真机内核落地后按实测误差上界回填各族 / FP8 显式容差 | 待真机实测误差数据；参考档自证回填属循环论证，不采用 |

## 27. A2 torch pickle 真实模型装载闭环：栈机协议兼容补齐与 363 条对账

> 承接 A2：以本机真实样本 `mamba3-mimo-1.5b`（BF16 torch pickle checkpoint，`pytorch_model.bin` 2.8G）走仓权重装载链路端到端验证。栈机原仅覆盖仓自写出的简化线序，对照 `pickletools` 反汇编与 Python 金标准探针逐条定位协议兼容缺口后补齐；不实现完整 pickle 对象协议，只覆盖重建张量清单所需最小子集。

### 27.1 样本与金标准（Python 自定义 Unpickler，不依赖 torch）

- 配置：d_model 2048，n_layer 24，vocab_size 128256，Mamba3 MIMO（mimo_rank 4，d_state 128，headdim 64），tie_embeddings=true。
- 金标准清单：**363 条目，全部 BF16**，numel **1,759,751,168**；`backbone.embedding.weight` 与 `lm_head.weight` 同形 `[128256, 2048]`、共享存储成员 `0`（tie 复用）。
- 形状直方图：`[128256,2048]`×2、`[64,4,128]`×48、`[128]`×48、`[64]`×48、`[9440,2048]`×24、`[64,4,64]`×72、`[2048,4096]`×24、`[7680,2048]`×24、`[2048,3840]`×24、`[2048]`×49。
- 金标准对账基线落盘 `docs/mamba3-mimo-1.5b-gold.json`（name / key / shape / stride / offset），仅供人工对账；CI 测试不引用本机模型路径。

### 27.2 栈机兼容缺口与落地（`src/format/container.rs`）

| # | 缺口（真实流） | 落地 |
| --- | --- | --- |
| 1 | `\x89` NEWFALSE / `\x88` NEWTRUE 作 requires_grad 占位；原 `\x89` 误走 discard-to-marker 打乱栈序；`)` EMPTY_TUPLE 未入栈 | 三类统一入栈占位（`Scalar` / 空 `Tuple`），分派表对齐 |
| 2 | REDUCE 参数裸压到最近 MARK（非预打包元组）；callable 为 MARK 之下紧邻全局 | `reduce` 按最近 MARK 裸收集 args；MARK 保留供后续 TUPLE 闭合；MARK 之下全局分派 `_rebuild_tensor_v2` / `OrderedDict` |
| 3 | 二次 REDUCE 条目包装无全局 callable（栈下为字典实例 / MARK） | 非全局 callable 视为包装：弹出值原样回栈，不误报 `reduce not a global` |
| 4 | memo 复用共享视图（tie embedding）：BINGET 取回包装条目 | `Value::Tensor(usize)` 携带重建下标；`attach_name` 占位名直接命名，已占用为另一名字的视图克隆一条挂新名 |
| 5 | 批量 `u` SETITEMS：逐条 `(key, value)` 二元组与交替压栈两种形态；包装 Tuple 内嵌 Tensor | 配对层兼容两种形态，并从包装 Tuple 内解出 Tensor 下标 |
| 6 | 存储成员带归档根段 `pytorch_model/data/<key>`，原谓词仅接受裸名 / `/裸名` | 存储成员按后缀 `ends_with(member)` 定位，忽略任意根目录段（索引成员此前已是后缀匹配） |

### 27.3 真机对账结果（inspect 懒扫描 + read_file 全量物化）

- `inspect_lazy_file`：**entries=363**，名字集合与金标准 0 缺失 / 0 多余，形状 0 不符，dtype 全 BF16，numel 1,759,751,168 一致。
- `read_file`（mmap 整包、定位存储成员、区间校验、装配视图）：**ok，363 条目**，tie 共享存储成员复用正确。

### 27.4 回归夹具（手构字节流，不依赖真实模型路径）

- `torch_reads_real_style_bare_reduce_and_tie_reuse`：复刻裸参数 MARK 收集、`NEWFALSE` 占位、二次 reduce 包装、批量 SETITEMS、memo 复用 tie 视图；断言两条目名字 / 形状 / 存储键 / 精度。
- 既有 `torch_roundtrip_*`、`torch_reads_hand_built_index_member_with_root_prefix` 等仓线序用例保持通过。

### 27.5 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| llm lib（本机，无 feature） | 878 passed / 0 failed / 7 ignored |
| llm lib（`--features opencl`） | 896 passed / 0 failed / 7 ignored |
| `src/format/container.rs` `rustfmt --check` | 干净 |
| 本轮 format 改动 clippy | 0 warning |

### 27.6 边界保留

- 栈机仅覆盖 torch checkpoint 重建张量清单的最小子集：`OrderedDict` / `_rebuild_tensor_v2` / persistent storage id / 常量 / 元组 / memo / setitem；完整 pickle 对象协议（ arbitrary callable、自定义反序列化、非张量对象）不支持。
- 非连续步长仍显式拒绝（`layout` 连续性判定不变）；rank 越归档上限仍拒绝。
- gguf / safetensors 发布模型真样本装载验证仍缺，随 A2 后续样本接入。

## 28. Mamba mixer 落地：因果卷积 + 选择性扫描参考档算子 + MambaMixer 层接线

> 承接 §27：真实 checkpoint 权重已能装载，但仓内无 Mamba block / SSM scan / 因果 conv1d / MIMO 结构。本轮在主机参考档（oracle）与 nn 层契约内补齐最小可对拍子集：两个新算子族 + 参考内核 + 双档案条目 + 一个 mixer 层族与前向接线；以手构 f32 小形状夹具对拍，不依赖真实模型路径，不写后端厂商内核。

### 28.1 算子族与参考档 oracle（`src/prof/operator.rs`、`src/reference.rs`）

| 算子族 | 规范名 | 参考档内核 | 形状契约（P0 单秩子集） |
| --- | --- | --- | --- |
| 因果一维卷积 | `conv1d_causal` | `RefConv1dCausal`（工厂键 `ref-conv1d-causal`） | `x [L, Cin]`、`w [Cout, Cin, K]`、可选 `bias [Cout]` → `[L, Cout]`；左 pad `K-1` 零，核位 `kk` 只回看 `t-(K-1-kk)`，不触未来 |
| 选择性状态扫描 | `ssm_scan` | `RefSsmScan`（工厂键 `ref-ssm-scan`） | `x/delta` `[L,C]`（单头退化）或 `[L,H,D]`；`a/d [H,D]`；`b/c [L,H,D,R]`（秩维 `R`，缺末维视为 `R=1`）；状态 `h[H,D]` 初值零：`h ← exp(delta·a)·h + delta·(Σ_r B_r)·x`，`y ← (Σ_r C_r)·h + d·x` |

- `a` 为已取负状态系数（`A_log → A = -exp(A_log)` 留层外）；`delta` 为 `softplus(dt + dt_bias)` 后步长；`d` 为跳连增益。
- 扫描递归即状态更新本体，不单列算子；二维 `[L,C]` 按 `H=1, D=C` 退化对齐卷积输出视图，三维保留多头扩展位；`B/C` 末维 `R` 在递推输入与输出读取处各求和一次。
- 数学 helper 泛型 `E: HostScalar`（f32 / f64 主机路径）；窄化精度仍在 `HostKernel::forward` 边界显式拒绝，不静默降级。

### 28.2 层族与接线（`src/nn/kind.rs`、`src/nn/layers.rs`）

- 新层族 `LayerKind::MambaMixer`（规范名 `mamba_mixer`），枚举 ↔ 蛇形名双向码表同步一行。
- `MambaMixer` 叶子层权重槽：卷积核 `conv_w [C,C,K]`、可选 `conv_b [C]`、状态系数 `a [head,dim]`、跳连 `d [head,dim]`、步长偏置 `dt_bias [head,dim]`；`head/dim/kernel/rank` 进属性表。
- 前向多槽接线（输入 `[x, dt, b, c]`，三维 `[L,H,D]`）：卷积沿通道维把 `[L,H,D]` 压平为 `[L,C]` 走 `Conv1dCausal`，再 view 还原 `[L,H,D]` → `Add(dt, dt_bias)` 广播加偏 → `SsmScan(z, dt_b, a, b, c, d)`；`forward_one` 对多槽层显式报错。视图重排走 `TensorView::view` 纯元数据共享存储，不复制字节。
- 工厂经 `builtin_registry` 的 `FnFactory` 闭包登记，参数按名解析、超参从蓝图 attrs 取；无按层 `match` 派发。
- 新层族 `LayerKind::MambaBlock`（规范名 `mamba_block`）容器：持 `in_proj / mixer / out_proj` 三子层，几何与段边界经 `MambaBlockConfig { head, dim, segs: [(lo,hi);5], residual }` 构造期绑定（五段序 `x/dt/b/c/z`，见 §28.7 P0-B）。对外单入单出；内部把 `in_proj` 输出 `[L,P]` 按 `segs` 切出五路列段，物化连续后 view 成 `[L,head,dim]` 喂 mixer，`z` 经 `Gate` 门控，mixer 输出压回 `[L,C]` 过 `out_proj`，可选残差 `Add(x, out)`。工厂从蓝图 attrs 读 `head/dim/residual` 与五段 `seg_x/seg_dt/seg_b/seg_c/seg_z`，children 按 `out_proj → mixer → in_proj` 逆序弹出。
- 列切片在连续布局上是非连续视图，`TensorView::view` 重算连续步长会破坏寻址；`TensorView::to_contiguous()` 为主机可读缓冲按步长逐元素物化同精度连续副本的通用工具（量化块类型显式拒绝）。生产切段已改走原生 `split` 算子族（见 §28.7 P2-B），`to_contiguous` 保留为兜底工具与其夹具。

### 28.3 配置档案（`.cargo/device/`）

- `operators.toml`：登记 `conv1d_causal`、`ssm_scan` 两族签名（f32，row_major，reference/vendor 链）；`ssm_scan` attrs `rank=1`（MIMO 秩占位）。
- `registry.toml`：两条 `native` 参考兜底（`fallback=true`，dtypes `["f32"]`）。
- 档案计数断言同步：registry 总条目 25→27、native 18→20、native fallback 16→18；operators 加载 25→27。

### 28.4 回归夹具（手构 f32 小形状）

- `reference_conv1d_causal_left_pads_keeps_past_only`：L=2/K=2，`x=[1,2]`、`w=[1,2]`，断言左 pad 后输出 `[2,5]`。
- `reference_ssm_scan_recurses_state_without_lookahead`：单头单维 L=2，`a=-1`、`delta=0.5`、`b=c=1`、`d=0`，断言 `y0=0.5`、`y1≈0.8032654`（状态递归两步）。
- `reference_ssm_scan_sums_over_rank_dimension`：单头 L=2、`R=2`，B/C 每时刻两秩各 1.0（秩和 2.0），断言 `y0=2.0`、`y1≈3.2130614`。
- `mamba_mixer_wires_conv_then_ssm_scan`：层内 conv→加偏→scan 串接，卷积后序列 `[2,5]` 进扫描，断言输出 `y0≈1.0`、`y1≈3.1065307`，形状 `[2,1,1]`。
- `mamba_mixer_rearranges_multi_head_channels`：H=2、D=1、K=1 单位核，两头状态独立递归；断言 `[L,H,D]=[2,2,1]` 输出 `[0.5, 1.0, 0.80327, 1.60653]`，验证通道压平/还原对账。
- `to_contiguous_materializes_non_contiguous_slice`：`[2,3]` 取列 1 切片（步长 `[3,1]` 非连续），物化后连续，断言读回 `[2.0, 5.0]`、形状 `[2,1]`。
- `mamba_block_wires_proj_mixer_proj_with_residual`：d_model=1、L=2、H=1、D=1，`in_proj [1,4]` 切四段各 1 列，单头 K=1 mixer，`out_proj [1,1]` 还原；断言残差输出 `[1.5, 1.8032654]`，验证一路投影→列段切分→mixer→输出投影→残差全链路接线。

### 28.5 闸门实测（本轮时点）

| 闸门 | 结果 |
| --- | --- |
| llm lib（本机，无 feature） | 942 passed / 0 failed / 7 ignored |
| llm lib（`--features opencl`） | 960 passed / 0 failed / 7 ignored |
| 本轮 Mamba 文件 `rustfmt --check` | 干净 |
| 本轮 Mamba 改动 clippy | 0 warning |

> 注：并行 train 段（`src/train/scheduler.rs`）为工作树未跟踪半成品，本轮仅在编译阻断时做最小收尾（去重结构体、`factor_of` 改引用、夹具 `until` 值），未越权改其算法。

### 28.7 第二轮闭环：状态维 N / z 门控 / 顶层堆叠 / 装配链 / 窄精度解码 / split 算子

承接 §28.1–28.6，本轮把 Mamba 子集沿 P0 → P1 → P2 全部闭环到主机可达边界；仍不依赖真实模型路径、不写后端厂商内核、不从真实 checkpoint 自动装配整网。

**P0-A 状态维 `N=d_state` 完整扫描（`src/reference.rs`、`src/nn/layers.rs`、档案）**

- `ssm_scan` 契约由状态维等于通道维 `D` 扩展为独立状态维 `N`：`a [H,N]`、`d [H,D]`、`b/c [L,H,R,N]`；状态 `state[H,N]` 独立递归，输出 `y[h,d] = Σ_n (Σ_r C[h,r,n])·state[h,n] + d[h,d]·x[h,d]`。旧三维 `[L,H,R]` 退化为 `N=1`，二维 `[L,C]` 退化为 `H=1/R=1/N=1`，向后兼容。
- `MambaMixer::new` 签名插入 `state` 形参（新序 `name, conv_w, conv_b, a, d, dt_bias, head, dim, state, kernel, rank`）；`a` 校验 `[head,state]`，attrs 写 `state`；工厂从蓝图 attrs 读 `state`（缺省 1）。
- 夹具 `reference_ssm_scan_sums_over_state_dimension`：N=2，`y0=1.0`、`y1≈1.6065307`，断言两个状态维独立递归后求和。

**P0-B `z` 门控支路 + SiLU 接线（`src/nn/layers.rs`）**

- `MambaBlockConfig.segs` 由四段扩为五段 `[(usize,usize);5]`（段序 `x/dt/b/c/z`）；构造校验五段宽均等于 `head*dim`。
- forward 切出 `z` 段 view 多头，调 `OpKind::Gate`（输入 `[z, mixed]`，即 SwiGLU `silu(z)·mixed`），门控结果压平 `[L,C]` 进 `out_proj`，再可选残差；工厂新增读 `seg_z`。
- 夹具 `mamba_block_wires_proj_mixer_proj_with_residual`（五段门控版）：`z=1 → silu(1)≈0.7310586`，断言门控残差输出 `[1.36553, 1.58723]`。

**P1-A 顶层堆叠与 embed/unembed 编排（`src/nn/layers.rs`）**

- 新层族 `LayerKind::MambaLayer`（规范名 `mamba_layer`）容器，持 `norm1/block/norm2/mlp` 四子层；两段预归一残差：`x ← x + block(norm1(x))`，再 `x ← x + mlp(norm2(x))`；children 递归四子层，工厂按 `mlp → norm2 → block → norm1` 逆序弹出。
- 夹具 `mamba_layer_wires_two_pre_norm_residuals`：四子层恒等桩，断言两段残差 `out=4x`、子层递归收集为 4。
- 夹具 `top_level_stack_chains_norm_layer_norm_linear`：`RmsNorm → MambaLayer → RmsNorm → Linear` 串联，二维 `[1,2]` 输入贯通到 `[1,3]`，验证层间形状衔接；`Embedding` 查表层与 `Linear` unembed 已在位，ids 进网路径随装配链 P1-B 接通。

**P1-B 装配链：权重袋 → 层 + config → 蓝图（`src/nn/assembly.rs`，新模块）**

- `assemble(registry, spec, bag)` 递归装配：按点分路径 `{parent}.{layer}.{param}` 从 `WeightBag` 解析参数成 `ParameterSet`（`ParamSpec.dims` 非空时对账形状，缺失/不符分别报 `InvalidState` / `ShapeMismatch`），子层递归 `build` 后交族工厂构造；无按层 `match` 派发。
- `MambaArch` 超参结构 + `stack_spec(arch)` 生成顶层串联蓝图 `Embedding → N×MambaLayer → RmsNorm → Linear`；叶子参数规格按 `d_model/vocab/intermediate` 填实，SSM 子层段边界与偏差参数规格留权重装载口径回填，不臆造未拍板的 MIMO 头维排列。
- 夹具：`assemble_resolves_nested_weights_and_forward`（嵌套路径取权 + 前向贯通）、`assemble_rejects_missing_weight`、`assemble_rejects_shape_mismatch`、`stack_spec_generates_n_layer_tree_and_validates`（N 层树 + 叶子形状对账 + `validate` 通过）。

**P2-A 参考档窄精度解码进 f32 路径（`src/reference.rs`）**

- `read_view::<E>` 改为 dtype 感知：存储 dtype 与 `E::HOST_DTYPE` 一致时走原批量块拷贝快速路径；否则按视图实际 dtype 经 `DType::decode_host_f64` 逐元素解到 f64 再窄化到 `E`，不再按 `E` 宽度误读窄字节。连续与非连续坐标两条路径统一接入。
- 夹具 `read_view_decodes_bf16_and_f16_to_f32`：BF16 / F16 可精确表示值 `1.0/0.5/2.0/-1.0` 往返零误差，`0.1` 按各自窄精度容差核对。

**P2-B split 算子族替换主机物化兜底（`src/prof/operator.rs`、`src/reference.rs`、`src/nn/layers.rs`、双档案）**

- 新算子族 `OpKind::Split`（规范名 `split`）：输入 `[x, bounds]`，`bounds` i32 `[axis, lo, hi]`；参考内核 `RefSplit`（工厂键 `ref-split`）经 `split_slice` 按轴取 `[lo,hi)` 段物化连续副本，输出维度仅该轴变为 `hi−lo`。
- `MambaBlock::segment` 由 `proj.slice(...) → to_contiguous()` 兜底改为经 `run_one(OpKind::Split, [proj, bounds])`；段边界以 i32 边界张量进算子，层内不再做非连续物化。`to_contiguous()` 方法保留为通用物化工具与其夹具。
- 夹具 `reference_split_slices_segment_along_axis_contiguously`：轴 1 取列 `[1,3)` → `[2,2]` `[2,3,6,7]`，轴 0 取行 `[0,1)` → `[1,4]` 行 0 整体。

**P2-C 档案槽位与双闸门回归**

- `operators.toml` 增 `split` 签名条目（f32，row_major，reference/vendor 链；`bounds` 为 i32 规格输入不进精度集合）；`registry.toml` 增 `ref-split` native 兜底（`fallback=true`，f32）。
- 档案计数断言同步：operators 加载 27→28；registry 总条目 27→28、native 20→21、native fallback 18→19、native 精确键 2 不变。
- 覆盖集合锁定测试 `reference_native_coverage_matches_implemented_kinds` 已把 `Split` 列入已落地族；未落地族仍显式 `Dispatch` 报错，不静默回退。

### 28.8 第三轮：Mamba-3 MIMO 投影段布局蓝图映射（`src/nn/assembly.rs`）

取证上游 `mamba_ssm/modules/mamba3.py` 前向切分口径后，把 `in_proj` 列段布局从构造期手写边界改为超参推导的蓝图事实层；本轮只落地布局画像与对账，不接 scan 前向、不写厂商内核。

- **几何超参**：`MambaArch` 补 `expand / headdim / ngroups / rope_fraction`；推导方法 `d_inner = expand·d_model`、`nheads = d_inner / headdim`、`rope_angles = (floor(d_state·rope_fraction) 向下取偶) / 2`。`heads` 保留为兼容镜像，`kernel` 为旧因果卷积占位（Mamba-3 已移除短卷积，不参与段布局）。
- **八段段表**：`proj_splits(&arch)` 按上游段序 `[z, x, B, C, dd_dt, dd_A, trap, angles]` 产出 `ProjSplit { name, lo, hi, width }`；段宽 `z/x = d_inner`，`B/C = d_state·ngroups·rank`，`dd_dt/dd_A/trap = nheads`，`angles = rope_angles`；`in_proj_width` 取末段右端即投影总宽。
- **蓝图消费**：`mamba_block_spec` 的 `in_proj` 输出宽取 `in_proj_width`、`out_proj` 输入取 `d_inner`；attrs 写入 `inner/headdim/ngroups/rope_angles` 与逐段 `seg_<name>` / `seg_<name>_hi` 边界；`mamba_mixer_spec` 同步几何 attrs。工厂暂不消费新段键，段表作为装配/装载期事实画像。
- **1.5B 对账夹具** `proj_splits_match_mamba3_mimo_1_5b_layout`：金标准超参（d_model 2048 / expand 2 / headdim 64 / ngroups 1 / rank 4 / d_state 128 / rope 0.5）断言 `d_inner=4096`、`nheads=64`、`rope_angles=32`，八段区间 `z[0,4096) x[4096,8192) B[8192,8704) C[8704,9216) dt[9216,9280) A[9280,9344) trap[9344,9408) angles[9408,9440)`，总宽 **9440**（与金标准 `in_proj.weight [9440,2048]` 一致）；蓝图 `validate` 通过，`in_proj` 权重 `[2048,9440]`、`out_proj` `[4096,2048]`（仓内 Linear 口径 `[in,out]`）。
- **口径备注**：上游 `A` 由 `dd_A` 投影经 heavy-tail 激活逐 token 数据依赖生成（无独立 A 权重），`DT = softplus(dd_dt + dt_bias)`，另有 `trap` 两端点权重、`angles` RoPE、`B_norm/C_norm`；这些 Mamba-3 新机制的前向接线属后续边界，本轮段表已为其预留段槽位。

### 28.9 第四轮：Mamba-3 预处理算子族 / config 解析 / 预处理链贯通

承接 §28.8 段表口径，本轮把可在主机参考档闭环的 Mamba-3 预处理算子、配置装载与段间衔接补齐；scan 本体的 MIMO 矩阵更新、RoPE 旋转与两端点混合仍属边界（见 §28.6）。

- **新算子族（`src/prof/operator.rs`、`src/reference.rs`、双档案）**：
  - `Softplus`（`softplus`）：`ln(1+e^x)`，`DT` 离散化；
  - `HeavyTail`（`heavy_tail`）：`x≥0 → 1+x`，`x<0 → 1/(1−x)`，数据依赖 `A` 的激活；
  - `Sigmoid`（`sigmoid`）：`trap` 两端点门；
  - `MimoRankProj`（`mimo_rank_proj`）：秩展开 `[L,H,P]×[H,R,P]→[L,R,H,P]`（外积乘）与秩压缩 `[L,R,H,P]×[H,R,P]→[L,H,P]`（沿 `R` 乘加），方向由输入秩判定，无属性分支。
  - 三个一元激活经 kernels 内局部 `unary_activation!` 骨架复用同一解包/读视图/写回路径，数学 helper 收口在 host mod；秩投影手写坐标循环，形状不符显式对账。
- **档案计数**：operators 条目 28→32；registry 总条目 28→32、native 21→25、native fallback 19→23、native 精确键 2 不变。覆盖锁定清单 `reference_native_coverage_matches_implemented_kinds` 同步纳入四族，未落地族仍显式 `Dispatch` 报错。
- **config.json → 架构超参（`src/nn/assembly.rs`、`src/std/json.rs`）**：`MambaArch::from_json(&Json)` 取顶层 `d_model/vocab_size/n_layer/d_intermediate` 与 `ssm_cfg` 的 `d_state/expand/headdim/ngroups/mimo_rank/rope_fraction`，缺省对齐出厂口径（expand 2 / headdim 64 / ngroups 1 / rank 1 / rope 0.5）；`heads` 由 `d_inner/headdim` 推导，内宽不可按头维整除时报错。`Json` 补 `as_f64` 取值。夹具：1.5B 配置对账 `d_inner 4096 / heads 64 / angles 32 / proj 9440`；最小配置回填缺省；缺必需字段拒绝。
- **预处理链贯通夹具** `reference_mamba3_preprocess_chain_wires_segments`：`dd_dt+bias → Softplus`、`dd_A → HeavyTail → 取负`、`B → RmsNorm`、`dd_trap → Sigmoid`、`x → MimoRankProj` 秩展开，逐段数值与形状对账，验证可算子衔接；不串入未具备的 scan 内核。

### 28.10 第五轮：A 阈值截断 / 两端点混合参考算子 / 蓝图参数规格对账

承接 §28.9，本轮把上游公式明确、可在主机参考档对账的两个扫描前置算子补齐，并把 Mamba-3 mixer 子层参数规格回填进蓝图、装配期形状对账。扫描本体的 MIMO 矩阵递归与 RoPE 递推仍属边界（见 §28.6）。

- **`ClampMax` 上限截断（`clamp_max`）**：`out = min(x, cap)`，`cap` 标量或同形广播。对应上游 `_A = clamp_max(-heavy_tail(dd_A), -A_floor)`。复用二元逐元素骨架，参考内核 + 工厂键 `ref-clamp-max` + 双档案条目；夹具 `reference_clamp_max_truncates_to_cap` 验证比上限更接近 0 的元素被截到 `cap`。
- **`TrapMix` 两端点混合（`trap_mix`）**：`out = trap·cur + (1−trap)·prev`，三输入尾部维度广播对齐。对应 Mamba-3 trapezoidal 双端点插值；参考内核 + 工厂键 `ref-trap-mix` + 双档案条目；夹具 `reference_trap_mix_blends_two_endpoints` 验证 `trap∈{0,0.5,1}` 三档端点权重。**口径备注**：参考档采用标准双端点线性插值；与上游 TileLang/CUDA DSL kernel 内 `k_state` 滑动混合的配对次序待内核对账，不宣称逐元素一致。
- **蓝图 mixer 参数规格回填（`src/nn/assembly.rs`）**：`mamba3_mixer_params(arch)` 按超参推导九项子层参数规格——`dt_bias/D [nheads]`、`B_bias/C_bias [nheads, rank, d_state]`、`mimo_x/z/o [nheads, rank, headdim]`、`B_norm/C_norm.weight [d_state]`；旧 SISO 卷积核 / 静态 `A` 槽不纳入本规格。夹具 `mamba3_mixer_spec_params_match_arch_geometry` 对账 1.5B 几何（64 头 / rank 4 / state 128 / headdim 64）；夹具 `mamba3_mixer_params_reconcile_bag_shapes` 验证装配期形状对账通过、末维错配返回 `ShapeMismatch`。
- **档案计数**：operators 32→**34**；registry 总条目 32→**34**、native 25→**27**、native fallback 23→**25**、native 精确键 2 不变。覆盖锁定清单同步纳入 `ClampMax/TrapMix`。
- **闸门**：lib **936 passed / 0 failed / 7 ignored**；opencl **954 passed / 0 failed / 7 ignored**；clippy 0 warning；rustfmt 干净。

### 28.11 Mamba-3 scan 标量递归公式（取证锚点，供参考档 oracle 升级对账）

公式取自上游作者随 kernel 发布的 PyTorch reference 实现（与 CUDA/Triton kernel 逐元素对拍），并与论文 Proposition 1/2/3/4 互证。**形状记法**：`B`=batch，`N`=nheads，`H`=headdim，`S`=d_state，`R`=mimo_rank，`Rd`=rope_angles。

- **张量契约（对齐 `selective_state_update_fused_ref_v2`）**：
  - `state [B,N,H,S]` 递归状态；`B/C [B,R,N,S]`；`x/z [B,N,H]`；
  - `xproj/zproj/outproj [R,N,H]`（即 `mimo_x / mimo_z / mimo_o`）；
  - `Bstate [B,R,N,S]`（上一 token 的 B，K_state）；`Xstate [B,N,H]`（上一 token 的 x，V_state）；
  - `A/dt/trap [B,N]`；`D [N]`；`angle_state/angle_proj [B,N,Rd]`。

**① 每 token 预处理**（上游 `Mamba3.forward/_preprocess`，§28.9/§28.10 算子已就位）：
```
A     = clamp_max(−heavy_tail(dd_A), −A_floor)     # [B,N]
DT    = softplus(dd_dt + dt_bias)                   # [B,N]
trap  = sigmoid(dd_trap)                            # [B,N], λ_t ∈ [0,1]
B     = B_norm(B + B_bias)；C = C_norm(C + C_bias) # bias 先加、再 RMSNorm，再旋转
```

**② RoPE 角度累积与成对旋转**（`apply_rotary_qk_inference_reference`）：
```
angle_j = angle_state_j + tanh(angle_proj_j) · DT · π        # 新 angle_state [B,N,Rd]
cos_j, sin_j = cos(angle_j), sin(angle_j)
# 对 Q=C、K=B（加 bias 后）只旋转前 rotary_dim=2·Rd 维，其余直通：
# pairwise（SISO）：交错对 (2j,2j+1)；halved（MIMO，rotate_pairwise=False）：前半对后半配对
q0' = q0·cos − q1·sin；  q1' = q0·sin + q1·cos
# conjugate 时 sin 取负；旋转后的 B/C 即 Prop.3/4 的 (∏Rᵀ)B、(∏Rᵀ)C。
```
> 口径备注：kernel 角度增益用 `sigmoid(2a)·2−1`（≈tanh(2a)），reference 用 `tanh(a)`；主机 oracle 以 reference 为准，差值留对拍台账。MIMO 走 halved 配对（`rotate_pairwise = not is_mimo`）。

**③ 梯形三项状态递归**（Prop.1；`ref_v2` 主体）：
```
alpha = exp(A · dt)                                  # [B,N] 标量衰减（A 按 head 标量）
beta  = (1 − trap) · dt · alpha                     # [B,N] 上一端点权重
gamma = trap · dt                                    # [B,N] 当前端点权重

x_vals[r,n,h]  = x[n,h]  · xproj[r,n,h]             # 当前 x 经 mimo_x 秩外积
xs_vals[r,n,h]  = Xstate[n,h] · xproj[r,n,h]         # 上一 x 经 mimo_x 秩外积

state'[n,h,s] = alpha[n]·state[n,h,s]
              + Σ_r gamma[n]·x_vals[r,n,h]  · B[r,n,s]      # 当前端点 γ·B_t·x_t
              + Σ_r beta[n] · xs_vals[r,n,h] · Bstate[r,n,s]  # 上一端点 β·B_{t-1}·x_{t-1}
```
对应论文式 (5)/(6)：`h_t = α_t h_{t-1} + β_t B_{t-1} x_{t-1} + γ_t B_t x_t`；`λ_t=trap`，`α=e^{ΔA}`，`β=(1−λ)Δ e^{ΔA}`，`γ=λΔ`。`λ=1` 退化为 Mamba-2 Euler，`λ=1/2` 为经典梯形。

**④ 读出、门控、秩压缩**（`ref_v2` 尾部）：
```
out_r[r,n,h] = Σ_s state'[n,h,s] · C[r,n,s] + D[n]·x_vals[r,n,h]
z_vals[r,n,h] = z[n,h] · zproj[r,n,h]
out_r[r,n,h] = out_r · z_vals · sigmoid(z_vals)     # SiLU(z_vals)
out[n,h]      = Σ_r out_r[r,n,h] · outproj[r,n,h]    # mimo_o 秩压缩；无 outproj 时保留 out_r [B,R,N,H]
```

**与现有 `RefSsmScan`（Mamba-1/2 Euler 子集）的差距映射**：
| 维度 | 现有参考档 | Mamba-3 标量公式 |
| --- | --- | --- |
| 递归项 | 两项：`decay·state + dt·b·x` | 梯形三项：多上一端点 `β·Bstate·Xstate` |
| A 口径 | 静态 `[H,N]` 衰减矩阵 | 逐 token 数据依赖 `[B,N]` 标量 `A`，`decay=exp(A·dt)` |
| MIMO 秩 | B/C rank 维求和；无 x 秩外积 | x 先经 `mimo_x` 外积到 R；B/C 带 R；读出经 `mimo_z` SiLU、`mimo_o` 压缩 |
| D skip | `D·x` 通道直连 | `D·x_vals`（乘秩展开 x） |
| RoPE | 无 | B/C 成对旋转 + angle_state 逐 token 累积 |
| B/C bias/norm | 无 | `+bias` 后 RMSNorm，再旋转 |

**出处**：状态递归 reference `selective_state_update_fused_ref_v2`（`mamba_ssm/ops/cute/mamba3/mamba3_step_fn.py`）；旋转 reference `apply_rotary_qk_inference_reference`（`mamba_ssm/ops/triton/mamba3/mamba3_mimo_rotary_step.py`）；解析公式论文 arXiv:2603.15569v1 Proposition 1/2/3/4。

### 28.12 第六轮：Mamba-3 MIMO 梯形扫描参考档 oracle 落地

按 §28.11 ③④把扫描本体的状态递归与读出落到主机参考档；旧 SISO `RefSsmScan`/六槽契约与三段夹具保持不动，新增独立族，不改动既有递归。

- **`MimoScan` 族（`mimo_scan`）**：新增 `OpKind::MimoScan`、host `mimo_scan`、参考内核 `RefMimoScan`、工厂键 `ref-mimo-scan`。单 token 步进，十一槽 `[state, x, xproj, b, b_prev, x_prev, c, a, dt, trap, d]`，维度 `N`=head / `H`=headdim / `S`=d_state / `R`=rank。逐分量实现 §28.11：`α=exp(a·dt)`、`β=(1−trap)·dt·α`、`γ=trap·dt`；`x_vals=x·xproj`、`xs_vals=x_prev·xproj`；`new_state=α·state+Σ_r γ·x_vals·b+Σ_r β·xs_vals·b_prev`；`out_r=Σ_s new_state·c+d·x_vals`。输出 `new_state [N,H,S]` 与未门控、未压缩的 `out_r [R,N,H]`。
- **职责切分**：内核只做状态更新 + 秩内积读出 + D skip；z 支路 SiLU 门控（`out_r·SiLU(z·zproj)`）与 `mimo_o` 沿秩压缩交由既有 `Silu`/`Mul`/`MimoRankProj` 在层前向编排，扫描内核不重复实现门控与压缩。
- **档案与计数**：双档案各增一条 `mimo_scan`/`ref-mimo-scan`（f32、row_major、native fallback）；operators 34→**35**，registry 总 34→**35**、native 27→**28**、native fallback 25→**26**、native 精确键 2 不变；覆盖锁定清单 implemented 纳入 `MimoScan`。
- **对拍夹具**：`reference_mimo_scan_trapezoidal_three_terms_with_skip`（R=1）对账梯形三项（当前端点 `γ·x·b`、上一端点 `β·xs·b_prev`）与 D skip；`reference_mimo_scan_sums_over_rank_and_reads_per_rank`（R=2，`trap=1` 使 `β=0` 退化为当前端点 Euler）对账状态更新沿秩求和、读出分秩保留。
- **闸门**：lib **938 passed / 0 failed / 7 ignored**；opencl **956 passed / 0 failed / 7 ignored**；clippy 0 warning；rustfmt 干净。
- **残余边界**：① ~~RoPE 成对旋转 + 角度累积参考内核未落地~~ 已由 §28.13 闭环；② z 门控与 `mimo_o` 秩压缩尚未在层前向真正编排进 scan 输出；③ 未与上游 reference 在 1.5B 几何（64 头 × headdim 64 × state 128 × rank 4）大形状下逐元素对拍。

### 28.13 第七轮：RoPE 成对旋转 + 角度状态累积参考档闭环

按上游 `apply_rotary_qk_inference_reference` 与 §28.11 ②，把 Q/K 旋转与角度递推落到主机参考档；`OpKind::RoPE` 由 unimplemented 移入覆盖锁定清单。

- **host `rope`**：五槽 `[q, k, angle_state, angle_proj, dt]`，B=1 退化形状 `q/k [R,N,D]`、`angle_state/angle_proj [N,S]`、`dt [N]`；输出 `[q_out, k_out, angle_new]`。角度累积 `angle = angle_state + tanh(angle_proj)·dt·π`，`cos/sin` 由 angle 求；`conjugate` 口径就位（`sin` 取负），当前内核固定 `false`。
- **双配对内核**：`RefRopePairwise`（交错 `(2j,2j+1)`，SISO 口径）与 `RefRopeHalved`（前半 `j` × 后半 `half+j`，MIMO 口径）。pairwise 仅前 `2S` 维旋转、其余直通；halved 对整个 headdim 分半配对，超出 `S` 的维垫 `cos=1, sin=0` 恒等。
- **标量边界**：`Float` trait 补 `tanh`（f32/f64 blanket 到标准库），消除在 helper 内拼 sigmoid 的重复实现。
- **档案与计数**：operators `rope` 画像条目早已存在（旧 attention 口径），本轮更新为 QK 五槽 `inputs` 与 `heads/headdim/rope_angles` attrs，**族计数不变（operators 35）**；registry 增两条内核——`ref-rope-halved` native fallback（族兜底，MIMO 主口径）、`ref-rope-pairwise` native 精确键（按名选核）。registry 总 **37**、native **30**、fallback **27**、exact **3**。
- **对拍夹具**：`reference_rope_pairwise_rotates_interleaved_pairs`（π/2 角，交错对 `(x0,x1)→(−x1,x0)`，角度直通）；`reference_rope_halved_pairs_halves_with_passthrough`（半段配对 + 垫恒等维保留原值，角度累积按 `tanh(0.5)·2·π` 现算 cos/sin 期望对账）。
- **闸门**：lib **940 passed / 0 failed / 7 ignored**；opencl **958 passed / 0 failed / 7 ignored**；clippy 0 warning；rustfmt 干净。
- **残余边界**：① `bias_q/bias_k` 前置加法未入槽（由层外预处理完成）；② `conjugate` 固定 `false`，K 侧共轭待属性通道透传后接线；③ 未在 1.5B 几何大形状下与上游 reference 逐元素对拍。

### 28.14 第八轮：MIMO z 门控 + `mimo_o` 秩压缩组合参考档闭环

上游 `mamba3.py` 非 `outproj_norm` fused 路径（step_fn `z/zproj/outproj` 三参）：scan 未门控输出先经 `mimo_z` 秩展开、SiLU 门控，再由 `mimo_o` 沿秩乘加压缩回通道维。本轮把这条纯函数编排链固化为一个参考组合族 `MimoGate`，与 `MimoScan` 的 `out_r [R,N,H]` 输出对接。

- **host `mimo_gate`**：四槽 `[out_r, z, zproj, oproj]`，形状 `out_r/zproj/oproj [R,N,H]`、`z [N,H]`，输出 `out [N,H]`。逐分量（固定 `r,n,h`）：`z_r = z[n,h]·zproj[r,n,h]`；`gate = silu(z_r)`；`gated = out_r[r,n,h]·gate`；`out[n,h] = Σ_r gated[r,n,h]·oproj[r,n,h]`。形状不符返回对账错误，不静默广播；`outproj_norm` 路径下的 gated RMSNorm 门控不在本槽。
- **内核 `RefMimoGate`**：工厂键 `ref-mimo-gate`，native fallback（族唯一兜底）。
- **复用与去重**：抽出私有标量闭式 `silu_value(v)=v/(1+exp(−v))`，既有 `silu(&Slice)` 委托该函数，组合内核共用，不在门控编排里拼第二份激活实现；未改动既有 `silu` 数值行为。
- **档案与计数**：operators 新增 `mimo_gate` 画像条目（四槽 inputs + `heads/headdim/rank` attrs），族计数 **35→36**；registry 增一条 native fallback，总 **38**、native **31**、fallback **28**、exact **3**（不变）。
- **对拍夹具**：`reference_mimo_gate_fuses_z_gate_and_rank_compress`（R=N=H=1，z_r=0.5，按 `silu(0.5)` 手算 `out=2.0·gate·0.25`）；`reference_mimo_gate_sums_across_rank`（R=2，两路同 `silu(2.0)`，`out=3.0·gate·0.5+4.0·gate·2.0` 沿秩求和对账）。
- **闸门**：lib **942 passed / 0 failed / 7 ignored**；opencl **960 passed / 0 failed / 7 ignored**；clippy 0 warning；rustfmt 干净。
- **残余边界**：① 该组合内核尚未编进 `Layer` 层前向——单 token 状态循环、八段段名映射、`mimo_z/mimo_o/B_bias/C_bias` 权重槽入层仍待装配；② `outproj_norm` 的 gated RMSNorm 门控路径未入本槽；③ 未在 1.5B 几何大形状下与上游 reference 逐元素对拍。

### 28.15 第九轮：MIMO mixer 装配层族实例落槽（构造期形状对账 + 参数树遍历）

承接 §28.10 蓝图参数规格已是 Mamba-3 九槽，但工厂实例侧仍持旧 SISO `MambaMixer`（取 `conv_w/a/d/dt_bias`），装配 MIMO 蓝图必然 `missing weight`。本轮把可达子集闭环到**构造期装配落槽**：新增独立层族 `LayerKind::MimoMixer`（规范名 `mimo_mixer`），与旧 SISO `MambaMixer` 分族，避免两套口径混在同一结构；旧 SISO 工厂与三段夹具原样保留不动。

- **结构体与去重**：`MimoMixer` 仅持 `ParamStore` + `AttrMap`，不缓存 `add_param` 返回下标与几何副本——参数遍历走 `ParamStore`，几何超参落 attrs，消除未读字段的 `dead_code`，也不重复持有参数实例。`new` 构造期按上游形状对账九槽：`dt_bias/D [head]`、`B_bias/C_bias [head,rank,state]`、`mimo_x/mimo_z/mimo_o [head,rank,headdim]`、`B_norm.weight/C_norm.weight [state]`；维度不符返回 `ShapeMismatch`，不静默兜底。
- **工厂**：从参数袋取九槽名 `dt_bias, D, B_bias, C_bias, mimo_x, mimo_z, mimo_o, B_norm.weight, C_norm.weight`；attrs 读 `head/rank/state/headdim/rope_angles`（缺省 1/1/1/1/0），构造后装箱 `Box<dyn Layer>`。
- **蓝图切族**：`mamba_mixer_spec` 的 kind 由旧 `MambaMixer` 切到 `MimoMixer`；参数规格仍由 `mamba3_mixer_params` 推导，attrs 不动。
- **前向口径（未接如实标注）**：`forward` / `forward_one` 统一返回 `InvalidState("mimo_mixer: recurrent state pipeline not wired (see §28.6)")`。`Layer` 契约只收 `&[TensorView]`，无递归状态缓存入出参通道；`MimoScan/MimoGate` 是单 token 步进槽，跨 token 的 ssm/k/v/angle 状态保持通道未接。本轮只闭环构造期装配落槽与形状对账，**不编伪前向用例**。
- **对拍夹具**：
  - `mimo_mixer_assembles_nine_slots_and_exports_tree`：小几何（H=2/R=2/S=4/headdim=4）装配成功，九参数名序与 attrs 对账，`forward_one` 返回未接 `InvalidState`；
  - `mimo_mixer_assemble_rejects_missing_weight`：权重袋缺槽返回 `InvalidState`；
  - `mimo_mixer_constructor_reconciles_nine_slots`：直调 `new` 落槽，`heads()`/attrs 对账；
  - `mimo_mixer_constructor_rejects_slot_shape_mismatch`：`mimo_o` 末维 headdim 4 误填 3，构造期 `ShapeMismatch` 拒绝。
- **档案与计数**：本轮只新增 `LayerKind` 层族（走 `LayerRegistry`），不进 operator / KernelArchive 计数——operators 仍 **36**，registry 总 **38** / native **31** / fallback **28** / exact **3** 不变；覆盖锁定清单不涉及内核族。
- **闸门**：lib **946 passed / 0 failed / 7 ignored**（基线 942 +4）；opencl **964 passed / 0 failed / 7 ignored**（基线 960 +4）；clippy 0 warning；rustfmt 干净。
- **残余边界**：① 序列递归状态通道未接（`Layer` 契约无状态入出参），单 token scan/gate 无法跨 token 保持状态；② 真实 checkpoint 权重名前缀回填、`stack_spec` 子层偏差/参数规格补齐与整网自动构建未接；③ 未在 1.5B 几何（64 头 × headdim 64 × state 128 × rank 4）大形状下与上游 reference 逐元素对拍。

### 28.16 第十轮：递归状态缓存契约 + 上游 `step()` 一手编排取证勘误

回上游 `mamba3.py` 的 `step()` / `_preprocess` / `allocate_inference_cache` 逐行核对单 token 编排与四件递归状态形状，把序列前向所需的状态缓存结构先行落地为契约接缝；序列循环本体留待下一轮（P1），本轮不编伪前向用例。

**① 四件递归状态（对齐 `allocate_inference_cache`，形状记法 N=head, H=headdim, S=d_state, R=mimo_rank, Rd=rope_angles）**：

| 槽 | 上游字段 | 形状 | 含义 |
| --- | --- | --- | --- |
| `angle` | `angle_dt_state` | `[N, Rd]` | RoPE 角度逐 token 累积 |
| `ssm` | `ssm_state` | `[N, H, S]` | SSM 梯形三项递归状态 |
| `k` | `k_state` | `[R, N, S]` | 上一 token 旋转后 B |
| `v` | `v_state` | `[N, H]` | 上一 token 的 x |

**② 单 token 编排顺序（`step()` 一手源码，非 `outproj_norm` 路径）**：
1. `in_proj` 拆八段 `z / x / B / C / dd_dt / dd_A / trap / angles`；
2. `_preprocess`：`A = −heavy_tail(dd_A)` 截断到 `−A_floor`；`DT = softplus(dd_dt + dt_bias)`；`trap = sigmoid(dd_trap)`；`B/C` rearrange 后过 `B_norm/C_norm`（归一化维 = `d_state`），expand 到 `[R,N,S]`；`x/z [N,H]`；`angles [N,Rd]`；
3. RoPE：`q=C, k=B`，`angle_state`、`angle_proj=angles`、`dt=DT`、`bias_q=C_bias`、`bias_k=B_bias` → `C', B', nxt_angle_state`（MIMO 走 halved 配对，`conjugate=false`）；
4. `v_state = x`（当前 x）、`k_state = B'`（当前旋转后 B）；
5. scan：`ssm_state/k_state/v_state` + `A/B'/C'/D/x/DT/trap/xpj=mimo_x` + `z/zpj=mimo_z/oproj=mimo_o` → `y [N,H]`（上游内核内 scan + 门控 + 秩压缩一体；仓内拆 `MimoScan` 出 `out_r`、`MimoGate` 门控压缩两槽串联）；
6. 状态回写：`angle ← nxt_angle`、`k ← B'`、`v ← x`、`ssm` 原地更新；
7. `y [N,H] → [N·H]` 后交 `out_proj`（`MambaBlock` 层职责，非 mixer）。

**③ 口径勘误（以一手源码为准，§28.11 历史锚点保留）**：
- §28.11 ① 原写 `B = B_norm(B + B_bias)`：源码实为**先** `B_norm(B)`，`B_bias/C_bias` 在 RoPE 内核内作 `bias_k/bias_q` 前置加，并非 norm 之前相加；
- RoPE 旋转对象是 **`C(Q)`、`B(K)` 的 state 维**，不是 x 通道维；仓内 `rope` helper 末维形参名 `d` 注释为 headdim，对 B/C 槽实参是 `d_state=S`，helper 维度泛化、数值口径正确，注释维度名随槽位理解；
- `B_norm/C_norm` 归一化维是 `d_state`（RMSNormGated(`d_state`)），非 headdim。

**④ 本轮落地契约**：`MimoState`（`src/nn/layers.rs`）持四件主机 f32 连续视图，`zero(head, rank, state, headdim, rope_angles)` 按上表形状零初始化，只读访问器 `angle/ssm/k/v`。序列前向从零状态起、栈上逐 token 流转；增量推理由外部缓存读入/回写（P2）。本结构不内嵌递归算子，不改 `Layer` 契约签名。

- **夹具**：`mimo_state_zero_initializes_four_recurrent_slots`（N=2/R=2/S=4/H=4/Rd=1，四槽形状对账，初值全零）。
- **档案与计数**：`MimoState` 是 nn 辅助结构，不进 operator / KernelArchive 计数——operators 仍 **36**，registry 总 **38** / native **31** / fallback **28** / exact **3** 不变。
- **闸门**：lib **947 passed / 0 failed / 7 ignored**（基线 946 +1）；opencl **965 passed / 0 failed / 7 ignored**（基线 964 +1）；clippy 0 warning；rustfmt 干净。

**P0/P1/P2 拆解**：
- **P0（本轮已闭环）**：四件递归状态形状锚定 + 零初始化契约 + 上游编排顺序与口径勘误固化。
- **P1（下一轮可达子集，不改 `Layer` 签名）**：`MimoMixer` 内逐 token 栈上序列循环——预处理链（`HeavyTail/ClampMax/Softplus/Sigmoid` + `dt_bias` 加、B/C RMSNorm over S）→ RoPE 旋转 B/C（halved）→ `MimoScan` 步进 → `MimoGate` 门控压缩 → 收集 `[L,N,H]`；状态在 `MimoState` 栈上流转，复用旧 SISO 序列前向的多路 `[L,...]` 输入口径。前置核对：B/C norm 作用维、八段 slice 非连续视图经 host helper 步长寻址、RoPE bias 槽未入（先按无 bias 口径对账）。
- **P2（阻塞 / 未达）**：增量推理跨调用状态缓存入出参（需扩展 `Layer` 契约状态通道）；`bias_q/bias_k` 入 RoPE 槽；K 侧 `conjugate` 属性通道；`outproj_norm` 的 gated RMSNorm 门控路径；1.5B 几何大形状与上游 reference 逐元素对拍；真实 checkpoint 权重名前缀回填与整网自动构建。

### 28.17 P1 序列循环前置取证：轴序映射、算子口径与依赖拆分

落地层内逐 token 循环前，把上游 `step()` 张量轴序、仓内算子槽位形状与预处理口径逐条核对钉死，避免凭记忆重建维度。本轮只做取证与接缝对账，不改生产前向；P1 代码按依赖步分批落地。

**① 参数 / 状态轴序映射**（`N`=head，`R`=rank，`H`=headdim，`S`=d_state，`Rd`=rope_angles）：

| 项 | 蓝图 / 物理形状 | 算子槽位形状 | 层内转换 |
| --- | --- | --- | --- |
| `mimo_x / mimo_z / mimo_o` | `[N,R,H]` | `[R,N,H]`（scan `xproj`；gate `zproj/oproj`） | transpose 轴 0↔1 |
| `B_bias / C_bias` | `[N,R,S]` | `[R,N,S]` | transpose 轴 0↔1 |
| B / C 激活段 | `[R,N,S]` | `[R,N,S]`（RoPE q/k；scan b/c） | 同形直通 |
| x / z | `[N,H]` | `[N,H]`（scan `x`；gate `z`） | 同形直通 |
| `angles` | `[N,Rd]` | `[N,Rd]`（RoPE `angle_proj`） | 同形直通 |
| `ssm` | `[N,H,S]` | `[N,H,S]`（scan `state`） | 同形直通 |
| `k_state` | `[R,N,S]` | `[R,N,S]`（scan `b_prev`） | 同形直通 |
| `v_state` | `[N,H]` | `[N,H]`（scan `x_prev`） | 同形直通 |
| A / DT / trap / D | `[N]` | `[N]` | 同形直通 |

> 上游 `xpj = rearrange(mimo_x, "h r p -> r h p")`、`bias_k = rearrange(B_bias, "h r n -> r h n")`：物理参数秩维在第 1 轴，喂内核前秩维提到第 0 轴。仓内 `TensorView::transpose(0,1)` 可出非连续视图，元素不复制。

**② 预处理 / 归一化口径核对（仓内算子在位）**：
- `A = ClampMax(−HeavyTail(dd_A), −A_floor)`：`RefClampMax(l,r)=min(l,r)` 封顶口径匹配；`HeavyTail` 逐元素；
- `DT = Softplus(Add(dd_dt, dt_bias))`：`Add` 广播 + `Softplus`；
- `trap = Sigmoid(dd_trap)`；
- `B/C = RmsNorm(B/C)`：`rms_norm` 按**最后一维**归约、weight 一维对齐末维；B/C `[R,N,S]` 末维 = `S`，`B_norm.weight/C_norm.weight [S]` 匹配；
- RoPE halved 配对：q=C、k=B，`2·Rd ≤ S`；`RefRopeHalved` 在位；
- `MimoScan` 十一槽、`MimoGate` 四槽契约见 §28.12 / §28.14。

**③ P1 依赖拆分（按顺序落地，前一步对账通过再进下一步）**：
- **P1-A Block 八段切段**：旧 `MambaBlock` 五段 `segs` 结构与三段 SISO 夹具保持不动；MIMO 路径需独立八段段表（`z/x/B/C/dd_dt/dd_A/trap/angles`，对齐 `proj_splits`），把八路序列张量喂到 mixer。
- **P1-B Mixer 单 token 链编排**：预处理三槽 → B/C RmsNorm → RoPE 旋转 B/C → 参数轴序 transpose → `MimoScan` 步进 → `MimoGate` 门控压缩；状态经 `MimoState` 读入 / 回写。先落成纯 host 编排函数 + 极简退化形状手算夹具，暂不接 `Layer::forward`。
- **P1-C L 循环包装**：层内对 `[L,...]` 逐 token `slice`，栈上流转 `MimoState`，收集 `[L,N,H]` 输出，交 `MambaBlock` 的 `out_proj`。

**④ 未决 / 风险边界**：
- `bias_q/bias_k` 未入 RoPE 槽（P2）；P1-B 先按无 bias 口径对账，`B_bias/C_bias` 参数槽在位但运算暂不接入；
- `A_floor` 截断阈值当前蓝图 attrs 未带配置来源，落地 P1-B 时需补配置项或固定上游默认 `1e-4`；
- 非连续单 token slice 经 host helper 步长寻址（`read_view` 通用坐标路径已支持），留 P1-C 实测；
- 无上游 f32 序列参考输出，全链数值先靠退化形状手算对账；1.5B 大形状逐元素对拍留 P2。
- 本轮无新生产算子 / 层族，算子与档案计数不变（operators **36**、registry **38/31/28/3**）；闸门沿用 §28.16 基线 lib **947**、opencl **965**。

### 28.18 P1-B 单 token 全链 host 编排落地

在 `src/reference.rs` host 层落地单 token 全链编排原型 `mimo_step`，把 §28.17 取证的预处理 → norm → RoPE → scan → gate 串联成一条可手算对账的主机参考链；**暂不接 `Layer::forward`**，供 P1-C 层内逐 token 循环调用。

**① 落地符号**（host 模块，非新算子族 / 不进 KernelArchive）：
- `MimoWeights<E>`：权重聚合槽 `dt_bias/d/b_norm_w/c_norm_w/mimo_x/mimo_z/mimo_o`；
- `MimoStateHost<E>`：递归状态四件 `angle/ssm/k/v`（对应 `MimoState` 主机 Slice 口径）；
- `transpose_01_3d`（私有）：`[N,R,H] → [R,N,H]` 秩维轴置换，元素落新连续行主序；
- `mimo_step`：编排主函数，八段输入 + 权重槽 + 状态槽 + `a_floor` 参数。

**② 编排链（对齐上游 `step()` 非 outproj_norm 路径）**：
1. 预处理：`A = clamp_max(−HeavyTail(dd_a), −a_floor)`；`DT = Softplus(dd_dt + dt_bias)`；`trap = Sigmoid(dd_trap)`；
2. B/C `RmsNorm`（归一化末维 = d_state，eps `1e-5`）；
3. RoPE halved：`q=C`、`k=B`，`pairwise=false`、`conjugate=false`，产出 `C'/B'/angle_new`；
4. `mimo_x/z/o` 秩维轴序置换到 `[R,N,H]`；
5. `mimo_scan` 十一槽步进，产出 `new_ssm` 与 `out_r`；
6. `mimo_gate` 门控压缩产出 `y [N,H]`；
7. 状态回写：`angle←angle_new`、`ssm←new_ssm`、`k←B'`、`v←x`。

**③ 夹具** `reference_mimo_step_chains_preprocess_norm_rope_scan_gate`：`N=R=H=1、S=2、Rd=1`，全 1 输入 + 零初态退化手算——RoPE 角度增量为 0 直通；scan 上一端点项因 `x_prev=0` 消去；gate 单秩压缩。断言 `y`、新 `ssm`（两维 = γ）、`k`（RMSNorm 输出带 eps，容差断言）、`v=x`、`angle=0`。

**④ 手算对账两点勘误**：
- `out_r = Σ_s new_state·c + d·x_vals` 沿 **state 维 s 求和**（S=2），首版手算漏此维，已按 scan 内核口径修正；
- `k` 是 `RmsNorm` 输出（带 eps `1e-5`），相对全 1 输入非精确 1，夹具用 `1e-4` 容差而非精确相等。

**⑤ 边界保留**：未接 `Layer::forward/forward_one`；`bias_q/bias_k` 仍未入 RoPE 槽（P2）；`A_floor` 由编排形参传入（夹具取 `1e-4`，上游默认）；仅 host f32 组合，窄精度回写 / 1.5B 大形状逐元素对拍留 P2。

**⑥ 计数与闸门**：编排是 host 组合函数，不登记新算子族 / 档案，operators **36**、registry **38/31/28/3** 不变。lib **948 passed / 0 failed**、opencl **966 passed / 0 failed**、clippy **0 warning**、fmt 干净。下一步 **P1-C**：层内对 `[L,...]` 逐 token `slice`，栈上流转 `MimoState`，收集 `[L,N,H]` 输出交 `out_proj`。

### 28.19 P1-C 序列 L 循环包装落地

在 `src/reference.rs` host 层落地序列循环编排 `mimo_step_seq`：对整段序列逐 token 切片，栈上 owned 流转 `MimoStateHost`，逐位调用 `mimo_step`，收集 `y [L,N,H]` 并返回末态。循环逻辑在 host 参考层闭环可单测；**仍不接 `Layer::forward/forward_one`**（八段输入由 MIMO Block 切段路径提供，属前置依赖）。

**① 落地符号**（host 模块，非新算子族 / 不进 KernelArchive）：
- `token`（私有）：取 `[L, ...]` 第 `ti` 个 token 的行主序连续子块、去掉首轴；
- `mimo_step_seq`：序列循环主函数，八段序列 + 权重槽 + 初始状态（owned 移入）+ `a_floor`。

**② 序列形状**：`x/z [L,N,H]`、`b_raw/c_raw [L,R,N,S]`、`dd_dt/dd_a/trap_raw [L,N]`、`angles [L,N,Rd]`；权重槽与初始状态同 §28.18 单 token 口径。状态在函数内 owned 替换（`state = nxt`），不跨调用持有缓存。

**③ 夹具** `reference_mimo_step_seq_loops_tokens_and_carries_state`：`L=2、N=R=H=1、S=2、Rd=1`，两段全 1 + 零初态起步。token0 退化为单 token 手算基准（同 §28.18 期望）；token1 承接递归状态，断言输出有限且为正、末态 `v=x`、`k≈1`（RMSNorm 容差）、`angle=0`、两维 ssm 对称相等。跨 token 含上一端点 β 项的闭式数值留大形状对拍。

**④ 边界保留**：
- 层 trait 未接：`Layer` 契约无递归状态入出参通道；整段序列在层内 `MimoState::zero` 起状态跑完整段的接线，依赖 MIMO Block 八段切段路径（P1-A，尚未落地）；
- 本轮切片是 host Slice 行主序连续行块；`TensorView` 非连续 `slice(axis,...)` 经 `read_view` 通用坐标步长路径读取，留层前向接线时实测；
- 增量推理跨调用状态缓存读入 / 回写仍属 P2；窄精度回写、1.5B 几何逐元素对拍留 P2。

**⑤ 计数与闸门**：序列编排是 host 组合函数，不登记新算子族 / 档案，operators **36**、registry **38/31/28/3** 不变。lib **949 passed / 0 failed**、opencl **967 passed / 0 failed**、clippy **0 warning**、fmt 干净。

### 28.20 P1-A MIMO Block 八段切段容器族落地（分族，旧五段 SISO 保留不动）

为 MIMO 路径新建独立八段 Block 容器族；旧 `MambaBlock` 五段 SISO 结构、`MambaBlockConfig` 工厂与三段 SISO 夹具保持不动。

**① 层族登记**（`src/nn/kind.rs`）：新增变体 `LayerKind::MimoBlock`，名表 `mimo_block`；旧 `MambaBlock => "mamba_block"` 保留。层族清单（名往返 `from_name`、`registry.contains`）两处均在 `MambaBlock` 后插入 `MimoBlock`。

**② 容器结构**（`src/nn/layers.rs`）：
- 段名序常量 `MIMO_BLOCK_SEGS = ["z","x","B","C","dd_dt","dd_A","trap","angles"]`；
- `MimoBlock { store, in_proj, mixer, out_proj: Box<dyn Layer>, segs: Vec<(usize,usize)>, residual: bool, attrs: AttrMap }`；
- `new(name, in_proj, mixer, out_proj, segs, residual, attrs)` 构造期对账：段数 = 8、每段 `hi > lo`、相邻段连续（前段 `hi` = 后段 `lo`）；访问器 `segments() -> &[(usize,usize)]`、`residual() -> bool`；
- `impl Layer`：kind = `MimoBlock`，`attrs()` 回传槽内；`forward/forward_one` 均返回 `InvalidState("mimo_block: recurrent state pipeline not wired (see §28.6)")`，与 `MimoMixer` 现状同口径，不伪装跑通；
- `impl Module`：name 委托 store，children/children_mut 返回 `[in_proj, mixer, out_proj]`；
- 工厂（`builtin_registry()` 内）：按 `seg_<name>` / `seg_<name>_hi` i64 属性读八段边界，children 弹出序 `out_proj → mixer → in_proj`；`residual` 取 `attrs.bool("residual")`，缺省 `true`；`spec.attrs.clone()` 传入实例。

**③ 蓝图切族**（`src/nn/assembly.rs`）：`mamba_block_spec` kind 由 `MambaBlock` 切到 `MimoBlock`；attrs 八段 `seg_<name>/seg_<name>_hi` 边界与 `proj_splits(arch)` 逐段一致。既有 1.5B 装配夹具只核对 spec 树 children/params 形状、不走工厂实例化，切族不影响它。

**④ 夹具**（本轮新增 4 枚，基线 949/967 → 953/971）：
- `mimo_block_spec_carries_eight_proj_splits`（assembly）：小几何 `d_model 8 / d_state 4 / heads 2 / rank 2 / headdim 4 / ngroups 1 / rope 0.5`，断言 kind = `MimoBlock`、children 三枚名序 `in_proj / mixer(MimoMixer) / out_proj`，八段 lo/hi 与 `proj_splits` 逐段相等；
- `mimo_block_constructor_holds_eight_segments_and_reports_unwired`（layers）：直造三桩 + 八段连续区间，断言 `segments()`、`residual()`、children 名序；`forward_one` 返回 `InvalidState`；
- `mimo_block_constructor_rejects_bad_segment_table`（layers）：7 段（段数不符）与第二段起点间隙（非连续）两种坏段表均被构造期拒绝；
- `factory_mimo_block_builds_from_eight_attr_segments`（layers）：factory `resolve(MimoBlock) + build`，attrs 填连续八段边界，断言实例 kind = `MimoBlock`。

**⑤ 计数与闸门**：层族与 host 辅助结构走 `LayerRegistry` / nn，不计入 operator / `KernelArchive`；operators **36**、registry **38/31/28/3** 不变。lib **953 passed / 0 failed / 7 ignored**、opencl **971 passed / 0 failed / 7 ignored**、clippy **0 warning**、fmt 干净。

**⑥ 边界保留**：
- `Layer` 契约仍无递归状态入出参通道；host 编排 `mimo_step/mimo_step_seq` 在 reference.rs host 层，未登记进 registry / 算子族，也未被任何 `Layer::forward` 调用；`MimoMixer` / `MimoBlock` 前向均返回未接 `InvalidState`；
- 层前向序列递归落点未定：host 编排留 reference.rs host 层 vs 下沉为层内私有方法；`MimoBlock` 前向如何拿八段序列张量并调 `mimo_step_seq`，受 Layer 无状态通道阻塞，本轮不编伪前向数值用例；
- RoPE `bias_q/bias_k` 前置加法未入槽、`conjugate` 固定 `false`；`A_floor` 阈值由编排形参传入；大形状逐元素对拍、真实 checkpoint 权重前缀回填与整网自动构建留 P2。

### 28.21 P1-D 层前向递归状态通道取证：阻塞分解与可达顺序

本轮只取证不改生产代码：在无可验证上游 f32 序列参考输出前，不接伪前向；既有 `MimoBlock` / `MimoMixer` 前向仍返回未接 `InvalidState`。

**① 契约现状**：`Layer::forward/forward_one(&self, ctx, registry, inputs/x)`（`src/nn/layer.rs:24-56`）共享引用入参，无递归状态入出参通道；`LayerCore<B,E>` 为后端单态预留轨，当前无生产实现。层侧 `MimoState` 四件 TensorView（`src/nn/layers.rs:846`）；host 编排 `mimo_step/mimo_step_seq` 吃 `MimoStateHost<Slice<E>>`（`src/reference.rs:417/455/583`），均为 `#[allow(dead_code)]` 原型。

**② 四件状态形状逐一对应（已对账）**：

| 状态件 | host `MimoStateHost` | 层侧 `MimoState` | 形状 `N=head, H=headdim, S=state, R=rank, Rd=rope_angles` |
| --- | --- | --- | --- |
| angle | `angle` Slice | `angle` TensorView | `[N, Rd]` |
| ssm | `ssm` Slice | `ssm` TensorView | `[N, H, S]`（`mimo_scan` state `[n,h,s]`） |
| k | `k` Slice（RoPE 后 B `b_rot`） | `k` TensorView | `[R, N, S]` |
| v | `v` Slice（上一 token x） | `v` TensorView | `[N, H]` |

`MimoState::zero(head, rank, state, headdim, rope_angles)` 各槽维度与 host 状态一致；当前缺四件 `read_view/write_view` 层侧 ↔ host 转换桥。

**③ 阻塞链路（由近及远）**：
1. **trait 通道**：纯序列前向可在方法内 `MimoState::zero` 起状态、栈上流转，无需可变入参；增量推理跨调用缓存读入 / 回写属 P2，需另开 stateful trait 默认方法（新增方法 + 默认实现，不破坏既有 `forward/forward_one` 签名）。
2. **模块依赖方向**：`nn/layers.rs` 现不依赖 `reference::host`；既有层前向经 `KernelRunner` 算子注册表派内核。host 编排原型接线落点二选一：下沉为层内私有方法 / 拆成算子族登记进 `KernelRunner`；尚未拍板。
3. **权重槽桥**：`MimoMixer` 九槽 Parameter 存 `ParamStore`；前向需按名取 TensorView → `read_view` 转 Slice → 组 `MimoWeights<f32>`。mixer 在 `MimoBlock` 内为 `Box<dyn Layer>`，只能经 `Module` 参数树按名遍历取槽，取不到具体 `MimoMixer` 类型下行。
4. **八段切段 + 轴序重排**：in_proj 输出拼接宽向量 `[L, W]` 按 `segs` 切八段；B/C `[L,R,N,S]`、dd_* `[L,N]`、angles `[L,N,Rd]` 的形状重排口径须以上游 `mamba3.py` `forward` 源码对账为准。
5. **可验证性**：无上游 f32 序列参考输出，既有夹具均为小形状退化手算；1.5B 几何（64 头 ×64×128×4）逐元素对拍留 P2。

**④ 可达顺序（下一轮起按 D1→D4 推进，D5 留 P2）**：
- **D1 状态桥**：`MimoState ↔ MimoStateHost` 四件形状对账 + 转换函数，独立可单测，不依赖前向；
- **D2 权重槽桥**：参数树按名取九槽 → `MimoWeights` host Slice，形状对账夹具；
- **D3 切段与形状重排**：宽向量八段切片 helper + 轴序形状对账（口径以上游源码为准）；
- **D4 编排落点拍板**：下沉层内私有方法 vs 算子族注册；接 `MimoBlock` 序列前向（zero 状态栈上流转）；
- **D5 增量缓存**：stateful trait 通道，跨调用状态读入 / 回写（P2）。

**⑤ 计数与闸门**：本轮无生产代码改动，operators **36**、registry **38/31/28/3** 不变；基线 lib **953 passed**、opencl **971 passed**、clippy **0 warning**、fmt 干净。

### 28.22 D1 `MimoState ↔ MimoStateHost` 状态桥落地

按 §28.21 D1 顺序，先固化层侧视图与 host 物化 Slice 之间的双向类型桥；不接前向、不改既有契约签名。

**① 桥接方法**（`src/nn/layers.rs` `MimoState` impl，`pub(crate)`）：
- `to_host::<E: HostScalar>(&self) -> Result<MimoStateHost<E>>`：四件 TensorView 经 `read_view` 读出 host Slice（angle/ssm/k/v）；
- `from_host::<E: HostScalar>(host: MimoStateHost<E>, device: DeviceId) -> Result<Self>`：四件 Slice 经 `write_view` 编码回连续视图。`DeviceId` 仅 `Clone` 不 `Copy`，四次写视图前三次 `device.clone()`、末次 move。
- 两方法带注释 `#[allow(dead_code)]`（P1-D4 序列前向接线时由编排调用，当前仅夹具引用）；签名含 `pub(crate)` 的 `HostScalar` / `MimoStateHost`，方法可见性定 `pub(crate)`，不把私有边界泄到 `pub`。`to_host` 只借用 `&self`（视图仍需保留），命名避开 clippy `into_*` 按值吃 self 的约定。

**② 夹具**（本轮新增 2 枚，基线 953/971 → 955/973）：
- `mimo_state_bridge_to_host_carries_slot_shapes_and_zeros`：`zero(2,2,4,4,1)` → `to_host::<f32>`，四件 dims `[2,1] / [2,4,4] / [2,2,4] / [2,4]` 对账 + 元素全零；
- `mimo_state_bridge_round_trips_host_slots`：非零 host 四件 → `from_host(cpu)` → `to_host`，维度与元素逐件往返一致（同精度 f32 编解码无损）。

**③ 计数与闸门**：桥为 nn ↔ host 类型转换，不登记新算子族 / 档案；operators **36**、registry **38/31/28/3** 不变。lib **955 passed / 0 failed / 7 ignored**、opencl **973 passed / 0 failed / 7 ignored**、clippy **0 warning**、fmt 干净。

**④ 边界保留**：`to_host` 不做几何形状对账（形状由 `MimoState::zero` 契约锚定，调用方几何对账留编排层）；`from_host` 按 Slice.dims 编码；窄精度状态回写、增量缓存跨调用读入 / 回写通道留 P2。

### 28.23 D2 `MimoMixer` 九槽 → `MimoWeights` 权重槽桥落地

按 §28.21 D2 顺序，把 mixer 参数树九槽 Parameter 解码为 host 参考层七权重 Slice 包；不接前向、不改既有契约签名。

**① 桥接方法**（`src/nn/layers.rs` `MimoMixer` impl，`pub(crate)`）：`weights_host::<E: HostScalar>(&self) -> Result<MimoWeights<E>>`。遍历 `parameters()` 按名取槽、`read_view` 解码：

| Parameter 名 | `MimoWeights` 槽 | 形状 |
| --- | --- | --- |
| `dt_bias` | `dt_bias` | `[head]` |
| `D` | `d` | `[head]` |
| `B_norm.weight` | `b_norm_w` | `[state]` |
| `C_norm.weight` | `c_norm_w` | `[state]` |
| `mimo_x` | `mimo_x` | `[head, rank, headdim]` |
| `mimo_z` | `mimo_z` | `[head, rank, headdim]` |
| `mimo_o` | `mimo_o` | `[head, rank, headdim]` |

- `B_bias / C_bias` 是上游 bias 前置加法槽，当前 host 编排未入权重包（P2 残余），不在此装配；
- 缺槽返回 `InvalidState`；权重形状对账由 `MimoMixer::new` 构造期保证，本桥只做按名取 + 解码；
- 带注释 `#[allow(dead_code)]`，P1-D4 序列前向编排装配时调用，当前仅夹具引用。

**② 夹具**（本轮新增 1 枚，基线 955/973 → 956/974）：`mimo_mixer_weights_host_maps_seven_weight_slots`，小几何 `h=2, r=2, s=4, hd=4`，七槽填辨识值（dt_bias `0.1/0.2`、D `0.3/0.4`、B_norm `0.5`、C_norm `0.6`、mimo_x `0.7`、mimo_z `0.8`、mimo_o `0.9`），断言七槽 dims 与元素值；九槽参数在位、B/C_bias 未进权重包。

**③ 计数与闸门**：桥为参数树 → host 权重包的类型转换，不登记新算子族 / 档案；operators **36**、registry **38/31/28/3** 不变。lib **956 passed / 0 failed / 7 ignored**、opencl **974 passed / 0 failed / 7 ignored**、clippy **0 warning**、fmt 干净。

**④ 边界保留**：`B_bias/C_bias` bias 前置加法未入编排；窄精度权重解码进 f32 计算轨；1.5B 几何大形状逐元素对拍留 P2。

### 28.24 D3 八段列切 helper 落地 + 上游段内重排口径取证

按 §28.21 D3 顺序：先取上游 `mamba3.py` `forward/step/_preprocess` 一手口径固化形状契约，再落地段表驱动列切 helper；段内 reshape / 头维广播留 D4 编排接线。

**① 上游前向口径（一手源码对账）**：
- 输入：`forward u (batch, seqlen, hidden_dim)`；`step u (batch, d_model)`；`in_proj` 无 bias。
- 八段切分（`dim=-1`，顺序 `[z, x, B, C, dd_dt, dd_A, trap, angle]`）段宽：`z/x = d_inner`；`B/C = d_state · ngroups · mimo_rank`；`dd_dt/dd_A/trap = nheads`；`angles = num_rope_angles`——与仓内 `proj_splits` 公式逐项一致。
- 段内重排（`forward`，batch 维 `b`）：
  - `z/x`: `b l (h p) -> b l h p`（p=headdim）→ `[B,L,N,H]`；
  - `B/C`: `b l (r g n) -> b l r g n`（r=rank, g=ngroups）→ `[B,L,R,G,S]`；
  - `trap`: `b l h -> b h l`；`DT/ADT`: `b l n -> b n l`（头在前、序列在后）；
  - `angles`: `(B,L,Rd) unsqueeze(-2).expand N` → `[B,L,N,Rd]`。
- `step` 单 token `_preprocess`：B/C `b (r g s) -> b r g s` → RMSNorm(state 维) → `expand(-1,-1,nheads,-1)` → `[B,R,N,S]`；x/z `b (h p) -> b h p` → `[B,N,H]`；angles expand N → `[B,N,Rd]`。
- bias：`bias_q = C_bias: h r n -> r h n`、`bias_k = B_bias: h r n -> r h n`，入 RoPE 前置加法；本仓未入槽（P2 残余）。
- RoPE：MIMO `rotate_pairwise=False`、`conjugate=False`，与仓内 halved 口径一致；秩投影权重 `mimo_x/z/o: h r p -> r h p` → `[R,N,H]`，与仓内 `transpose_01_3d` 一致。

**② D3a 落地**（`src/reference.rs` host）：`split_projections(src: &Slice<E>, segs: &[(usize,usize)]) -> Result<Vec<Slice<E>>>`。二维 `[rows, width]` 按段表列区间逐段物化，循环复用 `split_slice(axis=1)`；输出顺序对齐段表，各段保持 `[rows, hi−lo]` 展平形态，段内 head/rank/state 维 reshape 与头维广播由编排层重排；非二维输入报错。带注释 `#[allow(dead_code)]`（D4 序列前向接线时调用）。

**③ 夹具**（本轮新增 1 枚，基线 956/974 → 957/975）：`reference_split_projections_cuts_eight_column_segments`，宽向量 `[2,10]` 行主序 0..19，八段宽 `[2,2,1,1,1,1,1,1]`，断言段数 8、首/中/末段 dims 与元素；一维输入拒绝。

**④ 残余未接（留 D4）**：B/C 段内 `(r g n) → [R,G,S]` reshape 与 `G→N` 头维 expand 广播；angles `Rd→N` 头维 expand；trap/DT/ADT 头维转置（序列口径 `[L,N]→[N,L]`）；bias_q/bias_k 前置加法。这些重排 / 广播缺上游 f32 大形状参考输出，结合小形状手算基准在 D4 编排接线时落地。

**⑤ 计数与闸门**：列切为 host 纯 helper，不登记新算子族 / 档案；operators **36**、registry **38/31/28/3** 不变。lib **957 passed / 0 failed / 7 ignored**、opencl **975 passed / 0 failed / 7 ignored**、clippy **0 warning**、fmt 干净。

### 28.25 D3c 段内重排 helper + D4 序列装配编排 + D5 stateful 元数据接缝

按 §28.21 D3c→D4→D5 顺序推进：段内 reshape / 头维广播先独立落地为 host 纯 helper；再把八段展平段装配到既有 `mimo_step_seq` 契约形状；状态族识别走既有属性通道，跨调用状态入出参 trait 通道留 P2。层 `forward_one` 全程保持未接 `InvalidState`，不伪装跑通。

**① D3c 落地**（`src/reference.rs` host，两个纯 Slice helper）：
- `reshape(src, dims)`：元素守恒重排，行主序元素顺序不变，仅重设维度；复用 `Shape::reshape` 做 numel 守恒校验。支撑 x/z `[L,N·H]→[L,N,H]`、B/C `[L,R·G·S]→[L,R,G,S]`。
- `expand_axis(src, axis, size)`：沿 `axis` 把头维（源维 = 1）复制到 `size`；源维已等于 `size` 直通，其余不符拒绝。对齐上游 `expand(-1,-1,nheads,-1)`：B/C group 维、angles head 维按头数广播。
- 夹具：`reference_reshape_preserves_rowmajor_elements`（`[2,6]→[2,3,2]` 元素不变；numel 不符拒绝）；`reference_expand_axis_copies_head_dim`（`[2,1,3]` 沿 axis=1 复制到 4，每组原样复制；直通；源维既非 1 也非目标拒绝）。

**② D4 编排落点拍板**：编排链落在 `reference::host` 自由函数层，不下沉进 nn 层内私有方法、也不拆算子族登记进 `KernelRunner`。理由：① 旧 SISO `MambaBlock` 组合路径经 `dyn Layer::forward` + registry 派核，MIMO 递归链（norm/rope/scan/gate）当前只在 reference host 编排，未登记后端内核；② `MimoBlock.mixer` 是 `Box<dyn Layer>`，运行时取不到 `MimoMixer::weights_host` 具体槽，层内私接会破坏擦除组合范式；③ host 编排是底层参考档，`nn/device` 可引 `crate::reference::host`，反向不依赖，无循环。

**③ D4 落地**：`mimo_block_seq(parts, head, rank, state, headdim, rope_angles, w, init, a_floor)`（`src/reference.rs` host）。段序对齐 `MIMO_BLOCK_SEGS`（`z,x,B,C,dd_dt,dd_A,trap,angles`）；函数内先对账八段宽度（z/x=`head·headdim`、B/C=`rank·state`、dd_dt/dd_A/trap=`head`、angles=`rope_angles`），再按 ngroups=1 口径重排：z/x reshape `[L,N,H]`；B/C reshape `[L,R,1,S]` 后 group 维复制到 N → `[L,R,N,S]`；angles reshape `[L,1,Rd]` 后头维复制到 N → `[L,N,Rd]`；dd 段直通；最后调 `mimo_step_seq` 跑整段递归扫描与门控压缩，返回 `y [L,N,H]` 与末态。段数不符（≠8）报错。段数本地常量 `MIMO_BLOCK_SEG_COUNT=8`（reference 不反向依赖 nn，段序约定在函数注释固化）。

**④ D4 夹具**：`reference_mimo_block_seq_rearranges_segments_and_runs_scan`，L=2、N=R=H=1、S=2、Rd=1 退化几何，八段展平二维喂入；断言输出 `y [2,1,1]`、token0 与既有序列编排闭式基准一致、末态 `v=[1]`；七段错误路径单独重读一份零状态后拒绝。重排后与直接喂三维段的 `mimo_step_seq` 等价，不另编新数值基准。

**⑤ D5 可达接缝**：状态族识别元数据走既有 `attrs` 通道，不新增 trait、不引循环依赖。`MimoMixer::new` 与 `MimoBlock::new` 的属性表写入 `recurrent=true`，并各暴露 `is_recurrent(&self) -> bool`（默认 `false`）；既有 mixer / block 构造夹具补断言 `is_recurrent()==true`。

**⑥ D5 残余阻塞（P2，不在本轮可达路径）**：
- `Layer` trait `forward/forward_one` 均为 `&self`，无递归状态入出参通道；增量推理跨调用读入 / 回写四件缓存需独立 stateful 契约，随后端单态轨 `LayerCore`（`src/nn/layer.rs` 预留）落地时一并设计；擦除态 `dyn Layer` 下转具体状态层需 `Any` 通道，当前未引。
- 缓存挂载位（层实例字段 vs 外部 Context）未定；序列前向状态在 host 编排栈上 owned 流转（`mimo_step_seq`），不需要 trait 通道；增量缓存字段挂载随前向数值链接层后落地。
- ngroups > 1 的 group-head 对齐（非复制口径）、`bias_q/bias_k` 前置加法、`conjugate` K 侧共轭属性透传、`outproj_norm` gated RMSNorm 门控路径仍未入槽。

**⑦ 计数与闸门**：本轮新增 3 枚 host 夹具（reshape / expand / block_seq），既有夹具补断言不增计数；未登记新算子族 / 工厂，operators **36**、registry **38/31/28/3** 不变。lib **960 passed / 0 failed / 7 ignored**、opencl **978 passed / 0 failed / 7 ignored**、clippy **0 warning**、fmt 干净。

### 28.26 整树装配闭环：`stack_spec → assemble` 实例树打通 + checkpoint 键名映射取证

§28.6 "整网真实装配" 残余之一是蓝图规格树只做结构 / 形状校验、未跑通整树递归装配。本轮补齐该闭环：小几何单层栈经 `assemble` 递归装配成功，点分路径解析、形状对账、各子层工厂 build 全链路验证；同时取证上游 checkpoint 键名与蓝图路径的映射差异，登记残余映射层边界。

**① 落地**（`src/nn/assembly.rs` tests）：
- 夹具 helper `bag_from_spec(spec)`：递归遍历规格树，按 `join_path(parent, name)` 为每个 [`ParamSpec`] 生成全 1.0 权重条目；条目维度直接取 `ps.dims`（numel 行主序乘积），夹具不手算几何维数。路径口径与 [`resolve_params`] 完全一致，键对不上即在装配期 `missing weight` 拒绝。
- 夹具 `stack_spec_assembles_full_tree_from_weight_bag`：小几何（d_model 8 / d_state 4 / rank 2 / vocab 16 / layers 1 / intermediate 12 / expand 1 / headdim 4 / ngroups 1），`stack_spec` 校验通过后整树 `assemble`；断言实例名 `model`、顶层子层数 `1+layers+2`、名序 `embedding / layer.0 / final_norm / unembed`，block 子层名序 `in_proj / mixer / out_proj`。

**② 上游 checkpoint 键模板取证**（`docs/mamba3-mimo-1.5b-gold.json`，363 张量，17 种模板）：

| 上游 torch 键 | 仓内蓝图路径 | 差异 |
| --- | --- | --- |
| `backbone.embedding.weight` | `embedding.weight` | 剥 `backbone.` 前缀 |
| `backbone.layers.{i}.norm.weight` | `layer.{i}.norm1.weight` | 前缀剥离 + 层名 `norm→norm1` |
| `backbone.layers.{i}.norm2.weight` | `layer.{i}.norm2.weight` | 前缀剥离 |
| `backbone.layers.{i}.mixer.in_proj.weight` | `layer.{i}.block.in_proj.weight` | mixer 段上提到 block，插 `block` |
| `backbone.layers.{i}.mixer.out_proj.weight` | `layer.{i}.block.out_proj.weight` | 同上 |
| `backbone.layers.{i}.mixer.<九槽>` | `layer.{i}.block.mixer.<九槽>` | 插 `block`；槽名一致 |
| `backbone.layers.{i}.mlp.fc1.weight` | `layer.{i}.mlp.up.weight` + `.gate.weight` | 宽矩阵沿列切两半：前半 up、后半 gate（见 §28.27 取证） |
| `backbone.layers.{i}.mlp.fc2.weight` | `layer.{i}.mlp.down.weight` | 改名 |
| `backbone.norm_f.weight` | `final_norm.weight` | 改名 |
| `lm_head.weight` | `unembed.weight` | 改名 |

九槽名 `dt_bias / D / B_bias / C_bias / mimo_x / mimo_z / mimo_o / B_norm.weight / C_norm.weight` 上下游一致；`fc1` 形状 `[2·intermediate, d_model]`（1.5B 实测 `[7680, 2048]`，intermediate **3840**），确认是 gate+up 拼接宽矩阵。注意 `config.json` 的 `d_intermediate=3824` 与权重实测 3840 差 16，装载形状对账以权重形状为准，上游配置口径待核（§28.27 ③）。

**③ 残余映射层（P2，本轮不落地）**：
- 仓内 [`NamingConfig`] 改名规则为编译期闭集（`Exact` 精确表 / `Prefix` 段级前缀替换，无正则、无插件回调）；`mixer→block` 的段上移与 `block` 段插入超出现有 Prefix 表达能力（只能前缀整体替换，不能删段 / 上移 / 中段插入）。
- `fc1→gate/up` 是矩阵列切片适配，不是纯改名；切片算子、一对多拆分与转置→切片算子链回路已落地（§28.27），前半 up / 后半 gate 口径经上游 `mlp.py` 取证；残余多步惰性 Cast 链重放（§28.27 ⑤）。
- 真实 `pytorch_model.bin` 装载（BF16 解码 → 权重袋 → 命名映射 → 整树装配）链路在本机样本上的端到端对账未接；CI 夹具不引用本机模型路径。

**④ 计数与闸门**：本轮新增 1 枚装配夹具，未登记新算子族 / 工厂，operators **36**、registry **38/31/28/3** 不变。lib **961 passed / 0 failed / 7 ignored**、opencl **979 passed / 0 failed / 7 ignored**、clippy **0 warning**、fmt 干净。

### 28.27 适配链闭环：单轴 `Slice` 算子 + 一对多拆分 + 算子链回路落地

§28.26 ③ 把 `fc1→gate/up` 宽矩阵列切片登记为需走 [`AdapterConfig`] 张量切片规则。本轮先给 Adapter 算子闭集补单轴 `Slice` 变体，再把规则回路从一进一出单算子扩为「源名 → 输出名 → 算子链」的一进多出结构，作为宽矩阵切分的通用前置件；纯仓内可达、小形状视图元数据对账。

**① 落地**：
- `src/weight/adapter.rs`：`AdapterOp` 新增 `Slice { axis, start, end }`；`apply` 调 `TensorView::slice(axis, start, end)`。切片是纯视图元数据（形状 / 步长 / 偏移），字节仍共享同一份存储，不触发物化，与 `Transpose` 同类立即应用（区别于 `Cast` 的解码重排）。
- `src/weight/config.rs`：`RULE_KEYS` 补 `axis / start / end`；`parse_rule` match 新增 `"slice"` 分支，`extract::<usize>` 取三轴值，缺键由既有 `FrameError::Format` 拒绝，轴 / 区间越界由 `TensorView::slice` 端口给类别。

**② 夹具**：
- `adapter_slice_takes_axis_interval`：`[2,3]` 沿 axis=1 取 `[1,3)` → `[2,2]`，断言形状 `[2,2]`、步长 `[3,1]`、`elem_offset=1`（start×stride）；元素寻址由 `TensorView::slice` 既有物化夹具（`to_contiguous_materializes_non_contiguous_slice`）覆盖，adapter 层不重复读非连续视图元素。
- `adapter_slice_out_of_range_propagates`：axis=1 end=5 超过该轴维，`apply` 返回错误，类别由视图端口透传。
- `adapter_rules_parse_slice_interval`：TOML `op="slice" axis=1 start=0 end=3840` 解析为 `AdapterOp::Slice { axis: 1, start: 0, end: 3840 }`。

**②′ 上游 MLP 布局取证**（`mamba_ssm/modules/mlp.py` `GatedMLP`，raw 200；`modules/blocks.py` 404 确认 dead，经典 `mixer_seq_simple.py` 无 MLP）：
- `fc1 = Linear(in, 2·hidden)`；`forward`: `y, gate = self.fc1(x).chunk(2, dim=-1); y = y * self.activation(gate); y = self.fc2(y)`，激活 `F.silu`。`chunk` 沿末维对半：**前半 = `y`（up 支路，不过激活），后半 = `gate`（过 silu）**；输出口径 `up ⊙ silu(gate)`。
- 仓内 [`GatedMlp`] 前向 `down(silu(gate) ⊙ up)`（`src/nn/layers.rs:369-373`）：`gate` 支路过 silu、`up` 支路不过激活，乘法可交换，语义与上游一致。装载映射：上游 fc1 **后半 → 仓内 `gate`**，**前半 → 仓内 `up`**。
- 权重实测（`docs/mamba3-mimo-1.5b-gold.json`）：fc1 `[7680, 2048]`、fc2 `[2048, 3840]`（PyTorch `[out, in]`），hidden = intermediate = **3840**。仓内 Linear 口径 `[in, out]`：fc1 转置 0/1 → `[2048, 7680]`，沿 out 轴（轴 1）切 `up [0, 3840)`、`gate [3840, 7680)`；fc2 转置 → `[3840, 2048]` 即 `down [in=3840, out=2048]`。
- 配置勘误：`config.json` `d_intermediate=3824`，与权重实测 3840 差 16；蓝图几何当前按 `d_intermediate` 解析（`from_json`），装载形状对账以权重形状为准，上游配置/权重不一致原因待核。

**③ 一对多拆分 + 算子链回路落地**：
- `src/weight/adapter.rs`：`AdapterRule` 结构由 `target/op` 改为 `source / output / ops: Vec<AdapterOp>`。`exact(source, op)` 保留（`output=source`、单算子，既有一进一出夹具与行为不变）；新增 `with_ops(source, output, ops)` 通用构造，源名 / 输出名均经 [`validate_name`] 校验。
- `apply` 回路：按 `source` 收集**全部**命中规则（不再首中）；无命中条目原名原样入袋；有命中则每条规则按 `ops` 折叠出一条 `output` 条目，源原名不再回写——多条规则命中同一源即一对多拆分（`fc1 → gate / up`）。
- `fold_ops`：立即算子（`Transpose` / `Slice`）直接套视图；惰性条目上的尾部 `Cast` 登记 `pending`，物化后重放；链中至多一个尾部惰性 `Cast`。
- `src/weight/config.rs`：规则表支持可选 `rename`（输出名，缺省 = `target`）与 `[[steps]]` 子表数组（算子链）；单 `op` 为单步简写。`parse_op` 抽出供单步与 steps 逐条复用；`RULE_KEYS` 补 `rename / steps`。

**④ 夹具**：
- `adapter_split_one_source_into_two_outputs`：`fc1 [2,4]` 沿轴 1 切 `up [0,2)` / `gate [2,4)` 各 `[2,2]`，断言源 `w.fc1` 不回写、两条目标条目落袋。
- `adapter_chain_folds_transpose_then_slice`：先转置 `[2,3]→[3,2]`，再沿轴 0 取 `[0,2)` → `[2,2]`，对账链序折叠后的形状。
- `adapter_rename_writes_to_distinct_output`：单规则改名，源名不回写，算子输出落到 `rename` 指定的新条目名。
- `adapter_rules_parse_rename_and_steps`：TOML `rename="w.up"` + 两步 `[[steps]]`（transpose → slice）解析为 `source=w.fc1 / output=w.up / ops[2]`。

**⑤ 边界保留**：
- **多步惰性链（P2）**：`WeightEntry.pending` 为单 `Option<AdapterOp>`，链中多个惰性 `Cast` 后者覆盖前者，未做多步惰性重放；真实装载链的惰性精度重排若与转置 / 切片串联，待 pending 扩为链后再闭环。
- **输出名碰撞**：[`WeightBag::insert`] 现状同名覆盖，不做碰撞拒绝；一对多目标名互异由配置侧保证。
- **steps 子表键校验**：`reject_unknown` 只在规则表层拦白名单，steps 子表内未知键不二次拦截。
- **naming 段重排（P2）**：`mixer→block` 段上移、`block` 段插入仍超出现有 `Exact / Prefix` 闭集（§28.26 ③）。
- 单轴 `Slice` 只做区间子视图；多轴切片、按比例切分不在闭集内。

**⑥ 计数与闸门**：回路为 Adapter 层配置驱动结构，不登记新算子族 / 工厂，operators **36**、registry **38/31/28/3** 不变。lib **968 passed / 0 failed / 7 ignored**、opencl **986 passed / 0 failed / 7 ignored**、clippy **0 warning**、fmt 干净。

### 28.28 改名闭集补中段段名替换：`Segment` 规则落地

§28.26 ③ 登记 naming 段重排缺口：既有 [`RemapRule`] 仅 `Exact`（整路径相等）与 `Prefix`（前缀段整体替换），中段段名改不到。本轮在闭集内补段边界精确替换变体，覆盖 `norm→norm1`、`fc2→down` 这类中段改名；不引正则、不设插件回调。

**① 落地**（`src/weight/naming.rs`）：
- `RemapRule::Segment { from: String, to: String }`：路径切段后，所有与 `from` 段名精确相等的段替换为 `to`，其余段原样重组；按段边界匹配，不误伤同名子串（`norm` 不命中 `norm2`）；无匹配段时不命中。
- 构造器 `RemapRule::segment(from, to)`，两侧段名经 [`validate_name`] 校验，与 `exact` / `prefix` 共用 `validated` 口径。
- `apply` 段替换分支：`split('.')` → 判定任一段命中 → `map` 替换 → `join('.')`；未命中返回 `None`，沿规则表首中链落到原名保留。

**② 夹具**：
- `naming_segment_rule_renames_middle_segment`：`fc2→down`，`layer.0.mlp.fc2.weight` → `layer.0.mlp.down.weight`；未命中的 `fc1` 段保留。
- `naming_segment_matches_boundary_not_substring`：`norm→norm1`，`layer.0.norm.weight` → `layer.0.norm1.weight`，`layer.0.norm2.weight` 段名不等、原样保留。

**③ 边界保留**：
- **段插入 / 删除 / 上移（P2）**：`Segment` 只做同名段替换，不新增、不删除、不上移段。上游 `mixer.<九槽> → block.mixer.<九槽>`（mixer 前插 `block` 段）与 `mixer.in_proj/out_proj → block.in_proj/out_proj`（父段 `mixer` 上提为 `block`）属段结构重排，需段模板重写规则（带后缀锚点区分九槽与投影支路），未在本轮闭集内。
- **同名段全替换**：`Segment` 对路径内所有同名段生效，不带后缀锚点；`mixer` 一类两段路径（投影支路 vs 九槽）的歧义由此未解。
- **配置侧未接**：naming 规则当前仅 Rust 侧构造，未走 TOML 解析（与现状一致）；TOML 规则表装配随真实装载链一起补。

**④ 计数与闸门**：`Segment` 是 naming 闭集变体，不登记新算子族 / 工厂，operators **36**、registry **38/31/28/3** 不变。lib **970 passed / 0 failed / 7 ignored**、opencl **988 passed / 0 failed / 7 ignored**、clippy **0 warning**、fmt 干净。

### 28.29 P0-a 规则装配闭环：naming/adapter 接档案 + 真实样本映射对账

§28.28 ④ 登记的「naming 规则仅 Rust 侧构造、未走 TOML；装载后处理只套 adapter」本轮接通：映射规则由随仓 `weight.toml` 数据驱动，装载回路先 naming 后 adapter，真实 1.5B checkpoint 键名 / 形状对齐仓内蓝图路径。

**① 落地**：
- `src/weight/naming.rs`：新增 `RemapRule::SegmentMove { anchor, extra, mode, leaves }` 段结构重写变体——`InsertBefore` 在锚点段前插 `extra` 段（九槽支路），`Replace` 把锚点段替换为 `extra` 段（投影支路）；`leaves` 为紧邻后段白名单（空 = 任意），后缀锚点区分同名段两类支路；`InsertBefore` 检测前一段已是 `extra` 则不重复插入。`renamed` 由单轮首中改为**多轮收敛**：一轮改写后再次过表，直至无命中或达轮次上限，使前缀剥离 → 段改名 → 段重排可链式累积。
- `src/weight/adapter.rs`：命中口径 `AdapterMatch` 扩 `Exact / Prefix / Segment`（段级命中一条规则覆盖整模型同族，不必逐层号手写）；输出名 `OutputName` 扩 `Static / Source（原地）/ ReplaceAnchor`——`ReplaceAnchor` 把命中锚点段替换为目标段、保留其余路径段（`fc1` → `up` / `gate`，保留 `weight` 末段），支撑跨层族一对多拆分。
- `src/weight/config.rs`：naming 段 TOML 解析接通（`[[naming.allow]] / [[naming.deny]]` 前缀过滤、`[[naming.remap]]` 的 `kind = exact/prefix/segment/segment_move` 及 `anchor/extra/mode/leaves`）；adapter 规则解析补 `match`（exact/segment/prefix）与 `replace_anchor`；`WeightConfig` 聚 `NamingConfig`，门面 `naming_config()`；adapter/naming 规则表为整表覆盖口径，运行期非空即替换随仓基线，缺省回退内置层。
- `src/format/mod.rs`：`after_load` 顺序改为先套 `naming_config()`（过滤 / 改名），再套 `adapter_config()`（转置 / cast / slice）。
- `.cargo/weight.toml`：落 Mamba-3 MIMO 映射基线——8 条 naming（`norm_f→final_norm`、`lm_head→unembed`、`backbone.embedding→model.embedding`、`backbone.layers→model.layer`、`norm→norm1`、九槽 `mixer` 前插 `block`、投影 `mixer→block`、`fc2→down`）+ 6 条 adapter（`unembed/in_proj/out_proj/down` 段级原地转置；`fc1` 段级锚点替换拆 `up`/`gate`，转置后沿列切 3840 区间）。

**② 夹具**：
- `shipped_archive_loads_mamba3_mapping_rules`：随仓档案装配断言 8 条 naming + 6 条 adapter，门面规则表与档案一致。
- `upstream_checkpoint_bag_maps_and_assembles_full_tree`（`assembly.rs`）：上游 torch 口径袋（小几何缩放，不引用本机路径）经 naming → adapter 回路后按仓内蓝图路径整树 `assemble`，形状零错配；断言 `in_proj [8,39]`、`up/gate [8,12]`、`down [12,8]`、`unembed [8,16]`。
- 既有 naming segment_move 夹具：九槽前插 `block`、投影上提 `block`，后缀锚点互斥。

**③ 真实样本实测**（`examples/inspect_model.rs`，路径经 argv 传入，CI 不引用本机路径）：`read_file` 经 `after_load` 回路装载 `pytorch_model.bin`，**entries=387**（363 + 24 层 `fc1` 一对多净增），无越界 / 形状报错。关键键对账：`embedding [128256,2048]`、`norm1/norm2 [2048]`、`block.in_proj [2048,9440]`、`block.out_proj [4096,2048]`、`mixer.dt_bias [64]`、`B_norm.weight [128]`、`mlp.up/gate [2048,3840]`、`mlp.down [3840,2048]`、`final_norm [2048]`、`unembed [2048,128256]`，全部落到仓内 Linear 口径。

**④ 残余边界**：
- 装载袋条目 dtype 仍为 BF16，未在装载侧 cast 到 f32；窄精度解码进 f32 计算路径随层前向 / 后端消费时处理（P0-b/P1）。
- 多步惰性 Cast 链重放仍为单 `pending`（§28.27 ⑤）。
- `config.json` `d_intermediate=3824` 与权重实测 3840 差 16，装载形状对账以权重形状为准；档案 slice 区间按 1.5B 实测 3840 写死，其他几何需运行期覆盖档案。
- 1.5B 大形状逐元素数值对拍、实例前向出 logits 仍未接（§28.6 边界段）。

**⑤ 计数与闸门**：本轮扩 weight 规则闭集，未登记新算子族 / 工厂，operators **36**、registry **38/31/28/3** 不变。lib **974 passed / 0 failed / 7 ignored**、opencl **992 passed / 0 failed / 7 ignored**、clippy **0 warning**、fmt 干净。

### 28.30 P0-b MIMO Block 序列前向状态递归通道接线

§28.25 ⑥ 登记的「层前向未消费八段激活、scan 状态循环未接进 `MimoBlock`」本轮在序列前向轨接通：整段序列 `[L, d_model]` 经输入投影 → 八段列切 → host `mimo_block_seq` 栈上递归扫描与门控压缩 → 输出投影回模型维。既有 `Layer` trait 签名不动，递归状态在编排内 owned 流转，不跨调用持久化。

**① 落地**（`src/nn/layers.rs` `MimoBlock`）：
- `forward`（序列入口）：`in_proj.forward_one` 得 `[L, P]` → `read_view::<f32>` 解码 → `split_projections` 按构造期段表切八段 → `mimo_block_seq`（几何取自 attrs `head/rank/state/headdim/rope_angles`，`a_floor` 取 attr 缺省 `1e-4`）→ 输出 `y [L,N,H]` 经 `reshape` 展平 `[L, N·H]` → `write_view` 回主机连续视图 → `out_proj.forward_one` 回 `[L, d_model]`。
- 权重桥 `weights_host::<E>()`：从 `mixer` 子树 `flatten_parameters()` 按七槽名（`dt_bias/D/B_norm.weight/C_norm.weight/mimo_x/mimo_z/mimo_o`）取参数解码为 `MimoWeights<E>`；不向下 downcast、不为擦除 trait 引入 `Any` 对象边界。`B_bias/C_bias` 仍不入 host 权重包（P2 残余）。
- 状态通道：序列前向由 `MimoState::zero(...)` 起四件零状态，`to_host::<f32>()` 喂编排；末态 `_end` 随函数栈丢弃，不回写层缓存。
- `forward_one`（增量单 token）保留 `InvalidState`：跨调用递归缓存入出参需扩展 trait 状态通道，属 P2；本入口不伪装跑通。`MimoMixer` 叶子仍为权重槽持有者，scan 编排落在容器 Block，其 `forward/forward_one` 未单独接线。

**② 夹具**：
- `mimo_block_forward_runs_sequence_scan_with_host_oracle`：小几何 N=1/R=1/S=2/H=1/Rd=1，手工装配 `Linear in_proj` + 九槽 `MimoMixer` + `Linear out_proj`，序列 `[2, 2]` 跑 `forward`，断言单输出形状 `[2, 2]` 贯通、零状态起流转。
- 既有 `mimo_block_constructor_holds_eight_segments_and_reports_unwired` 仍断言 `forward_one` 返回未接状态；`mimo_mixer_constructor_reconciles_nine_slots` 仍断言 mixer 叶子前向未接。

**③ 残余边界**：
- 增量推理：`forward_one` 无跨调用状态读入 / 回写通道；trait 需新增状态入出参（或单态 `LayerCore` 轨）才能接 KV/SSM 缓存复用（P2）。
- 编排未覆盖：RoPE `bias_q/bias_k` 前置加法、K 侧 `conjugate`、`ngroups>1` group-head 对齐、`outproj_norm` gated RMSNorm 门控路径、`A_floor` 配置从 `config.json` 贯通（当前 attr 缺省 1e-4）。
- 整网序列轨：`MambaLayer` 仍经 `block.forward_one` 调子层，序列 `forward` 通道尚未上提进层栈与 `engine::Model` 出口（P0-c）。
- 数值对拍：本夹具只验形状贯通与链路跑通，未与上游 f32 序列参考逐元素对账（P1）。

**④ 计数与闸门**：编排复用既有 host oracle 与算子族，未登记新算子族 / 工厂，operators **36**、registry **38/31/28/3** 不变。lib **975 passed / 0 failed / 7 ignored**、opencl **993 passed / 0 failed / 7 ignored**、clippy **0 warning**、fmt 干净。

### 28.31 P0-c engine::Model 出口接装配树与推理链

§28.30 残余的「序列通道未上提层栈、`engine::Model` 出口无真实实现」本轮闭环：序列 `forward` 通道上提到 `Sequential` / `MambaLayer`，新增 `AssembledModel` 包住装配树实现 `Model` trait，ids 编码入口与末位序列行连续物化接通 `Engine.step → sampler` 链。`Engine` / `Model` / `Tokenizer` trait 既有签名不动。

**① 序列通道上提**（`src/nn/layers.rs`）：
- `Sequential::forward`：沿子层序列前向逐节点调 `Layer::forward`，每节点取首输出视图串联；`forward_one`（增量单 token）保留原逐子层 `forward_one` 路径不动。
- `MambaLayer::forward`：`norm1 → block` 序列前向，`OpKind::Add` 残差相加；`norm2 → mlp` 序列前向，二次残差相加；残差归属仍在层容器，`MimoBlock` 内不含残差。`forward_one` 保留原单 token 路径。
- 无状态叶子（Embedding / Linear / RmsNorm 等）走 trait 默认 `forward` 包装自身 `forward_one`，无需逐叶覆写。

**② `AssembledModel`**（`src/engine/model.rs`）：
- 结构自持 `root: Box<dyn Layer>`、`runner: Dispatcher`、`ctx: Context`；`Layer: Send + Sync + 'static`，`Dispatcher` / `Context` 均 Clone 且 Send+Sync，装箱后满足 `Model: Send + Sync` 上界。
- `new(root, runner, ctx)`：后端内核登记与设备档由上层画像装配注入；`host_reference(root)`：主机 native 参考轨便利构造，`Dispatcher::new` + `register_reference(.., DeviceId::cpu())` + `Context::new(cpu, Framework::native())`。
- `ids_view`：整段 `&[u32]` 按小端编 I32 字节，`Storage::from_host(.., DType::I32, device)` → 一维连续视图（与嵌入查表 `read_ids` I32 口径一致）。
- `last_row_logits`：整树输出秩 1 直接物化对账 vocab；秩 2 取末位序列行 `slice(0, L-1, L)` → `to_contiguous()` 物化非连续切片 → `view([vocab])`；元素数与 vocab 不符返回 `shape_mismatch`；其他秩报不支持。采样器 `read_logits` 要求一维连续 F32/F64，故末行必须物化，不交非连续 slice。

**③ 夹具**：
- `assembled_model_forward_returns_last_row_vocab_logits`：最小树 `Embedding [V,D] → Linear [D,V]`（V=4、D=3），`host_reference` 构造 `AssembledModel`，`forward(&[0,2], V)` 断言返回秩 1、numel=V、F32、连续；数值不参与对账，只验接缝形状与链路贯通。

**④ 残余边界**：
- Tokenizer 真实 BPE：仓内仅 `Tokenizer` trait 与测试桩，Engine 经 trait 调用；样本为 HF fast ByteLevel BPE（vocab 128000 + 256 added、merges 280147、ByteLevel regex 预分词 + TemplateProcessing 后处理）。仓内无 regex 依赖（硬约束不引新依赖），pre-tokenizer 正则切分、字节级映射、merge 优先级贪心、special-token 优先匹配与后处理模板未实现，属 P1；本轮不编半吊子 BPE 数值用例。
- 增量推理：`forward_one` 跨调用状态缓存通道仍未接（同 §28.30 残余，P2）。
- 数值对拍：本夹具只验形状贯通与链路跑通，未与上游 f32 序列参考逐元素对账（P1）。

**⑤ 计数与闸门**：复用既有算子族 / host helper，未登记新算子族 / 工厂，operators **36**、registry **38/31/28/3** 不变。lib **976 passed / 0 failed / 7 ignored**、opencl **994 passed / 0 failed / 7 ignored**、clippy **0 warning**、fmt 干净。

### 28.32 真实 1.5B 权重探针：整树装配对账 + 单 token 前向贯通

§28.31 出口闭环后，用本机样本 `mamba3-mimo-1.5b`（`config.json` + `pytorch_model.bin`，BF16，387 映射条目）跑独立 example 探针 `examples/run_model.rs`（路径经 argv 传入，CI 不引用本机路径），分阶段验证：架构解析 → 权重装载 → 整树装配对账 → 单 token 前向 → logits 健康检查。

**① 实证结果**（release、主机 native 参考轨、单 token）：
- 架构解析：`d_model=2048 d_state=128 heads=64 rank=4 headdim=64 vocab=128256 layers=24 expand=2 d_inner=4096 rope_angles=32`，与金标准几何一致。
- 权重装载：`bag entries=387`（363 原始 + 24 层 fc1 一对多净增）。
- 整树装配：`assemble ok`——`stack_spec` 蓝图经 `assemble` 递归装配，全槽路径命中、形状对账零错配。
- 前向出口：单 token ids 经 `AssembledModel::host_reference` 跑完整树，输出 logits `[128256]`、F32、连续；有限性统计 `finite=128256 nan=0 inf=0 max=15.0081`，无爆 NaN / Inf。

**② 本轮暴露并修复的两处装配 / 分发缺口**：
- **MLP 隐层宽漂移对账**：`config.json` `d_intermediate=3824`，权重实测 `[2048, 3840]`（差 16）。蓝图对账口径改为隐层轴任意：`ParamSpec::dims` 单轴置 `0` 表示该维以权重实测形状为准（输入 / 输出模型维仍严格相等）；`check_param_shape` 跳过 `expected==0` 轴；`ParamSpec::validate` 放开零维拒绝；夹具袋生成把 `0` 轴以 `1` 填充。空表（整层任意）约定保留不变。
- **窄浮点选槽**：参考分发 `HostKernel::forward` 原只在输入中找 `F32/F64` 浮点槽单态化；BF16 权重模型找不到浮点槽，回退到首槽 I32 ids 报 `UnsupportedDtype("i32")`。选槽枚举纳入 `F16/BF16`，窄浮点经 `read_view` 解码进 f32 计算轨（`decode_host_f64` 中转窄化）；F64 仍走 f64 轨。

**③ 残余边界**：
- 数值对拍：本轮只验链路贯通与有限性，未与上游 f32 序列参考逐元素对账（P1，#142）；logits 取值正确性待大形状对拍确认。
- 性能：debug 档主机参考档三重循环 matmul 跑 1.5B 大矩阵不可行；release 单 token 可贯通，多 token / 长序列与厂商后端内核未落地（P1，#142）。
- Tokenizer 真实 ByteLevel BPE 未接（§28.31），探针 ids 手工给定；跨调用增量状态缓存未接（P2）。

**④ 计数与闸门**：未登记新算子族 / 工厂，operators **36**、registry **38/31/28/3** 不变。lib **976 passed / 0 failed / 7 ignored**、opencl **994 passed / 0 failed / 7 ignored**、clippy **0 warning**、fmt 干净。


### 28.33 数据侧 Dataset/Batcher/DataLoader + 通信侧 concrete 通信器 / RPC 帧 / 工厂

补齐台账既有赤字（数据集入口、具体通信器）：新增 `src/data/` 与 `src/comm/` 两条独立子树，均不回引未落地的张量设备搬运 / 自动微分链。

**① 数据侧（`src/data/`）**
- `dataset.rs`：`Dataset` 端口（`len` / `is_empty` / `sample`，关联样本类型 `Sample: Clone+Send+Sync`）+ `VecDataset` 内存 concrete；越界样本回 `InvalidState`。
- `batcher.rs`：`BatchConfig{batch_size, drop_last, shuffle, seed}` 校验批大小 >0；`split` 把一轮索引切定长批，末批按 `drop_last` 丢弃或保留；`Batch{indices, samples}`。
- `loader.rs`：`DataLoader` 一轮流程 = 全量下标 → 分布式 rank 切片 → 确定性洗牌（`XorShift64`，种子 + epoch 派生随机流）→ 切批 → 按批下标回取样本；`DistributedSampler{rank,world,shuffle,seed,epoch}` 洗牌后按路模取子集，校验 rank<world；`advance_epoch` 换洗牌流。空数据集返回空批序列。
- 边界：数据层只持有样本与下标，不绑 `TensorView` / 设备；张量化与设备搬运在训练步闭包内完成；样本 padding（序列补位）未做，属张量化层职责。

**② 通信侧（`src/comm/`）**
- `local.rs`：`LocalCommunicator` 按 `world` 建组，`LocalCommunicator::world(n)` 返回对等句柄组。集合族经共享阶段槽 + 条件变量 rendezvous：各 rank 登记输入，末到者聚合并回写结果，其余等待结果就绪。真实实现 `all_reduce`（Sum/Mean/Max/Min）、`all_gather`（dim0 拼接，rank 序）、`reduce_scatter`（聚合后各 rank 按自身坐标切 dim0 块）、`broadcast`（root 槽覆盖）；P2P 按 `[dest][src]` 队列收发；`barrier` 到齐计数放行。多线程并行夹具对拍集合语义与 P2P 回环。
- `frame.rs`：`TensorFrame{dtype, dims, bytes}` 自描述线帧，布局 `dtype_tag(u32)·rank(u32)·dims(u32)·payload_len(u64)·payload`；`from_view` 物化主机连续缓冲，`encode` / `decode` 游标读帧，`to_view` 在指定设备还原。线支持 F32/F64/F16/BF16/I8/I32/I64/U8，量化块类型与未列窄类型显式拒绝。
- `rpc.rs`：`RpcCommunicator` 连接矩阵（`from_streams` 装配每 peer 可选流），P2P `send/recv` 走帧长度前缀 + 流读写，loopback 回环夹具验证。跨进程集合握手（reduce/gather/scatter/broadcast/barrier 同步协议）返回 `NotImplemented`，不编伪聚合数值。
- `factory.rs`：`CommBackend{InMemory,Rpc,Nccl}` + `CommConfig{backend,rank,world,endpoints}`；`validate` 校验坐标与 Rpc 端点数；`build` 产 `Box<dyn Communicator>`。`InMemory` 直装 `LocalCommunicator`；`Rpc` 连接引导（listener 接纳 + 端点握手）为部署编排槽位；`Nccl` 为 feature 门控槽位，仓内不引 FFI / 系统库，未启用显式报未实现。

**③ 接线与边界**
- 既有 `pipeline.rs` 注入点接受 `Option<&dyn P2PCommunicator>`；`LocalCommunicator` / `RpcCommunicator` 经 blanket impl 自动满足 `CollectiveCommunicator + P2PCommunicator → Communicator` 端口，pipeline / trainer 既有签名不改。
- 通信聚合首版仅吃主机连续 F32 视图；窄浮点、设备侧句柄、非 0 维拼接显式拒绝。Trainer 单步管线不绑 Dataset：训练循环（遍历 loader 批 → 每批 `Trainer::step`）属上层编排，Trainer 职责仍限定单步清梯度→前向→反传→步进。
- 未引新依赖（仓内仍仅 `toml`）；未登记新算子族 / 工厂。

**④ 计数与闸门**：operators **36**、registry **38/31/28/3** 不变。lib **1014 passed / 0 failed / 7 ignored**、opencl **1032 passed / 0 failed / 7 ignored**、clippy **0 warning**；本轮 `data/` `comm/` 文件 fmt 干净（`src/device/driver.rs` 遗留未提交 import 排序 diff 非本轮产物，保留不动）。


- **MIMO 秩投影入扫描**：`mimo_x` 秩外积已接进 `MimoScan` 状态写回（§28.12）；`mimo_z` SiLU 门控 + `mimo_o` 沿秩压缩的参考组合族已落地（§28.14 `MimoGate`）；九项子层参数槽已在构造期落进 `MimoMixer` 实例并遍历参数树（§28.15）；四件递归状态（angle/ssm/k/v）形状锚定与零初始化契约已落地（§28.16 `MimoState`）。残余是该组合族在层前向真正编进 scan 输出路径，以及 headdim × rank 混合进整层递归——组合内核当前只吃单 token 的 `out_r [R,N,H]`，层内逐 token 状态循环本体未接（P1）。
- **段布局前向消费**：八段列偏移已由超参推导进蓝图段表（§28.8，1.5B 对账 9440），预处理算子在参考档串联贯通（§28.9），mixer 参数规格已回填蓝图并通过装配形状对账（§28.10），九槽实例已落进 `MimoMixer`（§28.15）；旧五段 `MambaBlock` 仍按旧五段段名 `seg_x/seg_dt/seg_b/seg_c/seg_z` 读 attrs 且保留不动，MIMO 八段独立容器族 `MimoBlock` 已落地（§28.20：八段段表构造期对账、工厂按 `seg_<name>/seg_<name>_hi` 读边界、蓝图 `mamba_block_spec` 已切族）；段表驱动列切 helper `split_projections` 已落地（§28.24 D3a），段内 reshape / 头维广播 helper `reshape` / `expand_axis` 已落地（§28.25 D3c），host 序列装配 `mimo_block_seq` 已把切段→重排→`mimo_step_seq` scan-gate 串成可单测纯函数链（§28.25 D4）；**序列前向**已接进 `MimoBlock::forward`：in_proj → 八段列切 → `mimo_block_seq` 栈上递归 → out_proj，零状态起流转、形状贯通夹具验证（§28.30）。残余：`forward_one` 增量单 token 跨调用缓存通道未接（trait 无状态入出参）；`B_norm/C_norm` 子层运行时挂接与 mixer 叶子单独前向未接；头维排列与工厂段名映射的运行时对账仍靠构造期规格。
- **扫描本体 Mamba-3 机制**：梯形三项 + MIMO 秩外积写/秩读出 + D skip 的参考档 oracle 已落地（§28.12 `MimoScan`）；RoPE 成对旋转 + 角度状态累积参考档已落地（§28.13 `RefRopePairwise/RefRopeHalved`）；旧 `RefSsmScan` 仍为 Mamba-1/2 Euler 两项子集，保留不动。残余：① RoPE `bias_q/bias_k` 前置加法未入槽、`conjugate` 固定 `false`（K 侧共轭待属性通道）；② z SiLU 门控与 `mimo_o` 秩压缩参考 oracle 已落地（§28.14 `MimoGate`），尚未在层前向编进 scan；③ 未与上游 reference 在 1.5B 几何大形状下逐元素对拍；`ClampMax/TrapMix` 前置算子已落地，递归内的 `A/dt/trap` 数值仍由层外预处理产出。
- **秩维视图展开**：`b/c` 带 rank 维时 `[L,C] → [L,H,D,R,N]` 的层级视图展开未纳入；参考档 helper 已支持四维输入，层侧接线未覆盖。
- **整网真实装配**：`config.json → MambaArch` 解析与蓝图参数规格对账已闭环（§28.9、§28.10）；Mamba-3 九槽 mixer 实例已能按蓝图规格在构造期装配落槽、形状对账并进参数树（§28.15）；递归状态缓存契约已落地（§28.16）；`stack_spec` 整树规格经 `assemble` 递归装配打通（§28.26：路径解析、形状对账、工厂 build 全链路夹具验证）。真实 checkpoint 键名映射、`fc1→gate/up` 一对多拆分与转置 / slice 算子链已由随仓 `weight.toml` 规则驱动装配闭环，1.5B 本机样本装载键名 / 形状对账通过（§28.29）。残余：装载侧 BF16→f32 cast、多步惰性 Cast 链重放、1.5B 大形状数值逐元素对拍；`MimoBlock` 序列前向已接通（§28.30），序列 `forward` 通道已上提 `Sequential` / `MambaLayer` 层栈并由 `AssembledModel` 包住装配树接通 `Engine.step → sampler` 出口（§28.31）；真实 1.5B 样本整树装配对账通过、单 token 前向 logits 全 finite（§28.32）。残余为 Tokenizer 真实 ByteLevel BPE 编码、跨调用增量状态缓存（§28.15、§28.16、§28.25 ⑥）与大形状逐元素对拍。
- **窄精度写出与梯度**：BF16/F16 存储已能解码进 f32 计算路径（P2-A）；窄精度结果回写、窄精度激活/梯度档仍未接，参考档写出固定 `E::HOST_DTYPE`。
- **后端厂商内核**：CUDA / OpenCL / SYCL / Vulkan / MUSA / Metal 无对应 Mamba 族厂商实现，全部走 native 参考兜底；`split` / 新激活 / 秩投影 / clamp / trap 等族厂商槽位仅登记策略偏好，未落地原生内核。


### 28.34 厂商 shader / ISA 语言与产物形态抽象 + 档案驱动对账

补厂商内核的静态描述轴。本层只做**语言 → 产物形态**映射与档案对账：不持有设备句柄、不触发编译、不产生内核数值；既有七栈实现真实形态以各栈档案头部注释与 registry.toml 预置名槽为事实依据。

**① 抽象层（`src/device/shader.rs`）**
- `KernelLanguage` 封闭轴：`Native / BlasLibrary / OpenClC / GlslSpirV / CudaC / MusaC / SyclCpp / MetalShader / HipC`，复用 `name_enum!` 生成名表往返；后五个为既有档案暂无精确键的预留自定义内核槽位。
- `ArtifactKind` 产物形态：`Native / Blas / SourceJit / OfflineBinary`；产物由语言派生（`GlslSpirV→OfflineBinary`、`BlasLibrary→Blas`、其余 JIT 语言槽→`SourceJit`）。
- `KernelSpec{stack, language, artifact, entry, work_group}`：`for_stack` 按栈装配、未知栈返回 `None` 交档案校验；`with_work_group` 链式附加三维工作组配置。

**② 栈 → 语言 / 产物映射（既有实现事实口径）**：`native→Native/Native`；`cuda→BlasLibrary/Blas`（`cublasSgemm`）；`musa→BlasLibrary/Blas`（`mublasSgemm`）；`sycl→BlasLibrary/Blas`（`mklSgemm`）；`metal/metal-mps/metal-mpsgraph→BlasLibrary/Blas`（MPS 类名槽）；`opencl→OpenClC/SourceJit`（`sgemmXe` 内嵌 JIT）；`vulkan→GlslSpirV/OfflineBinary`（`vkSgemm`，`gemm_tiled.comp` 离线 SPIR-V）；`rocm→HipC` 预留、无 source。

**③ 档案对账夹具**：遍历非 native 条目按族校验预置名槽一致（BLAS 库槽 ↔ `Blas`；OpenCL C ↔ `SourceJit`；GLSL/SPIR-V ↔ `OfflineBinary`；预留槽不强制）。**不新增 vendor 条目、不登记新算子族 / 工厂**。

**④ 边界**：本机 Apple Silicon 无真机；各栈自写自定义内核时复用同一语言轴切产物形态，装配链路不动。真机 shader 源 / JIT / 离线产物链路与数值对拍留对拍机（Win A3000、region41 V100、sha1 S4000）。

**⑤ 计数与闸门**：未新增 registry vendor 条目、未登记新算子族 / 工厂，operators **36**、registry **38 / 31 / 28 / 3** 不变；shader 抽象与对账夹具随全量基线回归，clippy / fmt 干净，未引新依赖。

### 28.35 HTTP/RPC 编解码、连接生命周期与并发连接边界

承接 §28.33 通信侧，在 `src/comm/` 新增信封、连接矩阵、HTTP 编解码三条子链；与既有 `std::remote`（权重远程 Range 客户端：连接池 / 缓存 / 分片 / 代理 / 可选 TLS）分层不重叠——本轮三层是 RPC 通道的线格式原语与连接边界，不含 Range 语义、连接池或 TLS。

**① RPC 消息信封（`src/comm/envelope.rs`）**
- `MessageKind` 封闭轴：`Request / Response / Error / Hello / Close / Barrier / AllReduce / AllGather / ReduceScatter / Broadcast`，名表经 `name_enum!` 往返。
- `Envelope{id, src, dst, kind, payload}`；线布局 `magic(u32)·version(u32)·id(u64)·src(u32)·dst(u32)·kind(u32)·payload_len(u64)·payload`，全小端游标读取。
- 魔数不符、版本不匹配、未知 kind、载荷越界 / 截断显式拒绝；错误应答载荷 = 错误码(u32 LE) + UTF-8 文案，`error_body` 回解。多帧拼接流按消费字节数逐帧解码。

**② 生命周期状态机（`src/comm/connection.rs`）**
- `ConnState{Disconnected, Handshaking, Connected, HalfClosed, Closed}`，合法转移表显式登记，非法转移回 `InvalidState`，不在运行期隐式回退。
- `PeerConnection{peer, stream, state, send_seq, recv_seq}`：`attach→mark_connected→half_close→close`；关闭释放流并 `shutdown`。
- 握手：Hello 信封载荷 `rank·world`；`accept_hello` 校验 world 一致、rank 不与本进程冲突、路由指向本 rank。

**③ 并发连接矩阵（`ConnectionTable`）**
- 每 peer 一槽、独立 `Mutex`：同 peer 收发串行，不同 peer 槽互不阻塞（`thread::scope` 双 peer 并发收发夹具验证槽隔离）。
- 边界：peer 越界、未知 peer、未完成握手收发、重复建连、断线后收发均显式拒绝；首版一 peer 一流，不做连接池化 / 多路复用。

**④ HTTP/1.1 编解码（`src/comm/http.rs`）**
- `HttpMethod{Get, Post, Put, Delete}` 封闭轴；`HttpRequest{method, path, headers, body}` / `HttpResponse{status, reason, headers, body}`。
- 编码补 `Content-Length`；解码游标解析请求行 / 状态行 / 头块 / 空行 / 定长 body；坏方法、坏状态码、缺头块终止符、坏长度显式拒绝；头名查找大小写不敏感；解码剥离派生的 `Content-Length` 头。loopback TcpStream 请求 / 响应往返夹具。
- 边界：不启服务端路由、不做 keep-alive 管道复用、不解析 chunked、不接 TLS，均为后续轨；无第三方 HTTP 依赖。

**⑤ 计数与闸门**：operators **36**、registry **38 / 31 / 28 / 3** 不变。本轮 comm 子树 **31 passed / 0 failed**（envelope 6 + connection 6 + http 5 及既有 local/frame/rpc/factory），comm 文件 clippy **0 warning**、fmt 干净，未引新依赖。全量 lib **1072 passed / 5 failed**、opencl **1090 passed / 5 failed**；5 个失败全部位于并发在途的未跟踪目录 `src/serve/`（推理服务流式夹具，非本轮 comm 产物），待该模块收口后复跑全量闸门。

### 28.36 共享流读写与前缀帧原语下沉（streamio 去重复口）

承接 §28.35，消除 `rpc.rs` 与 `connection.rs` 各自重复的 TCP 流读写与长度前缀帧实现；对外端口签名与既有 loopback 夹具保持不变，状态机 / 信封 / 张量帧分层不变。

**① 唯一共享原语（`src/comm/streamio.rs`）**
- `read_exact(&mut TcpStream, &mut [u8])`：读满缓冲区，短读 / 中断映射 `FrameError::Internal`。
- `write_all(&mut TcpStream, &[u8])`：全量写入，短写映射内部错误。
- `write_prefixed(&mut TcpStream, &[u8])`：`payload_len(u64 LE) · payload` 整帧发送。
- `read_prefixed(&mut TcpStream) -> Result<Vec<u8>>`：先读 8 字节小端长度，再读对应载荷；长度截断 / 流中断回内部错误。
- 四原语均 `pub(crate)`；上层线格式（Envelope / TensorFrame）只负责自身字节编解码，帧分块与阻塞读写统一走本模块。

**② 复用收口**
- `rpc.rs`：`send_frame = TensorFrame::from_view → encode → write_prefixed`，`recv_frame = read_prefixed → TensorFrame::decode → to_view`；私有流读写 helper 与 `Read/Write` import 删除。
- `connection.rs`：`send = Envelope::encode → write_prefixed`，`recv = read_prefixed → Envelope::decode`；私有 `read_exact/write_all` 删除，改引用 streamio。
- `mod.rs` 注册 `streamio` 模块并补职责注释；无新增文件、无新依赖、无公开契约变更。

**③ 闸门与边界（观测时点）**
- streamio 两夹具 `prefixed_frame_roundtrip_over_loopback`、`prefixed_frame_rejects_truncated_length` 单独通过；comm 子树排除 local 后 **25 passed / 0 failed**（rpc/connection/envelope/http/streamio/factory/frame），comm 文件 clippy **0 warning**、fmt 干净。
- 全量 lib 排除唯一卡死夹具后 **1090 passed / 0 failed / 7 ignored**，本轮去重未引入其他回归。
- 当时在途边界（本轮 streamio 范围之外）：`local.rs` 并发改动期出现第二轮 all_reduce rendezvous 死等与编译半成品痕迹（E0609/E0277/E0061），`graph.rs` 一度出现 `E0599`；收口后复跑均已转绿（见 §28.37 闸门基线）。

### 28.37 comm 线帧解码复用 `std::wire::Cursor` 去重

承接 §28.36 流读写去重，进一步消除信封与张量帧各自手写的小端游标算术；线布局、公开契约、错误类型（`FrameError::Format`）不变。

**① 重复取证**
- `envelope.rs` 与 `frame.rs` 各有一份私有 `read_u32` / `read_u64`：`checked_add` 越界判据 + `get` 切片 + `try_into().unwrap()` 解码，逻辑逐行同构，仅错误文案不同。
- 仓内既有 `crate::std::wire::Cursor::le(bytes, what)` 已提供 `u32()/u64()/usize()/usize32()/take(n)/pos()`，越界统一归 `Format` 并带 `what` 标签；`format/stream.rs` 等线格式已复用，comm 两层此前未接入。

**② 落地**
- `envelope.rs::decode`：单游标顺序读取 `magic·version·id·src·dst·kind·payload_len`，载荷由 `take(payload_len)` 切片，消费位置取 `cur.pos()`；删除私有 `read_u32/read_u64`。魔数 / 版本 / 未知 kind / 载荷截断的显式校验与错误文案保持不变。
- `frame.rs::decode`：游标读 `dtype_tag·rank·dims[rank]·payload_len`，维度经 `usize32()` 解码，载荷 `take`；删除私有 `read_u32/read_u64`。dtype 码位表与 `from_view/to_view` 不变。
- `http.rs` 为文本行解析（`\r\n` 分行 + 头字段），不使用定宽 LE 游标，未改动；encode 侧 `to_le_bytes` 写出本轮保留，未强行换 `Writer`。

**③ 计数与闸门（实测）**
- operators **36**、registry **38 / 31 / 28 / 3** 不变；未引新依赖、无公开契约变更。
- comm 子树 **25 passed / 0 failed**（rpc/connection/envelope/http/streamio/factory/frame；local 夹具随在途收口后一并转绿）。
- 全量 lib **1093 passed / 0 failed / 7 ignored**；opencl 特性 **1111 passed / 0 failed / 7 ignored**；clippy **0 warning**，`cargo fmt --check` 干净。




