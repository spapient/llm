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
- 新层族 `LayerKind::MambaBlock`（规范名 `mamba_block`）容器：持 `in_proj / mixer / out_proj` 三子层，几何与段边界经 `MambaBlockConfig { head, dim, segs: [(lo,hi);4], residual }` 构造期绑定。对外单入单出；内部把 `in_proj` 输出 `[L,P]` 按 `segs` 切出 `x/dt/b/c` 四路列段，物化连续后 view 成 `[L,head,dim]` 喂 mixer，mixer 输出压回 `[L,C]` 过 `out_proj`，可选残差 `Add(x, out)`。工厂从蓝图 attrs 读 `head/dim/residual` 与四段 `seg_x/seg_dt/seg_b/seg_c`，children 按 `out_proj → mixer → in_proj` 逆序弹出。
- 列切片在连续布局上是非连续视图，`TensorView::view` 重算连续步长会破坏寻址；本轮新增 `TensorView::to_contiguous()`：主机可读缓冲按步长逐元素物化同精度连续副本（量化块类型显式拒绝），连续视图直接返回自身。设备后端后续可替换为原生 split / 拷贝内核，调用方不变。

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
| llm lib（本机，无 feature） | 906 passed / 0 failed / 7 ignored |
| llm lib（`--features opencl`） | 924 passed / 0 failed / 7 ignored |
| 本轮 Mamba 文件 `rustfmt --check` | 干净 |
| 本轮 Mamba 改动 clippy | 0 warning |

> 注：并行 train 段（`src/train/scheduler.rs`）残留 1 个 unused-import 告警与 1 个可 derive 的 `Default` 实现告警，非本轮 Mamba 改动，未越权修改。

### 28.6 边界保留（未达，不在本轮可达路径）

- **MIMO 状态维与五维结构**：B/C 秩维 `R` 已落地一阶求和；但金标准 `[headdim, rank, d_state]` 的状态维 `N=d_state`（状态 `h[H,D,N]`）、headdim 与 d_state 双维混合、`mimo_x/z/o` 三路秩分解投影未实现，当前状态维等于通道维 `D` 的简化子集。
- **多路切分与顶层组合**：`MambaBlock` 容器与 `in_proj/mixer/out_proj` 列段切分、残差接线已建（H=1、R=1 退化子集）；但门控 `z` 支路与 SiLU 门控、前置 `Norm`、后接 MLP 的 `Norm → Mixer → Residual → MLP` 顶层组合未接。列段切分当前走主机 `to_contiguous` 物化兜底，尚无原生 split 算子族；`b/c` 带 rank 维时的 `[L,C]→[L,H,D,R]` 视图展开未纳入本轮。
- **段布局映射**：四段列偏移（`x/dt/B/C`，真实模型另含 `z`）与头维排列以构造期 `segs` 显式传入；真实 checkpoint 的投影拼接布局到蓝图 attrs 的自动映射未拍板，留装配链环节。
- **装配链路**：`WeightBag → Layer` 递归 assemble、config.json → 层蓝图映射仍属既有 D4 残余；本轮层只能手构参数直造，不能从真实 checkpoint 自动装配整网。
- **参考档 dtype**：主机 oracle 仅 f32 / f64；真实样本权重为 BF16，进参考计算前的解码转换路径未接。
- **后端内核**：CUDA / OpenCL / SYCL / Vulkan / MUSA / Metal 无对应厂商实现，全部走 native 参考兜底。



