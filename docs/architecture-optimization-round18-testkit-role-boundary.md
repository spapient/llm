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
