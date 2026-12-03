# L1 跨层反向边 P0 测绘（只读，未改生产代码）

> 轮次：L1-P0（架构测绘）。依据宪法 §6 P0：只测绘、列账、冻结对照基线，不改生产代码。
> 对照快照：`docs/audit/2026-12-04-r3.json`（P1 终点，`cargo run -p xtask -- audit --json` 命令产出，非手填）。
> 采集器口径限制见残余负债 L2：跨层边按 `use crate::<Module>` 首段词面归类，非语义模块解析。

## 1. 对照基线五数（r3，命令产出）

| 维度 | 字段 | 值 |
| --- | --- | --- |
| L 手写 LOC | `L.code` / `L.files` | 35537 / 153 |
| D 重复 | `D.clusters` / `D.duplicated_lines` / `D.duplication_pct` | 2058 / 44 / 0.0012 |
| R 复用率 | `R.shared_pub_lines` / `R.total_impl_lines` / `R.ratio` | 594 / 1060 / 0.5604 |
| A 架构 | `A.cycles` / `A.cross_layer_refs` | 0 / 13 |
| Q 质量 | `Q.prod_unwrap_expect` / `prod_panic` / `prod_unsafe` / `error_enum_count` | 60 / 7 / 70 / 1 |

环数 0；跨层反向边 13。`clippy_warnings` / `coverage_pct` 仍为 `null`（门禁阶段回填，L2 待接入）。

## 2. 13 条边逐条归类

采集器输出边与逐文件 `use` 锚点对照如下。簇号见 §3。

| # | 边（采集器） | 文件:行 | 引用符号 | 簇 | 依赖核查 |
| --- | --- | --- | --- | --- | --- |
| 1 | weight → device | `src/weight/patch.rs:9` | `DeviceId` | A | 标识值类型，仅依赖 `std::error`/`std::name` |
| 2 | nn → device | `src/nn/ssm.rs:8` | `DeviceId` | A | 同上 |
| 3 | nn → pipeline | `src/nn/ssm.rs:14` | `run_one` | B | 自由函数，依赖全为 L0 中立类型 |
| 4 | nn → pipeline | `src/nn/basic.rs:12` | `run_one` | B | 同上 |
| 5 | tile → device | `src/tile/dsl.rs:13` | `framework::Framework` | A' | 开放字符串标签（`open_label!`），纯标识 |
| 6 | train → device | `src/train/trace.rs:11` | `DeviceId` | A | 同 #1 |
| 7 | train → device | `src/train/optimizer.rs:11` | `DeviceId` | A | 同 #1 |
| 8 | api → device | `src/api/operator.rs:8` | `framework::Capability` | C | 能力画像值类型；`From<&DeviceEntry>` 派生耦合档案 |
| 9 | api → device | `src/api/operator.rs:9` | `DeviceId` | A | 同 #1 |
| 10 | api → device | `src/api/dispatch.rs:5` | `DeviceId` | A | 同 #1 |
| 11 | tensor → device | `src/tensor/factory.rs:7` | `DeviceId` | A | 同 #1 |
| 12 | tensor → device | `src/tensor/tensor.rs:7` | `DeviceId` | A | 同 #1 |
| 13 | tensor → device | `src/tensor/tensorview.rs:6` | `DeviceId` | A | 同 #1 |

### 2.1 未进采集器清单的同层 / 正向引用（备查，不属本轮反向边）

下列生产段也引用 device 标识，但因同层或 L2→L0 正向未被采集器判为反向，仍列入 A 簇搬迁路径清单：

- `src/registry.rs:6` `DeviceId`；`src/graph.rs:12` `DeviceId`；`src/strategy.rs:8` `IsaPreference`；
  `src/profile.rs:31` `IsaPreference`；`src/storage.rs:5` `DeviceId`；`src/context.rs:8` `DeviceId`；
  `src/pipeline.rs:9` `DeviceId`；`src/engine/model.rs:9` `DeviceId`。
- 测试段 `use`：`weight/ledger.rs:254`、`nn/ssm.rs:951`、`graph.rs:962`、`profile.rs:1213`、
  `storage.rs:811`、`tensor/tensor.rs:138`、`reference.rs:24/4847/5170/5336`、`engine/engine.rs:213`、`test.rs:50/52`。

## 3. 三簇裁决

### 3.1 A 簇：标识 / 标签值类型归属错位（边 1,2,6,7,9,10,11,12,13）

**现状**：`src/device/device.rs`（260 行）整文件为纯标识值类型——
`DeviceKind`（:11）、`IsaPreference`（:37）、`Vendor`（:64，`open_label!`）、`DeviceId`（:79，含 `parse`/`cpu`/`is_cpu`/`require_cpu`/`Display`）。
外部依赖仅 `std::error::{FrameError, Result}`（:3）与 `std::name::parse_open_label`（:67）；
宏 `name_enum!`/`open_label!` 在 `src/std/name.rs`，`rstest!` 在 `src/test.rs`。无 framework/registry/driver 装配耦合。

**判定**：标识是跨层共享键，被 L0（tensor/api/registry/graph/strategy/profile/storage/context）、L1（nn/weight/train）引用；
放在 L2 `device` 装配层造成下层反向依赖。属类型归属错位，应下沉到 L0 中立模块。

**落点候选**：新建 `src/identity.rs`（平铺根，与 `graph.rs`/`context.rs` 同级；`identity` 为域标识，非通用算法，不并入 `std/`）。
采集器 `xtask/src/audit.rs:15-25` 的 `layer_of` 须把 `identity` 登记为 0，否则新模块判 `-1` 不计边。

**搬迁清单**（C6 同提交完成替换，禁先并存后清理）：
1. `device/device.rs` 全文件（含 6 条 `rstest!` 用例，C1 用例不丢）搬入 `src/identity.rs`；
2. `src/lib.rs` 模块声明补 `pub mod identity;`；`prelude`（:86-88）标识改指 `crate::identity`；
3. §2.1 与逐条表中全部生产 / 测试 `use crate::device::{DeviceId, DeviceKind, IsaPreference, Vendor}` 改 `crate::identity::...`；
4. device 内部 `framework.rs:25` 的 `crate::device::{DeviceId, DeviceKind}` 改 `crate::identity::...`；
5. `src/device/mod.rs` 删除嵌套 `pub mod device;`（含 `module_inception` allow）与标识 `pub use`；
6. `xtask/src/audit.rs` 层表登记 `identity` → 0。

**净 LOC 预判**：行搬迁不增减；`use` 路径替换不增减行；删 `device/mod.rs` 两行 re-export 与 `pub mod device;`。
预测 ΔL ≤ 0（满足 C5）；A.cross_layer_refs 预测下降 9（A 簇边）；环数保持 0。

### 3.2 A' 簇：`Framework` 开放标签（边 5）

**现状**：`src/device/framework.rs:31-43`，`open_label!` 生成的原生框架栈标识，与 `Vendor` 同类纯标签；
被 `tile/dsl.rs:13` 用作 DSL 目标字段（:99/:104/:549/:557/:563）。

**判定**：同属标识标签，可随 A 簇第二批并入 `identity`；但 `framework.rs` 内 `Framework` 与
`FrameworkAdapter`/`Platform`/`FrameworkRegistry` 装配契约同文件，搬迁需先剥离标签定义。
**本轮裁决**：A 簇第一批只搬 `device/device.rs` 四类型；`Framework` 剥离列入 A 簇第二批，避免单提交混入装配层拆分。

### 3.3 B 簇：`run_one` 层级错置（边 3,4）

**现状**：`src/pipeline.rs:109-118` 自由函数
`run_one<R: KernelRunner + ?Sized>(ctx, registry, op, inputs, label) -> Result<TensorView>`，
序列为 `registry.run(op, ctx, inputs, RowMajor)` → `tensor::first_view(outs, label)`。
注释（:107）明言"nn 层与优化器共用"。依赖：`KernelRunner`/`ExecutionContext`（api）、`OpKind`（prof）、
`TensorView`（tensor）、`MemoryLayout`（shape）、`Result`（std::error）、`first_view`（tensor:126，`pub(crate)`）——
全部 L0 中立类型，**不依赖** pipeline 的 `DevicePipeline`/`PipelineStage`/`assemble_dispatcher` 装配类型，可安全剥离。

**消费点**（生产 3，满足 C4 ≥2）：
- `src/nn/ssm.rs:159/211/218/550/608/618/857/873/891/900`（use :14）；
- `src/nn/basic.rs:47/121/220/228/311/416/417/592`（use :12）；
- `src/train/optimizer.rs:73/88/207/238/251/416/453/467/469/476/483/504`（全路径 `crate::pipeline::run_one`，无 use 行）；
- 测试：`src/pipeline.rs:250-257`（fixture 在 `src/test.rs:131/180/188`，`pub(crate)` 可跨模块测试段复用）。

**判定**：`run_one` 是 KernelRunner 端口的中立自由辅助，放在 L2 pipeline 致 L1 nn 反向。
下沉到 `src/api/dispatch.rs`（L0，端口定义侧）：nn/train → api 为 L1→L0 正向，合法。

**搬迁清单**：
1. 函数本体（:105-118，含 doc 注释）迁入 `api/dispatch.rs`；dispatch 已 use `OpKind`/`MemoryLayout`/`ExecutionContext`，
   补 `TensorView`（经 `contract` re-export）与 `first_view` 路径；
2. `nn/ssm.rs:14`、`nn/basic.rs:12` use 改 `crate::api::run_one`；`train/optimizer.rs` 11 处全路径改 `crate::api::run_one`；
3. 测试 `run_one_dispatches_first_output` 随函数迁 dispatch 测试段，复用 `crate::test::fixture_*`；pipeline 测试段删除该用例；
4. `pipeline.rs` 内若残留 `run_one` 引用一并清理；确认 `pipeline.rs:7` 的 `KernelRunner` use 是否仍被装配段使用。

**净 LOC 预判**：函数搬迁行不增减；测试段迁移不增减。预测 ΔL ≤ 0；A.cross_layer_refs 预测下降 2（边 3,4）。

### 3.4 C 簇：装配契约 / 能力画像（边 8，另案）

**现状**：`src/device/framework.rs:57` `CapabilityFlag`、:76 `Capability`（位掩码 + `shared_mem_bytes`/`max_threads` 字段，
`supports`/`with`/`mask` 纯常量方法）；:103 `From<&DeviceEntry>` 从档案条目派生能力标志，耦合 L2 档案条目。
被 `api/operator.rs:8/21`（端口方法 `fn capability(&self) -> Option<Capability>`）引用。

**判定**：`Capability` 值类型本身中立，但 `From<&DeviceEntry>` 派生属档案装配；
端口方法签名把 L2 画像类型暴露给 L0 api，是依赖方向问题。**本轮不下沉**：
- 若把 `Capability` 纯值类型下沉 L0，`From<&DeviceEntry>` 须留 device 作反向 `From`（合法：L2→L0 实现 `From`）；
- 端口签名是否应改经中立画像类型，需先核 `Kernel`/`Operator` 端口族全貌，列入 C 簇另案，不在 L1 本轮夹带。

**留 L2 不动**：`FrameworkAdapter`/`Platform`/`FrameworkRegistry`/`NativeHandle`/`Ownership`/`compiled` 等装配契约与实现。

## 4. 可证伪假设与预测

| 假设 | 预测（落地轮实测前） | 证伪条件 |
| --- | --- | --- |
| H1（B）：`run_one` 仅依赖 L0 中立类型，下沉 api 不产生新反向边 | A.cross −2；ΔL ≤0；环 0；用例数不减 | 下沉后新增 api→pipeline 或其它反向边；或编译出现循环依赖 |
| H2（A）：四标识类型无装配耦合，整文件可搬迁 | A.cross −9；ΔL ≤0；环 0；6 条测试用例随迁不丢 | 搬迁后标识方法被 registry/driver 装配逻辑反向依赖；或测试丢失 |
| H3（A）：采集器层表登记 `identity` 后，新模块不计为 `-1` 漏判 | 新模块引用方向被正确归类 | 落地后 audit 仍把 identity 边判为漏边或误判反向 |

## 5. 隔离清单（本轮不碰，diff 越界即作废）

- `src/reference.rs`、`src/engine/*`、`src/weight/*`、`src/nn/*` 的生产逻辑（use 路径机械替换除外，不改逻辑）；
- 并行在途 docs：`docs/refactor-prompt-contract-config.md`(M)、`src/nn/nn-design.md`(D)、
  `docs/COMPARISON-2026-12-04-r23-24dim.md`、`r24-24dim.md`、`src/nn/README.md`(??)；
- driver 七栈 FFI 桥 unsafe 边界（ADR-19-3）；transport 生产入口接线（L5，P2 能力轮）；
- C 簇 `Capability` 端口签名改造；A' 簇 `Framework` 剥离。

> 提交前必须重核 `git status --short`，只 add 本轮点名文件 + 台账，不替修并行段。

## 6. 落地轮分批与回滚

| 批次 | 任务 | 触及文件（预计） | 回滚命令 |
| --- | --- | --- | --- |
| B（先行，面小） | #118 `run_one` 下沉 | `src/pipeline.rs`、`src/api/dispatch.rs`、`src/nn/ssm.rs`、`src/nn/basic.rs`、`src/train/optimizer.rs` | `git checkout -- src/pipeline.rs src/api/dispatch.rs src/nn/ssm.rs src/nn/basic.rs src/train/optimizer.rs` |
| A（后行，批量） | #119 标识下沉 | 新建 `src/identity.rs`；`src/lib.rs`、`src/device/mod.rs`、`src/device/framework.rs`；§2.1 与逐条表全部 use 点；`xtask/src/audit.rs` | `git checkout -- <上述文件> && git clean -f src/identity.rs` |

## 7. 红队三问（本轮最可能错的三处）

1. **`run_one` 下沉 api 是否真无装配耦合？** 反驳证据：已逐行核 `pipeline.rs:109-118`，函数体只调 `registry.run` 与 `tensor::first_view`，
   未引用 `DevicePipeline`/`PipelineStage`/`Context`/`Graph`；其 `ctx: &dyn ExecutionContext` 为 api 端口。待落地轮编译期再验循环依赖。
2. **标识下沉是否把档案耦合一起搬走？** 反驳证据：`device.rs` 全文件仅 `std::error`/`std::name` 外部依赖；
   `require_cpu` 返回 `FrameError::UnsupportedDevice`（error 在 L0）；档案派生逻辑在 `framework.rs`/`registry.rs`，不在 `device.rs`。
3. **采集器层表漏登 `identity` 会不会让落地后度量失真？** 已列入 H3 证伪条件与落地清单第 6 项；
   若漏登，模块判 `-1` 不计边，A 簇边数会假性残留——落地轮必须先改层表再跑 audit 对照。

## 8. 失败模式自检（§9）

| 项 | 结果 |
| --- | --- |
| 1 抽象膨胀：trait 数↑ 但 R 不↑ | 未新增 trait；B/A 均为模块搬迁，不引入新抽象 |
| 2 假复用：共享实现消费点 =1 | B 簇生产消费点 3（ssm/basic/optimizer）；A 簇为类型搬迁非共享实现 |
| 3 宏折叠：L 降但 D 命中不降 | 无宏折叠 |
| 4 双份事实：同常量/字符串 ≥2 处 | 搬迁后 `device` re-export 删除，标识定义唯一在 identity |
| 5 顺手扩张：diff 触隔离清单外模块 | 落地轮按 §5 隔离清单执行 |
| 6 指标漂移：口径与冻结基线不一致 | 沿用 r3 口径；层表新增模块登记属采集器维护，不改 M1–M5 定义 |
| 7 能力缩水：能力条目 / 用例数下降 | 6 条标识测试 + 1 条 run_one 测试随迁，用例不减（C1） |

## 9. 本轮结论

13 边分三簇：**A 簇 9 边**（标识值类型归属错位，下沉 `identity`）、**A' 1 边**（`Framework` 标签，第二批）、
**B 簇 2 边**（`run_one` 层级错置，下沉 `api/dispatch`）、**C 簇 1 边**（`Capability` 端口画像，另案）。
本轮未改生产代码；下一落地轮先做面小、依赖清晰的 B 簇（#118），再做批量搬迁 A 簇（#119）。
