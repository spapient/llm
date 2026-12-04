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

---

## 10. C 簇复测（#121，L1 收尾轮 P0 只读测绘）

A' 簇 #120 落地后 r7 仅剩采集器口径内 1 边 `api → device`。本节复测 C 簇 `Capability` 画像族，
核对端口族全貌与值类型中立度，给出可证伪下沉方案。本轮不改生产代码。

### 10.1 定义点与依赖核查（`src/device/framework.rs`）

| 块 | 行号 | 依赖 | 归属判定 |
| --- | --- | --- | --- |
| `CapabilityFlag` 枚举 | :33–39 | 仅变体、`Copy/Hash` derive | L0 中立值类型 |
| `name_enum!(CapabilityFlag …)` | :41–47 | `std/name.rs` 宏，展开 `as_str/from_name/Display` | L0 中立 |
| `Capability` struct | :52–57 | `flags: u8 / shared_mem_bytes: usize / max_threads: u32`，裸数值 | L0 中立值类型 |
| `Capability::{supports,with}` | :59–70 | `CapabilityFlag` + 位运算，`const fn` | L0 中立 |
| `CapabilityFlag::mask` | :72–77 | 自变体序即位号 | L0 中立 |
| `From<&DeviceEntry> for Capability` | :79–97 | `DeviceEntry`、`DType`、`entry.dtypes/accelerator` | **留 L2 档案装配** |

值类型块（:33–77）不引用 `DeviceEntry/DType/Platform/Arc/HashMap`；唯一装配耦合集中在 `From<&DeviceEntry>`
派生（:79–97）。下沉时该 `From` 留在 `device/framework.rs`，作 L2→L0 的合法反向实现。

### 10.2 端口族全貌核查（`src/api/operator.rs`）

api 端口族 `ExecutionContext(:16) / Operator(:36) / Kernel(:60) / ExecutableKernel(:76) / OpKey` 中，
`Capability` 仅出现在 `ExecutionContext::capability() -> Option<Capability>`（:21）一处；
`Operator/Kernel/OpKey/ExecutableKernel` 均不依赖画像类型。下沉后该端口签名改指 L0 画像类型，
不波及其余端口族。

### 10.3 消费点清单（按层归属）

**L0 反向引用 L2（归属错位，下沉后改 L0→L0）**

| 文件 | 行号 | 引用形式 |
| --- | --- | --- |
| `src/api/operator.rs` | :8 use；:21 `fn capability() -> Option<Capability>` | 端口返回 |
| `src/strategy.rs` | :7 use `{Capability, CapabilityFlag}`；:42 `requires: Vec<CapabilityFlag>`；:52/:63 `matches/explain(capability: Option<&Capability>)` | 资格谓词 |
| `src/registry.rs` | :5 use `Capability`；:27 `NameQuery.capability: Option<&Capability>`；:355 查询参数；:567/:580 测试桩 | 选核查询态 |
| `src/profile.rs` | :30 use `CapabilityFlag`；:423 `requires: Vec<CapabilityFlag>`；:1103 `from_name` 名表 | 算子档案约束 |
| `src/context.rs` | :7 use `{Capability, FrameworkAdapter}`；:62 `capability() -> Option<Capability>`；:75 端口实现 | 上下文装配 |

**L2 正向持有（合法；下沉后改指 L0 画像，方向 L2→L0）**

- `src/device/framework.rs`：:121 `FrameworkAdapter::capability`；:234 `measure_capability`；:369/:370 默认实现；
  :382 `Ownership`；:432/:462；测试段 :740–839。
- `src/device/registry.rs`：:16 use；:969 `flags: Vec<CapabilityFlag>`；:1133 名表；:1796–1815 测试。
- `src/device/firmware.rs`：:7 use；:45/:63 端口；:67/:85/:93 默认与测试。
- `src/device/driver.rs`：:17 use；:316/:377/:411 函数指针签名；:347/:349/:353/:583/:789–797/:1035；
  :2075/:2092/:2128/:2157/:2208/:2227/:2236/:2467/:2810/:3692/:3739 测试段。

`testkit/` 与 `src/lib.rs` prelude 均未引用 `Capability/CapabilityFlag`。

### 10.4 宿主裁决

- **不入 `identity.rs`**：`identity.rs:1–2` 模块头自陈“只描述‘在哪’”（种类/厂商/索引/栈标签）；
  `Capability` 描述“能做什么”（精度/加速单元/实测数值），语义边界不同，并入会违反已声明内聚。
- **新建 L0 `src/capability.rs`**：画像族（`CapabilityFlag` + `Capability`）独立成模块，模块头声明
  “选核资格谓词依赖的中立值类型；档案派生 `From<&DeviceEntry>` 留设备层”。与 `identity` 并列，
  同属设备侧中立描述但分持身份与画像两个概念轴。
- 层表：`xtask/src/audit.rs` `layer_of` 按 D119 先例登记 `capability`→0。

### 10.5 可证伪假设 H-C（落地轮 #122 执行）

- **假设**：画像值类型块（framework.rs:33–77）零装配耦合，迁至 `capability.rs` 后不产生新反向边；
  `From<&DeviceEntry>` 留 device 作 L2→L0 实现；L0 五处消费点改指 L0 画像，真实反向边归位。
- **预测**：采集器口径内 `cross 1→0`；`ΔL ≤ 0`（搬迁等量抵消，净减来自旧 re-export 清理）；环 0；
  用例数不减；`D/R/Q` 持平。
- **证伪条件**：
  1. `capability.rs` 反向引用 `device`（`DeviceEntry`/档案结构/装配 trait）；
  2. 编译出现循环依赖；
  3. `From<&DeviceEntry>` 派生逻辑被迫随迁，或档案派生测试丢失；
  4. 下沉后 L2 trait 签名无法改指 L0 画像类型。

### 10.6 采集器口径注记（L2 残余，本轮不改，F11）

`module_of`（audit.rs:65–79）对直挂 `src/` 的单文件未去 `.rs` 后缀，首段为文件名而非模块名，
`layer_of` 匹配失配判 `-1`；反向条件 `report.layer >= 0` 不成立。故 `strategy/registry/profile/context`
四个根单文件对 `device` 的生产段 use 当前未计入 `cross`，只有子目录模块 `api/operator.rs`（module=`api`,
layer 0）被报为 `api → device`。真实依赖方向上 C 簇是 5 条 L0→L2 边，采集器口径内仅暴露 1 条。
该后缀去后缀修复列入 L2 采集器收紧项，本轮冻结口径不改。

### 10.7 对照基线（r7，`docs/audit/2026-12-04-r7.json`）

| 维度 | 值 | audit 字段 |
| --- | --- | --- |
| L | 35497 行 / 153 文件 | `L.code` / `L.files` |
| D | 2061 簇 / 44 重复行 / 0.0012 | `D.clusters` / `D.duplicated_lines` / `D.duplication_pct` |
| R | 594 / 1060 = 0.5604 | `R.shared_pub_lines` / `R.total_impl_lines` / `R.ratio` |
| A | cycles 0 / cross 1 / pub 1060 | `A.cycles` / `A.cross_layer_refs` / `A.pub_items` |
| Q | unwrap 60 / panic 7 / unsafe 70 / Error 1 | `Q.prod_unwrap_expect` / `Q.prod_panic` / `Q.prod_unsafe` / `Q.error_enum_count` |

门禁（r7）：lib 1116 passed/7 ignored/0 failed；testkit 172/22/0；cli 81/0；agent 18/0；xtask 44/0；
clippy 0 warning；fmt 净。

### 10.8 红队三问（#121 评估轮）

1. **画像类型是否真无装配耦合？** 反驳证据：已逐行核 :33–77，字段为裸数值，方法仅位运算与自标志；
   `DType/DeviceEntry` 仅出现在 :79–97 的 `From` 块。落地轮编译期再验 `capability.rs` 无 `crate::device::` use。
2. **端口签名是否必须改经中立画像类型？** 反驳证据：api 族仅 `ExecutionContext::capability()` 一处回 `Capability`；
   其余端口不依赖；改指 L0 画像不改变方法签名形态（仍 `Option<Capability>`），只换定义位置，契约对拍风险低。
3. **独立模块是否造成抽象膨胀（失败模式 1）？** 反驳证据：不新增 trait/泛型，仅搬迁两个既有值类型；
   消费点 ≥2（L0 五处 + L2 四文件），非 F8 零消费者抽象；`R` 口径预计持平不虚增。

### 10.9 失败模式自检（§9）

| 项 | 结果 |
| --- | --- |
| 1 抽象膨胀：trait 数↑ R 不↑ | 不新增 trait；值类型搬迁，R 预计持平 |
| 2 假复用：消费点 =1 | 生产消费点 L0 5 + L2 4，≥2 |
| 3 宏折叠 | 无宏折叠；`name_enum!` 为既有唯一事实源 |
| 4 双份事实 | 下沉后 `device` 旧 re-export 同提交删除，定义唯一在 capability |
| 5 顺手扩张 | 落地轮按 §5 隔离清单；`FrameworkAdapter/Platform/Registry/NativeHandle` 等装配契约留 L2 |
| 6 指标漂移 | 沿用 r7 冻结口径；层表登记属采集器维护，不改 M1–M5 定义 |
| 7 能力缩水 | `From` 派生及其档案测试留 device 段，能力条目与用例不减（C1） |

## 11. 落地收尾（#122 实测，快照 r8）

H-C 已落地（提交 `b2c80c4`）：`CapabilityFlag`/`Capability` 值类型块迁入 `src/capability.rs`，
`From<&DeviceEntry>` 留 `device/framework.rs`；全仓画像路径改指 `crate::capability`，三处跨层混合 use 拆分，
`device/mod.rs` 旧 re-export 去 `Capability`，层表登记 `capability`→0。

实测（`docs/audit/2026-12-04-r8.json`）：L 35503/154，D 2064/44/0.0012，R 594/1060=0.5604，
A cycles 0 / **cross 0** / pub 1060，Q 60/7/70/1；lib 1116/7/0，testkit 172/22/0，cli 81/0，agent 18/0，
xtask 44/0，clippy 0 warning，fmt 净。`capability.rs` 唯一 crate 引用为 `crate::name_enum!`（std），
无 `crate::device::` 反向依赖；画像派生与资格谓词既有测试全绿，用例不减。

**L1 跨层反向边簇收敛**：A（#119）、A'（#120）、B（#118）、C（#122）四批落地，采集器口径内 cross 13→0，环 0。

**残余负债（转 L2，不在本轮）**：
- 采集器 `module_of`（audit.rs:65–79）对直挂 `src/` 的单文件未去 `.rs` 后缀，`layer_of` 失配判 `-1`；
  `strategy/registry/profile/context` 四处对 `device` 的生产段 use 当前漏计 cross。cross=0 为现有口径结论，
  修后缀后须复核真实依赖方向是否仍有残余反向边。
- ΔL +6 为层级纠正必要接线（mod 声明、混合 use 拆分、七栈 cfg 内 L0/L2 分组），搬迁块 code 35=35 等量；
  无冗余抽象，列代码量残余负债备查。

## 12. L2-1 采集器后缀修复与复测边清单（#123，快照 r9）

`module_of`（audit.rs:65）后缀缺陷已修复：直挂 `src/` 的单文件模块名剥离 `.rs`，`layer_of` 正确归类；
补 `module_of_strips_root_file_suffix` 断言。此为采集器正确性修复（实现注释既定语义），未改 M1–M5 定义；
r8 cross=0 系旧口径漏判，r9 cross=5 为修正后真实值，非代码回退。

修复后复测暴露 5 条真实边（cycles 0），性质待下一轮架构测绘裁决，本轮不改装配逻辑：

| # | 边 | 行号 | 引用形式 | 待裁性质 |
| --- | --- | --- | --- | --- |
| 1 | profile → device | `profile.rs:20` | `FrameworkRegistry`（装配注册表） | 端口持有 / 非法反向待裁 |
| 2 | profile → device | `profile.rs:21–24` | `DeviceArchive/DeviceConfig/DriverArchive/DriverBinding/FirmwareArchive/FrameworkAdapter/FrameworkArchive/KernelArchive/LinkMode` | 档案条目族跨层引用 |
| 3 | profile → train | `profile.rs:35` | `LossConfig/LossSet/LrSchedulerConfig/OptimizerConfig/TrainConfig` | 层级归属（profile 是否应含训练配置族） |
| 4 | reference → device | `reference.rs:4847`（`mod bridge`） | `FrameworkArchive/KernelArchive` | reference 隔离段，另案 |
| 5 | context → device | `context.rs:8` | `FrameworkAdapter`（装配契约 trait） | 端口持有 vs 非法反向待裁 |

r9 五数：L 35504/154，D 2065/44/0.0012，R 594/1060=0.5604，A cycles 0 / cross 5 / pub 1060，Q 60/7/70/1；
lib 1116/7/0，testkit 172/22/0，xtask 45，clippy 0，fmt 净。

## 13. 残余 4 边定性测绘（#124，P0 只读）

`reference → device`（reference.rs:4847 `mod bridge`）属隔离段，另案。其余 4 条定性：

### 13.1 context → device：`FrameworkAdapter` 端口 trait 误置 L2

- 持有点：`context.rs:17/30/58` `Option<Arc<dyn FrameworkAdapter>>`，:66 调 `adapter.capability(&device)`。
- 定义点：`device/framework.rs:64–75`，方法集 `framework() -> &Framework`、`supports(&DeviceId)`、
  `native_handle(&DeviceId) -> Result<NativeHandle>`、`capability(&DeviceId) -> Capability`。
- 根因：适配契约是端口 trait（同 `KernelRunner/Operator` 族），却放 L2 装配层，被 L0 上下文反向持有。
- 下沉阻塞项：`native_handle` 返回 `NativeHandle`（framework.rs:53–61，`{raw: usize}` + `NULL` 占位，
  无装配耦合），可与 trait 同下沉 L0。
- 候选 **H-ctx**：`FrameworkAdapter` + `NativeHandle` 下沉 L0 端口侧（`api/contract` 族）；
  `Platform`/`Ports` 及 `DeviceProbe/NativeDriver/FirmwareReport` 三端口留 L2，`Platform` 改 L2 继承 L0 根 trait（合法）。
- 证伪条件：下沉后 `Platform/Ports` 链出现循环依赖；或 `NativeHandle` 隐含装配耦合无法独立下沉。

**复核后倾向 H-ctx-b（层号修正，优先于 trait 下沉）**：生产段 `Context` 仅被 `pipeline.rs:21/26/30/123/125/159`
与 `engine/model.rs:52`（均 L2）持有装配；`Context` 是装配上下文壳，`ExecutionContext` 才是 L0 端口
（标准“端口 L0 / 实现 L2”分层）。当前 `layer_of` 把 `context` 误归 L0，致其持有 L2 `FrameworkAdapter` 被判反向边。
H-ctx-b：`context` 层号 0→2（同 `device/engine/pipeline`），trait 与 `NativeHandle` 留 L2，`Context` 作为 L2 实现持有 L2 trait 同层合法。
依赖复核：`context.rs` use `api(L0)/capability(L0)/identity(L0)/device(L2)`，上调后 L2→L0 合法、L2→L2 同层；
`registry/train/optimizer` 的 Context 引用均在测试段，不计生产边。H-ctx-a（trait 下沉）作为 H-ctx-b 不成立时的备选。

### 13.2 profile → device：装配产物与档案条目聚合混入画像层

- `profile.rs:20` `FrameworkRegistry`：`ProfileConfig::registry()`（:1007–1008）构造装配注册表。
- `profile.rs:21–24` 档案条目族：`ProfileConfig`（:791–805）字段持有 `DeviceConfig/DeviceArchive/
  FrameworkArchive/DriverArchive/FirmwareArchive/KernelArchive/DriverBinding/LinkMode`。
- 共性：`ProfileConfig` 单 struct 混三层概念——L0 中立画像（`precision/parallel/quant/engine/operators`）、
  L2 档案聚合、L1 训练配置（:808 `TrainConfig` 族），属职责混杂（M4 单文件多变化原因），非纯值类型错位。

**#126 复核（只读测绘，零生产码改动）三方案阻塞定性：**

- **甲 Archive 条目族下沉 L0**：条目值类型依赖已核全为 L0——`capability::CapabilityFlag`、`dtype::DType`、
  `identity::{DeviceId,DeviceKind,Framework,IsaPreference}`、`prof::operator::OpKind`、`strategy::KernelStrategy`、`std`；
  `registry.rs` 内无 `Platform/FrameworkAdapter/Arc<dyn>` 装配回环。阻塞点：`registry.rs` 2114 行，值条目 / TOML
  `parse_*` / `validate` / `merge_by_key` / 测试全交织；`framework.rs` 装配实现把 Archive 条目作为入参深度消费
  （`all(archive)`、`from_archives(...)`、`compiled(frameworks)`）。单轮切值块 diff 超限，需先分离解析/校验辅助归属，列 P2 分轮结构负债。
- **乙 拆分 `ProfileConfig`（画像 / 档案聚合 / train 三结构体）**：波及 `merge`（:813）三层合并、`resolve`（:832）校验、
  `load_device_file` 装载链路；持有/传参方含 `registry::from_profile`、`pipeline::assemble_dispatcher`、
  `context::from_profile`、`cli/app.rs` 六字段直读、`driver.rs` 七处 `load_shipped`。拆分会增跨结构体接线代码，
  违反 C5 净增为负；属装配链路结构重构，列后批结构负债，本轮不落地。
- **丙 `profile` 模块层号上调 L2**：可使 `profile→device` 同层合法，但残留 `profile→train`（L1）反向边，且把
  `precision/parallel/quant/engine/operators` 纯中立画像字段抬错层，违反职责单一（C2）；不采纳。

- 证伪条件（落地轮）：拆分破坏 `ProfileConfig::merge` 三层合并语义；或 Archive 条目隐含装配耦合无法下沉；
  或下沉后条目族反向引用 `device`/`strategy` 装配实现产生新环。

### 13.3 profile → train：训练配置跨层混入

- `profile.rs:35/:808` `TrainConfig/LossConfig/LossSet/LrSchedulerConfig/OptimizerConfig`，
  `ProfileConfig.train` 聚 L1 训练配置。归属同上 H-prof 拆分边界。
- **#126 复核**：`train` 字段生产段零外部消费方（grep 除 `train/` 段与 `profile.rs` 自身无命中），属预留能力，
  按 C1 不得删；根因是 `ProfileConfig` 作为配置根聚三层概念。随乙方案拆分一并处置，本轮保留，不单独动 `train`。

> 本轮（#126）未改生产代码；H-ctx-b 已落地（R21，cross 5→4）。H-prof 三方案均有结构性阻塞：甲分轮可切值块、
> 乙波及装配传参链且增接线、丙错层留反向；列 P2/结构负债。`reference` 隔离段不触。

## §14 L2 采集器剩余口径负债测绘（#128，只读，零生产码改动）

冻结基线 `docs/audit/2026-12-04.json` 的 M1–M5 口径不得中途变更（F11）；下列各项仅作近似限制登记，
正式语义分析留 P2，未在本轮改判定逻辑。

### 14.1 M3 复用率：子串包含判定的寄生与短名误命中

- 现状 `reuse()`：pub 定义名在其他文件全文 `contains(name)`，≥2 文件计入 shared。词面近似，未做标识符解析。
- **#131 评审复核（对齐 audit `pub_names`/`reuse` 口径，全文含测试段）**：子串 shared 599 / 词边界 553，dropped 46；比率 0.5598 → 0.5168。逐条抽核 dropped 第二文件命中形态，**全部为同族寄生 / 测试名 / 方法名拼接，无真实引用误杀**：
  - 同族寄生：`Config`←`*Config`、`ParallelConfig`←`CompressParallelConfig`、`Snapshot`←`OptimizerSnapshot`、`Loader`←`DataLoader`、`Node`←`GradNode`、`Digest/Sha256/Arithmetic/Numeric/Kind/Platform/Source/Runner/Report/Scheduler` 等前缀后缀拼接；
  - 寄生子串：`from_config`←`loaded_from_config` 测试名、`from_archive`←`from_archives`、`zeros`←`leading_zeros()`/`and_zeros` 测试名；
  - 短名偶现：`ran`(75)、`align`、`groups`、`elements`、`nodes`、`persist`、`touch`、`zeros`、`weighted`、`disable`、`roi` 等普通词。
- 收紧方向：引用判定改标识符词边界（前后非字母数字/下划线）；该口径贴合宪法 M3“被引用 ≥2 次”语义，挤出假复用（F10）。
- **阻塞（F11）**：冻结基线 R 0.5604 基于子串口径；改词边界即变更 M3 定义，R 会从 0.5604 回落至约 0.517（假复用挤出，非复用率真降）。须另开口径评审轮：采纳词边界 → 重冻基线 JSON → 旧子串口径快照并列保留对照，不得在减码轮内静默替换。

**#132 已采纳落地（R28，口径变更轮）**：`reuse()` 引用判定由 `contains` 改为 `has_ident`（词边界，复用抽出的 `find_boundary`，与 `keyword_count` 共享 U1）。实测新词边界口径：shared 549 / total 1061 = **0.5174**（旧子串 594/1059=0.5609，挤出 45 个同族寄生/短名假复用）。基线已重冻：`docs/audit/2026-12-04.json` 切换为词边界口径；旧子串口径归档 `docs/audit/2026-12-04-substring-baseline.json` 并列对照。xtask 49·0，clippy 0，fmt 净，lib 1119·7·0。

### 14.2 其余近似限制（口径冻结，不改）

- M2 同构：8 行规范化窗口哈希，未做语义 AST 同构；`duplicated_lines` 按跨文件去重规范化行计。
- M4 职责混杂：`multi_concern` 仅按 `type_count > 1` 判，未区分同概念族与跨概念混杂。
- M5 红线：字符串字面量内出现 `unwrap(/panic!/unsafe` 仍会计入；词法引号解析属 P2 语义分析。R23 已修注释行与 unsafe 标识符子串。
- `clippy_warnings`/`coverage_pct` 置 null：采集器不 spawn clippy/cov（F12 禁手填），由对应门禁阶段产出回填。

### 14.3 停机评估

L1 可落地跨层边已清零（H-ctx-b 消 context→device）；残余 cross4：profile→device×2、profile→train（H-prof 结构负债，甲分轮/乙后批/丙否决）、reference→device（隔离另案）。L2 采集器在冻结口径内的正确性项（后缀缺失 L2-1、注释/unsafe 子串 R23）已修；其余均属口径变更或 P2 语义分析。单轮可落地正收益假设已耗尽，后续动 M3 口径须先重冻基线，结构负债随装配链路能力轮处置。




