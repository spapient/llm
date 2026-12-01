# 三层收敛优化方案：contract / trait / config（基于联网调研 + 仓内取证）

日期：2026-12-02　基线：src 81 文件 / 30,688 物理行 / NCLOC 24,879（`agent measure` 口径）
核验对象：`docs/refactor-prompt-contract-config.md` 的 D1–D5 与 Batch A/B/C。

> 本报告先对文档每条判定做证据复核，再给出业界已验证做法的落点、与原任务书的偏差裁决、修正后的批次与验收锚点。源码行号以当前工作树为准。

---

## 0. 结论先行：裁决总表

| 编号 | 文档判定 | 取证结论 | 方案裁决 | 优先级 |
|---|---|---|---|---|
| D1 | 配置两个家、手写解析、反向依赖设备类型 | **属实**，但解析面被低估 | 按数据/行为分层收口；新增 `FromTable` 解析契约，保留既有 `Config` 校验契约 | P0 |
| D2 | 契约同名切两半；LayerCore 零实现 | **属实** | `nn/contract.rs` 更名 `layer.rs`；LayerCore 显式标注 P2 预留，不删不引 | P0（仅命名） |
| D3 | 抽象密度高于实现密度 | **方向属实，计数口径需剔除 blanket** | **否决**文档 B3 的合并/删别名；保留 ISP 拆分 + blanket 组合（对标 Candle 双 trait） | —（维持现状） |
| D4 | 三处装配入口，无单一装配点 | **锚点属实** | 新增 Composition Root `assemble.rs` 收编构造；lowering 未落地段留接口位 | P1 |
| D5 | 大文件 3/4 是表→结构 | 文件体量属实，**3/4 比例未度量** | 随 D1 一起把解析样板下沉吸收；比例以 `measure` + 函数分类复核，不预设结论 | P0（随 A） |

### 对原任务书三处关键纠偏

1. **A3 漏算解析面**：现状是 6 个 `fn from_table` + **23 个** `parse_` 自由函数（profile 11、device/registry 12）。只收敛 6 个 `from_table` 达不到"单一装配驱动"，验收口径必须覆盖全部表→结构抽取。
2. **B3 逆 ISP，否决**：`KernelSelector/KernelRunner`、`Collective/P2PCommunicator` 的拆分是上一轮 #13/#15 刻意落地的角色隔离，与 Candle `BackendDevice/BackendStorage` 双聚焦 trait 同构；合并回胖 trait、删 blanket 别名会回退既有成果。
3. **B2 LayerCore 不是随手死代码**：它是后端单态轨的预留契约（对标 `KernelOp ↔ Operator` 分工），P2 阻塞未解除前应显式冻结标注，而非删除；删除需同步摘 `nn/mod.rs:16` re-export 与设计文档。

---

## 1. 不可变约束（开工前锁定）

来自任务书 §0，方案设计逐条服从：

- **不新增依赖**：`Cargo.toml [dependencies]` 一行不加。因此配置解析不能上 serde / config-rs / DI 容器，只能复用仓内 `std::toml` 原语（`extract / extract_array / table_array / reject_unknown / required_str / enum_list / enum_opt`）。
- **测试只用自研 rstest**：`crate::rstest!` + TOML 档案，禁裸 `#[test]`。
- **只认 NCLOC 净减**：`agent measure` 统计 `src/` 下非空、非 `//`、非 `*` 开头行（`agent/src/main.rs:558` `is_code`）。拆文件不算减量，只有样板被通用机制吸收才减。
- 禁 `#[allow]` 压告警；禁改测试断言；不动 `reference.rs` 数值语义；每批独立 ship、独立可回滚。
- **开工前置：工作树必须干净**。当前 `git status --porcelain` 已有一批 `M`（contract.rs / device/* / dtype/* / 若干 docs），按 §6 须先提交或暂存既有改动，再开新批次。

### 度量口径复核（避免验收写错）

- NCLOC 算法：`walk` 递归 `src/`，`.rs` 逐行 `is_code` 计数（`main.rs:529-555`）；不含注释/空行。
- 净减 = 开工前 `measure` 与收工后 `measure` 的 `ncloc` 差值；`ship` 在 `delta > task.net_lines` 时判越界（`main.rs:498-499`）。
- 现状计数：`pub trait` 54、`*Config` struct 20、`from_table` 6、`parse_` 自由函数 23、`impl Config for` 6。

---

## 2. D1 / D5 配置层收口（P0，Batch A）

### 2.1 取证锚点

**既有契约（不要再造桥）**

- `Config` 校验契约：`src/profile.rs:40` `pub trait Config: Sized { fn validate(&self) -> Result<()>; }`，现有 6 个 `impl Config for`。这是**校验**面，不是解析面。
- 装载三层已就位：`Default → profile.toml → llm.toml` 覆写，`apply_profile_layer`（`profile.rs:738`）、`ProfileConfig::merge`（:780）、`resolve`（:798）。这是 12-factor 分层配置，**整体保留**。

**两套解析风格并存**

| 位置 | 表→结构入口 | 行号 |
|---|---|---|
| `src/device/registry.rs` | `from_table` ×5 | DeviceArchive:110 / FrameworkArchive:391 / DriverArchive:743 / FirmwareArchive:971 / KernelArchive:1149 |
| `src/meta.rs` | `from_table` ×1 | ArchivePaths:85 |
| `src/profile.rs` | `parse_*` ×11 | 625 / 682 / 699 / 715 / 727 / 1020 / 1062 / 1126 / 1144 / 1159 / 1190 |
| `src/device/registry.rs` | `parse_*` ×12 | 485 / 515 / 601 / 856 / 882 / 915 / 1035 / 1055 / 1081 / 1089 / 1207 等 |

**反向依赖分两类（解耦时要分开处理，不能一刀切）**

- 纯数据字段持有：`ProfileConfig` 持有 `device: DeviceConfig`、`archive: DeviceArchive`、`frameworks: FrameworkArchive`、`drivers: DriverArchive`、`firmwares: FirmwareArchive`、`kernels: KernelArchive`（`profile.rs:760-774`），merge 透传（:788-792）。
- 行为/编排依赖：`registry()`（`profile.rs:971`）调 `FrameworkRegistry::from_archives(...)`；`active_adapter()`（:981）返回 `Arc<dyn FrameworkAdapter>`。import 见 `profile.rs:19-31`（`FrameworkRegistry`、各 `*Archive`、`FrameworkAdapter`、`DriverBinding`、`LinkMode`、`CapabilityFlag`、`IsaPreference`）。

### 2.2 业界已验证做法

- **配置域与应用域解耦**：纯数据 struct（字段 + `Default` + `validate`）与构造/编排行为分离；用自由装配函数而非把应用构造挂在配置类型上，避免两个关注点耦合。<RichMediaReference>["https://users.rust-lang.org/t/config-loading-and-transformation-patterns/125087"]</RichMediaReference>
- **分层配置**：默认值 → 档案 → 环境/覆写，按优先级叠加；类型安全、缺省可回退。本仓三层链路已符合，保留。<RichMediaReference>["https://crates.io/crates/settings_loader"]</RichMediaReference>
- **单一解析契约消样板**：社区标准是 serde derive 自动生成字段抽取；本仓禁依赖，等价物是仓内定义一个 `FromTable` trait，用 `macro_rules` 收敛白名单校验 + 字段抽取重复样板，底层仍走 `std::toml`。
- **依赖倒置**：高层只依赖中立配置类型；设备实现侧反向依赖配置档案，而不是配置层 import 设备实现类型。<RichMediaReference>["https://labs.phundrak.com/phundrak/sta/src/commit/fd00d1925bb65c8e89d3fdd4cf0bc37339d4735d/specs/constitution.md"]</RichMediaReference>

### 2.3 落点设计（修正原 Batch A）

**A1 新建 `src/config/`（数据 + 解析归位，行为不上搬）**

- `config/mod.rs`：模块声明 + re-export；导出中立解析契约与 `load` 入口。
- `config/schema.rs`：
  - `pub trait FromTable: Sized { fn from_table(table: &Table) -> Result<Self>; }`——与 `Config`（validate）正交：`FromTable` 管解析，`Config` 管校验，命名不混用。
  - 通用 `load<T: FromTable>(table: &Table) -> Result<T>`：装配后串一次 `Config::validate`（若实现了校验契约）。
  - `macro_rules! config_record!`：生成"白名单 `reject_unknown` + 逐字段 extract + 构造"的重复骨架，替代 29 处手写抽取。
- `config/profile.rs`：下沉 7 个 `*Config`（`EngineConfig:48` / `PrecisionConfig:110` / `ParallelConfig:161` / `QuantConfig:222` / `OperatorConfig:415` / `OperatorSetConfig:469` / `ProfileConfig:759`）连同 `TensorSpec / ToleranceSpec / BenchSpec` 等纯画像结构；只留字段、`Default`、数据面 `validate / merge`。
- `config/device.rs`：下沉 5 个 `*Archive`、`DeviceConfig`、`DeviceEntry / FrameworkEntry / DriverEntry / FirmwareEntry / KernelEntry` 等纯档案结构。

**A2 行为留在原位，解析下沉**

- `src/profile.rs` 保留：三层装载（`apply_profile_layer`）、`merge / resolve`、`registry()`、`active_adapter()` 等编排/查询行为。
- `src/device/registry.rs` 保留：登记表查询、族回退、依赖环校验（`require_acyclic`）、派生与合并。
- 解耦验收：`config/**` 不得 `use crate::device::{Archive, Adapter, Registry}`；`profile.rs` 对档案类型的引用改为 `crate::config::device::*`。`registry()/active_adapter()` 作为编排行为留在 profile（或后续 Batch C 上移 Assembler），**不随纯数据下沉**。

**A3 解析收敛（覆盖原任务书漏掉的 23 个 `parse_`）**

- 5 个 device `from_table` + `meta.rs:85` `ArchivePaths` 改为 `impl FromTable`；11 个 profile `parse_*` 与 12 个 device `parse_*` 按族并入对应结构的 `FromTable` 或 `config/` 内的装配自由函数，行为模块内不再出现表→结构字段抽取。
- `meta.rs` 的路径档案归位 `config/`（`ArchivePaths` 纯数据），`validate_meta` 保留为校验原语。

### 2.4 验收（修正原 §3 A 验收）

- 原书：`grep -rn "fn from_table" src/ | wc -l == 1`。**修正**：解析入口统一到 `FromTable::from_table`；行为模块（`profile.rs / device/registry.rs`）内 `fn from_table` 与字段抽取型 `fn parse_` 计数为 0，抽取只出现在 `config/` 内。
- 两文件物理行合计下降 ≥25%（D5 体量复核：1947 + 1805 = 3752）。
- `cargo tree -p llm` 输出与改前一致（零新增依赖）。
- `agent measure` NCLOC 净减达标；注意纯搬文件不减，减量来自宏/通用 `load` 吸收的样板。
- D5"3/4 是表→结构"不预设比例：批次完成后按"字段/解析行 vs 行为行"分类复核，结论写进 PR 描述。

### 2.5 风险与回滚

- 风险：`ProfileConfig::merge` 涉及档案结构叠加（:788-792），下沉时字段引用链要同步改；`active_adapter` 的返回类型 `Arc<dyn FrameworkAdapter>` 留在 profile，避免把接口类型带进 config。
- 回滚：批次独立 commit；config/ 模块摘除即回到原位，行为函数签名不变。

---

## 3. D2 / D3 契约层（P0 仅命名；结构维持）

### 3.1 取证锚点

`src/contract.rs`（213 行）当前已是 ISP 拆分 + blanket 组合：

| 角色子 trait | 行号 | blanket 组合别名 | 行号 |
|---|---|---|---|
| `KernelSelector` | 163 | `KernelRegistry` | 211 / 213（impl :213） |
| `KernelRunner` | 189 |  |  |
| `CollectiveCommunicator` | 58 | `Communicator` | 87 / 89（impl :89） |
| `P2PCommunicator` | 76 |  |  |

- `ExecutableKernel` 已有泛型桥：`impl<K: Operator + ?Sized> ExecutableKernel for K`（:149），**不要再造桥**（任务书 §2 注记正确）。
- `nn/contract.rs`（107 行）：`Layer`:24（8 个具体实现）、`LayerCore<B,E>`:63（0 实现、0 生产调用，仅定义 + 文档 + `nn/mod.rs:16` re-export）、`LayerFactory`:69（1 实现 `FnFactory`，`layers.rs:531`）。
- 剔除 blanket 后的具体实现密度：通信组 0；内核组仅 `Dispatcher`（Selector/Runner 各 1）；Layer 8、LayerFactory 1、LayerCore 0。这是骨架期后端未落地的正常状态。

### 3.2 业界已验证做法

- **ISP（接口隔离）**：客户端不应被迫依赖它不使用的方法；胖接口按用途拆成聚焦小 trait，实现类只实现它需要的角色。<RichMediaReference>["https://corrode.dev/blog/thinking-in-traits/","https://abstractopedia.org/domain-specific/interface_segregation_principle/"]</RichMediaReference>
- **Candle 对标**：后端抽象拆成 `BackendDevice`（设备级：分配/RNG）与 `BackendStorage`（存储级：算术/卷积）两个聚焦 trait，而非单一胖后端 trait。<RichMediaReference>["https://deepwiki.com/huggingface/candle/3-device-abstraction-and-backends"]</RichMediaReference> Burn 则泛型 over 单一 `Backend`，并用 decorator（Fusion/Autodiff）包装内部 backend。<RichMediaReference>["https://crates.io/crates/burn-candle/"]</RichMediaReference>
- **blanket 组合是 std 验证模式**：`impl<T: A + B> C for T {}` 让满足子族的类型自动获得宽别名，既保留角色边界，又给消费侧一个便捷绑定点（同 `Display → ToString`）。<RichMediaReference>["https://doc.rust-lang.org/book/ch10-02-traits.html"]</RichMediaReference>

### 3.3 裁决

**B1 命名收敛（采纳，低风险）**

- `git mv src/nn/contract.rs src/nn/layer.rs`，`nn/mod.rs` 改模块名与 re-export；此后 `contract` 仅指 `src/contract.rs`。对标 Candle：core 接缝（`contract.rs`）与 nn 层契约（`layer.rs`）本就分属两层，命名不应共用 `contract`。

**B2 LayerCore（保留 + 显式冻结，不删不引）**

- 证据：`LayerCore<B: Backend, E: Scalar>` 是后端单态前向预留轨，注释明确对标 `KernelOp ↔ Operator` 分工（`nn/contract.rs:58-62`）；后端内核落地被 P2 前置阻塞（见 #20 结论）。
- 处置：在 trait 注释与 `nn-design.md` 标注"P2 预留轨，v1 无实现、禁止 v1 生产代码引用"；保留 `nn/mod.rs:16` re-export 以维持契约锚点。这不是"留中间态"，而是显式冻结的扩展点。
- 若决策改为删除：必须同步移除 re-export（`nn/mod.rs:16`）、清理 `nn-design.md` D6/G4 段落、确认无 v1 引用；二选一，不留半吊子。

**B3 合并/删别名（否决）**

- 文档提议：`KernelSelector + KernelRunner` 合并回 `KernelRegistry`；删 `Communicator` 空组合 trait，签名直接写 `Collective + P2P`。
- 否决理由：
  1. 逆 ISP：只读查询侧依赖 `Selector`、执行侧依赖 `Runner`、通信消费侧已收窄到 `P2PCommunicator`（#15）；合并会让只读路径被迫感知执行方法。
  2. blanket 别名有独立价值：上层 `nn/pipeline/graph` 用 `KernelRegistry`/`Communicator` 表达"全能力"绑定点；删掉别名会逼每个消费者写联合 bound，收益为负。
  3. 与 Candle 双 trait 对标相悖，且回退 #13/#15 已通过门禁的隔离成果。
- 维持现状：子 trait 拆分 + blanket 组合别名不动。

### 3.4 验收（修正原 §3 B 验收）

- 原书：`pub trait ≤ 48`、`contract.rs` 公开 trait ≤ 8。**修正**：不为凑数合并 ISP trait。保留拆分后 contract.rs 仍 10 个（含 2 个 blanket 别名）；唯一可减的 trait 数来自 LayerCore 删除（若走删除分支，−1）。
- `cargo check --all-features` 零错零警；B1 改名后 re-export 与文档链接一致。

---

## 4. D4 装配单点（P1，Batch C）

### 4.1 取证锚点（三处入口，分属三层）

| 层 | 位置 | 入口签名 |
|---|---|---|
| 内核表登记 | `registry.rs:106` | `register(&mut self, kernel: Arc<dyn Kernel>)`；`:113` `register_fallback(OpKind, Arc<dyn Kernel>)` |
| 编译产物绑定 | `graph.rs:296` | `Executable::new(Vec<Arc<dyn ExecutableKernel>>, Vec<VMInstruction>)` |
| 流水线持注册表 | `pipeline.rs:146` | `DevicePipeline::new<R: KernelRegistry + 'static>(registry: R, parallel)` |

- 现状：`Dispatcher::from_profile`（`registry.rs:100`）只灌算子配置；内核登记、Executable 装配、Pipeline 构造分散在测试回路与上层调用点。
- 前置阻塞：图 lowering（`Graph → Executable` 指令发射）仍是 P2（`graph.rs:293` 注释），编译产物段当前只能供装配层/测试绑定已选内核。

### 4.2 业界已验证做法

- **Composition Root / Facade**：单一装配点拥有所有具体类型的构造与串联；其余层只依赖抽象。Assembler 是应用相关代码，知道全部具体实例，注入对象生命周期归属它。<RichMediaReference>["http://www.shturl.cc/4861736e317d604a34ef54b2c5ac98fb"]</RichMediaReference> Rust 圈惯例用显式装配函数/struct，不引入 DI 容器。<RichMediaReference>["https://rustmagazine.github.io/rust_magazine_2021/chapter_4/facade.html"]</RichMediaReference>
- 对标：引擎入口完成 backend/注册表实例化，算子与层只接 trait 对象；新增后端只在根节点登记一次。

### 4.3 落点设计

**C1 新增 `src/assemble.rs`（Composition Root）**

- `Assembler`（或 `assemble(profile: &ProfileConfig) -> Assembled { registry: Dispatcher, pipeline: DevicePipeline, executable: Option<Executable> }`）：一步完成 `Dispatcher` 构造 → 算子配置灌入 → 内核登记 → Pipeline 装配。
- `Executable::new`、`DevicePipeline::new`、`Dispatcher::register/register_fallback` 的具体构造收编到 Assembler 内，三处 `new` 降为 `pub(crate)`。
- 边界：Assembler 允许依赖具体 `Dispatcher / Context / Executable`；`contract.rs`、`nn/layer.rs` 不反向依赖 Assembler（DIP 方向不变）。

**C2 消费侧只取产物**

- `graph.rs / pipeline.rs` 不再各自接收 kernel 集合或自构注册表，统一从 Assembler 取；`registry.rs` 的 `register_config / register_configs` 编排并入 Assembler（登记表 `CandidateTable` 留在 registry）。

**P2 留口**

- lowering 未落地前，`Executable` 装配先留接口位；指令发射在 P2 lowering 落地后补进同一 Composition Root，不再开第二个装配点。

### 4.4 验收（修正原 §3 C 验收）

- `grep -rn "Vec<Arc<dyn" src/` 只出现在 `assemble.rs` 与 `registry.rs`。
- 模拟"新增一条栈"：只改 `.cargo/` 档案 + `config/device.rs` 一个枚举/常量，`src/` 其余零改动；模拟清单列进 PR 描述。
- 前置：Batch A 的配置类型已稳定，Assembler 直接消费 `config/` 档案。

### 4.5 风险

- `DevicePipeline::new<R: KernelRegistry>` 是泛型入口，收编为持有 `Box<dyn KernelRegistry>` 时注意对象安全与既有测试夹具；保持 `Dispatcher` 单一具体注册表实现路径。
- lowering P2 落地前，C1 只能收编注册表 + 流水线两段，不要为凑"一步产出三产物"伪造编译产物装配。

---

## 5. 批次排期与依赖

| 批次 | 内容 | 依赖 | 门禁 |
|---|---|---|---|
| P0-A | 配置收口：`config/` 分层、`FromTable` 契约、29 处解析下沉、解除 profile→device 反向依赖 | 工作树先清干净 | fmt / clippy -D warnings / test / --all-features；NCLOC 净减 |
| P0-B1 | `nn/contract.rs` → `layer.rs` 命名收敛；LayerCore 冻结标注（或删除分支） | 无 | check --all-features 零错警 |
| P1-C | Composition Root `assemble.rs`；注册表/流水线构造收编 | A 配置稳定 | 同上门禁；`Vec<Arc<dyn` 落点收窄 |
| P2 | 后端内核落地后评估抽象密度；LayerCore 对接单态轨；graph lowering 进 Root | 真实 FFI/后端落地 | 按当时回滚清单 |

> 批次顺序：A → B1 → C。B3 不进入排期；LayerCore 删除与否需一次定调，不允许跨批次反复。

---

## 6. 自检报告

### 6.1 证据可核验性

- 所有行号锚点来自当前工作树 grep / Read，可逐条 `sed -n` 复核。
- 基线计数（81 / 30,688 / 54 / 20 / 6）与 §1 复算一致；解析面补充计数 23 个 `parse_`、6 个 `impl Config for`。
- 未度量项显式标注：D5 的"3/4 比例"为定性估计，需在 A 批次后按函数分类实测。

### 6.2 多维评分（当前状态 → 方案目标）

| 维度 | 现状 | 目标 | 依据 |
|---|---|---|---|
| 配置内聚 | 两套解析、反向依赖设备类型 | 配置域纯数据 + 单一解析契约，DIP 反向 | D1 取证 + 2.2 |
| 契约边界 | ISP 已落地，命名混用 | 命名收敛，角色边界维持 | 3.1 + 3.3 |
| 抽象/实现匹配 | 骨架期低密度，属正常 | 不提前合并抽象，等后端落地 | 3.1 计数剔除 blanket |
| 装配单点 | 三处入口分散 | 单一 Composition Root | 4.1 + 4.3 |
| 依赖纪律 | 零外部依赖 | 维持零新增 | §1 铁律 |
| 可减量 | 解析样板重复 | 宏/通用 load 吸收，NCLOC 净减 | 2.4 度量口径 |

### 6.3 与原任务书差异清单（供决策者对照）

1. A3 范围：6 → 覆盖 29 处解析入口。
2. B3：合并/删别名 → 否决，保留 ISP + blanket。
3. B2：二选一删或补实现 → 改为"显式冻结 P2 预留"，删除作为备选分支。
4. C：三产物一步装配 → v1 先收编注册表 + 流水线，Executable 段留 P2 接口位。
5. 验收 `trait ≤ 48`：不设合并性指标；trait 数只随 LayerCore 分支变化。

### 6.4 开工前待办

- [ ] 提交/暂存当前工作树既有改动，使 `git status --porcelain` 干净。
- [ ] `cargo run -q -p agent -- measure` 记录开工基线 NCLOC。
- [ ] 对 B2 定调：LayerCore 冻结标注 还是 删除（一次决定）。
- [ ] 按 `agent plan` 排队列，逐批 `brief <id>` → 改 → `measure` → `ship <id> --evidence`。
