# 任务：contract / trait / config 三层收敛（可直接投喂外部模型）

仓库：`/Users/fei/Documents/llm`（Rust 单 crate `llm`，workspace 成员 `xtask` / `testkit` / `agent`）。
你的身份：本仓的资深重构执行者。目标不是"写更多抽象"，而是**让三层各归其位、代码净减、此后加一条后端只改档案**。

---

## 0. 铁律（违反任一条，整批作废）

1. 每批改动必须走闭环：`plan` → `brief <id>` → 改代码 → `measure` → `ship <id> --evidence "…"`，以 `ship` 退出码为准（0 通过 / 1 门禁失败 / 2 越界或减量不足）。
2. 改完必须全绿：`cargo fmt --all && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace && cargo check --all-features`。
3. 禁止新增任何依赖（`Cargo.toml` 的 `[dependencies]` 一行都不许加）。
4. 测试只准用 `rstest`（`#[rstest]` + TOML 档案），禁止裸 `#[test]`。
5. **把一个大文件拆成几个小文件不算减量**，只认 `agent measure` 的 NCLOC 实测净减。
6. 禁止用 `#[allow(...)]` 压告警、禁止改测试让它通过、禁止 commit message 写"优化文档"。
7. 不许动 `src/reference.rs` 的数值语义（它是对拍基准）。
8. 每批独立提交、独立可回滚；一批没 ship 通过，不许开下一批。

---

## 1. 实测基线（2026-12-02，你必须先自己复测一遍）

```
src: 81 文件 / 30,688 物理行 / NCLOC 24,879
```

模块分布（物理行）：

| 模块 | 文件 | 行数 |
|---|---|---|
| (root) | 13 | 7,908 |
| device | 7 | 6,199 |
| std | 17 | 4,022 |
| format | 5 | 3,179 |
| weight | 6 | 2,055 |
| dtype | 4 | 2,019 |
| nn | 5 | 1,163 |
| engine | 6 | 1,112 |
| train | 4 | 970 |
| tile | 5 | 887 |
| prof | 5 | 761 |
| cli | 4 | 413 |

根目录大头：`reference.rs` 2,529 / `profile.rs` 1,947 / `registry.rs` 789 / `graph.rs` 482 / `contract.rs` 213 / `pipeline.rs` 238。

全局计数（复核用）：

```
grep -rn "^pub trait" src/ | wc -l            # 54
grep -rn "^pub struct [A-Za-z]*Config" src/ | wc -l   # 20
grep -rn "fn from_table" src/ | wc -l         # 6
```

---

## 2. 现状判定（已核实，带锚点；不要重新论证，直接进入 §3）

**D1 配置层有两个家，且都手写解析。**
`src/profile.rs`（1,947 行，7 个 `*Config`：`EngineConfig`:48 / `PrecisionConfig`:110 / `ParallelConfig`:161 / `QuantConfig`:222 / `OperatorConfig`:415 / `OperatorSetConfig`:469 / `ProfileConfig`:759）与 `src/device/registry.rs`（1,805 行，5 个 `*Archive`：`DeviceArchive`:102 / `FrameworkArchive`:385 / `DriverArchive`:737 / `FirmwareArchive`:965 / `KernelArchive`:1143，`from_table` 在 110/391/743/971/1149）各自 `use crate::std::toml` 手搓"表 → 结构"，再加 `src/meta.rs:85` 一处。
后果：`profile.rs` 顶部 `use crate::device::{DeviceArchive, DeviceConfig, DriverArchive, …, KernelArchive, FrameworkAdapter}` —— **配置层反向依赖设备实现类型**；加一个设备字段要改 2 文件 3 处。

**D2 契约层被同名切成两半。**
`src/contract.rs`（213 行，10 个 trait：`ExecutionContext`:27 / `ExecutableKernel`:41 / `CollectiveCommunicator`:58 / `P2PCommunicator`:76 / `Communicator`:87 / `Operator`:97 / `Kernel`:132 / `KernelSelector`:163 / `KernelRunner`:189 / `KernelRegistry`:211）与 `src/nn/contract.rs`（107 行，3 个：`Layer`:24 / `LayerCore`:63 / `LayerFactory`:69）。
注意：`ExecutableKernel` **已有** blanket impl（`contract.rs:147-149`，`impl<K: Operator + ?Sized> ExecutableKernel for K`）——**不要再造一个桥**，这是已完成项。真正的缺口是 `LayerCore` 零实现、零引用（全仓仅出现在 `nn/contract.rs:63` 与 `src/nn/nn-design.md`）。

**D3 抽象密度高于实现密度。**
54 个 trait 中，`CollectiveCommunicator` / `P2PCommunicator` / `Communicator`、`KernelSelector` / `KernelRunner` / `KernelRegistry`、`Layer` / `LayerCore` / `LayerFactory` 三组"三件套"各自只有 1 个实现或 0 个实现（`Communicator`/`KernelRegistry` 是空组合 trait）。

**D4 装配入口有三处，没有单一装配点。**
`registry.rs:106/113` 收 `Arc<dyn Kernel>`；`graph.rs:296` 收 `Vec<Arc<dyn ExecutableKernel>>`；`pipeline.rs:146` 收 `R: KernelRegistry`。同一件事（把实现接进执行）三个入口，新增一条栈要在三处各接一次。

**D5 大文件里 3/4 是"表 → 结构"。**
`profile.rs` 1,947 + `device/registry.rs` 1,805 = 3,752 行，其中绝大部分是字段搬运与解析，不是行为。

---

## 3. 三批任务（按顺序做，每批单独 ship）

### Batch A — 配置收口（P0，目标净减 600~900 行）

- A1 新建 `src/config/`：`mod.rs` + `schema.rs`（**一个** `FromTable` trait 驱动 + **一个**通用 `load`）+ `profile.rs`（搬 7 个 `*Config`，纯数据：字段 + `Default` + `validate`）+ `device.rs`（搬 5 个 `*Archive`）。
- A2 `src/profile.rs` 与 `src/device/registry.rs` 只保留"行为"（装载顺序、叠加、校验、登记表查询与派生），解析全部下沉 `config/`；`profile.rs` 不得再 `use crate::device::{…Archive…}`，改为 `use crate::config::device::*`。
- A3 6 处 `fn from_table` 收敛成 1 个 `FromTable` 实现（手写或 macro_rules 生成），`src/meta.rs:85` 一并归位。
- 验收（全部满足才算过）：`grep -rn "fn from_table" src/ | wc -l` == 1；两文件物理行合计下降 ≥25%；`cargo tree -p llm` 输出与改前一致；`agent measure` NCLOC 净减 ≥600。

### Batch B — 契约归一（P0，结构优先，行数目标 −40）

- B1 `git mv src/nn/contract.rs src/nn/layer.rs`，`nn/mod.rs` 改模块名与 re-export；`contract` 这个词此后只指 `src/contract.rs` 一个文件。
- B2 对 `LayerCore` 做二选一，**不许留中间态**：删（并同步 `nn-design.md` 的 D6/G4 段落标注"已废弃"），或给 1 个 CPU 实现 + 1 个 rstest 与 `dyn Layer` 路径对拍一致。选择理由写进 PR 描述一句话。
- B3 三件套收敛：`KernelSelector` + `KernelRunner` 合并为 `KernelRegistry` 单 trait（`Dispatcher` 是唯一实现，直接改它）；`Communicator` 这个空组合 trait 删除，签名处直接用 `CollectiveCommunicator + P2PCommunicator`。
- 验收：`grep -rn "^pub trait" src/ | wc -l` ≤ 48；`src/contract.rs` 公开 trait ≤ 8；`cargo check --all-features` 零错零警。

### Batch C — 装配单点（P1，目标净减 200~300 行）

- C1 新增 `src/assemble.rs`：`Assembler` 从 `ProfileConfig` 一步产出 `(Registry, GraphRunner, Pipeline)`，三处 `new` 降为 `pub(crate)`。
- C2 `graph.rs` / `pipeline.rs` 不再各自接收 kernel 集合，统一从 `Assembler` 取；`registry.rs` 的 `register_config*` 并入 `Assembler`。
- 验收：`grep -rn "Vec<Arc<dyn" src/` 只出现在 `assemble.rs` 与 `registry.rs`；模拟"新增一条栈"只改 `.cargo/` 档案与 `config/device.rs` 一个枚举/常量，`src/` 其余零改动（在 PR 描述里列出该模拟清单）。

---

## 4. 每批交付的固定格式

```
批次：A / B / C
改动：file.rs:12-88 做了什么（≤3 行/文件）
NCLOC：24,879 → X（agent measure 原始输出粘贴）
门禁：fmt/clippy/test/--all-features 四行结果尾部
ship：exit=0，commit=<sha>
一句话：为什么这样更简单
```

## 5. 判失败的情形（出现即整批回滚重做）

- 只改注释 / 只改文档 / 只拆文件 / 只重命名，NCLOC 不降。
- 加 `#[allow]`、加依赖、改测试断言、跳过 `--all-features`。
- 保留 `LayerCore` 却无实现无删除理由（"以后做"不算理由）。
- commit message 不含 `A1:` / `B2:` 这类任务号。

## 6. 起手命令

```
cd /Users/fei/Documents/llm
git status --porcelain            # 必须干净，脏就先问
cargo run -q -p agent -- plan     # 看任务表与 net_lines 承诺
cargo run -q -p agent -- measure  # 记录本次基线（必须做）
cargo run -q -p agent -- brief C1 # 开工前读该任务边界
```
