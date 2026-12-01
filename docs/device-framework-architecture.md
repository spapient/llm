# 设备平台装配层架构设计（`src/device/framework.rs`）

状态：已落地（多轮重构后）；代码锚点 `src/device/framework.rs`，模块说明 `src/device/README.md`。
本文记录该层的需求、结构与关键决策（ADR），供后续 P1 探测 / P2 原生句柄接通时回查取舍。

## 1. 需求摘要

功能需求：

- 一条硬件栈 = 一个 `Platform`（适配契约 + 可选探测 / 驱动 / 固件上报端口），新增栈只实现一次并登记一次。
- 归属（哪台设备走哪条栈）与能力画像以 `DeviceArchive` 为唯一事实源；栈名开放登记，代码不维护具名栈枚举。
- 编译门控与档案归属正交：feature 控制"是否随产物编入"，档案控制"哪些设备可用"。
- 注册表提供 `select`（首个管理设备者）、`resolve`（声明栈优先，未注册回退）、`frameworks_for`（autotune 候选）、`probe/driver/report`（端口提取）。
- 骨架期句柄语义明确：归属内零值占位，归属外 `UnsupportedDevice`。

非功能需求：

- 热路径（`supports` / `capability` / 端口提取）零堆分配、按键直取，不回扫档案。
- 装配期一趟扫描完成归属分桶，不产生重复构造路径。
- 新增能力标志只改一处定义；新增栈不改注册表遍历与解析逻辑。
- 测试与装配共用同一档案事实源，不在测试内联第二份设备画像。

## 2. 结构

```mermaid
graph TD
    DT["device.toml"] --> DA["DeviceArchive"]
    FT["framework.toml"] --> FA["FrameworkArchive"]
    DA --> ALL["BundlePlatform::all()<br/>一趟扫描按栈分桶"]
    FA --> GATE["compiled()<br/>GATED_FEATURES + 平台约束"]
    ALL --> GATE
    GATE --> REG["FrameworkRegistry"]
    REF["ReferencePlatform<br/>常驻 CPU + CpuProbe/Driver/Firmware"] --> REG
    REG --> SEL["select(device)"]
    REG --> RES["resolve(device, framework)"]
    REG --> PORT["probe / driver / report"]
    RES --> CTX["Context<br/>Arc&lt;dyn FrameworkAdapter&gt;"]
    CTX --> CAP["capability() → Capability 位掩码"]
    CAP --> DISP["dispatch / KernelEligibility 资格谓词"]
```

数据流要点：

- `Ownership = HashMap<DeviceKind, HashMap<Box<str>, Capability>>`：装配期一次派生，运行时 `kind → vendor` 两级按键取值。
- `Capability { flags: u8, shared_mem_bytes, max_threads }`：标志定义只在 `CapabilityFlag`，`mask()/supports()/with()` 均为 `const fn`。
- `Platform` 端口默认 `None`，`BundlePlatform` 是空 impl；只有 `ReferencePlatform` 覆盖三端口。

## 3. 关键决策（ADR）

### ADR-001 平台按不变量分型，而非 `Option<Vec>` 双模式

- 决策：`ReferencePlatform`（`supports = is_cpu`，捆绑主机三端口）与 `BundlePlatform`（档案归属快照，端口默认 `None`）分为两个类型。
- 备选：单 struct 以 `devices: Option<Vec<_>>` 同时扮演两种角色（初版做法）。
- 后果：热路径无模式分支；`BundlePlatform` 不再携带三个恒 `None` 的端口字段；每种类型的不变量在定义处即可读。
- 代价：两份 `FrameworkAdapter` impl 存在少量样板（`framework()` / `capability()`）。

### ADR-002 归属快照用嵌套 `HashMap`，而非线性 `Vec` 或元组键

- 决策：`kind → vendor → Capability` 嵌套表，`entry().or_insert_with()` 表达"同 `kind + vendor` 首条画像生效"。
- 备选：`Vec<SupportedDevice>` 线性扫描 + O(n²) 手写去重；`HashMap<(DeviceKind, Box<str>), _>` 元组键。
- 后果：查询零分配（`HashMap<Box<str>, _>::get(&str)` 借用查表）；元组键方案每次查询都要 `Box::from(vendor)` 分配，故否决。
- 代价：同 `kind + vendor` 多型号只保留首条画像（见 R2）。

### ADR-003 能力标志收敛为位掩码

- 决策：`CapabilityFlag` 变体声明序即位号，`Capability` 只存 `flags: u8` + 两个实测数值字段。
- 备选：5 个 `pub bool` 字段 + `supports()` 五臂 match。
- 后果：新增标志只动枚举与名表，资格谓词、档案派生、P2 实测置位自动生效，消除三处同步点；`supports` 热路径单次位与。
- 代价：`Debug` 输出为掩码数值而非具名字段；`u8` 上限 8 个标志（见 R3）。

### ADR-004 装配一趟扫描按栈分桶

- 决策：`BundlePlatform::all(archive)` 单趟产出全部栈的归属快照（桶序 = 条目最优栈优先序），`from_archives` 只做门控过滤。
- 备选：每登记一个栈回扫一次全档案（`S × N`），注册表侧再去重。
- 后果：注册表与测试共用唯一构造路径，不存在第二套归属逻辑；`select` 回退顺序由桶序确定。
- 代价：`all()` 内部的 `position + push` 查找桶（桶数 ≤ 栈数，常数极小）。

### ADR-005 编译门控收敛为常量表 + 三方对账

- 决策：`GATED_FEATURES: &[(&str, bool)]` 集中 `cfg!` 字面量判定；档案 feature 名、`Cargo.toml [features]`、本表由测试两两对账。
- 备选：栈名 → feature 的代码映射表，或把 `cfg!` 散到各栈实现里。
- 后果：启用判定只有一处；档案登记了未声明的 feature 会在测试期暴露，而非静默不编入。

### ADR-006 句柄语义单一收口

- 决策：`placeholder_handle(device, owned)` 统一"归属内零值占位 / 归属外 `UnsupportedDevice`"。
- 备选：各平台自行 `Ok(NativeHandle { raw: 0 })`（初版对任意设备都发零句柄）。
- 后果：P2 接入真实上下文时只有一个替换点；越权取句柄不再静默成功。

### ADR-007 L2 绑定侧闭环：档案 version 字段 + Cargo optional 依赖 + 对账测试

- 决策：`FrameworkDep` 增加 `version` 字段作为版本事实源；Cargo 清单把各绑定 crate 声明为 `optional = true`，主栈 feature 经 `dep:<crate>` 聚合、子能力经 `crate/<feature>` 增量开启；`binding_manifest_matches_archive` 测试对账「crate 名 / version / optional / feature 聚合」四项。
- 备选：版本只留在 Cargo 清单、档案不登记（双写漂移，否决）；用 build.rs 读档案生成依赖（Cargo 依赖表不能在构建期生成，不可行）。
- 后果：档案 ↔ 清单 ↔ 代码三方同源，主栈 `backends-all` 可解析编译；版本变更只改档案一处，对账测试拦截漂移。
- 代价：`feature` 值（子 feature 名）仍需在清单与档案各写一份，属 Cargo 边界不可避免的重复，靠对账测试兜底。

## 4. 风险与缓解

| 编号 | 风险 | 缓解 |
| --- | --- | --- |
| R1 | 档案变更后注册表快照过期 | 文档约定重建；如需热更新，加版本号或 `OnceLock` 缓存重建 |
| R2 | 同 `kind + vendor` 多型号共享首条画像（如 T600 / A3000M） | 运行时身份不带型号是既定语义；P1 探测回填型号后改精匹配，快照结构无需变 |
| R3 | `flags: u8` 最多 8 个能力标志 | 超限升 `u16/u32` 或引入位图类型，`mask()` 单点改动 |
| R4 | 原生栈三端口仍为 `None`，真实 FFI 未接通 | 属 P2 既定范围；`Platform` 默认实现保证装配不被阻塞 |
| R5 | `ProfileConfig::active_adapter()` 每次调用重建注册表 | 若进入热路径，在 `ProfileConfig` 上缓存 `OnceLock<FrameworkRegistry>` |

## 5. 验证

- `cargo test --lib`：368 通过；`--features metal,cuda,rocm` 下 device 模块 36 通过（门控两态均覆盖）。
- `cargo check --features backends-all`：主栈六条绑定依赖全部可解析、可编译（L2 接线验证）。
- `cargo clippy --lib --tests -- -D warnings`：零告警；`cargo fmt --check`：通过。
- 行为级测试覆盖：归属与画像派生、非归属取句柄报错、门控两态、`resolve` 声明栈命中与回退、端口随栈落地状态、feature 三方对账。
