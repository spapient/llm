# round20 · 宪法 P0 测绘五件套与基线冻结状态

> 取证时点 2026-12-04；本轮 **不改任何生产代码**（§11）。所有结论带源码锚点；度量五数 (A,Q,R,D,L) 未由命令产出前不写入基线，手填数字按 F12 作废。
> 裁决顺序：功能正确 > 质量门禁 > 架构不变量 > 复用率 > 代码量。

## 0. 本轮边界与基线状态

### 0.1 采集器已落地（P0.5）

宪法 §2 要求 L/D/R/A/Q 五数由 `cargo xtask audit --json` 产出并落 `docs/audit/<date>.json`。采集器已实现于 `xtask/src/audit.rs`：`audit --json` 输出到 stdout，`--write` 落盘 `docs/audit/<local-date>.json`。仅带 `--json` 进入度量采集器，否则阶段表内 `audit`（`stage.rs:128`，`cargo audit` 安全审计）编排不变。采集器属工具层，不依赖被测生产实现。

### 0.2 冻结基线（命令产出，`docs/audit/2026-12-04.json`）

> 下列数字全部由 `audit --json --write` 产出，非手填（F12）。基线绑定本机画像；后续轮次同命令复采对照。

| 维度 | 字段 | 基线值 |
| --- | --- | ---: |
| M1 L | files / code / blanks / comments | 153 / 35564 / 4079 / 5485 |
| M2 D | clusters(8 行窗口) / duplicated_lines / duplication_pct | 2063 / 44 / 0.0012 |
| M3 R | shared_pub / total_pub / ratio | 594 / 1059 / 0.5609 |
| M4 A | cycles / cross_layer_refs / pub_items / multi_concern_files | 0 / 13 / 1059 / 82 |
| M5 Q | prod_unwrap_expect / prod_panic / prod_unsafe / error_enum_count | 60 / 7 / 70 / 1 |
| M5 Q | clippy_warnings / coverage_pct | null（由 clippy / cov 门禁阶段产出，采集器不重复 spawn、不手填） |

### 0.3 口径限制（P1 收紧项，不影响本轮冻结）

- **M3 R**：当前为 pub 定义名被 ≥2 个非定义文件引用的计数，近似行级复用率；非实现行级归因，精确到行的复用分析留 P1。
- **M2 D**：`clusters` 为 8 行规范化窗口跨文件命中簇；`duplicated_lines` 为跨文件去重后的规范化行，不乘窗口重叠数。语义同构（类型/控制流等价）检测留 P1。
- **M4 concern**：判据为单文件类型定义（struct/enum/trait/type）数 >1；"两个无关概念"的语义判定留 P1，当前 82 文件为线索清单。
- **M4 跨层边**：13 条已列 `cross_layer_edges`，其中 11 条为底层模块引用 `device::DeviceId`（类型归属错位线索，宜下沉中立标识模块），2 条 `nn→pipeline` 为真反向，P1 逐条处置。
- **M5 红线**：按首个 `#[cfg(test)]` / `mod tests` 切分生产段；`unsafe` 为词面计数（含 `unsafe impl`/注释），P1 收紧到 `unsafe fn`/块。

## 1. 重复清单（S1–S4 分类，锚点到行号）

> 重复来源先分类再动手；S1 笛卡尔积、S2 同构副本、S3 双份事实、S4 转发层。D 命中数待 M2 引擎，下列为人工定位候选。

### S2 同构副本（复制后微调，差异可变参数）

| # | 锚点 | 重复形态 | 差异点 | 预估动作 | 风险 |
| --- | --- | --- | --- | --- | --- |
| S2-1 | `device/registry.rs:404/764/1012/1280` | 四族 `get(name)`：`Vec<E>.iter().find(同名键)` 逐行同构 | 条目类型 + 键访问器 | 泛型 `ArchiveList<E: Named>` 承载查找 | 低 |
| S2-2 | `device/registry.rs:421/815/1017/1285` | 四族 `merge(base, overlay)`：`merge_by_key` 同构 | 键闭包 | 同上容器合并 | 低–中 |
| S2-3 | `device/registry.rs:391/751/999/1267` | 四族 `from_table` 骨架：reject_unknown → validate_meta → table_array → map parse → validate | 解析函数 / 键表 | 装配助手 + 解析闭包注入 | 中 |
| S2-4 | 前序 D106 已落地 | storage 四 LazySource 读入校验 | — | 已复用 `remote::check_range`，闭合 | — |

### S3 双份事实（常量/默认/字段表/文案多处）

| # | 锚点 | 双份形态 | 处置方向 | 风险 |
| --- | --- | --- | --- | --- |
| S3-1 | `device/framework.rs:11-19` cfg 元组与档案 feature 映射 | 七栈 feature 名两处出现 | 单源派生（待二次取证行号） | 中 |
| S3-2 | 待 M2 命中 | 常量/默认值跨模块副本 | schema 唯一事实源 | — |

### S4 转发层（单实现 trait / 一次封装 / 纯转发）

| # | 锚点 | 形态 | 实现数 | 消费文件数 | 裁决 |
| --- | --- | --- | ---: | ---: | --- |
| S4-1 | `cli/transport.rs:498 InferenceService` | 仅 `EngineService` 一实现 | 1 | 1（本文件） | **观察项**：整段 dead_code 预留（P2 服务入口未接线）；接线后若仍单实现再删，本轮不动 |
| S4-2 | `api/contract.rs:6 Port` | 纯标记上界，impl=0 | 0 | 9（被 trait 继承） | 保留作约束上界；P1 核是否可并入调度上界 |
| S4-3 | `api/dispatch.rs:39 KernelRunner` | impl=1 | 1 | 13 | 单实现高引用；P1 核实现类是否应直连 Dispatcher |
| S4-4 | `api/dispatch.rs:13 KernelSelector` | impl=1 | 1 | 5 | 同上 |
| S4-5 | `api/dispatch.rs:60 KernelRegistry` | 组合聚合 trait，impl=0 | 0 | 10 | 保留聚合面；核是否薄组合 |

### S1 笛卡尔积（dtype×op / backend×capability / format×dtype）

| # | 锚点 | 积形态 | 现状 |
| --- | --- | --- | --- |
| S1-1 | `device/driver.rs` 七栈缓冲族 × 五槽（alloc/free/upload/download/sgemm） | backend×slot | 前期 #55–#73 已按栈收口；剩余为栈特有符号差异，**不参与本轮减码**（FFI 高风险，ADR-19-3） |
| S1-2 | `dtype/codec.rs` 位级转换族 | dtype×精度 | 集中单模块，driver 经 use 复用，非重复（audit-measure-style §3.4 已证） |

## 2. 复用候选（实现数 · 消费点 · 预计 ΔR）

> R 口径（M3）：跨模块引用 ≥2 的 pub 实现行 / 实现总行。ΔR 为预估方向，实测待命令。

| 抽象 | 实现数 | 跨模块消费文件 | C4 判定 | 预计 ΔR | 备注 |
| --- | ---: | ---: | --- | ---: | --- |
| `engine::Model` | 4 | 1（transport） | 实现 ≥2 成立；消费点偏低 | 持平 | 端口在服务接线后消费点上升 |
| `engine::Sampler` | 2 | 引擎内 | 成立 | 持平 | greedy/top-p 两实现 |
| `engine::Tokenizer` | 4 | 引擎内 | 成立 | 持平 | — |
| `storage::LazySource` | 5 | storage 内 + remote 适配 | 成立 | 持平 | 五后端同端口 |
| `storage::MemoryBlock` | 2 | storage 内 | 成立 | 持平 | — |
| `device::FrameworkAdapter` | 3 | device 内 | 成立 | 持平 | — |
| `device::Platform` | 2 | framework 内 | 成立 | 持平 | Reference/Bundle 两平台 |
| `context::Context` | 类型 | 10 文件 | 高频核心 | 持平 | 不得反转依赖 |
| `registry::Dispatcher` | 类型 | 10 文件 | 高频核心 | 持平 | 唯一派发接缝 |
| `device::Framework` | 开放标签 | 8 文件 | 高频核心 | 持平 | — |
| `cli::transport::InferenceService` | 1 | 1 | **不成立**（预留） | — | 见 S4-1 |

## 3. 架构问题（环 · 跨层 · 职责混杂，人工初判）

### 3.1 依赖方向核查（只读 grep）

| 检查 | 结果 | 证据 |
| --- | --- | --- |
| src → cli 反向引用 | **0** | `use crate::cli` / `use llm::cli` 在 src 内 0 命中；cli 为上层叶子 |
| nn → engine 反向引用 | **0** | `use crate::engine` 在 src/nn 内 0 命中 |
| engine → driver 直连 | 无 | engine 仅经 `Context` 接缝取 `Framework/DeviceId`（model.rs:8-9）；engine.rs:213 在 tests mod |
| api 居中立底部 | 被 19 文件引用，不回引上层 | api 被 registry/nn/graph/train/device/context 等依赖 |

> 环数与跨层引用的 M4 正式值待采集器构建 import 图；当前人工初判**未见显式环与跨层反向**。

### 3.2 职责混杂线索（单文件 >1 概念，待 M4 单文件变化原因数核定）

| 锚点 | 规模 | 混杂线索 |
| --- | ---: | --- |
| `device/registry.rs` | 2114 行 / 五族 Archive | Device/Framework/Driver/Firmware/Kernel 五族同文件；可按族拆子模块，档案解析与目录查询混排 |
| `device/driver.rs` | 4292 行 / 151 fn / 生产 unsafe 60 占大头 | 七栈 FFI 桥接同文件；栈边界由 cfg 分段 |
| `cli/transport.rs` | 1155 行 | 连接状态机/连接矩阵/信封收发/服务端/服务适配同文件；整段 dead_code 预留 |
| `reference.rs` | 6985 行 | 参考轨 oracle + adjoint，**并行在途，隔离不碰** |

## 4. 质量欠账（Q）

### 4.1 非测试红线（参照口径，待 M5 命令复核）

| 区域 | 生产段 unwrap/expect（参照） | 处置分级 |
| --- | ---: | --- |
| engine | 低（tests 切分后） | 端口装配兜底，P1 逐条核不变量型 |
| device | driver FFI 为主 | SAFETY 注释边界，不改（ADR-19-3） |
| cli | 服务绑定/地址兜底 Internal 映射 | P2 服务接线时复核 |
| 其余 | 部分为闭集查表/装配期随仓档案不变量型 | 见 audit-measure-style §3.5，不一刀切改 `?` |

### 4.2 Error 出口

- 全仓单一 `FrameError`（`std/error.rs:10`），Q2 单一 Error 枚举满足；跨层经 `From` 收敛。

### 4.3 无测试 pub 项线索（Q3）

| 锚点 | pub 项 | 自测 | 备注 |
| --- | --- | ---: | --- |
| `api/contract.rs` | Port / Inputs / Outputs | 0 | 中立上界；P1 核是否由 registry/cross 对拍间接覆盖 |
| `api/dispatch.rs` | KernelSelector / KernelRunner / KernelRegistry | 0 | 同上 |
| `api/recorder.rs` | — | 0 | 待核消费点 |

> Q3 合规判定（每新 pub 项须 doc + ≥1 测试）待采集器枚举全量 pub 项并比对测试触达，本轮只列线索。

## 5. 配置化准入（§4-C）

| 候选 | 唯一消费点? | 净减估算 | 准入 |
| --- | --- | ---: | --- |
| 四族 Archive 泛型容器 | 是（registry 内部） | ~40 行（S2-1/2/3） | P1，装配期解析，运行期零字符串匹配 |
| 服务端点档 `ServeConfig` | 是 | 0 | 已配置化，不动 |
| 采样策略工厂表 | 是 | 0 | 已表驱动 |
| feature 门控名单 | 待取证 | 5–10 | P1 谨慎，须编译期门控与档案名双向校验 |

## 6. 隔离清单（本轮不碰）

| 发现 | 位置 | 为何不属本轮 | 优先级 | 批准人 |
| --- | --- | --- | ---: | --- |
| reference.rs 参考轨 oracle/adjoint | `src/reference.rs` | 并行在途，E0425/测试树抖动未稳 | — | 并行段 |
| engine sampler/scheduler/model/engine | `src/engine/*` | 并行在途改动 | — | 并行段 |
| weight/nn/docs 对比稿 | `src/weight/*` `src/nn/*` `docs/COMPARISON-*` | 并行在途 | — | 并行段 |
| driver 七栈 FFI 桥 | `src/device/driver.rs` | unsafe 边界，重排风险 > 行数收益 | P2 | 架构 |
| transport 生产入口接线 | `src/cli/transport.rs` | dead_code 预留，接线属 P2 能力轮 | P2 | 架构 |

## 7. 否决表（"为少写代码放松前四项"的提案，直接否决）

| 提案 | 否决理由 | 命中条款 |
| --- | --- | --- |
| 把 LazySource 五实现压成宏折叠 | 重复仍在、D 命中不降，非法形态 | §3 非法形态 / 失败模式 3 |
| 删除 InferenceService trait 直连 Engine | 单实现但属 P2 服务端口预留；删了再接线要重建，违反能力只增不减 | C1 / S4-1 |
| 合并 Port/KernelSelector/Runner/Registry 为一个胖 trait | 违反 ISP，消费方被迫依赖无关方法 | A 契约 / 失败模式 1 |
| 用手填 LOC/复用率数字冻结基线 | 无命令产出，F12 | §2 / F12 |
| 为减码把 driver unsafe 重排为安全封装 | FFI 生命周期/ABI 风险高于收益 | ADR-19-3 |

## 8. 红队三问（本轮最可能错的三处）

1. **"registry 四族真同构，抽泛型零风险"** — 反驳证据：Device 族键是三元组 `(kind,vendor,model)`，不属 name-keyed；`from_table` 解析错误定位与 reject_unknown 键表各族不同。已在 S2-3 标中风险，泛型只覆盖 get/merge，from_table 仅抽骨架。
2. **"生产段 unwrap/expect=60 全是错误处理缺口"** — 反驳证据：audit-measure-style §3.5 已分类多数为闭集查表/装配期不变量型；基线 60 为词面口径（P1 收紧到 `unwrap()`/`expect()` 精确匹配并逐条核不变量），分类前不批量改 `?`。
3. **"api 三 trait 是伪抽象可删"** — 反驳证据：KernelRunner refs=13、KernelRegistry refs=10，引用面广；impl=1 是生产实现集中于 Dispatcher 所致，删除会断开中立接缝层。P1 须先证消费点能直连 Dispatcher 而不跨层。

三条均有反驳证据站住，本轮不据此动手。

## 9. 失败模式自检（§9）

| 模式 | 本轮状态 |
| --- | --- |
| 1 抽象膨胀（trait↑ R 不↑） | 未新增 trait；复用候选维持原抽象 |
| 2 假复用（消费点=1） | S4-1 已标出，未计入合法复用 |
| 3 宏折叠 | 未使用宏消重 |
| 4 双份事实 | S3-1 列待取证，未动手 |
| 5 顺手扩张 | 隔离清单 §6 锁定，diff 不越界 |
| 6 指标漂移 | 基线由采集器命令产出并落库；口径限制见 §0.3，后续同命令复采 |
| 7 能力缩水 | 本轮零代码改动，能力条目不变 |

## 10. 下一步

> P1 减码轮已执行完毕，轮次台账、五数对照、停机判定与残余负债见 §11；减码方向无正收益假设，后续转入 L1 架构跨层清理轮。

1. **P0.5 已完成**：`xtask/src/audit.rs` 采集器落地，冻结基线 `docs/audit/2026-12-04.json`（五数见 §0.2）。
2. P1 按 S2-1/2 落地 registry 四族 get/merge 泛型容器（低风险，独立域）；每轮复跑 `audit --json` 对照基线五数。
3. P1 复核 api 四 trait 实现/消费点，裁决 S4-3/4/5 去留；处置 13 条跨层边（11 条 DeviceId 归属下沉、2 条 nn→pipeline 真反向）。
4. P2 服务入口接线后摘除 transport dead_code，复核 S4-1。

### 采集器命令与字段

`cargo xtask audit --json [--write]`；输出字段以 `docs/audit/2026-12-04.json` 为准。`clippy_warnings` / `coverage_pct` 留 null，由 clippy / cov 门禁阶段回填，采集器不重复 spawn。

## 11. P1 减码轮执行记录（R20-P1-1 … P1-4）

### 11.1 轮次台账（详见 `docs/refactor-log.tsv` / `.cargo/agent/ledger.tsv`）

| 轮次 | 假设（S 类） | 预测 ΔL | 实测 ΔL | 结论 | 触及文件 |
| --- | --- | --- | --- | --- | --- |
| P1-1 | 两 `Platform` 三直通方法 S2 同构，抽 `ports()` 默认委托 | ≈-15 | code 35567→35556（numstat +14/−27 净 −13） | 保留 | `src/device/framework.rs` |
| P1-2 | `VendorDriver`/`ConfigDriver` 的 `open` S2 同构，上提 trait 默认门控体 | ≈-6 | code 35556→35548（driver +9/−9、framework 0/−8） | 保留 | `src/device/driver.rs`, `src/device/framework.rs` |
| P1-3 | `ArchiveIndex`/`Archive` 的 `entry_where` S2 同构，抽 `find_entry` 自由函数 | ≈-9 | code 35548→35552（**+4**，numstat +14/−8 净 +6） | **回滚**（违反 C5 净增≤0） | `src/std/zip.rs`（已复原，零入库） |
| P1-4 | 三处 KL 元素项闭包 S2 同构，抽 `kl_term` 纯函数 | ≈-12 | code 35548→35537（numstat +12/−21 净 −9） | 保留 | `src/train/loss.rs` |

### 11.2 五数对照（基线 `2026-12-04.json` → 终点 `2026-12-04-r3.json`，均命令产出）

| 维度 | 字段 | 基线 | 终点 | 判定 |
| --- | --- | --- | --- | --- |
| L | code / files | 35567 / 153 | 35537 / 153 | 净 −30，文件数不变 |
| D | clusters / duplicated_lines / pct | 2064 / 44 / 0.0012 | 2058 / 44 / 0.0012 | 簇降 6，去重冗余行持平 |
| R | shared / total / ratio | 594 / 1059 / 0.5609 | 594 / 1060 / 0.5604 | 持平微降（total+1 口径副作用，非假复用） |
| A | cycles / cross_layer_refs / pub_items | 0 / 13 / 1059 | 0 / 13 / 1060 | 环 0；跨层 13 未清；pub +1 |
| Q | unwrap_expect / panic / unsafe / error_enum | 60 / 7 / 70 / 1 | 60 / 7 / 70 / 1 | 全持平 |

门禁：lib 1116 passed / 7 ignored / 0 failed；testkit 172 / 22 / 0；clippy 0 warning；fmt 净。用例数未降（C1）。

### 11.3 准入否决汇总（本轮逐条复核，未动手）

- **registry 四族 get/merge/from_table 泛型**：薄壳泛型净增，round61 §7.2 已实测 from_table 泛型净 +21 行回退；C5 负收益否决。
- **api `contract.rs`/`dispatch.rs` 碎片合并**：跨端口基座标记与选核/执行端口职责分立，违反一文件一概念。
- **行级跨文件重复**：标识符/类型名归一为 `_` 的假阳性，抽公共代码属假复用（F10）。
- **Json/AttrMap/Storage 类型化枚举访问器**：变体与映射类型各异，抽泛型助手净增；`AttrMap` 已复用公共 `pick` 壳。
- **Sgd/AdamW 构造器、`from_table` 字段映射**：类型不同无反射通道，宏折叠非法（F4）。
- **Dispatcher → KernelSelector/Runner trait 桥接**：`&dyn KernelSelector/Runner` 端口真实存在（registry.rs:661/662），impl 桥接必需，非 S4 可删层。
- **`VendorKernel::sgemm` / `DevBuf::upload/download` / `list_devices`**：driver FFI 桥 unsafe 边界，ADR-19-3 不参与本轮减码。
- **`DeviceId::new` / `BlockTile::new`**：三字段构造器 AST 同构假阳性，类型语义不同。
- **跨 testkit 对照组**（`Kind`/`Snapshot::at`/`BenchKind::from_label`）：生产侧单消费点，testkit 资产不进减量分母。
- **nn/engine/weight/reference 段**：隔离清单，未复核。

### 11.4 停机判定（§7）

| 判据 | 状态 |
| --- | --- |
| ① 连续 ΔL/L < 2% | 达标：四轮 ΔL 占比 0.02%–0.03%，P1-3 为 0 入库 |
| ② R 不再上升 | 达标：0.5609→0.5604，持平微降 |
| ③ D 命中趋零 | 去重冗余行 44 持平；剩余簇为合法访问器/端口桥/FFI 边界/测试夹具 |
| ④ A 无环无跨层 | 环 0 达标；**跨层 13 边未清**，转残余负债 L1 |
| ⑤ Q 全绿 | 达标：clippy 0 warning，红线计数持平，Error 出口 1 |
| ⑥ 边际成本 ≤50 行/项 | 本轮未新增后端/算子，不适用 |
| ⑦ 无待删旧路径 | 达标：残留 `#[allow(dead_code)]` 均为 feature 门控/接线预留切口 |

减码方向已无有效正收益假设，停止磨码；以下项转入残余负债清单，不在本轮强行抽象。

### 11.5 残余负债清单

- **L1 架构跨层 13 边**：11 条底层模块引用 `device::DeviceId`（类型归属错位，宜下沉中立标识模块）；2 条 `nn → pipeline` 真反向。需独立架构轮处置，触碰面大，减码轮未动。
- **L2 采集器口径收紧**：M3 为 pub 名跨文件引用近似（非行级复用归因）；M2 为规范化窗口簇（缺语义同构判定）；M4 concern 按类型定义数（未判无关概念）；M5 unsafe 为词面计数（含 `unsafe impl`/注释）。`clippy_warnings`/`coverage_pct` 待门禁阶段回填。
- **L3 driver 七栈 FFI 桥**：unsafe 边界按 ADR-19-3 不参与减码；缓冲族/桥符号随真机栈落地回填。
- **L4 隔离在途段**：`reference.rs`、`engine/*`、`weight/*`、`nn/*`、并行在途 docs 未做减码复核。
- **L5 transport 服务入口**：HTTP/SSE 接线属 P2；`InferenceService` 单实现预留端口待接线后再复核去留。

