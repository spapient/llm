# round20 · 宪法 P0 测绘五件套与基线冻结状态

> 取证时点 2026-12-04；本轮 **不改任何生产代码**（§11）。所有结论带源码锚点；度量五数 (A,Q,R,D,L) 未由命令产出前不写入基线，手填数字按 F12 作废。
> 裁决顺序：功能正确 > 质量门禁 > 架构不变量 > 复用率 > 代码量。

## 0. 本轮边界与阻塞声明

### 0.1 已核实的前置阻塞

宪法 §2 要求 L/D/R/A/Q 五数全部由 `cargo xtask audit --json` 产出并落 `docs/audit/<date>.json`。**该采集器当前不存在**：xtask 仅有阶段编排（`stage.rs`/`runner.rs`），`stage.rs:128` 的 `audit` 是 `cargo audit` 安全审计，非静态度量。

| 度量 | 定义（§2） | 当前可取得性 |
| --- | --- | --- |
| M1 L 手写 LOC | tokei，排除 target，`*.gen.rs` 单列 | tokei 在位，可采；待命令固化口径 |
| M2 D 同构重复 | min-lines=8，命中数 + 复制率 | **无引擎**，rg 只能找字面重复，缺语义同构检测 |
| M3 R 复用率 | 跨模块引用 ≥2 的 pub 实现行 / 实现总行 | **无引用分析器**，rg 文件计数不等于行级复用率 |
| M4 A 架构 | 环数(0)/跨层引用(0)/pub 项数/单文件变化原因数(1) | 环与跨层需 import 图，当前人工初判 |
| M5 Q 质量 | clippy -D warnings / 覆盖率 / 生产 unwrap+expect+panic / Error 出口数(1) | 红线可按 tests 边界脚本切分；覆盖率待 llvm-cov |

**结论**：合规冻结基线被采集器缺失阻塞。在采集器落地前，本文档只给测绘清单与参照口径，不生成 `docs/audit/*.json` 基线文件。建 xtask audit 采集器属审计基础设施（非被重构生产代码），列为 P0.5 批准项（见 §7）。

### 0.2 参照口径（非冻结基线，待 audit 命令复核）

| 项 | 参照值 | 采集方式 | 口径备注 |
| --- | --- | --- | --- |
| src Rust 文件 | 123 | tokei | 排除 target |
| src 物理行 | 57939 | tokei | 含空行/注释 |
| src 代码行 | 51381 | tokei code 列 | 待 M1 固化 |
| xtask 代码行 | 1203 | tokei | — |
| testkit 代码行 | 6877 | tokei | — |
| 生产段 unwrap/expect | 28 | 按 `mod tests` 边界切分 | 历史基线 18（audit-measure-style），增量待核 |
| 生产段 panic! | 0 | 同上 | — |
| 生产段 unsafe | 60 | 同上 | 集中 driver FFI 边界 |
| Error 枚举出口 | 1 | grep `enum .*Error` | `std/error.rs:10 FrameError`，Q2 满足 |
| pub 项（含 tests，粗口径） | 1139 | grep | 待 M4 按生产段重数 |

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
2. **"生产段 unwrap/expect=28 全是错误处理缺口"** — 反驳证据：audit-measure-style §3.5 已分类多数为闭集查表/装配期不变量型；本轮未逐条核不变量，P1 分类前不批量改 `?`。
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
| 6 指标漂移 | 参照值标注口径待命令复核，未混入冻结基线 |
| 7 能力缩水 | 本轮零代码改动，能力条目不变 |

## 10. 下一步（阻塞与批准项）

1. **P0.5 批准项**：建 `cargo xtask audit --json` 采集器（工具层），固化 M1–M5 口径，产出首份 `docs/audit/2026-12-04.json` 冻结基线。采集器字段映射见下。
2. P1 按 S2-1/2 落地 registry 四族 get/merge 泛型容器（低风险，独立域）。
3. P1 复核 api 四 trait 实现/消费点，裁决 S4-3/4/5 去留。
4. P2 服务入口接线后摘除 transport dead_code，复核 S4-1。

### 采集器字段规格（待实现，供 audit --json 输出）

```json
{
  "date": "2026-12-04",
  "L": { "src_code": 0, "xtask_code": 0, "testkit_code": 0, "excluded_gen": [] },
  "D": { "min_lines": 8, "clusters": 0, "duplication_pct": 0.0 },
  "R": { "shared_pub_lines": 0, "total_impl_lines": 0, "ratio": 0.0 },
  "A": { "cycles": 0, "cross_layer_refs": 0, "pub_items": 0, "multi_concern_files": [] },
  "Q": { "clippy_warnings": 0, "coverage_pct": 0.0, "prod_unwrap_expect": 0, "prod_panic": 0, "prod_unsafe": 0, "error_enum_count": 1 }
}
```
