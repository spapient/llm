# 生产装配四链路 — 阶段 0 测绘与重构方案（Engine 装配 / 设备选中 / 内核发射 / HTTP·SSE 服务）

> 对象：`src/engine/`、`src/context.rs`、`src/pipeline.rs`、`src/device/`、`src/registry.rs`、`src/cli/`、`src/api/`。
> 本阶段只测绘与出方案，不改在途代码；落地按 P0/P1/P2 分批，每批可编译、测试全绿、能力不降。
> 取证时点：2026-12-04；基线门禁 `cargo test` 1110 passed / 7 ignored / 0 failed，clippy/check 独立域 0 warning。

## 0. 能力边界如实声明（不臆造闭环）

| 链路 | 仓内现状 | 未落地边界（P2） |
| --- | --- | --- |
| Engine 装配 | `Engine` 组合 Scheduler / PagedKv / Model / Sampler / Tokenizer；端口 trait 解耦；`AssembledModel` 持 Layer 栈 + Dispatcher + Context | 真实权重 → 层栈装配的生产入口档案接线；连续批处理前向落地 |
| 设备选中 | `Framework` 开放标签 + `Platform`/`FrameworkAdapter` 端口 + `DeviceArchive` 档案事实源；五族目录登记 | 多加速器栈探测回填、能力画像实测 |
| 内核发射 | `Dispatcher` 注册内核，Layer forward 经 runner 派发；`driver.rs` FFI 桥接缓冲族 | 各栈真机内核发射闭环（Win/CUDA/SYCL/MUSA/Vulkan/OpenCL 已对拍，其余 P2） |
| HTTP/SSE 服务 | **仅 TCP 前缀帧**：`TcpServer<S>` + `InferenceService` trait + `EngineService`；wire DTO 编解码 | **无 HTTP 路由、无 SSE `text/event-stream`**；生产 CLI 入口未装配，`transport.rs` 整段 `#![allow(dead_code)]` 预留 |

> 红线：不得把预留端口描述为已闭环；SSE 流式通道在本方案中列为 P2 接线边界，不在阶段 0 伪装成既有能力。

## 1. 模块清单（行数 = 含 tests mod；prod = `mod tests` 之前生产段估算）

### 1.1 Engine 装配链

| 路径 | 行数 | prod | 职责 | 死代码标记 |
| --- | ---: | ---: | --- | --- |
| `engine/mod.rs` | 17 | 17 | 模块声明与 `Engine/EngineOutput` 再导出 | — |
| `engine/engine.rs` | 523 | 209 | 引擎装配体：调度/KV/模型/采样/分词组合，单步前向回路 | 前向落地占位注释，非死代码 |
| `engine/model.rs` | 311 | 177 | `Model` 前向端口 + `AssembledModel`（层栈+Dispatcher+Context） | — |
| `engine/scheduler.rs` | 329 | — | waiting/running 队列、策略与预算准入 | — |
| `engine/sampler.rs` | 525 | 228 | 采样器族：greedy/top-p/top-k，核内重归一化 | — |
| `engine/paged_kv.rs` | 281 | 156 | 分页块表 + 引用计数 + fork 共享 | — |
| `engine/request.rs` | 102 | — | 请求状态与元数据 | — |
| `engine/tokenizer.rs` | 236 | — | 分词契约端口 | — |
| `context.rs` | 127 | — | 设备/框架/适配三元组执行上下文 | — |
| `pipeline.rs` | 258 | — | 端到端管线装配 | — |

### 1.2 设备选中链

| 路径 | 行数 | prod | 职责 | 死代码标记 |
| --- | ---: | ---: | --- | --- |
| `device/registry.rs` | 2114 | 1420 | 五族档案目录：Device/Framework/Driver/Firmware/Kernel 的 Entry + Archive | — |
| `device/framework.rs` | 935 | 562 | `Framework` 开放标签、`Capability` 画像、Platform/Adapter 端口 | — |
| `device/device.rs` | 260 | — | `DeviceId`/`DeviceKind` | — |
| `device/hardware.rs` | 58 | — | 设备探测端口 `DeviceProbe` | — |
| `device/firmware.rs` | 96 | — | 固件信息/健康上报端口 | — |

### 1.3 内核发射链

| 路径 | 行数 | prod | 职责 | 死代码标记 |
| --- | ---: | ---: | --- | --- |
| `device/driver.rs` | 4292 | 1623 | 各栈 FFI 桥接、缓冲族、句柄与内核符号装订 | 生产段 `unsafe` 46（FFI 边界，逐条带 SAFETY 注释） |
| `registry.rs` | 882 | — | `Dispatcher` 内核注册表与派发接缝 | — |
| `reference.rs` | 6414 | — | CPU 参考轨 oracle + adjoint 对拍 | **并行在途，隔离不碰** |

### 1.4 HTTP/SSE 服务链

| 路径 | 行数 | prod | 职责 | 死代码标记 |
| --- | ---: | ---: | --- | --- |
| `cli/transport.rs` | 1155 | 642 | 连接状态机/连接矩阵/信封收发/`TcpServer`/`EngineService` | **整段 `#![allow(dead_code)]`**，生产入口未接线 |
| `cli/app.rs` | 301 | — | 档案检视命令处理器（只读，不启服务） | — |
| `cli/wire.rs` | 780 | 525 | 线帧 DTO 编解码（Envelope/MessageKind/请求响应） | — |
| `cli/protocol.rs` | 845 | — | 通信器协议协商 | — |
| `api/dispatch.rs` | 62 | — | 中立派发接缝 | — |
| `api/operator.rs` | 177 | — | 算子属性映射 | — |
| `api/contract.rs` | 18 | — | `ExecutionContext`/结果中立契约 | — |

## 2. 反向依赖测绘（引用方 → 被引 pub 面）

| 被引面 | 外部引用方（src / testkit） | 频次定性 |
| --- | --- | --- |
| `engine::Engine` / `engine::model::Model` | 仅 `cli/transport.rs` | 低频叶子消费 |
| `device::framework` | `strategy.rs` `test.rs` `registry.rs` `nn/layer.rs` `profile.rs` `tile/dsl.rs` `api/operator.rs` `lib.rs` | **高频核心抽象**，改动需全链复核 |
| `device::registry` | `test.rs` `nn/spec.rs` `cli/app.rs` `reference.rs` | 中频 |
| `device::driver` | `storage.rs` `pipeline.rs` | 低频 |
| `context::Context` | `test.rs` `registry.rs` `train/optimizer.rs` `pipeline.rs` `engine/model.rs` `testkit/cases.rs` `testkit/cross.rs` | 高频 |
| `registry::Dispatcher` | `test.rs` `train/optimizer.rs` `device/driver.rs` `pipeline.rs` `reference.rs` `engine/model.rs` `testkit/*` | **高频核心** |
| `cli::transport` | 无 src 外部引用（仅本文件 tests） | 叶子，可独立重构 |
| `cli::app` | CLI 编排根 `cli/lib.rs` | 叶子 |

隐式依赖核查：
- 通配 `use …::*`：四链内未检出新增通配导入；
- 宏内写死路径：`rstest!`/`open_label!`/`name_enum!` 不硬编码设备路径；
- `#[cfg]` 分支：`driver.rs` 各栈 feature 门控；`transport.rs` `#[cfg(unix)]` mmap 族。

## 3. 减码机会清单（八类手法，锚点到行号）

> 估算依据：逐行读取对应实现；可减行数为净减（新增抽象行已扣减）。风险分低 / 中 / 高。

### A. 表驱动（同构 match 仅数据不同）

| 锚点 | 现状 | 可减 | 风险 |
| --- | ---: | ---: | --- |
| `engine/sampler.rs` 4 处策略 match | 采样策略分支按枚举选实现，工厂 `sampler_for` 已表驱动雏形 | 0–10 | 低；工厂已收敛，剩余分支属策略本体，不值得再抽 |

### B. 配置化（同一逻辑因参数/后端写 N 份）

| 锚点 | 现状 | 可减 | 风险 |
| --- | ---: | ---: | --- |
| `device/registry.rs` 五族 Archive | 设备/框架/驱动/固件/内核档案的装载与目录操作各自成文 | 见 C 类 | 中；字段解析各异，不可整族配置化 |
| `device/driver.rs` 七栈缓冲族 | 各栈 alloc/free/upload/download/sgemm 按 feature 分段装订 | 前期 #55–#73 已收口；剩余为栈特有符号差异 | 高；FFI 敏感，不动 |

### C. 泛型合并（函数体同构仅类型/键不同）

| 锚点 | 手法 | 当前行数 | 可减 | 风险 |
| --- | --- | ---: | ---: | --- |
| `registry.rs:404/764/1012/1280` | 四族 `get(name)`：`Vec<E>.iter().find(name 键)` 逐行同构；抽泛型 `ArchiveList<E: Named>` 承载查找 | 4×3 = 12 | 8 | 低 |
| `registry.rs:421/815/1017/1285` | 四族 `merge(base, overlay)`：`merge_by_key` 同构，仅键闭包不同 | 4×6 = 24 | 14 | 低–中 |
| `registry.rs:391/751/999/1267` | 四族 `from_table` 骨架：`reject_unknown + validate_meta + table_array + map parse + validate` 同构，解析函数/键表不同 | 4×12 = 48 | 18 | 中；解析错误定位须保留 |

> Device 族（`110/187/231`）键为三元组 `(kind, vendor, model)`，不纳入 name-keyed 泛型，保持独立。

### D. 声明式注册（手工清单散落多处）

| 锚点 | 现状 | 可减 | 风险 |
| --- | ---: | ---: | --- |
| `framework.rs` feature 门控列表 | 七栈 feature 名在 cfg 元组与档案映射两处出现 | 5–10 | 中；须保持编译期门控与档案名一致 |

### E. 删除伪抽象（单实现 trait / 一次封装 / 纯转发）

| 锚点 | 现状 | 可减 | 风险 |
| --- | ---: | ---: | --- |
| 待逐函数复核 | 四链 trait 均有跨 crate 或跨层解耦理由（Model/Sampler/Tokenizer/Platform/Adapter/InferenceService），**不判伪抽象** | 0 | — |
| `transport.rs` 薄包装 | `EngineService` 仅包 `engine: Engine` 并转发两方法；但它是 `InferenceService` 端口适配器，保留 | 0 | — |

### F. 合并碎片（<80 行单概念文件）

| 锚点 | 现状 | 可减 | 风险 |
| --- | ---: | ---: | --- |
| `api/contract.rs` 18 行 | 单契约定义，体量小但概念独立，并入 `api/mod.rs` 可省一文件 | 4 | 低 |
| `api/dispatch.rs` 62 行 | 中立接缝，与 contract 同属 api 中立层，可合并 | 20 | 低 |

### G. 类型消校验（运行时校验编译期消灭）

| 锚点 | 现状 | 可减 | 风险 |
| --- | ---: | ---: | --- |
| `registry.rs` 生产段 u/e=3 | 档案装配兜底 `expect`，可改 `?` 错误传递 | 3 | 低 |
| `transport.rs` 生产段 u/e=2 | 服务绑定/地址兜底，保留 Internal 错误映射 | 0 | — |

### H. 依赖替代（手写可由成熟 crate 一行替代）

| 锚点 | 现状 | 结论 |
| --- | --- | --- |
| 区间/容量校验 | 已复用 `std::remote::check_range`（D106），四链内无重复手写 | 无新增 |
| 不引第三方 | 红线：不新增 RPC/HTTP 框架；服务闭环沿用 `std::net` + 自有线帧 | — |

### 减码台账（净减估算）

| 手法 | 预计净减行 | 依据 |
| --- | ---: | --- |
| C 泛型合并（get/merge/from_table 骨架） | ~40 | 四族同构，扣泛型容器与 trait 约束 |
| F 碎片合并（api 两文件） | ~24 | 并入 mod 省文件头与重复 use |
| G 类型消校验 | ~3 | 生产段 expect 改 `?` |
| D 声明式注册 | ~5–10 | feature 名单单源化 |
| **合计** | **~72–77 行** | 不含 driver FFI 高风险段 |

> 阶段 0 不承诺 ≥40% 总量削减：四链 14947 行中 driver/reference 为 FFI 与参考轨汇编，属不可压缩的内核承载；可压缩重复集中在 registry 档案族与 api 碎片。

## 4. 配置化准入评估

| 拟配置化项 | 替代分支/重复 | 需新增 schema+校验+默认+文档 | 净减 | 热路径? | 准入 |
| --- | --- | ---: | --- | --- | --- |
| 五族 Archive 泛型容器 | 四族 get/merge/from_table 骨架 | 泛型 trait + 键方法 ~25 行 | 正 | 否（装配期） | **准入 P1** |
| 设备 feature 门控单源 | cfg 元组 + 档案映射双写 | 派生表 ~8 行 | 微正 | 否（编译期） | P1，谨慎 |
| 服务端点配置（host/port/max_tokens/stream） | 已在 `ServeConfig` | 0 | 0 | 否 | 已配置化，不动 |
| 采样策略枚举 | 工厂表驱动 | 0 | 0 | 否 | 已表驱动 |

> 净减 ≤0 的一律不做配置化；热路径（forward/派发/采样）配置在装配期解析为具体类型或函数指针，运行期零字符串匹配。

## 5. 目标架构（依赖方向 / 关键 trait / 数据流）

```mermaid
graph TD
    CLI[cli 编排根] --> SVC[InferenceService 端口]
    SVC --> ENG[Engine 装配体]
    ENG --> MODEL[Model 端口]
    ENG --> SCHED[Scheduler]
    ENG --> KV[PagedKvManager]
    ENG --> SAMP[Sampler 端口]
    MODEL --> ROOT[Layer 层栈]
    ROOT --> DISP[Dispatcher 注册表]
    DISP --> CTX[Context 设备/框架/适配]
    CTX --> REG[五族 DeviceArchive 目录]
    DISP --> DRV[driver FFI 桥接]
    REG --> FW[Platform / FrameworkAdapter 端口]
```

依赖纪律（现状已基本遵守，重构保持）：
- `engine` 不接触后端装配，只依赖 Model/Sampler/Tokenizer 端口；
- `Context` 不持有命令流/显存池（P2 边界，不预埋休眠设施）；
- `registry::Dispatcher` 是唯一内核派发接缝，Layer 不直连 driver；
- `cli` 经中立契约 `api::ExecutionContext` 取能力画像，不反向依赖 engine 内部类型。

关键 trait（保留，不判伪抽象）：`Model`、`Sampler`、`Tokenizer`、`Platform`、`FrameworkAdapter`、`DeviceProbe`、`InferenceService`、`ExecutionContext`。

## 6. 分批计划（每批可编译、测试全绿、可回滚）

### P0 — 独立域低风险消重（不碰在途）

1. **api 碎片合并**：`contract.rs` + `dispatch.rs` 并入 `api/mod.rs`（F 类，~24 行）；更新 use 路径。
2. **registry 四族 `get` 泛型化**：抽 `Named` 键 trait + 容器查找（C 类 get，~8 行）。
3. **registry 生产段 expect 改 `?`**（G 类，3 行）。

回滚：单批独立 commit，`git revert` 即回；不改 trait 签名。

### P1 — 档案族泛型收口（中风险，需全链复核 framework/registry 引用）

1. 四族 `merge` 收进泛型容器（C 类 merge，~14 行）。
2. `from_table` 骨架抽装配助手，解析函数以闭包注入（C 类，~18 行）。
3. feature 门控名单单源化（D 类）。

前置条件：`device::framework` 高频引用方（strategy/nn/profile/tile/api）编译与测试全绿。

### P2 — 接线边界（不提前预埋死代码）

1. transport 生产 CLI 入口装配后，移除整段 `#![allow(dead_code)]`。
2. SSE `text/event-stream` 流式通道：在 `InferenceService::stream` 既有回调端口上叠加线帧编码，不引第三方 HTTP 框架。
3. 多栈探测回填与能力画像实测；driver 真机发射按栈逐个闭环。

### 隔离边界（本阶段不碰）

`reference.rs`、`engine/sampler.rs`/`scheduler.rs`/`model.rs`/`engine.rs` 在途改动、`weight/*`、`nn/*`、并行 docs 对比稿——只读定位，不替修、不纳入提交。

## 7. ADR 关键决策

### ADR-19-1：档案族用泛型容器而非宏生成
- **决策**：四族 name-keyed 查找/合并抽泛型 `ArchiveList<E: Named>`，解析与校验保留各族 impl。
- **备选**：宏展开五族骨架——展开不可一眼看懂，且承载解析分支逻辑，违反"宏不承载业务逻辑"。
- **权衡**：泛型引入一个 trait 约束，换取四族查找/合并单份实现；编译期单态化，无运行期 dyn 开销。

### ADR-19-2：不引第三方 HTTP/RPC 框架
- **决策**：服务闭环沿用 `std::net` + 自有线帧；SSE 仅在既有 stream 回调端口上叠编码。
- **备选**：axum/hyper——新增重依赖，与"零外部依赖、骨架期可对拍"纪律冲突。
- **权衡**：牺牲生态路由能力，换取依赖封闭与可离线对拍；真实 HTTP 服务留 P2 评估。

### ADR-19-3：driver FFI 段不参与本轮减码
- **决策**：46 条生产段 `unsafe` 逐条保留 SAFETY 注释，不批量重解释。
- **理由**：FFI 边界正确性依赖句柄生命周期与栈 ABI，重排风险高于行数收益；减码只覆盖纯 Rust 档案/装配层。

## 8. 待复核的不确定项

- `framework.rs` feature 门控名单与档案映射是否真双写（D 类准入需二次取证行号）。
- `transport.rs` 生产段 2 处 u/e 的具体类别，P2 接线时再定是否保留兜底。
- 四族 Entry 的 `name()` 是否都可映射为单一 `Named` trait（Device 三元组键除外），P1 落地前逐族确认。
