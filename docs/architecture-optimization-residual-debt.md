# 残余负债清单（L1/L2 减码轮停机交接）

> 交接基准：`docs/audit/2026-12-04-r13.json`（命令 `cargo run -p xtask -- audit --json` 产出，非手填）。
> 冻结基线：`docs/audit/2026-12-04.json`（`9a0e8a6`），口径不得中途变更（F11）。
> 停机判定：L1 可落地跨层边已清零；L2 冻结口径内正确性项已修；单轮可落地正收益假设耗尽，
> 连续两轮 ΔL/L < 2%、R 不再上升。下列各项均属结构重构、口径变更或 P2 语义分析，不在本批减码轮内磨。

## 0. 基准五数（r13 实时）

| 维度 | 值 | 基线（冻结，词边界口径） | 说明 |
| --- | --- | --- | --- |
| L 手写 LOC | 35643 行 / 154 文件 | 35651 / 154 | 采集器自身实现与测试计入 |
| D 重复 | 簇 2076 / 重复行 44 / 0.0012 | 2076 / 44 / 0.0012 | 8 行规范化窗口 |
| R 复用率 | 549 / 1060 = 0.5179 | 549 / 1061 = 0.5174 | 标识符词边界口径（R28 起）；旧子串口径归档 `2026-12-04-substring-baseline.json` 594/1059=0.5609 |
| A 架构 | 环 0 / 跨层 3 / pub 1060 | 环 0 / 跨层 4 / pub 1061 | R30 解边 #1；跨层边见 §1 |
| Q 质量 | unwrap+expect 57 / panic 6 / unsafe 60 / Error 出口 1 | 57 / 6 / 60 / 1 | R23/R26 排除注释、字符串字面量与标识符子串误命中后真实值 |

门禁（r17/R30 轮全绿）：lib 1119 passed / 7 ignored / 0 failed；testkit 172 / 22 / 0；cli 81 / 0；agent 18 / 0；xtask 49 / 0；clippy 0 warning；fmt 净。

## 1. L1 架构残余跨层边（cross 4）

采集器 `layer_of` 层表：L0 `api/std/tensor/dtype/shape/alloc/compress/data/meta/prof/tile/storage/registry/graph/strategy/profile/identity/capability`；
L1 `nn/weight/format/reference/train`；L2 `device/engine/pipeline/context`；L3 `cli`。合法方向 L3→L2→L1→L0。

| # | 边 | 锚点 | 事实定性 | 处置方案 | 优先级 | 解除/证伪条件 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | ~~profile → device~~ **已闭环 R30** | ~~`src/profile.rs:20` `FrameworkRegistry`；`registry()` :1007–1014、`active_adapter()` :1017–1020~~ | L0 画像层装配方法已内联回 L2 `context::from_profile`；profile 不再 import `FrameworkRegistry/FrameworkAdapter/Arc`；剩余 profile→device 边仅为 #2 条目族字段类型 | 装配内联 L2 完成；`FrameworkRegistry::from_archives(...).resolve(...)` 在 context 侧调用 | 已完成 | cross 4→3；cycles 0；适配解析行为由 `context_binds_active_adapter_from_profile` 对拍保留 |
| 2 | profile → device | `src/profile.rs:21–24` 档案条目族 `DeviceConfig/DeviceArchive/FrameworkArchive/DriverArchive/FirmwareArchive/KernelArchive/DriverBinding/LinkMode`；字段 :791–805 | `ProfileConfig` 混 L0 中立画像 + L2 档案聚合 + L1 训练配置（职责混杂 M4） | 甲：Archive 条目族分轮下沉 L0 中立档案定义；乙：拆 `ProfileConfig` 为画像/档案/train 三结构体 | P1（甲分轮）/ P2（乙） | 甲：条目反向引用 `device` 装配实现成环即止；乙：破坏 `merge` :813 三层合并对拍即回退 |
| 3 | profile → train | `src/profile.rs:35/:808` `TrainConfig/LossConfig/LossSet/LrSchedulerConfig/OptimizerConfig` | `train` 字段生产段零外部消费方，属预留能力（C1 不得删）；L0 持有 L1 配置 | 随 #2 乙方案拆分，train 配置归 L1 持有方；本轮保留 | P2 | 若出现 train 配置真实装配消费点，前置拆分 |
| 4 | ~~reference → device~~ **已闭环 R50** | ~~`src/reference.rs` `mod bridge` 内 `register_kernels/register_reference` 经 `FrameworkArchive/KernelArchive` 反向引用 L2~~ | 重判为**层级归属类**（非生产逻辑隔离）：装配遍历 / 后端门控 / 双轨登记本属 L2 装配逻辑，却定义在 L1 reference；`reference_factory`/`KernelFactoryFn`/`HostKernel` 才是 reference 专属产物 | 两装配函数上移 L2 `pipeline.rs`（`assemble_dispatcher` 同模块）；`model.rs`/`test.rs`/`driver.rs`/`testkit` 调用点改引 `pipeline`；reference bridge 不再 import 任何 device 档案类型 | 已完成 | cross 3→2；cycles 0；装配登记行为由 `register_kernels_native_fallback/exact_track/backend_gated/unknown_factory/pluggable_factory/exact_per_dtype` 与 `register_reference_loads_shipped_archive` 对拍保留 |

### 1.1 H-prof 三方案阻塞测绘结论（#126 / #128）

- **甲 Archive 下沉**：条目值类型依赖已核全 L0（`capability/dtype/identity/prof/strategy/std`），文件内无 `Platform/FrameworkAdapter/Arc<dyn>` 回环。阻塞：`device/registry.rs` 2114 行值条目 / TOML `parse_*` / `validate` / `merge_by_key` / 测试全交织；`framework.rs` 装配实现把 Archive 条目作为入参深度消费（`all(archive)`、`from_archives(...)`、`compiled(frameworks)`）。单轮切值块 diff 超限，须先分离解析/校验辅助归属，分多轮进行。
- **乙 拆 ProfileConfig**：波及 `merge` :813、`resolve` :832、`load_device_file` 装载链路；持有/传参方含 `registry::from_profile`、`pipeline::assemble_dispatcher`、`context::from_profile`、`cli/app.rs` 六字段直读、`driver.rs` 七处 `load_shipped`。拆分增跨结构体接线代码，违反 C5 净增为负；列后批结构负债。
- **丙 profile 上调 L2**：可消 profile→device 同层，但残留 profile→train(L1) 反向，且把 `precision/parallel/quant/engine/operators` 纯中立画像抬错层，违反职责单一（C2）；**否决**。

### 1.2 #2/#3 profile 族分轮落地清单（R55 复核）

**定义归属（取证行号）**：

- #2 device 族全在 `device/registry.rs`(L2)：`DeviceConfig`:27（字段 `device: DeviceId` / `framework: Framework`，字段类型 L0，类型壳在 L2）、`DeviceEntry`:46、`DeviceArchive`:102、`LinkMode`:282、`FrameworkArchive`:385、`DriverArchive`:745、`FirmwareArchive`:993、`KernelArchive`:1261、`DriverBinding`。
- #3 train 族全在 `train/`(L1)：`TrainConfig` `mod.rs:33`、`LossConfig` `loss.rs:123`、`LossSet` `loss.rs:405`、`OptimizerConfig` `optimizer.rs:527`、`LrSchedulerConfig` `scheduler.rs:78`。
- profile 引用：use :21–24（device）、:35（train）；字段 :790(device)/:796(archive)/:798–804(frameworks/drivers/firmwares/kernels)/:807(train)；`merge` :814/:820–824/:826。

**消费点取证**：device 档案族生产消费点仅 `cli/app.rs:38/53/117/140/160/176` 只读列举（L3 合法方向）；装配侧 engine/pipeline/context 尚未读取档案族（M3 阻塞）。train 族生产段零外部消费，仅测试内（预留能力 C1 不删）。

**分轮顺序**：

1. **前置分离（registry.rs 内）**：把 `DeviceEntry` 值块（字段全 L0 类型）与目录方法 / `parse_*` / `validate` / `merge_by_key` / 测试解耦；先证值块无 L2 回环依赖。此轮只在 registry.rs 内移动，不改 profile 边。
2. **#2 条目族下沉**：`DeviceEntry`/`DeviceConfig` 等纯值类型随分离结果下沉 L0 中立档案模块；Archive 聚合壳（持条目表 + 装配方法）留 L2。profile 字段类型改引下沉值族，消 #2 反向边；`merge` 三层合并对拍保留。
3. **#3 train 族**：train 配置归 L1 train 装配入口独立读取 `[train]` 段，`ProfileConfig` 去 train 字段。阻塞：须先有 train 装配消费点（§4-C）；与 #2 拆分解耦，单列 train 轮。
4. **乙方案（拆 ProfileConfig 画像/档案/train 三结构体）**：仅在甲方案条目下沉后仍混层时评估；当前拆分增跨结构体接线代码，违反 C5 净增为负，列后批结构负债。

**本轮不动**：registry.rs 解析/校验交织未解耦前，切值块 diff 超限；train 无消费点不预埋独立装配入口（F8）。

## 2. L2 采集器口径负债（冻结基线内不动）

| # | 维度 | 现状近似 | 收紧方向 | 阻塞 | 优先级 |
| --- | --- | --- | --- | --- | --- |
| 5 | M3 复用率 | ~~`reuse()` 子串包含误命中~~ **已闭环 R28**：改 `has_ident` 标识符词边界，基线重冻 549/1061=0.5174，旧子串口径归档对照 | 无（词边界落地） | 已解除 F11：口径评审轮独立完成，旧基线并列保留 | 已完成 |
| 6 | M2 同构 | 8 行规范化窗口哈希，未做 AST 语义同构；`duplicated_lines` 按跨文件去重规范化行计 | P2 语义同构分析 | 类型解析为词面近似（采集器注释 :5 已声明） | P3 |
| 7 | M4 职责混杂 | `multi_concern` 仅按 `type_count > 1` 判文件，未区分同概念族与跨概念混杂 | 概念族聚类判定 | 同上词面近似 | P3 |
| 8 | M5 红线 | ~~字符串字面量内红线探测词误命中~~ **已闭环 R26**：`strip_strings` 状态机剥离引号内片段，5 处误命中归零 | 无 | 已解除 | 已完成 |
| 9 | 门禁回填 | `clippy_warnings` / `coverage_pct` 置 null | 门禁阶段 spawn clippy / 覆盖率工具回填 | 采集器不 spawn 外部工具（F12 禁手填）；设计如此 | P2（门禁轮） |

## 3. L3 driver FFI 桥 unsafe 边界（不参与减码）

- `src/device/driver.rs` 承载七栈 FFI 桥 `unsafe` 块与 `unsafe extern "C" fn` 类型签名，属 ADR-19-3 既定 unsafe 边界。
- 清单内 unsafe 61 中 driver.rs 占大头（独立脚本统计约 46），按架构决议保留，不在本轮减码/去 unsafe 范围。
- 其余 unsafe 落点：`storage.rs`（mmap 裸指针）、`alloc/measure.rs`（GlobalAlloc 实现）、`reference.rs`（隔离段）、`std/cache.rs`（libc fallocate）。

## 4. L4 隔离在途未复核

- 隔离清单（本批提交均未 add）：`src/reference.rs`、`src/engine/*`、`src/weight/*`、`src/nn/*` 生产逻辑；driver 七栈 FFI 桥 unsafe 边界。
- **#131 新发现外部在途**：`src/graph.rs` 常量折叠 `ConstantFolding` Pass +201 行（未提交），新用例
  `graph::tests::constant_folding_chains_unary_then_binary_constants` 在 `graph.rs:339` 索引越界
  （len 4 / index 4）失败；编译通过、其余 1118 测试通过。属另一路 WIP，本轮隔离不 add、不修复，
  受控门禁基准以 r14（graph.rs 在途前）为准。
- 工作树并行在途文件（不属本轮产物，提交时保留未 add）：`docs/refactor-prompt-contract-config.md`、`src/nn/nn-design.md`（D）、`docs/COMPARISON-2026-12-04-r23-24dim.md`、`docs/COMPARISON-2026-12-04-r24-24dim.md`、`src/nn/README.md`。
- 复核轮入口：解除隔离后逐条核能力条目（C1）、跨层边（C2）、红线（Q1）与测试覆盖（C3）；graph.rs 在途须先修复越界用例再复核。

## 5. L5 transport HTTP/SSE 接线（P2 能力轮，#135 测绘）

`InferenceService` 端口待 transport 入口接线后复核去留；HTTP Range 远程后端、SSE 服务闭环属能力轮，不在减法重构范围。接线完成前，相关端口与 `ProfileConfig` 档案聚合字段的复用/去留判定保留，不预先抽抽象（F8）。

### 5.1 装配 / 选中 / 发射 / 协议四象限现状（锚点实时取证）

| 象限 | 在位 | 缺口 | 优先级 |
| --- | --- | --- | --- |
| A Engine 装配 | `Engine::new`(`engine/engine.rs:36`)、`Model::from_archive`(`engine/model.rs:66`)、`Dispatcher`、`Context::from_profile`(`context.rs:40`)、`EngineService`(`cli/transport.rs:511`) | 生产 CLI 命令族仅只读列举（version/devices/profile/operators/frameworks/drivers/firmwares/kernels/compress，`cmd.rs:44`），**无 serve/run/generate 命令**；`EngineService`/`TcpServer` 仅测试构造；profile→Dispatcher+Context+Model+Engine 装配主链路未在生产命令接线 | P1 |
| B 后端设备选中 | `Context::from_profile` 经 `active_adapter` 解析活动适配；`FrameworkRegistry::from_archives` 按 feature/平台过滤 | `active_adapter` 错挂 L0 profile（边 #1，见 §1）；生产 list 命令只读档案，未走选中→绑定链路 | P1（随边 #1 下沉） |
| C 真机内核发射 | `Engine.submit/step` → `Model.runner: Dispatcher` → `KernelRegistry` → `FrameworkAdapter`；七栈 FFI 桥 `device/driver.rs`（ADR-19-3 隔离） | 本机无 CUDA/ROCm/Vulkan/OpenCL SDK，仓内仅参考桩闭环；真机发射对拍须远端 win/region41/sha1 | P2（远端轮） |
| D HTTP/SSE 闭环 | HTTP `HttpMethod/HttpRequest/HttpResponse` 编解码（`cli/wire.rs`）；TCP 前缀帧 `Envelope/GenerateRequest/Response/StreamChunk`；`TcpServer::bind/accept`(`transport.rs`)；**SSE 编解码 R32**：`encode_sse/decode_sse`（3 对拍）；**请求映射 R33-b**：`from_json`（4 对拍）；**响应编码 R33-d**：`encode_json`（1 对拍）；**HTTP 回路 R33-c**：`read_http_request` + `handle_http`，`read_head` 上移 `std::stream` 基座两消费点复用（1 对拍）；**chunked 传输编码 R51**：`encode_chunk`/`chunked_terminator`/`decode_chunked`/`read_chunked_body`，流分支 `Transfer-Encoding: chunked` 逐帧分块 + 终止块，`read_http_response` 分流 chunked/CL（3 wire 回解 + 1 端到端 SSE 流对拍） | accept 循环与并发派发留 P2；多 `data:` 行合并列适配点；`read_http_response`（`#[cfg(test)]` 夹具）状态行/头行解析与生产 `HttpResponse::decode` 各一份，不进 rlib，属测试夹具固有重复，生产解码唯一事实源仍为 `decode` | P2 |

### 5.2 建议轮次（能力轮，新增 ≤50 行/项，不改 match 扩展后端）

- R30 结构减码：解 cross 边 #1（已闭环，见 §1）。
- R31 装配接线：补 CLI serve 命令，串 profile→Context/Dispatcher→Model→Engine→EngineService；**阻塞于档案回填**（见 §5.3），先 TCP 前缀帧闭环，HTTP/SSE 适配点列后。
- R32 协议补齐：SSE 帧编解码（`StreamChunk::encode_sse/decode_sse`，**已闭环 R32**）；HTTP 解析接入 TcpServer 回路、SSE 帧接入响应输出列 R33。
- R33 协议回路拆片：**b 已闭环**——`from_json` 请求映射（4 对拍，r19）；**d 已闭环**——`encode_json` 响应编码（1 对拍，r20）；**c 已闭环**——`read_http_request` 流读 + `handle_http` 回路（1 对拍，r21），`read_head` 上移 `std::stream` 基座（remote 客户端 + serve 服务端两消费点，C4 成立）；**chunked 已闭环 R51**——`Transfer-Encoding: chunked` 分块封装/解码 + 终止块，HTTP SSE 流端到端对拍（3 wire + 1 端到端）；**多 `data:` 行已闭环 R52**——解码收集连续 data 行按 LF 拼接、兼容无空格前缀（2 对拍）。残余适配点：accept 循环并发派发（R53 测绘，见 §5.5）。
- 真机发射：远端对拍轮，本机不做。

### 5.3 装配入口取证（#135 函数级，阻塞按数据依赖分类）

| 构造环节 | 在位入口 | 生产缺口 / 阻塞 |
| --- | --- | --- |
| 画像 → 调度器 | `Dispatcher::from_profile(&profile)`（`registry.rs:100`，注册算子配置） | 在位；未传入 `Model` 构造 |
| 画像 → 上下文 | `Context::from_profile(&profile)`（`context.rs:40`，R30 内联适配解析） | 在位；未传入 `Model` 构造 |
| 模型装配 | `Model::from_shipped_archive(&bag)`（`model.rs:104`，内部 `host_reference` 固定 CPU 桩 runner/ctx）；`Model::from_archive(archive, bag, runner, ctx)`（:66）可注入 | 生产未调 `from_archive` 注入 profile 的 runner/ctx；`WeightBag` 档案装载链路待接 |
| 分词器 | `TokenizerConfig{pieces,eos,unk}.build()`（`engine/tokenizer.rs:52`） | **无词表档案段**：`profile.toml`/`nn.toml` 无 `[tokenizer]`/pieces；生产构造缺数据源 |
| KV / Engine | `Engine::new(config, kv, model, tokenizer)`（`engine.rs:36`）；`with_default_kv(..., num_kv_heads, head_dim, num_layers, kv_dtype)`（:61） | **模型超参未回填**：`profile.toml [engine]` 仅 batch/seq/block/budget，无 `num_kv_heads/head_dim`；`nn.toml [model]` 仅 `layers=1`；`with_default_kv` 推导输入缺两项 |
| 服务回路 | `EngineService::new(engine)` + `stream/generate`（`cli/transport.rs:511/521/559`）；`TcpServer::bind/accept`（:586/635） | 在位（测试桩闭环）；生产 CLI 无 serve 命令装配入口；accept 循环/并发派发留 P2 |
| HTTP | `HttpMethod/HttpRequest/HttpResponse` 编解码（`cli/wire.rs:277–450`）；`wire::read_http_request`（收头 + CL 读体）；`TcpServer::handle_http`（R33-c） | 回路已接；SSE 响应头 chunked 语义、HTTP 流式对拍列 P2 |
| SSE | `StreamChunk::encode_sse/decode_sse`（R32）；`handle_http` 流式分支逐帧写出（R33-c） | 编解码与回路写出在位；多 `data:` 行合并、token u32 上限校验列适配点 |

**阻塞定性**：生产 Engine 装配的真实阻塞是档案数据（KV 超参、词表、权重包），非代码结构；仓内为参考桩骨架。档案回填前不预埋空壳 serve 命令（F8 / `context.rs:3` 骨架立场）。无数据依赖的协议项（R32 SSE 编解码、HTTP 回路接入）可先行落地并对拍。

### 5.4 档案回填可行性分级（#140 P0 只读测绘，r21 档案现状）

| 级 | 项 | 在位接缝 | 缺口 | 可否本轮回填 |
| --- | --- | --- | --- | --- |
| T1 | 词表段 | 仅**契约层**在位：`TokenizerConfig::from_table`/`build`（`tokenizer.rs:34/44`，pieces 唯一/范围校验在位，测试覆盖 :209–229）；模型几何侧 `arch.vocab` 驱动 embed/unembed dims（`assembly.rs:183/259/415`） | **装配读取接缝级联缺失**：`ProfileConfig` 无 tokenizer 字段（`profile.rs:788`），`PROFILE_ROOT_KEYS` 无 `tokenizer` 段（:656），`apply_profile_layer` 无 tokenizer 分支（:764）；`Engine::new`/`with_default_kv`（`engine.rs:36/61`）、`TokenizerConfig::build`、`LookupTokenizer` **生产消费点计数 0**，仅测试内硬编码 pieces（`engine.rs:372`、`transport.rs:1014`、`tokenizer.rs:153`）；`tokenizer.vocab_size` 与 `arch.vocab` 跨配置对账需同时持有两者的装配上下文，该上下文尚不存在 | **R39-P0 证伪"可先行"**：虽不依赖权重数值，但读取接缝挂在不存在的 Engine 装配上下文上；现写词表 TOML 属无消费者死配置（§4-C），预埋 ProfileConfig.tokenizer 段属 F8 零消费者抽象。级联阻塞于 M2 runner/ctx 注入与 M3 serve/装配入口；与 M1–M3 同档，契约层独立在位 |
| T2 | KV 几何超参 | `Engine::with_default_kv(heads, dim, layers, dtype)`（`engine.rs:61`） | `EngineConfig` 无 `num_kv_heads/head_dim/num_layers`；`profile.toml [engine]` 仅 batch/seq/block/budget | **先判定栈型**：`nn.toml [model]` 为 Mamba-3 MIMO（mixer 状态几何 headdim/ngroups/d_state），PagedKv 为通用占位槽；判定该栈是否走 KV cache 前不回填 Transformer 式 heads/dim（F8） |
| M1 | 权重二进制包 | `WeightBag::new(format)` 空袋（`weight/mod.rs:415`）；`weight.toml` 命名/适配规则表在位 | 无 checkpoint 文件 / 远程装载入口；条目装载链路未接；本机无模型权重文件 | 真实缺失，非档案段可补；待权重包与装载入口 |
| M2 | runner/ctx 生产注入 | `Model::from_archive(archive, bag, runner, ctx)`（`model.rs:66`）可注入 | `from_shipped_archive`（:104）内部固定 `host_reference` CPU 桩 runner/ctx；生产未走注入接缝 | 依赖 M1 权重袋与 M3 serve 命令；装配接线单列轮 |
| M3 | serve 命令族 | `TcpServer::bind/accept/handle_stream/handle_http`、`EngineService` 测试桩闭环 | CLI `cmd.rs` 仅只读列举命令族（version/devices/profile/operators/frameworks/drivers/firmwares/kernels/compress），无 serve/run/generate 分派 | 装配入口是 T1/M2 的上游承载：Engine 生产装配函数 + 命令分派落地后，词表段与 runner/ctx 注入才有消费点；档案回填前不预埋空壳命令（F8） |
| 附 | `engine.toml` | 0 字节空文件；engine 段实际走 `profile.toml [engine]` | 无独立 engine 覆写档 | 非阻塞；`llm.toml` 顶层覆写轨在位 |

**结论（R39-P0 修订）**：T1 词表段原判"唯一可先行回填族"被证伪——仅契约层（from_table/build + 校验）独立在位，装配读取接缝与 Engine 生产装配入口同属缺失件，现写档案段或预埋配置字段均违反 §4-C / F8。当前不依赖外部权重且可独立落地的档案族**为零**；T2 待栈型判定；M1 权重包、M2 runner/ctx 注入、M3 serve/装配入口、T1 词表读取点构成同一条级联阻塞链，归档后续装配轮，本轮不预埋骨架。协议无数据依赖项（R32 SSE 编解码、R33 HTTP 回路）已先行落地对拍。

### 5.5 accept 并发派发测绘（R53，待 M3 serve 接线同批落地）

**取证事实**（`cli/transport.rs`）：

- `InferenceService: Send`（:620），`generate/stream` 为 `&mut self`（:622/:625）；Engine 持唯一可变 KV/请求状态、非 Sync；trait doc:619 注明跨线程共享由上层互斥锁串行化。
- `TcpServer<S>{config, listener, service: S}`（:706）；`accept()`（:796）仅阻塞取一条连接返回，无循环无派发；`handle_stream`（:732）/`handle_http`（:758）为 `&mut self`。
- `ServeConfig{host,port,max_tokens,stream}`（:537），无并发档位；依赖无 tokio/rayon，同步阻塞 `std::net`。
- `cmd.rs` 无 serve/run/generate；`accept` 唯一调用方为测试对拍，生产消费点计数 0。

**裁决**：

1. 推理不可多实例分片：Engine 状态唯一、无 Clone；跨线程只能 `Arc<Mutex<dyn InferenceService>>` 串行化，线程并发仅覆盖 IO/连接等待，不提升推理吞吐。
2. 派发形态选 thread-per-connection（`std::thread::spawn`，零新依赖）；不自研线程池（新抽象消费点 1，C4 不达标），不引入 tokio（运行时依赖增量）。未来连接数升高且出现第二消费点，再按 U1 泛型抽池。
3. DoS 上限：accept 循环内连接计数/有界等待约束并发数，档位进 `ServeConfig`。

**落地改造点（环 5 serve 就位后同批，本轮不预埋）**：

- `service: Arc<Mutex<S>>`；`bind` 内包锁；`handle_stream/handle_http` 改 `&self`，方法内 `lock()`（Poison → `InvalidState`）取 guard 再调 `&mut self` 方法（MutexGuard DerefMut 满足）。
- accept 循环：`loop { accept → Arc::clone → thread::Builder::spawn(连接处理)；单连接错误记日志不中断循环 }`；句柄集合支持优雅 drain。
- `ServeConfig` 增 `max_connections: usize`（默认并行度或 32），白名单 `SERVE_KEYS` + `from_table` + `validate >0`；唯一消费点 serve。
- 对拍：loopback 两条并发连接各自请求、响应无串话（锁串行化）；accept 错误不拖垮循环。

**为何本轮不写代码**：生产 serve 入口 = 0 消费点（F8 / §4-C）；锁包装与派发循环无第二消费点；依赖 M3 装配链环 5。预埋骨架属 F8 零消费者抽象。

## 6. Q 红线存量（后续质量轮）

- unwrap+expect 57 / panic 6 / unsafe 60 / Error 出口 1（新词边界基线 r16）。Error 出口满足 Q2 单一枚举；红线存量按文件分布属后续质量轮逐处收敛，收敛前须证不变量并注释理由（Q1）。
- 注意：testkit / xtask / agent 内联测试与夹具段的 unwrap 不计入生产红线由 `production_lines` 切除；采集器 ROOTS 内含测试夹具目录，口径以 JSON 生产段计数为准。

### 6.1 红线分布与处置分类（R34 P0 只读测绘，r21 口径 57/6/60/1）

**Error 出口**：全 ROOTS 仅 `src/std/error.rs:10 FrameError` 一枚 `*Error` 枚举，Q2 单一出口满足；其余错误经 `From` 收敛。

**panic 6**：全部在 testkit（`prop.rs` 5、`fuzz.rs` 1），src 生产段零 `panic!`；测试夹具性质，优先级最低。

**unsafe 60 分类**：
- 排除（ADR-19-3 七栈 FFI 桥既定边界）：`device/driver.rs` 46，不参与去 unsafe。
- 内存/FFI 边界保留候选：`storage.rs` 7（mmap 裸指针切片 + `Send/Sync` 标记 + fadvise FFI）、`alloc/measure.rs` 4（`GlobalAlloc` trait 必带 unsafe 方法）、`reference.rs` 2（隔离段）、`std/cache.rs` 1（libc fallocate）；内存合法性逐条核属内存安全专项，不列本轮减法。

**unwrap+expect 57 的 src 生产段 28 处置分类**（其余 29 在 testkit/xtask/agent 支撑段）：
- **C 锁 PoisonError 同构（S2，storage.rs 7，R37 已收敛）**：原 `cached.read()/write().unwrap()` 七处。Result 出口五处（`materialized`）经模块级 `read_guard`/`write_guard` 辅助映射 `InvalidState("mutex poisoned")`（沿用 `graph.rs:520/1307` 既有口径，非 `Internal`）；`Option`/`bool` 出口两处（`resident_len`/`evict`）无错误通道，按 `cache.rs:727` 先例 `unwrap_or_else(|e| e.into_inner())` 取被污染守卫，不改签名。生产 `unwrap+expect` 57→50。辅助为模块私有泛型（`T` 单一参数），read 2 消费点 / write 3 消费点。
- **A 可证不变量保留（Q1 许可，R38 已补注释理由）**：定长切片 `try_into().unwrap()` 4 处（`cli/protocol.rs:186` 前置总长校验、`cli/transport.rs:149/:150` 前置 8 字节校验、`format/stream.rs:525` gguf 魔数契约 4 字节）；闭集/同表遍历 expect：`weight/mod.rs:63`（FormatKind 编译期闭集）、`train/metric.rs:17`（上游 check_layout 保证行非空）、`format/mod.rs:126`（order 键 ⊆ agg 同表）、`graph.rs:755`（kept 节点经 node_at 校验）；`storage.rs:768`（守卫内刚写入 Some，两路径均非空）。八处均附不变量来源注释，失败条件在前置校验/闭集契约下不可能发生；expect/unwrap 词保留属 Q1 例外许可。
- **B 档案装配期 expect（R48 逐行复核重分类）**：原列 12 锚点经取证，11 处为可证不变量，按 A 类处置（补不变量来源注释，expect 词保留 Q1 例外）：`registry.rs:1336/:1338/:1339`（随仓 registry.toml 构建期不变量，函数 doc 已论证）、`format.rs:203`（FormatKind 5 变体 ↔ SHIPPED 5 条一一对应）、`driver.rs:285`（supports 前置为真）、`driver.rs:818`（workspace_root 绝对路径 join，父分量非空）、`driver.rs:1352`（前置 presence 检查）、`protocol.rs:199`（rendezvous `arrived==world` 闸门后调闭包）、`protocol.rs:439/:445`（peer_stream None→Err，成功分支 Some）、`frame.rs:229`（with_planar 前置校验宽度 2/4）。**唯一真 B 类**：`format.rs:197`（overrides 外部档案解析可失败，但 OnceLock 闭包签名无法返回 Err，须改 `archive()` 装配接口为 Result，留装配轮同批单列）。
- **优先级现状**：C 类锁映射已收敛（R37，storage.rs 七处）→ A 类不变量注释已补（R38 八处 + R48 复核补注 5 处）→ R48 复核：原 B 类 11 处归 A 类注释归档，余唯一真 B 类 `format.rs:197`（OnceLock 闭包受限）随装配轮档案回填同批单列 Result 化；testkit/xtask/agent 支撑段 expect 不进生产收敛。

### 6.2 `format.rs:197` Result 化传染清单（R54 复核）

**根因**：`assemble(overrides) -> Result<Archive>` 已 Result（`format.rs:158`）；`archive()` 为 `OnceLock<Archive>`，闭包内 `.expect`（:197）无法回传 Err。唯一真外部失败源是可选覆写档解析/校验非法；内置 SHIPPED 路径为构建期不变量。

**载体改造**：`ARCHIVE: OnceLock<Result<Archive, FrameError>>`；`archive() -> Result<&'static Archive, &'static FrameError>`（Err 缓存于静态 OnceLock，引用 'static；`FrameError` 持中性值类型满足 'static）。

**签名上推 Result 清单**（四文件）：

- `format.rs`：`spec(kind) -> Result<&Spec, FrameError>`（:204 的 5↔5 不变量改 `ok_or_else(NotFound)`）；`limits() -> Result<&Limits, FrameError>`。
- `stream.rs`：trait `layout(bag) -> Result<Layout, FrameError>`（:57 默认 `spec(Self::KIND).map(Spec::layout)`）；覆盖 :658 L2m、:730 Manifest 包 `Ok`；辅助 `names()`（:215）、Gguf `spec()`（:358）、L2m `spec()`（:584）、`checksum_algo()`（:589）、`Manifest::from_bag`（:600）、`Manifest::alignment`（:650）、`Manifest::layout`（:658）改 Result；主干 `write` :149 `?`；其余 `decode_index`/`encode_index` 内 spec/limits 取用 `?`。
- `wire.rs`：`check_rank`（:302）/`bounded_count`（:311）内 `limits()?`。
- `container.rs`：`storage_classes()`（:577）改 Result；调用 :992/:1077 `?`。

**R57 裁决落地（2026-12-04）：全链 Result 上推方案否决，:197 重定性 A 类不变量守卫。**

- **否决依据**：传染实测 32 处 `spec(` + 17 处 `limits()` + 4 处 `layout(` ≈ 50 调用点，叠加 trait `layout` 与 `names/spec/checksum_algo/from_bag/alignment` 一串纯值 getter 签名上推，净增 LOC 为正（违 C5 重构轮净增 ≤0），diff 必超 400 行单轮上限；覆写档生产写入消费点实测为 0（`Cargo.toml:95` 默认随仓路径，CLI/engine/api 无外部 format 覆写写入，仅 `meta.rs:220` 测试夹具构造），预埋 Result 上推链属 F8"为以后用"膨胀；并与仓内两先例口径双标——`registry.rs:1336-1339` 静态装载 expect 归 A 类、`weight/config.rs:436` 装配失败 `unwrap_or_default` 回退。
- **同构先例**：`weight/config.rs:431-438` 静态 OnceLock + `assemble(..).unwrap_or_default()`；`registry.rs:1330-1340` 静态装载三 expect 守卫随仓不变量。format 取回退默认语义不可行——`Archive:default()` 是空规格表，回退会把 panic 从 :197 挪到 :204；故采用 registry 同口径 A 类守卫。
- **落地**：`format.rs:archive()` 补不变量边界 doc（内置 `SHIPPED` 编译期 5↔5 不变量；覆写档无生产消费点、缺失回落空档；可恢复错误在 `assemble -> Result` 层；非法覆写档对拍直连 `assemble` 不经静态缓存），:197 expect 标注 Q1 例外闸门。无签名传染、无 getter 上推、净减注释债务。
- **触发回 Result 化的条件**：一旦生产出现外部 format 覆写档写入消费点，再改 `OnceLock<Result<Archive, FrameError>>` 并沿 stream/wire/container 主干上推（清单见上，届时按真实消费点重估传染面）。
- 前置对拍已在位：`mod.rs:548-568` 两组非法档用例直连 `assemble(text).is_err()`。内置 SHIPPED 不变量失败仍归 A 类；:525 gguf 魔数 4 字节定长切片 expect 保留 Q1 例外。

## 7. 口径与反作弊声明

- 所有五数由 `cargo run -p xtask -- audit --json` 产出；快照 `docs/audit/2026-12-04-r{1..17}.json` 与冻结基线 `2026-12-04.json`（词边界口径，R28 起）并列保留；旧子串口径归档 `2026-12-04-substring-baseline.json`，未覆盖（F11/F12）。
- 本批落地轮次：R21 context 层号修正（cross 5→4）、R23 红线计数收紧、R26 字符串字面量剥离、R28 复用词边界落地并重冻基线、R30 解 cross 边 #1（cross 4→3）；其余 R22/R24/R25/R27/R29/R31 为只读测绘。
- 未发生：删功能换绿（F1）、注释代码（F2）、`#[cfg(any())]`（F3）、逻辑藏宏/TOML 字符串（F4）、降断言/跳用例/吞错误（F5）、搬 examples/docs/testkit（F6）、v2 平行重写（F7）、零消费者抽象留存（F8）、只加不删（F9）、trait 冒充复用（F10）、改统计口径（F11）、手填数字（F12）。

## 8. R82 五项装配 / oracle 残留 P0 测绘（2026-12-04，只读不改码）

> 基准五数（`docs/audit/2026-12-04-p2-22.json` 直出）：L 36595/154，D 2145 簇/45 行，R 0.5195，A 环 0/跨层 2，Q unwrap+expect 48 / panic 6 / unsafe 60 / Error 出口 1。门禁 lib 1148/0/7ig、bin 108/0、testkit 172/0/22ig，clippy 0、fmt 净。
> 裁决通则：消费点计数 0 的预留桩不覆写、不抽共享（C4 / F8）；下列五项均挂真实装配或样本前置，本轮不写生产代码。

| # | 项 | 现状锚点（取证） | 生产消费点 | 裁决 | 解除 / 落地触发条件 |
| --- | --- | --- | --- | --- | --- |
| 176 | 缓冲族 trait 槽 | `Bridge.alloc/free/upload/download` 已解析（`driver.rs:757–763`、`960–963`）；`native::DevBuf:1143` 经桥 alloc，仅 `sgemm_idx` 内联（`:1361–1403`）与测试直取桥指针；`NativeDriver::alloc_buffer:158` 默认回 `UnsupportedDevice`、`free_buffer:163` 幂等空；`VendorDriver<C>:276` 未覆写，且不持 `Bridge`（仅 `ctx: Arc<C>` + handle/destroy 指针） | **0**：`Engine.paged_kv.alloc`（`engine.rs:71`）是主机块表槽位，不经设备缓冲端口；`tile/dsl.rs:283` 为测试 | 挂前置。桥符号与 DevBuf 闭环在位；trait 装配路径未接通，不为单栈预埋覆写 | M3 serve/Engine 生产装配需要设备常驻缓冲（权重常驻 / 设备 KV）时，同批让 VendorDriver 持桥、覆写 alloc/free_buffer、DevBuf 进 trait 口 |
| 177 | `Backend::Tensor` 对象 | `Backend` trait（`tensor.rs:31`）关联 `Buffer` / `Tensor<E: Scalar>`；唯一实现 `CpuBackend`/`CpuTensor` 在 `#[cfg(test)] generic_stub:151`；生产 GPU 走擦除 `dyn Kernel` + `TensorView` 轨 | **0**：泛型算子 / 模块 / 优化器未锚定 `Backend::Tensor` | 挂前置。不为七栈补 GPU Backend 实现（F8 零消费者抽象） | 出现以 `Backend::Tensor` 为签名锚点的泛型模块 / 优化器真实消费点；届时按 U1 泛型补后端实现 |
| 178 | Foreign `opaque:0` | `NativeHandle::NULL raw=0`（`framework.rs:60`）；`placeholder_handle:428`：归属内 driver 端口 `None`→`NULL`，归属外→`UnsupportedDevice`；`VendorDriver.handle:281` 在 `supports(owned && ctx Some)` 返真机 raw，ctx None→错误；`CpuDriver:183` 返 NULL（CPU 无原生句柄，合法） | 占位降级路径在位且有测试覆盖；非待删缺陷 | 维持骨架期合法降级。强删归属内 NULL 会让无端口栈静默出零句柄，违「不静默出数」 | 所有编入栈 driver 端口齐全、ctx 真实注入后，移除归属内 NULL 分支；CPU NULL 保留 |
| 179 | vulkan 独显优选 | `DetectedDevice{id, model}`（`hardware.rs:15`）无 `device_type`；opencl `:2961` / vulkan `:3494` `bridge_gpu().first()`；win 取证 GPU0 UHD750 集显(INTEGRATED) / GPU1 A3000 独显(DISCRETE) | **1**：仅 vulkan win 双 GPU 一例；opencl 为 GPU+CPU，sycl 同后端两枚，cuda/musa/metal 单卡 | 不落地。扩 `device_type` 画像 + 排序为单消费点抽象（C4 不达标） | 第二栈出现独显/集显双 GPU 且需选核策略时，再按 U1 抽泛型排序；当前集显对拍已通过 |
| 175 | oracle 对拍 | `ledger::verify:91` 元数据对账（dtype/shape/numel/bytes/quant）；`verify::compare_outputs:59` / `all_matched:79` / atol+rtol 档；`source.rs:111/:117` load/read_f32 元素读取。缺口：无损零容差逐元素档、checkpoint 装载袋 vs 原文件对账夹具、端到端前向 oracle | 逐元素对账原语仅测试树；真实 checkpoint 样本缺失 | 待样本。不预埋无损对账内核 / 前向 oracle 档（F8） | 样本到位 → P1b 无损零容差对账（复用 `compare_outputs`）→ P1c 前向 oracle（首版仅终层 logits 采样，atol/rtol 按 dtype epsilon 分档） |

### 8.1 共同前置与级联

- #176 / #177 / #178 同属一条前置：**生产 Engine 装配真正持有设备缓冲与后端张量对象**（当前 M2/M3 为参考桩骨架，设备缓冲分配生产消费点 0）。三者随 M3 serve/装配入口与常驻权重批次同批落地，不并行预埋。
- #175 独立前置：真实 checkpoint 样本；样本到位前仅口径定档（见 rollout §8.11），不写空实现。
- #179 独立前置：第二双设备栈选核需求；当前不扩画像字段。

## 9. R83 装配链路现状复核（2026-12-04，代码锚点对照，纠偏 §5 陈旧定性）

> 复核基准五数沿用 `p2-22`：L 36595 / D 2145·45 / R 0.5195 / A 环 0·跨层 2 / Q 48·6·60·1。本轮只读代码锚点，不改生产码。
> 目的：§5.1/§5.4/§5.5 为早期测绘定性，后续轮次已落地部分接线；逐条对照当前代码，区分「入口已闭环」与「本体仍主机桩」，避免把已闭环项误判为待办（S3 双份事实漂移）。

| 前序留续项 | 当前代码锚点 | 对拍作证 | 裁决 |
| --- | --- | --- | --- |
| M3 serve 命令族（§5.1 A / §5.4 M3） | `cmd.rs:102` 登记 `serve`；`cli.rs:107` `Handler::Serve => app::serve`；`app.rs:212` `Engine::assemble_engine(profile)` → `TcpServer::bind` → `server.serve()` | `transport.rs:1452 serve_shipped_engine_responds_over_frame` | **已闭环**：生产命令分派与服务入口在位 |
| M2 runner/ctx 生产注入（§5.4 M2） | `engine.rs:100` `assemble_dispatcher(profile)`、`:101` `Context::from_profile(profile)`、`:114` `AssembledModel::new(root, runner, ctx)` | `assembly_loop` / e2e 装配对拍 | **已闭环**：runner/ctx 经装配函数注入，不再固定 CPU 桩 |
| T1 词表装配读取（§5.4 T1） | `engine.rs:116–118` `TokenizerConfig::load_shipped` → `reconcile_vocab(arch.vocab)` → `build()`；`.cargo/tokenizer.toml` 16 piece 参考档，`nn.toml vocab=16` 对账 | 词表唯一/范围校验、vocab 对账用例 | **接线已闭环**：读取接缝在位；随仓为参考小词表，真词表随样本前置 |
| M1 权重装载四源（§5.4 M1） | `engine.rs:136–149` File / Shard / Remote / RemoteShards 四源 `format::read_*` → `decorate`（命名 + 转置/列切片适配链）；无来源回 `reference_bag` 全 1.0 占位 | 装载袋元数据/几何对账 `ledger::verify` | **装载代码已闭环**；`weight.toml [source]` 仍注释占位，无真实 checkpoint 文件/URL |
| §5.5 accept 并发派发 | `transport.rs:887` `serve()` `thread::scope` + `loop` + `scope.spawn`；`:852` `service: Arc<Mutex<S>>`；`:718 ConnLimiter` + `:864` 注入；`:890` 取许可满员 `continue` | `:1241 connection_slots_isolate_concurrent_peers`、`:1897 limiter_rejects_when_full_and_releases_on_drop`、`:1649 clamp_tokens` | **已闭环**：thread-per-connection + 锁串行化 + 连接上限 + 令牌兜底在位 |

**仍挂前置（复核后保留）**：

- **T2 KV 栈型与超参**：`engine.rs:125–126` heads/head_dim 仍硬编码 `1`，`layers=arch.layers`；`nn.toml` 为 MIMO 参考小几何（d_model 8 / vocab 16 / layers 1）。PagedKv 通用占位槽，Transformer式 heads/dim 回填须先判定栈型，前置未变。
- **真实 checkpoint 样本（#175 / M1 数据面）**：装载代码在位，样本文件缺失；无损逐元素对账与前向 oracle 待样本触发。
- **设备常驻缓冲 / Backend 对象（#176 / #177 / #178）**：装配入口闭环 **不等于** 引擎本体设备化——权重仍在主机 `WeightBag`，KV 为主机块表（`paged_kv.alloc`），算子走擦除 `dyn Kernel` 轨，无设备缓冲分配生产调用方。前置仍是「常驻权重 / 设备 KV 进装配」，非 serve 命令有无。
- **#179 vulkan 独显优选**：单消费点，保留前置。

**微欠账（不阻塞，列质量轮）**：连接错误出口已闭环——`transport.rs:897` 生产段 `eprintln!("serve connection: {err}")` 记 stderr，全仓生产段无 `let _ = err` 式吞没；仓内无 tracing/log 框架，错误/CLI 输出统一走 eprintln stderr、正常输出走 println stdout。连接级隔离为既定口径（doc:886）。

## 10. R84 两条推进项复核与解除后落地蓝图（2026-12-04）

> 复核结论：① oracle、③ 设备化在当前仓均无生产消费点可接（C4/F8），本轮不写生产代码；下列为前置解除后的可实施蓝图，锚点取当前代码实测。五数沿用 p2-22。

### 10.1 ① oracle 对账（#175）

**已在位（复核纠正旧定性）**：

- 格式往返逐元素无损对账：`format/mod.rs:587 write→read_as→read_f32` 精确相等（L2m `:598`、SafeTensors `:606`），既有夹具覆盖，非缺口。
- 单算子双跑 oracle：`verify.rs:45 dual_run`、`:59 compare_outputs`、`:79 all_matched`；gradcheck / tiny net 参考栈消费（`:467` / `:504`）。
- 元素读取：`weight/source.rs:111 load_f32` / `:117 read_f32`；元数据对账 `weight/ledger.rs:91 verify` / `:122 verify_tensor`。

**仍挂样本的缺口**：

1. 外部真实 checkpoint → 装载袋逐元素零容差对账（仓内仅合成 fixture，无真实文件/URL，`weight.toml [source]` 注释占位）。
2. 真实模型端到端前向 oracle：参考实现导出 hidden/logits 档 vs Rust 前向，首版终层 logits 采样。

**解除后落地步骤（样本到位触发）**：

- P1b：装载袋按条目 `read_f32`/`read_u16` 解码，与原文件张量逐元素比对；零容差档 `atol=0, rtol=0`（f32 精确相等；量化布局先解码到同精度再比）。复用 `compare_outputs` 逐张量骨架，不新写对账引擎。
- P1c：参考实现落 oracle 档（仓外目录，不入库）；Rust 前向终层 logits 对账，容差按 dtype epsilon 分档（f32 近精确，f16/bf16 放宽）；采样点首版仅终层，逐层 hidden 留后续。
- 对拍：样本元数据先过 `ledger::verify` 几何/精度对账，再过数值逐元素档。

### 10.2 ③ 设备化装配（#176 / #177 / #178）

**现状锚点（实测）**：

- trait 桩：`driver.rs:158 alloc_buffer` / `:163 free_buffer` 默认回 `UnsupportedDevice` / 幂等空；`VendorDriver<C>:276` 未覆写，仅持 `ctx: Arc<C>` + handle/destroy 指针，**不持 `Bridge`**。
- 桥与 DevBuf：`Bridge` 缓冲槽 `:757–763`、符号解析 `:960–963`；`native::DevBuf:1143` 经桥 alloc，仅 `sgemm_idx` 内联（`:1361–1403`）与测试直取。
- 装配层：`AssembledModel{root, runner: Dispatcher, ctx: Context}`（`model.rs:36`）；`Context{device, framework, adapter}`（`context.rs:14`）；`FrameworkAdapter` 端口仅 framework/supports/native_handle/capability（`framework.rs:64–75`），**无缓冲分配口**。
- KV：`PagedKvManager.table: Vec<usize>` 主机块索引表（`paged_kv.rs:41/59`），无设备 `BufferId`。
- 泛型轨：`LayerCore<B: Backend, E>`（`nn/layer.rs:108`）注释明确 **P2 预留、无内置实现、无生产调用方，v1 生产代码不得引用**；`Backend` 唯一实现 `CpuBackend` 在 `#[cfg(test)]` 桩内（`tensor.rs:151`）。

**解除后落地步骤（设备常驻权重 / 设备 KV 需求出现触发，环序小步）**：

1. VendorDriver 增持桥句柄（装配端口注入 `Option<Arc<Bridge>>`），覆写 `alloc_buffer`→桥 `llm_alloc` 回 `BufferId`、`free_buffer`→桥 `llm_free`；沿用既有 `DevBuf` 上下行，不新写缓冲管理。
2. 装配层缓冲表：Context/Model 注册/回收 `BufferId`，权重常驻时 upload 到设备缓冲；KV 块表挂设备缓冲而非主机索引。
3. 单态轨落地后，`Backend::Tensor<E>` 持设备 `BufferId` + 擦除 `TensorView` 出口；`LayerCore` 装配桥把 `B::Tensor<E>` 转 `TensorView` 进擦除注册表。
4. 同步退出归属内 `NULL` 占位（`framework.rs:428`）：各栈 driver 端口 Some、ctx 真实注入后移除；CPU NULL 保留。
5. 对拍：设备缓冲 roundtrip（沿用 cuda/opencl/vulkan/sycl/musa 既有 `buffer_roundtrip` 模板）；常驻权重 upload/download 逐元素一致。

**边界**：步骤 1–2 先于 3；无设备常驻需求前不增持桥句柄、不补 GPU Backend 实现（F8）。

## 11. R85 残余跨层复核与停机判定（2026-12-04）

### 11.1 跨层边实测（audit p2-23，生产段口径，test 引用已排除）

| 边 | 生产锚点 | 耦合内容 | 可否本机小步剥离 |
|---|---|---|---|
| profile(L0) → device(L2) | `profile.rs:21–24` | 字段嵌套 `DeviceConfig`(`registry.rs:27`)、`DeviceArchive:102`、`FrameworkArchive:385`、`DriverArchive:745`、`FirmwareArchive:993`、`KernelArchive:1261`、`LinkMode:282`；`merge`(:820–824)、`from_table`(:938/951/953/959/965)、`DriverBinding→LinkMode` 匹配(:869–870) | 否：档案 struct 与 device 运行时同文件，parse/merge/枚举匹配深耦合 |
| profile(L0) → train(L1) | `profile.rs:35` | 字段 `train: TrainConfig`(:807)；`parse_train`(:737) 调 `LossConfig/LossSet/OptimizerConfig/LrSchedulerConfig::from_table`；优化器/调度枚举匹配(:1974/2024) | 否：train 档案构造与训练配置族同耦，非孤立类型 |

反向取证：`device/driver.rs` 7 处 `crate::profile::ProfileConfig` 全在 `#[cfg(test)]` 段（:1824/2178/2443/2884/3483/3782/4129 之后），不计生产边；`train` 无生产回指 profile。**环数 0，单向反向边 2。**

**P2 收敛方案（前置：档案配置族拆分轮）**：把纯档案配置 struct 及其 `from_table`/`merge` 解析下沉到独立 L0 模块（archive/meta 族），device/train 运行时从 L0 正向引用；profile 同层聚合，消除两条反向边。单步 diff 超 400 行，须独立结构重构轮，不在本机小步范围。

### 11.2 §7 停机判定（p2-23 实测）

| 判定式 | 状态 | 实测 |
|---|---|---|
| ① 连续 2 轮 ΔL/L<2% | **满足** | R82/R83/R84/R85 四轮 ΔL=0，L 持平 36595 |
| ② R 不再上升 | **满足** | 559/1076=0.5195 持平 |
| ③ D 命中 0 | 未达 | 2145 簇 / 45 重复行 / 0.0012，挂 P2 同构消重 |
| ④ A 无环无跨层 | 未达 | 环 0；跨层 2（11.1，挂 P2 档案族下沉） |
| ⑤ Q 全绿 | **满足** | clippy 0、fmt 净、lib 1148/0/7ig、bin 108/0、testkit 172/0/22ig；prod unwrap/expect 48、panic 6、unsafe 60、Error 枚举 1 |
| ⑥ 边际成本达标 | **满足** | 档案驱动登记：新增后端/算子走 TOML + 工厂键，遍历/门控/双轨逻辑不改 match |
| ⑦ 无待删旧路径 | 部分 | 无功能双轨；zero/single 契约 trait 留 P2 瘦身子项（见 11.3） |

### 11.3 残余负债清单（停止空转磨轮，按触发前置分派）

**A. 外部前置（样本 / 真机，本机不可推进）**

1. 真实 checkpoint 样本：装载袋逐元素零容差对账 + 真实模型前向 oracle（终层 logits），见 §10.1。
2. 设备常驻权重 / 设备 KV 需求触发：缓冲族 trait 槽回填、GPU `Backend::Tensor`、退出归属内 NULL，见 §10.2。
3. region41 开机：原生 CUDA 复测（当前 `Connection refused`）。
4. T2 KV 栈型判定：heads/head_dim 硬编码 1 回填依赖 MIMO vs Transformer 栈型先定。
5. vulkan 独显优选：待第二双设备栈选核需求。

**B. P2 结构重构（下一轮结构轮，非本机小步）**

6. 档案配置族下沉 L0 独立模块，消两条跨层边（11.1）。
7. 残余 45 重复行同构消重（S1 笛卡尔积 / S2 同构副本，按既有泛型/表驱动范式）。
8. 契约瘦身：zero/single_impl trait 逐个核引用计数与 test 触达，零消费者按 Q5 退具体实现；`Property`/`Shrinkable` 为 audit 名提取别名误报，先校准采集口径再判。

**C. 微欠账（列质量轮，不阻塞）**

9. ~~`transport.rs:896–897` 连接错误吞没~~ **已闭环**：`:897` 生产段 `eprintln` 记 stderr；仓内无 tracing/log，不预埋日志抽象（消费点 1）。
10. `storage.rs:629` 跨平台 cfg 下 `path` unused 既有告警（`not(unix)` 分支不用参，Win 触发、unix 不触发，本机 build 无 warning）；前序所记「testkit 夹具 `mut server` 冗余」复核不成立——实测为 `loopback_pair()` 解构的 `mut server_stream`，均以 `&mut` 传入 `handle_stream`，mut 在用，非冗余。

**停机结论**：本机可落地的生产减负已收敛；A 类待外部触发，B/C 类留结构轮与质量轮。R82–R85 连续四轮无有效假设被推翻，按 §7 反空转停止磨轮，后续轮次须以上述前置解除或结构轮排期为起点。

## 12. R86 zero_impl 契约清单分类取证（2026-12-04）

### 12.1 采集机理

`audit.rs:246` `production_lines` 切出首个 `#[cfg(test)]`/`mod tests` 之前的生产段；`trait_impls` 只在生产段行收集（`:277`）。因此报告里的 `zero_impl` 实际口径是「**生产段零 impl**」，混合两类：生产定义 + test 段桩实现的契约轨，与全仓零 impl 的预留锚点。主分 L/D/R/Q 不受影响；zero_impl 仅作 A 维清单旁注，不参与 gate 退出码。

### 12.2 12 项逐个定性（p2-23 清单）

**A. test 段桩实现契约轨（10 项，生产定义、测试桩覆盖，非死契约）**

| trait | 定义锚点 | test 桩 impl |
|---|---|---|
| Backend | `tensor.rs:31` | `tensor.rs:151`（cfg(test):132 后） |
| KernelOp | `prof/operator.rs:322` | `tensor.rs:180` |
| Forward | `prof/module.rs:152` | `tensor.rs:196` |
| BackendTensorLike | `tensor.rs:16` | `tensor.rs:166` |
| TileLowering | `tile/dsl.rs:103` | `tile/dsl.rs:548`（cfg(test):242 后） |
| Loader | `weight/source.rs:58` | `source.rs:168`（cfg(test):122 后） |
| Reader | `weight/source.rs:52` | `source.rs:185` |
| CheckpointIo | `train/checkpoint.rs:39` | `checkpoint.rs:159`（cfg(test):45 后） |
| Property | `testkit/prop.rs:20` | `testkit/prop.rs:312` 起（cfg(test):240 后） |
| Shrinkable | `testkit/shrink.rs:14` | `testkit/prop.rs:246` |

**B. 全仓零 impl 预留前向契约（2 项，蓝图 N7 登记，合法保留）**

| trait | 定义锚点 | 登记/注释 |
|---|---|---|
| LayerCore | `nn/layer.rs:108` | doc:106–107「P2 预留轨，无内置实现、无生产调用方，v1 生产代码不得引用」 |
| TilePrimitiveKernel | `tile/primitives.rs:54` | `architecture-pattern-blueprint.md:19` N7 预留契约；仅 `tile/mod.rs:14` 再导出，无 bound/dyn/注册表引用 |

### 12.3 处置结论

- **删除候选：0**。A 类有 test 桩覆盖，B 类有蓝图 N7 显式登记；无「生产无 impl、test 无桩、无蓝图登记」的真死契约，Q5 不触发删除。
- **采集器改进提案（留 B8 结构轮，本轮不改冻结口径）**：impl 计数旁注 test 段桩数，把清单拆为 `prod_zero`（test 亦无桩）与 `test_stub_only`；或把字段名正名为 `prod_zero_impl` 以对齐口径。改动仅限 A 维旁注分类，不调 L/D/R/Q 阈值、不改既有字段数值。
- **边界**：`Property`/`Shrinkable` 非名提取误报（上轮 §11.3 存疑已澄清），二者为 testkit 框架真实 trait，impl 在 test 段。





