# round21 · 保真档案包与装配环序 M1→T2→M2→T1→M3 P0 测绘

> 取证时点 2026-12-04；本轮 **不改任何生产代码**（宪法 §6 P0 / §11）。所有结论带源码锚点；五数 (A,Q,R,D,L) 来自 `cargo run -p xtask -- audit --json`，落 `docs/audit/2026-12-04-p2-11.json`，非手填（F12）。
> 裁决顺序：功能正确 > 质量门禁 > 架构不变量 > 复用率 > 代码量。
> 环序（用户定死，不调换）：**M1 权重装载 → T2 KV 几何/栈型 → M2 runner/ctx 注入 → T1 词表段 → M3 serve 命令闭环**；T1、M3 必须等前段装配上下文成形后再动。

## 0. 基线五数（audit 直出）

| 维度 | 字段 | p2-11 现值 | 冻结基线 `2026-12-04.json` |
| --- | --- | ---: | ---: |
| M1 L | files / code | 154 / 36359 | 153 / 35651 |
| M2 D | clusters / duplicated_lines / pct | 2122 / 45 / 0.0012 | 2076 / 44 / 0.0012 |
| M3 R | shared_pub / total_impl / ratio | 555 / 1071 / 0.5182 | 549 / 1061 / 0.5174 |
| M4 A | cycles / cross_layer / pub_items | 0 / 2 / 1071 | 0 / 4 / 1061 |
| M5 Q | prod_unwrap_expect / panic / unsafe / error_enum | 48 / 6 / 60 / 1 | 57 / 6 / 60 / 1 |

- 跨层边（audit `A.cross_layer_edges`）：`profile→device`、`profile→train`（R55 在档待解，本轮不碰）。
- L 含并行在途增量（`src/reference.rs`、`src/registry.rs`、`src/test.rs`、`.cargo/device/registry.toml`、`src/cli/transport.rs`），非本轮 Δ；本轮零源码改动，ΔL=0。

## 1. 保真档案包四件现状（锚点到行）

| 件 | 在位事实 | 生产缺口 | 归属环 |
| --- | --- | --- | --- |
| **nn archive** | `.cargo/nn/nn.toml [model]` 栈超参：`d_model=8 / vocab=16 / layers=1 / intermediate=12 / d_state=4 / expand=1 / headdim=4 / ngroups=1 / rank=2 / rope_fraction=0.5`；`.cargo/nn/module.toml` 族登记；`MambaArch` 字段 `assembly.rs:177-190`；`load_shipped_model_arch()` `assembly.rs:325-332`；`stack_spec(arch)` 整树派生 `assembly.rs:413-438` | 无独立缺失；档案生成轨在位。手写 `[[layer]]` 条目轨为回退 | M1 输入 |
| **profile** | `.cargo/profile.toml`（precision/parallel/quant/train）；`.cargo/engine.toml` 引擎预算基线；`ProfileConfig::load_shipped()` `profile.rs:1008`；`EngineConfig` 经 `Engine::new(config,…)` `engine.rs:37` | 无 tokenizer 段、无 KV 头数/头维段；属 T1/T2 回填项，挂对应环 | M2 输入 |
| **tokenizer** | 契约层在位：`TokenizerConfig` `tokenizer.rs:23`、`from_table` `:34`、`build` `:44`（pieces 唯一 / 特殊 id 范围校验）；`LookupTokenizer` `:77`；`Tokenizer` trait `:13` | **无档案路径槽**：`ArchivePaths` `meta.rs:72-101` 无 tokenizer 键；无随仓词表 TOML；生产消费点计数 0，仅测试夹具硬编码 pieces（`engine.rs:372`、`transport.rs:1268`、`tokenizer.rs:153`） | T1（挂 M2） |
| **权重清单 / 袋** | `WeightBag` `weight/mod.rs:406`、`insert` `:442`、`names` `:581`；`ShardManifest`（名→分片路由）`weight/manifest.rs:34`、`route` `:94`、`verify_entries` `:103`；无损账本 sidecar `weight/ledger.rs`（名/dtype/形状/numel/字节对账）；装配回填 `resolve_params` `assembly.rs:102-117` + `check_param_shape` `:120` | **无"清单→袋"生产装配入口**；无随仓确定性袋；真实 checkpoint 文件 / 远程装载入口缺失（本机无模型权重包） | M1 起手 |

### 1.1 权重几何的唯一事实源（S3 双份事实规避，架构裁决）

参数名 / 形状 / dtype / 可训练标志全部由 `stack_spec` 按 `MambaArch` 超参派生：

- embedding：`[vocab, d_model]` 冻结 `embedding_spec` `assembly.rs:470-481`；
- unembed：`[d_model, vocab]` 无偏 `linear_spec` `:453-468`；
- rmsnorm：`[dim]` `:440-451`；mamba layer 子树 `:483-521`；SSM 段几何由 `ssm.rs` 形状对账（`B/C/Δ` `[head,rank,state]`、`mimo_x/z/o` `[head,rank,headdim]`）。

**裁决**：权重清单档案不得手抄形状 / dtype——那会与 `ParamSpec` 树形成双份事实（S3）。清单侧只登记可对账的装载事实：条目点分路径、分片路由、量化 codec；几何以 spec 树为准，装载时 `check_param_shape` fail-closed 对账。

## 2. 环序依赖与各环接缝

```
nn archive (超参) ──┐
                    ├─ M1 权重装载 ── T2 KV 几何/栈型 ── M2 runner/ctx 注入 ── T1 词表段 ── M3 serve
profile (画像) ────┘                                                       ▲            ▲
                                                                           └── 挂 M2 ──┘
```

### 2.1 M1 权重装载（本轮起手环，可独立连通）

在位接缝：
- 超参 → 树：`load_shipped_model_arch()` → `stack_spec(&arch)`（`assembly.rs:325/413`）。
- 树 → 参数表：`assemble_archive` / `assemble` 递归 `assemble_into`（`assembly.rs:77-99`），`resolve_params` 按点分路径 `{parent}.{layer}.{param}` 从袋取条目，形状对账（`:102-117`）。
- 袋结构：`WeightBag::new(format)` 空袋 + `insert`；条目名路由 `ShardManifest`；几何对账 `ledger`。

最小可闭环形态（不依赖 T1/M2/M3）：
1. 档案超参 → `stack_spec` 派生整树 `ParamSpec`；
2. 沿 spec 树枚举条目清单（路径 / 形状 / dtype 导出对账表，代码派生，非手抄）；
3. 参考轨确定性袋：生产 `reference_bag(archive)`（`assembly.rs:60`）按 spec 形状物化全 1.0 张量入袋；model 测试已复用同一入口（6075e7f 收敛）。
4. `assemble` 回填 + `check_param_shape` 全绿，证明档案→树→袋→装配连通。

留后续真实后端轮（本轮不预埋）：真实 checkpoint 数值装载、文件 / Range 远程装载入口、量化 codec 条目还原、初始化分布语义。占位袋只够装配连通性对拍，不够数值对拍。

### 2.2 T2 KV 几何 / 栈型（已判定：MIMO 不走 PagedKv 张量缓存）

在位接缝：`Engine::with_default_kv(config, model, tokenizer, kv_dtype, num_kv_heads, head_dim, num_layers, kv_dtype)` `engine.rs:61-69`；`estimate_blocks` / `kv_config` `:70-98`；`PagedKvManager` `engine/paged_kv.rs`。

**判定结论（H4 证实，取证锚点）**：
- 前向回路 `step()` 仅 `model.forward(&ids, vocab)`（`engine.rs:166`），**KV 块表未传入模型/层**；无 K/V 张量读写路径。
- `PagedKvManager` 内部字段仅 `free` 空闲块队列 / `refcount` 引用计数 / `entries` 请求块表（`paged_kv.rs:46-54`），**无 KV 张量存储字段**。
- KV 实际职责 = 并发块配额准入：`alloc/free` 记账（`engine.rs:193/202`），调度器 `available() > 0` 准入（`scheduler.rs:142`）；`num_kv_heads/head_dim/num_layers` 仅参与 `block_bytes()` 单块字节估算（`paged_kv.rs:25-35`），为未来 Transformer 栈扩展槽。
- SSM 状态循环在 mixer 内部（`[head,rank,state]` 几何，`ssm.rs:78-79`），不进 PagedKv。

**裁决**：本 Mamba-3 MIMO 栈不回填 Transformer 式 `num_kv_heads/head_dim` 到 profile/engine 档案（F8 零消费者配置）；块表配额职责保留。后续若接 Transformer 栈，再按其超参填头几何；栈型与"不持有 KV 张量缓存"的边界注释留装配上下文成形后补（M2 轮）。

### 2.3 M2 runner/ctx 注入（P0 测绘：接缝在位，编排消费点被 M3 阻塞）

在位件与消费点计数（生产 = 非测试；audit 口径逐条核锚点）：

| 接缝 | 锚点 | 生产消费点 | 测试消费点 |
| --- | --- | --- | --- |
| `Dispatcher::from_profile` | `registry.rs:97` | 0（经 assemble_dispatcher，亦测试） | `registry.rs:690` |
| `assemble_dispatcher(profile)` | `pipeline.rs:82` | 0 | `driver.rs:2069/2400/2613/3111/3625/3952`（六处均在 testmod 内）、`test.rs:229/318`、`pipeline.rs:251` |
| `Context::from_profile` | `context.rs:36` | 0 | `pipeline.rs:252`、`context.rs:102/113` |
| `Model::from_archive` | `model.rs:66` | 0（`host_reference_archive:96` 内部喂桩，该便利构造生产亦 0 消费） | `model.rs:241/255` |
| `from_shipped_archive` | `model.rs:104` | 0 | `model.rs:288` |

现状桩轨：`from_shipped_archive` 两轨（arch 轨 `host_reference:110` / archive 轨 `host_reference_archive:114`）内部固定 CPU 桩 runner/ctx，未走注入接缝；`host_reference/host_reference_archive/cpu_reference` 生产外部无调用。

**环依赖裁决**：
- 顶层编排 `ProfileConfig → runner(assemble_dispatcher) + ctx(Context::from_profile) → Model::from_archive` 落 L2（engine/pipeline；依赖方向 L2→L0 profile、L2→L1 nn/weight 合法，层表 `audit.rs:18-21`）。
- 生产 CLI `serve` `app.rs:211` 当前直返 `NotImplemented("model/tokenizer archive assembly pending wiring")` `:223`，未构造 Engine/Service；`transport.rs` `FixedModel` 全在 `#[cfg(test)] mod` `:992`。编排函数唯一生产消费点要等 M3 serve 接真实 Model 才成立。
- 按 F8/C4：M2 不预埋零消费者顶层编排；`from_shipped_archive` 生产消费点 0，桩轨收口暂不动（改动无真实收益）。**M2 编排与 M3 serve 接线互为前提，须同一小步闭环落地**：L2 编排函数 + CLI serve 首个生产消费点接线 `EngineService::new(engine)`，strangler 内联替换，不并行双轨（C6）。
- T1 `reconcile_vocab` 随该编排上下文同时持 `arch.vocab` 与 tokenizer 后接线。

本轮可独立落地的新增抽象：无（接缝件在位，等待消费点成形）。

#### 2.3.1 实现落点裁决（R65 方案冻结，待并行在途收口后落地）

**在位接缝（无需新造结构，逐条核过签名）**：

| 职责 | 在位件 | 锚点 |
| --- | --- | --- |
| 画像 → 调度器 | `assemble_dispatcher(&profile)` | `pipeline.rs:82` |
| 画像 → 上下文 | `Context::from_profile(&profile)` | `context.rs:36` |
| 档案超参 | `load_shipped_model_arch() -> Result<Option<MambaArch>>` | `assembly.rs:351` |
| 超参 → 蓝图树 | `stack_spec(&arch) -> LayerSpec` | `assembly.rs:439` |
| 档案蓝图 | `NnArchive::load()` | `assembly.rs:37` |
| 参考袋 | `reference_bag(&archive) -> Result<WeightBag>` | `assembly.rs:60` |
| spec 树装配 | `assemble(&registry, &spec, &bag)` | `assembly.rs:24` |
| 档案装配 | `assemble_archive(&mut registry, &archive, &bag)` | `assembly.rs:37` |
| 注入构造 | `AssembledModel::new(root, runner, ctx)` | `model.rs:44` |
| 档案注入接缝 | `Model::from_archive(archive, bag, runner, ctx)` | `model.rs:66` |
| 分词器装载 | `TokenizerConfig::load_shipped()` | `tokenizer.rs:44` |
| 词表对账 | `reconcile_vocab(model_vocab)` | `tokenizer.rs:62` |
| 分词器装箱 | `TokenizerConfig::build() -> LookupTokenizer` | `tokenizer.rs:78` |
| 引擎装配 | `Engine::new(config, kv, model, tokenizer)` | `engine.rs:37` |
| 服务适配 | `EngineService::new(engine)` | `transport.rs:761` |
| 服务绑定 | `TcpServer::bind(config, service)` | `transport.rs:839` |

**分层裁决（C2 依赖方向）**：
- 装配门面落 **L2 `engine` 层**，签名草案 `pub fn assemble_engine(profile: &ProfileConfig) -> Result<Engine>`；内部串 runner/ctx/档案/参考袋/Model/Tokenizer/KV 块表。
- L2 **不依赖** L3 `ServeConfig`/`TcpServer`（依赖方向 L3→L2，禁反向）；`ServeConfig` 装载、`EngineService::new`、`TcpServer::bind`、`serve()` 全留 L3 `serve` 处理器。
- `app.rs` 注释约束：检视处理器只取值/渲染，不做档案装载与设备装配；门面在 L2，L3 仅调用。

**装配伪码（门面内，两轨对齐 `from_shipped_archive:104-117`）**：
1. `runner = assemble_dispatcher(profile)`；`ctx = Context::from_profile(profile)`。
2. arch 轨（`load_shipped_model_arch() == Some(arch)`）：`spec = stack_spec(&arch)`；`archive = NnArchive{layers: vec![spec.clone()], families: []}`；`bag = reference_bag(&archive)?`；`root = assemble(&builtin_registry(), &spec, &bag)?`；`model = AssembledModel::new(root, runner, ctx)`；`vocab = arch.vocab`。
3. archive 轨（None）：`archive = NnArchive::load()?`；`bag = reference_bag(&archive)?`；`model = AssembledModel::from_archive(&archive, &bag, runner, ctx)?`；`vocab` 取档案顶层词表口径。
4. `tok_cfg = TokenizerConfig::load_shipped()?`；`tok_cfg.reconcile_vocab(vocab)?`；`tok = tok_cfg.build()?`。
5. KV 块表按 T2 结论仅配额：`PagedKvManager` 块数由 `profile.engine` 预算推导，heads/dim 占位不回填几何语义。
6. `Engine::new(profile.engine.clone(), kv, Box::new(model), Box::new(tok))`。

**C4/Q3 处置**：门面当前生产消费点 = `serve` 单点（类比既有 `from_shipped_archive` 单点档案门面）；作为 L2 命令边界装配门面，不抽 trait/泛型复用层。新增 pub 门面须补 doc + ≥1 lib 装配连通测试（Q3）。

**体量预算（能力轮，C5 ≤50 行/项）**：门面 ~35 行；`serve` L3 接线 ~10 行；连通测试 ~20 行。拆两轮：R66 落 L2 门面 + lib 连通测试；R67 接 L3 serve（`cmd.rs:105` `needs_profile: true` + `TcpServer` 绑定）。

**前置与风险**：
- 参考袋全 1.0：装配形状对账有既有测试背书，前向数值正确性不保证（真实 checkpoint 装载归后续后端轮）。
- 参考轨算子对 MIMO 前向的覆盖度未验证；缺算子时 step 派发回退错误，留后端轮补齐，不在本轮硬塞。
- 并行在途 `registry/reference/driver/profile/operators.toml` 收口前不叠源码，避免窗口被 reset 冲掉。


### 2.4 T1 词表段（挂 M2，本轮不动代码）

既有 R39-P0 证伪结论（residual-debt §5.4 :123）：仅契约层独立在位；读取接缝级联缺失——`ProfileConfig` 无 tokenizer 字段、`PROFILE_ROOT_KEYS` 无 `tokenizer` 段、`apply_profile_layer` 无 tokenizer 分支；`tokenizer.vocab_size` 与 `arch.vocab` 跨配置对账需同时持有两者的装配上下文，该上下文要到 M2 成形才存在。现写词表 TOML 或预埋配置字段均违 §4-C / F8。本轮维持不动。

### 2.5 M3 serve 命令闭环（挂 M2 + T1，本轮不动代码）

在位桩：`TcpServer::bind/accept/handle_stream/handle_http`、`EngineService::new(engine)` 适配层（`cli/transport.rs:756-761`）；R32/R33/R51/R52 协议回路已闭环；R53 accept 并发派发方案在档（thread-per-connection + `Arc<Mutex<dyn InferenceService>>` 串行化，不引 tokio / 不自研池）。`serve` 命令位 `app.rs:211` 在位但直返 `NotImplemented` `:223`，未构造 Engine/Service。R67 接线边界：`cmd.rs:105` `needs_profile: true` → L3 `serve` 调 L2 `assemble_engine(profile)` 拿 `Engine` → `EngineService::new` → `TcpServer::bind(serve_config, service)` → `serve()`；Engine 装配不进 L3。

### 2.6 R68 装配闭环落地状态（2026-12-04，提交 f2e9676 / 82c8562）

- **L2 门面**：`Engine::assemble_engine(profile: &ProfileConfig)`（`engine.rs:98`）。画像 → `assemble_dispatcher(profile)` 调度器 + `Context::from_profile(profile)` 上下文；arch 超参 `load_shipped_model_arch` → `stack_spec` → `reference_bag` → `assemble` 装箱；`AssembledModel::new(root, runner, ctx)` 注入；`TokenizerConfig::load_shipped` → `reconcile_vocab(arch.vocab)` → `build`；KV 头数 / 头维占位 1、层数取 `arch.layers`、dtype F32（T2 占位口径，本 MIMO 栈不持 Transformer 式 KV 张量缓存）。
- **L3 接线**：`cmd.rs` serve `needs_profile: true`；`app::serve` 取 `ctx.profile()` → 门面装配 → `EngineService::new` → `TcpServer::bind` → `serve()`。分层不变：Engine 装配不进 L3，ServeConfig 装载 / 绑定留 L3。
- **对拍**：lib `engine_assemble_engine_wires_reference_stack`（submit → step 单步回路）；bin `serve_shipped_engine_responds_over_frame`（前缀帧 loopback 往返，token 数 ≤ max_new_tokens 且均落词表内）。门禁 lib 1137 / bin 105 / testkit 172 全绿，clippy lib/bin 0，fmt 净；audit p2-18 A 环 0、跨层 2（既有 profile→device/train）。
- **遗留（后端轮 / P2）**：
  1. archive 手写 `[[layer]]` 轨无独立 vocab 字段（vocab 嵌 embedding spec）；该轨词表反解对账口径待启用后补，门面当前覆盖档案生成轨，`[model]` 段缺失分支明确报 `InvalidState`，不静默跳过对账。
  2. 门面 arch 轨与 `from_shipped_archive` arch 轨 S2 同构（runner/ctx 来源不同：profile 注入 vs CPU 参考桩）；共享件待第二消费点稳定后按 C4 评估，本轮不抽。
  3. 参考袋全 1.0 仅连通性对拍；真实 checkpoint 文件 / Range 远程装载、后端内核真机发射归后端轮。
  4. transport 测试夹具 8 处既有冗余 `mut server`（调用均 `&self`），存量夹具债，非本轮生产段。

## 3. P0 五件套

### 3.1 重复清单（S1–S4 分类，带锚点）

| S 类 | 位置 | 事实 | 处置方向 |
| --- | --- | --- | --- |
| S3 双份事实 | 权重几何：spec 树 vs 未来清单手抄 | 形状/dtype/可训练由 `stack_spec` 派生 | 清单只登记路径/分片/codec，几何 spec 单源；不手抄 |
| S2 同构副本 | 测试填袋递归：`fill_spec_bag` `model.rs:189`；`assembly.rs:811/848/1177` 多条填袋装配用例 | 同一"按 spec 递归入袋"流程，载体为测试夹具 | 生产确定性袋若落地，再判是否抽共享递归（U1）；消费点 <2 不抽（C4） |
| S4 转发层 | `from_shipped_archive` 内部包 `host_reference` 固定桩 | 与 `from_archive` 注入接缝双轨 | M2 轮收口：生产走注入接缝后，桩轨退回测试用途 |
| S1 笛卡尔积 | 不新增；dtype×op/backend×capability 既有表驱动族不在本轮改动面 | — | 维持 |

### 3.2 复用候选（实现数 · 消费点 · 预计 ΔR）

| 候选 | 实现数 | 当前消费点 | 预估 ΔR | 准入裁决 |
| --- | --- | --- | --- | --- |
| spec 树递归枚举条目清单 | 1 | 测试填袋 1 | 待生产袋落地后计 | 消费点 <2，不抽（C4）；M1 实现轮再核 |
| 确定性占位袋填充 | 1 | 测试 `fill_spec_bag` 1 | 同上 | 同上；禁止宏折叠（F3 非法形态） |
| 档案路径槽（ArchivePaths） | 14 槽在位 | 各档案装载 1 消费点/槽 | — | tokenizer 槽随 T1 轮加，本轮不加（F8） |

### 3.3 架构问题

- 环数 0（audit `A.cycles=0`）；跨层边 2 条 profile→device / profile→train，R55 分轮方案在档。
- 装配双轨：`host_reference` 桩轨 vs `from_archive` 注入轨，生产轨未接（§2.3）。
- 端口 trait 审计：`Tokenizer/Model/InferenceService` 列 single_impl（audit `A.traits.single_impl`），均为边界端口实现，非伪抽象，保留（不判 S4 删除）。

### 3.4 质量欠账（audit `Q`）

- 生产段 unwrap/expect 48、panic 6、unsafe 60、Error 出口 1（已收敛到单枚举）。
- 测试内 `bag.insert(...).expect("bag insert")`、`host_reference_archive` expect 属测试段，不计生产 Q1。
- 本轮无新增生产代码，Q 不预期变动。

### 3.5 假设清单（可证伪，M1 实现轮逐条验）

- **H1**：第一份保真包的权重条目清单可完全由 `stack_spec(arch)` 派生，无需手写形状；若派生树缺任一条目形状 → 假设错，回退补手写清单并记 S3 例外。
- **H2**：参考轨确定性袋可复用测试同构递归生成，`check_param_shape` 全绿；若生产袋需要初始化分布 / 归一化语义 → 占位袋仅够连通性对拍，数值对拍留真实权重轮。
- **H3**：M1 可在不接 T1/M2/M3 下独立闭环"档案超参 → 树 → 清单 → 袋 → 装配"对拍；Engine 单步回路仍待 M2/T1。
- **H4（T2 前置）**：Mamba MIMO 栈不依赖 Transformer 式 PagedKv；若前向回路实测需要 KV cache 状态留存 → 栈型判定推翻，T2 回填 heads/dim。

## 4. 隔离清单（本轮 diff 不触及）

| 发现 | 位置 | 为何不属本轮 | 优先级 | 批准 |
| --- | --- | --- | --- | --- |
| 量化 gemv 参考档断点 | `src/reference.rs`（E0432 `RefQuantGemv` 未定义） | 并行在途能力线，隔离不碰 | P0 并行 | 待并行会话 |
| 服务装配在途 | `src/cli/transport.rs`、`.cargo/serve.toml` | M3 环，挂 M2/T1 | P1 | 后续装配轮 |
| registry/test/device 档案在途 | `src/registry.rs`、`src/test.rs`、`.cargo/device/registry.toml` | 并行在途，归属待核对 | P1 | 待并行会话 |
| profile 跨层边 #2/#3 | profile→device, profile→train | R55 分轮方案，非本轮 | P2 | 后续轮 |
| tokenizer 档案槽与读取接缝 | `meta.rs`/`profile.rs`/`tokenizer.rs` | T1 挂 M2，前置上下文不存在 | P2 | T1 轮 |

本轮仅允许写：本测绘档 + p2-11 audit 快照；台账 / 轮次表在 M1 实现轮有可执行改动后再记账。

## 5. 红队三问（本轮最可能错的三处）

1. **"权重清单可纯代码派生"是否过度乐观？** 反驳证据：`ssm.rs` 几何对账已覆盖 B/C/Δ/mimo 段形状；`stack_spec` 全树参数规格在位，测试 `stack_spec_assembles_full_tree_from_weight_bag` `assembly.rs:811` 已按派生树填袋装配成功。残余风险：量化条目 codec 与分片路由不在 spec 树，需清单登记——已在 §1.1 边界划清。
2. **"M1 可独立闭环"是否暗藏对 T2/M2 的隐式依赖？** 反驳证据：`assemble` 回填只依赖 spec + bag，不触达 runner/ctx/KV/tokenizer；`assemble_into` `assembly.rs:90-98` 入参仅 registry/archive/bag/path。Engine 单步前向才需 M2/T1，本轮只到装配装箱。
3. **占位袋是否被误当成数值保真权重包？** 反驳证据：§2.1 已明确占位袋仅连通性对拍，数值对拍留真实 checkpoint 轮；`ledger` 对账的是几何事实，不记逐位哈希（`weight/ledger.rs:1-7`）。

三条均有反驳证据；若 M1 实现轮 H1/H2 证伪，按 §6 反思记偏差与 S 类归属。

## 6. 失败模式自检（§9）

1. 抽象膨胀：本轮零 trait 新增，R 不预期上升 —— 未命中。
2. 假复用：共享递归消费点 =1，已标不抽 —— 未命中。
3. 宏折叠：无宏引入 —— 未命中。
4. 双份事实：已裁决几何 spec 单源 —— 未命中，实现轮须守住。
5. 顺手扩张：隔离清单 §4 列明 —— 未命中。
6. 指标漂移：口径同冻结基线，audit 同命令 —— 未命中。
7. 能力缩水：本轮不改能力条目 / 用例 —— 未命中。

## 7. 后续轮次与停机条件

- **R59（M1 实现轮，下一轮）**：spec 树 → 条目清单导出 → 参考轨确定性袋 → assemble 连通对拍；先验 H1/H2/H3。新增能力代码 ≤50 行/项（C5），复用递归须消费点 ≥2（C4）。
- T2 轮：栈型判定（H4）→ 按需旁路或回填 KV 几何。
- M2 轮：profile → Dispatcher/Context → `from_archive` 顶层装配函数；收口桩轨。
- T1 轮：M2 上下文成形后加 tokenizer 档案槽 + 读取接缝 + `arch.vocab` 对账。
- M3 轮：serve 命令分派 + accept 并发派发（R53 方案）同批落地。

停机判定（§7）：以 audit 五数为准；本轮 P0 无 Δ。连续 2 轮 ΔL/L<2%、R 不再升、D 命中 0、A 无环无跨层、Q 全绿、新增后端/dtype/算子 ≤50 行不改 match、无待删旧路径，方收敛。
