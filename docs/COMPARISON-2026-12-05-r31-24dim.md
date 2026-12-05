# r31 主仓 / Burn 24 维源码级深度对比报告

- 生成时间：2026-12-05（Asia/Shanghai）
- 主仓：`/Users/fei/Documents/llm`，HEAD `f78cfd3f20413e27238c3ff928ed62091b0e0d8b`（2026-12-05T17:53:20+08:00，`R117 服务超时（读写 + 请求级 504）+ 连接背压 503 + 128 请求压测门禁`）。
- Burn：`/Users/fei/code/burn`，HEAD `c81a9042b984028a91e8a6befc772a1ef1bc1875`（2026-11-22T13:06:56-05:00），dirty 0。
- 工作树在途：5 个已跟踪文件有改动（`src/engine/model.rs`、`src/reference.rs`、`src/storage.rs`、`src/test.rs`、`src/train/autodiff.rs`），其中 `reference.rs` / `storage.rs` 是**语义改动**——把 `le_fast::decode_block` 的 `set_len` 手写不变量改为零值填充 + `copy_from_slice`、删除 `as_bytes` 裸指针转换、mmap 地址改 `usize` 持有，属继续压 unsafe 的在途轮；其余为 rustfmt 排版。
- 取证方式：门禁、audit、压测**直接在主仓工作树执行**（独立 `CARGO_TARGET_DIR=/tmp/r31-main-target`），不建 worktree 副本。真机数据引用仓内台账，绑定其记录快照。
- 评分口径：每维 0–10，加权总分 `Σ(权重×分)`，满分 1000；定义 ≠ 装配 ≠ 选中 ≠ 发射 ≠ 外部闭环，unknown 不加分。

## 1. 第一屏结论

### 1.1 证据矩阵

| 点名阶段 | literal locator | observed branch / callee | claim scope | status |
|---|---|---|---|---|
| 主仓默认门禁 | `/tmp/r31-main-check.log`、`-fmt`、`-clippy`、`-test` | 四项退出 0；lib **1174 / 0 failed / 21 ignored**，bin **121 / 0**，合计 1295 | 本轮实测 | confirmed |
| 主仓后端门禁 | `/tmp/r31-main-backends.log` | `backends-all` **101**：1247 passed / **2 failed** / 21 ignored | `cuda_mmq_resident_parity` / `musa_mmq_resident_parity` 仍在 `driver.rs:4298` panic | confirmed（失败） |
| **r30 P0 未修复** | `src/device/driver.rs:4295-4298` `.expect("quant bind").expect("llm_mmq_idx resident path")` | `bind` 桥缺 `mmq_idx` 时按契约返 `Ok(None)`（`:2317` 口径不变），用例仍无 None 守卫 | 上轮点名的一行修复未落地，门禁赤字延续 | confirmed |
| 真实 checkpoint 四源门禁 | `src/engine/engine.rs:549` `engine_real_checkpoint_all_sources_end_to_end`；本轮 test 日志该行 `ok` | 确定性非常量 L2m checkpoint 落盘 → file / shard(weight_map 双分片) / remote(loopback Range) / remote_shards 四源读回 → 逐条目字节对账 + 前向 logits 与 CPU 参考轨逐元素相等；先断言 `want != placeholder` 保证判别力 | **装载→前向闭环已用真实文件证明**，非占位袋 | confirmed（本轮执行） |
| 权重来源实证 | `engine.rs:25` `WeightProvenance` 五档、`:105` `weight_provenance()`、`:197` `load_bag` 返回二元组；`transport.rs` `/health` 回报 | `/health` 由静态 `{"status":"ok"}` 变为带 `weights` 字段；无来源显式标 `reference` | 不再静默冒充已装载 | confirmed |
| 远程惰性袋物化 | `src/weight/mod.rs:584` `materialize_all()` | 逐条目触发惰性读入 + 决算适配算子后回写主机存储；非连续惰性视图显式报错 | 修掉远程袋装配后前向报 `foreign storage` 的真实缺口 | confirmed |
| 服务超时 / 背压 | `transport.rs:558-562` 三键、`:611` 白名单、`:897` `InvokeError`、`:962` `reject_overloaded` | 读写 socket 超时 + 请求级后台线程限时等待 → 504；超限连接 → 503 + `retry-after: 1` | 空转连接不再永久占槽；过载不再静默丢弃 | confirmed |
| **服务压测（本轮实测）** | `cargo test --bin llm http_stress_latency_budget -- --nocapture` | `[serve-stress] requests=128 threads=8 p50_us=669 p99_us=4695 max_us=4700`，全 200，p99 < 1s 预算达成 | 本机真实引擎 + 互斥服务端口的本轮观测 | confirmed（本轮实测） |
| FFI 面收敛 | `driver.rs:43` `abi!`、`:55` `ffi!`、`:1115` `bridge_symbols!`（req/opt 登记表） | C ABI 类型只在 `abi!` 出现一次；所有桥/系统库调用只经 `ffi!`；符号只经 `native::symbol` | 调用点不再新写 unsafe 块 | confirmed |
| unsafe 存量 | 本轮 grep + `audit --json` | 全仓 `unsafe` 词频 **49**（r30 115）、`unsafe fn/impl/{` **18**（r30 59）、`driver.rs` 词频 **5**（r30 70）；audit `Q.prod_unsafe` **14** | 原生风险面收敛到单一网关 | confirmed |
| Burn 门禁 | `/tmp/r31-burn-check.log`、`-fmt`、`-clippy`、`-test`、`-exclude` | check 0、fmt 0；clippy 101；远程 7 passed / 7 refused；exclude **738 / 2 failed / 2 ignored** | 连续四轮完全一致 | confirmed |

### 1.2 r31 总分

| 仓库 | 加权总分 / 1000 | 10 分制 | 裁决 |
|---|---:|---:|---|
| **主仓** | **791** | **7.91** | 真实 checkpoint 四源端到端、权重来源实证、服务超时/背压/压测、FFI 单网关与 unsafe 断崖式收敛四项同时闭合；唯一门禁赤字仍是两条 mmq 常驻用例缺跳过守卫。 |
| Burn | 749 | **7.49** | 体系与训练生态仍最厚；clippy、远程 codegen、两条 WGSL autodiff cast 失败连续四轮原样复现。 |

主仓领先扩大到 **+42 分**。

### 1.3 趋势

| 轮次 | 主仓 | 10 分制 | 关键变化 |
|---|---:|---:|---|
| r27 | 652 | 6.52 | 默认门禁清零 |
| r28 | 706 | 7.06 | backends-all 清零、进程内多卡、量化参考闭环 |
| r29 | 711 | 7.11 | 常驻 W-1→W-4、缓冲池 |
| r30 | 758 | 7.58 | 厂商 mmq 真机 Matched、OpenAI 路由、KV 几何回填 |
| **r31** | **791** | **7.91** | 真实 checkpoint 四源门禁、权重实证、服务超时/背压/128 请求压测、unsafe 79→18 |

## 2. 代码量统计（r31 重扫）

### 2.1 总览

| 对象 | `.rs` | Rust 物理总行 | Cargo manifest | 非 Cargo TOML | Markdown | `unsafe` 词频 | `unsafe fn/impl/{` | rstest 入口 | 运行时依赖 | optional |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 主仓 | 168 | **81,144** | 5 | 39 | 105 | **49** | **18** | 1,592 | 15 | 6 |
| Burn | 1,989 | **490,469** | 66 | 14 | 135 | 270 | — | 0 | 460 | 134 |

unsafe 分布（词频）：`xtask/src/audit.rs` 24（审计器文本扫描用，非生产内存操作）、`src/storage.rs` 7、`src/device/driver.rs` **5**、`src/alloc/measure.rs` 4、`src/std/cache.rs` 1。**`src/reference.rs` 已归零**。

### 2.2 生产 / 测试行拆分（本轮 `cargo run -q -p xtask -- audit --json`）

| 指标 | 值 |
|---|---:|
| `L.files` | 157 |
| **`L.code`（生产 ncloc）** | **40,828** |
| **`L.test`（测试 ncloc）** | **25,693** |
| 生产 + 测试 ncloc | **66,521** |
| `L.blanks` / `L.comments` | 4,515 / 6,281 |
| 分层 -1/0/1/2/3 | 8,553 / 10,895 / 12,538 / 6,052 / 2,790 |

> `L.code` 只统计生产行，`L.test` 单列，不做相减推算。台账 D211 在 HEAD 上记 40,851；本轮工作树因在途 unsafe 收敛为 40,828（−23），差额即在途改动。

### 2.3 质量指标

| 指标 | r30 | **r31** | 判读 |
|---|---:|---:|---|
| `Q.prod_unsafe` | 79 | **14** | FFI 单网关 + 在途存储收敛，降幅 82% |
| `Q.untested_pub` | 312 | **295** | 新门禁补测 17 项 |
| `Q.undocumented_pub` | 359 | **353** | — |
| `Q.dead_pub` | 13 | 13 | 持平 |
| `Q.prod_unwrap_expect` / `prod_panic` | 90 / 6 | 90 / 6 | 持平 |
| 字面重复行 / 占比 | 47 / 0.12% | 47 / **0.12%** | 已在采集下限 |
| 结构同构簇 / 可消行 | 49 / 119 | 49 / 119 | 持平 |
| 复用率 R | 0.5262 | 0.5247 | — |
| R_q 消费点 | 968 项 / 34.46% | **971 项 / 34.35%** | — |
| 架构环 / 跨层 / 字符串分派 | 0 / 2 / 7 | **0 / 2 / 7** | 无循环依赖 |

### 2.4 r30→r31 增量

3 个提交、11 文件 +983 / −449：

- `c455d64` R115：FFI 面收敛为 `abi!` / `bridge_symbols!` 声明表 + `ffi!` 单网关。
- `c5a89b6` R116：`engine.rs` +260 行（四源门禁 + provenance）、`weight/mod.rs` +30（`materialize_all`）、`transport.rs` +18（/health 实证）、`format/mod.rs` +13（回环服务器 accept 复用）。
- `f78cfd3` R117：`transport.rs` +326 行（三超时键 + `InvokeError` + 背压 + 5 个新门禁）、`.cargo/serve.toml` +6。

## 3. 门禁结果

### 3.1 主仓

| 门禁 | 退出码 | 计数 |
|---|---:|---|
| check | 0 | — |
| fmt | 0 | — |
| clippy `-D warnings` | 0 | — |
| 默认 test | 0 | lib **1174 / 0 / 21 ignored** + bin **121 / 0** = 1295 |
| **backends-all** | **101** | **1247 / 2 failed / 21 ignored** |
| testkit | 0 | 173 / 0 / 22 ignored |
| xtask | 0 | 76 / 0 |

本轮日志逐条确认通过的新门禁：

```
engine::engine::tests::engine_real_checkpoint_all_sources_end_to_end ... ok
engine::engine::tests::engine_placeholder_bag_is_explicitly_labelled ... ok
cli::transport::tests::serve_timeout_keys_parse_and_zero_disables ... ok
cli::transport::tests::serve_read_timeout_closes_idle_connection ... ok
cli::transport::tests::http_request_timeout_returns_504 ... ok
cli::transport::tests::connection_limit_backpressure_returns_503 ... ok
cli::transport::tests::http_stress_latency_budget ... ok
```

**唯一失败项**（与 r30 同因，未修复）：

```
device::driver::cuda::tests::cuda_mmq_resident_parity
device::driver::musa::tests::musa_mmq_resident_parity
panicked at src/device/driver.rs:4298:18: llm_mmq_idx resident path
```

`VendorKernel::bind` 在桥缺 `llm_mmq_idx` 时返回 `Ok(None)` 是**契约行为**；同族 `resident_parity_core` 用 `let Some(bound) = … else { 跳过 }` 正确处理，`mmq_resident_parity` 仍直接 `.expect(...)`。本机无 CUDA/MUSA 桥必然触发；真机有该符号时通过（台账 D209/D211 电池 18/18）。**一行守卫即可修复，已连续两轮点名。**

### 3.2 Burn

| 门禁 | 退出码 | 计数 / 失败 |
|---|---:|---|
| check | 0 | — |
| fmt | 0 | — |
| clippy `-D warnings` | **101** | pytorch-tests redundant field names 等 |
| 全工作区 test | **101** | 远程 codegen 7 passed / **7 failed**（connection refused） |
| `--workspace --exclude burn` | **101** | **738 / 2 failed / 2 ignored**（两条 autodiff cast 梯度流） |

## 4. 固定 24 维评分矩阵

| # | 维度 | 权重 | 主仓 | 加权 | Burn | 加权 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 张量类型 | 3 | 7 | 21 | 9 | 27 |
| 2 | 后端广度 | 7 | 8 | 56 | 8 | 56 |
| 3 | 执行成熟度 | 12 | **9** ↑ | 108 | 8 | 96 |
| 4 | 算子覆盖 | 6 | 8 | 48 | 8 | 48 |
| 5 | NN 层 | 4 | 7 | 28 | 9 | 36 |
| 6 | 自动微分 | 2 | 6 | 12 | 9 | 18 |
| 7 | 优化器 | 2 | 6 | 12 | 8 | 16 |
| 8 | 调度训练 | 2 | 6 | 12 | 8 | 16 |
| 9 | 损失 | 2 | 7 | 14 | 8 | 16 |
| 10 | 指标 | 1 | 3 | 3 | 9 | 9 |
| 11 | 数据集 | 1 | 5 | 5 | 8 | 8 |
| 12 | 序列化 | 3 | **9** ↑ | 27 | 9 | 27 |
| 13 | 推理服务 | 14 | **9** ↑ | 126 | 5 | 70 |
| 14 | 分布式 | 3 | 7 | 21 | 8 | 24 |
| 15 | 量化精度 | 9 | 9 | 81 | 7 | 63 |
| 16 | 随机数 | 3 | 5 | 15 | 8 | 24 |
| 17 | 内核 DSL | 4 | 4 | 16 | 8 | 32 |
| 18 | 架构 | 4 | 9 | 36 | 9 | 36 |
| 19 | 测试门禁 | 3 | 7 | 21 | 6 | 18 |
| 20 | 生态文档 | 2 | 9 | 18 | 8 | 16 |
| 21 | unsafe / 原生内存风险 | 4 | **10** ↑ | 40 | 8 | 32 |
| 22 | 依赖 | 4 | 8 | 32 | 6 | 24 |
| 23 | 图 IR/形状 | 3 | 7 | 21 | 9 | 27 |
| 24 | 自研测试框架 | 2 | 9 | 18 | 5 | 10 |
|  | **合计** | **100** |  | **791** |  | **749** |

### 4.1 逐条升降理由

| 维度 | 变化 | 依据 | 未给更高分的原因 |
|---|---|---|---|
| 执行成熟度 | 8→9（+12） | 四源真实 checkpoint 端到端门禁本轮执行通过，且先证明 logits ≠ 占位袋（有判别力）；`WeightProvenance` 五档 + `/health` 实证；`materialize_all` 修掉远程惰性袋前向缺口 | checkpoint 是**仓内生成的确定性权重**，不是公开预训练模型；无 perplexity / 生成质量等语义评估；分词器仍查表实现 |
| 序列化 | 8→9（+3） | L2m 写器落盘 → 四源读回逐条目字节对账；HF 式 `weight_map` 双分片；远程 Range 与分片区间拼接；回环服务器改 accept 复用支持多次装载 | 未见 SafeTensors/GGUF 真实第三方文件的同口径端到端门禁 |
| 推理服务 | 8→9（+14） | 三超时键入档案白名单（0 关闭）、请求级 504、背压 503 + `retry-after`、128 请求压测门禁；本轮实测 p50=669 µs / p99=4695 µs 全 200；Windows RST 关闭序列缺陷已修（`shutdown(Write)` + 有界排空） | **async 化明确不在本轮**；仍是线程 + 阻塞 IO；无真实外部 OpenAI SDK 互操作测试与长稳压测 |
| unsafe | 9→10（+4） | `abi!` 集中 C ABI 类型、`bridge_symbols!` req/opt 登记、`ffi!` 唯一调用网关、`native::symbol` 唯一解引用；`Send/Sync` 改编译器推导；`HostElem` 在类型层绑定元素类型与 dtype；audit `prod_unsafe` 79→14，driver 词频 70→5，reference.rs 归零 | 已是 FFI 场景下的结构性下限；剩余集中在桥网关与 mmap，均有显式契约与单一出口 |
| 测试门禁 | 7（持平） | 默认 / testkit / xtask 全绿，bin 116→121 | backends-all 两条 mmq 用例守卫缺陷未修，退出 101 |

其余 15 维本轮未发现足以改分的新事实，按 r30 原分保持。

## 5. 本轮新闭合链路（锚点级）

### 5.1 真实 checkpoint 四源端到端（执行成熟度解堵）

| 环节 | 锚点 | 内容 |
|---|---|---|
| 来源显式注入 | `engine.rs:187` `assemble_engine_with_source(profile, Option<WeightSource>)` | 原门面 = 档案 `config::weight_source()` 注入，测试可显式指定 |
| 装载返回实证 | `engine.rs:197` `load_bag -> (WeightBag, WeightProvenance)` | 五档：reference / file / shard / remote / remote_shards |
| 惰性物化 | `weight/mod.rs:584` `materialize_all()` | 仅对 remote / remote_shards 调用；非连续惰性视图显式报错，不静默降级 |
| 对外可观测 | `transport.rs` `/health` | `{"status":"ok","weights":"<provenance>"}` |
| 判别力保证 | `engine.rs:568` `assert_ne!(want, placeholder)` | 先证明确定性权重改变 logits，再做四源对拍 |
| 四源对拍 | `engine.rs:549` 门禁体 | 19 条目确定性非常量 L2m；file / shard 双分片 / remote Range / remote_shards 拼接；字节对账 + logits 与 CPU native 参考逐元素相等 |

### 5.2 服务运行质量（推理服务解堵）

- 配置：`ServeConfig.read_timeout_ms=30000` / `write_timeout_ms=30000` / `request_timeout_ms=60000`，`0` 关闭；`SERVE_KEYS` 白名单与 `.cargo/serve.toml` 同步，未知键装配期拒绝。
- 连接级：`handle()` 单连接入口统一施加 socket 读/写超时，accept 循环与测试直调同路径。
- 请求级：`invoke()` 配置超时时改后台线程 + `sync_channel` 限时等待，`InvokeError::Timeout` → HTTP 504 `timeout_error`；未配置时保持内联零开销。
- 背压：`reject_overloaded()` 回 503 `rate_limit_error` + `retry-after: 1`（此前静默 `continue`）。
- 跨平台修复：Windows 上写完 503 立即 close 触发 RST 丢响应（os error 10054），改 `shutdown(Write)` + 50 ms 读超时下有界排空（≤8×512B）再关闭——**生产缺陷而非测试问题**。
- 压测门禁：8 线程 × 16 同步补全 = 128 请求，全 200 且 p99 < 1s；**本轮实测 p50=669 µs、p99=4695 µs、max=4700 µs**。

### 5.3 FFI 面结构性收敛

```rust
macro_rules! abi        // driver.rs:43  C ABI 类型别名，unsafe 限定只此一处
macro_rules! ffi        // driver.rs:55  唯一调用网关，SAFETY 契约集中声明
macro_rules! bridge_symbols  // driver.rs:1115  req/opt 符号登记表 → Bridge 结构体 + from_lib
```

`Bridge` 仅持 `Library` 与函数指针，`Send + Sync` 由编译器推导；可选符号缺失按 `None` 降级。约定已明确：**禁止在调用点新写 unsafe 块或 SAFETY 注释**。

## 6. 真机证据（台账，绑定其快照）

| 记录 | 机器 | 结果 |
|---|---|---|
| D209（R116 复测） | sha1 MUSA | 构建 rc 0、mcc 报错 0 / 警告 0、电池 18/18、cross quant **24/0/0** |
| D209 | win CUDA | 构建 rc 0、nvcc 报错 0、电池 18/18、cross quant **12/0/0** |
| D209 | sha1（64 轮均值） | mmq 常驻 q4_0 1×512×512 **286 µs**（无状态 309 µs）、q6_k 385 µs、q8_0 264 µs、128×1024×1024 4178 µs |
| D211（R117 复测） | win CUDA | transport **55/55**、压测 p50=1328 µs / p99=22329 µs |
| D211 | sha1 MUSA | transport **55/55**、压测 p50=380 µs / p99=952 µs |

8 轮采样曾出现 sha1 q4_0 常驻 1322 µs 的离群值，按档案口径 `LLM_PARALLEL_ROUNDS=64` 复测为 286 µs——与"8 轮噪声会造成常驻慢于无状态的倒挂假象"的既有取证纪律一致。

## 7. 仍未闭合（压制项）

1. **门禁赤字**：backends-all 两条 mmq 常驻用例缺 None 守卫（连续两轮未修）。
2. **预训练模型语义验证**：四源门禁用的是仓内生成的确定性权重；没有公开预训练 checkpoint 的装载 + 生成质量评估。
3. **服务并发模型**：线程 + 阻塞 IO，async 化明确不在本轮；无外部 SDK 互操作与长稳压测。
4. **量化栈覆盖**：mmq 仅 CUDA/MUSA；OpenCL/SYCL/Vulkan/Metal 量化行仍 Skipped。
5. **跨进程分布式**：RPC/NCCL 仍 `NotImplemented`；TP 性能路线已按 W-6 判据主动关闭。
6. **内核 DSL / 图 IR**：tile DSL 生产消费点 0；融合、常量折叠、内存规划预留。
7. **存量质量**：未测 pub 295、未文档化 pub 353、dead pub 13、生产 unwrap/expect 90。
8. **训练侧**：autodiff 仍闭包交图 + 根梯度；设备参数/梯度搬运、指标体系、数据集张量化未闭合——这是与 Burn 差距最大的区块（NN 层、autodiff、优化器、调度、指标、数据集、图 IR、内核 DSL 八维合计权重 20，主仓均落后）。

## 8. unknown 清单

- 本轮未 SSH 复测真机；D209/D211 绑定其快照，不能外推到 `f78cfd3`。
- 本机 21 个 ignored GPU/基准档位未执行。
- 在途 `reference.rs` / `storage.rs` unsafe 收敛尚未提交，其真机影响未验证（本机门禁已通过）。
- Burn 的 CUDA/WGPU/ROCm 真机表现与远程服务可用性未观测。
- 吞吐、内存峰值、编译时长不在 24 维内。

## 9. 下一步优先级

| 优先级 | 动作 | 影响维度 | 最小验证 |
|---|---|---|---|
| **P0** | `mmq_resident_parity` 补 None 跳过守卫（对齐 `resident_parity_core`） | 测试门禁 | 本机 `cargo test --features backends-all` 回到 0 |
| **P0** | 提交在途 unsafe 收敛并真机复测 | unsafe、架构 | 两栈电池 18/18、桥编译器 0 报错；audit `prod_unsafe` 稳定 |
| P1 | 接入一个公开预训练 checkpoint，做生成质量评估 | 执行成熟度（12） | 真实模型 logits / 困惑度与参考实现同口径对照 |
| P1 | 服务 async 化或线程池 + 外部 SDK 互操作 + 长稳压测 | 推理服务（14） | OpenAI Python SDK 可完成流式对话；30 分钟长稳无泄漏 |
| P2 | 训练侧补齐：层树自动挂 adjoint、指标注册聚合、数据集张量化 | autodiff、指标、数据集、调度训练 | 不交闭包即可训练一步并回写梯度；指标进入统一收集器 |
| P2 | mmq 扩栈或明确登记不支持 | 量化精度、后端广度 | 跨栈量化行 Matched 或有据可查的边界声明 |
| P2 | 未测 pub 295 按能力账绑定 test id 逐批补测 | 自研测试框架 | `Q.untested_pub` 单调下降 |
