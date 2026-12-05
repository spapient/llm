# r32 主仓 / Burn 24 维源码级深度对比报告

- 生成时间：2026-12-05（Asia/Shanghai）
- 主仓：`/Users/fei/Documents/llm`，HEAD `96f947e119c86960b08e46a7628b94900b564f2b`（2026-12-05T18:19:30+08:00，`test(testkit): R120 泄漏门禁真实生效（计数分配器集成目标）`）。
- Burn：`/Users/fei/code/burn`，HEAD `c81a9042b984028a91e8a6befc772a1ef1bc1875`（2026-11-22T13:06:56-05:00），dirty 0。
- 工作树在途：3 个已跟踪文件（`src/engine/model.rs`、`src/test.rs`、`src/train/autodiff.rs`），逐行核对为 rustfmt 排版差异，无语义改动。
- 取证方式：门禁、audit、压测直接在主仓工作树执行（独立 `CARGO_TARGET_DIR=/tmp/r32-main-target`），不建 worktree 副本。真机数据引用仓内台账，绑定其记录快照。
- 评分口径：每维 0–10，加权总分 `Σ(权重×分)`，满分 1000；定义 ≠ 装配 ≠ 选中 ≠ 发射 ≠ 外部闭环，unknown 不加分。

## 1. 第一屏结论

### 1.1 证据矩阵

| 点名阶段 | literal locator | observed branch / callee | claim scope | status |
|---|---|---|---|---|
| 主仓默认门禁 | `/tmp/r32-main-check.log`、`-fmt`、`-clippy`、`-test` | 四项退出 0；lib **1174 / 0 failed / 21 ignored**，bin **121 / 0**，合计 1295 | 本轮实测 | confirmed |
| 主仓后端门禁 | `/tmp/r32-main-backends.log` | `backends-all` **101**：1247 passed / **2 failed** / 21 ignored | `cuda_mmq_resident_parity` / `musa_mmq_resident_parity` 仍在 `driver.rs:4293` panic | confirmed（失败） |
| r30 P0 第三轮未修 | `src/device/driver.rs:4290-4293` `.expect("quant bind").expect("llm_mmq_idx resident path")` | 桥缺 `mmq_idx` 时 `bind` 按契约返 `Ok(None)`，用例仍无 None 守卫（同族 `resident_parity_core` 有 `else { 跳过 }`） | 连续三轮点名的守卫缺陷延续 | confirmed |
| 生产 unsafe 收敛（R118 提交） | `e41de95`；`storage.rs` MmapBlock 地址 `usize` 持有、`Send/Sync` 自动派生；`decode_block` 零值填充 + `copy_from_slice`；`le_fast::as_bytes` 删除 | 生产 unsafe 18→14，净减 23 行 | 剩余 14 处逐类登记为固有面 | confirmed |
| 结构去重（R119 提交） | `ef9df63`；registry 四族 `from_table` 收敛 `archive_from_table!`；ports 七段 cfg if 链改 `port_factories!` 分派表；删死码 `reference::broadcast_align` | audit `A.string_dispatch` **7→1**、`D.structural_clusters` 49→48、`Q.dead_pub` 13→12，净减 40 行 | 架构与死码赤字同步收敛 | confirmed |
| **泄漏门禁真实生效（R120 提交）** | `testkit/src/gate.rs:494/506` `LeakVerdict` / `run_leak_gate` 上移生产 pub API；`testkit/tests/leak_active.rs` 以 `#[global_allocator] CountingAlloc` 安装 | 本轮实测 2/2：空闭包真实判 **Balanced**、`Box::leak` 256B/轮真实判 **Violation** | 此前该门禁从未真实执行（恒定 `SkippedInactive`），R119 侦察出的"门禁空转"已闭环 | confirmed（本轮实测） |
| 服务压测（本轮实测） | `cargo test --bin llm http_stress_latency_budget -- --nocapture` | `[serve-stress] requests=128 threads=8 p50_us=679 p99_us=5586 max_us=5713`，全 200，p99<1s | 与 r31 同量级，预算持续达成 | confirmed（本轮实测） |
| Burn 门禁 | `/tmp/r32-burn-check.log`、`-fmt`、`-clippy`、`-test`、`-exclude` | check 0、fmt 0；clippy 101；远程 7 passed / 7 refused；exclude **738 / 2 failed / 2 ignored** | 连续五轮完全一致 | confirmed |

### 1.2 r32 总分

| 仓库 | 加权总分 / 1000 | 10 分制 | 裁决 |
|---|---:|---:|---|
| **主仓** | **791** | **7.91** | 本轮为**巩固轮**：生产 unsafe 18→14、字符串分派 7→1、泄漏门禁从"空转"变"真实生效"。无维度改分；唯一门禁赤字仍是两条 mmq 常驻用例缺跳过守卫（连续三轮）。 |
| Burn | 749 | **7.49** | 与 r28 以来五轮完全一致：clippy、远程 codegen、两条 WGSL autodiff cast 失败原样复现。 |

### 1.3 趋势

| 轮次 | 主仓 | 10 分制 | 关键变化 |
|---|---:|---:|---|
| r27 | 652 | 6.52 | 默认门禁清零 |
| r28 | 706 | 7.06 | backends-all 清零、多卡、量化参考闭环 |
| r29 | 711 | 7.11 | 常驻 W-1→W-4、缓冲池 |
| r30 | 758 | 7.58 | 厂商 mmq 真机 Matched、OpenAI 路由、KV 几何 |
| r31 | 791 | 7.91 | 四源 checkpoint 门禁、权重实证、服务超时/背压/压测、unsafe 79→18 |
| **r32** | **791** | **7.91** | 巩固轮：unsafe 18→14、string_dispatch 7→1、泄漏门禁真实生效；分数不变，质量实增 |

## 2. 代码量统计（r32 重扫）

### 2.1 总览

| 对象 | `.rs` | Rust 物理总行 | Cargo manifest | 非 Cargo TOML | Markdown | `unsafe` 词频 | `unsafe fn/impl/{` | rstest 入口 | 运行时依赖 | optional |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 主仓 | 169 | **81,139** | 5 | 39 | 106 | 49 | 18 | 1,592 | 15 | 6 |
| Burn | 1,989 | **490,469** | 66 | 14 | 135 | 270 | — | 0 | 460 | 134 |

- `.rs` 169 个（r31 168）新增 `testkit/tests/leak_active.rs`；物理总行 81,144→**81,139**——加文件的同时总行反降，R118/R119 净减 63 行。
- unsafe 词频分布：`xtask/src/audit.rs` 24（审计器文本扫描用）、`src/storage.rs` 7、`src/device/driver.rs` **5**、`src/alloc/measure.rs` 4、`src/std/cache.rs` 1。生产侧与 r31 持平（audit 口径 14）。

### 2.2 生产 / 测试行拆分（本轮 `cargo run -q -p xtask -- audit --json`）

| 指标 | r31 | **r32** |
|---|---:|---:|
| `L.code`（生产 ncloc） | 40,828 | **40,818** |
| `L.test`（测试 ncloc） | 25,693 | **25,663** |
| 生产 + 测试 ncloc | 66,521 | **66,481** |
| `L.blanks` / `L.comments` | 4,515 / 6,281 | 4,518 / 6,287 |

### 2.3 质量指标

| 指标 | r31 | **r32** | 判读 |
|---|---:|---:|---|
| `Q.prod_unsafe` | 14 | **14** | 已至 FFI 结构性下限 |
| `A.string_dispatch` | 7 | **1** | `port_factories!` 分派表取代七段 cfg if 链 |
| `Q.dead_pub` | 13 | **12** | 删除零引用 `broadcast_align` |
| `Q.untested_pub` | 295 | **294** | — |
| `D.structural_clusters` / 可消行 | 49 / 119 | **48 / 104** | 四族 `from_table` 收敛 |
| 字面重复行 / 占比 | 47 / 0.12% | 47 / **0.12%** | 持平下限 |
| 架构环 / 跨层引用 | 0 / 2 | **0 / 2** | 无循环依赖 |
| `Q.prod_unwrap_expect` / `prod_panic` | 90 / 6 | 90 / 6 | 持平 |

### 2.4 r31→r32 增量

3 个提交、11 文件 +197 / −193：

- `e41de95` R118：消除 4 处生产 unsafe（18→14）+ 净减 23 行。
- `ef9df63` R119：结构去重 + 死码清除（净减 40 行）。
- `96f947e` R120：泄漏门禁真实生效（`gate.rs` 上移 pub API + `tests/leak_active.rs` 集成目标，+86/−40）。

## 3. 门禁结果

### 3.1 主仓

| 门禁 | 退出码 | 计数 |
|---|---:|---|
| check | 0 | — |
| fmt | 0 | — |
| clippy `-D warnings` | 0 | — |
| 默认 test | 0 | lib **1174 / 0 / 21 ignored** + bin **121 / 0** = 1295 |
| **backends-all** | **101** | **1247 / 2 failed / 21 ignored** |
| testkit | 0 | **175 / 0 / 22 ignored**（173 + `leak_active` 2） |
| xtask | 0 | 76 / 0 |

唯一失败项（与 r30/r31 同因，行号 4368→4298→4293 随重构平移）：

```
device::driver::cuda::tests::cuda_mmq_resident_parity
device::driver::musa::tests::musa_mmq_resident_parity
panicked at src/device/driver.rs:4293:18: llm_mmq_idx resident path
```

`VendorKernel::bind` 桥缺 `llm_mmq_idx` 时返回 `Ok(None)` 是**契约行为**；`resident_parity_core`（`:4204` 口径）用 `let Some(bound) = … else { eprintln!("桥缺常驻符号，跳过"); continue; }` 正确处理，`mmq_resident_parity` 仍直接 `.expect(...)`。本机无 CUDA/MUSA 桥必然触发；真机有该符号时通过（台账 D209/D211 电池 18/18）。**一行守卫即可修复，已连续三轮点名。**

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
| 3 | 执行成熟度 | 12 | 9 | 108 | 8 | 96 |
| 4 | 算子覆盖 | 6 | 8 | 48 | 8 | 48 |
| 5 | NN 层 | 4 | 7 | 28 | 9 | 36 |
| 6 | 自动微分 | 2 | 6 | 12 | 9 | 18 |
| 7 | 优化器 | 2 | 6 | 12 | 8 | 16 |
| 8 | 调度训练 | 2 | 6 | 12 | 8 | 16 |
| 9 | 损失 | 2 | 7 | 14 | 8 | 16 |
| 10 | 指标 | 1 | 3 | 3 | 9 | 9 |
| 11 | 数据集 | 1 | 5 | 5 | 8 | 8 |
| 12 | 序列化 | 3 | 9 | 27 | 9 | 27 |
| 13 | 推理服务 | 14 | 9 | 126 | 5 | 70 |
| 14 | 分布式 | 3 | 7 | 21 | 8 | 24 |
| 15 | 量化精度 | 9 | 9 | 81 | 7 | 63 |
| 16 | 随机数 | 3 | 5 | 15 | 8 | 24 |
| 17 | 内核 DSL | 4 | 4 | 16 | 8 | 32 |
| 18 | 架构 | 4 | 9 | 36 | 9 | 36 |
| 19 | 测试门禁 | 3 | 7 | 21 | 6 | 18 |
| 20 | 生态文档 | 2 | 9 | 18 | 8 | 16 |
| 21 | unsafe / 原生内存风险 | 4 | 10 | 40 | 8 | 32 |
| 22 | 依赖 | 4 | 8 | 32 | 6 | 24 |
| 23 | 图 IR/形状 | 3 | 7 | 21 | 9 | 27 |
| 24 | 自研测试框架 | 2 | 9 | 18 | 5 | 10 |
|  | **合计** | **100** |  | **791** |  | **749** |

### 4.1 本轮为什么分数不变

r32 的三项实质成果分别落在已经满分或高分维度的内部强化上：

- **unsafe（已 10）**：生产 unsafe 18→14 是已满分维度的继续加固，分数无法再上，但把"剩余 14 处逐类登记为固有面（GlobalAlloc / OS FFI / 映射切片 / 字节 cast / `ffi!` 宏体）"落实为台账事实。
- **架构（9）**：`string_dispatch` 7→1 是 9 分档内的显著加固；上 10 需要 R_q 覆盖、端口消费点与图 IR 全面接管，本轮未到。
- **自研测试框架（9）**：泄漏门禁从"恒定跳过"变"真实裁决"——**必须诚实指出**：r31 给 9 时该门禁实际是空转的（R119 侦察发现的 `SkippedInactive` 缺口），本轮 2/2 实测后才名实相符。本轮 9 建立在已验证生效的门禁之上，而不是靠数量堆砌。
- **测试门禁（7）**：backends-all 赤字未修，分数不变；若修复则回到 9。

## 5. 本轮深查结论（三个诚实的点）

1. **泄漏门禁此前名不副实，本轮已修复并实证**：`CountingAlloc` 从未作为 `#[global_allocator]` 安装、`mark_active` 无人调用，`measure()` 恒返 `None`，唯一可用入口（lib 测试树）恒定 `SkippedInactive`——"零泄漏/泄漏/生命周期裁决"从未真实执行过。R120 把 `LeakVerdict` / `run_leak_gate` 上移为 testkit 生产 pub API，新增独立集成测试目标安装真实计数分配器：空闭包必须真实判 Balanced、故意 `Box::leak` 必须检出 Violation。本轮实测 2/2。
2. **FFI 剩余 14 处 unsafe 全部登记为固有面**：`driver.rs` 内仅 `abi!` 类型别名（1 处限定）、`ffi!` 宏体（唯一调用点）、`native::symbol`（唯一解引用）三处；`storage.rs` 是 mmap 切片与字节视图转换；`alloc/measure.rs` 是 `GlobalAlloc` 计数；`std/cache.rs` 是 `posix_fadvise`。每处均有单一受控点与显式契约，调用点零新增。
3. **压测门禁连续两轮达成预算**：r31 p50=669 µs / p99=4695 µs；r32 p50=679 µs / p99=5586 µs（max 5713 µs），128 请求全 200，p99<1s 预算余量充足。

## 6. 仍未闭合（压制项）

1. **门禁赤字**：backends-all 两条 mmq 常驻用例缺 None 守卫（连续三轮）。
2. **预训练模型语义验证**：四源门禁用仓内生成权重；无公开预训练 checkpoint 的生成质量评估。
3. **服务并发模型**：线程 + 阻塞 IO，async 化未做；无外部 SDK 互操作与长稳压测。
4. **量化栈覆盖**：mmq 仅 CUDA/MUSA。
5. **跨进程分布式**：RPC/NCCL 仍 `NotImplemented`；TP 性能路线已按 W-6 判据关闭。
6. **训练侧整体落后**：NN 层、autodiff、优化器、调度、指标、数据集、图 IR、内核 DSL 八维（权重合计 20）是与 Burn 差距的主要来源。
7. **存量质量**：未测 pub 294、未文档化 pub 353、生产 unwrap/expect 90。

## 7. unknown 清单

- 本轮未 SSH 复测真机；台账 D215/D216 绑定其快照，不能外推到 `96f947e`。
- 本机 21 个 ignored GPU/基准档位未执行。
- Burn 的 CUDA/WGPU/ROCm 真机表现与远程服务可用性未观测。
- 吞吐、内存峰值、编译时长不在 24 维内。

## 8. 下一步优先级

| 优先级 | 动作 | 影响维度 | 最小验证 |
|---|---|---|---|
| **P0** | `mmq_resident_parity` 补 None 跳过守卫 | 测试门禁 | 本机 `cargo test --features backends-all` 回到 0，该维回 9 |
| **P0** | 训练侧破冰：层树自动挂 adjoint（不再闭包交整图） | 自动微分、调度训练、NN 层 | 训练一步能自动回写层参数与梯度 |
| P1 | 接入公开预训练 checkpoint，生成质量/困惑度评估 | 执行成熟度（12） | 真实模型 logits 与参考实现同口径对照 |
| P1 | 服务 async 化或线程池 + 外部 SDK 互操作 + 长稳压测 | 推理服务（14） | OpenAI Python SDK 流式对话；30 分钟长稳 |
| P2 | 指标注册聚合、数据集张量化 | 指标、数据集 | 指标进入统一收集器；语料可 tokenize 进 DataLoader |
| P2 | 未测 pub 294 按能力账逐批补测 | 自研测试框架 | `Q.untested_pub` 单调下降 |
| P2 | mmq 扩栈或明确登记不支持 | 量化精度、后端广度 | 跨栈量化行 Matched 或有据边界声明 |
