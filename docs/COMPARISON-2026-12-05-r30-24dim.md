# r30 主仓 / Burn 24 维源码级深度对比报告

- 生成时间：2026-12-05（Asia/Shanghai）
- 主仓：`/Users/fei/Documents/llm`
  - 分析开始时 HEAD `3b052fd61cf9d8eb7b4b8fd26eced268e23e508a`（17:11:29，R113 量化权重常驻 mmq_idx + mmq 内核几何重写）
  - **分析期间并发会话推进到** `8355df9f4e853cb0fc66e9b0c1cdf8b6af885243`（17:17:44，R114 mmq 内核跨行权重复用），本轮最终快照以此为准，并在该 HEAD 上复跑过 `backends-all` 确认结论一致。
  - 工作树 3 个已跟踪文件有改动（`src/engine/model.rs`、`src/test.rs`、`src/train/autodiff.rs`），逐行核对**全部是 rustfmt 排版差异**（use 排序、函数签名换行），无语义改动。
- Burn：`/Users/fei/code/burn`，HEAD `c81a9042b984028a91e8a6befc772a1ef1bc1875`（2026-11-22T13:06:56-05:00），dirty 0。
- 取证方式：**门禁与统计直接在主仓工作树执行**（独立 `CARGO_TARGET_DIR=/tmp/r30-main-target`），不建 worktree 副本。真机数据引用仓内台账 `.cargo/agent/ledger.tsv` 与审计文档，均绑定其记录时的快照，本轮未 SSH 复测。
- 评分口径：每维 0–10，加权总分 `Σ(权重×分)`，满分 1000。定义存在 ≠ 装配 ≠ 运行时选中 ≠ 真机发射 ≠ 外部闭环；unknown 不加分。

## 1. 第一屏结论

### 1.1 证据矩阵

| 点名阶段 | literal locator | observed branch / callee | claim scope | status |
|---|---|---|---|---|
| 主仓默认门禁 | `/tmp/r30-main-check.log`、`-fmt`、`-clippy`、`-test` | 四项退出 0；lib **1172 passed / 0 failed / 21 ignored**，bin **116 passed** | r29 的工作树编译失败已消除；bin 由 109 增至 116 | confirmed |
| 主仓后端门禁 | `/tmp/r30-main-backends.log`、`/tmp/r30-backends-recheck.log` | `backends-all` **退出 101**：1245 passed / **2 failed** / 21 ignored | `cuda_mmq_resident_parity`、`musa_mmq_resident_parity` 在 `driver.rs:4368` panic | confirmed（失败） |
| 失败根因 | `src/device/driver.rs:4366-4368` `.expect("llm_mmq_idx resident path")`；对照 `:4204-4205` `resident_parity_core` 的 `let Some(bound) = … else { 跳过 }` | `VendorKernel::bind` 在桥缺 `mmq_idx` 时按契约返回 `Ok(None)`（`:2317`），新用例未做 None 守卫直接 expect | **测试守卫缺陷**，非数值失配；本机无 CUDA/MUSA 桥符号故触发 | confirmed |
| 厂商量化内核接线 | `.cargo/device/registry.toml:326/349` `cuda-mmq` / `musa-mmq`（dtypes 12 族）；`cuda.toml:396` `llm_mmq_kernel<R>`；`driver.rs:1472` `Op::QMatMul`、`:1779` `mmq_idx` 网关、`:2205` 量化前向臂 | 桥内嵌按族即时解码内核，Rust 侧精确键选核 + 量化前向 + 常驻 | 厂商低比特 GEMM 生产路径已接通（CUDA/MUSA） | confirmed |
| 量化真机对拍 | `.cargo/agent/ledger.tsv` D204（1796460818） | sha1 MUSA cross 量化行 **vendor matched 24 / skipped 0 / failed 0**（此前 0 matched 全 skipped）；win CUDA **12/0/0** | 历史真机产物，绑定 R112-C 快照 | confirmed（历史产物） |
| 量化常驻 + 内核几何 | ledger D205 / D206；`driver.rs:2310` `Resident{F32,F16,Quant}` | R113 常驻 q4_0 1×512×512 sha1 4554→282 µs、win 358→46 µs；R114 跨行复用 win 128×1024×1024 6991→1694 µs（4.1×）、sha1 22744→4035 µs（5.6×） | 历史真机产物（64 轮均值） | confirmed（历史产物） |
| 服务外部路由 | `src/cli/transport.rs:1062-1090` `ROUTES` / `route()`；`src/cli/openai.rs`（343 行） | `/health`、`/v1/models`、`/v1/completions`、`/v1/chat/completions` + 原生 `/generate`；OpenAI 同步体与 SSE chunk；400/404/405/500 统一 JSON 错误体 | 对外 HTTP 接口面已成立并有回环测试 | confirmed |
| KV 几何回填 | `src/engine/engine.rs:121` `arch.kv_geometry()`；测试 `:398` | 替换 r29 的硬编码 `1, 1`，头数/头维由模型架构推导 | 装配期占位字面量已消除 | confirmed |
| 常驻生产接线 | `src/nn/layer.rs:54` `Layer::bind_resident`；`basic.rs:531` Sequential 递归；`engine/model.rs:202` 首前向懒绑定 | 整树权重装载期一次性驻卡，rebind 入口显式 | r29 的"只有测试调用"缺口已闭合 | confirmed |
| f16 常驻 / f16 TP | `docs/weight-resident-kernel-design.md` §6.5；deep-dive §8.3 | sha1 f16 全档 ~2×；win M=64 3.71×；TP2 f16 解码打平、1024³ 2.49× 慢 | W-5/W-6 落地，TP 性能路线宣告终局 | confirmed（历史产物） |
| Burn 门禁 | `/tmp/r30-burn-check.log`、`-fmt`、`-clippy`、`-test`、`-exclude` | check 0、fmt 0；clippy 101；远程 7 passed / 7 connection refused；exclude **738 / 2 failed / 2 ignored** | 与 r28/r29 完全一致 | confirmed |

### 1.2 r30 总分

| 仓库 | 加权总分 / 1000 | 10 分制 | 裁决 |
|---|---:|---:|---|
| **主仓** | **758** | **7.58** | 厂商量化 GEMM 真机 Matched、量化/f16 常驻、OpenAI 兼容外部路由、KV 几何回填、常驻生产接线五项高权重断点同时闭合；`backends-all` 因两条新用例缺跳过守卫而失败，是唯一门禁赤字。 |
| Burn | 749 | **7.49** | 框架体系与 IR/autodiff/训练生态仍最厚；clippy、远程 codegen、两条 WGSL autodiff cast 失败连续三轮原样复现。 |

**本轮主仓首次超过 Burn**（+9 分）。超出不是因为代码更多，而是因为权重最高的三个维度里有两个发生了实质闭合：推理服务（权重 14，6→8）与量化精度（权重 9，8→9）。

### 1.3 趋势

| 轮次 | 主仓 | 10 分制 | 关键变化 |
|---|---:|---:|---|
| r27 | 652 | 6.52 | 默认门禁清零 |
| r28 | 706 | 7.06 | backends-all 清零、进程内多卡、12 族量化参考闭环 |
| r29 | 711 | 7.11 | 常驻 W-1→W-4、缓冲池、TP2 解码首次反超；工作树编译不过 |
| **r30** | **758** | **7.58** | 厂商 mmq 真机 Matched、量化/f16 常驻、OpenAI 路由、KV 几何、常驻生产接线；backends-all 2 条守卫缺陷 |

## 2. 代码量统计（r30 重扫）

### 2.1 总览

| 对象 | `.rs` | Rust 总行 | Cargo manifest | 非 Cargo TOML | Markdown | `unsafe` 词频 | `unsafe fn/impl/{` | 裸 `#[test]` | rstest 入口 | 运行时依赖 | optional |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 主仓 | 168 | **80,682** | 5 | 39 | 104 | 115 | **59** | 6 | 1,584 | 15 | 6 |
| Burn | 1,989 | **490,469** | 66 | 14 | 135 | 270 | — | 6,758 | 0 | 460 | 134 |

### 2.2 主仓生产 / 测试行拆分（`cargo run -q -p xtask -- audit --json`，本轮实测）

| 指标 | 值 | 说明 |
|---|---:|---|
| `L.files` | 157 | audit 扫描范围（不含 xtask/examples/docs/testkit 等非生产目录） |
| **`L.code`（生产 ncloc）** | **40,679** | 已剔除空行、注释与测试段 |
| **`L.test`（测试 ncloc）** | **25,434** | 单列，不与生产行相减 |
| 生产 + 测试 ncloc | **66,113** | 二者之和 |
| `L.blanks` / `L.comments` | 4,500 / 6,266 | — |
| 分层（-1/0/1/2/3） | 8,553 / 10,903 / 12,527 / 6,007 / 2,689 | 基础设施 / L0 / L1 / L2 / L3 |

> 口径提醒：`L.code` **只统计生产行**，不能用 `code − test` 推生产码。r29 报告中的 79,005 / 79,997 是 `.rs` 物理总行（含空行注释），与本表 ncloc 不可直接比较。

### 2.3 质量指标（同一 audit 输出）

| 指标 | 值 | 判读 |
|---|---:|---|
| 字面重复行 / 占比 | 47 / **0.12%** | 已逼近采集下限 |
| 结构同构簇 / 可消行 | 49 / **119** | 多为"同形状不同语义"，R103 已按 F8 否决部分合并 |
| 复用率 R | 0.5262 | 共享 pub 行 583 / 总 impl 行 1,108 |
| R_q（≥2 独立消费点） | 968 项 / 14,019 行 / **34.46%** | 本轮新接入 audit 的消费点分析 |
| 架构环 / 跨层引用 / 字符串分派 | **0** / 2 / 7 | 无循环依赖 |
| 生产 unsafe | **79** | audit 口径（含 FFI 网关） |
| 生产 unwrap/expect / panic | 90 / 6 | — |
| 未文档化 pub / 未测 pub / dead pub | 359 / **312** / 13 | 未测 pub 是最大存量赤字 |

### 2.4 r29→r30 增量结构

47 文件 +5,589 / −2,187。净增主要来自：桥 `cuda.toml` / `musa.toml` 各 +183 行内嵌 mmq 内核（R112-C）+ 后续几何重写与模板化；`src/cli/openai.rs` 新增 343 行；`driver.rs` 量化臂与 `Resident` 三态。同期 R115–R125 一系列减码轮（测试夹具收敛、`cfg_any_gpu!` 宏化、`native_stack!`、`resident_parity_core` 四合一、参考测试装配 −130 行）抵消了部分增长，生产 ncloc 从 R110 的 39,387 增至 40,679（+1,292），其中绝大部分是量化内核接线这一新能力。

## 3. 门禁结果

### 3.1 主仓

| 门禁 | 退出码 | 计数 |
|---|---:|---|
| `cargo check --all-targets` | 0 | — |
| `cargo fmt --all --check` | 0 | — |
| `cargo clippy --all-targets -- -D warnings` | 0 | — |
| `cargo test --all-targets` | 0 | lib **1172 / 0 failed / 21 ignored**；bin **116 / 0**；合计 1288 |
| `cargo test --features backends-all` | **101** | lib **1245 / 2 failed / 21 ignored** |
| `cargo test -p testkit` | 0 | **173 / 0 / 22 ignored** |
| `cargo test -p xtask` | 0 | **76 / 0**（r29 为 69） |

**两条失败的精确定性**（已在最终 HEAD `8355df9` 复跑确认）：

```
device::driver::cuda::tests::cuda_mmq_resident_parity
device::driver::musa::tests::musa_mmq_resident_parity
panicked at src/device/driver.rs:4368:18: llm_mmq_idx resident path
```

- `VendorKernel::bind`（`driver.rs:2317`）在桥缺 `llm_mmq_idx` 符号时**按契约返回 `Ok(None)`**，表示"回退无状态"。
- 同族的 `resident_parity_core`（`:4204`）用 `let Some(bound) = kernel.bind(&b).expect("bind") else { eprintln!("桥缺常驻符号，跳过"); continue; }` 正确处理。
- 新增的 `mmq_resident_parity`（`:4366`）写成 `.expect("quant bind").expect("llm_mmq_idx resident path")`，把合法的 `None` 当成错误。
- 结论：**这是测试守卫缺陷，不是量化数值失配**。本机（Apple Silicon）无 CUDA/MUSA 桥，必然触发；真机有 `mmq_idx` 时该用例通过（ledger D205/D206 记录电池 18/18、harness 36/36）。修复只需补一行 None 守卫。

### 3.2 Burn

| 门禁 | 退出码 | 计数 / 失败 |
|---|---:|---|
| check | 0 | — |
| fmt | 0 | — |
| clippy `-D warnings` | **101** | pytorch-tests redundant field names 等 |
| 全工作区 test | **101** | 远程 codegen 7 passed / **7 failed**（connection refused） |
| `--workspace --exclude burn` | **101** | **738 passed / 2 failed / 2 ignored**；`autodiff::base::cast::cast_keeps_gradient_flow` 与 `autodiff::checkpointing::cast::cast_keeps_gradient_flow`，报 `Error while reading data: use try_to_data …` |

## 4. 固定 24 维评分矩阵

| # | 维度 | 权重 | 主仓 | 加权 | Burn | 加权 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 张量类型 | 3 | **7** ↑ | 21 | 9 | 27 |
| 2 | 后端广度 | 7 | **8** ↑ | 56 | 8 | 56 |
| 3 | 执行成熟度 | 12 | 8 | 96 | 8 | 96 |
| 4 | 算子覆盖 | 6 | **8** ↑ | 48 | 8 | 48 |
| 5 | NN 层 | 4 | 7 | 28 | 9 | 36 |
| 6 | 自动微分 | 2 | 6 | 12 | 9 | 18 |
| 7 | 优化器 | 2 | 6 | 12 | 8 | 16 |
| 8 | 调度训练 | 2 | 6 | 12 | 8 | 16 |
| 9 | 损失 | 2 | 7 | 14 | 8 | 16 |
| 10 | 指标 | 1 | 3 | 3 | 9 | 9 |
| 11 | 数据集 | 1 | 5 | 5 | 8 | 8 |
| 12 | 序列化 | 3 | 8 | 24 | 9 | 27 |
| 13 | 推理服务 | 14 | **8** ↑↑ | 112 | 5 | 70 |
| 14 | 分布式 | 3 | 7 | 21 | 8 | 24 |
| 15 | 量化精度 | 9 | **9** ↑ | 81 | 7 | 63 |
| 16 | 随机数 | 3 | 5 | 15 | 8 | 24 |
| 17 | 内核 DSL | 4 | 4 | 16 | 8 | 32 |
| 18 | 架构 | 4 | 9 | 36 | 9 | 36 |
| 19 | 测试门禁 | 3 | **7** ↓ | 21 | 6 | 18 |
| 20 | 生态文档 | 2 | 9 | 18 | 8 | 16 |
| 21 | unsafe / 原生内存风险 | 4 | 9 | 36 | 8 | 32 |
| 22 | 依赖 | 4 | 8 | 32 | 6 | 24 |
| 23 | 图 IR/形状 | 3 | 7 | 21 | 9 | 27 |
| 24 | 自研测试框架 | 2 | 9 | 18 | 5 | 10 |
|  | **合计** | **100** |  | **758** |  | **749** |

### 4.1 逐条升降理由

| 维度 | 变化 | 依据 | 未给更高分的原因 |
|---|---|---|---|
| 张量类型 | 6→7（+3） | R111 `HostElem` trait 把元素类型与 dtype 在类型层绑定，取消"靠注释维系 T 与 dtype 一致"的约定；f16 常驻要求连续 u16 类型化缓冲零拷贝，不符即上抛 | `Backend::Tensor` 泛型轨仍未接管引擎主路径，生产仍走擦除 `TensorView` |
| 后端广度 | 7→8（+7） | `cuda-mmq` / `musa-mmq` 精确键登记 12 族；桥补 `llm_hgemm_idx`；sha1/win 真机量化行 Matched、f16 对拍通过 | ROCm 仍占位；OpenCL/SYCL/Vulkan/Metal 无 mmq；bjb1 本轮未复测 |
| 执行成熟度 | 8（持平） | KV 几何由架构回填、常驻整树装载期绑定进生产、量化前向臂接通 | **真实 checkpoint 端到端仍未验证**：`load_bag` 无来源时落 `reference_bag` 占位；分词器仍查表实现 |
| 算子覆盖 | 7→8（+6） | `Op::QMatMul` 新档 + 12 族厂商量化矩阵乘 + f16 GEMM 设备索引路径 | 图融合/常量折叠仍预留；tile DSL 生产消费点仍 0 |
| 推理服务 | 6→8（+28） | 路由表驱动 5 条对外路径 + OpenAI 同步/SSE 映射 + 统一 JSON 错误体 + health 免鉴权、models 需 Bearer，均有回环测试；bin 109→116 | 无 async 运行时、无连接/请求超时、无队列背压与外部客户端压测（`transport.rs` 内 grep 无 timeout/async） |
| 量化精度 | 8→9（+9） | 厂商侧由 0 matched 转 sha1 24/0/0、win 12/0/0；独立 harness 36 用例 max_abs ≤ 1.9e-6；量化常驻真机 4554→282 µs | mmq 仅 CUDA/MUSA 两栈；mmvq 与 mmq 同核未分化；其余栈仍 Skipped |
| 测试门禁 | 9→7（−6） | 默认 / testkit / xtask 全绿且 xtask 69→76 | `backends-all` 两条新用例缺 None 守卫导致退出 101，属可一行修复的真实门禁赤字 |

其余 15 维证据与 r29 一致，本轮未发现足以改分的新事实，按原分保持。

## 5. 主仓本轮新闭合链路（逐条锚点）

### 5.1 厂商量化矩阵乘（权重 9 维度解堵）

| 环节 | 锚点 | 内容 |
|---|---|---|
| 桥内核 | `.cargo/device/cuda.toml:396` `llm_mmq_kernel<R>`、`:426` `mmq_launch`、`:447` `llm_mmq`、`:466` `llm_mmq_idx`；musa.toml 同体 | 按族即时解码 + 点积；R113 改为每线程束一输出 + 束内 K 轮转拆分 + shuffle 归约；R114 改模板 `<R>` 每束一列 × R 行，解码量降为 1/R，M<4 用 `<1>`、M≥4 用 `<8>` |
| 算子档 | `src/device/driver.rs:1472` `Op::QMatMul`；`:1491` 标签 `cudaMmq`/`musaMmq`；`:1502` `supports` 改由 codec 表判定 | 取消工厂写死 f32/f16 白名单 |
| FFI 网关 | `driver.rs:1759` `mmq`、`:1779` `mmq_idx` | 单一 unsafe 网关，rc→InvalidState 统一 |
| 前向臂 | `driver.rs:2205` / `:2292` | f32 激活 × 主机归属打包权重，族号/块长/块字节由 codec 查表 |
| 注册键 | `.cargo/device/registry.toml:326` `cuda-mmq`、`:349` `musa-mmq`，dtypes 12 族 | `kernel_map` 改按内核名作键，删除 `kernel_prefix` 有损转换层 |
| 族号契约 | `src/dtype/codec.rs:124` `family_id()` | CODECS 表序 = 桥族号序，Rust 与桥共用同一编号 |

真机（ledger D204/D205/D206，64 轮均值）：

| 机器 | 形状 | 旧 | 新 | 收益 |
|---|---|---:|---:|---:|
| sha1 MUSA | q4_0 1×512×512（无状态→常驻） | 4554 µs | 282 µs | 16.1× |
| sha1 MUSA | q6_k 1×1024×512 | 5640 µs | 384 µs | 14.7× |
| win CUDA | q4_0 1×512×512 | 358 µs | 46 µs | 7.8× |
| win CUDA | 128×1024×1024（R113→R114） | 6991 µs | 1694 µs | 4.1× |
| sha1 MUSA | 128×1024×1024 | 22744 µs | 4035 µs | 5.6× |
| sha1 MUSA | 64×512×512 | 2753 µs | 742 µs | 3.7× |

M=1 形状 R114 两栈持平（±3%），符合"解码量已被常驻摊薄、跨行复用无收益"的预期。

### 5.2 推理服务外部接口

- `src/cli/transport.rs:1062` `ROUTES` 单表同时驱动分发与 405 的 `Allow` 头；`route()` 先校验方法再匹配路径。
- `src/cli/openai.rs`：`ApiRequest` 解析、`models_json`、`sync_json`（`choices` + `usage`）、`sse_frames`（OpenAI chunk + `[DONE]`）。
- 错误体统一 `{"error":{"type","message"}}`；此前请求错误直接断连。
- 测试：`http_routes_health_models_and_external_apis`、`http_external_stream_emits_openai_chunks_and_done`、`http_health_bypasses_auth_but_models_requires_bearer`（`transport.rs:1704/1754/1818`）。

### 5.3 常驻链路终态

- `Layer::bind_resident` 默认 no-op → `Linear` 覆写 → `Sequential` 递归 → `AssembledModel::forward` 首前向懒绑定一次 → `AssembledModel::bind_resident` 为 rebind 入口（ADR-W-002）。
- `Resident{F32, F16, Quant{family, block}}` 三态由 `Resident::plan` 一处定计划，`forward_impl` 按态分派 `sgemm_idx` / `hgemm_idx` / `mmq_idx`。
- f16 真机：sha1 全档 ~1.9–2.1×（D2H 字节线性主导），win M=1 1.29×→M=64 3.71×。
- **W-6 终局判据**：TP2 f16 解码打平（1.00×）、1024³ 落后 2.49×；sha1 D2H 是纯带宽墙，分片不减少总字节。仓内明确宣告"TP 快于单卡在 sha1 不可达"，TP 定位收敛为显存扩容，不再投入性能打磨。这是本轮少见的**主动关闭路线**的诚实结论。

## 6. 仍未闭合（压制项）

1. **真实 checkpoint 端到端**：`src/engine/engine.rs:137-153` `load_bag` 四源俱全，但无来源时落 `reference_bag` 占位；仓内没有真实权重样本的装载无损对账与前向 logits oracle。这是执行成熟度停在 8 的唯一决定性原因。
2. **服务运行质量**：无 async、无超时、无健康检查以外的运维面、无队列背压与外部压测。
3. **量化栈覆盖**：mmq 只在 CUDA/MUSA；OpenCL/SYCL/Vulkan/Metal 量化行仍 Skipped。
4. **跨进程分布式**：`src/cli/protocol.rs:413-431` RPC/NCCL 仍 `NotImplemented`；`all_gather`/`reduce_scatter` 非 0 维未实现。
5. **内核 DSL / 图 IR**：tile DSL 模块外生产消费点 0；融合、常量折叠、内存规划预留，图未接管生产主路径。
6. **存量质量赤字**：未测 pub 312、未文档化 pub 359、dead pub 13、生产 unwrap/expect 90。
7. **门禁赤字**：`backends-all` 两条 mmq 常驻用例缺跳过守卫。
8. **真机覆盖**：nmb2 已下线；bjb1 本轮未复测；本轮所有真机数字均为台账历史记录。

## 7. unknown 清单

- 本轮未 SSH 到任何真机；ledger D204–D206 与 §6.5/§8.3 的测数绑定其记录快照，不能外推到 `8355df9`。
- 本机 21 个 ignored 档位（GPU/基准）未执行。
- 并发会话在分析期间推进了一次提交（`3b052fd`→`8355df9`），本报告的门禁计数已在最终 HEAD 复核 `backends-all`，其余项在两次 HEAD 之间无相关代码差异。
- Burn 的 CUDA/WGPU/ROCm 真机表现与远程服务可用性未观测。
- 吞吐、内存峰值、编译时长不在 24 维内。

## 8. 下一步优先级

| 优先级 | 动作 | 影响维度 | 最小验证 |
|---|---|---|---|
| **P0** | `mmq_resident_parity` 补 `None` 跳过守卫（对齐 `resident_parity_core:4204`） | 测试门禁 | 本机 `cargo test --features backends-all` 回到 0；真机仍走实际对拍 |
| **P0** | 接入真实小模型 checkpoint，做装载无损对账 + 前向 logits oracle | 执行成熟度（12）、序列化 | 参数逐项零容差对账；终层 logits 与参考 oracle 容差内一致 |
| P1 | 服务补请求/连接超时、并发上限与外部客户端压测 | 推理服务（14） | 慢连接与超大体不挂死；外部 OpenAI 客户端可完成流式对话 |
| P1 | mmq 扩到 OpenCL/SYCL/Vulkan（或明确登记为不支持并归档理由） | 量化精度、后端广度 | 跨栈量化行从 Skipped 转 Matched 或有据可查的边界声明 |
| P2 | 未测 pub 312 项按能力账绑定 test id 逐批补测 | 自研测试框架、架构 | `Q.untested_pub` 单调下降且能力账校验器不报缺口 |
| P2 | 跨进程 RPC/NCCL 与设备侧集合通信 | 分布式 | 多进程 bootstrap 建链、设备张量 all_reduce 对拍 |
| P2 | 流水并行收益模型评估（不增加 D2H 总字节的并行形态） | 分布式、执行成熟度 | 与 TP 终局判据同口径的真机对照 |
